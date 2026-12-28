"""
在通知与到期时间唤醒下领取知识作业，协调并发、租约、恢复、集合清理及整理父子作业完成。
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from functools import partial
from math import inf, isfinite
from numbers import Real

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_KNOWLEDGE_JOB_CANCELLATION_REQUESTED,
    ERR_KNOWLEDGE_JOB_LEASE_MAX_ATTEMPTS_EXCEEDED,
    ERR_KNOWLEDGE_JOB_LEASE_UNAVAILABLE,
    ERR_KNOWLEDGE_JOB_RENEW_INTERVAL_INVALID,
    ERR_KNOWLEDGE_JOB_UNEXPECTED_FAILURE,
    ERR_KNOWLEDGE_ORGANIZATION_FAILED,
    ERR_VALUE_MUST_BE_POSITIVE,
    KNOWLEDGE_COLLECTION_CLEANUP_BATCH_LIMIT,
    KNOWLEDGE_COLLECTION_CLEANUP_INTERVAL_SECONDS,
    KNOWLEDGE_JOB_SYSTEM_CLEANUP_RETRY_DELAY_SECONDS,
    LOG_KNOWLEDGE_JOB_CANCELLED,
    LOG_KNOWLEDGE_JOB_DATABASE_OPERATION_FAILED,
    LOG_KNOWLEDGE_JOB_EXECUTION_FAILED,
    LOG_KNOWLEDGE_JOB_LEASE_LOST,
    LOG_KNOWLEDGE_JOB_LOOP_FAILED,
    LOG_KNOWLEDGE_JOB_STARTUP_RECOVERY_COMPLETED,
    LOG_KNOWLEDGE_JOB_STATE_UPDATE_FAILED,
    LOG_KNOWLEDGE_ORGANIZATION_COMPLETED,
    LOG_KNOWLEDGE_ORGANIZATION_STARTED,
    LOG_MANAGED_MEMORY_KB_MIGRATION_FAILED,
    LOG_MANAGED_MEMORY_KB_MIGRATION_RETRY,
    MANAGED_MEMORY_KB_MIGRATION_DEDUPE_PREFIX,
    MANAGED_MEMORY_KB_MIGRATION_RETRY_DELAY_SECONDS,
    NOTIFICATION_ERROR_RETRY_SECONDS,
    NOTIFICATION_RECONCILE_INTERVAL_SECONDS,
)
from app.core.crud.knowledge.base import knowledge_base_crud
from app.core.crud.knowledge.job import (
    KnowledgeJobRecoveryResult,
    is_system_cleanup_operation,
    knowledge_job_crud,
)
from app.core.i18n import t
from app.core.knowledge.organization_lifecycle import coordinate_organization_terminal
from app.core.knowledge_jobs.collection_cleanup import process_pending_collection_cleanups
from app.core.knowledge_jobs.executor import (
    KnowledgeJobCancelledError,
    KnowledgeJobDeterministicError,
    KnowledgeJobExecutionError,
    KnowledgeJobExecutionResult,
    KnowledgeJobExecutor,
    KnowledgeJobLeaseLostError,
    KnowledgeJobRetryableError,
    SessionFactory,
)
from app.core.knowledge_jobs.handlers import create_default_knowledge_job_executor
from app.core.knowledge_jobs.maintenance import submit_startup_knowledge_maintenance_jobs
from app.core.knowledge_jobs.migration import finalize_knowledge_migration_terminal_state
from app.core.log import get_logger
from app.core.notifications.inbox import NotificationInbox
from app.models.knowledge_base import KnowledgeJob, KnowledgeJobOperation, KnowledgeJobStatus
from app.providers.database import AsyncSessionLocal

logger = get_logger(__name__)

KNOWLEDGE_JOB_LEASE_SECONDS = 60
KNOWLEDGE_JOB_LEASE_RENEW_INTERVAL_SECONDS = 20
KNOWLEDGE_JOB_RECOVERY_INTERVAL_SECONDS = 10
KNOWLEDGE_JOB_MAX_CONCURRENCY = 4
KNOWLEDGE_JOB_RECOVERY_RETRY_DELAY_SECONDS = 1
KNOWLEDGE_JOB_SHUTDOWN_RETRY_DELAY_SECONDS = 1
KNOWLEDGE_JOB_RETRY_MAX_SECONDS = 300

_ORGANIZATION_PARENT_OPERATIONS = frozenset(
    {
        KnowledgeJobOperation.AUTO_ORGANIZE,
        KnowledgeJobOperation.MANUAL_ORGANIZE,
    }
)
_TERMINAL_KNOWLEDGE_JOB_STATUSES = frozenset(
    {
        KnowledgeJobStatus.SUCCEEDED,
        KnowledgeJobStatus.FAILED,
        KnowledgeJobStatus.CANCELLED,
    }
)
_FAILED_KNOWLEDGE_JOB_STATUSES = frozenset(
    {
        KnowledgeJobStatus.FAILED,
        KnowledgeJobStatus.CANCELLED,
    }
)


def retry_delay_seconds(attempt_count: int) -> int:
    """按尝试次数计算有上限的重试等待。"""

    if attempt_count <= 1:
        return 1
    if attempt_count >= 10:
        return KNOWLEDGE_JOB_RETRY_MAX_SECONDS
    return min(KNOWLEDGE_JOB_RETRY_MAX_SECONDS, 2 ** (attempt_count - 1))


def _is_managed_memory_embedding_migration(job: KnowledgeJob) -> bool:
    """识别随记忆配置变更的托管知识迁移。"""

    return job.operation == KnowledgeJobOperation.EMBEDDING_MIGRATION and job.dedupe_key.startswith(f"{MANAGED_MEMORY_KB_MIGRATION_DEDUPE_PREFIX}:")


def _is_organization_parent_job(job: KnowledgeJob) -> bool:
    """识别自动或手动整理父作业。"""

    return job.operation in _ORGANIZATION_PARENT_OPERATIONS


def _organization_result_count(result: dict | None, field: str) -> int:
    """读取有效整理结果计数。"""

    if not isinstance(result, dict):
        return 0
    value = result.get(field)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


async def _organization_knowledge_base_name(session_factory: SessionFactory, job: KnowledgeJob) -> str:
    """按归属读取知识库显示名称并以编号补齐日志标识。"""

    try:
        async with session_factory() as db:
            knowledge_base = await knowledge_base_crud.get(db, job.knowledge_base_id)
        if knowledge_base is not None and knowledge_base.uid == job.uid:
            return knowledge_base.name
    except Exception:
        pass
    return f"#{job.knowledge_base_id}"


async def _log_organization_started(session_factory: SessionFactory, job: KnowledgeJob) -> None:
    """记录整理作业启动信息。"""

    if not _is_organization_parent_job(job) or job.id is None:
        return
    knowledge_base_name = await _organization_knowledge_base_name(session_factory, job)
    operation = job.operation.value if hasattr(job.operation, "value") else str(job.operation)
    logger.bind(
        uid=job.uid,
        knowledge_base_id=job.knowledge_base_id,
        knowledge_base_name=knowledge_base_name,
        job_id=job.id,
        operation=operation,
    ).info(
        t(
            LOG_KNOWLEDGE_ORGANIZATION_STARTED,
            knowledge_base_name=knowledge_base_name,
            knowledge_base_id=job.knowledge_base_id,
            job_id=job.id,
            operation=operation,
        )
    )


async def _log_organization_completed(session_factory: SessionFactory, job: KnowledgeJob, result: dict | None) -> None:
    """记录整理动作与已提交发布作业统计。"""

    if not _is_organization_parent_job(job) or job.id is None:
        return
    knowledge_base_name = await _organization_knowledge_base_name(session_factory, job)
    mutation_job_ids = result.get("mutation_job_ids") if isinstance(result, dict) else None
    mutation_job_count = len(mutation_job_ids) if isinstance(mutation_job_ids, list) else 0
    counts = {
        "keep_count": _organization_result_count(result, "keep_count"),
        "update_count": _organization_result_count(result, "update_count"),
        "merge_count": _organization_result_count(result, "merge_count"),
        "conflict_count": _organization_result_count(result, "conflict_count"),
    }
    logger.bind(
        uid=job.uid,
        knowledge_base_id=job.knowledge_base_id,
        knowledge_base_name=knowledge_base_name,
        job_id=job.id,
        mutation_job_count=mutation_job_count,
        **counts,
    ).info(
        t(
            LOG_KNOWLEDGE_ORGANIZATION_COMPLETED,
            knowledge_base_name=knowledge_base_name,
            knowledge_base_id=job.knowledge_base_id,
            job_id=job.id,
            mutation_job_count=mutation_job_count,
            **counts,
        )
    )


def _retry_delay_seconds_for_job(job: KnowledgeJob) -> int:
    """按作业类型选择重试间隔。"""

    if _is_managed_memory_embedding_migration(job):
        return MANAGED_MEMORY_KB_MIGRATION_RETRY_DELAY_SECONDS
    return retry_delay_seconds(job.attempt_count)


def _log_managed_memory_migration_retry(job: KnowledgeJob) -> None:
    """记录托管知识迁移重试安排。"""

    if not _is_managed_memory_embedding_migration(job):
        return
    logger.bind(
        job_id=job.id,
        knowledge_base_id=job.knowledge_base_id,
        attempt=job.attempt_count,
        max_attempts=job.max_attempts,
    ).warning(
        t(
            LOG_MANAGED_MEMORY_KB_MIGRATION_RETRY,
            attempt=job.attempt_count,
            max_attempts=job.max_attempts,
        )
    )


def _log_managed_memory_migration_failed(job: KnowledgeJob) -> None:
    """记录托管知识迁移尝试结束信息。"""

    if not _is_managed_memory_embedding_migration(job):
        return
    logger.bind(
        job_id=job.id,
        knowledge_base_id=job.knowledge_base_id,
        attempt=job.attempt_count,
        max_attempts=job.max_attempts,
    ).error(
        t(
            LOG_MANAGED_MEMORY_KB_MIGRATION_FAILED,
            attempt=job.attempt_count,
            max_attempts=job.max_attempts,
        )
    )


def _positive_number(value: Real, *, field: str) -> Real:
    """校验有限正数运行参数。"""

    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field=field))
    return value


def _positive_integer(value: int, *, field: str) -> int:
    """校验正整数并发参数。"""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field=field))
    return value


@dataclass(slots=True)
class _RunningJob:
    uid: str
    worker_id: str
    task: asyncio.Task[None]
    waiting_for_children: bool = False


class KnowledgeJobConsumer:
    __slots__ = (
        "_executor",
        "_session_factory",
        "_poll_interval_seconds",
        "_lease_seconds",
        "_renew_interval_seconds",
        "_recovery_interval_seconds",
        "_max_concurrency",
        "_recovery_retry_delay_seconds",
        "_shutdown_retry_delay_seconds",
        "_stop_event",
        "_task",
        "_running",
        "_last_recovery_at",
        "_last_lease_renewal_at",
        "_last_collection_cleanup_at",
        "_startup_maintenance_submitted",
        "_collection_cleanup_interval_seconds",
        "_inbox",
        "_next_available_at",
        "_child_inboxes",
    )

    def __init__(
        self,
        executor: KnowledgeJobExecutor,
        session_factory: SessionFactory = AsyncSessionLocal,
        *,
        poll_interval_seconds: Real = NOTIFICATION_RECONCILE_INTERVAL_SECONDS,
        lease_seconds: Real = KNOWLEDGE_JOB_LEASE_SECONDS,
        renew_interval_seconds: Real = KNOWLEDGE_JOB_LEASE_RENEW_INTERVAL_SECONDS,
        recovery_interval_seconds: Real = KNOWLEDGE_JOB_RECOVERY_INTERVAL_SECONDS,
        max_concurrency: int = KNOWLEDGE_JOB_MAX_CONCURRENCY,
        recovery_retry_delay_seconds: Real = KNOWLEDGE_JOB_RECOVERY_RETRY_DELAY_SECONDS,
        shutdown_retry_delay_seconds: Real = KNOWLEDGE_JOB_SHUTDOWN_RETRY_DELAY_SECONDS,
        collection_cleanup_interval_seconds: Real = KNOWLEDGE_COLLECTION_CLEANUP_INTERVAL_SECONDS,
    ) -> None:
        """校验消费参数并初始化通知、并发和定时维护状态。"""

        self._poll_interval_seconds = _positive_number(poll_interval_seconds, field="poll_interval_seconds")
        self._lease_seconds = _positive_number(lease_seconds, field="lease_seconds")
        self._renew_interval_seconds = _positive_number(renew_interval_seconds, field="renew_interval_seconds")
        self._recovery_interval_seconds = _positive_number(recovery_interval_seconds, field="recovery_interval_seconds")
        self._max_concurrency = _positive_integer(max_concurrency, field="max_concurrency")
        self._recovery_retry_delay_seconds = _positive_number(recovery_retry_delay_seconds, field="recovery_retry_delay_seconds")
        self._shutdown_retry_delay_seconds = _positive_number(shutdown_retry_delay_seconds, field="shutdown_retry_delay_seconds")
        self._collection_cleanup_interval_seconds = _positive_number(collection_cleanup_interval_seconds, field="collection_cleanup_interval_seconds")
        if self._renew_interval_seconds >= self._lease_seconds:
            raise ValueError(t(ERR_KNOWLEDGE_JOB_RENEW_INTERVAL_INVALID))
        self._executor = executor
        self._session_factory = session_factory
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._running: dict[int, _RunningJob] = {}
        self._last_recovery_at = 0.0
        self._last_lease_renewal_at = 0.0
        self._last_collection_cleanup_at = 0.0
        self._startup_maintenance_submitted = False
        self._inbox = NotificationInbox()
        self._next_available_at = inf
        self._child_inboxes: dict[int, NotificationInbox] = {}

    def start(self, *, inbox: NotificationInbox | None = None) -> asyncio.Task[None]:
        """创建或复用消费循环并接入通知收件箱。"""

        if self._task is not None and not self._task.done():
            return self._task
        self._stop_event.clear()
        if inbox is None:
            self._inbox = NotificationInbox()
        else:
            self._inbox = inbox
        self._inbox.wake()
        self._next_available_at = inf
        self._last_recovery_at = 0.0
        self._last_lease_renewal_at = 0.0
        self._last_collection_cleanup_at = 0.0
        self._startup_maintenance_submitted = False
        self._task = asyncio.create_task(self._run())
        return self._task

    async def stop(self) -> None:
        """停止消费与执行任务并释放本地跟踪状态。"""

        self._stop_event.set()
        self._inbox.wake()
        self._wake_child_inboxes()
        loop_task = self._task
        if loop_task is not None and not loop_task.done():
            loop_task.cancel()
        running_tasks = [entry.task for entry in self._running.values() if not entry.task.done()]
        for task in running_tasks:
            task.cancel()
        tasks = [task for task in (loop_task, *running_tasks) if task is not None]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._running.clear()
        self._child_inboxes.clear()
        self._task = None

    async def _run(self) -> None:
        """按通知和最近到期时间协调领取、续期、恢复及清理。"""

        loop = asyncio.get_running_loop()
        try:
            startup_recovery = await self._recover_expired()
            if startup_recovery is not None:
                self._last_recovery_at = loop.time()
                logger.info(
                    t(
                        LOG_KNOWLEDGE_JOB_STARTUP_RECOVERY_COMPLETED,
                        retried=startup_recovery.retried,
                        failed=startup_recovery.failed,
                        cancelled=startup_recovery.cancelled,
                    )
                )
            else:
                self._last_recovery_at = loop.time() - self._recovery_interval_seconds
            self._startup_maintenance_submitted = await self._submit_startup_maintenance_jobs()
            next_startup_maintenance_attempt_at = inf
            if not self._startup_maintenance_submitted:
                next_startup_maintenance_attempt_at = loop.time() + NOTIFICATION_ERROR_RETRY_SECONDS
            await self._process_orphan_collection_cleanups()
            self._last_collection_cleanup_at = loop.time()
            while not self._stop_event.is_set():
                try:
                    now = loop.time()
                    batch = self._inbox.take()
                    if batch.full_scan or batch.notifications:
                        self._wake_child_inboxes()
                    if now - self._last_recovery_at >= self._recovery_interval_seconds:
                        await self._recover_expired()
                        self._last_recovery_at = now
                    if now - self._last_lease_renewal_at >= self._renew_interval_seconds:
                        await self._renew_running()
                        self._last_lease_renewal_at = now
                    if not self._startup_maintenance_submitted and now >= next_startup_maintenance_attempt_at:
                        self._startup_maintenance_submitted = await self._submit_startup_maintenance_jobs()
                        retry_at = loop.time() + NOTIFICATION_ERROR_RETRY_SECONDS
                        next_startup_maintenance_attempt_at = inf if self._startup_maintenance_submitted else retry_at
                    if now - self._last_collection_cleanup_at >= self._collection_cleanup_interval_seconds:
                        await self._process_orphan_collection_cleanups()
                        self._last_collection_cleanup_at = now
                    await self._claim_available()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.bind(error_type=type(exc).__name__).error(t(LOG_KNOWLEDGE_JOB_LOOP_FAILED))
                    self._inbox.wake()
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=float(NOTIFICATION_ERROR_RETRY_SECONDS))
                    except TimeoutError:
                        pass
                    continue

                now = loop.time()
                deadlines = [float(self._poll_interval_seconds)]
                recovery_deadline = self._last_recovery_at + self._recovery_interval_seconds
                deadlines.append(max(0.0, recovery_deadline - now))
                if self._running:
                    lease_renewal_deadline = self._last_lease_renewal_at + self._renew_interval_seconds
                    deadlines.append(max(0.0, lease_renewal_deadline - now))
                collection_cleanup_deadline = self._last_collection_cleanup_at + self._collection_cleanup_interval_seconds
                deadlines.append(max(0.0, collection_cleanup_deadline - now))
                deadlines.append(max(0.0, self._next_available_at - now))
                if not self._startup_maintenance_submitted:
                    deadlines.append(max(0.0, next_startup_maintenance_attempt_at - now))
                timeout = min(deadlines)
                await self._inbox.wait(timeout)
        except asyncio.CancelledError:
            return

    async def _submit_startup_maintenance_jobs(self) -> bool:
        """按执行器启用范围提交启动维护任务。"""

        if KnowledgeJobOperation.KNOWLEDGE_MAINTENANCE not in self._executor.enabled_operations:
            return True
        try:
            async with self._session_factory() as db:
                await submit_startup_knowledge_maintenance_jobs(db)
                await db.commit()
            return True
        except Exception as exc:
            logger.bind(error_type=type(exc).__name__).error(t(LOG_KNOWLEDGE_JOB_DATABASE_OPERATION_FAILED))
            return False

    async def _process_orphan_collection_cleanups(self) -> None:
        """批量处理知识库集合待清理记录。"""

        try:
            async with self._session_factory() as db:
                await process_pending_collection_cleanups(
                    db,
                    limit=KNOWLEDGE_COLLECTION_CLEANUP_BATCH_LIMIT,
                )
        except Exception as exc:
            logger.bind(error_type=type(exc).__name__).error(t(LOG_KNOWLEDGE_JOB_DATABASE_OPERATION_FAILED))

    async def _recover_expired(self) -> KnowledgeJobRecoveryResult | None:
        """恢复过期作业并同步整理与迁移结束记录。"""

        try:
            async with self._session_factory() as db:
                recovery = await knowledge_job_crud.recover_expired(
                    db,
                    delay_seconds=int(self._recovery_retry_delay_seconds),
                    system_cleanup_delay_seconds=KNOWLEDGE_JOB_SYSTEM_CLEANUP_RETRY_DELAY_SECONDS,
                    max_attempts_error=t(ERR_KNOWLEDGE_JOB_LEASE_MAX_ATTEMPTS_EXCEEDED),
                    commit=False,
                )
                for terminal in recovery.terminal_jobs:
                    if terminal.job.id is None:
                        continue
                    await coordinate_organization_terminal(
                        db,
                        uid=terminal.job.uid,
                        job_id=terminal.job.id,
                        error=terminal.error,
                        commit=False,
                    )
                    current = await knowledge_job_crud.get_by_id(
                        db,
                        uid=terminal.job.uid,
                        job_id=terminal.job.id,
                    )
                    if current is None:
                        continue
                    await finalize_knowledge_migration_terminal_state(
                        db,
                        job=current,
                        error=terminal.error,
                    )
                await db.commit()
            return recovery
        except Exception as exc:
            logger.bind(error_type=type(exc).__name__).error(t(LOG_KNOWLEDGE_JOB_DATABASE_OPERATION_FAILED))
            return None

    async def _renew_running(self) -> None:
        """为正在执行的作业续期并按持有资格协调执行任务。"""

        for job_id, entry in list(self._running.items()):
            if entry.task.done():
                self._running.pop(job_id, None)
                continue
            try:
                async with self._session_factory() as db:
                    renewed = await knowledge_job_crud.renew_lease(
                        db,
                        uid=entry.uid,
                        job_id=job_id,
                        owner=entry.worker_id,
                        lease_seconds=int(self._lease_seconds),
                    )
            except Exception as exc:
                logger.bind(job_id=job_id, error_type=type(exc).__name__).error(t(LOG_KNOWLEDGE_JOB_DATABASE_OPERATION_FAILED))
                entry.task.cancel()
                continue
            if not renewed:
                entry.task.cancel()

    async def _claim_candidates(self, candidates: list[KnowledgeJob], capacity: int) -> int:
        """在可用容量内领取候选并登记执行任务与完成回调。"""

        claimed_count = 0
        for candidate in candidates:
            if claimed_count >= capacity:
                break
            if candidate.id is None or candidate.id in self._running:
                continue
            worker_id = uuid.uuid4().hex
            async with self._session_factory() as db:
                claimed = await knowledge_job_crud.try_claim(
                    db,
                    uid=candidate.uid,
                    job_id=candidate.id,
                    owner=worker_id,
                    lease_seconds=int(self._lease_seconds),
                    enabled_operations=self._executor.enabled_operations,
                )
            if claimed is None:
                continue
            task = asyncio.create_task(self._execute(claimed, worker_id))
            self._running[candidate.id] = _RunningJob(uid=candidate.uid, worker_id=worker_id, task=task)
            task.add_done_callback(partial(self._on_task_done, candidate.id))
            claimed_count += 1
        return claimed_count

    def _on_task_done(self, job_id: int, task: asyncio.Task[None]) -> None:
        """移除已结束的执行跟踪并唤醒消费与子作业等待。"""

        entry = self._running.get(job_id)
        if entry is not None and entry.task is task:
            self._running.pop(job_id, None)
        self._inbox.wake()
        self._wake_child_inboxes()

    def _wake_child_inboxes(self) -> None:
        """唤醒所有整理子作业等待入口。"""

        for inbox in tuple(self._child_inboxes.values()):
            inbox.wake()

    async def _get_next_available_at(self, db: AsyncSession, *, parent_job_ids: set[int] | None = None) -> float:
        """计算启用作业或指定父作业子任务的最近可执行时刻。"""

        delay = await knowledge_job_crud.get_next_available_delay(
            db,
            enabled_operations=self._executor.enabled_operations,
            parent_job_ids=parent_job_ids,
        )
        if delay is None:
            return inf
        return asyncio.get_running_loop().time() + max(0.0, delay)

    async def _claim_available(self) -> None:
        """按普通容量和整理依赖容量领取到期作业。"""

        self._next_available_at = inf
        if not self._executor.enabled_operations:
            return

        normal_capacity = max(0, self._max_concurrency - len(self._running))
        if normal_capacity > 0:
            async with self._session_factory() as db:
                # 先保留到期唤醒，再读取候选。
                next_available_at = await self._get_next_available_at(db)
                candidates = await knowledge_job_crud.list_claimable_for_worker(
                    db,
                    enabled_operations=self._executor.enabled_operations,
                    limit=max(normal_capacity * 2, normal_capacity),
                )
            self._next_available_at = min(self._next_available_at, next_available_at)
            await self._claim_candidates(candidates, normal_capacity)

        waiting_parent_ids = {job_id for job_id, entry in self._running.items() if entry.waiting_for_children and not entry.task.done()}
        if not waiting_parent_ids:
            return

        active_execution_count = sum(1 for entry in self._running.values() if not entry.task.done() and not entry.waiting_for_children)
        dependent_capacity = self._max_concurrency - active_execution_count
        if dependent_capacity <= 0:
            return
        async with self._session_factory() as db:
            next_available_at = await self._get_next_available_at(db, parent_job_ids=waiting_parent_ids)
            candidates = await knowledge_job_crud.list_claimable_for_worker(
                db,
                enabled_operations=self._executor.enabled_operations,
                parent_job_ids=waiting_parent_ids,
                limit=max(dependent_capacity * 2, dependent_capacity),
            )
        self._next_available_at = min(self._next_available_at, next_available_at)
        await self._claim_candidates(candidates, dependent_capacity)

    def _set_waiting_for_children(self, job_id: int, worker_id: str, waiting: bool) -> None:
        """更新父作业等待标志并唤醒领取循环。"""

        entry = self._running.get(job_id)
        if entry is not None and entry.worker_id == worker_id:
            entry.waiting_for_children = waiting
            self._inbox.wake()

    async def _execute(self, job: KnowledgeJob, worker_id: str) -> None:
        """执行已领取作业并协调结果保存、子作业等待、后续整理及重试。"""

        if job.id is None:
            return
        try:
            await _log_organization_started(self._session_factory, job)
            execution = await self._executor.execute_claimed(job, worker_id)
            if execution.finalized:
                await self._submit_auto_organization_after_publication(job)
                return
            if execution.wait_for_children and _is_organization_parent_job(job):
                self._set_waiting_for_children(job.id, worker_id, True)
                try:
                    await self._wait_for_organization_children(job, worker_id, execution)
                finally:
                    self._set_waiting_for_children(job.id, worker_id, False)
                return
            async with self._session_factory() as db:
                changed = await knowledge_job_crud.mark_succeeded(
                    db,
                    uid=job.uid,
                    job_id=job.id,
                    owner=worker_id,
                    result=execution.result,
                    commit=False,
                )
                if changed:
                    await coordinate_organization_terminal(
                        db,
                        uid=job.uid,
                        job_id=job.id,
                        commit=False,
                    )
                await db.commit()
            if not changed:
                logger.bind(job_id=job.id, operation=str(job.operation)).warning(t(LOG_KNOWLEDGE_JOB_STATE_UPDATE_FAILED))
            else:
                await _log_organization_completed(self._session_factory, job, execution.result)
                await self._submit_auto_organization_after_publication(job)
        except asyncio.CancelledError:
            await self._release_for_shutdown(job, worker_id)
            raise
        except KnowledgeJobLeaseLostError:
            logger.bind(job_id=job.id, operation=str(job.operation)).warning(t(LOG_KNOWLEDGE_JOB_LEASE_LOST))
        except KnowledgeJobCancelledError as exc:
            await self._mark_cancelled(job, worker_id, exc.safe_message)
        except KnowledgeJobDeterministicError as exc:
            await self._mark_failed(job, worker_id, exc.safe_message, exc.result)
        except KnowledgeJobRetryableError as exc:
            await self._retry_or_fail(job, worker_id, exc.safe_message, exc.result)
        except KnowledgeJobExecutionError as exc:
            await self._retry_or_fail(job, worker_id, exc.safe_message, exc.result)
        except Exception as exc:
            logger.bind(job_id=job.id, operation=str(job.operation), error_type=type(exc).__name__).error(t(LOG_KNOWLEDGE_JOB_EXECUTION_FAILED))
            await self._retry_or_fail(job, worker_id, t(ERR_KNOWLEDGE_JOB_UNEXPECTED_FAILURE), None)

    async def _wait_for_organization_children(
        self,
        job: KnowledgeJob,
        worker_id: str,
        execution: KnowledgeJobExecutionResult,
    ) -> None:
        """为整理父作业登记专属通知收件箱并等待子作业。"""

        if job.id is None:
            return
        inbox = NotificationInbox()
        self._child_inboxes[job.id] = inbox
        try:
            await self._wait_for_organization_children_loop(job, worker_id, execution, inbox)
        finally:
            if self._child_inboxes.get(job.id) is inbox:
                self._child_inboxes.pop(job.id, None)

    async def _wait_for_organization_children_loop(
        self,
        job: KnowledgeJob,
        worker_id: str,
        execution: KnowledgeJobExecutionResult,
        inbox: NotificationInbox,
    ) -> None:
        """按通知复核租约、取消和子作业结果，更新整理父作业结束状态。"""

        while True:
            inbox.take()
            completed_successfully = False
            async with self._session_factory() as db:
                active_claim = await knowledge_job_crud.get_active_claim(
                    db,
                    uid=job.uid,
                    job_id=job.id,
                    owner=worker_id,
                )
                children = await knowledge_job_crud.list_children(
                    db,
                    uid=job.uid,
                    parent_job_id=job.id,
                )
                if active_claim is None:
                    raise KnowledgeJobLeaseLostError(t(ERR_KNOWLEDGE_JOB_LEASE_UNAVAILABLE))

                changed: bool | None = None
                error: str | None = None
                failed_children = [child for child in children if child.status in _FAILED_KNOWLEDGE_JOB_STATUSES]
                for child in failed_children:
                    if child.error:
                        error = child.error
                        break

                if active_claim.cancel_requested_at is not None:
                    error = t(ERR_KNOWLEDGE_JOB_CANCELLATION_REQUESTED)
                    changed = await knowledge_job_crud.mark_cancelled(
                        db,
                        uid=job.uid,
                        job_id=job.id,
                        owner=worker_id,
                        error=error,
                        commit=False,
                    )
                elif not children or failed_children:
                    error = error or t(ERR_KNOWLEDGE_ORGANIZATION_FAILED)
                    changed = await knowledge_job_crud.mark_failed(
                        db,
                        uid=job.uid,
                        job_id=job.id,
                        owner=worker_id,
                        error=error,
                        commit=False,
                    )
                elif all(child.status in _TERMINAL_KNOWLEDGE_JOB_STATUSES for child in children):
                    changed = await knowledge_job_crud.mark_succeeded(
                        db,
                        uid=job.uid,
                        job_id=job.id,
                        owner=worker_id,
                        result=execution.result,
                        commit=False,
                    )
                    completed_successfully = changed

                if changed:
                    await coordinate_organization_terminal(
                        db,
                        uid=job.uid,
                        job_id=job.id,
                        error=error,
                        commit=False,
                    )
                if changed is not None:
                    await db.commit()

            if changed is None:
                await inbox.wait(float(self._poll_interval_seconds))
                continue
            if not changed:
                logger.bind(job_id=job.id, operation=str(job.operation)).warning(t(LOG_KNOWLEDGE_JOB_STATE_UPDATE_FAILED))
            elif completed_successfully:
                await _log_organization_completed(self._session_factory, job, execution.result)
            return

    async def _submit_auto_organization_after_publication(self, job: KnowledgeJob) -> None:
        """在独立知识发布后检查并提交自动整理。"""

        if (
            job.operation
            not in {
                KnowledgeJobOperation.MANAGED_CREATE,
                KnowledgeJobOperation.MANAGED_UPDATE,
            }
            or job.parent_job_id is not None
        ):
            return
        try:
            from app.core.knowledge.organization_run import submit_auto_knowledge_organization

            async with self._session_factory() as db:
                await submit_auto_knowledge_organization(
                    db,
                    uid=job.uid,
                    knowledge_base_id=job.knowledge_base_id,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.bind(
                job_id=job.id,
                knowledge_base_id=job.knowledge_base_id,
                error_type=type(exc).__name__,
            ).error(t(LOG_KNOWLEDGE_JOB_DATABASE_OPERATION_FAILED))

    async def _retry_or_fail(self, job: KnowledgeJob, worker_id: str, safe_message: str, result: dict | None) -> None:
        """按作业类型与尝试次数安排重试或结束，并同步整理及迁移状态。"""

        if job.id is None:
            return
        try:
            if _is_organization_parent_job(job):
                await self._mark_failed(job, worker_id, safe_message, result)
                return
            log_managed_retry = False
            log_managed_failure = False
            async with self._session_factory() as db:
                if is_system_cleanup_operation(job.operation):
                    changed = await knowledge_job_crud.release_for_retry(
                        db,
                        uid=job.uid,
                        job_id=job.id,
                        owner=worker_id,
                        error=safe_message,
                        delay_seconds=KNOWLEDGE_JOB_SYSTEM_CLEANUP_RETRY_DELAY_SECONDS,
                        commit=False,
                    )
                elif job.attempt_count >= job.max_attempts:
                    changed = await knowledge_job_crud.mark_failed(
                        db,
                        uid=job.uid,
                        job_id=job.id,
                        owner=worker_id,
                        error=safe_message,
                        result=result,
                        commit=False,
                    )
                    if changed:
                        await coordinate_organization_terminal(
                            db,
                            uid=job.uid,
                            job_id=job.id,
                            error=safe_message,
                            commit=False,
                        )
                        current = await knowledge_job_crud.get_by_id(db, uid=job.uid, job_id=job.id)
                        if current is not None:
                            await finalize_knowledge_migration_terminal_state(
                                db,
                                job=current,
                                error=safe_message,
                            )
                    log_managed_failure = changed and _is_managed_memory_embedding_migration(job)
                else:
                    changed = await knowledge_job_crud.release_for_retry(
                        db,
                        uid=job.uid,
                        job_id=job.id,
                        owner=worker_id,
                        error=safe_message,
                        delay_seconds=_retry_delay_seconds_for_job(job),
                        commit=False,
                    )
                    log_managed_retry = changed and _is_managed_memory_embedding_migration(job)
                await db.commit()
            if log_managed_failure:
                _log_managed_memory_migration_failed(job)
            elif log_managed_retry:
                _log_managed_memory_migration_retry(job)
            if not changed:
                logger.bind(job_id=job.id, operation=str(job.operation)).warning(t(LOG_KNOWLEDGE_JOB_STATE_UPDATE_FAILED))
        except Exception as exc:
            logger.bind(job_id=job.id, error_type=type(exc).__name__).error(t(LOG_KNOWLEDGE_JOB_DATABASE_OPERATION_FAILED))

    async def _mark_failed(self, job: KnowledgeJob, worker_id: str, safe_message: str, result: dict | None) -> None:
        """保存作业执行反馈并协调整理和迁移结束。"""

        if job.id is None:
            return
        try:
            log_managed_failure = False
            async with self._session_factory() as db:
                changed = await knowledge_job_crud.mark_failed(
                    db,
                    uid=job.uid,
                    job_id=job.id,
                    owner=worker_id,
                    error=safe_message,
                    result=result,
                    commit=False,
                )
                if changed:
                    await coordinate_organization_terminal(
                        db,
                        uid=job.uid,
                        job_id=job.id,
                        error=safe_message,
                        commit=False,
                    )
                    current = await knowledge_job_crud.get_by_id(db, uid=job.uid, job_id=job.id)
                    if current is not None:
                        await finalize_knowledge_migration_terminal_state(
                            db,
                            job=current,
                            error=safe_message,
                        )
                    log_managed_failure = _is_managed_memory_embedding_migration(job)
                await db.commit()
            if log_managed_failure:
                _log_managed_memory_migration_failed(job)
            if not changed:
                logger.bind(job_id=job.id, operation=str(job.operation)).warning(t(LOG_KNOWLEDGE_JOB_STATE_UPDATE_FAILED))
        except Exception as exc:
            logger.bind(job_id=job.id, error_type=type(exc).__name__).error(t(LOG_KNOWLEDGE_JOB_DATABASE_OPERATION_FAILED))

    async def _mark_cancelled(self, job: KnowledgeJob, worker_id: str, safe_message: str) -> None:
        """保存作业取消结果并协调关联状态。"""

        if job.id is None:
            return
        try:
            async with self._session_factory() as db:
                changed = await knowledge_job_crud.mark_cancelled(
                    db,
                    uid=job.uid,
                    job_id=job.id,
                    owner=worker_id,
                    error=safe_message,
                    commit=False,
                )
                if changed:
                    await coordinate_organization_terminal(
                        db,
                        uid=job.uid,
                        job_id=job.id,
                        error=safe_message,
                        commit=False,
                    )
                    current = await knowledge_job_crud.get_by_id(db, uid=job.uid, job_id=job.id)
                    if current is not None:
                        await finalize_knowledge_migration_terminal_state(
                            db,
                            job=current,
                            error=safe_message,
                        )
                await db.commit()
            if changed:
                logger.bind(job_id=job.id, operation=str(job.operation)).info(t(LOG_KNOWLEDGE_JOB_CANCELLED))
        except Exception as exc:
            logger.bind(job_id=job.id, error_type=type(exc).__name__).error(t(LOG_KNOWLEDGE_JOB_DATABASE_OPERATION_FAILED))

    async def _release_for_shutdown(self, job: KnowledgeJob, worker_id: str) -> None:
        """在停止进程时释放作业占用并同步必要结束记录。"""

        if job.id is None:
            return
        try:
            async with self._session_factory() as db:
                changed = await knowledge_job_crud.release_claim_for_shutdown(
                    db,
                    uid=job.uid,
                    job_id=job.id,
                    owner=worker_id,
                    delay_seconds=int(self._shutdown_retry_delay_seconds),
                    max_attempts_error=t(ERR_KNOWLEDGE_JOB_LEASE_MAX_ATTEMPTS_EXCEEDED),
                    commit=False,
                )
                if changed:
                    current = await knowledge_job_crud.get_by_id(db, uid=job.uid, job_id=job.id)
                    if current is not None:
                        if current.status in _TERMINAL_KNOWLEDGE_JOB_STATUSES:
                            await coordinate_organization_terminal(
                                db,
                                uid=job.uid,
                                job_id=job.id,
                                error=current.error,
                                commit=False,
                            )
                        await finalize_knowledge_migration_terminal_state(
                            db,
                            job=current,
                            error=current.error,
                        )
                await db.commit()
        except Exception as exc:
            logger.bind(job_id=job.id, error_type=type(exc).__name__).error(t(LOG_KNOWLEDGE_JOB_DATABASE_OPERATION_FAILED))


def create_knowledge_job_consumer(*, session_factory: SessionFactory = AsyncSessionLocal) -> KnowledgeJobConsumer:
    """组装默认执行器与知识作业消费者。"""

    executor = create_default_knowledge_job_executor(session_factory=session_factory)
    return KnowledgeJobConsumer(executor, session_factory=session_factory)


__all__ = ["KnowledgeJobConsumer", "create_knowledge_job_consumer", "retry_delay_seconds"]
