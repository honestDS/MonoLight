"""
依据通知和定时检查领取终端会话，维护 Worker 租约与会话运行任务，并协调待恢复资源和空闲会话清理。
"""

import asyncio
import uuid
from datetime import timedelta

from app.core.constants import (
    ERR_TERMINAL_PTY_CLOSED,
    ERR_TERMINAL_SESSION_LEASE_LOST,
    ERR_TERMINAL_WORKER_STOPPED,
    NOTIFICATION_ERROR_RETRY_SECONDS,
    NOTIFICATION_RECONCILE_INTERVAL_SECONDS,
    TERMINAL_SESSION_IDLE_CLEANUP_INTERVAL_SECONDS,
    TERMINAL_SESSION_IDLE_TIMEOUT_SECONDS,
)
from app.core.crud.terminal.session import (
    terminal_session_crud,
)
from app.core.i18n import t
from app.core.notifications.inbox import NotificationBatch, NotificationInbox
from app.core.notifications.protocol import NotificationTopic
from app.core.terminal.recovery import cleanup_terminal_process_identity
from app.core.terminal.schemas import (
    TerminalSessionStatus,
)
from app.core.utils.time import get_local_time
from app.models.terminal_session import TerminalSession
from app.providers.database import AsyncSessionLocal

from .audit_lifecycle import (
    _update_terminal_confirmation_status,
    cleanup_terminal_session,
    finalize_terminal_session_audit,
)
from .manager_common import (
    TERMINAL_FINAL_CLAIM_CLEANUP_INTERVAL_SECONDS,
    TERMINAL_SESSION_LEASE_RENEW_INTERVAL_SECONDS,
    TERMINAL_SESSION_LEASE_SECONDS,
    logger,
)
from .session_runtime import _TerminalSessionRuntime
from .session_runtime_common import (
    _terminal_output_buffer,
    _TerminalLeaseLost,
)

__all__ = [
    "TerminalWorkerCoordinator",
]


class TerminalWorkerCoordinator:
    def __init__(self) -> None:
        """初始化 Worker 身份、通知收件箱与会话运行跟踪状态。"""
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._worker_id = uuid.uuid4().hex
        self._owned_session_ids: set[str] = set()
        self._runtime_tasks: dict[str, asyncio.Task[None]] = {}
        self._runtimes: dict[str, _TerminalSessionRuntime] = {}
        self._last_lease_renewal_at = 0.0
        self._last_final_claim_cleanup_at = 0.0
        self._last_idle_cleanup_at = 0.0
        self._idle_cleanup_task: asyncio.Task[None] | None = None
        self._inbox = NotificationInbox()

    @property
    def worker_id(self) -> str:
        """返回当前协调器的 Worker 身份。"""
        return self._worker_id

    def start(self, *, inbox: NotificationInbox | None = None) -> None:
        """接入通知收件箱并启动会话协调循环。"""
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._inbox = inbox if inbox is not None else NotificationInbox()
        self._inbox.wake()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        """发出停止请求并等待协调循环与托管会话收尾。"""
        self._stop_event.set()
        self._inbox.wake()
        task = self._task
        if task is None:
            await self._shutdown_runtimes()
            return
        try:
            await task
        finally:
            self._task = None

    async def _run(self) -> None:
        """协调通知分发、会话领取、租约续期及周期清理。"""
        loop = asyncio.get_running_loop()
        self._last_lease_renewal_at = loop.time()
        next_reconcile_at = 0.0
        retry_full_scan = False
        claim_pending = False
        try:
            while not self._stop_event.is_set():
                try:
                    now = loop.time()
                    batch = self._inbox.take()
                    full_scan = retry_full_scan or batch.full_scan or now >= next_reconcile_at
                    retry_full_scan = False
                    should_claim = False
                    if not full_scan:
                        full_scan, should_claim = self._dispatch_notification_batch(batch)
                    if full_scan:
                        next_reconcile_at = now + NOTIFICATION_RECONCILE_INTERVAL_SECONDS
                        self._wake_managed_runtimes()
                    if full_scan or should_claim or claim_pending:
                        claim_pending = await self._claim_next_session()

                    now = loop.time()
                    await self._renew_leases_if_due(now)
                    await self._run_periodic_maintenance(now)
                    if claim_pending:
                        continue
                    await self._inbox.wait(self._next_wait_seconds(next_reconcile_at))
                except asyncio.CancelledError:
                    raise
                except Exception:
                    retry_full_scan = True
                    logger.exception("Terminal worker coordinator loop failed")
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=NOTIFICATION_ERROR_RETRY_SECONDS)
                    except TimeoutError:
                        pass
                    continue
        finally:
            idle_cleanup_task = self._idle_cleanup_task
            self._idle_cleanup_task = None
            if idle_cleanup_task is not None:
                idle_cleanup_task.cancel()
                await asyncio.gather(idle_cleanup_task, return_exceptions=True)
            await self._shutdown_runtimes()

    def _dispatch_notification_batch(self, batch: NotificationBatch) -> tuple[bool, bool]:
        """按终端通知唤醒对应运行任务并判断领取与全量检查需求。"""
        full_scan = False
        should_claim = False
        for notification in batch.notifications:
            if notification.topic not in (NotificationTopic.TERMINAL_COMMAND, NotificationTopic.TERMINAL_SESSION):
                continue

            resource = notification.resource
            if resource is None or resource.type != "terminal_session" or not isinstance(resource.id, str):
                full_scan = True
                continue

            runtime = self._runtimes.get(resource.id)
            if runtime is not None:
                runtime.wake()
            if notification.topic == NotificationTopic.TERMINAL_COMMAND and runtime is None:
                should_claim = True
            if notification.topic == NotificationTopic.TERMINAL_SESSION and notification.event != "deleted":
                should_claim = True

        return full_scan, should_claim

    def _wake_managed_runtimes(self) -> None:
        """唤醒当前托管的全部终端运行任务。"""
        for runtime in tuple(self._runtimes.values()):
            runtime.wake()

    async def _claim_next_session(self) -> bool:
        """优先领取待恢复会话，再为新会话创建运行任务。"""
        if self._stop_event.is_set():
            return False

        async with AsyncSessionLocal() as db:
            recoverable = await terminal_session_crud.claim_next_recoverable(
                db,
                self._worker_id,
                TERMINAL_SESSION_LEASE_SECONDS,
            )
        if recoverable is not None:
            await self._recover_session(recoverable)
            return True

        async with AsyncSessionLocal() as db:
            claimed = await terminal_session_crud.claim_next_starting(
                db,
                self._worker_id,
                TERMINAL_SESSION_LEASE_SECONDS,
            )
        if claimed is None:
            return False

        terminal_session_id = claimed.terminal_session_id
        if terminal_session_id in self._runtime_tasks:
            return True
        runtime = _TerminalSessionRuntime(claimed, self._worker_id)
        self._owned_session_ids.add(terminal_session_id)
        self._runtimes[terminal_session_id] = runtime
        self._runtime_tasks[terminal_session_id] = asyncio.create_task(self._run_session(runtime))
        return True

    async def _renew_leases_if_due(self, now: float) -> None:
        """按续期间隔维护已领取会话的租约及运行归属。"""
        if now - self._last_lease_renewal_at < TERMINAL_SESSION_LEASE_RENEW_INTERVAL_SECONDS:
            return

        for terminal_session_id in tuple(self._owned_session_ids):
            runtime = self._runtimes.get(terminal_session_id)
            try:
                async with AsyncSessionLocal() as db:
                    renewed = await terminal_session_crud.renew_lease(
                        db,
                        terminal_session_id,
                        self._worker_id,
                        TERMINAL_SESSION_LEASE_SECONDS,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                await self._stop_runtime_after_lease_loss(runtime, terminal_session_id)
                logger.exception(
                    "Terminal session lease renewal failed",
                    extra={"terminal_session_id": terminal_session_id},
                )
                continue

            if renewed:
                continue
            if runtime is None:
                self._owned_session_ids.discard(terminal_session_id)
                continue
            await self._stop_runtime_after_lease_loss(runtime, terminal_session_id)

        self._last_lease_renewal_at = now

    async def _stop_runtime_after_lease_loss(
        self,
        runtime: _TerminalSessionRuntime | None,
        terminal_session_id: str,
    ) -> None:
        """在租约交接后停止原运行任务并关闭驱动。"""
        if runtime is None:
            return
        runtime.request_stop(t(ERR_TERMINAL_SESSION_LEASE_LOST), lease_lost=True)
        try:
            await runtime.force_close()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Terminal session lease-loss cleanup failed",
                extra={"terminal_session_id": terminal_session_id},
            )

    async def _run_periodic_maintenance(self, now: float) -> None:
        """清理已结束会话的过期领取记录并调度空闲会话清理。"""
        idle_cleanup_task = self._idle_cleanup_task
        if idle_cleanup_task is not None and idle_cleanup_task.done():
            self._idle_cleanup_task = None
            idle_cleanup_task.result()

        if now - self._last_final_claim_cleanup_at >= TERMINAL_FINAL_CLAIM_CLEANUP_INTERVAL_SECONDS:
            async with AsyncSessionLocal() as db:
                await terminal_session_crud.cleanup_expired_final_claims(db)
            self._last_final_claim_cleanup_at = now

        if self._idle_cleanup_task is not None:
            return
        if now - self._last_idle_cleanup_at < TERMINAL_SESSION_IDLE_CLEANUP_INTERVAL_SECONDS:
            return
        self._idle_cleanup_task = asyncio.create_task(self._cleanup_inactive_sessions())
        self._idle_cleanup_task.add_done_callback(lambda _task: self._inbox.wake())
        self._last_idle_cleanup_at = now

    def _next_wait_seconds(self, next_reconcile_at: float) -> float:
        """根据领取检查、续期及清理时刻计算通知等待时长。"""
        loop = asyncio.get_running_loop()
        deadlines = [
            next_reconcile_at,
            self._last_final_claim_cleanup_at + TERMINAL_FINAL_CLAIM_CLEANUP_INTERVAL_SECONDS,
        ]
        if self._idle_cleanup_task is None:
            deadlines.append(self._last_idle_cleanup_at + TERMINAL_SESSION_IDLE_CLEANUP_INTERVAL_SECONDS)
        if self._owned_session_ids:
            deadlines.append(self._last_lease_renewal_at + TERMINAL_SESSION_LEASE_RENEW_INTERVAL_SECONDS)
        return max(0.0, min(deadlines) - loop.time())

    async def _cleanup_inactive_sessions(self) -> None:
        """复核聊天会话的最近活动并清理持续空闲的终端。"""
        before = get_local_time() - timedelta(seconds=TERMINAL_SESSION_IDLE_TIMEOUT_SECONDS)
        async with AsyncSessionLocal() as db:
            inactive_sessions = await terminal_session_crud.list_inactive_chat_sessions(db, before=before)

        for chat_session in inactive_sessions:
            try:
                async with AsyncSessionLocal() as db:
                    terminal_sessions = await terminal_session_crud.list_by_chat_session(
                        db,
                        session_id=chat_session.session_id,
                        uid=chat_session.uid,
                    )

                for terminal_session in terminal_sessions:
                    async with AsyncSessionLocal() as db:
                        locked_chat_session = await terminal_session_crud.lock_chat_session(
                            db,
                            uid=chat_session.uid,
                            session_id=chat_session.session_id,
                            inactive_before=before,
                        )
                        if locked_chat_session is None:
                            break
                        await cleanup_terminal_session(
                            db,
                            terminal_session=terminal_session,
                            failure_reason=t(ERR_TERMINAL_PTY_CLOSED),
                        )
                        await db.commit()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Inactive terminal session cleanup failed",
                    extra={
                        "session_id": chat_session.session_id,
                        "uid": chat_session.uid,
                    },
                )

    async def _run_session(self, runtime: _TerminalSessionRuntime) -> None:
        """托管单会话运行并在结束后移除进程内跟踪。"""
        try:
            await runtime.run()
        except asyncio.CancelledError:
            raise
        except _TerminalLeaseLost:
            pass
        except Exception:
            logger.exception(
                "Terminal session runtime failed",
                extra={"terminal_session_id": runtime.terminal_session_id},
            )
        finally:
            terminal_session_id = runtime.terminal_session_id
            self._owned_session_ids.discard(terminal_session_id)
            self._runtimes.pop(terminal_session_id, None)
            self._runtime_tasks.pop(terminal_session_id, None)

    async def _recover_session(self, terminal_session: TerminalSession) -> None:
        """清理待恢复进程，保存会话结束、命令与观察结果并释放租约。"""
        from app.core.background_tasks.terminal_watch_coordinator import persist_terminal_loss

        cleanup_result = await cleanup_terminal_process_identity(terminal_session.process_identity)
        if cleanup_result.errors:
            logger.error(
                "Terminal session orphan process cleanup failed",
                extra={
                    "terminal_session_id": terminal_session.terminal_session_id,
                    "errors": cleanup_result.errors,
                },
            )

        failure_reason = t(ERR_TERMINAL_SESSION_LEASE_LOST)
        audit_record_id: int | None = None
        async with AsyncSessionLocal() as db:
            updated = await terminal_session_crud.update_runtime_snapshot(
                db,
                terminal_session.terminal_session_id,
                self._worker_id,
                TerminalSessionStatus.LOST,
                _terminal_output_buffer(terminal_session),
                failure_reason=failure_reason,
                process_identity=terminal_session.process_identity,
                commit=False,
            )
            if not updated:
                await db.rollback()
                return
            audit_record_id = await finalize_terminal_session_audit(
                db,
                terminal_session,
                status=TerminalSessionStatus.LOST,
                exit_code=None,
                failure_reason=failure_reason,
            )
            await terminal_session_crud.fail_unfinished_commands(
                db,
                terminal_session.terminal_session_id,
                failure_reason,
                worker_id=self._worker_id,
                commit=False,
            )
            await persist_terminal_loss(
                db,
                terminal_session_id=terminal_session.terminal_session_id,
                worker_id=self._worker_id,
            )
            await terminal_session_crud.release_claim(
                db,
                terminal_session.terminal_session_id,
                self._worker_id,
                commit=False,
            )
            await db.commit()

        if audit_record_id is not None:
            async with AsyncSessionLocal() as db:
                try:
                    await _update_terminal_confirmation_status(db, audit_record_id=audit_record_id)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "Terminal session confirmation status projection failed",
                        extra={
                            "terminal_session_id": terminal_session.terminal_session_id,
                            "audit_record_id": audit_record_id,
                        },
                    )

    async def _shutdown_runtimes(self) -> None:
        """停止全部托管终端、等待运行任务并释放本 Worker 的领取记录。"""
        owned_session_ids = tuple(self._owned_session_ids)
        runtimes = tuple(self._runtimes.values())
        shutdown_cancelled: asyncio.CancelledError | None = None
        for runtime in runtimes:
            runtime.request_stop(t(ERR_TERMINAL_WORKER_STOPPED))
        if runtimes:
            close_results = await asyncio.gather(
                *(runtime.force_close() for runtime in runtimes),
                return_exceptions=True,
            )
            for runtime, result in zip(runtimes, close_results, strict=True):
                if isinstance(result, asyncio.CancelledError):
                    shutdown_cancelled = result
                    continue
                if isinstance(result, BaseException):
                    logger.exception(
                        "Terminal session force close failed",
                        exc_info=(type(result), result, result.__traceback__),
                        extra={"terminal_session_id": runtime.terminal_session_id},
                    )

        tasks = tuple(self._runtime_tasks.values())
        if tasks:
            task_results = await asyncio.gather(*tasks, return_exceptions=True)
            for task, result in zip(tasks, task_results, strict=True):
                if isinstance(result, asyncio.CancelledError):
                    shutdown_cancelled = result
                    continue
                if isinstance(result, BaseException):
                    logger.exception(
                        "Terminal session runtime task failed",
                        exc_info=(type(result), result, result.__traceback__),
                    )

        if owned_session_ids:
            async with AsyncSessionLocal() as db:
                for terminal_session_id in owned_session_ids:
                    await terminal_session_crud.release_claim(
                        db,
                        terminal_session_id,
                        self._worker_id,
                        commit=False,
                    )
                await db.commit()

        self._owned_session_ids.clear()
        self._runtimes.clear()
        self._runtime_tasks.clear()
        if shutdown_cancelled is not None:
            raise shutdown_cancelled
