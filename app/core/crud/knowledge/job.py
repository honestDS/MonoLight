"""
维护知识作业的创建、领取、执行占用续期、完成登记和恢复调度，并在事务提交后安排作业通知。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from sqlalchemy import and_, delete, func, not_, or_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased
from sqlmodel import select

from app.core.constants import (
    ERR_KNOWLEDGE_JOB_FIELD_INVALID,
    ERR_KNOWLEDGE_JOB_FIELD_REQUIRED,
    ERR_KNOWLEDGE_JOB_OWNER_MISMATCH,
    ERR_VALUE_MUST_BE_POSITIVE,
)
from app.core.i18n import t
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.models.knowledge_base import (
    KnowledgeJob,
    KnowledgeJobOperation,
    KnowledgeJobStatus,
    ManagedKnowledgeItem,
)
from app.providers.database import ensure_sqlite_outer_transaction
from app.providers.database.time import get_database_time

_TERMINAL_STATUSES = {
    KnowledgeJobStatus.SUCCEEDED,
    KnowledgeJobStatus.FAILED,
    KnowledgeJobStatus.CANCELLED,
}
_SYSTEM_CLEANUP_OPERATIONS = {
    KnowledgeJobOperation.MANAGED_DELETE_CLEANUP,
    KnowledgeJobOperation.MANAGED_VECTOR_CLEANUP,
    KnowledgeJobOperation.OLD_COLLECTION_CLEANUP,
    KnowledgeJobOperation.MIGRATION_TARGET_CLEANUP,
    KnowledgeJobOperation.KNOWLEDGE_MAINTENANCE,
}
_ORGANIZATION_OPERATIONS = {
    KnowledgeJobOperation.AUTO_ORGANIZE,
    KnowledgeJobOperation.MANUAL_ORGANIZE,
}
_ORGANIZATION_CHILD_OPERATIONS = {
    KnowledgeJobOperation.ORGANIZE_MUTATION,
    KnowledgeJobOperation.MANAGED_CREATE,
    KnowledgeJobOperation.MANAGED_UPDATE,
    KnowledgeJobOperation.MANAGED_DELETE_CLEANUP,
}


def _notify_knowledge_job(
    db: AsyncSession,
    *,
    uid: str,
    job_id: int,
    changed: bool = True,
) -> None:
    # 为状态变化安排事务提交后通知。
    if not changed:
        return
    notify_after_commit(
        db,
        NotificationTopic.KNOWLEDGE_JOB,
        resource_type="knowledge_job",
        resource_id=job_id,
        uid=uid,
    )


def is_system_cleanup_operation(operation: KnowledgeJobOperation | str) -> bool:
    # 识别系统持续维护的清理类型。
    try:
        return KnowledgeJobOperation(operation) in _SYSTEM_CLEANUP_OPERATIONS
    except (TypeError, ValueError):
        return False


def is_organization_operation(operation: KnowledgeJobOperation | str) -> bool:
    # 识别自动或手动整理作业。
    try:
        return KnowledgeJobOperation(operation) in _ORGANIZATION_OPERATIONS
    except (TypeError, ValueError):
        return False


def is_organization_mutation_operation(operation: KnowledgeJobOperation | str) -> bool:
    # 识别整理产生的主数据变更。
    try:
        return KnowledgeJobOperation(operation) == KnowledgeJobOperation.ORGANIZE_MUTATION
    except (TypeError, ValueError):
        return False


def _claim_dependency_condition():
    # 构建作业领取的父子依赖条件。
    parent_job = aliased(KnowledgeJob)
    cleanup_parent_terminal = and_(
        KnowledgeJob.operation == KnowledgeJobOperation.MANAGED_VECTOR_CLEANUP,
        KnowledgeJob.parent_job_id.is_not(None),
        select(parent_job.id)
        .where(
            parent_job.id == KnowledgeJob.parent_job_id,
            parent_job.uid == KnowledgeJob.uid,
            parent_job.status.in_(_TERMINAL_STATUSES),
        )
        .exists(),
    )
    organization_delete_cleanup_parent_terminal = and_(
        KnowledgeJob.operation == KnowledgeJobOperation.MANAGED_DELETE_CLEANUP,
        KnowledgeJob.parent_job_id.is_not(None),
        select(parent_job.id)
        .where(
            parent_job.id == KnowledgeJob.parent_job_id,
            parent_job.uid == KnowledgeJob.uid,
            parent_job.operation.in_(_ORGANIZATION_OPERATIONS),
            parent_job.status.in_(_TERMINAL_STATUSES),
        )
        .exists(),
    )
    organization_parent_active = and_(
        KnowledgeJob.operation.in_(_ORGANIZATION_CHILD_OPERATIONS),
        KnowledgeJob.parent_job_id.is_not(None),
        select(parent_job.id)
        .where(
            parent_job.id == KnowledgeJob.parent_job_id,
            parent_job.uid == KnowledgeJob.uid,
            parent_job.operation.in_(_ORGANIZATION_OPERATIONS),
            parent_job.status.in_([KnowledgeJobStatus.RUNNING, KnowledgeJobStatus.SUCCEEDED]),
            parent_job.cancel_requested_at.is_(None),
        )
        .exists(),
    )
    return or_(
        cleanup_parent_terminal,
        organization_delete_cleanup_parent_terminal,
        and_(
            KnowledgeJob.operation != KnowledgeJobOperation.MANAGED_VECTOR_CLEANUP,
            or_(
                KnowledgeJob.parent_job_id.is_(None),
                KnowledgeJob.operation.not_in(_ORGANIZATION_CHILD_OPERATIONS),
                organization_parent_active,
            ),
        ),
    )


@dataclass(frozen=True, slots=True)
class KnowledgeJobRecoveryResult:
    retried: int = 0
    failed: int = 0
    cancelled: int = 0
    terminal_jobs: tuple[KnowledgeJobRecoveryTerminal, ...] = ()


@dataclass(frozen=True, slots=True)
class KnowledgeJobRecoveryTerminal:
    job: KnowledgeJob
    status: KnowledgeJobStatus
    error: str | None = None


@dataclass(frozen=True, slots=True)
class KnowledgeJobCancelResult:
    job: KnowledgeJob | None
    accepted: bool
    changed: bool


def _resolve_owner(owner: str | None, worker_id: str | None = None) -> str:
    # 统一并校验领取者标识。
    if owner and worker_id and owner != worker_id:
        raise ValueError(t(ERR_KNOWLEDGE_JOB_OWNER_MISMATCH))
    resolved = owner or worker_id
    if not isinstance(resolved, str) or not resolved.strip():
        raise ValueError(t(ERR_KNOWLEDGE_JOB_FIELD_REQUIRED, field="owner"))
    return resolved


class CRUDKnowledgeJob:
    async def get_by_id(self, db: AsyncSession, *, uid: str, job_id: int) -> KnowledgeJob | None:
        # 按用户和编号读取最新作业。
        result = await db.execute(select(KnowledgeJob).where(KnowledgeJob.uid == uid, KnowledgeJob.id == job_id).execution_options(populate_existing=True))
        return result.scalars().first()

    async def lock_by_id(self, db: AsyncSession, *, uid: str, job_id: int) -> KnowledgeJob | None:
        # 为指定作业取得变更锁并刷新读取。
        await db.execute(update(KnowledgeJob).where(KnowledgeJob.uid == uid, KnowledgeJob.id == job_id).values(updated_at=KnowledgeJob.updated_at).execution_options(synchronize_session=False))
        await db.flush()
        result = await db.execute(select(KnowledgeJob).where(KnowledgeJob.uid == uid, KnowledgeJob.id == job_id).with_for_update().execution_options(populate_existing=True))
        return result.scalars().first()

    async def get_by_ids(self, db: AsyncSession, *, uid: str, job_ids: Iterable[int]) -> list[KnowledgeJob]:
        # 批量读取用户指定作业。
        normalized_ids = sorted({job_id for job_id in job_ids if isinstance(job_id, int) and not isinstance(job_id, bool) and job_id > 0})
        if not normalized_ids:
            return []
        result = await db.execute(
            select(KnowledgeJob)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.id.in_(normalized_ids),
            )
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def list_children(
        self,
        db: AsyncSession,
        *,
        uid: str,
        parent_job_id: int,
        statuses: Iterable[KnowledgeJobStatus | str] | None = None,
    ) -> list[KnowledgeJob]:
        # 按父作业和状态读取子作业。
        if not isinstance(parent_job_id, int) or isinstance(parent_job_id, bool) or parent_job_id <= 0:
            return []

        conditions: list[Any] = [
            KnowledgeJob.uid == uid,
            KnowledgeJob.parent_job_id == parent_job_id,
        ]
        normalized_statuses = [KnowledgeJobStatus(status) for status in statuses] if statuses is not None else []
        if normalized_statuses:
            conditions.append(KnowledgeJob.status.in_(normalized_statuses))
        result = await db.execute(select(KnowledgeJob).where(*conditions).order_by(KnowledgeJob.id))
        return list(result.scalars().all())

    async def has_active_for_knowledge_base_except(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        excluded_job_id: int,
    ) -> bool:
        # 在指定作业以外查找知识库活动作业。
        result = await db.execute(
            select(KnowledgeJob.id)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.knowledge_base_id == knowledge_base_id,
                KnowledgeJob.id != excluded_job_id,
                KnowledgeJob.status.in_(
                    (
                        KnowledgeJobStatus.PENDING,
                        KnowledgeJobStatus.RETRY,
                        KnowledgeJobStatus.RUNNING,
                    )
                ),
            )
            .limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def list_page_for_knowledge_base(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        skip: int = 0,
        limit: int = 100,
        operation: KnowledgeJobOperation | str | None = None,
        operations: Iterable[KnowledgeJobOperation | str] | None = None,
        statuses: Iterable[KnowledgeJobStatus | str] | None = None,
    ) -> tuple[list[KnowledgeJob], int]:
        # 按操作与状态分页读取知识库作业及总数。
        if not isinstance(knowledge_base_id, int) or isinstance(knowledge_base_id, bool) or knowledge_base_id <= 0:
            return [], 0

        normalized_skip = skip if isinstance(skip, int) and not isinstance(skip, bool) else 0
        normalized_skip = max(normalized_skip, 0)
        normalized_limit = limit if isinstance(limit, int) and not isinstance(limit, bool) else 0
        normalized_limit = min(max(normalized_limit, 0), 100)

        conditions: list[Any] = [
            KnowledgeJob.uid == uid,
            KnowledgeJob.knowledge_base_id == knowledge_base_id,
        ]
        if operation is not None and operations is not None:
            raise ValueError(t(ERR_KNOWLEDGE_JOB_FIELD_INVALID, field="operation and operations"))
        if operation is not None:
            conditions.append(KnowledgeJob.operation == KnowledgeJobOperation(operation))
        elif operations is not None:
            normalized_operations = [KnowledgeJobOperation(value) for value in operations]
            if not normalized_operations:
                return [], 0
            conditions.append(KnowledgeJob.operation.in_(normalized_operations))
        normalized_statuses = [KnowledgeJobStatus(status) for status in statuses] if statuses is not None else []
        if normalized_statuses:
            conditions.append(KnowledgeJob.status.in_(normalized_statuses))

        count_result = await db.execute(select(func.count(KnowledgeJob.id)).where(*conditions))
        total = count_result.scalar_one()
        if normalized_limit == 0:
            return [], total

        result = await db.execute(select(KnowledgeJob).where(*conditions).order_by(KnowledgeJob.created_at.desc(), KnowledgeJob.id.desc()).offset(normalized_skip).limit(normalized_limit))
        return list(result.scalars().all()), total

    async def latest_publication_jobs_for_targets(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        targets: Iterable[tuple[int, int]],
    ) -> dict[tuple[int, int], KnowledgeJob]:
        # 按目标知识及版本读取最新发布作业。
        normalized_targets = sorted({(knowledge_id, expected_version) for knowledge_id, expected_version in targets if isinstance(knowledge_id, int) and not isinstance(knowledge_id, bool) and knowledge_id > 0 and isinstance(expected_version, int) and not isinstance(expected_version, bool) and expected_version > 0})
        if not normalized_targets:
            return {}
        target_filters = [
            and_(
                KnowledgeJob.knowledge_id == knowledge_id,
                KnowledgeJob.expected_version == expected_version,
            )
            for knowledge_id, expected_version in normalized_targets
        ]
        result = await db.execute(
            select(KnowledgeJob)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.knowledge_base_id == knowledge_base_id,
                KnowledgeJob.operation.in_([KnowledgeJobOperation.MANAGED_CREATE, KnowledgeJobOperation.MANAGED_UPDATE]),
                or_(*target_filters),
            )
            .order_by(KnowledgeJob.id.desc())
            .execution_options(populate_existing=True)
        )
        latest: dict[tuple[int, int], KnowledgeJob] = {}
        for job in result.scalars().all():
            if job.knowledge_id is None or job.expected_version is None:
                continue
            latest.setdefault((job.knowledge_id, job.expected_version), job)
        return latest

    async def get_by_dedupe_key(self, db: AsyncSession, *, uid: str, dedupe_key: str) -> KnowledgeJob | None:
        # 按用户与重复识别标识读取作业。
        result = await db.execute(select(KnowledgeJob).where(KnowledgeJob.uid == uid, KnowledgeJob.dedupe_key == dedupe_key).execution_options(populate_existing=True))
        return result.scalars().first()

    async def get_by_active_change_key(
        self,
        db: AsyncSession,
        *,
        uid: str,
        active_change_key: str,
    ) -> KnowledgeJob | None:
        # 按用户与活动变更标识读取作业。
        result = await db.execute(
            select(KnowledgeJob)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.active_change_key == active_change_key,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def create(
        self,
        db: AsyncSession,
        *,
        uid: str,
        commit: bool = True,
        **values: Any,
    ) -> tuple[KnowledgeJob, bool]:
        # 依据重复识别标识创建或复用作业，新增时安排提交通知并返回新增标记。
        job = KnowledgeJob.model_validate({"uid": uid, **values})
        try:
            async with db.begin_nested():
                db.add(job)
                await db.flush()
        except IntegrityError:
            existing = await self.get_by_dedupe_key(db, uid=uid, dedupe_key=job.dedupe_key)
            if existing is not None:
                return existing, False
            raise
        _notify_knowledge_job(db, uid=uid, job_id=job.id)
        if commit:
            await db.commit()
        await db.refresh(job)
        return job, True

    async def create_claimed(
        self,
        db: AsyncSession,
        *,
        uid: str,
        owner: str | None = None,
        worker_id: str | None = None,
        lease_seconds: int = 300,
        commit: bool = True,
        **values: Any,
    ) -> KnowledgeJob:
        # 创建已分配执行占用的运行作业并登记领取者有效期与首次尝试。
        resolved_owner = _resolve_owner(owner, worker_id)
        if lease_seconds < 1:
            raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="lease_seconds"))
        now = await get_database_time(db)
        job = KnowledgeJob.model_validate(
            {
                "uid": uid,
                **values,
                "status": KnowledgeJobStatus.RUNNING,
                "attempt_count": 1,
                "locked_by": resolved_owner,
                "lock_until": now + timedelta(seconds=lease_seconds),
                "started_at": now,
                "error": None,
                "updated_at": now,
            }
        )
        db.add(job)
        await db.flush()
        _notify_knowledge_job(db, uid=uid, job_id=job.id)
        if commit:
            await db.commit()
        await db.refresh(job)
        return job

    async def delete_unstarted(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        commit: bool = True,
    ) -> bool:
        # 回收排队准备阶段指定作业并返回结果。
        result = await db.execute(
            delete(KnowledgeJob).where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.id == job_id,
                KnowledgeJob.status == KnowledgeJobStatus.PENDING,
                KnowledgeJob.locked_by.is_(None),
            )
        )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return (result.rowcount or 0) == 1

    async def set_target(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        knowledge_id: int,
        expected_version: int,
        commit: bool = True,
    ) -> KnowledgeJob | None:
        # 为排队准备作业绑定目标知识及预期版本。
        result = await db.execute(
            update(KnowledgeJob)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.id == job_id,
                KnowledgeJob.status == KnowledgeJobStatus.PENDING,
                KnowledgeJob.locked_by.is_(None),
            )
            .values(
                knowledge_id=knowledge_id,
                expected_version=expected_version,
            )
            .execution_options(synchronize_session=False)
        )
        if (result.rowcount or 0) != 1:
            return None
        if commit:
            await db.commit()
        else:
            await db.flush()
        return await self.get_by_id(db, uid=uid, job_id=job_id)

    async def update_running_payload(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        owner: str,
        payload: dict[str, Any],
        commit: bool = True,
    ) -> KnowledgeJob | None:
        # 依据当前领取者与有效执行占用保存载荷。
        now = await get_database_time(db)
        result = await db.execute(
            update(KnowledgeJob)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.id == job_id,
                KnowledgeJob.status == KnowledgeJobStatus.RUNNING,
                KnowledgeJob.locked_by == owner,
                KnowledgeJob.lock_until >= now,
                KnowledgeJob.cancel_requested_at.is_(None),
            )
            .values(payload=payload, updated_at=now)
            .execution_options(synchronize_session=False)
        )
        if (result.rowcount or 0) != 1:
            return None
        if commit:
            await db.commit()
        else:
            await db.flush()
        return await self.get_by_id(db, uid=uid, job_id=job_id)

    async def list_terminal_by_operation(
        self,
        db: AsyncSession,
        *,
        operation: KnowledgeJobOperation,
        limit: int = 100,
    ) -> list[KnowledgeJob]:
        # 按结束时间读取指定类型已完成处理的作业。
        if limit <= 0:
            return []
        result = await db.execute(
            select(KnowledgeJob)
            .where(
                KnowledgeJob.operation == operation,
                KnowledgeJob.status.in_(_TERMINAL_STATUSES),
            )
            .order_by(KnowledgeJob.finished_at.desc(), KnowledgeJob.id.desc())
            .limit(min(limit, 1000))
        )
        return list(result.scalars().all())

    async def get_next_available_delay(
        self,
        db: AsyncSession,
        *,
        enabled_operations: Iterable[KnowledgeJobOperation | str],
        parent_job_ids: Iterable[int] | None = None,
    ) -> float | None:
        # 依据数据库时间与依赖计算下批可领取作业等待时长。
        operations = [KnowledgeJobOperation(operation) for operation in enabled_operations]
        if not operations:
            return None
        normalized_parent_job_ids: list[int] | None = None
        if parent_job_ids is not None:
            normalized_parent_job_ids = sorted({parent_job_id for parent_job_id in parent_job_ids if isinstance(parent_job_id, int) and not isinstance(parent_job_id, bool) and parent_job_id > 0})
        if normalized_parent_job_ids is not None and not normalized_parent_job_ids:
            return None
        now = await get_database_time(db)
        conditions: list[Any] = [
            KnowledgeJob.status.in_([KnowledgeJobStatus.PENDING, KnowledgeJobStatus.RETRY]),
            KnowledgeJob.cancel_requested_at.is_(None),
            KnowledgeJob.operation.in_(operations),
            _claim_dependency_condition(),
            KnowledgeJob.available_at > now,
        ]
        if normalized_parent_job_ids is not None:
            conditions.append(KnowledgeJob.parent_job_id.in_(normalized_parent_job_ids))
        result = await db.execute(select(func.min(KnowledgeJob.available_at)).where(*conditions))
        next_available_at = result.scalar_one_or_none()
        if next_available_at is None:
            return None
        return (next_available_at - now).total_seconds()

    async def list_claimable_for_worker(
        self,
        db: AsyncSession,
        *,
        enabled_operations: Iterable[KnowledgeJobOperation | str],
        parent_job_ids: Iterable[int] | None = None,
        limit: int = 20,
    ) -> list[KnowledgeJob]:
        # 按操作依赖与可用时间读取待领取作业。
        operations = [KnowledgeJobOperation(operation) for operation in enabled_operations]
        limit = min(max(limit, 0), 100)
        if not operations or limit == 0:
            return []
        normalized_parent_job_ids: list[int] | None = None
        if parent_job_ids is not None:
            normalized_parent_job_ids = sorted({parent_job_id for parent_job_id in parent_job_ids if isinstance(parent_job_id, int) and not isinstance(parent_job_id, bool) and parent_job_id > 0})
            if not normalized_parent_job_ids:
                return []
        now = await get_database_time(db)
        conditions: list[Any] = [
            KnowledgeJob.status.in_([KnowledgeJobStatus.PENDING, KnowledgeJobStatus.RETRY]),
            KnowledgeJob.available_at <= now,
            KnowledgeJob.cancel_requested_at.is_(None),
            KnowledgeJob.operation.in_(operations),
            _claim_dependency_condition(),
        ]
        if normalized_parent_job_ids is not None:
            conditions.append(KnowledgeJob.parent_job_id.in_(normalized_parent_job_ids))
        result = await db.execute(select(KnowledgeJob).where(*conditions).order_by(KnowledgeJob.available_at, KnowledgeJob.id).limit(limit))
        return list(result.scalars().all())

    async def try_claim(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        owner: str | None = None,
        worker_id: str | None = None,
        lease_seconds: int = 300,
        enabled_operations: Iterable[KnowledgeJobOperation | str] | None = None,
        commit: bool = True,
    ) -> KnowledgeJob | None:
        # 以条件更新领取可用时间已到达的作业并登记执行占用和尝试数。
        resolved_owner = _resolve_owner(owner, worker_id)
        if lease_seconds < 1:
            raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="lease_seconds"))
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_time(db)
        conditions: list[Any] = [
            KnowledgeJob.uid == uid,
            KnowledgeJob.id == job_id,
            KnowledgeJob.status.in_([KnowledgeJobStatus.PENDING, KnowledgeJobStatus.RETRY]),
            KnowledgeJob.available_at <= now,
            KnowledgeJob.cancel_requested_at.is_(None),
            _claim_dependency_condition(),
        ]
        if enabled_operations is not None:
            operations = [KnowledgeJobOperation(operation) for operation in enabled_operations]
            if not operations:
                return None
            conditions.append(KnowledgeJob.operation.in_(operations))
        result = await db.execute(
            update(KnowledgeJob)
            .where(*conditions)
            .values(
                status=KnowledgeJobStatus.RUNNING,
                locked_by=resolved_owner,
                lock_until=now + timedelta(seconds=lease_seconds),
                attempt_count=KnowledgeJob.attempt_count + 1,
                started_at=now,
                error=None,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        changed = (result.rowcount or 0) == 1
        _notify_knowledge_job(db, uid=uid, job_id=job_id, changed=changed)
        if commit:
            await db.commit()
        else:
            await db.flush()
        if not changed:
            return None
        return await self.get_by_id(db, uid=uid, job_id=job_id)

    async def get_active_claim(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        owner: str | None = None,
        worker_id: str | None = None,
    ) -> KnowledgeJob | None:
        # 核对领取者与有效期读取当前运行作业。
        resolved_owner = _resolve_owner(owner, worker_id)
        now = await get_database_time(db)
        result = await db.execute(
            select(KnowledgeJob)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.id == job_id,
                KnowledgeJob.status == KnowledgeJobStatus.RUNNING,
                KnowledgeJob.locked_by == resolved_owner,
                KnowledgeJob.lock_until >= now,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def renew_lease(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        owner: str | None = None,
        worker_id: str | None = None,
        lease_seconds: int = 300,
        commit: bool = True,
    ) -> bool:
        # 为有效领取者延长执行占用期限。
        resolved_owner = _resolve_owner(owner, worker_id)
        if lease_seconds < 1:
            raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="lease_seconds"))
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_time(db)
        result = await db.execute(
            update(KnowledgeJob)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.id == job_id,
                KnowledgeJob.status == KnowledgeJobStatus.RUNNING,
                KnowledgeJob.locked_by == resolved_owner,
                KnowledgeJob.lock_until >= now,
                KnowledgeJob.cancel_requested_at.is_(None),
            )
            .values(lock_until=now + timedelta(seconds=lease_seconds), updated_at=now)
            .execution_options(synchronize_session=False)
        )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return (result.rowcount or 0) == 1

    async def _clear_pending_reference(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        updated_at,
    ) -> None:
        # 清理作业在托管知识上的待发布引用。
        await db.execute(
            update(ManagedKnowledgeItem)
            .where(
                ManagedKnowledgeItem.uid == uid,
                ManagedKnowledgeItem.pending_job_id == job_id,
            )
            .values(pending_job_id=None, updated_at=updated_at)
            .execution_options(synchronize_session=False)
        )

    async def _mark_terminal(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        owner: str,
        status: KnowledgeJobStatus,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        commit: bool = True,
    ) -> bool:
        # 核对执行占用及整理子作业进度，保存结论回收活动占用并安排提交通知。
        now = await get_database_time(db)
        conditions: list[Any] = [
            KnowledgeJob.uid == uid,
            KnowledgeJob.id == job_id,
            KnowledgeJob.status == KnowledgeJobStatus.RUNNING,
            KnowledgeJob.locked_by == owner,
            KnowledgeJob.lock_until >= now,
        ]
        if status != KnowledgeJobStatus.CANCELLED:
            conditions.append(KnowledgeJob.cancel_requested_at.is_(None))
        if status == KnowledgeJobStatus.SUCCEEDED:
            child_job = aliased(KnowledgeJob)
            unsuccessful_child = (
                select(child_job.id)
                .where(
                    child_job.uid == KnowledgeJob.uid,
                    child_job.parent_job_id == KnowledgeJob.id,
                    child_job.status != KnowledgeJobStatus.SUCCEEDED,
                )
                .exists()
            )
            conditions.append(
                or_(
                    KnowledgeJob.operation.not_in(_ORGANIZATION_OPERATIONS),
                    not_(unsuccessful_child),
                )
            )
        update_result = await db.execute(
            update(KnowledgeJob)
            .where(*conditions)
            .values(
                status=status,
                result=result,
                error=error,
                active_change_key=None,
                locked_by=None,
                lock_until=None,
                finished_at=now,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        changed = (update_result.rowcount or 0) == 1
        if changed and status in {KnowledgeJobStatus.FAILED, KnowledgeJobStatus.CANCELLED}:
            await self._clear_pending_reference(db, uid=uid, job_id=job_id, updated_at=now)
        _notify_knowledge_job(db, uid=uid, job_id=job_id, changed=changed)
        if commit:
            await db.commit()
        else:
            await db.flush()
        return changed

    async def mark_succeeded(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        owner: str,
        result: dict[str, Any] | None = None,
        commit: bool = True,
    ) -> bool:
        # 保存已完成结果及结束信息。
        return await self._mark_terminal(
            db,
            uid=uid,
            job_id=job_id,
            owner=owner,
            status=KnowledgeJobStatus.SUCCEEDED,
            result=result,
            commit=commit,
        )

    async def mark_failed(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        owner: str,
        error: str,
        result: dict[str, Any] | None = None,
        commit: bool = True,
    ) -> bool:
        # 保存处理诊断及结束信息并完成待发布引用收尾。
        return await self._mark_terminal(
            db,
            uid=uid,
            job_id=job_id,
            owner=owner,
            status=KnowledgeJobStatus.FAILED,
            result=result,
            error=error,
            commit=commit,
        )

    async def mark_cancelled(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        owner: str,
        error: str | None = None,
        commit: bool = True,
    ) -> bool:
        # 响应作业结束请求并完成引用收尾。
        return await self._mark_terminal(
            db,
            uid=uid,
            job_id=job_id,
            owner=owner,
            status=KnowledgeJobStatus.CANCELLED,
            error=error,
            commit=commit,
        )

    async def release_for_retry(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        owner: str,
        error: str,
        delay_seconds: int,
        commit: bool = True,
    ) -> bool:
        # 登记后续重试时间与诊断并释放执行占用安排通知。
        now = await get_database_time(db)
        result = await db.execute(
            update(KnowledgeJob)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.id == job_id,
                KnowledgeJob.status == KnowledgeJobStatus.RUNNING,
                KnowledgeJob.locked_by == owner,
                KnowledgeJob.lock_until >= now,
                KnowledgeJob.cancel_requested_at.is_(None),
            )
            .values(
                status=KnowledgeJobStatus.RETRY,
                error=error,
                available_at=now + timedelta(seconds=max(delay_seconds, 0)),
                locked_by=None,
                lock_until=None,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        changed = (result.rowcount or 0) == 1
        _notify_knowledge_job(db, uid=uid, job_id=job_id, changed=changed)
        if commit:
            await db.commit()
        else:
            await db.flush()
        return changed

    async def recover_expired(
        self,
        db: AsyncSession,
        *,
        delay_seconds: int = 0,
        system_cleanup_delay_seconds: int | None = None,
        max_attempts_error: str | None = None,
        commit: bool = True,
    ) -> KnowledgeJobRecoveryResult:
        # 按执行占用截止时间和作业类型恢复调度，汇总重试与结束记录。
        now = await get_database_time(db)
        result = await db.execute(
            select(KnowledgeJob).where(
                KnowledgeJob.status == KnowledgeJobStatus.RUNNING,
                KnowledgeJob.lock_until < now,
            )
        )
        retried = failed = cancelled = 0
        terminal_jobs: list[KnowledgeJobRecoveryTerminal] = []
        for job in list(result.scalars().all()):
            if job.id is None or not job.locked_by or job.lock_until is None:
                continue
            system_cleanup = is_system_cleanup_operation(job.operation)
            if system_cleanup:
                next_status = KnowledgeJobStatus.RETRY
            elif job.cancel_requested_at is not None:
                next_status = KnowledgeJobStatus.CANCELLED
            elif is_organization_operation(job.operation):
                next_status = KnowledgeJobStatus.FAILED
            elif job.operation == KnowledgeJobOperation.EMBEDDING_MIGRATION:
                next_status = KnowledgeJobStatus.RETRY
            elif job.attempt_count >= job.max_attempts:
                next_status = KnowledgeJobStatus.FAILED
            else:
                next_status = KnowledgeJobStatus.RETRY
            values: dict[str, Any] = {
                "status": next_status,
                "locked_by": None,
                "lock_until": None,
                "updated_at": now,
            }
            if next_status == KnowledgeJobStatus.RETRY:
                retry_delay = system_cleanup_delay_seconds if system_cleanup and system_cleanup_delay_seconds is not None else delay_seconds
                values["available_at"] = now + timedelta(seconds=max(retry_delay, 0))
                if system_cleanup:
                    values["cancel_requested_at"] = None
            else:
                values["active_change_key"] = None
                values["finished_at"] = now
                if next_status == KnowledgeJobStatus.FAILED and max_attempts_error is not None:
                    values["error"] = max_attempts_error
            update_result = await db.execute(
                update(KnowledgeJob)
                .where(
                    KnowledgeJob.id == job.id,
                    KnowledgeJob.uid == job.uid,
                    KnowledgeJob.status == KnowledgeJobStatus.RUNNING,
                    KnowledgeJob.locked_by == job.locked_by,
                    KnowledgeJob.lock_until == job.lock_until,
                    *(() if next_status == KnowledgeJobStatus.CANCELLED or system_cleanup else (KnowledgeJob.cancel_requested_at.is_(None),)),
                )
                .values(**values)
                .execution_options(synchronize_session=False)
            )
            if (update_result.rowcount or 0) != 1:
                continue
            _notify_knowledge_job(db, uid=job.uid, job_id=job.id)
            if next_status in _TERMINAL_STATUSES:
                await self._clear_pending_reference(db, uid=job.uid, job_id=job.id, updated_at=now)
                terminal_jobs.append(
                    KnowledgeJobRecoveryTerminal(
                        job=job,
                        status=next_status,
                        error=values.get("error"),
                    )
                )
            if next_status == KnowledgeJobStatus.RETRY:
                retried += 1
            elif next_status == KnowledgeJobStatus.FAILED:
                failed += 1
            else:
                cancelled += 1
        if commit:
            await db.commit()
        else:
            await db.flush()
        return KnowledgeJobRecoveryResult(
            retried=retried,
            failed=failed,
            cancelled=cancelled,
            terminal_jobs=tuple(terminal_jobs),
        )

    async def request_cancel(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        commit: bool = True,
    ) -> KnowledgeJobCancelResult:
        # 根据进度受理停止请求，直接结束排队作业或向运行作业登记停止意向。
        job = await self.lock_by_id(db, uid=uid, job_id=job_id)
        if job is None:
            return KnowledgeJobCancelResult(job=None, accepted=False, changed=False)
        if is_system_cleanup_operation(job.operation) or job.status in _TERMINAL_STATUSES:
            return KnowledgeJobCancelResult(job=job, accepted=False, changed=False)

        now = await get_database_time(db)
        result = await db.execute(
            update(KnowledgeJob)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.id == job_id,
                KnowledgeJob.status.in_([KnowledgeJobStatus.PENDING, KnowledgeJobStatus.RETRY]),
            )
            .values(
                status=KnowledgeJobStatus.CANCELLED,
                active_change_key=None,
                cancel_requested_at=now,
                locked_by=None,
                lock_until=None,
                finished_at=now,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        if (result.rowcount or 0) == 1:
            await self._clear_pending_reference(db, uid=uid, job_id=job_id, updated_at=now)
            _notify_knowledge_job(db, uid=uid, job_id=job_id)
            if commit:
                await db.commit()
            else:
                await db.flush()
            return KnowledgeJobCancelResult(
                job=await self.get_by_id(db, uid=uid, job_id=job_id),
                accepted=True,
                changed=True,
            )

        job = await self.lock_by_id(db, uid=uid, job_id=job_id)
        if job is None:
            return KnowledgeJobCancelResult(job=None, accepted=False, changed=False)
        if is_system_cleanup_operation(job.operation) or job.status in _TERMINAL_STATUSES:
            return KnowledgeJobCancelResult(job=job, accepted=False, changed=False)
        if job.status != KnowledgeJobStatus.RUNNING:
            return KnowledgeJobCancelResult(job=job, accepted=False, changed=False)
        if job.cancel_requested_at is not None:
            return KnowledgeJobCancelResult(job=job, accepted=True, changed=False)

        now = await get_database_time(db)
        result = await db.execute(
            update(KnowledgeJob)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.id == job_id,
                KnowledgeJob.status == KnowledgeJobStatus.RUNNING,
                KnowledgeJob.locked_by == job.locked_by,
                KnowledgeJob.lock_until == job.lock_until,
                KnowledgeJob.cancel_requested_at.is_(None),
            )
            .values(cancel_requested_at=now, updated_at=now)
            .execution_options(synchronize_session=False)
        )
        if (result.rowcount or 0) == 1:
            _notify_knowledge_job(db, uid=uid, job_id=job_id)
            if commit:
                await db.commit()
            else:
                await db.flush()
            return KnowledgeJobCancelResult(
                job=await self.get_by_id(db, uid=uid, job_id=job_id),
                accepted=True,
                changed=True,
            )

        current = await self.lock_by_id(db, uid=uid, job_id=job_id)
        if current is not None and current.status == KnowledgeJobStatus.RUNNING and current.cancel_requested_at is not None:
            return KnowledgeJobCancelResult(job=current, accepted=True, changed=False)
        return KnowledgeJobCancelResult(job=current, accepted=False, changed=False)

    async def release_claim_for_shutdown(
        self,
        db: AsyncSession,
        *,
        uid: str,
        job_id: int,
        owner: str,
        delay_seconds: int,
        max_attempts_error: str,
        commit: bool = True,
    ) -> bool:
        # 进程收尾时按作业类型及进度交还执行占用并登记后续调度或结束结果。
        job = await self.get_by_id(db, uid=uid, job_id=job_id)
        if job is None or job.status != KnowledgeJobStatus.RUNNING or job.locked_by != owner:
            return False
        organization_delete_cleanup_cancel_requested = job.operation == KnowledgeJobOperation.MANAGED_DELETE_CLEANUP and job.parent_job_id is not None and job.cancel_requested_at is not None
        if (is_system_cleanup_operation(job.operation) and not organization_delete_cleanup_cancel_requested) or (job.operation == KnowledgeJobOperation.EMBEDDING_MIGRATION and job.cancel_requested_at is None):
            now = await get_database_time(db)
            result = await db.execute(
                update(KnowledgeJob)
                .where(
                    KnowledgeJob.uid == uid,
                    KnowledgeJob.id == job_id,
                    KnowledgeJob.status == KnowledgeJobStatus.RUNNING,
                    KnowledgeJob.locked_by == owner,
                )
                .values(
                    status=KnowledgeJobStatus.RETRY,
                    available_at=now + timedelta(seconds=max(delay_seconds, 0)),
                    cancel_requested_at=None,
                    locked_by=None,
                    lock_until=None,
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            )
            changed = (result.rowcount or 0) == 1
            _notify_knowledge_job(db, uid=uid, job_id=job_id, changed=changed)
            if commit:
                await db.commit()
            else:
                await db.flush()
            return changed
        if job.cancel_requested_at is not None:
            return await self.mark_cancelled(
                db,
                uid=uid,
                job_id=job_id,
                owner=owner,
                commit=commit,
            )
        if is_organization_operation(job.operation):
            return await self.mark_failed(
                db,
                uid=uid,
                job_id=job_id,
                owner=owner,
                error=max_attempts_error,
                commit=commit,
            )
        if job.attempt_count >= job.max_attempts:
            return await self.mark_failed(
                db,
                uid=uid,
                job_id=job_id,
                owner=owner,
                error=max_attempts_error,
                commit=commit,
            )
        now = await get_database_time(db)
        result = await db.execute(
            update(KnowledgeJob)
            .where(
                KnowledgeJob.uid == uid,
                KnowledgeJob.id == job_id,
                KnowledgeJob.status == KnowledgeJobStatus.RUNNING,
                KnowledgeJob.locked_by == owner,
                KnowledgeJob.cancel_requested_at.is_(None),
            )
            .values(
                status=KnowledgeJobStatus.RETRY,
                available_at=now + timedelta(seconds=max(delay_seconds, 0)),
                locked_by=None,
                lock_until=None,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        changed = (result.rowcount or 0) == 1
        _notify_knowledge_job(db, uid=uid, job_id=job_id, changed=changed)
        if commit:
            await db.commit()
        else:
            await db.flush()
        return changed


knowledge_job_crud = CRUDKnowledgeJob()


__all__ = [
    "KnowledgeJobCancelResult",
    "KnowledgeJobRecoveryResult",
    "KnowledgeJobRecoveryTerminal",
    "is_organization_mutation_operation",
    "is_system_cleanup_operation",
    "knowledge_job_crud",
]
