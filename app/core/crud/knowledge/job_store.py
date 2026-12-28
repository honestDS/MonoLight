"""
提供知识作业的基础查询、创建、目标绑定和运行载荷持久化能力，并协调提交后的作业通知与领取者校验。
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import timedelta
from typing import Any

from sqlalchemy import and_, delete, func, or_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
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
)
from app.providers.database.time import get_database_time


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


def _resolve_owner(owner: str | None, worker_id: str | None = None) -> str:
    # 统一并校验领取者标识。
    if owner and worker_id and owner != worker_id:
        raise ValueError(t(ERR_KNOWLEDGE_JOB_OWNER_MISMATCH))
    resolved = owner or worker_id
    if not isinstance(resolved, str) or not resolved.strip():
        raise ValueError(t(ERR_KNOWLEDGE_JOB_FIELD_REQUIRED, field="owner"))
    return resolved


class CRUDKnowledgeJobStore:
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
