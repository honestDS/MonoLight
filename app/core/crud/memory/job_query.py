"""
提供记忆作业身份、活动变更、父子关系与管理列表查询，按数据库时间筛选待领取作业并计算后续等待。
"""

from collections.abc import Iterable
from typing import Any

from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.models.memory import (
    LongTermMemoryMutationJob,
    LongTermMemoryMutationOperation,
    LongTermMemoryMutationStatus,
)
from app.providers.database.time import get_database_time

from .job_common import (
    _claimable_statement,
)

__all__ = [
    "CRUDLongTermMemoryMutationJobQuery",
]


class CRUDLongTermMemoryMutationJobQuery:
    async def get_by_id(self, db: AsyncSession, *, uid: str | None, job_id: int) -> LongTermMemoryMutationJob | None:
        # 按编号读取最新作业并支持用户范围
        statement = select(LongTermMemoryMutationJob).where(LongTermMemoryMutationJob.id == job_id)
        if uid is not None:
            statement = statement.where(LongTermMemoryMutationJob.uid == uid)
        result = await db.execute(statement.execution_options(populate_existing=True))
        return result.scalars().first()

    async def get_by_dedupe_key(self, db: AsyncSession, *, uid: str, dedupe_key: str) -> LongTermMemoryMutationJob | None:
        # 按用户及重复识别标识读取作业
        result = await db.execute(select(LongTermMemoryMutationJob).where(LongTermMemoryMutationJob.uid == uid, LongTermMemoryMutationJob.dedupe_key == dedupe_key).execution_options(populate_existing=True))
        return result.scalars().first()

    async def get_by_active_mutation_key(self, db: AsyncSession, *, uid: str, active_mutation_key: str) -> LongTermMemoryMutationJob | None:
        # 按用户及活动变更标识读取作业
        result = await db.execute(
            select(LongTermMemoryMutationJob)
            .where(
                LongTermMemoryMutationJob.uid == uid,
                LongTermMemoryMutationJob.active_mutation_key == active_mutation_key,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def list_by_uid(
        self,
        db: AsyncSession,
        *,
        uid: str | None,
        skip: int = 0,
        limit: int = 100,
        status: LongTermMemoryMutationStatus | str | None = None,
        operation: LongTermMemoryMutationOperation | str | None = None,
        memory_id: int | None = None,
    ) -> list[LongTermMemoryMutationJob]:
        # 按用户状态操作和记忆编号分页读取作业
        conditions: list[Any] = []
        if uid is not None:
            conditions.append(LongTermMemoryMutationJob.uid == uid)
        if status is not None:
            conditions.append(LongTermMemoryMutationJob.status == status)
        if operation is not None:
            conditions.append(LongTermMemoryMutationJob.operation == operation)
        if memory_id is not None:
            conditions.append(LongTermMemoryMutationJob.memory_id == memory_id)
        result = await db.execute(
            select(LongTermMemoryMutationJob)
            .where(*conditions)
            .order_by(
                LongTermMemoryMutationJob.created_at.desc(),
                LongTermMemoryMutationJob.id.desc(),
            )
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def list_unfinished_by_uid(
        self,
        db: AsyncSession,
        *,
        uid: str,
    ) -> list[LongTermMemoryMutationJob]:
        # 按编号读取用户排队运行和重试作业
        result = await db.execute(
            select(LongTermMemoryMutationJob)
            .where(
                LongTermMemoryMutationJob.uid == uid,
                LongTermMemoryMutationJob.status.in_(
                    [
                        LongTermMemoryMutationStatus.PENDING,
                        LongTermMemoryMutationStatus.RUNNING,
                        LongTermMemoryMutationStatus.RETRY,
                    ]
                ),
            )
            .order_by(LongTermMemoryMutationJob.id.asc())
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def list_active_organization_jobs_for_admin(self, db: AsyncSession) -> list[LongTermMemoryMutationJob]:
        # 读取活动整理作业供管理员引用检查，按用户与编号排序
        result = await db.execute(
            select(LongTermMemoryMutationJob)
            .where(
                LongTermMemoryMutationJob.operation == LongTermMemoryMutationOperation.ORGANIZE,
                LongTermMemoryMutationJob.status.in_(
                    [
                        LongTermMemoryMutationStatus.PENDING,
                        LongTermMemoryMutationStatus.RUNNING,
                        LongTermMemoryMutationStatus.RETRY,
                    ]
                ),
            )
            .order_by(LongTermMemoryMutationJob.uid.asc(), LongTermMemoryMutationJob.id.asc())
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def list_children_by_parent_job_id(
        self,
        db: AsyncSession,
        *,
        uid: str,
        parent_job_id: int,
        skip: int = 0,
        limit: int = 100,
    ) -> list[LongTermMemoryMutationJob]:
        # 按创建时间分页读取指定父作业的子作业
        result = await db.execute(
            select(LongTermMemoryMutationJob)
            .where(
                LongTermMemoryMutationJob.uid == uid,
                LongTermMemoryMutationJob.parent_job_id == parent_job_id,
            )
            .order_by(
                LongTermMemoryMutationJob.created_at.asc(),
                LongTermMemoryMutationJob.id.asc(),
            )
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_page(
        self,
        db: AsyncSession,
        *,
        uid: str | None,
        skip: int = 0,
        limit: int = 100,
        status: LongTermMemoryMutationStatus | str | None = None,
        operation: LongTermMemoryMutationOperation | str | None = None,
        memory_id: int | None = None,
    ) -> list[LongTermMemoryMutationJob]:
        # 通过统一列表入口读取当前筛选分页
        return await self.list_by_uid(
            db,
            uid=uid,
            skip=skip,
            limit=limit,
            status=status,
            operation=operation,
            memory_id=memory_id,
        )

    async def count(
        self,
        db: AsyncSession,
        *,
        uid: str | None,
        status: LongTermMemoryMutationStatus | str | None = None,
        operation: LongTermMemoryMutationOperation | str | None = None,
        memory_id: int | None = None,
    ) -> int:
        # 统计符合用户状态操作与记忆范围的作业数量
        conditions: list[Any] = []
        if uid is not None:
            conditions.append(LongTermMemoryMutationJob.uid == uid)
        if status is not None:
            conditions.append(LongTermMemoryMutationJob.status == status)
        if operation is not None:
            conditions.append(LongTermMemoryMutationJob.operation == operation)
        if memory_id is not None:
            conditions.append(LongTermMemoryMutationJob.memory_id == memory_id)
        result = await db.execute(select(func.count()).select_from(LongTermMemoryMutationJob).where(*conditions))
        return int(result.scalar_one() or 0)

    async def count_pending_create(self, db: AsyncSession, *, uid: str) -> int:
        # 统计用户普通创建作业的排队运行及重试数量
        result = await db.execute(
            select(func.count())
            .select_from(LongTermMemoryMutationJob)
            .where(
                LongTermMemoryMutationJob.uid == uid,
                LongTermMemoryMutationJob.operation == LongTermMemoryMutationOperation.CREATE,
                LongTermMemoryMutationJob.status.in_(
                    [
                        LongTermMemoryMutationStatus.PENDING,
                        LongTermMemoryMutationStatus.RUNNING,
                        LongTermMemoryMutationStatus.RETRY,
                    ]
                ),
            )
        )
        return int(result.scalar_one() or 0)

    async def list_claimable(
        self,
        db: AsyncSession,
        *,
        uid: str,
        enabled_operations: Iterable[LongTermMemoryMutationOperation | str],
        limit: int = 20,
    ) -> list[LongTermMemoryMutationJob]:
        # 读取用户在指定操作范围内已到可用时间的待领取作业
        limit = min(max(limit, 0), 100)
        if limit == 0:
            return []
        operations = [LongTermMemoryMutationOperation(operation) for operation in enabled_operations]
        if not operations:
            return []
        now = await get_database_time(db)
        result = await db.execute(_claimable_statement(uid=uid, operations=operations, now=now, limit=limit))
        return list(result.scalars().all())

    async def list_claimable_for_worker(
        self,
        db: AsyncSession,
        *,
        enabled_operations: Iterable[LongTermMemoryMutationOperation | str],
        limit: int = 20,
    ) -> list[LongTermMemoryMutationJob]:
        # 读取工作进程支持的操作范围内已到可用时间的待领取作业
        limit = min(max(limit, 0), 100)
        if limit == 0:
            return []
        operations = [LongTermMemoryMutationOperation(operation) for operation in enabled_operations]
        if not operations:
            return []
        now = await get_database_time(db)
        result = await db.execute(_claimable_statement(uid=None, operations=operations, now=now, limit=limit))
        return list(result.scalars().all())

    async def get_next_available_delay(
        self,
        db: AsyncSession,
        *,
        enabled_operations: Iterable[LongTermMemoryMutationOperation | str],
    ) -> float | None:
        # 依据数据库时间计算指定操作下一次可领取作业的等待时长
        operations = [LongTermMemoryMutationOperation(operation) for operation in enabled_operations]
        if not operations:
            return None

        now = await get_database_time(db)
        result = await db.execute(
            select(func.min(LongTermMemoryMutationJob.available_at)).where(
                LongTermMemoryMutationJob.status.in_(
                    [
                        LongTermMemoryMutationStatus.PENDING,
                        LongTermMemoryMutationStatus.RETRY,
                    ]
                ),
                LongTermMemoryMutationJob.cancel_requested_at.is_(None),
                LongTermMemoryMutationJob.operation.in_(operations),
                LongTermMemoryMutationJob.available_at > now,
            )
        )
        next_available_at = result.scalar_one()
        if next_available_at is None:
            return None
        return (next_available_at - now).total_seconds()
