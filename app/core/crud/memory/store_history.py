"""
保存长期记忆修订、嵌入修订及迁移增量，提供渠道保护检查所需的仓库与来源记录读取能力。
"""

from typing import Any

from sqlalchemy import func, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.utils.time import get_local_time
from app.models.memory import (
    LongTermMemoryEmbeddingDelta,
    LongTermMemoryEmbeddingRevision,
    LongTermMemoryMutationJob,
    LongTermMemoryRecord,
    LongTermMemoryRevision,
    LongTermMemoryStore,
)

from .store_common import _finish, _input_data, _organization_record_conditions

__all__ = [
    "CRUDLongTermMemoryRevision",
    "CRUDLongTermMemoryEmbeddingRevision",
    "CRUDLongTermMemoryEmbeddingDelta",
    "CRUDLongTermMemoryReference",
]


class CRUDLongTermMemoryRevision:
    async def get_by_memory_id(
        self,
        db: AsyncSession,
        *,
        uid: str | None,
        memory_id: int,
        version: int | None = None,
    ) -> LongTermMemoryRevision | None:
        # 按记忆编号和可选版本读取修订，默认取最新版本。
        stmt = select(LongTermMemoryRevision).where(LongTermMemoryRevision.memory_id == memory_id)
        if uid is not None:
            stmt = stmt.where(LongTermMemoryRevision.uid == uid)
        if version is not None:
            stmt = stmt.where(LongTermMemoryRevision.version == version)
        else:
            stmt = stmt.order_by(LongTermMemoryRevision.version.desc())
        result = await db.execute(stmt)
        return result.scalars().first()

    async def list_by_memory_id(self, db: AsyncSession, *, uid: str, memory_id: int, skip: int = 0, limit: int = 100) -> list[LongTermMemoryRevision]:
        # 按版本倒序分页读取修订。
        result = await db.execute(select(LongTermMemoryRevision).where(LongTermMemoryRevision.uid == uid, LongTermMemoryRevision.memory_id == memory_id).order_by(LongTermMemoryRevision.version.desc()).offset(skip).limit(limit))
        return list(result.scalars().all())

    async def count_by_memory_id(self, db: AsyncSession, *, uid: str, memory_id: int) -> int:
        # 统计用户指定记忆修订数量。
        result = await db.execute(
            select(func.count())
            .select_from(LongTermMemoryRevision)
            .where(
                LongTermMemoryRevision.uid == uid,
                LongTermMemoryRevision.memory_id == memory_id,
            )
        )
        return int(result.scalar_one() or 0)

    async def create(
        self,
        db: AsyncSession,
        *,
        uid: str,
        memory_id: int,
        version: int,
        obj_in: Any = None,
        commit: bool = True,
        **values: Any,
    ) -> LongTermMemoryRevision:
        # 校验并保存指定记忆版本的修订。
        data = _input_data(obj_in)
        data.pop("uid", None)
        data.update(values)
        revision = LongTermMemoryRevision.model_validate({"uid": uid, "memory_id": memory_id, "version": version, **data})
        db.add(revision)
        await _finish(db, commit=commit)
        await db.refresh(revision)
        return revision

    async def write(self, db: AsyncSession, **kwargs: Any) -> LongTermMemoryRevision:
        # 通过统一创建入口保存记忆修订。
        return await self.create(db, **kwargs)


class CRUDLongTermMemoryEmbeddingRevision:
    async def get_by_revision(self, db: AsyncSession, *, uid: str, revision: int) -> LongTermMemoryEmbeddingRevision | None:
        # 按用户及修订号读取嵌入修订。
        result = await db.execute(select(LongTermMemoryEmbeddingRevision).where(LongTermMemoryEmbeddingRevision.uid == uid, LongTermMemoryEmbeddingRevision.revision == revision))
        return result.scalars().first()

    async def get_by_job_id(self, db: AsyncSession, *, uid: str, job_id: int) -> LongTermMemoryEmbeddingRevision | None:
        # 读取指定作业最新嵌入修订。
        result = await db.execute(
            select(LongTermMemoryEmbeddingRevision)
            .where(
                LongTermMemoryEmbeddingRevision.uid == uid,
                LongTermMemoryEmbeddingRevision.job_id == job_id,
            )
            .order_by(LongTermMemoryEmbeddingRevision.revision.desc())
        )
        return result.scalars().first()

    async def count_by_uid(self, db: AsyncSession, *, uid: str) -> int:
        # 统计用户嵌入修订数量。
        result = await db.execute(select(func.count()).select_from(LongTermMemoryEmbeddingRevision).where(LongTermMemoryEmbeddingRevision.uid == uid))
        return int(result.scalar_one() or 0)

    async def get_next_revision(self, db: AsyncSession, *, uid: str) -> int:
        # 基于已有修订计算下一修订号。
        result = await db.execute(select(func.max(LongTermMemoryEmbeddingRevision.revision)).where(LongTermMemoryEmbeddingRevision.uid == uid))
        return int(result.scalar() or 0) + 1

    async def list_by_uid(
        self,
        db: AsyncSession,
        *,
        uid: str,
        skip: int = 0,
        limit: int = 100,
    ) -> list[LongTermMemoryEmbeddingRevision]:
        # 按修订倒序分页读取。
        result = await db.execute(select(LongTermMemoryEmbeddingRevision).where(LongTermMemoryEmbeddingRevision.uid == uid).order_by(LongTermMemoryEmbeddingRevision.revision.desc()).offset(skip).limit(limit))
        return list(result.scalars().all())

    async def get_all_by_uid(
        self,
        db: AsyncSession,
        *,
        uid: str,
        lock_for_update: bool = False,
    ) -> list[LongTermMemoryEmbeddingRevision]:
        # 按编号读取全部修订并支持更新锁。
        stmt = select(LongTermMemoryEmbeddingRevision).where(LongTermMemoryEmbeddingRevision.uid == uid).order_by(LongTermMemoryEmbeddingRevision.id.asc())
        if lock_for_update:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def create(
        self,
        db: AsyncSession,
        *,
        uid: str,
        revision: int,
        obj_in: Any = None,
        commit: bool = True,
        **values: Any,
    ) -> LongTermMemoryEmbeddingRevision:
        # 校验并保存指定嵌入修订。
        data = _input_data(obj_in)
        data.pop("uid", None)
        data.update(values)
        embedding_revision = LongTermMemoryEmbeddingRevision.model_validate({"uid": uid, "revision": revision, **data})
        db.add(embedding_revision)
        await _finish(db, commit=commit)
        await db.refresh(embedding_revision)
        return embedding_revision

    async def write(self, db: AsyncSession, **kwargs: Any) -> LongTermMemoryEmbeddingRevision:
        # 通过统一创建入口保存嵌入修订。
        return await self.create(db, **kwargs)

    async def update_by_revision(
        self,
        db: AsyncSession,
        *,
        uid: str,
        revision: int,
        obj_in: Any = None,
        commit: bool = True,
        **values: Any,
    ) -> LongTermMemoryEmbeddingRevision | None:
        # 按允许字段更新确认来源作业及处理状态并回读。
        data = _input_data(obj_in)
        data.update(values)
        allowed = {
            "confirmation_source_profile_id",
            "confirmation_source",
            "embedding_selection_signature",
            "confirmed_at",
            "job_id",
            "status",
            "result",
            "error",
            "started_at",
            "finished_at",
        }
        update_values = {key: value for key, value in data.items() if key in allowed}
        update_values["updated_at"] = get_local_time()
        result = await db.execute(
            update(LongTermMemoryEmbeddingRevision)
            .where(
                LongTermMemoryEmbeddingRevision.uid == uid,
                LongTermMemoryEmbeddingRevision.revision == revision,
            )
            .values(**update_values)
            .execution_options(synchronize_session=False)
        )
        if (result.rowcount or 0) != 1:
            return None
        await _finish(db, commit=commit)
        refreshed = await db.execute(
            select(LongTermMemoryEmbeddingRevision)
            .where(
                LongTermMemoryEmbeddingRevision.uid == uid,
                LongTermMemoryEmbeddingRevision.revision == revision,
            )
            .execution_options(populate_existing=True)
        )
        return refreshed.scalars().first()


class CRUDLongTermMemoryEmbeddingDelta:
    async def list_by_migration_job(
        self,
        db: AsyncSession,
        *,
        uid: str,
        migration_job_id: int,
        sequence_start: int | None = None,
        sequence_end: int | None = None,
        skip: int = 0,
        limit: int = 100,
    ) -> list[LongTermMemoryEmbeddingDelta]:
        # 按迁移作业和序号范围分页读取增量。
        conditions = [
            LongTermMemoryEmbeddingDelta.uid == uid,
            LongTermMemoryEmbeddingDelta.migration_job_id == migration_job_id,
        ]
        if sequence_start is not None:
            conditions.append(LongTermMemoryEmbeddingDelta.sequence >= sequence_start)
        if sequence_end is not None:
            conditions.append(LongTermMemoryEmbeddingDelta.sequence <= sequence_end)
        result = await db.execute(select(LongTermMemoryEmbeddingDelta).where(*conditions).order_by(LongTermMemoryEmbeddingDelta.sequence).offset(skip).limit(limit))
        return list(result.scalars().all())

    async def create(
        self,
        db: AsyncSession,
        *,
        uid: str,
        migration_job_id: int,
        sequence: int,
        obj_in: Any = None,
        commit: bool = True,
        **values: Any,
    ) -> LongTermMemoryEmbeddingDelta:
        # 校验并保存指定迁移序号的增量记录。
        data = _input_data(obj_in)
        data.pop("uid", None)
        data.update(values)
        delta = LongTermMemoryEmbeddingDelta.model_validate({"uid": uid, "migration_job_id": migration_job_id, "sequence": sequence, **data})
        db.add(delta)
        await _finish(db, commit=commit)
        await db.refresh(delta)
        return delta

    async def write(self, db: AsyncSession, **kwargs: Any) -> LongTermMemoryEmbeddingDelta:
        # 通过统一创建入口保存迁移增量。
        return await self.create(db, **kwargs)

    async def update_by_sequence(
        self,
        db: AsyncSession,
        *,
        uid: str,
        migration_job_id: int,
        sequence: int,
        obj_in: Any = None,
        commit: bool = True,
        **values: Any,
    ) -> LongTermMemoryEmbeddingDelta | None:
        # 更新指定增量的处理状态诊断及应用时间。
        data = _input_data(obj_in)
        data.update(values)
        allowed = {"status", "error", "applied_at"}
        update_values = {key: value for key, value in data.items() if key in allowed}
        result = await db.execute(
            update(LongTermMemoryEmbeddingDelta)
            .where(
                LongTermMemoryEmbeddingDelta.uid == uid,
                LongTermMemoryEmbeddingDelta.migration_job_id == migration_job_id,
                LongTermMemoryEmbeddingDelta.sequence == sequence,
            )
            .values(**update_values)
            .execution_options(synchronize_session=False)
        )
        if (result.rowcount or 0) != 1:
            return None
        await _finish(db, commit=commit)
        refreshed = await db.execute(
            select(LongTermMemoryEmbeddingDelta)
            .where(
                LongTermMemoryEmbeddingDelta.uid == uid,
                LongTermMemoryEmbeddingDelta.migration_job_id == migration_job_id,
                LongTermMemoryEmbeddingDelta.sequence == sequence,
            )
            .execution_options(populate_existing=True)
        )
        return refreshed.scalars().first()

    async def update_status(self, db: AsyncSession, **kwargs: Any) -> LongTermMemoryEmbeddingDelta | None:
        # 通过序号更新入口保存增量状态。
        return await self.update_by_sequence(db, **kwargs)

    async def get_high_water_sequence(self, db: AsyncSession, *, uid: str, migration_job_id: int) -> int:
        # 读取迁移作业当前增量序号上界。
        result = await db.execute(
            select(func.max(LongTermMemoryEmbeddingDelta.sequence)).where(
                LongTermMemoryEmbeddingDelta.uid == uid,
                LongTermMemoryEmbeddingDelta.migration_job_id == migration_job_id,
            )
        )
        return int(result.scalar() or 0)


class CRUDLongTermMemoryReference:
    """管理员保护检查使用的长期记忆基础数据读取。"""

    async def list_organization_records_by_uids(self, db: AsyncSession, *, uids: set[str]) -> dict[str, list[LongTermMemoryRecord]]:
        # 批量读取已发布且适用于整理的主记录并按用户分组。
        if not uids:
            return {}
        result = await db.execute(select(LongTermMemoryRecord).where(*_organization_record_conditions(LongTermMemoryRecord.uid.in_(uids))).order_by(LongTermMemoryRecord.uid.asc(), LongTermMemoryRecord.id.asc()))
        records_by_uid: dict[str, list[LongTermMemoryRecord]] = {}
        for record in result.scalars().all():
            records_by_uid.setdefault(record.uid, []).append(record)
        return records_by_uid

    async def list_all_stores_for_admin(self, db: AsyncSession) -> list[LongTermMemoryStore]:
        # 按用户顺序读取仓库供管理员引用检查。
        result = await db.execute(select(LongTermMemoryStore).order_by(LongTermMemoryStore.uid))
        return list(result.scalars().all())

    async def list_all_embedding_revisions_for_admin(self, db: AsyncSession) -> list[LongTermMemoryEmbeddingRevision]:
        # 按用户及修订倒序读取嵌入历史供引用检查。
        result = await db.execute(
            select(LongTermMemoryEmbeddingRevision).order_by(
                LongTermMemoryEmbeddingRevision.uid,
                LongTermMemoryEmbeddingRevision.revision.desc(),
            )
        )
        return list(result.scalars().all())

    async def list_all_memory_jobs_for_admin(self, db: AsyncSession) -> list[LongTermMemoryMutationJob]:
        # 按用户作业顺序读取记忆作业供引用检查。
        result = await db.execute(
            select(LongTermMemoryMutationJob).order_by(
                LongTermMemoryMutationJob.uid,
                LongTermMemoryMutationJob.id,
            )
        )
        return list(result.scalars().all())
