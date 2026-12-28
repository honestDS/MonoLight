"""
保存知识整理快照、来源条目、阶段及输出片段，维护顺序恢复、完成核验与历史清理所需的数据。
"""

from __future__ import annotations

import hashlib
from datetime import datetime

from sqlalchemy import delete, exists, func, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import ERR_KNOWLEDGE_ORGANIZATION_STAGE_IDENTITY_CONFLICT, ERR_VALUE_MUST_BE_BETWEEN
from app.core.i18n import t
from app.core.utils.time import get_local_time
from app.models.knowledge_base import (
    KnowledgeOrganizationFragment,
    KnowledgeOrganizationFragmentStatus,
    KnowledgeOrganizationSnapshot,
    KnowledgeOrganizationSnapshotItem,
    KnowledgeOrganizationStage,
    KnowledgeOrganizationStageStatus,
    ManagedKnowledgeRevision,
)

KNOWLEDGE_ORGANIZATION_CLEANUP_BATCH_SIZE = 200
KNOWLEDGE_ORGANIZATION_CLEANUP_MAX_BATCH_SIZE = 1000


def _validate_batch_size(batch_size: int) -> None:
    # 校验历史清理批量大小范围。
    if not 1 <= batch_size <= KNOWLEDGE_ORGANIZATION_CLEANUP_MAX_BATCH_SIZE:
        raise ValueError(
            t(
                ERR_VALUE_MUST_BE_BETWEEN,
                field="batch_size",
                minimum=1,
                maximum=KNOWLEDGE_ORGANIZATION_CLEANUP_MAX_BATCH_SIZE,
            )
        )


class CRUDKnowledgeOrganizationSnapshot:
    async def get_by_id(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        snapshot_id: int,
    ) -> KnowledgeOrganizationSnapshot | None:
        # 按用户知识库及编号读取快照。
        result = await db.execute(
            select(KnowledgeOrganizationSnapshot)
            .where(
                KnowledgeOrganizationSnapshot.uid == uid,
                KnowledgeOrganizationSnapshot.knowledge_base_id == knowledge_base_id,
                KnowledgeOrganizationSnapshot.id == snapshot_id,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def get_by_identity(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        snapshot_key: str,
    ) -> KnowledgeOrganizationSnapshot | None:
        # 按用户知识库及快照标识读取快照。
        result = await db.execute(
            select(KnowledgeOrganizationSnapshot).where(
                KnowledgeOrganizationSnapshot.uid == uid,
                KnowledgeOrganizationSnapshot.knowledge_base_id == knowledge_base_id,
                KnowledgeOrganizationSnapshot.snapshot_key == snapshot_key,
            )
        )
        return result.scalars().first()

    async def create_snapshot(
        self,
        db: AsyncSession,
        *,
        snapshot: KnowledgeOrganizationSnapshot,
        commit: bool = True,
    ) -> tuple[KnowledgeOrganizationSnapshot, bool]:
        # 保存快照或复用同身份记录，返回快照与新增标记。
        try:
            async with db.begin_nested():
                db.add(snapshot)
                await db.flush()
        except IntegrityError:
            existing = await self.get_by_identity(
                db,
                uid=snapshot.uid,
                knowledge_base_id=snapshot.knowledge_base_id,
                snapshot_key=snapshot.snapshot_key,
            )
            if existing is None:
                raise
            return existing, False
        if commit:
            await db.commit()
        else:
            await db.flush()
        await db.refresh(snapshot)
        return snapshot, True


class CRUDKnowledgeOrganizationSnapshotItem:
    @staticmethod
    def _matches_existing(
        existing: KnowledgeOrganizationSnapshotItem,
        item: KnowledgeOrganizationSnapshotItem,
    ) -> bool:
        # 核对来源条目身份及版本快照一致。
        return (
            existing.snapshot_id == item.snapshot_id
            and existing.uid == item.uid
            and existing.knowledge_base_id == item.knowledge_base_id
            and existing.sequence == item.sequence
            and existing.knowledge_id == item.knowledge_id
            and existing.expected_version == item.expected_version
            and existing.knowledge_key == item.knowledge_key
            and existing.content_hash == item.content_hash
            and existing.content_token_count == item.content_token_count
            and existing.revision_id == item.revision_id
            and existing.source_type == item.source_type
            and existing.source_reference == item.source_reference
            and existing.llm_maintainable == item.llm_maintainable
            and existing.indexed_version == item.indexed_version
            and existing.vector_item_ids == item.vector_item_ids
        )

    async def get_by_sequence(
        self,
        db: AsyncSession,
        *,
        snapshot_id: int,
        sequence: int,
    ) -> KnowledgeOrganizationSnapshotItem | None:
        # 按快照与序号读取条目。
        result = await db.execute(
            select(KnowledgeOrganizationSnapshotItem).where(
                KnowledgeOrganizationSnapshotItem.snapshot_id == snapshot_id,
                KnowledgeOrganizationSnapshotItem.sequence == sequence,
            )
        )
        return result.scalars().first()

    async def create_idempotent(
        self,
        db: AsyncSession,
        *,
        item: KnowledgeOrganizationSnapshotItem,
    ) -> tuple[KnowledgeOrganizationSnapshotItem | None, bool]:
        # 创建来源条目并复用内容一致的已有记录，事务由调用方提交。
        existing = await self.get_by_sequence(
            db,
            snapshot_id=item.snapshot_id,
            sequence=item.sequence,
        )
        if existing is not None:
            return (existing, False) if self._matches_existing(existing, item) else (None, False)
        try:
            async with db.begin_nested():
                db.add(item)
                await db.flush()
        except IntegrityError:
            existing = await self.get_by_sequence(
                db,
                snapshot_id=item.snapshot_id,
                sequence=item.sequence,
            )
            if existing is None or not self._matches_existing(existing, item):
                return None, False
            return existing, False
        return item, True

    async def count_for_snapshot(self, db: AsyncSession, *, snapshot_id: int) -> int:
        # 统计快照来源条目数。
        result = await db.execute(select(func.count()).select_from(KnowledgeOrganizationSnapshotItem).where(KnowledgeOrganizationSnapshotItem.snapshot_id == snapshot_id))
        return int(result.scalar() or 0)

    async def list_with_revision_page(
        self,
        db: AsyncSession,
        *,
        snapshot_id: int,
        after_sequence: int = -1,
        limit: int = 200,
    ) -> list[tuple[KnowledgeOrganizationSnapshotItem, ManagedKnowledgeRevision]]:
        # 按序号分页读取条目及对应历史修订。
        result = await db.execute(
            select(KnowledgeOrganizationSnapshotItem, ManagedKnowledgeRevision)
            .join(
                ManagedKnowledgeRevision,
                ManagedKnowledgeRevision.id == KnowledgeOrganizationSnapshotItem.revision_id,
            )
            .where(
                KnowledgeOrganizationSnapshotItem.snapshot_id == snapshot_id,
                KnowledgeOrganizationSnapshotItem.sequence > after_sequence,
            )
            .order_by(KnowledgeOrganizationSnapshotItem.sequence)
            .limit(limit)
        )
        return list(result.all())


class CRUDKnowledgeOrganizationFragment:
    @staticmethod
    def build_dedupe_key(
        *,
        work_key: str,
        stage_key: str,
        model_key: str,
        fragment_index: int,
    ) -> str:
        # 按工作阶段模型及片段序号生成重复识别标识。
        identity = "\x1f".join((work_key, stage_key, model_key, str(fragment_index)))
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    async def get_by_dedupe_key(
        self,
        db: AsyncSession,
        *,
        dedupe_key: str,
    ) -> KnowledgeOrganizationFragment | None:
        # 按重复识别标识读取片段。
        result = await db.execute(
            select(KnowledgeOrganizationFragment).where(
                KnowledgeOrganizationFragment.dedupe_key == dedupe_key,
            )
        )
        return result.scalars().first()

    async def get_by_stage_and_index(
        self,
        db: AsyncSession,
        *,
        stage_id: int,
        fragment_index: int,
    ) -> KnowledgeOrganizationFragment | None:
        # 按阶段及片段序号读取当前结果。
        result = await db.execute(
            select(KnowledgeOrganizationFragment)
            .where(
                KnowledgeOrganizationFragment.stage_id == stage_id,
                KnowledgeOrganizationFragment.fragment_index == fragment_index,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def list_stage_page(
        self,
        db: AsyncSession,
        *,
        stage_id: int,
        after_fragment_index: int = -1,
        limit: int = 200,
    ) -> list[KnowledgeOrganizationFragment]:
        # 按序号翻页读取阶段片段。
        result = await db.execute(
            select(KnowledgeOrganizationFragment)
            .where(
                KnowledgeOrganizationFragment.stage_id == stage_id,
                KnowledgeOrganizationFragment.fragment_index > after_fragment_index,
            )
            .order_by(KnowledgeOrganizationFragment.fragment_index)
            .limit(limit)
        )
        return list(result.scalars().all())

    @staticmethod
    def _matches_existing(
        existing: KnowledgeOrganizationFragment,
        fragment: KnowledgeOrganizationFragment,
    ) -> bool:
        # 核对片段身份范围及结果内容一致。
        return (
            existing.dedupe_key == fragment.dedupe_key
            and existing.uid == fragment.uid
            and existing.knowledge_base_id == fragment.knowledge_base_id
            and existing.stage_id == fragment.stage_id
            and existing.snapshot_id == fragment.snapshot_id
            and existing.work_key == fragment.work_key
            and existing.snapshot_key == fragment.snapshot_key
            and existing.stage_key == fragment.stage_key
            and existing.model_key == fragment.model_key
            and existing.fragment_index == fragment.fragment_index
            and existing.candidate_scope == fragment.candidate_scope
            and existing.result == fragment.result
            and existing.status == fragment.status
        )

    async def write_ordered(
        self,
        db: AsyncSession,
        *,
        fragment: KnowledgeOrganizationFragment,
    ) -> tuple[KnowledgeOrganizationFragment | None, bool]:
        # 按阶段当前完成顺序保存片段并推进计数，返回片段及新增标记。
        expected_dedupe_key = self.build_dedupe_key(
            work_key=fragment.work_key,
            stage_key=fragment.stage_key,
            model_key=fragment.model_key,
            fragment_index=fragment.fragment_index,
        )
        if fragment.dedupe_key != expected_dedupe_key or fragment.status != KnowledgeOrganizationFragmentStatus.COMPLETED:
            return None, False

        existing = await self.get_by_dedupe_key(db, dedupe_key=fragment.dedupe_key)
        if existing is not None:
            return (existing, False) if self._matches_existing(existing, fragment) else (None, False)

        stage_result = await db.execute(
            update(KnowledgeOrganizationStage)
            .where(
                KnowledgeOrganizationStage.id == fragment.stage_id,
                KnowledgeOrganizationStage.uid == fragment.uid,
                KnowledgeOrganizationStage.knowledge_base_id == fragment.knowledge_base_id,
                KnowledgeOrganizationStage.snapshot_id == fragment.snapshot_id,
                KnowledgeOrganizationStage.work_key == fragment.work_key,
                KnowledgeOrganizationStage.snapshot_key == fragment.snapshot_key,
                KnowledgeOrganizationStage.stage_key == fragment.stage_key,
                KnowledgeOrganizationStage.model_key == fragment.model_key,
                KnowledgeOrganizationStage.status == KnowledgeOrganizationStageStatus.RUNNING,
                KnowledgeOrganizationStage.succeeded_fragment_count == fragment.fragment_index,
                KnowledgeOrganizationStage.succeeded_fragment_count < KnowledgeOrganizationStage.expected_fragment_count,
            )
            .values(succeeded_fragment_count=KnowledgeOrganizationStage.succeeded_fragment_count + 1)
            .execution_options(synchronize_session=False)
        )
        if (stage_result.rowcount or 0) != 1:
            await db.rollback()
            existing = await self.get_by_dedupe_key(db, dedupe_key=fragment.dedupe_key)
            if existing is None or not self._matches_existing(existing, fragment):
                return None, False
            return existing, False

        db.add(fragment)
        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()
            existing = await self.get_by_dedupe_key(db, dedupe_key=fragment.dedupe_key)
            if existing is None or not self._matches_existing(existing, fragment):
                return None, False
            return existing, False
        await db.refresh(fragment)
        return fragment, True


class CRUDKnowledgeOrganizationStage:
    async def get_by_id(
        self,
        db: AsyncSession,
        *,
        stage_id: int,
    ) -> KnowledgeOrganizationStage | None:
        # 按编号读取阶段当前记录。
        result = await db.execute(select(KnowledgeOrganizationStage).where(KnowledgeOrganizationStage.id == stage_id).execution_options(populate_existing=True))
        return result.scalars().first()

    async def get_snapshot_progress(
        self,
        db: AsyncSession,
        *,
        snapshot_id: int,
    ) -> dict[str, int]:
        # 汇总快照下各阶段状态及片段完成数量。
        stage_result = await db.execute(
            select(
                func.count(KnowledgeOrganizationStage.id).label("stage_count"),
                func.coalesce(
                    func.sum(KnowledgeOrganizationStage.status == KnowledgeOrganizationStageStatus.COMPLETED),
                    0,
                ).label("completed_stage_count"),
                func.coalesce(
                    func.sum(KnowledgeOrganizationStage.status == KnowledgeOrganizationStageStatus.RUNNING),
                    0,
                ).label("running_stage_count"),
                func.coalesce(
                    func.sum(KnowledgeOrganizationStage.status == KnowledgeOrganizationStageStatus.FAILED),
                    0,
                ).label("failed_stage_count"),
                func.coalesce(
                    func.sum(KnowledgeOrganizationStage.status == KnowledgeOrganizationStageStatus.INVALIDATED),
                    0,
                ).label("invalidated_stage_count"),
                func.coalesce(func.sum(KnowledgeOrganizationStage.expected_fragment_count), 0).label("expected_fragment_count"),
                func.coalesce(func.sum(KnowledgeOrganizationStage.succeeded_fragment_count), 0).label("succeeded_fragment_count"),
            ).where(KnowledgeOrganizationStage.snapshot_id == snapshot_id)
        )
        stage = stage_result.one()

        fragment_result = await db.execute(
            select(
                func.coalesce(
                    func.sum(KnowledgeOrganizationFragment.status == KnowledgeOrganizationFragmentStatus.COMPLETED),
                    0,
                ).label("completed_fragment_count"),
                func.coalesce(
                    func.sum(KnowledgeOrganizationFragment.status == KnowledgeOrganizationFragmentStatus.INVALIDATED),
                    0,
                ).label("invalidated_fragment_count"),
            ).where(KnowledgeOrganizationFragment.snapshot_id == snapshot_id)
        )
        fragment = fragment_result.one()

        return {
            "stage_count": int(stage.stage_count or 0),
            "completed_stage_count": int(stage.completed_stage_count or 0),
            "running_stage_count": int(stage.running_stage_count or 0),
            "failed_stage_count": int(stage.failed_stage_count or 0),
            "invalidated_stage_count": int(stage.invalidated_stage_count or 0),
            "expected_fragment_count": int(stage.expected_fragment_count or 0),
            "succeeded_fragment_count": int(stage.succeeded_fragment_count or 0),
            "completed_fragment_count": int(fragment.completed_fragment_count or 0),
            "invalidated_fragment_count": int(fragment.invalidated_fragment_count or 0),
        }

    async def get_by_identity(
        self,
        db: AsyncSession,
        *,
        work_key: str,
        stage_key: str,
    ) -> KnowledgeOrganizationStage | None:
        # 按工作和阶段标识读取当前记录。
        result = await db.execute(
            select(KnowledgeOrganizationStage)
            .where(
                KnowledgeOrganizationStage.work_key == work_key,
                KnowledgeOrganizationStage.stage_key == stage_key,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def create_stage(
        self,
        db: AsyncSession,
        *,
        stage: KnowledgeOrganizationStage,
    ) -> tuple[KnowledgeOrganizationStage, bool]:
        # 核对身份后创建或复用阶段并返回新增标记。
        stage_identity = {
            "uid": stage.uid,
            "knowledge_base_id": stage.knowledge_base_id,
            "snapshot_id": stage.snapshot_id,
            "work_key": stage.work_key,
            "snapshot_key": stage.snapshot_key,
            "stage_key": stage.stage_key,
            "stage_index": stage.stage_index,
            "lower_stage_key": stage.lower_stage_key,
            "model_key": stage.model_key,
            "model_snapshot": dict(stage.model_snapshot),
            "expected_fragment_count": stage.expected_fragment_count,
        }
        db.add(stage)
        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()
            existing = await self.get_by_identity(
                db,
                work_key=stage_identity["work_key"],
                stage_key=stage_identity["stage_key"],
            )
            if existing is None:
                raise
            if any(
                (
                    existing.uid != stage_identity["uid"],
                    existing.knowledge_base_id != stage_identity["knowledge_base_id"],
                    existing.snapshot_id != stage_identity["snapshot_id"],
                    existing.snapshot_key != stage_identity["snapshot_key"],
                    existing.stage_index != stage_identity["stage_index"],
                    existing.lower_stage_key != stage_identity["lower_stage_key"],
                    existing.model_key != stage_identity["model_key"],
                    existing.model_snapshot != stage_identity["model_snapshot"],
                    existing.expected_fragment_count != stage_identity["expected_fragment_count"],
                )
            ):
                raise ValueError(t(ERR_KNOWLEDGE_ORGANIZATION_STAGE_IDENTITY_CONFLICT))
            return existing, False
        await db.refresh(stage)
        return stage, True

    async def get_resume_fragment_index(
        self,
        db: AsyncSession,
        *,
        work_key: str,
        stage_key: str,
        snapshot_key: str,
        model_key: str,
    ) -> int | None:
        # 核对已保存片段的连续顺序与归属，返回恢复位置。
        stage = await self.get_by_identity(db, work_key=work_key, stage_key=stage_key)
        if stage is None or stage.snapshot_key != snapshot_key or stage.model_key != model_key or stage.status not in {KnowledgeOrganizationStageStatus.RUNNING, KnowledgeOrganizationStageStatus.COMPLETED} or stage.succeeded_fragment_count > stage.expected_fragment_count:
            return None

        expected_index = 0
        while expected_index < stage.succeeded_fragment_count:
            page = await knowledge_organization_fragment_crud.list_stage_page(
                db,
                stage_id=stage.id,
                after_fragment_index=expected_index - 1,
                limit=min(KNOWLEDGE_ORGANIZATION_CLEANUP_BATCH_SIZE, stage.succeeded_fragment_count - expected_index),
            )
            if not page:
                return None
            for fragment in page:
                if (
                    fragment.fragment_index != expected_index
                    or fragment.uid != stage.uid
                    or fragment.knowledge_base_id != stage.knowledge_base_id
                    or fragment.snapshot_id != stage.snapshot_id
                    or fragment.work_key != stage.work_key
                    or fragment.snapshot_key != stage.snapshot_key
                    or fragment.stage_key != stage.stage_key
                    or fragment.model_key != stage.model_key
                    or fragment.status != KnowledgeOrganizationFragmentStatus.COMPLETED
                ):
                    return None
                expected_index += 1
        if expected_index != stage.succeeded_fragment_count:
            return None
        if stage.status == KnowledgeOrganizationStageStatus.COMPLETED and expected_index != stage.expected_fragment_count:
            return None
        return stage.succeeded_fragment_count

    async def mark_completed(
        self,
        db: AsyncSession,
        *,
        work_key: str,
        stage_key: str,
        snapshot_key: str,
        model_key: str,
    ) -> bool:
        # 核验完整片段序列后提交阶段完成状态。
        stage_result = await db.execute(
            select(KnowledgeOrganizationStage)
            .where(
                KnowledgeOrganizationStage.work_key == work_key,
                KnowledgeOrganizationStage.stage_key == stage_key,
                KnowledgeOrganizationStage.snapshot_key == snapshot_key,
                KnowledgeOrganizationStage.model_key == model_key,
                KnowledgeOrganizationStage.status == KnowledgeOrganizationStageStatus.RUNNING,
            )
            .with_for_update()
        )
        stage = stage_result.scalars().first()
        if stage is None or stage.succeeded_fragment_count != stage.expected_fragment_count:
            await db.rollback()
            return False

        expected_index = 0
        while expected_index < stage.expected_fragment_count:
            page = await knowledge_organization_fragment_crud.list_stage_page(
                db,
                stage_id=stage.id,
                after_fragment_index=expected_index - 1,
                limit=min(KNOWLEDGE_ORGANIZATION_CLEANUP_BATCH_SIZE, stage.expected_fragment_count - expected_index),
            )
            if not page:
                await db.rollback()
                return False
            for fragment in page:
                if (
                    fragment.fragment_index != expected_index
                    or fragment.uid != stage.uid
                    or fragment.knowledge_base_id != stage.knowledge_base_id
                    or fragment.snapshot_id != stage.snapshot_id
                    or fragment.work_key != stage.work_key
                    or fragment.snapshot_key != stage.snapshot_key
                    or fragment.stage_key != stage.stage_key
                    or fragment.model_key != stage.model_key
                    or fragment.status != KnowledgeOrganizationFragmentStatus.COMPLETED
                ):
                    await db.rollback()
                    return False
                expected_index += 1
        if expected_index != stage.expected_fragment_count:
            await db.rollback()
            return False

        now = get_local_time()
        completed = await db.execute(
            update(KnowledgeOrganizationStage)
            .where(
                KnowledgeOrganizationStage.id == stage.id,
                KnowledgeOrganizationStage.status == KnowledgeOrganizationStageStatus.RUNNING,
                KnowledgeOrganizationStage.succeeded_fragment_count == KnowledgeOrganizationStage.expected_fragment_count,
            )
            .values(
                status=KnowledgeOrganizationStageStatus.COMPLETED,
                completed_at=now,
                error=None,
            )
            .execution_options(synchronize_session=False)
        )
        if (completed.rowcount or 0) != 1:
            await db.rollback()
            return False
        await db.commit()
        return True

    async def mark_failed(
        self,
        db: AsyncSession,
        *,
        work_key: str,
        stage_key: str,
        snapshot_key: str,
        model_key: str,
        error: str,
    ) -> bool:
        # 为指定阶段登记处理诊断并保存状态。
        result = await db.execute(
            update(KnowledgeOrganizationStage)
            .where(
                KnowledgeOrganizationStage.work_key == work_key,
                KnowledgeOrganizationStage.stage_key == stage_key,
                KnowledgeOrganizationStage.snapshot_key == snapshot_key,
                KnowledgeOrganizationStage.model_key == model_key,
                KnowledgeOrganizationStage.status.in_(
                    (
                        KnowledgeOrganizationStageStatus.RUNNING,
                        KnowledgeOrganizationStageStatus.COMPLETED,
                    )
                ),
            )
            .values(
                status=KnowledgeOrganizationStageStatus.FAILED,
                error=error,
                completed_at=None,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return (result.rowcount or 0) == 1

    async def invalidate(
        self,
        db: AsyncSession,
        *,
        work_key: str,
        stage_key: str,
        snapshot_key: str,
        model_key: str,
    ) -> bool:
        # 按工作快照及模型范围结束阶段与片段的当前使用周期并保存一致状态。
        stage_result = await db.execute(
            update(KnowledgeOrganizationStage)
            .where(
                KnowledgeOrganizationStage.work_key == work_key,
                KnowledgeOrganizationStage.stage_key == stage_key,
                KnowledgeOrganizationStage.snapshot_key == snapshot_key,
                KnowledgeOrganizationStage.model_key == model_key,
                KnowledgeOrganizationStage.status.in_(
                    (
                        KnowledgeOrganizationStageStatus.RUNNING,
                        KnowledgeOrganizationStageStatus.FAILED,
                    )
                ),
            )
            .values(
                status=KnowledgeOrganizationStageStatus.INVALIDATED,
                completed_at=None,
            )
            .execution_options(synchronize_session=False)
        )
        if (stage_result.rowcount or 0) != 1:
            await db.rollback()
            return False

        await db.execute(
            update(KnowledgeOrganizationFragment)
            .where(
                KnowledgeOrganizationFragment.work_key == work_key,
                KnowledgeOrganizationFragment.snapshot_key == snapshot_key,
                KnowledgeOrganizationFragment.stage_key == stage_key,
                KnowledgeOrganizationFragment.model_key == model_key,
                KnowledgeOrganizationFragment.status == KnowledgeOrganizationFragmentStatus.COMPLETED,
            )
            .values(status=KnowledgeOrganizationFragmentStatus.INVALIDATED)
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return True

    async def cleanup_expired(
        self,
        db: AsyncSession,
        *,
        before: datetime,
        batch_size: int = KNOWLEDGE_ORGANIZATION_CLEANUP_BATCH_SIZE,
        uid: str | None = None,
        knowledge_base_id: int | None = None,
    ) -> int:
        # 按保留时间及用户知识库范围分批回收历史片段、阶段和快照。
        _validate_batch_size(batch_size)
        terminal_statuses = (
            KnowledgeOrganizationStageStatus.COMPLETED,
            KnowledgeOrganizationStageStatus.FAILED,
            KnowledgeOrganizationStageStatus.INVALIDATED,
        )
        stage_scope = [
            KnowledgeOrganizationStage.status.in_(terminal_statuses),
            KnowledgeOrganizationStage.completed_at.is_not(None),
            KnowledgeOrganizationStage.completed_at < before,
        ]
        fragment_scope = []
        snapshot_scope = [KnowledgeOrganizationSnapshot.created_at < before]
        if uid is not None:
            stage_scope.append(KnowledgeOrganizationStage.uid == uid)
            fragment_scope.append(KnowledgeOrganizationFragment.uid == uid)
            snapshot_scope.append(KnowledgeOrganizationSnapshot.uid == uid)
        if knowledge_base_id is not None:
            stage_scope.append(KnowledgeOrganizationStage.knowledge_base_id == knowledge_base_id)
            fragment_scope.append(KnowledgeOrganizationFragment.knowledge_base_id == knowledge_base_id)
            snapshot_scope.append(KnowledgeOrganizationSnapshot.knowledge_base_id == knowledge_base_id)

        terminal_stage_ids = select(KnowledgeOrganizationStage.id).where(*stage_scope)
        fragment_ids = list(
            (
                await db.execute(
                    select(KnowledgeOrganizationFragment.id)
                    .where(
                        *fragment_scope,
                        KnowledgeOrganizationFragment.stage_id.in_(terminal_stage_ids),
                    )
                    .order_by(KnowledgeOrganizationFragment.id)
                    .limit(batch_size)
                )
            )
            .scalars()
            .all()
        )
        if fragment_ids:
            result = await db.execute(delete(KnowledgeOrganizationFragment).where(KnowledgeOrganizationFragment.id.in_(fragment_ids)).execution_options(synchronize_session=False))
            await db.commit()
            return result.rowcount or 0

        fragment_exists = exists().where(KnowledgeOrganizationFragment.stage_id == KnowledgeOrganizationStage.id)
        stage_ids = list(
            (
                await db.execute(
                    select(KnowledgeOrganizationStage.id)
                    .where(
                        *stage_scope,
                        ~fragment_exists,
                    )
                    .order_by(KnowledgeOrganizationStage.id)
                    .limit(batch_size)
                )
            )
            .scalars()
            .all()
        )
        if stage_ids:
            result = await db.execute(delete(KnowledgeOrganizationStage).where(KnowledgeOrganizationStage.id.in_(stage_ids)).execution_options(synchronize_session=False))
            await db.commit()
            return result.rowcount or 0

        stage_exists = exists().where(KnowledgeOrganizationStage.snapshot_id == KnowledgeOrganizationSnapshot.id)
        snapshot_ids = list((await db.execute(select(KnowledgeOrganizationSnapshot.id).where(*snapshot_scope, ~stage_exists).order_by(KnowledgeOrganizationSnapshot.id).limit(batch_size))).scalars().all())
        if not snapshot_ids:
            return 0
        result = await db.execute(delete(KnowledgeOrganizationSnapshot).where(KnowledgeOrganizationSnapshot.id.in_(snapshot_ids)).execution_options(synchronize_session=False))
        await db.commit()
        return result.rowcount or 0


knowledge_organization_snapshot_crud = CRUDKnowledgeOrganizationSnapshot()
knowledge_organization_snapshot_item_crud = CRUDKnowledgeOrganizationSnapshotItem()
knowledge_organization_fragment_crud = CRUDKnowledgeOrganizationFragment()
knowledge_organization_stage_crud = CRUDKnowledgeOrganizationStage()
