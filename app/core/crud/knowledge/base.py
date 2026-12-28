"""
提供知识库、配置绑定、用户文档和向量集合归属的数据访问，支持记录锁定、索引就绪登记及集合回收记录维护。
"""

from collections.abc import Iterable

from sqlalchemy import and_, delete, exists, func, or_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import ERR_KB_COLLECTION_OWNER_CONFLICT
from app.core.crud.base import CRUDBase
from app.core.i18n import t
from app.models.knowledge_base import (
    KnowledgeBase,
    KnowledgeBaseCollectionOwner,
    KnowledgeBaseCreate,
    KnowledgeBaseDocument,
    KnowledgeBaseEmbeddingDelta,
    KnowledgeBaseIndexStatus,
    KnowledgeBaseProfileBinding,
    KnowledgeBaseType,
    KnowledgeBaseUpdate,
    KnowledgeJob,
    KnowledgeOrganizationFragment,
    KnowledgeOrganizationSnapshot,
    KnowledgeOrganizationStage,
    ManagedKnowledgeItem,
    ManagedKnowledgeRevision,
)


class CRUDKnowledgeBase(CRUDBase[KnowledgeBase, KnowledgeBaseCreate, KnowledgeBaseUpdate]):
    async def count_repair_required(self, db: AsyncSession, *, uid: str | None) -> int:
        # 统计用户范围内待修复索引的知识库数量。
        conditions = [KnowledgeBase.index_status == KnowledgeBaseIndexStatus.FAILED]
        if uid is not None:
            conditions.append(KnowledgeBase.uid == uid)
        result = await db.execute(select(func.count()).select_from(KnowledgeBase).where(*conditions))
        return int(result.scalar() or 0)

    async def list_page(
        self,
        db: AsyncSession,
        *,
        uid: str | None,
        skip: int,
        limit: int,
    ) -> tuple[list[KnowledgeBase], int]:
        # 按创建时间分页读取知识库及总数，并支持用户范围。
        conditions = () if uid is None else (KnowledgeBase.uid == uid,)
        result = await db.execute(select(KnowledgeBase).where(*conditions).order_by(KnowledgeBase.created_at.desc()).offset(skip).limit(limit))
        total_result = await db.execute(select(func.count()).select_from(KnowledgeBase).where(*conditions))
        return list(result.scalars().all()), int(total_result.scalar() or 0)

    async def list_user_by_ids(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_ids: Iterable[int],
    ) -> list[KnowledgeBase]:
        # 读取用户拥有的指定用户知识库。
        ids = tuple(dict.fromkeys(knowledge_base_ids))
        if not ids:
            return []
        result = await db.execute(
            select(KnowledgeBase).where(
                KnowledgeBase.uid == uid,
                KnowledgeBase.id.in_(ids),
                KnowledgeBase.knowledge_base_type == KnowledgeBaseType.USER,
            )
        )
        return list(result.scalars().all())

    async def get_managed_by_profile(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
    ) -> KnowledgeBase | None:
        # 读取配置对应的托管知识库。
        result = await db.execute(
            select(KnowledgeBase).where(
                KnowledgeBase.uid == uid,
                KnowledgeBase.managed_profile_id == profile_id,
                KnowledgeBase.knowledge_base_type == KnowledgeBaseType.LLM_MANAGED,
            )
        )
        return result.scalars().first()

    async def list_managed_by_uid(
        self,
        db: AsyncSession,
        *,
        uid: str,
    ) -> list[KnowledgeBase]:
        # 按编号列出用户托管知识库。
        result = await db.execute(
            select(KnowledgeBase)
            .where(
                KnowledgeBase.uid == uid,
                KnowledgeBase.knowledge_base_type == KnowledgeBaseType.LLM_MANAGED,
            )
            .order_by(KnowledgeBase.id)
        )
        return list(result.scalars().all())

    async def lock_managed_by_uid(
        self,
        db: AsyncSession,
        *,
        uid: str,
    ) -> list[KnowledgeBase]:
        # 按编号锁定用户托管知识库并读取当前记录。
        result = await db.execute(
            select(KnowledgeBase)
            .where(
                KnowledgeBase.uid == uid,
                KnowledgeBase.knowledge_base_type == KnowledgeBaseType.LLM_MANAGED,
            )
            .order_by(KnowledgeBase.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def lock_managed_by_profile(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
    ) -> KnowledgeBase | None:
        # 为指定配置的托管知识库取得变更锁并刷新读取。
        await db.execute(
            update(KnowledgeBase)
            .where(
                KnowledgeBase.uid == uid,
                KnowledgeBase.managed_profile_id == profile_id,
                KnowledgeBase.knowledge_base_type == KnowledgeBaseType.LLM_MANAGED,
            )
            .values(updated_at=KnowledgeBase.updated_at)
            .execution_options(synchronize_session=False)
        )
        await db.flush()
        refreshed = await db.execute(
            select(KnowledgeBase)
            .where(
                KnowledgeBase.uid == uid,
                KnowledgeBase.managed_profile_id == profile_id,
                KnowledgeBase.knowledge_base_type == KnowledgeBaseType.LLM_MANAGED,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return refreshed.scalars().first()

    async def lock_owned_by_id(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
    ) -> KnowledgeBase | None:
        # 按用户及编号锁定知识库供后续变更。
        await db.execute(
            update(KnowledgeBase)
            .where(
                KnowledgeBase.uid == uid,
                KnowledgeBase.id == knowledge_base_id,
            )
            .values(updated_at=KnowledgeBase.updated_at)
            .execution_options(synchronize_session=False)
        )
        await db.flush()
        result = await db.execute(
            select(KnowledgeBase)
            .where(
                KnowledgeBase.uid == uid,
                KnowledgeBase.id == knowledge_base_id,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def delete_locked(
        self,
        db: AsyncSession,
        *,
        knowledge_base: KnowledgeBase,
        commit: bool = True,
    ) -> None:
        # 按事务参数清理已锁定知识库记录。
        await db.delete(knowledge_base)
        if commit:
            await db.commit()
        else:
            await db.flush()

    async def delete_by_uid(self, db: AsyncSession, *, uid: str) -> int:
        # 回收用户知识库及整理、作业、主数据和绑定记录，返回知识库数量。
        knowledge_base_result = await db.execute(delete(KnowledgeBase).where(KnowledgeBase.uid == uid))
        await db.execute(delete(KnowledgeOrganizationFragment).where(KnowledgeOrganizationFragment.uid == uid))
        await db.execute(delete(KnowledgeOrganizationStage).where(KnowledgeOrganizationStage.uid == uid))
        await db.execute(delete(KnowledgeJob).where(KnowledgeJob.uid == uid))
        await db.execute(delete(ManagedKnowledgeRevision).where(ManagedKnowledgeRevision.uid == uid))
        await db.execute(delete(ManagedKnowledgeItem).where(ManagedKnowledgeItem.uid == uid))
        await db.execute(delete(KnowledgeBaseEmbeddingDelta).where(KnowledgeBaseEmbeddingDelta.uid == uid))
        await db.execute(delete(KnowledgeBaseProfileBinding).where(KnowledgeBaseProfileBinding.uid == uid))
        await db.execute(delete(KnowledgeOrganizationSnapshot).where(KnowledgeOrganizationSnapshot.uid == uid))
        await db.flush()
        return int(knowledge_base_result.rowcount or 0)

    async def mark_managed_initial_index_ready(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        active_collection_name: str,
        commit: bool = True,
    ) -> bool:
        # 核对托管知识库及当前集合归属，处理首次索引就绪登记。
        result = await db.execute(
            update(KnowledgeBase)
            .where(
                KnowledgeBase.uid == uid,
                KnowledgeBase.id == knowledge_base_id,
                KnowledgeBase.knowledge_base_type == KnowledgeBaseType.LLM_MANAGED,
                KnowledgeBase.active_collection_name == active_collection_name,
                KnowledgeBase.index_status == KnowledgeBaseIndexStatus.PENDING,
            )
            .values(index_status=KnowledgeBaseIndexStatus.READY)
            .execution_options(synchronize_session=False)
        )
        changed = (result.rowcount or 0) == 1
        if not changed:
            current = await db.execute(
                select(KnowledgeBase.id).where(
                    KnowledgeBase.uid == uid,
                    KnowledgeBase.id == knowledge_base_id,
                    KnowledgeBase.knowledge_base_type == KnowledgeBaseType.LLM_MANAGED,
                    KnowledgeBase.active_collection_name == active_collection_name,
                )
            )
            if current.scalar_one_or_none() is None:
                if commit:
                    await db.rollback()
                return False
        if commit:
            await db.commit()
        else:
            await db.flush()
        return True

    async def list_recall_sources_by_profile(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
        include_managed: bool = True,
    ) -> list[KnowledgeBase]:
        """列出当前 Profile 有已发布内容且索引可用的知识来源。"""
        user_binding_exists = exists(
            select(KnowledgeBaseProfileBinding.knowledge_base_id).where(
                KnowledgeBaseProfileBinding.uid == uid,
                KnowledgeBaseProfileBinding.profile_id == profile_id,
                KnowledgeBaseProfileBinding.knowledge_base_id == KnowledgeBase.id,
            )
        )
        user_document_exists = exists(
            select(KnowledgeBaseDocument.id).where(
                KnowledgeBaseDocument.knowledge_base_id == KnowledgeBase.id,
            )
        )
        source_conditions = [
            and_(
                KnowledgeBase.knowledge_base_type == KnowledgeBaseType.USER,
                user_binding_exists,
                user_document_exists,
            )
        ]
        if include_managed:
            managed_item_exists = exists(
                select(ManagedKnowledgeItem.id).where(
                    ManagedKnowledgeItem.uid == uid,
                    ManagedKnowledgeItem.knowledge_base_id == KnowledgeBase.id,
                    ManagedKnowledgeItem.deleted_at.is_(None),
                    ManagedKnowledgeItem.is_recallable.is_(True),
                    ManagedKnowledgeItem.indexed_version == ManagedKnowledgeItem.version,
                )
            )
            source_conditions.append(
                and_(
                    KnowledgeBase.knowledge_base_type == KnowledgeBaseType.LLM_MANAGED,
                    KnowledgeBase.managed_profile_id == profile_id,
                    managed_item_exists,
                )
            )

        result = await db.execute(
            select(KnowledgeBase)
            .where(
                KnowledgeBase.uid == uid,
                KnowledgeBase.index_status == KnowledgeBaseIndexStatus.READY,
                or_(*source_conditions),
            )
            .order_by(KnowledgeBase.id.asc())
        )
        return list(result.scalars().all())

    async def list_by_embedding_channel_reference(
        self,
        db: AsyncSession,
        *,
        embedding_channel_id: int,
    ) -> list[KnowledgeBase]:
        """列出当前生效或目标嵌入配置引用指定渠道的知识库。"""
        active_incomplete = or_(
            KnowledgeBase.active_embedding_channel_id.is_(None),
            KnowledgeBase.active_embedding_model_id.is_(None),
            KnowledgeBase.active_collection_name.is_(None),
        )
        result = await db.execute(
            select(KnowledgeBase).where(
                or_(
                    and_(
                        ~active_incomplete,
                        KnowledgeBase.active_embedding_channel_id == embedding_channel_id,
                    ),
                    KnowledgeBase.target_embedding_channel_id == embedding_channel_id,
                    and_(
                        active_incomplete,
                        KnowledgeBase.embedding_channel_id == embedding_channel_id,
                    ),
                )
            )
        )
        return list(result.scalars().all())


knowledge_base_crud = CRUDKnowledgeBase(KnowledgeBase)


class CRUDKnowledgeBaseProfileBinding:
    async def list_profile_ids_by_knowledge_base(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
    ) -> list[int]:
        # 读取知识库绑定的配置编号。
        result = await db.execute(
            select(KnowledgeBaseProfileBinding.profile_id).where(
                KnowledgeBaseProfileBinding.uid == uid,
                KnowledgeBaseProfileBinding.knowledge_base_id == knowledge_base_id,
            )
        )
        return list(result.scalars().all())

    async def list_user_knowledge_bases_by_profile(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
    ) -> list[KnowledgeBase]:
        # 读取配置绑定的用户知识库。
        result = await db.execute(
            select(KnowledgeBase)
            .join(
                KnowledgeBaseProfileBinding,
                KnowledgeBaseProfileBinding.knowledge_base_id == KnowledgeBase.id,
            )
            .where(
                KnowledgeBaseProfileBinding.uid == uid,
                KnowledgeBaseProfileBinding.profile_id == profile_id,
                KnowledgeBase.uid == uid,
                KnowledgeBase.knowledge_base_type == KnowledgeBaseType.USER,
            )
            .order_by(KnowledgeBase.id.asc())
        )
        return list(result.scalars().all())

    async def get(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        profile_id: int,
    ) -> KnowledgeBaseProfileBinding | None:
        # 读取用户知识库与配置的指定绑定。
        result = await db.execute(
            select(KnowledgeBaseProfileBinding).where(
                KnowledgeBaseProfileBinding.uid == uid,
                KnowledgeBaseProfileBinding.knowledge_base_id == knowledge_base_id,
                KnowledgeBaseProfileBinding.profile_id == profile_id,
            )
        )
        return result.scalars().first()

    async def lock(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        profile_id: int,
    ) -> KnowledgeBaseProfileBinding | None:
        # 锁定指定绑定并读取当前记录。
        result = await db.execute(
            update(KnowledgeBaseProfileBinding)
            .where(
                KnowledgeBaseProfileBinding.uid == uid,
                KnowledgeBaseProfileBinding.knowledge_base_id == knowledge_base_id,
                KnowledgeBaseProfileBinding.profile_id == profile_id,
            )
            .values(profile_id=KnowledgeBaseProfileBinding.profile_id)
            .execution_options(synchronize_session=False)
        )
        if (result.rowcount or 0) != 1:
            return None
        await db.flush()
        refreshed = await db.execute(
            select(KnowledgeBaseProfileBinding)
            .where(
                KnowledgeBaseProfileBinding.uid == uid,
                KnowledgeBaseProfileBinding.knowledge_base_id == knowledge_base_id,
                KnowledgeBaseProfileBinding.profile_id == profile_id,
            )
            .execution_options(populate_existing=True)
        )
        return refreshed.scalars().first()

    async def create(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        profile_id: int,
    ) -> KnowledgeBaseProfileBinding:
        # 创建并暂存绑定记录。
        binding = KnowledgeBaseProfileBinding(
            uid=uid,
            knowledge_base_id=knowledge_base_id,
            profile_id=profile_id,
        )
        db.add(binding)
        await db.flush()
        await db.refresh(binding)
        return binding

    async def delete_user_by_profile(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
        commit: bool = False,
    ) -> int:
        # 清理配置与用户知识库的绑定，返回数量。
        user_knowledge_base_ids = select(KnowledgeBase.id).where(
            KnowledgeBase.uid == uid,
            KnowledgeBase.knowledge_base_type == KnowledgeBaseType.USER,
        )
        result = await db.execute(
            delete(KnowledgeBaseProfileBinding).where(
                KnowledgeBaseProfileBinding.uid == uid,
                KnowledgeBaseProfileBinding.profile_id == profile_id,
                KnowledgeBaseProfileBinding.knowledge_base_id.in_(user_knowledge_base_ids),
            )
        )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return int(result.rowcount or 0)


knowledge_base_profile_binding_crud = CRUDKnowledgeBaseProfileBinding()


class CRUDKnowledgeBaseDocument:
    async def create(
        self,
        db: AsyncSession,
        *,
        values: dict,
        commit: bool = True,
    ) -> KnowledgeBaseDocument:
        # 校验并保存用户文档记录。
        document = KnowledgeBaseDocument.model_validate(values)
        db.add(document)
        if commit:
            await db.commit()
        else:
            await db.flush()
        await db.refresh(document)
        return document

    async def list_page(
        self,
        db: AsyncSession,
        *,
        knowledge_base_id: int,
        skip: int,
        limit: int,
    ) -> tuple[list[KnowledgeBaseDocument], int]:
        # 按创建时间分页读取知识库文档及总数。
        condition = KnowledgeBaseDocument.knowledge_base_id == knowledge_base_id
        result = await db.execute(select(KnowledgeBaseDocument).where(condition).order_by(KnowledgeBaseDocument.created_at.desc()).offset(skip).limit(limit))
        total_result = await db.execute(select(func.count()).select_from(KnowledgeBaseDocument).where(condition))
        return list(result.scalars().all()), int(total_result.scalar() or 0)

    async def get_by_knowledge_base(
        self,
        db: AsyncSession,
        *,
        knowledge_base_id: int,
        document_id: int,
    ) -> KnowledgeBaseDocument | None:
        # 按知识库及文档编号读取文档。
        result = await db.execute(
            select(KnowledgeBaseDocument).where(
                KnowledgeBaseDocument.id == document_id,
                KnowledgeBaseDocument.knowledge_base_id == knowledge_base_id,
            )
        )
        return result.scalars().first()

    async def list_by_recall_references(
        self,
        db: AsyncSession,
        *,
        knowledge_base_id: int,
        document_ids: Iterable[int] = (),
        document_uuids: Iterable[str] = (),
    ) -> list[KnowledgeBaseDocument]:
        # 按召回中的编号或文档标识还原主数据。
        ids = tuple(document_ids)
        uuids = tuple(document_uuids)
        reference_conditions = []
        if ids:
            reference_conditions.append(KnowledgeBaseDocument.id.in_(ids))
        if uuids:
            reference_conditions.append(KnowledgeBaseDocument.metadata_["document_uuid"].as_string().in_(uuids))
        if not reference_conditions:
            return []

        result = await db.execute(
            select(KnowledgeBaseDocument).where(
                KnowledgeBaseDocument.knowledge_base_id == knowledge_base_id,
                or_(*reference_conditions),
            )
        )
        return list(result.scalars().all())

    async def delete(
        self,
        db: AsyncSession,
        *,
        document: KnowledgeBaseDocument,
        commit: bool = True,
    ) -> None:
        # 按事务参数清理文档记录。
        await db.delete(document)
        if commit:
            await db.commit()
        else:
            await db.flush()


knowledge_base_document_crud = CRUDKnowledgeBaseDocument()


class CRUDKnowledgeBaseCollectionOwner:
    async def requeue_orphan(
        self,
        db: AsyncSession,
        *,
        collection_name: str,
        commit: bool = True,
    ) -> int:
        # 登记集合回收请求或推进清理版本，返回当前版本。
        name = collection_name.strip()
        if not name:
            raise ValueError(t(ERR_KB_COLLECTION_OWNER_CONFLICT, collection_name=collection_name))

        async def bump_existing() -> int | None:
            # 为已进入回收流程的集合推进版本并初始化进度。
            result = await db.execute(
                update(KnowledgeBaseCollectionOwner)
                .where(
                    KnowledgeBaseCollectionOwner.collection_name == name,
                    KnowledgeBaseCollectionOwner.knowledge_base_id.is_(None),
                )
                .values(
                    cleanup_revision=KnowledgeBaseCollectionOwner.cleanup_revision + 1,
                    cleanup_attempt_count=0,
                    cleanup_error=None,
                    updated_at=func.now(),
                )
                .execution_options(synchronize_session=False)
            )
            if (result.rowcount or 0) != 1:
                return None
            revision = await db.scalar(
                select(KnowledgeBaseCollectionOwner.cleanup_revision).where(
                    KnowledgeBaseCollectionOwner.collection_name == name,
                    KnowledgeBaseCollectionOwner.knowledge_base_id.is_(None),
                )
            )
            return int(revision) if revision is not None else None

        revision = await bump_existing()
        if revision is None:
            try:
                async with db.begin_nested():
                    owner = KnowledgeBaseCollectionOwner(
                        collection_name=name,
                        knowledge_base_id=None,
                        cleanup_revision=1,
                    )
                    db.add(owner)
                    await db.flush()
                    revision = owner.cleanup_revision
            except IntegrityError:
                revision = await bump_existing()
                if revision is None:
                    raise ValueError(t(ERR_KB_COLLECTION_OWNER_CONFLICT, collection_name=name))

        if commit:
            await db.commit()
        else:
            await db.flush()
        return revision

    async def enqueue(
        self,
        db: AsyncSession,
        *,
        knowledge_base_id: int,
        collection_names: Iterable[str | None],
        commit: bool = False,
    ) -> list[str]:
        # 登记知识库拥有的集合并复用同归属记录。
        names = list(dict.fromkeys(name for name in collection_names if name))
        if not names:
            return []

        result = await db.execute(select(KnowledgeBaseCollectionOwner).where(KnowledgeBaseCollectionOwner.collection_name.in_(names)))
        owners_by_name = {owner.collection_name: owner for owner in result.scalars().all()}

        for name in names:
            owner = owners_by_name.get(name)
            if owner is not None and owner.knowledge_base_id != knowledge_base_id:
                raise ValueError(t(ERR_KB_COLLECTION_OWNER_CONFLICT, collection_name=name))

        for name in names:
            owner = owners_by_name.get(name)
            if owner is None:
                db.add(
                    KnowledgeBaseCollectionOwner(
                        collection_name=name,
                        knowledge_base_id=knowledge_base_id,
                    )
                )

        await db.flush()
        if commit:
            await db.commit()

        return names

    async def list_pending(
        self,
        db: AsyncSession,
        *,
        limit: int = 100,
    ) -> list[KnowledgeBaseCollectionOwner]:
        # 按更新时间读取已进入回收流程的集合。
        if limit <= 0:
            return []

        result = await db.execute(select(KnowledgeBaseCollectionOwner).where(KnowledgeBaseCollectionOwner.knowledge_base_id.is_(None)).order_by(KnowledgeBaseCollectionOwner.updated_at, KnowledgeBaseCollectionOwner.collection_name).limit(limit))
        return list(result.scalars().all())

    async def mark_succeeded(
        self,
        db: AsyncSession,
        *,
        collection_name: str,
        expected_revision: int,
        commit: bool = True,
    ) -> bool:
        # 按预期清理版本回收已完成处理的集合记录。
        result = await db.execute(
            delete(KnowledgeBaseCollectionOwner).where(
                KnowledgeBaseCollectionOwner.collection_name == collection_name,
                KnowledgeBaseCollectionOwner.knowledge_base_id.is_(None),
                KnowledgeBaseCollectionOwner.cleanup_revision == expected_revision,
            )
        )
        if commit:
            await db.commit()

        return result.rowcount > 0

    async def mark_failed(
        self,
        db: AsyncSession,
        *,
        collection_name: str,
        expected_revision: int,
        error: str,
        commit: bool = True,
    ) -> bool:
        # 按预期清理版本记录处理诊断并累计尝试数。
        result = await db.execute(
            update(KnowledgeBaseCollectionOwner)
            .where(
                KnowledgeBaseCollectionOwner.collection_name == collection_name,
                KnowledgeBaseCollectionOwner.knowledge_base_id.is_(None),
                KnowledgeBaseCollectionOwner.cleanup_revision == expected_revision,
            )
            .values(
                cleanup_attempt_count=KnowledgeBaseCollectionOwner.cleanup_attempt_count + 1,
                cleanup_error=error,
                updated_at=func.now(),
            )
        )
        if commit:
            await db.commit()

        return result.rowcount > 0


knowledge_base_collection_owner_crud = CRUDKnowledgeBaseCollectionOwner()
