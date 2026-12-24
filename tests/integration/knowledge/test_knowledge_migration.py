from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from fastapi import HTTPException
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.core.knowledge.embedding_migration as embedding_migration_module
import app.core.knowledge_jobs.migration_build as migration_build_module
import app.core.knowledge_jobs.migration_handlers as migration_handlers_module
import app.core.knowledge_jobs.migration_prepare as migration_prepare_module
import app.core.knowledge_jobs.migration_switch as migration_switch_module
from app.core.constants import ERR_PROFILE_EMBEDDING_CHANNEL_NOT_FOUND
from app.core.crud.knowledge.job import knowledge_job_crud
from app.core.embedding.common import EmbeddingRuntimeConfig
from app.core.embedding.knowledge_base_runtime import resolve_active_knowledge_base_embedding
from app.core.exceptions import ParameterException
from app.core.knowledge.embedding_migration import submit_managed_knowledge_base_migrations_for_memory_revision
from app.core.knowledge.managed import managed_knowledge_service
from app.core.knowledge.migration import record_knowledge_base_migration_change
from app.core.knowledge_jobs.consumer import KnowledgeJobConsumer
from app.core.knowledge_jobs.executor import KnowledgeJobExecutionContext, KnowledgeJobExecutor, KnowledgeJobRetryableError
from app.core.knowledge_jobs.handlers import create_default_knowledge_job_executor
from app.core.knowledge_jobs.manager import KnowledgeJobTargetBusyError
from app.core.knowledge_jobs.migration import (
    prepare_knowledge_base_embedding_migration,
)
from app.core.retrieval import collection_index
from app.core.retrieval.schemas import RetrievalChunk
from app.models.channel import ModelChannel
from app.models.knowledge_base import (
    KnowledgeBase,
    KnowledgeBaseCollectionOwner,
    KnowledgeBaseDocument,
    KnowledgeBaseEmbeddingDelta,
    KnowledgeBaseMigrationDeltaAction,
    KnowledgeBaseMigrationDeltaStatus,
    KnowledgeBaseMigrationSourceType,
    KnowledgeBaseMigrationStatus,
    KnowledgeBaseOldCollectionCleanupStatus,
    KnowledgeBaseType,
    KnowledgeJob,
    KnowledgeJobOperation,
    KnowledgeJobStatus,
    ManagedKnowledgeActorType,
    ManagedKnowledgeItem,
    ManagedKnowledgeRevision,
    ManagedKnowledgeSourceType,
)
from app.models.profile import Profile
from app.models.prompt import PromptLibrary
from app.models.retrieval import CollectionSearchToken
from app.providers.database.time import get_database_time
from app.providers.vector.chroma import CollectionValidationResult

_TABLES = (
    PromptLibrary.__table__,
    ModelChannel.__table__,
    Profile.__table__,
    KnowledgeBase.__table__,
    KnowledgeBaseCollectionOwner.__table__,
    KnowledgeBaseDocument.__table__,
    ManagedKnowledgeItem.__table__,
    ManagedKnowledgeRevision.__table__,
    KnowledgeJob.__table__,
    KnowledgeBaseEmbeddingDelta.__table__,
)


def _embedding_config(
    channel_id: int,
    model_id: str,
    *,
    declared_dimensions: int | None = 3,
) -> EmbeddingRuntimeConfig:
    return EmbeddingRuntimeConfig(
        channel_id=channel_id,
        channel_name="migration-embedding",
        model_id=model_id,
        declared_dimensions=declared_dimensions,
        protocol="openai_embedding",
        timeout=30.0,
        base_url="https://embedding.invalid/v1",
        api_key="test-key",
    )


@pytest_asyncio.fixture
async def migration_database(database_factory) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    async with database_factory(tables=_TABLES, foreign_keys=True) as session_factory:
        yield session_factory


class _VectorBackend:
    def __init__(self) -> None:
        self.collections: dict[str, dict[str, object]] = {}
        self.delete_failures: dict[str, int] = {}

    async def get_or_create(self, name: str, metadata=None, distance=None):
        collection = self.collections.setdefault(
            name,
            {"metadata": dict(metadata or {}), "items": {}},
        )
        if metadata:
            collection["metadata"] = dict(metadata)
        return collection

    async def upsert(
        self,
        name: str,
        item_ids,
        documents,
        embeddings,
        metadatas,
        batch_size=100,
    ) -> int:
        del batch_size
        collection = self.collections.setdefault(
            name,
            {"metadata": {}, "items": {}},
        )
        items = collection["items"]
        assert isinstance(items, dict)
        for item_id, document, embedding, metadata in zip(
            item_ids,
            documents,
            embeddings,
            metadatas,
            strict=True,
        ):
            items[item_id] = {
                "document": document,
                "embedding": list(embedding),
                "metadata": dict(metadata),
            }
        return len(item_ids)

    async def delete_items(self, name: str, item_ids, batch_size=100) -> int:
        del batch_size
        collection = self.collections.get(name)
        if collection is None:
            return 0
        items = collection["items"]
        assert isinstance(items, dict)
        for item_id in item_ids:
            items.pop(item_id, None)
        return len(item_ids)

    async def list_items(self, name: str, offset=0, limit=None, include=None):
        del include
        collection = self.collections.get(name, {"items": {}})
        items = collection["items"]
        assert isinstance(items, dict)
        rows = list(items.items())
        rows = rows[offset:] if limit is None else rows[offset : offset + limit]
        return {
            "ids": [item_id for item_id, _ in rows],
            "documents": [item["document"] for _, item in rows],
            "metadatas": [item["metadata"] for _, item in rows],
            "embeddings": [item["embedding"] for _, item in rows],
        }

    async def validate(
        self,
        name: str,
        expected_count=None,
        expected_metadata=None,
        expected_dimension=None,
        sample_size=1,
    ) -> CollectionValidationResult:
        del sample_size
        collection = self.collections.get(name)
        if collection is None:
            return CollectionValidationResult(
                exists=False,
                valid=False,
                count=None,
                metadata=None,
                sample_dimension=None,
                errors=("collection_not_found",),
            )
        items = collection["items"]
        metadata = collection["metadata"]
        assert isinstance(items, dict)
        assert isinstance(metadata, dict)
        errors: list[str] = []
        if expected_count is not None and len(items) != expected_count:
            errors.append("count_mismatch")
        for key, value in (expected_metadata or {}).items():
            if metadata.get(key) != value:
                errors.append(f"metadata_mismatch:{key}")
        sample_dimension = None
        if items:
            sample_dimension = len(next(iter(items.values()))["embedding"])
            if expected_dimension is not None and sample_dimension != expected_dimension:
                errors.append("dimension_mismatch")
        elif expected_dimension is not None and expected_count:
            errors.append("sample_dimension_missing")
        return CollectionValidationResult(
            exists=True,
            valid=not errors,
            count=len(items),
            metadata=dict(metadata),
            sample_dimension=sample_dimension,
            errors=tuple(errors),
        )

    async def query(self, name: str, query_embedding, n_results=1, include=None):
        del query_embedding, include
        collection = self.collections.get(name, {"items": {}})
        items = collection["items"]
        assert isinstance(items, dict)
        item_ids = list(items)[:n_results]
        return {"ids": [item_ids]}

    async def delete_collection(self, name: str) -> None:
        remaining = self.delete_failures.get(name, 0)
        if remaining > 0:
            self.delete_failures[name] = remaining - 1
            raise RuntimeError("delete failed")
        self.collections.pop(name, None)


async def _create_container(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    uid: str = "user-1",
    knowledge_base_type: KnowledgeBaseType = KnowledgeBaseType.USER,
) -> KnowledgeBase:
    async with session_factory() as db:
        channel = ModelChannel(
            name=f"embedding-{uid}",
            api_key="enc:v1:test-api-key",
            base_url="https://embedding.invalid/v1",
            model_ids=[],
        )
        db.add(channel)
        await db.flush()

        managed_profile_id = None
        if knowledge_base_type == KnowledgeBaseType.LLM_MANAGED:
            library = PromptLibrary(name=f"prompts-{uid}", uid=uid, content="prompt")
            db.add(library)
            await db.flush()
            profile = Profile(
                name=f"profile-{uid}",
                uid=uid,
                prompt_id=library.id,
                configs={},
            )
            db.add(profile)
            await db.flush()
            managed_profile_id = profile.id

        kb = KnowledgeBase(
            uid=uid,
            name="knowledge_migration",
            embedding_channel_id=channel.id,
            embedding_model_id="embedding-v1",
            embedding_dimensions=2,
            collection_name=f"kb-{uid}-legacy",
            knowledge_base_type=knowledge_base_type,
            managed_profile_id=managed_profile_id,
            active_embedding_channel_id=channel.id,
            active_embedding_model_id="embedding-v1",
            active_embedding_dimensions=2,
            active_embedding_signature="signature-v1",
            active_embedding_revision=1,
            active_collection_name=f"kb-{uid}-active",
            index_revision=1,
        )
        db.add(kb)
        await db.commit()
        await db.refresh(kb)
        return kb


async def _claim(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    uid: str,
    job_id: int,
    owner: str,
) -> KnowledgeJob:
    async with session_factory() as db:
        claimed = await knowledge_job_crud.try_claim(
            db,
            uid=uid,
            job_id=job_id,
            owner=owner,
            lease_seconds=60,
        )
    assert claimed is not None
    return claimed


def _patch_migration_backend(monkeypatch, backend: _VectorBackend) -> None:
    async def _load_config(_db, channel_id, model_id, **_kwargs):
        return _embedding_config(channel_id, model_id)

    async def _embed(_config, texts, batch_size=16, dimensions=None, **_kwargs):
        del batch_size
        size = dimensions or 3
        return [[float(index + 1) for index in range(size)] for _ in texts]

    monkeypatch.setattr(migration_prepare_module, "load_embedding_runtime_config", _load_config)
    monkeypatch.setattr(migration_build_module, "embed_texts_with_config", _embed)
    monkeypatch.setattr(migration_switch_module, "embed_texts_with_config", _embed)
    monkeypatch.setattr(migration_prepare_module, "async_get_or_create_collection", backend.get_or_create)
    monkeypatch.setattr(migration_build_module, "async_upsert_collection_items", backend.upsert)
    monkeypatch.setattr(migration_build_module, "async_delete_collection_items", backend.delete_items)
    monkeypatch.setattr(migration_build_module, "async_get_collection_items", backend.list_items)
    monkeypatch.setattr(migration_switch_module, "async_get_collection_items", backend.list_items)
    monkeypatch.setattr(migration_switch_module, "async_validate_collection", backend.validate)
    monkeypatch.setattr(migration_switch_module, "async_query_collection", backend.query)
    monkeypatch.setattr(migration_handlers_module, "async_validate_collection", backend.validate)
    monkeypatch.setattr(migration_handlers_module, "async_delete_collection", backend.delete_collection)
    monkeypatch.setattr(migration_handlers_module, "async_delete_collection_if_exists", backend.delete_collection)


@pytest.mark.asyncio
async def test_migration_rebuilds_user_documents_and_switches_only_after_validation(
    migration_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    backend = _VectorBackend()
    _patch_migration_backend(monkeypatch, backend)
    kb = await _create_container(migration_database)

    async with migration_database() as db:
        document = KnowledgeBaseDocument(
            knowledge_base_id=kb.id,
            filename="guide.txt",
            content="alpha beta gamma",
            chunk_size=8,
            chunk_overlap=2,
            batch_size=2,
            chunk_count=1,
            chunk_ids=["legacy-doc-vector"],
            metadata_={"document_uuid": "legacy-doc"},
        )
        db.add(document)
        await db.commit()

    async with migration_database() as db:
        job = await prepare_knowledge_base_embedding_migration(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
            target_channel_id=kb.active_embedding_channel_id,
            target_model_id="embedding-v2",
            target_dimensions=3,
            target_signature="signature-v2",
            target_collection_name="knowledge_migration-user-target",
            dedupe_key="knowledge_migration-user-migration",
        )

    assert job.id is not None
    async with migration_database() as db:
        current = await db.get(KnowledgeBase, kb.id)
        assert current is not None
        assert resolve_active_knowledge_base_embedding(current).collection_name == kb.active_collection_name
        assert current.target_collection_name == "knowledge_migration-user-target"
        assert current.migration_status == KnowledgeBaseMigrationStatus.PREPARING

    claimed = await _claim(
        migration_database,
        uid=kb.uid,
        job_id=job.id,
        owner="knowledge_migration-worker",
    )
    executor = create_default_knowledge_job_executor(session_factory=migration_database)
    execution = await executor.execute_claimed(claimed, "knowledge_migration-worker")
    assert execution.finalized is True

    async with migration_database() as db:
        current = await db.get(KnowledgeBase, kb.id)
        migrated_document = await db.get(KnowledgeBaseDocument, document.id)
        migration_job = await knowledge_job_crud.get_by_id(
            db,
            uid=kb.uid,
            job_id=job.id,
        )
        cleanup_job = await db.scalar(
            select(KnowledgeJob).where(
                KnowledgeJob.parent_job_id == job.id,
                KnowledgeJob.operation == KnowledgeJobOperation.OLD_COLLECTION_CLEANUP,
            )
        )

    assert current is not None
    assert current.active_collection_name == "knowledge_migration-user-target"
    assert current.active_embedding_model_id == "embedding-v2"
    assert current.active_embedding_dimensions == 3
    assert current.migration_status == KnowledgeBaseMigrationStatus.SUCCEEDED
    assert current.old_collection_name == kb.active_collection_name
    assert current.old_collection_cleanup_status == KnowledgeBaseOldCollectionCleanupStatus.PENDING
    assert migration_job is not None and migration_job.status == KnowledgeJobStatus.SUCCEEDED
    assert cleanup_job is not None and cleanup_job.status == KnowledgeJobStatus.PENDING
    assert migrated_document is not None
    assert migrated_document.chunk_ids
    assert all(item_id.startswith(f"kbm_doc_{kb.id}_{document.id}_r2_") for item_id in migrated_document.chunk_ids)
    target_items = backend.collections["knowledge_migration-user-target"]["items"]
    assert isinstance(target_items, dict)
    assert set(target_items) == set(migrated_document.chunk_ids)


@pytest.mark.asyncio
async def test_migration_applies_monotonic_delta_for_new_document_after_snapshot(
    migration_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.knowledge_jobs import migration as migration_module

    backend = _VectorBackend()
    _patch_migration_backend(monkeypatch, backend)
    kb = await _create_container(migration_database, uid="delta-user")

    async with migration_database() as db:
        job = await prepare_knowledge_base_embedding_migration(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
            target_channel_id=kb.active_embedding_channel_id,
            target_model_id="embedding-v2",
            target_dimensions=3,
            target_signature="signature-v2",
            target_collection_name="knowledge_migration-delta-target",
            dedupe_key="knowledge_migration-delta-migration",
        )
    assert job.id is not None
    claimed = await _claim(
        migration_database,
        uid=kb.uid,
        job_id=job.id,
        owner="knowledge_migration-delta-worker",
    )
    context = KnowledgeJobExecutionContext(
        job=claimed,
        worker_id="knowledge_migration-delta-worker",
        session_factory=migration_database,
    )
    await migration_prepare_module._prepare_migration(context, claimed.payload)

    async with migration_database() as db:
        locked = await migration_module.lock_migrating_knowledge_base(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
        )
        assert locked is not None
        document = KnowledgeBaseDocument(
            knowledge_base_id=kb.id,
            filename="late.txt",
            content="late document content",
            chunk_size=10,
            chunk_overlap=2,
            batch_size=2,
            chunk_count=0,
            chunk_ids=[],
            metadata_={},
        )
        db.add(document)
        await db.flush()
        await record_knowledge_base_migration_change(
            db,
            knowledge_base=locked,
            source_type=KnowledgeBaseMigrationSourceType.USER_DOCUMENT,
            source_id=document.id,
            action=KnowledgeBaseMigrationDeltaAction.UPSERT,
        )
        await db.commit()

    async with migration_database() as db:
        current = await db.get(KnowledgeBase, kb.id)
        deltas = list((await db.execute(select(KnowledgeBaseEmbeddingDelta).where(KnowledgeBaseEmbeddingDelta.migration_job_id == job.id))).scalars().all())
    assert current is not None
    assert current.migration_delta_high_watermark == 1
    assert [delta.sequence for delta in deltas] == [1]
    assert deltas[0].status == KnowledgeBaseMigrationDeltaStatus.PENDING

    execution = await migration_module.handle_embedding_migration(context)
    assert execution.finalized is True

    async with migration_database() as db:
        current = await db.get(KnowledgeBase, kb.id)
        migrated_document = await db.get(KnowledgeBaseDocument, document.id)
        delta = await db.scalar(
            select(KnowledgeBaseEmbeddingDelta).where(
                KnowledgeBaseEmbeddingDelta.migration_job_id == job.id,
                KnowledgeBaseEmbeddingDelta.sequence == 1,
            )
        )
    assert current is not None
    assert current.migration_delta_applied_watermark == 1
    assert migrated_document is not None
    assert set(migrated_document.chunk_ids).issubset(set(backend.collections["knowledge_migration-delta-target"]["items"]))
    assert delta is not None and delta.status == KnowledgeBaseMigrationDeltaStatus.APPLIED


@pytest.mark.asyncio
async def test_managed_knowledge_mutation_automatically_records_migration_delta(
    migration_database: async_sessionmaker[AsyncSession],
) -> None:
    kb = await _create_container(
        migration_database,
        uid="managed-delta-user",
        knowledge_base_type=KnowledgeBaseType.LLM_MANAGED,
    )
    async with migration_database() as db:
        job = await prepare_knowledge_base_embedding_migration(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
            target_channel_id=kb.active_embedding_channel_id,
            target_model_id="embedding-v2",
            target_dimensions=3,
            target_signature="signature-v2",
            target_collection_name="knowledge_migration-managed-target",
            dedupe_key="knowledge_migration-managed-migration",
        )
        mutation = await managed_knowledge_service.create(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
            knowledge_key="managed.delta",
            content="managed content written while migration is active",
            source_type=ManagedKnowledgeSourceType.USER_API,
            actor=ManagedKnowledgeActorType.USER,
        )

    assert job.id is not None
    assert mutation.item is not None and mutation.item.id is not None
    async with migration_database() as db:
        current = await db.get(KnowledgeBase, kb.id)
        delta = await db.scalar(
            select(KnowledgeBaseEmbeddingDelta).where(
                KnowledgeBaseEmbeddingDelta.migration_job_id == job.id,
                KnowledgeBaseEmbeddingDelta.sequence == 1,
            )
        )
    assert current is not None
    assert current.migration_delta_high_watermark == 1
    assert delta is not None
    assert delta.source_type == KnowledgeBaseMigrationSourceType.MANAGED_KNOWLEDGE
    assert delta.source_id == mutation.item.id
    assert delta.action == KnowledgeBaseMigrationDeltaAction.UPSERT


@pytest.mark.asyncio
async def test_managed_update_and_delete_record_monotonic_migration_deltas(
    migration_database: async_sessionmaker[AsyncSession],
) -> None:
    kb = await _create_container(
        migration_database,
        uid="managed-update-delete-user",
        knowledge_base_type=KnowledgeBaseType.LLM_MANAGED,
    )
    async with migration_database() as db:
        created = await managed_knowledge_service.create(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
            knowledge_key="managed.change",
            content="managed version one",
            source_type=ManagedKnowledgeSourceType.USER_API,
            actor=ManagedKnowledgeActorType.USER,
        )
    assert created.item is not None and created.item.id is not None

    async with migration_database() as db:
        job = await prepare_knowledge_base_embedding_migration(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
            target_channel_id=kb.active_embedding_channel_id,
            target_model_id="embedding-v2",
            target_dimensions=3,
            target_signature="signature-v2",
            target_collection_name="knowledge_migration-managed-change-target",
            dedupe_key="knowledge_migration-managed-change-migration",
        )
        updated = await managed_knowledge_service.update(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
            knowledge_id=created.item.id,
            expected_version=1,
            knowledge_key="managed.change",
            content="managed version two",
            source_type=ManagedKnowledgeSourceType.USER_API,
            actor=ManagedKnowledgeActorType.USER,
        )
        assert updated.item is not None
        updated_version = updated.item.version
        deleted = await managed_knowledge_service.delete(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
            knowledge_id=created.item.id,
            expected_version=updated_version,
            source_type=ManagedKnowledgeSourceType.USER_API,
            actor=ManagedKnowledgeActorType.USER,
        )
    assert job.id is not None
    assert deleted.item is not None

    async with migration_database() as db:
        current = await db.get(KnowledgeBase, kb.id)
        deltas = list((await db.execute(select(KnowledgeBaseEmbeddingDelta).where(KnowledgeBaseEmbeddingDelta.migration_job_id == job.id).order_by(KnowledgeBaseEmbeddingDelta.sequence.asc()))).scalars().all())
    assert current is not None
    assert current.migration_delta_high_watermark == 2
    assert [delta.sequence for delta in deltas] == [1, 2]
    assert [delta.action for delta in deltas] == [
        KnowledgeBaseMigrationDeltaAction.UPSERT,
        KnowledgeBaseMigrationDeltaAction.DELETE,
    ]
    assert [delta.source_version for delta in deltas] == [
        updated_version,
        deleted.item.version,
    ]


@pytest.mark.asyncio
async def test_delta_arriving_during_validation_returns_to_catchup(
    migration_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.knowledge_jobs import migration as migration_module

    backend = _VectorBackend()
    _patch_migration_backend(monkeypatch, backend)
    kb = await _create_container(migration_database, uid="validation-delta-user")
    async with migration_database() as db:
        job = await prepare_knowledge_base_embedding_migration(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
            target_channel_id=kb.active_embedding_channel_id,
            target_model_id="embedding-v2",
            target_dimensions=3,
            target_signature="signature-v2",
            target_collection_name="knowledge_migration-validation-delta-target",
            dedupe_key="knowledge_migration-validation-delta-migration",
        )
    assert job.id is not None
    claimed = await _claim(
        migration_database,
        uid=kb.uid,
        job_id=job.id,
        owner="knowledge_migration-validation-delta-worker",
    )
    context = KnowledgeJobExecutionContext(
        job=claimed,
        worker_id="knowledge_migration-validation-delta-worker",
        session_factory=migration_database,
    )
    payload = await migration_prepare_module._prepare_migration(context, claimed.payload)
    await migration_build_module._build_migration(context, payload)
    await migration_build_module._catch_up_migration(context, payload)

    async with migration_database() as db:
        current = await db.get(KnowledgeBase, kb.id)
        assert current is not None
        assert current.migration_status == KnowledgeBaseMigrationStatus.VALIDATING
        locked = await migration_module.lock_migrating_knowledge_base(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
        )
        assert locked is not None
        document = KnowledgeBaseDocument(
            knowledge_base_id=kb.id,
            filename="late-validation.txt",
            content="late validation content",
            chunk_size=10,
            chunk_overlap=2,
            batch_size=2,
            chunk_count=0,
            chunk_ids=[],
            metadata_={},
        )
        db.add(document)
        await db.flush()
        await record_knowledge_base_migration_change(
            db,
            knowledge_base=locked,
            source_type=KnowledgeBaseMigrationSourceType.USER_DOCUMENT,
            source_id=document.id,
            action=KnowledgeBaseMigrationDeltaAction.UPSERT,
        )
        await db.commit()

    execution = await migration_module.handle_embedding_migration(context)
    assert execution.finalized is True
    async with migration_database() as db:
        current = await db.get(KnowledgeBase, kb.id)
        migrated_document = await db.get(KnowledgeBaseDocument, document.id)
    assert current is not None
    assert current.migration_status == KnowledgeBaseMigrationStatus.SUCCEEDED
    assert current.migration_delta_applied_watermark == 1
    assert migrated_document is not None
    assert set(migrated_document.chunk_ids).issubset(set(backend.collections["knowledge_migration-validation-delta-target"]["items"]))


@pytest.mark.asyncio
async def test_document_delete_after_snapshot_is_removed_from_target(
    migration_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.knowledge_jobs import migration as migration_module

    backend = _VectorBackend()
    _patch_migration_backend(monkeypatch, backend)
    kb = await _create_container(migration_database, uid="delete-delta-user")
    async with migration_database() as db:
        document = KnowledgeBaseDocument(
            knowledge_base_id=kb.id,
            filename="delete-me.txt",
            content="content deleted during migration",
            chunk_size=10,
            chunk_overlap=2,
            batch_size=2,
            chunk_count=1,
            chunk_ids=["legacy-delete-vector"],
            metadata_={},
        )
        db.add(document)
        await db.commit()
        await db.refresh(document)
        job = await prepare_knowledge_base_embedding_migration(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
            target_channel_id=kb.active_embedding_channel_id,
            target_model_id="embedding-v2",
            target_dimensions=3,
            target_signature="signature-v2",
            target_collection_name="knowledge_migration-delete-target",
            dedupe_key="knowledge_migration-delete-migration",
        )
    assert job.id is not None
    claimed = await _claim(
        migration_database,
        uid=kb.uid,
        job_id=job.id,
        owner="knowledge_migration-delete-worker",
    )
    context = KnowledgeJobExecutionContext(
        job=claimed,
        worker_id="knowledge_migration-delete-worker",
        session_factory=migration_database,
    )
    payload = await migration_prepare_module._prepare_migration(context, claimed.payload)
    await migration_build_module._build_migration(context, payload)
    assert backend.collections["knowledge_migration-delete-target"]["items"]

    async with migration_database() as db:
        locked = await migration_module.lock_migrating_knowledge_base(
            db,
            uid=kb.uid,
            knowledge_base_id=kb.id,
        )
        current_document = await db.get(KnowledgeBaseDocument, document.id)
        assert locked is not None and current_document is not None
        await db.delete(current_document)
        await db.flush()
        await record_knowledge_base_migration_change(
            db,
            knowledge_base=locked,
            source_type=KnowledgeBaseMigrationSourceType.USER_DOCUMENT,
            source_id=document.id,
            action=KnowledgeBaseMigrationDeltaAction.DELETE,
        )
        await db.commit()

    execution = await migration_module.handle_embedding_migration(context)
    assert execution.finalized is True
    async with migration_database() as db:
        current = await db.get(KnowledgeBase, kb.id)
        deleted_document = await db.get(KnowledgeBaseDocument, document.id)
    assert current is not None
    assert current.migration_status == KnowledgeBaseMigrationStatus.SUCCEEDED
    assert current.migration_delta_applied_watermark == 1
    assert deleted_document is None
    assert backend.collections["knowledge_migration-delete-target"]["items"] == {}


@pytest.mark.asyncio
async def test_managed_memory_follow_submission_completes_to_final_embedding_configuration(
    migration_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.knowledge_jobs import migration as migration_module

    backend = _VectorBackend()
    _patch_migration_backend(monkeypatch, backend)
    kb = await _create_container(
        migration_database,
        uid="managed-memory-follow-final-user",
        knowledge_base_type=KnowledgeBaseType.LLM_MANAGED,
    )
    async with migration_database() as db:
        item = ManagedKnowledgeItem(
            knowledge_base_id=kb.id,
            uid=kb.uid,
            knowledge_key="managed.follow.final",
            content="managed knowledge follows the final memory embedding configuration",
            content_hash="3" * 64,
            version=1,
            indexed_version=1,
            vector_item_ids=["legacy-managed-follow-final"],
            is_recallable=True,
        )
        db.add(item)
        await db.commit()
        jobs = await submit_managed_knowledge_base_migrations_for_memory_revision(
            db,
            uid=kb.uid,
            target_channel_id=kb.active_embedding_channel_id,
            target_model_id="embedding-v2",
            target_dimensions=3,
            target_signature="memory-final-signature-v2",
            memory_revision=2,
        )

    assert len(jobs) == 1
    job = jobs[0]
    assert job.id is not None
    claimed = await _claim(
        migration_database,
        uid=kb.uid,
        job_id=job.id,
        owner="managed-memory-follow-final-worker",
    )
    context = KnowledgeJobExecutionContext(
        job=claimed,
        worker_id="managed-memory-follow-final-worker",
        session_factory=migration_database,
    )
    execution = await migration_module.handle_embedding_migration(context)
    assert execution.finalized is True

    async with migration_database() as db:
        current = await db.get(KnowledgeBase, kb.id)
    assert current is not None
    assert current.migration_status == KnowledgeBaseMigrationStatus.SUCCEEDED
    assert current.active_embedding_channel_id == kb.active_embedding_channel_id
    assert current.active_embedding_model_id == "embedding-v2"
    assert current.active_embedding_dimensions == 3
    assert current.active_embedding_signature == "memory-final-signature-v2"


@pytest.mark.asyncio
async def test_managed_memory_follow_retries_immediately_three_times_then_keeps_previous_embedding(
    migration_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    backend = _VectorBackend()
    _patch_migration_backend(monkeypatch, backend)
    kb = await _create_container(
        migration_database,
        uid="managed-memory-follow-retry-user",
        knowledge_base_type=KnowledgeBaseType.LLM_MANAGED,
    )
    async with migration_database() as db:
        jobs = await submit_managed_knowledge_base_migrations_for_memory_revision(
            db,
            uid=kb.uid,
            target_channel_id=kb.active_embedding_channel_id,
            target_model_id="embedding-v2",
            target_dimensions=3,
            target_signature="memory-retry-signature-v2",
            memory_revision=2,
        )

    assert len(jobs) == 1
    job = jobs[0]
    assert job.id is not None
    assert job.max_attempts == 3

    async def always_retryable(_context: KnowledgeJobExecutionContext):
        raise KnowledgeJobRetryableError("managed migration retryable failure")

    consumer = KnowledgeJobConsumer(
        KnowledgeJobExecutor(
            {KnowledgeJobOperation.EMBEDDING_MIGRATION: always_retryable},
            session_factory=migration_database,
        ),
        session_factory=migration_database,
    )

    for attempt in (1, 2, 3):
        owner = f"managed-memory-follow-retry-worker-{attempt}"
        claimed = await _claim(
            migration_database,
            uid=kb.uid,
            job_id=job.id,
            owner=owner,
        )
        assert claimed.attempt_count == attempt
        await consumer._execute(claimed, owner)

        async with migration_database() as db:
            current_job = await knowledge_job_crud.get_by_id(db, uid=kb.uid, job_id=job.id)
            current_kb = await db.get(KnowledgeBase, kb.id)
            now = await get_database_time(db)

        assert current_job is not None
        assert current_kb is not None
        assert current_kb.active_embedding_model_id == "embedding-v1"
        assert current_kb.active_embedding_signature == "signature-v1"
        if attempt < 3:
            assert current_job.status == KnowledgeJobStatus.RETRY
            assert current_job.available_at <= now
            assert current_kb.migration_status == KnowledgeBaseMigrationStatus.PREPARING
            assert current_kb.target_embedding_model_id == "embedding-v2"
        else:
            assert current_job.status == KnowledgeJobStatus.FAILED
            assert current_kb.migration_status == KnowledgeBaseMigrationStatus.FAILED
            assert current_kb.target_embedding_model_id is None
            assert current_kb.target_collection_name is None


@pytest.mark.asyncio
async def test_user_migration_submission_converts_embedding_http_error_to_business_error(
    migration_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge_base = await _create_container(migration_database)
    assert knowledge_base.id is not None

    async def failed_load_runtime_config(*_args, **_kwargs):
        raise HTTPException(status_code=404, detail=ERR_PROFILE_EMBEDDING_CHANNEL_NOT_FOUND)

    monkeypatch.setattr(
        embedding_migration_module,
        "load_embedding_runtime_config",
        failed_load_runtime_config,
    )

    async with migration_database() as db:
        with pytest.raises(ParameterException) as exc_info:
            await embedding_migration_module.submit_user_knowledge_base_embedding_migration(
                db,
                uid=knowledge_base.uid,
                knowledge_base_id=knowledge_base.id,
                target_channel_id=999999,
                target_model_id="embedding-v2",
            )

    assert exc_info.value.code == 404
    assert exc_info.value.message == ERR_PROFILE_EMBEDDING_CHANNEL_NOT_FOUND


@pytest.mark.asyncio
async def test_user_migration_probe_failure_keeps_target_and_job_unset(
    migration_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge_base = await _create_container(migration_database)
    assert knowledge_base.id is not None
    assert knowledge_base.active_embedding_channel_id is not None

    async def fake_load_runtime_config(_db, channel_id, model_id, **_kwargs):
        return _embedding_config(channel_id, model_id)

    async def failed_detect_dimensions(_config):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(embedding_migration_module, "load_embedding_runtime_config", fake_load_runtime_config)
    monkeypatch.setattr(embedding_migration_module, "detect_embedding_dimensions", failed_detect_dimensions)

    async with migration_database() as db:
        with pytest.raises(ParameterException) as exc_info:
            await embedding_migration_module.submit_user_knowledge_base_embedding_migration(
                db,
                uid=knowledge_base.uid,
                knowledge_base_id=knowledge_base.id,
                target_channel_id=knowledge_base.active_embedding_channel_id,
                target_model_id="embedding-v2",
            )
        current = await db.get(KnowledgeBase, knowledge_base.id)
        jobs = list((await db.execute(select(KnowledgeJob))).scalars().all())

    assert exc_info.value.code == 502
    assert current is not None
    assert current.target_embedding_model_id is None
    assert current.migration_job_id is None
    assert jobs == []


@pytest.mark.asyncio
async def test_user_migration_rejects_embedding_config_change_during_probe_without_job(
    migration_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge_base = await _create_container(migration_database)
    assert knowledge_base.id is not None
    assert knowledge_base.active_embedding_channel_id is not None
    load_count = 0

    async def changing_load_runtime_config(_db, channel_id, model_id, **_kwargs):
        nonlocal load_count
        load_count += 1
        return _embedding_config(
            channel_id,
            model_id,
            declared_dimensions=3 if load_count == 1 else 4,
        )

    async def fake_detect_dimensions(_config):
        return 3

    monkeypatch.setattr(embedding_migration_module, "load_embedding_runtime_config", changing_load_runtime_config)
    monkeypatch.setattr(embedding_migration_module, "detect_embedding_dimensions", fake_detect_dimensions)

    async with migration_database() as db:
        with pytest.raises(ParameterException) as exc_info:
            await embedding_migration_module.submit_user_knowledge_base_embedding_migration(
                db,
                uid=knowledge_base.uid,
                knowledge_base_id=knowledge_base.id,
                target_channel_id=knowledge_base.active_embedding_channel_id,
                target_model_id="embedding-v2",
            )
        current = await db.get(KnowledgeBase, knowledge_base.id)
        jobs = list((await db.execute(select(KnowledgeJob))).scalars().all())

    assert exc_info.value.code == 409
    assert current is not None
    assert current.target_embedding_model_id is None
    assert current.migration_job_id is None
    assert jobs == []


@pytest.mark.asyncio
async def test_user_migration_cleanup_failure_blocks_new_submission_without_job(
    migration_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge_base = await _create_container(migration_database)
    assert knowledge_base.id is not None
    assert knowledge_base.active_embedding_channel_id is not None

    async def fake_load_runtime_config(_db, channel_id, model_id, **_kwargs):
        return _embedding_config(channel_id, model_id)

    async def fake_detect_dimensions(_config):
        return 3

    monkeypatch.setattr(embedding_migration_module, "load_embedding_runtime_config", fake_load_runtime_config)
    monkeypatch.setattr(embedding_migration_module, "detect_embedding_dimensions", fake_detect_dimensions)

    async with migration_database() as db:
        current = await db.get(KnowledgeBase, knowledge_base.id)
        assert current is not None
        current.old_collection_cleanup_status = KnowledgeBaseOldCollectionCleanupStatus.FAILED
        await db.commit()

    async with migration_database() as db:
        with pytest.raises(KnowledgeJobTargetBusyError):
            await embedding_migration_module.submit_user_knowledge_base_embedding_migration(
                db,
                uid=knowledge_base.uid,
                knowledge_base_id=knowledge_base.id,
                target_channel_id=knowledge_base.active_embedding_channel_id,
                target_model_id="embedding-v2",
            )
        current = await db.get(KnowledgeBase, knowledge_base.id)
        jobs = list((await db.execute(select(KnowledgeJob))).scalars().all())

    assert current is not None
    assert current.target_embedding_model_id is None
    assert current.migration_job_id is None
    assert jobs == []


@pytest.mark.parametrize("knowledge_base_type", [KnowledgeBaseType.USER, KnowledgeBaseType.LLM_MANAGED])
@pytest.mark.parametrize("vector_fault", ["none", "count", "document", "metadata", "query"])
@pytest.mark.asyncio
async def test_normal_embedding_migration_does_not_require_collection_cache_validation(
    migration_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    knowledge_base_type: KnowledgeBaseType,
    vector_fault: str,
) -> None:
    content = "The fixed knowledge migration body remains unchanged."
    uid = f"migration-cache-{knowledge_base_type.value}-{vector_fault}"
    backend = _VectorBackend()
    _patch_migration_backend(monkeypatch, backend)
    knowledge_base = await _create_container(
        migration_database,
        uid=uid,
        knowledge_base_type=knowledge_base_type,
    )
    async with migration_database() as db:
        target_channel = ModelChannel(
            name=f"migration-target-{knowledge_base_type.value}-{vector_fault}",
            api_key="enc:v1:test-api-key",
            base_url="https://embedding.invalid/v1",
            model_ids=[],
        )
        db.add(target_channel)
        await db.commit()
        target_channel_id = target_channel.id
    original_item_ids = [f"legacy-{knowledge_base_type.value}-{vector_fault}"]
    source_id: int | None = None

    if knowledge_base_type == KnowledgeBaseType.USER:
        async with migration_database() as db:
            document = KnowledgeBaseDocument(
                knowledge_base_id=knowledge_base.id,
                filename="migration.txt",
                content=content,
                chunk_size=256,
                chunk_overlap=24,
                batch_size=4,
                chunk_count=1,
                chunk_ids=list(original_item_ids),
                metadata_={"document_uuid": "migration-document"},
            )
            db.add(document)
            await db.commit()
            source_id = document.id

    if knowledge_base_type == KnowledgeBaseType.LLM_MANAGED:
        async with migration_database() as db:
            item = ManagedKnowledgeItem(
                knowledge_base_id=knowledge_base.id,
                uid=uid,
                knowledge_key="migration.follow",
                content=content,
                content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                version=1,
                source_type=ManagedKnowledgeSourceType.SYSTEM,
                created_by=ManagedKnowledgeActorType.SYSTEM,
                last_modified_by=ManagedKnowledgeActorType.SYSTEM,
                indexed_version=1,
                vector_item_ids=list(original_item_ids),
                is_recallable=True,
            )
            db.add(item)
            await db.commit()
            source_id = item.id

    assert source_id is not None
    assert knowledge_base.active_embedding_channel_id is not None
    assert target_channel_id is not None

    if knowledge_base_type == KnowledgeBaseType.USER:

        async def _load_runtime_config(_db, channel_id, model_id, **_kwargs):
            return _embedding_config(channel_id, model_id)

        async def _detect_dimensions(_config):
            return 3

        monkeypatch.setattr(embedding_migration_module, "load_embedding_runtime_config", _load_runtime_config)
        monkeypatch.setattr(embedding_migration_module, "detect_embedding_dimensions", _detect_dimensions)
        async with migration_database() as db:
            job = await embedding_migration_module.submit_user_knowledge_base_embedding_migration(
                db,
                uid=uid,
                knowledge_base_id=knowledge_base.id,
                target_channel_id=target_channel_id,
                target_model_id="embedding-v2",
            )

    if knowledge_base_type == KnowledgeBaseType.LLM_MANAGED:
        async with migration_database() as db:
            jobs = await submit_managed_knowledge_base_migrations_for_memory_revision(
                db,
                uid=uid,
                target_channel_id=target_channel_id,
                target_model_id="embedding-v2",
                target_dimensions=3,
                target_signature="memory-follow-signature-v2",
                memory_revision=2,
            )
        assert len(jobs) == 1
        job = jobs[0]

    assert job.id is not None
    assert isinstance(job.payload, dict)
    target = job.payload["target"]
    assert isinstance(target, dict)
    target_collection = target["collection"]
    assert isinstance(target_collection, str)

    monkeypatch.setattr(collection_index, "AsyncSessionLocal", migration_database)
    monkeypatch.setattr(collection_index.vector_backend, "async_upsert_collection_items", backend.upsert)
    monkeypatch.setattr(collection_index.vector_backend, "async_delete_collection_items", backend.delete_items)
    monkeypatch.setattr(migration_build_module, "async_upsert_collection_items", collection_index.async_upsert_collection_items)
    monkeypatch.setattr(migration_build_module, "async_delete_collection_items", collection_index.async_delete_collection_items)

    cache_failures: list[str] = []
    original_advance_collection = collection_index.search_token_crud.advance_collection

    async def _fail_target_collection_cache_advance(db, *, collection_name: str, deleted: bool) -> int:
        if collection_name == target_collection:
            try:
                await db.execute(text("SELECT missing_column FROM missing_collection_cache_table"))
            except SQLAlchemyError:
                cache_failures.append(collection_name)
                raise
        return await original_advance_collection(db, collection_name=collection_name, deleted=deleted)

    monkeypatch.setattr(
        collection_index.search_token_crud,
        "advance_collection",
        _fail_target_collection_cache_advance,
    )

    async def _validate_target_collection(
        name: str,
        expected_count=None,
        expected_metadata=None,
        expected_dimension=None,
        sample_size=1,
    ) -> CollectionValidationResult:
        if name == target_collection and vector_fault == "count":
            items = backend.collections[name]["items"]
            assert isinstance(items, dict)
            items.pop(next(iter(items)))
        if name == target_collection and vector_fault == "document":
            items = backend.collections[name]["items"]
            assert isinstance(items, dict)
            item = items[next(iter(items))]
            assert isinstance(item, dict)
            item["document"] = f"{item['document']} altered"
        if name == target_collection and vector_fault == "metadata":
            items = backend.collections[name]["items"]
            assert isinstance(items, dict)
            item = items[next(iter(items))]
            assert isinstance(item, dict)
            metadata = item["metadata"]
            assert isinstance(metadata, dict)
            metadata["fault_marker"] = True
        return await backend.validate(
            name,
            expected_count=expected_count,
            expected_metadata=expected_metadata,
            expected_dimension=expected_dimension,
            sample_size=sample_size,
        )

    async def _query_target_collection(name: str, query_embedding, n_results=1, include=None):
        result = await backend.query(
            name,
            query_embedding,
            n_results=n_results,
            include=include,
        )
        if name == target_collection and vector_fault == "query":
            result["ids"] = [[]]
        return result

    monkeypatch.setattr(migration_switch_module, "async_validate_collection", _validate_target_collection)
    monkeypatch.setattr(migration_switch_module, "async_query_collection", _query_target_collection)

    claimed = await _claim(
        migration_database,
        uid=uid,
        job_id=job.id,
        owner="migration-cache-worker",
    )
    executor = create_default_knowledge_job_executor(session_factory=migration_database)
    if vector_fault == "none":
        execution = await executor.execute_claimed(claimed, "migration-cache-worker")
        assert execution.finalized is True
    if vector_fault != "none":
        with pytest.raises(KnowledgeJobRetryableError):
            await executor.execute_claimed(claimed, "migration-cache-worker")

    async with migration_database() as db:
        current = await db.get(KnowledgeBase, knowledge_base.id)
        current_job = await knowledge_job_crud.get_by_id(db, uid=uid, job_id=job.id)
        document = await db.get(KnowledgeBaseDocument, source_id)
        item = await db.get(ManagedKnowledgeItem, source_id)

    assert current is not None
    assert current_job is not None
    assert cache_failures
    actual_item_ids: list[str] = []
    if document is not None:
        actual_item_ids = list(document.chunk_ids or [])
    if item is not None:
        actual_item_ids = list(item.vector_item_ids or [])

    expected_knowledge_type = "user_document"
    if knowledge_base_type == KnowledgeBaseType.LLM_MANAGED:
        expected_knowledge_type = "managed"

    if vector_fault == "none":
        assert current.active_embedding_channel_id == target_channel_id
        assert current.active_embedding_model_id == "embedding-v2"
        assert current.active_embedding_dimensions == 3
        assert current.active_collection_name == target_collection
        assert current.migration_status == KnowledgeBaseMigrationStatus.SUCCEEDED
        assert current_job.status == KnowledgeJobStatus.SUCCEEDED
        assert actual_item_ids
        assert actual_item_ids != original_item_ids
        target_data = backend.collections[target_collection]
        target_items = target_data["items"]
        assert isinstance(target_items, dict)
        assert set(target_items) == set(actual_item_ids)
        assert len(target_items) == 1
        for vector_item in target_items.values():
            assert vector_item["document"] == content
            assert len(vector_item["embedding"]) == 3
            metadata = vector_item["metadata"]
            assert metadata["knowledge_type"] == expected_knowledge_type
            assert metadata["knowledge_base_id"] == knowledge_base.id
            assert metadata["migration_source_id"] == source_id

    if vector_fault == "none" and document is not None:
        assert document.content == content
        assert document.chunk_count == len(document.chunk_ids)
        assert all(item_id.startswith(f"kbm_doc_{knowledge_base.id}_{source_id}_r2_") for item_id in document.chunk_ids)

    if vector_fault == "none" and item is not None:
        assert item.content == content
        assert item.indexed_version == item.version
        assert item.is_recallable is True
        assert all(item_id.startswith(f"kbm_managed_{knowledge_base.id}_{source_id}_v1_r2_") for item_id in item.vector_item_ids)

    if vector_fault != "none":
        assert current.active_embedding_channel_id == knowledge_base.active_embedding_channel_id
        assert current.active_embedding_model_id == knowledge_base.active_embedding_model_id
        assert current.active_embedding_dimensions == knowledge_base.active_embedding_dimensions
        assert current.active_collection_name == knowledge_base.active_collection_name
        assert current.migration_status != KnowledgeBaseMigrationStatus.SUCCEEDED
        assert current_job.status != KnowledgeJobStatus.SUCCEEDED
        assert actual_item_ids == original_item_ids

    if vector_fault != "none" and document is not None:
        assert document.content == content

    if vector_fault != "none" and item is not None:
        assert item.content == content

    if vector_fault == "none":
        monkeypatch.setattr(
            collection_index.search_token_crud,
            "advance_collection",
            original_advance_collection,
        )
        page = await backend.list_items(target_collection, include=["documents"])
        chunks = [RetrievalChunk(id=item_id, content=document_text) for item_id, document_text in zip(page["ids"], page["documents"], strict=True)]
        async with migration_database() as db:
            generation = await collection_index.collection_cache_generation(target_collection, db=db)
            assert generation is not None
            corpus = await collection_index.load_collection_token_corpus(
                target_collection,
                chunks,
                generation=generation,
                db=db,
            )
            await db.commit()
        assert len(corpus) == len(chunks)
        assert all(corpus)
        async with migration_database() as db:
            cache_entries = list(
                (
                    await db.execute(
                        select(CollectionSearchToken).where(
                            CollectionSearchToken.collection_name == target_collection,
                        )
                    )
                )
                .scalars()
                .all()
            )
        assert {entry.item_id for entry in cache_entries} == set(actual_item_ids)
