from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.pool import NullPool

import app.core.knowledge_jobs.consumer as consumer_module
from app.core.constants import NOTIFICATION_ERROR_RETRY_SECONDS
from app.core.crud.knowledge.job import knowledge_job_crud
from app.core.knowledge_jobs import maintenance as maintenance_module
from app.core.knowledge_jobs.consumer import KnowledgeJobConsumer
from app.core.knowledge_jobs.executor import (
    KnowledgeJobExecutionContext,
    KnowledgeJobExecutor,
    KnowledgeJobRetryableError,
)
from app.core.knowledge_jobs.maintenance import (
    handle_knowledge_maintenance,
    submit_startup_knowledge_maintenance_jobs,
)
from app.core.notifications.inbox import NotificationInbox
from app.models.channel import ModelChannel
from app.models.knowledge_base import (
    KnowledgeBase,
    KnowledgeBaseCollectionOwner,
    KnowledgeBaseDocument,
    KnowledgeBaseIndexStatus,
    KnowledgeBaseType,
    KnowledgeJob,
    KnowledgeJobOperation,
    KnowledgeJobStatus,
    KnowledgeOrganizationFragment,
    KnowledgeOrganizationSnapshot,
    KnowledgeOrganizationSnapshotItem,
    KnowledgeOrganizationStage,
    ManagedKnowledgeItem,
    ManagedKnowledgeRevision,
)
from app.models.profile import Profile
from app.models.prompt import PromptLibrary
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
    KnowledgeOrganizationSnapshot.__table__,
    KnowledgeOrganizationSnapshotItem.__table__,
    KnowledgeOrganizationStage.__table__,
    KnowledgeOrganizationFragment.__table__,
    KnowledgeJob.__table__,
)


@pytest_asyncio.fixture
async def session_factory(database_factory) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    async with database_factory(
        tables=_TABLES,
        foreign_keys=True,
        poolclass=NullPool,
    ) as factory:
        yield factory


async def _create_user_knowledge_base(session_factory: async_sessionmaker[AsyncSession]) -> KnowledgeBase:
    async with session_factory() as db:
        channel = ModelChannel(
            name="knowledge_maintenance-embedding",
            api_key="enc:v1:test-api-key",
            base_url="https://embedding.invalid/v1",
            model_ids=[],
        )
        db.add(channel)
        await db.flush()
        knowledge_base = KnowledgeBase(
            uid="knowledge_maintenance-user",
            name="knowledge_maintenance-user-kb",
            embedding_channel_id=channel.id,
            embedding_model_id="embedding-model",
            embedding_dimensions=2,
            collection_name="knowledge_maintenance-collection",
            knowledge_base_type=KnowledgeBaseType.USER,
            active_embedding_channel_id=channel.id,
            active_embedding_model_id="embedding-model",
            active_embedding_dimensions=2,
            active_embedding_signature="knowledge_maintenance-signature",
            active_embedding_revision=1,
            active_collection_name="knowledge_maintenance-collection",
            index_revision=1,
        )
        db.add(knowledge_base)
        await db.commit()
        await db.refresh(knowledge_base)
        return knowledge_base


async def _claim_maintenance(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    knowledge_base: KnowledgeBase,
    owner: str,
) -> KnowledgeJob:
    async with session_factory() as db:
        await submit_startup_knowledge_maintenance_jobs(db)
        await db.commit()
        job = await db.scalar(
            select(KnowledgeJob).where(
                KnowledgeJob.uid == knowledge_base.uid,
                KnowledgeJob.knowledge_base_id == knowledge_base.id,
                KnowledgeJob.operation == KnowledgeJobOperation.KNOWLEDGE_MAINTENANCE,
            )
        )
        assert job is not None and job.id is not None
        claimed = await maintenance_module.knowledge_job_crud.try_claim(
            db,
            uid=knowledge_base.uid,
            job_id=job.id,
            owner=owner,
            lease_seconds=60,
            enabled_operations=(KnowledgeJobOperation.KNOWLEDGE_MAINTENANCE,),
        )
        assert claimed is not None
        return claimed


async def _list_startup_maintenance_jobs(
    session_factory: async_sessionmaker[AsyncSession],
    knowledge_base: KnowledgeBase,
) -> list[KnowledgeJob]:
    async with session_factory() as db:
        result = await db.execute(
            select(KnowledgeJob).where(
                KnowledgeJob.uid == knowledge_base.uid,
                KnowledgeJob.knowledge_base_id == knowledge_base.id,
                KnowledgeJob.operation == KnowledgeJobOperation.KNOWLEDGE_MAINTENANCE,
            )
        )
        return list(result.scalars().all())


async def _wait_for_successful_startup_maintenance_jobs(
    session_factory: async_sessionmaker[AsyncSession],
    knowledge_base: KnowledgeBase,
) -> list[KnowledgeJob]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10
    while loop.time() < deadline:
        jobs = await _list_startup_maintenance_jobs(session_factory, knowledge_base)
        if jobs and all(job.status == KnowledgeJobStatus.SUCCEEDED for job in jobs):
            return jobs
        await asyncio.sleep(0.01)
    raise AssertionError("timed out waiting for startup maintenance jobs to succeed")


async def _submit_followup_reindex_jobs_and_wait(
    session_factory: async_sessionmaker[AsyncSession],
    knowledge_base: KnowledgeBase,
    inbox: NotificationInbox,
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10
    for index in range(3):
        async with session_factory() as db:
            available_at = await get_database_time(db)
            marker_job, created = await knowledge_job_crud.create(
                db,
                uid=knowledge_base.uid,
                operation=KnowledgeJobOperation.REINDEX,
                dedupe_key=f"knowledge_maintenance-wakeup:{knowledge_base.id}:{index}",
                request_hash="a" * 64,
                knowledge_base_id=knowledge_base.id,
                payload={"test_wakeup": index},
                available_at=available_at,
            )
        assert created is True
        assert marker_job.id is not None

        inbox.wake()
        while loop.time() < deadline:
            async with session_factory() as db:
                current = await knowledge_job_crud.get_by_id(
                    db,
                    uid=knowledge_base.uid,
                    job_id=marker_job.id,
                )
            if current is not None and current.status == KnowledgeJobStatus.SUCCEEDED:
                assert current.result == {"followup": True}
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError(f"timed out waiting for follow-up job {marker_job.id} to succeed")


@pytest.mark.asyncio
async def test_startup_submission_keeps_only_one_active_maintenance_job_per_knowledge_base(session_factory) -> None:
    knowledge_base = await _create_user_knowledge_base(session_factory)

    async with session_factory() as db:
        first_created = await submit_startup_knowledge_maintenance_jobs(db)
        await db.commit()
        second_created = await submit_startup_knowledge_maintenance_jobs(db)
        await db.commit()
        jobs = list(
            (
                await db.execute(
                    select(KnowledgeJob).where(
                        KnowledgeJob.uid == knowledge_base.uid,
                        KnowledgeJob.knowledge_base_id == knowledge_base.id,
                        KnowledgeJob.operation == KnowledgeJobOperation.KNOWLEDGE_MAINTENANCE,
                    )
                )
            )
            .scalars()
            .all()
        )

    assert first_created == 1
    assert second_created == 0
    assert len(jobs) == 1
    assert jobs[0].status == KnowledgeJobStatus.PENDING
    assert jobs[0].active_change_key == f"kb-maintenance:{knowledge_base.id}"
    assert jobs[0].payload == {
        "knowledge_base_id": knowledge_base.id,
        "trigger": "worker_startup",
    }

    async with session_factory() as db:
        current = await db.get(KnowledgeJob, jobs[0].id)
        assert current is not None
        current.status = KnowledgeJobStatus.SUCCEEDED
        current.active_change_key = None
        await db.commit()
        third_created = await submit_startup_knowledge_maintenance_jobs(db)
        await db.commit()
        all_jobs = list(
            (
                await db.execute(
                    select(KnowledgeJob).where(
                        KnowledgeJob.uid == knowledge_base.uid,
                        KnowledgeJob.knowledge_base_id == knowledge_base.id,
                        KnowledgeJob.operation == KnowledgeJobOperation.KNOWLEDGE_MAINTENANCE,
                    )
                )
            )
            .scalars()
            .all()
        )

    assert third_created == 1
    assert len(all_jobs) == 2
    assert all_jobs[0].dedupe_key != all_jobs[1].dedupe_key


@pytest.mark.asyncio
async def test_consumer_submits_maintenance_only_once_per_worker_start(session_factory) -> None:
    knowledge_base = await _create_user_knowledge_base(session_factory)
    handler_completed = asyncio.Event()
    expected_result = {"checked": True, "knowledge_base_id": knowledge_base.id}

    async def maintenance_handler(context: KnowledgeJobExecutionContext) -> dict:
        assert context.job.knowledge_base_id == knowledge_base.id
        handler_completed.set()
        return expected_result

    async def followup_handler(_context: KnowledgeJobExecutionContext) -> dict:
        return {"followup": True}

    inbox = NotificationInbox()
    consumer = KnowledgeJobConsumer(
        KnowledgeJobExecutor(
            {
                KnowledgeJobOperation.KNOWLEDGE_MAINTENANCE: maintenance_handler,
                KnowledgeJobOperation.REINDEX: followup_handler,
            },
            session_factory=session_factory,
        ),
        session_factory=session_factory,
        poll_interval_seconds=60,
        recovery_interval_seconds=60,
        collection_cleanup_interval_seconds=60,
    )
    consumer.start(inbox=inbox)

    try:
        await asyncio.wait_for(handler_completed.wait(), timeout=10)
        initial_jobs = await _wait_for_successful_startup_maintenance_jobs(session_factory, knowledge_base)
        assert len(initial_jobs) == 1
        assert initial_jobs[0].status == KnowledgeJobStatus.SUCCEEDED
        assert initial_jobs[0].knowledge_base_id == knowledge_base.id
        assert initial_jobs[0].payload == {
            "knowledge_base_id": knowledge_base.id,
            "trigger": "worker_startup",
        }
        assert initial_jobs[0].result == expected_result

        await _submit_followup_reindex_jobs_and_wait(session_factory, knowledge_base, inbox)

        jobs_after_wakeups = await _list_startup_maintenance_jobs(session_factory, knowledge_base)
        assert len(jobs_after_wakeups) == 1
        assert jobs_after_wakeups[0].id == initial_jobs[0].id
        assert jobs_after_wakeups[0].status == KnowledgeJobStatus.SUCCEEDED
        assert jobs_after_wakeups[0].result == expected_result
    finally:
        await asyncio.wait_for(consumer.stop(), timeout=10)


@pytest.mark.asyncio
async def test_consumer_retries_only_failed_startup_maintenance_submission(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge_base = await _create_user_knowledge_base(session_factory)
    loop = asyncio.get_running_loop()
    submission_failed = asyncio.Event()
    submission_recovered = asyncio.Event()
    handler_completed = asyncio.Event()
    failure_time: float | None = None
    original_submit = consumer_module.submit_startup_knowledge_maintenance_jobs
    expected_result = {"checked": True, "knowledge_base_id": knowledge_base.id}

    async def fail_once_before_submission(db, **kwargs) -> int:
        nonlocal failure_time
        if not submission_failed.is_set():
            failure_time = loop.time()
            submission_failed.set()
            raise RuntimeError("injected startup maintenance submission failure")
        created = await original_submit(db, **kwargs)
        submission_recovered.set()
        return created

    async def maintenance_handler(context: KnowledgeJobExecutionContext) -> dict:
        assert context.job.knowledge_base_id == knowledge_base.id
        handler_completed.set()
        return expected_result

    async def followup_handler(_context: KnowledgeJobExecutionContext) -> dict:
        return {"followup": True}

    monkeypatch.setattr(
        consumer_module,
        "submit_startup_knowledge_maintenance_jobs",
        fail_once_before_submission,
    )
    inbox = NotificationInbox()
    consumer = KnowledgeJobConsumer(
        KnowledgeJobExecutor(
            {
                KnowledgeJobOperation.KNOWLEDGE_MAINTENANCE: maintenance_handler,
                KnowledgeJobOperation.REINDEX: followup_handler,
            },
            session_factory=session_factory,
        ),
        session_factory=session_factory,
        poll_interval_seconds=60,
        recovery_interval_seconds=60,
        collection_cleanup_interval_seconds=60,
    )
    consumer.start(inbox=inbox)

    try:
        await asyncio.wait_for(submission_failed.wait(), timeout=10)
        await asyncio.wait_for(submission_recovered.wait(), timeout=10)
        assert failure_time is not None
        assert loop.time() - failure_time >= NOTIFICATION_ERROR_RETRY_SECONDS
        await asyncio.wait_for(handler_completed.wait(), timeout=10)
        initial_jobs = await _wait_for_successful_startup_maintenance_jobs(session_factory, knowledge_base)
        assert len(initial_jobs) == 1
        assert initial_jobs[0].status == KnowledgeJobStatus.SUCCEEDED
        assert initial_jobs[0].knowledge_base_id == knowledge_base.id
        assert initial_jobs[0].payload == {
            "knowledge_base_id": knowledge_base.id,
            "trigger": "worker_startup",
        }
        assert initial_jobs[0].result == expected_result

        await _submit_followup_reindex_jobs_and_wait(session_factory, knowledge_base, inbox)

        jobs_after_wakeups = await _list_startup_maintenance_jobs(session_factory, knowledge_base)
        assert len(jobs_after_wakeups) == 1
        assert jobs_after_wakeups[0].id == initial_jobs[0].id
        assert jobs_after_wakeups[0].status == KnowledgeJobStatus.SUCCEEDED
        assert jobs_after_wakeups[0].result == expected_result
    finally:
        await asyncio.wait_for(consumer.stop(), timeout=10)


@pytest.mark.asyncio
async def test_maintenance_retries_when_another_knowledge_job_is_active(session_factory) -> None:
    knowledge_base = await _create_user_knowledge_base(session_factory)
    async with session_factory() as db:
        db.add(
            KnowledgeJob(
                uid=knowledge_base.uid,
                operation=KnowledgeJobOperation.REINDEX,
                dedupe_key="knowledge_maintenance-active-reindex",
                request_hash="a" * 64,
                active_change_key=f"knowledge_maintenance-reindex:{knowledge_base.id}",
                status=KnowledgeJobStatus.PENDING,
                knowledge_base_id=knowledge_base.id,
                payload={},
            )
        )
        await db.commit()

    claimed = await _claim_maintenance(
        session_factory,
        knowledge_base=knowledge_base,
        owner="knowledge_maintenance-deferred-worker",
    )

    with pytest.raises(KnowledgeJobRetryableError):
        await handle_knowledge_maintenance(
            KnowledgeJobExecutionContext(
                job=claimed,
                worker_id="knowledge_maintenance-deferred-worker",
                session_factory=session_factory,
            )
        )


@pytest.mark.asyncio
async def test_maintenance_cleans_only_orphan_vectors_and_accepts_document_uuid_metadata(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge_base = await _create_user_knowledge_base(session_factory)
    async with session_factory() as db:
        document = KnowledgeBaseDocument(
            knowledge_base_id=knowledge_base.id,
            filename="guide.txt",
            content="guide",
            chunk_size=100,
            chunk_overlap=0,
            batch_size=10,
            chunk_count=1,
            chunk_ids=["valid-doc-vector"],
            metadata_={"document_uuid": "doc-uuid"},
        )
        db.add(document)
        await db.commit()

    claimed = await _claim_maintenance(
        session_factory,
        knowledge_base=knowledge_base,
        owner="knowledge_maintenance-maintenance-worker",
    )
    vectors = {
        "valid-doc-vector": {
            "knowledge_base_id": knowledge_base.id,
            "document_uuid": "doc-uuid",
        },
        "orphan-vector": {
            "knowledge_base_id": knowledge_base.id,
            "document_uuid": "missing-doc",
        },
    }
    deleted_ids: list[str] = []

    async def get_items(_collection_name, offset=0, limit=None, include=None):
        del include
        rows = list(vectors.items())
        rows = rows[offset:] if limit is None else rows[offset : offset + limit]
        return {
            "ids": [item_id for item_id, _metadata in rows],
            "metadatas": [metadata for _item_id, metadata in rows],
        }

    async def get_items_by_ids(_collection_name, ids, include=None):
        del include
        return {"ids": [item_id for item_id in ids if item_id in vectors]}

    async def delete_items(_collection_name, ids, batch_size=100):
        del batch_size
        for item_id in ids:
            deleted_ids.append(item_id)
            vectors.pop(item_id, None)
        return len(ids)

    async def validate(
        _collection_name,
        expected_count=None,
        expected_metadata=None,
        expected_dimension=None,
        sample_size=1,
    ) -> CollectionValidationResult:
        del expected_metadata, expected_dimension, sample_size
        errors = () if expected_count is None or len(vectors) == expected_count else ("count_mismatch",)
        return CollectionValidationResult(
            exists=True,
            valid=not errors,
            count=len(vectors),
            errors=errors,
        )

    monkeypatch.setattr(maintenance_module, "async_get_collection_items", get_items)
    monkeypatch.setattr(maintenance_module, "async_get_collection_items_by_ids", get_items_by_ids)
    monkeypatch.setattr(maintenance_module, "async_delete_collection_items", delete_items)
    monkeypatch.setattr(maintenance_module, "async_validate_collection", validate)

    result = await handle_knowledge_maintenance(
        KnowledgeJobExecutionContext(
            job=claimed,
            worker_id="knowledge_maintenance-maintenance-worker",
            session_factory=session_factory,
        )
    )

    assert deleted_ids == ["orphan-vector"]
    assert set(vectors) == {"valid-doc-vector"}
    assert result.result["orphan_vectors_deleted"] == 1
    assert result.result["consistent"] is True
    assert result.result["history_deleted"] == 0
    assert result.result["repair_required"] is False

    async with session_factory() as db:
        current_knowledge_base = await db.get(KnowledgeBase, knowledge_base.id)
        migration_jobs = list(
            (
                await db.execute(
                    select(KnowledgeJob).where(
                        KnowledgeJob.knowledge_base_id == knowledge_base.id,
                        KnowledgeJob.operation == KnowledgeJobOperation.EMBEDDING_MIGRATION,
                    )
                )
            )
            .scalars()
            .all()
        )

    assert current_knowledge_base is not None
    assert current_knowledge_base.index_status == knowledge_base.index_status
    assert migration_jobs == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "anomaly",
    ["missing_collection", "missing_vector", "count_mismatch", "dimension_mismatch"],
)
async def test_maintenance_marks_index_failed_without_submitting_embedding_migration(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    anomaly: str,
) -> None:
    knowledge_base = await _create_user_knowledge_base(session_factory)
    async with session_factory() as db:
        db.add(
            KnowledgeBaseDocument(
                knowledge_base_id=knowledge_base.id,
                filename=f"{anomaly}.txt",
                content=anomaly,
                chunk_size=100,
                chunk_overlap=0,
                batch_size=10,
                chunk_count=1,
                chunk_ids=["expected-vector"],
                metadata_={"document_uuid": "expected-uuid"},
            )
        )
        await db.commit()

    claimed = await _claim_maintenance(
        session_factory,
        knowledge_base=knowledge_base,
        owner="knowledge_maintenance-anomaly-worker",
    )

    vectors = {}
    if anomaly in {"count_mismatch", "dimension_mismatch"}:
        vectors["expected-vector"] = {
            "knowledge_base_id": knowledge_base.id,
            "document_uuid": "expected-uuid",
        }

    async def get_items(_collection_name, offset=0, limit=None, include=None):
        del include
        rows = list(vectors.items())
        rows = rows[offset:] if limit is None else rows[offset : offset + limit]
        return {
            "ids": [item_id for item_id, _metadata in rows],
            "metadatas": [metadata for _item_id, metadata in rows],
        }

    async def get_items_by_ids(_collection_name, ids, include=None):
        del include
        return {"ids": [item_id for item_id in ids if item_id in vectors]}

    async def validate(
        _collection_name,
        expected_count=None,
        expected_metadata=None,
        expected_dimension=None,
        sample_size=1,
    ) -> CollectionValidationResult:
        del expected_metadata, expected_dimension, sample_size
        if anomaly == "missing_collection":
            return CollectionValidationResult(exists=False, valid=False, count=0, errors=("collection_missing",))
        if expected_count is None:
            return CollectionValidationResult(exists=True, valid=True, count=len(vectors), errors=())
        error = "dimension_mismatch" if anomaly == "dimension_mismatch" else "count_mismatch"
        return CollectionValidationResult(
            exists=True,
            valid=False,
            count=len(vectors) + (1 if anomaly == "count_mismatch" else 0),
            errors=(error,),
        )

    monkeypatch.setattr(maintenance_module, "async_get_collection_items", get_items)
    monkeypatch.setattr(maintenance_module, "async_get_collection_items_by_ids", get_items_by_ids)
    monkeypatch.setattr(maintenance_module, "async_validate_collection", validate)

    result = await handle_knowledge_maintenance(
        KnowledgeJobExecutionContext(
            job=claimed,
            worker_id="knowledge_maintenance-anomaly-worker",
            session_factory=session_factory,
        )
    )

    assert result.result["consistent"] is False
    assert result.result["repair_required"] is True

    async with session_factory() as db:
        current_knowledge_base = await db.get(KnowledgeBase, knowledge_base.id)
        migration_jobs = list(
            (
                await db.execute(
                    select(KnowledgeJob).where(
                        KnowledgeJob.knowledge_base_id == knowledge_base.id,
                        KnowledgeJob.operation == KnowledgeJobOperation.EMBEDDING_MIGRATION,
                    )
                )
            )
            .scalars()
            .all()
        )

    assert current_knowledge_base is not None
    assert current_knowledge_base.index_status == KnowledgeBaseIndexStatus.FAILED
    assert migration_jobs == []
