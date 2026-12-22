from datetime import timedelta
from hashlib import sha256
from typing import Any
from unittest.mock import patch

import chromadb
import pytest
from sqlalchemy import select, text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from tests.unit.memory_test_support import (
    MemoryVectorBackend,
    claim_job,
    configure_store,
    create_recallable_record,
    runtime_config,
)


class _ImportSafePersistentClient:
    def __init__(self, **_kwargs: Any) -> None:
        pass


with patch.object(chromadb, "PersistentClient", _ImportSafePersistentClient):
    from app.core.constants import ERR_MEMORY_MAINTENANCE_STATE_CONFLICT, SPARSE_SEARCH_TOKENIZER_VERSION
    from app.core.crud.memory.job import memory_job_crud
    from app.core.crud.memory.maintenance import memory_maintenance_job_crud
    from app.core.crud.memory.store import memory_store_crud
    from app.core.crud.retrieval import search_token_crud
    from app.core.memory import submit_memory_reindex
    from app.core.memory.errors import MemoryConflictError
    from app.core.memory_jobs import reindex_handler
    from app.core.memory_jobs.executor import (
        MemoryJobExecutionContext,
        MemoryJobExecutor,
        MemoryJobLeaseLostError,
        MemoryJobRetryableError,
    )
    from app.core.memory_jobs.maintenance_lifecycle import finalize_maintenance_terminal_state
    from app.core.memory_jobs.maintenance_state import ValidationSnapshot, record_snapshot
    from app.core.utils.time import get_local_time
    from app.models.memory import (
        LongTermMemoryIndexStatus,
        LongTermMemoryMutationJob,
        LongTermMemoryMutationOperation,
        LongTermMemoryMutationStatus,
        LongTermMemoryOldCollectionCleanupStatus,
        LongTermMemoryRecord,
        LongTermMemoryRecordIndexStatus,
        LongTermMemorySource,
    )
    from app.models.message import Message, MessageRole, MessageType
    from app.models.profile import Profile, ProfileConfig
    from app.models.retrieval import ChatHistorySearchToken, CollectionSearchToken, SparseSearchCollection
    from app.models.session import ChatSession
    from app.providers.database.time import get_database_time


pytest_plugins = ("tests.integration.memory_fixture",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "payload"),
    [
        (LongTermMemoryMutationOperation.ORGANIZE, {}),
        (LongTermMemoryMutationOperation.ORGANIZE_MERGE, {}),
        (
            LongTermMemoryMutationOperation.DELETE_CLEANUP,
            {"source": LongTermMemorySource.AUTO_ORGANIZE.value},
        ),
    ],
)
async def test_submit_memory_reindex_rejects_active_organization_chain(
    memory_session_factory,
    operation: LongTermMemoryMutationOperation,
    payload: dict[str, Any],
) -> None:
    uid = f"memory_reindex-reindex-organization-block-{operation.value}"
    await configure_store(
        memory_session_factory,
        uid=uid,
        channel_id=31,
        model_id="memory_reindex-organization-block-model",
        dimensions=3,
        signature="memory_reindex-organization-block-signature",
        active_revision=2,
        index_revision=4,
        collection_name=f"memory_reindex-organization-block-{operation.value}",
    )

    async with memory_session_factory() as db:
        active_job, created = await memory_job_crud.create(
            db,
            uid=uid,
            operation=operation,
            dedupe_key=f"memory_reindex-active-organization-{operation.value}",
            payload=payload,
            commit=True,
        )
    assert created
    assert active_job.status == LongTermMemoryMutationStatus.PENDING

    async with memory_session_factory() as db:
        with pytest.raises(MemoryConflictError) as exc_info:
            await submit_memory_reindex(
                db,
                uid=uid,
                dedupe_key=f"memory_reindex-blocked-reindex-{operation.value}",
            )
    assert exc_info.value.message == ERR_MEMORY_MAINTENANCE_STATE_CONFLICT

    async with memory_session_factory() as db:
        store = await memory_store_crud.get_by_uid(db, uid=uid)
        blocked_job = await memory_job_crud.get_by_dedupe_key(
            db,
            uid=uid,
            dedupe_key=f"memory_reindex-blocked-reindex-{operation.value}",
        )
    assert store is not None
    assert store.index_status == LongTermMemoryIndexStatus.READY
    assert blocked_job is None


@pytest.mark.asyncio
async def test_submit_memory_reindex_does_not_block_on_unrelated_delete_cleanup(
    memory_session_factory,
) -> None:
    uid = "memory_reindex-reindex-unrelated-delete-cleanup"
    await configure_store(
        memory_session_factory,
        uid=uid,
        channel_id=32,
        model_id="memory_reindex-unrelated-cleanup-model",
        dimensions=3,
        signature="memory_reindex-unrelated-cleanup-signature",
        active_revision=2,
        index_revision=4,
        collection_name="memory_reindex-unrelated-cleanup",
    )

    async with memory_session_factory() as db:
        cleanup_job, created = await memory_job_crud.create(
            db,
            uid=uid,
            operation=LongTermMemoryMutationOperation.DELETE_CLEANUP,
            dedupe_key="memory_reindex-unrelated-delete-cleanup-job",
            payload={"source": LongTermMemorySource.USER_API.value},
            commit=True,
        )
    assert created
    assert cleanup_job.status == LongTermMemoryMutationStatus.PENDING

    async with memory_session_factory() as db:
        submission = await submit_memory_reindex(
            db,
            uid=uid,
            dedupe_key="memory_reindex-reindex-with-unrelated-cleanup",
        )
    assert submission.created
    assert submission.job.operation == LongTermMemoryMutationOperation.REINDEX


@pytest.mark.asyncio
async def test_memory_reindex_builds_switches_and_cleans_old_collection(
    memory_session_factory,
    vector_backend: MemoryVectorBackend,
) -> None:
    uid = "memory_reindex-complete-user"
    old_collection = "memory_reindex-complete-old"
    channel_id = 4
    model_id = "memory_reindex-complete-model"
    dimensions = 3
    signature = "memory_reindex-complete-signature"
    embedding_revision = 5
    index_revision = 8
    await configure_store(
        memory_session_factory,
        uid=uid,
        channel_id=channel_id,
        model_id=model_id,
        dimensions=dimensions,
        signature=signature,
        active_revision=embedding_revision,
        index_revision=index_revision,
        collection_name=old_collection,
    )
    first_record = await create_recallable_record(
        memory_session_factory,
        uid=uid,
        memory_key="first",
        version=2,
    )
    second_record = await create_recallable_record(
        memory_session_factory,
        uid=uid,
        memory_key="second",
        version=4,
    )
    vector_backend.runtime_configs[(channel_id, model_id)] = runtime_config(
        channel_id=channel_id,
        model_id=model_id,
        dimensions=dimensions,
    )
    await vector_backend.get_or_create_collection(old_collection, metadata={"legacy": True})

    async with memory_session_factory() as db:
        submission = await submit_memory_reindex(
            db,
            uid=uid,
            dedupe_key="memory_reindex-complete-dedupe",
        )
    assert submission.job.id is not None
    target_collection = submission.job.payload["target"]["collection"]

    claimed = await claim_job(
        memory_session_factory,
        uid=uid,
        operation=LongTermMemoryMutationOperation.REINDEX,
        job_id=submission.job.id,
        owner="memory-reindex-worker",
    )
    assert claimed is not None
    executor = MemoryJobExecutor(
        {LongTermMemoryMutationOperation.REINDEX: reindex_handler.handle_reindex},
        session_factory=memory_session_factory,
    )
    result = await executor.execute_claimed(claimed, "memory-reindex-worker")

    assert result.finalized
    assert result.result["finalized"] is True
    async with memory_session_factory() as db:
        finished_job = await memory_job_crud.get_by_id(db, uid=uid, job_id=submission.job.id)
        store = await memory_store_crud.get_by_uid(db, uid=uid)
    assert finished_job is not None
    assert finished_job.status == LongTermMemoryMutationStatus.SUCCEEDED
    assert store is not None
    assert store.active_embedding_channel_id == channel_id
    assert store.active_embedding_model_id == model_id
    assert store.active_embedding_dimensions == dimensions
    assert store.active_embedding_signature == signature
    assert store.active_embedding_revision == embedding_revision
    assert store.active_collection_name == target_collection
    assert store.index_revision == index_revision + 1
    assert store.index_status == LongTermMemoryIndexStatus.READY
    assert store.old_collection_name == old_collection
    assert store.old_collection_cleanup_status == LongTermMemoryOldCollectionCleanupStatus.SUCCEEDED
    assert old_collection not in vector_backend.collections

    target = vector_backend.collections.get(target_collection)
    assert target is not None
    items = target["items"]
    assert len(items) == 2
    expected_records = []
    expected_records.append(first_record)
    expected_records.append(second_record)
    checked_count = 0
    for record in expected_records:
        assert record.vector_item_id is not None
        item = items.get(record.vector_item_id)
        assert item is not None
        metadata = item["metadata"]
        assert metadata["uid"] == uid
        assert metadata["embedding_revision"] == embedding_revision
        assert metadata["version"] == record.version
        checked_count += 1
    assert checked_count == 2


@pytest.mark.asyncio
async def test_memory_reindex_rejects_corrupted_nonfirst_target_embedding(
    memory_session_factory,
    vector_backend: MemoryVectorBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uid = "memory_reindex-corrupted-nonfirst-vector-user"
    old_collection = "memory_reindex-corrupted-nonfirst-vector-old"
    channel_id = 4
    model_id = "memory_reindex-corrupted-nonfirst-vector-model"
    dimensions = 3
    signature = "memory_reindex-corrupted-nonfirst-vector-signature"
    embedding_revision = 5
    index_revision = 8
    await configure_store(
        memory_session_factory,
        uid=uid,
        channel_id=channel_id,
        model_id=model_id,
        dimensions=dimensions,
        signature=signature,
        active_revision=embedding_revision,
        index_revision=index_revision,
        collection_name=old_collection,
    )
    await create_recallable_record(
        memory_session_factory,
        uid=uid,
        memory_key="first",
        version=2,
    )
    second_record = await create_recallable_record(
        memory_session_factory,
        uid=uid,
        memory_key="second",
        version=4,
    )
    vector_backend.runtime_configs[(channel_id, model_id)] = runtime_config(
        channel_id=channel_id,
        model_id=model_id,
        dimensions=dimensions,
    )
    await vector_backend.get_or_create_collection(old_collection, metadata={"legacy": True})

    async with memory_session_factory() as db:
        submission = await submit_memory_reindex(
            db,
            uid=uid,
            dedupe_key="memory_reindex-corrupted-nonfirst-vector-dedupe",
        )
    assert submission.job.id is not None
    target_collection = submission.job.payload["target"]["collection"]

    claimed = await claim_job(
        memory_session_factory,
        uid=uid,
        operation=LongTermMemoryMutationOperation.REINDEX,
        job_id=submission.job.id,
        owner="memory-reindex-worker",
    )
    assert claimed is not None

    original_reconcile_collection = reindex_handler.reconcile_collection

    async def corrupt_second_embedding(
        context: Any,
        *,
        records: list[Any],
        config: dict[str, Any],
        purpose: str,
    ) -> Any:
        assert len(records) >= 2
        target = vector_backend.collections.get(config["collection"])
        assert target is not None
        target_item = target["items"].get(second_record.vector_item_id)
        assert target_item is not None
        assert target_item["document"] == second_record.content
        assert target_item["metadata"]["uid"] == uid
        assert target_item["metadata"]["embedding_revision"] == embedding_revision
        assert target_item["metadata"]["version"] == second_record.version
        target_item["embedding"] = [999.0] * dimensions
        return await original_reconcile_collection(
            context,
            records=records,
            config=config,
            purpose=purpose,
        )

    monkeypatch.setattr(reindex_handler, "reconcile_collection", corrupt_second_embedding)
    executor = MemoryJobExecutor(
        {LongTermMemoryMutationOperation.REINDEX: reindex_handler.handle_reindex},
        session_factory=memory_session_factory,
    )
    with pytest.raises(MemoryJobRetryableError):
        await executor.execute_claimed(claimed, "memory-reindex-worker")

    target = vector_backend.collections.get(target_collection)
    assert target is not None
    target_item = target["items"].get(second_record.vector_item_id)
    assert target_item is not None
    assert target_item["embedding"] == [999.0] * dimensions
    assert target_item["document"] == second_record.content
    assert target_item["metadata"]["uid"] == uid
    assert target_item["metadata"]["embedding_revision"] == embedding_revision
    assert target_item["metadata"]["version"] == second_record.version

    async with memory_session_factory() as db:
        store = await memory_store_crud.get_by_uid(db, uid=uid)
    assert store is not None
    assert store.active_collection_name == old_collection
    assert store.index_revision == index_revision


@pytest.mark.asyncio
async def test_memory_reindex_accepts_small_target_embedding_difference(
    memory_session_factory,
    vector_backend: MemoryVectorBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uid = "memory_reindex-small-vector-difference-user"
    old_collection = "memory_reindex-small-vector-difference-old"
    channel_id = 4
    model_id = "memory_reindex-small-vector-difference-model"
    dimensions = 3
    signature = "memory_reindex-small-vector-difference-signature"
    embedding_revision = 5
    index_revision = 8
    await configure_store(
        memory_session_factory,
        uid=uid,
        channel_id=channel_id,
        model_id=model_id,
        dimensions=dimensions,
        signature=signature,
        active_revision=embedding_revision,
        index_revision=index_revision,
        collection_name=old_collection,
    )
    await create_recallable_record(
        memory_session_factory,
        uid=uid,
        memory_key="first",
        version=2,
    )
    second_record = await create_recallable_record(
        memory_session_factory,
        uid=uid,
        memory_key="second",
        version=4,
    )
    vector_backend.runtime_configs[(channel_id, model_id)] = runtime_config(
        channel_id=channel_id,
        model_id=model_id,
        dimensions=dimensions,
    )
    await vector_backend.get_or_create_collection(old_collection, metadata={"legacy": True})

    async with memory_session_factory() as db:
        submission = await submit_memory_reindex(
            db,
            uid=uid,
            dedupe_key="memory_reindex-small-vector-difference-dedupe",
        )
    assert submission.job.id is not None
    target_collection = submission.job.payload["target"]["collection"]

    claimed = await claim_job(
        memory_session_factory,
        uid=uid,
        operation=LongTermMemoryMutationOperation.REINDEX,
        job_id=submission.job.id,
        owner="memory-reindex-worker",
    )
    assert claimed is not None

    original_reconcile_collection = reindex_handler.reconcile_collection
    perturbed = False

    async def perturb_target_embedding(
        context: Any,
        *,
        records: list[Any],
        config: dict[str, Any],
        purpose: str,
    ) -> Any:
        nonlocal perturbed
        assert len(records) >= 2
        target = vector_backend.collections.get(config["collection"])
        assert target is not None
        target_item = target["items"].get(second_record.vector_item_id)
        assert target_item is not None
        target_item["embedding"][0] += 1e-7
        perturbed = True
        return await original_reconcile_collection(
            context,
            records=records,
            config=config,
            purpose=purpose,
        )

    monkeypatch.setattr(reindex_handler, "reconcile_collection", perturb_target_embedding)
    executor = MemoryJobExecutor(
        {LongTermMemoryMutationOperation.REINDEX: reindex_handler.handle_reindex},
        session_factory=memory_session_factory,
    )
    result = await executor.execute_claimed(claimed, "memory-reindex-worker")

    assert perturbed
    assert result.finalized
    assert result.result["finalized"] is True
    async with memory_session_factory() as db:
        finished_job = await memory_job_crud.get_by_id(db, uid=uid, job_id=submission.job.id)
        store = await memory_store_crud.get_by_uid(db, uid=uid)
    assert finished_job is not None
    assert finished_job.status == LongTermMemoryMutationStatus.SUCCEEDED
    assert store is not None
    assert store.active_collection_name == target_collection
    assert store.index_revision == index_revision + 1
    assert store.index_status == LongTermMemoryIndexStatus.READY
    assert store.old_collection_name == old_collection
    assert store.old_collection_cleanup_status == LongTermMemoryOldCollectionCleanupStatus.SUCCEEDED
    assert old_collection not in vector_backend.collections


@pytest.mark.asyncio
async def test_memory_reindex_does_not_persist_progress_after_lease_loss(
    memory_session_factory,
    vector_backend: MemoryVectorBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uid = "memory_reindex-lease-user"
    old_collection = "memory_reindex-lease-old"
    target_collection = "memory_reindex-lease-target"
    channel_id = 5
    model_id = "memory_reindex-lease-model"
    dimensions = 3
    signature = "memory_reindex-lease-signature"
    embedding_revision = 3
    index_revision = 9
    await configure_store(
        memory_session_factory,
        uid=uid,
        channel_id=channel_id,
        model_id=model_id,
        dimensions=dimensions,
        signature=signature,
        active_revision=embedding_revision,
        index_revision=index_revision,
        collection_name=old_collection,
    )
    record = await create_recallable_record(
        memory_session_factory,
        uid=uid,
        memory_key="lease-record",
    )
    assert record.id is not None
    vector_backend.runtime_configs[(channel_id, model_id)] = runtime_config(
        channel_id=channel_id,
        model_id=model_id,
        dimensions=dimensions,
    )

    async with memory_session_factory() as db:
        store = await memory_store_crud.get_by_uid(db, uid=uid)
        assert store is not None
        await memory_store_crud.update_by_uid(
            db,
            uid=uid,
            index_status=LongTermMemoryIndexStatus.REINDEXING,
        )

    payload: dict[str, Any] = {
        "from": {
            "channel_id": channel_id,
            "model_id": model_id,
            "dimensions": dimensions,
            "signature": signature,
            "embedding_revision": embedding_revision,
            "collection": old_collection,
            "index_revision": index_revision,
        },
        "target": {
            "collection": target_collection,
            "index_revision": index_revision + 1,
        },
        "progress": {
            "phase": "building",
            "snapshot_initialized": True,
            "snapshot_boundary": record.id,
            "cursor": 0,
            "total_count": 1,
            "success_count": 0,
            "failure_count": 0,
        },
    }
    claimed = await claim_job(
        memory_session_factory,
        uid=uid,
        operation=LongTermMemoryMutationOperation.REINDEX,
        dedupe_key="memory_reindex-lease-dedupe",
        owner="memory_reindex-lease-worker",
        payload=payload,
    )
    assert claimed is not None
    assert claimed.id is not None
    job_id = claimed.id
    original_upsert_records = reindex_handler.upsert_records

    async def upsert_then_lose_lease(
        context: Any,
        collection_name: str,
        records: list[Any],
        config: dict[str, Any],
    ) -> None:
        await original_upsert_records(context, collection_name, records, config)
        async with memory_session_factory() as db:
            await db.execute(
                update(LongTermMemoryMutationJob)
                .where(
                    LongTermMemoryMutationJob.uid == uid,
                    LongTermMemoryMutationJob.id == job_id,
                )
                .values(
                    status=LongTermMemoryMutationStatus.RETRY,
                    locked_by=None,
                    lock_until=None,
                )
            )
            await db.commit()

    monkeypatch.setattr(reindex_handler, "upsert_records", upsert_then_lose_lease)
    executor = MemoryJobExecutor(
        {LongTermMemoryMutationOperation.REINDEX: reindex_handler.handle_reindex},
        session_factory=memory_session_factory,
    )
    with pytest.raises(MemoryJobLeaseLostError):
        await executor.execute_claimed(claimed, "memory_reindex-lease-worker")

    async with memory_session_factory() as db:
        job = await memory_job_crud.get_by_id(db, uid=uid, job_id=job_id)
    assert job is not None
    assert job.status == LongTermMemoryMutationStatus.RETRY
    assert job.payload["progress"]["cursor"] == 0
    assert job.payload["progress"]["success_count"] == 0


@pytest.mark.asyncio
async def test_memory_reindex_switch_is_fenced_after_expired_lease_recovery(
    memory_session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uid = "memory_reindex-reindex-switch-fence-user"
    old_collection = "memory_reindex-reindex-switch-fence-old"
    channel_id = 6
    model_id = "memory_reindex-reindex-switch-fence-model"
    dimensions = 3
    signature = "memory_reindex-reindex-switch-fence-signature"
    embedding_revision = 4
    index_revision = 10
    owner = "memory_reindex-reindex-switch-fence-worker"
    await configure_store(
        memory_session_factory,
        uid=uid,
        channel_id=channel_id,
        model_id=model_id,
        dimensions=dimensions,
        signature=signature,
        active_revision=embedding_revision,
        index_revision=index_revision,
        collection_name=old_collection,
    )
    record = await create_recallable_record(
        memory_session_factory,
        uid=uid,
        memory_key="switch-fence-record",
    )
    assert record.id is not None

    async with memory_session_factory() as db:
        submission = await submit_memory_reindex(
            db,
            uid=uid,
            dedupe_key="memory_reindex-reindex-switch-fence",
        )
        assert submission.job.id is not None
        await db.execute(
            update(LongTermMemoryMutationJob)
            .where(
                LongTermMemoryMutationJob.uid == uid,
                LongTermMemoryMutationJob.id == submission.job.id,
            )
            .values(max_attempts=1)
        )
        await db.commit()

    claimed = await claim_job(
        memory_session_factory,
        uid=uid,
        operation=LongTermMemoryMutationOperation.REINDEX,
        job_id=submission.job.id,
        owner=owner,
    )
    assert claimed is not None
    assert claimed.id is not None
    async with memory_session_factory() as db:
        initial_claim = await memory_job_crud.get_active_claim(
            db,
            uid=uid,
            job_id=claimed.id,
            owner=owner,
        )
        store = await memory_store_crud.get_by_uid(db, uid=uid)
    assert initial_claim is not None
    assert store is not None

    original_get_active_claim = memory_job_crud.get_active_claim
    initial_claim_check = False
    recovered = False

    async def get_claim_for_switch(_db: Any, **kwargs: Any) -> Any:
        nonlocal initial_claim_check
        if not initial_claim_check:
            initial_claim_check = True
            return initial_claim
        return await original_get_active_claim(_db, **kwargs)

    async def recover_expired_claim() -> None:
        nonlocal recovered
        if recovered:
            return
        recovered = True
        async with memory_session_factory() as recovery_db:
            now = await get_database_time(recovery_db)
            await recovery_db.execute(
                update(LongTermMemoryMutationJob)
                .where(
                    LongTermMemoryMutationJob.uid == uid,
                    LongTermMemoryMutationJob.id == claimed.id,
                )
                .values(lock_until=now - timedelta(seconds=1))
            )
            recovery = await memory_job_crud.recover_expired(
                recovery_db,
                max_attempts_error="memory_reindex lease expired",
                commit=False,
            )
            for terminal in recovery.terminal_jobs:
                await finalize_maintenance_terminal_state(
                    recovery_db,
                    job=terminal.job,
                    status=terminal.status,
                    error=terminal.error,
                )
            await recovery_db.commit()

    async def return_store_without_write(_db: Any, *, uid: str, commit: bool = True) -> Any:
        await recover_expired_claim()
        return store

    async def return_records_without_read(_db: Any, **_kwargs: Any) -> list[Any]:
        return [record]

    async def persist_payload_without_write(_db: Any, **_kwargs: Any) -> Any:
        return claimed

    monkeypatch.setattr(memory_store_crud, "lock_for_mutation", return_store_without_write)
    monkeypatch.setattr(memory_job_crud, "get_active_claim", get_claim_for_switch)
    monkeypatch.setattr(reindex_handler, "read_recallable_records", return_records_without_read)
    monkeypatch.setattr(memory_maintenance_job_crud, "update_running_payload", persist_payload_without_write)

    context = MemoryJobExecutionContext(
        job=claimed,
        worker_id=owner,
        session_factory=memory_session_factory,
    )
    validation = ValidationSnapshot(
        records=(record_snapshot(record, embedding_revision),),
        count=1,
        success_count=1,
    )
    with pytest.raises(MemoryJobLeaseLostError):
        await reindex_handler._switch_reindex(context, claimed.payload, validation)

    assert recovered
    async with memory_session_factory() as db:
        job = await memory_job_crud.get_by_id(db, uid=uid, job_id=claimed.id)
        current_store = await memory_store_crud.get_by_uid(db, uid=uid)
    assert job is not None
    assert job.status == LongTermMemoryMutationStatus.FAILED
    assert current_store is not None
    assert current_store.active_collection_name == old_collection
    assert current_store.index_revision == index_revision
    assert current_store.index_status == LongTermMemoryIndexStatus.FAILED


def _expected_reindex_token(content: str) -> tuple[str, int, list[str]]:
    return sha256(content.encode("utf-8")).hexdigest(), SPARSE_SEARCH_TOKENIZER_VERSION, content.lower().split()


async def _reindex_chat_cache(db: AsyncSession, uid: str) -> dict[int, tuple[str, int, list[str]]]:
    result = await db.execute(select(ChatHistorySearchToken).where(ChatHistorySearchToken.uid == uid))
    return {row.message_id: (row.content_hash, row.tokenizer_version, list(row.tokens)) for row in result.scalars()}


async def _reindex_collection_cache(db: AsyncSession, collection_name: str) -> dict[str, tuple[str, int, list[str]]]:
    result = await db.execute(select(CollectionSearchToken).where(CollectionSearchToken.collection_name == collection_name))
    return {row.item_id: (row.content_hash, row.tokenizer_version, list(row.tokens)) for row in result.scalars()}


async def _reindex_record_rows(db: AsyncSession) -> list[dict[str, Any]]:
    result = await db.execute(select(LongTermMemoryRecord).order_by(LongTermMemoryRecord.id))
    return [row.model_dump() for row in result.scalars()]


async def _reindex_message_rows(db: AsyncSession) -> list[dict[str, Any]]:
    result = await db.execute(select(Message).order_by(Message.id))
    return [dict(row) for row in result.scalars()]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_scope", ["none", "chat", "collection", "old_cleanup"])
async def test_memory_reindex_repairs_persisted_search_caches_and_resumes(
    memory_session_factory,
    vector_backend: MemoryVectorBackend,
    monkeypatch: pytest.MonkeyPatch,
    failure_scope: str,
) -> None:
    uid = "reindex-repair-user"
    other_uid = "reindex-repair-other-user"
    old_collection = "reindex-repair-old"
    other_collection = "reindex-repair-other"
    channel_id = 7
    model_id = "reindex-repair-model"
    dimensions = 3
    embedding_revision = 5
    index_revision = 8
    owner = "reindex-repair-worker"
    message_contents = ("old chat entry", "recent chat reply", "latest chat question")
    other_message_content = "isolated chat marker"

    await configure_store(
        memory_session_factory,
        uid=uid,
        channel_id=channel_id,
        model_id=model_id,
        dimensions=dimensions,
        signature="reindex-repair-signature",
        active_revision=embedding_revision,
        index_revision=index_revision,
        collection_name=old_collection,
    )
    await configure_store(
        memory_session_factory,
        uid=other_uid,
        channel_id=channel_id,
        model_id=model_id,
        dimensions=dimensions,
        signature="reindex-repair-signature",
        active_revision=embedding_revision,
        index_revision=index_revision,
        collection_name=other_collection,
    )
    first = await create_recallable_record(memory_session_factory, uid=uid, memory_key="first", content="orchard memory alpha", version=2)
    second = await create_recallable_record(memory_session_factory, uid=uid, memory_key="second", content="harbor memory beta", version=4)
    other = await create_recallable_record(memory_session_factory, uid=other_uid, memory_key="other", content="isolated memory marker")
    assert first.vector_item_id is not None
    assert second.vector_item_id is not None
    assert other.vector_item_id is not None
    vector_backend.runtime_configs[(channel_id, model_id)] = runtime_config(channel_id=channel_id, model_id=model_id, dimensions=dimensions)
    await vector_backend.get_or_create_collection(old_collection, metadata={"legacy": True})
    await vector_backend.upsert(old_collection, ["old-ghost"], ["orphan vector"], [[0.1, 0.2, 0.3]], [{}])
    await vector_backend.get_or_create_collection(other_collection, metadata={"legacy": True})
    await vector_backend.upsert(other_collection, [other.vector_item_id], [other.content], [[0.1, 0.2, 0.3]], [{"uid": other_uid}])

    profile_config = ProfileConfig.model_validate({"memory": {"enabled": True, "chat_history": {"top_k": 1, "candidate_k": 2}}}).model_dump(mode="json")
    messages = [
        Message(
            id=index,
            uid=uid,
            session_id="reindex-repair-session",
            profile_id=1,
            role=role,
            type=MessageType.TEXT,
            content=content,
            is_processed=True,
        )
        for index, (role, content) in enumerate(zip((MessageRole.USER, MessageRole.ASSISTANT, MessageRole.USER), message_contents), start=1)
    ]
    pending = LongTermMemoryRecord(
        uid=uid,
        memory_key="unpublished",
        content="unpublished draft",
        version=0,
        indexed_version=0,
        vector_item_id="reindex-unpublished-vector",
        is_active=False,
        index_status=LongTermMemoryRecordIndexStatus.PENDING,
    )
    deleted = LongTermMemoryRecord(
        uid=uid,
        memory_key="deleted",
        content="deleted memory",
        content_hash="d" * 64,
        version=3,
        indexed_version=3,
        vector_item_id="reindex-deleted-vector",
        is_active=False,
        index_status=LongTermMemoryRecordIndexStatus.READY,
        deleted_at=get_local_time(),
    )
    async with memory_session_factory() as db:
        db.add_all(
            [
                Profile(id=1, uid=uid, name="repair profile", configs=profile_config),
                Profile(id=2, uid=other_uid, name="isolated profile", configs=profile_config),
                ChatSession(session_id="reindex-repair-session", uid=uid, profile_id=1),
                ChatSession(session_id="reindex-repair-other-session", uid=other_uid, profile_id=2),
                *messages,
                Message(id=4, uid=other_uid, session_id="reindex-repair-other-session", profile_id=2, role=MessageRole.USER, type=MessageType.TEXT, content=other_message_content),
                pending,
                deleted,
            ]
        )
        await db.commit()
        assert (pending.is_active, pending.version, pending.index_status) == (False, 0, LongTermMemoryRecordIndexStatus.PENDING)
        assert deleted.is_active is False and deleted.deleted_at is not None
        submission = await submit_memory_reindex(db, uid=uid, dedupe_key="reindex-repair-dedupe")
    assert submission.created
    assert submission.job.id is not None
    target_collection = submission.job.payload["target"]["collection"]

    async with memory_session_factory() as db:
        db.add_all(
            [
                SparseSearchCollection(collection_name=target_collection, generation=11, deleted=False),
                SparseSearchCollection(collection_name=old_collection, generation=7, deleted=False),
                SparseSearchCollection(collection_name=other_collection, generation=9, deleted=False),
                ChatHistorySearchToken(message_id=1, uid=uid, content_hash=_expected_reindex_token(message_contents[0])[0], tokenizer_version=SPARSE_SEARCH_TOKENIZER_VERSION, tokens=["old", "chat", "entry"]),
                ChatHistorySearchToken(message_id=2, uid=uid, content_hash="0" * 64, tokenizer_version=SPARSE_SEARCH_TOKENIZER_VERSION - 1, tokens=["stale"]),
                ChatHistorySearchToken(message_id=4, uid=other_uid, content_hash=_expected_reindex_token(other_message_content)[0], tokenizer_version=SPARSE_SEARCH_TOKENIZER_VERSION, tokens=["isolated", "chat", "marker"]),
            ]
        )
        await db.flush()
        db.add_all(
            [
                CollectionSearchToken(collection_name=target_collection, item_id=first.vector_item_id, content_hash="0" * 64, tokenizer_version=SPARSE_SEARCH_TOKENIZER_VERSION - 1, tokens=["stale"]),
                CollectionSearchToken(collection_name=target_collection, item_id="target-ghost", content_hash="1" * 64, tokenizer_version=SPARSE_SEARCH_TOKENIZER_VERSION, tokens=["ghost"]),
                CollectionSearchToken(collection_name=old_collection, item_id=first.vector_item_id, content_hash="2" * 64, tokenizer_version=SPARSE_SEARCH_TOKENIZER_VERSION, tokens=["old"]),
                CollectionSearchToken(collection_name=old_collection, item_id="old-ghost", content_hash="3" * 64, tokenizer_version=SPARSE_SEARCH_TOKENIZER_VERSION, tokens=["ghost"]),
                CollectionSearchToken(collection_name=other_collection, item_id=other.vector_item_id, content_hash=_expected_reindex_token(other.content)[0], tokenizer_version=SPARSE_SEARCH_TOKENIZER_VERSION, tokens=["isolated", "memory", "marker"]),
            ]
        )
        await db.commit()
        original_records = await _reindex_record_rows(db)
        original_messages = await _reindex_message_rows(db)
        original_chat_cache = await _reindex_chat_cache(db, uid)
        original_target_cache = await _reindex_collection_cache(db, target_collection)
        original_old_cache = await _reindex_collection_cache(db, old_collection)
        other_chat_cache = await _reindex_chat_cache(db, other_uid)
        other_collection_cache = await _reindex_collection_cache(db, other_collection)

    expected_chat_cache = {2: _expected_reindex_token(message_contents[1]), 3: _expected_reindex_token(message_contents[2])}
    expected_target_cache = {
        first.vector_item_id: _expected_reindex_token(first.content),
        second.vector_item_id: _expected_reindex_token(second.content),
    }
    assert other_chat_cache == {4: _expected_reindex_token(other_message_content)}
    assert other_collection_cache == {other.vector_item_id: _expected_reindex_token(other.content)}
    claimed = await claim_job(
        memory_session_factory,
        uid=uid,
        operation=LongTermMemoryMutationOperation.REINDEX,
        job_id=submission.job.id,
        owner=owner,
    )
    assert claimed is not None
    executor = MemoryJobExecutor({LongTermMemoryMutationOperation.REINDEX: reindex_handler.handle_reindex}, session_factory=memory_session_factory)

    original_put_chat = search_token_crud.put_chat_token
    original_put_collection = search_token_crud.put_collection_tokens
    original_delete_collection = search_token_crud.delete_collection_tokens
    injected = False

    async def _fail_cache_sql(db: AsyncSession) -> None:
        nonlocal injected
        injected = True
        await db.execute(text("SELECT missing_repair_column FROM sparse_search_collection"))

    async def _fail_chat(db: AsyncSession, *, message: Message, **kwargs: Any) -> None:
        await original_put_chat(db, message=message, **kwargs)
        if message.uid == uid and not injected:
            await _fail_cache_sql(db)

    async def _fail_collection(db: AsyncSession, *, collection_name: str, **kwargs: Any) -> None:
        await original_put_collection(db, collection_name=collection_name, **kwargs)
        if collection_name == target_collection and not injected:
            await _fail_cache_sql(db)

    async def _fail_old_cleanup(db: AsyncSession, *, collection_name: str, **kwargs: Any) -> None:
        await original_delete_collection(db, collection_name=collection_name, **kwargs)
        if collection_name == old_collection and not injected:
            await _fail_cache_sql(db)

    with monkeypatch.context() as fault_patch:
        if failure_scope == "chat":
            fault_patch.setattr(search_token_crud, "put_chat_token", _fail_chat)
        if failure_scope == "collection":
            fault_patch.setattr(search_token_crud, "put_collection_tokens", _fail_collection)
        if failure_scope == "old_cleanup":
            fault_patch.setattr(search_token_crud, "delete_collection_tokens", _fail_old_cleanup)
        if failure_scope != "none":
            with pytest.raises(MemoryJobRetryableError) as exc_info:
                await executor.execute_claimed(claimed, owner)
            assert isinstance(exc_info.value.__cause__, OperationalError)

    if failure_scope != "none":
        async with memory_session_factory() as db:
            failed_job = await memory_job_crud.get_by_id(db, uid=uid, job_id=submission.job.id)
            failed_store = await memory_store_crud.get_by_uid(db, uid=uid)
            old_state = await db.get(SparseSearchCollection, old_collection)
            assert failed_job is not None and failed_job.status == LongTermMemoryMutationStatus.RUNNING
            assert failed_job.locked_by == owner and failed_job.result is None
            assert failed_store is not None
            assert old_state is not None and (old_state.generation, old_state.deleted) == (7, False)
            assert await _reindex_collection_cache(db, old_collection) == original_old_cache
            assert await _reindex_chat_cache(db, other_uid) == other_chat_cache
            assert await _reindex_collection_cache(db, other_collection) == other_collection_cache
            assert await _reindex_record_rows(db) == original_records
            failed_chat_cache = await _reindex_chat_cache(db, uid)
            failed_target_cache = await _reindex_collection_cache(db, target_collection)

    if failure_scope in {"chat", "collection"}:
        assert failed_store.active_collection_name == old_collection
        assert failed_store.index_revision == index_revision
        assert failed_store.index_status == LongTermMemoryIndexStatus.REINDEXING
        assert failed_store.old_collection_cleanup_job_id is None
        assert failed_chat_cache == original_chat_cache
        assert failed_target_cache == original_target_cache
        assert old_collection in vector_backend.collections

    if failure_scope == "old_cleanup":
        assert failed_store.active_collection_name == target_collection
        assert failed_store.index_revision == index_revision + 1
        assert failed_store.index_status == LongTermMemoryIndexStatus.READY
        assert failed_store.old_collection_cleanup_job_id == submission.job.id
        assert failed_store.old_collection_cleanup_status == LongTermMemoryOldCollectionCleanupStatus.RUNNING
        assert failed_chat_cache == expected_chat_cache
        assert failed_target_cache == expected_target_cache
        assert old_collection not in vector_backend.collections

    result = await executor.execute_claimed(claimed, owner)
    assert result.finalized and result.result["finalized"] is True
    async with memory_session_factory() as db:
        finished_job = await memory_job_crud.get_by_id(db, uid=uid, job_id=submission.job.id)
        store = await memory_store_crud.get_by_uid(db, uid=uid)
        target_state = await db.get(SparseSearchCollection, target_collection)
        old_state = await db.get(SparseSearchCollection, old_collection)
        other_state = await db.get(SparseSearchCollection, other_collection)
        assert finished_job is not None and finished_job.status == LongTermMemoryMutationStatus.SUCCEEDED
        assert finished_job.locked_by is None and finished_job.lock_until is None
        assert store is not None
        assert store.active_collection_name == target_collection
        assert store.index_revision == index_revision + 1
        assert store.active_embedding_revision == embedding_revision
        assert store.index_status == LongTermMemoryIndexStatus.READY
        assert store.old_collection_name == old_collection
        assert store.old_collection_cleanup_status == LongTermMemoryOldCollectionCleanupStatus.SUCCEEDED
        assert target_state is not None and target_state.generation > 11 and target_state.deleted is False
        assert old_state is not None and old_state.generation > 7 and old_state.deleted is True
        assert other_state is not None and (other_state.generation, other_state.deleted) == (9, False)
        assert await _reindex_chat_cache(db, uid) == expected_chat_cache
        assert await _reindex_collection_cache(db, target_collection) == expected_target_cache
        assert await _reindex_collection_cache(db, old_collection) == {}
        assert await _reindex_chat_cache(db, other_uid) == other_chat_cache
        assert await _reindex_collection_cache(db, other_collection) == other_collection_cache
        assert await _reindex_record_rows(db) == original_records
        assert await _reindex_message_rows(db) == original_messages

    assert old_collection not in vector_backend.collections
    target_items = vector_backend.collections[target_collection]["items"]
    assert set(target_items) == {first.vector_item_id, second.vector_item_id}
    for record in (first, second):
        item = target_items[record.vector_item_id]
        assert item["document"] == record.content
        assert len(item["embedding"]) == dimensions
        assert item["metadata"]["memory_id"] == record.id
        assert item["metadata"]["uid"] == uid
        assert item["metadata"]["version"] == record.version
        assert item["metadata"]["embedding_revision"] == embedding_revision
    assert {content for _config, batch in vector_backend.embedding_calls for content in batch} == {first.content, second.content}
    assert vector_backend.collections[other_collection]["items"] == {other.vector_item_id: {"document": other.content, "embedding": [0.1, 0.2, 0.3], "metadata": {"uid": other_uid}}}
