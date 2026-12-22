from __future__ import annotations

import asyncio
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from enum import StrEnum
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

import app.models  # noqa: F401
from app.core.crud.knowledge.job import knowledge_job_crud
from app.core.crud.memory.job import memory_job_crud
from app.core.knowledge_jobs.consumer import KnowledgeJobConsumer
from app.core.knowledge_jobs.executor import (
    KnowledgeJobExecutor,
    KnowledgeJobRetryableError,
)
from app.core.memory_jobs.consumer import MemoryJobConsumer
from app.core.memory_jobs.executor import MemoryJobExecutor, MemoryJobRetryableError
from app.core.notifications.client import NotificationClient
from app.core.notifications.config import NotificationConfig
from app.core.notifications.inbox import NotificationInbox
from app.core.notifications.protocol import (
    Notification,
    NotificationResource,
    NotificationScope,
    NotificationTopic,
)
from app.core.notifications.runtime import NotificationRuntime
from app.core.notifications.server import NotificationServer
from app.core.retrieval import maintenance
from app.core.retrieval.maintenance import rebuild_search_token_cache
from app.models.channel import ModelChannel
from app.models.knowledge_base import (
    KnowledgeBase,
    KnowledgeJob,
    KnowledgeJobOperation,
)
from app.models.memory import (
    LongTermMemoryMutationJob,
    LongTermMemoryMutationOperation,
)
from app.providers.database import ensure_sqlite_outer_transaction
from app.providers.database.time import get_database_time
from app.workers import memory as memory_worker_module

_UID = "memory-consumer-notifications-user"
_WAIT_SECONDS = 6.0
_STOP_SECONDS = 15.0


class _JobDomain(StrEnum):
    MEMORY = "memory"
    KNOWLEDGE = "knowledge"


_DOMAINS = (_JobDomain.MEMORY, _JobDomain.KNOWLEDGE)


@pytest_asyncio.fixture
async def consumer_notification_context(database_factory) -> AsyncIterator[SimpleNamespace]:
    async with database_factory(foreign_keys=False) as factory:
        engine = factory.kw["bind"]
        assert engine is not None

        async with factory() as db:
            channel = ModelChannel(
                name="memory-consumer-notifications-embedding",
                api_key="test-api-key",
                base_url="https://embedding.invalid/v1",
                model_ids=[],
            )
            db.add(channel)
            await db.flush()
            assert channel.id is not None
            knowledge_base = KnowledgeBase(
                uid=_UID,
                name="consumer notification knowledge base",
                embedding_channel_id=channel.id,
                embedding_model_id="test-embedding-model",
                embedding_dimensions=2,
                collection_name="memory-consumer-notifications-collection",
            )
            db.add(knowledge_base)
            await db.commit()
            knowledge_base_id = knowledge_base.id
            assert knowledge_base_id is not None

        token = secrets.token_hex(32)
        server = NotificationServer(NotificationConfig(host="127.0.0.1", port=0, token=token))
        servers = [server]
        runtime: NotificationRuntime | None = None
        try:
            await asyncio.wait_for(server.start(), timeout=_WAIT_SECONDS)
            host, port = server.address
            config = NotificationConfig(host=host, port=port, token=token)
            client = NotificationClient(config, "memory-consumer-notifications-test")
            runtime = NotificationRuntime(client, bind=engine.sync_engine)
            inboxes = {
                NotificationTopic.MEMORY_JOB: runtime.subscribe((NotificationTopic.MEMORY_JOB,)),
                NotificationTopic.KNOWLEDGE_JOB: runtime.subscribe((NotificationTopic.KNOWLEDGE_JOB,)),
            }
            peer_inboxes = {
                NotificationTopic.MEMORY_JOB: runtime.subscribe((NotificationTopic.MEMORY_JOB,)),
                NotificationTopic.KNOWLEDGE_JOB: runtime.subscribe((NotificationTopic.KNOWLEDGE_JOB,)),
            }
            runtime.start()
            await asyncio.wait_for(runtime.wait_ready(), timeout=_WAIT_SECONDS)
            for inbox in (*inboxes.values(), *peer_inboxes.values()):
                batch = inbox.take()
                assert batch.full_scan
                assert not batch.notifications

            yield SimpleNamespace(
                factory=factory,
                engine=engine,
                runtime=runtime,
                inboxes=inboxes,
                peer_inboxes=peer_inboxes,
                knowledge_base_id=knowledge_base_id,
                host=host,
                port=port,
                token=token,
                servers=servers,
            )
        finally:
            try:
                if runtime is not None:
                    await asyncio.wait_for(runtime.stop(), timeout=_STOP_SECONDS)
            finally:
                for active_server in reversed(servers):
                    await asyncio.wait_for(active_server.stop(), timeout=_STOP_SECONDS)


def _topic(domain: _JobDomain) -> NotificationTopic:
    if domain is _JobDomain.MEMORY:
        return NotificationTopic.MEMORY_JOB
    return NotificationTopic.KNOWLEDGE_JOB


def _resource_type(domain: _JobDomain) -> str:
    if domain is _JobDomain.MEMORY:
        return "memory_job"
    return "knowledge_job"


def _inbox(context: SimpleNamespace, domain: _JobDomain) -> NotificationInbox:
    return context.inboxes[_topic(domain)]


@asynccontextmanager
async def _running_consumer(
    context: SimpleNamespace,
    domain: _JobDomain,
    handler,
    *,
    poll_interval_seconds: float = 3600,
    max_concurrency: int = 4,
    recovery_interval_seconds: float = 3600,
    recovery_retry_delay_seconds: float = 3600,
) -> AsyncIterator[SimpleNamespace]:
    inbox = _inbox(context, domain)
    original_wait = inbox.wait
    first_scan_finished = asyncio.Event()

    async def observe_first_scan(timeout: float) -> bool:
        if not first_scan_finished.is_set():
            first_scan_finished.set()
        return await original_wait(timeout)

    inbox.wait = observe_first_scan
    common_options = {
        "session_factory": context.factory,
        "poll_interval_seconds": poll_interval_seconds,
        "lease_seconds": 7200,
        "renew_interval_seconds": 3600,
        "recovery_interval_seconds": recovery_interval_seconds,
        "max_concurrency": max_concurrency,
        "recovery_retry_delay_seconds": recovery_retry_delay_seconds,
    }
    if domain is _JobDomain.MEMORY:
        executor = MemoryJobExecutor(
            {LongTermMemoryMutationOperation.EXTRACT: handler},
            session_factory=context.factory,
        )
        consumer = MemoryJobConsumer(executor, **common_options)
    else:
        executor = KnowledgeJobExecutor(
            {KnowledgeJobOperation.REINDEX: handler},
            session_factory=context.factory,
        )
        consumer = KnowledgeJobConsumer(
            executor,
            collection_cleanup_interval_seconds=3600,
            **common_options,
        )

    try:
        consumer.start(inbox=inbox)
        await asyncio.wait_for(first_scan_finished.wait(), timeout=_WAIT_SECONDS)
        yield SimpleNamespace(consumer=consumer, inbox=inbox)
    finally:
        try:
            await asyncio.wait_for(consumer.stop(), timeout=_STOP_SECONDS)
        finally:
            inbox.wait = original_wait


async def _insert_job(
    db: AsyncSession,
    context: SimpleNamespace,
    domain: _JobDomain,
    *,
    dedupe_key: str,
    available_at=None,
):
    if available_at is None:
        available_at = await get_database_time(db)
    if domain is _JobDomain.MEMORY:
        job, created = await memory_job_crud.create(
            db,
            uid=_UID,
            operation=LongTermMemoryMutationOperation.EXTRACT,
            dedupe_key=dedupe_key,
            payload={"source": "notification-contract-test"},
            available_at=available_at,
            commit=False,
        )
    else:
        job, created = await knowledge_job_crud.create(
            db,
            uid=_UID,
            operation=KnowledgeJobOperation.REINDEX,
            knowledge_base_id=context.knowledge_base_id,
            request_hash="a" * 64,
            dedupe_key=dedupe_key,
            payload={"source": "notification-contract-test"},
            available_at=available_at,
            commit=False,
        )
    assert created
    return job


async def _create_committed_job(
    context: SimpleNamespace,
    domain: _JobDomain,
    *,
    dedupe_key: str,
    available_at=None,
) -> int:
    async with context.factory() as db:
        job = await _insert_job(
            db,
            context,
            domain,
            dedupe_key=dedupe_key,
            available_at=available_at,
        )
        assert job.id is not None
        job_id = job.id
        await db.commit()
    return job_id


async def _read_job(context: SimpleNamespace, domain: _JobDomain, job_id: int):
    if domain is _JobDomain.MEMORY:
        model = LongTermMemoryMutationJob
    else:
        model = KnowledgeJob
    async with context.factory() as reader:
        result = await reader.execute(select(model).where(model.uid == _UID, model.id == job_id).execution_options(populate_existing=True))
        return result.scalars().one_or_none()


async def _read_job_and_database_time(context: SimpleNamespace, domain: _JobDomain, job_id: int):
    if domain is _JobDomain.MEMORY:
        model = LongTermMemoryMutationJob
    else:
        model = KnowledgeJob
    async with context.factory() as reader:
        now = await get_database_time(reader)
        result = await reader.execute(select(model).where(model.uid == _UID, model.id == job_id).execution_options(populate_existing=True))
        return result.scalars().one_or_none(), now


async def _wait_for_status(
    context: SimpleNamespace,
    domain: _JobDomain,
    job_id: int,
    status: str,
):
    async def wait_for_job():
        while True:
            job = await _read_job(context, domain, job_id)
            if job is not None and job.status == status:
                return job
            await asyncio.sleep(0.025)

    return await asyncio.wait_for(wait_for_job(), timeout=_WAIT_SECONDS)


async def _wait_until_available(
    context: SimpleNamespace,
    domain: _JobDomain,
    job_id: int,
    calls: list,
    expected_calls: int,
):
    async def wait_for_deadline():
        while True:
            job, database_now = await _read_job_and_database_time(context, domain, job_id)
            assert job is not None
            if database_now >= job.available_at:
                return job
            assert len(calls) == expected_calls
            await asyncio.sleep(0.025)

    return await asyncio.wait_for(wait_for_deadline(), timeout=_WAIT_SECONDS)


def _assert_success(job, *, result: dict, attempt_count: int) -> None:
    assert job.status == "succeeded"
    assert job.result == result
    assert job.attempt_count == attempt_count


async def _request_cancel(context: SimpleNamespace, domain: _JobDomain, job_id: int) -> None:
    async with context.factory() as db:
        if domain is _JobDomain.MEMORY:
            cancellation = await memory_job_crud.request_cancel(
                db,
                uid=_UID,
                job_id=job_id,
                commit=False,
            )
        else:
            cancellation = await knowledge_job_crud.request_cancel(
                db,
                uid=_UID,
                job_id=job_id,
                commit=False,
            )
        assert cancellation.accepted
        assert cancellation.changed
        await db.commit()


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_committed_jobs_execute_once_after_flush_rollback_and_duplicate_notification(
    consumer_notification_context,
    domain: _JobDomain,
) -> None:
    context = consumer_notification_context
    calls: list[str] = []

    async def handler(execution_context):
        calls.append(execution_context.job.dedupe_key)
        return {"dedupe_key": execution_context.job.dedupe_key}

    async with _running_consumer(context, domain, handler):
        async with context.factory() as writer:
            await ensure_sqlite_outer_transaction(writer)
            async with writer.begin_nested():
                rolled_back = await _insert_job(
                    writer,
                    context,
                    domain,
                    dedupe_key=f"{domain.value}-rolled-back",
                )
                assert rolled_back.id is not None
                rolled_back_id = rolled_back.id
                await writer.flush()
                await asyncio.wait_for(context.runtime.flush(), timeout=_STOP_SECONDS)
                await asyncio.sleep(0.15)
                assert calls == []
            await writer.rollback()

        await asyncio.wait_for(context.runtime.flush(), timeout=_STOP_SECONDS)
        assert await _read_job(context, domain, rolled_back_id) is None
        assert calls == []

        committed_id = await _create_committed_job(
            context,
            domain,
            dedupe_key=f"{domain.value}-committed",
        )
        await _wait_for_status(context, domain, committed_id, "succeeded")
        persisted = await _read_job(context, domain, committed_id)
        assert persisted is not None
        _assert_success(
            persisted,
            result={"dedupe_key": f"{domain.value}-committed"},
            attempt_count=1,
        )
        assert calls == [f"{domain.value}-committed"]

        duplicate = Notification(
            topic=_topic(domain),
            event="changed",
            source="consumer-notification-replay-test",
            scope=NotificationScope(uid=_UID),
            resource=NotificationResource(type=_resource_type(domain), id=str(committed_id)),
        )
        await asyncio.wait_for(context.runtime.client.publish(duplicate), timeout=_WAIT_SECONDS)
        await asyncio.wait_for(context.runtime.client.publish(duplicate), timeout=_WAIT_SECONDS)
        await asyncio.sleep(0.15)

        persisted = await _read_job(context, domain, committed_id)
        assert persisted is not None
        _assert_success(
            persisted,
            result={"dedupe_key": f"{domain.value}-committed"},
            attempt_count=1,
        )
        assert calls == [f"{domain.value}-committed"]


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_capacity_release_wakes_second_job_without_polling_or_busy_loop(
    consumer_notification_context,
    domain: _JobDomain,
) -> None:
    context = consumer_notification_context
    first_key = f"{domain.value}-capacity-first"
    second_key = f"{domain.value}-capacity-second"
    first_started = asyncio.Event()
    second_started = asyncio.Event()
    release_first = asyncio.Event()
    calls: list[str] = []

    async def handler(execution_context):
        key = execution_context.job.dedupe_key
        calls.append(key)
        if key == first_key:
            first_started.set()
            await asyncio.wait_for(release_first.wait(), timeout=_STOP_SECONDS)
        elif key == second_key:
            second_started.set()
        return {"dedupe_key": key}

    async with _running_consumer(context, domain, handler, max_concurrency=1):
        first_id = await _create_committed_job(context, domain, dedupe_key=first_key)
        await asyncio.wait_for(first_started.wait(), timeout=_WAIT_SECONDS)

        async with context.factory() as db:
            available_at = await get_database_time(db) + timedelta(seconds=2)
        second_id = await _create_committed_job(
            context,
            domain,
            dedupe_key=second_key,
            available_at=available_at,
        )
        await asyncio.wait_for(context.runtime.flush(), timeout=_STOP_SECONDS)

        selects: list[str] = []

        def count_selects(_connection, _cursor, statement, _parameters, _context, _executemany):
            if statement.lstrip().upper().startswith("SELECT"):
                selects.append(statement)

        event.listen(context.engine.sync_engine, "before_cursor_execute", count_selects)
        try:
            select_count_at_capacity = len(selects)
            await asyncio.sleep(2.4)
            assert len(selects) - select_count_at_capacity <= 4
        finally:
            event.remove(context.engine.sync_engine, "before_cursor_execute", count_selects)

        await asyncio.wait_for(context.runtime.publisher.stop(), timeout=_STOP_SECONDS)
        release_first.set()
        await asyncio.wait_for(second_started.wait(), timeout=_WAIT_SECONDS)
        await _wait_for_status(context, domain, first_id, "succeeded")
        await _wait_for_status(context, domain, second_id, "succeeded")

        first_job = await _read_job(context, domain, first_id)
        second_job = await _read_job(context, domain, second_id)
        assert first_job is not None
        assert second_job is not None
        _assert_success(first_job, result={"dedupe_key": first_key}, attempt_count=1)
        _assert_success(second_job, result={"dedupe_key": second_key}, attempt_count=1)
        assert calls == [first_key, second_key]


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_future_job_and_retry_run_only_after_database_available_at_without_external_wake(
    consumer_notification_context,
    domain: _JobDomain,
) -> None:
    context = consumer_notification_context
    key = f"{domain.value}-available-at-retry"
    attempts: list[tuple[int, object, object]] = []
    first_started = asyncio.Event()
    second_started = asyncio.Event()

    async def handler(execution_context):
        job = execution_context.job
        async with context.factory() as db:
            database_now = await get_database_time(db)
        attempts.append((job.attempt_count, database_now, job.available_at))
        if job.attempt_count == 1:
            first_started.set()
            await asyncio.wait_for(context.runtime.publisher.stop(), timeout=_STOP_SECONDS)
        if job.attempt_count == 1 and domain is _JobDomain.MEMORY:
            raise MemoryJobRetryableError("temporary failure", {"attempt": 1})
        if job.attempt_count == 1:
            raise KnowledgeJobRetryableError("temporary failure", {"attempt": 1})
        second_started.set()
        return {"attempt": job.attempt_count, "dedupe_key": job.dedupe_key}

    async with _running_consumer(context, domain, handler):
        async with context.factory() as db:
            first_available_at = await get_database_time(db) + timedelta(seconds=2)
        job_id = await _create_committed_job(
            context,
            domain,
            dedupe_key=key,
            available_at=first_available_at,
        )

        await _wait_until_available(context, domain, job_id, attempts, expected_calls=0)
        await asyncio.wait_for(first_started.wait(), timeout=_WAIT_SECONDS)
        retry_job = await _wait_for_status(context, domain, job_id, "retry")
        await _wait_until_available(context, domain, job_id, attempts, expected_calls=1)
        await asyncio.wait_for(second_started.wait(), timeout=_WAIT_SECONDS)
        await _wait_for_status(context, domain, job_id, "succeeded")

        persisted = await _read_job(context, domain, job_id)
        assert persisted is not None
        _assert_success(
            persisted,
            result={"attempt": 2, "dedupe_key": key},
            attempt_count=2,
        )
        assert retry_job.available_at > first_available_at
        assert [attempt for attempt, _now, _available in attempts] == [1, 2]
        assert all(database_now >= available_at for _attempt, database_now, available_at in attempts)


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_job_becoming_due_during_claimable_scan_executes_without_another_notification(
    consumer_notification_context,
    domain: _JobDomain,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = consumer_notification_context
    scan_finished = asyncio.Event()
    release_scan = asyncio.Event()
    calls: list[tuple[int, int, object, object]] = []

    async def handler(execution_context):
        job = execution_context.job
        assert job.id is not None
        async with context.factory() as db:
            executed_at = await get_database_time(db)
        calls.append((job.id, job.attempt_count, executed_at, job.available_at))
        return {"job_id": job.id, "attempt_count": job.attempt_count}

    if domain is _JobDomain.MEMORY:
        crud = memory_job_crud
    else:
        crud = knowledge_job_crud
    original_list_claimable = crud.list_claimable_for_worker
    paused_first_empty_scan = False

    async def pause_first_empty_scan(db, **kwargs):
        nonlocal paused_first_empty_scan
        candidates = await original_list_claimable(db, **kwargs)
        if not candidates and not paused_first_empty_scan:
            paused_first_empty_scan = True
            scan_finished.set()
            await release_scan.wait()
        return candidates

    async with _running_consumer(
        context,
        domain,
        handler,
        poll_interval_seconds=3600,
        recovery_interval_seconds=3600,
        recovery_retry_delay_seconds=3600,
    ):
        monkeypatch.setattr(crud, "list_claimable_for_worker", pause_first_empty_scan)
        try:
            async with context.factory() as db:
                available_at = await get_database_time(db) + timedelta(seconds=2)
            job_id = await _create_committed_job(
                context,
                domain,
                dedupe_key=f"{domain.value}-due-during-claimable-scan",
                available_at=available_at,
            )

            await asyncio.wait_for(scan_finished.wait(), timeout=_WAIT_SECONDS)
            await _wait_until_available(context, domain, job_id, calls, expected_calls=0)
            await asyncio.wait_for(context.runtime.publisher.stop(), timeout=_STOP_SECONDS)
            release_scan.set()

            await _wait_for_status(context, domain, job_id, "succeeded")
            persisted = await _read_job(context, domain, job_id)
            assert persisted is not None
            _assert_success(
                persisted,
                result={"job_id": job_id, "attempt_count": 1},
                attempt_count=1,
            )
            assert len(calls) == 1
            called_job_id, attempt_count, executed_at, executed_available_at = calls[0]
            assert called_job_id == job_id
            assert attempt_count == 1
            assert executed_at >= executed_available_at
        finally:
            release_scan.set()


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_polling_recovers_job_when_publisher_is_stopped_but_listener_remains(
    consumer_notification_context,
    domain: _JobDomain,
) -> None:
    context = consumer_notification_context
    key = f"{domain.value}-poll-recovery"
    calls: list[str] = []
    started = asyncio.Event()

    async def handler(execution_context):
        calls.append(execution_context.job.dedupe_key)
        started.set()
        return {"dedupe_key": execution_context.job.dedupe_key}

    async with _running_consumer(
        context,
        domain,
        handler,
        poll_interval_seconds=0.15,
    ):
        await asyncio.wait_for(context.runtime.publisher.stop(), timeout=_STOP_SECONDS)
        job_id = await _create_committed_job(context, domain, dedupe_key=key)

        await asyncio.wait_for(started.wait(), timeout=_WAIT_SECONDS)
        await _wait_for_status(context, domain, job_id, "succeeded")
        persisted = await _read_job(context, domain, job_id)
        assert persisted is not None
        _assert_success(persisted, result={"dedupe_key": key}, attempt_count=1)
        assert calls == [key]


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_reconnected_center_wakes_consumer_for_job_created_during_outage(
    consumer_notification_context,
    domain: _JobDomain,
) -> None:
    context = consumer_notification_context
    key = f"{domain.value}-center-reconnect"
    calls: list[str] = []
    started = asyncio.Event()

    async def handler(execution_context):
        calls.append(execution_context.job.dedupe_key)
        started.set()
        return {"dedupe_key": execution_context.job.dedupe_key}

    async with _running_consumer(context, domain, handler):
        await asyncio.wait_for(context.servers[0].stop(), timeout=_STOP_SECONDS)
        job_id = await _create_committed_job(context, domain, dedupe_key=key)
        await asyncio.wait_for(context.runtime.flush(), timeout=_STOP_SECONDS)
        await asyncio.sleep(0.15)
        persisted = await _read_job(context, domain, job_id)
        assert persisted is not None
        assert persisted.status == "pending"
        assert calls == []

        restored_server = NotificationServer(NotificationConfig(host=context.host, port=context.port, token=context.token))
        await asyncio.wait_for(restored_server.start(), timeout=_WAIT_SECONDS)
        context.servers.append(restored_server)

        await asyncio.wait_for(started.wait(), timeout=_WAIT_SECONDS)
        await _wait_for_status(context, domain, job_id, "succeeded")
        persisted = await _read_job(context, domain, job_id)
        assert persisted is not None
        _assert_success(persisted, result={"dedupe_key": key}, attempt_count=1)
        assert calls == [key]


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_idle_consumer_does_not_issue_periodic_selects(
    consumer_notification_context,
    domain: _JobDomain,
) -> None:
    context = consumer_notification_context

    async def handler(_execution_context):
        return {"unexpected": True}

    async with _running_consumer(context, domain, handler):
        selects: list[str] = []

        def count_selects(_connection, _cursor, statement, _parameters, _context, _executemany):
            if statement.lstrip().upper().startswith("SELECT"):
                selects.append(statement)

        event.listen(context.engine.sync_engine, "before_cursor_execute", count_selects)
        try:
            await asyncio.sleep(0.4)
        finally:
            event.remove(context.engine.sync_engine, "before_cursor_execute", count_selects)

        assert selects == []


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_cancelled_pending_job_stays_cancelled_and_never_enters_handler(
    consumer_notification_context,
    domain: _JobDomain,
) -> None:
    context = consumer_notification_context
    calls: list[str] = []

    async def handler(execution_context):
        calls.append(execution_context.job.dedupe_key)
        return {"dedupe_key": execution_context.job.dedupe_key}

    async with _running_consumer(context, domain, handler):
        async with context.factory() as db:
            available_at = await get_database_time(db) + timedelta(hours=1)
        job_id = await _create_committed_job(
            context,
            domain,
            dedupe_key=f"{domain.value}-cancel-before-run",
            available_at=available_at,
        )
        await asyncio.wait_for(context.runtime.flush(), timeout=_STOP_SECONDS)
        await _request_cancel(context, domain, job_id)
        await asyncio.wait_for(context.runtime.flush(), timeout=_STOP_SECONDS)
        await asyncio.sleep(0.15)

        persisted = await _read_job(context, domain, job_id)
        assert persisted is not None
        assert persisted.status == "cancelled"
        assert persisted.attempt_count == 0
        assert persisted.finished_at is not None
        assert calls == []


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_competing_consumers_fill_both_slots_after_claim_notification(
    consumer_notification_context,
    domain: _JobDomain,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = consumer_notification_context
    async with context.factory() as db:
        now = await get_database_time(db)
        if domain is _JobDomain.MEMORY:
            jobs = [
                LongTermMemoryMutationJob(
                    uid=_UID,
                    operation=LongTermMemoryMutationOperation.EXTRACT,
                    dedupe_key=f"{domain.value}-compete-{index}",
                    available_at=now,
                )
                for index in range(2)
            ]
        else:
            jobs = [
                KnowledgeJob(
                    uid=_UID,
                    operation=KnowledgeJobOperation.REINDEX,
                    dedupe_key=f"{domain.value}-compete-{index}",
                    request_hash="b" * 64,
                    knowledge_base_id=context.knowledge_base_id,
                    available_at=now,
                )
                for index in range(2)
            ]
        db.add_all(jobs)
        await db.flush()
        job_ids = [job.id for job in jobs]
        assert all(job_id is not None for job_id in job_ids)
        await db.commit()

    expected_job_ids = {int(job_id) for job_id in job_ids}
    started_jobs: asyncio.Queue[int] = asyncio.Queue()
    release_handlers = asyncio.Event()
    release_candidate_queries = asyncio.Event()
    both_candidate_queries_ready = asyncio.Event()
    candidate_query_ids: list[tuple[int, ...]] = []

    async def handler(execution_context):
        job_id = execution_context.job.id
        assert job_id is not None
        await started_jobs.put(job_id)
        await asyncio.wait_for(release_handlers.wait(), timeout=_STOP_SECONDS)
        return {"job_id": job_id}

    if domain is _JobDomain.MEMORY:
        crud = memory_job_crud
        original_list_claimable = memory_job_crud.list_claimable_for_worker
    else:
        crud = knowledge_job_crud
        original_list_claimable = knowledge_job_crud.list_claimable_for_worker

    async def synchronize_first_candidates(db, **kwargs):
        candidates = await original_list_claimable(db, **kwargs)
        if not candidates or len(candidate_query_ids) >= 2:
            return candidates
        candidate_query_ids.append(tuple(int(candidate.id) for candidate in candidates))
        if len(candidate_query_ids) == 2:
            both_candidate_queries_ready.set()
        await asyncio.wait_for(release_candidate_queries.wait(), timeout=_STOP_SECONDS)
        return candidates

    monkeypatch.setattr(crud, "list_claimable_for_worker", synchronize_first_candidates)

    common_options = {
        "session_factory": context.factory,
        "poll_interval_seconds": 3600,
        "lease_seconds": 7200,
        "renew_interval_seconds": 3600,
        "recovery_interval_seconds": 3600,
        "max_concurrency": 1,
        "recovery_retry_delay_seconds": 3600,
    }
    consumers = []
    if domain is _JobDomain.MEMORY:
        consumers = [
            MemoryJobConsumer(
                MemoryJobExecutor(
                    {LongTermMemoryMutationOperation.EXTRACT: handler},
                    session_factory=context.factory,
                ),
                **common_options,
            )
            for _ in range(2)
        ]
    else:
        consumers = [
            KnowledgeJobConsumer(
                KnowledgeJobExecutor(
                    {KnowledgeJobOperation.REINDEX: handler},
                    session_factory=context.factory,
                ),
                collection_cleanup_interval_seconds=3600,
                **common_options,
            )
            for _ in range(2)
        ]
    inboxes = (_inbox(context, domain), context.peer_inboxes[_topic(domain)])

    try:
        for consumer, inbox in zip(consumers, inboxes, strict=True):
            consumer.start(inbox=inbox)

        await asyncio.wait_for(both_candidate_queries_ready.wait(), timeout=_WAIT_SECONDS)
        assert len(candidate_query_ids) == 2
        assert all(candidate_ids[0] == min(expected_job_ids) for candidate_ids in candidate_query_ids)
        release_candidate_queries.set()

        async def collect_started_jobs() -> list[int]:
            started_ids = []
            for _ in range(2):
                started_ids.append(await asyncio.wait_for(started_jobs.get(), timeout=5))
            return started_ids

        started_ids = await asyncio.wait_for(collect_started_jobs(), timeout=5)
        assert len(set(started_ids)) == 2
        assert set(started_ids) == expected_job_ids

        running_jobs = [await _read_job(context, domain, job_id) for job_id in expected_job_ids]
        assert all(job is not None for job in running_jobs)
        assert all(job.status == "running" for job in running_jobs)
        assert all(job.attempt_count == 1 for job in running_jobs)
        owners = {job.locked_by for job in running_jobs}
        assert None not in owners
        assert len(owners) == 2

        release_handlers.set()
        for job_id in expected_job_ids:
            await _wait_for_status(context, domain, job_id, "succeeded")
        for job_id in expected_job_ids:
            succeeded = await _read_job(context, domain, job_id)
            assert succeeded is not None
            _assert_success(succeeded, result={"job_id": job_id}, attempt_count=1)
    finally:
        release_candidate_queries.set()
        release_handlers.set()
        await asyncio.wait_for(
            asyncio.gather(*(consumer.stop() for consumer in consumers)),
            timeout=_STOP_SECONDS,
        )


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_consumer_recovers_expired_lease_during_runtime(
    consumer_notification_context,
    domain: _JobDomain,
) -> None:
    context = consumer_notification_context
    handler_calls: list[tuple[int, object, object]] = []
    handler_started = asyncio.Event()

    async def handler(execution_context):
        job = execution_context.job
        async with context.factory() as db:
            executed_at = await get_database_time(db)
        handler_calls.append((job.attempt_count, job.locked_by, executed_at))
        handler_started.set()
        return {
            "attempt": job.attempt_count,
            "job_id": job.id,
            "owner": job.locked_by,
        }

    async with _running_consumer(
        context,
        domain,
        handler,
        recovery_interval_seconds=0.15,
        recovery_retry_delay_seconds=1,
    ):
        await asyncio.wait_for(context.runtime.publisher.stop(), timeout=_STOP_SECONDS)

        async with context.factory() as db:
            database_now = await get_database_time(db)
            lock_until = database_now + timedelta(seconds=1)
            available_at = database_now
            if domain is _JobDomain.MEMORY:
                job = LongTermMemoryMutationJob(
                    uid=_UID,
                    operation=LongTermMemoryMutationOperation.EXTRACT,
                    dedupe_key="memory-runtime-expired-lease",
                    status="running",
                    available_at=available_at,
                    attempt_count=1,
                    max_attempts=3,
                    locked_by="stopped-worker",
                    lock_until=lock_until,
                )
            else:
                job = KnowledgeJob(
                    uid=_UID,
                    operation=KnowledgeJobOperation.REINDEX,
                    dedupe_key="knowledge-runtime-expired-lease",
                    request_hash="c" * 64,
                    knowledge_base_id=context.knowledge_base_id,
                    status="running",
                    available_at=available_at,
                    attempt_count=1,
                    max_attempts=3,
                    locked_by="stopped-worker",
                    lock_until=lock_until,
                )
            db.add(job)
            await db.flush()
            assert job.id is not None
            job_id = job.id
            await db.commit()

        await asyncio.wait_for(handler_started.wait(), timeout=_STOP_SECONDS)
        succeeded = await _wait_for_status(context, domain, job_id, "succeeded")
        persisted = await _read_job(context, domain, job_id)

        assert persisted is not None
        _assert_success(
            persisted,
            result={
                "attempt": 2,
                "job_id": job_id,
                "owner": handler_calls[0][1],
            },
            attempt_count=2,
        )
        assert succeeded.locked_by is None
        assert len(handler_calls) == 1
        attempt, owner, executed_at = handler_calls[0]
        assert attempt == 2
        assert owner != "stopped-worker"
        assert executed_at >= lock_until
        assert executed_at >= available_at


@pytest.mark.parametrize(
    "stop_while_running",
    [False, True],
    ids=("complete", "stop-while-running"),
)
@pytest.mark.asyncio
async def test_memory_worker_executes_both_job_domains_and_releases_notifications(
    consumer_notification_context,
    monkeypatch: pytest.MonkeyPatch,
    stop_while_running: bool,
) -> None:
    context = consumer_notification_context
    worker_engine = create_async_engine(context.engine.url, connect_args={"timeout": 30})
    worker_factory = async_sessionmaker(worker_engine, expire_on_commit=False)
    release_handlers = asyncio.Event()
    if not stop_while_running:
        release_handlers.set()

    handler_calls = {domain: [] for domain in _DOMAINS}
    handler_started = {domain: asyncio.Event() for domain in _DOMAINS}
    first_consumer_wait = {domain: asyncio.Event() for domain in _DOMAINS}
    captured_stop_events: list[asyncio.Event] = []
    created_runtimes: list[NotificationRuntime] = []
    runtime_created = asyncio.Event()

    async def _create_database_tables() -> None:
        pass

    async def _rebuild_search_cache(stop_event: asyncio.Event) -> None:
        await rebuild_search_token_cache(stop_event, session_factory=worker_factory)

    async def _get_collection_items(*_args, **_kwargs) -> dict:
        return {"ids": [], "documents": [], "metadatas": []}

    def _capture_stop_event(stop_event: asyncio.Event) -> None:
        captured_stop_events.append(stop_event)

    async def _run_handler(domain: _JobDomain, execution_context) -> dict:
        job_id = execution_context.job.id
        assert job_id is not None
        handler_calls[domain].append(job_id)
        handler_started[domain].set()
        await release_handlers.wait()
        return {"domain": domain.value, "job_id": job_id}

    async def _memory_handler(execution_context) -> dict:
        return await _run_handler(_JobDomain.MEMORY, execution_context)

    async def _knowledge_handler(execution_context) -> dict:
        return await _run_handler(_JobDomain.KNOWLEDGE, execution_context)

    async def _create_notification_runtime(process_name: str, *, bind) -> NotificationRuntime:
        client = NotificationClient(
            NotificationConfig(host=context.host, port=context.port, token=context.token),
            f"{process_name}-worker-integration-test",
        )
        assert bind is worker_engine.sync_engine
        runtime = NotificationRuntime(client, bind=bind)
        original_subscribe = runtime.subscribe

        def _subscribe(topics) -> NotificationInbox:
            subscribed_topics = tuple(topics)
            inbox = original_subscribe(subscribed_topics)
            for domain in _DOMAINS:
                if _topic(domain) not in subscribed_topics:
                    continue
                original_wait = inbox.wait

                async def _observe_first_wait(
                    timeout: float,
                    *,
                    _domain: _JobDomain = domain,
                    _original_wait=original_wait,
                ) -> bool:
                    if runtime.ready.is_set():
                        first_consumer_wait[_domain].set()
                    return await _original_wait(timeout)

                inbox.wait = _observe_first_wait
                break
            return inbox

        runtime.subscribe = _subscribe
        created_runtimes.append(runtime)
        runtime_created.set()
        return runtime

    consumer_options = {
        "session_factory": worker_factory,
        "poll_interval_seconds": 3600,
        "lease_seconds": 7200,
        "renew_interval_seconds": 3600,
        "recovery_interval_seconds": 3600,
        "recovery_retry_delay_seconds": 3600,
    }

    def _create_memory_consumer() -> MemoryJobConsumer:
        executor = MemoryJobExecutor(
            {LongTermMemoryMutationOperation.EXTRACT: _memory_handler},
            session_factory=worker_factory,
        )
        return MemoryJobConsumer(executor, **consumer_options)

    def _create_knowledge_consumer() -> KnowledgeJobConsumer:
        executor = KnowledgeJobExecutor(
            {KnowledgeJobOperation.REINDEX: _knowledge_handler},
            session_factory=worker_factory,
        )
        return KnowledgeJobConsumer(
            executor,
            collection_cleanup_interval_seconds=3600,
            **consumer_options,
        )

    monkeypatch.setattr(memory_worker_module, "engine", worker_engine)
    monkeypatch.setattr(memory_worker_module, "create_database_tables", _create_database_tables)
    monkeypatch.setattr(memory_worker_module, "install_shutdown_signal_handlers", _capture_stop_event)
    monkeypatch.setattr(memory_worker_module, "create_notification_runtime", _create_notification_runtime)
    monkeypatch.setattr(memory_worker_module, "create_memory_job_consumer", _create_memory_consumer)
    monkeypatch.setattr(memory_worker_module, "create_knowledge_job_consumer", _create_knowledge_consumer)
    monkeypatch.setattr(memory_worker_module, "rebuild_search_token_cache", _rebuild_search_cache)
    monkeypatch.setattr(maintenance.vector_backend, "async_get_collection_items", _get_collection_items)

    worker_task = asyncio.create_task(memory_worker_module.run_memory_worker())
    try:
        await asyncio.wait_for(runtime_created.wait(), timeout=_WAIT_SECONDS)
        assert len(created_runtimes) == 1
        worker_runtime = created_runtimes[0]
        await asyncio.wait_for(worker_runtime.wait_ready(), timeout=_WAIT_SECONDS)
        await asyncio.wait_for(
            asyncio.gather(*(first_consumer_wait[domain].wait() for domain in _DOMAINS)),
            timeout=_WAIT_SECONDS,
        )

        job_ids = {}
        for domain in _DOMAINS:
            job_ids[domain] = await _create_committed_job(
                context,
                domain,
                dedupe_key=f"{domain.value}-worker-entry-{secrets.token_hex(4)}",
            )

        await asyncio.wait_for(
            asyncio.gather(*(handler_started[domain].wait() for domain in _DOMAINS)),
            timeout=_WAIT_SECONDS,
        )
        assert all(handler_calls[domain] == [job_ids[domain]] for domain in _DOMAINS)

        if stop_while_running:
            running_jobs = {domain: await _read_job(context, domain, job_ids[domain]) for domain in _DOMAINS}
            assert all(job is not None for job in running_jobs.values())
            assert all(job.status == "running" for job in running_jobs.values())
            assert all(job.locked_by is not None for job in running_jobs.values())
            assert all(job.lock_until is not None for job in running_jobs.values())
            assert all(job.attempt_count == 1 for job in running_jobs.values())
            assert all(job.finished_at is None for job in running_jobs.values())
            assert not release_handlers.is_set()
        else:
            for domain in _DOMAINS:
                await _wait_for_status(context, domain, job_ids[domain], "succeeded")
            for domain in _DOMAINS:
                persisted = await _read_job(context, domain, job_ids[domain])
                assert persisted is not None
                _assert_success(
                    persisted,
                    result={"domain": domain.value, "job_id": job_ids[domain]},
                    attempt_count=1,
                )
                assert handler_calls[domain] == [job_ids[domain]]

        assert len(captured_stop_events) == 1
        captured_stop_events[0].set()
        await asyncio.wait_for(worker_task, timeout=_STOP_SECONDS)

        if stop_while_running:
            assert not release_handlers.is_set()
            for domain in _DOMAINS:
                await _wait_for_status(context, domain, job_ids[domain], "retry")
                persisted = await _read_job(context, domain, job_ids[domain])
                assert persisted is not None
                assert persisted.status == "retry"
                assert persisted.locked_by is None
                assert persisted.lock_until is None
                assert persisted.attempt_count == 1
                assert persisted.finished_at is None
                assert handler_calls[domain] == [job_ids[domain]]

        assert len(created_runtimes) == 1

        async def _wait_for_single_recipient(domain: _JobDomain) -> None:
            probe = Notification(
                topic=_topic(domain),
                event="changed",
                source="memory-worker-integration-probe",
                scope=NotificationScope(uid=_UID),
                resource=NotificationResource(
                    type="memory_worker_probe",
                    id=secrets.token_hex(4),
                ),
            )
            async with asyncio.timeout(_WAIT_SECONDS):
                while True:
                    published = await context.runtime.client.publish(probe)
                    if published.recipient_count == 1:
                        return
                    await asyncio.sleep(0.025)

        for domain in _DOMAINS:
            await _wait_for_single_recipient(domain)
    finally:
        try:
            if captured_stop_events:
                captured_stop_events[0].set()
            if not worker_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(worker_task), timeout=_STOP_SECONDS)
                except TimeoutError:
                    worker_task.cancel()
                    await asyncio.wait_for(
                        asyncio.gather(worker_task, return_exceptions=True),
                        timeout=_STOP_SECONDS,
                    )
            else:
                await worker_task
        finally:
            await worker_engine.dispose()
