from __future__ import annotations

import asyncio
import secrets
from enum import StrEnum
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

import app.models  # noqa: F401
from app.core.crud.knowledge.job import knowledge_job_crud
from app.core.crud.memory.job import memory_job_crud
from app.core.notifications.client import NotificationClient
from app.core.notifications.config import NotificationConfig
from app.core.notifications.inbox import NotificationInbox
from app.core.notifications.protocol import (
    Notification,
    NotificationResource,
    NotificationTopic,
)
from app.core.notifications.runtime import NotificationRuntime
from app.core.notifications.server import NotificationServer
from app.models.knowledge_base import KnowledgeJob, KnowledgeJobOperation
from app.models.memory import (
    LongTermMemoryMutationJob,
    LongTermMemoryMutationOperation,
)
from app.providers.database import ensure_sqlite_outer_transaction
from app.providers.database.time import get_database_time

_UID = "memory-job-notification-user"
_WAIT_SECONDS = 5.0
_QUIET_SECONDS = 0.1


class _JobDomain(StrEnum):
    MEMORY = "memory"
    KNOWLEDGE = "knowledge"


_DOMAINS = (_JobDomain.MEMORY, _JobDomain.KNOWLEDGE)


@pytest_asyncio.fixture
async def job_notification_context(database_factory):
    async with database_factory() as factory:
        engine = factory.kw["bind"]
        assert engine is not None
        token = secrets.token_hex(32)
        server = NotificationServer(NotificationConfig(host="127.0.0.1", port=0, token=token))
        runtime = None
        try:
            await asyncio.wait_for(server.start(), timeout=_WAIT_SECONDS)
            host, port = server.address
            config = NotificationConfig(host=host, port=port, token=token)
            client = NotificationClient(config, "memory-job-notifications-test")
            runtime = NotificationRuntime(client, bind=engine.sync_engine)
            inboxes = {
                NotificationTopic.MEMORY_JOB: runtime.subscribe((NotificationTopic.MEMORY_JOB,)),
                NotificationTopic.KNOWLEDGE_JOB: runtime.subscribe((NotificationTopic.KNOWLEDGE_JOB,)),
            }
            runtime.start()
            await asyncio.wait_for(runtime.wait_ready(), timeout=_WAIT_SECONDS)
            for inbox in inboxes.values():
                batch = inbox.take()
                assert batch.full_scan
                assert not batch.notifications

            yield SimpleNamespace(factory=factory, runtime=runtime, inboxes=inboxes)
        finally:
            try:
                if runtime is not None:
                    await asyncio.wait_for(runtime.stop(), timeout=_WAIT_SECONDS * 2)
            finally:
                await asyncio.wait_for(server.stop(), timeout=_WAIT_SECONDS * 2)


def _topic(domain: _JobDomain) -> NotificationTopic:
    if domain is _JobDomain.MEMORY:
        return NotificationTopic.MEMORY_JOB
    return NotificationTopic.KNOWLEDGE_JOB


def _resource_type(domain: _JobDomain) -> str:
    if domain is _JobDomain.MEMORY:
        return "memory_job"
    return "knowledge_job"


def _inbox(context, domain: _JobDomain) -> NotificationInbox:
    return context.inboxes[_topic(domain)]


async def _create_job(
    db: AsyncSession,
    domain: _JobDomain,
    *,
    dedupe_key: str,
    dbtime,
    commit: bool = False,
):
    if domain is _JobDomain.MEMORY:
        return await memory_job_crud.create(
            db,
            uid=_UID,
            operation=LongTermMemoryMutationOperation.EXTRACT,
            dedupe_key=dedupe_key,
            available_at=dbtime,
            commit=commit,
        )
    return await knowledge_job_crud.create(
        db,
        uid=_UID,
        operation=KnowledgeJobOperation.REINDEX,
        knowledge_base_id=1,
        request_hash="a" * 64,
        dedupe_key=dedupe_key,
        available_at=dbtime,
        commit=commit,
    )


async def _request_cancel(db: AsyncSession, domain: _JobDomain, job_id: int):
    if domain is _JobDomain.MEMORY:
        return await memory_job_crud.request_cancel(db, uid=_UID, job_id=job_id, commit=False)
    return await knowledge_job_crud.request_cancel(db, uid=_UID, job_id=job_id, commit=False)


async def _claim_job(db: AsyncSession, domain: _JobDomain, job_id: int, owner: str):
    if domain is _JobDomain.MEMORY:
        return await memory_job_crud.try_claim(
            db,
            uid=_UID,
            job_id=job_id,
            owner=owner,
            lease_seconds=300,
        )
    return await knowledge_job_crud.try_claim(
        db,
        uid=_UID,
        job_id=job_id,
        owner=owner,
        lease_seconds=300,
    )


async def _release_for_retry(
    db: AsyncSession,
    domain: _JobDomain,
    *,
    job_id: int,
    owner: str,
    commit: bool,
) -> bool:
    if domain is _JobDomain.MEMORY:
        return await memory_job_crud.release_for_retry(
            db,
            uid=_UID,
            job_id=job_id,
            owner=owner,
            error="temporary failure",
            delay_seconds=60,
            commit=commit,
        )
    return await knowledge_job_crud.release_for_retry(
        db,
        uid=_UID,
        job_id=job_id,
        owner=owner,
        error="temporary failure",
        delay_seconds=60,
        commit=commit,
    )


async def _read_job(context, domain: _JobDomain, job_id: int):
    async with context.factory() as reader:
        if domain is _JobDomain.MEMORY:
            result = await reader.execute(select(LongTermMemoryMutationJob).where(LongTermMemoryMutationJob.uid == _UID, LongTermMemoryMutationJob.id == job_id).execution_options(populate_existing=True))
        else:
            result = await reader.execute(select(KnowledgeJob).where(KnowledgeJob.uid == _UID, KnowledgeJob.id == job_id).execution_options(populate_existing=True))
        return result.scalars().one_or_none()


async def _count_jobs(context, domain: _JobDomain, dedupe_key: str) -> int:
    async with context.factory() as reader:
        if domain is _JobDomain.MEMORY:
            statement = (
                select(func.count())
                .select_from(LongTermMemoryMutationJob)
                .where(
                    LongTermMemoryMutationJob.uid == _UID,
                    LongTermMemoryMutationJob.dedupe_key == dedupe_key,
                )
            )
        else:
            statement = (
                select(func.count())
                .select_from(KnowledgeJob)
                .where(
                    KnowledgeJob.uid == _UID,
                    KnowledgeJob.dedupe_key == dedupe_key,
                )
            )
        return await reader.scalar(statement)


async def _assert_quiet(context) -> None:
    await asyncio.wait_for(context.runtime.flush(), timeout=_WAIT_SECONDS * 2)
    for inbox in context.inboxes.values():
        assert not await inbox.wait(_QUIET_SECONDS)


async def _receive_one(context, domain: _JobDomain) -> Notification:
    inbox = _inbox(context, domain)
    assert await inbox.wait(_WAIT_SECONDS), "timed out waiting for notification delivery"
    batch = inbox.take()
    assert not batch.full_scan
    assert len(batch.notifications) == 1
    return batch.notifications[0]


def _assert_job_notification(notification: Notification, domain: _JobDomain, job_id: int) -> None:
    assert notification.topic == _topic(domain)
    assert notification.event == "changed"
    assert notification.source == "memory-job-notifications-test"
    assert notification.scope.uid == _UID
    assert notification.resource == NotificationResource(
        type=_resource_type(domain),
        id=str(job_id),
    )
    assert notification.data == {}


def _assert_job_state(job, domain: _JobDomain, status) -> None:
    assert job.uid == _UID
    assert job.status == status
    if domain is _JobDomain.MEMORY:
        assert job.operation == LongTermMemoryMutationOperation.EXTRACT
    else:
        assert job.operation == KnowledgeJobOperation.REINDEX


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_create_notification_waits_for_outer_commit_and_duplicate_is_silent(
    job_notification_context,
    domain: _JobDomain,
) -> None:
    context = job_notification_context
    dedupe_key = f"{domain.value}-create-notification"

    async with context.factory() as writer:
        await ensure_sqlite_outer_transaction(writer)
        dbtime = await get_database_time(writer)
        async with writer.begin_nested():
            job, created = await _create_job(
                writer,
                domain,
                dedupe_key=dedupe_key,
                dbtime=dbtime,
            )
            assert created is True
            assert job.id is not None
            job_id = job.id
            await writer.flush()
            await _assert_quiet(context)

        await _assert_quiet(context)
        await writer.commit()

    persisted = await _read_job(context, domain, job_id)
    assert persisted is not None
    _assert_job_state(persisted, domain, "pending")
    notification = await _receive_one(context, domain)
    _assert_job_notification(notification, domain, job_id)
    await _assert_quiet(context)

    async with context.factory() as writer:
        duplicate, created = await _create_job(
            writer,
            domain,
            dedupe_key=dedupe_key,
            dbtime=await get_database_time(writer),
        )
        assert created is False
        assert duplicate.id == job_id
        await writer.commit()

    assert await _count_jobs(context, domain, dedupe_key) == 1
    await _assert_quiet(context)


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_root_rollback_discards_created_job_and_notification(
    job_notification_context,
    domain: _JobDomain,
) -> None:
    context = job_notification_context
    dedupe_key = f"{domain.value}-rolled-back-create"

    async with context.factory() as writer:
        await ensure_sqlite_outer_transaction(writer)
        async with writer.begin_nested():
            job, created = await _create_job(
                writer,
                domain,
                dedupe_key=dedupe_key,
                dbtime=await get_database_time(writer),
            )
            assert created is True
            assert job.id is not None
            job_id = job.id
            await writer.flush()
            await _assert_quiet(context)

        await _assert_quiet(context)
        await writer.rollback()

    await _assert_quiet(context)
    assert await _read_job(context, domain, job_id) is None
    assert await _count_jobs(context, domain, dedupe_key) == 0


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_request_cancel_notifies_only_after_commit_and_persists_cancelled(
    job_notification_context,
    domain: _JobDomain,
) -> None:
    context = job_notification_context
    dedupe_key = f"{domain.value}-cancel-notification"
    async with context.factory() as db:
        job, created = await _create_job(
            db,
            domain,
            dedupe_key=dedupe_key,
            dbtime=await get_database_time(db),
            commit=True,
        )
    assert created is True
    assert job.id is not None
    job_id = job.id
    _assert_job_notification(await _receive_one(context, domain), domain, job_id)

    async with context.factory() as writer:
        await ensure_sqlite_outer_transaction(writer)
        cancellation = await _request_cancel(writer, domain, job_id)
        assert cancellation.accepted is True
        assert cancellation.changed is True
        assert cancellation.job is not None
        _assert_job_state(cancellation.job, domain, "cancelled")
        await _assert_quiet(context)
        await writer.commit()

    persisted = await _read_job(context, domain, job_id)
    assert persisted is not None
    _assert_job_state(persisted, domain, "cancelled")
    assert persisted.finished_at is not None
    _assert_job_notification(await _receive_one(context, domain), domain, job_id)
    await _assert_quiet(context)


@pytest.mark.parametrize("domain", _DOMAINS, ids=("memory", "knowledge"))
@pytest.mark.asyncio
async def test_release_for_retry_requires_owner_and_outer_commit_for_notification(
    job_notification_context,
    domain: _JobDomain,
) -> None:
    context = job_notification_context
    dedupe_key = f"{domain.value}-retry-notification"
    owner = "memory-job-notification-worker"
    async with context.factory() as db:
        job, created = await _create_job(
            db,
            domain,
            dedupe_key=dedupe_key,
            dbtime=await get_database_time(db),
            commit=True,
        )
    assert created is True
    assert job.id is not None
    job_id = job.id
    _assert_job_notification(await _receive_one(context, domain), domain, job_id)

    async with context.factory() as db:
        claimed = await _claim_job(db, domain, job_id, owner)
    assert claimed is not None
    _assert_job_state(claimed, domain, "running")
    assert claimed.locked_by == owner
    _assert_job_notification(await _receive_one(context, domain), domain, job_id)

    async with context.factory() as db:
        changed = await _release_for_retry(
            db,
            domain,
            job_id=job_id,
            owner="wrong-memory-job-owner",
            commit=False,
        )
        assert changed is False
        await db.rollback()

    still_running = await _read_job(context, domain, job_id)
    assert still_running is not None
    _assert_job_state(still_running, domain, "running")
    assert still_running.locked_by == owner
    await _assert_quiet(context)

    async with context.factory() as writer:
        await ensure_sqlite_outer_transaction(writer)
        dbtime = await get_database_time(writer)
        changed = await _release_for_retry(
            writer,
            domain,
            job_id=job_id,
            owner=owner,
            commit=False,
        )
        assert changed is True
        await writer.flush()
        await _assert_quiet(context)
        await writer.commit()

    retried = await _read_job(context, domain, job_id)
    assert retried is not None
    _assert_job_state(retried, domain, "retry")
    assert retried.available_at > dbtime
    assert retried.error == "temporary failure"
    assert retried.locked_by is None
    assert retried.lock_until is None
    _assert_job_notification(await _receive_one(context, domain), domain, job_id)
    await _assert_quiet(context)
