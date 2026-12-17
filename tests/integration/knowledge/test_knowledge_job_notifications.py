from __future__ import annotations

import asyncio
import secrets
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy.pool import NullPool

from app.core.crud.knowledge.job import knowledge_job_crud
from app.core.knowledge.organization_lifecycle import (
    coordinate_organization_cancel_request,
    coordinate_organization_terminal,
)
from app.core.knowledge_jobs.consumer import KnowledgeJobConsumer
from app.core.knowledge_jobs.executor import (
    KnowledgeJobExecutionContext,
    KnowledgeJobExecutionResult,
    KnowledgeJobExecutor,
)
from app.core.notifications.client import NotificationClient
from app.core.notifications.config import NotificationConfig
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.runtime import NotificationRuntime
from app.core.notifications.server import NotificationServer
from app.models.knowledge_base import (
    KnowledgeBase,
    KnowledgeJob,
    KnowledgeJobOperation,
    KnowledgeJobStatus,
)
from app.providers.database.time import get_database_time
from tests.integration.knowledge.knowledge_publication_support import (
    _TABLES,
    _create_managed_container,
)

_UID = "user-1"
_WAIT_SECONDS = 5.0
_WAIT_INTERVAL_SECONDS = 0.01
_QUIET_SECONDS = 0.05


@pytest_asyncio.fixture
async def knowledge_job_notifications(database_factory):
    async with database_factory(
        tables=_TABLES,
        foreign_keys=True,
        poolclass=NullPool,
    ) as factory:
        engine = factory.kw["bind"]
        assert engine is not None

        token = secrets.token_hex(32)
        server = NotificationServer(NotificationConfig(host="127.0.0.1", port=0, token=token))
        runtime = None
        context = SimpleNamespace(
            factory=factory,
            consumer=None,
            inbox=None,
            runtime=None,
        )
        try:
            await asyncio.wait_for(server.start(), timeout=_WAIT_SECONDS)
            host, port = server.address
            runtime = NotificationRuntime(
                NotificationClient(
                    NotificationConfig(host=host, port=port, token=token),
                    "knowledge-job-notifications-test",
                ),
                bind=engine.sync_engine,
            )
            context.runtime = runtime
            context.inbox = runtime.subscribe((NotificationTopic.KNOWLEDGE_JOB,))
            runtime.start()
            await asyncio.wait_for(runtime.wait_ready(), timeout=_WAIT_SECONDS)
            initial_batch = context.inbox.take()
            assert initial_batch.full_scan
            assert not initial_batch.notifications

            yield context
        finally:
            try:
                if context.consumer is not None:
                    await asyncio.wait_for(context.consumer.stop(), timeout=_WAIT_SECONDS * 2)
            finally:
                try:
                    if runtime is not None:
                        await asyncio.wait_for(runtime.stop(), timeout=_WAIT_SECONDS * 2)
                finally:
                    await asyncio.wait_for(server.stop(), timeout=_WAIT_SECONDS * 2)


async def _create_parent(factory) -> tuple[int, int]:
    async with factory() as db:
        knowledge_base = await _create_managed_container(
            db,
            suffix="knowledge-job-notifications",
        )
        parent, created = await knowledge_job_crud.create(
            db,
            uid=_UID,
            operation=KnowledgeJobOperation.MANUAL_ORGANIZE,
            dedupe_key=f"knowledge-job-notifications-parent:{knowledge_base.id}",
            request_hash="a" * 64,
            active_change_key=f"kb-organization:{knowledge_base.id}",
            knowledge_base_id=knowledge_base.id,
            payload={"source": "knowledge-job-notifications-test"},
            available_at=await get_database_time(db),
            max_attempts=1,
        )
        assert created
        assert parent.id is not None
        assert knowledge_base.id is not None
        return parent.id, knowledge_base.id


def _parent_handler(factory, child_created: asyncio.Event):
    async def handle(context: KnowledgeJobExecutionContext) -> KnowledgeJobExecutionResult:
        assert context.job.id is not None
        async with factory() as db:
            child, created = await knowledge_job_crud.create(
                db,
                uid=context.job.uid,
                operation=KnowledgeJobOperation.ORGANIZE_MUTATION,
                dedupe_key=f"knowledge-job-notifications-child:{context.job.id}",
                request_hash="b" * 64,
                parent_job_id=context.job.id,
                knowledge_base_id=context.job.knowledge_base_id,
                payload={"source": "knowledge-job-notifications-test"},
                available_at=await get_database_time(db),
                commit=False,
            )
            assert created
            assert child.id is not None
            await db.commit()
        child_created.set()
        return KnowledgeJobExecutionResult(
            result={"prepared": True},
            wait_for_children=True,
        )

    return handle


def _start_consumer(context, handlers) -> KnowledgeJobConsumer:
    consumer = KnowledgeJobConsumer(
        KnowledgeJobExecutor(handlers, session_factory=context.factory),
        session_factory=context.factory,
        poll_interval_seconds=3600,
        recovery_interval_seconds=3600,
        collection_cleanup_interval_seconds=3600,
        lease_seconds=60,
        renew_interval_seconds=20,
        max_concurrency=1,
    )
    context.consumer = consumer
    consumer.start(inbox=context.inbox)
    return consumer


async def _wait_for_parent_waiting(context, parent_id: int) -> None:
    async def wait() -> None:
        while True:
            entry = context.consumer._running.get(parent_id)
            if entry is not None and entry.waiting_for_children:
                return
            await asyncio.sleep(_WAIT_INTERVAL_SECONDS)

    await asyncio.wait_for(wait(), timeout=_WAIT_SECONDS)


async def _wait_for_status(factory, job_id: int, status: KnowledgeJobStatus) -> KnowledgeJob:
    async def wait() -> KnowledgeJob:
        while True:
            async with factory() as db:
                job = await knowledge_job_crud.get_by_id(db, uid=_UID, job_id=job_id)
            if job is not None and job.status == status:
                return job
            await asyncio.sleep(_WAIT_INTERVAL_SECONDS)

    return await asyncio.wait_for(wait(), timeout=_WAIT_SECONDS)


async def _read_organization(context, parent_id: int, knowledge_base_id: int):
    async with context.factory() as db:
        parent = await knowledge_job_crud.get_by_id(db, uid=_UID, job_id=parent_id)
        children = await knowledge_job_crud.list_children(
            db,
            uid=_UID,
            parent_job_id=parent_id,
        )
        knowledge_base = await db.get(KnowledgeBase, knowledge_base_id)
    return parent, children, knowledge_base


async def _wait_for_child_creation(
    factory,
    parent_id: int,
    child_created: asyncio.Event,
) -> KnowledgeJob:
    await asyncio.wait_for(child_created.wait(), timeout=_WAIT_SECONDS)
    async with factory() as db:
        children = await knowledge_job_crud.list_children(
            db,
            uid=_UID,
            parent_job_id=parent_id,
        )
    assert len(children) == 1
    return children[0]


@pytest.mark.asyncio
async def test_single_slot_parent_wait_claims_child_and_finishes_on_child_notification(
    knowledge_job_notifications,
):
    context = knowledge_job_notifications
    parent_id, knowledge_base_id = await _create_parent(context.factory)
    child_created = asyncio.Event()
    child_started = asyncio.Event()
    release_child = asyncio.Event()

    async def child_handler(child_context: KnowledgeJobExecutionContext) -> dict:
        child_started.set()
        await asyncio.wait_for(release_child.wait(), timeout=_WAIT_SECONDS * 3)
        await child_context.checkpoint()
        return {"child_done": True}

    _start_consumer(
        context,
        {
            KnowledgeJobOperation.MANUAL_ORGANIZE: _parent_handler(
                context.factory,
                child_created,
            ),
            KnowledgeJobOperation.ORGANIZE_MUTATION: child_handler,
        },
    )
    try:
        child = await _wait_for_child_creation(context.factory, parent_id, child_created)
        await asyncio.wait_for(child_started.wait(), timeout=_WAIT_SECONDS)
        await _wait_for_parent_waiting(context, parent_id)
        parent, children, _ = await _read_organization(context, parent_id, knowledge_base_id)
        assert parent is not None
        assert parent.status == KnowledgeJobStatus.RUNNING
        assert parent.attempt_count == 1
        assert len(children) == 1
        assert children[0].id == child.id
        assert children[0].status == KnowledgeJobStatus.RUNNING
        assert children[0].attempt_count == 1

        await asyncio.sleep(_QUIET_SECONDS)
        still_waiting = await _wait_for_status(
            context.factory,
            parent_id,
            KnowledgeJobStatus.RUNNING,
        )
        assert still_waiting.attempt_count == 1

        release_child.set()
        await _wait_for_status(context.factory, parent_id, KnowledgeJobStatus.SUCCEEDED)
    finally:
        release_child.set()

    parent, children, knowledge_base = await _read_organization(
        context,
        parent_id,
        knowledge_base_id,
    )
    assert parent is not None
    assert parent.status == KnowledgeJobStatus.SUCCEEDED
    assert parent.attempt_count == 1
    assert parent.result == {"prepared": True}
    assert len(children) == 1
    assert children[0].status == KnowledgeJobStatus.SUCCEEDED
    assert children[0].attempt_count == 1
    assert knowledge_base is not None
    assert knowledge_base.organization_last_job_id == parent_id
    assert knowledge_base.organization_last_run_at is not None
    assert knowledge_base.organization_error is None


@pytest.mark.asyncio
async def test_external_process_child_completion_wakes_waiting_parent_over_tcp(
    knowledge_job_notifications,
):
    context = knowledge_job_notifications
    parent_id, knowledge_base_id = await _create_parent(context.factory)
    child_created = asyncio.Event()
    _start_consumer(
        context,
        {
            KnowledgeJobOperation.MANUAL_ORGANIZE: _parent_handler(
                context.factory,
                child_created,
            ),
        },
    )

    child = await _wait_for_child_creation(context.factory, parent_id, child_created)
    await _wait_for_parent_waiting(context, parent_id)
    parent, children, _ = await _read_organization(context, parent_id, knowledge_base_id)
    assert parent is not None
    assert parent.status == KnowledgeJobStatus.RUNNING
    assert len(children) == 1
    assert children[0].status == KnowledgeJobStatus.PENDING

    external_owner = "independent-knowledge-worker"
    async with context.factory() as claim_db:
        claimed = await knowledge_job_crud.try_claim(
            claim_db,
            uid=_UID,
            job_id=child.id,
            owner=external_owner,
            lease_seconds=60,
            enabled_operations=(KnowledgeJobOperation.ORGANIZE_MUTATION,),
        )
    assert claimed is not None
    assert claimed.attempt_count == 1

    async with context.factory() as finish_db:
        changed = await knowledge_job_crud.mark_succeeded(
            finish_db,
            uid=_UID,
            job_id=child.id,
            owner=external_owner,
            result={"finished_by": "independent-process"},
            commit=False,
        )
        assert changed
        await coordinate_organization_terminal(
            finish_db,
            uid=_UID,
            job_id=child.id,
            commit=False,
        )
        await finish_db.commit()
    await asyncio.wait_for(context.runtime.flush(), timeout=_WAIT_SECONDS)

    await _wait_for_status(context.factory, parent_id, KnowledgeJobStatus.SUCCEEDED)
    parent, children, knowledge_base = await _read_organization(
        context,
        parent_id,
        knowledge_base_id,
    )
    assert parent is not None
    assert parent.status == KnowledgeJobStatus.SUCCEEDED
    assert parent.attempt_count == 1
    assert parent.result == {"prepared": True}
    assert len(children) == 1
    assert children[0].status == KnowledgeJobStatus.SUCCEEDED
    assert children[0].attempt_count == 1
    assert knowledge_base is not None
    assert knowledge_base.organization_last_job_id == parent_id
    assert knowledge_base.organization_last_run_at is not None
    assert knowledge_base.organization_error is None


@pytest.mark.parametrize("terminal_action", ("cancel", "fail"))
@pytest.mark.asyncio
async def test_waiting_parent_handles_cancel_or_child_failure_notifications(
    knowledge_job_notifications,
    terminal_action: str,
):
    context = knowledge_job_notifications
    parent_id, knowledge_base_id = await _create_parent(context.factory)
    child_created = asyncio.Event()
    _start_consumer(
        context,
        {
            KnowledgeJobOperation.MANUAL_ORGANIZE: _parent_handler(
                context.factory,
                child_created,
            ),
        },
    )

    child = await _wait_for_child_creation(context.factory, parent_id, child_created)
    await _wait_for_parent_waiting(context, parent_id)
    parent, children, _ = await _read_organization(context, parent_id, knowledge_base_id)
    assert parent is not None
    assert parent.status == KnowledgeJobStatus.RUNNING
    assert len(children) == 1
    assert children[0].status == KnowledgeJobStatus.PENDING

    child_error = "controlled child failure"
    if terminal_action == "cancel":
        async with context.factory() as writer:
            cancellation = await knowledge_job_crud.request_cancel(
                writer,
                uid=_UID,
                job_id=parent_id,
                commit=False,
            )
            assert cancellation.accepted
            assert cancellation.changed
            await coordinate_organization_cancel_request(
                writer,
                uid=_UID,
                job_id=parent_id,
                commit=False,
            )
            await writer.commit()
        expected_parent_status = KnowledgeJobStatus.CANCELLED
    else:
        external_owner = "independent-failing-knowledge-worker"
        async with context.factory() as claim_db:
            claimed = await knowledge_job_crud.try_claim(
                claim_db,
                uid=_UID,
                job_id=child.id,
                owner=external_owner,
                lease_seconds=60,
                enabled_operations=(KnowledgeJobOperation.ORGANIZE_MUTATION,),
            )
        assert claimed is not None
        assert claimed.attempt_count == 1
        async with context.factory() as finish_db:
            changed = await knowledge_job_crud.mark_failed(
                finish_db,
                uid=_UID,
                job_id=child.id,
                owner=external_owner,
                error=child_error,
                commit=False,
            )
            assert changed
            await coordinate_organization_terminal(
                finish_db,
                uid=_UID,
                job_id=child.id,
                error=child_error,
                commit=False,
            )
            await finish_db.commit()
        expected_parent_status = KnowledgeJobStatus.FAILED

    await asyncio.wait_for(context.runtime.flush(), timeout=_WAIT_SECONDS)
    parent = await _wait_for_status(context.factory, parent_id, expected_parent_status)
    final_parent, children, knowledge_base = await _read_organization(
        context,
        parent_id,
        knowledge_base_id,
    )
    assert final_parent is not None
    assert final_parent.attempt_count == 1
    assert len(children) == 1
    assert knowledge_base is not None

    if terminal_action == "cancel":
        assert parent.status == KnowledgeJobStatus.CANCELLED
        assert children[0].status == KnowledgeJobStatus.CANCELLED
        assert children[0].attempt_count == 0
        assert knowledge_base.organization_error is not None
    else:
        assert parent.status == KnowledgeJobStatus.FAILED
        assert parent.error == child_error
        assert children[0].status == KnowledgeJobStatus.FAILED
        assert children[0].error == child_error
        assert knowledge_base.organization_error == child_error
