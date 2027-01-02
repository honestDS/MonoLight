import asyncio
import sys
from datetime import UTC, datetime

import pytest
from sqlalchemy import event, update
from sqlalchemy.exc import OperationalError

from app.core.crud.worker.lease import worker_lease_crud
from app.models.worker_lease import WorkerLease
from app.providers.database import AsyncSessionLocal
from app.providers.database.client import CancellationSafeAsyncSession
from app.providers.database.time import get_database_time, get_database_timestamp
from app.workers import lease as lease_runner


@pytest.fixture(autouse=True)
async def clean_worker_lease_table(database_factory, monkeypatch):
    async with database_factory(
        tables=[WorkerLease.__table__],
        foreign_keys=True,
        wal=True,
        session_class=CancellationSafeAsyncSession,
    ) as factory:
        monkeypatch.setattr(sys.modules[__name__], "AsyncSessionLocal", factory)
        monkeypatch.setattr(lease_runner, "AsyncSessionLocal", factory)
        yield


@pytest.mark.asyncio
async def test_worker_lease_is_exclusive_and_owner_scoped():
    async with AsyncSessionLocal() as db:
        first_acquired = await worker_lease_crud.acquire(
            db,
            worker_name="background_task",
            owner_id="worker-a",
            lease_seconds=30,
        )

    async with AsyncSessionLocal() as db:
        second_acquired = await worker_lease_crud.acquire(
            db,
            worker_name="background_task",
            owner_id="worker-b",
            lease_seconds=30,
        )
        wrong_owner_renewed = await worker_lease_crud.renew(
            db,
            worker_name="background_task",
            owner_id="worker-b",
            lease_seconds=30,
        )
        wrong_owner_released = await worker_lease_crud.release(
            db,
            worker_name="background_task",
            owner_id="worker-b",
        )

    async with AsyncSessionLocal() as db:
        owner_renewed = await worker_lease_crud.renew(
            db,
            worker_name="background_task",
            owner_id="worker-a",
            lease_seconds=30,
        )
        owner_released = await worker_lease_crud.release(
            db,
            worker_name="background_task",
            owner_id="worker-a",
        )

    async with AsyncSessionLocal() as db:
        acquired_after_release = await worker_lease_crud.acquire(
            db,
            worker_name="background_task",
            owner_id="worker-b",
            lease_seconds=30,
        )

    assert first_acquired is True
    assert second_acquired is False
    assert wrong_owner_renewed is False
    assert wrong_owner_released is False
    assert owner_renewed is True
    assert owner_released is True
    assert acquired_after_release is True


@pytest.mark.asyncio
async def test_expired_worker_lease_can_be_taken_over():
    async with AsyncSessionLocal() as db:
        assert await worker_lease_crud.acquire(
            db,
            worker_name="message_platform",
            owner_id="worker-a",
            lease_seconds=30,
        )
        database_now = await get_database_timestamp(db)
        await db.execute(update(WorkerLease).where(WorkerLease.worker_name == "message_platform").values(lease_until=database_now - 1))
        await db.commit()

    async with AsyncSessionLocal() as db:
        acquired = await worker_lease_crud.acquire(
            db,
            worker_name="message_platform",
            owner_id="worker-b",
            lease_seconds=30,
        )
        stale_owner_renewed = await worker_lease_crud.renew(
            db,
            worker_name="message_platform",
            owner_id="worker-a",
            lease_seconds=30,
        )
        lease = await worker_lease_crud.get_by_name(db, "message_platform")

    assert acquired is True
    assert stale_owner_renewed is False
    assert lease is not None
    assert lease.owner_id == "worker-b"
    assert isinstance(lease.lease_until, int)
    assert isinstance(lease.updated_at, int)


@pytest.mark.parametrize("scenario", ["same-new-role", "different-new-roles", "same-expired-role"])
@pytest.mark.asyncio
async def test_worker_lease_concurrent_acquisition_across_sqlite_sessions(scenario):
    attempts_by_scenario = {
        "same-new-role": [("background_task", f"owner-{index}") for index in range(4)],
        "different-new-roles": [(worker_name, f"owner-{worker_name}") for worker_name in ("background_task", "message_platform", "session_reply", "startup_cleanup")],
        "same-expired-role": [("background_task", f"owner-{index}") for index in range(4)],
    }
    expected_success_count_by_scenario = {
        "same-new-role": 1,
        "different-new-roles": 4,
        "same-expired-role": 1,
    }
    attempts = attempts_by_scenario[scenario]

    if scenario == "same-expired-role":
        async with AsyncSessionLocal() as db:
            database_now = await get_database_timestamp(db)
            db.add(
                WorkerLease(
                    worker_name="background_task",
                    owner_id="expired-owner",
                    lease_until=database_now - 1,
                    updated_at=database_now - 1,
                )
            )
            await db.commit()

    barrier = asyncio.Barrier(4)

    async def _acquire_lease(worker_name, owner_id):
        """在独立 SQLite 会话中统一放行并领取指定角色租约。"""
        async with AsyncSessionLocal() as db:
            await barrier.wait()
            acquired = await worker_lease_crud.acquire(
                db,
                worker_name=worker_name,
                owner_id=owner_id,
                lease_seconds=60,
            )
        return worker_name, owner_id, acquired

    results = await asyncio.wait_for(
        asyncio.gather(*(_acquire_lease(worker_name, owner_id) for worker_name, owner_id in attempts)),
        timeout=30,
    )

    assert sum(acquired for _, _, acquired in results) == expected_success_count_by_scenario[scenario]
    successful_owner_by_role = {}
    for worker_name, owner_id, acquired in results:
        if acquired:
            successful_owner_by_role[worker_name] = owner_id

    role_names = {worker_name for worker_name, _ in attempts}
    assert set(successful_owner_by_role) == role_names

    leases = {}
    async with AsyncSessionLocal() as db:
        for worker_name in role_names:
            leases[worker_name] = await worker_lease_crud.get_by_name(db, worker_name)

    for worker_name, lease in leases.items():
        assert lease is not None
        assert lease.owner_id == successful_owner_by_role[worker_name]
        assert isinstance(lease.lease_until, int)
        assert isinstance(lease.updated_at, int)
        assert lease.lease_until == lease.updated_at + 60


@pytest.mark.asyncio
async def test_worker_lease_works_without_sqlite_unixepoch():
    engine = AsyncSessionLocal.kw["bind"].sync_engine

    @event.listens_for(engine, "connect")
    def disable_unixepoch(dbapi_connection, _connection_record):
        dbapi_connection.create_function("unixepoch", -1, None)

    async with AsyncSessionLocal() as db:
        acquire_started_at = await get_database_time(db)
        acquired = await worker_lease_crud.acquire(
            db,
            worker_name="background_task",
            owner_id="worker-a",
            lease_seconds=30,
        )
        acquire_finished_at = await get_database_time(db)
        lease = await worker_lease_crud.get_by_name(db, "background_task")

    assert acquired is True
    assert lease is not None
    assert lease.owner_id == "worker-a"
    assert isinstance(lease.lease_until, int)
    assert isinstance(lease.updated_at, int)
    updated_at = datetime.fromtimestamp(lease.updated_at, UTC).replace(tzinfo=None)
    assert acquire_started_at <= updated_at <= acquire_finished_at

    async with AsyncSessionLocal() as db:
        renew_started_at = await get_database_time(db)
        renewed = await worker_lease_crud.renew(
            db,
            worker_name="background_task",
            owner_id="worker-a",
            lease_seconds=60,
        )
        renew_finished_at = await get_database_time(db)
        lease = await worker_lease_crud.get_by_name(db, "background_task")

    assert renewed is True
    assert lease is not None
    assert lease.owner_id == "worker-a"
    assert isinstance(lease.lease_until, int)
    assert isinstance(lease.updated_at, int)
    updated_at = datetime.fromtimestamp(lease.updated_at, UTC).replace(tzinfo=None)
    assert renew_started_at <= updated_at <= renew_finished_at
    assert lease.lease_until == lease.updated_at + 60

    async with AsyncSessionLocal() as db:
        released = await worker_lease_crud.release(
            db,
            worker_name="background_task",
            owner_id="worker-a",
        )
        lease = await worker_lease_crud.get_by_name(db, "background_task")

    assert released is True
    assert lease is None


@pytest.mark.asyncio
async def test_worker_lease_runner_waits_then_starts_after_acquiring(monkeypatch):
    acquire_attempts = 0
    worker_started = False
    shutdown_event = asyncio.Event()

    async def acquire(worker_name, owner_id):
        nonlocal acquire_attempts
        acquire_attempts += 1
        return acquire_attempts == 2

    async def release(worker_name, owner_id):
        return None

    async def run_worker(owned_stop_event):
        nonlocal worker_started
        worker_started = True
        shutdown_event.set()

    monkeypatch.setattr(lease_runner, "WORKER_LEASE_ACQUIRE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(lease_runner, "_acquire_worker_lease", acquire)
    monkeypatch.setattr(lease_runner, "_release_worker_lease", release)

    await lease_runner.run_with_worker_lease(
        "background_task",
        shutdown_event,
        run_worker,
    )

    assert acquire_attempts == 2
    assert worker_started is True


@pytest.mark.asyncio
async def test_worker_lease_renewal_retries_transient_sqlite_lock(monkeypatch):
    renew_attempts = 0
    shutdown_event = asyncio.Event()
    owned_stop_event = asyncio.Event()

    async def renew(worker_name, owner_id):
        nonlocal renew_attempts
        renew_attempts += 1
        if renew_attempts == 1:
            raise OperationalError(
                "UPDATE worker_lease SET lease_until=?",
                {},
                Exception("database is locked"),
            )
        shutdown_event.set()
        return True

    async def wait_for_stop(stop_event, timeout):
        return False

    monkeypatch.setattr(lease_runner, "_renew_worker_lease", renew)
    monkeypatch.setattr(lease_runner, "_wait_for_stop", wait_for_stop)
    monkeypatch.setattr(lease_runner, "monotonic", lambda: 100.0)

    await lease_runner._maintain_worker_lease(
        "session_reply",
        "worker-a",
        shutdown_event,
        owned_stop_event,
    )

    assert renew_attempts == 2
    assert owned_stop_event.is_set() is False


@pytest.mark.asyncio
async def test_worker_lease_logs_event_loop_lag_at_debug_level(monkeypatch):
    shutdown_event = asyncio.Event()
    owned_stop_event = asyncio.Event()
    debug_calls = []
    monotonic_values = iter([100.0, 112.5, 112.5])

    async def renew(worker_name, owner_id):
        shutdown_event.set()
        return True

    async def wait_for_stop(stop_event, timeout):
        return False

    class BoundLogger:
        def debug(self, message):
            debug_calls.append(message)

    class FakeLogger:
        def bind(self, **kwargs):
            assert kwargs["worker_name"] == "session_reply"
            assert kwargs["lag_seconds"] == pytest.approx(2.5)
            return BoundLogger()

    monkeypatch.setattr(lease_runner, "_renew_worker_lease", renew)
    monkeypatch.setattr(lease_runner, "_wait_for_stop", wait_for_stop)
    monkeypatch.setattr(lease_runner, "monotonic", lambda: next(monotonic_values))
    monkeypatch.setattr(lease_runner, "logger", FakeLogger())

    await lease_runner._maintain_worker_lease(
        "session_reply",
        "worker-a",
        shutdown_event,
        owned_stop_event,
    )

    assert debug_calls == ["Worker event loop lag detected"]


@pytest.mark.asyncio
async def test_worker_lease_runner_releases_and_cancels_worker_on_cancellation(monkeypatch):
    events = []
    worker_started = asyncio.Event()

    async def acquire(worker_name, owner_id):
        events.append(("acquire", owner_id))
        return True

    async def release(worker_name, owner_id):
        events.append(("release", owner_id))

    async def run_worker(owned_stop_event):
        events.append(("worker-start",))
        worker_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            events.append(("worker-stop", owned_stop_event.is_set()))

    monkeypatch.setattr(lease_runner, "_acquire_worker_lease", acquire)
    monkeypatch.setattr(lease_runner, "_release_worker_lease", release)

    task = asyncio.create_task(
        lease_runner.run_with_worker_lease(
            "background_task",
            asyncio.Event(),
            run_worker,
        )
    )
    await worker_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)

    assert [event[0] for event in events] == [
        "acquire",
        "worker-start",
        "worker-stop",
        "release",
    ]
    assert events[2][1] is True
    assert events[0][1] == events[3][1]


@pytest.mark.asyncio
async def test_worker_lease_runner_stops_and_releases_after_lease_loss(monkeypatch):
    events = []
    stop_event = asyncio.Event()

    async def acquire(worker_name, owner_id):
        events.append(("acquire", worker_name, owner_id))
        return True

    async def renew(worker_name, owner_id):
        events.append(("renew", worker_name, owner_id))
        return False

    async def release(worker_name, owner_id):
        events.append(("release", worker_name, owner_id))

    async def run_worker(owned_stop_event):
        events.append(("worker-start",))
        await owned_stop_event.wait()
        events.append(("worker-stop",))
        stop_event.set()

    monkeypatch.setattr(lease_runner, "WORKER_LEASE_RENEW_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(lease_runner, "_acquire_worker_lease", acquire)
    monkeypatch.setattr(lease_runner, "_renew_worker_lease", renew)
    monkeypatch.setattr(lease_runner, "_release_worker_lease", release)

    await lease_runner.run_with_worker_lease(
        "message_platform",
        stop_event,
        run_worker,
    )

    assert stop_event.is_set()
    assert [event[0] for event in events] == [
        "acquire",
        "worker-start",
        "renew",
        "worker-stop",
        "release",
    ]
    assert events[0][2] == events[2][2] == events[4][2]


@pytest.mark.asyncio
async def test_stop_owned_worker_forces_process_exit_after_cancel_timeout(monkeypatch):
    class ForcedExit(Exception):
        pass

    force_exit_calls = []
    cancellation_received = asyncio.Event()
    keep_running = True

    async def uncooperative_worker():
        nonlocal keep_running
        while keep_running:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_received.set()

    def force_exit(worker_name):
        force_exit_calls.append(worker_name)
        raise ForcedExit

    monkeypatch.setattr(lease_runner, "WORKER_SHUTDOWN_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(lease_runner, "WORKER_CANCEL_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(lease_runner, "_force_worker_process_exit", force_exit)

    worker_task = asyncio.create_task(uncooperative_worker())
    try:
        with pytest.raises(ForcedExit):
            await lease_runner._stop_owned_worker(
                "background_task",
                worker_task,
            )

        assert cancellation_received.is_set()
        assert force_exit_calls == ["background_task"]
    finally:
        keep_running = False
        worker_task.cancel()
        await asyncio.wait_for(
            asyncio.gather(worker_task, return_exceptions=True),
            timeout=1,
        )


@pytest.mark.asyncio
async def test_worker_lease_loss_cancels_worker_after_shutdown_timeout(monkeypatch):
    events = []
    worker_started = asyncio.Event()
    worker_cancelled = asyncio.Event()
    acquire_attempts = 0

    async def acquire(worker_name, owner_id):
        nonlocal acquire_attempts
        acquire_attempts += 1
        return True

    async def renew(worker_name, owner_id):
        await worker_started.wait()
        return False

    async def release(worker_name, owner_id):
        events.append(("release", worker_name, owner_id))

    async def run_worker(owned_stop_event):
        worker_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            events.append(("worker-stop", owned_stop_event.is_set()))
            worker_cancelled.set()

    monkeypatch.setattr(lease_runner, "WORKER_LEASE_RENEW_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(lease_runner, "WORKER_SHUTDOWN_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(lease_runner, "_acquire_worker_lease", acquire)
    monkeypatch.setattr(lease_runner, "_renew_worker_lease", renew)
    monkeypatch.setattr(lease_runner, "_release_worker_lease", release)

    await lease_runner.run_with_worker_lease(
        "background_task",
        asyncio.Event(),
        run_worker,
    )

    assert worker_cancelled.is_set()
    assert acquire_attempts == 1
    assert [event[0] for event in events] == ["worker-stop", "release"]
    assert events[0][1] is True
