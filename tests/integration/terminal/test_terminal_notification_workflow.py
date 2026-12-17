import asyncio
import hashlib
import json
import secrets
import uuid
from collections.abc import Awaitable, Callable
from datetime import timedelta
from math import ceil
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import event

import app.core.terminal.session_runtime_commands as terminal_runtime_commands_module
import app.core.terminal.session_runtime_core as terminal_runtime_core_module
import app.core.terminal.session_runtime_state as terminal_runtime_state_module
import app.core.terminal.watcher as terminal_watcher_module
import app.core.terminal.worker_coordinator as terminal_worker_coordinator_module
import app.workers.lease as worker_lease_module
import app.workers.terminal as terminal_worker_entry_module
from app.core.background_tasks.terminal_watch_coordinator import create_terminal_auto_watch
from app.core.constants import TERMINAL_WATCH_TOOL_NAME
from app.core.crud.task.background import background_task_crud
from app.core.crud.terminal.session import (
    terminal_control_command_crud,
    terminal_session_crud,
)
from app.core.crud.worker.lease import worker_lease_crud
from app.core.notifications.client import NotificationClient
from app.core.notifications.config import NotificationConfig
from app.core.notifications.protocol import (
    Notification,
    NotificationResource,
    NotificationTopic,
    ReadyFrame,
)
from app.core.notifications.runtime import NotificationRuntime
from app.core.notifications.server import NotificationServer
from app.core.terminal import ALL_TERMINAL_ACTIONS, TerminalAction, TerminalSessionStatus
from app.core.terminal.manager import TerminalWorkerCoordinator
from app.core.terminal.pty_base import PtyDriver, PtyProcessConfig
from app.core.terminal.watch_schema import TerminalWatchRequest
from app.core.utils.time import get_local_time
from app.models.background_task import BackgroundTaskStatus
from app.models.session import ChatSession
from app.models.terminal_session import (
    TerminalControlCommandStatus,
    TerminalSession,
)
from app.models.worker_lease import WorkerLease
from app.providers.database.client import CancellationSafeAsyncSession
from app.providers.database.time import get_database_timestamp

STEP_TIMEOUT = 5.0
TEST_UID = "terminal-notification-workflow-user"
TEST_SESSION_ID = "terminal-notification-workflow-session"
TERMINAL_TOPICS = (
    NotificationTopic.TERMINAL_SESSION,
    NotificationTopic.TERMINAL_COMMAND,
)


class ControlledPtyDriver(PtyDriver):
    def __init__(self, config: PtyProcessConfig) -> None:
        super().__init__(config)
        self._running = False
        self._eof = False
        self._exit_code: int | None = None
        self._finished = asyncio.Event()
        self.closed_event = asyncio.Event()
        self.writes_changed = asyncio.Event()
        self.writes: list[str] = []
        self.resizes: list[tuple[int, int]] = []
        self.closed = False

    @property
    def pid(self) -> int | None:
        return None

    @property
    def running(self) -> bool:
        return self._running

    @property
    def eof(self) -> bool:
        return self._eof

    @property
    def exit_code(self) -> int | None:
        return self._exit_code

    async def start(self) -> None:
        self._running = True

    async def write(self, data: str) -> int:
        self.writes.append(data)
        self.writes_changed.set()
        self.emit(data.encode("utf-8"))
        return len(data.encode("utf-8"))

    async def resize(self, columns: int, rows: int) -> None:
        self.resizes.append((columns, rows))

    async def wait(self) -> int:
        await self._finished.wait()
        return self._exit_code if self._exit_code is not None else 0

    async def close(self, force: bool = False) -> None:
        self.closed = True
        self.closed_event.set()
        self._running = False
        self._eof = True
        if self._exit_code is None:
            self._exit_code = -1
        self._finished.set()

    def emit(self, data: bytes) -> None:
        self._output_buffer.append(data)

    def finish(self, *, exit_code: int, final_output: bytes = b"") -> None:
        self.emit(final_output)
        self._exit_code = exit_code
        self._eof = True
        self._running = False
        self._finished.set()


@pytest_asyncio.fixture
async def terminal_notification_workflow(database_factory, monkeypatch: pytest.MonkeyPatch):
    async with database_factory(
        foreign_keys=True,
        wal=True,
        session_class=CancellationSafeAsyncSession,
        name=f"terminal-notification-{uuid.uuid4().hex}.sqlite3",
    ) as factory:
        engine = factory.kw["bind"]
        for module in (
            terminal_worker_coordinator_module,
            terminal_runtime_core_module,
            terminal_runtime_state_module,
            terminal_runtime_commands_module,
            worker_lease_module,
        ):
            monkeypatch.setattr(module, "AsyncSessionLocal", factory)

        async with factory() as db:
            db.add(ChatSession(session_id=TEST_SESSION_ID, uid=TEST_UID))
            await db.commit()

        token = secrets.token_hex(32)
        server_config = NotificationConfig(host="127.0.0.1", port=0, token=token)
        server = NotificationServer(server_config)
        await asyncio.wait_for(server.start(), timeout=STEP_TIMEOUT)
        host, port = server.address
        config = NotificationConfig(host=host, port=port, token=token)
        client_id = f"terminal-notification-workflow-{uuid.uuid4().hex}"
        runtime = NotificationRuntime(
            NotificationClient(config, client_id),
            bind=engine.sync_engine,
        )
        drivers: list[ControlledPtyDriver] = []
        coordinator = TerminalWorkerCoordinator()
        context = SimpleNamespace(
            factory=factory,
            engine=engine,
            server=server,
            servers=[server],
            config=config,
            runtime=runtime,
            client_id=client_id,
            coordinator=coordinator,
            drivers=drivers,
            worker_task=None,
            stop_event=None,
        )

        def _create_driver(driver_config: PtyProcessConfig) -> ControlledPtyDriver:
            driver = ControlledPtyDriver(driver_config)
            drivers.append(driver)
            return driver

        async def _no_database_bootstrap() -> None:
            return None

        async def _use_test_runtime(_process_name: str, *, bind):
            assert bind is engine.sync_engine
            return runtime

        def _record_stop_event(stop_event: asyncio.Event) -> None:
            context.stop_event = stop_event

        monkeypatch.setattr(terminal_runtime_core_module, "create_pty_driver", _create_driver)
        monkeypatch.setattr(terminal_worker_entry_module, "create_database_tables", _no_database_bootstrap)
        monkeypatch.setattr(terminal_worker_entry_module, "engine", engine)
        monkeypatch.setattr(terminal_worker_entry_module, "create_notification_runtime", _use_test_runtime)
        monkeypatch.setattr(terminal_worker_entry_module, "terminal_worker_coordinator", coordinator)
        monkeypatch.setattr(terminal_worker_entry_module, "install_shutdown_signal_handlers", _record_stop_event)

        try:
            yield context
        finally:
            await _stop_worker_task(context)
            try:
                await asyncio.wait_for(coordinator.stop(), timeout=STEP_TIMEOUT)
            finally:
                try:
                    await asyncio.wait_for(runtime.stop(), timeout=STEP_TIMEOUT)
                finally:
                    for active_server in context.servers:
                        await asyncio.wait_for(active_server.stop(), timeout=STEP_TIMEOUT)


async def _stop_worker_task(context) -> None:
    task = context.worker_task
    if task is None:
        return
    stop_event = context.stop_event
    if stop_event is not None:
        stop_event.set()
    if task.done():
        await asyncio.gather(task, return_exceptions=True)
        return
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=STEP_TIMEOUT)
    except TimeoutError:
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=STEP_TIMEOUT)


async def _start_local_coordinator(context) -> None:
    inbox = context.runtime.subscribe(TERMINAL_TOPICS)
    context.runtime.start()
    await asyncio.wait_for(context.runtime.wait_ready(), timeout=STEP_TIMEOUT)
    inbox.take()
    context.coordinator.start(inbox=inbox)


async def _start_worker_entry(context) -> None:
    context.worker_task = asyncio.create_task(terminal_worker_entry_module.run_terminal_worker())
    await asyncio.wait_for(context.runtime.wait_ready(), timeout=STEP_TIMEOUT)


async def _create_sessions(context, *, count: int, prefix: str) -> list[TerminalSession]:
    sessions: list[TerminalSession] = []
    async with context.factory() as db:
        for index in range(count):
            session = await terminal_session_crud.create_session(
                db,
                uid=TEST_UID,
                session_id=TEST_SESSION_ID,
                profile_id=1,
                original_tool_call_id=f"{prefix}-{uuid.uuid4().hex}",
                audit_record_id=None,
                audit_execution_record_id=None,
                command=f"{prefix}-command-{index}",
                working_directory=".",
                allowed_actions=ALL_TERMINAL_ACTIONS,
                commit=False,
            )
            sessions.append(session)
        await db.commit()
    for session in sessions:
        assert len(session.terminal_session_id) >= 32
        assert session.audit_record_id is None
        assert session.audit_execution_record_id is None
    await asyncio.wait_for(context.runtime.flush(), timeout=STEP_TIMEOUT)
    return sessions


async def _read_session(context, terminal_session_id: str) -> TerminalSession | None:
    async with context.factory() as db:
        return await db.get(TerminalSession, terminal_session_id)


async def _read_command(context, terminal_session_id: str, request_id: str):
    async with context.factory() as db:
        return await terminal_control_command_crud.get_by_session_request(
            db,
            terminal_session_id,
            request_id,
        )


async def _wait_until(
    read_value: Callable[[], Awaitable[Any]],
    predicate: Callable[[Any], bool],
    *,
    timeout: float = STEP_TIMEOUT,
) -> Any:
    async with asyncio.timeout(timeout):
        while True:
            value = await read_value()
            if predicate(value):
                return value
            await asyncio.sleep(0.01)


async def _wait_session_status(
    context,
    terminal_session_id: str,
    status: TerminalSessionStatus,
    *,
    timeout: float = STEP_TIMEOUT,
) -> TerminalSession:
    return await _wait_until(
        lambda: _read_session(context, terminal_session_id),
        lambda session: session is not None and session.status is status,
        timeout=timeout,
    )


async def _wait_command_status(
    context,
    terminal_session_id: str,
    request_id: str,
    status: TerminalControlCommandStatus,
    *,
    timeout: float = STEP_TIMEOUT,
):
    return await _wait_until(
        lambda: _read_command(context, terminal_session_id, request_id),
        lambda command: command is not None and command.status is status,
        timeout=timeout,
    )


def _driver_for_session(context, session: TerminalSession) -> ControlledPtyDriver:
    driver = None
    for candidate in context.drivers:
        if candidate.config.argv[-1] == session.command:
            driver = candidate
            break
    assert driver is not None
    return driver


def _payload_hash(payload: dict[str, str]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


async def _enqueue_writes(context, session: TerminalSession, values: list[str]):
    queued: list[tuple[str, int]] = []
    async with context.factory() as db:
        for value in values:
            request_id = uuid.uuid4().hex
            payload = {"data": value}
            command, created = await terminal_control_command_crud.enqueue(
                db,
                session.terminal_session_id,
                request_id,
                TerminalAction.WRITE,
                payload,
                _payload_hash(payload),
                commit=False,
            )
            assert created is True
            assert command.status is TerminalControlCommandStatus.PENDING
            queued.append((request_id, command.id))
        await db.commit()
    await asyncio.wait_for(context.runtime.flush(), timeout=STEP_TIMEOUT)
    return queued


async def _read_worker_lease(context):
    async with context.factory() as db:
        lease = await worker_lease_crud.get_by_name(db, "terminal")
        now = await get_database_timestamp(db)
    return lease, now


async def _assert_no_sql_during_idle(context, *, duration: float = 0.4) -> None:
    loop = asyncio.get_running_loop()
    last_statement_at = loop.time()
    measuring = False
    statements: list[str] = []

    def _capture_statement(_connection, _cursor, statement, _parameters, _context, _executemany) -> None:
        nonlocal last_statement_at
        if measuring:
            statements.append(statement)
            return
        last_statement_at = loop.time()

    event.listen(context.engine.sync_engine, "before_cursor_execute", _capture_statement)
    try:
        async with asyncio.timeout(STEP_TIMEOUT):
            while loop.time() - last_statement_at < 0.05:
                await asyncio.sleep(0.01)
        measuring = True
        await asyncio.wait_for(asyncio.sleep(duration), timeout=duration + 0.2)
    finally:
        event.remove(context.engine.sync_engine, "before_cursor_execute", _capture_statement)
    assert statements == [], f"unexpected SQL during idle terminal wait: {statements!r}"


async def _open_wire_listener(context):
    observer = NotificationClient(
        context.config,
        f"terminal-notification-observer-{uuid.uuid4().hex}",
    )
    stream = observer.listen(TERMINAL_TOPICS)
    ready = await asyncio.wait_for(anext(stream), timeout=STEP_TIMEOUT)
    assert isinstance(ready, ReadyFrame)
    return stream


async def _read_wire_notifications(stream, *, count: int) -> tuple[Notification, ...]:
    notifications: list[Notification] = []
    async with asyncio.timeout(STEP_TIMEOUT):
        while len(notifications) < count:
            frame = await anext(stream)
            if isinstance(frame, Notification):
                notifications.append(frame)
    return tuple(notifications)


@pytest.mark.asyncio
async def test_terminal_worker_entry_subscribes_and_processes_transactional_commands(
    terminal_notification_workflow,
):
    context = terminal_notification_workflow
    await _start_worker_entry(context)
    lease, now = await _wait_until(
        lambda: _read_worker_lease(context),
        lambda result: result[0] is not None and result[0].lease_until >= result[1],
    )
    assert isinstance(lease, WorkerLease)
    assert lease.worker_name == "terminal"
    assert context.worker_task is not None and not context.worker_task.done()
    assert context.stop_event is not None and not context.stop_event.is_set()
    assert lease.lease_until >= now

    await _assert_no_sql_during_idle(context)
    wire_stream = await _open_wire_listener(context)
    try:
        sessions = await _create_sessions(context, count=2, prefix="worker-entry")
        created_notifications = await _read_wire_notifications(wire_stream, count=2)
        assert {notification.resource.id for notification in created_notifications if notification.resource is not None} == {session.terminal_session_id for session in sessions}
        assert all(notification.topic == NotificationTopic.TERMINAL_SESSION for notification in created_notifications)
        assert all(notification.source == context.client_id for notification in created_notifications)
        for session in sessions:
            await _wait_session_status(context, session.terminal_session_id, TerminalSessionStatus.RUNNING)

        writes = ["first-terminal-input\n", "second-terminal-input\n"]
        queued = await _enqueue_writes(context, sessions[0], writes)
        command_notifications = await _read_wire_notifications(wire_stream, count=1)
        assert command_notifications[0].topic == NotificationTopic.TERMINAL_COMMAND
        assert command_notifications[0].resource is not None
        assert command_notifications[0].resource.id == sessions[0].terminal_session_id
        assert command_notifications[0].source == context.client_id
        for request_id, _command_id in queued:
            await _wait_command_status(
                context,
                sessions[0].terminal_session_id,
                request_id,
                TerminalControlCommandStatus.SUCCEEDED,
            )

        driver = _driver_for_session(context, sessions[0])
        assert driver.writes == writes
        driver.writes_changed.clear()
        duplicate = Notification(
            topic=NotificationTopic.TERMINAL_COMMAND,
            event="queued",
            source="untrusted-test-source",
            resource=NotificationResource(
                type="terminal_session",
                id=sessions[0].terminal_session_id,
            ),
        )
        for _ in range(2):
            await asyncio.wait_for(context.runtime.client.publish(duplicate), timeout=STEP_TIMEOUT)
        duplicates = await _read_wire_notifications(wire_stream, count=2)
        assert all(notification.source == context.client_id for notification in duplicates)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(driver.writes_changed.wait(), timeout=0.2)
        assert driver.writes == writes
    finally:
        await asyncio.wait_for(wire_stream.aclose(), timeout=STEP_TIMEOUT)


@pytest.mark.asyncio
async def test_terminal_runtime_idle_output_and_natural_exit_are_persisted(
    terminal_notification_workflow,
):
    context = terminal_notification_workflow
    await _start_local_coordinator(context)
    session = (await _create_sessions(context, count=1, prefix="runtime-output"))[0]
    await _wait_session_status(context, session.terminal_session_id, TerminalSessionStatus.RUNNING)
    driver = _driver_for_session(context, session)
    await _assert_no_sql_during_idle(context)

    chunks = [f"output-block-{index:02d}\n".encode() for index in range(20)]
    for chunk in chunks:
        driver.emit(chunk)
    expected_output = b"".join(chunks)
    persisted = await _wait_until(
        lambda: _read_session(context, session.terminal_session_id),
        lambda current: current is not None and current.next_output_offset == len(expected_output),
        timeout=STEP_TIMEOUT,
    )
    assert persisted.next_output_sequence == len(chunks) + 1

    final_output = b"terminal-final-output\n"
    driver.finish(exit_code=7, final_output=final_output)

    async def _read_terminal_watches():
        async with context.factory() as db:
            return await background_task_crud.list_terminal_watches(
                db,
                uid=TEST_UID,
                session_id=TEST_SESSION_ID,
                terminal_session_id=session.terminal_session_id,
            )

    completed_tasks = await _wait_until(
        _read_terminal_watches,
        lambda tasks: len(tasks) == 1 and tasks[0].status is BackgroundTaskStatus.SUCCEEDED,
    )
    task = completed_tasks[0]
    assert task.tool_name == TERMINAL_WATCH_TOOL_NAME
    assert task.result is not None
    content = task.result["content"]
    assert content["event"] == "process_exit"
    assert content["session_status"] == TerminalSessionStatus.EXITED.value
    assert content["exit_code"] == 7
    assert content["output"] == (expected_output + final_output).decode("utf-8")
    await asyncio.wait_for(driver.closed_event.wait(), timeout=STEP_TIMEOUT)
    assert driver.closed is True
    assert driver.running is False
    assert await _read_session(context, session.terminal_session_id) is None


@pytest.mark.asyncio
async def test_terminal_command_survives_notification_server_restart(terminal_notification_workflow):
    context = terminal_notification_workflow
    await _start_local_coordinator(context)
    session = (await _create_sessions(context, count=1, prefix="server-restart"))[0]
    await _wait_session_status(context, session.terminal_session_id, TerminalSessionStatus.RUNNING)
    driver = _driver_for_session(context, session)

    await asyncio.wait_for(context.server.stop(), timeout=STEP_TIMEOUT)
    restart_probe = (await _create_sessions(context, count=1, prefix="ready-reconcile-probe"))[0]
    request_id = uuid.uuid4().hex
    payload = {"data": "recover-after-reconnect\n"}
    async with context.factory() as db:
        command, created = await terminal_control_command_crud.enqueue(
            db,
            session.terminal_session_id,
            request_id,
            TerminalAction.WRITE,
            payload,
            _payload_hash(payload),
        )
    assert created is True
    await asyncio.wait_for(context.runtime.flush(), timeout=STEP_TIMEOUT)
    assert command.status is TerminalControlCommandStatus.PENDING
    pending = await _read_command(context, session.terminal_session_id, request_id)
    assert pending is not None and pending.status is TerminalControlCommandStatus.PENDING

    replacement = NotificationServer(
        NotificationConfig(
            host=context.config.host,
            port=context.config.port,
            token=context.config.token,
        )
    )
    context.servers.append(replacement)
    context.server = replacement
    await asyncio.wait_for(replacement.start(), timeout=STEP_TIMEOUT)
    await _wait_session_status(
        context,
        restart_probe.terminal_session_id,
        TerminalSessionStatus.RUNNING,
        timeout=STEP_TIMEOUT,
    )
    await _wait_command_status(
        context,
        session.terminal_session_id,
        request_id,
        TerminalControlCommandStatus.SUCCEEDED,
        timeout=STEP_TIMEOUT,
    )
    assert driver.writes == [payload["data"]]


@pytest.mark.asyncio
async def test_terminal_database_reconciliation_recovers_dropped_notifications(
    terminal_notification_workflow,
    monkeypatch: pytest.MonkeyPatch,
):
    context = terminal_notification_workflow
    monkeypatch.setattr(
        terminal_worker_coordinator_module,
        "NOTIFICATION_RECONCILE_INTERVAL_SECONDS",
        0.15,
    )
    monkeypatch.setattr(terminal_runtime_core_module, "NOTIFICATION_RECONCILE_INTERVAL_SECONDS", 0.15)
    original_publish = type(context.runtime.client).publish

    async def _suppress_runtime_publish(client, notification):
        if client is context.runtime.client:
            return None
        return await original_publish(client, notification)

    monkeypatch.setattr(type(context.runtime.client), "publish", _suppress_runtime_publish)
    await _start_local_coordinator(context)
    session = (await _create_sessions(context, count=1, prefix="dropped-notification"))[0]
    await _wait_session_status(
        context,
        session.terminal_session_id,
        TerminalSessionStatus.RUNNING,
        timeout=STEP_TIMEOUT,
    )
    driver = _driver_for_session(context, session)

    request_id = uuid.uuid4().hex
    payload = {"data": "database-reconcile-input\n"}
    async with context.factory() as db:
        command, created = await terminal_control_command_crud.enqueue(
            db,
            session.terminal_session_id,
            request_id,
            TerminalAction.WRITE,
            payload,
            _payload_hash(payload),
        )
    assert created is True
    await asyncio.wait_for(context.runtime.flush(), timeout=STEP_TIMEOUT)
    assert command.status is TerminalControlCommandStatus.PENDING
    await _wait_command_status(
        context,
        session.terminal_session_id,
        request_id,
        TerminalControlCommandStatus.SUCCEEDED,
        timeout=STEP_TIMEOUT,
    )
    assert driver.writes == [payload["data"]]


@pytest.mark.asyncio
async def test_deleting_running_terminal_session_closes_its_driver(terminal_notification_workflow):
    context = terminal_notification_workflow
    await _start_local_coordinator(context)
    session = (await _create_sessions(context, count=1, prefix="delete-running"))[0]
    await _wait_session_status(context, session.terminal_session_id, TerminalSessionStatus.RUNNING)
    driver = _driver_for_session(context, session)

    async with context.factory() as db:
        deleted = await terminal_session_crud.delete_session(
            db,
            session.terminal_session_id,
            commit=False,
        )
        assert deleted == 1
        await db.commit()
    await asyncio.wait_for(context.runtime.flush(), timeout=STEP_TIMEOUT)
    await asyncio.wait_for(driver.closed_event.wait(), timeout=STEP_TIMEOUT)
    assert driver.closed is True
    assert driver.running is False
    assert await _read_session(context, session.terminal_session_id) is None


@pytest.mark.asyncio
async def test_terminal_command_is_processed_while_startup_backlog_remains(
    terminal_notification_workflow,
    monkeypatch: pytest.MonkeyPatch,
):
    context = terminal_notification_workflow
    await _start_local_coordinator(context)
    session = (await _create_sessions(context, count=1, prefix="existing-terminal"))[0]
    await _wait_session_status(context, session.terminal_session_id, TerminalSessionStatus.RUNNING)
    driver = _driver_for_session(context, session)
    await _assert_no_sql_during_idle(context)

    claim_next_starting = terminal_session_crud.claim_next_starting
    feed_backlog = True
    backlog_fed = asyncio.Event()

    async def _claim_and_feed(db, worker_id: str, lease_seconds: int):
        claimed = await claim_next_starting(db, worker_id, lease_seconds)
        if claimed is not None and feed_backlog:
            async with asyncio.timeout(STEP_TIMEOUT):
                await _create_sessions(context, count=1, prefix="backlog-feed")
            backlog_fed.set()
        return claimed

    monkeypatch.setattr(terminal_session_crud, "claim_next_starting", _claim_and_feed)
    try:
        await _create_sessions(context, count=2, prefix="backlog-seed")
        await asyncio.wait_for(backlog_fed.wait(), timeout=STEP_TIMEOUT)

        async with asyncio.timeout(STEP_TIMEOUT):
            writes = ["input-during-startup-backlog\n"]
            queued = await _enqueue_writes(context, session, writes)
            await _wait_command_status(
                context,
                session.terminal_session_id,
                queued[0][0],
                TerminalControlCommandStatus.SUCCEEDED,
            )
            assert driver.writes == writes
            assert feed_backlog and backlog_fed.is_set()
            async with context.factory() as db:
                sessions = await terminal_session_crud.list_by_chat_session(
                    db,
                    uid=TEST_UID,
                    session_id=TEST_SESSION_ID,
                )
            assert any(item.status is TerminalSessionStatus.STARTING and item.locked_by is None and item.lock_until is None for item in sessions)
    finally:
        feed_backlog = False


@pytest.mark.asyncio
async def test_terminal_watch_accepts_write_offset_during_output_merge_window(
    terminal_notification_workflow,
    monkeypatch: pytest.MonkeyPatch,
):
    context = terminal_notification_workflow
    monkeypatch.setattr(terminal_runtime_core_module, "TERMINAL_OUTPUT_SYNC_INTERVAL_SECONDS", 60.0)
    monkeypatch.setattr(terminal_watcher_module, "AsyncSessionLocal", context.factory)
    await _start_local_coordinator(context)
    session = (await _create_sessions(context, count=1, prefix="watch-write-offset"))[0]
    await _wait_session_status(context, session.terminal_session_id, TerminalSessionStatus.RUNNING)
    driver = _driver_for_session(context, session)

    previous_output = b"output-before-write\n"
    driver.emit(previous_output)
    stored = await _read_session(context, session.terminal_session_id)
    assert stored is not None and stored.next_output_offset < len(previous_output)

    write_data = "write-echo\n"
    queued = await _enqueue_writes(context, session, [write_data])
    command = await _wait_command_status(
        context,
        session.terminal_session_id,
        queued[0][0],
        TerminalControlCommandStatus.SUCCEEDED,
    )
    assert command.result is not None
    write_offset = command.result["output_offset_before_write"]
    assert write_offset >= len(previous_output)
    assert driver.writes == [write_data]

    async with context.factory() as db:
        task = await create_terminal_auto_watch(
            db,
            uid=TEST_UID,
            session_id=TEST_SESSION_ID,
            profile_id=1,
            terminal_session_id=session.terminal_session_id,
            after_offset=write_offset,
        )
    assert task is not None and task.id is not None
    result = await asyncio.wait_for(
        terminal_watcher_module.watch_terminal(
            task_id=task.id,
            uid=TEST_UID,
            session_id=TEST_SESSION_ID,
            request=TerminalWatchRequest(
                terminal_session_id=session.terminal_session_id,
                after_offset=write_offset,
                condition="output",
                settle_seconds=1,
            ),
            deadline=get_local_time() + timedelta(seconds=STEP_TIMEOUT),
        ),
        timeout=STEP_TIMEOUT,
    )
    assert result["event"] == "output"
    assert result["start_offset"] == write_offset
    assert result["output"] == write_data
    stored = await _read_session(context, session.terminal_session_id)
    assert stored is not None
    assert stored.next_output_offset >= max(result["next_offset"], write_offset)


@pytest.mark.asyncio
async def test_terminal_continuous_output_is_persisted_at_merge_interval(terminal_notification_workflow):
    context = terminal_notification_workflow
    await _start_local_coordinator(context)
    session = (await _create_sessions(context, count=1, prefix="continuous-output"))[0]
    await _wait_session_status(context, session.terminal_session_id, TerminalSessionStatus.RUNNING)
    driver = _driver_for_session(context, session)
    await _assert_no_sql_during_idle(context)

    loop = asyncio.get_running_loop()
    interval = terminal_runtime_core_module.TERMINAL_OUTPUT_SYNC_INTERVAL_SECONDS
    update_times: list[float] = []

    def _record_update(_connection, _cursor, _statement, _parameters, execution_context, _executemany) -> None:
        compiled = execution_context.compiled
        if compiled is None:
            return
        statement = compiled.statement
        if not getattr(statement, "is_update", False):
            return
        if statement.table.name != TerminalSession.__tablename__:
            return
        update_times.append(loop.time())

    event.listen(context.engine.sync_engine, "after_cursor_execute", _record_update)
    try:
        async with asyncio.timeout(STEP_TIMEOUT):
            started_at = loop.time()
            emit_until = started_at + 3 * interval
            output_bytes = 0
            chunk = b"output-block\n"
            while loop.time() < emit_until:
                driver.emit(chunk)
                output_bytes += len(chunk)
                await asyncio.sleep(interval / 10)

            stored = await _wait_until(
                lambda: _read_session(context, session.terminal_session_id),
                lambda current: current is not None and current.next_output_offset >= output_bytes,
            )
            elapsed = loop.time() - started_at
    finally:
        event.remove(context.engine.sync_engine, "after_cursor_execute", _record_update)

    assert stored.next_output_offset >= output_bytes
    assert len(update_times) >= 2
    assert all(current - previous >= interval - 0.02 for previous, current in zip(update_times, update_times[1:], strict=False))
    assert len(update_times) <= ceil(elapsed / interval) + 1
