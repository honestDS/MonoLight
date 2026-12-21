import asyncio
import hashlib
import json
import secrets
import uuid
from collections.abc import Awaitable, Callable
from copy import deepcopy
from datetime import timedelta
from math import ceil
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import event, select

import app.core.terminal.session_runtime_commands as terminal_runtime_commands_module
import app.core.terminal.session_runtime_core as terminal_runtime_core_module
import app.core.terminal.session_runtime_state as terminal_runtime_state_module
import app.core.terminal.watcher as terminal_watcher_module
import app.core.terminal.worker_coordinator as terminal_worker_coordinator_module
import app.workers.lease as worker_lease_module
import app.workers.terminal as terminal_worker_entry_module
from app.core.background_tasks.terminal_watch_coordinator import (
    complete_terminal_watch_round,
    create_terminal_auto_watch,
    create_terminal_watch_subscription,
)
from app.core.background_tasks.terminal_watch_reply import prepare_terminal_auto_watch_resume, route_terminal_auto_watch_reply
from app.core.constants import (
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    TERMINAL_TOOL_NAME,
    TERMINAL_WATCH_TOOL_NAME,
)
from app.core.crud.session.external_work import external_work_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.terminal_watch import get_terminal_watch_deliveries
from app.core.crud.task.background import background_task_crud
from app.core.crud.terminal.session import (
    terminal_control_command_crud,
    terminal_session_crud,
)
from app.core.crud.worker.lease import worker_lease_crud
from app.core.dispatchers.context import DispatchContext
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
from app.core.terminal.manager import TerminalWorkerCoordinator, terminal_session_manager
from app.core.terminal.pty_base import PtyDriver, PtyProcessConfig
from app.core.terminal.watch_schema import TerminalWatchRequest
from app.core.tools.terminal import TerminalToolExecutor
from app.core.utils.dispatcher.external_work import build_terminal_wait_response
from app.core.utils.dispatcher.save_message import save_message
from app.core.utils.dispatcher.save_tool_response import save_tool_response
from app.core.utils.time import get_local_time
from app.models.agent_work import AgentWorkReportTarget, AgentWorkSpec
from app.models.background_task import BackgroundTask, BackgroundTaskStatus
from app.models.message import InternalMessage, InternalToolCall, Message, MessageRole, MessageType
from app.models.profile import Profile, ProfileConfig
from app.models.session import ChatSession
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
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
async def test_terminal_read_strictly_respects_offset_and_max_bytes(
    terminal_notification_workflow,
):
    context = terminal_notification_workflow
    worker_id = "terminal-notification-pagination-worker"
    await _start_local_coordinator(context)
    session = (await _create_sessions(context, count=1, prefix="read-pagination"))[0]
    await _wait_session_status(context, session.terminal_session_id, TerminalSessionStatus.RUNNING)
    driver = _driver_for_session(context, session)
    driver.emit(b"abcdefghijkl")

    profile = Profile(
        id=1,
        uid=TEST_UID,
        name="terminal-notification-pagination",
        configs={},
    )
    async with context.factory() as db:
        sequence_no = await session_reply_work_item_crud.allocate_sequence_no(db, TEST_SESSION_ID)
        work = SessionReplyWorkItem(
            uid=TEST_UID,
            session_id=TEST_SESSION_ID,
            profile_id=1,
            sequence_no=sequence_no,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="terminal-notification-pagination-origin",
            dedupe_key="terminal-notification-pagination-work",
            status=SessionReplyWorkStatus.RUNNING,
            input_message_ids=[],
            locked_by=worker_id,
            lock_until=await get_database_timestamp(db) + 300,
            attempt_count=1,
        )
        db.add(work)
        await db.flush()
        assert work.id is not None
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work.id, worker_id)
        await db.commit()

        reads = (
            (0, "abcd", 0, 4, [[0, 4]], None),
            (8, "ijkl", 8, 12, [[0, 4], [8, 12]], None),
            (0, "abcd", 0, 4, [[0, 4], [8, 12]], 12),
            (4, "efgh", 4, 8, [[0, 12]], None),
            (0, "abcd", 0, 4, [[0, 12]], 12),
        )
        for index, (
            offset,
            expected_output,
            start_offset,
            next_offset,
            expected_ranges,
            wait_offset,
        ) in enumerate(reads):
            tool_call = InternalToolCall(
                id=f"terminal-notification-pagination-read-{index}",
                name=TERMINAL_TOOL_NAME,
                arguments={
                    "operation": "read",
                    "terminal_session_id": session.terminal_session_id,
                    "offset": offset,
                    "max_bytes": 4,
                },
            )
            executor = TerminalToolExecutor(project_root=".", uid=TEST_UID)
            executor.set_config(ProfileConfig.model_validate({"tool": {"tool_timeout": STEP_TIMEOUT}}))
            executor.set_runtime_context(
                dispatch_context=DispatchContext(
                    mode="interactive",
                    source="integration-test",
                    uid=TEST_UID,
                    session_id=TEST_SESSION_ID,
                    profile=profile,
                    db=db,
                    tool_call_id=tool_call.id,
                )
            )
            receipt_body = await executor.execute(**tool_call.arguments)
            receipt = json.loads(receipt_body)
            assert receipt["requested_offset"] == offset
            assert receipt["start_offset"] == start_offset
            assert receipt["next_offset"] == next_offset
            assert receipt["next_offset"] - receipt["start_offset"] <= tool_call.arguments["max_bytes"]
            assert receipt["latest_offset"] == 12
            assert receipt["output"] == expected_output

            tool_result = await save_tool_response(
                db,
                TEST_SESSION_ID,
                TEST_UID,
                1,
                InternalMessage(
                    role=MessageRole.TOOL,
                    tool_call_id=tool_call.id,
                    content=receipt_body,
                ),
                [],
                [],
            )
            assert tool_result.id is not None
            persisted_result = await db.get(Message, tool_result.id)
            assert persisted_result is not None
            assert InternalMessage.model_validate_json(persisted_result.content).content == receipt_body

            wait_response = await build_terminal_wait_response(
                db,
                uid=TEST_UID,
                session_id=TEST_SESSION_ID,
                profile_id=1,
                tool_calls=[tool_call],
                tool_results=[tool_result],
                response_id=f"{tool_call.id}-response",
            )
            await db.refresh(work)
            assert work.status == SessionReplyWorkStatus.RUNNING
            saved_progress = work.execution_state["terminal_read_progress"]["terminals"][session.terminal_session_id]
            assert saved_progress["ranges"] == expected_ranges

            if wait_offset is None:
                assert wait_response is None
                continue

            assert wait_response is not None
            assert wait_response["status"] == "waiting_external_work"
            assert len(wait_response["pending_tools"]) == 1
            pending_tool = wait_response["pending_tools"][0]
            assert pending_tool["terminal_auto_watch"] is True
            watch_task = await db.get(BackgroundTask, pending_tool["task_id"])
            assert watch_task is not None
            assert watch_task.arguments["after_offset"] == wait_offset
            assert saved_progress["last_wait_offset"] == wait_offset

        commands = await terminal_control_command_crud.list_by_session(db, session.terminal_session_id)
        read_commands = [command for command in commands if command.action == TerminalAction.READ]
        assert len(read_commands) == 5
        assert all(command.status == TerminalControlCommandStatus.SUCCEEDED for command in read_commands)
        assert {offset: sum(command.payload["offset"] == offset for command in read_commands) for offset in (0, 4, 8)} == {0: 3, 4: 1, 8: 1}
        selected_command = next(command for command in read_commands if command.payload["offset"] == 4)
        assert selected_command.result is not None
        assert selected_command.result["output"] == "efgh"


@pytest.mark.asyncio
async def test_terminal_command_survives_notification_server_restart(terminal_notification_workflow):
    context = terminal_notification_workflow
    await _start_local_coordinator(context)
    session = (await _create_sessions(context, count=1, prefix="server-restart"))[0]
    await _wait_session_status(context, session.terminal_session_id, TerminalSessionStatus.RUNNING)
    driver = _driver_for_session(context, session)

    await asyncio.wait_for(context.server.stop(), timeout=STEP_TIMEOUT)
    context.runtime.ready.clear()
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
    persisted_command = await _read_command(context, session.terminal_session_id, request_id)
    assert persisted_command is not None
    assert persisted_command.id == command.id
    assert persisted_command.payload == payload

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
    await asyncio.wait_for(context.runtime.wait_ready(), timeout=STEP_TIMEOUT)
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prefix", "suffix", "natural_exit", "first_offset"),
    [
        pytest.param(b"\xffABCD", b"NEW", False, 0, id="invalid-prefix-output"),
        pytest.param(b"\xffABCD", "\u4e2d\u6587".encode(), False, 0, id="multibyte-suffix-output"),
        pytest.param(b"\xe4\xb8", b"\xadNEW", False, 0, id="split-codepoint-output"),
        pytest.param(b"\xffABCD", b"NEW", True, 0, id="invalid-prefix-exit"),
        pytest.param(b"\xffABCD", "\u4e2d\u6587".encode(), True, 0, id="multibyte-suffix-exit"),
        pytest.param(b"\xe4\xb8", b"\xadNEW", True, 0, id="split-codepoint-exit"),
        pytest.param(b"\xffABCD", b"", True, 0, id="at-end-exit"),
        pytest.param(b"ABCD", b"NEW", True, 4, id="exit-after-existing-prefix"),
    ],
)
async def test_shared_terminal_output_uses_each_work_byte_offset(
    terminal_notification_workflow,
    monkeypatch: pytest.MonkeyPatch,
    natural_exit: bool,
    prefix: bytes,
    suffix: bytes,
    first_offset: int,
):
    context = terminal_notification_workflow
    monkeypatch.setattr(terminal_watcher_module, "AsyncSessionLocal", context.factory)
    async with context.factory() as db:
        chat = await db.get(ChatSession, TEST_SESSION_ID)
        assert chat is not None
        chat.profile_id = 1
        await db.commit()

    await _start_local_coordinator(context)
    session = (await _create_sessions(context, count=1, prefix="shared-byte-offset"))[0]
    terminal_id = session.terminal_session_id
    await _wait_session_status(context, terminal_id, TerminalSessionStatus.RUNNING)
    driver = _driver_for_session(context, session)
    work_offsets: dict[int, int] = {}
    task_id = None
    if first_offset > 0:
        driver.emit(prefix)
        await _wait_until(
            lambda: _read_session(context, terminal_id),
            lambda current: current is not None and current.next_output_offset == len(prefix),
        )

    for index, offset in enumerate((first_offset, len(prefix))):
        if index == 1 and first_offset == 0:
            driver.emit(prefix)
            await _wait_until(
                lambda: _read_session(context, terminal_id),
                lambda current: current is not None and current.next_output_offset == len(prefix),
            )

        worker_id = f"shared-byte-work-{index}"
        async with context.factory() as db:
            sequence_no = await session_reply_work_item_crud.allocate_sequence_no(db, TEST_SESSION_ID)
            work = SessionReplyWorkItem(
                uid=TEST_UID,
                session_id=TEST_SESSION_ID,
                profile_id=1,
                sequence_no=sequence_no,
                work_type=SessionReplyWorkType.FOREGROUND_REPLY,
                source_type=SessionReplySourceType.USER_MESSAGE,
                source_id=worker_id,
                dedupe_key=worker_id,
                status=SessionReplyWorkStatus.RUNNING,
                input_message_ids=[],
                locked_by=worker_id,
                lock_until=await get_database_timestamp(db) + 300,
                attempt_count=1,
            )
            db.add(work)
            await db.flush()
            assert work.id is not None
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work.id, worker_id)
            task = await create_terminal_auto_watch(
                db,
                uid=TEST_UID,
                session_id=TEST_SESSION_ID,
                profile_id=1,
                terminal_session_id=terminal_id,
                after_offset=offset,
                condition="output",
                origin_work_id=work.id,
                origin_work_identity=work.dedupe_key,
                commit=False,
            )
            assert task is not None and task.id is not None
            if task_id is not None:
                assert task.id == task_id
            task_id = task.id
            work_offsets[work.id] = offset
            assert await external_work_crud.suspend_claimed(
                db,
                work=work,
                worker_id=worker_id,
                pending_tools=[
                    {
                        "task_id": task.id,
                        "tool_call_id": task.tool_call_id,
                        "tool_name": TERMINAL_WATCH_TOOL_NAME,
                        "terminal_watch": True,
                        "terminal_auto_watch": True,
                        "terminal_session_id": terminal_id,
                    },
                ],
            )

    assert task_id is not None

    async with context.factory() as db:
        subscription = await create_terminal_watch_subscription(
            db,
            uid=TEST_UID,
            session_id=TEST_SESSION_ID,
            profile_id=1,
            tool_call_id="shared-byte-manual-exit",
            arguments={"terminal_session_id": terminal_id, "after_offset": 0, "condition": "process_exit"},
            extra={},
        )
        assert subscription is not None and subscription.id is not None
        subscription_id = subscription.id

    async def _read_task():
        async with context.factory() as db:
            return await db.get(BackgroundTask, task_id)

    if natural_exit:
        driver.finish(exit_code=0, final_output=suffix)
        await _wait_until(
            _read_task,
            lambda current: current is not None and current.status is BackgroundTaskStatus.SUCCEEDED,
        )
        await asyncio.wait_for(driver.closed_event.wait(), timeout=STEP_TIMEOUT)
        await _wait_until(lambda: _read_session(context, terminal_id), lambda current: current is None)
    if not natural_exit:
        driver.emit(suffix)
        await _wait_until(
            lambda: _read_session(context, terminal_id),
            lambda current: current is not None and current.next_output_offset == len(prefix + suffix),
        )
        observer = "shared-byte-observer"
        async with context.factory() as db:
            task = await background_task_crud.try_claim(db, task_id=task_id, worker_id=observer, lease_seconds=300)
            assert task is not None
        result = await asyncio.wait_for(
            terminal_watcher_module.watch_terminal(
                task_id=task_id,
                uid=TEST_UID,
                session_id=TEST_SESSION_ID,
                request=TerminalWatchRequest.model_validate(task.arguments),
                deadline=get_local_time() + timedelta(seconds=30),
                read_on_timeout=True,
                idle_timeout=30,
                subscription_profile_id=1,
                subscription_states={},
            ),
            timeout=15,
        )
        assert result["event"] == "output"
        async with context.factory() as db:
            task = await db.get(BackgroundTask, task_id)
            assert task is not None
            assert await complete_terminal_watch_round(db, task=task, worker_id=observer, content=result)

    async with context.factory() as db:
        task = await db.get(BackgroundTask, task_id)
        assert task is not None
        if natural_exit:
            assert task.result is not None
            content = task.result["content"]
            assert content["start_offset"] == first_offset
            assert content["next_offset"] == len(prefix + suffix)
            assert content["output"] == (prefix + suffix)[first_offset:].decode("utf-8", errors="replace")
            assert content["output_truncated"] is False
            watch_results = content["watch_results"]
            manual_result = watch_results[str(subscription_id)]
            assert manual_result["output"] == (prefix + suffix).decode("utf-8", errors="replace")
            assert manual_result["start_offset"] == 0
            assert manual_result["next_offset"] == len(prefix + suffix)
            assert manual_result["output_truncated"] is False
        assert set(task.extra.get("output_waiters", {})) == {str(work_id) for work_id in work_offsets}, task.extra
        assert set(task.extra.get("terminal_watch_deliveries", {})) == {str(work_id) for work_id in work_offsets}, task.extra
        assert await route_terminal_auto_watch_reply(db, task)
        for work_id in work_offsets:
            work = await db.get(SessionReplyWorkItem, work_id)
            assert work is not None, task.extra
            assert work.status is SessionReplyWorkStatus.READY_FOR_LLM, (work.status, task.extra)

    for index in range(2):
        worker_id = f"shared-byte-resume-{index}"
        async with context.factory() as db:
            work = await session_reply_work_item_crud.claim_next(db, worker_id=worker_id, lease_seconds=300)
            assert work is not None and work.id in work_offsets
            offset = work_offsets.pop(work.id)
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work.id, worker_id)
            assert await prepare_terminal_auto_watch_resume(db, work, worker_id)
            checkpoint = await session_reply_work_item_crud.get_checkpoint(db, work.id)
            assert checkpoint is not None and len(checkpoint["pending_resume_message_ids"]) == 1
            marker = await db.get(Message, checkpoint["pending_resume_message_ids"][0])
            assert marker is not None and marker.type is MessageType.BACKGROUND_TASK_RESULT
            payload = json.loads(marker.content)
            result = payload["task"]
            assert {"watch_states", "watch_results", "matched_watch_task_ids", "completed_watch_task_ids"}.isdisjoint(result)
            expected = (prefix + suffix)[offset:]
            assert result["output"] == expected.decode("utf-8", errors="replace")
            assert result["after_offset"] == result["start_offset"] == offset
            assert result["next_offset"] == result["latest_offset"] == len(prefix + suffix)
            assert "_output_waiter_results" not in marker.content
            assert "output_waiter_results" not in marker.content
            assert '"identity"' not in marker.content
            if offset > 0 and b"ABCD" in prefix:
                assert "ABCD" not in marker.content
            await db.refresh(work)
            progress = work.execution_state["terminal_read_progress"]["terminals"][terminal_id]
            expected_ranges = []
            if expected:
                expected_ranges = [[offset, len(prefix + suffix)]]
            assert progress.get("ranges", []) == expected_ranges
            assert await session_reply_work_item_crud.mark_terminal(
                db,
                work_id=work.id,
                worker_id=worker_id,
                status=SessionReplyWorkStatus.SUCCEEDED,
            )
    assert not work_offsets


async def _helper_claim_terminal_work(context, *, name: str, independent: bool):
    worker_id = f"terminal-exit-race-{name}"
    async with context.factory() as db:
        message = await save_message(
            db,
            TEST_SESSION_ID,
            TEST_UID,
            MessageRole.USER,
            MessageType.TEXT,
            InternalMessage(role=MessageRole.USER, content=name),
            1,
        )
        assert message.id is not None
        sequence_no = await session_reply_work_item_crud.allocate_sequence_no(db, TEST_SESSION_ID)
        work_type = SessionReplyWorkType.FOREGROUND_REPLY
        source_type = SessionReplySourceType.USER_MESSAGE
        input_message_ids = [message.id]
        execution_state = {}
        if independent:
            work_type = SessionReplyWorkType.AGENT_WORK
            source_type = SessionReplySourceType.SCHEDULED_TASK_RUN
            input_message_ids = []
            execution_state = {
                "agent_work": AgentWorkSpec(
                    instruction=name,
                    report_target=AgentWorkReportTarget.SESSION,
                    instruction_message_id=message.id,
                ).model_dump(mode="json"),
                "frozen_context_message_ids": [],
            }
        work = SessionReplyWorkItem(
            uid=TEST_UID,
            session_id=TEST_SESSION_ID,
            profile_id=1,
            sequence_no=sequence_no,
            work_type=work_type,
            source_type=source_type,
            source_id=str(message.id),
            dedupe_key=worker_id,
            status=SessionReplyWorkStatus.READY_FOR_LLM,
            input_message_ids=input_message_ids,
            execution_state=execution_state,
        )
        db.add(work)
        await db.flush()
        assert work.id is not None
        if independent:
            instruction = await db.get(Message, message.id)
            assert instruction is not None
            instruction.work_id = work.id
        await db.commit()
        claimed = await session_reply_work_item_crud.claim_next(
            db,
            worker_id=worker_id,
            lease_seconds=300,
            independent_only=independent,
        )
        assert claimed is not None and claimed.id == work.id
        return claimed, worker_id, message.id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [pytest.param(b"ABCD", b"NEW", id="utf8"), pytest.param(b"\xffABCD", b"NEW", id="invalid-utf8")],
)
async def test_terminal_exit_between_empty_read_and_watch_registration(
    terminal_notification_workflow,
    monkeypatch: pytest.MonkeyPatch,
    prefix: bytes,
    suffix: bytes,
):
    context = terminal_notification_workflow
    monkeypatch.setattr(terminal_watcher_module, "AsyncSessionLocal", context.factory)
    profile = Profile(id=1, uid=TEST_UID, name="terminal-exit-race", configs={})
    async with context.factory() as db:
        db.add(profile)
        chat = await db.get(ChatSession, TEST_SESSION_ID)
        assert chat is not None
        chat.profile_id = profile.id
        await db.commit()

    await _start_local_coordinator(context)
    creator, creator_worker, _ = await _helper_claim_terminal_work(context, name="creator-A", independent=True)
    async with context.factory() as db:
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (creator.id, creator_worker)
        terminal = await terminal_session_manager.create_session(
            db,
            uid=TEST_UID,
            session_id=TEST_SESSION_ID,
            profile_id=1,
            original_tool_call_id="terminal-exit-race-create",
            audit_record_id=None,
            audit_execution_record_id=None,
            command="terminal-exit-race",
            working_directory=".",
            allowed_actions=ALL_TERMINAL_ACTIONS,
        )
        assert terminal.creator_work_id == creator.id
        assert terminal.creator_work_identity == creator.dedupe_key
        terminal_id = terminal.terminal_session_id
        manual = await create_terminal_watch_subscription(
            db,
            uid=TEST_UID,
            session_id=TEST_SESSION_ID,
            profile_id=1,
            tool_call_id="terminal-exit-race-manual",
            arguments={"terminal_session_id": terminal_id, "after_offset": 0, "condition": "process_exit"},
            extra={"origin_work_id": creator.id, "origin_work_identity": creator.dedupe_key},
        )
        assert manual is not None and manual.id is not None
        manual_id = manual.id

    await _wait_session_status(context, terminal_id, TerminalSessionStatus.RUNNING)
    driver = _driver_for_session(context, terminal)
    driver.emit(prefix)
    await _wait_until(
        lambda: _read_session(context, terminal_id),
        lambda current: current is not None and current.next_output_offset == len(prefix),
    )

    reader, reader_worker, reader_message_id = await _helper_claim_terminal_work(context, name="reader-B", independent=False)
    call = InternalToolCall(
        id="terminal-exit-race-read",
        name=TERMINAL_TOOL_NAME,
        arguments={"operation": "read", "terminal_session_id": terminal_id, "offset": len(prefix)},
    )
    async with context.factory() as db:
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (reader.id, reader_worker)
        executor = TerminalToolExecutor(project_root=".", uid=TEST_UID)
        executor.set_config(ProfileConfig.model_validate({"tool": {"tool_timeout": STEP_TIMEOUT}}))
        executor.set_runtime_context(
            dispatch_context=DispatchContext(
                mode="interactive",
                source="integration-test",
                uid=TEST_UID,
                session_id=TEST_SESSION_ID,
                profile=profile,
                db=db,
                tool_call_id=call.id,
            )
        )
        body = await executor.execute(**call.arguments)
        receipt = json.loads(body)
        assert receipt["read_status"] == "empty"
        assert receipt["output"] == "" and receipt["eof"] is False
        assert receipt["start_offset"] == receipt["next_offset"] == len(prefix)
        tool_result = await save_tool_response(
            db,
            TEST_SESSION_ID,
            TEST_UID,
            1,
            InternalMessage(role=MessageRole.TOOL, tool_call_id=call.id, content=body),
            [],
            [],
        )
        assert tool_result.id is not None
        await db.commit()

    driver.finish(exit_code=0, final_output=suffix)
    await asyncio.wait_for(driver.closed_event.wait(), timeout=STEP_TIMEOUT)
    await _wait_until(lambda: _read_session(context, terminal_id), lambda current: current is None)

    async def _helper_read_watches():
        async with context.factory() as db:
            return await background_task_crud.list_terminal_watches(
                db,
                uid=TEST_UID,
                session_id=TEST_SESSION_ID,
                terminal_session_id=terminal_id,
            )

    watches = await _helper_read_watches()
    final = next(task for task in watches if task.extra.get("auto_terminal_watch") is True)
    assert final.status is BackgroundTaskStatus.SUCCEEDED
    assert final.extra["origin_work_id"] == creator.id
    assert final.extra["origin_work_identity"] == creator.dedupe_key
    final_id = final.id
    original_result = deepcopy(final.result)
    watch_ids = {task.id for task in watches}
    assert watch_ids == {final_id, manual_id}
    assert original_result["content"]["output"] == (prefix + suffix).decode("utf-8", errors="replace")
    assert "_terminal_output_bytes" not in json.dumps(original_result)
    assert "_terminal_output_bytes" not in json.dumps(original_result["content"]["watch_results"][str(manual_id)])
    manual_result = next(task.result for task in watches if task.id == manual_id)
    assert "_terminal_output_bytes" not in json.dumps(manual_result)
    if b"\xff" in prefix:
        assert final.extra["terminal_output_bytes"] == (prefix + suffix).hex()

    async with context.factory() as db:
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (reader.id, reader_worker)
        response = await build_terminal_wait_response(
            db,
            uid=TEST_UID,
            session_id=TEST_SESSION_ID,
            profile_id=1,
            tool_calls=[call],
            tool_results=[tool_result],
            response_id="terminal-exit-race-response",
        )
        assert response is not None and response["status"] == "waiting_external_work"
        assert len(response["pending_tools"]) == 1
        assert response["pending_tools"][0]["task_id"] == final_id
        current_reader = await db.get(SessionReplyWorkItem, reader.id)
        assert current_reader is not None
        assert await external_work_crud.suspend_claimed(
            db,
            work=current_reader,
            worker_id=reader_worker,
            pending_tools=response["pending_tools"],
        )

    assert {task.id for task in await _helper_read_watches()} == watch_ids
    async with context.factory() as db:
        final = await db.get(BackgroundTask, final_id)
        assert final is not None
        assert await route_terminal_auto_watch_reply(db, final)
        resume_worker = "terminal-exit-race-resume-B"
        resumed = await session_reply_work_item_crud.claim_next(db, worker_id=resume_worker, lease_seconds=300)
        assert resumed is not None and resumed.id == reader.id
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (resumed.id, resume_worker)
        assert await prepare_terminal_auto_watch_resume(db, resumed, resume_worker)
        checkpoint = await session_reply_work_item_crud.get_checkpoint(db, resumed.id)
        assert checkpoint is not None and len(checkpoint["pending_resume_message_ids"]) == 1
        marker_id = checkpoint["pending_resume_message_ids"][0]
        marker = await db.get(Message, marker_id)
        assert marker is not None and marker.type is MessageType.BACKGROUND_TASK_RESULT
        payload = json.loads(marker.content)
        result = payload["task"]
        assert payload["task_id"] == final_id
        assert result["output"] == suffix.decode("utf-8")
        assert result["after_offset"] == result["start_offset"] == len(prefix)
        assert result["next_offset"] == result["latest_offset"] == len(prefix + suffix)
        assert [item["id"] for item in payload["request_context"]] == [reader_message_id]
        assert "creator-A" not in marker.content
        assert "_terminal_output_bytes" not in marker.content and "terminal_output_bytes" not in marker.content
        await db.refresh(final)
        assert final.result == original_result
        assert get_terminal_watch_deliveries(final)[str(reader.id)]["consumed"] is True

        assert await prepare_terminal_auto_watch_resume(db, resumed, resume_worker)
        replay = await build_terminal_wait_response(
            db,
            uid=TEST_UID,
            session_id=TEST_SESSION_ID,
            profile_id=1,
            tool_calls=[call],
            tool_results=[tool_result],
            response_id="terminal-exit-race-response",
        )
        if replay is not None:
            assert [slot["task_id"] for slot in replay["pending_tools"]] == [final_id]
        await db.refresh(final)
        assert get_terminal_watch_deliveries(final)[str(reader.id)]["consumed"] is True
        assert final.result == original_result
        markers = (
            (
                await db.execute(
                    select(Message).where(
                        Message.session_id == TEST_SESSION_ID,
                        Message.type == MessageType.BACKGROUND_TASK_RESULT,
                    )
                )
            )
            .scalars()
            .all()
        )
        assert [item.id for item in markers] == [marker_id]
        creator_work = await db.get(SessionReplyWorkItem, creator.id)
        assert creator_work is not None and creator_work.status is SessionReplyWorkStatus.RUNNING
    assert {task.id for task in await _helper_read_watches()} == watch_ids
    assert await _read_session(context, terminal_id) is None
