import asyncio
import json
import os
import subprocess
import sys
import uuid
from types import SimpleNamespace

import psutil
import pytest
from sqlalchemy import select, update

import app.core.background_tasks.terminal_watch_coordinator as terminal_watch_coordinator_module
import app.core.terminal.session_runtime_core as session_runtime_core_module
import app.core.terminal.session_runtime_state as session_runtime_state_module
import app.core.terminal.worker_coordinator as worker_coordinator_module
from app.core.background_tasks.terminal_watch_coordinator import create_terminal_auto_watch, create_terminal_watch_subscription
from app.core.background_tasks.terminal_watch_reply import prepare_terminal_auto_watch_resume, route_terminal_auto_watch_reply
from app.core.constants import (
    ERR_TERMINAL_SESSION_LEASE_LOST,
    ERR_TERMINAL_WORKER_STOPPED,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    TERMINAL_WATCH_TOOL_NAME,
)
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.terminal.session import terminal_control_command_crud, terminal_session_crud
from app.core.i18n import t
from app.core.terminal import (
    ALL_TERMINAL_ACTIONS,
    BoundedPtyOutputBuffer,
    PtyResourceSnapshot,
    TerminalSessionStatus,
    TerminalWriteRequest,
    recovery,
)
from app.core.terminal.manager import TerminalWorkerCoordinator, terminal_session_manager
from app.core.terminal.recovery import (
    TerminalProcessCleanupResult,
    capture_terminal_process_identity,
    cleanup_terminal_process_identity,
)
from app.core.terminal.session_runtime import _TerminalSessionRuntime
from app.models.background_task import BackgroundTask, BackgroundTaskStatus
from app.models.message import Message, MessageRole, MessageType
from app.models.profile import Profile
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplySourceType, SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from app.models.terminal_session import TerminalControlCommandStatus, TerminalSession
from app.models.user import User
from app.providers.database import AsyncSessionLocal
from app.providers.database.client import CancellationSafeAsyncSession
from app.providers.database.time import get_database_timestamp


def _process_has_exited(pid: int, create_time: float) -> bool:
    try:
        process = psutil.Process(pid)
        if process.create_time() != create_time:
            return True
        return not process.is_running() or process.status() == psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return True


def _buffered_runtime_driver(output: bytes) -> SimpleNamespace:
    output_buffer = BoundedPtyOutputBuffer(len(output))
    output_buffer.append(output)

    return SimpleNamespace(
        resource_snapshot=lambda: PtyResourceSnapshot(
            pid=None,
            running=False,
            eof=True,
            exit_code=None,
            output_buffer=output_buffer.state(),
            retained_bytes=output_buffer.retained_bytes,
            dropped_bytes=output_buffer.dropped_bytes,
        ),
        read_output=lambda offset, max_bytes: output_buffer.read(offset, max_bytes, eof=True),
    )


async def _wait_for_process_exit(pid: int, create_time: float, timeout: float = 5.0) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if await asyncio.to_thread(_process_has_exited, pid, create_time):
            return True
        await asyncio.sleep(0.05)
    return False


def _kill_test_process_tree(root_process: subprocess.Popen[str], child_pid: int | None) -> None:
    child_processes: list[psutil.Process] = []
    try:
        child_processes.extend(psutil.Process(root_process.pid).children(recursive=True))
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        pass

    if child_pid is not None and child_pid != os.getpid():
        try:
            child_process = psutil.Process(child_pid)
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            pass
        else:
            if all(process.pid != child_pid for process in child_processes):
                child_processes.append(child_process)

    for process in child_processes:
        if process.pid == os.getpid():
            continue
        try:
            process.kill()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            pass

    for process in child_processes:
        try:
            process.wait(timeout=5)
        except (psutil.NoSuchProcess, psutil.TimeoutExpired):
            pass

    if root_process.poll() is None:
        root_process.kill()
    try:
        root_process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        root_process.kill()
        root_process.wait(timeout=5)


@pytest.fixture(autouse=True)
async def isolated_terminal_database(database_factory, monkeypatch):
    async with database_factory(
        foreign_keys=True,
        wal=True,
        session_class=CancellationSafeAsyncSession,
    ) as factory:
        monkeypatch.setattr(sys.modules[__name__], "AsyncSessionLocal", factory)
        monkeypatch.setattr(worker_coordinator_module, "AsyncSessionLocal", factory)

        async with factory() as db:
            db.add(ChatSession(session_id="recovery-session", uid="recovery-user"))
            await db.commit()

        yield


@pytest.mark.asyncio
async def test_terminal_worker_recovers_stale_unaudited_session_and_pending_command(monkeypatch):
    async def cleanup_without_processes(identity):
        return TerminalProcessCleanupResult((), (), ())

    monkeypatch.setattr(worker_coordinator_module, "cleanup_terminal_process_identity", cleanup_without_processes)
    coordinator = TerminalWorkerCoordinator()

    async with AsyncSessionLocal() as db:
        terminal_session = await terminal_session_manager.create_session(
            db,
            uid="recovery-user",
            session_id="recovery-session",
            profile_id=1,
            original_tool_call_id="recovery-tool-call",
            audit_record_id=None,
            audit_execution_record_id=None,
            command="python -i",
            working_directory="temp/recovery-user",
            allowed_actions=ALL_TERMINAL_ACTIONS,
            terminal_session_id="r" * 32,
        )
        database_now = await get_database_timestamp(db)
        await db.execute(
            update(TerminalSession)
            .where(TerminalSession.terminal_session_id == terminal_session.terminal_session_id)
            .values(
                status=TerminalSessionStatus.RUNNING,
                locked_by="stale-worker",
                lock_until=database_now - 1,
                process_identity={"root_pid": 999999},
            )
        )
        await db.commit()

        command, created = await terminal_session_manager.enqueue_control(
            db,
            "recovery-user",
            "recovery-session",
            TerminalWriteRequest(
                terminal_session_id=terminal_session.terminal_session_id,
                request_id="recovery-write-request",
                data="pending",
            ),
        )
        claimed = await terminal_session_crud.claim_next_recoverable(
            db,
            coordinator.worker_id,
            60,
        )

    assert created is True
    assert command.status is TerminalControlCommandStatus.PENDING
    assert claimed is not None
    assert claimed.terminal_session_id == terminal_session.terminal_session_id
    assert claimed.locked_by == coordinator.worker_id

    await coordinator._recover_session(claimed)

    async with AsyncSessionLocal() as db:
        recovered_session = await terminal_session_crud.get(db, terminal_session.terminal_session_id)
        recovered_command = await terminal_control_command_crud.get(db, command.id)
        second_claim = await terminal_session_crud.claim_next_recoverable(db, coordinator.worker_id, 60)

    assert recovered_session is not None
    assert recovered_session.status is TerminalSessionStatus.LOST
    assert recovered_session.failure_reason == t(ERR_TERMINAL_SESSION_LEASE_LOST)
    assert recovered_session.locked_by is None
    assert recovered_session.lock_until is None
    assert recovered_command is not None
    assert recovered_command.status is TerminalControlCommandStatus.FAILED
    assert recovered_command.error == t(ERR_TERMINAL_SESSION_LEASE_LOST)
    assert recovered_command.locked_by is None
    assert recovered_command.lock_until is None
    assert second_claim is None

    await coordinator._recover_session(claimed)

    async with AsyncSessionLocal() as db:
        repeated_session = await terminal_session_crud.get(db, terminal_session.terminal_session_id)
        repeated_command = await terminal_control_command_crud.get(db, command.id)

    assert repeated_session is not None
    assert repeated_session.status is TerminalSessionStatus.LOST
    assert repeated_session.failure_reason == recovered_session.failure_reason
    assert repeated_session.locked_by is None
    assert repeated_session.lock_until is None
    assert repeated_command is not None
    assert repeated_command.status is TerminalControlCommandStatus.FAILED
    assert repeated_command.error == recovered_command.error


@pytest.mark.asyncio
async def test_cleanup_terminal_process_identity_refuses_current_python_process():
    current_pid = os.getpid()
    identity = await capture_terminal_process_identity(current_pid)
    assert identity is not None

    result = await cleanup_terminal_process_identity(identity)

    assert current_pid not in result.terminated_processes
    assert any("refusing to terminate current process" in error for error in result.errors)


@pytest.mark.asyncio
async def test_capture_terminal_process_identity_rejects_reused_root_pid(monkeypatch):
    root_pid = 4242
    old_root_create_time = 10.0
    new_root_create_time = 20.0
    old_child_pid = 4343
    previous_identity = {
        "platform": "Windows",
        "boot_time": 100.0,
        "root_pid": root_pid,
        "root_create_time": old_root_create_time,
        "process_group_id": None,
        "known_processes": {
            str(root_pid): old_root_create_time,
            str(old_child_pid): 30.0,
        },
    }

    class FakeProcess:
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            if self.pid == root_pid:
                return new_root_create_time
            return 30.0

    monkeypatch.setattr(recovery.platform, "system", lambda: "Windows")
    monkeypatch.setattr(recovery.psutil, "boot_time", lambda: 100.0)
    monkeypatch.setattr(recovery.psutil, "Process", FakeProcess)

    captured_identity = await capture_terminal_process_identity(root_pid, previous_identity)

    assert captured_identity is not None
    assert captured_identity["root_pid"] == root_pid
    assert captured_identity["root_create_time"] == old_root_create_time
    assert str(root_pid) not in captured_identity["known_processes"]
    assert captured_identity["known_processes"] == {str(old_child_pid): 30.0}


@pytest.mark.asyncio
async def test_cleanup_terminal_process_identity_terminates_root_and_child():
    root_code = "import subprocess, sys, time\nchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\nprint(child.pid, flush=True)\ntime.sleep(60)\n"
    if os.name == "nt":
        kwargs = {
            "stdout": subprocess.PIPE,
            "text": True,
            "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP,
        }
    else:
        kwargs = {"stdout": subprocess.PIPE, "text": True, "start_new_session": True}
    root_process = await asyncio.to_thread(
        subprocess.Popen,
        [sys.executable, "-c", root_code],
        **kwargs,
    )

    child_pid: int | None = None
    try:
        assert root_process.stdout is not None
        child_output = await asyncio.to_thread(root_process.stdout.readline)
        child_pid = int(child_output.strip())
        identity = await capture_terminal_process_identity(root_process.pid)

        assert identity is not None
        assert str(root_process.pid) in identity["known_processes"]
        assert str(child_pid) in identity["known_processes"]

        result = await cleanup_terminal_process_identity(identity)

        assert result.errors == ()
        assert await _wait_for_process_exit(
            root_process.pid,
            identity["known_processes"][str(root_process.pid)],
        )
        assert await _wait_for_process_exit(
            child_pid,
            identity["known_processes"][str(child_pid)],
        )
    finally:
        await asyncio.to_thread(_kill_test_process_tree, root_process, child_pid)


@pytest.mark.asyncio
async def test_cleanup_terminal_process_identity_rejects_reused_root_pid(monkeypatch):
    root_pid = os.getpid() + 100_000
    root_create_time = 10.0
    kill_calls: list[str] = []

    class ReusedProcess:
        def __init__(self, pid):
            assert pid == root_pid
            self.pid = pid

        def create_time(self):
            return 20.0

        def terminate(self):
            kill_calls.append("terminate")

        def kill(self):
            kill_calls.append("kill")

    platform_name = recovery.platform.system()
    identity = {
        "platform": platform_name,
        "boot_time": recovery.psutil.boot_time(),
        "root_pid": root_pid,
        "root_create_time": root_create_time,
        "process_group_id": root_pid if platform_name != "Windows" else None,
        "known_processes": {str(root_pid): root_create_time},
    }
    monkeypatch.setattr(recovery.psutil, "Process", ReusedProcess)

    if platform_name != "Windows":
        monkeypatch.setattr(
            recovery.os,
            "killpg",
            lambda process_group_id, signal_number: kill_calls.append("killpg"),
        )

    result = await cleanup_terminal_process_identity(identity)

    assert root_pid not in result.terminated_processes
    assert kill_calls == []


@pytest.mark.asyncio
async def test_cleanup_terminal_process_identity_rejects_different_boot_time(monkeypatch):
    root_pid = os.getpid() + 100_000
    root_create_time = 10.0
    platform_name = recovery.platform.system()
    process_queries: list[int] = []
    identity = {
        "platform": platform_name,
        "boot_time": recovery.psutil.boot_time() - 5.0,
        "root_pid": root_pid,
        "root_create_time": root_create_time,
        "process_group_id": root_pid if platform_name != "Windows" else None,
        "known_processes": {str(root_pid): root_create_time},
    }

    def fail_process_query(pid):
        process_queries.append(pid)
        raise AssertionError(f"unexpected process query for PID {pid}")

    monkeypatch.setattr(recovery.psutil, "Process", fail_process_query)

    result = await cleanup_terminal_process_identity(identity)

    assert result.terminated_processes == ()
    assert result.errors == ()
    assert process_queries == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            {
                "identity_boot_id": None,
                "current_boot_id": None,
                "current_boot_time": 100.000063,
                "actual_root_create_time": 10.0,
                "should_query": True,
                "should_kill": True,
                "errors": (),
            },
            id="legacy-boot-time-microsecond-drift",
        ),
        pytest.param(
            {
                "identity_boot_id": "11111111-1111-1111-1111-111111111111",
                "current_boot_id": "11111111-1111-1111-1111-111111111111",
                "current_boot_time": 999.0,
                "actual_root_create_time": 10.0,
                "should_query": True,
                "should_kill": True,
                "errors": (),
            },
            id="matching-native-boot-id",
        ),
        pytest.param(
            {
                "identity_boot_id": "11111111-1111-1111-1111-111111111111",
                "current_boot_id": "22222222-2222-2222-2222-222222222222",
                "current_boot_time": 999.0,
                "actual_root_create_time": 10.0,
                "should_query": False,
                "should_kill": False,
                "errors": (),
            },
            id="different-native-boot-id",
        ),
        pytest.param(
            {
                "identity_boot_id": "11111111-1111-1111-1111-111111111111",
                "current_boot_id": None,
                "current_boot_time": 999.0,
                "actual_root_create_time": 10.0,
                "should_query": False,
                "should_kill": False,
                "errors": ("unable to read Windows boot identifier",),
            },
            id="stored-native-boot-id-unreadable",
        ),
        pytest.param(
            {
                "identity_boot_id": None,
                "current_boot_id": None,
                "current_boot_time": 100.000063,
                "actual_root_create_time": 20.0,
                "should_query": True,
                "should_kill": False,
                "errors": (),
            },
            id="legacy-root-create-time-mismatch",
        ),
    ],
)
async def test_cleanup_terminal_process_identity_respects_windows_startup_identity(monkeypatch, case):
    current_pid = os.getpid()
    root_pid = current_pid + 100_000
    process_queries: list[int] = []
    kill_calls: list[int] = []

    class FakeProcess:
        def __init__(self, pid):
            process_queries.append(pid)
            assert pid == root_pid
            self.pid = pid

        def create_time(self):
            return case["actual_root_create_time"]

        def children(self, recursive=False):
            assert recursive is True
            return ()

        def ppid(self):
            return current_pid

        def kill(self):
            kill_calls.append(self.pid)

    identity = {
        "platform": "Windows",
        "boot_time": 100.0,
        "root_pid": root_pid,
        "root_create_time": 10.0,
        "process_group_id": None,
        "known_processes": {str(root_pid): 10.0},
    }
    if case["identity_boot_id"] is not None:
        identity["boot_id"] = case["identity_boot_id"]

    monkeypatch.setattr(recovery.platform, "system", lambda: "Windows")
    monkeypatch.setattr(recovery.psutil, "boot_time", lambda: case["current_boot_time"])
    monkeypatch.setattr(recovery, "_read_windows_boot_id", lambda: case["current_boot_id"])
    monkeypatch.setattr(recovery.psutil, "Process", FakeProcess)
    monkeypatch.setattr(recovery.psutil, "wait_procs", lambda processes, timeout: ([], []))

    result = await cleanup_terminal_process_identity(identity)

    expected_pids = (root_pid,) if case["should_kill"] else ()
    expected_queries = [root_pid] if case["should_query"] else []
    expected_kills = [root_pid] if case["should_kill"] else []
    assert result.matched_processes == expected_pids
    assert result.terminated_processes == expected_pids
    assert result.errors == case["errors"]
    assert process_queries == expected_queries
    assert kill_calls == expected_kills


@pytest.mark.skipif(os.name != "nt", reason="Windows native boot identifier only")
def test_windows_boot_id_is_stable_across_independent_interpreters():
    command = "from app.core.terminal.recovery import _read_windows_boot_id; print(_read_windows_boot_id() or '')"
    boot_ids = [
        subprocess.run(
            [sys.executable, "-c", command],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        for _ in range(2)
    ]

    assert all(boot_ids)
    assert boot_ids[0] == boot_ids[1]
    assert uuid.UUID(boot_ids[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["recovery", "runtime", "failed-runtime", "buffered-runtime"])
@pytest.mark.parametrize("watched", [False, True])
async def test_terminal_loss_returns_to_original_work_once(monkeypatch, path: str, watched: bool):
    async def _cleanup_without_processes(identity):
        return TerminalProcessCleanupResult((), (), ())

    monkeypatch.setattr(worker_coordinator_module, "cleanup_terminal_process_identity", _cleanup_without_processes)
    monkeypatch.setattr(session_runtime_core_module, "AsyncSessionLocal", AsyncSessionLocal)
    monkeypatch.setattr(session_runtime_state_module, "AsyncSessionLocal", AsyncSessionLocal)
    coordinator = TerminalWorkerCoordinator()
    uid = "recovery-user"
    session_id = "recovery-session"
    terminal_id = "r" * 32
    origin_worker = "terminal-origin-worker"
    failure_reason = t(ERR_TERMINAL_SESSION_LEASE_LOST)
    expected_status = TerminalSessionStatus.LOST
    expected_after_offset = 3
    expected_start_offset = 3
    expected_next_offset = 3
    expected_latest_offset = 3
    expected_output = ""
    expected_output_truncated = True
    expected_command_outcome = None
    encoded_output = b""
    if path in {"runtime", "buffered-runtime"}:
        failure_reason = t(ERR_TERMINAL_WORKER_STOPPED)
    if path == "failed-runtime":
        failure_reason = "fixed terminal runtime failure"
        expected_status = TerminalSessionStatus.FAILED
        expected_after_offset = 0
        expected_start_offset = 0
        expected_next_offset = 0
    if path == "buffered-runtime":
        expected_output = "终端输出\r\nsecond line\r\n"
        encoded_output = expected_output.encode("utf-8")
        expected_after_offset = 0
        expected_start_offset = 0
        expected_next_offset = len(encoded_output)
        expected_latest_offset = len(encoded_output)
        expected_output_truncated = False
        expected_command_outcome = "unknown"

    async with AsyncSessionLocal() as db:
        db.add(User(uid=uid, username=uid))
        await db.flush()
        db.add(Profile(id=1, uid=uid, name="recovery-profile", configs={}))
        await db.flush()
        await db.execute(update(ChatSession).where(ChatSession.session_id == session_id).values(profile_id=1))
        message = Message(session_id=session_id, uid=uid, profile_id=1, role=MessageRole.USER, type=MessageType.TEXT, content="Run the terminal command")
        db.add(message)
        await db.flush()
        assert message.id is not None
        sequence_no = await session_reply_work_item_crud.allocate_sequence_no(db, session_id)
        database_now = await get_database_timestamp(db)
        work = SessionReplyWorkItem(
            uid=uid,
            session_id=session_id,
            profile_id=1,
            sequence_no=sequence_no,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id=str(message.id),
            dedupe_key="terminal-recovery-origin",
            status=SessionReplyWorkStatus.RUNNING,
            input_message_ids=[message.id],
            locked_by=origin_worker,
            lock_until=database_now + 300,
            attempt_count=1,
        )
        db.add(work)
        await db.flush()
        assert work.id is not None
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work.id, origin_worker)
        terminal_session = await terminal_session_manager.create_session(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=1,
            original_tool_call_id="recovery-tool-call",
            audit_record_id=None,
            audit_execution_record_id=None,
            command="python -i",
            working_directory="temp/recovery-user",
            allowed_actions=ALL_TERMINAL_ACTIONS,
            terminal_session_id=terminal_id,
        )
        assert terminal_session.creator_work_id == work.id
        assert terminal_session.creator_work_identity == work.dedupe_key
        database_now = await get_database_timestamp(db)
        await db.execute(
            update(TerminalSession)
            .where(TerminalSession.terminal_session_id == terminal_id)
            .values(
                status=TerminalSessionStatus.RUNNING,
                locked_by="stale-worker",
                lock_until=database_now - 1,
                oldest_output_offset=3,
                next_output_offset=3,
                oldest_output_sequence=2,
                next_output_sequence=2,
                process_identity={"root_pid": 999999},
            )
        )
        await db.commit()
        command, created = await terminal_session_manager.enqueue_control(
            db,
            uid,
            session_id,
            TerminalWriteRequest(terminal_session_id=terminal_id, request_id="recovery-write-request", data="pending"),
        )
        assert created is True
        assert command.status is TerminalControlCommandStatus.PENDING
        watched_task_id = None
        if watched:
            watch = await create_terminal_auto_watch(
                db,
                uid=uid,
                session_id=session_id,
                profile_id=1,
                terminal_session_id=terminal_id,
                after_offset=0,
                condition="output",
                origin_work_id=work.id,
                origin_work_identity=work.dedupe_key,
            )
            assert watch is not None
            watched_task_id = watch.id
        work.status = SessionReplyWorkStatus.SUCCEEDED
        work.locked_by = None
        work.lock_until = None
        work.event_sent = True
        await db.commit()
        claimed = await terminal_session_crud.claim_next_recoverable(db, coordinator.worker_id, 60)

    assert claimed is not None
    assert claimed.terminal_session_id == terminal_id
    assert claimed.locked_by == coordinator.worker_id
    runtime = _TerminalSessionRuntime(claimed, coordinator.worker_id)
    if path == "buffered-runtime":
        runtime._driver = _buffered_runtime_driver(encoded_output)

    async def _finish():
        if path == "recovery":
            await coordinator._recover_session(claimed)
            return
        if path == "failed-runtime":
            await runtime._update_runtime_snapshot(
                TerminalSessionStatus.FAILED,
                output_buffer=runtime._get_output_buffer(),
                failure_reason=failure_reason,
            )
        await runtime._finalize_after_run(process_closed=False)

    await _finish()

    async with AsyncSessionLocal() as db:
        lost = await terminal_session_crud.get(db, terminal_id)
        failed_command = await terminal_control_command_crud.get(db, command.id)
        tasks = list((await db.execute(select(BackgroundTask).where(BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME))).scalars().all())
        assert lost is not None
        assert lost.status is expected_status
        assert lost.failure_reason == failure_reason
        assert lost.exit_code is None
        assert lost.locked_by is None and lost.lock_until is None
        if path == "buffered-runtime":
            assert lost.oldest_output_offset == 0
            assert lost.next_output_offset == len(encoded_output)
        assert failed_command is not None
        assert failed_command.status is TerminalControlCommandStatus.FAILED
        assert failed_command.error == failure_reason
        assert failed_command.locked_by is None and failed_command.lock_until is None
        assert len(tasks) == 1
        task = tasks[0]
        if watched:
            assert task.id == watched_task_id
        assert task.status is BackgroundTaskStatus.SUCCEEDED
        assert task.extra["origin_work_id"] == work.id
        assert task.extra["origin_work_identity"] == work.dedupe_key
        assert task.extra["terminal_watch_deliveries"][str(work.id)]["identity"] == work.dedupe_key
        content = task.result["content"]
        assert content["event"] == "terminal_error"
        assert content["session_status"] == expected_status.value
        assert content["exit_code"] is None
        assert content["failure_reason"] == failure_reason
        assert content["output"] == expected_output
        assert content["after_offset"] == expected_after_offset
        assert content["start_offset"] == expected_start_offset
        assert content["next_offset"] == expected_next_offset
        assert content["latest_offset"] == expected_latest_offset
        assert content["output_truncated"] is expected_output_truncated
        if expected_command_outcome is not None:
            assert content["command_outcome"] == expected_command_outcome
        assert content["eof"] is True and content["matched"] is False
        if path == "failed-runtime":
            assert task.extra["terminal_command_results"] == {}
        assert await route_terminal_auto_watch_reply(db, task)
        origin = await db.get(SessionReplyWorkItem, work.id)
        assert origin is not None
        assert origin.status is SessionReplyWorkStatus.READY_FOR_LLM
        resume_worker = "terminal-resume-worker"
        resumed = await session_reply_work_item_crud.claim_next(db, worker_id=resume_worker, lease_seconds=300)
        assert resumed is not None and resumed.id == work.id
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (resumed.id, resume_worker)
        assert await prepare_terminal_auto_watch_resume(db, resumed, resume_worker)
        checkpoint = await session_reply_work_item_crud.get_checkpoint(db, resumed.id)
        markers = list((await db.execute(select(Message).where(Message.type == MessageType.BACKGROUND_TASK_RESULT))).scalars().all())
        assert len(markers) == 1
        marker = markers[0]
        assert marker.session_id == session_id and marker.profile_id == 1 and marker.uid == uid
        payload = json.loads(marker.content or "{}")
        assert payload["task_id"] == task.id
        assert payload["tool_name"] == TERMINAL_WATCH_TOOL_NAME
        assert payload["task"]["event"] == "terminal_error"
        assert payload["task"]["session_status"] == expected_status.value
        assert payload["task"]["failure_reason"] == failure_reason
        assert payload["task"]["exit_code"] is None
        assert payload["task"]["output"] == expected_output
        assert checkpoint is not None
        assert checkpoint["pending_resume_message_ids"] == [marker.id]
        task_id = task.id
        marker_id = marker.id

    await _finish()

    async with AsyncSessionLocal() as db:
        task = await db.get(BackgroundTask, task_id)
        resumed = await db.get(SessionReplyWorkItem, work.id)
        assert task is not None and resumed is not None
        assert await route_terminal_auto_watch_reply(db, task)
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (resumed.id, resume_worker)
        assert await prepare_terminal_auto_watch_resume(db, resumed, resume_worker)
        await db.refresh(resumed)
        assert resumed.status is SessionReplyWorkStatus.RUNNING
        assert resumed.locked_by == resume_worker
        checkpoint = await session_reply_work_item_crud.get_checkpoint(db, resumed.id)
        assert checkpoint is not None and checkpoint["pending_resume_message_ids"] == [marker_id]
        tasks = list((await db.execute(select(BackgroundTask).where(BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME))).scalars().all())
        markers = list((await db.execute(select(Message).where(Message.type == MessageType.BACKGROUND_TASK_RESULT))).scalars().all())
        works = list((await db.execute(select(SessionReplyWorkItem))).scalars().all())
        assert [item.id for item in tasks] == [task_id]
        assert [item.id for item in markers] == [marker_id]
        assert [item.id for item in works] == [work.id]
        assert task.extra["terminal_watch_deliveries"][str(work.id)]["consumed"] is True
        assert await session_reply_work_item_crud.mark_terminal(
            db,
            work_id=resumed.id,
            worker_id=resume_worker,
            status=SessionReplyWorkStatus.SUCCEEDED,
            event_sent=True,
        )
        assert await route_terminal_auto_watch_reply(db, task)
        await db.refresh(resumed)
        assert resumed.status is SessionReplyWorkStatus.SUCCEEDED
        assert resumed.locked_by is None and resumed.lock_until is None


@pytest.mark.asyncio
@pytest.mark.parametrize("persist_fails", [False, True])
@pytest.mark.parametrize("retained_output", [False, True])
async def test_terminal_lost_snapshot_and_error_result_commit_atomically(monkeypatch, persist_fails: bool, retained_output: bool):
    monkeypatch.setattr(session_runtime_core_module, "AsyncSessionLocal", AsyncSessionLocal)
    monkeypatch.setattr(session_runtime_state_module, "AsyncSessionLocal", AsyncSessionLocal)
    worker_id = "atomic-terminal-worker"
    terminal_id = "a" * 32
    failure_reason = t(ERR_TERMINAL_WORKER_STOPPED)

    async with AsyncSessionLocal() as db:
        await terminal_session_manager.create_session(
            db,
            uid="recovery-user",
            session_id="recovery-session",
            profile_id=1,
            original_tool_call_id="atomic-terminal-call",
            audit_record_id=None,
            audit_execution_record_id=None,
            command="python -i",
            working_directory="temp/recovery-user",
            allowed_actions=ALL_TERMINAL_ACTIONS,
            terminal_session_id=terminal_id,
        )
        claimed = await terminal_session_crud.claim_next_starting(db, worker_id, 60)

    assert claimed is not None
    assert claimed.terminal_session_id == terminal_id
    assert claimed.status is TerminalSessionStatus.STARTING
    assert claimed.locked_by == worker_id
    assert claimed.lock_until is not None
    lock_until = claimed.lock_until
    runtime = _TerminalSessionRuntime(claimed, worker_id)
    output = "终端输出\r\nsecond line\r\n"
    encoded_output = output.encode("utf-8")
    expected_output = ""
    expected_next_offset = 0
    persist_function_name = "persist_terminal_loss"
    persist_function = terminal_watch_coordinator_module.persist_terminal_loss
    if retained_output:
        runtime._driver = _buffered_runtime_driver(encoded_output)
        expected_output = output
        expected_next_offset = len(encoded_output)
        persist_function_name = "persist_terminal_completion"
        persist_function = terminal_watch_coordinator_module.persist_terminal_completion
    output_buffer = runtime._get_output_buffer()

    if persist_fails:

        async def _interrupt_before_commit(*args, **kwargs):
            task = await persist_function(*args, **kwargs)
            assert task is not None and task.status is BackgroundTaskStatus.SUCCEEDED
            raise RuntimeError("interrupted before commit")

        monkeypatch.setattr(terminal_watch_coordinator_module, persist_function_name, _interrupt_before_commit)
        with pytest.raises(RuntimeError, match="interrupted before commit"):
            await runtime._update_runtime_snapshot(TerminalSessionStatus.LOST, output_buffer=output_buffer, failure_reason=failure_reason)

        async with AsyncSessionLocal() as db:
            stored = await terminal_session_crud.get(db, terminal_id)
            tasks = list((await db.execute(select(BackgroundTask).where(BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME))).scalars().all())
            assert stored is not None
            assert stored.status is TerminalSessionStatus.STARTING
            assert stored.failure_reason is None and stored.exit_code is None
            assert stored.oldest_output_offset == 0 and stored.next_output_offset == 0
            assert stored.locked_by == worker_id and stored.lock_until == lock_until
            assert tasks == []
        return

    await runtime._update_runtime_snapshot(TerminalSessionStatus.LOST, output_buffer=output_buffer, failure_reason=failure_reason)

    async with AsyncSessionLocal() as db:
        stored = await terminal_session_crud.get(db, terminal_id)
        tasks = list((await db.execute(select(BackgroundTask).where(BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME))).scalars().all())
        assert stored is not None
        assert stored.status is TerminalSessionStatus.LOST
        assert stored.failure_reason == failure_reason and stored.exit_code is None
        assert stored.next_output_offset == expected_next_offset
        assert stored.locked_by == worker_id and stored.lock_until == lock_until
        assert len(tasks) == 1
        task = tasks[0]
        assert task.status is BackgroundTaskStatus.SUCCEEDED
        content = task.result["content"]
        assert content["terminal_session_id"] == terminal_id
        assert content["event"] == "terminal_error"
        assert content["session_status"] == TerminalSessionStatus.LOST.value
        assert content["command_outcome"] == "unknown"
        assert content["exit_code"] is None
        assert content["failure_reason"] == failure_reason
        assert content["output"] == expected_output
        assert content["next_offset"] == expected_next_offset
        assert content["latest_offset"] == expected_next_offset
        task_id = task.id

    await runtime._update_runtime_snapshot(TerminalSessionStatus.LOST, output_buffer=output_buffer, failure_reason=failure_reason)

    async with AsyncSessionLocal() as db:
        tasks = list((await db.execute(select(BackgroundTask).where(BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME))).scalars().all())
        assert [task.id for task in tasks] == [task_id]


@pytest.mark.asyncio
async def test_terminal_lost_snapshot_persists_manual_subscription_output_ranges(monkeypatch):
    monkeypatch.setattr(session_runtime_core_module, "AsyncSessionLocal", AsyncSessionLocal)
    monkeypatch.setattr(session_runtime_state_module, "AsyncSessionLocal", AsyncSessionLocal)
    worker_id = "manual-watch-terminal-worker"
    terminal_id = "m" * 32
    failure_reason = "fixed terminal runtime failure"
    output = b"old|alpha|beta\r\n"

    async with AsyncSessionLocal() as db:
        await terminal_session_manager.create_session(
            db,
            uid="recovery-user",
            session_id="recovery-session",
            profile_id=1,
            original_tool_call_id="manual-watch-terminal-call",
            audit_record_id=None,
            audit_execution_record_id=None,
            command="python -i",
            working_directory="temp/recovery-user",
            allowed_actions=ALL_TERMINAL_ACTIONS,
            terminal_session_id=terminal_id,
        )
        claimed = await terminal_session_crud.claim_next_starting(db, worker_id, 60)
        assert claimed is not None
        assert claimed.terminal_session_id == terminal_id

        main_watch = await create_terminal_auto_watch(
            db,
            uid="recovery-user",
            session_id="recovery-session",
            profile_id=1,
            terminal_session_id=terminal_id,
            after_offset=0,
            condition="process_exit",
        )
        assert main_watch is not None

        subscription_a = await create_terminal_watch_subscription(
            db,
            uid="recovery-user",
            session_id="recovery-session",
            profile_id=1,
            tool_call_id="manual-watch-subscription-a",
            arguments={"terminal_session_id": terminal_id, "after_offset": 4, "max_bytes": 4, "condition": "process_exit"},
            extra={},
        )
        subscription_b = await create_terminal_watch_subscription(
            db,
            uid="recovery-user",
            session_id="recovery-session",
            profile_id=1,
            tool_call_id="manual-watch-subscription-b",
            arguments={"terminal_session_id": terminal_id, "after_offset": 10, "max_bytes": 16, "condition": "process_exit"},
            extra={},
        )
        assert subscription_a is not None
        assert subscription_b is not None

    runtime = _TerminalSessionRuntime(claimed, worker_id)
    runtime._driver = _buffered_runtime_driver(output)
    await runtime._update_runtime_snapshot(
        TerminalSessionStatus.LOST,
        output_buffer=runtime._get_output_buffer(),
        failure_reason=failure_reason,
    )

    async with AsyncSessionLocal() as db:
        stored = await terminal_session_crud.get(db, terminal_id)
        tasks = list((await db.execute(select(BackgroundTask).where(BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME))).scalars().all())
        assert stored is not None
        assert stored.status is TerminalSessionStatus.LOST
        assert stored.exit_code is None
        assert stored.failure_reason == failure_reason
        assert len(tasks) == 3
        assert all(task.status is BackgroundTaskStatus.SUCCEEDED for task in tasks)

        main_task = next(task for task in tasks if task.extra.get("auto_terminal_watch") is True)
        subscriptions = {task.arguments["after_offset"]: task for task in tasks if task.extra.get("terminal_watch_subscription") is True}
        assert set(subscriptions) == {4, 10}

        main_content = main_task.result["content"]
        assert main_content["event"] == "terminal_error"
        assert main_content["session_status"] == TerminalSessionStatus.LOST.value
        assert main_content["exit_code"] is None
        assert main_content["command_outcome"] == "unknown"
        assert main_content["failure_reason"] == failure_reason
        assert main_content["output"] == output.decode()
        assert main_content["start_offset"] == 0
        assert main_content["next_offset"] == 16
        assert main_content["latest_offset"] == 16
        assert main_content["output_truncated"] is False

        content_a = subscriptions[4].result["content"]
        assert content_a["event"] == "terminal_error"
        assert content_a["session_status"] == TerminalSessionStatus.LOST.value
        assert content_a["exit_code"] is None
        assert content_a["command_outcome"] == "unknown"
        assert content_a["failure_reason"] == failure_reason
        assert content_a["output"] == "ta\r\n"
        assert content_a["start_offset"] == 12
        assert content_a["next_offset"] == 16
        assert content_a["latest_offset"] == 16
        assert content_a["after_offset"] == 4
        assert content_a["output_truncated"] is True
        assert content_a["matched"] is False

        content_b = subscriptions[10].result["content"]
        assert content_b["event"] == "terminal_error"
        assert content_b["session_status"] == TerminalSessionStatus.LOST.value
        assert content_b["exit_code"] is None
        assert content_b["command_outcome"] == "unknown"
        assert content_b["failure_reason"] == failure_reason
        assert content_b["output"] == "beta\r\n"
        assert content_b["start_offset"] == 10
        assert content_b["next_offset"] == 16
        assert content_b["latest_offset"] == 16
        assert content_b["after_offset"] == 10
        assert content_b["output_truncated"] is False
        assert content_b["matched"] is False
        first_task_ids = {task.id for task in tasks}
        first_results = {task.id: task.result for task in tasks}

    await runtime._update_runtime_snapshot(
        TerminalSessionStatus.LOST,
        output_buffer=runtime._get_output_buffer(),
        failure_reason=failure_reason,
    )

    async with AsyncSessionLocal() as db:
        repeated_tasks = list((await db.execute(select(BackgroundTask).where(BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME))).scalars().all())
        assert len(repeated_tasks) == 3
        assert {task.id for task in repeated_tasks} == first_task_ids
        assert {task.id: task.result for task in repeated_tasks} == first_results
