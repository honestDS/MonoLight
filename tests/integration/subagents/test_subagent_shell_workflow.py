import asyncio
import contextlib
import json
import os
import secrets
import shlex
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import psutil
import pytest
from sqlalchemy import func, select

import app.core.background_tasks.runner as runner_module
from app.core.background_tasks.terminal_watch_coordinator import complete_terminal_watch_round, create_terminal_watch_subscription, persist_terminal_completion
from app.core.background_tasks.terminal_watch_reply import route_terminal_auto_watch_reply
from app.core.constants import AGENT_WORK_TOOL_NAME, ERR_SUBAGENT_CANCELLED, ERR_TERMINAL_COMMAND_FAILED, ERR_TOOL_COMMAND_TIMEOUT, FILE_TOOL_NAME, SESSION_REPLY_WORK_CLAIM_INFO_KEY, SHELL_TOOL_NAME, TERMINAL_TOOL_NAME, TERMINAL_WATCH_TOOL_NAME
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.terminal_watch import get_terminal_watch_deliveries
from app.core.crud.task.background import background_task_crud
from app.core.crud.terminal.session import terminal_session_crud
from app.core.exceptions import ServerException
from app.core.i18n import t
from app.core.notifications.client import NotificationClient
from app.core.notifications.config import NotificationConfig
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.runtime import NotificationRuntime
from app.core.notifications.server import NotificationServer
from app.core.paths import get_user_temp_dir
from app.core.session.notifier import SessionNotifier
from app.core.session_reply_queue.child_lifecycle import finish_child_work
from app.core.terminal.audit_lifecycle import cleanup_terminal_session
from app.core.terminal.manager import terminal_session_manager
from app.core.terminal.recovery import capture_terminal_process_identity, cleanup_terminal_process_identity
from app.core.terminal.schemas import TerminalAction, TerminalSessionStatus
from app.core.tools.shell import ShellExecutor
from app.core.tools.terminal_watch import ensure_terminal_auto_watch
from app.models.audit import AuditExecutionRecord, AuditExecutionStatus, AuditRecord, AuditRecordStatus, AuditToolConclusion, AuditToolDetail
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.message import InternalMessage, InternalToolCall, Message, MessageRole, MessageType
from app.models.profile import Profile, ProfileConfig
from app.models.session_event import SessionEvent
from app.models.session_reply_work_item import SessionReplySourceType, SessionReplyWorkCategory, SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from app.models.subagent import Subagent, SubagentBoardPost, SubagentToolCall, SubagentWork
from app.models.terminal_session import TerminalSession
from tests.integration.subagents.terminal_watch_test_support import _run_shell_until_read_wait

_PROCESS_WAIT_TIMEOUT = 30.0


async def _child_for_parent(db, parent_work_id: int) -> SessionReplyWorkItem:
    return (
        (
            await db.execute(
                select(SessionReplyWorkItem).where(
                    SessionReplyWorkItem.work_type == SessionReplyWorkType.AGENT_WORK,
                    SessionReplyWorkItem.source_type == SessionReplySourceType.PARENT_WORK,
                    SessionReplyWorkItem.source_id == str(parent_work_id),
                )
            )
        )
        .scalars()
        .one()
    )


def _process_is_running(pid: int, create_time: float | None) -> bool:
    try:
        process = psutil.Process(pid)
        if create_time is not None and process.create_time() != create_time:
            return False
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.AccessDenied:
        return True
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False


async def _wait_for_process_exit(pid: int, create_time: float | None, timeout: float = _PROCESS_WAIT_TIMEOUT) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while _process_is_running(pid, create_time):
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(f"timed out waiting for process {pid} to exit")
        await asyncio.sleep(0.05)


@contextlib.asynccontextmanager
async def _background_control_notifications(factory):
    server_config = NotificationConfig(host="127.0.0.1", port=0, token=secrets.token_hex(32))
    async with NotificationServer(server_config) as server:
        host, port = server.address
        client_config = NotificationConfig(host=host, port=port, token=server_config.token)
        runtime = NotificationRuntime(
            NotificationClient(client_config, "subagent-shell-cancel-test"),
            bind=factory.kw["bind"].sync_engine,
        )
        inbox = runtime.subscribe((NotificationTopic.BACKGROUND_TASK,))
        async with runtime:
            await asyncio.wait_for(runtime.wait_ready(), timeout=_PROCESS_WAIT_TIMEOUT)
            yield inbox


def _python_command(*arguments: Path) -> str:
    argv = [sys.executable, *(str(argument) for argument in arguments)]
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def _read_process_identities(path: Path) -> dict[str, tuple[int, float]]:
    payload = json.loads(path.read_text(encoding="ascii"))
    if not isinstance(payload, dict):
        raise ValueError("process identity marker must contain an object")
    identities: dict[str, tuple[int, float]] = {}
    for name in ("script", "descendant"):
        identity = payload.get(name)
        if not isinstance(identity, dict):
            raise ValueError(f"missing process identity for {name}")
        pid = identity.get("pid")
        create_time = identity.get("create_time")
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            raise ValueError(f"invalid pid for {name}")
        if not isinstance(create_time, (int, float)) or isinstance(create_time, bool):
            raise ValueError(f"invalid create time for {name}")
        identities[name] = (pid, float(create_time))
    return identities


async def _wait_for_process_identities(path: Path, timeout: float = _PROCESS_WAIT_TIMEOUT) -> dict[str, tuple[int, float]]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    last_error: FileNotFoundError | PermissionError | None = None
    while True:
        try:
            return _read_process_identities(path)
        except (FileNotFoundError, PermissionError) as error:
            last_error = error
        if loop.time() >= deadline:
            raise AssertionError(f"timed out waiting for process identities at {path}") from last_error
        await asyncio.sleep(0.05)


@pytest.mark.parametrize(
    "error_type",
    [FileNotFoundError, PermissionError],
    ids=["file-not-found", "permission-denied"],
)
@pytest.mark.asyncio
async def test_wait_for_process_identities_retries_initial_transient_read_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[OSError],
) -> None:
    identity_path = tmp_path / "process-identities.json"
    identity_path.write_text(
        json.dumps(
            {
                "script": {"pid": 101, "create_time": 100.5},
                "descendant": {"pid": 202, "create_time": 200.5},
            }
        ),
        encoding="ascii",
    )
    expected = {"script": (101, 100.5), "descendant": (202, 200.5)}
    original_reader = _read_process_identities
    first_read = True

    def _read_with_initial_error(target: Path) -> dict[str, tuple[int, float]]:
        nonlocal first_read
        if first_read:
            first_read = False
            raise error_type("temporary process identity read failure")
        return original_reader(target)

    monkeypatch.setattr(sys.modules[__name__], "_read_process_identities", _read_with_initial_error)

    result = await asyncio.wait_for(_wait_for_process_identities(identity_path), timeout=_PROCESS_WAIT_TIMEOUT)

    assert result == expected


@pytest.mark.parametrize(
    ("content", "error_type"),
    [
        ("{", json.JSONDecodeError),
        (
            json.dumps(
                {
                    "script": {"pid": 101, "create_time": 100.5},
                    "descendant": {"pid": True, "create_time": 200.5},
                }
            ),
            ValueError,
        ),
    ],
    ids=["invalid-json", "invalid-pid-field"],
)
@pytest.mark.asyncio
async def test_wait_for_process_identities_propagates_invalid_content(
    tmp_path: Path,
    content: str,
    error_type: type[Exception],
) -> None:
    identity_path = tmp_path / "process-identities.json"
    identity_path.write_text(content, encoding="ascii")

    with pytest.raises(error_type):
        await asyncio.wait_for(_wait_for_process_identities(identity_path), timeout=_PROCESS_WAIT_TIMEOUT)


@pytest.mark.asyncio
async def test_wait_for_process_identities_timeout_preserves_permission_error_cause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity_path = tmp_path / "process-identities.json"
    permission_error = PermissionError(13, "persistent process identity permission failure")

    def _raise_permission_error(_target: Path) -> dict[str, tuple[int, float]]:
        raise permission_error

    monkeypatch.setattr(sys.modules[__name__], "_read_process_identities", _raise_permission_error)

    with pytest.raises(AssertionError) as failure:
        await asyncio.wait_for(_wait_for_process_identities(identity_path, timeout=0), timeout=_PROCESS_WAIT_TIMEOUT)

    assert failure.value.__cause__ is permission_error


def _kill_process_identities(path: Path) -> None:
    try:
        identities = _read_process_identities(path)
    except (OSError, TypeError, ValueError, UnicodeError):
        return

    for name in ("descendant", "script"):
        pid, create_time = identities[name]
        if pid == os.getpid():
            continue
        try:
            process = psutil.Process(pid)
            if process.create_time() != create_time:
                continue
            process.kill()
            if process.create_time() == create_time:
                process.wait(timeout=_PROCESS_WAIT_TIMEOUT)
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.TimeoutExpired, psutil.ZombieProcess):
            continue


def _write_process_tree_command(tmp_path: Path, name: str) -> tuple[str, Path]:
    command_script = (tmp_path / f"{name}.py").resolve()
    descendant_script = (tmp_path / f"{name}-descendant.py").resolve()
    identity_path = (tmp_path / f"{name}.json").resolve()
    descendant_script.write_text(
        "import time\ntime.sleep(300)\n",
        encoding="utf-8",
    )
    command_script.write_text(
        "import json\n"
        "import os\n"
        "import subprocess\n"
        "import sys\n"
        "import time\n"
        "from pathlib import Path\n"
        "\n"
        "import psutil\n"
        "\n"
        "descendant = subprocess.Popen(\n"
        "    [sys.executable, sys.argv[1]],\n"
        ")\n"
        "marker_path = Path(sys.argv[2])\n"
        "identities = {\n"
        "    'script': {'pid': os.getpid(), 'create_time': psutil.Process().create_time()},\n"
        "    'descendant': {'pid': descendant.pid, 'create_time': psutil.Process(descendant.pid).create_time()},\n"
        "}\n"
        "temporary_path = marker_path.with_name(f'{marker_path.name}.{os.getpid()}.tmp')\n"
        "temporary_path.write_text(json.dumps(identities), encoding='ascii')\n"
        "os.replace(temporary_path, marker_path)\n"
        "time.sleep(300)\n",
        encoding="utf-8",
    )
    return _python_command(command_script, descendant_script, identity_path), identity_path


async def _seed_cancel_round(runtime, tmp_path: Path, case: str) -> tuple[int, int, int, str, int, int, str, str]:
    child_instruction = "Run the assigned shell command and return only a concise verified summary."
    sibling_instruction = "Remain queued as an independent sibling task."
    async with runtime.factory() as db:
        profile = await db.get(Profile, runtime.profile.id)
        assert profile is not None
        configs = deepcopy(profile.configs)
        configs["tool"]["enabled_tools"] = list(dict.fromkeys([*configs["tool"]["enabled_tools"], AGENT_WORK_TOOL_NAME, SHELL_TOOL_NAME, TERMINAL_TOOL_NAME, TERMINAL_WATCH_TOOL_NAME]))
        profile.configs = configs
        await db.commit()

    runtime.outputs.extend(
        [
            InternalMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=[
                    InternalToolCall(id=f"cancel-create-a-{case}", name=AGENT_WORK_TOOL_NAME, arguments={"operation": "create", "name": "cancel-child-a", "message": child_instruction}),
                    InternalToolCall(id=f"cancel-create-b-{case}", name=AGENT_WORK_TOOL_NAME, arguments={"operation": "create", "name": "cancel-child-b", "message": sibling_instruction}),
                ],
            ),
        ]
    )
    accepted = await runtime.client.post(
        "/api/v1/chat/completions",
        json={
            "session_id": runtime.session_id,
            "request_id": f"subagent-shell-cancel-create-{case}",
            "message": "Create child A and sibling child B, then wait for their results.",
        },
    )
    assert accepted.status_code == 200
    parent_work_id = accepted.json()["data"]["work_id"]
    parent_done = await runtime.run_next(independent_only=False)
    assert parent_done is not None and parent_done.id == parent_work_id and parent_done.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK

    async with runtime.factory() as db:
        children = (
            (
                await db.execute(
                    select(SessionReplyWorkItem)
                    .where(
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.AGENT_WORK,
                        SessionReplyWorkItem.source_type == SessionReplySourceType.PARENT_WORK,
                        SessionReplyWorkItem.source_id == str(parent_work_id),
                    )
                    .order_by(SessionReplyWorkItem.id)
                )
            )
            .scalars()
            .all()
        )
        assert len(children) == 2
        children_by_name = {}
        for child_work in children:
            assert child_work.id is not None and child_work.subagent_id is not None
            subagent = await db.get(Subagent, child_work.subagent_id)
            assert subagent is not None
            children_by_name[subagent.name] = (child_work, subagent)
        assert set(children_by_name) == {"cancel-child-a", "cancel-child-b"}
        child, child_subagent = children_by_name["cancel-child-a"]
        sibling, sibling_subagent = children_by_name["cancel-child-b"]
        assert child.id is not None and sibling.id is not None
        assert child.subagent_id == child_subagent.id
        assert sibling.subagent_id == sibling_subagent.id
        assert sibling.status == SessionReplyWorkStatus.READY_FOR_LLM
        sibling.available_at += 300
        parent_task = BackgroundTask(
            uid=runtime.uid,
            session_id=runtime.session_id,
            profile_id=runtime.profile.id,
            tool_call_id=f"parent-resource-{case}",
            tool_name=SHELL_TOOL_NAME,
            arguments={"command": "parent-resource", "execution_mode": "non_interactive"},
            auto_reply=False,
            extra={"origin_work_id": parent_work_id, "scope": "parent"},
        )
        sibling_task = BackgroundTask(
            uid=runtime.uid,
            session_id=runtime.session_id,
            profile_id=runtime.profile.id,
            tool_call_id=f"sibling-resource-{case}",
            tool_name=SHELL_TOOL_NAME,
            arguments={"command": "sibling-resource", "execution_mode": "non_interactive"},
            auto_reply=False,
            extra={"origin_work_id": sibling.id, "scope": "sibling"},
        )
        parent_terminal_id = f"parent-terminal-{case}".ljust(32, "p")
        sibling_terminal_id = f"sibling-terminal-{case}".ljust(32, "s")
        db.add_all(
            [
                parent_task,
                sibling_task,
                TerminalSession(
                    terminal_session_id=parent_terminal_id,
                    uid=runtime.uid,
                    session_id=runtime.session_id,
                    original_tool_call_id=f"parent-terminal-call-{case}",
                    profile_id=runtime.profile.id,
                    command="parent terminal command",
                    working_directory=str(tmp_path),
                    status=TerminalSessionStatus.STARTING,
                    allowed_actions=[action.value for action in TerminalAction],
                ),
                TerminalSession(
                    terminal_session_id=sibling_terminal_id,
                    uid=runtime.uid,
                    session_id=runtime.session_id,
                    original_tool_call_id=f"sibling-terminal-call-{case}",
                    profile_id=runtime.profile.id,
                    command="sibling terminal command",
                    working_directory=str(tmp_path),
                    status=TerminalSessionStatus.STARTING,
                    allowed_actions=[action.value for action in TerminalAction],
                ),
            ]
        )
        await db.commit()
        assert parent_task.id is not None and sibling_task.id is not None
        return parent_work_id, child.id, sibling.id, child_subagent.id, parent_task.id, sibling_task.id, parent_terminal_id, sibling_terminal_id


@pytest.mark.parametrize("execution_mode", ["non_interactive", "interactive"], ids=["non-interactive", "interactive"])
@pytest.mark.asyncio
async def test_subagent_shell_workflow_executes_recovers_and_reports_to_parent(image_chat_runtime, execution_mode: str) -> None:
    output_marker = f"SUBAGENT_SHELL_OUTPUT_{execution_mode.upper()}_A92C"
    child_summary = f"SUBAGENT_CHILD_SUMMARY_{execution_mode.upper()}_D64E"
    parent_summary = f"PARENT_FINAL_SUMMARY_{execution_mode.upper()}_B18A"
    command = f"echo {output_marker}"
    child_instruction = "Run one harmless echo command and return a concise summary of the verified result."

    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        async with runtime.factory() as db:
            profile = await db.get(Profile, runtime.profile.id)
            assert profile is not None
            configs = deepcopy(profile.configs)
            configs["tool"]["enabled_tools"] = list(
                dict.fromkeys(
                    [
                        *configs["tool"]["enabled_tools"],
                        AGENT_WORK_TOOL_NAME,
                        SHELL_TOOL_NAME,
                    ]
                )
            )
            profile.configs = configs
            await db.commit()

        create_call = InternalToolCall(
            id=f"parent-create-{execution_mode}",
            name=AGENT_WORK_TOOL_NAME,
            arguments={
                "operation": "create",
                "name": f"Shell workflow {execution_mode}",
                "message": child_instruction,
            },
        )
        runtime.outputs.extend(
            [
                InternalMessage(role=MessageRole.ASSISTANT, tool_calls=[create_call]),
            ]
        )
        accepted = await runtime.client.post(
            "/api/v1/chat/completions",
            json={
                "session_id": runtime.session_id,
                "request_id": f"subagent-shell-workflow-{execution_mode}",
                "message": f"Create the independent shell task for {execution_mode}.",
            },
        )
        assert accepted.status_code == 200
        accepted_data = accepted.json()["data"]
        assert accepted_data["submission_status"] == "accepted"
        parent_work_id = accepted_data["work_id"]

        parent_submitted = await runtime.run_next(independent_only=False)
        assert parent_submitted is not None
        assert parent_submitted.id == parent_work_id
        assert parent_submitted.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK

        async with runtime.factory() as db:
            child = await _child_for_parent(db, parent_work_id)
            assert child.id is not None
            child_work_id = child.id
            assert child.subagent_id is not None
            parent_call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
            assert parent_call.child_work_id == child_work_id

        child_shell_call = InternalToolCall(
            id=f"child-shell-{execution_mode}",
            name=SHELL_TOOL_NAME,
            arguments={"command": command, "execution_mode": execution_mode},
        )
        child_initial = await _run_shell_until_read_wait(runtime, child_shell_call, child_work_id)
        assert child_initial is not None
        assert child_initial.id == child_work_id
        assert child_initial.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK

        if execution_mode == "non_interactive":
            async with runtime.factory() as db:
                shell_tasks = list(
                    (
                        await db.execute(
                            select(BackgroundTask)
                            .where(
                                BackgroundTask.session_id == runtime.session_id,
                                BackgroundTask.tool_name == SHELL_TOOL_NAME,
                            )
                            .order_by(BackgroundTask.id)
                        )
                    )
                    .scalars()
                    .all()
                )
                shell_call_messages = list(
                    (
                        await db.execute(
                            select(Message).where(
                                Message.work_id == child_work_id,
                                Message.type == MessageType.TOOL_CALL,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
            assert len(shell_tasks) == 1
            shell_task = shell_tasks[0]
            assert shell_task.id is not None
            assert shell_task.status == BackgroundTaskStatus.PENDING
            persisted_shell_calls = [tool_call for message in shell_call_messages for tool_call in (InternalMessage.model_validate_json(message.content or "{}").tool_calls or []) if tool_call.name == SHELL_TOOL_NAME and tool_call.arguments == child_shell_call.arguments]
            assert len(persisted_shell_calls) == 1
            assert shell_task.tool_call_id == persisted_shell_calls[0].id
            assert shell_task.extra["origin_work_id"] == child_work_id

            await runner_module.run_background_task(shell_task.id, worker_id=f"subagent-shell-{execution_mode}")

            async with runtime.factory() as db:
                completed_task = await db.get(BackgroundTask, shell_task.id)
                resumed_child = await db.get(SessionReplyWorkItem, child_work_id)
            assert completed_task is not None
            assert completed_task.status == BackgroundTaskStatus.SUCCEEDED
            assert completed_task.result is not None
            assert output_marker in completed_task.result["content"]["stdout"]
            assert resumed_child is not None
            assert resumed_child.status == SessionReplyWorkStatus.READY_FOR_LLM

            child_resume_start = len(runtime.provider_payloads)
            runtime.outputs.append(InternalMessage(role=MessageRole.ASSISTANT, content=child_summary))
            child_done = await runtime.run_next(independent_only=True)
            assert child_done is not None
            assert child_done.id == child_work_id
            assert child_done.status == SessionReplyWorkStatus.SUCCEEDED
            child_resume_dump = json.dumps(runtime.provider_payloads[child_resume_start:], ensure_ascii=False)
            assert output_marker in child_resume_dump
        else:
            async with runtime.factory() as db:
                auto_tasks = list(
                    (
                        await db.execute(
                            select(BackgroundTask)
                            .where(
                                BackgroundTask.session_id == runtime.session_id,
                                BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                                BackgroundTask.extra["auto_terminal_watch"].as_boolean().is_(True),
                            )
                            .order_by(BackgroundTask.id)
                        )
                    )
                    .scalars()
                    .all()
                )
                assert len(auto_tasks) == 1
                auto_task = auto_tasks[0]
                assert auto_task.id is not None
                assert auto_task.status == BackgroundTaskStatus.PENDING
                assert auto_task.extra["origin_work_id"] == child_work_id
                terminal_session_id = auto_task.extra["terminal_session_id"]
                terminal_session = await db.get(TerminalSession, terminal_session_id)
                assert terminal_session is not None
                assert terminal_session.command == command
                terminal_output = f"{output_marker}\n"
                terminal_output_size = len(terminal_output.encode("utf-8"))
                terminal_session.status = TerminalSessionStatus.EXITED
                terminal_session.exit_code = 0
                terminal_session.failure_reason = None
                terminal_session.oldest_output_offset = 0
                terminal_session.next_output_offset = terminal_output_size
                terminal_session.oldest_output_sequence = 1
                terminal_session.next_output_sequence = 2
                db.add(terminal_session)
                await db.commit()

                worker_id = f"subagent-terminal-watch-{execution_mode}"
                claimed_auto = await background_task_crud.try_claim(
                    db,
                    task_id=auto_task.id,
                    worker_id=worker_id,
                    lease_seconds=300,
                )
                assert claimed_auto is not None
                assert await complete_terminal_watch_round(
                    db,
                    task=claimed_auto,
                    worker_id=worker_id,
                    content={
                        "terminal_session_id": terminal_session_id,
                        "event": "process_exit",
                        "after_offset": 0,
                        "session_status": TerminalSessionStatus.EXITED.value,
                        "exit_code": 0,
                        "failure_reason": None,
                        "output": terminal_output,
                        "start_offset": 0,
                        "next_offset": terminal_output_size,
                        "latest_offset": terminal_output_size,
                        "output_truncated": False,
                        "eof": True,
                        "condition": "process_exit",
                        "matched": True,
                    },
                )
                await db.refresh(claimed_auto)
                assert await route_terminal_auto_watch_reply(db, claimed_auto)

            async with runtime.factory() as db:
                resumed_child = await db.get(SessionReplyWorkItem, child_work_id)
                completed_auto = await db.get(BackgroundTask, auto_task.id)
            assert resumed_child is not None
            assert resumed_child.status == SessionReplyWorkStatus.READY_FOR_LLM
            assert completed_auto is not None
            assert completed_auto.status == BackgroundTaskStatus.SUCCEEDED

            terminal_read_call = InternalToolCall(
                id=f"child-terminal-read-{execution_mode}",
                name=TERMINAL_TOOL_NAME,
                arguments={
                    "operation": "read",
                    "terminal_session_id": terminal_session_id,
                    "read_output": False,
                },
            )
            child_resume_start = len(runtime.provider_payloads)
            runtime.outputs.extend(
                [
                    InternalMessage(role=MessageRole.ASSISTANT, tool_calls=[terminal_read_call]),
                    InternalMessage(role=MessageRole.ASSISTANT, content=child_summary),
                ]
            )
            child_done = await runtime.run_next(independent_only=True)
            assert child_done is not None
            assert child_done.id == child_work_id
            assert child_done.status == SessionReplyWorkStatus.SUCCEEDED
            child_resume_dump = json.dumps(runtime.provider_payloads[child_resume_start:], ensure_ascii=False)
            assert output_marker in child_resume_dump
            assert terminal_session_id in child_resume_dump
            assert "output_buffer" in child_resume_dump
            assert TerminalSessionStatus.EXITED.value in child_resume_dump

        async with runtime.factory() as db:
            completed_child = await db.get(SessionReplyWorkItem, child_work_id)
            completed_parent_call = await db.get(SubagentToolCall, parent_call.id)
            assert completed_child is not None
            assert completed_child.status == SessionReplyWorkStatus.SUCCEEDED
            assert completed_parent_call is not None
            assert completed_parent_call.delivered is True

        parent_resume_start = len(runtime.provider_payloads)
        runtime.outputs.append(InternalMessage(role=MessageRole.ASSISTANT, content=parent_summary))
        parent_done = await runtime.run_next(independent_only=False)
        assert parent_done is not None
        assert parent_done.id == parent_work_id
        assert parent_done.status == SessionReplyWorkStatus.SUCCEEDED
        parent_resume_dump = json.dumps(runtime.provider_payloads[parent_resume_start:], ensure_ascii=False)
        assert child_summary in parent_resume_dump
        assert command not in parent_resume_dump
        assert output_marker not in parent_resume_dump


@pytest.mark.asyncio
async def test_shell_timeout_cleans_process_tree(tmp_path: Path) -> None:
    timeout = 3.0
    command, identity_path = _write_process_tree_command(tmp_path, "timeout")
    executor = ShellExecutor(project_root=str(tmp_path), uid="shell-timeout", working_directory=tmp_path)
    executor.set_config(ProfileConfig.model_validate({"tool": {"tool_timeout": timeout}}))
    execute_task: asyncio.Task[str] | None = None

    try:
        execute_task = asyncio.create_task(executor.execute(command=command, execution_mode="non_interactive"))
        process_identities = await _wait_for_process_identities(identity_path)
        for process_pid, process_create_time in process_identities.values():
            assert _process_is_running(process_pid, process_create_time)

        result = json.loads(await asyncio.wait_for(execute_task, timeout=_PROCESS_WAIT_TIMEOUT))
        assert result["error"] == t(ERR_TOOL_COMMAND_TIMEOUT, timeout=timeout)
        assert result["system_info"]
        assert "exit_code" not in result
        for process_pid, process_create_time in process_identities.values():
            await _wait_for_process_exit(process_pid, process_create_time)
    finally:
        if execute_task is not None and not execute_task.done():
            execute_task.cancel()
        if execute_task is not None:
            with contextlib.suppress(BaseException):
                await execute_task
        await asyncio.to_thread(_kill_process_identities, identity_path)


@pytest.mark.parametrize(
    "case",
    ["non_interactive_pending", "non_interactive_running", "interactive_starting"],
    ids=["non-interactive-pending", "non-interactive-running", "interactive-starting"],
)
@pytest.mark.asyncio
async def test_subagent_shell_cancel_cleans_only_current_round_resources(
    image_chat_runtime,
    tmp_path: Path,
    case: str,
) -> None:
    execution_mode = "interactive" if case == "interactive_starting" else "non_interactive"
    running = case == "non_interactive_running"
    command, identity_path = _write_process_tree_command(tmp_path, f"cancel-{case}")
    cancel_final = f"parent final after cancelling {case}"
    runner_task: asyncio.Task | None = None
    process_identities: dict[str, tuple[int, float]] | None = None

    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime, _background_control_notifications(runtime.factory) as control_inbox:
        try:
            (
                parent_work_id,
                child_work_id,
                sibling_work_id,
                child_subagent_id,
                parent_task_id,
                sibling_task_id,
                parent_terminal_id,
                sibling_terminal_id,
            ) = await _seed_cancel_round(runtime, tmp_path, case)

            shell_call = InternalToolCall(
                id=f"cancel-shell-{case}",
                name=SHELL_TOOL_NAME,
                arguments={"command": command, "execution_mode": execution_mode},
            )
            child_waiting = await _run_shell_until_read_wait(runtime, shell_call, child_work_id)
            assert child_waiting is not None
            assert child_waiting.id == child_work_id
            assert child_waiting.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK

            async with runtime.factory() as db:
                tasks = (await db.execute(select(BackgroundTask).where(BackgroundTask.session_id == runtime.session_id).order_by(BackgroundTask.id))).scalars().all()
                target_tasks = [task for task in tasks if isinstance(task.extra, dict) and task.extra.get("origin_work_id") == child_work_id]
                assert len(target_tasks) == 1
                target_task = target_tasks[0]
                assert target_task.id is not None
                target_task_id = target_task.id
                assert target_task.status == BackgroundTaskStatus.PENDING
                if execution_mode == "non_interactive":
                    assert target_task.tool_name == SHELL_TOOL_NAME
                    assert target_task.arguments == shell_call.arguments
                else:
                    assert target_task.tool_name == TERMINAL_WATCH_TOOL_NAME
                    assert target_task.extra.get("auto_terminal_watch") is True
                    target_terminal_id = target_task.extra.get("terminal_session_id")
                    assert isinstance(target_terminal_id, str)
                    target_terminal = await db.get(TerminalSession, target_terminal_id)
                    assert target_terminal is not None
                    assert target_terminal.status == TerminalSessionStatus.STARTING
                    assert target_terminal.command == command

            if running:
                runner_task = asyncio.create_task(runner_module.run_background_task(target_task_id, worker_id=f"cancel-shell-{case}", control_inbox=control_inbox))
                process_identities = await _wait_for_process_identities(identity_path)
                for process_pid, process_create_time in process_identities.values():
                    assert _process_is_running(process_pid, process_create_time)
                async with runtime.factory() as db:
                    running_task = await db.get(BackgroundTask, target_task_id)
                    assert running_task is not None
                    assert running_task.status == BackgroundTaskStatus.RUNNING

            cancel_call = InternalToolCall(
                id=f"cancel-call-{case}",
                name=AGENT_WORK_TOOL_NAME,
                arguments={
                    "operation": "cancel",
                    "subagent_id": child_subagent_id,
                    "work_id": child_work_id,
                },
            )
            runtime.outputs.extend(
                [
                    InternalMessage(role=MessageRole.ASSISTANT, tool_calls=[cancel_call]),
                    InternalMessage(role=MessageRole.ASSISTANT, content=cancel_final),
                ]
            )
            cancel_accepted = await runtime.client.post(
                "/api/v1/chat/completions",
                json={
                    "session_id": runtime.session_id,
                    "request_id": f"subagent-shell-cancel-request-{case}",
                    "message": f"Cancel child {child_work_id} and finish the parent reply.",
                },
            )
            assert cancel_accepted.status_code == 200
            cancel_data = cancel_accepted.json()["data"]
            assert cancel_data["submission_status"] == "accepted"
            cancel_provider_start = len(runtime.provider_payloads)
            cancel_done = await runtime.run_next(independent_only=False)
            assert cancel_done is not None
            assert cancel_done.id == cancel_data["work_id"]
            assert cancel_done.status == SessionReplyWorkStatus.SUCCEEDED
            cancel_provider_dump = json.dumps(runtime.provider_payloads[cancel_provider_start:], ensure_ascii=False)
            assert t(ERR_SUBAGENT_CANCELLED) in cancel_provider_dump
            assert command not in cancel_provider_dump
            provider_count_after_cancel = len(runtime.provider_payloads)

            if running:
                assert runner_task is not None
                await asyncio.wait_for(runner_task, timeout=_PROCESS_WAIT_TIMEOUT)
                runner_task = None
                assert process_identities is not None
                for process_pid, process_create_time in process_identities.values():
                    await _wait_for_process_exit(process_pid, process_create_time)
            else:
                await runner_module.run_background_task(target_task_id, worker_id=f"cancel-after-{case}")
                assert not identity_path.exists()

            async with runtime.factory() as db:
                parent = await db.get(SessionReplyWorkItem, parent_work_id)
                cancelled_child = await db.get(SessionReplyWorkItem, child_work_id)
                unchanged_sibling = await db.get(SessionReplyWorkItem, sibling_work_id)
                round_row = await db.get(SubagentWork, child_work_id)
                cancelled_task = await db.get(BackgroundTask, target_task_id)
                unchanged_parent_task = await db.get(BackgroundTask, parent_task_id)
                unchanged_sibling_task = await db.get(BackgroundTask, sibling_task_id)
                stored_parent_terminal = await db.get(TerminalSession, parent_terminal_id)
                stored_sibling_terminal = await db.get(TerminalSession, sibling_terminal_id)
                assert parent is not None and parent.status == SessionReplyWorkStatus.READY_FOR_LLM
                assert cancelled_child is not None and cancelled_child.status == SessionReplyWorkStatus.CANCELLED
                assert unchanged_sibling is not None and unchanged_sibling.status == SessionReplyWorkStatus.READY_FOR_LLM
                assert round_row is not None and round_row.result is not None
                assert round_row.result["completed"] is True
                assert round_row.result["status"] == "cancelled"
                assert round_row.result["error"] == t(ERR_SUBAGENT_CANCELLED)
                assert cancelled_task is not None and cancelled_task.status == BackgroundTaskStatus.CANCELLED
                assert unchanged_parent_task is not None and unchanged_parent_task.status == BackgroundTaskStatus.PENDING
                assert unchanged_sibling_task is not None and unchanged_sibling_task.status == BackgroundTaskStatus.PENDING
                assert stored_parent_terminal is not None and stored_parent_terminal.status == TerminalSessionStatus.STARTING
                assert stored_sibling_terminal is not None and stored_sibling_terminal.status == TerminalSessionStatus.STARTING
                if execution_mode == "interactive":
                    assert await db.get(TerminalSession, target_terminal_id) is None
                    assert cancelled_task.extra.get("auto_terminal_watch") is True

                create_call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id, SubagentToolCall.child_work_id == child_work_id))).scalars().one()
                assert create_call.delivered is True
                assert create_call.tool_result_message_id is not None
                result_rows = (
                    (
                        await db.execute(
                            select(Message).where(
                                Message.uid == runtime.uid,
                                Message.session_id == runtime.session_id,
                                Message.profile_id == runtime.profile.id,
                                Message.work_id.is_(None),
                                Message.role == MessageRole.TOOL,
                                Message.type == MessageType.TOOL_RESULT,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                cancellation_rows = []
                for row in result_rows:
                    stored_message = InternalMessage.model_validate_json(row.content or "{}")
                    payload = json.loads(stored_message.content or "{}")
                    if stored_message.tool_call_id == create_call.tool_call_id:
                        cancellation_rows.append((row, stored_message, payload))
                assert len(cancellation_rows) == 1
                result_row, result_message, result_payload = cancellation_rows[0]
                assert result_row.id == create_call.tool_result_message_id
                assert result_message.tool_call_id == create_call.tool_call_id
                assert result_message.tool_execution_status == "succeeded"
                assert result_payload == {
                    "status": "queued",
                    "subagent_id": create_call.subagent_id,
                    "work_id": child_work_id,
                }
                assert command not in json.dumps(result_payload, ensure_ascii=False)

            assert len(runtime.provider_payloads) == provider_count_after_cancel
            if execution_mode == "interactive":
                assert not identity_path.exists()

            parent_provider_start = len(runtime.provider_payloads)
            parent_final = f"original parent resumed after cancelling {case}"
            runtime.outputs.append(InternalMessage(role=MessageRole.ASSISTANT, content=parent_final))
            parent_done = await runtime.run_next(independent_only=False)
            assert parent_done is not None
            assert parent_done.id == parent_work_id
            assert parent_done.status == SessionReplyWorkStatus.SUCCEEDED
            parent_provider_dump = json.dumps(runtime.provider_payloads[parent_provider_start:], ensure_ascii=False)
            assert t(ERR_SUBAGENT_CANCELLED) in parent_provider_dump
            assert command not in parent_provider_dump
            history_response = await runtime.client.get(
                "/api/v1/chat/sessions/history",
                params={"session_id": runtime.session_id, "size": 100},
            )
            assert history_response.status_code == 200
            history = history_response.json()["data"]
            assert any(item.get("content") == cancel_final for item in history)
            assert any(item.get("content") == parent_final for item in history)
            assert command not in json.dumps(history, ensure_ascii=False)
        finally:
            if runner_task is not None and not runner_task.done():
                runner_task.cancel()
            if runner_task is not None:
                with contextlib.suppress(BaseException):
                    await runner_task
            await asyncio.to_thread(_kill_process_identities, identity_path)


@pytest.mark.asyncio
async def test_subagent_shell_cancel_fails_when_interactive_identity_is_missing(image_chat_runtime, tmp_path: Path) -> None:
    case = "interactive_missing_identity"
    command = "interactive identity capture failure"
    expected_error = t(ERR_TERMINAL_COMMAND_FAILED, error="invalid process identity")

    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        (
            parent_work_id,
            child_work_id,
            _sibling_work_id,
            child_subagent_id,
            _parent_task_id,
            _sibling_task_id,
            _parent_terminal_id,
            _sibling_terminal_id,
        ) = await _seed_cancel_round(runtime, tmp_path, case)

        shell_call = InternalToolCall(
            id=f"cancel-shell-{case}",
            name=SHELL_TOOL_NAME,
            arguments={"command": command, "execution_mode": "interactive"},
        )
        child_waiting = await _run_shell_until_read_wait(runtime, shell_call, child_work_id)
        assert child_waiting is not None
        assert child_waiting.id == child_work_id
        assert child_waiting.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK

        async with runtime.factory() as db:
            tasks = (await db.execute(select(BackgroundTask).where(BackgroundTask.session_id == runtime.session_id).order_by(BackgroundTask.id))).scalars().all()
            target_tasks = [task for task in tasks if isinstance(task.extra, dict) and task.extra.get("origin_work_id") == child_work_id]
            assert len(target_tasks) == 1
            target_task = target_tasks[0]
            assert target_task.id is not None
            target_task_id = target_task.id
            assert target_task.tool_name == TERMINAL_WATCH_TOOL_NAME
            assert target_task.status == BackgroundTaskStatus.PENDING
            assert target_task.extra.get("auto_terminal_watch") is True
            target_terminal_id = target_task.extra.get("terminal_session_id")
            assert isinstance(target_terminal_id, str)
            target_terminal = await db.get(TerminalSession, target_terminal_id)
            assert target_terminal is not None
            assert target_terminal.status == TerminalSessionStatus.STARTING
            assert target_terminal.process_identity is None
            assert target_terminal.command == command
            target_terminal.status = TerminalSessionStatus.RUNNING
            target_terminal.process_identity = None
            db.add(target_terminal)
            await db.commit()

        cancel_call = InternalToolCall(
            id=f"cancel-call-{case}",
            name=AGENT_WORK_TOOL_NAME,
            arguments={
                "operation": "cancel",
                "subagent_id": child_subagent_id,
                "work_id": child_work_id,
            },
        )
        runtime.outputs.extend(
            [
                InternalMessage(role=MessageRole.ASSISTANT, tool_calls=[cancel_call]),
                InternalMessage(role=MessageRole.ASSISTANT, content="parent reply after failed cancellation"),
            ]
        )
        cancel_accepted = await runtime.client.post(
            "/api/v1/chat/completions",
            json={
                "session_id": runtime.session_id,
                "request_id": f"subagent-shell-cancel-request-{case}",
                "message": f"Cancel child {child_work_id} and report the cancellation result.",
            },
        )
        assert cancel_accepted.status_code == 200
        cancel_data = cancel_accepted.json()["data"]
        assert cancel_data["submission_status"] == "accepted"
        cancel_done = await runtime.run_next(independent_only=False)
        assert cancel_done is not None
        assert cancel_done.id == cancel_data["work_id"]
        assert cancel_done.status == SessionReplyWorkStatus.SUCCEEDED
        assert cancel_done.input_message_ids is not None
        assert len(cancel_done.input_message_ids) == 1
        cancel_input_message_id = cancel_done.input_message_ids[-1]

        async with runtime.factory() as db:
            cancel_result_rows = (
                (
                    await db.execute(
                        select(Message).where(
                            Message.uid == runtime.uid,
                            Message.session_id == runtime.session_id,
                            Message.profile_id == runtime.profile.id,
                            Message.work_id.is_(None),
                            Message.id > cancel_input_message_id,
                            Message.role == MessageRole.TOOL,
                            Message.type == MessageType.TOOL_RESULT,
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(cancel_result_rows) == 1
            failed_message = InternalMessage.model_validate_json(cancel_result_rows[0].content or "{}")
            failed_payload = json.loads(failed_message.content or "{}")
            assert failed_message.tool_execution_status == "failed"
            assert failed_payload["status"] == "failed"
            assert failed_payload["error"] == expected_error

            parent = await db.get(SessionReplyWorkItem, parent_work_id)
            child = await db.get(SessionReplyWorkItem, child_work_id)
            round_row = await db.get(SubagentWork, child_work_id)
            subagent = await db.get(Subagent, child_subagent_id)
            watch_task = await db.get(BackgroundTask, target_task_id)
            terminal = await db.get(TerminalSession, target_terminal_id)
            create_call = (
                (
                    await db.execute(
                        select(SubagentToolCall).where(
                            SubagentToolCall.parent_work_id == parent_work_id,
                            SubagentToolCall.child_work_id == child_work_id,
                        )
                    )
                )
                .scalars()
                .one()
            )

        assert parent is not None
        assert parent.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        assert child is not None
        assert child.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        assert round_row is not None
        assert round_row.result is None
        assert round_row.current_work_id == child_work_id
        assert subagent is not None
        assert subagent.active_child_work_id == child_work_id
        assert watch_task is not None
        assert watch_task.status == BackgroundTaskStatus.PENDING
        assert terminal is not None
        assert terminal.status == TerminalSessionStatus.RUNNING
        assert terminal.process_identity is None
        assert terminal.command == command
        assert create_call.delivered is False


async def _start_interactive_child_round(
    runtime,
    tmp_path: Path,
    *,
    case: str,
    command: str,
) -> tuple[int, int, int, str, int, int, str, str, int, str]:
    seeded = await _seed_cancel_round(runtime, tmp_path, case)
    (
        parent_work_id,
        child_work_id,
        sibling_work_id,
        child_subagent_id,
        parent_task_id,
        sibling_task_id,
        parent_terminal_id,
        sibling_terminal_id,
    ) = seeded
    shell_call = InternalToolCall(
        id=f"finish-shell-{case}",
        name=SHELL_TOOL_NAME,
        arguments={"command": command, "execution_mode": "interactive"},
    )
    child_waiting = await _run_shell_until_read_wait(runtime, shell_call, child_work_id)
    assert child_waiting is not None
    assert child_waiting.id == child_work_id
    assert child_waiting.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK

    async with runtime.factory() as db:
        tasks = (await db.execute(select(BackgroundTask).where(BackgroundTask.session_id == runtime.session_id).order_by(BackgroundTask.id))).scalars().all()
        target_tasks = [task for task in tasks if task.tool_name == TERMINAL_WATCH_TOOL_NAME and isinstance(task.extra, dict) and task.extra.get("origin_work_id") == child_work_id]
        assert len(target_tasks) == 1
        target_task = target_tasks[0]
        assert target_task.id is not None
        assert target_task.status == BackgroundTaskStatus.PENDING
        assert target_task.extra.get("auto_terminal_watch") is True
        terminal_session_id = target_task.extra.get("terminal_session_id")
        assert isinstance(terminal_session_id, str)
        terminal = await db.get(TerminalSession, terminal_session_id)
        assert terminal is not None
        assert terminal.status == TerminalSessionStatus.STARTING

    return (
        parent_work_id,
        child_work_id,
        sibling_work_id,
        child_subagent_id,
        parent_task_id,
        sibling_task_id,
        parent_terminal_id,
        sibling_terminal_id,
        target_task.id,
        terminal_session_id,
    )


async def _assert_interactive_resources_pending(
    db,
    *,
    task_id: int,
    terminal_session_id: str,
    terminal_status: TerminalSessionStatus,
) -> None:
    task = await db.get(BackgroundTask, task_id)
    terminal = await db.get(TerminalSession, terminal_session_id)
    assert task is not None
    assert task.status == BackgroundTaskStatus.PENDING
    assert task.extra.get("auto_terminal_watch") is True
    assert terminal is not None
    assert terminal.status == terminal_status


async def _save_subagent_success(
    db,
    *,
    work: SessionReplyWorkItem,
    content: str | None,
    skip_reply: bool,
) -> None:
    work.status = SessionReplyWorkStatus.SUCCEEDED
    execution_state = dict(work.execution_state)
    execution_state["response"] = {"content": content, "skip_reply": skip_reply}
    work.execution_state = execution_state
    if skip_reply:
        work.result_message_id = None
    else:
        assert content is not None
        result_message = Message(
            uid=work.uid,
            session_id=work.session_id,
            profile_id=work.profile_id,
            work_id=work.id,
            role=MessageRole.ASSISTANT,
            type=MessageType.TEXT,
            content=content,
        )
        db.add(result_message)
        await db.flush()
        assert result_message.id is not None
        work.result_message_id = result_message.id
    db.add(work)
    await db.flush()


async def _create_child_audit_record(
    db,
    *,
    runtime,
    work: SessionReplyWorkItem,
    tmp_path: Path,
    status: AuditRecordStatus,
) -> AuditRecord:
    source_message = (
        (
            await db.execute(
                select(Message)
                .where(
                    Message.work_id == work.id,
                    Message.role == MessageRole.ASSISTANT,
                    Message.type == MessageType.TOOL_CALL,
                )
                .order_by(Message.id)
            )
        )
        .scalars()
        .first()
    )
    assert source_message is not None
    assert source_message.id is not None
    audit_record = AuditRecord(
        uid=runtime.uid,
        operator_username="integration-test",
        session_id=runtime.session_id,
        source="chat",
        language="en",
        source_work_id=work.id,
        status=status,
        source_assistant_message_id=source_message.id,
        working_directory=str(tmp_path),
        round_arguments_hash=secrets.token_hex(32),
        tool_count=1,
    )
    db.add(audit_record)
    await db.flush()
    assert audit_record.id is not None
    return audit_record


@pytest.mark.parametrize(
    "outcome",
    ["succeeded", "silent", "failed", "cancelled", "confirmed_continuation"],
)
@pytest.mark.asyncio
async def test_subagent_shell_completion_cleans_current_round_terminals(
    image_chat_runtime,
    tmp_path: Path,
    outcome: str,
) -> None:
    case = f"finish-{outcome}"
    command, identity_path = _write_process_tree_command(tmp_path, case)
    summary = f"Verified subagent result for {outcome}."
    process: asyncio.subprocess.Process | None = None
    process_identity: dict | None = None
    process_identities: dict[str, tuple[int, float]] | None = None

    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        (
            parent_work_id,
            child_work_id,
            sibling_work_id,
            child_subagent_id,
            parent_task_id,
            sibling_task_id,
            parent_terminal_id,
            sibling_terminal_id,
            target_task_id,
            target_terminal_id,
        ) = await _start_interactive_child_round(runtime, tmp_path, case=case, command=command)
        process_options = {"start_new_session": True} if sys.platform == "linux" else {}
        process = await asyncio.create_subprocess_shell(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **process_options,
        )
        try:
            process_identities = await _wait_for_process_identities(identity_path)
            for process_pid, process_create_time in process_identities.values():
                assert _process_is_running(process_pid, process_create_time)

            process_identity = await capture_terminal_process_identity(process.pid)
            assert isinstance(process_identity, dict)
            assert process_identity.get("root_pid") == process.pid
            assert process_identity.get("known_processes")
            async with runtime.factory() as db:
                terminal = await db.get(TerminalSession, target_terminal_id)
                assert terminal is not None
                assert terminal.status == TerminalSessionStatus.STARTING
                terminal.status = TerminalSessionStatus.RUNNING
                terminal.process_identity = process_identity
                db.add(terminal)
                await db.commit()

            async with runtime.factory() as db:
                waiting_work = await db.get(SessionReplyWorkItem, child_work_id)
                assert waiting_work is not None
                assert waiting_work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
                assert await finish_child_work(db, work=waiting_work) is False
                await _assert_interactive_resources_pending(
                    db,
                    task_id=target_task_id,
                    terminal_session_id=target_terminal_id,
                    terminal_status=TerminalSessionStatus.RUNNING,
                )
                await db.commit()

            async with runtime.factory() as db:
                final_work: SessionReplyWorkItem
                if outcome == "succeeded":
                    final_work = await db.get(SessionReplyWorkItem, child_work_id)
                    assert final_work is not None
                    await _save_subagent_success(db, work=final_work, content=summary, skip_reply=False)
                elif outcome == "silent":
                    final_work = await db.get(SessionReplyWorkItem, child_work_id)
                    assert final_work is not None
                    await _save_subagent_success(db, work=final_work, content=None, skip_reply=True)
                elif outcome == "failed":
                    final_work = await db.get(SessionReplyWorkItem, child_work_id)
                    assert final_work is not None
                    final_work.status = SessionReplyWorkStatus.FAILED
                    final_work.error = "subagent failed after interactive shell execution"
                    db.add(final_work)
                elif outcome == "cancelled":
                    final_work = await db.get(SessionReplyWorkItem, child_work_id)
                    assert final_work is not None
                    final_work.status = SessionReplyWorkStatus.CANCELLED
                    final_work.error = t(ERR_SUBAGENT_CANCELLED)
                    db.add(final_work)
                else:
                    original_work = await db.get(SessionReplyWorkItem, child_work_id)
                    round_row = await db.get(SubagentWork, child_work_id)
                    assert original_work is not None
                    assert original_work.id is not None
                    assert round_row is not None
                    audit_record = await _create_child_audit_record(
                        db,
                        runtime=runtime,
                        work=original_work,
                        tmp_path=tmp_path,
                        status=AuditRecordStatus.PASSED,
                    )
                    confirmation_message = Message(
                        uid=runtime.uid,
                        session_id=runtime.session_id,
                        profile_id=runtime.profile.id,
                        work_id=original_work.id,
                        role=MessageRole.ASSISTANT,
                        type=MessageType.AUDIT_CONFIRMATION,
                        content=json.dumps({"audit_record_id": audit_record.id}),
                    )
                    db.add(confirmation_message)
                    await db.flush()
                    assert confirmation_message.id is not None
                    original_work.status = SessionReplyWorkStatus.SUCCEEDED
                    original_work.result_message_id = confirmation_message.id
                    db.add(original_work)
                    max_sequence = await db.scalar(select(func.max(SessionReplyWorkItem.sequence_no)).where(SessionReplyWorkItem.session_id == runtime.session_id))
                    final_work = SessionReplyWorkItem(
                        uid=original_work.uid,
                        session_id=original_work.session_id,
                        profile_id=original_work.profile_id,
                        subagent_id=child_subagent_id,
                        sequence_no=(max_sequence or 0) + 1,
                        work_type=SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                        source_type=SessionReplySourceType.AUDIT_RECORD,
                        source_id=str(audit_record.id),
                        dedupe_key=f"confirmed-continuation-{case}-{secrets.token_hex(8)}",
                        status=SessionReplyWorkStatus.SUCCEEDED,
                        execution_state={
                            "child_work_id": child_work_id,
                            "response": {"content": summary, "skip_reply": False},
                        },
                    )
                    db.add(final_work)
                    await db.flush()
                    assert final_work.id is not None
                    round_row.current_work_id = final_work.id
                    round_row.waiting_confirmation = False
                    db.add(round_row)
                    await _save_subagent_success(db, work=final_work, content=summary, skip_reply=False)
                    assert await finish_child_work(db, work=original_work) is False
                    await _assert_interactive_resources_pending(
                        db,
                        task_id=target_task_id,
                        terminal_session_id=target_terminal_id,
                        terminal_status=TerminalSessionStatus.RUNNING,
                    )

                await db.flush()
                assert final_work.id is not None
                final_work_id = final_work.id
                assert await finish_child_work(db, work=final_work) is True
                await db.commit()

            assert process_identities is not None
            for process_pid, process_create_time in process_identities.values():
                await _wait_for_process_exit(process_pid, process_create_time)
            await asyncio.wait_for(process.wait(), timeout=_PROCESS_WAIT_TIMEOUT)

            async with runtime.factory() as db:
                assert await db.get(TerminalSession, target_terminal_id) is None
                target_task = await db.get(BackgroundTask, target_task_id)
                assert target_task is not None
                assert target_task.status == BackgroundTaskStatus.CANCELLED
                assert target_task.auto_reply is False
                assert target_task.reply_status == BackgroundTaskReplyStatus.NONE
                watch_tasks = (
                    (
                        await db.execute(
                            select(BackgroundTask).where(
                                BackgroundTask.session_id == runtime.session_id,
                                BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                target_watch_tasks = []
                for task in watch_tasks:
                    if isinstance(task.extra, dict) and task.extra.get("terminal_session_id") == target_terminal_id:
                        target_watch_tasks.append(task)
                assert target_watch_tasks
                assert not any(task.status in {BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING} for task in target_watch_tasks)

                parent_task = await db.get(BackgroundTask, parent_task_id)
                sibling_task = await db.get(BackgroundTask, sibling_task_id)
                assert parent_task is not None and parent_task.status == BackgroundTaskStatus.PENDING
                assert sibling_task is not None and sibling_task.status == BackgroundTaskStatus.PENDING
                parent_terminal = await db.get(TerminalSession, parent_terminal_id)
                sibling_terminal = await db.get(TerminalSession, sibling_terminal_id)
                assert parent_terminal is not None and parent_terminal.status == TerminalSessionStatus.STARTING
                assert sibling_terminal is not None and sibling_terminal.status == TerminalSessionStatus.STARTING

                round_row = await db.get(SubagentWork, child_work_id)
                subagent = await db.get(Subagent, child_subagent_id)
                assert round_row is not None
                assert round_row.result is not None
                assert round_row.result["completed"] is True
                assert round_row.result["current_work_id"] == final_work_id
                assert subagent is not None
                assert subagent.active_child_work_id is None
                if outcome == "succeeded":
                    assert round_row.result["status"] == "succeeded"
                    assert round_row.result["result"]["content"] == summary
                    assert round_row.result["result"]["skip_reply"] is False
                elif outcome == "silent":
                    assert round_row.result["status"] == "succeeded"
                    assert round_row.result["result"]["content"] is None
                    assert round_row.result["result"]["skip_reply"] is True
                elif outcome == "failed":
                    assert round_row.result["status"] in {"failed", "execution_unknown"}
                    assert round_row.result["error"] == "subagent failed after interactive shell execution"
                elif outcome == "cancelled":
                    assert round_row.result["status"] == "cancelled"
                    assert round_row.result["error"] == t(ERR_SUBAGENT_CANCELLED)
                else:
                    assert round_row.result["status"] == "succeeded"
                    assert round_row.result["result"]["content"] == summary

                completion_stages = {
                    "succeeded",
                    "ended_without_reply",
                    "failed",
                    "execution_unknown",
                    "cancelled",
                }
                board_posts = (
                    (
                        await db.execute(
                            select(SubagentBoardPost).where(
                                SubagentBoardPost.subagent_id == child_subagent_id,
                                SubagentBoardPost.child_work_id == child_work_id,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                completion_posts = [post for post in board_posts if post.stage in completion_stages]
                assert len(completion_posts) == 1
                completed_work = await db.get(SessionReplyWorkItem, final_work_id)
                assert completed_work is not None
                assert await finish_child_work(db, work=completed_work) is False
                await db.commit()

                stored_board_posts = (
                    (
                        await db.execute(
                            select(SubagentBoardPost).where(
                                SubagentBoardPost.subagent_id == child_subagent_id,
                                SubagentBoardPost.child_work_id == child_work_id,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                stored_completion_posts = [post for post in stored_board_posts if post.stage in completion_stages]
                assert len(stored_completion_posts) == 1
        finally:
            if process_identity is not None:
                with contextlib.suppress(BaseException):
                    await cleanup_terminal_process_identity(process_identity)
            await asyncio.to_thread(_kill_process_identities, identity_path)
            if process is not None and process.returncode is None:
                with contextlib.suppress(BaseException):
                    process.terminate()
                    await asyncio.wait_for(process.wait(), timeout=_PROCESS_WAIT_TIMEOUT)


@pytest.mark.parametrize(
    "state",
    ["running", "ready_for_llm", "waiting_external_work", "waiting_confirmation"],
)
@pytest.mark.asyncio
async def test_subagent_shell_incomplete_round_retains_terminal_and_observer(
    image_chat_runtime,
    tmp_path: Path,
    state: str,
) -> None:
    case = f"unfinished-{state}"
    command = f"unfinished interactive command {state}"

    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        (
            _parent_work_id,
            child_work_id,
            _sibling_work_id,
            _child_subagent_id,
            _parent_task_id,
            _sibling_task_id,
            _parent_terminal_id,
            _sibling_terminal_id,
            target_task_id,
            target_terminal_id,
        ) = await _start_interactive_child_round(runtime, tmp_path, case=case, command=command)

        async with runtime.factory() as db:
            work = await db.get(SessionReplyWorkItem, child_work_id)
            round_row = await db.get(SubagentWork, child_work_id)
            assert work is not None
            assert round_row is not None
            if state == "running":
                work.status = SessionReplyWorkStatus.RUNNING
                work.locked_by = f"unfinished-worker-{case}"
                work.lock_until = int(time.time()) + 60
                db.add(work)
            elif state == "ready_for_llm":
                work.status = SessionReplyWorkStatus.READY_FOR_LLM
                db.add(work)
            elif state == "waiting_external_work":
                work.status = SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
                db.add(work)
            else:
                audit_record = await _create_child_audit_record(
                    db,
                    runtime=runtime,
                    work=work,
                    tmp_path=tmp_path,
                    status=AuditRecordStatus.PENDING,
                )
                confirmation_message = Message(
                    uid=runtime.uid,
                    session_id=runtime.session_id,
                    profile_id=runtime.profile.id,
                    work_id=work.id,
                    role=MessageRole.ASSISTANT,
                    type=MessageType.AUDIT_CONFIRMATION,
                    content=json.dumps({"audit_record_id": audit_record.id}),
                )
                db.add(confirmation_message)
                await db.flush()
                assert confirmation_message.id is not None
                work.status = SessionReplyWorkStatus.SUCCEEDED
                work.result_message_id = confirmation_message.id
                db.add(work)

            await db.flush()
            assert await finish_child_work(db, work=work) is False
            await db.commit()

        async with runtime.factory() as db:
            stored_work = await db.get(SessionReplyWorkItem, child_work_id)
            round_row = await db.get(SubagentWork, child_work_id)
            assert stored_work is not None
            assert round_row is not None
            assert round_row.result is None
            assert round_row.waiting_confirmation is (state == "waiting_confirmation")
            if state == "running":
                assert stored_work.status == SessionReplyWorkStatus.RUNNING
            elif state == "ready_for_llm":
                assert stored_work.status == SessionReplyWorkStatus.READY_FOR_LLM
            elif state == "waiting_external_work":
                assert stored_work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
            else:
                assert stored_work.status == SessionReplyWorkStatus.SUCCEEDED
            await _assert_interactive_resources_pending(
                db,
                task_id=target_task_id,
                terminal_session_id=target_terminal_id,
                terminal_status=TerminalSessionStatus.STARTING,
            )


@pytest.mark.asyncio
async def test_subagent_shell_completion_cleanup_failure_rolls_back(image_chat_runtime, tmp_path: Path) -> None:
    case = "finish-missing-process-identity"
    command = "interactive terminal without a process identity"
    summary = "This result must be rolled back."

    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        (
            _parent_work_id,
            child_work_id,
            _sibling_work_id,
            child_subagent_id,
            _parent_task_id,
            _sibling_task_id,
            _parent_terminal_id,
            _sibling_terminal_id,
            target_task_id,
            target_terminal_id,
        ) = await _start_interactive_child_round(runtime, tmp_path, case=case, command=command)

        async with runtime.factory() as db:
            terminal = await db.get(TerminalSession, target_terminal_id)
            assert terminal is not None
            terminal.status = TerminalSessionStatus.RUNNING
            terminal.process_identity = None
            db.add(terminal)
            await db.commit()

        with pytest.raises(ServerException) as failure:
            async with runtime.factory() as db:
                work = await db.get(SessionReplyWorkItem, child_work_id)
                assert work is not None
                await _save_subagent_success(db, work=work, content=summary, skip_reply=False)
                await db.flush()
                try:
                    await finish_child_work(db, work=work)
                except ServerException:
                    await db.rollback()
                    raise
        assert failure.value.message == ERR_TERMINAL_COMMAND_FAILED
        assert failure.value.kwargs["error"] == "invalid process identity"

        async with runtime.factory() as db:
            work = await db.get(SessionReplyWorkItem, child_work_id)
            round_row = await db.get(SubagentWork, child_work_id)
            subagent = await db.get(Subagent, child_subagent_id)
            terminal = await db.get(TerminalSession, target_terminal_id)
            assert work is not None
            assert work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
            assert work.result_message_id is None
            assert round_row is not None
            assert round_row.result is None
            assert round_row.current_work_id == child_work_id
            assert subagent is not None
            assert subagent.active_child_work_id == child_work_id
            assert terminal is not None
            assert terminal.status == TerminalSessionStatus.RUNNING
            assert terminal.process_identity is None
            await _assert_interactive_resources_pending(
                db,
                task_id=target_task_id,
                terminal_session_id=target_terminal_id,
                terminal_status=TerminalSessionStatus.RUNNING,
            )
            board_posts = (
                (
                    await db.execute(
                        select(SubagentBoardPost).where(
                            SubagentBoardPost.subagent_id == child_subagent_id,
                            SubagentBoardPost.child_work_id == child_work_id,
                            SubagentBoardPost.stage.in_(["succeeded", "ended_without_reply", "failed", "execution_unknown", "cancelled"]),
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert board_posts == []


async def _bind_running_terminal_audit(
    db,
    *,
    runtime,
    work: SessionReplyWorkItem,
    terminal: TerminalSession,
    tmp_path: Path,
) -> tuple[int, int, int]:
    assert work.id is not None
    arguments = {"command": terminal.command, "execution_mode": "interactive"}
    tool_call = InternalToolCall(
        id=terminal.original_tool_call_id,
        name=SHELL_TOOL_NAME,
        arguments=arguments,
    )
    source_message = Message(
        uid=work.uid,
        session_id=work.session_id,
        profile_id=work.profile_id,
        work_id=work.id,
        role=MessageRole.ASSISTANT,
        type=MessageType.TOOL_CALL,
        content=InternalMessage(role=MessageRole.ASSISTANT, tool_calls=[tool_call]).model_dump_json(),
    )
    db.add(source_message)
    await db.flush()
    assert source_message.id is not None

    claim_token = secrets.token_hex(32)
    audit_record = AuditRecord(
        uid=runtime.uid,
        operator_username="integration-test",
        session_id=runtime.session_id,
        source="chat",
        language="en",
        source_work_id=work.id,
        status=AuditRecordStatus.EXECUTING,
        execution_claim_token=claim_token,
        source_assistant_message_id=source_message.id,
        working_directory=str(tmp_path),
        round_arguments_hash=secrets.token_hex(32),
        tool_count=1,
    )
    db.add(audit_record)
    await db.flush()
    assert audit_record.id is not None

    detail = AuditToolDetail(
        audit_record_id=audit_record.id,
        original_tool_call_id=terminal.original_tool_call_id,
        turn_index=0,
        tool_name=SHELL_TOOL_NAME,
        conclusion=AuditToolConclusion.PASSED,
        score=0,
        reason="Interactive shell command approved for integration coverage.",
        arguments_hash=secrets.token_hex(32),
        arguments_summary=json.dumps(arguments),
    )
    db.add(detail)
    await db.flush()
    assert detail.id is not None

    execution = AuditExecutionRecord(
        audit_record_id=audit_record.id,
        audit_tool_detail_id=detail.id,
        status=AuditExecutionStatus.RUNNING,
        claim_token=claim_token,
        execution_node="subagent-shell-isolation-test",
        new_tool_call_id=f"confirmed-{secrets.token_hex(16)}",
    )
    db.add(execution)
    await db.flush()
    assert execution.id is not None

    confirmation_message = Message(
        uid=runtime.uid,
        session_id=runtime.session_id,
        profile_id=runtime.profile.id,
        work_id=None,
        role=MessageRole.ASSISTANT,
        type=MessageType.AUDIT_CONFIRMATION,
        audit_record_id=audit_record.id,
        content=json.dumps(
            {
                "audit_record_id": audit_record.id,
                "status": AuditRecordStatus.EXECUTING.value,
                "summary": "Approved interactive shell command is executing.",
            }
        ),
    )
    db.add(confirmation_message)
    terminal.audit_record_id = audit_record.id
    terminal.audit_execution_record_id = execution.id
    db.add_all([terminal, confirmation_message])
    await db.flush()
    assert confirmation_message.id is not None
    return audit_record.id, execution.id, confirmation_message.id


@pytest.mark.parametrize("shared_delivery", [False, True], ids=["child-only", "shared-parent"])
@pytest.mark.asyncio
async def test_subagent_completion_consumes_late_terminal_exit_without_reopening_child(
    image_chat_runtime,
    tmp_path: Path,
    shared_delivery: bool,
) -> None:
    case = "late-exit-shared" if shared_delivery else "late-exit-child-only"
    command = f"terminal exits before child completion {case}"
    output = f"late terminal output for {case}\n"
    output_size = len(output.encode("utf-8"))
    summary = f"Final child result remains authoritative for {case}."

    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        (
            parent_work_id,
            child_work_id,
            _sibling_work_id,
            _child_subagent_id,
            _parent_task_id,
            _sibling_task_id,
            _parent_terminal_id,
            _sibling_terminal_id,
            _target_task_id,
            target_terminal_id,
        ) = await _start_interactive_child_round(runtime, tmp_path, case=case, command=command)

        async with runtime.factory() as db:
            terminal = await db.get(TerminalSession, target_terminal_id)
            child_work = await db.get(SessionReplyWorkItem, child_work_id)
            parent_work = await db.get(SessionReplyWorkItem, parent_work_id)
            assert terminal is not None
            assert terminal.status == TerminalSessionStatus.STARTING
            assert child_work is not None and child_work.id is not None
            assert parent_work is not None and parent_work.id is not None
            assert child_work.dedupe_key
            assert parent_work.dedupe_key
            child_identity = child_work.dedupe_key
            parent_identity = parent_work.dedupe_key
            terminal.status = TerminalSessionStatus.EXITED
            terminal.exit_code = 0
            terminal.oldest_output_offset = 0
            terminal.next_output_offset = output_size
            terminal.oldest_output_sequence = 1
            terminal.next_output_sequence = 2
            db.add(terminal)
            watch = await persist_terminal_completion(
                db,
                terminal_session=terminal,
                content={
                    "terminal_session_id": target_terminal_id,
                    "event": "process_exit",
                    "after_offset": 0,
                    "next_offset": output_size,
                    "latest_offset": output_size,
                    "session_status": TerminalSessionStatus.EXITED.value,
                    "exit_code": 0,
                    "failure_reason": None,
                    "output": output,
                    "start_offset": 0,
                    "output_truncated": False,
                    "eof": True,
                    "condition": "process_exit",
                    "matched": True,
                },
                command_results={},
            )
            assert watch is not None
            assert watch.id is not None
            watch_id = watch.id
            deliveries = get_terminal_watch_deliveries(watch)
            child_delivery = deliveries.get(str(child_work_id))
            assert isinstance(child_delivery, dict)
            assert child_delivery.get("identity") == child_identity
            assert child_delivery.get("consumed") is False
            assert child_delivery.get("routed") is False
            if shared_delivery:
                deliveries[str(parent_work_id)] = {
                    "identity": parent_identity,
                    "consumed": False,
                    "routed": False,
                }
                extra = deepcopy(watch.extra)
                extra["terminal_watch_deliveries"] = deliveries
                watch.extra = extra
                db.add(watch)
                await db.flush()
            await cleanup_terminal_session(
                db,
                terminal_session=terminal,
                process_closed=True,
                cancel_watch=False,
                failure_reason="terminal process exited before child completion",
            )
            await db.commit()

        async with runtime.factory() as db:
            assert await db.get(TerminalSession, target_terminal_id) is None
            watch = await db.get(BackgroundTask, watch_id)
            assert watch is not None
            assert watch.status == BackgroundTaskStatus.SUCCEEDED
            assert watch.reply_status == BackgroundTaskReplyStatus.PENDING
            deliveries = get_terminal_watch_deliveries(watch)
            assert deliveries[str(child_work_id)]["consumed"] is False
            assert deliveries[str(child_work_id)]["routed"] is False
            if shared_delivery:
                assert deliveries[str(parent_work_id)]["identity"] == parent_identity
                assert deliveries[str(parent_work_id)]["consumed"] is False
                assert deliveries[str(parent_work_id)]["routed"] is False

        async with runtime.factory() as db:
            child_work = await db.get(SessionReplyWorkItem, child_work_id)
            assert child_work is not None
            await _save_subagent_success(db, work=child_work, content=summary, skip_reply=False)
            await db.flush()
            assert await finish_child_work(db, work=child_work) is True
            await db.commit()

        async with runtime.factory() as db:
            child_work = await db.get(SessionReplyWorkItem, child_work_id)
            round_row = await db.get(SubagentWork, child_work_id)
            watch = await db.get(BackgroundTask, watch_id)
            assert child_work is not None
            assert child_work.status == SessionReplyWorkStatus.SUCCEEDED
            assert child_work.result_message_id is not None
            result_message_id = child_work.result_message_id
            result_message = await db.get(Message, result_message_id)
            assert result_message is not None
            assert result_message.content == summary
            assert round_row is not None
            assert round_row.result is not None
            assert round_row.result["completed"] is True
            assert round_row.result["result"]["content"] == summary
            completed_round_result = dict(round_row.result)
            assert watch is not None
            assert watch.status == BackgroundTaskStatus.SUCCEEDED
            assert watch.auto_reply is True
            assert watch.reply_status == (BackgroundTaskReplyStatus.PENDING if shared_delivery else BackgroundTaskReplyStatus.SUCCEEDED)
            deliveries = get_terminal_watch_deliveries(watch)
            child_delivery = deliveries[str(child_work_id)]
            assert child_delivery["identity"] == child_work.dedupe_key
            assert child_delivery["consumed"] is True
            assert child_delivery["routed"] is True
            if shared_delivery:
                parent_delivery = deliveries[str(parent_work_id)]
                assert parent_delivery["identity"] == parent_identity
                assert parent_delivery["consumed"] is False
                assert parent_delivery["routed"] is False

        async with runtime.factory() as db:
            watch = await db.get(BackgroundTask, watch_id)
            assert watch is not None
            assert await route_terminal_auto_watch_reply(db, watch) is True
            await db.commit()

        async with runtime.factory() as db:
            child_work = await db.get(SessionReplyWorkItem, child_work_id)
            round_row = await db.get(SubagentWork, child_work_id)
            watch = await db.get(BackgroundTask, watch_id)
            assert child_work is not None
            assert child_work.status == SessionReplyWorkStatus.SUCCEEDED
            assert child_work.result_message_id == result_message_id
            result_message = await db.get(Message, result_message_id)
            assert result_message is not None
            assert result_message.content == summary
            assert round_row is not None
            assert round_row.result == completed_round_result
            assert watch is not None
            assert watch.status == BackgroundTaskStatus.SUCCEEDED
            deliveries = get_terminal_watch_deliveries(watch)
            child_delivery = deliveries[str(child_work_id)]
            assert child_delivery["consumed"] is True
            assert child_delivery["routed"] is True
            if shared_delivery:
                parent_delivery = deliveries[str(parent_work_id)]
                parent_work = await db.get(SessionReplyWorkItem, parent_work_id)
                assert parent_delivery["identity"] == parent_identity
                assert parent_delivery["consumed"] is False
                assert parent_delivery["routed"] is True
                assert watch.reply_status == BackgroundTaskReplyStatus.PENDING
                assert parent_work is not None
                assert parent_work.status == SessionReplyWorkStatus.READY_FOR_LLM


async def _audit_confirmation_status_events(
    db,
    *,
    uid: str,
    session_id: str,
    audit_record_id: int,
) -> list[SessionEvent]:
    return list(
        (
            await db.execute(
                select(SessionEvent).where(
                    SessionEvent.uid == uid,
                    SessionEvent.session_id == session_id,
                    SessionEvent.event["type"].as_string() == "audit_confirmation_status",
                    SessionEvent.event["audit_record_id"].as_integer() == audit_record_id,
                )
            )
        )
        .scalars()
        .all()
    )


@pytest.mark.parametrize("transaction", ["commit", "rollback"])
@pytest.mark.asyncio
async def test_subagent_terminal_audit_status_event_follows_transaction(
    image_chat_runtime,
    tmp_path: Path,
    transaction: str,
) -> None:
    case = f"audit-event-{transaction}"
    command = f"interactive audit event command {transaction}"
    summary = f"Subagent completion with audit status event ({transaction})."

    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        (
            _parent_work_id,
            child_work_id,
            _sibling_work_id,
            _child_subagent_id,
            _parent_task_id,
            _sibling_task_id,
            _parent_terminal_id,
            _sibling_terminal_id,
            target_task_id,
            target_terminal_id,
        ) = await _start_interactive_child_round(runtime, tmp_path, case=case, command=command)

        async with runtime.factory() as db:
            work = await db.get(SessionReplyWorkItem, child_work_id)
            terminal = await db.get(TerminalSession, target_terminal_id)
            assert work is not None
            assert terminal is not None
            assert terminal.status == TerminalSessionStatus.STARTING
            assert terminal.process_identity is None
            audit_record_id, execution_id, confirmation_message_id = await _bind_running_terminal_audit(
                db,
                runtime=runtime,
                work=work,
                terminal=terminal,
                tmp_path=tmp_path,
            )
            await db.commit()

        notifier = SessionNotifier()
        event_queue: asyncio.Queue[dict] = asyncio.Queue()
        try:
            await notifier.register(runtime.uid, runtime.session_id, event_queue)
            await notifier.start()

            async with runtime.factory() as db:
                work = await db.get(SessionReplyWorkItem, child_work_id)
                assert work is not None
                await _save_subagent_success(db, work=work, content=summary, skip_reply=False)
                await db.flush()
                assert await finish_child_work(db, work=work) is True

                async with runtime.factory() as observer_db:
                    uncommitted_events = await _audit_confirmation_status_events(
                        observer_db,
                        uid=runtime.uid,
                        session_id=runtime.session_id,
                        audit_record_id=audit_record_id,
                    )
                assert uncommitted_events == []
                assert event_queue.empty()

                if transaction == "commit":
                    await db.commit()
                else:
                    await db.rollback()

            if transaction == "commit":
                delivered_event = await asyncio.wait_for(event_queue.get(), timeout=5)
                assert delivered_event["type"] == "audit_confirmation_status"
                assert delivered_event["audit_record_id"] == audit_record_id
                assert delivered_event["message_id"] == confirmation_message_id
                assert delivered_event["status"] == AuditRecordStatus.EXECUTION_UNKNOWN.value
                assert json.loads(delivered_event["content"])["status"] == AuditRecordStatus.EXECUTION_UNKNOWN.value

                async with runtime.factory() as db:
                    stored_record = await db.get(AuditRecord, audit_record_id)
                    stored_execution = await db.get(AuditExecutionRecord, execution_id)
                    stored_confirmation = await db.get(Message, confirmation_message_id)
                    stored_terminal = await db.get(TerminalSession, target_terminal_id)
                    stored_observer = await db.get(BackgroundTask, target_task_id)
                    stored_round = await db.get(SubagentWork, child_work_id)
                    stored_work = await db.get(SessionReplyWorkItem, child_work_id)
                    assert stored_record is not None
                    assert stored_record.status == AuditRecordStatus.EXECUTION_UNKNOWN
                    assert stored_execution is not None
                    assert stored_execution.status == AuditExecutionStatus.EXECUTION_UNKNOWN
                    assert stored_confirmation is not None
                    assert json.loads(stored_confirmation.content or "{}")["status"] == AuditRecordStatus.EXECUTION_UNKNOWN.value
                    assert stored_terminal is None
                    assert stored_observer is not None
                    assert stored_observer.status == BackgroundTaskStatus.CANCELLED
                    assert stored_round is not None
                    assert stored_round.result is not None
                    assert stored_round.result["completed"] is True
                    assert stored_round.result["result"]["content"] == summary
                    assert stored_work is not None
                    assert stored_work.status == SessionReplyWorkStatus.SUCCEEDED
                    assert stored_work.result_message_id is not None
                    stored_result_message_id = stored_work.result_message_id
                    stored_result_message = await db.get(Message, stored_result_message_id)
                    assert stored_result_message is not None
                    assert stored_result_message.content == summary
                    committed_events = await _audit_confirmation_status_events(
                        db,
                        uid=runtime.uid,
                        session_id=runtime.session_id,
                        audit_record_id=audit_record_id,
                    )
                    assert len(committed_events) == 1
                    assert committed_events[0].event["message_id"] == confirmation_message_id
                    assert committed_events[0].event["status"] == AuditRecordStatus.EXECUTION_UNKNOWN.value

                    assert await finish_child_work(db, work=stored_work) is False
                    await db.commit()
                    repeated_events = await _audit_confirmation_status_events(
                        db,
                        uid=runtime.uid,
                        session_id=runtime.session_id,
                        audit_record_id=audit_record_id,
                    )
                    assert len(repeated_events) == 1
            else:
                async with runtime.factory() as db:
                    stored_record = await db.get(AuditRecord, audit_record_id)
                    stored_execution = await db.get(AuditExecutionRecord, execution_id)
                    stored_confirmation = await db.get(Message, confirmation_message_id)
                    stored_terminal = await db.get(TerminalSession, target_terminal_id)
                    stored_observer = await db.get(BackgroundTask, target_task_id)
                    stored_round = await db.get(SubagentWork, child_work_id)
                    stored_work = await db.get(SessionReplyWorkItem, child_work_id)
                    assert stored_record is not None
                    assert stored_record.status == AuditRecordStatus.EXECUTING
                    assert stored_execution is not None
                    assert stored_execution.status == AuditExecutionStatus.RUNNING
                    assert stored_confirmation is not None
                    assert json.loads(stored_confirmation.content or "{}")["status"] == AuditRecordStatus.EXECUTING.value
                    assert stored_terminal is not None
                    assert stored_terminal.status == TerminalSessionStatus.STARTING
                    assert stored_observer is not None
                    assert stored_observer.status == BackgroundTaskStatus.PENDING
                    assert stored_round is not None
                    assert stored_round.result is None
                    assert stored_work is not None
                    assert stored_work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
                    rolled_back_events = await _audit_confirmation_status_events(
                        db,
                        uid=runtime.uid,
                        session_id=runtime.session_id,
                        audit_record_id=audit_record_id,
                    )
                    assert rolled_back_events == []

                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(event_queue.get(), timeout=0.3)
        finally:
            await notifier.unregister(runtime.uid, runtime.session_id, event_queue)
            await notifier.stop()


@pytest.mark.asyncio
async def test_subagent_borrowed_parent_terminal_keeps_creator_and_ignores_late_observation(
    image_chat_runtime,
    tmp_path: Path,
) -> None:
    case = "borrowed-parent-terminal"
    parent_command = "echo PARENT_SHARED_TERMINAL"
    child_command = "echo CHILD_OWN_TERMINAL"
    parent_tool_call_id = f"parent-shell-{case}"
    parent_worker_id = f"terminal-creator-{case}"
    observer_worker_id = f"terminal-late-observer-{case}"
    child_summary = "The child completed while its own terminal was reclaimed."

    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        (
            parent_work_id,
            child_work_id,
            sibling_work_id,
            _child_subagent_id,
            parent_task_id,
            sibling_task_id,
            seeded_parent_terminal_id,
            sibling_terminal_id,
        ) = await _seed_cancel_round(runtime, tmp_path, case)

        async with runtime.factory() as db:
            parent_work = await db.get(SessionReplyWorkItem, parent_work_id)
            assert parent_work is not None
            assert parent_work.id is not None
            assert parent_work.dedupe_key
            parent_work_identity = parent_work.dedupe_key
            parent_work.status = SessionReplyWorkStatus.RUNNING
            parent_work.locked_by = parent_worker_id
            parent_work.lock_until = int(time.time()) + 300
            db.add(parent_work)
            await db.flush()
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (parent_work.id, parent_worker_id)
            parent_terminal = await terminal_session_manager.create_session(
                db,
                uid=runtime.uid,
                session_id=runtime.session_id,
                profile_id=runtime.profile.id,
                original_tool_call_id=parent_tool_call_id,
                audit_record_id=None,
                audit_execution_record_id=None,
                command=parent_command,
                working_directory=str(get_user_temp_dir(Path.cwd(), runtime.uid)),
                allowed_actions=[action.value for action in TerminalAction],
                commit=False,
            )
            parent_terminal_id = parent_terminal.terminal_session_id
            assert parent_terminal.creator_work_id == parent_work.id
            assert parent_terminal.creator_work_identity == parent_work_identity
            parent_observer = await ensure_terminal_auto_watch(
                db,
                uid=runtime.uid,
                session_id=runtime.session_id,
                profile_id=runtime.profile.id,
                terminal_session_id=parent_terminal_id,
                after_offset=0,
                session_status=parent_terminal.status,
            )
            assert parent_observer is not None
            assert parent_observer.id is not None
            parent_observer_id = parent_observer.id
            db.info.pop(SESSION_REPLY_WORK_CLAIM_INFO_KEY, None)
            parent_work.status = SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
            parent_work.locked_by = None
            parent_work.lock_until = None
            db.add(parent_work)
            await db.commit()

        child_shell_call = InternalToolCall(
            id=f"child-own-shell-{case}",
            name=SHELL_TOOL_NAME,
            arguments={"command": child_command, "execution_mode": "interactive"},
        )
        child_waiting = await _run_shell_until_read_wait(runtime, child_shell_call, child_work_id)
        assert child_waiting is not None
        assert child_waiting.id == child_work_id
        assert child_waiting.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK

        async with runtime.factory() as db:
            child_work = await db.get(SessionReplyWorkItem, child_work_id)
            assert child_work is not None
            assert child_work.id is not None
            assert child_work.dedupe_key
            child_work_identity = child_work.dedupe_key
            child_terminals = await terminal_session_crud.list_by_creator_works(
                db,
                uid=runtime.uid,
                session_id=runtime.session_id,
                profile_id=runtime.profile.id,
                origins=[(child_work.id, child_work_identity)],
            )
            assert len(child_terminals) == 1
            child_terminal = child_terminals[0]
            assert child_terminal.terminal_session_id != parent_terminal_id
            assert child_terminal.status == TerminalSessionStatus.STARTING
            assert child_terminal.creator_work_id == child_work_id
            assert child_terminal.creator_work_identity == child_work_identity
            child_terminal_id = child_terminal.terminal_session_id
            tasks = (
                (
                    await db.execute(
                        select(BackgroundTask).where(
                            BackgroundTask.session_id == runtime.session_id,
                            BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                        )
                    )
                )
                .scalars()
                .all()
            )
            child_auto_observers = []
            for task in tasks:
                if isinstance(task.extra, dict) and task.extra.get("auto_terminal_watch") is True and task.extra.get("terminal_session_id") == child_terminal_id:
                    child_auto_observers.append(task)
            assert len(child_auto_observers) == 1
            child_auto_observer = child_auto_observers[0]
            assert child_auto_observer.id is not None
            child_auto_observer_id = child_auto_observer.id
            assert child_auto_observer.status == BackgroundTaskStatus.PENDING

        async with runtime.factory() as db:
            child_work = await db.get(SessionReplyWorkItem, child_work_id)
            parent_work = await db.get(SessionReplyWorkItem, parent_work_id)
            assert child_work is not None
            assert parent_work is not None
            assert parent_work.id is not None
            assert parent_work.dedupe_key == parent_work_identity
            subscription = await create_terminal_watch_subscription(
                db,
                uid=runtime.uid,
                session_id=runtime.session_id,
                profile_id=runtime.profile.id,
                tool_call_id=f"child-subscribes-parent-{case}",
                arguments={
                    "terminal_session_id": parent_terminal_id,
                    "after_offset": 0,
                    "condition": "process_exit",
                },
                extra={
                    "origin_work_id": child_work_id,
                    "origin_work_identity": child_work.dedupe_key,
                },
            )
            assert subscription is not None
            assert subscription.id is not None
            subscription_id = subscription.id
            await db.commit()

        async with runtime.factory() as db:
            child_terminal = await db.get(TerminalSession, child_terminal_id)
            parent_terminal = await db.get(TerminalSession, parent_terminal_id)
            parent_observer = await db.get(BackgroundTask, parent_observer_id)
            manual_subscription = await db.get(BackgroundTask, subscription_id)
            assert child_terminal is not None
            assert child_terminal.creator_work_id == child_work_id
            assert child_terminal.creator_work_identity == child_work_identity
            assert parent_terminal is not None
            assert parent_terminal.creator_work_id == parent_work_id
            assert parent_terminal.creator_work_identity == parent_work_identity
            assert parent_observer is not None
            assert parent_observer.status == BackgroundTaskStatus.PENDING
            assert parent_observer.extra.get("origin_work_id") == child_work_id
            assert parent_observer.extra.get("origin_work_identity") == child_work_identity
            assert manual_subscription is not None
            assert manual_subscription.status == BackgroundTaskStatus.PENDING
            assert manual_subscription.extra.get("origin_work_id") == child_work_id
            assert manual_subscription.extra.get("origin_work_identity") == child_work_identity

        async with runtime.factory() as db:
            child_work = await db.get(SessionReplyWorkItem, child_work_id)
            assert child_work is not None
            await _save_subagent_success(db, work=child_work, content=child_summary, skip_reply=False)
            assert await finish_child_work(db, work=child_work) is True
            await db.commit()

        async with runtime.factory() as db:
            child_work = await db.get(SessionReplyWorkItem, child_work_id)
            round_row = await db.get(SubagentWork, child_work_id)
            parent_work = await db.get(SessionReplyWorkItem, parent_work_id)
            sibling_work = await db.get(SessionReplyWorkItem, sibling_work_id)
            parent_terminal = await db.get(TerminalSession, parent_terminal_id)
            seeded_parent_terminal = await db.get(TerminalSession, seeded_parent_terminal_id)
            sibling_terminal = await db.get(TerminalSession, sibling_terminal_id)
            observer = await db.get(BackgroundTask, parent_observer_id)
            own_terminal = await db.get(TerminalSession, child_terminal_id)
            own_observer = await db.get(BackgroundTask, child_auto_observer_id)
            assert own_terminal is None
            assert own_observer is not None
            assert own_observer.status == BackgroundTaskStatus.CANCELLED
            assert own_observer.auto_reply is False
            assert own_observer.reply_status == BackgroundTaskReplyStatus.NONE
            parent_task = await db.get(BackgroundTask, parent_task_id)
            sibling_task = await db.get(BackgroundTask, sibling_task_id)
            assert child_work is not None
            assert child_work.status == SessionReplyWorkStatus.SUCCEEDED
            assert child_work.result_message_id is not None
            child_result_message_id = child_work.result_message_id
            child_result_message = await db.get(Message, child_result_message_id)
            assert child_result_message is not None
            assert child_result_message.content == child_summary
            assert round_row is not None
            assert round_row.result is not None
            assert round_row.result["completed"] is True
            assert round_row.result["result"]["content"] == child_summary
            completed_round_result = deepcopy(round_row.result)
            assert parent_work is not None
            assert parent_work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
            assert parent_work.locked_by is None
            assert parent_work.lock_until is None
            assert sibling_work is not None
            assert sibling_work.status == SessionReplyWorkStatus.READY_FOR_LLM
            assert parent_terminal is not None
            assert parent_terminal.status == TerminalSessionStatus.STARTING
            assert parent_terminal.creator_work_id == parent_work_id
            assert parent_terminal.creator_work_identity == parent_work_identity
            assert seeded_parent_terminal is not None
            assert seeded_parent_terminal.status == TerminalSessionStatus.STARTING
            assert sibling_terminal is not None
            assert sibling_terminal.status == TerminalSessionStatus.STARTING
            assert observer is not None
            assert observer.status == BackgroundTaskStatus.PENDING
            assert observer.auto_reply is True
            assert parent_task is not None and parent_task.status == BackgroundTaskStatus.PENDING
            assert sibling_task is not None and sibling_task.status == BackgroundTaskStatus.PENDING

        timeout_content = {
            "terminal_session_id": parent_terminal_id,
            "event": "timeout",
            "after_offset": 0,
            "next_offset": 0,
            "latest_offset": 0,
            "session_status": TerminalSessionStatus.STARTING.value,
            "exit_code": None,
            "failure_reason": None,
            "output": "",
            "start_offset": 0,
            "output_truncated": False,
            "eof": False,
            "condition": "process_exit",
            "matched": False,
        }
        async with runtime.factory() as db:
            claimed_observer = await background_task_crud.try_claim(
                db,
                task_id=parent_observer_id,
                worker_id=observer_worker_id,
                lease_seconds=300,
            )
            assert claimed_observer is not None
            assert await complete_terminal_watch_round(
                db,
                task=claimed_observer,
                worker_id=observer_worker_id,
                content=timeout_content,
            )
            completed_observer = await db.get(BackgroundTask, parent_observer_id)
            assert completed_observer is not None
            assert completed_observer.status == BackgroundTaskStatus.SUCCEEDED
            next_observer_id = completed_observer.extra.get("next_auto_watch_task_id")
            assert isinstance(next_observer_id, int)
            assert await route_terminal_auto_watch_reply(db, completed_observer) is True
            await db.commit()

        async with runtime.factory() as db:
            child_work = await db.get(SessionReplyWorkItem, child_work_id)
            round_row = await db.get(SubagentWork, child_work_id)
            child_result_message = await db.get(Message, child_result_message_id)
            parent_work = await db.get(SessionReplyWorkItem, parent_work_id)
            sibling_work = await db.get(SessionReplyWorkItem, sibling_work_id)
            parent_terminal = await db.get(TerminalSession, parent_terminal_id)
            seeded_parent_terminal = await db.get(TerminalSession, seeded_parent_terminal_id)
            sibling_terminal = await db.get(TerminalSession, sibling_terminal_id)
            completed_observer = await db.get(BackgroundTask, parent_observer_id)
            next_observer = await db.get(BackgroundTask, next_observer_id)
            parent_task = await db.get(BackgroundTask, parent_task_id)
            sibling_task = await db.get(BackgroundTask, sibling_task_id)
            assert child_work is not None
            assert child_work.status == SessionReplyWorkStatus.SUCCEEDED
            assert child_work.result_message_id == child_result_message_id
            assert child_result_message is not None
            assert child_result_message.content == child_summary
            assert round_row is not None
            assert round_row.result == completed_round_result
            assert parent_work is not None
            assert parent_work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
            assert sibling_work is not None
            assert sibling_work.status == SessionReplyWorkStatus.READY_FOR_LLM
            assert parent_terminal is not None
            assert parent_terminal.status == TerminalSessionStatus.STARTING
            assert parent_terminal.creator_work_id == parent_work_id
            assert parent_terminal.creator_work_identity == parent_work_identity
            assert seeded_parent_terminal is not None
            assert seeded_parent_terminal.status == TerminalSessionStatus.STARTING
            assert sibling_terminal is not None
            assert sibling_terminal.status == TerminalSessionStatus.STARTING
            assert completed_observer is not None
            assert completed_observer.status == BackgroundTaskStatus.SUCCEEDED
            child_delivery = get_terminal_watch_deliveries(completed_observer).get(str(child_work_id))
            assert child_delivery is not None
            assert child_delivery["identity"] == child_work.dedupe_key
            assert child_delivery["consumed"] is True
            assert child_delivery["routed"] is True
            assert next_observer is not None
            assert next_observer.status == BackgroundTaskStatus.PENDING
            assert parent_task is not None and parent_task.status == BackgroundTaskStatus.PENDING
            assert sibling_task is not None and sibling_task.status == BackgroundTaskStatus.PENDING


@pytest.mark.asyncio
async def test_subagent_completion_reclaims_child_terminal_after_observer_origin_rebind(image_chat_runtime, tmp_path: Path) -> None:
    case = "child-terminal-observer-origin-rebind"
    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        (parent_work_id, child_work_id, _sibling_work_id, _subagent_id, parent_task_id, sibling_task_id, parent_terminal_id, sibling_terminal_id, auto_observer_id, terminal_session_id) = await _start_interactive_child_round(runtime, tmp_path, case=case, command="echo SHARED_CHILD_TERMINAL")

        async with runtime.factory() as db:
            child = await db.get(SessionReplyWorkItem, child_work_id)
            parent = await db.get(SessionReplyWorkItem, parent_work_id)
            terminal = await db.get(TerminalSession, terminal_session_id)
            assert child is not None and parent is not None and terminal is not None
            child_identity = child.dedupe_key
            parent_identity = parent.dedupe_key
            assert terminal.creator_work_id == child_work_id
            assert terminal.creator_work_identity == child_identity
            subscription = await create_terminal_watch_subscription(
                db,
                uid=runtime.uid,
                session_id=runtime.session_id,
                profile_id=runtime.profile.id,
                tool_call_id=f"shared-subscription-{case}",
                arguments={"terminal_session_id": terminal_session_id, "after_offset": 0, "condition": "process_exit"},
                extra={"origin_work_id": parent_work_id, "origin_work_identity": parent_identity},
            )
            assert subscription is not None and subscription.id is not None
            subscription_id = subscription.id
            await db.commit()

        async with runtime.factory() as db:
            observer = await db.get(BackgroundTask, auto_observer_id)
            assert observer is not None and observer.status == BackgroundTaskStatus.PENDING
            assert observer.extra["origin_work_id"] == parent_work_id
            assert observer.extra["origin_work_identity"] == parent_identity
            worker_id = "shared-child-terminal-observer"
            claimed = await background_task_crud.try_claim(db, task_id=auto_observer_id, worker_id=worker_id, lease_seconds=300)
            assert claimed is not None
            assert await complete_terminal_watch_round(
                db,
                task=claimed,
                worker_id=worker_id,
                content={
                    "terminal_session_id": terminal_session_id,
                    "event": "timeout",
                    "after_offset": 0,
                    "next_offset": 0,
                    "latest_offset": 0,
                    "start_offset": 0,
                    "session_status": TerminalSessionStatus.STARTING.value,
                    "exit_code": None,
                    "failure_reason": None,
                    "output": "",
                    "output_truncated": False,
                    "eof": False,
                    "condition": "process_exit",
                    "matched": False,
                },
            )
            await db.refresh(claimed)
            next_observer_id = claimed.extra["next_auto_watch_task_id"]
            successor = await db.get(BackgroundTask, next_observer_id)
            assert successor is not None and successor.status == BackgroundTaskStatus.PENDING
            assert successor.extra["origin_work_id"] == parent_work_id
            assert successor.extra["origin_work_identity"] == parent_identity
            deliveries = get_terminal_watch_deliveries(claimed)
            assert deliveries[str(parent_work_id)]["identity"] == parent_identity
            assert deliveries[str(child_work_id)]["identity"] == child_identity
            terminal = await db.get(TerminalSession, terminal_session_id)
            assert terminal is not None
            assert terminal.creator_work_id == child_work_id
            assert terminal.creator_work_identity == child_identity
            await db.commit()

        summary = "Child result preserved after shared observer origin changed."
        async with runtime.factory() as db:
            child = await db.get(SessionReplyWorkItem, child_work_id)
            assert child is not None
            await _save_subagent_success(db, work=child, content=summary, skip_reply=False)
            assert await finish_child_work(db, work=child) is True
            await db.commit()

        async with runtime.factory() as db:
            assert await db.get(TerminalSession, terminal_session_id) is None
            original = await db.get(BackgroundTask, auto_observer_id)
            successor = await db.get(BackgroundTask, next_observer_id)
            subscription = await db.get(BackgroundTask, subscription_id)
            assert original is not None and original.status == BackgroundTaskStatus.SUCCEEDED
            assert original.auto_reply is False and original.reply_status == BackgroundTaskReplyStatus.NONE
            assert successor is not None and successor.status == BackgroundTaskStatus.CANCELLED
            assert successor.auto_reply is False and successor.reply_status == BackgroundTaskReplyStatus.NONE
            assert subscription is not None and subscription.status == BackgroundTaskStatus.CANCELLED
            assert subscription.auto_reply is False and subscription.reply_status == BackgroundTaskReplyStatus.NONE
            child = await db.get(SessionReplyWorkItem, child_work_id)
            round_row = await db.get(SubagentWork, child_work_id)
            assert child is not None and child.status == SessionReplyWorkStatus.SUCCEEDED
            assert round_row is not None and round_row.result is not None
            assert round_row.result["completed"] is True
            assert round_row.result["result"]["content"] == summary
            for unrelated_terminal_id in (parent_terminal_id, sibling_terminal_id):
                unrelated_terminal = await db.get(TerminalSession, unrelated_terminal_id)
                assert unrelated_terminal is not None and unrelated_terminal.status == TerminalSessionStatus.STARTING
            for unrelated_task_id in (parent_task_id, sibling_task_id):
                unrelated_task = await db.get(BackgroundTask, unrelated_task_id)
                assert unrelated_task is not None and unrelated_task.status == BackgroundTaskStatus.PENDING


@pytest.mark.asyncio
async def test_subagent_shell_completion_preserves_result_during_confirmed_continuation(image_chat_runtime, tmp_path: Path) -> None:
    case = "confirmed-continuation-terminal-result"
    output = f"unread terminal output marker for {case}\n"
    output_size = len(output.encode("utf-8"))
    claim_token = "confirmed-continuation-test-claim"

    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        (
            _parent_work_id,
            root_work_id,
            _sibling_work_id,
            subagent_id,
            _parent_task_id,
            _sibling_task_id,
            _parent_terminal_id,
            _sibling_terminal_id,
            observer_id,
            terminal_session_id,
        ) = await _start_interactive_child_round(
            runtime,
            tmp_path,
            case=case,
            command=f"unused interactive command {case}",
        )

        async with runtime.factory() as db:
            child = await db.get(SessionReplyWorkItem, root_work_id)
            round_row = await db.get(SubagentWork, root_work_id)
            assert child is not None and child.subagent_id == subagent_id
            assert round_row is not None

            tool_call = InternalToolCall(
                id=f"confirmed-file-write-{case}",
                name=FILE_TOOL_NAME,
                arguments={
                    "operation": "write",
                    "path": str(tmp_path / f"{case}-virtual.txt"),
                    "content": "This approved write is recorded but must not be executed.",
                },
            )
            source_message = Message(
                uid=runtime.uid,
                session_id=runtime.session_id,
                profile_id=runtime.profile.id,
                work_id=root_work_id,
                role=MessageRole.ASSISTANT,
                type=MessageType.TOOL_CALL,
                content=InternalMessage(role=MessageRole.ASSISTANT, tool_calls=[tool_call]).model_dump_json(),
            )
            db.add(source_message)
            await db.flush()
            assert source_message.id is not None

            audit_record = await _create_child_audit_record(
                db,
                runtime=runtime,
                work=child,
                tmp_path=tmp_path,
                status=AuditRecordStatus.EXECUTING,
            )
            audit_record.source_assistant_message_id = source_message.id
            audit_record.execution_claim_token = claim_token
            db.add(audit_record)

            confirmation_message = Message(
                uid=runtime.uid,
                session_id=runtime.session_id,
                profile_id=runtime.profile.id,
                work_id=root_work_id,
                role=MessageRole.ASSISTANT,
                type=MessageType.AUDIT_CONFIRMATION,
                audit_record_id=audit_record.id,
                content=json.dumps(
                    {
                        "audit_record_id": audit_record.id,
                        "status": AuditRecordStatus.EXECUTING.value,
                    }
                ),
            )
            db.add(confirmation_message)
            await db.flush()
            assert confirmation_message.id is not None

            child.status = SessionReplyWorkStatus.SUCCEEDED
            child.result_message_id = confirmation_message.id
            child.locked_by = None
            child.lock_until = None
            db.add(child)

            continuation, created = await session_reply_work_item_crud.enqueue(
                db,
                uid=runtime.uid,
                session_id=runtime.session_id,
                profile_id=runtime.profile.id,
                work_type=SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                source_type=SessionReplySourceType.AUDIT_RECORD,
                source_id=audit_record.id,
                work_category=SessionReplyWorkCategory.SUBAGENT,
                dedupe_key=f"confirmed-audit:{audit_record.id}",
                commit=False,
            )
            assert created and continuation.id is not None
            continuation.subagent_id = child.subagent_id
            continuation_state = dict(continuation.execution_state)
            continuation_state.update(
                {
                    "child_work_id": root_work_id,
                    "audit_claim_token": claim_token,
                }
            )
            continuation.execution_state = continuation_state
            db.add(continuation)

            round_row.current_work_id = continuation.id
            round_row.waiting_confirmation = False
            db.add(round_row)
            continuation_id = continuation.id
            await db.commit()

        async with runtime.factory() as db:
            terminal = await db.get(TerminalSession, terminal_session_id)
            assert terminal is not None
            terminal.status = TerminalSessionStatus.EXITED
            terminal.exit_code = 0
            terminal.failure_reason = None
            terminal.oldest_output_offset = 0
            terminal.next_output_offset = output_size
            terminal.oldest_output_sequence = 1
            terminal.next_output_sequence = 2
            db.add(terminal)

            observer = await persist_terminal_completion(
                db,
                terminal_session=terminal,
                content={
                    "terminal_session_id": terminal_session_id,
                    "event": "process_exit",
                    "after_offset": 0,
                    "next_offset": output_size,
                    "latest_offset": output_size,
                    "session_status": TerminalSessionStatus.EXITED.value,
                    "exit_code": 0,
                    "failure_reason": None,
                    "output": output,
                    "start_offset": 0,
                    "output_truncated": False,
                    "eof": True,
                    "condition": "process_exit",
                    "matched": True,
                },
                command_results={},
            )
            assert observer is not None and observer.id == observer_id
            assert observer.extra["origin_work_id"] == root_work_id
            await cleanup_terminal_session(
                db,
                terminal_session=terminal,
                process_closed=True,
                cancel_watch=False,
                failure_reason="terminal process exited naturally",
            )
            await db.commit()

        async with runtime.factory() as db:
            round_row = await db.get(SubagentWork, root_work_id)
            continuation = await db.get(SessionReplyWorkItem, continuation_id)
            origin_work = await db.get(SessionReplyWorkItem, root_work_id)
            observer = await db.get(BackgroundTask, observer_id)
            assert round_row is not None and round_row.current_work_id == continuation_id
            assert round_row.result is None
            assert continuation is not None and continuation.id != root_work_id
            assert origin_work is not None
            assert continuation.status == SessionReplyWorkStatus.READY_FOR_LLM
            assert observer is not None
            origin_delivery = get_terminal_watch_deliveries(observer).get(str(root_work_id))
            assert origin_delivery is not None and origin_delivery["consumed"] is False

            assert await route_terminal_auto_watch_reply(db, observer) is True
            await db.commit()

        async with runtime.factory() as db:
            round_row = await db.get(SubagentWork, root_work_id)
            continuation = await db.get(SessionReplyWorkItem, continuation_id)
            observer = await db.get(BackgroundTask, observer_id)
            assert round_row is not None
            assert round_row.result is None
            assert round_row.current_work_id == continuation_id
            assert continuation is not None
            assert continuation.status == SessionReplyWorkStatus.READY_FOR_LLM
            assert observer is not None
            assert observer.auto_reply is True
            assert observer.reply_status == BackgroundTaskReplyStatus.PENDING
            result_content = observer.result.get("content")
            assert result_content is not None
            assert result_content["event"] == "process_exit"
            assert result_content["output"] == output
            origin_delivery = get_terminal_watch_deliveries(observer).get(str(root_work_id))
            assert origin_delivery is not None
            assert origin_delivery["routed"] is True
            assert origin_delivery["consumed"] is False
