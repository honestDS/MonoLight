import asyncio
import json
import shlex
import subprocess
import sys
import threading
from collections.abc import AsyncGenerator
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlmodel import select

import app.core.audit.service as audit_service_module
import app.core.background_tasks.terminal_watch_coordinator as terminal_watch_coordinator_module
import app.core.background_tasks.terminal_watch_reply as terminal_watch_reply_module
import app.core.confirmation.events as confirmation_events_module
import app.core.confirmation.service as confirmation_service_module
import app.core.dispatchers.background as background_module
import app.core.dispatchers.dispatcher as dispatcher_module
import app.core.dispatchers.interactive_tools as interactive_tools_module
import app.core.session_reply_queue.consumer as session_reply_consumer_module
import app.core.session_reply_queue.executor_audit as executor_audit_module
import app.core.session_reply_queue.executor_lifecycle as executor_lifecycle_module
import app.core.session_reply_queue.executor_replies as executor_replies_module
import app.core.terminal.session_runtime_commands as terminal_session_runtime_commands_module
import app.core.terminal.session_runtime_core as terminal_session_runtime_core_module
import app.core.terminal.session_runtime_state as terminal_session_runtime_state_module
import app.core.terminal.worker_coordinator as terminal_worker_coordinator_module
from app.core.audit.integrity import build_tool_round_integrity_snapshot
from app.core.confirmation.persistence import persist_pending_confirmation_bundle
from app.core.constants import (
    ERR_TERMINAL_COMMAND_REQUEST_CONFLICT,
    ERR_TERMINAL_COMMAND_TIMEOUT,
    ERR_TOOL_EXECUTION_TIMEOUT,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    SHELL_TOOL_NAME,
    TOOL_WORKFLOW_FOREGROUND,
    TOOL_WORKFLOW_SCHEDULED_TASK,
)
from app.core.context import ContextManager
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.i18n import t
from app.core.session_reply_queue import executor_confirmed as executor_confirmed_module
from app.core.session_reply_queue.executor_common import _result_message_dedupe_key
from app.core.session_reply_queue.manager import session_reply_queue_manager
from app.core.terminal.audit_lifecycle import finalize_terminal_session_audit
from app.core.terminal.manager import TerminalWorkerCoordinator, terminal_session_manager
from app.core.terminal.schemas import ALL_TERMINAL_ACTIONS, TerminalSessionStatus
from app.core.tools.file_tool import FILE_TOOL_SCHEMA
from app.core.tools.file_tool import executor as file_tool_executor_module
from app.core.utils.dispatcher.process_single_tool import get_tool_execution_status, process_single_tool
from app.core.utils.dispatcher.save_assistant_message import save_assistant_message
from app.core.utils.dispatcher.save_message import save_message
from app.core.utils.dispatcher.save_tool_response import save_tool_response
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.core.utils.reply_activity import create_reply_phase_notifier
from app.core.utils.time import get_local_time
from app.models.audit import (
    AuditDecision,
    AuditExecutionRecord,
    AuditExecutionStatus,
    AuditRecord,
    AuditRecordStatus,
    AuditToolConclusion,
    AuditToolDetail,
    AuditToolResultVersion,
)
from app.models.background_task import BackgroundTask
from app.models.message import InternalMessage, InternalResponse, InternalToolCall, Message, MessageRole, MessageType
from app.models.profile import Profile, ProfileConfig
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from app.models.terminal_session import TerminalControlCommand, TerminalControlCommandStatus, TerminalSession
from tests.unit.response_test_support import audit_confirmation_payload, pending_audit_tool_result


@pytest_asyncio.fixture
async def tool_timeout_session_factory(
    database_factory,
) -> AsyncGenerator[async_sessionmaker[AsyncSession]]:
    async with database_factory(foreign_keys=True) as session_factory:
        yield session_factory


def _profile_config(tmp_path: Path) -> ProfileConfig:
    return ProfileConfig.model_validate(
        {
            "channel": {
                "chat_channel": {
                    "rules": [
                        {
                            "channel_id": 1,
                            "model_id": "timeout-model",
                            "priority": 1,
                            "weight": 1,
                        }
                    ]
                }
            },
            "security": {},
            "tool": {
                "enabled_tools": ["file_tool"],
                "tool_timeout": 0.05,
                "allowed_operation_dirs": [str(tmp_path)],
            },
            "other": {},
            "memory": {"enabled": False},
        }
    )


def _tool_arguments(operation: str) -> dict[str, object]:
    arguments: dict[str, object] = {"operation": operation, "path": "target.txt"}
    if operation == "write":
        arguments["content"] = "new\n"
    elif operation == "edit":
        arguments.update(old_text="old", new_text="new")
    else:
        arguments["patch"] = "@@\n-old\n+new"
    return arguments


async def _seed_pending_confirmation(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    tmp_path: Path,
    operation: str,
    exhausted_budget: bool,
    tool_call: InternalToolCall | None = None,
    initial_user_message: str | None = None,
) -> int:
    uid = "timeout-owner"
    session_id = "timeout-session"
    if tool_call is None:
        tool_call = InternalToolCall(
            id="original-file-call",
            name="file_tool",
            arguments=_tool_arguments(operation),
        )
    cfg = _profile_config(tmp_path)
    if tool_call.name == "terminal_tool":
        cfg.tool.enabled_tools = ["execute_shell"]
    integrity = build_tool_round_integrity_snapshot(
        tool_calls=[{"id": tool_call.id, "name": tool_call.name, "arguments": tool_call.arguments}],
        uid=uid,
        session_id=session_id,
        working_directory=tmp_path,
    )

    async with session_factory() as db:
        db.add(Profile(id=1, uid=uid, name="timeout profile", configs=cfg.model_dump(mode="json")))
        db.add(
            ChatSession(
                session_id=session_id,
                uid=uid,
                profile_id=1,
                llm_request_metadata={
                    "input_tokens": 10000 if exhausted_budget else 100,
                    "input_tokens_source": "provider",
                    "context_window_tokens": 4000,
                    "max_output_tokens": 512,
                },
            )
        )
        await db.flush()

        if initial_user_message is not None:
            db.add(
                Message(
                    session_id=session_id,
                    uid=uid,
                    profile_id=1,
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content=initial_user_message,
                    is_processed=True,
                )
            )
            await db.flush()

        source = Message(
            session_id=session_id,
            uid=uid,
            profile_id=1,
            role=MessageRole.ASSISTANT,
            type=MessageType.TOOL_CALL,
            content=InternalMessage(role=MessageRole.ASSISTANT, tool_calls=[tool_call]).model_dump_json(exclude_none=True),
            is_processed=True,
        )
        db.add(source)
        await db.flush()

        record = AuditRecord(
            uid=uid,
            operator_username=uid,
            session_id=session_id,
            source="http",
            language="zh",
            status=AuditRecordStatus.PENDING,
            source_assistant_message_id=source.id,
            working_directory=str(tmp_path),
            round_arguments_hash=integrity.round_sha256,
            tool_count=1,
            intent_summary="file timeout audit",
            pending_at=get_local_time(),
            expires_at=get_local_time() + timedelta(hours=1),
        )
        db.add(record)
        await db.flush()
        db.add(
            AuditToolDetail(
                audit_record_id=record.id,
                original_tool_call_id=tool_call.id,
                turn_index=0,
                tool_name=tool_call.name,
                conclusion=AuditToolConclusion.PENDING,
                score=1,
                reason="file timeout audit",
                arguments_hash=integrity.tool_calls[0].arguments_sha256,
                arguments_summary=json.dumps(tool_call.arguments, ensure_ascii=False),
                file_snapshots=[],
            )
        )
        await db.flush()

        await persist_pending_confirmation_bundle(
            db,
            audit_record_id=record.id,
            uid=uid,
            session_id=session_id,
            profile_id=1,
            tool_results=[pending_audit_tool_result(tool_call.id)],
            confirmation_payload=audit_confirmation_payload(
                record.id,
                summary=record.intent_summary,
                risk=1,
                expires_at=record.expires_at.isoformat(),
                timeout_seconds=3600,
                locale=record.language,
            ),
            dedupe_key=f"audit-confirmation:{record.id}",
        )
        assert record.id is not None
        return record.id


async def _seed_unconfirmed_round(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    tmp_path: Path,
    exhausted_budget: bool,
):
    uid = "timeout-owner"
    session_id = "timeout-session"
    cfg = _profile_config(tmp_path)
    cfg.security.audit_channel_id = 1
    cfg.security.audit_model_id = "audit-model"
    cfg.security.audit_threshold = 0
    assistant_message = InternalMessage(
        role=MessageRole.ASSISTANT,
        tool_calls=[
            InternalToolCall(
                id="unconfirmed-file-call",
                name="file_tool",
                arguments=_tool_arguments("write"),
            )
        ],
    )

    async with session_factory() as db:
        profile = Profile(id=1, uid=uid, name="timeout profile", configs=cfg.model_dump(mode="json"))
        db.add(profile)
        db.add(
            ChatSession(
                session_id=session_id,
                uid=uid,
                profile_id=1,
                llm_request_metadata={
                    "input_tokens": 10000 if exhausted_budget else 100,
                    "input_tokens_source": "provider",
                    "context_window_tokens": 4000,
                    "max_output_tokens": 512,
                },
            )
        )
        await db.flush()
        source_message = Message(
            session_id=session_id,
            uid=uid,
            profile_id=1,
            role=MessageRole.ASSISTANT,
            type=MessageType.TOOL_CALL,
            content=assistant_message.model_dump_json(exclude_none=True),
            is_processed=True,
        )
        db.add(source_message)
        await db.commit()
        assert profile.id == 1
        assert source_message.id is not None
        assistant_message.id = source_message.id
        return cfg, profile, assistant_message, source_message


def _install_blocking_operation(monkeypatch: pytest.MonkeyPatch, operation: str):
    function_name = {
        "write": "write_file",
        "edit": "edit_file",
        "patch": "patch_file",
    }[operation]
    original = getattr(file_tool_executor_module, function_name)
    release = threading.Event()
    started = asyncio.Event()
    finished = asyncio.Event()
    loop = asyncio.get_running_loop()

    def blocking_operation(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        try:
            if not release.wait(timeout=10):
                raise AssertionError("timed out waiting for file-tool release")
            return original(*args, **kwargs)
        finally:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(file_tool_executor_module, function_name, blocking_operation)
    return release, started, finished


async def _read_audit_state(session_factory, audit_record_id: int):
    async with session_factory() as db:
        record = await db.get(AuditRecord, audit_record_id)
        executions = list((await db.execute(select(AuditExecutionRecord).where(AuditExecutionRecord.audit_record_id == audit_record_id).order_by(AuditExecutionRecord.id))).scalars().all())
        confirmation_card = (
            (
                await db.execute(
                    select(Message).where(
                        Message.session_id == "timeout-session",
                        Message.uid == "timeout-owner",
                        Message.type == MessageType.AUDIT_CONFIRMATION,
                    )
                )
            )
            .scalars()
            .one()
        )
        tool_messages = list(
            (
                await db.execute(
                    select(Message)
                    .where(
                        Message.audit_record_id == audit_record_id,
                        Message.type == MessageType.TOOL_RESULT,
                    )
                    .order_by(Message.id)
                )
            )
            .scalars()
            .all()
        )
        versions = list((await db.execute(select(AuditToolResultVersion).where(AuditToolResultVersion.audit_record_id == audit_record_id).order_by(AuditToolResultVersion.version_no))).scalars().all())
        return record, executions, confirmation_card, tool_messages, versions


async def _read_unconfirmed_audit_state(session_factory):
    async with session_factory() as db:
        records = list(
            (
                await db.execute(
                    select(AuditRecord)
                    .where(
                        AuditRecord.uid == "timeout-owner",
                        AuditRecord.session_id == "timeout-session",
                    )
                    .order_by(AuditRecord.id)
                )
            )
            .scalars()
            .all()
        )
        executions = []
        if records and records[0].id is not None:
            executions = list((await db.execute(select(AuditExecutionRecord).where(AuditExecutionRecord.audit_record_id == records[0].id).order_by(AuditExecutionRecord.id))).scalars().all())
        tool_messages = list(
            (
                await db.execute(
                    select(Message)
                    .where(
                        Message.uid == "timeout-owner",
                        Message.session_id == "timeout-session",
                        Message.type == MessageType.TOOL_RESULT,
                    )
                    .order_by(Message.id)
                )
            )
            .scalars()
            .all()
        )
        return records, executions, tool_messages


def _install_isolated_auditor(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async def fake_call_auditor(_db, _cfg, request_payload, _working_directory, *, read_budget=None):
        return (
            {"messages": []},
            {
                "parsed": {
                    "results": [
                        {
                            "tool_call_id": item["tool_call_id"],
                            "score": 0,
                            "reason": "automatic pass",
                            "deny": False,
                            "file_checks": [],
                        }
                        for item in request_payload["tool_calls"]
                    ]
                },
                "file_reads": [],
            },
        )

    original_persist_prepared_audit_round = confirmation_service_module.persist_prepared_audit_round

    async def persist_prepared_audit_round_in_test_root(db, **kwargs):
        return await original_persist_prepared_audit_round(
            db,
            audit_root=tmp_path / "audit",
            **kwargs,
        )

    monkeypatch.setattr(audit_service_module, "_call_auditor", fake_call_auditor)
    monkeypatch.setattr(confirmation_service_module, "persist_prepared_audit_round", persist_prepared_audit_round_in_test_root)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["write", "edit", "patch"])
@pytest.mark.parametrize("exhausted_budget", [False, True])
async def test_file_tool_timeout_persists_execution_unknown_audit_state(
    tool_timeout_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    operation: str,
    exhausted_budget: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "temp" / "temp_timeout-owner" / "target.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("old\n", encoding="utf-8")
    audit_record_id = await _seed_pending_confirmation(
        tool_timeout_session_factory,
        tmp_path=tmp_path,
        operation=operation,
        exhausted_budget=exhausted_budget,
    )

    async def fake_dispatch_interactive_work(*_args, **_kwargs):
        return {"content": "confirmed continuation", "history": [], "files": []}

    monkeypatch.setattr(executor_confirmed_module, "_dispatch_interactive_work", fake_dispatch_interactive_work)
    release, started, finished = _install_blocking_operation(monkeypatch, operation)
    execution_task: asyncio.Task | None = None

    try:
        async with tool_timeout_session_factory() as db:
            profile = await db.get(Profile, 1)
            assert profile is not None
            _message, submitted_work, submission_status, _events = await session_reply_queue_manager.submit_user_message(
                db,
                uid="timeout-owner",
                session_id="timeout-session",
                profile=profile,
                message="approve",
                attachments=None,
                source="http",
            )
        assert submission_status == "approved"
        assert submitted_work.work_type == SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION

        async with tool_timeout_session_factory() as db:
            claimed = await session_reply_work_item_crud.claim_next(
                db,
                worker_id="timeout-worker",
                lease_seconds=300,
            )
        assert claimed is not None
        assert claimed.status == SessionReplyWorkStatus.RUNNING

        async with tool_timeout_session_factory() as worker_db:
            worker_db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed.id, "timeout-worker")
            execution_task = asyncio.create_task(executor_confirmed_module._execute_confirmed_tools(worker_db, claimed, "timeout-worker"))
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                await asyncio.wait_for(execution_task, timeout=5)
            except BaseException:
                execution_task.cancel()
                await asyncio.gather(execution_task, return_exceptions=True)
                raise

        assert not release.is_set()
        assert not finished.is_set()
        assert target.read_text(encoding="utf-8") == "old\n"

        record, executions, card, tool_messages, versions = await _read_audit_state(
            tool_timeout_session_factory,
            audit_record_id,
        )
        assert record is not None
        assert record.status == AuditRecordStatus.EXECUTION_UNKNOWN
        assert len(executions) == 1
        assert executions[0].attempt_no == 1
        assert executions[0].status == AuditExecutionStatus.EXECUTION_UNKNOWN
        assert json.loads(card.content or "{}")["status"] == AuditRecordStatus.EXECUTION_UNKNOWN.value
        assert len(tool_messages) == 1
        assert len(versions) == 3

        (stored_message,) = parse_db_messages_to_internal(tool_messages)
        stored_version = InternalMessage.model_validate_json(versions[-1].content)
        assert stored_message.id == tool_messages[0].id
        assert stored_message.role == MessageRole.TOOL
        assert stored_message.tool_call_id == "original-file-call"
        assert stored_message.tool_execution_status == "execution_unknown"
        assert get_tool_execution_status(stored_message) == "execution_unknown"
        assert stored_version.tool_execution_status == "execution_unknown"
        payload = json.loads(stored_version.content or "{}")
        assert payload["status"] == AuditRecordStatus.EXECUTION_UNKNOWN.value
        assert payload["error_code"] == ERR_TOOL_EXECUTION_TIMEOUT
        assert payload["confirmation_decision"] == "approve"
    finally:
        release.set()
        if execution_task is not None and not execution_task.done():
            execution_task.cancel()
        if execution_task is not None:
            await asyncio.gather(execution_task, return_exceptions=True)
        if started.is_set() and not finished.is_set():
            await asyncio.wait_for(finished.wait(), timeout=5)

    assert target.read_text(encoding="utf-8") == "new\n"
    record, executions, _card, _tool_messages, _versions = await _read_audit_state(
        tool_timeout_session_factory,
        audit_record_id,
    )
    assert record is not None
    assert record.status == AuditRecordStatus.EXECUTION_UNKNOWN
    assert len(executions) == 1
    assert executions[0].attempt_no == 1
    assert executions[0].status == AuditExecutionStatus.EXECUTION_UNKNOWN


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform not in {"win32", "linux"}, reason="real PTY integration requires Windows or Linux")
@pytest.mark.parametrize(
    ("input_arguments", "data_expected"),
    [
        pytest.param({"data": "audited input\n"}, "audited input\n", id="raw"),
        pytest.param({"lines": ["审计输入", "", r"literal\ntext"]}, "审计输入\n\nliteral\\ntext\n", id="lines"),
    ],
)
async def test_terminal_write_timeout_recovers_unknown_audit_and_late_command_result(
    tool_timeout_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    input_arguments: dict[str, str | list[str]],
    data_expected: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    terminal_session_id = "0123456789abcdef0123456789abcdef"
    script_path = tmp_path / "wait_for_terminal_input.py"
    await asyncio.to_thread(
        script_path.write_text,
        "import sys\nimport time\nsys.stdin.readline()\ntime.sleep(60)\n",
        encoding="utf-8",
    )
    argv = [sys.executable, str(script_path)]
    command = subprocess.list2cmdline(argv) if sys.platform == "win32" else shlex.join(argv)
    source_tool_call = InternalToolCall(
        id="original-terminal-call",
        name="terminal_tool",
        arguments={"operation": "write", "terminal_session_id": terminal_session_id, **input_arguments},
    )
    audit_record_id = await _seed_pending_confirmation(
        tool_timeout_session_factory,
        tmp_path=tmp_path,
        operation="write",
        exhausted_budget=False,
        tool_call=source_tool_call,
        initial_user_message="start the interactive terminal",
    )

    for module in (
        session_reply_consumer_module,
        executor_audit_module,
        executor_lifecycle_module,
        terminal_worker_coordinator_module,
        terminal_session_runtime_core_module,
        terminal_session_runtime_state_module,
        terminal_session_runtime_commands_module,
    ):
        monkeypatch.setattr(module, "AsyncSessionLocal", tool_timeout_session_factory)

    async def noop_send_session_event(*_args, **_kwargs):
        return None

    monkeypatch.setattr(executor_lifecycle_module, "send_session_event", noop_send_session_event)

    async with tool_timeout_session_factory() as db:
        terminal_session = await terminal_session_manager.create_session(
            db,
            uid="timeout-owner",
            session_id="timeout-session",
            profile_id=1,
            original_tool_call_id=source_tool_call.id,
            audit_record_id=None,
            audit_execution_record_id=None,
            command=command,
            working_directory=str(tmp_path),
            allowed_actions=ALL_TERMINAL_ACTIONS,
            terminal_session_id=terminal_session_id,
        )
    assert terminal_session.audit_record_id is None
    assert terminal_session.audit_execution_record_id is None

    observed_request_ids: list[str] = []

    async def reload_confirmed_tool_history(db, *, work, **_kwargs):
        profile = await db.get(Profile, work.profile_id)
        assert profile is not None
        history = await ContextManager.get_messages(
            db,
            work.session_id,
            work.uid,
            profile,
            current_message="approve",
        )
        (tool_result,) = [message for message in history if message.role == MessageRole.TOOL]
        assert tool_result.tool_call_id == source_tool_call.id
        assert tool_result.tool_execution_status == "execution_unknown"
        assert get_tool_execution_status(tool_result) == "execution_unknown"
        payload = json.loads(tool_result.content or "{}")
        assert payload["status"] == "execution_unknown"
        assert payload["tool_name"] == "terminal_tool"
        assert payload["terminal_session_id"] == terminal_session_id
        assert payload["error_code"] == ERR_TERMINAL_COMMAND_TIMEOUT
        assert isinstance(payload["error"], str) and payload["error"]
        assert payload["confirmation_decision"] == "approve"
        request_id = payload["request_id"]
        assert isinstance(request_id, str) and request_id
        observed_request_ids.append(request_id)
        return {"content": "confirmed continuation", "history": [], "files": []}

    monkeypatch.setattr(executor_confirmed_module, "_dispatch_interactive_work", reload_confirmed_tool_history)

    async with tool_timeout_session_factory() as db:
        profile = await db.get(Profile, 1)
        assert profile is not None
        _message, submitted_work, submission_status, _events = await session_reply_queue_manager.submit_user_message(
            db,
            uid="timeout-owner",
            session_id="timeout-session",
            profile=profile,
            message="approve",
            attachments=None,
            source="http",
        )
    assert submission_status == "approved"
    assert submitted_work.work_type == SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION

    async with tool_timeout_session_factory() as db:
        claimed = await session_reply_work_item_crud.claim_next(
            db,
            worker_id="terminal-timeout-worker",
            lease_seconds=300,
        )
    assert claimed is not None
    assert claimed.status == SessionReplyWorkStatus.RUNNING
    assert claimed.id is not None

    async with tool_timeout_session_factory() as worker_db:
        worker_db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed.id, "terminal-timeout-worker")
        response = await executor_confirmed_module._execute_confirmed_tools(
            worker_db,
            claimed,
            "terminal-timeout-worker",
        )
    assert response["content"] == "confirmed continuation"
    assert len(observed_request_ids) == 1
    request_id = observed_request_ids[0]

    def assert_unknown_audit_state(state, expected_request_id: str):
        record, executions, card, tool_messages, versions = state
        assert record is not None
        assert record.status == AuditRecordStatus.EXECUTION_UNKNOWN
        assert len(executions) == 1
        assert executions[0].attempt_no == 1
        assert executions[0].status == AuditExecutionStatus.EXECUTION_UNKNOWN
        assert executions[0].new_tool_call_id
        assert executions[0].new_tool_call_id != source_tool_call.id
        assert json.loads(card.content or "{}")["status"] == AuditRecordStatus.EXECUTION_UNKNOWN.value
        assert len(tool_messages) == 1
        (stored_message,) = parse_db_messages_to_internal(tool_messages)
        assert stored_message.id == tool_messages[0].id
        assert stored_message.role == MessageRole.TOOL
        assert stored_message.tool_call_id == source_tool_call.id
        assert stored_message.tool_execution_status == "execution_unknown"
        assert get_tool_execution_status(stored_message) == "execution_unknown"
        assert versions
        stored_version = InternalMessage.model_validate_json(versions[-1].content)
        assert stored_version.tool_call_id == source_tool_call.id
        assert stored_version.tool_execution_status == "execution_unknown"
        payload = json.loads(stored_version.content or "{}")
        assert payload["status"] == "execution_unknown"
        assert payload["terminal_session_id"] == terminal_session_id
        assert payload["request_id"] == expected_request_id
        assert payload["error_code"] == ERR_TERMINAL_COMMAND_TIMEOUT
        assert payload["confirmation_decision"] == "approve"
        return len(executions), len(tool_messages), len(versions), tool_messages[0].id, versions[-1].id

    initial_audit_state = await _read_audit_state(tool_timeout_session_factory, audit_record_id)
    audit_identity = assert_unknown_audit_state(initial_audit_state, request_id)
    async with tool_timeout_session_factory() as db:
        commands = list((await db.execute(select(TerminalControlCommand).where(TerminalControlCommand.terminal_session_id == terminal_session_id))).scalars().all())
    assert len(commands) == 1
    write_command = commands[0]
    assert write_command.id is not None
    assert write_command.request_id == request_id
    assert write_command.action.value == "write"
    assert write_command.status == TerminalControlCommandStatus.PENDING
    assert write_command.payload["data"] == data_expected

    async with tool_timeout_session_factory() as db:
        await db.execute(update(SessionReplyWorkItem).where(SessionReplyWorkItem.id == claimed.id).values(lock_until=0))
        await db.commit()
    consumer = session_reply_consumer_module.SessionReplyConsumer()
    await consumer._recover_expired()

    async with tool_timeout_session_factory() as db:
        recovered_work = await session_reply_work_item_crud.get(db, claimed.id)
        assert recovered_work is not None
        assert recovered_work.status == SessionReplyWorkStatus.FAILED
        assert recovered_work.status != SessionReplyWorkStatus.READY_FOR_LLM
        next_work = await session_reply_work_item_crud.claim_next(
            db,
            worker_id="terminal-timeout-retry-check",
            lease_seconds=300,
        )
        assert next_work is None
    recovered_audit_state = await _read_audit_state(tool_timeout_session_factory, audit_record_id)
    assert assert_unknown_audit_state(recovered_audit_state, request_id) == audit_identity
    await consumer._recover_expired()
    repeated_recovery_state = await _read_audit_state(tool_timeout_session_factory, audit_record_id)
    assert assert_unknown_audit_state(repeated_recovery_state, request_id) == audit_identity

    async with tool_timeout_session_factory() as db:
        profile = await db.get(Profile, 1)
        assert profile is not None
        recovered_history = await ContextManager.get_messages(
            db,
            "timeout-session",
            "timeout-owner",
            profile,
            current_message="resume after recovery",
        )
    (reloaded_tool_result,) = [message for message in recovered_history if message.role == MessageRole.TOOL]
    assert reloaded_tool_result.tool_call_id == source_tool_call.id
    assert reloaded_tool_result.tool_execution_status == "execution_unknown"
    reloaded_payload = json.loads(reloaded_tool_result.content or "{}")
    assert reloaded_payload["status"] == "execution_unknown"
    assert reloaded_payload["terminal_session_id"] == terminal_session_id
    assert reloaded_payload["request_id"] == request_id
    assert reloaded_payload["error_code"] == ERR_TERMINAL_COMMAND_TIMEOUT

    coordinator = TerminalWorkerCoordinator()
    try:
        coordinator.start()
        async with tool_timeout_session_factory() as db:
            late_write_result = await terminal_session_manager.wait_for_command_result(
                db,
                write_command.id,
                timeout_seconds=15,
            )
        assert late_write_result["bytes_written"] == len(data_expected.encode("utf-8"))
        assert isinstance(late_write_result["output_offset_before_write"], int)
        assert late_write_result["output_offset_before_write"] >= 0

        async with tool_timeout_session_factory() as db:
            profile = await db.get(Profile, 1)
            assert profile is not None
            cfg = ProfileConfig.model_validate(profile.configs)
            cfg.tool.tool_timeout = 10
            status_result = await process_single_tool(
                InternalToolCall(
                    id="terminal-read-after-timeout",
                    name="terminal_tool",
                    arguments={
                        "operation": "read",
                        "terminal_session_id": terminal_session_id,
                        "request_id": request_id,
                        "read_output": False,
                    },
                ),
                db,
                profile,
                cfg,
                [],
                "timeout-owner",
                "timeout-session",
                0,
                "timeout-owner",
                context_window_k=16,
            )
        status_payload = json.loads(status_result.content or "{}")
        write_request = status_payload["write_request"]
        assert write_request["request_id"] == request_id
        assert write_request["command_status"] == TerminalControlCommandStatus.SUCCEEDED.value
        assert write_request["error"] is None
        assert write_request["result"]["bytes_written"] == len(data_expected.encode("utf-8"))
        assert write_request["result"]["output_offset_before_write"] == late_write_result["output_offset_before_write"]

        async with tool_timeout_session_factory() as db:
            commands = list((await db.execute(select(TerminalControlCommand).where(TerminalControlCommand.terminal_session_id == terminal_session_id))).scalars().all())
        assert len(commands) == 1
        assert commands[0].id == write_command.id
        assert commands[0].status == TerminalControlCommandStatus.SUCCEEDED
        completed_command = commands[0]
        assert completed_command.payload == write_command.payload

        final_audit_state = await _read_audit_state(tool_timeout_session_factory, audit_record_id)
        assert assert_unknown_audit_state(final_audit_state, request_id) == audit_identity

        async with tool_timeout_session_factory() as db:
            profile = await db.get(Profile, 1)
            assert profile is not None
            retry_result = await process_single_tool(
                InternalToolCall(
                    id="terminal-retry-after-timeout",
                    name="terminal_tool",
                    arguments={"operation": "write", "terminal_session_id": terminal_session_id, "request_id": request_id, **input_arguments},
                ),
                db,
                profile,
                cfg,
                [],
                "timeout-owner",
                "timeout-session",
                0,
                "timeout-owner",
                context_window_k=16,
            )
        assert retry_result.tool_execution_status == "succeeded"
        retry_payload = json.loads(retry_result.content or "{}")
        assert retry_payload["request_id"] == request_id
        assert retry_payload["duplicate"] is True
        assert retry_payload["bytes_written"] == late_write_result["bytes_written"]

        async with tool_timeout_session_factory() as db:
            commands_after_retry = list((await db.execute(select(TerminalControlCommand).where(TerminalControlCommand.terminal_session_id == terminal_session_id))).scalars().all())
        assert len(commands_after_retry) == 1
        assert commands_after_retry[0].id == write_command.id
        assert commands_after_retry[0].payload == write_command.payload

        conflict_input_arguments: dict[str, str | list[str]] = {"lines": ["different input", "", r"literal\ntext"]}
        if "data" in input_arguments:
            conflict_input_arguments = {"data": "different input\n"}

        async with tool_timeout_session_factory() as db:
            profile = await db.get(Profile, 1)
            assert profile is not None
            conflict_result = await process_single_tool(
                InternalToolCall(
                    id="terminal-conflict-after-timeout",
                    name="terminal_tool",
                    arguments={"operation": "write", "terminal_session_id": terminal_session_id, "request_id": request_id, **conflict_input_arguments},
                ),
                db,
                profile,
                cfg,
                [],
                "timeout-owner",
                "timeout-session",
                0,
                "timeout-owner",
                context_window_k=16,
            )
        assert conflict_result.tool_execution_status == "failed"
        conflict_payload = json.loads(conflict_result.content or "{}")
        assert conflict_payload["status"] == "failed"
        assert conflict_payload["error"] == t(
            ERR_TERMINAL_COMMAND_REQUEST_CONFLICT,
            terminal_session_id=terminal_session_id,
            action="write",
            request_id=request_id,
        )

        async with tool_timeout_session_factory() as db:
            commands_after_conflict = list((await db.execute(select(TerminalControlCommand).where(TerminalControlCommand.terminal_session_id == terminal_session_id))).scalars().all())
            detail = (await db.execute(select(AuditToolDetail).where(AuditToolDetail.audit_record_id == audit_record_id))).scalars().one()
        assert len(commands_after_conflict) == 1
        assert commands_after_conflict[0].id == write_command.id
        assert commands_after_conflict[0].status == TerminalControlCommandStatus.SUCCEEDED
        assert commands_after_conflict[0].payload == write_command.payload
        assert commands_after_conflict[0].payload["data"] == data_expected
        assert commands_after_conflict[0].payload_hash == write_command.payload_hash
        assert commands_after_conflict[0].result == completed_command.result
        assert detail.original_tool_call_id == source_tool_call.id
        assert json.loads(detail.arguments_summary) == source_tool_call.arguments

        after_audit_state = await _read_audit_state(tool_timeout_session_factory, audit_record_id)
        assert assert_unknown_audit_state(after_audit_state, request_id) == audit_identity
        assert after_audit_state[0].model_dump(mode="json") == final_audit_state[0].model_dump(mode="json")
        assert [item.model_dump(mode="json") for item in after_audit_state[1]] == [item.model_dump(mode="json") for item in final_audit_state[1]]
        assert after_audit_state[2].model_dump(mode="json") == final_audit_state[2].model_dump(mode="json")
        assert [item.model_dump(mode="json") for item in after_audit_state[3]] == [item.model_dump(mode="json") for item in final_audit_state[3]]
        assert [item.model_dump(mode="json") for item in after_audit_state[4]] == [item.model_dump(mode="json") for item in final_audit_state[4]]
    finally:
        await asyncio.wait_for(coordinator.stop(), 10)


@pytest.mark.asyncio
@pytest.mark.parametrize("exhausted_budget", [False, True])
async def test_background_unconfirmed_file_tool_timeout_persists_execution_unknown(
    tool_timeout_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exhausted_budget: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "temp" / "temp_timeout-owner" / "target.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("old\n", encoding="utf-8")
    _cfg, profile, assistant_message, _source_message = await _seed_unconfirmed_round(
        tool_timeout_session_factory,
        tmp_path=tmp_path,
        exhausted_budget=exhausted_budget,
    )

    model_entry = {"model_id": "timeout-model", "protocol": "OPENAI"}
    chat_params = {
        "max_tokens": 512,
        "context_window_k": 1 if exhausted_budget else 16,
        "chat_timeout": 30,
    }
    responses = [
        InternalResponse(message=assistant_message, model="timeout-model"),
        InternalResponse(
            message=InternalMessage(role=MessageRole.ASSISTANT, content="background continuation"),
            model="timeout-model",
        ),
    ]

    async def fake_generate_chat_with_fallback(*_args, **_kwargs):
        return responses.pop(0), SimpleNamespace(id=1), model_entry, None, chat_params

    _install_isolated_auditor(monkeypatch, tmp_path)
    monkeypatch.setattr(background_module, "generate_chat_with_fallback", fake_generate_chat_with_fallback)
    monkeypatch.setattr(dispatcher_module, "AsyncSessionLocal", tool_timeout_session_factory)
    release, started, finished = _install_blocking_operation(monkeypatch, "write")
    execution_task: asyncio.Task | None = None

    try:
        async with tool_timeout_session_factory() as db:
            try:
                execution_task = asyncio.create_task(
                    background_module.BackgroundDispatcherMixin._generate_reply_from_history(
                        db,
                        uid="timeout-owner",
                        session_id="timeout-session",
                        profile=profile,
                        call_context="scheduled_task",
                        allow_tools=True,
                        persist_response=False,
                        tool_workflow=TOOL_WORKFLOW_SCHEDULED_TASK,
                        reply_source="scheduled_task",
                    )
                )
                await asyncio.wait_for(started.wait(), timeout=5)
                response = await asyncio.wait_for(execution_task, timeout=5)
                final_message, _turn_messages, files = response
                assert final_message.role == MessageRole.ASSISTANT
                assert final_message.content == "background continuation"
                assert final_message.tool_calls is None
                assert files == []
                assert not release.is_set()
                assert not finished.is_set()
                assert target.read_text(encoding="utf-8") == "old\n"

                records, executions, tool_messages = await _read_unconfirmed_audit_state(
                    tool_timeout_session_factory,
                )
                assert len(records) == 1
                assert records[0].status == AuditRecordStatus.EXECUTION_UNKNOWN
                assert len(executions) == 1
                assert executions[0].attempt_no == 1
                assert executions[0].status == AuditExecutionStatus.EXECUTION_UNKNOWN
                assert len(tool_messages) == 1
                (tool_result,) = parse_db_messages_to_internal(tool_messages)
                assert tool_result.id == tool_messages[0].id
                assert tool_result.role == MessageRole.TOOL
                assert tool_result.tool_call_id == "unconfirmed-file-call"
                assert tool_result.tool_execution_status == "execution_unknown"
                assert get_tool_execution_status(tool_result) == "execution_unknown"
                if not exhausted_budget:
                    payload = json.loads(tool_result.content or "{}")
                    assert payload["status"] == AuditRecordStatus.EXECUTION_UNKNOWN.value
                    assert payload["error_code"] == ERR_TOOL_EXECUTION_TIMEOUT
            finally:
                release.set()
                if execution_task is not None and not execution_task.done():
                    execution_task.cancel()
                if execution_task is not None:
                    await asyncio.gather(execution_task, return_exceptions=True)
                if started.is_set() and not finished.is_set():
                    await asyncio.wait_for(finished.wait(), timeout=5)
    finally:
        release.set()

    assert target.read_text(encoding="utf-8") == "new\n"
    records, executions, _tool_messages = await _read_unconfirmed_audit_state(tool_timeout_session_factory)
    assert len(records) == 1
    assert records[0].status == AuditRecordStatus.EXECUTION_UNKNOWN
    assert len(executions) == 1
    assert executions[0].attempt_no == 1
    assert executions[0].status == AuditExecutionStatus.EXECUTION_UNKNOWN


@pytest.mark.asyncio
@pytest.mark.parametrize("exhausted_budget", [False, True])
async def test_interactive_unconfirmed_file_tool_timeout_persists_execution_unknown(
    tool_timeout_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exhausted_budget: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "temp" / "temp_timeout-owner" / "target.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("old\n", encoding="utf-8")
    cfg, profile, assistant_message, source_message = await _seed_unconfirmed_round(
        tool_timeout_session_factory,
        tmp_path=tmp_path,
        exhausted_budget=exhausted_budget,
    )

    _install_isolated_auditor(monkeypatch, tmp_path)
    monkeypatch.setattr(dispatcher_module, "AsyncSessionLocal", tool_timeout_session_factory)
    release, started, finished = _install_blocking_operation(monkeypatch, "write")
    execution_task: asyncio.Task | None = None

    try:
        async with tool_timeout_session_factory() as db:
            try:
                session = await db.get(ChatSession, "timeout-session")
                assert session is not None
                assert source_message.id is not None
                assert session.llm_request_metadata is not None
                assistant_message.id = source_message.id
                state = SimpleNamespace(
                    db=db,
                    uid="timeout-owner",
                    actor_uid=None,
                    session_id="timeout-session",
                    execution_scope=None,
                    tool_workflow=TOOL_WORKFLOW_FOREGROUND,
                    active_tasks=set(),
                    session_source="http",
                    final_message_dedupe_key=None,
                    show_tool_calls=True,
                    goal_mode=False,
                    stream_event_callback=None,
                    notify_phase=create_reply_phase_notifier(None),
                    username="timeout-owner",
                    profile=profile,
                    additional_user_messages_context=SimpleNamespace(
                        db=db,
                        session_id="timeout-session",
                        uid="timeout-owner",
                        queue_managed=False,
                        fetcher=None,
                    ),
                    checkpoint_state=SimpleNamespace(
                        callback=None,
                        turn_messages=[assistant_message],
                        files_to_user=[],
                        upper_message_id=source_message.id,
                        memory_recall_boundary_message_id=None,
                    ),
                    turn_messages=[assistant_message],
                    files_to_user=[],
                    latest_llm_request_metadata=session.llm_request_metadata,
                    messages=[assistant_message],
                    current_turn=0,
                    cfg=cfg,
                    memory_enabled=False,
                    chat_channel_obj=None,
                    model_entry={"model_id": "timeout-model", "protocol": "OPENAI"},
                    chat_params={"context_window_k": 4, "max_tokens": 512},
                    tools=[FILE_TOOL_SCHEMA],
                    allowed_knowledge_base_ids=[],
                )
                execution_task = asyncio.create_task(
                    interactive_tools_module.handle_interactive_tool_round(
                        state,
                        ai_msg=assistant_message,
                        saved_msg=SimpleNamespace(id=source_message.id),
                        response_id="unconfirmed-timeout-response",
                    )
                )
                await asyncio.wait_for(started.wait(), timeout=5)
                await asyncio.wait_for(execution_task, timeout=5)
                assert not release.is_set()
                assert not finished.is_set()
                assert target.read_text(encoding="utf-8") == "old\n"

                records, executions, tool_messages = await _read_unconfirmed_audit_state(
                    tool_timeout_session_factory,
                )
                assert len(records) == 1
                assert records[0].status == AuditRecordStatus.EXECUTION_UNKNOWN
                assert len(executions) == 1
                assert executions[0].attempt_no == 1
                assert executions[0].status == AuditExecutionStatus.EXECUTION_UNKNOWN
                assert len(tool_messages) == 1
                (tool_result,) = parse_db_messages_to_internal(tool_messages)
                assert tool_result.id == tool_messages[0].id
                assert tool_result.role == MessageRole.TOOL
                assert tool_result.tool_call_id == "unconfirmed-file-call"
                assert tool_result.tool_execution_status == "execution_unknown"
                assert get_tool_execution_status(tool_result) == "execution_unknown"
                if not exhausted_budget:
                    payload = json.loads(tool_result.content or "{}")
                    assert payload["status"] == AuditRecordStatus.EXECUTION_UNKNOWN.value
                    assert payload["error_code"] == ERR_TOOL_EXECUTION_TIMEOUT
            finally:
                release.set()
                if execution_task is not None and not execution_task.done():
                    execution_task.cancel()
                if execution_task is not None:
                    await asyncio.gather(execution_task, return_exceptions=True)
                if started.is_set() and not finished.is_set():
                    await asyncio.wait_for(finished.wait(), timeout=5)
    finally:
        release.set()

    assert target.read_text(encoding="utf-8") == "new\n"
    records, executions, _tool_messages = await _read_unconfirmed_audit_state(tool_timeout_session_factory)
    assert len(records) == 1
    assert records[0].status == AuditRecordStatus.EXECUTION_UNKNOWN
    assert len(executions) == 1
    assert executions[0].attempt_no == 1
    assert executions[0].status == AuditExecutionStatus.EXECUTION_UNKNOWN


@pytest.mark.asyncio
async def test_approved_interactive_shell_exit_resumes_from_decision_without_reexecuting_tool(
    tool_timeout_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    original_request = "start the interactive terminal"
    later_purpose = "later-purpose"
    tool_call = InternalToolCall(
        id="approved-interactive-shell-call",
        name=SHELL_TOOL_NAME,
        arguments={"command": "echo terminal-confirmed-result", "execution_mode": "interactive"},
    )
    audit_record_id = await _seed_pending_confirmation(
        tool_timeout_session_factory,
        tmp_path=tmp_path,
        operation="write",
        exhausted_budget=False,
        tool_call=tool_call,
        initial_user_message=original_request,
    )

    async with tool_timeout_session_factory() as db:
        profile = await db.get(Profile, 1)
        assert profile is not None
        cfg = ProfileConfig.model_validate(profile.configs)
        cfg.tool.enabled_tools = [SHELL_TOOL_NAME]
        cfg.tool.tool_timeout = 10
        cfg.security.audit_channel_id = 1
        cfg.security.audit_model_id = "audit-model"
        cfg.security.audit_threshold = 0
        profile.configs = cfg.model_dump(mode="json")
        db.add(profile)
        await db.commit()

    monkeypatch.setattr(executor_lifecycle_module, "AsyncSessionLocal", tool_timeout_session_factory)

    async def _noop_send_session_event(*_args, **_kwargs):
        return None

    monkeypatch.setattr(executor_lifecycle_module, "send_session_event", _noop_send_session_event)
    monkeypatch.setattr(confirmation_events_module, "send_session_event", _noop_send_session_event)

    decision_message_id: int | None = None
    confirmed_work_id: int | None = None
    terminal_session_id: str | None = None
    later_message_id: int | None = None
    terminal_output = "terminal-confirmed-result\n"
    model_replies: list[tuple[int | None, str]] = []

    async def _controlled_model_reply(
        db,
        *,
        work: SessionReplyWorkItem,
        worker_id: str,
        message: str,
        initial_message: InternalMessage,
        execution_resume_state: dict | None,
        **_kwargs,
    ):
        nonlocal later_message_id
        assert work.id == confirmed_work_id
        assert db.info.get(SESSION_REPLY_WORK_CLAIM_INFO_KEY) == (work.id, worker_id)
        assert message == "approve"
        assert initial_message.id == decision_message_id
        assert initial_message.type == MessageType.AUDIT_DECISION
        assert initial_message.content == "approve"
        assert len(model_replies) < 2
        content = "Approved interactive command started"
        if len(model_replies) == 0:
            assert execution_resume_state is None
            later_message = await save_assistant_message(
                db,
                work.session_id,
                work.uid,
                work.profile_id,
                InternalMessage(
                    role=MessageRole.ASSISTANT,
                    content=later_purpose,
                    tool_calls=[
                        InternalToolCall(
                            id=tool_call.id,
                            name=SHELL_TOOL_NAME,
                            arguments={"command": "echo later-purpose", "execution_mode": "interactive"},
                        )
                    ],
                ),
            )
            assert later_message.id is not None
            later_message_id = later_message.id
            await save_tool_response(
                db,
                work.session_id,
                work.uid,
                work.profile_id,
                InternalMessage(
                    role=MessageRole.TOOL,
                    tool_call_id=tool_call.id,
                    content=json.dumps({"status": "failed", "tool_name": SHELL_TOOL_NAME, "error": "rejected by precheck"}),
                    tool_execution_status="failed",
                ),
                [],
                [],
            )
        if len(model_replies) == 1:
            assert execution_resume_state is not None
            assert not work.input_message_ids
            assert work.execution_state["decision_message_id"] == decision_message_id
            pending_resume_message_ids = execution_resume_state.get("pending_resume_message_ids")
            assert isinstance(pending_resume_message_ids, list) and len(pending_resume_message_ids) == 1
            receipt = await db.get(Message, pending_resume_message_ids[-1])
            assert receipt is not None
            assert receipt.type == MessageType.BACKGROUND_TASK_RESULT
            receipt_payload = json.loads(receipt.content or "{}")
            assert receipt_payload["task"]["terminal_session_id"] == terminal_session_id
            assert receipt_payload["task"]["output"] == terminal_output
            assert receipt_payload["task"]["eof"] is True
            assert receipt_payload["purpose"] is None
            assert [item["content"] for item in receipt_payload["request_context"]] == [original_request]
            assert later_purpose not in (receipt.content or "")
            decision = await db.get(Message, decision_message_id)
            assert decision is not None
            assert decision.role == MessageRole.USER
            assert decision.type == MessageType.AUDIT_DECISION
            assert decision.content == "approve"
            content = "Terminal completion received"

        saved_message = await save_message(
            db,
            work.session_id,
            work.uid,
            MessageRole.ASSISTANT,
            MessageType.TEXT,
            InternalMessage(role=MessageRole.ASSISTANT, content=content),
            work.profile_id,
            dedupe_key=_result_message_dedupe_key(work),
            commit=False,
        )
        model_replies.append((saved_message.id, content))
        return {"content": content, "history": [], "files": []}

    monkeypatch.setattr(executor_confirmed_module, "_dispatch_interactive_work", _controlled_model_reply)
    monkeypatch.setattr(executor_replies_module, "_dispatch_interactive_work", _controlled_model_reply)

    async with tool_timeout_session_factory() as db:
        profile = await db.get(Profile, 1)
        assert profile is not None
        approval_message, submitted_work, submission_status, _events = await session_reply_queue_manager.submit_user_message(
            db,
            uid="timeout-owner",
            session_id="timeout-session",
            profile=profile,
            message="approve",
            attachments=None,
            source="http",
        )
    assert submission_status == "approved"
    assert submitted_work.work_type == SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION
    assert submitted_work.id is not None
    assert approval_message.id is not None
    decision_message_id = approval_message.id
    confirmed_work_id = submitted_work.id

    worker_id = "approved-interactive-shell-worker"
    async with tool_timeout_session_factory() as db:
        claimed = await session_reply_work_item_crud.claim_next(db, worker_id=worker_id, lease_seconds=300)
    assert claimed is not None
    assert claimed.id == confirmed_work_id
    assert claimed.status == SessionReplyWorkStatus.RUNNING
    await executor_lifecycle_module.execute_session_reply_work(claimed.id, worker_id)

    async with tool_timeout_session_factory() as db:
        work_after_confirmation = await session_reply_work_item_crud.get(db, confirmed_work_id)
        terminal_sessions = list(
            (
                await db.execute(
                    select(TerminalSession).where(
                        TerminalSession.uid == "timeout-owner",
                        TerminalSession.session_id == "timeout-session",
                    )
                )
            )
            .scalars()
            .all()
        )
    assert work_after_confirmation is not None
    assert work_after_confirmation.status == SessionReplyWorkStatus.SUCCEEDED
    assert not work_after_confirmation.input_message_ids
    assert work_after_confirmation.execution_state["decision_message_id"] == decision_message_id
    assert later_message_id is not None
    assert later_message_id in work_after_confirmation.execution_state["tool_call_message_ids"]
    assert len(terminal_sessions) == 1
    terminal_session = terminal_sessions[0]
    terminal_session_id = terminal_session.terminal_session_id
    assert terminal_session.creator_work_id == confirmed_work_id
    assert terminal_session.creator_work_identity == work_after_confirmation.dedupe_key
    assert terminal_session.audit_record_id == audit_record_id
    assert terminal_session.original_tool_call_id == tool_call.id
    assert terminal_session.command == tool_call.arguments["command"]
    assert terminal_session.status == TerminalSessionStatus.STARTING
    assert terminal_session.process_identity is None
    assert len(model_replies) == 1

    record, executions, _card, tool_messages, _versions = await _read_audit_state(
        tool_timeout_session_factory,
        audit_record_id,
    )
    assert record is not None
    assert record.status == AuditRecordStatus.EXECUTING
    assert record.decision == AuditDecision.APPROVE
    assert record.decision_message_id == decision_message_id
    assert record.decision_raw_message == "approve"
    assert len(executions) == 1
    assert executions[0].attempt_no == 1
    assert executions[0].status == AuditExecutionStatus.RUNNING
    assert executions[0].id == terminal_session.audit_execution_record_id
    assert len(tool_messages) == 1
    approved_tool_result = json.loads(InternalMessage.model_validate_json(tool_messages[0].content or "{}").content or "{}")
    assert approved_tool_result["confirmation_decision"] == "approve"
    assert approved_tool_result["terminal_session_id"] == terminal_session_id

    output_size = len(terminal_output.encode("utf-8"))
    async with tool_timeout_session_factory() as db:
        terminal_session = await db.get(TerminalSession, terminal_session_id)
        assert terminal_session is not None
        terminal_session.status = TerminalSessionStatus.EXITED
        terminal_session.exit_code = 0
        terminal_session.oldest_output_offset = 0
        terminal_session.next_output_offset = output_size
        terminal_session.oldest_output_sequence = 1
        terminal_session.next_output_sequence = 2
        db.add(terminal_session)
        finalized_audit_record_id = await finalize_terminal_session_audit(
            db,
            terminal_session,
            status=TerminalSessionStatus.EXITED,
            exit_code=0,
            failure_reason=None,
        )
        assert finalized_audit_record_id == audit_record_id
        await confirmation_service_module.update_confirmation_message_status(
            db,
            audit_record_id=audit_record_id,
            commit=False,
        )
        completed_watch = await terminal_watch_coordinator_module.persist_terminal_completion(
            db,
            terminal_session=terminal_session,
            content={
                "terminal_session_id": terminal_session_id,
                "event": "process_exit",
                "after_offset": 0,
                "next_offset": output_size,
                "latest_offset": output_size,
                "session_status": TerminalSessionStatus.EXITED.value,
                "exit_code": 0,
                "failure_reason": None,
                "output": terminal_output,
                "start_offset": 0,
                "output_truncated": False,
                "eof": True,
                "condition": "process_exit",
                "matched": True,
            },
            command_results={},
        )
        assert completed_watch is not None
        assert completed_watch.id is not None
        completed_watch_id = completed_watch.id
        assert record.source_assistant_message_id is not None
        source_message = await db.get(Message, record.source_assistant_message_id)
        assert source_message is not None
        assert source_message.id != later_message_id
        source_internal = InternalMessage.model_validate_json(source_message.content or "{}")
        assert source_internal.content is None
        assert completed_watch.extra["purpose"] == source_internal.content
        original_message = (
            (
                await db.execute(
                    select(Message).where(
                        Message.uid == "timeout-owner",
                        Message.session_id == "timeout-session",
                        Message.role == MessageRole.USER,
                        Message.type == MessageType.TEXT,
                    )
                )
            )
            .scalars()
            .one()
        )
        assert original_message.content == original_request
        assert original_message.id != decision_message_id
        assert [(item["id"], item["role"], item["content"]) for item in completed_watch.extra["request_context"]] == [(original_message.id, MessageRole.USER.value, original_request)]
        frozen_context = completed_watch.extra["frozen_context_messages"]
        assert frozen_context
        assert later_purpose not in json.dumps(frozen_context, ensure_ascii=False)
        await db.commit()

    resume_worker_id = "approved-interactive-shell-resume-worker"
    async with tool_timeout_session_factory() as db:
        completed_watch = await db.get(BackgroundTask, completed_watch_id)
        assert completed_watch is not None
        assert await terminal_watch_reply_module.route_terminal_auto_watch_reply(db, completed_watch)
        reopened_work = await session_reply_work_item_crud.get(db, confirmed_work_id)
        assert reopened_work is not None
        await db.refresh(reopened_work)
        assert reopened_work.status == SessionReplyWorkStatus.READY_FOR_LLM

    async with tool_timeout_session_factory() as db:
        resumed_work = await session_reply_work_item_crud.claim_next(
            db,
            worker_id=resume_worker_id,
            lease_seconds=300,
        )
    assert resumed_work is not None
    assert resumed_work.id == confirmed_work_id
    assert resumed_work.status == SessionReplyWorkStatus.RUNNING
    assert not resumed_work.input_message_ids
    await executor_lifecycle_module.execute_session_reply_work(resumed_work.id, resume_worker_id)

    assert len(model_replies) == 2
    async with tool_timeout_session_factory() as db:
        final_work = await session_reply_work_item_crud.get(db, confirmed_work_id)
        terminal_sessions_after_resume = list(
            (
                await db.execute(
                    select(TerminalSession).where(
                        TerminalSession.uid == "timeout-owner",
                        TerminalSession.session_id == "timeout-session",
                    )
                )
            )
            .scalars()
            .all()
        )
        receipt_messages = list(
            (
                await db.execute(
                    select(Message).where(
                        Message.uid == "timeout-owner",
                        Message.session_id == "timeout-session",
                        Message.type == MessageType.BACKGROUND_TASK_RESULT,
                    )
                )
            )
            .scalars()
            .all()
        )
        detail = (await db.execute(select(AuditToolDetail).where(AuditToolDetail.audit_record_id == audit_record_id))).scalars().one()
        all_records = list((await db.execute(select(AuditRecord))).scalars().all())
        all_executions = list((await db.execute(select(AuditExecutionRecord))).scalars().all())
        final_message = None
        if final_work and final_work.result_message_id:
            final_message = await db.get(Message, final_work.result_message_id)
    assert final_work is not None
    assert final_work.status == SessionReplyWorkStatus.SUCCEEDED
    assert not final_work.input_message_ids
    assert final_work.execution_state["decision_message_id"] == decision_message_id
    assert final_message is not None
    assert final_message.id == model_replies[1][0]
    assert final_message.content == model_replies[1][1]
    assert model_replies[0][0] != model_replies[1][0]
    assert [item.id for item in all_records] == [audit_record_id]
    assert [item.id for item in all_executions] == [executions[0].id]
    assert len(terminal_sessions_after_resume) == 1
    assert terminal_sessions_after_resume[0].terminal_session_id == terminal_session_id
    assert len(receipt_messages) == 1
    receipt_payload = json.loads(receipt_messages[0].content or "{}")
    assert receipt_payload["task"]["output"] == terminal_output
    record, executions, card, tool_messages, versions = await _read_audit_state(
        tool_timeout_session_factory,
        audit_record_id,
    )
    assert record is not None
    assert record.status == AuditRecordStatus.SUCCEEDED
    assert record.decision == AuditDecision.APPROVE
    assert record.decision_message_id == decision_message_id
    assert record.decision_raw_message == "approve"
    assert len(executions) == 1
    assert executions[0].attempt_no == 1
    assert executions[0].status == AuditExecutionStatus.SUCCEEDED
    assert json.loads(card.content or "{}")["status"] == AuditRecordStatus.SUCCEEDED.value
    assert len(tool_messages) == 1
    assert len(versions) >= 2
    approved_result_version = InternalMessage.model_validate_json(versions[-1].content)
    approved_result_payload = json.loads(approved_result_version.content or "{}")
    assert approved_result_version.tool_call_id == tool_call.id
    assert approved_result_payload["confirmation_decision"] == "approve"
    assert detail.original_tool_call_id == tool_call.id
    assert json.loads(detail.arguments_summary) == tool_call.arguments
