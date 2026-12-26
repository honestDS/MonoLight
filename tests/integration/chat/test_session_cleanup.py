import asyncio
import os
import platform
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from types import SimpleNamespace

import psutil
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import app.core.message_platforms.manager as message_platform_manager_module
import app.core.message_platforms.notifier as message_platform_notifier_module
import app.core.message_platforms.weixin_openclaw as weixin_openclaw_platform_module
import app.core.session.cleanup as session_cleanup_module
import app.core.terminal.audit_lifecycle as terminal_audit_lifecycle_module
from app.adapters.weixin_openclaw.adapter import WeixinOpenClawAdapter
from app.core.constants import ERR_SESSION_DELETE_FAILED, TERMINAL_WATCH_TOOL_NAME
from app.core.crud.message_platform.outbox import message_platform_outbox_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.task.background import background_task_crud
from app.core.exceptions import ServerException
from app.core.session.cleanup import delete_session_data
from app.core.terminal.schemas import TerminalAction, TerminalSessionStatus
from app.core.utils.reply_activity import ReplyPhase
from app.models.audit import AuditConfirmationClaim, AuditRecord, AuditRecordStatus
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.memory import LongTermMemoryMutationJob, LongTermMemoryMutationOperation, LongTermMemoryMutationStatus
from app.models.message import Message, MessageRole, MessageType
from app.models.message_platform import MessagePlatform, MessagePlatformStatus, MessagePlatformType
from app.models.message_platform_outbox import MessagePlatformOutbox, MessagePlatformOutboxDelivery, MessagePlatformOutboxStatus
from app.models.profile import Profile
from app.models.scheduled_task import ScheduledTask
from app.models.session import ChatSession
from app.models.session_event import SessionEvent
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SessionReplySequence,
    SessionReplySourceType,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.models.session_todo import SessionTodoPlan
from app.models.terminal_session import TerminalControlCommand, TerminalControlCommandStatus, TerminalSession
from app.models.user import User


@pytest_asyncio.fixture
async def db_session(database_factory, monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[AsyncSession]:
    async with database_factory(
        tables=[
            ChatSession.__table__,
            SessionTodoPlan.__table__,
            AuditRecord.__table__,
            AuditConfirmationClaim.__table__,
            Message.__table__,
            SessionReplySequence.__table__,
            SessionReplyWorkItem.__table__,
            SessionReplyStreamEvent.__table__,
            SessionEvent.__table__,
            MessagePlatformOutbox.__table__,
            MessagePlatform.__table__,
            BackgroundTask.__table__,
            LongTermMemoryMutationJob.__table__,
            ScheduledTask.__table__,
            TerminalSession.__table__,
            TerminalControlCommand.__table__,
        ]
    ) as factory:
        monkeypatch.setattr(message_platform_manager_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(weixin_openclaw_platform_module, "AsyncSessionLocal", factory)
        async with factory() as session:
            yield session


async def _seed_session_data(db: AsyncSession) -> tuple[int, int, int]:
    db.add(
        ChatSession(
            session_id="session-1",
            uid="user-1",
            profile_id=1,
            source="weixin-openclaw",
            reply_target_source="weixin-openclaw",
        )
    )
    db.add(
        SessionTodoPlan(
            session_id="session-1",
            uid="user-1",
            todos=[{"content": "pending todo", "status": "pending"}],
            revision=1,
        )
    )
    audit_record = AuditRecord(
        uid="user-1",
        operator_username="tester",
        session_id="session-1",
        source="web",
        language="zh",
        status=AuditRecordStatus.PENDING,
        source_assistant_message_id=1,
        working_directory="/workspace",
        round_arguments_hash="a" * 64,
        tool_count=1,
    )
    db.add(audit_record)
    await db.flush()
    db.add(AuditConfirmationClaim(uid="user-1", session_id="session-1", audit_record_id=audit_record.id))
    message = Message(
        uid="user-1",
        session_id="session-1",
        profile_id=1,
        role=MessageRole.USER,
        type=MessageType.TEXT,
        content="hello",
        is_processed=False,
    )
    db.add(message)
    await db.flush()

    work, _created = await session_reply_work_item_crud.enqueue(
        db,
        uid="user-1",
        session_id="session-1",
        profile_id=1,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        source_type=SessionReplySourceType.USER_MESSAGE,
        source_id=message.id,
        dedupe_key="foreground-message:session-1:1",
        commit=False,
    )
    work.status = SessionReplyWorkStatus.SUCCEEDED
    db.add(
        SessionReplyStreamEvent(
            work_id=work.id,
            sequence_no=1,
            event={"type": "content", "content": "partial"},
        )
    )
    db.add(
        SessionEvent(
            dedupe_key="session-event-1",
            uid="user-1",
            session_id="session-1",
            event={"type": "proactive_reply"},
        )
    )
    db.add(
        MessagePlatformOutbox(
            dedupe_key="outbox-1",
            uid="user-1",
            session_id="session-1",
            source="weixin-openclaw",
            event={"type": "proactive_reply"},
        )
    )
    completed_task = BackgroundTask(
        uid="user-1",
        session_id="session-1",
        profile_id=1,
        tool_call_id="completed-call",
        tool_name="shell",
        status=BackgroundTaskStatus.SUCCEEDED,
        arguments={},
        auto_reply=True,
        reply_status=BackgroundTaskReplyStatus.PENDING,
    )
    pending_task = BackgroundTask(
        uid="user-1",
        session_id="session-1",
        profile_id=1,
        tool_call_id="pending-call",
        tool_name="shell",
        status=BackgroundTaskStatus.PENDING,
        arguments={},
        auto_reply=True,
        reply_status=BackgroundTaskReplyStatus.PENDING,
    )
    running_task = BackgroundTask(
        uid="user-1",
        session_id="session-1",
        profile_id=1,
        tool_call_id="running-call",
        tool_name="shell",
        status=BackgroundTaskStatus.RUNNING,
        arguments={},
        auto_reply=True,
        reply_status=BackgroundTaskReplyStatus.RUNNING,
        locked_by="task-worker",
        lock_until=9999999999,
        reply_locked_by="reply-worker",
        reply_lock_until=9999999999,
    )
    db.add(completed_task)
    db.add(pending_task)
    db.add(running_task)
    db.add(
        ScheduledTask(
            name="scheduled",
            uid="user-1",
            session_id="session-1",
            message="run",
            interval_seconds=60,
        )
    )
    await db.commit()
    return completed_task.id, pending_task.id, running_task.id


@pytest.mark.asyncio
async def test_delete_session_data_removes_empty_session_for_owner(db_session: AsyncSession):
    db_session.add(ChatSession(session_id="empty-session", uid="user-1", profile_id=1))
    await db_session.commit()

    deleted = await delete_session_data(
        db_session,
        session_id="empty-session",
        uid="user-1",
        is_admin=False,
    )
    await db_session.commit()

    assert deleted is True
    assert await db_session.get(ChatSession, "empty-session") is None


@pytest.mark.asyncio
async def test_delete_session_data_rejects_non_owner_without_changes(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
):
    await _seed_session_data(db_session)
    requests = []

    async def _request_json(*args, **kwargs):
        requests.append((args, kwargs))
        return {}

    monkeypatch.setattr(WeixinOpenClawAdapter, "request_json", _request_json)
    terminal_session = TerminalSession(
        terminal_session_id="terminal-session-1",
        uid="user-1",
        session_id="session-1",
        original_tool_call_id="terminal-call-1",
        profile_id=1,
        command="python -i",
        working_directory="/workspace",
        status=TerminalSessionStatus.RUNNING,
        allowed_actions=[TerminalAction.CLOSE.value],
        process_identity={
            "platform": platform.system(),
            "boot_time": psutil.boot_time(),
            "root_pid": os.getpid() + 100_000,
            "root_create_time": 10.0,
            "process_group_id": None,
            "known_processes": {str(os.getpid() + 100_000): 10.0},
        },
    )
    db_session.add(terminal_session)
    await db_session.commit()

    deleted = await delete_session_data(
        db_session,
        session_id="session-1",
        uid="user-2",
        is_admin=False,
    )

    assert deleted is False
    assert await db_session.get(ChatSession, "session-1") is not None
    assert await db_session.get(SessionTodoPlan, "session-1") is not None
    assert await db_session.get(TerminalSession, terminal_session.terminal_session_id) is not None
    assert list((await db_session.execute(select(Message))).scalars().all())
    assert requests == []


@pytest.mark.asyncio
async def test_delete_session_data_removes_all_associations_and_cancels_running_task(db_session: AsyncSession):
    completed_task_id, pending_task_id, running_task_id = await _seed_session_data(db_session)
    root_pid = os.getpid() + 100_000
    target_terminal = TerminalSession(
        terminal_session_id="terminal-session-1",
        uid="user-1",
        session_id="session-1",
        original_tool_call_id="terminal-call-1",
        profile_id=1,
        command="python -i",
        working_directory="/workspace",
        status=TerminalSessionStatus.RUNNING,
        allowed_actions=[TerminalAction.CLOSE.value],
        process_identity={
            "platform": platform.system(),
            "boot_time": psutil.boot_time(),
            "root_pid": root_pid,
            "root_create_time": 10.0,
            "process_group_id": None,
            "known_processes": {str(root_pid): 10.0},
        },
    )
    target_command = TerminalControlCommand(
        terminal_session_id=target_terminal.terminal_session_id,
        request_id="request-1",
        action=TerminalAction.CLOSE,
        payload={"force": True},
        payload_hash="a" * 64,
        status=TerminalControlCommandStatus.PENDING,
    )
    other_terminal = TerminalSession(
        terminal_session_id="terminal-session-2",
        uid="user-2",
        session_id="session-2",
        original_tool_call_id="terminal-call-2",
        profile_id=1,
        command="python -i",
        working_directory="/workspace",
        status=TerminalSessionStatus.RUNNING,
        allowed_actions=[TerminalAction.CLOSE.value],
        process_identity=None,
    )
    other_command = TerminalControlCommand(
        terminal_session_id=other_terminal.terminal_session_id,
        request_id="request-2",
        action=TerminalAction.CLOSE,
        payload={"force": True},
        payload_hash="b" * 64,
        status=TerminalControlCommandStatus.PENDING,
    )
    db_session.add_all([target_terminal, target_command, other_terminal, other_command])
    memory_job = LongTermMemoryMutationJob(
        uid="user-1",
        operation=LongTermMemoryMutationOperation.CREATE,
        dedupe_key="memory-create:session-1:first",
        active_mutation_key="user-1:memory:first",
        payload={"content": "session memory"},
        source_session_id="session-1",
    )
    db_session.add(memory_job)
    await db_session.commit()
    assert target_command.id is not None
    assert other_command.id is not None
    assert memory_job.id is not None

    deleted = await delete_session_data(
        db_session,
        session_id="session-1",
        uid="user-1",
        is_admin=False,
    )
    await db_session.commit()
    db_session.expunge_all()

    assert deleted is True
    assert await db_session.get(ChatSession, "session-1") is None
    assert await db_session.get(SessionTodoPlan, "session-1") is None
    assert await db_session.get(TerminalSession, target_terminal.terminal_session_id) is None
    assert await db_session.get(TerminalControlCommand, target_command.id) is None
    assert await db_session.get(TerminalSession, other_terminal.terminal_session_id) is not None
    assert await db_session.get(TerminalControlCommand, other_command.id) is not None
    for model in (
        Message,
        SessionReplySequence,
        SessionReplyWorkItem,
        SessionReplyStreamEvent,
        SessionEvent,
        MessagePlatformOutbox,
        ScheduledTask,
    ):
        assert list((await db_session.execute(select(model))).scalars().all()) == []

    audit_records = list((await db_session.execute(select(AuditRecord).execution_options(populate_existing=True))).scalars().all())
    assert len(audit_records) == 1
    assert audit_records[0].status == AuditRecordStatus.CANCELLED
    assert list((await db_session.execute(select(AuditConfirmationClaim))).scalars().all()) == []

    assert await db_session.get(BackgroundTask, completed_task_id) is None
    assert await db_session.get(BackgroundTask, pending_task_id) is None
    assert (
        await background_task_crud.try_claim(
            db_session,
            task_id=pending_task_id,
            worker_id="late-worker",
        )
        is None
    )
    running_task = await db_session.get(BackgroundTask, running_task_id)
    assert running_task is not None
    assert running_task.status == BackgroundTaskStatus.CANCELLED
    assert running_task.session_id == f"deleted-session:{running_task_id}"
    assert running_task.auto_reply is False
    assert running_task.reply_status == BackgroundTaskReplyStatus.NONE
    assert running_task.locked_by is None
    assert running_task.lock_until is None
    assert running_task.reply_locked_by is None
    assert running_task.reply_lock_until is None

    retained_memory_job = await db_session.get(LongTermMemoryMutationJob, memory_job.id)
    assert retained_memory_job is not None
    assert retained_memory_job.status == LongTermMemoryMutationStatus.PENDING
    assert retained_memory_job.source_session_id == "session-1"


@pytest.mark.asyncio
async def test_delete_session_data_allows_admin_to_delete_another_users_session(db_session: AsyncSession):
    db_session.add(ChatSession(session_id="admin-session", uid="user-1", profile_id=1))
    db_session.add(
        SessionTodoPlan(
            session_id="admin-session",
            uid="user-1",
            todos=[{"content": "pending todo", "status": "pending"}],
            revision=1,
        )
    )
    await db_session.commit()

    deleted = await delete_session_data(
        db_session,
        session_id="admin-session",
        uid="admin",
        is_admin=True,
    )
    await db_session.commit()

    assert deleted is True
    assert await db_session.get(ChatSession, "admin-session") is None
    assert await db_session.get(SessionTodoPlan, "admin-session") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_count", [1, 2])
async def test_delete_session_data_retries_terminal_process_cleanup_once(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    fail_count: int,
):
    session_id = f"cleanup-retry-session-{fail_count}"
    uid = "cleanup-retry-user"
    terminal_session_id = f"cleanup-retry-terminal-{fail_count}"
    root_pid = os.getpid() + 100_000 + fail_count
    process_identity = {
        "platform": platform.system(),
        "boot_time": psutil.boot_time(),
        "root_pid": root_pid,
        "root_create_time": 10.0,
        "process_group_id": None,
        "known_processes": {str(root_pid): 10.0},
    }
    terminal_session = TerminalSession(
        terminal_session_id=terminal_session_id,
        uid=uid,
        session_id=session_id,
        original_tool_call_id="cleanup-retry-call",
        profile_id=1,
        command="python -i",
        working_directory="/workspace",
        status=TerminalSessionStatus.RUNNING,
        allowed_actions=[TerminalAction.CLOSE.value],
        process_identity=process_identity,
    )
    command = TerminalControlCommand(
        terminal_session_id=terminal_session_id,
        request_id="cleanup-retry-request",
        action=TerminalAction.CLOSE,
        payload={"force": True},
        payload_hash="c" * 64,
        status=TerminalControlCommandStatus.PENDING,
    )
    watch = BackgroundTask(
        uid=uid,
        session_id=session_id,
        profile_id=1,
        tool_call_id="cleanup-retry-watch-call",
        tool_name=TERMINAL_WATCH_TOOL_NAME,
        status=BackgroundTaskStatus.PENDING,
        arguments={
            "terminal_session_id": terminal_session_id,
            "after_offset": 0,
            "condition": "process_exit",
        },
        auto_reply=False,
        reply_status=BackgroundTaskReplyStatus.NONE,
        extra={"terminal_session_id": terminal_session_id},
    )
    message = Message(
        uid=uid,
        session_id=session_id,
        profile_id=1,
        role=MessageRole.USER,
        type=MessageType.TEXT,
        content="cleanup retry",
        is_processed=False,
    )
    db_session.add_all(
        [
            ChatSession(session_id=session_id, uid=uid, profile_id=1),
            message,
            terminal_session,
            command,
            watch,
        ]
    )
    await db_session.commit()
    message_id = message.id
    command_id = command.id
    watch_id = watch.id
    assert message_id is not None
    assert command_id is not None
    assert watch_id is not None

    cleanup_calls = 0

    async def cleanup_process_identity(_identity):
        nonlocal cleanup_calls
        cleanup_calls += 1
        if cleanup_calls <= fail_count:
            return SimpleNamespace(errors=("process did not terminate",))
        return SimpleNamespace(errors=())

    monkeypatch.setattr(
        terminal_audit_lifecycle_module,
        "cleanup_terminal_process_identity",
        cleanup_process_identity,
    )

    if fail_count == 1:
        deleted = await delete_session_data(
            db_session,
            session_id=session_id,
            uid=uid,
            is_admin=False,
        )
        await db_session.commit()
        db_session.expunge_all()

        assert deleted is True
        assert cleanup_calls == 2
        assert await db_session.get(ChatSession, session_id) is None
        assert await db_session.get(Message, message_id) is None
        assert await db_session.get(TerminalSession, terminal_session_id) is None
        assert await db_session.get(TerminalControlCommand, command_id) is None
        assert await db_session.get(BackgroundTask, watch_id) is None
        return

    with pytest.raises(ServerException) as exc_info:
        await delete_session_data(
            db_session,
            session_id=session_id,
            uid=uid,
            is_admin=False,
        )

    assert exc_info.value.message == ERR_SESSION_DELETE_FAILED
    assert cleanup_calls == 2
    await db_session.rollback()
    db_session.expunge_all()

    retained_session = await db_session.get(ChatSession, session_id)
    retained_message = await db_session.get(Message, message_id)
    retained_terminal = await db_session.get(TerminalSession, terminal_session_id)
    retained_command = await db_session.get(TerminalControlCommand, command_id)
    retained_watch = await db_session.get(BackgroundTask, watch_id)
    assert retained_session is not None
    assert retained_message is not None
    assert retained_terminal is not None
    assert retained_terminal.status is TerminalSessionStatus.RUNNING
    assert retained_terminal.process_identity == process_identity
    assert retained_command is not None
    assert retained_command.status is TerminalControlCommandStatus.PENDING
    assert retained_watch is not None
    assert retained_watch.status is BackgroundTaskStatus.PENDING
    assert retained_watch.session_id == session_id


@pytest.mark.asyncio
@pytest.mark.parametrize("is_admin", [False, True])
@pytest.mark.parametrize(
    (
        "platform_status",
        "getconfig_response",
        "getconfig_error",
        "sendtyping_error",
        "is_timeout",
        "expected_endpoints",
    ),
    [
        (
            MessagePlatformStatus.CONNECTED,
            {"typing_ticket": "typing-ticket"},
            None,
            None,
            False,
            ["ilink/bot/getconfig", "ilink/bot/sendtyping"],
        ),
        (
            MessagePlatformStatus.CONNECTED,
            {"typing_ticket": "typing-ticket"},
            RuntimeError("getconfig failed"),
            None,
            False,
            ["ilink/bot/getconfig"],
        ),
        (
            MessagePlatformStatus.CONNECTED,
            {"typing_ticket": "typing-ticket"},
            None,
            RuntimeError("sendtyping failed"),
            False,
            ["ilink/bot/getconfig", "ilink/bot/sendtyping"],
        ),
        (
            MessagePlatformStatus.DISCONNECTED,
            {"typing_ticket": "typing-ticket"},
            None,
            None,
            False,
            [],
        ),
        (
            MessagePlatformStatus.CONNECTED,
            {},
            None,
            None,
            False,
            ["ilink/bot/getconfig"],
        ),
        (
            MessagePlatformStatus.CONNECTED,
            {"typing_ticket": "typing-ticket"},
            None,
            None,
            True,
            ["ilink/bot/getconfig"],
        ),
    ],
    ids=["success", "getconfig-error", "sendtyping-error", "platform-unavailable", "no-typing-ticket", "timeout"],
)
async def test_delete_session_data_completes_weixin_session_before_deletion(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    platform_status: MessagePlatformStatus,
    getconfig_response: dict[str, str],
    getconfig_error: Exception | None,
    sendtyping_error: Exception | None,
    is_timeout: bool,
    expected_endpoints: list[str],
    is_admin: bool,
):
    uid = "weixin-cleanup-user"
    request_uid = uid
    if is_admin:
        request_uid = "cleanup-admin"
    session_id = "weixin-cleanup-session"
    external_user_id = "external-user"
    profile_id = 1
    async with database_factory(foreign_keys=True, wal=True) as factory:
        monkeypatch.setattr(message_platform_manager_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(weixin_openclaw_platform_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(message_platform_notifier_module, "TEMP_DIR", tmp_path / "message-platform-locks")
        if is_timeout:
            monkeypatch.setattr(message_platform_notifier_module, "MESSAGE_PLATFORM_COMPLETION_TIMEOUT_SECONDS", 1.0)

        request_log = []
        timeout_gate = asyncio.Event()

        async def _request_json(_adapter, method, endpoint, *, payload=None, **_kwargs):
            assert _adapter.config.owner_uid == uid
            assert _adapter.config.token == "test-token"
            request_log.append((method, endpoint, payload))
            async with factory() as observed_db:
                assert await observed_db.get(ChatSession, session_id) is not None
            if endpoint == "ilink/bot/getconfig":
                assert payload["ilink_user_id"] == external_user_id
                assert payload["context_token"] == "context-token"
            if endpoint == "ilink/bot/getconfig" and is_timeout:
                await timeout_gate.wait()
            if endpoint == "ilink/bot/getconfig" and getconfig_error is not None:
                raise getconfig_error
            if endpoint == "ilink/bot/getconfig":
                return getconfig_response
            if endpoint == "ilink/bot/sendtyping" and sendtyping_error is not None:
                raise sendtyping_error
            if endpoint == "ilink/bot/sendtyping":
                return {}
            raise AssertionError(f"unexpected endpoint: {endpoint}")

        monkeypatch.setattr(WeixinOpenClawAdapter, "request_json", _request_json)

        async with factory() as db:
            db.add(User(uid=uid, username="weixin_cleanup_user"))
            await db.flush()
            if is_admin:
                db.add(User(uid=request_uid, username="cleanup_admin", is_superuser=True))
                await db.flush()
            db.add(Profile(id=profile_id, uid=uid, name="weixin cleanup profile", configs={}))
            await db.flush()
            db.add(
                MessagePlatform(
                    name="weixin-cleanup-platform",
                    platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                    is_enabled=True,
                    status=platform_status,
                    uid=uid,
                    profile_id=profile_id,
                    account_id="weixin-bot",
                    config={"token": "test-token"},
                    state={"context_tokens": {external_user_id: "context-token"}},
                )
            )
            await db.flush()
            platform = (await db.execute(select(MessagePlatform))).scalars().one()
            session = ChatSession(
                session_id=session_id,
                uid=uid,
                profile_id=profile_id,
                source="weixin-openclaw",
                reply_target_source="weixin-openclaw",
                message_platform_id=platform.id,
                message_platform_user_id=external_user_id,
            )
            message = Message(
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content="cleanup",
                is_processed=False,
            )
            db.add(session)
            await db.flush()
            db.add(message)
            await db.flush()

            work, created = await session_reply_work_item_crud.enqueue(
                db,
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                work_type=SessionReplyWorkType.FOREGROUND_REPLY,
                source_type=SessionReplySourceType.USER_MESSAGE,
                source_id=message.id,
                dedupe_key="foreground-message:weixin-cleanup",
                commit=False,
            )
            assert created is True
            work.status = SessionReplyWorkStatus.RUNNING
            work.locked_by = "cleanup-test-worker"
            work.lock_until = 9999999999
            work.attempt_count = 1
            db.add(work)
            db.add_all(
                [
                    MessagePlatformOutbox(
                        dedupe_key="sent-thinking:weixin-cleanup",
                        uid=uid,
                        session_id=session_id,
                        source="weixin-openclaw",
                        event={"type": "reply_activity", "phase": "thinking"},
                        delivery=MessagePlatformOutboxDelivery.AUXILIARY,
                        status=MessagePlatformOutboxStatus.SENT,
                    ),
                    MessagePlatformOutbox(
                        dedupe_key="pending-primary:weixin-cleanup",
                        uid=uid,
                        session_id=session_id,
                        source="weixin-openclaw",
                        event={"type": "proactive_reply", "content": "queued"},
                    ),
                ]
            )
            await db.commit()

            deleted = await delete_session_data(
                db,
                session_id=session_id,
                uid=request_uid,
                is_admin=is_admin,
            )
            await db.commit()

            assert deleted is True
            assert [request[0] for request in request_log] == ["POST"] * len(request_log)
            assert [request[1] for request in request_log] == expected_endpoints
            if len(request_log) == 2:
                sendtyping_payload = request_log[1][2]
                assert sendtyping_payload["ilink_user_id"] == external_user_id
                assert sendtyping_payload["typing_ticket"] == "typing-ticket"
                assert sendtyping_payload["status"] == 2
            async with factory() as verify_db:
                assert await verify_db.get(ChatSession, session_id) is None
                assert list((await verify_db.execute(select(SessionReplyWorkItem))).scalars().all()) == []
                assert list((await verify_db.execute(select(MessagePlatformOutbox))).scalars().all()) == []

            request_count = len(request_log)
            deleted_again = await delete_session_data(
                db,
                session_id=session_id,
                uid=request_uid,
                is_admin=is_admin,
            )
            await db.commit()

            assert deleted_again is False
            assert len(request_log) == request_count


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["http", "ws"])
async def test_delete_session_data_does_not_send_completion_for_web_sessions(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
):
    session_id = f"web-cleanup-{source}"
    db_session.add(
        ChatSession(
            session_id=session_id,
            uid="web-cleanup-user",
            profile_id=1,
            source=source,
            reply_target_source=source,
        )
    )
    await db_session.commit()
    requests = []

    async def _request_json(*args, **kwargs):
        requests.append((args, kwargs))
        return {}

    monkeypatch.setattr(WeixinOpenClawAdapter, "request_json", _request_json)

    deleted = await delete_session_data(
        db_session,
        session_id=session_id,
        uid="web-cleanup-user",
        is_admin=False,
    )
    await db_session.commit()

    assert deleted is True
    assert requests == []
    assert await db_session.get(ChatSession, session_id) is None


@asynccontextmanager
async def _message_platform_cleanup_case(database_factory, monkeypatch: pytest.MonkeyPatch, tmp_path, *, outbox_event: dict[str, str]):
    uid = "message-platform-cleanup-user"
    session_id = "message-platform-cleanup-session"
    external_user_id = "message-platform-external-user"
    profile_id = 1
    async with database_factory(foreign_keys=True, wal=True) as factory:
        monkeypatch.setattr(message_platform_manager_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(weixin_openclaw_platform_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(message_platform_notifier_module, "TEMP_DIR", tmp_path / "message-platform-locks")

        async with factory() as db:
            user = User(uid=uid, username="message_platform_cleanup_user")
            profile = Profile(id=profile_id, uid=uid, name="message platform cleanup profile", configs={})
            db.add(user)
            await db.flush()
            db.add(profile)
            await db.flush()
            platform = MessagePlatform(
                name="message-platform-cleanup",
                platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                is_enabled=True,
                status=MessagePlatformStatus.CONNECTED,
                uid=uid,
                profile_id=profile_id,
                account_id="message-platform-bot",
                config={"token": "test-token"},
                state={"context_tokens": {external_user_id: "context-token"}},
            )
            db.add(platform)
            await db.flush()
            session = ChatSession(
                session_id=session_id,
                uid=uid,
                profile_id=profile_id,
                source="weixin-openclaw",
                reply_target_source="weixin-openclaw",
                message_platform_id=platform.id,
                message_platform_user_id=external_user_id,
            )
            message = Message(
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content="cleanup integration",
                is_processed=False,
            )
            db.add(session)
            await db.flush()
            db.add(message)
            await db.flush()

            work, work_created = await session_reply_work_item_crud.enqueue(
                db,
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                work_type=SessionReplyWorkType.FOREGROUND_REPLY,
                source_type=SessionReplySourceType.USER_MESSAGE,
                source_id=message.id,
                dedupe_key="foreground-message:message-platform-cleanup",
                commit=False,
            )
            assert work_created is True
            outbox, outbox_created = await message_platform_outbox_crud.enqueue(
                db,
                dedupe_key=f"auxiliary:message-platform-cleanup:{outbox_event['type']}",
                uid=uid,
                session_id=session_id,
                source="weixin-openclaw",
                event=outbox_event,
                delivery=MessagePlatformOutboxDelivery.AUXILIARY,
            )
            assert outbox_created is True
            assert work.id is not None
            assert outbox.id is not None
            case = SimpleNamespace(
                factory=factory,
                manager=message_platform_manager_module.MessagePlatformPollingManager(),
                uid=uid,
                session_id=session_id,
                work_id=work.id,
                outbox_id=outbox.id,
            )
        yield case


async def _settle_cleanup_task(task: asyncio.Task | None) -> None:
    if task is None:
        return
    if not task.done():
        task.cancel()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 15)


@pytest.mark.asyncio
@pytest.mark.parametrize("completion_timeout", [False, True], ids=["completion-sends-stop", "completion-times-out"])
async def test_delete_session_data_coordinates_inflight_auxiliary_completion(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    completion_timeout: bool,
):
    outbox_event = {
        "event_id": "message-platform-cleanup-refresh",
        "type": "reply_activity_refresh",
    }
    async with _message_platform_cleanup_case(
        database_factory,
        monkeypatch,
        tmp_path,
        outbox_event=outbox_event,
    ) as case:
        first_getconfig_started = asyncio.Event()
        release_first_getconfig = asyncio.Event()
        deletion_entered = asyncio.Event()
        statuses: list[int] = []

        async def _request_json(_adapter, _method, endpoint, *, payload=None, **_kwargs):
            if endpoint == "ilink/bot/getconfig":
                first_getconfig_started.set()
                await release_first_getconfig.wait()
                return {"typing_ticket": "typing-ticket"}
            if endpoint == "ilink/bot/sendtyping":
                statuses.append(payload["status"])
                return {}
            raise AssertionError(f"unexpected endpoint: {endpoint}")

        monkeypatch.setattr(WeixinOpenClawAdapter, "request_json", _request_json)
        if completion_timeout:
            monkeypatch.setattr(message_platform_notifier_module, "MESSAGE_PLATFORM_COMPLETION_TIMEOUT_SECONDS", 1.0)

        original_send_completion = session_cleanup_module.send_session_completion_once

        async def _send_completion(*args, **kwargs):
            deletion_entered.set()
            return await original_send_completion(*args, **kwargs)

        monkeypatch.setattr(session_cleanup_module, "send_session_completion_once", _send_completion)

        async def _delete_session():
            async with case.factory() as db:
                deleted = await delete_session_data(
                    db,
                    session_id=case.session_id,
                    uid=case.uid,
                    is_admin=False,
                )
                assert deleted is True
                await db.commit()

        activity_task = asyncio.create_task(case.manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY))
        deletion_task: asyncio.Task | None = None
        try:
            await asyncio.wait_for(first_getconfig_started.wait(), 15)
            deletion_task = asyncio.create_task(_delete_session())
            await asyncio.wait_for(deletion_entered.wait(), 15)

            if completion_timeout:
                await asyncio.wait_for(asyncio.shield(deletion_task), 15)
                async with case.factory() as verify_db:
                    assert await verify_db.get(ChatSession, case.session_id) is None
                    assert await verify_db.get(SessionReplyWorkItem, case.work_id) is None
                release_first_getconfig.set()
            if not completion_timeout:
                release_first_getconfig.set()

            await asyncio.wait_for(asyncio.gather(activity_task, deletion_task), 15)
        finally:
            release_first_getconfig.set()
            await _settle_cleanup_task(deletion_task)
            await _settle_cleanup_task(activity_task)

        expected_statuses = [1]
        if not completion_timeout:
            expected_statuses.append(2)
        assert statuses == expected_statuses
        async with case.factory() as verify_db:
            assert await verify_db.get(ChatSession, case.session_id) is None
            assert await verify_db.get(SessionReplyWorkItem, case.work_id) is None
            assert list((await verify_db.execute(select(MessagePlatformOutbox))).scalars().all()) == []
        assert await case.manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("activity_kind", ["thinking", "refresh"], ids=["raw-thinking", "refresh"])
@pytest.mark.parametrize("transaction_action", ["commit", "rollback"])
async def test_auxiliary_delivery_waits_for_session_deletion_transaction(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    activity_kind: str,
    transaction_action: str,
):
    outbox_event = {
        "event_id": f"message-platform-cleanup-{activity_kind}",
        "type": "reply_activity",
        "phase": ReplyPhase.THINKING.value,
    }
    if activity_kind == "refresh":
        outbox_event = {
            "event_id": f"message-platform-cleanup-{activity_kind}",
            "type": "reply_activity_refresh",
        }
    async with _message_platform_cleanup_case(
        database_factory,
        monkeypatch,
        tmp_path,
        outbox_event=outbox_event,
    ) as case:
        statuses: list[int] = []
        deletion_ready = asyncio.Event()
        transaction_gate = asyncio.Event()
        delivery_waiting = asyncio.Event()

        async def _request_json(_adapter, _method, endpoint, *, payload=None, **_kwargs):
            if endpoint == "ilink/bot/getconfig":
                return {"typing_ticket": "typing-ticket"}
            if endpoint == "ilink/bot/sendtyping":
                statuses.append(payload["status"])
                return {}
            raise AssertionError(f"unexpected endpoint: {endpoint}")

        monkeypatch.setattr(WeixinOpenClawAdapter, "request_json", _request_json)
        original_get_lock = message_platform_manager_module.get_session_activity_delivery_lock

        async def _get_lock(*args, **kwargs):
            lock = await original_get_lock(*args, **kwargs)
            delivery_waiting.set()
            return lock

        monkeypatch.setattr(message_platform_manager_module, "get_session_activity_delivery_lock", _get_lock)

        async with case.factory() as claim_db:
            claimed = await message_platform_outbox_crud.try_claim(
                claim_db,
                item_id=case.outbox_id,
                worker_id=case.manager._worker_id,
            )
        assert claimed is not None

        async def _delete_session():
            async with case.factory() as db:
                deleted = await delete_session_data(
                    db,
                    session_id=case.session_id,
                    uid=case.uid,
                    is_admin=False,
                )
                assert deleted is True
                async with db.begin_nested():
                    pass
                deletion_ready.set()
                await asyncio.wait_for(transaction_gate.wait(), 15)
                finish_transaction = db.commit
                if transaction_action == "rollback":
                    finish_transaction = db.rollback
                await finish_transaction()

        deletion_task = asyncio.create_task(_delete_session())
        delivery_task: asyncio.Task | None = None
        try:
            await asyncio.wait_for(deletion_ready.wait(), 15)
            delivery_task = asyncio.create_task(case.manager._deliver_outbox_item(claimed))
            await asyncio.wait_for(delivery_waiting.wait(), 15)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(delivery_task), 0.5)
            assert statuses == [2]
            async with case.factory() as verify_db:
                assert await verify_db.get(ChatSession, case.session_id) is not None
            transaction_gate.set()
            await asyncio.wait_for(asyncio.gather(deletion_task, delivery_task), 15)
        finally:
            transaction_gate.set()
            await _settle_cleanup_task(deletion_task)
            await _settle_cleanup_task(delivery_task)

        expected_statuses = [2]
        if transaction_action == "rollback":
            expected_statuses.append(1)
        assert statuses == expected_statuses
        async with case.factory() as verify_db:
            session = await verify_db.get(ChatSession, case.session_id)
            work = await verify_db.get(SessionReplyWorkItem, case.work_id)
            outbox = await verify_db.get(MessagePlatformOutbox, case.outbox_id)
            if transaction_action == "commit":
                assert session is None
                assert work is None
                assert outbox is None
            if transaction_action == "rollback":
                assert session is not None
                assert work is not None
                assert work.status == SessionReplyWorkStatus.READY_FOR_LLM
                assert outbox is not None
                assert outbox.status == MessagePlatformOutboxStatus.SENT
        assert await case.manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 0
