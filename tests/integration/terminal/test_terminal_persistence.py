import asyncio
import sys
import time
from datetime import datetime

import pytest
from pydantic import ValidationError
from sqlalchemy import event, update
from sqlalchemy.dialects import mysql

import app.core.crud.terminal.session as terminal_session_crud_module
from app.core.constants import (
    ERR_TERMINAL_ACTION_NOT_ALLOWED,
    ERR_TERMINAL_COMMAND_FAILED,
    ERR_TERMINAL_COMMAND_REQUEST_CONFLICT,
    ERR_TERMINAL_PTY_CLOSED,
    ERR_TERMINAL_SESSION_ACCESS_DENIED,
    ERR_TERMINAL_SESSION_LEASE_LOST,
    ERR_TERMINAL_SESSION_NOT_FOUND,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
)
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.terminal.session import terminal_control_command_crud, terminal_session_crud
from app.core.exceptions import ForbiddenException, ParameterException, ResourceNotFoundException
from app.core.i18n import t
from app.core.terminal import (
    ALL_TERMINAL_ACTIONS,
    TerminalAction,
    TerminalCloseRequest,
    TerminalOutputReadStatus,
    TerminalReadRequest,
    TerminalReadResult,
    TerminalResizeRequest,
    TerminalSessionStatus,
    TerminalWriteRequest,
)
from app.core.terminal.manager import terminal_session_manager
from app.models.session import ChatSession
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.models.terminal_session import TerminalControlCommand, TerminalControlCommandStatus, TerminalSession
from app.providers.database import AsyncSessionLocal
from app.providers.database.client import CancellationSafeAsyncSession
from app.providers.database.time import get_database_timestamp


@pytest.fixture(autouse=True)
async def isolated_terminal_database(database_factory, monkeypatch):
    async with database_factory(
        foreign_keys=True,
        wal=True,
        session_class=CancellationSafeAsyncSession,
    ) as factory:
        monkeypatch.setattr(sys.modules[__name__], "AsyncSessionLocal", factory)
        async with AsyncSessionLocal() as db:
            db.add(ChatSession(session_id="chat-session-1", uid="user-1"))
            await db.commit()
        yield


async def create_terminal_session(
    *,
    uid: str = "user-1",
    session_id: str = "chat-session-1",
    profile_id: int = 1,
    original_tool_call_id: str = "tool-call-1",
    audit_record_id: int | None = 1,
    audit_execution_record_id: int | None = 1,
    command: str = "python -i",
    working_directory: str = "temp/user-1",
    allowed_actions: set[TerminalAction] | None = None,
    output_capacity_bytes: int = 1_048_576,
    terminal_session_id: str | None = None,
) -> TerminalSession:
    actions = ALL_TERMINAL_ACTIONS if allowed_actions is None else allowed_actions
    async with AsyncSessionLocal() as db:
        return await terminal_session_manager.create_session(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            original_tool_call_id=original_tool_call_id,
            audit_record_id=audit_record_id,
            audit_execution_record_id=audit_execution_record_id,
            command=command,
            working_directory=working_directory,
            allowed_actions=actions,
            output_capacity_bytes=output_capacity_bytes,
            terminal_session_id=terminal_session_id,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("removal", ["cancelled", "deleted"])
async def test_terminal_session_creation_rejects_lost_session_reply_work_claim(removal):
    worker_id = "reply-worker"
    terminal_session_id = "t" * 32

    async with AsyncSessionLocal() as db:
        work = SessionReplyWorkItem(
            uid="user-1",
            session_id="chat-session-1",
            profile_id=1,
            sequence_no=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="message-1",
            dedupe_key=f"terminal-lease-{removal}",
            status=SessionReplyWorkStatus.RUNNING,
            locked_by=worker_id,
            lock_until=int(time.time()) + 300,
        )
        db.add(work)
        await db.commit()
        assert work.id is not None
        work_id = work.id

        if removal == "cancelled":
            assert (
                await session_reply_work_item_crud.cancel_session(
                    db,
                    session_id="chat-session-1",
                    uid="user-1",
                    commit=True,
                )
                == 1
            )
        else:
            assert (
                await session_reply_work_item_crud.delete_by_session(
                    db,
                    session_id="chat-session-1",
                    uid="user-1",
                    commit=True,
                )
                == 1
            )

    async with AsyncSessionLocal() as db:
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work_id, worker_id)
        with pytest.raises(asyncio.CancelledError):
            await terminal_session_manager.create_session(
                db,
                uid="user-1",
                session_id="chat-session-1",
                profile_id=1,
                original_tool_call_id="reply-lease-terminal",
                audit_record_id=None,
                audit_execution_record_id=None,
                command="python -i",
                working_directory="temp/user-1",
                allowed_actions=ALL_TERMINAL_ACTIONS,
                terminal_session_id=terminal_session_id,
            )

    async with AsyncSessionLocal() as db:
        assert await terminal_session_crud.get(db, terminal_session_id) is None
        assert await db.get(ChatSession, "chat-session-1") is not None


@pytest.mark.asyncio
async def test_terminal_session_snapshot_accepts_legacy_signal_action():
    terminal_session = await create_terminal_session(
        terminal_session_id="s" * 32,
        audit_record_id=110,
        audit_execution_record_id=1010,
    )

    async with AsyncSessionLocal() as db:
        await db.execute(update(TerminalSession).where(TerminalSession.terminal_session_id == terminal_session.terminal_session_id).values(allowed_actions=["status", "read", "write", "resize", "signal", "close"]))
        await db.commit()

    async with AsyncSessionLocal() as db:
        snapshot = await terminal_session_manager.get_snapshot(
            db,
            terminal_session.terminal_session_id,
            "user-1",
            "chat-session-1",
        )

    assert snapshot.permission_scope.allowed_actions == ALL_TERMINAL_ACTIONS


@pytest.mark.asyncio
async def test_terminal_session_snapshot_reports_not_found_and_access_denied():
    terminal_session = await create_terminal_session(
        terminal_session_id="q" * 32,
        audit_record_id=102,
        audit_execution_record_id=1002,
    )

    async with AsyncSessionLocal() as db:
        with pytest.raises(ResourceNotFoundException) as not_found:
            await terminal_session_manager.get_snapshot(db, "missing-terminal-session", "user-1", "chat-session-1")
        with pytest.raises(ForbiddenException) as wrong_uid:
            await terminal_session_manager.get_snapshot(db, terminal_session.terminal_session_id, "user-2", "chat-session-1")
        with pytest.raises(ForbiddenException) as wrong_session:
            await terminal_session_manager.get_snapshot(db, terminal_session.terminal_session_id, "user-1", "chat-session-2")

    assert not_found.value.message == ERR_TERMINAL_SESSION_NOT_FOUND
    assert wrong_uid.value.message == ERR_TERMINAL_SESSION_ACCESS_DENIED
    assert wrong_session.value.message == ERR_TERMINAL_SESSION_ACCESS_DENIED


@pytest.mark.asyncio
async def test_terminal_session_create_validates_custom_id_and_output_capacity():
    with pytest.raises(ValidationError):
        await create_terminal_session(
            terminal_session_id="short-terminal-id",
            audit_record_id=107,
            audit_execution_record_id=1007,
        )

    with pytest.raises(ValidationError):
        await create_terminal_session(
            output_capacity_bytes=0,
            audit_record_id=108,
            audit_execution_record_id=1008,
        )


@pytest.mark.asyncio
async def test_terminal_control_enqueue_is_idempotent_and_permission_scoped():
    terminal_session = await create_terminal_session(
        terminal_session_id="w" * 32,
        audit_record_id=103,
        audit_execution_record_id=1003,
        allowed_actions={TerminalAction.WRITE},
    )
    request = TerminalWriteRequest(
        terminal_session_id=terminal_session.terminal_session_id,
        request_id="write-request-0001",
        data="echo hello",
    )

    async with AsyncSessionLocal() as first_db:
        first_command, first_created = await terminal_session_manager.enqueue_control(
            first_db,
            "user-1",
            "chat-session-1",
            request,
        )

    async with AsyncSessionLocal() as second_db:
        second_command, second_created = await terminal_session_manager.enqueue_control(
            second_db,
            "user-1",
            "chat-session-1",
            request,
        )
        with pytest.raises(ParameterException) as conflict:
            await terminal_session_manager.enqueue_control(
                second_db,
                "user-1",
                "chat-session-1",
                TerminalWriteRequest(
                    terminal_session_id=terminal_session.terminal_session_id,
                    request_id=request.request_id,
                    data="echo different",
                ),
            )
        with pytest.raises(ForbiddenException) as forbidden:
            await terminal_session_manager.enqueue_control(
                second_db,
                "user-1",
                "chat-session-1",
                TerminalResizeRequest(
                    terminal_session_id=terminal_session.terminal_session_id,
                    request_id="resize-request-0001",
                    columns=80,
                    rows=24,
                ),
            )

    assert first_created is True
    assert second_created is False
    assert second_command.id == first_command.id
    assert second_command.payload == {"action": "write", "data": "echo hello"}
    assert second_command.action is TerminalAction.WRITE
    assert conflict.value.message == ERR_TERMINAL_COMMAND_REQUEST_CONFLICT
    assert forbidden.value.message == ERR_TERMINAL_ACTION_NOT_ALLOWED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "result", "error"),
    [
        (TerminalControlCommandStatus.PENDING, None, None),
        (TerminalControlCommandStatus.PROCESSING, None, None),
        (TerminalControlCommandStatus.SUCCEEDED, {"bytes_written": 12, "output_offset_before_write": 64}, None),
        (TerminalControlCommandStatus.FAILED, None, "write failed"),
    ],
)
async def test_terminal_write_status_reads_persisted_write_fields_without_mutation(status, result, error):
    terminal_session = await create_terminal_session(
        terminal_session_id="x" * 32,
        audit_record_id=111,
        audit_execution_record_id=1011,
        allowed_actions={TerminalAction.WRITE, TerminalAction.STATUS},
    )
    request_id = "write-status-request"
    input_body = "must-not-appear-in-status"
    request = TerminalWriteRequest(
        terminal_session_id=terminal_session.terminal_session_id,
        request_id=request_id,
        data=input_body,
    )

    async with AsyncSessionLocal() as db:
        command, created = await terminal_session_manager.enqueue_control(
            db,
            "user-1",
            "chat-session-1",
            request,
        )
    assert created is True

    async with AsyncSessionLocal() as db:
        await db.execute(update(TerminalControlCommand).where(TerminalControlCommand.id == command.id).values(status=status, result=result, error=error))
        await db.commit()

    async with AsyncSessionLocal() as db:
        before = await terminal_control_command_crud.list_by_session(db, terminal_session.terminal_session_id)
        response = await terminal_session_manager.get_write_status(
            db,
            terminal_session.terminal_session_id,
            "user-1",
            "chat-session-1",
            request_id,
        )
        after = await terminal_control_command_crud.list_by_session(db, terminal_session.terminal_session_id)

    assert response == {
        "request_id": request_id,
        "command_status": status.value,
        "result": result,
        "error": error,
    }
    assert set(response) == {"request_id", "command_status", "result", "error"}
    assert input_body not in repr(response)
    assert len(before) == len(after) == 1
    assert before[0].status is status
    assert after[0].status is status


@pytest.mark.asyncio
async def test_terminal_write_status_not_found_does_not_create_or_leak_commands():
    source_session = await create_terminal_session(
        terminal_session_id="n" * 32,
        audit_record_id=112,
        audit_execution_record_id=1012,
        allowed_actions={TerminalAction.WRITE, TerminalAction.STATUS},
    )
    other_session = await create_terminal_session(
        terminal_session_id="o" * 32,
        audit_record_id=113,
        audit_execution_record_id=1013,
        allowed_actions={TerminalAction.WRITE, TerminalAction.STATUS},
    )
    request_id = "write-owned-by-source"

    async with AsyncSessionLocal() as db:
        _, created = await terminal_session_manager.enqueue_control(
            db,
            "user-1",
            "chat-session-1",
            TerminalWriteRequest(
                terminal_session_id=source_session.terminal_session_id,
                request_id=request_id,
                data="private input",
            ),
        )
    assert created is True

    async with AsyncSessionLocal() as db:
        missing = await terminal_session_manager.get_write_status(
            db,
            source_session.terminal_session_id,
            "user-1",
            "chat-session-1",
            "unknown-write-request",
        )
        other_terminal = await terminal_session_manager.get_write_status(
            db,
            other_session.terminal_session_id,
            "user-1",
            "chat-session-1",
            request_id,
        )
        source_commands = await terminal_control_command_crud.list_by_session(db, source_session.terminal_session_id)
        other_commands = await terminal_control_command_crud.list_by_session(db, other_session.terminal_session_id)

    expected_not_found = {
        "request_id": "unknown-write-request",
        "command_status": "not_found",
        "result": None,
        "error": None,
    }
    assert missing == expected_not_found
    assert other_terminal == {**expected_not_found, "request_id": request_id}
    assert len(source_commands) == 1
    assert other_commands == []


@pytest.mark.asyncio
async def test_terminal_write_status_enforces_owner_and_status_permission():
    terminal_session = await create_terminal_session(
        terminal_session_id="p" * 32,
        audit_record_id=114,
        audit_execution_record_id=1014,
        allowed_actions={TerminalAction.WRITE, TerminalAction.STATUS},
    )
    request_id = "protected-write-request"

    async with AsyncSessionLocal() as db:
        _, created = await terminal_session_manager.enqueue_control(
            db,
            "user-1",
            "chat-session-1",
            TerminalWriteRequest(
                terminal_session_id=terminal_session.terminal_session_id,
                request_id=request_id,
                data="private input",
            ),
        )
    assert created is True

    status_denied_session = await create_terminal_session(
        terminal_session_id="r" * 32,
        audit_record_id=115,
        audit_execution_record_id=1015,
        allowed_actions={TerminalAction.WRITE},
    )
    async with AsyncSessionLocal() as db:
        _, status_denied_created = await terminal_session_manager.enqueue_control(
            db,
            "user-1",
            "chat-session-1",
            TerminalWriteRequest(
                terminal_session_id=status_denied_session.terminal_session_id,
                request_id=request_id,
                data="private input",
            ),
        )
    assert status_denied_created is True

    async with AsyncSessionLocal() as db:
        with pytest.raises(ForbiddenException) as wrong_uid:
            await terminal_session_manager.get_write_status(
                db,
                terminal_session.terminal_session_id,
                "user-2",
                "chat-session-1",
                request_id,
            )
        with pytest.raises(ForbiddenException) as wrong_session:
            await terminal_session_manager.get_write_status(
                db,
                terminal_session.terminal_session_id,
                "user-1",
                "chat-session-2",
                request_id,
            )
        with pytest.raises(ForbiddenException) as status_denied:
            await terminal_session_manager.get_write_status(
                db,
                status_denied_session.terminal_session_id,
                "user-1",
                "chat-session-1",
                request_id,
            )

    assert wrong_uid.value.message == ERR_TERMINAL_SESSION_ACCESS_DENIED
    assert wrong_session.value.message == ERR_TERMINAL_SESSION_ACCESS_DENIED
    assert status_denied.value.message == ERR_TERMINAL_ACTION_NOT_ALLOWED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("terminal_session_id", "request_id"),
    [("invalid-terminal-id", "valid-status-request"), ("s" * 32, "")],
)
async def test_terminal_write_status_validates_request_format(terminal_session_id, request_id):
    async with AsyncSessionLocal() as db:
        with pytest.raises(ValidationError):
            await terminal_session_manager.get_write_status(
                db,
                terminal_session_id,
                "user-1",
                "chat-session-1",
                request_id,
            )


@pytest.mark.asyncio
async def test_terminal_write_status_rejects_read_command_output():
    terminal_session = await create_terminal_session(
        terminal_session_id="t" * 32,
        audit_record_id=116,
        audit_execution_record_id=1016,
        allowed_actions={TerminalAction.READ, TerminalAction.STATUS},
    )
    read_request_id = "read-status-request"

    async with AsyncSessionLocal() as db:
        command, created = await terminal_session_manager.enqueue_read(
            db,
            "user-1",
            "chat-session-1",
            TerminalReadRequest(
                terminal_session_id=terminal_session.terminal_session_id,
                offset=0,
            ),
            read_request_id,
        )
        await db.execute(
            update(TerminalControlCommand)
            .where(TerminalControlCommand.id == command.id)
            .values(
                status=TerminalControlCommandStatus.SUCCEEDED,
                result={"output": "private terminal output"},
            )
        )
        await db.commit()

    assert created is True
    async with AsyncSessionLocal() as db:
        with pytest.raises(ParameterException) as conflict:
            await terminal_session_manager.get_write_status(
                db,
                terminal_session.terminal_session_id,
                "user-1",
                "chat-session-1",
                read_request_id,
            )

    assert conflict.value.message == ERR_TERMINAL_COMMAND_REQUEST_CONFLICT


@pytest.mark.asyncio
async def test_terminal_starting_claims_require_recovery_after_lease_expiry():
    first_session = await create_terminal_session(
        terminal_session_id="a" * 32,
        audit_record_id=104,
        audit_execution_record_id=1004,
    )
    second_session = await create_terminal_session(
        terminal_session_id="b" * 32,
        audit_record_id=105,
        audit_execution_record_id=1005,
    )

    async with AsyncSessionLocal() as db:
        first_claim = await terminal_session_crud.claim_next_starting(db, "worker-a", 60)
        second_claim = await terminal_session_crud.claim_next_starting(db, "worker-a", 60)
        third_claim = await terminal_session_crud.claim_next_starting(db, "worker-a", 60)
        assert first_claim is not None
        assert second_claim is not None
        blocked_claim = await terminal_session_crud.try_claim_starting(db, first_claim.terminal_session_id, "worker-b", 60)

        database_now = await get_database_timestamp(db)
        await db.execute(update(TerminalSession).where(TerminalSession.terminal_session_id == first_claim.terminal_session_id).values(lock_until=database_now - 1))
        await db.commit()

        takeover = await terminal_session_crud.try_claim_starting(db, first_claim.terminal_session_id, "worker-b", 60)
        recoverable_claim = await terminal_session_crud.claim_next_recoverable(db, "worker-b", 60)
        old_worker_renewed = await terminal_session_crud.renew_lease(db, first_claim.terminal_session_id, "worker-a", 60)
        new_worker_renewed = await terminal_session_crud.renew_lease(db, first_claim.terminal_session_id, "worker-b", 60)
        released = await terminal_session_crud.release_claim(db, first_claim.terminal_session_id, "worker-b")

    async with AsyncSessionLocal() as db:
        released_session = await terminal_session_crud.get(db, first_claim.terminal_session_id)

    assert first_claim.terminal_session_id != second_claim.terminal_session_id
    assert {first_claim.terminal_session_id, second_claim.terminal_session_id} == {
        first_session.terminal_session_id,
        second_session.terminal_session_id,
    }
    assert third_claim is None
    assert blocked_claim is None
    assert takeover is None
    assert recoverable_claim is not None
    assert recoverable_claim.terminal_session_id == first_claim.terminal_session_id
    assert recoverable_claim.locked_by == "worker-b"
    assert old_worker_renewed is False
    assert new_worker_renewed is True
    assert released is True
    assert released_session is not None
    assert released_session.locked_by is None
    assert released_session.lock_until is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "locked_by", "lease_offset", "expected_claim"),
    [
        pytest.param(TerminalSessionStatus.STARTING, None, None, False, id="starting-unlocked"),
        pytest.param(TerminalSessionStatus.STARTING, "old", None, True, id="starting-unleased"),
        pytest.param(TerminalSessionStatus.STARTING, "old", -1, True, id="starting-expired"),
        pytest.param(TerminalSessionStatus.STARTING, "old", 0, False, id="starting-at-boundary"),
        pytest.param(TerminalSessionStatus.STARTING, "old", 300, False, id="starting-future"),
        pytest.param(TerminalSessionStatus.STARTING, None, -1, False, id="starting-unowned-expired"),
        pytest.param(TerminalSessionStatus.RUNNING, None, None, True, id="running-unowned-unleased"),
        pytest.param(TerminalSessionStatus.RUNNING, "old", None, True, id="running-unleased"),
        pytest.param(TerminalSessionStatus.RUNNING, None, 300, True, id="running-unowned-future"),
        pytest.param(TerminalSessionStatus.RUNNING, "old", -1, True, id="running-expired"),
        pytest.param(TerminalSessionStatus.RUNNING, "old", 0, False, id="running-at-boundary"),
        pytest.param(TerminalSessionStatus.CLOSING, "old", -1, True, id="closing-expired"),
        pytest.param(TerminalSessionStatus.CLOSING, "old", 300, False, id="closing-future"),
        pytest.param(TerminalSessionStatus.EXITED, "old", -1, False, id="exited-expired"),
        pytest.param(TerminalSessionStatus.FAILED, "old", -1, False, id="failed-expired"),
        pytest.param(TerminalSessionStatus.LOST, "old", -1, False, id="lost-expired"),
    ],
)
async def test_terminal_claim_next_recoverable_respects_status_owner_and_lease(
    monkeypatch,
    status,
    locked_by,
    lease_offset,
    expected_claim,
):
    terminal_session = await create_terminal_session(
        terminal_session_id="v" * 32,
        audit_record_id=None,
        audit_execution_record_id=None,
    )

    async with AsyncSessionLocal() as db:
        database_now = await get_database_timestamp(db)

        async def _frozen_database_timestamp(_db):
            """返回本参数化用例固定的数据库时间戳。"""
            return database_now

        monkeypatch.setattr(terminal_session_crud_module, "get_database_timestamp", _frozen_database_timestamp)
        lock_until = None
        if lease_offset is not None:
            lock_until = database_now + lease_offset
        await db.execute(update(TerminalSession).where(TerminalSession.terminal_session_id == terminal_session.terminal_session_id).values(status=status, locked_by=locked_by, lock_until=lock_until))
        await db.commit()
        claimed = await terminal_session_crud.claim_next_recoverable(db, "new-worker", 60)

    if not expected_claim:
        assert claimed is None
        async with AsyncSessionLocal() as db:
            persisted = await terminal_session_crud.get(db, terminal_session.terminal_session_id)
        assert persisted is not None
        assert persisted.status is status
        assert persisted.locked_by == locked_by
        assert persisted.lock_until == lock_until
        return

    assert claimed is not None
    assert claimed.terminal_session_id == terminal_session.terminal_session_id
    assert claimed.status is status
    assert claimed.locked_by == "new-worker"
    assert claimed.lock_until == database_now + 60
    async with AsyncSessionLocal() as db:
        persisted = await terminal_session_crud.get(db, terminal_session.terminal_session_id)
    assert persisted is not None
    assert persisted.terminal_session_id == claimed.terminal_session_id
    assert persisted.status is status
    assert persisted.locked_by == "new-worker"
    assert persisted.lock_until == database_now + 60


@pytest.mark.asyncio
@pytest.mark.parametrize("claim_kind", ["starting", "recoverable", "command"])
async def test_terminal_claim_entrypoints_have_single_winner_across_independent_sessions(claim_kind):
    terminal_session = await create_terminal_session(
        terminal_session_id="y" * 32,
        audit_record_id=None,
        audit_execution_record_id=None,
    )
    expected_terminal_status = TerminalSessionStatus.STARTING
    command_id = None

    if claim_kind == "recoverable":
        async with AsyncSessionLocal() as db:
            database_now = await get_database_timestamp(db)
            await db.execute(
                update(TerminalSession)
                .where(TerminalSession.terminal_session_id == terminal_session.terminal_session_id)
                .values(
                    status=TerminalSessionStatus.RUNNING,
                    locked_by="expired-worker",
                    lock_until=database_now - 1,
                )
            )
            await db.commit()
        expected_terminal_status = TerminalSessionStatus.RUNNING

    if claim_kind == "command":
        async with AsyncSessionLocal() as db:
            parent_claim = await terminal_session_crud.try_claim_starting(
                db,
                terminal_session.terminal_session_id,
                "command-owner",
                60,
            )
            assert parent_claim is not None
            command, created = await terminal_session_manager.enqueue_control(
                db,
                "user-1",
                "chat-session-1",
                TerminalWriteRequest(
                    terminal_session_id=terminal_session.terminal_session_id,
                    request_id="claim-concurrency-write-request",
                    data="echo claim",
                ),
            )
            assert created is True
            assert command.id is not None
            command_id = command.id

    barrier = asyncio.Barrier(4)

    async def _claim(index):
        """在独立数据库会话中等待统一时机并执行当前领取入口。"""
        worker_id = f"{claim_kind}-worker-{index}"
        if claim_kind == "command":
            worker_id = "command-owner"

        await barrier.wait()
        async with AsyncSessionLocal() as db:
            claimed = None
            if claim_kind == "starting":
                claimed = await terminal_session_crud.claim_next_starting(db, worker_id, 60)
            if claim_kind == "recoverable":
                claimed = await terminal_session_crud.claim_next_recoverable(db, worker_id, 60)
            if claim_kind == "command":
                claimed = await terminal_control_command_crud.claim_next(
                    db,
                    terminal_session.terminal_session_id,
                    worker_id,
                    60,
                )
            if claimed is None:
                return None
            if claim_kind == "command":
                return claimed.id, claimed.locked_by, claimed.lock_until
            return claimed.terminal_session_id, claimed.locked_by, claimed.lock_until

    results = await asyncio.wait_for(
        asyncio.gather(*(_claim(index) for index in range(4))),
        timeout=30,
    )
    winners = [result for result in results if result is not None]
    assert len(winners) == 1
    winning_record_id, winning_worker_id, winning_lock_until = winners[0]
    expected_record_id = terminal_session.terminal_session_id
    if claim_kind == "command":
        assert command_id is not None
        expected_record_id = command_id
    assert winning_record_id == expected_record_id
    assert winning_worker_id
    assert winning_lock_until is not None

    async with AsyncSessionLocal() as db:
        persisted_session = await terminal_session_crud.get(db, terminal_session.terminal_session_id)
        assert persisted_session is not None
        assert persisted_session.status is expected_terminal_status
        assert persisted_session.locked_by == winning_worker_id
        assert persisted_session.lock_until is not None

        if claim_kind == "command":
            persisted_command = await terminal_control_command_crud.get(db, command_id)
            assert persisted_command is not None
            assert persisted_command.id == command_id
            assert persisted_command.status is TerminalControlCommandStatus.PROCESSING
            assert persisted_command.locked_by == winning_worker_id
            assert persisted_command.lock_until == winning_lock_until

        if claim_kind != "command":
            assert persisted_session.lock_until == winning_lock_until


@pytest.mark.asyncio
async def test_terminal_starting_claims_order_by_created_at_and_id_and_refreshes_cached_session():
    worker_id = "starting-order-worker"
    b_terminal_session_id = "b" * 32
    a_terminal_session_id = "a" * 32
    z_terminal_session_id = "z" * 32
    same_created_at = datetime(2027, 1, 1, 12, 0, 0)
    earlier_created_at = datetime(2027, 1, 1, 11, 0, 0)

    await create_terminal_session(
        terminal_session_id=b_terminal_session_id,
        audit_record_id=None,
        audit_execution_record_id=None,
    )
    await create_terminal_session(
        terminal_session_id=a_terminal_session_id,
        audit_record_id=None,
        audit_execution_record_id=None,
    )
    await create_terminal_session(
        terminal_session_id=z_terminal_session_id,
        audit_record_id=None,
        audit_execution_record_id=None,
    )

    async with AsyncSessionLocal() as db:
        await db.execute(update(TerminalSession).where(TerminalSession.terminal_session_id.in_((a_terminal_session_id, b_terminal_session_id))).values(created_at=same_created_at))
        await db.execute(update(TerminalSession).where(TerminalSession.terminal_session_id == z_terminal_session_id).values(created_at=earlier_created_at))
        await db.commit()

    async with AsyncSessionLocal() as db:
        cached_a = await terminal_session_crud.get(db, a_terminal_session_id)
        assert cached_a is not None

        first_claim = await terminal_session_crud.claim_next_starting(db, worker_id, 60)
        assert first_claim is not None
        assert first_claim.terminal_session_id == z_terminal_session_id
        assert first_claim.locked_by == worker_id
        assert first_claim.lock_until is not None

        second_claim = await terminal_session_crud.claim_next_starting(db, worker_id, 60)
        assert second_claim is not None
        assert second_claim.terminal_session_id == a_terminal_session_id
        assert second_claim.locked_by == worker_id
        assert second_claim.lock_until is not None
        assert cached_a.locked_by == worker_id
        assert cached_a.lock_until == second_claim.lock_until

        third_claim = await terminal_session_crud.claim_next_starting(db, worker_id, 60)
        assert third_claim is not None
        assert third_claim.terminal_session_id == b_terminal_session_id
        assert third_claim.locked_by == worker_id
        assert third_claim.lock_until is not None

        no_claim = await terminal_session_crud.claim_next_starting(db, worker_id, 60)
        assert no_claim is None

    async with AsyncSessionLocal() as db:
        persisted_z = await terminal_session_crud.get(db, z_terminal_session_id)
        persisted_a = await terminal_session_crud.get(db, a_terminal_session_id)
        persisted_b = await terminal_session_crud.get(db, b_terminal_session_id)

    assert persisted_z is not None
    assert persisted_z.locked_by == worker_id
    assert persisted_z.lock_until == first_claim.lock_until
    assert persisted_a is not None
    assert persisted_a.locked_by == worker_id
    assert persisted_a.lock_until == second_claim.lock_until
    assert persisted_b is not None
    assert persisted_b.locked_by == worker_id
    assert persisted_b.lock_until == third_claim.lock_until


@pytest.mark.asyncio
async def test_terminal_claim_updates_compile_for_mysql_and_persist_across_sqlite_sessions():
    """验证 SQLite 真实领取链路产生的更新语句可编译为 MySQL 语法并持久化租约。"""
    terminal_session_id = "m" * 32
    worker_id = "worker-mysql-a"
    recovery_worker_id = "worker-mysql-b"

    async with AsyncSessionLocal() as db:
        assert await terminal_session_crud.claim_next_starting(db, worker_id, 60) is None
        assert await terminal_session_crud.claim_next_recoverable(db, worker_id, 60) is None
        assert await terminal_control_command_crud.claim_next(db, "missing-terminal-id", worker_id, 60) is None

    terminal_session = await create_terminal_session(
        terminal_session_id=terminal_session_id,
        audit_record_id=None,
        audit_execution_record_id=None,
    )
    async with AsyncSessionLocal() as db:
        command, created = await terminal_session_manager.enqueue_control(
            db,
            "user-1",
            "chat-session-1",
            TerminalWriteRequest(
                terminal_session_id=terminal_session.terminal_session_id,
                request_id="mysql-compile-write-request",
                data="echo mysql",
            ),
        )

    assert created is True
    assert command.id is not None
    command_id = command.id
    recorded_updates = []

    def _record_update(execute_state):
        """记录目标终端表的 ORM 更新语句及其 MySQL 编译结果。"""
        if not execute_state.is_update:
            return
        table_name = execute_state.statement.table.name
        if table_name not in {"terminal_session", "terminal_control_command"}:
            return
        recorded_updates.append((table_name, str(execute_state.statement.compile(dialect=mysql.dialect()))))

    async with AsyncSessionLocal() as db:
        event.listen(db.sync_session, "do_orm_execute", _record_update)
        try:
            cached_terminal = await terminal_session_crud.get(db, terminal_session_id)
            cached_command = await terminal_control_command_crud.get(db, command_id)
            assert cached_terminal is not None
            assert cached_command is not None

            starting_claim = await terminal_session_crud.claim_next_starting(db, worker_id, 60)
            assert starting_claim is not None
            assert starting_claim.locked_by == worker_id
            assert starting_claim.lock_until is not None
            command_claim = await terminal_control_command_crud.claim_next(db, terminal_session_id, worker_id, 60)
            database_now = await get_database_timestamp(db)
            await db.execute(update(TerminalSession).where(TerminalSession.terminal_session_id == terminal_session_id).values(lock_until=database_now - 1))
            await db.commit()
            recovered_claim = await terminal_session_crud.claim_next_recoverable(db, recovery_worker_id, 60)

            async with AsyncSessionLocal() as persisted_db:
                persisted_terminal = await terminal_session_crud.get(persisted_db, terminal_session_id)
                persisted_command = await terminal_control_command_crud.get(persisted_db, command_id)
        finally:
            event.remove(db.sync_session, "do_orm_execute", _record_update)

    assert command_claim is not None
    assert command_claim.status is TerminalControlCommandStatus.PROCESSING
    assert command_claim.locked_by == worker_id
    assert command_claim.lock_until is not None
    assert recovered_claim is not None
    assert recovered_claim.status is TerminalSessionStatus.STARTING
    assert recovered_claim.locked_by == recovery_worker_id
    assert recovered_claim.lock_until is not None
    assert persisted_terminal is not None
    assert persisted_terminal.status is TerminalSessionStatus.STARTING
    assert persisted_terminal.locked_by == recovery_worker_id
    assert persisted_terminal.lock_until is not None
    assert persisted_command is not None
    assert persisted_command.status is TerminalControlCommandStatus.PROCESSING
    assert persisted_command.locked_by == worker_id
    assert persisted_command.lock_until is not None
    assert {table_name for table_name, _ in recorded_updates} == {"terminal_session", "terminal_control_command"}
    for table_name, compiled_sql in recorded_updates:
        normalized_sql = compiled_sql.upper().replace("\n", " ")
        assert "RETURNING" not in normalized_sql
        for from_clause in normalized_sql.split(" FROM ")[1:]:
            assert table_name.upper() not in from_clause.split(" WHERE ", 1)[0]


@pytest.mark.asyncio
async def test_terminal_lost_session_completes_unowned_commands_idempotently():
    terminal_session = await create_terminal_session(
        terminal_session_id="e" * 32,
        audit_record_id=None,
        audit_execution_record_id=None,
    )
    failure_reason = t(ERR_TERMINAL_SESSION_LEASE_LOST)

    async with AsyncSessionLocal() as db:
        await db.execute(
            update(TerminalSession)
            .where(TerminalSession.terminal_session_id == terminal_session.terminal_session_id)
            .values(
                status=TerminalSessionStatus.LOST,
                failure_reason=failure_reason,
                next_output_offset=4,
                next_output_sequence=2,
                locked_by=None,
                lock_until=None,
            )
        )
        await db.commit()

        read_request = TerminalReadRequest(
            terminal_session_id=terminal_session.terminal_session_id,
            offset=0,
        )
        read_command, read_created = await terminal_session_manager.enqueue_read(
            db,
            "user-1",
            "chat-session-1",
            read_request,
            "lost-read-request",
        )
        repeated_read_command, repeated_read_created = await terminal_session_manager.enqueue_read(
            db,
            "user-1",
            "chat-session-1",
            read_request,
            "lost-read-request",
        )
        read_result_payload = await terminal_session_manager.wait_for_command_result(db, read_command.id, 1)
        read_snapshot = read_result_payload.pop("_terminal_snapshot")
        read_result = TerminalReadResult.model_validate(read_result_payload)

        write_request = TerminalWriteRequest(
            terminal_session_id=terminal_session.terminal_session_id,
            request_id="lost-write-request",
            data="ignored",
        )
        write_command, write_created = await terminal_session_manager.enqueue_control(
            db,
            "user-1",
            "chat-session-1",
            write_request,
        )
        repeated_write_command, repeated_write_created = await terminal_session_manager.enqueue_control(
            db,
            "user-1",
            "chat-session-1",
            write_request,
        )
        with pytest.raises(RuntimeError) as command_error:
            await terminal_session_manager.wait_for_command_result(db, write_command.id, 1)

        close_request = TerminalCloseRequest(
            terminal_session_id=terminal_session.terminal_session_id,
            request_id="lost-close-request",
        )
        close_command, close_created = await terminal_session_manager.enqueue_control(
            db,
            "user-1",
            "chat-session-1",
            close_request,
        )
        close_command_id = close_command.id
        assert close_command_id is not None
        close_result = await terminal_session_manager.wait_for_command_result(
            db,
            close_command_id,
            1,
            terminal_session_id=terminal_session.terminal_session_id,
        )
        close_snapshot = close_result.pop("_terminal_snapshot")
        persisted_session = await terminal_session_crud.get(db, terminal_session.terminal_session_id)
        commands = await terminal_control_command_crud.list_by_session(db, terminal_session.terminal_session_id)

        with pytest.raises(ResourceNotFoundException):
            await terminal_session_manager.enqueue_read(
                db,
                "user-1",
                "chat-session-1",
                read_request,
                "lost-read-after-close-request",
            )
        with pytest.raises(ResourceNotFoundException):
            await terminal_session_manager.enqueue_control(
                db,
                "user-1",
                "chat-session-1",
                TerminalCloseRequest(
                    terminal_session_id=terminal_session.terminal_session_id,
                    request_id="lost-close-after-close-request",
                ),
            )

    assert read_created is True
    assert repeated_read_created is False
    assert repeated_read_command.id == read_command.id
    assert read_snapshot["status"] == TerminalSessionStatus.LOST.value
    assert read_result.read_status is TerminalOutputReadStatus.EXPIRED
    assert read_result.requested_offset == 0
    assert read_result.next_offset == 4
    assert read_result.latest_offset == 4
    assert read_result.output == ""
    assert read_result.eof is True
    assert close_created is True
    assert close_result["status"] == TerminalSessionStatus.LOST.value
    assert close_result["output"] == ""
    assert close_result["start_offset"] == 4
    assert close_result["next_offset"] == 4
    assert close_result["latest_offset"] == 4
    assert close_result["output_truncated"] is True
    assert close_snapshot["status"] == TerminalSessionStatus.LOST.value
    assert write_created is True
    assert repeated_write_created is False
    assert repeated_write_command.id == write_command.id
    assert str(command_error.value) == t(ERR_TERMINAL_COMMAND_FAILED, error=t(ERR_TERMINAL_PTY_CLOSED))
    assert persisted_session is None
    assert commands == []


@pytest.mark.asyncio
async def test_list_active_audit_execution_record_ids_excludes_final_sessions_and_other_audits():
    cases = [
        (TerminalSessionStatus.STARTING, 200, 2001),
        (TerminalSessionStatus.RUNNING, 200, 2002),
        (TerminalSessionStatus.CLOSING, 200, 2003),
        (TerminalSessionStatus.EXITED, 200, 2004),
        (TerminalSessionStatus.FAILED, 200, 2005),
        (TerminalSessionStatus.LOST, 200, 2006),
        (TerminalSessionStatus.STARTING, 201, 2007),
    ]
    for index, (status, audit_record_id, audit_execution_record_id) in enumerate(cases):
        await create_terminal_session(
            terminal_session_id=f"l{index}" + "s" * 31,
            audit_record_id=audit_record_id,
            audit_execution_record_id=audit_execution_record_id,
        )
        async with AsyncSessionLocal() as db:
            await db.execute(update(TerminalSession).where(TerminalSession.terminal_session_id == f"l{index}" + "s" * 31).values(status=status))
            await db.commit()

    async with AsyncSessionLocal() as db:
        active_ids = await terminal_session_crud.list_active_audit_execution_record_ids(db, audit_record_id=200)

    assert active_ids == {2001, 2002, 2003}


@pytest.mark.asyncio
async def test_terminal_command_claim_requires_session_lease_and_owner_completion():
    terminal_session = await create_terminal_session(
        terminal_session_id="c" * 32,
        audit_record_id=106,
        audit_execution_record_id=1006,
        allowed_actions={TerminalAction.WRITE},
    )
    request = TerminalWriteRequest(
        terminal_session_id=terminal_session.terminal_session_id,
        request_id="write-request-0002",
        data="print('ready')",
    )

    async with AsyncSessionLocal() as db:
        command, created = await terminal_session_manager.enqueue_control(
            db,
            "user-1",
            "chat-session-1",
            request,
        )
        assert created is True
        assert await terminal_control_command_crud.claim_next(db, terminal_session.terminal_session_id, "worker-b", 60) is None
        session_claim = await terminal_session_crud.try_claim_starting(db, terminal_session.terminal_session_id, "worker-a", 60)
        blocked_command = await terminal_control_command_crud.claim_next(db, terminal_session.terminal_session_id, "worker-b", 60)
        claimed_command = await terminal_control_command_crud.claim_next(db, terminal_session.terminal_session_id, "worker-a", 60)
        duplicate_claim = await terminal_control_command_crud.claim_next(db, terminal_session.terminal_session_id, "worker-a", 60)
        wrong_worker_marked = await terminal_control_command_crud.mark_succeeded(
            db,
            command.id,
            "worker-b",
            {"stdout": "wrong"},
        )
        correct_worker_marked = await terminal_control_command_crud.mark_succeeded(
            db,
            command.id,
            "worker-a",
            {"stdout": "ready"},
        )

    async with AsyncSessionLocal() as db:
        commands = await terminal_control_command_crud.list_by_session(db, terminal_session.terminal_session_id)

    assert session_claim is not None
    assert blocked_command is None
    assert claimed_command is not None
    assert claimed_command.status is TerminalControlCommandStatus.PROCESSING
    assert claimed_command.locked_by == "worker-a"
    assert duplicate_claim is None
    assert wrong_worker_marked is False
    assert correct_worker_marked is True
    assert len(commands) == 1
    assert commands[0].status is TerminalControlCommandStatus.SUCCEEDED
    assert commands[0].result == {"stdout": "ready"}
    assert commands[0].locked_by is None
    assert commands[0].lock_until is None


@pytest.mark.asyncio
async def test_terminal_command_completion_requires_current_session_lease_owner():
    terminal_session = await create_terminal_session(
        terminal_session_id="d" * 32,
        audit_record_id=109,
        audit_execution_record_id=1009,
        allowed_actions={TerminalAction.WRITE},
    )
    request = TerminalWriteRequest(
        terminal_session_id=terminal_session.terminal_session_id,
        request_id="write-request-0003",
        data="print('ready')",
    )

    async with AsyncSessionLocal() as db:
        command, created = await terminal_session_manager.enqueue_control(
            db,
            "user-1",
            "chat-session-1",
            request,
        )
        session_claim = await terminal_session_crud.try_claim_starting(
            db,
            terminal_session.terminal_session_id,
            "worker-a",
            60,
        )
        claimed_command = await terminal_control_command_crud.claim_next(
            db,
            terminal_session.terminal_session_id,
            "worker-a",
            60,
        )
        database_now = await get_database_timestamp(db)
        await db.execute(update(TerminalSession).where(TerminalSession.terminal_session_id == terminal_session.terminal_session_id).values(lock_until=database_now - 1))
        await db.commit()

        takeover = await terminal_session_crud.try_claim_starting(
            db,
            terminal_session.terminal_session_id,
            "worker-b",
            60,
        )
        old_worker_marked = await terminal_control_command_crud.mark_succeeded(
            db,
            command.id,
            "worker-a",
            {"stdout": "stale"},
        )
        command_after = await terminal_control_command_crud.get(db, command.id)
        command_lease_now = await get_database_timestamp(db)

    assert created is True
    assert session_claim is not None
    assert claimed_command is not None
    assert takeover is None
    assert old_worker_marked is False
    assert command_after is not None
    assert command_after.status is TerminalControlCommandStatus.PROCESSING
    assert command_after.locked_by == "worker-a"
    assert command_after.lock_until >= command_lease_now


def test_terminal_model_metadata_marks_persisted_fields_not_nullable():
    for column_name in ("audit_record_id", "audit_execution_record_id", "process_identity"):
        assert TerminalSession.__table__.c[column_name].nullable is True
    for column_name in (
        "terminal_session_id",
        "uid",
        "session_id",
        "original_tool_call_id",
        "profile_id",
        "command",
        "working_directory",
        "status",
        "allowed_actions",
        "created_at",
        "updated_at",
    ):
        assert TerminalSession.__table__.c[column_name].nullable is False
    for column_name in ("payload", "created_at", "updated_at"):
        assert TerminalControlCommand.__table__.c[column_name].nullable is False
