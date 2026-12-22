import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.terminal.session import (
    terminal_control_command_crud,
    terminal_session_crud,
)
from app.core.notifications.inbox import NotificationInbox
from app.core.notifications.protocol import Notification, NotificationTopic
from app.core.terminal import ALL_TERMINAL_ACTIONS, TerminalAction
from app.core.terminal.manager import terminal_session_manager
from app.models.terminal_session import TerminalControlCommand, TerminalSession
from tests.integration.terminal import test_terminal_shell_workflow as shell_workflow_tests

isolated_terminal_database = shell_workflow_tests.isolated_terminal_database
TEST_UID = shell_workflow_tests.TEST_UID
TEST_SESSION_ID = shell_workflow_tests.TEST_SESSION_ID


async def _create_terminal_session(
    db: AsyncSession,
    terminal_session_id: str,
    *,
    commit: bool = True,
) -> TerminalSession:
    return await terminal_session_manager.create_session(
        db,
        uid=TEST_UID,
        session_id=TEST_SESSION_ID,
        profile_id=1,
        original_tool_call_id=f"terminal-notification-test-{terminal_session_id}",
        audit_record_id=None,
        audit_execution_record_id=None,
        command="unused-notification-command",
        working_directory=".",
        allowed_actions=ALL_TERMINAL_ACTIONS,
        terminal_session_id=terminal_session_id,
        commit=commit,
    )


async def _take_notifications(
    inbox: NotificationInbox,
    *,
    expected_count: int = 1,
) -> tuple[Notification, ...]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5
    notifications: list[Notification] = []
    while len(notifications) < expected_count:
        remaining = deadline - loop.time()
        assert remaining > 0, "timed out waiting for terminal notifications"
        assert await inbox.wait(min(5, remaining))
        batch = inbox.take()
        assert batch.full_scan is False
        notifications.extend(batch.notifications)
    assert len(notifications) == expected_count
    return tuple(notifications)


async def _assert_no_notification(inbox: NotificationInbox) -> None:
    assert await inbox.wait(0.05) is False


def _assert_notification(
    notification: Notification,
    *,
    topic: NotificationTopic,
    event: str,
    resource_id: str,
) -> None:
    assert notification.topic == topic
    assert notification.event == event
    assert notification.source == "terminal-shell-workflow-test"
    assert notification.resource is not None
    assert notification.resource.type == "terminal_session"
    assert notification.resource.id == resource_id
    assert notification.data == {}


async def _create_committed_session(
    factory,
    inbox: NotificationInbox,
    terminal_session_id: str,
) -> None:
    async with factory() as db:
        terminal_session = await _create_terminal_session(db, terminal_session_id)
    assert terminal_session.terminal_session_id == terminal_session_id
    notifications = await _take_notifications(inbox)
    _assert_notification(
        notifications[0],
        topic=NotificationTopic.TERMINAL_SESSION,
        event="created",
        resource_id=terminal_session_id,
    )


def _payload_hash(payload: dict[str, str]) -> str:
    serialized_payload = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(serialized_payload.encode("utf-8")).hexdigest()


async def _delete_one_session(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    terminal_session_ids: list[str],
) -> int:
    return await terminal_session_crud.delete_session(
        db,
        terminal_session_ids[0],
        commit=False,
    )


async def _delete_by_chat_session(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    terminal_session_ids: list[str],
) -> int:
    return await terminal_session_crud.delete_by_chat_session(
        db,
        uid=uid,
        session_id=session_id,
        terminal_session_ids=terminal_session_ids,
        commit=False,
    )


async def _delete_by_uid(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    terminal_session_ids: list[str],
) -> int:
    return await terminal_session_crud.delete_by_uid(db, uid=uid)


DeleteOperation = Callable[..., Awaitable[int]]


@pytest.mark.asyncio
async def test_terminal_session_notifications_follow_commit_and_rollback(isolated_terminal_database):
    inbox = isolated_terminal_database
    inbox.take()
    factory = shell_workflow_tests.AsyncSessionLocal
    committed_session_id = "terminal-notification-created-0001"

    async with factory() as db:
        terminal_session = await _create_terminal_session(
            db,
            committed_session_id,
            commit=False,
        )
        assert terminal_session.terminal_session_id == committed_session_id
        await _assert_no_notification(inbox)
        async with factory() as observer:
            assert await observer.get(TerminalSession, committed_session_id) is None
        await db.commit()

    notifications = await _take_notifications(inbox)
    notification = notifications[0]
    _assert_notification(
        notification,
        topic=NotificationTopic.TERMINAL_SESSION,
        event="created",
        resource_id=committed_session_id,
    )
    assert notification.scope.uid == TEST_UID
    assert notification.scope.session_id == TEST_SESSION_ID
    assert notification.scope.profile_id == 1
    async with factory() as observer:
        stored_session = await observer.get(TerminalSession, committed_session_id)
    assert stored_session is not None
    assert stored_session.uid == TEST_UID
    assert stored_session.session_id == TEST_SESSION_ID
    assert stored_session.profile_id == 1

    rolled_back_session_id = "terminal-notification-create-rollback"
    async with factory() as db:
        await _create_terminal_session(
            db,
            rolled_back_session_id,
            commit=False,
        )
        await db.rollback()

    await _assert_no_notification(inbox)
    async with factory() as observer:
        assert await observer.get(TerminalSession, rolled_back_session_id) is None


@pytest.mark.asyncio
async def test_terminal_command_notifications_are_compact_and_idempotent(isolated_terminal_database):
    inbox = isolated_terminal_database
    inbox.take()
    factory = shell_workflow_tests.AsyncSessionLocal
    terminal_session_id = "terminal-notification-command-session"
    await _create_committed_session(factory, inbox, terminal_session_id)

    request_id = "terminal-notification-command-request"
    payload = {"data": "private-terminal-command-payload"}
    payload_hash = _payload_hash(payload)
    async with factory() as db:
        command, created = await terminal_control_command_crud.enqueue(
            db,
            terminal_session_id,
            request_id,
            TerminalAction.WRITE,
            payload,
            payload_hash,
            commit=False,
        )
        assert created is True
        assert command.id is not None
        await _assert_no_notification(inbox)
        async with factory() as observer:
            assert await observer.get(TerminalControlCommand, command.id) is None
        await db.commit()

    notifications = await _take_notifications(inbox)
    notification = notifications[0]
    _assert_notification(
        notification,
        topic=NotificationTopic.TERMINAL_COMMAND,
        event="queued",
        resource_id=terminal_session_id,
    )
    assert notification.scope.uid is None
    assert notification.scope.session_id is None
    assert notification.scope.profile_id is None
    assert "private-terminal-command-payload" not in notification.model_dump_json()
    async with factory() as observer:
        stored_command = await terminal_control_command_crud.get_by_session_request(
            observer,
            terminal_session_id,
            request_id,
        )
        stored_commands = await terminal_control_command_crud.list_by_session(
            observer,
            terminal_session_id,
        )
    assert stored_command is not None
    assert stored_command.payload == payload
    assert stored_command.payload_hash == payload_hash
    assert len(stored_commands) == 1

    async with factory() as db:
        duplicate, created = await terminal_control_command_crud.enqueue(
            db,
            terminal_session_id,
            request_id,
            TerminalAction.WRITE,
            payload,
            payload_hash,
        )
        assert created is False
        assert duplicate.id == stored_command.id
        await db.commit()

    await _assert_no_notification(inbox)
    async with factory() as observer:
        stored_commands = await terminal_control_command_crud.list_by_session(
            observer,
            terminal_session_id,
        )
    assert len(stored_commands) == 1

    rolled_back_request_id = "terminal-notification-command-rollback"
    rolled_back_payload = {"data": "rolled-back-command-payload"}
    async with factory() as db:
        _, created = await terminal_control_command_crud.enqueue(
            db,
            terminal_session_id,
            rolled_back_request_id,
            TerminalAction.WRITE,
            rolled_back_payload,
            _payload_hash(rolled_back_payload),
            commit=False,
        )
        assert created is True
        await db.rollback()

    await _assert_no_notification(inbox)
    async with factory() as observer:
        assert (
            await terminal_control_command_crud.get_by_session_request(
                observer,
                terminal_session_id,
                rolled_back_request_id,
            )
            is None
        )
        stored_commands = await terminal_control_command_crud.list_by_session(
            observer,
            terminal_session_id,
        )
    assert len(stored_commands) == 1


@pytest.mark.parametrize(
    ("delete_operation", "expected_deleted_count"),
    [
        pytest.param(_delete_one_session, 1, id="single-session"),
        pytest.param(_delete_by_chat_session, 2, id="chat-session-batch"),
        pytest.param(_delete_by_uid, 2, id="uid-batch"),
    ],
)
@pytest.mark.asyncio
async def test_terminal_session_deletion_notifications_follow_commit(
    isolated_terminal_database,
    delete_operation: DeleteOperation,
    expected_deleted_count: int,
):
    inbox = isolated_terminal_database
    inbox.take()
    factory = shell_workflow_tests.AsyncSessionLocal
    terminal_session_ids = [
        "terminal-notification-delete-session-0",
        "terminal-notification-delete-session-1",
    ]
    for terminal_session_id in terminal_session_ids:
        await _create_committed_session(factory, inbox, terminal_session_id)
    deleted_session_ids = terminal_session_ids[:expected_deleted_count]
    async with factory() as db:
        deleted_count = await delete_operation(
            db,
            uid=TEST_UID,
            session_id=TEST_SESSION_ID,
            terminal_session_ids=deleted_session_ids,
        )
        assert deleted_count == expected_deleted_count
        await _assert_no_notification(inbox)
        async with factory() as observer:
            for terminal_session_id in terminal_session_ids:
                assert await observer.get(TerminalSession, terminal_session_id) is not None
        await db.commit()

    notifications = await _take_notifications(
        inbox,
        expected_count=expected_deleted_count,
    )
    assert {notification.resource.id for notification in notifications if notification.resource is not None} == set(deleted_session_ids)
    for notification in notifications:
        _assert_notification(
            notification,
            topic=NotificationTopic.TERMINAL_SESSION,
            event="deleted",
            resource_id=notification.resource.id,
        )
    async with factory() as observer:
        for terminal_session_id in deleted_session_ids:
            assert await observer.get(TerminalSession, terminal_session_id) is None
        for terminal_session_id in terminal_session_ids[expected_deleted_count:]:
            assert await observer.get(TerminalSession, terminal_session_id) is not None


@pytest.mark.asyncio
async def test_terminal_session_delete_rollback_preserves_session_without_notification(isolated_terminal_database):
    inbox = isolated_terminal_database
    inbox.take()
    factory = shell_workflow_tests.AsyncSessionLocal
    terminal_session_id = "terminal-notification-delete-rollback"
    await _create_committed_session(factory, inbox, terminal_session_id)

    async with factory() as db:
        assert (
            await terminal_session_crud.delete_session(
                db,
                terminal_session_id,
                commit=False,
            )
            == 1
        )
        await _assert_no_notification(inbox)
        await db.rollback()

    await _assert_no_notification(inbox)
    async with factory() as observer:
        preserved_session = await observer.get(TerminalSession, terminal_session_id)
    assert preserved_session is not None
