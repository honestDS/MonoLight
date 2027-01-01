import re
from collections.abc import AsyncGenerator
from datetime import datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.chat import router
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.security import get_current_user
from app.models.message import Message, MessageRole, MessageType
from app.models.session import ChatSession
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SESSION_REPLY_ACTIVE_STATUSES,
    SessionReplySourceType,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.models.user import User
from app.providers.database import get_db

ACTIVITY_FIELDS = {
    "session_id",
    "latest_message_id",
    "last_active",
    "source",
    "is_reply_running",
    "is_loading",
    "is_context_summarizing",
    "reply_activity",
}
ACTIVITY_EXTENDED_FIELDS = {
    "title",
    "is_owned",
    "last_read_message_id",
    "last_read_at",
    "is_running",
    "completed_message_id",
    "completed_status",
    "has_unread_result",
    "subagent_board_revision",
    "subagent_board_profile_id",
}
ACTIVITY_RESPONSE_FIELDS = ACTIVITY_FIELDS | ACTIVITY_EXTENDED_FIELDS
INTERACTIVE_WORK_TYPES = (
    SessionReplyWorkType.FOREGROUND_REPLY,
    SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
)
STATUS_CASES = [(work_type, status, work_type in INTERACTIVE_WORK_TYPES and status in SESSION_REPLY_ACTIVE_STATUSES) for work_type in SessionReplyWorkType for status in SessionReplyWorkStatus]


def _activity_defaults(*, is_owned: bool, **overrides: object) -> dict[str, object]:
    defaults: dict[str, object] = {
        "title": None,
        "is_owned": is_owned,
        "reply_activity": None,
        "last_read_message_id": None,
        "last_read_at": None,
        "is_running": False,
        "is_context_summarizing": False,
        "completed_message_id": None,
        "completed_status": None,
        "has_unread_result": False,
        "subagent_board_revision": 0,
        "subagent_board_profile_id": None,
    }
    defaults.update(overrides)
    return defaults


@pytest_asyncio.fixture
async def db_session(database_factory) -> AsyncGenerator[AsyncSession]:
    async with database_factory(foreign_keys=True) as session_factory:
        async with session_factory() as session:
            yield session


def _build_app(db: AsyncSession, auth_state: dict[str, object]) -> FastAPI:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")

    async def override_get_db() -> AsyncGenerator[AsyncSession]:
        yield db

    def override_get_current_user() -> SimpleNamespace:
        return SimpleNamespace(
            uid=auth_state["uid"],
            is_superuser=auth_state["is_superuser"],
        )

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_get_current_user
    return app


@pytest_asyncio.fixture
async def api_context(db_session: AsyncSession):
    auth_state: dict[str, object] = {"uid": "user-1", "is_superuser": False}
    app = _build_app(db_session, auth_state)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        yield db_session, auth_state, client


def _make_session(
    session_id: str,
    uid: str,
    *,
    created_at: datetime,
    source: str = "http",
    title: str | None = None,
) -> ChatSession:
    return ChatSession(
        session_id=session_id,
        uid=uid,
        source=source,
        title=title,
        created_at=created_at,
    )


async def _persist_message(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    created_at: datetime,
    role: MessageRole = MessageRole.USER,
    content: str = "message",
) -> Message:
    message = Message(
        session_id=session_id,
        uid=uid,
        role=role,
        type=MessageType.TEXT,
        content=content,
        profile_id=1,
        created_at=created_at,
    )
    await message_crud.persist(db, message=message, commit=False)
    return message


async def _add_work(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    work_type: SessionReplyWorkType,
    status: SessionReplyWorkStatus,
    sequence_no: int = 1,
    source_type: SessionReplySourceType = SessionReplySourceType.USER_MESSAGE,
    source_id: str = "source",
) -> SessionReplyWorkItem:
    work = SessionReplyWorkItem(
        uid=uid,
        session_id=session_id,
        profile_id=1,
        sequence_no=sequence_no,
        work_type=work_type,
        source_type=source_type,
        source_id=source_id,
        dedupe_key=f"{session_id}:{sequence_no}:{work_type.value}:{status.value}",
        status=status,
        execution_state={"message_source": "http"},
        locked_by="worker" if status == SessionReplyWorkStatus.RUNNING else None,
        lock_until=2_000_000_000 if status == SessionReplyWorkStatus.RUNNING else None,
        available_at=0,
    )
    db.add(work)
    await db.commit()
    return work


async def _persist_stream_event(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
    sequence_no: int,
    event_type: str,
    work_sequence_no: int | None = None,
) -> None:
    assert work.id is not None
    persisted_work_sequence_no = work.sequence_no
    if work_sequence_no is not None:
        persisted_work_sequence_no = work_sequence_no
    db.add(
        SessionReplyStreamEvent(
            work_id=work.id,
            sequence_no=sequence_no,
            event={
                "type": event_type,
                "session_id": work.session_id,
                "work_id": work.id,
                "work_sequence_no": persisted_work_sequence_no,
                "event_sequence_no": sequence_no,
            },
        )
    )
    await db.commit()


async def _assert_context_summary_flags(
    client: httpx.AsyncClient,
    *,
    expected: dict[str, bool],
) -> None:
    for endpoint in ("/api/v1/chat/sessions/activity", "/api/v1/chat/sessions/list"):
        response = await client.get(endpoint)
        assert response.status_code == 200
        rows = {row["session_id"]: row["is_context_summarizing"] for row in response.json()["data"]}
        assert set(rows) == set(expected)
        assert rows == expected


async def _add_users(db: AsyncSession, *uids: str) -> None:
    db.add_all([User(uid=uid, username=uid) for uid in uids])
    await db.commit()


@pytest.mark.asyncio
async def test_activity_returns_all_owned_sessions_with_exact_projection_and_isolation(api_context) -> None:
    db, auth_state, client = api_context
    base = datetime(2026, 2, 1, 1, 2, 3)
    empty_session = _make_session("empty-session", "user-1", created_at=base, source="")
    message_session = _make_session("message-session", "user-1", created_at=base, source="websocket")
    other_session = _make_session("other-session", "user-2", created_at=base + timedelta(days=1), title="Other session")
    db.add_all([empty_session, message_session, other_session])
    await db.commit()
    message = await _persist_message(
        db,
        session_id=message_session.session_id,
        uid=message_session.uid,
        created_at=datetime(2026, 2, 2, 3, 4, 5),
    )
    await db.commit()

    response = await client.get("/api/v1/chat/sessions/activity")
    assert response.status_code == 200
    data = response.json()["data"]
    assert data == [
        {
            "session_id": "message-session",
            "latest_message_id": message.id,
            "last_active": "2026-02-02 03:04:05",
            "source": "websocket",
            "is_reply_running": False,
            "is_loading": False,
            **_activity_defaults(is_owned=True),
        },
        {
            "session_id": "empty-session",
            "latest_message_id": None,
            "last_active": "2026-02-01 01:02:03",
            "source": "http",
            "is_reply_running": False,
            "is_loading": False,
            **_activity_defaults(is_owned=True),
        },
    ]
    assert all(set(row) == ACTIVITY_RESPONSE_FIELDS for row in data)

    auth_state["is_superuser"] = True
    admin_response = await client.get("/api/v1/chat/sessions/activity")
    assert admin_response.json()["data"] == [
        {
            "session_id": "message-session",
            "latest_message_id": message.id,
            "last_active": "2026-02-02 03:04:05",
            "source": "websocket",
            "is_reply_running": False,
            "is_loading": False,
            **_activity_defaults(is_owned=True),
        },
        {
            "session_id": "other-session",
            "latest_message_id": None,
            "last_active": "2026-02-02 01:02:03",
            "source": "http",
            "is_reply_running": False,
            "is_loading": False,
            **_activity_defaults(is_owned=False, title="Other session"),
        },
        {
            "session_id": "empty-session",
            "latest_message_id": None,
            "last_active": "2026-02-01 01:02:03",
            "source": "http",
            "is_reply_running": False,
            "is_loading": False,
            **_activity_defaults(is_owned=True),
        },
    ]

    auth_state.update(uid="user-2", is_superuser=False)
    other_response = await client.get("/api/v1/chat/sessions/activity")
    assert [row["session_id"] for row in other_response.json()["data"]] == ["other-session"]


@pytest.mark.asyncio
async def test_activity_and_full_list_reflect_admin_cross_user_updates(api_context) -> None:
    db, auth_state, client = api_context
    await _add_users(db, "user-1", "user-2")
    admin_session_id = "admin-session"
    other_session_id = "other-session"
    admin_session = _make_session(
        admin_session_id,
        "user-1",
        created_at=datetime(2026, 8, 1, 1, 2, 3),
    )
    other_session = _make_session(
        other_session_id,
        "user-2",
        created_at=datetime(2026, 8, 1, 2, 3, 4),
    )
    db.add_all([admin_session, other_session])
    await db.commit()
    auth_state["is_superuser"] = True

    activity_response = await client.get("/api/v1/chat/sessions/activity")
    full_response = await client.get("/api/v1/chat/sessions/list")
    assert activity_response.status_code == 200
    assert full_response.status_code == 200
    activity_data = activity_response.json()["data"]
    full_data = full_response.json()["data"]
    activity_by_session = {row["session_id"]: row for row in activity_data}
    full_by_session = {row["session_id"]: row for row in full_data}
    assert set(activity_by_session) == set(full_by_session) == {admin_session_id, other_session_id}
    assert {session_id: {field: row[field] for field in ACTIVITY_FIELDS} for session_id, row in activity_by_session.items()} == {session_id: {field: row[field] for field in ACTIVITY_FIELDS} for session_id, row in full_by_session.items()}

    other_message = await _persist_message(
        db,
        session_id=other_session_id,
        uid="user-2",
        created_at=datetime(2026, 8, 2, 3, 4, 5),
    )
    await db.commit()
    work = await _add_work(
        db,
        session_id=other_session_id,
        uid="user-2",
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.RUNNING,
    )

    activity_response = await client.get("/api/v1/chat/sessions/activity")
    full_response = await client.get("/api/v1/chat/sessions/list")
    assert activity_response.status_code == 200
    assert full_response.status_code == 200
    activity_data = activity_response.json()["data"]
    full_data = full_response.json()["data"]
    activity_by_session = {row["session_id"]: row for row in activity_data}
    full_by_session = {row["session_id"]: row for row in full_data}
    assert set(activity_by_session) == set(full_by_session) == {admin_session_id, other_session_id}
    assert activity_by_session[other_session_id]["latest_message_id"] == other_message.id
    assert activity_by_session[other_session_id]["last_active"] == "2026-08-02 03:04:05"
    assert activity_by_session[other_session_id]["is_reply_running"] is True
    assert {session_id: {field: row[field] for field in ACTIVITY_FIELDS} for session_id, row in activity_by_session.items()} == {session_id: {field: row[field] for field in ACTIVITY_FIELDS} for session_id, row in full_by_session.items()}

    assert await session_reply_work_item_crud.mark_terminal(
        db,
        work_id=work.id,
        worker_id="worker",
        status=SessionReplyWorkStatus.SUCCEEDED,
    )
    await db.commit()

    activity_response = await client.get("/api/v1/chat/sessions/activity")
    full_response = await client.get("/api/v1/chat/sessions/list")
    assert activity_response.status_code == 200
    assert full_response.status_code == 200
    activity_data = activity_response.json()["data"]
    full_data = full_response.json()["data"]
    activity_by_session = {row["session_id"]: row for row in activity_data}
    full_by_session = {row["session_id"]: row for row in full_data}
    assert set(activity_by_session) == set(full_by_session) == {admin_session_id, other_session_id}
    assert activity_by_session[other_session_id]["is_reply_running"] is False
    assert {session_id: {field: row[field] for field in ACTIVITY_FIELDS} for session_id, row in activity_by_session.items()} == {session_id: {field: row[field] for field in ACTIVITY_FIELDS} for session_id, row in full_by_session.items()}

    auth_state["is_superuser"] = False
    regular_response = await client.get("/api/v1/chat/sessions/activity")
    assert regular_response.status_code == 200
    assert {row["session_id"] for row in regular_response.json()["data"]} == {admin_session_id}


@pytest.mark.asyncio
async def test_activity_does_not_truncate_owned_sessions_over_one_hundred(api_context) -> None:
    db, _auth_state, client = api_context
    base = datetime(2026, 3, 1)
    sessions = [
        _make_session(
            f"many-session-{index:03d}",
            "user-1",
            created_at=base + timedelta(seconds=index),
        )
        for index in range(105)
    ]
    db.add_all(sessions)
    await db.commit()

    response = await client.get("/api/v1/chat/sessions/activity")
    assert response.status_code == 200
    data = response.json()["data"]
    assert len(data) == 105
    assert {row["session_id"] for row in data} == {session.session_id for session in sessions}
    assert [row["session_id"] for row in data] == sorted(
        (session.session_id for session in sessions),
        reverse=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("work_type", "status", "expected_reply"), STATUS_CASES)
async def test_activity_projects_sidebar_loading_and_interactive_reply_statuses(
    api_context,
    work_type: SessionReplyWorkType,
    status: SessionReplyWorkStatus,
    expected_reply: bool,
) -> None:
    db, _auth_state, client = api_context
    await _add_users(db, "user-1")
    session = _make_session(
        "status-session",
        "user-1",
        created_at=datetime(2026, 4, 1, 1, 2, 3),
    )
    db.add(session)
    await db.commit()
    await _add_work(
        db,
        session_id=session.session_id,
        uid=session.uid,
        work_type=work_type,
        status=status,
    )

    response = await client.get("/api/v1/chat/sessions/activity")
    assert response.status_code == 200
    activity_row = response.json()["data"][0]
    assert activity_row["is_loading"] is (status in SESSION_REPLY_ACTIVE_STATUSES)
    assert activity_row["is_reply_running"] is expected_reply

    full_response = await client.get("/api/v1/chat/sessions/list")
    assert full_response.status_code == 200
    full_row = full_response.json()["data"][0]
    assert {field: full_row[field] for field in ACTIVITY_FIELDS} == {field: activity_row[field] for field in ACTIVITY_FIELDS}


@pytest.mark.asyncio
async def test_activity_stays_running_for_older_active_work_with_newer_terminal_work(api_context) -> None:
    db, _auth_state, client = api_context
    session = _make_session(
        "mixed-status-session",
        "user-1",
        created_at=datetime(2026, 5, 1, 1, 2, 3),
    )
    db.add(session)
    await db.commit()
    await _add_work(
        db,
        session_id=session.session_id,
        uid=session.uid,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.RUNNING,
        sequence_no=1,
    )
    await _add_work(
        db,
        session_id=session.session_id,
        uid=session.uid,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.SUCCEEDED,
        sequence_no=2,
    )

    response = await client.get("/api/v1/chat/sessions/activity")
    assert response.status_code == 200
    assert response.json()["data"][0]["is_reply_running"] is True
    assert response.json()["data"][0]["is_loading"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("work_type", INTERACTIVE_WORK_TYPES)
async def test_activity_and_full_list_track_persisted_context_summary_lifecycle(
    api_context,
    work_type: SessionReplyWorkType,
) -> None:
    db, _auth_state, client = api_context
    await _add_users(db, "user-1")
    target_session = _make_session(
        "context-summary-session",
        "user-1",
        created_at=datetime(2026, 8, 1, 1, 2, 3),
    )
    isolated_session = _make_session(
        "isolated-context-summary-session",
        "user-1",
        created_at=datetime(2026, 8, 1, 1, 2, 4),
    )
    db.add_all([target_session, isolated_session])
    await db.commit()
    work = await _add_work(
        db,
        session_id=target_session.session_id,
        uid=target_session.uid,
        work_type=work_type,
        status=SessionReplyWorkStatus.RUNNING,
    )
    expected = {
        target_session.session_id: False,
        isolated_session.session_id: False,
    }

    await _assert_context_summary_flags(client, expected=expected)

    await _persist_stream_event(
        db,
        work=work,
        sequence_no=1,
        event_type="context_summary_start",
    )
    expected[target_session.session_id] = True
    await _assert_context_summary_flags(client, expected=expected)

    await _persist_stream_event(
        db,
        work=work,
        sequence_no=2,
        event_type="agent_loop_start",
    )
    await _assert_context_summary_flags(client, expected=expected)

    await _persist_stream_event(
        db,
        work=work,
        sequence_no=3,
        event_type="context_summary_end",
    )
    expected[target_session.session_id] = False
    await _assert_context_summary_flags(client, expected=expected)

    await _persist_stream_event(
        db,
        work=work,
        sequence_no=4,
        event_type="context_summary_start",
    )
    expected[target_session.session_id] = True
    await _assert_context_summary_flags(client, expected=expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal_status",
    [
        SessionReplyWorkStatus.SUCCEEDED,
        SessionReplyWorkStatus.FAILED,
        SessionReplyWorkStatus.CANCELLED,
    ],
)
async def test_activity_and_full_list_clear_context_summary_for_terminal_work(
    api_context,
    terminal_status: SessionReplyWorkStatus,
) -> None:
    db, _auth_state, client = api_context
    await _add_users(db, "user-1")
    target_session = _make_session(
        "terminal-context-summary-session",
        "user-1",
        created_at=datetime(2026, 8, 2, 1, 2, 3),
    )
    isolated_session = _make_session(
        "terminal-isolated-context-summary-session",
        "user-1",
        created_at=datetime(2026, 8, 2, 1, 2, 4),
    )
    db.add_all([target_session, isolated_session])
    await db.commit()
    work = await _add_work(
        db,
        session_id=target_session.session_id,
        uid=target_session.uid,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.RUNNING,
    )
    await _persist_stream_event(
        db,
        work=work,
        sequence_no=1,
        event_type="context_summary_start",
    )
    await _assert_context_summary_flags(
        client,
        expected={
            target_session.session_id: True,
            isolated_session.session_id: False,
        },
    )

    assert work.id is not None
    assert await session_reply_work_item_crud.mark_terminal(
        db,
        work_id=work.id,
        worker_id="worker",
        status=terminal_status,
    )
    await _assert_context_summary_flags(
        client,
        expected={
            target_session.session_id: False,
            isolated_session.session_id: False,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "work_type",
    [
        SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY,
        SessionReplyWorkType.BACKGROUND_TASK_RESUME,
        SessionReplyWorkType.AGENT_WORK,
    ],
)
async def test_activity_and_full_list_ignore_context_summary_for_noninteractive_work(
    api_context,
    work_type: SessionReplyWorkType,
) -> None:
    db, _auth_state, client = api_context
    await _add_users(db, "user-1")
    target_session = _make_session(
        "noninteractive-context-summary-session",
        "user-1",
        created_at=datetime(2026, 8, 3, 1, 2, 3),
    )
    isolated_session = _make_session(
        "noninteractive-isolated-context-summary-session",
        "user-1",
        created_at=datetime(2026, 8, 3, 1, 2, 4),
    )
    db.add_all([target_session, isolated_session])
    await db.commit()
    work = await _add_work(
        db,
        session_id=target_session.session_id,
        uid=target_session.uid,
        work_type=work_type,
        status=SessionReplyWorkStatus.RUNNING,
    )
    await _persist_stream_event(
        db,
        work=work,
        sequence_no=1,
        event_type="context_summary_start",
    )

    await _assert_context_summary_flags(
        client,
        expected={
            target_session.session_id: False,
            isolated_session.session_id: False,
        },
    )


@pytest.mark.asyncio
async def test_activity_and_full_list_ignore_other_user_context_summary_events(api_context) -> None:
    db, auth_state, client = api_context
    await _add_users(db, "user-1", "user-2")
    owned_session = _make_session(
        "owned-context-summary-session",
        "user-1",
        created_at=datetime(2026, 8, 4, 1, 2, 3),
    )
    other_session = _make_session(
        "other-user-context-summary-session",
        "user-2",
        created_at=datetime(2026, 8, 4, 1, 2, 4),
    )
    db.add_all([owned_session, other_session])
    await db.commit()
    other_work = await _add_work(
        db,
        session_id=other_session.session_id,
        uid=other_session.uid,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.RUNNING,
    )
    await _persist_stream_event(
        db,
        work=other_work,
        sequence_no=1,
        event_type="context_summary_start",
    )

    await _assert_context_summary_flags(
        client,
        expected={owned_session.session_id: False},
    )

    auth_state["is_superuser"] = True
    await _assert_context_summary_flags(
        client,
        expected={
            owned_session.session_id: False,
            other_session.session_id: True,
        },
    )


@pytest.mark.asyncio
async def test_activity_and_full_list_ignore_context_summary_events_from_old_work_sequence(api_context) -> None:
    db, _auth_state, client = api_context
    await _add_users(db, "user-1")
    target_session = _make_session(
        "sequence-context-summary-session",
        "user-1",
        created_at=datetime(2026, 8, 5, 1, 2, 3),
    )
    isolated_session = _make_session(
        "sequence-isolated-context-summary-session",
        "user-1",
        created_at=datetime(2026, 8, 5, 1, 2, 4),
    )
    db.add_all([target_session, isolated_session])
    await db.commit()
    work = await _add_work(
        db,
        session_id=target_session.session_id,
        uid=target_session.uid,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.RUNNING,
        sequence_no=2,
    )
    await _persist_stream_event(
        db,
        work=work,
        sequence_no=1,
        event_type="context_summary_start",
        work_sequence_no=1,
    )
    await _assert_context_summary_flags(
        client,
        expected={
            target_session.session_id: False,
            isolated_session.session_id: False,
        },
    )

    await _persist_stream_event(
        db,
        work=work,
        sequence_no=2,
        event_type="context_summary_start",
        work_sequence_no=2,
    )
    await _assert_context_summary_flags(
        client,
        expected={
            target_session.session_id: True,
            isolated_session.session_id: False,
        },
    )

    await _persist_stream_event(
        db,
        work=work,
        sequence_no=3,
        event_type="context_summary_end",
        work_sequence_no=1,
    )
    await _assert_context_summary_flags(
        client,
        expected={
            target_session.session_id: True,
            isolated_session.session_id: False,
        },
    )


@pytest.mark.asyncio
async def test_activity_matches_full_list_and_successful_work_remains_recoverable(api_context) -> None:
    db, _auth_state, client = api_context
    await _add_users(db, "user-1")
    session = _make_session(
        "recoverable-session",
        "user-1",
        created_at=datetime(2026, 6, 1, 1, 2, 3),
        source="",
    )
    db.add(session)
    await db.commit()
    input_message = await _persist_message(
        db,
        session_id=session.session_id,
        uid=session.uid,
        created_at=datetime(2026, 6, 1, 2, 3, 4),
    )
    await db.commit()
    work = await _add_work(
        db,
        session_id=session.session_id,
        uid=session.uid,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.RUNNING,
        source_id=str(input_message.id),
    )

    activity_response = await client.get("/api/v1/chat/sessions/activity")
    full_response = await client.get("/api/v1/chat/sessions/list")
    assert activity_response.status_code == 200
    assert full_response.status_code == 200
    activity_row = activity_response.json()["data"][0]
    full_row = full_response.json()["data"][0]
    assert {field: full_row[field] for field in ACTIVITY_FIELDS} == {field: activity_row[field] for field in ACTIVITY_FIELDS}
    assert full_row["reply_works"] == [
        {
            "work_id": work.id,
            "status": SessionReplyWorkStatus.RUNNING.value,
            "request_ids": [],
            "result_message_id": None,
            "merged_into_id": None,
            "sequence_no": 1,
        }
    ]

    result_message = await _persist_message(
        db,
        session_id=session.session_id,
        uid=session.uid,
        role=MessageRole.ASSISTANT,
        content="result",
        created_at=datetime(2026, 6, 1, 2, 4, 5),
    )
    await db.commit()
    assert await session_reply_work_item_crud.mark_terminal(
        db,
        work_id=work.id,
        worker_id="worker",
        status=SessionReplyWorkStatus.SUCCEEDED,
        result_message_id=result_message.id,
    )

    activity_after = await client.get("/api/v1/chat/sessions/activity")
    full_after = await client.get("/api/v1/chat/sessions/list")
    assert activity_after.status_code == 200
    assert full_after.status_code == 200
    activity_after_row = activity_after.json()["data"][0]
    full_after_row = full_after.json()["data"][0]
    assert activity_after_row["is_reply_running"] is False
    assert {field: full_after_row[field] for field in ACTIVITY_FIELDS} == {field: activity_after_row[field] for field in ACTIVITY_FIELDS}
    assert full_after_row["reply_works"] == [
        {
            "work_id": work.id,
            "status": SessionReplyWorkStatus.SUCCEEDED.value,
            "request_ids": [],
            "result_message_id": result_message.id,
            "merged_into_id": None,
            "sequence_no": 1,
        }
    ]


@pytest.mark.asyncio
async def test_activity_returns_latest_valid_completed_result_per_session_and_refreshes_after_commit(api_context) -> None:
    """通过真实接口验证完成结果选择、会话隔离及提交后已读和状态更新。"""
    db, _auth_state, client = api_context
    empty_session_id = "completed-empty-session"
    target_session_id = "completed-target-session"
    other_session_id = "completed-other-session"
    empty_session = _make_session(
        empty_session_id,
        "user-1",
        created_at=datetime(2026, 6, 2, 1, 2, 3),
    )
    target_session = _make_session(
        target_session_id,
        "user-1",
        created_at=datetime(2026, 6, 2, 1, 2, 4),
    )
    other_session = _make_session(
        other_session_id,
        "user-1",
        created_at=datetime(2026, 6, 2, 1, 2, 5),
    )
    db.add_all([empty_session, target_session, other_session])
    await db.commit()

    target_session.last_read_message_id = 299
    other_session.last_read_message_id = 699
    await db.commit()

    tie_succeeded_work = await _add_work(
        db,
        session_id=target_session_id,
        uid="user-1",
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.SUCCEEDED,
        sequence_no=1,
    )
    tie_failed_work = await _add_work(
        db,
        session_id=target_session_id,
        uid="user-1",
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.FAILED,
        sequence_no=2,
    )
    lower_result_high_sequence_work = await _add_work(
        db,
        session_id=target_session_id,
        uid="user-1",
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.SUCCEEDED,
        sequence_no=100,
    )
    await _add_work(
        db,
        session_id=target_session_id,
        uid="user-1",
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.SUCCEEDED,
        sequence_no=101,
    )
    cancelled_work = await _add_work(
        db,
        session_id=target_session_id,
        uid="user-1",
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.CANCELLED,
        sequence_no=102,
    )
    merged_work = await _add_work(
        db,
        session_id=target_session_id,
        uid="user-1",
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.MERGED,
        sequence_no=103,
    )
    other_work = await _add_work(
        db,
        session_id=other_session_id,
        uid="user-1",
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        status=SessionReplyWorkStatus.SUCCEEDED,
    )
    tie_succeeded_work.result_message_id = 300
    tie_failed_work.result_message_id = 300
    lower_result_high_sequence_work.result_message_id = 200
    cancelled_work.result_message_id = 900
    merged_work.result_message_id = 901
    other_work.result_message_id = 700
    await db.commit()

    response = await client.get("/api/v1/chat/sessions/activity")
    assert response.status_code == 200
    data = response.json()["data"]
    rows = {row["session_id"]: row for row in data}
    assert len(data) == len(rows) == 3
    assert set(rows) == {empty_session_id, target_session_id, other_session_id}
    assert all(set(row) == ACTIVITY_RESPONSE_FIELDS for row in data)
    assert rows[empty_session_id]["completed_message_id"] is None
    assert rows[empty_session_id]["completed_status"] is None
    assert rows[empty_session_id]["has_unread_result"] is False
    assert rows[target_session_id]["completed_message_id"] == 300
    assert rows[target_session_id]["completed_status"] == SessionReplyWorkStatus.FAILED.value
    assert rows[target_session_id]["last_read_message_id"] == 299
    assert rows[target_session_id]["has_unread_result"] is True
    assert rows[other_session_id]["completed_message_id"] == 700
    assert rows[other_session_id]["completed_status"] == SessionReplyWorkStatus.SUCCEEDED.value
    assert rows[other_session_id]["has_unread_result"] is True

    target_session.last_read_message_id = 300
    await db.commit()

    response = await client.get("/api/v1/chat/sessions/activity")
    assert response.status_code == 200
    data = response.json()["data"]
    rows = {row["session_id"]: row for row in data}
    assert len(data) == len(rows) == 3
    assert set(rows) == {empty_session_id, target_session_id, other_session_id}
    assert all(set(row) == ACTIVITY_RESPONSE_FIELDS for row in data)
    assert rows[target_session_id]["completed_message_id"] == 300
    assert rows[target_session_id]["completed_status"] == SessionReplyWorkStatus.FAILED.value
    assert rows[target_session_id]["last_read_message_id"] == 300
    assert rows[target_session_id]["has_unread_result"] is False
    assert rows[other_session_id]["completed_message_id"] == 700
    assert rows[other_session_id]["completed_status"] == SessionReplyWorkStatus.SUCCEEDED.value
    assert rows[other_session_id]["has_unread_result"] is True

    tie_failed_work.status = SessionReplyWorkStatus.CANCELLED
    await db.commit()

    response = await client.get("/api/v1/chat/sessions/activity")
    assert response.status_code == 200
    data = response.json()["data"]
    rows = {row["session_id"]: row for row in data}
    assert len(data) == len(rows) == 3
    assert set(rows) == {empty_session_id, target_session_id, other_session_id}
    assert all(set(row) == ACTIVITY_RESPONSE_FIELDS for row in data)
    assert rows[empty_session_id]["completed_message_id"] is None
    assert rows[empty_session_id]["completed_status"] is None
    assert rows[empty_session_id]["has_unread_result"] is False
    assert rows[target_session_id]["completed_message_id"] == 300
    assert rows[target_session_id]["completed_status"] == SessionReplyWorkStatus.SUCCEEDED.value
    assert rows[target_session_id]["last_read_message_id"] == 300
    assert rows[target_session_id]["has_unread_result"] is False
    assert rows[other_session_id]["completed_message_id"] == 700
    assert rows[other_session_id]["completed_status"] == SessionReplyWorkStatus.SUCCEEDED.value
    assert rows[other_session_id]["has_unread_result"] is True


@pytest.mark.asyncio
async def test_activity_uses_batched_lightweight_selects_without_message_or_full_work_read(api_context) -> None:
    """验证会话活动接口首次按版本计算并缓存摘要，后续稳定轮询以单次轻量查询返回相同完整响应。"""
    db, _auth_state, client = api_context
    session = _make_session(
        "performance-session",
        "user-1",
        created_at=datetime(2026, 7, 1, 1, 2, 3),
    )
    db.add(session)
    await db.commit()
    work = await _add_work(
        db,
        session_id=session.session_id,
        uid=session.uid,
        work_type=SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
        status=SessionReplyWorkStatus.RUNNING,
    )

    statements: list[str] = []

    def capture_sql(_connection, _cursor, statement, _parameters, _context, _executemany) -> None:
        normalized = statement.strip()
        if normalized.upper().startswith("SELECT"):
            statements.append(normalized)

    sync_engine = db.sync_session.bind
    assert sync_engine is not None
    event.listen(sync_engine, "before_cursor_execute", capture_sql)
    try:
        first_response = await client.get("/api/v1/chat/sessions/activity")
        first_statements = list(statements)
        statements.clear()
        second_response = await client.get("/api/v1/chat/sessions/activity")
        stable_statements = list(statements)
    finally:
        event.remove(sync_engine, "before_cursor_execute", capture_sql)

    assert first_response.status_code == 200
    assert first_response.json()["data"] == [
        {
            "session_id": "performance-session",
            "latest_message_id": None,
            "last_active": "2026-07-01 01:02:03",
            "source": "http",
            "is_reply_running": True,
            "is_loading": True,
            **_activity_defaults(
                is_owned=True,
                is_running=True,
                reply_activity={
                    "phase": "tools",
                    "work_id": work.id,
                    "work_sequence_no": work.sequence_no,
                    "event_sequence_no": 0,
                    "revision": work.updated_at.replace(tzinfo=None).isoformat(timespec="microseconds"),
                },
            ),
        }
    ]
    assert second_response.status_code == 200
    assert second_response.json() == first_response.json()
    assert len(first_statements) == 3
    assert len(stable_statements) == 1
    activity_sql = stable_statements[0].lower()
    assert (
        re.search(
            r"\b(?:from|join)\s+[\"`]?(?:session_reply_work_item|session_reply_stream_event|background_task|subagent_work|message)[\"`]?(?=\s|$)",
            activity_sql,
        )
        is None
    )
    for large_field in (
        "content",
        "llm_request_metadata",
        "execution_state",
        "session_reply_work_checkpoint",
        "subagent_board_post",
    ):
        assert large_field not in activity_sql
    assert "session_activity_summary" in activity_sql
