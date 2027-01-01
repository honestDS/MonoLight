import json
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import SQLModel, select

from app.core.constants import FILE_TOOL_NAME
from app.core.session_reply_queue.manager import session_reply_queue_manager
from app.core.utils.time import get_local_time
from app.models.message import InternalMessage, InternalToolCall, Message, MessageRole, MessageType
from app.models.message_platform import MessagePlatform, MessagePlatformStatus, MessagePlatformType
from app.models.message_platform_outbox import MessagePlatformOutbox
from app.models.profile import Profile
from app.models.session import ChatSession
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.models.subagent import Subagent, SubagentWork
from app.models.user import User
from tests.integration.chat.test_chat_session_workflow import _build_app, _seed_profiles


@pytest_asyncio.fixture
async def reply_activity_database(db_session: AsyncSession) -> AsyncSession:
    connection = await db_session.connection()
    await connection.exec_driver_sql("PRAGMA foreign_keys=ON")
    await connection.run_sync(SQLModel.metadata.create_all)
    return db_session


def _assert_persisted_activity_event(
    event: SessionReplyStreamEvent,
    *,
    work: SessionReplyWorkItem,
) -> None:
    snapshot = event.event.get("reply_activity")
    assert isinstance(snapshot, dict)
    assert snapshot["work_id"] == work.id
    assert snapshot["work_sequence_no"] == work.sequence_no
    assert snapshot["event_sequence_no"] == event.sequence_no
    assert event.event["event_sequence_no"] == event.sequence_no
    assert event.event["work_sequence_no"] == work.sequence_no
    revision = snapshot["revision"]
    assert isinstance(revision, str)
    assert datetime.fromisoformat(revision).tzinfo is None


async def _read_reply_activity_rows(
    client: httpx.AsyncClient,
) -> tuple[dict[str, dict], dict[str, dict]]:
    activity_response = await client.get("/api/v1/chat/sessions/activity")
    list_response = await client.get("/api/v1/chat/sessions/list")
    assert activity_response.status_code == 200
    assert list_response.status_code == 200
    activity_rows = {row["session_id"]: row for row in activity_response.json()["data"]}
    list_rows = {row["session_id"]: row for row in list_response.json()["data"]}
    assert set(activity_rows) == set(list_rows)
    assert {session_id: row["reply_activity"] for session_id, row in activity_rows.items()} == {session_id: row["reply_activity"] for session_id, row in list_rows.items()}
    return activity_rows, list_rows


async def _persist_reply_activity_event(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
    sequence_no: int,
    event_type: str,
    phase: str | None = None,
    work_sequence_no: int | None = None,
) -> None:
    assert work.id is not None
    persisted_work_sequence_no = work.sequence_no
    if work_sequence_no is not None:
        persisted_work_sequence_no = work_sequence_no
    resolved_phase = phase or {
        "context_summary_start": "context_summary",
        "context_summary_end": "thinking",
    }.get(event_type)
    event = {
        "type": event_type,
        "session_id": work.session_id,
        "work_id": work.id,
        "work_sequence_no": persisted_work_sequence_no,
        "event_sequence_no": sequence_no,
    }
    if phase is not None:
        event["phase"] = phase
    if event_type in {"reply_activity", "context_summary_start", "context_summary_end"}:
        event["reply_activity"] = {
            "phase": resolved_phase,
            "work_id": work.id,
            "work_sequence_no": persisted_work_sequence_no,
            "event_sequence_no": sequence_no,
            "revision": get_local_time().replace(tzinfo=None).isoformat(timespec="microseconds"),
        }
    db.add(SessionReplyStreamEvent(work_id=work.id, sequence_no=sequence_no, event=event))


async def _add_projection_case(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    profile_id: int,
    status: SessionReplyWorkStatus,
    sequence_no: int = 1,
    execution_state: dict | None = None,
    child_waiting_confirmation: bool | None = None,
    events: list[tuple[int, str, str | None, int | None]] | None = None,
) -> SessionReplyWorkItem:
    session = ChatSession(
        session_id=session_id,
        uid=uid,
        profile_id=profile_id,
        source="http",
        reply_target_source="http",
    )
    db.add(session)
    await db.flush()
    message = Message(
        session_id=session_id,
        uid=uid,
        profile_id=profile_id,
        role=MessageRole.USER,
        type=MessageType.TEXT,
        content=f"activity case {session_id}",
        is_processed=True,
    )
    locked_by = None
    lock_until = None
    if status == SessionReplyWorkStatus.RUNNING:
        locked_by = "reply-activity-worker"
        lock_until = 2_000_000_000
    work = SessionReplyWorkItem(
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        sequence_no=sequence_no,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        source_type=SessionReplySourceType.USER_MESSAGE,
        source_id=f"source-{session_id}",
        dedupe_key=f"reply-activity-{session_id}",
        status=status,
        execution_state=dict(execution_state or {}),
        locked_by=locked_by,
        lock_until=lock_until,
        available_at=0,
    )
    db.add_all([message, work])
    await db.flush()

    if child_waiting_confirmation is not None:
        assert work.id is not None
        subagent = Subagent(
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            name=f"child-{session_id[-16:]}",
        )
        db.add(subagent)
        await db.flush()
        child_work = SessionReplyWorkItem(
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            subagent_id=subagent.id,
            sequence_no=sequence_no + 2,
            work_type=SessionReplyWorkType.AGENT_WORK,
            source_type=SessionReplySourceType.PARENT_WORK,
            source_id=str(work.id),
            dedupe_key=f"reply-activity-child-{session_id}",
            status=SessionReplyWorkStatus.RUNNING,
            execution_state={"work_category": "subagent"},
            locked_by="reply-activity-child-worker",
            lock_until=2_000_000_000,
            available_at=0,
        )
        db.add(child_work)
        await db.flush()
        assert child_work.id is not None
        subagent.active_child_work_id = child_work.id
        subagent.latest_child_work_id = child_work.id
        db.add_all(
            [
                subagent,
                SubagentWork(
                    child_work_id=child_work.id,
                    subagent_id=subagent.id,
                    current_work_id=child_work.id,
                    waiting_confirmation=child_waiting_confirmation,
                ),
            ]
        )
        work.execution_state = {
            **work.execution_state,
            "child_work_waits": [
                {
                    "child_work_id": child_work.id,
                    "subagent_id": subagent.id,
                    "tool_call_id": f"child-call-{session_id}",
                }
            ],
        }
        db.add(work)

    for event_sequence_no, event_type, phase, event_work_sequence_no in events or []:
        await _persist_reply_activity_event(
            db,
            work=work,
            sequence_no=event_sequence_no,
            event_type=event_type,
            phase=phase,
            work_sequence_no=event_work_sequence_no,
        )
    return work


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["http", "ws", "weixin-openclaw"])
async def test_dispatch_persists_reply_activity_around_a_real_file_tool_call(
    image_chat_runtime,
    source: str,
) -> None:
    async with image_chat_runtime("OPENAI", goal_mode=False) as runtime:
        marker = f"file-tool-result-{source}"
        target = Path("activity.txt")
        target.write_text(marker, encoding="utf-8")
        tool_target = str(target.resolve())
        expected_stream_llm_request = None
        if source == "ws":
            expected_stream_llm_request = False
        tool_call = InternalToolCall(
            id=f"activity-read-{source}",
            name=FILE_TOOL_NAME,
            arguments={"operation": "read", "path": tool_target},
        )
        final_reply = f"Verified file contents: {marker}"
        runtime.outputs.extend(
            [
                InternalMessage(role=MessageRole.ASSISTANT, tool_calls=[tool_call]),
                InternalMessage(role=MessageRole.ASSISTANT, content=final_reply),
            ]
        )

        profile_id = runtime.profile.id
        assert profile_id is not None
        async with runtime.factory() as db:
            session = await db.get(ChatSession, runtime.session_id)
            assert session is not None
            if source == "weixin-openclaw":
                platform = MessagePlatform(
                    name="Reply activity test platform",
                    platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                    is_enabled=True,
                    status=MessagePlatformStatus.CONNECTED,
                    uid=runtime.uid,
                    profile_id=profile_id,
                    state={"context_tokens": {"external-user": "context-token"}},
                )
                db.add(platform)
                await db.flush()
                session.message_platform_id = platform.id
                session.message_platform_user_id = "external-user"
            session.source = source
            session.reply_target_source = source
            session.stream_llm_request = expected_stream_llm_request
            session.show_tool_calls = False
            db.add(session)
            await db.commit()
            profile = await db.get(Profile, profile_id)
            assert profile is not None
            _initial_message, submitted_work, _submission_status, _events = await session_reply_queue_manager.submit_user_message(
                db,
                uid=runtime.uid,
                session_id=runtime.session_id,
                profile=profile,
                message=f"Read {target} and report its contents.",
                attachments=None,
                source=source,
                request_id=f"reply-activity-{source}",
            )
            assert submitted_work.execution_state["message_source"] == source
            assert submitted_work.execution_state["stream_requested"] is (source == "ws")
            work_id = submitted_work.id
            assert work_id is not None

        completed_work = await runtime.run_next()
        assert completed_work is not None
        assert completed_work.id == work_id
        assert completed_work.status == SessionReplyWorkStatus.SUCCEEDED
        assert len(runtime.provider_payloads) == 2

        async with runtime.factory() as db:
            persisted_work = await db.get(SessionReplyWorkItem, work_id)
            assert persisted_work is not None
            assert persisted_work.execution_state["response"]["choices"][0]["message"]["content"] == final_reply
            event_result = await db.execute(select(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id == work_id).order_by(SessionReplyStreamEvent.sequence_no))
            persisted_events = list(event_result.scalars().all())
            assert [item.sequence_no for item in persisted_events] == list(range(1, len(persisted_events) + 1))
            activity_events = [item for item in persisted_events if item.event.get("type") == "reply_activity"]
            phases = [item.event["reply_activity"]["phase"] for item in activity_events]
            assert phases[0] == "thinking"
            assert "tools" in phases
            tools_index = phases.index("tools")
            assert "thinking" in phases[tools_index + 1 :]
            for item in activity_events:
                _assert_persisted_activity_event(item, work=persisted_work)
            if source == "http":
                event_types = {item.event.get("type") for item in persisted_events}
                assert {"content", "reasoning", "tool_start"}.isdisjoint(event_types)

            message_result = await db.execute(select(Message).where(Message.session_id == runtime.session_id).order_by(Message.id))
            messages = list(message_result.scalars().all())
            stored_tool_calls = [item for item in messages if item.type == MessageType.TOOL_CALL]
            assert len(stored_tool_calls) == 1
            stored_tool_call = InternalMessage.model_validate_json(stored_tool_calls[0].content or "{}")
            assert stored_tool_call.tool_calls is not None
            assert len(stored_tool_call.tool_calls) == 1
            persisted_call = stored_tool_call.tool_calls[0]
            assert persisted_call.name == FILE_TOOL_NAME
            assert persisted_call.arguments == {"operation": "read", "path": tool_target}
            stored_tool_results = [item for item in messages if item.type == MessageType.TOOL_RESULT]
            assert len(stored_tool_results) == 1
            stored_tool_result = InternalMessage.model_validate_json(stored_tool_results[0].content or "{}")
            assert stored_tool_result.tool_call_id == persisted_call.id
            tool_payload = json.loads(stored_tool_result.content or "{}")
            assert tool_payload["status"] == "success"
            assert tool_payload["content"] == f"1: {marker}"
            assistant_replies = [item.content for item in messages if item.role == MessageRole.ASSISTANT and item.type == MessageType.TEXT]
            assert assistant_replies == [final_reply]
            persisted_session = await db.get(ChatSession, runtime.session_id)
            assert persisted_session is not None
            assert persisted_session.source == source
            assert persisted_session.reply_target_source == source
            assert persisted_session.stream_llm_request is expected_stream_llm_request
            if source == "weixin-openclaw":
                outbox_result = await db.execute(select(MessagePlatformOutbox).where(MessagePlatformOutbox.session_id == runtime.session_id))
                outbox_items = list(outbox_result.scalars().all())
                stage_outbox_items = [item for item in outbox_items if item.source == source and item.event.get("type") == "reply_activity"]
                assert not stage_outbox_items

        activity_rows, list_rows = await _read_reply_activity_rows(runtime.client)
        activity_snapshot = activity_rows[runtime.session_id]["reply_activity"]
        list_snapshot = list_rows[runtime.session_id]["reply_activity"]
        assert activity_snapshot == list_snapshot
        assert activity_snapshot["phase"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "case_name",
        "work_specs",
        "expected_sequence_no",
        "expected_phase",
        "expected_event_sequence_no",
    ),
    [
        (
            "running-priority",
            [
                (SessionReplyWorkStatus.RUNNING, 5, 10),
                (SessionReplyWorkStatus.RUNNING, 2, 100),
                (SessionReplyWorkStatus.RUNNING, 4, 20),
                (SessionReplyWorkStatus.WAITING_EXTERNAL_WORK, 6, 30),
                (SessionReplyWorkStatus.READY_FOR_LLM, 7, 40),
                (SessionReplyWorkStatus.SUCCEEDED, 8, 50),
            ],
            5,
            "tools",
            1,
        ),
        (
            "waiting-priority",
            [
                (SessionReplyWorkStatus.WAITING_EXTERNAL_WORK, 5, 10),
                (SessionReplyWorkStatus.WAITING_EXTERNAL_WORK, 2, 100),
                (SessionReplyWorkStatus.WAITING_EXTERNAL_WORK, 4, 20),
                (SessionReplyWorkStatus.READY_FOR_LLM, 6, 30),
                (SessionReplyWorkStatus.FAILED, 7, 40),
            ],
            5,
            "tools",
            1,
        ),
        (
            "ready-priority",
            [
                (SessionReplyWorkStatus.READY_FOR_LLM, 5, 10),
                (SessionReplyWorkStatus.READY_FOR_LLM, 2, 100),
                (SessionReplyWorkStatus.READY_FOR_LLM, 4, 20),
                (SessionReplyWorkStatus.SUCCEEDED, 6, 30),
                (SessionReplyWorkStatus.CANCELLED, 7, 40),
            ],
            5,
            "thinking",
            1,
        ),
        (
            "terminal-sequence",
            [
                (SessionReplyWorkStatus.CANCELLED, 8, 10),
                (SessionReplyWorkStatus.SUCCEEDED, 2, 100),
                (SessionReplyWorkStatus.FAILED, 5, 20),
                (SessionReplyWorkStatus.MERGED, 7, 30),
            ],
            8,
            None,
            1,
        ),
    ],
)
async def test_reply_activity_conditionally_aggregates_foreground_work(
    reply_activity_database: AsyncSession,
    case_name: str,
    work_specs: list[tuple[SessionReplyWorkStatus, int, int]],
    expected_sequence_no: int,
    expected_phase: str | None,
    expected_event_sequence_no: int,
) -> None:
    """通过真实接口验证回复阶段优先级、版本及账号范围。"""
    db = reply_activity_database
    primary_profile, _alternate_profile, other_profile = await _seed_profiles(db)
    assert primary_profile.id is not None
    assert other_profile.id is not None
    db.add(User(uid="user-2", username="bob"))

    session_id = f"reply-activity-conditional-{case_name}"
    revision_base = datetime(2027, 1, 1, 12, 0, 0)
    selected_status, selected_sequence_no, selected_updated_offset = work_specs[0]
    selected_execution_state: dict = {}
    if selected_status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK:
        selected_execution_state = {"pending_tools": [{"task_id": 401}]}
    selected_work = await _add_projection_case(
        db,
        session_id=session_id,
        uid="user-1",
        profile_id=primary_profile.id,
        status=selected_status,
        sequence_no=selected_sequence_no,
        execution_state=selected_execution_state,
        events=[(1, "reply_activity", "tools", selected_sequence_no)],
    )
    selected_work.updated_at = revision_base + timedelta(seconds=selected_updated_offset)
    db.add(selected_work)

    primary_session = await db.get(ChatSession, session_id)
    assert primary_session is not None
    primary_session.created_at = revision_base
    db.add(primary_session)

    for status, sequence_no, updated_offset in work_specs[1:]:
        execution_state: dict = {}
        if status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK:
            execution_state = {"pending_tools": [{"task_id": 401}]}
        work = SessionReplyWorkItem(
            uid="user-1",
            session_id=session_id,
            profile_id=primary_profile.id,
            sequence_no=sequence_no,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id=f"conditional-source-{case_name}-{sequence_no}",
            dedupe_key=f"conditional-dedupe-{case_name}-{sequence_no}",
            status=status,
            execution_state=execution_state,
            updated_at=revision_base + timedelta(seconds=updated_offset),
        )
        db.add(work)

    background_work = SessionReplyWorkItem(
        uid="user-1",
        session_id=session_id,
        profile_id=primary_profile.id,
        sequence_no=100,
        work_type=SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY,
        source_type=SessionReplySourceType.BACKGROUND_TASK,
        source_id=f"conditional-background-source-{case_name}",
        dedupe_key=f"conditional-background-dedupe-{case_name}",
        status=SessionReplyWorkStatus.RUNNING,
        execution_state={},
        updated_at=revision_base + timedelta(seconds=200),
    )
    scheduled_work = SessionReplyWorkItem(
        uid="user-1",
        session_id=session_id,
        profile_id=primary_profile.id,
        sequence_no=101,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        source_type=SessionReplySourceType.SCHEDULED_TASK_RUN,
        source_id=f"conditional-scheduled-source-{case_name}",
        dedupe_key=f"conditional-scheduled-dedupe-{case_name}",
        status=SessionReplyWorkStatus.RUNNING,
        execution_state={"work_category": "scheduled_task"},
        updated_at=revision_base + timedelta(seconds=300),
    )
    db.add_all([background_work, scheduled_work])

    empty_session_id = f"reply-activity-conditional-empty-{case_name}"
    db.add(
        ChatSession(
            session_id=empty_session_id,
            uid="user-1",
            profile_id=primary_profile.id,
            source="http",
            reply_target_source="http",
            created_at=revision_base,
        )
    )

    other_session_id = f"reply-activity-conditional-other-{case_name}"
    other_work = await _add_projection_case(
        db,
        session_id=other_session_id,
        uid="user-2",
        profile_id=other_profile.id,
        status=SessionReplyWorkStatus.SUCCEEDED,
        sequence_no=1,
    )
    other_work.updated_at = revision_base + timedelta(seconds=1000)
    db.add(other_work)
    other_session = await db.get(ChatSession, other_session_id)
    assert other_session is not None
    other_session.created_at = revision_base + timedelta(seconds=1)
    db.add(other_session)
    await db.commit()

    assert selected_work.id is not None
    expected_revision = (revision_base + timedelta(seconds=100)).isoformat(timespec="microseconds")
    expected_primary_snapshot = {
        "phase": expected_phase,
        "work_id": selected_work.id,
        "work_sequence_no": expected_sequence_no,
        "event_sequence_no": expected_event_sequence_no,
        "revision": expected_revision,
    }
    assert other_work.id is not None
    expected_other_snapshot = {
        "phase": None,
        "work_id": other_work.id,
        "work_sequence_no": 1,
        "event_sequence_no": 0,
        "revision": (revision_base + timedelta(seconds=1000)).isoformat(timespec="microseconds"),
    }

    auth_state: dict[str, object] = {"uid": "user-1", "is_superuser": False}
    app = _build_app(db, auth_state)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        owner_activity, owner_list = await _read_reply_activity_rows(client)
        assert set(owner_activity) == {session_id, empty_session_id}
        assert set(owner_list) == {session_id, empty_session_id}
        assert owner_activity[session_id]["reply_activity"] == expected_primary_snapshot
        assert owner_list[session_id]["reply_activity"] == expected_primary_snapshot
        assert owner_activity[empty_session_id]["reply_activity"] is None
        assert owner_list[empty_session_id]["reply_activity"] is None

        repeated_activity, repeated_list = await _read_reply_activity_rows(client)
        assert repeated_activity == owner_activity
        assert repeated_list == owner_list

        auth_state["is_superuser"] = True
        admin_activity, admin_list = await _read_reply_activity_rows(client)
        assert set(admin_activity) == {session_id, empty_session_id, other_session_id}
        assert set(admin_list) == {session_id, empty_session_id, other_session_id}
        assert admin_activity[session_id]["reply_activity"] == expected_primary_snapshot
        assert admin_list[session_id]["reply_activity"] == expected_primary_snapshot
        assert admin_activity[empty_session_id]["reply_activity"] is None
        assert admin_list[empty_session_id]["reply_activity"] is None
        assert admin_activity[other_session_id]["reply_activity"] == expected_other_snapshot
        assert admin_list[other_session_id]["reply_activity"] == expected_other_snapshot


@pytest.mark.asyncio
async def test_activity_and_session_list_project_reply_stages_wait_reasons_and_scope(
    reply_activity_database: AsyncSession,
) -> None:
    db = reply_activity_database
    primary_profile, _alternate_profile, other_profile = await _seed_profiles(db)
    assert primary_profile.id is not None
    assert other_profile.id is not None
    db.add(User(uid="user-2", username="bob"))
    await db.flush()

    cases = [
        ("running-tools", "user-1", primary_profile.id, SessionReplyWorkStatus.RUNNING, {}, None, [(1, "reply_activity", "tools", None)], "tools"),
        ("running-summary", "user-1", primary_profile.id, SessionReplyWorkStatus.RUNNING, {}, None, [(1, "context_summary_start", None, None)], "context_summary"),
        ("waiting-pending-tools", "user-1", primary_profile.id, SessionReplyWorkStatus.WAITING_EXTERNAL_WORK, {"pending_tools": [{"task_id": 101}]}, None, None, "tools"),
        ("waiting-child-work", "user-1", primary_profile.id, SessionReplyWorkStatus.WAITING_EXTERNAL_WORK, {}, False, None, "subagents"),
        ("waiting-confirmation", "user-1", primary_profile.id, SessionReplyWorkStatus.WAITING_EXTERNAL_WORK, {}, True, None, None),
        ("waiting-mixed", "user-1", primary_profile.id, SessionReplyWorkStatus.WAITING_EXTERNAL_WORK, {"pending_tools": [{"task_id": 102}]}, True, None, "tools"),
        ("ready", "user-1", primary_profile.id, SessionReplyWorkStatus.READY_FOR_LLM, {}, None, None, "thinking"),
        ("succeeded", "user-1", primary_profile.id, SessionReplyWorkStatus.SUCCEEDED, {}, None, None, None),
        ("failed", "user-1", primary_profile.id, SessionReplyWorkStatus.FAILED, {}, None, None, None),
        ("cancelled", "user-1", primary_profile.id, SessionReplyWorkStatus.CANCELLED, {}, None, None, None),
        ("other-user-ready", "user-2", other_profile.id, SessionReplyWorkStatus.READY_FOR_LLM, {}, None, None, "thinking"),
    ]
    expected_phases: dict[str, str | None] = {}
    expected_work_ids: dict[str, int] = {}
    owner_by_session: dict[str, str] = {}
    for name, uid, profile_id, status, state, child_confirmation, events, expected_phase in cases:
        session_id = f"reply-activity-{name}"
        work = await _add_projection_case(
            db,
            session_id=session_id,
            uid=uid,
            profile_id=profile_id,
            status=status,
            execution_state=state,
            child_waiting_confirmation=child_confirmation,
            events=events,
        )
        assert work.id is not None
        expected_phases[session_id] = expected_phase
        expected_work_ids[session_id] = work.id
        owner_by_session[session_id] = uid

    priority_session_id = "reply-activity-priority"
    priority_work = await _add_projection_case(
        db,
        session_id=priority_session_id,
        uid="user-1",
        profile_id=primary_profile.id,
        status=SessionReplyWorkStatus.RUNNING,
        sequence_no=3,
        child_waiting_confirmation=False,
        events=[
            (1, "reply_activity", "thinking", 3),
            (99, "reply_activity", "tools", 2),
        ],
    )
    assert priority_work.id is not None
    queued_work = SessionReplyWorkItem(
        uid="user-1",
        session_id=priority_session_id,
        profile_id=primary_profile.id,
        sequence_no=4,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        source_type=SessionReplySourceType.USER_MESSAGE,
        source_id="priority-queued",
        dedupe_key="reply-activity-priority-queued",
        status=SessionReplyWorkStatus.READY_FOR_LLM,
        execution_state={},
    )
    old_waiting_work = SessionReplyWorkItem(
        uid="user-1",
        session_id=priority_session_id,
        profile_id=primary_profile.id,
        sequence_no=2,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        source_type=SessionReplySourceType.USER_MESSAGE,
        source_id="priority-waiting",
        dedupe_key="reply-activity-priority-waiting",
        status=SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
        execution_state={"pending_tools": [{"task_id": 103}]},
    )
    db.add_all([queued_work, old_waiting_work])
    expected_phases[priority_session_id] = "thinking"
    expected_work_ids[priority_session_id] = priority_work.id
    owner_by_session[priority_session_id] = "user-1"
    await db.commit()

    auth_state: dict[str, object] = {"uid": "user-1", "is_superuser": False}
    app = _build_app(db, auth_state)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        owner_activity, owner_list = await _read_reply_activity_rows(client)
        owner_session_ids = {session_id for session_id, uid in owner_by_session.items() if uid == "user-1"}
        assert set(owner_activity) == owner_session_ids
        assert set(owner_list) == owner_session_ids
        for session_id in owner_session_ids:
            snapshot = owner_activity[session_id]["reply_activity"]
            assert snapshot["phase"] == expected_phases[session_id]
            assert snapshot["work_id"] == expected_work_ids[session_id]

        priority_snapshot = owner_activity[priority_session_id]["reply_activity"]
        assert priority_snapshot["event_sequence_no"] == 1
        assert priority_snapshot["phase"] == "thinking"
        recovered_activity, recovered_list = await _read_reply_activity_rows(client)
        assert {session_id: row["reply_activity"] for session_id, row in recovered_activity.items()} == {session_id: row["reply_activity"] for session_id, row in owner_activity.items()}
        assert {session_id: row["reply_activity"] for session_id, row in recovered_list.items()} == {session_id: row["reply_activity"] for session_id, row in owner_list.items()}

        auth_state["is_superuser"] = True
        admin_activity, admin_list = await _read_reply_activity_rows(client)
        assert set(admin_activity) == set(expected_phases)
        assert set(admin_list) == set(expected_phases)
        assert admin_activity["reply-activity-other-user-ready"]["reply_activity"]["phase"] == "thinking"

        auth_state.update(uid="user-2", is_superuser=False)
        other_activity, other_list = await _read_reply_activity_rows(client)
    other_session_id = "reply-activity-other-user-ready"
    assert set(other_activity) == {other_session_id}
    assert set(other_list) == {other_session_id}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "execution_state", "child_waiting_confirmation", "expected_phase"),
    [
        ("pending-tools", {"pending_tools": [{"task_id": 201}]}, None, "tools"),
        ("child-running", {}, False, "subagents"),
        ("child-waiting-confirmation", {}, True, None),
    ],
)
async def test_waiting_reply_activity_precedes_queued_foreground_work(
    reply_activity_database: AsyncSession,
    name: str,
    execution_state: dict,
    child_waiting_confirmation: bool | None,
    expected_phase: str | None,
) -> None:
    db = reply_activity_database
    primary_profile, _alternate_profile, _other_profile = await _seed_profiles(db)
    assert primary_profile.id is not None
    session_id = f"reply-activity-waiting-priority-{name}"
    waiting_work = await _add_projection_case(
        db,
        session_id=session_id,
        uid="user-1",
        profile_id=primary_profile.id,
        status=SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
        sequence_no=1,
        execution_state=execution_state,
        child_waiting_confirmation=child_waiting_confirmation,
        events=[
            (1, "reply_activity", "tools", 1),
            (2, "work_suspended", None, 1),
        ],
    )
    assert waiting_work.id is not None
    queued_work = SessionReplyWorkItem(
        uid="user-1",
        session_id=session_id,
        profile_id=primary_profile.id,
        sequence_no=2,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        source_type=SessionReplySourceType.USER_MESSAGE,
        source_id=f"queued-source-{name}",
        dedupe_key=f"queued-dedupe-{name}",
        status=SessionReplyWorkStatus.READY_FOR_LLM,
        execution_state={},
    )
    db.add(queued_work)
    await db.commit()

    auth_state: dict[str, object] = {"uid": "user-1", "is_superuser": False}
    app = _build_app(db, auth_state)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        activity_rows, list_rows = await _read_reply_activity_rows(client)
        for rows in (activity_rows, list_rows):
            row = rows[session_id]
            assert row["is_reply_running"] is True
            snapshot = row["reply_activity"]
            assert snapshot["work_id"] == waiting_work.id
            assert snapshot["work_sequence_no"] == 1
            assert snapshot["event_sequence_no"] == 2
            assert snapshot["phase"] == expected_phase


@pytest.mark.asyncio
async def test_profile_change_keeps_waiting_reply_visible_until_next_work_starts(
    reply_activity_database: AsyncSession,
) -> None:
    db = reply_activity_database
    primary_profile, alternate_profile, _other_profile = await _seed_profiles(db)
    assert primary_profile.id is not None
    assert alternate_profile.id is not None
    session_id = "reply-activity-profile-change-waiting"
    db.add(
        ChatSession(
            session_id=session_id,
            uid="user-1",
            profile_id=primary_profile.id,
            source="http",
            reply_target_source="http",
        )
    )
    await db.commit()

    async def _submit(profile: Profile, request_id: str) -> SessionReplyWorkItem:
        _message, work, _status, _events = await session_reply_queue_manager.submit_user_message(
            db,
            uid="user-1",
            session_id=session_id,
            profile=profile,
            message=request_id,
            attachments=None,
            source="http",
            request_id=request_id,
        )
        return work

    waiting_work = await _submit(primary_profile, "reply-activity-profile-change-first")
    assert waiting_work.id is not None
    waiting_work.status = SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
    waiting_work.execution_state = {
        **waiting_work.execution_state,
        "pending_tools": [{"task_id": 101}],
    }
    db.add(waiting_work)
    await db.commit()

    next_work = await _submit(alternate_profile, "reply-activity-profile-change-second")
    assert next_work.status == SessionReplyWorkStatus.READY_FOR_LLM
    assert next_work.id is not None
    await db.commit()
    persisted_session = await db.get(ChatSession, session_id)
    assert persisted_session is not None
    assert persisted_session.profile_id == alternate_profile.id

    auth_state: dict[str, object] = {"uid": "user-1", "is_superuser": False}
    app = _build_app(db, auth_state)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        activity_rows, list_rows = await _read_reply_activity_rows(client)
        for rows in (activity_rows, list_rows):
            snapshot = rows[session_id]["reply_activity"]
            assert snapshot["phase"] == "tools"
            assert snapshot["work_id"] == waiting_work.id

        next_work.status = SessionReplyWorkStatus.RUNNING
        next_work.locked_by = "reply-activity-profile-change-worker"
        next_work.lock_until = 2_000_000_000
        db.add(next_work)
        await db.commit()

        activity_rows, list_rows = await _read_reply_activity_rows(client)
        for rows in (activity_rows, list_rows):
            snapshot = rows[session_id]["reply_activity"]
            assert snapshot["phase"] == "thinking"
            assert snapshot["work_id"] == next_work.id
