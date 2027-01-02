"""
通过真实 SQLite WAL/FK 数据库和 HTTP 接口验证会话活动摘要的事务一致性。
覆盖回复工作、活动事件、后台任务、子代理等待、并发写入及会话删除后的可观察结果。
"""

import asyncio
from collections.abc import AsyncGenerator
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

import app.core.crud.session.activity_summary as activity_summary_module
from app.api.v1.chat import router
from app.core.crud.session.reply_stream_event import session_reply_stream_event_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.task.background import background_task_crud
from app.core.security import get_current_user
from app.models.background_task import (
    BackgroundTaskReplyStatus,
    BackgroundTaskStatus,
)
from app.models.message import Message, MessageRole, MessageType
from app.models.session import ChatSession
from app.models.session_activity import SessionActivitySummary
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.models.subagent import SubagentWork
from app.providers.database import ensure_sqlite_outer_transaction, get_db
from tests.integration.chat.test_chat_reply_activity_stages import _add_projection_case
from tests.integration.chat.test_chat_session_workflow import _seed_profiles

COMMON_ACTIVITY_FIELDS = (
    "session_id",
    "reply_activity",
    "latest_message_id",
    "last_active",
    "source",
    "is_loading",
    "is_reply_running",
    "is_context_summarizing",
)


@pytest_asyncio.fixture
async def activity_api(database_factory) -> AsyncGenerator[tuple]:
    """创建启用 WAL/FK 的数据库和每请求独立会话的活动接口客户端。"""
    async with database_factory(
        foreign_keys=True,
        wal=True,
        name="session-activity-summary.sqlite3",
    ) as factory:
        app = _build_activity_app(factory)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            yield factory, client


def _build_activity_app(factory) -> FastAPI:
    """装配活动接口，并让每个 HTTP 请求获取新的数据库会话。"""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")

    async def _override_get_db() -> AsyncGenerator[AsyncSession]:
        """为单次请求创建并关闭独立数据库会话。"""
        async with factory() as db:
            yield db

    def _override_get_current_user() -> SimpleNamespace:
        """提供固定的活动接口认证账号。"""
        return SimpleNamespace(uid="user-1", is_superuser=False)

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_current_user] = _override_get_current_user
    return app


async def _seed_profile(factory) -> int:
    """写入活动测试所需的用户、渠道和主 Profile。"""
    async with factory() as db:
        primary_profile, _alternate_profile, _other_profile = await _seed_profiles(db)
        assert primary_profile.id is not None
        return primary_profile.id


async def _create_session(
    factory,
    *,
    session_id: str,
    profile_id: int,
    created_at: datetime,
) -> None:
    """提交一个可被活动接口读取的 HTTP 会话。"""
    async with factory() as db:
        db.add(
            ChatSession(
                session_id=session_id,
                uid="user-1",
                profile_id=profile_id,
                source="http",
                reply_target_source="http",
                created_at=created_at,
            )
        )
        await db.commit()


async def _read_activity_interfaces(client: httpx.AsyncClient) -> tuple[dict[str, dict], dict[str, dict]]:
    """读取活动和会话列表接口，并核对两者的共同活动投影。"""
    activity_response = await client.get("/api/v1/chat/sessions/activity")
    list_response = await client.get("/api/v1/chat/sessions/list")
    assert activity_response.status_code == 200
    assert list_response.status_code == 200
    activity_rows = {row["session_id"]: row for row in activity_response.json()["data"]}
    list_rows = {row["session_id"]: row for row in list_response.json()["data"]}
    assert set(activity_rows) == set(list_rows)
    for session_id, activity_row in activity_rows.items():
        list_row = list_rows[session_id]
        for field in COMMON_ACTIVITY_FIELDS:
            assert list_row[field] == activity_row[field]
    return activity_rows, list_rows


async def _read_summaries(factory) -> dict[str, SessionActivitySummary]:
    """从新的数据库会话读取全部持久化活动摘要。"""
    async with factory() as db:
        result = await db.execute(select(SessionActivitySummary).order_by(SessionActivitySummary.session_id))
        return {row.session_id: row for row in result.scalars().all()}


def _assert_empty_activity(row: dict) -> None:
    """断言空会话的外部活动状态。"""
    assert row["is_loading"] is False
    assert row["is_reply_running"] is False
    assert row["is_context_summarizing"] is False
    assert row["is_running"] is False
    assert row["reply_activity"] is None


def _assert_reply_activity(
    row: dict,
    *,
    work_id: int,
    work_sequence_no: int,
    event_sequence_no: int,
    phase: str | None,
) -> None:
    """断言接口返回的回复工作、序号和阶段快照。"""
    snapshot = row["reply_activity"]
    assert snapshot is not None
    assert snapshot["work_id"] == work_id
    assert snapshot["work_sequence_no"] == work_sequence_no
    assert snapshot["event_sequence_no"] == event_sequence_no
    assert snapshot["phase"] == phase


def _new_foreground_work(
    *,
    session_id: str,
    profile_id: int,
    sequence_no: int,
    dedupe_key: str,
    status: SessionReplyWorkStatus,
    result_message_id: int | None = None,
) -> SessionReplyWorkItem:
    """构造用于边界场景的前台回复工作持久化对象。"""
    return SessionReplyWorkItem(
        uid="user-1",
        session_id=session_id,
        profile_id=profile_id,
        sequence_no=sequence_no,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        source_type=SessionReplySourceType.USER_MESSAGE,
        source_id=f"source-{dedupe_key}",
        dedupe_key=dedupe_key,
        status=status,
        result_message_id=result_message_id,
        execution_state={"work_category": "foreground"},
        available_at=0,
    )


def _event_payload(
    work: SessionReplyWorkItem,
    *,
    sequence_no: int,
    event_type: str,
    phase: str | None = None,
    work_sequence_no: int | None = None,
) -> dict:
    """构造带工作序号的回复流事件负载。"""
    assert work.id is not None
    persisted_work_sequence_no = work.sequence_no
    if work_sequence_no is not None:
        persisted_work_sequence_no = work_sequence_no
    event = {
        "type": event_type,
        "session_id": work.session_id,
        "work_id": work.id,
        "work_sequence_no": persisted_work_sequence_no,
        "event_sequence_no": sequence_no,
    }
    if phase is not None:
        event["phase"] = phase
    return event


async def _write_event(
    db: AsyncSession,
    work: SessionReplyWorkItem,
    *,
    sequence_no: int,
    event_type: str,
    phase: str | None = None,
    work_sequence_no: int | None = None,
    commit: bool = True,
) -> SessionReplyStreamEvent:
    """写入回复流事件并按参数提交当前事务。"""
    event = SessionReplyStreamEvent(
        work_id=work.id,
        sequence_no=sequence_no,
        event=_event_payload(
            work,
            sequence_no=sequence_no,
            event_type=event_type,
            phase=phase,
            work_sequence_no=work_sequence_no,
        ),
    )
    db.add(event)
    await db.flush()
    if commit:
        await db.commit()
    return event


async def _create_background_task(
    factory,
    *,
    session_id: str,
    profile_id: int,
    tool_call_id: str,
    auto_reply: bool,
) -> int:
    """通过后台任务 CRUD 提交一个真实任务并返回编号。"""
    async with factory() as db:
        task = await background_task_crud.create_task(
            db,
            uid="user-1",
            session_id=session_id,
            profile_id=profile_id,
            tool_call_id=tool_call_id,
            tool_name="activity-summary-test-tool",
            arguments={"value": tool_call_id},
            auto_reply=auto_reply,
        )
        assert task.id is not None
        return task.id


async def _assert_running(client: httpx.AsyncClient, expected: dict[str, bool]) -> None:
    """通过活动接口核对会话运行标志及会话隔离。"""
    activity_rows, _list_rows = await _read_activity_interfaces(client)
    assert {session_id: row["is_running"] for session_id, row in activity_rows.items()} == expected


async def _write_concurrent_work(
    factory,
    barrier: asyncio.Barrier,
    *,
    session_id: str,
    profile_id: int,
    sequence_no: int,
    dedupe_key: str,
    status: SessionReplyWorkStatus,
    result_message_id: int | None = None,
    event_phase: str | None = None,
) -> int:
    """从独立连接同步开始写入一个回复工作及可选阶段事件。"""
    async with factory() as db:
        await barrier.wait()
        work = _new_foreground_work(
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=sequence_no,
            dedupe_key=dedupe_key,
            status=status,
            result_message_id=result_message_id,
        )
        db.add(work)
        await db.flush()
        if event_phase is not None:
            db.add(
                SessionReplyStreamEvent(
                    work_id=work.id,
                    sequence_no=1,
                    event=_event_payload(
                        work,
                        sequence_no=1,
                        event_type="reply_activity",
                        phase=event_phase,
                    ),
                )
            )
        await db.commit()
        assert work.id is not None
        return work.id


@pytest.mark.asyncio
async def test_summary_observes_reply_work_only_after_commit_and_savepoint_rollback(activity_api) -> None:
    """验证空会话、回复工作生命周期和事务边界的外部活动状态。"""
    factory, client = activity_api
    profile_id = await _seed_profile(factory)
    session_id = "activity-transaction-session"
    await _create_session(
        factory,
        session_id=session_id,
        profile_id=profile_id,
        created_at=datetime(2027, 1, 1, 1, 2, 3),
    )

    activity_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_empty_activity(activity_rows[session_id])

    async with factory() as writer:
        await ensure_sqlite_outer_transaction(writer)
        queued_work, created = await session_reply_work_item_crud.enqueue(
            writer,
            uid="user-1",
            session_id=session_id,
            profile_id=profile_id,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="transaction-source-rollback",
            dedupe_key="transaction-work-rollback",
            commit=False,
        )
        assert created is True
        assert queued_work.id is not None
        uncommitted_rows, _list_rows = await _read_activity_interfaces(client)
        _assert_empty_activity(uncommitted_rows[session_id])
        await writer.rollback()

    rolled_back_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_empty_activity(rolled_back_rows[session_id])

    async with factory() as writer:
        queued_work, created = await session_reply_work_item_crud.enqueue(
            writer,
            uid="user-1",
            session_id=session_id,
            profile_id=profile_id,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="transaction-source-commit",
            dedupe_key="transaction-work-commit",
            commit=True,
        )
        assert created is True
        assert queued_work.id is not None

    committed_rows, _list_rows = await _read_activity_interfaces(client)
    committed_row = committed_rows[session_id]
    assert committed_row["is_loading"] is True
    assert committed_row["is_reply_running"] is True
    _assert_reply_activity(
        committed_row,
        work_id=queued_work.id,
        work_sequence_no=queued_work.sequence_no,
        event_sequence_no=0,
        phase="thinking",
    )

    async with factory() as worker_db:
        claimed_work = await session_reply_work_item_crud.claim_next(
            worker_db,
            worker_id="activity-summary-worker",
            lease_seconds=300,
        )
        assert claimed_work is not None
        assert claimed_work.id == queued_work.id

    running_rows, _list_rows = await _read_activity_interfaces(client)
    running_row = running_rows[session_id]
    assert running_row["is_loading"] is True
    assert running_row["is_reply_running"] is True
    _assert_reply_activity(
        running_row,
        work_id=queued_work.id,
        work_sequence_no=queued_work.sequence_no,
        event_sequence_no=0,
        phase="thinking",
    )

    async with factory() as completion_db:
        result_message = Message(
            session_id=session_id,
            uid="user-1",
            profile_id=profile_id,
            role=MessageRole.ASSISTANT,
            type=MessageType.TEXT,
            content="completed reply",
            is_processed=True,
        )
        completion_db.add(result_message)
        await completion_db.flush()
        assert result_message.id is not None
        assert await session_reply_work_item_crud.mark_terminal(
            completion_db,
            work_id=queued_work.id,
            worker_id="activity-summary-worker",
            status=SessionReplyWorkStatus.SUCCEEDED,
            result_message_id=result_message.id,
            commit=True,
        )

    completed_rows, _list_rows = await _read_activity_interfaces(client)
    completed_row = completed_rows[session_id]
    assert completed_row["is_loading"] is False
    assert completed_row["is_reply_running"] is False
    assert completed_row["completed_message_id"] == result_message.id
    assert completed_row["completed_status"] == SessionReplyWorkStatus.SUCCEEDED.value
    _assert_reply_activity(
        completed_row,
        work_id=queued_work.id,
        work_sequence_no=queued_work.sequence_no,
        event_sequence_no=0,
        phase=None,
    )

    async with factory() as writer:
        await ensure_sqlite_outer_transaction(writer)
        savepoint = await writer.begin_nested()
        transient_work, created = await session_reply_work_item_crud.enqueue(
            writer,
            uid="user-1",
            session_id=session_id,
            profile_id=profile_id,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="transaction-source-savepoint",
            dedupe_key="transaction-work-savepoint",
            commit=False,
        )
        assert created is True
        assert transient_work.id is not None
        await savepoint.rollback()
        await writer.commit()

    after_savepoint_rows, _list_rows = await _read_activity_interfaces(client)
    after_savepoint_row = after_savepoint_rows[session_id]
    assert after_savepoint_row["completed_message_id"] == result_message.id
    assert after_savepoint_row["completed_status"] == SessionReplyWorkStatus.SUCCEEDED.value
    _assert_reply_activity(
        after_savepoint_row,
        work_id=queued_work.id,
        work_sequence_no=queued_work.sequence_no,
        event_sequence_no=0,
        phase=None,
    )
    summaries = await _read_summaries(factory)
    assert len(summaries) == 1
    assert summaries[session_id].completed_message_id == result_message.id
    assert summaries[session_id].reply_work_id == queued_work.id


@pytest.mark.asyncio
async def test_summary_reselects_results_and_rebuilds_event_phase_after_mutations(activity_api) -> None:
    """验证结果删除、工作序号和活动及上下文总结事件的增改删重算。"""
    factory, client = activity_api
    profile_id = await _seed_profile(factory)
    session_id = "activity-event-mutation-session"
    await _create_session(
        factory,
        session_id=session_id,
        profile_id=profile_id,
        created_at=datetime(2027, 1, 1, 2, 2, 3),
    )

    async with factory() as db:
        first_result_work = _new_foreground_work(
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=1,
            dedupe_key="event-mutation-result-first",
            status=SessionReplyWorkStatus.SUCCEEDED,
            result_message_id=101,
        )
        second_result_work = _new_foreground_work(
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=2,
            dedupe_key="event-mutation-result-second",
            status=SessionReplyWorkStatus.FAILED,
            result_message_id=202,
        )
        running_work = _new_foreground_work(
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=3,
            dedupe_key="event-mutation-running",
            status=SessionReplyWorkStatus.RUNNING,
        )
        db.add_all([first_result_work, second_result_work, running_work])
        await db.commit()

    activity_rows, _list_rows = await _read_activity_interfaces(client)
    row = activity_rows[session_id]
    assert row["completed_message_id"] == 202
    assert row["completed_status"] == SessionReplyWorkStatus.FAILED.value
    _assert_reply_activity(
        row,
        work_id=running_work.id,
        work_sequence_no=3,
        event_sequence_no=0,
        phase="thinking",
    )

    async with factory() as db:
        stored_work = await db.get(SessionReplyWorkItem, second_result_work.id)
        assert stored_work is not None
        await db.delete(stored_work)
        await db.commit()

    after_second_delete, _list_rows = await _read_activity_interfaces(client)
    assert after_second_delete[session_id]["completed_message_id"] == 101
    assert after_second_delete[session_id]["completed_status"] == SessionReplyWorkStatus.SUCCEEDED.value

    async with factory() as db:
        stored_work = await db.get(SessionReplyWorkItem, first_result_work.id)
        assert stored_work is not None
        await db.delete(stored_work)
        await db.commit()

    after_all_results_delete, _list_rows = await _read_activity_interfaces(client)
    assert after_all_results_delete[session_id]["completed_message_id"] is None
    assert after_all_results_delete[session_id]["completed_status"] is None

    async with factory() as db:
        stored_work = await db.get(SessionReplyWorkItem, running_work.id)
        assert stored_work is not None
        activity_event = await _write_event(
            db,
            stored_work,
            sequence_no=1,
            event_type="reply_activity",
            phase="tools",
        )

    activity_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_reply_activity(
        activity_rows[session_id],
        work_id=running_work.id,
        work_sequence_no=3,
        event_sequence_no=1,
        phase="tools",
    )

    async with factory() as db:
        stored_work = await db.get(SessionReplyWorkItem, running_work.id)
        assert stored_work is not None
        await _write_event(db, stored_work, sequence_no=2, event_type="content")
        await _write_event(db, stored_work, sequence_no=3, event_type="reasoning")

    content_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_reply_activity(
        content_rows[session_id],
        work_id=running_work.id,
        work_sequence_no=3,
        event_sequence_no=1,
        phase="tools",
    )

    async with factory() as db:
        stored_work = await db.get(SessionReplyWorkItem, running_work.id)
        assert stored_work is not None
        stored_event = await db.get(SessionReplyStreamEvent, activity_event.id)
        assert stored_event is not None
        stored_event.event = _event_payload(
            stored_work,
            sequence_no=1,
            event_type="reply_activity",
            phase="review",
        )
        db.add(stored_event)
        await db.commit()

    updated_activity_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_reply_activity(
        updated_activity_rows[session_id],
        work_id=running_work.id,
        work_sequence_no=3,
        event_sequence_no=1,
        phase="review",
    )

    async with factory() as db:
        stored_event = await db.get(SessionReplyStreamEvent, activity_event.id)
        assert stored_event is not None
        await db.delete(stored_event)
        await db.commit()

    deleted_activity_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_reply_activity(
        deleted_activity_rows[session_id],
        work_id=running_work.id,
        work_sequence_no=3,
        event_sequence_no=0,
        phase="thinking",
    )

    async with factory() as db:
        stored_work = await db.get(SessionReplyWorkItem, running_work.id)
        assert stored_work is not None
        stored_work.sequence_no = 4
        db.add(stored_work)
        await db.commit()

    async with factory() as db:
        stored_work = await db.get(SessionReplyWorkItem, running_work.id)
        assert stored_work is not None
        await _write_event(
            db,
            stored_work,
            sequence_no=4,
            event_type="reply_activity",
            phase="tools",
            work_sequence_no=3,
        )

    old_sequence_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_reply_activity(
        old_sequence_rows[session_id],
        work_id=running_work.id,
        work_sequence_no=4,
        event_sequence_no=0,
        phase="thinking",
    )

    async with factory() as db:
        stored_work = await db.get(SessionReplyWorkItem, running_work.id)
        assert stored_work is not None
        await _write_event(
            db,
            stored_work,
            sequence_no=5,
            event_type="reply_activity",
            phase="tools",
            work_sequence_no=4,
        )

    current_activity_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_reply_activity(
        current_activity_rows[session_id],
        work_id=running_work.id,
        work_sequence_no=4,
        event_sequence_no=5,
        phase="tools",
    )

    async with factory() as db:
        stored_work = await db.get(SessionReplyWorkItem, running_work.id)
        assert stored_work is not None
        summary_start_event = await _write_event(
            db,
            stored_work,
            sequence_no=6,
            event_type="context_summary_start",
            work_sequence_no=4,
        )

    summary_start_rows, _list_rows = await _read_activity_interfaces(client)
    assert summary_start_rows[session_id]["is_context_summarizing"] is True
    _assert_reply_activity(
        summary_start_rows[session_id],
        work_id=running_work.id,
        work_sequence_no=4,
        event_sequence_no=6,
        phase="context_summary",
    )

    async with factory() as db:
        stored_work = await db.get(SessionReplyWorkItem, running_work.id)
        assert stored_work is not None
        stored_event = await db.get(SessionReplyStreamEvent, summary_start_event.id)
        assert stored_event is not None
        stored_event.event = _event_payload(
            stored_work,
            sequence_no=6,
            event_type="context_summary_end",
            work_sequence_no=4,
        )
        db.add(stored_event)
        await db.commit()

    summary_end_rows, _list_rows = await _read_activity_interfaces(client)
    assert summary_end_rows[session_id]["is_context_summarizing"] is False
    _assert_reply_activity(
        summary_end_rows[session_id],
        work_id=running_work.id,
        work_sequence_no=4,
        event_sequence_no=6,
        phase="thinking",
    )

    async with factory() as db:
        stored_event = await db.get(SessionReplyStreamEvent, summary_start_event.id)
        assert stored_event is not None
        await db.delete(stored_event)
        await db.commit()

    after_summary_delete, _list_rows = await _read_activity_interfaces(client)
    assert after_summary_delete[session_id]["is_context_summarizing"] is False
    _assert_reply_activity(
        after_summary_delete[session_id],
        work_id=running_work.id,
        work_sequence_no=4,
        event_sequence_no=5,
        phase="tools",
    )


@pytest.mark.asyncio
async def test_summary_tracks_background_task_and_auto_reply_lifecycle_with_isolation(activity_api) -> None:
    """验证后台任务及自动回复租约状态对会话运行标志的影响和隔离。"""
    factory, client = activity_api
    profile_id = await _seed_profile(factory)
    target_session_id = "activity-background-target"
    isolated_session_id = "activity-background-isolated"
    await _create_session(
        factory,
        session_id=target_session_id,
        profile_id=profile_id,
        created_at=datetime(2027, 1, 1, 3, 2, 3),
    )
    await _create_session(
        factory,
        session_id=isolated_session_id,
        profile_id=profile_id,
        created_at=datetime(2027, 1, 1, 3, 2, 4),
    )

    target_task_id = await _create_background_task(
        factory,
        session_id=target_session_id,
        profile_id=profile_id,
        tool_call_id="background-target-reply",
        auto_reply=True,
    )
    isolated_task_id = await _create_background_task(
        factory,
        session_id=isolated_session_id,
        profile_id=profile_id,
        tool_call_id="background-isolated-task",
        auto_reply=False,
    )
    await _assert_running(
        client,
        {target_session_id: True, isolated_session_id: True},
    )

    async with factory() as db:
        claimed_task = await background_task_crud.try_claim(
            db,
            task_id=target_task_id,
            worker_id="background-target-worker",
        )
        assert claimed_task is not None
        assert claimed_task.status == BackgroundTaskStatus.RUNNING

    await _assert_running(
        client,
        {target_session_id: True, isolated_session_id: True},
    )

    async with factory() as db:
        assert await background_task_crud.mark_succeeded(
            db,
            task_id=target_task_id,
            worker_id="background-target-worker",
            result={"status": "succeeded"},
            auto_reply=True,
        )

    await _assert_running(
        client,
        {target_session_id: True, isolated_session_id: True},
    )

    async with factory() as db:
        claimed_reply = await background_task_crud.try_claim_reply(
            db,
            task_id=target_task_id,
            worker_id="background-reply-worker",
        )
        assert claimed_reply is not None
        assert claimed_reply.reply_status == BackgroundTaskReplyStatus.RUNNING

    await _assert_running(
        client,
        {target_session_id: True, isolated_session_id: True},
    )

    async with factory() as db:
        assert await background_task_crud.complete_reply_claim(
            db,
            task_id=target_task_id,
            worker_id="background-reply-worker",
            status=BackgroundTaskReplyStatus.SUCCEEDED,
        )

    await _assert_running(
        client,
        {target_session_id: False, isolated_session_id: True},
    )

    switch_task_id = await _create_background_task(
        factory,
        session_id=target_session_id,
        profile_id=profile_id,
        tool_call_id="background-auto-reply-switch",
        auto_reply=True,
    )
    async with factory() as db:
        claimed_task = await background_task_crud.try_claim(
            db,
            task_id=switch_task_id,
            worker_id="background-switch-worker",
        )
        assert claimed_task is not None
        assert await background_task_crud.mark_succeeded(
            db,
            task_id=switch_task_id,
            worker_id="background-switch-worker",
            result={"status": "succeeded"},
            auto_reply=True,
        )

    await _assert_running(
        client,
        {target_session_id: True, isolated_session_id: True},
    )

    async with factory() as db:
        switch_task = await db.get(type(claimed_task), switch_task_id)
        assert switch_task is not None
        switch_task.auto_reply = False
        switch_task.reply_status = BackgroundTaskReplyStatus.NONE
        db.add(switch_task)
        await db.commit()

    await _assert_running(
        client,
        {target_session_id: False, isolated_session_id: True},
    )

    cancelled_task_id = await _create_background_task(
        factory,
        session_id=target_session_id,
        profile_id=profile_id,
        tool_call_id="background-cancelled",
        auto_reply=True,
    )
    await _assert_running(
        client,
        {target_session_id: True, isolated_session_id: True},
    )

    async with factory() as db:
        cancelled_task = await background_task_crud.cancel_user_task(
            db,
            task_id=cancelled_task_id,
            uid="user-1",
        )
        assert cancelled_task is not None
        assert cancelled_task.status == BackgroundTaskStatus.CANCELLED

    await _assert_running(
        client,
        {target_session_id: False, isolated_session_id: True},
    )

    async with factory() as db:
        cancelled_isolated_task = await background_task_crud.cancel_user_task(
            db,
            task_id=isolated_task_id,
            uid="user-1",
        )
        assert cancelled_isolated_task is not None
        assert cancelled_isolated_task.status == BackgroundTaskStatus.CANCELLED

    await _assert_running(
        client,
        {target_session_id: False, isolated_session_id: False},
    )


@pytest.mark.asyncio
async def test_summary_tracks_subagent_confirmation_and_savepoint_rollback(activity_api) -> None:
    """验证同会话子工作等待确认、回滚和删除时的回复阶段。"""
    factory, client = activity_api
    profile_id = await _seed_profile(factory)
    session_id = "activity-subagent-confirmation-session"

    async with factory() as db:
        parent_work = await _add_projection_case(
            db,
            session_id=session_id,
            uid="user-1",
            profile_id=profile_id,
            status=SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
            child_waiting_confirmation=False,
        )
        await db.commit()

    assert parent_work.id is not None
    child_waits = parent_work.execution_state["child_work_waits"]
    assert len(child_waits) == 1
    child_work_id = child_waits[0]["child_work_id"]
    assert isinstance(child_work_id, int)

    async with factory() as db:
        child_work = await db.get(SessionReplyWorkItem, child_work_id)
        child_round = await db.get(SubagentWork, child_work_id)
        assert child_work is not None
        assert child_round is not None
        assert child_work.session_id == session_id
        assert child_round.waiting_confirmation is False

    activity_rows, _list_rows = await _read_activity_interfaces(client)
    row = activity_rows[session_id]
    assert row["is_loading"] is True
    assert row["is_reply_running"] is True
    _assert_reply_activity(
        row,
        work_id=parent_work.id,
        work_sequence_no=parent_work.sequence_no,
        event_sequence_no=0,
        phase="subagents",
    )

    async with factory() as db:
        child_round = await db.get(SubagentWork, child_work_id)
        assert child_round is not None
        child_round.waiting_confirmation = True
        db.add(child_round)
        await db.commit()

    waiting_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_reply_activity(
        waiting_rows[session_id],
        work_id=parent_work.id,
        work_sequence_no=parent_work.sequence_no,
        event_sequence_no=0,
        phase=None,
    )

    async with factory() as db:
        child_round = await db.get(SubagentWork, child_work_id)
        assert child_round is not None
        child_round.waiting_confirmation = False
        db.add(child_round)
        await db.commit()

    resumed_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_reply_activity(
        resumed_rows[session_id],
        work_id=parent_work.id,
        work_sequence_no=parent_work.sequence_no,
        event_sequence_no=0,
        phase="subagents",
    )

    async with factory() as db:
        await ensure_sqlite_outer_transaction(db)
        savepoint = await db.begin_nested()
        child_round = await db.get(SubagentWork, child_work_id)
        assert child_round is not None
        child_round.waiting_confirmation = True
        db.add(child_round)
        await db.flush()
        await savepoint.rollback()
        await db.commit()

    rollback_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_reply_activity(
        rollback_rows[session_id],
        work_id=parent_work.id,
        work_sequence_no=parent_work.sequence_no,
        event_sequence_no=0,
        phase="subagents",
    )

    async with factory() as db:
        child_round = await db.get(SubagentWork, child_work_id)
        assert child_round is not None
        await db.delete(child_round)
        await db.commit()

    deleted_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_reply_activity(
        deleted_rows[session_id],
        work_id=parent_work.id,
        work_sequence_no=parent_work.sequence_no,
        event_sequence_no=0,
        phase="subagents",
    )


@pytest.mark.asyncio
async def test_summary_serializes_concurrent_work_writes_and_matches_persisted_rows(activity_api) -> None:
    """验证两个连接并发写入同会话不同回复工作后的摘要收敛结果。"""
    factory, client = activity_api
    profile_id = await _seed_profile(factory)
    session_id = "activity-concurrent-session"
    await _create_session(
        factory,
        session_id=session_id,
        profile_id=profile_id,
        created_at=datetime(2027, 1, 1, 5, 2, 3),
    )
    barrier = asyncio.Barrier(2)
    completed_work_id, running_work_id = await asyncio.gather(
        _write_concurrent_work(
            factory,
            barrier,
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=1,
            dedupe_key="concurrent-completed-work",
            status=SessionReplyWorkStatus.SUCCEEDED,
            result_message_id=901,
        ),
        _write_concurrent_work(
            factory,
            barrier,
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=2,
            dedupe_key="concurrent-running-work",
            status=SessionReplyWorkStatus.RUNNING,
            event_phase="tools",
        ),
    )

    async with factory() as db:
        summary = await db.get(SessionActivitySummary, session_id)
        assert summary is not None
        assert summary.revision > summary.calculated_revision

    activity_rows, _list_rows = await _read_activity_interfaces(client)
    row = activity_rows[session_id]
    assert row["is_loading"] is True
    assert row["is_reply_running"] is True
    assert row["is_running"] is True
    assert row["completed_message_id"] == 901
    assert row["completed_status"] == SessionReplyWorkStatus.SUCCEEDED.value
    _assert_reply_activity(
        row,
        work_id=running_work_id,
        work_sequence_no=2,
        event_sequence_no=1,
        phase="tools",
    )

    async with factory() as db:
        result = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.session_id == session_id).order_by(SessionReplyWorkItem.sequence_no))
        persisted_works = list(result.scalars().all())
        assert [work.id for work in persisted_works] == [completed_work_id, running_work_id]
        assert [work.status for work in persisted_works] == [
            SessionReplyWorkStatus.SUCCEEDED,
            SessionReplyWorkStatus.RUNNING,
        ]
        summary = await db.get(SessionActivitySummary, session_id)
        assert summary is not None
        assert summary.completed_message_id == persisted_works[0].result_message_id
        assert summary.completed_status == SessionReplyWorkStatus.SUCCEEDED
        assert summary.is_loading is True
        assert summary.is_reply_running is True
        assert summary.reply_work_id == persisted_works[1].id
        assert summary.reply_work_sequence_no == persisted_works[1].sequence_no
        assert summary.reply_event_sequence_no == 1
        assert summary.reply_phase == "tools"
        assert summary.revision == summary.calculated_revision


@pytest.mark.asyncio
async def test_delete_session_removes_activity_summary_and_http_entry(activity_api) -> None:
    """验证删除会话后摘要记录和两个活动接口条目同时消失。"""
    factory, client = activity_api
    profile_id = await _seed_profile(factory)
    session_id = "activity-delete-session"
    await _create_session(
        factory,
        session_id=session_id,
        profile_id=profile_id,
        created_at=datetime(2027, 1, 1, 6, 2, 3),
    )

    async with factory() as db:
        work = _new_foreground_work(
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=1,
            dedupe_key="activity-delete-work",
            status=SessionReplyWorkStatus.RUNNING,
        )
        db.add(work)
        await db.flush()
        await _write_event(db, work, sequence_no=1, event_type="reply_activity", phase="tools")

    before_delete, _list_rows = await _read_activity_interfaces(client)
    assert session_id in before_delete
    assert before_delete[session_id]["is_loading"] is True

    response = await client.post(
        "/api/v1/chat/sessions/delete",
        params={"session_id": session_id},
    )
    assert response.status_code == 200
    assert response.json()["code"] == 200

    after_delete, after_delete_list = await _read_activity_interfaces(client)
    assert after_delete == {}
    assert after_delete_list == {}
    async with factory() as db:
        result = await db.execute(select(SessionActivitySummary))
        assert len(list(result.scalars().all())) == 0


@pytest.mark.asyncio
async def test_summary_revision_tracks_foreground_updated_at_only(activity_api) -> None:
    """验证前台更新时间推进、回拨和后台工作更新时间对真实活动接口的影响。"""
    factory, client = activity_api
    profile_id = await _seed_profile(factory)
    session_id = "activity-revision-updated-at-session"
    await _create_session(
        factory,
        session_id=session_id,
        profile_id=profile_id,
        created_at=datetime(2027, 1, 1, 7, 2, 3),
    )

    async with factory() as writer:
        work_a = _new_foreground_work(
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=1,
            dedupe_key="revision-updated-at-a",
            status=SessionReplyWorkStatus.RUNNING,
        )
        work_a.updated_at = datetime(2040, 1, 1)
        work_b = _new_foreground_work(
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=2,
            dedupe_key="revision-updated-at-b",
            status=SessionReplyWorkStatus.SUCCEEDED,
            result_message_id=101,
        )
        work_b.updated_at = datetime(2050, 1, 1)
        work_c = _new_foreground_work(
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=3,
            dedupe_key="revision-updated-at-c",
            status=SessionReplyWorkStatus.RUNNING,
        )
        work_c.work_type = SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY
        work_c.updated_at = datetime(2060, 1, 1)
        writer.add_all([work_a, work_b, work_c])
        await writer.flush()
        await _write_event(writer, work_a, sequence_no=1, event_type="reply_activity", phase="tools")

    assert work_a.id is not None
    assert work_b.id is not None
    assert work_c.id is not None
    work_a_id = work_a.id
    work_b_id = work_b.id
    work_c_id = work_c.id
    completed_status = SessionReplyWorkStatus.SUCCEEDED.value

    async def _assert_revision(expected_revision: str) -> None:
        """通过真实活动接口核对保持字段、回复活动和版本。"""
        activity_rows, _list_rows = await _read_activity_interfaces(client)
        row = activity_rows[session_id]
        assert row["is_loading"] is True
        assert row["is_reply_running"] is True
        assert row["is_running"] is True
        assert row["is_context_summarizing"] is False
        assert row["completed_message_id"] == 101
        assert row["completed_status"] == completed_status
        _assert_reply_activity(
            row,
            work_id=work_a_id,
            work_sequence_no=1,
            event_sequence_no=1,
            phase="tools",
        )
        assert row["reply_activity"]["revision"] == expected_revision

    await _assert_revision("2050-01-01T00:00:00.000000")

    async with factory() as writer:
        work = await writer.get(SessionReplyWorkItem, work_a_id)
        assert work is not None
        work.updated_at = datetime(2051, 1, 1)
        await writer.commit()

    await _assert_revision("2051-01-01T00:00:00.000000")

    async with factory() as writer:
        work = await writer.get(SessionReplyWorkItem, work_a_id)
        assert work is not None
        work.updated_at = datetime(2052, 1, 1)
        await writer.flush()
        await writer.rollback()

    await _assert_revision("2051-01-01T00:00:00.000000")

    async with factory() as writer:
        work = await writer.get(SessionReplyWorkItem, work_a_id)
        assert work is not None
        work.updated_at = datetime(2049, 1, 1)
        await writer.commit()

    await _assert_revision("2050-01-01T00:00:00.000000")

    async with factory() as writer:
        work = await writer.get(SessionReplyWorkItem, work_b_id)
        assert work is not None
        work.updated_at = datetime(2048, 1, 1)
        await writer.commit()

    await _assert_revision("2049-01-01T00:00:00.000000")

    async with factory() as writer:
        work = await writer.get(SessionReplyWorkItem, work_c_id)
        assert work is not None
        work.updated_at = datetime(2070, 1, 1)
        await writer.commit()

    await _assert_revision("2049-01-01T00:00:00.000000")


@pytest.mark.parametrize("change", ("activity", "time"))
@pytest.mark.asyncio
async def test_summary_keeps_stale_snapshot_when_concurrent_change_commits(activity_api, monkeypatch, change: str) -> None:
    """验证活动摘要计算期间并发活动或时间变化提交后的快照和版本收敛。"""
    factory, client = activity_api
    profile_id = await _seed_profile(factory)
    session_id = f"activity-summary-race-{change}"
    initial_updated_at = datetime(2040, 1, 1)
    changed_updated_at = datetime(2041, 1, 1)
    await _create_session(
        factory,
        session_id=session_id,
        profile_id=profile_id,
        created_at=datetime(2027, 1, 1, 8, 2, 3),
    )

    async with factory() as db:
        work = _new_foreground_work(
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=1,
            dedupe_key=f"activity-summary-race-{change}-work",
            status=SessionReplyWorkStatus.RUNNING,
        )
        work.updated_at = initial_updated_at
        db.add(work)
        await db.flush()
        await _write_event(db, work, sequence_no=1, event_type="reply_activity", phase="tools")

    assert work.id is not None
    work_id = work.id
    summaries_before = await _read_summaries(factory)
    summary_before = summaries_before[session_id]
    assert summary_before.revision > summary_before.calculated_revision
    initial_calculated_revision = summary_before.calculated_revision

    calculation_complete = asyncio.Event()
    release_calculation = asyncio.Event()
    original_query = activity_summary_module.query_session_activity_summaries

    async def _query_with_pause(db: AsyncSession, *, session_ids: list[str]) -> dict[str, dict]:
        """调用真实活动查询后等待并发 writer 提交变化。"""
        activities = await original_query(db, session_ids=session_ids)
        calculation_complete.set()
        await release_calculation.wait()
        return activities

    monkeypatch.setattr(activity_summary_module, "query_session_activity_summaries", _query_with_pause)
    request_task = asyncio.create_task(client.get("/api/v1/chat/sessions/activity"))
    try:
        await asyncio.wait_for(calculation_complete.wait(), timeout=30)

        async with factory() as writer:
            work = await writer.get(SessionReplyWorkItem, work_id)
            assert work is not None
            if change == "activity":
                await _write_event(writer, work, sequence_no=2, event_type="reply_activity", phase="thinking")
            if change == "time":
                work.updated_at = changed_updated_at
                await writer.commit()

        release_calculation.set()
        response = await asyncio.wait_for(request_task, timeout=30)
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["code"] == 200
        response_rows = {row["session_id"]: row for row in response_data["data"]}
        assert set(response_rows) == {session_id}
        first_row = response_rows[session_id]
        _assert_reply_activity(
            first_row,
            work_id=work_id,
            work_sequence_no=1,
            event_sequence_no=1,
            phase="tools",
        )
        assert first_row["reply_activity"]["revision"] == initial_updated_at.isoformat(timespec="microseconds")

        summaries_after_first = await _read_summaries(factory)
        summary_after_first = summaries_after_first[session_id]
        assert summary_after_first.calculated_revision == initial_calculated_revision
        assert summary_after_first.revision > summary_after_first.calculated_revision
        if change == "time":
            assert summary_after_first.reply_revision_at == changed_updated_at

        expected_after_change = {
            "activity": ("thinking", 2, initial_updated_at),
            "time": ("tools", 1, changed_updated_at),
        }[change]
        response = await client.get("/api/v1/chat/sessions/activity")
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["code"] == 200
        response_rows = {row["session_id"]: row for row in response_data["data"]}
        assert set(response_rows) == {session_id}
        latest_row = response_rows[session_id]
        expected_phase, expected_event_sequence_no, expected_updated_at = expected_after_change
        _assert_reply_activity(
            latest_row,
            work_id=work_id,
            work_sequence_no=1,
            event_sequence_no=expected_event_sequence_no,
            phase=expected_phase,
        )
        assert latest_row["reply_activity"]["revision"] == expected_updated_at.isoformat(timespec="microseconds")

        summaries_after_second = await _read_summaries(factory)
        summary_after_second = summaries_after_second[session_id]
        assert summary_after_second.revision == summary_after_second.calculated_revision
        assert summary_after_second.reply_work_id == work_id
        assert summary_after_second.reply_event_sequence_no == expected_event_sequence_no
        assert summary_after_second.reply_phase == expected_phase
        assert summary_after_second.reply_revision_at == expected_updated_at
    finally:
        release_calculation.set()
        await asyncio.wait_for(request_task, timeout=30)


@pytest.mark.asyncio
async def test_reply_activity_query_reads_uncommitted_writer_state_without_committing(activity_api) -> None:
    """验证原始活动查询读取调用方未提交事务并保留事务提交权。"""
    factory, client = activity_api
    profile_id = await _seed_profile(factory)
    session_id = "activity-raw-query-transaction-session"
    original_title = "original title"
    temporary_title = "temporary title"
    await _create_session(
        factory,
        session_id=session_id,
        profile_id=profile_id,
        created_at=datetime(2027, 1, 1, 9, 2, 3),
    )

    async with factory() as db:
        session = await db.get(ChatSession, session_id)
        assert session is not None
        session.title = original_title
        db.add(session)
        await db.commit()

    async with factory() as db:
        work = _new_foreground_work(
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=1,
            dedupe_key="activity-raw-query-transaction-work",
            status=SessionReplyWorkStatus.RUNNING,
        )
        db.add(work)
        await db.flush()
        event = await _write_event(
            db,
            work,
            sequence_no=1,
            event_type="reply_activity",
            phase="thinking",
            commit=False,
        )
        await db.commit()

    assert work.id is not None
    assert event.id is not None
    work_id = work.id
    event_id = event.id

    warmed_activity_rows, warmed_list_rows = await _read_activity_interfaces(client)
    warmed_activity = warmed_activity_rows[session_id]
    warmed_list = warmed_list_rows[session_id]
    assert warmed_activity["title"] == original_title
    assert warmed_list["title"] == original_title
    _assert_reply_activity(
        warmed_activity,
        work_id=work_id,
        work_sequence_no=1,
        event_sequence_no=1,
        phase="thinking",
    )
    assert warmed_list["reply_activity"]["phase"] == "thinking"

    async with factory() as writer:
        await ensure_sqlite_outer_transaction(writer)
        stored_work = await writer.get(SessionReplyWorkItem, work_id)
        stored_session = await writer.get(ChatSession, session_id)
        assert stored_work is not None
        assert stored_session is not None
        stored_work.status = SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        stored_work.execution_state = {
            **stored_work.execution_state,
            "pending_tools": [{"task_id": 901}],
        }
        stored_session.title = temporary_title
        writer.add_all([stored_work, stored_session])
        await writer.flush()

        writer_activities = await session_reply_stream_event_crud.get_reply_activities_for_sessions(
            writer,
            uid="user-1",
            session_ids=[session_id],
        )
        writer_activity = writer_activities[session_id]
        assert writer_activity["phase"] == "tools"
        assert writer_activity["work_id"] == work_id
        assert writer_activity["work_sequence_no"] == 1
        assert writer_activity["event_sequence_no"] == 1
        assert writer.in_transaction()

        uncommitted_activity_rows, uncommitted_list_rows = await _read_activity_interfaces(client)
        uncommitted_activity = uncommitted_activity_rows[session_id]
        uncommitted_list = uncommitted_list_rows[session_id]
        assert uncommitted_activity["title"] == original_title
        assert uncommitted_list["title"] == original_title
        _assert_reply_activity(
            uncommitted_activity,
            work_id=work_id,
            work_sequence_no=1,
            event_sequence_no=1,
            phase="thinking",
        )
        assert uncommitted_list["reply_activity"]["phase"] == "thinking"
        assert writer.in_transaction()
        await writer.rollback()
        assert not writer.in_transaction()

    async with factory() as verify_db:
        persisted_work = await verify_db.get(SessionReplyWorkItem, work_id)
        persisted_session = await verify_db.get(ChatSession, session_id)
        persisted_event = await verify_db.get(SessionReplyStreamEvent, event_id)
        assert persisted_work is not None
        assert persisted_session is not None
        assert persisted_event is not None
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert persisted_work.execution_state == {"work_category": "foreground"}
        assert persisted_session.title == original_title
        assert persisted_event.event["phase"] == "thinking"

    rolled_back_activity_rows, rolled_back_list_rows = await _read_activity_interfaces(client)
    rolled_back_activity = rolled_back_activity_rows[session_id]
    rolled_back_list = rolled_back_list_rows[session_id]
    assert rolled_back_activity["title"] == original_title
    assert rolled_back_list["title"] == original_title
    _assert_reply_activity(
        rolled_back_activity,
        work_id=work_id,
        work_sequence_no=1,
        event_sequence_no=1,
        phase="thinking",
    )
    assert rolled_back_list["reply_activity"]["phase"] == "thinking"


@pytest.mark.asyncio
async def test_summary_tracks_publish_batch_events_and_context_summary_state(activity_api) -> None:
    """验证回复流批量事件持久化、活动版本和上下文总结阶段投影。"""
    factory, client = activity_api
    profile_id = await _seed_profile(factory)
    session_id = "activity-publish-batch-session"
    await _create_session(
        factory,
        session_id=session_id,
        profile_id=profile_id,
        created_at=datetime(2027, 1, 1, 10, 2, 3),
    )

    async with factory() as db:
        work = _new_foreground_work(
            session_id=session_id,
            profile_id=profile_id,
            sequence_no=1,
            dedupe_key="activity-publish-batch-work",
            status=SessionReplyWorkStatus.RUNNING,
        )
        db.add(work)
        await db.flush()
        assert work.id is not None
        work_id = work.id
        work_sequence_no = work.sequence_no
        await db.commit()

    warmed_activity_rows, _list_rows = await _read_activity_interfaces(client)
    _assert_reply_activity(
        warmed_activity_rows[session_id],
        work_id=work_id,
        work_sequence_no=work_sequence_no,
        event_sequence_no=0,
        phase="thinking",
    )
    warmed_summaries = await _read_summaries(factory)
    warmed_summary = warmed_summaries[session_id]
    assert warmed_summary.revision == warmed_summary.calculated_revision
    warmed_revision = warmed_summary.revision
    warmed_calculated_revision = warmed_summary.calculated_revision

    content_events = [
        _event_payload(work, sequence_no=1, event_type="content"),
        _event_payload(work, sequence_no=2, event_type="reasoning"),
    ]
    async with factory() as db:
        await session_reply_stream_event_crud.publish_batch(
            db,
            work_id=work_id,
            events=content_events,
            commit=True,
        )

    async with factory() as db:
        result = await db.execute(select(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id == work_id).order_by(SessionReplyStreamEvent.sequence_no))
        persisted_events = list(result.scalars().all())
    assert [event.event for event in persisted_events] == content_events
    content_summaries = await _read_summaries(factory)
    content_summary = content_summaries[session_id]
    assert content_summary.revision == warmed_revision
    assert content_summary.calculated_revision == warmed_calculated_revision

    activity_events = [
        _event_payload(work, sequence_no=3, event_type="content"),
        _event_payload(work, sequence_no=4, event_type="reply_activity", phase="tools"),
        _event_payload(work, sequence_no=5, event_type="context_summary_start"),
    ]
    async with factory() as db:
        await session_reply_stream_event_crud.publish_batch(
            db,
            work_id=work_id,
            events=activity_events,
            commit=True,
        )

    stale_summaries = await _read_summaries(factory)
    stale_summary = stale_summaries[session_id]
    assert stale_summary.revision > warmed_revision
    assert stale_summary.calculated_revision == warmed_calculated_revision

    summarizing_activity_rows, _list_rows = await _read_activity_interfaces(client)
    summarizing_row = summarizing_activity_rows[session_id]
    assert summarizing_row["is_context_summarizing"] is True
    _assert_reply_activity(
        summarizing_row,
        work_id=work_id,
        work_sequence_no=work_sequence_no,
        event_sequence_no=5,
        phase="context_summary",
    )

    ending_events = [_event_payload(work, sequence_no=6, event_type="context_summary_end")]
    async with factory() as db:
        await session_reply_stream_event_crud.publish_batch(
            db,
            work_id=work_id,
            events=ending_events,
            commit=True,
        )

    async with factory() as db:
        result = await db.execute(select(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id == work_id).order_by(SessionReplyStreamEvent.sequence_no))
        persisted_events = list(result.scalars().all())
    assert [event.event for event in persisted_events] == content_events + activity_events + ending_events

    ended_activity_rows, _list_rows = await _read_activity_interfaces(client)
    ended_row = ended_activity_rows[session_id]
    assert ended_row["is_context_summarizing"] is False
    _assert_reply_activity(
        ended_row,
        work_id=work_id,
        work_sequence_no=work_sequence_no,
        event_sequence_no=6,
        phase="thinking",
    )
