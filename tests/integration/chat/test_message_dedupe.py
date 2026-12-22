import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta, timezone

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.session_reply_queue import executor_replies as executor_replies_module
from app.core.session_reply_queue.executor_common import _response_from_persisted_message
from app.core.utils.dispatcher.process_single_tool import get_tool_execution_status
from app.core.utils.dispatcher.save_message import save_message
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.models.message import (
    InternalMessage,
    Message,
    MessageContentFormat,
    MessageResponse,
    MessageRole,
    MessageType,
    TextPart,
    VoiceTextPart,
)
from app.models.session import ChatSession
from app.models.session_reply_work_item import (
    SessionReplyCheckpointMessage,
    SessionReplyCheckpointMessageReference,
    SessionReplySourceType,
    SessionReplyWorkCategory,
    SessionReplyWorkItem,
    SessionReplyWorkType,
)
from app.providers.database import AsyncSessionLocal
from app.providers.database.client import CancellationSafeAsyncSession

TEST_SESSION_ID = "message-dedupe-session"
TEST_UID = "message-dedupe-user"


@pytest.fixture(autouse=True)
async def clean_message_table(database_factory, monkeypatch):
    async with database_factory(
        foreign_keys=True,
        wal=True,
        session_class=CancellationSafeAsyncSession,
    ) as factory:
        monkeypatch.setattr(sys.modules[__name__], "AsyncSessionLocal", factory)
        async with factory() as db:
            db.add(ChatSession(session_id=TEST_SESSION_ID, uid=TEST_UID))
            await db.commit()

        yield


@pytest.mark.asyncio
async def test_save_message_is_idempotent_by_dedupe_key():
    message = InternalMessage(role=MessageRole.ERR, content="reply failed", environment_prompt="internal notice")
    dedupe_key = "background-task:1:reply-error"

    async with AsyncSessionLocal() as db:
        first = await save_message(
            db,
            TEST_SESSION_ID,
            TEST_UID,
            MessageRole.ERR,
            MessageType.TEXT,
            message,
            1,
            dedupe_key=dedupe_key,
        )
        repeated = await save_message(
            db,
            TEST_SESSION_ID,
            TEST_UID,
            MessageRole.ERR,
            MessageType.TEXT,
            message,
            1,
            dedupe_key=dedupe_key,
        )
        count = await db.scalar(select(func.count()).select_from(Message).where(Message.dedupe_key == dedupe_key))
        persisted = await db.scalar(select(Message).where(Message.dedupe_key == dedupe_key))

    assert first.id == repeated.id
    assert first.environment_prompt == "internal notice"
    assert persisted.environment_prompt == "internal notice"
    assert count == 1


@pytest.mark.asyncio
async def test_save_message_persists_outbound_text_refinement_as_plain_text():
    async with AsyncSessionLocal() as db:
        saved = await save_message(
            db,
            TEST_SESSION_ID,
            TEST_UID,
            MessageRole.USER,
            MessageType.OUTBOUND_TEXT_REFINEMENT,
            InternalMessage(role=MessageRole.USER, content="refinement prompt"),
            1,
        )
        persisted = await db.get(Message, saved.id)

    assert persisted is not None
    assert persisted.type == MessageType.OUTBOUND_TEXT_REFINEMENT
    assert persisted.content == "refinement prompt"


@pytest.mark.asyncio
async def test_save_message_round_trips_text_content_formats():
    parts = [VoiceTextPart(text="转写", input_source="voice"), TextPart(text="补充")]
    serialized_parts = json.dumps([part.model_dump(mode="json") for part in parts], ensure_ascii=False)

    async with AsyncSessionLocal() as db:
        saved_parts = await save_message(
            db,
            TEST_SESSION_ID,
            TEST_UID,
            MessageRole.USER,
            MessageType.TEXT,
            InternalMessage(role=MessageRole.USER, content=parts),
            1,
        )
        saved_text = await save_message(
            db,
            TEST_SESSION_ID,
            TEST_UID,
            MessageRole.USER,
            MessageType.TEXT,
            InternalMessage(role=MessageRole.USER, content=serialized_parts),
            1,
        )
        persisted_parts = await db.get(Message, saved_parts.id)
        persisted_text = await db.get(Message, saved_text.id)
        assert persisted_parts is not None
        assert persisted_text is not None
        await db.refresh(persisted_parts)
        await db.refresh(persisted_text)

    assert persisted_parts.content == serialized_parts
    assert persisted_text.content == serialized_parts
    assert persisted_parts.content.encode() == persisted_text.content.encode()
    assert persisted_parts.content_format == MessageContentFormat.PARTS
    assert persisted_text.content_format == MessageContentFormat.TEXT

    assert isinstance(saved_parts.content, list)
    assert saved_parts.content == parts
    assert saved_parts.assembled_attachment_part_count == 0
    assert isinstance(saved_parts.content[0], VoiceTextPart)
    assert isinstance(saved_parts.content[1], TextPart)
    assert saved_text.content == serialized_parts
    assert isinstance(saved_text.content, str)

    response_parts = MessageResponse.model_validate(persisted_parts)
    response_text = MessageResponse.model_validate(persisted_text)
    assert response_parts.content == [part.model_dump(mode="json") for part in parts]
    assert isinstance(response_parts.content, list)
    assert response_text.content == serialized_parts
    assert isinstance(response_text.content, str)

    parsed_parts, parsed_text = parse_db_messages_to_internal([persisted_parts, persisted_text])
    assert parsed_parts.content == parts
    assert parsed_parts.assembled_attachment_part_count == 0
    assert isinstance(parsed_parts.content, list)
    assert isinstance(parsed_parts.content[0], VoiceTextPart)
    assert isinstance(parsed_parts.content[1], TextPart)
    assert parsed_text.content == serialized_parts
    assert isinstance(parsed_text.content, str)
    assert persisted_parts.content == serialized_parts
    assert persisted_text.content == serialized_parts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("execution_status", "content", "expected_status"),
    [
        ("succeeded", "{}", "succeeded"),
        ("failed", "{}", "failed"),
        ("execution_unknown", "{}", "execution_unknown"),
        (None, "{}", "succeeded"),
        (None, json.dumps({"status": "failed"}), "failed"),
        (None, json.dumps({"status": "execution_unknown"}), "execution_unknown"),
    ],
)
async def test_save_message_round_trips_tool_execution_status(
    db_session: AsyncSession,
    execution_status: str | None,
    content: str,
    expected_status: str,
):
    saved_tool = await save_message(
        db_session,
        TEST_SESSION_ID,
        TEST_UID,
        MessageRole.TOOL,
        MessageType.TOOL_RESULT,
        InternalMessage(
            role=MessageRole.TOOL,
            tool_call_id="round-trip-tool-call",
            content=content,
            tool_execution_status=execution_status,
        ),
        1,
    )
    saved_next = await save_message(
        db_session,
        TEST_SESSION_ID,
        TEST_UID,
        MessageRole.ASSISTANT,
        MessageType.TEXT,
        InternalMessage(role=MessageRole.ASSISTANT, content="next message"),
        1,
    )

    db_session.expunge_all()
    persisted_tool = await db_session.get(Message, saved_tool.id)
    persisted_next = await db_session.get(Message, saved_next.id)

    assert persisted_tool is not None
    assert persisted_next is not None
    parsed_tool, parsed_next = parse_db_messages_to_internal([persisted_tool, persisted_next])

    assert parsed_tool.id == saved_tool.id
    assert parsed_tool.role == MessageRole.TOOL
    assert parsed_tool.tool_call_id == "round-trip-tool-call"
    assert parsed_tool.content == content
    assert parsed_tool.tool_execution_status == execution_status
    assert get_tool_execution_status(parsed_tool) == expected_status

    assert parsed_next.role == MessageRole.ASSISTANT
    assert parsed_next.content == "next message"
    assert parsed_next.tool_execution_status is None

    if execution_status is None:
        assert "tool_execution_status" not in json.loads(persisted_tool.content)


@pytest.mark.asyncio
async def test_save_message_persists_reasoning_content():
    async with AsyncSessionLocal() as db:
        saved = await save_message(
            db,
            TEST_SESSION_ID,
            TEST_UID,
            MessageRole.ASSISTANT,
            MessageType.TEXT,
            InternalMessage(role=MessageRole.ASSISTANT, content="answer", reasoning_content="thinking"),
            1,
        )
        persisted = await db.get(Message, saved.id)

    assert saved.reasoning_content == "thinking"
    assert persisted is not None
    assert persisted.reasoning_content == "thinking"
    assert MessageResponse.model_validate(persisted).reasoning_content == "thinking"


@pytest.mark.asyncio
async def test_save_message_persists_explicit_created_at():
    created_at = datetime(2026, 7, 21, 6, 0, tzinfo=UTC)

    async with AsyncSessionLocal() as db:
        saved = await save_message(
            db,
            TEST_SESSION_ID,
            TEST_UID,
            MessageRole.ASSISTANT,
            MessageType.TEXT,
            InternalMessage(role=MessageRole.ASSISTANT, content="reply"),
            1,
            created_at=created_at,
        )
        persisted = await db.get(Message, saved.id)

    assert persisted is not None
    assert persisted.created_at.replace(tzinfo=created_at.tzinfo) == created_at


@pytest.mark.asyncio
@pytest.mark.parametrize("tz_offset", [8, 0, -5])
async def test_save_message_timestamp_matches_reloaded_history(monkeypatch, tz_offset):
    monkeypatch.setenv("LOG_TZ_OFFSET", str(tz_offset))
    app_timezone = timezone(timedelta(hours=tz_offset))

    async with AsyncSessionLocal() as db:
        saved = await save_message(
            db,
            TEST_SESSION_ID,
            TEST_UID,
            MessageRole.ASSISTANT,
            MessageType.TEXT,
            InternalMessage(role=MessageRole.ASSISTANT, content="reply"),
            1,
        )

    async with AsyncSessionLocal() as db:
        persisted = await db.get(Message, saved.id)
        assert persisted is not None and persisted.created_at.tzinfo is None
        (parsed,) = parse_db_messages_to_internal([persisted])
        expected_timestamp = persisted.created_at.replace(tzinfo=app_timezone).timestamp()
        assert saved.created_at == parsed.created_at == expected_timestamp
        assert MessageResponse.model_validate(persisted).created_at == expected_timestamp

        work = SessionReplyWorkItem(
            uid=TEST_UID,
            session_id=TEST_SESSION_ID,
            profile_id=1,
            sequence_no=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id=str(persisted.id),
            dedupe_key=f"timestamp-projection:{persisted.id}",
        )
        response = _response_from_persisted_message(work, persisted)
        assert response["choices"][0]["created_at"] == expected_timestamp
        repeated_response = _response_from_persisted_message(work, persisted)
        assert repeated_response["choices"][0]["created_at"] == expected_timestamp


@pytest.mark.asyncio
@pytest.mark.parametrize("tz_offset", [8, 0, -5])
@pytest.mark.parametrize(
    ("role", "message_type", "content", "reasoning_content"),
    [
        (MessageRole.USER, MessageType.TEXT, "historical question", None),
        (MessageRole.ASSISTANT, MessageType.TEXT, "historical answer", "historical reasoning"),
        (
            MessageRole.ASSISTANT,
            MessageType.TOOL_CALL,
            {"content": "checking", "tool_calls": [{"id": "call-1", "name": "lookup", "arguments": {"query": "status"}}]},
            None,
        ),
        (
            MessageRole.TOOL,
            MessageType.TOOL_RESULT,
            {"tool_call_id": "call-1", "content": "tool output", "tool_execution_status": "succeeded"},
            None,
        ),
        (
            MessageRole.USER,
            MessageType.BACKGROUND_TASK_RESULT,
            {"type": "background_tool_result", "task": {"id": 1, "status": "succeeded", "result": "done"}},
            None,
        ),
        (
            MessageRole.USER,
            MessageType.BACKGROUND_TASK_RESULT,
            {
                "type": "background_tool_result",
                "ui_only": True,
                "task_id": 1,
                "instruction": "Resume work",
                "task": {"result": "done"},
            },
            None,
        ),
        (MessageRole.USER, MessageType.SCHEDULED_TASK_TRIGGER, "run scheduled check", None),
        (MessageRole.ERR, MessageType.TEXT, "reply failed", None),
    ],
    ids=["user", "assistant-reasoning", "tool-call", "tool-result", "background-result", "external-resume", "scheduled", "error"],
)
async def test_history_reparse_preserves_timestamp_and_reuses_checkpoint_message(monkeypatch, tz_offset, role, message_type, content, reasoning_content):
    monkeypatch.setenv("LOG_TZ_OFFSET", str(tz_offset))
    app_timezone = timezone(timedelta(hours=tz_offset))
    historical_time = datetime(2024, 1, 15, 12, 34, 56, 123456, tzinfo=app_timezone)
    historical_timestamp = historical_time.timestamp()
    stored_content = content
    if isinstance(content, dict):
        stored_content = json.dumps(content, ensure_ascii=False)

    async with AsyncSessionLocal() as db:
        message = Message(
            session_id=TEST_SESSION_ID,
            uid=TEST_UID,
            profile_id=1,
            role=role,
            type=message_type,
            content=stored_content,
            reasoning_content=reasoning_content,
            created_at=historical_time,
            is_processed=True,
        )
        db.add(message)
        await db.flush()
        message_id = message.id
        await db.commit()

    async with AsyncSessionLocal() as db:
        persisted = await db.get(Message, message_id)
        assert persisted is not None
        stored_time = persisted.created_at
        assert stored_time.tzinfo is None
        assert stored_time.replace(tzinfo=app_timezone) == historical_time
        assert historical_timestamp < datetime.now(UTC).timestamp() - 86400

        first_parse = parse_db_messages_to_internal([persisted])
        second_parse = parse_db_messages_to_internal([persisted])
        assert len(first_parse) == len(second_parse) == 1
        first, second = first_parse[0], second_parse[0]
        assert first.id == message_id
        assert first.created_at == second.created_at == historical_timestamp
        assert first.model_dump() == second.model_dump()
        await db.refresh(persisted)
        assert persisted.content == stored_content
        assert persisted.created_at == stored_time
        assert persisted.reasoning_content == reasoning_content

        work_ids = []
        for index in (1, 2):
            work, created = await session_reply_work_item_crud.enqueue(
                db,
                uid=TEST_UID,
                session_id=TEST_SESSION_ID,
                profile_id=1,
                work_type=SessionReplyWorkType.FOREGROUND_REPLY,
                source_type=SessionReplySourceType.USER_MESSAGE,
                source_id=message_id,
                dedupe_key=f"history-reparse:{index}",
                work_category=SessionReplyWorkCategory.FOREGROUND,
                commit=False,
            )
            assert created and work.id is not None
            work_ids.append(work.id)
        assert work_ids[0] != work_ids[1]

        checkpoints = [{"messages": [parsed.model_dump(mode="json", exclude_none=True)]} for parsed in (first, second)]
        for work_id, checkpoint in zip(work_ids, checkpoints, strict=True):
            await session_reply_work_item_crud.save_checkpoint(db, work_id, checkpoint)
        await db.commit()

    async with AsyncSessionLocal() as db:
        for work_id, checkpoint in zip(work_ids, checkpoints, strict=True):
            assert await session_reply_work_item_crud.get_checkpoint(db, work_id) == checkpoint

        snapshot_ids = (await db.scalars(select(SessionReplyCheckpointMessage.id))).all()
        assert len(snapshot_ids) == 1
        references = (
            await db.execute(
                select(
                    SessionReplyCheckpointMessageReference.work_id,
                    SessionReplyCheckpointMessageReference.kind,
                    SessionReplyCheckpointMessageReference.message_id,
                )
            )
        ).all()
        assert {(row.work_id, row.kind, row.message_id) for row in references} == {(work_id, "checkpoint", snapshot_ids[0]) for work_id in work_ids}
        assert len(references) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("input_count", [1, 2])
@pytest.mark.parametrize("tz_offset", [8, -5])
async def test_foreground_and_resume_preserve_last_input_timestamp(monkeypatch, input_count, tz_offset):
    monkeypatch.setenv("LOG_TZ_OFFSET", str(tz_offset))
    historical_time = datetime(2024, 1, 15, 12, 34, 56, 123456, tzinfo=timezone(timedelta(hours=tz_offset)))
    contents = [f"input-{index + 1}" for index in range(input_count)]
    message_ids = []
    work_ids = []
    worker_id = "timestamp-worker"

    async with AsyncSessionLocal() as db:
        for index, content in enumerate(contents):
            message = Message(
                session_id=TEST_SESSION_ID,
                uid=TEST_UID,
                profile_id=1,
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content=content,
                created_at=historical_time + timedelta(minutes=index),
                is_processed=False,
            )
            db.add(message)
            await db.flush()
            assert message.id is not None
            message_ids.append(message.id)
            work, created = await session_reply_work_item_crud.enqueue(
                db,
                uid=TEST_UID,
                session_id=TEST_SESSION_ID,
                profile_id=1,
                work_type=SessionReplyWorkType.FOREGROUND_REPLY,
                source_type=SessionReplySourceType.USER_MESSAGE,
                source_id=message.id,
                dedupe_key=f"foreground-timestamp:{message.id}",
                work_category=SessionReplyWorkCategory.FOREGROUND,
                commit=False,
            )
            assert created and work.id is not None
            work_ids.append(work.id)
        await db.commit()

    captured = []

    async def capture_dispatch(_db, **kwargs):
        captured.append(kwargs["initial_message"])
        return {"skip_reply": True}

    monkeypatch.setattr(executor_replies_module, "_dispatch_interactive_work", capture_dispatch)
    async with AsyncSessionLocal() as db:
        work = await session_reply_work_item_crud.claim_next(db, worker_id=worker_id, lease_seconds=300)
        assert work is not None and work.id == work_ids[0] and work.locked_by == worker_id
        await executor_replies_module._execute_foreground(db, work, worker_id)
        assert work.input_message_ids == message_ids
        initial = captured[0]
        expected_timestamp = (historical_time + timedelta(minutes=input_count - 1)).timestamp()
        assert (initial.id, initial.content, initial.created_at) == (message_ids[-1], "\n".join(contents), expected_timestamp)

        messages = list((await db.scalars(select(Message).where(Message.session_id == TEST_SESSION_ID, Message.uid == TEST_UID).order_by(Message.id))).all())
        assert [message.id for message in messages] == message_ids
        assert [message.content for message in messages] == contents
        assert all(message.is_processed for message in messages)
        history = parse_db_messages_to_internal(messages)
        assert len(history) == input_count
        assert initial.created_at == history[-1].created_at

        checkpoint = {"messages": [initial.model_dump(mode="json", exclude_none=True)]}
        assert await session_reply_work_item_crud.update_claimed(db, work_id=work.id, worker_id=worker_id, values={}, checkpoint=checkpoint)
        await executor_replies_module._execute_external_resume(db, work, worker_id)
        resumed = captured[1]
        assert (resumed.id, resumed.content, resumed.created_at) == (message_ids[-1], contents[-1], expected_timestamp)


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", ["commit", "rollback", "close"])
async def test_session_finishes_database_cleanup_before_propagating_cancellation(monkeypatch, method_name):
    started = asyncio.Event()
    release = asyncio.Event()
    completed = asyncio.Event()

    async def delayed_operation(_session):
        started.set()
        await release.wait()
        completed.set()

    monkeypatch.setattr(AsyncSession, method_name, delayed_operation)
    session = CancellationSafeAsyncSession()
    operation = asyncio.create_task(getattr(session, method_name)())
    await started.wait()

    operation.cancel()
    await asyncio.sleep(0)

    assert not operation.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await operation
    assert completed.is_set()
