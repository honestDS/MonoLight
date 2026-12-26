import pytest
from sqlmodel import select

from app.core.constants import (
    ERR_LLM_OUTPUT_LIMIT_REACHED,
    ERR_LLM_RESPONSE_INCOMPLETE,
    ERR_LLM_RESPONSE_REFUSED,
    MANAGE_TODO_TOOL_NAME,
)
from app.core.i18n import t
from app.core.session_reply_queue.consumer import SessionReplyConsumer
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.message import InternalMessage, MessageRole, MessageType
from app.models.message_platform_outbox import MessagePlatformOutboxDelivery
from app.models.provider_usage import ProviderUsageType
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplySourceType, SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from tests.integration.chat.test_chat_output_limit_workflow import (
    MODEL_ID,
    SESSION_ID,
    UID,
    USAGE,
    WORKER_ID,
    _history,
    _patch_database,
    _patch_model,
    _reply,
    _seed_work,
    _send_outbox,
    _snapshot,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "source", "correction"),
    [
        ("audit", "http", False),
        ("audit", "weixin-openclaw", True),
        ("background", "weixin-openclaw", False),
        ("background", "http", True),
    ],
)
@pytest.mark.parametrize("partial", [False, True], ids=["empty", "partial"])
@pytest.mark.parametrize(
    ("reason", "error_key"),
    [
        ("length", ERR_LLM_OUTPUT_LIMIT_REACHED),
        ("content_filter", ERR_LLM_RESPONSE_REFUSED),
        ("incomplete", ERR_LLM_RESPONSE_INCOMPLETE),
    ],
)
async def test_auxiliary_response_error_workflow(database_factory, monkeypatch, kind, source, correction, partial, reason, error_key) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        refusal = "Provider refused" if partial and reason == "content_filter" else None
        replies = [_reply("tool_calls", tool=MANAGE_TODO_TOOL_NAME, arguments='{"operation":"write","todos":[]}')] if correction else []
        replies.append(
            _reply(
                reason,
                content="Partial answer" if partial else None,
                reasoning="Partial reasoning" if partial else None,
                refusal=refusal,
                tool=MANAGE_TODO_TOOL_NAME if partial else None,
                arguments='{"operation":"write","todos":[]}',
            )
        )
        calls = _patch_model(monkeypatch, replies)
        work_id = await _seed_work(factory, source=source, stream=False, goal_mode=False)
        main_metadata = {"total_input_tokens": 1000, "total_cached_tokens": 250, "total_output_tokens": 200}
        task_id = None
        async with factory() as db:
            work = await db.get(SessionReplyWorkItem, work_id)
            session = await db.get(ChatSession, SESSION_ID)
            assert work is not None and session is not None
            session.llm_request_metadata = main_metadata
            if kind == "audit":
                work.execution_state = {**work.execution_state, "audit_decision_response": True}
            if kind == "background":
                task = BackgroundTask(
                    uid=UID,
                    session_id=SESSION_ID,
                    profile_id=work.profile_id,
                    tool_call_id="background-call",
                    tool_name="background-tool",
                    status=BackgroundTaskStatus.SUCCEEDED,
                    reply_status=BackgroundTaskReplyStatus.RUNNING,
                    result={"status": "succeeded"},
                    extra={"request_context": [InternalMessage(id=work.input_message_ids[0], role=MessageRole.USER, content="Answer the question").model_dump(mode="json", exclude_none=True)]},
                )
                db.add(task)
                await db.flush()
                task_id = task.id
                work.work_type = SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY
                work.source_type = SessionReplySourceType.BACKGROUND_TASK
                work.source_id = str(task_id)
            await db.commit()

        consumer = SessionReplyConsumer()
        await consumer._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        work = snapshot["work"]
        errors = [message for message in snapshot["messages"] if message.role == MessageRole.ERR]
        partials = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT]
        request_count = 1 + int(correction)
        assert calls == [(MODEL_ID, 40960)] * request_count
        assert work.status == SessionReplyWorkStatus.FAILED
        assert len(errors) == 1
        error = errors[0]
        assert work.result_message_id == error.id
        assert error.content == t(error_key)
        assert len(partials) == int(partial)
        safe_content = (refusal or "") if reason == "content_filter" else "Partial answer"
        if partial:
            assert partials[0].type == MessageType.TEXT
            assert partials[0].content == safe_content
            assert partials[0].reasoning_content == "Partial reasoning"
            assert partials[0].provider_metadata is None
            assert partials[0].dedupe_key and partials[0].dedupe_key != error.dedupe_key
        assert snapshot["todo"] is None
        assert not any(message.type in {MessageType.TOOL_CALL, MessageType.TOOL_RESULT} for message in snapshot["messages"])
        purpose = ProviderUsageType.AUDIT_AUXILIARY if kind == "audit" else ProviderUsageType.BACKGROUND_SUMMARY
        usage = snapshot["usage"]
        assert len(usage) == request_count
        assert all(item.type == purpose and item.model_id == MODEL_ID for item in usage)
        assert sum(item.input_tokens for item in usage) == USAGE["prompt_tokens"] * request_count
        assert sum(item.output_tokens for item in usage) == USAGE["completion_tokens"] * request_count
        assert snapshot["session"].llm_request_metadata == main_metadata
        if task_id is not None:
            async with factory() as db:
                task = (await db.execute(select(BackgroundTask).where(BackgroundTask.id == task_id))).scalar_one()
                assert task.status == BackgroundTaskStatus.SUCCEEDED
                assert task.reply_status == BackgroundTaskReplyStatus.FAILED

        history = await _history(factory)
        assert [(item["id"], item["content"]) for item in history if item["role"] == "err"] == [(error.id, error.content)]
        assert [(item["content"], item["reasoning_content"]) for item in history if item["role"] == "assistant"] == [(safe_content, "Partial reasoning")] * int(partial)
        if source == "http":
            delivered = [item for item in snapshot["notifications"] if item.event.get("type") == "proactive_reply_error"]
            assert len(delivered) == 1
            assert delivered[0].event["message_id"] == error.id
            assert delivered[0].event["content"] == error.content
            assert snapshot["outbox"] == []
        if source == "weixin-openclaw":
            primary_errors = [item for item in snapshot["outbox"] if item.delivery == MessagePlatformOutboxDelivery.PRIMARY and item.event.get("type") == "proactive_reply_error"]
            assert len(primary_errors) == 1
            event = primary_errors[0].event
            assert event["type"] == "proactive_reply_error"
            assert event["message_id"] == error.id
            assert event["content"] == error.content
            await _send_outbox(monkeypatch, factory, error.id, error.content)

        outbox_before_repeat = snapshot["outbox"]
        if source == "weixin-openclaw":
            outbox_before_repeat = (await _snapshot(factory, work_id))["outbox"]
        await consumer._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        repeated = await _snapshot(factory, work_id)
        assert calls == [(MODEL_ID, 40960)] * request_count
        assert [item.id for item in repeated["messages"]] == [item.id for item in snapshot["messages"]]
        if source == "http":
            assert [item.id for item in repeated["outbox"]] == [item.id for item in outbox_before_repeat]
        if source == "weixin-openclaw":
            assert [item.id for item in repeated["outbox"] if item.delivery == MessagePlatformOutboxDelivery.PRIMARY] == [item.id for item in outbox_before_repeat if item.delivery == MessagePlatformOutboxDelivery.PRIMARY]
            assert [item.id for item in repeated["outbox"] if item.delivery == MessagePlatformOutboxDelivery.AUXILIARY] == [item.id for item in outbox_before_repeat if item.delivery == MessagePlatformOutboxDelivery.AUXILIARY]
        assert [item.id for item in repeated["notifications"]] == [item.id for item in snapshot["notifications"]]
        assert [item.provider_request_id for item in repeated["usage"]] == [item.provider_request_id for item in usage]
        assert repeated["session"].llm_request_metadata == main_metadata
