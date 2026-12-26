import asyncio
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from loguru import logger
from sqlalchemy import update
from sqlmodel import select

from app.adapters.weixin_openclaw import WeixinOpenClawAdapter
from app.api.v1.chat import router
from app.core.constants import (
    END_SESSION_TOOL_NAME,
    ERR_LLM_CONNECTION_FAILED,
    ERR_LLM_OUTPUT_LIMIT_REACHED,
    ERR_LLM_RESPONSE_INCOMPLETE,
    ERR_LLM_RESPONSE_REFUSED,
    MANAGE_TODO_TOOL_NAME,
)
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.system.setting import system_setting_crud
from app.core.exceptions import LLMException
from app.core.i18n import t
from app.core.message_platforms.manager import MessagePlatformPollingManager
from app.core.message_platforms.weixin_openclaw import WeixinOpenClawPlatformHandler
from app.core.security import get_current_user
from app.core.session_reply_queue.consumer import SessionReplyConsumer
from app.core.session_reply_queue.manager import SessionReplyQueueManager
from app.models.channel import ModelChannel
from app.models.message import Message, MessageRole, MessageType
from app.models.message_platform import MessagePlatform, MessagePlatformStatus, MessagePlatformType
from app.models.message_platform_outbox import MessagePlatformOutbox, MessagePlatformOutboxDelivery, MessagePlatformOutboxStatus
from app.models.profile import Profile
from app.models.provider_usage import ProviderUsageDetail, ProviderUsageType
from app.models.session import ChatSession
from app.models.session_event import SessionEvent
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import SessionReplySourceType, SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from app.models.session_todo import SessionTodoPlan
from app.models.system_setting import SystemRuntimeSettings
from app.models.user import User
from app.providers.database import get_db
from app.transformers.openai import OpenAIChatCompletionsTransformer, OpenAIResponsesTransformer

UID = "output-limit-user"
SESSION_ID = "output-limit-session"
WORKER_ID = "output-limit-worker"
MODEL_ID = "primary-model"
CUSTOM_ERROR = "Please retry later."
USAGE = {"prompt_tokens": 133570, "completion_tokens": 40956, "total_tokens": 174526}


def _patch_database(monkeypatch, factory) -> None:
    for module in (
        "app.core.session_reply_queue.consumer",
        "app.core.session_reply_queue.executor_lifecycle",
        "app.core.session_reply_queue.executor_interactive",
        "app.core.session_reply_queue.executor_metadata",
        "app.core.dispatchers.dispatcher",
        "app.core.crud.channel.cursor",
        "app.core.utils.llm_request_policy",
        "app.core.message_platforms.notifier",
        "app.core.session.notifier",
        "app.core.message_platforms.manager",
        "app.core.message_platforms.weixin_openclaw",
        "app.providers.database",
    ):
        monkeypatch.setattr(f"{module}.AsyncSessionLocal", factory)
    monkeypatch.setattr(ModelChannel, "get_decrypted_api_key", lambda _channel: "test-api-key")


def _profile_configs() -> dict[str, Any]:
    return {
        "channel": {
            "chat_channel": {
                "chat_timeout": 60,
                "rules": [
                    {"channel_id": 1, "model_id": MODEL_ID, "priority": 1, "weight": 1},
                    {"channel_id": 1, "model_id": "fallback-model", "priority": 2, "weight": 1},
                ],
            }
        },
        "security": {"audit_threshold": 0},
        "tool": {"enabled_tools": []},
        "other": {"context_summary_threshold_percent": 90},
        "memory": {"enabled": False, "precheck_enabled": False},
    }


def _channel(protocol: str = "OPENAI") -> ModelChannel:
    entries = []
    for model_id in (MODEL_ID, "fallback-model"):
        entries.append(
            {
                "model_id": model_id,
                "usage": "CHAT",
                "protocol": protocol,
                "context_window_k": 256,
                "max_tokens": 40960,
                "temperature": 0,
                "top_p": 1,
            }
        )
    return ModelChannel(id=1, name="output-limit-channel", api_key="enc:v1:test-key", base_url="https://llm.invalid", model_ids=entries)


async def _seed_work(factory, *, source: str, stream: bool, goal_mode: bool, protocol: str = "OPENAI") -> int:
    async with factory() as db:
        db.add_all([User(uid=UID, username="output-limit-user"), _channel(protocol)])
        await db.flush()
        profile = Profile(id=1, uid=UID, name="Output limit profile", configs=_profile_configs())
        db.add(profile)
        await db.flush()
        platform_id = None
        platform_user_id = None
        if source == "weixin-openclaw":
            platform = MessagePlatform(
                name="Output limit platform",
                platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                status=MessagePlatformStatus.CONNECTED,
                is_enabled=True,
                uid=UID,
                profile_id=profile.id,
                state={"context_tokens": {"external-user": "context-token"}},
            )
            db.add(platform)
            await db.flush()
            platform_id = platform.id
            platform_user_id = "external-user"
            # Seed the legacy plaintext test token without accessing deployment secrets.
            await db.execute(update(MessagePlatform.__table__).where(MessagePlatform.id == platform_id).values(config={"token": "test-platform-token"}))
        session = ChatSession(
            session_id=SESSION_ID,
            uid=UID,
            profile_id=profile.id,
            source=source,
            message_platform_id=platform_id,
            message_platform_user_id=platform_user_id,
            stream_llm_request=stream,
            goal_mode=goal_mode,
            enable_markdown=True,
        )
        db.add(session)
        await db.flush()
        message = Message(session_id=SESSION_ID, uid=UID, profile_id=profile.id, role=MessageRole.USER, content="Answer the question", is_processed=True)
        db.add(message)
        await db.flush()
        work, created = await session_reply_work_item_crud.enqueue(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=profile.id,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id=message.id,
            dedupe_key="output-limit-work",
            commit=False,
        )
        assert created
        work.input_message_ids = [message.id]
        work.execution_state = {
            **work.execution_state,
            "stream_requested": stream,
            "context_summary_events_requested": False,
            "show_tool_calls": True,
            "expose_tool_call_content": True,
            "message_source": source,
            "request_ids": ["output-limit-request"],
        }
        await db.commit()
        claimed = await session_reply_work_item_crud.claim_next(db, worker_id=WORKER_ID, lease_seconds=300)
        assert claimed is not None
        assert claimed.id == work.id
        return claimed.id


def _reply(
    reason: str,
    *,
    content: str | None = None,
    reasoning: str | None = None,
    tool: str | None = None,
    arguments: str = "{}",
    refusal: str | None = None,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content, "reasoning_content": reasoning, "refusal": refusal, "provider_execution_state": "private"}
    if tool is not None:
        message["tool_calls"] = [{"id": "truncated-call", "type": "function", "function": {"name": tool, "arguments": arguments}}]
    return {"id": "provider-response", "model": MODEL_ID, "choices": [{"index": 0, "message": message, "finish_reason": reason}], "usage": usage or dict(USAGE)}


def _patch_model(monkeypatch, replies: list[dict[str, Any]]) -> list[tuple[str, int]]:
    calls: list[tuple[str, int]] = []
    responses = iter(replies)

    async def post_json(_self, *, payload, **_kwargs):
        calls.append((payload["model"], payload["max_tokens"]))
        return next(responses)

    async def stream_sse_json(_self, *, payload, normalize_event, **_kwargs):
        calls.append((payload["model"], payload["max_tokens"]))
        response = next(responses)
        choice = response["choices"][0]
        message = choice["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        refusal = message.get("refusal") or ""
        first_delta: dict[str, Any] = {"role": "assistant", "provider_execution_state": "private"}
        second_delta: dict[str, Any] = {}
        if content:
            first_delta["content"] = content[:1]
            second_delta["content"] = content[1:]
        if reasoning:
            first_delta["reasoning_content"] = reasoning[:1]
            second_delta["reasoning_content"] = reasoning[1:]
        if refusal:
            first_delta["refusal"] = refusal[:1]
            second_delta["refusal"] = refusal[1:]
        for call in message.get("tool_calls", []):
            function = call["function"]
            arguments = function["arguments"]
            first_delta["tool_calls"] = [{"index": 0, "id": call["id"], "type": "function", "function": {"name": function["name"], "arguments": arguments[:1]}}]
            second_delta["tool_calls"] = [{"index": 0, "function": {"arguments": arguments[1:]}}]
        chunks = [
            {"model": MODEL_ID, "choices": [{"index": 0, "delta": first_delta, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": second_delta, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
            {"choices": [], "usage": response["usage"]},
        ]
        for chunk in chunks:
            normalized, _has_payload = normalize_event(chunk)
            if normalized is not None:
                yield normalized

    monkeypatch.setattr(OpenAIChatCompletionsTransformer, "_post_json", post_json)
    monkeypatch.setattr(OpenAIChatCompletionsTransformer, "_stream_sse_json", stream_sse_json)
    return calls


def _responses_reply(reason: str, *, content: str | None, refusal: str | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    reasoning = "Partial reasoning"
    output: list[dict[str, Any]] = [{"type": "reasoning", "id": "reasoning-1", "summary": [{"type": "summary_text", "text": reasoning}]}]
    parts = []
    events = [{"type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0, "delta": reasoning}]
    if content:
        parts.append({"type": "output_text", "text": content, "annotations": []})
        events.append({"type": "response.output_text.delta", "output_index": 1, "content_index": 0, "delta": content})
    if refusal:
        parts.append({"type": "refusal", "refusal": refusal})
        events.append({"type": "response.refusal.delta", "output_index": 1, "content_index": len(parts) - 1, "delta": refusal})
    output.append({"type": "message", "id": "message-1", "role": "assistant", "status": "incomplete", "content": parts})
    response = {
        "id": "response-1",
        "model": MODEL_ID,
        "status": "incomplete",
        "incomplete_details": {"reason": reason},
        "output": output,
        "usage": {"input_tokens": 133570, "output_tokens": 40956, "total_tokens": 174526},
    }
    events.append({"type": "response.incomplete", "response": response})
    return response, events


def _patch_responses(monkeypatch, response: dict[str, Any], events: list[dict[str, Any]]) -> list[tuple[str, int]]:
    calls: list[tuple[str, int]] = []

    async def post_json(_self, *, payload, **_kwargs):
        calls.append((payload["model"], payload["max_output_tokens"]))
        return response

    async def stream_sse_json(_self, *, payload, normalize_event, **_kwargs):
        calls.append((payload["model"], payload["max_output_tokens"]))
        for event in events:
            normalized, _has_payload = normalize_event(event)
            if normalized is not None:
                yield normalized

    monkeypatch.setattr(OpenAIResponsesTransformer, "_post_json", post_json)
    monkeypatch.setattr(OpenAIResponsesTransformer, "_stream_sse_json", stream_sse_json)
    return calls


async def _snapshot(factory, work_id: int) -> dict[str, Any]:
    async with factory() as db:
        work = await db.get(SessionReplyWorkItem, work_id)
        session = await db.get(ChatSession, SESSION_ID)
        messages = list((await db.execute(select(Message).where(Message.session_id == SESSION_ID).order_by(Message.id))).scalars().all())
        usage = list((await db.execute(select(ProviderUsageDetail).where(ProviderUsageDetail.work_id == work_id))).scalars().all())
        events = list((await db.execute(select(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id == work_id).order_by(SessionReplyStreamEvent.sequence_no))).scalars().all())
        outbox = list((await db.execute(select(MessagePlatformOutbox).where(MessagePlatformOutbox.session_id == SESSION_ID))).scalars().all())
        notifications = list((await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all())
        todo = await db.get(SessionTodoPlan, SESSION_ID)
    assert work is not None
    assert session is not None
    return {"work": work, "session": session, "messages": messages, "usage": usage, "events": events, "outbox": outbox, "notifications": notifications, "todo": todo}


def _app(factory) -> FastAPI:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")

    async def override_db():
        async with factory() as db:
            yield db

    def override_user():
        return SimpleNamespace(uid=UID, is_superuser=False)

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = override_user
    return app


async def _history(factory) -> list[dict[str, Any]]:
    app = _app(factory)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/chat/sessions/history", params={"session_id": SESSION_ID})
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 200
    return body["data"]


async def _send_outbox(monkeypatch, factory, error_id: int, expected_text: str, *, allow_retraction: bool = False) -> None:
    payloads: list[dict[str, Any]] = []

    async def capture_send(_self, method: str, endpoint: str, **kwargs):
        assert method == "POST"
        assert endpoint == "ilink/bot/sendmessage"
        payloads.append(kwargs["payload"])
        return {"ret": 0}

    monkeypatch.setattr(WeixinOpenClawAdapter, "request_json", capture_send)
    manager = MessagePlatformPollingManager((WeixinOpenClawPlatformHandler(),))
    async with factory() as db:
        pending = list((await db.execute(select(MessagePlatformOutbox).where(MessagePlatformOutbox.session_id == SESSION_ID))).scalars().all())
    primary = [item for item in pending if item.delivery == MessagePlatformOutboxDelivery.PRIMARY]
    auxiliary = [item for item in pending if item.delivery == MessagePlatformOutboxDelivery.AUXILIARY]
    primary_events = [item for item in primary if item.event.get("type") in {"proactive_reply_error", "response_retracted"}]
    errors = [item for item in primary_events if item.event.get("type") == "proactive_reply_error"]
    retractions = [item for item in primary_events if item.event.get("type") == "response_retracted"]
    assert len(errors) == 1
    assert len(primary) == len(primary_events) == len(errors) + len(retractions)
    assert allow_retraction or not retractions
    assert all(item.status == MessagePlatformOutboxStatus.PENDING and item.attempt_count == 0 for item in primary_events)
    assert await manager.process_outbox_batch(item_ids={item.id for item in primary_events}) == len(primary_events)
    assert len(payloads) == 1
    message = payloads[0]["msg"]
    assert message["to_user_id"] == "external-user"
    assert message["context_token"] == "context-token"
    assert message["item_list"] == [{"type": 1, "text_item": {"text": expected_text}}]
    async with factory() as db:
        items = list((await db.execute(select(MessagePlatformOutbox).where(MessagePlatformOutbox.session_id == SESSION_ID))).scalars().all())
    primary_after = [item for item in items if item.delivery == MessagePlatformOutboxDelivery.PRIMARY]
    auxiliary_after = [item for item in items if item.delivery == MessagePlatformOutboxDelivery.AUXILIARY]
    assert {item.id for item in primary_after} == {item.id for item in primary}
    assert all(item.status == MessagePlatformOutboxStatus.SENT and item.attempt_count == 1 for item in primary_after)
    assert {item.id: (item.event, item.status, item.attempt_count) for item in auxiliary_after} == {item.id: (item.event, item.status, item.attempt_count) for item in auxiliary}
    assert next(item for item in primary_after if item.id == errors[0].id).event["message_id"] == error_id


def _assert_repeated_outbox_ids(original: list[MessagePlatformOutbox], repeated: list[MessagePlatformOutbox]) -> None:
    for delivery in (MessagePlatformOutboxDelivery.PRIMARY, MessagePlatformOutboxDelivery.AUXILIARY):
        original_items = {}
        for item in original:
            if item.delivery == delivery:
                original_items[item.id] = (item.event, item.status, item.attempt_count)
        repeated_items = {}
        for item in repeated:
            if item.delivery == delivery:
                repeated_items[item.id] = (item.event, item.status, item.attempt_count)
        assert repeated_items == original_items


def _assert_usage(snapshot, expected_requests: int) -> None:
    usage = snapshot["usage"]
    assert len(usage) == expected_requests
    assert all(item.type == ProviderUsageType.MAIN_DIALOGUE for item in usage)
    assert all(item.model_id == MODEL_ID for item in usage)
    assert sum(item.input_tokens for item in usage) == 133570 * expected_requests
    assert sum(item.output_tokens for item in usage) == 40956 * expected_requests
    metadata = snapshot["session"].llm_request_metadata
    assert metadata["total_input_tokens"] == 133570 * expected_requests
    assert metadata["total_output_tokens"] == 40956 * expected_requests


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize("source", ["http", "weixin-openclaw"])
@pytest.mark.parametrize(
    ("reason", "content", "reasoning", "tool", "arguments", "refusal", "expected_reason", "error_key"),
    [
        pytest.param("length", None, "Partial reasoning", None, "{}", None, "length", ERR_LLM_OUTPUT_LIMIT_REACHED, id="length-reasoning-only"),
        pytest.param("max_tokens", "Partial answer", "Partial reasoning", END_SESSION_TOOL_NAME, '{"skip_reply":true}', None, "length", ERR_LLM_OUTPUT_LIMIT_REACHED, id="length-end-session"),
        pytest.param("max_output_tokens", None, None, None, "{}", None, "length", ERR_LLM_OUTPUT_LIMIT_REACHED, id="length-empty"),
        pytest.param("length", "Partial answer", "Partial reasoning", MANAGE_TODO_TOOL_NAME, '{"operation":"write","todos":[]}', None, "length", ERR_LLM_OUTPUT_LIMIT_REACHED, id="length-todo"),
        pytest.param("content_filter", None, "Partial reasoning", None, "{}", None, "content_filter", ERR_LLM_RESPONSE_REFUSED, id="filter-reasoning-only"),
        pytest.param("content_filter", "Rejected answer", "Partial reasoning", MANAGE_TODO_TOOL_NAME, '{"operation":"write","todos":[]}', "Unable to provide this answer", "content_filter", ERR_LLM_RESPONSE_REFUSED, id="filter-text-and-refusal"),
        pytest.param("refusal", "Rejected answer", "Partial reasoning", None, "{}", "Unable to provide this answer", "refusal", ERR_LLM_RESPONSE_REFUSED, id="refusal-text-and-explanation"),
        pytest.param("length", "Rejected answer", "Partial reasoning", MANAGE_TODO_TOOL_NAME, '{"operation":"write","todos":[]}', "Unable to provide this answer", "length", ERR_LLM_RESPONSE_REFUSED, id="length-with-refusal"),
        pytest.param("incomplete", "Rejected answer", "Partial reasoning", MANAGE_TODO_TOOL_NAME, '{"operation":"write","todos":[]}', "Unable to provide this answer", "incomplete", ERR_LLM_RESPONSE_REFUSED, id="incomplete-with-refusal"),
        pytest.param("tool_calls", "Rejected answer", "Partial reasoning", MANAGE_TODO_TOOL_NAME, '{"operation":"write","todos":[]}', "Unable to provide this answer", "tool_calls", ERR_LLM_RESPONSE_REFUSED, id="tool-calls-with-refusal"),
        pytest.param("refusal", None, None, None, "{}", "Unable to provide this answer", "refusal", ERR_LLM_RESPONSE_REFUSED, id="refusal-text"),
        pytest.param("stop", None, None, None, "{}", "Unable to provide this answer", "refusal", ERR_LLM_RESPONSE_REFUSED, id="refusal-with-stop"),
        pytest.param("incomplete", "Partial answer", "Partial reasoning", MANAGE_TODO_TOOL_NAME, '{"operation":"write","todos":[]}', None, "incomplete", ERR_LLM_RESPONSE_INCOMPLETE, id="incomplete-todo"),
        pytest.param("content_filter", None, None, None, "{}", None, "content_filter", ERR_LLM_RESPONSE_REFUSED, id="filter-empty"),
        pytest.param("refusal", None, None, None, "{}", None, "refusal", ERR_LLM_RESPONSE_REFUSED, id="refusal-empty"),
        pytest.param("incomplete", None, None, None, "{}", None, "incomplete", ERR_LLM_RESPONSE_INCOMPLETE, id="incomplete-empty"),
        pytest.param("unrecognized_finish", "Partial answer", None, None, "{}", None, "incomplete", ERR_LLM_RESPONSE_INCOMPLETE, id="unknown-reason"),
    ],
)
async def test_unfinished_response_preserves_partial_and_delivers_error(database_factory, monkeypatch, stream, source, reason, content, reasoning, tool, arguments, refusal, expected_reason, error_key) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        calls = _patch_model(monkeypatch, [_reply(reason, content=content, reasoning=reasoning, tool=tool, arguments=arguments, refusal=refusal)])
        work_id = await _seed_work(factory, source=source, stream=stream, goal_mode=True)
        consumer = SessionReplyConsumer()
        await consumer._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        work = snapshot["work"]
        messages = snapshot["messages"]
        errors = [message for message in messages if message.role == MessageRole.ERR]
        partials = [message for message in messages if message.role == MessageRole.ASSISTANT]
        assert calls == [(MODEL_ID, 40960)]
        assert work.status == SessionReplyWorkStatus.FAILED
        assert len(errors) == 1
        error = errors[0]
        assert work.result_message_id == error.id
        assert error.content == t(error_key)
        assert not any(message.type in {MessageType.TOOL_CALL, MessageType.TOOL_RESULT} for message in messages)
        assert snapshot["todo"] is None
        safe_content = (refusal or "") if error_key == ERR_LLM_RESPONSE_REFUSED else (content or refusal or "")
        assert len(partials) == int(bool(safe_content or reasoning))
        for partial in partials:
            assert partial.type == MessageType.TEXT
            assert partial.content == safe_content
            assert partial.reasoning_content == reasoning
            assert partial.provider_metadata is None
            assert partial.dedupe_key
            assert partial.dedupe_key != error.dedupe_key
        _assert_usage(snapshot, 1)

        if source == "http":
            events = [event async for event in SessionReplyQueueManager().wait_for_stream(work_id)]
            error_events = [event for event in events if event.get("type") == "error"]
            assert len(error_events) == 1
            assert error_events[0]["message_id"] == error.id
            assert error_events[0]["message"] == error.content
            assert events[-1] == error_events[0]
            turn_ends = [event for event in events if event.get("type") == "turn_end"]
            retractions = [event for event in events if event.get("type") == "response_retracted"]
            assert len(turn_ends) == int(stream and bool(partials))
            assert len(retractions) == int(stream and error_key == ERR_LLM_RESPONSE_REFUSED)
            for retract in retractions:
                assert retract["finish_reason"] == expected_reason
                assert retract["finish_details"]["raw_finish_reason"] == reason
                assert events.index(retract) < events.index(error_events[0])
            history = await _history(factory)
            assert [(item["id"], item["content"]) for item in history if item["role"] == "err"] == [(error.id, error.content)]
            for partial in partials:
                visible = [item for item in history if item["id"] == partial.id]
                assert len(visible) == 1
                assert visible[0]["content"] == partial.content
                assert visible[0]["reasoning_content"] == partial.reasoning_content
        if source == "http" and stream and partials:
            assert turn_ends[0]["message_id"] == partials[0].id
            assert turn_ends[0]["content"] == partials[0].content
            assert turn_ends[0]["reasoning_content"] == partials[0].reasoning_content
            assert turn_ends[0]["finish_reason"] == expected_reason
            assert turn_ends[0]["finish_details"]["raw_finish_reason"] == reason
            assert events.index(turn_ends[0]) < events.index(error_events[0])
        if source == "weixin-openclaw":
            refused_stream = stream and error_key == ERR_LLM_RESPONSE_REFUSED
            primary = [item for item in snapshot["outbox"] if item.delivery == MessagePlatformOutboxDelivery.PRIMARY]
            outbox_errors = [item for item in primary if item.event.get("type") == "proactive_reply_error"]
            retractions = [item for item in primary if item.event.get("type") == "response_retracted"]
            assert len(primary) == len(outbox_errors) + len(retractions)
            assert len(outbox_errors) == 1
            assert len(retractions) == int(refused_stream)
            assert all(item.status == MessagePlatformOutboxStatus.PENDING for item in retractions)
            item = outbox_errors[0]
            assert item.status == MessagePlatformOutboxStatus.PENDING
            assert item.event["type"] == "proactive_reply_error"
            assert item.event["message_id"] == error.id
            assert item.event["content"] == error.content
            await _send_outbox(monkeypatch, factory, error.id, error.content, allow_retraction=refused_stream)

        outbox_before_retry = snapshot["outbox"]
        if source == "weixin-openclaw":
            outbox_before_retry = (await _snapshot(factory, work_id))["outbox"]
        await consumer._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        repeated = await _snapshot(factory, work_id)
        assert calls == [(MODEL_ID, 40960)]
        assert [row.id for row in repeated["messages"]] == [row.id for row in messages]
        _assert_repeated_outbox_ids(outbox_before_retry, repeated["outbox"])
        assert [row.id for row in repeated["notifications"]] == [row.id for row in snapshot["notifications"]]
        assert [row.id for row in repeated["events"]] == [row.id for row in snapshot["events"]]
        _assert_usage(repeated, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["http", "weixin-openclaw"])
@pytest.mark.parametrize(
    ("reason", "error_key"),
    [("length", ERR_LLM_OUTPUT_LIMIT_REACHED), ("content_filter", ERR_LLM_RESPONSE_REFUSED), ("incomplete", ERR_LLM_RESPONSE_INCOMPLETE)],
)
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
async def test_unfinished_response_respects_error_display_settings(database_factory, monkeypatch, source, reason, error_key, stream) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        calls = _patch_model(monkeypatch, [_reply(reason, content="Partial answer", reasoning="Partial reasoning")])
        work_id = await _seed_work(factory, source=source, stream=stream, goal_mode=False)
        async with factory() as db:
            await system_setting_crud.update_runtime_settings(db, SystemRuntimeSettings(show_error_details=False, custom_error_message=CUSTOM_ERROR))
        await SessionReplyConsumer()._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        errors = [message for message in snapshot["messages"] if message.role == MessageRole.ERR]
        assert calls == [(MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.FAILED
        assert len(errors) == 1
        error = errors[0]
        assert snapshot["work"].result_message_id == error.id
        assert error.content == t(error_key)
        assert error.content != CUSTOM_ERROR
        if source == "http":
            history = await _history(factory)
            assert [(item["id"], item["content"]) for item in history if item["role"] == "err"] == [(error.id, CUSTOM_ERROR)]
            safe_content = "" if reason == "content_filter" else "Partial answer"
            assert any(item["content"] == safe_content and item["reasoning_content"] == "Partial reasoning" for item in history)
        if source == "weixin-openclaw":
            primary = [item for item in snapshot["outbox"] if item.delivery == MessagePlatformOutboxDelivery.PRIMARY]
            outbox_errors = [item for item in primary if item.event.get("type") == "proactive_reply_error"]
            retractions = [item for item in primary if item.event.get("type") == "response_retracted"]
            assert len(primary) == len(outbox_errors) + len(retractions)
            assert len(outbox_errors) == 1
            assert len(retractions) == int(stream and reason == "content_filter")
            assert outbox_errors[0].event["content"] == error.content
            await _send_outbox(monkeypatch, factory, error.id, CUSTOM_ERROR, allow_retraction=stream and reason == "content_filter")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize(
    ("reason", "error_key"),
    [("length", ERR_LLM_OUTPUT_LIMIT_REACHED), ("content_filter", ERR_LLM_RESPONSE_REFUSED), ("incomplete", ERR_LLM_RESPONSE_INCOMPLETE)],
)
async def test_unfinished_response_in_final_phase_does_not_correct_tools(database_factory, monkeypatch, stream, reason, error_key) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        calls = _patch_model(
            monkeypatch,
            [
                _reply("tool_calls", tool=END_SESSION_TOOL_NAME),
                _reply(reason, content="Partial final answer", reasoning="Partial reasoning", tool=MANAGE_TODO_TOOL_NAME, arguments='{"operation":"write","todos":[]}'),
            ],
        )
        work_id = await _seed_work(factory, source="http", stream=stream, goal_mode=True)
        await SessionReplyConsumer()._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        assert calls == [(MODEL_ID, 40960), (MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.FAILED
        errors = [message for message in snapshot["messages"] if message.role == MessageRole.ERR]
        assert len(errors) == 1
        assert errors[0].content == t(error_key)
        assert snapshot["work"].result_message_id == errors[0].id
        partials = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT and message.type == MessageType.TEXT]
        assert len(partials) == 1
        assert partials[0].content == ("" if reason == "content_filter" else "Partial final answer")
        assert partials[0].reasoning_content == "Partial reasoning"
        assert partials[0].provider_metadata is None
        controls = [message for message in snapshot["messages"] if message.type in {MessageType.TOOL_CALL, MessageType.TOOL_RESULT}]
        assert len(controls) == 2
        assert all(message.provider_metadata.get("internal_control") == END_SESSION_TOOL_NAME for message in controls)
        assert snapshot["todo"] is None
        _assert_usage(snapshot, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["http", "weixin-openclaw"])
@pytest.mark.parametrize(
    ("reason", "reasoning", "refusal"),
    [
        ("content_filter", "Partial reasoning", "Unable to provide this answer"),
        ("refusal", "Partial reasoning", "Unable to provide this answer"),
        ("content_filter", None, None),
    ],
    ids=["filter-with-explanation", "refusal-with-explanation", "filter-without-safe-output"],
)
async def test_streamed_refusal_emits_retraction_signal(database_factory, monkeypatch, source, reason, reasoning, refusal) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        calls = _patch_model(
            monkeypatch,
            [_reply(reason, content="Rejected answer", reasoning=reasoning, refusal=refusal, tool=MANAGE_TODO_TOOL_NAME, arguments='{"operation":"write","todos":[]}')],
        )
        work_id = await _seed_work(factory, source=source, stream=True, goal_mode=False)
        consumer = SessionReplyConsumer()
        await consumer._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        errors = [message for message in snapshot["messages"] if message.role == MessageRole.ERR]
        partials = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT]
        assert calls == [(MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.FAILED
        assert len(errors) == 1
        assert errors[0].content == t(ERR_LLM_RESPONSE_REFUSED)
        assert snapshot["work"].result_message_id == errors[0].id
        assert len(partials) == int(bool(refusal or reasoning))
        assert not any(message.type in {MessageType.TOOL_CALL, MessageType.TOOL_RESULT} for message in snapshot["messages"])
        assert snapshot["todo"] is None
        if partials:
            assert partials[0].content == (refusal or "")
            assert partials[0].reasoning_content == reasoning
            assert partials[0].provider_metadata is None

        manager = SessionReplyQueueManager()
        events = [event async for event in manager.wait_for_stream(work_id)]
        content_events = [event for event in events if event["type"] == "content"]
        retractions = [event for event in events if event["type"] == "response_retracted"]
        turn_ends = [event for event in events if event["type"] == "turn_end"]
        assert len(retractions) == 1
        assert len(turn_ends) == int(bool(partials))
        retract = retractions[0]
        retract_index = events.index(retract)
        assert "".join(event["content"] for event in content_events) == "Rejected answer"
        assert all(event["response_id"] == retract["response_id"] for event in content_events)
        assert all(events.index(event) < retract_index for event in content_events)
        assert not any(event.get("content") == "Rejected answer" for event in events[retract_index + 1 :])
        assert retract_index < len(events) - 1
        assert retract["response_id"]
        assert isinstance(retract["turn"], int)
        assert events[-1]["type"] == "error"
        assert events[-1]["message_id"] == errors[0].id
        assert events[-1]["message"] == errors[0].content
        if partials:
            assert events.index(retract) < events.index(turn_ends[0]) < len(events) - 1
        for event in [retract, *turn_ends]:
            assert event["content"] == (refusal or "")
            assert event["reasoning_content"] == reasoning
            assert event.get("message_id") == (partials[0].id if partials else None)
            assert event["turn"] == retract["turn"]
            assert event["response_id"] == retract["response_id"]
            assert event["finish_reason"] == reason

        resumed = [event async for event in manager.wait_for_stream(work_id, after_sequence_no=retract["event_sequence_no"], resume_mode=True)]
        assert resumed[0]["type"] == ("turn_end" if partials else "error")
        assert not partials or resumed[0]["content"] == (refusal or "")
        assert resumed[-1]["type"] == "error"
        assert not any(event.get("content") == "Rejected answer" for event in resumed)
        history = await _history(factory)
        assert not any(item.get("content") == "Rejected answer" for item in history)
        assert [(item["content"], item["reasoning_content"]) for item in history if item["role"] == "assistant"] == [(refusal or "", reasoning)] * len(partials)
        _assert_usage(snapshot, 1)

        if source == "weixin-openclaw":
            primary = [item for item in snapshot["outbox"] if item.delivery == MessagePlatformOutboxDelivery.PRIMARY]
            outbox_errors = [item for item in primary if item.event.get("type") == "proactive_reply_error"]
            retractions = [item for item in primary if item.event.get("type") == "response_retracted"]
            assert len(primary) == len(outbox_errors) + len(retractions)
            assert len(outbox_errors) == 1
            assert len(retractions) == 1
            await _send_outbox(monkeypatch, factory, errors[0].id, errors[0].content, allow_retraction=True)

        outbox_before_retry = snapshot["outbox"]
        if source == "weixin-openclaw":
            outbox_before_retry = (await _snapshot(factory, work_id))["outbox"]
        await consumer._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        repeated = await _snapshot(factory, work_id)
        assert calls == [(MODEL_ID, 40960)]
        assert [item.id for item in repeated["messages"]] == [item.id for item in snapshot["messages"]]
        assert [item.id for item in repeated["events"]] == [item.id for item in snapshot["events"]]
        if source == "weixin-openclaw":
            _assert_repeated_outbox_ids(outbox_before_retry, repeated["outbox"])
        _assert_usage(repeated, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["content", "reasoning", "both"], ids=["content", "reasoning", "both"])
@pytest.mark.parametrize("show_tool_calls", [True, False], ids=["show-tools", "hide-tools"])
async def test_stream_retry_retracts_discarded_fragments(database_factory, monkeypatch, kind, show_tool_calls) -> None:
    failed_answer = "Discarded answer"
    failed_reasoning = "Discarded reasoning"
    recovered_answer = "Recovered answer"
    recovered_reasoning = "Recovered reasoning"
    calls: list[str] = []

    async def stream_sse_json(_self, *, payload, normalize_event, **_kwargs):
        model = payload["model"]
        calls.append(model)
        if model == MODEL_ID:
            chunks: list[dict[str, Any]] = []
            if kind in {"content", "both"}:
                chunks.append({"model": model, "choices": [{"index": 0, "delta": {"role": "assistant", "content": failed_answer}, "finish_reason": None}]})
            if kind in {"reasoning", "both"}:
                chunks.append({"model": model, "choices": [{"index": 0, "delta": {"reasoning_content": failed_reasoning}, "finish_reason": None}]})
            for chunk in chunks:
                normalized, _has_payload = normalize_event(chunk)
                if normalized is not None:
                    yield normalized
            raise LLMException(message=ERR_LLM_CONNECTION_FAILED)

        assert model == "fallback-model"
        chunks = [
            {"model": model, "choices": [{"index": 0, "delta": {"role": "assistant", "content": recovered_answer}, "finish_reason": None}]},
            {"model": model, "choices": [{"index": 0, "delta": {"reasoning_content": recovered_reasoning}, "finish_reason": None}]},
            {"model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"model": model, "choices": [], "usage": dict(USAGE)},
        ]
        for chunk in chunks:
            normalized, _has_payload = normalize_event(chunk)
            if normalized is not None:
                yield normalized

    monkeypatch.setattr(OpenAIChatCompletionsTransformer, "_stream_sse_json", stream_sse_json)

    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        work_id = await _seed_work(factory, source="http", stream=True, goal_mode=False)
        async with factory() as db:
            session = await db.get(ChatSession, SESSION_ID)
            work = await db.get(SessionReplyWorkItem, work_id)
            assert session is not None
            assert work is not None
            session.show_tool_calls = show_tool_calls
            work.execution_state = {
                **(work.execution_state or {}),
                "show_tool_calls": show_tool_calls,
                "expose_tool_call_content": show_tool_calls,
            }
            await db.commit()

        realtime_events: list[dict[str, Any]] = []

        def capture_publisher(notification) -> bool:
            event = notification.data.get("event")
            if isinstance(event, dict):
                realtime_events.append(dict(event))
            return True

        consumer = SessionReplyConsumer(stream_publisher=capture_publisher)
        try:
            await consumer._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        finally:
            await consumer.stop()

        snapshot = await _snapshot(factory, work_id)
        persisted_events = [item.event for item in snapshot["events"]]
        replay = [event async for event in SessionReplyQueueManager().wait_for_stream(work_id)]
        assert calls == [MODEL_ID, "fallback-model"]
        assert snapshot["work"].status == SessionReplyWorkStatus.SUCCEEDED
        assert not any(message.role == MessageRole.ERR for message in snapshot["messages"])
        assert not any(message.type in {MessageType.TOOL_CALL, MessageType.TOOL_RESULT} for message in snapshot["messages"])
        assert snapshot["todo"] is None

        expected_failed_contents = []
        if kind in {"content", "both"}:
            expected_failed_contents.append(failed_answer)
        if kind in {"reasoning", "both"}:
            expected_failed_contents.append(failed_reasoning)
        expected_fragment_contents = [*expected_failed_contents, recovered_answer, recovered_reasoning]

        persisted_fragments = [event for event in persisted_events if event.get("type") in {"content", "reasoning"}]
        realtime_fragments = [event for event in realtime_events if event.get("type") in {"content", "reasoning"}]
        assert [event["content"] for event in persisted_fragments] == expected_fragment_contents
        assert [event["content"] for event in realtime_fragments] == expected_fragment_contents
        assert all(event.get("fragment_id") for event in persisted_fragments)
        assert all(event.get("fragment_id") for event in realtime_fragments)

        failed_persisted_fragments = persisted_fragments[: len(expected_failed_contents)]
        recovered_persisted_fragments = persisted_fragments[len(expected_failed_contents) :]
        failed_realtime_fragments = realtime_fragments[: len(expected_failed_contents)]
        recovered_realtime_fragments = realtime_fragments[len(expected_failed_contents) :]
        failed_persisted_ids = {event["fragment_id"] for event in failed_persisted_fragments}
        recovered_persisted_ids = {event["fragment_id"] for event in recovered_persisted_fragments}
        failed_realtime_ids = {event["fragment_id"] for event in failed_realtime_fragments}
        recovered_realtime_ids = {event["fragment_id"] for event in recovered_realtime_fragments}
        assert failed_persisted_ids == failed_realtime_ids
        assert recovered_persisted_ids == recovered_realtime_ids

        persisted_retractions = [event for event in persisted_events if event.get("type") == "fragments_retracted"]
        realtime_retractions = [event for event in realtime_events if event.get("type") == "fragments_retracted"]
        assert len(persisted_retractions) == len(realtime_retractions) == 1
        persisted_retract = persisted_retractions[0]
        realtime_retract = realtime_retractions[0]
        assert persisted_retract["reason"] == realtime_retract["reason"] == "generation_discarded"
        assert set(persisted_retract["fragment_ids"]) == failed_persisted_ids
        assert set(realtime_retract["fragment_ids"]) == failed_realtime_ids
        assert not set(persisted_retract["fragment_ids"]) & recovered_persisted_ids
        assert not set(realtime_retract["fragment_ids"]) & recovered_realtime_ids
        response_id = persisted_fragments[0]["response_id"]
        assert all(event["response_id"] == response_id for event in persisted_fragments)
        assert all(event["response_id"] == response_id for event in realtime_fragments)
        assert persisted_retract["response_id"] == realtime_retract["response_id"] == response_id
        persisted_retract_index = persisted_events.index(persisted_retract)
        realtime_retract_index = realtime_events.index(realtime_retract)
        assert all(persisted_events.index(event) < persisted_retract_index for event in failed_persisted_fragments)
        assert all(realtime_events.index(event) < realtime_retract_index for event in failed_realtime_fragments)
        assert all(persisted_events.index(event) > persisted_retract_index for event in recovered_persisted_fragments)
        assert all(realtime_events.index(event) > realtime_retract_index for event in recovered_realtime_fragments)

        turn_ends = [event for event in persisted_events if event.get("type") == "turn_end"]
        response_saved = [event for event in persisted_events if event.get("type") == "response_saved"]
        assert len(turn_ends) == len(response_saved) == 1
        turn_end = turn_ends[0]
        saved_event = response_saved[0]
        assert turn_end["response_id"] == saved_event["response_id"] == response_id
        assert turn_end["content"] == recovered_answer
        assert turn_end["reasoning_content"] == recovered_reasoning
        assert turn_end["finish_reason"] == "stop"
        assert saved_event["message_id"] == snapshot["work"].result_message_id
        assert saved_event["through_event_sequence_no"] == turn_end["event_sequence_no"]
        assert persisted_events.index(turn_end) < persisted_events.index(saved_event)
        assert [event["type"] for event in replay if event.get("type") in {"turn_end", "response_saved"}] == ["turn_end", "response_saved"]
        assert replay[-1]["type"] == "done"

        answers = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT]
        assert len(answers) == 1
        assert answers[0].id == snapshot["work"].result_message_id
        assert answers[0].content == recovered_answer
        assert answers[0].reasoning_content == recovered_reasoning
        response = snapshot["work"].execution_state["response"]
        assert response["choices"][0]["message"]["content"] == recovered_answer
        assert response["choices"][0]["message"]["reasoning_content"] == recovered_reasoning
        assert [(item["content"], item["reasoning_content"]) for item in response["history"] if item["role"] == "assistant"] == [(recovered_answer, recovered_reasoning)]
        history = await _history(factory)
        assert [(item["content"], item["reasoning_content"]) for item in history if item["role"] == "assistant"] == [(recovered_answer, recovered_reasoning)]
        assert not any(item["role"] == "err" for item in history)


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ['{"operation":"write","todos":[]}', '{"operation":"write"'], ids=["complete-tool", "partial-tool"])
@pytest.mark.parametrize("include_usage", [False, True], ids=["no-usage", "usage"])
async def test_openai_stream_eof_without_finish_reason_is_incomplete(database_factory, monkeypatch, arguments, include_usage) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        calls: list[tuple[str, int]] = []

        async def stream_sse_json(_self, *, payload, normalize_event, **_kwargs):
            calls.append((payload["model"], payload["max_tokens"]))
            chunks = [
                {
                    "model": MODEL_ID,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "content": "Partial answer",
                                "reasoning_content": "Partial reasoning",
                                "tool_calls": [{"index": 0, "id": "unfinished-call", "type": "function", "function": {"name": MANAGE_TODO_TOOL_NAME, "arguments": arguments[:1]}}],
                            },
                        }
                    ],
                },
                {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": arguments[1:]}}]}}]},
            ]
            if include_usage:
                chunks.append({"choices": [], "usage": dict(USAGE)})
            for chunk in chunks:
                normalized, _has_payload = normalize_event(chunk)
                if normalized is not None:
                    yield normalized

        monkeypatch.setattr(OpenAIChatCompletionsTransformer, "_stream_sse_json", stream_sse_json)
        work_id = await _seed_work(factory, source="http", stream=True, goal_mode=False)
        consumer = SessionReplyConsumer()
        await consumer._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        errors = [message for message in snapshot["messages"] if message.role == MessageRole.ERR]
        partials = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT]
        assert calls == [(MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.FAILED
        assert len(errors) == len(partials) == 1
        assert snapshot["work"].result_message_id == errors[0].id
        assert errors[0].content == t(ERR_LLM_RESPONSE_INCOMPLETE)
        assert partials[0].type == MessageType.TEXT
        assert partials[0].content == "Partial answer"
        assert partials[0].reasoning_content == "Partial reasoning"
        assert partials[0].provider_metadata is None
        assert not any(message.type in {MessageType.TOOL_CALL, MessageType.TOOL_RESULT} for message in snapshot["messages"])
        assert snapshot["todo"] is None
        if include_usage:
            _assert_usage(snapshot, 1)
        if not include_usage:
            assert len(snapshot["usage"]) == 1
            usage = snapshot["usage"][0]
            assert usage.type == ProviderUsageType.MAIN_DIALOGUE
            assert usage.model_id == MODEL_ID
            assert usage.input_tokens is None
            assert usage.cached_tokens is None
            assert usage.output_tokens is None
            assert snapshot["session"].llm_request_metadata is None

        replay = [event async for event in SessionReplyQueueManager().wait_for_stream(work_id)]
        turn_ends = [event for event in replay if event["type"] == "turn_end"]
        assert len(turn_ends) == 1
        assert turn_ends[0]["message_id"] == partials[0].id
        assert turn_ends[0]["content"] == partials[0].content
        assert turn_ends[0]["reasoning_content"] == partials[0].reasoning_content
        assert turn_ends[0]["finish_reason"] == "incomplete"
        assert turn_ends[0]["finish_details"]["reason"] == "stream_ended_without_finish_reason"
        assert not any(event["type"] == "response_retracted" for event in replay)
        assert replay[-1]["type"] == "error"
        assert replay[-1]["message_id"] == errors[0].id
        assert replay[-1]["message"] == errors[0].content
        history = await _history(factory)
        assert [(item["content"], item["reasoning_content"]) for item in history if item["id"] == partials[0].id] == [("Partial answer", "Partial reasoning")]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize(
    ("reason", "expected_reason", "error_key", "content", "refusal"),
    [
        ("max_output_tokens", "length", ERR_LLM_OUTPUT_LIMIT_REACHED, "Partial answer", None),
        ("content_filter", "content_filter", ERR_LLM_RESPONSE_REFUSED, None, "Unable to provide this answer"),
        ("content_filter", "content_filter", ERR_LLM_RESPONSE_REFUSED, "Rejected answer", "Unable to provide this answer"),
        ("unrecognized_reason", "incomplete", ERR_LLM_RESPONSE_INCOMPLETE, "Partial answer", None),
    ],
)
async def test_responses_protocol_incomplete_preserves_output_and_reports_error(database_factory, monkeypatch, stream, reason, expected_reason, error_key, content, refusal) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        response, events = _responses_reply(reason, content=content, refusal=refusal)
        calls = _patch_responses(monkeypatch, response, events)
        work_id = await _seed_work(factory, source="http", stream=stream, goal_mode=False, protocol="OPENAI_RESPONSES")
        await SessionReplyConsumer()._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        assert calls == [(MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.FAILED
        errors = [message for message in snapshot["messages"] if message.role == MessageRole.ERR]
        partials = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT]
        assert len(errors) == len(partials) == 1
        assert snapshot["work"].result_message_id == errors[0].id
        assert errors[0].content == t(error_key)
        assert partials[0].type == MessageType.TEXT
        assert partials[0].content == (refusal if expected_reason == "content_filter" else content or refusal)
        assert partials[0].reasoning_content == "Partial reasoning"
        assert partials[0].provider_metadata is None
        _assert_usage(snapshot, 1)
        replay = [event async for event in SessionReplyQueueManager().wait_for_stream(work_id)]
        assert replay[-1]["type"] == "error"
        assert replay[-1]["message_id"] == errors[0].id
        assert replay[-1]["message"] == errors[0].content
        turn_ends = [event for event in replay if event["type"] == "turn_end"]
        assert len(turn_ends) == int(stream)
        assert stream or not any(event["type"] == "response_retracted" for event in replay)
        if stream:
            assert turn_ends[0]["message_id"] == partials[0].id
            assert turn_ends[0]["content"] == partials[0].content
            assert turn_ends[0]["reasoning_content"] == partials[0].reasoning_content
            assert turn_ends[0]["finish_reason"] == expected_reason
            assert turn_ends[0]["finish_details"]["status"] == "incomplete"
            assert turn_ends[0]["finish_details"]["incomplete_details"] == {"reason": reason}
        history = await _history(factory)
        assert [(item["id"], item["content"]) for item in history if item["role"] == "err"] == [(errors[0].id, errors[0].content)]
        assert [(item["content"], item["reasoning_content"]) for item in history if item["id"] == partials[0].id] == [(partials[0].content, "Partial reasoning")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "expected_reason", "error_key", "content", "refusal"),
    [
        ("max_output_tokens", "length", ERR_LLM_OUTPUT_LIMIT_REACHED, "Partial answer", None),
        ("unrecognized_reason", "incomplete", ERR_LLM_RESPONSE_INCOMPLETE, "Partial answer", None),
        ("content_filter", "content_filter", ERR_LLM_RESPONSE_REFUSED, None, "Unable to provide this answer"),
        ("completed", "tool_calls", ERR_LLM_RESPONSE_REFUSED, "Rejected answer", "Unable to provide this answer"),
    ],
    ids=["limit", "unknown-incomplete", "filter-refusal", "completed-refusal-and-tool"],
)
async def test_responses_terminal_snapshot_without_deltas(database_factory, monkeypatch, reason, expected_reason, error_key, content, refusal) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        response, _events = _responses_reply(reason, content=content, refusal=refusal)
        if reason == "completed":
            response["status"] = "completed"
            response.pop("incomplete_details")
            response["output"][1]["status"] = "completed"
            response["output"].append(
                {
                    "type": "function_call",
                    "id": "fc-1",
                    "call_id": "call-1",
                    "name": MANAGE_TODO_TOOL_NAME,
                    "arguments": '{"operation":"write","todos":[]}',
                    "status": "completed",
                }
            )
        terminal_type = "response.completed" if reason == "completed" else "response.incomplete"
        calls = _patch_responses(monkeypatch, response, [{"type": terminal_type, "response": response}])
        work_id = await _seed_work(factory, source="http", stream=True, goal_mode=False, protocol="OPENAI_RESPONSES")
        await SessionReplyConsumer()._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        errors = [message for message in snapshot["messages"] if message.role == MessageRole.ERR]
        partials = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT]
        assert calls == [(MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.FAILED
        assert len(errors) == len(partials) == 1
        assert snapshot["work"].result_message_id == errors[0].id
        assert errors[0].content == t(error_key)
        safe_content = refusal if error_key == ERR_LLM_RESPONSE_REFUSED else content
        assert partials[0].type == MessageType.TEXT
        assert partials[0].content == safe_content
        assert partials[0].reasoning_content == "Partial reasoning"
        assert partials[0].provider_metadata is None
        assert not any(message.type in {MessageType.TOOL_CALL, MessageType.TOOL_RESULT} for message in snapshot["messages"])
        assert snapshot["todo"] is None
        _assert_usage(snapshot, 1)

        replay = [event async for event in SessionReplyQueueManager().wait_for_stream(work_id)]
        turn_ends = [event for event in replay if event["type"] == "turn_end"]
        retractions = [event for event in replay if event["type"] == "response_retracted"]
        assert len(turn_ends) == 1
        assert len(retractions) == int(error_key == ERR_LLM_RESPONSE_REFUSED)
        assert turn_ends[0]["message_id"] == partials[0].id
        assert turn_ends[0]["content"] == safe_content
        assert turn_ends[0]["reasoning_content"] == "Partial reasoning"
        assert turn_ends[0]["finish_reason"] == expected_reason
        assert turn_ends[0]["finish_details"]["status"] == response["status"]
        assert replay[-1]["type"] == "error"
        assert replay[-1]["message_id"] == errors[0].id
        assert replay[-1]["message"] == errors[0].content
        assert replay.index(turn_ends[0]) < len(replay) - 1
        for retract in retractions:
            assert retract["content"] == safe_content
            assert retract["reasoning_content"] == "Partial reasoning"
            assert replay.index(retract) < replay.index(turn_ends[0])
        history = await _history(factory)
        assert [(item["content"], item["reasoning_content"]) for item in history if item["id"] == partials[0].id] == [(safe_content, "Partial reasoning")]
        assert [(item["id"], item["content"]) for item in history if item["role"] == "err"] == [(errors[0].id, errors[0].content)]


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["OPENAI", "OPENAI_RESPONSES"])
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize("blank_refusal", [" ", "\n\t"], ids=["space", "newline-tab"])
async def test_blank_refusal_does_not_block_completed_response(database_factory, monkeypatch, protocol, stream, blank_refusal) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        if protocol == "OPENAI":
            calls = _patch_model(monkeypatch, [_reply("stop", content="Complete answer", refusal=blank_refusal)])
        if protocol == "OPENAI_RESPONSES":
            response, _events = _responses_reply("completed", content="Complete answer", refusal=blank_refusal)
            response["status"] = "completed"
            response.pop("incomplete_details")
            response["output"][1]["status"] = "completed"
            calls = _patch_responses(monkeypatch, response, [{"type": "response.completed", "response": response}])
        work_id = await _seed_work(factory, source="http", stream=stream, goal_mode=False, protocol=protocol)
        await SessionReplyConsumer()._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        answers = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT]
        assert calls == [(MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.SUCCEEDED
        assert len(answers) == 1
        assert snapshot["work"].result_message_id == answers[0].id
        assert answers[0].type == MessageType.TEXT
        assert answers[0].content == "Complete answer"
        assert not any(message.role == MessageRole.ERR or message.type in {MessageType.TOOL_CALL, MessageType.TOOL_RESULT} for message in snapshot["messages"])
        replay = [event async for event in SessionReplyQueueManager().wait_for_stream(work_id)]
        assert replay[-1]["type"] == "done"
        assert not any(event["type"] in {"error", "response_retracted"} for event in replay)
        history = await _history(factory)
        assert [(item["id"], item["content"]) for item in history if item["role"] == "assistant"] == [(answers[0].id, "Complete answer")]
        assert not any(item["role"] == "err" for item in history)
        _assert_usage(snapshot, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("blank_content", [" ", "\n\t"], ids=["space", "newline-tab"])
@pytest.mark.parametrize("with_reasoning", [False, True], ids=["no-reasoning", "reasoning"])
async def test_responses_blank_snapshot_preserves_streamed_content(database_factory, monkeypatch, blank_content, with_reasoning) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        response, events = _responses_reply("max_output_tokens", content=blank_content, refusal=None)
        stream_events = []
        if with_reasoning:
            stream_events.append(events[0])
        if not with_reasoning:
            response["output"].pop(0)
        stream_events.append({"type": "response.output_text.delta", "output_index": int(with_reasoning), "content_index": 0, "delta": "AB"})
        stream_events.append({"type": "response.incomplete", "response": response})
        calls = _patch_responses(monkeypatch, response, stream_events)
        work_id = await _seed_work(factory, source="http", stream=True, goal_mode=False, protocol="OPENAI_RESPONSES")
        await SessionReplyConsumer()._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        errors = [message for message in snapshot["messages"] if message.role == MessageRole.ERR]
        partials = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT]
        reasoning = "Partial reasoning" if with_reasoning else None
        assert calls == [(MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.FAILED
        assert len(errors) == len(partials) == 1
        assert snapshot["work"].result_message_id == errors[0].id
        assert errors[0].content == t(ERR_LLM_OUTPUT_LIMIT_REACHED)
        assert partials[0].type == MessageType.TEXT
        assert partials[0].content == "AB"
        assert partials[0].reasoning_content == reasoning
        assert partials[0].provider_metadata is None
        _assert_usage(snapshot, 1)

        replay = [event async for event in SessionReplyQueueManager().wait_for_stream(work_id)]
        turn_ends = [event for event in replay if event["type"] == "turn_end"]
        assert len(turn_ends) == 1
        assert turn_ends[0]["message_id"] == partials[0].id
        assert turn_ends[0]["content"] == "AB"
        assert turn_ends[0]["reasoning_content"] == reasoning
        assert turn_ends[0]["finish_reason"] == "length"
        assert turn_ends[0]["finish_details"]["incomplete_details"] == {"reason": "max_output_tokens"}
        assert not any(event["type"] == "response_retracted" for event in replay)
        assert replay[-1]["type"] == "error"
        assert replay[-1]["message_id"] == errors[0].id
        assert replay[-1]["message"] == errors[0].content
        history = await _history(factory)
        assert [(item["content"], item["reasoning_content"]) for item in history if item["id"] == partials[0].id] == [("AB", reasoning)]
        assert [(item["id"], item["content"]) for item in history if item["role"] == "err"] == [(errors[0].id, errors[0].content)]


@pytest.mark.asyncio
@pytest.mark.parametrize("snapshot_refusal", [" ", "\n\t"], ids=["space", "newline-tab"])
async def test_responses_blank_snapshot_preserves_streamed_refusal(database_factory, monkeypatch, snapshot_refusal) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        response, events = _responses_reply("completed", content="Rejected answer", refusal=snapshot_refusal)
        response["status"] = "completed"
        response.pop("incomplete_details")
        response["output"][1]["status"] = "completed"
        tool = {
            "type": "function_call",
            "id": "fc-1",
            "call_id": "call-1",
            "name": MANAGE_TODO_TOOL_NAME,
            "arguments": '{"operation":"write","todos":[]}',
            "status": "completed",
        }
        response["output"].append(tool)
        stream_events = [
            events[0],
            {"type": "response.refusal.delta", "output_index": 1, "content_index": 1, "delta": "AB"},
            {"type": "response.output_item.added", "output_index": 2, "item": {**tool, "arguments": "", "status": "in_progress"}},
            {"type": "response.function_call_arguments.done", "output_index": 2, "item_id": "fc-1", "arguments": tool["arguments"]},
            {"type": "response.completed", "response": response},
        ]
        calls = _patch_responses(monkeypatch, response, stream_events)
        work_id = await _seed_work(factory, source="http", stream=True, goal_mode=False, protocol="OPENAI_RESPONSES")
        await SessionReplyConsumer()._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        errors = [message for message in snapshot["messages"] if message.role == MessageRole.ERR]
        partials = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT]
        assert calls == [(MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.FAILED
        assert len(errors) == len(partials) == 1
        assert snapshot["work"].result_message_id == errors[0].id
        assert errors[0].content == t(ERR_LLM_RESPONSE_REFUSED)
        assert partials[0].type == MessageType.TEXT
        assert partials[0].content == "AB"
        assert partials[0].reasoning_content == "Partial reasoning"
        assert partials[0].provider_metadata is None
        assert not any(message.type in {MessageType.TOOL_CALL, MessageType.TOOL_RESULT} for message in snapshot["messages"])
        assert snapshot["todo"] is None
        _assert_usage(snapshot, 1)

        replay = [event async for event in SessionReplyQueueManager().wait_for_stream(work_id)]
        retractions = [event for event in replay if event["type"] == "response_retracted"]
        turn_ends = [event for event in replay if event["type"] == "turn_end"]
        assert len(retractions) == len(turn_ends) == 1
        for event in [*retractions, *turn_ends]:
            assert event["message_id"] == partials[0].id
            assert event["content"] == "AB"
            assert event["reasoning_content"] == "Partial reasoning"
        assert replay.index(retractions[0]) < replay.index(turn_ends[0]) < len(replay) - 1
        assert replay[-1]["type"] == "error"
        assert replay[-1]["message_id"] == errors[0].id
        assert replay[-1]["message"] == errors[0].content
        history = await _history(factory)
        assert [(item["content"], item["reasoning_content"]) for item in history if item["id"] == partials[0].id] == [("AB", "Partial reasoning")]
        assert [(item["id"], item["content"]) for item in history if item["role"] == "err"] == [(errors[0].id, errors[0].content)]
        assert not any(item.get("content") == "Rejected answer" for item in history)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["empty-delta", "empty-delta-done", "late-part-delta"])
@pytest.mark.parametrize(
    ("reason", "expected_reason", "error_key"),
    [
        ("max_output_tokens", "length", ERR_LLM_OUTPUT_LIMIT_REACHED),
        ("unrecognized_reason", "incomplete", ERR_LLM_RESPONSE_INCOMPLETE),
        ("completed", "tool_calls", ERR_LLM_RESPONSE_REFUSED),
    ],
)
async def test_responses_terminal_snapshot_calibrates_stream_parts(database_factory, monkeypatch, mode, reason, expected_reason, error_key) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        refused = error_key == ERR_LLM_RESPONSE_REFUSED
        response, events = _responses_reply(reason, content="Rejected answer" if refused else "AB", refusal="AB" if refused else None)
        parts = [{"type": "output_text", "text": "Rejected answer", "annotations": []}] if refused else []
        part_field = "refusal" if refused else "text"
        part_index = len(parts)
        parts.extend({"type": "refusal", "refusal": text} if refused else {"type": "output_text", "text": text, "annotations": []} for text in (["A", "B"] if mode == "late-part-delta" else ["AB"]))
        response["output"][1]["content"] = parts
        if refused:
            response["status"] = "completed"
            response.pop("incomplete_details")
            response["output"][1]["status"] = "completed"
            response["output"].append(
                {
                    "type": "function_call",
                    "id": "fc-1",
                    "call_id": "call-1",
                    "name": MANAGE_TODO_TOOL_NAME,
                    "arguments": '{"operation":"write","todos":[]}',
                    "status": "completed",
                }
            )
        event_type = "response.refusal" if refused else "response.output_text"
        stream_events = [events[0]]
        stream_events.append(
            {
                "type": f"{event_type}.delta",
                "output_index": 1,
                "content_index": part_index + int(mode == "late-part-delta"),
                "delta": "B" if mode == "late-part-delta" else "",
            }
        )
        if mode == "empty-delta-done":
            stream_events.append({"type": f"{event_type}.done", "output_index": 1, "content_index": part_index, part_field: "AB"})
        stream_events.append({"type": "response.completed" if refused else "response.incomplete", "response": response})
        calls = _patch_responses(monkeypatch, response, stream_events)
        work_id = await _seed_work(factory, source="http", stream=True, goal_mode=False, protocol="OPENAI_RESPONSES")
        await SessionReplyConsumer()._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        errors = [message for message in snapshot["messages"] if message.role == MessageRole.ERR]
        partials = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT]
        assert calls == [(MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.FAILED
        assert len(errors) == len(partials) == 1
        assert snapshot["work"].result_message_id == errors[0].id
        assert errors[0].content == t(error_key)
        assert partials[0].type == MessageType.TEXT
        assert partials[0].content == "AB"
        assert partials[0].reasoning_content == "Partial reasoning"
        assert partials[0].provider_metadata is None
        assert not any(message.type in {MessageType.TOOL_CALL, MessageType.TOOL_RESULT} for message in snapshot["messages"])
        assert snapshot["todo"] is None
        _assert_usage(snapshot, 1)

        replay = [event async for event in SessionReplyQueueManager().wait_for_stream(work_id)]
        turn_ends = [event for event in replay if event["type"] == "turn_end"]
        retractions = [event for event in replay if event["type"] == "response_retracted"]
        assert len(turn_ends) == 1
        assert len(retractions) == int(refused)
        assert turn_ends[0]["message_id"] == partials[0].id
        assert turn_ends[0]["content"] == "AB"
        assert turn_ends[0]["reasoning_content"] == "Partial reasoning"
        assert turn_ends[0]["finish_reason"] == expected_reason
        assert replay[-1]["type"] == "error"
        assert replay[-1]["message_id"] == errors[0].id
        assert replay[-1]["message"] == errors[0].content
        assert replay.index(turn_ends[0]) < len(replay) - 1
        for retract in retractions:
            assert retract["content"] == "AB"
            assert retract["reasoning_content"] == "Partial reasoning"
            assert replay.index(retract) < replay.index(turn_ends[0])
        history = await _history(factory)
        assert [(item["content"], item["reasoning_content"]) for item in history if item["id"] == partials[0].id] == [("AB", "Partial reasoning")]
        assert [(item["id"], item["content"]) for item in history if item["role"] == "err"] == [(errors[0].id, errors[0].content)]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
async def test_http_stop_wins_over_late_incomplete_response(database_factory, monkeypatch, stream) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        monkeypatch.setattr("app.core.session_reply_queue.executor_audit.AsyncSessionLocal", factory)
        started = asyncio.Event()
        release = asyncio.Event()
        returned = asyncio.Event()
        calls: list[tuple[str, int]] = []

        async def post_json(_self, *, payload, **_kwargs):
            calls.append((payload["model"], payload["max_tokens"]))
            started.set()
            await release.wait()
            returned.set()
            return _reply("incomplete", content="Late answer", reasoning="Late reasoning")

        async def stream_sse_json(_self, *, payload, normalize_event, **_kwargs):
            calls.append((payload["model"], payload["max_tokens"]))
            started.set()
            await release.wait()
            returned.set()
            event = {"model": MODEL_ID, "choices": [{"index": 0, "delta": {}, "finish_reason": "incomplete"}], "usage": dict(USAGE)}
            normalized, _has_payload = normalize_event(event)
            if normalized is not None:
                yield normalized

        monkeypatch.setattr(OpenAIChatCompletionsTransformer, "_post_json", post_json)
        monkeypatch.setattr(OpenAIChatCompletionsTransformer, "_stream_sse_json", stream_sse_json)
        work_id = await _seed_work(factory, source="http", stream=stream, goal_mode=False)
        task = asyncio.create_task(SessionReplyConsumer()._run_claimed(work_id, WORKER_ID, 1, 2, "zh"))
        try:
            await asyncio.wait_for(started.wait(), timeout=10)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app(factory)), base_url="http://test") as client:
                stopped = await asyncio.wait_for(client.post("/api/v1/chat/sessions/stop", params={"session_id": SESSION_ID}), timeout=10)
            assert stopped.status_code == 200
            assert stopped.json()["code"] == 200
            assert stopped.json()["data"]["cancelled_count"] == 1
            release.set()
            result = (await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=10))[0]
            assert result is None or isinstance(result, asyncio.CancelledError)
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert returned.is_set()
        assert calls == [(MODEL_ID, 40960)]
        snapshot = await _snapshot(factory, work_id)
        assert snapshot["work"].status == SessionReplyWorkStatus.CANCELLED
        assert snapshot["work"].result_message_id is None
        assert snapshot["work"].locked_by is None
        assert [message for message in snapshot["messages"] if message.role in {MessageRole.ASSISTANT, MessageRole.ERR}] == []
        assert snapshot["outbox"] == []
        assert not any(item.event.get("type") == "proactive_reply_error" for item in snapshot["notifications"])
        replay = [event async for event in SessionReplyQueueManager().wait_for_stream(work_id, resume_mode=True)]
        assert [event["type"] for event in replay] == ["cancelled"]
        assert replay[0]["work_id"] == work_id


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
async def test_stop_at_token_budget_is_successful(database_factory, monkeypatch, stream) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        usage = {"prompt_tokens": 133570, "completion_tokens": 40960, "total_tokens": 174530}
        calls = _patch_model(monkeypatch, [_reply("stop", content="Complete answer", reasoning="Complete reasoning", usage=usage)])
        work_id = await _seed_work(factory, source="http", stream=stream, goal_mode=False)
        await SessionReplyConsumer()._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        snapshot = await _snapshot(factory, work_id)
        assert calls == [(MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.SUCCEEDED
        assert not any(message.role == MessageRole.ERR for message in snapshot["messages"])
        answers = [message for message in snapshot["messages"] if message.role == MessageRole.ASSISTANT]
        assert len(answers) == 1
        assert answers[0].id == snapshot["work"].result_message_id
        assert answers[0].content == "Complete answer"
        assert answers[0].reasoning_content == "Complete reasoning"
        assert len(snapshot["usage"]) == 1
        assert snapshot["usage"][0].output_tokens == 40960
        assert snapshot["session"].llm_request_metadata["total_output_tokens"] == 40960


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize(
    ("reason", "error_key"),
    [
        ("length", ERR_LLM_OUTPUT_LIMIT_REACHED),
        ("content_filter", ERR_LLM_RESPONSE_REFUSED),
        ("incomplete", ERR_LLM_RESPONSE_INCOMPLETE),
    ],
)
async def test_unfinished_response_logs_specific_error_in_message(database_factory, monkeypatch, stream, reason, error_key) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        calls = _patch_model(monkeypatch, [_reply(reason)])
        work_id = await _seed_work(factory, source="http", stream=stream, goal_mode=False)
        async with factory() as db:
            await system_setting_crud.update_runtime_settings(db, SystemRuntimeSettings(show_error_details=False, custom_error_message=CUSTOM_ERROR))

        log_records = []

        def capture_filter(record: dict[str, Any]) -> bool:
            extra = record["extra"]
            return record["level"].name == "ERROR" and extra.get("uid") == UID and extra.get("work_id") == work_id and extra.get("name") == "app.core.session_reply_queue.consumer"

        sink_id = logger.add(lambda message: log_records.append(message.record), level="ERROR", filter=capture_filter)
        try:
            await SessionReplyConsumer()._run_claimed(work_id, WORKER_ID, 1, 2, "zh")
        finally:
            logger.remove(sink_id)

        snapshot = await _snapshot(factory, work_id)
        errors = [message for message in snapshot["messages"] if message.role == MessageRole.ERR]
        assert calls == [(MODEL_ID, 40960)]
        assert snapshot["work"].status == SessionReplyWorkStatus.FAILED
        assert len(errors) == 1
        error = errors[0]
        assert snapshot["work"].result_message_id == error.id
        assert error.content == t(error_key)

        assert len(log_records) == 1
        log_record = log_records[0]
        assert t(error_key) in log_record["message"]
        assert log_record["extra"]["agent_role"] == "main"
        assert log_record["extra"]["work_id"] == work_id
        assert log_record["extra"]["uid"] == UID
        assert log_record["extra"]["session_id"] == SESSION_ID

        history = await _history(factory)
        assert [(item["id"], item["content"]) for item in history if item["role"] == "err"] == [(error.id, CUSTOM_ERROR)]
