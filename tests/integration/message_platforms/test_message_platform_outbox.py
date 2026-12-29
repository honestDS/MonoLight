import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import update
from sqlmodel import select

import app.core.crud.channel.cursor as channel_cursor_module
import app.core.crud.session.reply_work_common as reply_work_common_module
import app.core.message_platforms.manager as manager_module
from app.adapters.weixin_openclaw.constants import WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT
from app.core.constants import (
    MSG_MESSAGE_PLATFORM_TOOL_USED,
    MSG_WEIXIN_OPENCLAW_OUTBOUND_TEXT_REFINEMENT_FAILED,
)
from app.core.crud.message_platform.outbox import OUTBOX_LEASE_SECONDS, calculate_retry_delay_seconds, message_platform_outbox_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.system.setting import system_setting_crud
from app.core.i18n import message_platform_t, t
from app.core.i18n.context import reset_current_locale, set_current_locale
from app.core.message_platforms import notifier as notifier_module
from app.core.message_platforms import outbound_text as outbound_text_module
from app.core.message_platforms.base import MessagePlatformHandler
from app.core.message_platforms.manager import OUTBOX_DELIVERY_TIMEOUT_SECONDS, MessagePlatformPollingManager
from app.core.message_platforms.notifier import build_outbox_dedupe_key, normalize_outbox_event
from app.core.message_platforms.outbound_text import OutboundTextPolicy, process_outbound_text_event
from app.core.message_platforms.tool_output import combine_proactive_reply_tool_output
from app.core.notifications.inbox import NotificationInbox
from app.core.notifications.protocol import Notification, NotificationScope, NotificationTopic
from app.core.utils.time import get_local_time
from app.models.channel import ModelChannel
from app.models.message import InternalMessage, Message, MessageRole, MessageType
from app.models.message_platform import MessagePlatform, MessagePlatformType
from app.models.message_platform_outbox import MessagePlatformOutbox, MessagePlatformOutboxDelivery, MessagePlatformOutboxStatus
from app.models.profile import Profile, ProfileConfig
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplySourceType, SessionReplyWorkStatus, SessionReplyWorkType
from app.models.system_setting import SystemRuntimeSettings
from app.providers.database import AsyncSessionLocal
from app.providers.database.client import CancellationSafeAsyncSession
from app.schemas.message_platform import MessagePlatformSendReceiptHandler
from app.transformers.openai import OpenAIChatCompletionsTransformer


class DeliveringHandler(MessagePlatformHandler):
    platform_type = MessagePlatformType.WEIXIN_OPENCLAW
    sources = frozenset({"outbox-test"})
    sent_events: list[dict[str, Any]]

    def __init__(self, *, send_result: bool = True) -> None:
        self.send_result = send_result
        self.sent_events = []

    def is_pollable(self, platform: MessagePlatform | None) -> bool:
        return False

    async def run(self, platform_id: int) -> None:
        return None

    async def send_session_event(
        self,
        uid: str,
        session_id: str,
        source: str,
        event: dict[str, Any],
        *,
        on_send_receipt: MessagePlatformSendReceiptHandler | None = None,
    ) -> bool:
        self.sent_events.append(event)
        return self.send_result


def _patch_outbound_text_message_persistence(monkeypatch):
    persisted_by_dedupe_key = {}
    user_save_calls = []
    assistant_save_calls = []

    async def save_refinement_prompt(
        *,
        db,
        session_id,
        uid,
        profile_id,
        refinement_prompt,
        dedupe_key,
    ):
        content = InternalMessage(role=MessageRole.USER, content=refinement_prompt)
        user_save_calls.append(
            {
                "session_id": session_id,
                "uid": uid,
                "role": MessageRole.USER,
                "msg_type": MessageType.OUTBOUND_TEXT_REFINEMENT,
                "content": content,
                "profile_id": profile_id,
                "is_processed": True,
                "dedupe_key": dedupe_key,
            }
        )
        saved = persisted_by_dedupe_key.get(dedupe_key)
        if saved is None:
            saved = InternalMessage(role=MessageRole.USER, content=refinement_prompt)
            persisted_by_dedupe_key[dedupe_key] = saved
        return saved

    async def get_by_dedupe_key(db, dedupe_key):
        return persisted_by_dedupe_key.get(dedupe_key)

    async def save_refinement_assistant_message(
        *,
        db,
        session_id,
        uid,
        profile_id,
        ai_msg,
        dedupe_key,
    ):
        assistant_save_calls.append(
            {
                "session_id": session_id,
                "uid": uid,
                "profile_id": profile_id,
                "ai_msg": ai_msg,
                "dedupe_key": dedupe_key,
            }
        )
        saved = persisted_by_dedupe_key.get(dedupe_key)
        if saved is None:
            saved = InternalMessage(role=MessageRole.ASSISTANT, content=ai_msg.content)
            persisted_by_dedupe_key[dedupe_key] = saved
        return saved

    monkeypatch.setattr(outbound_text_module, "_save_outbound_text_refinement_prompt", save_refinement_prompt)
    monkeypatch.setattr(outbound_text_module.message_crud, "get_by_dedupe_key", get_by_dedupe_key)
    monkeypatch.setattr(outbound_text_module, "_save_outbound_text_refinement_assistant_message", save_refinement_assistant_message)
    return {
        "persisted_by_dedupe_key": persisted_by_dedupe_key,
        "user_save_calls": user_save_calls,
        "assistant_save_calls": assistant_save_calls,
    }


@pytest.fixture(autouse=True)
async def clean_outbox_table(database_factory, monkeypatch):
    async with database_factory(
        foreign_keys=True,
        wal=True,
        session_class=CancellationSafeAsyncSession,
    ) as factory:
        monkeypatch.setattr(sys.modules[__name__], "AsyncSessionLocal", factory)
        monkeypatch.setattr(notifier_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(outbound_text_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(manager_module, "AsyncSessionLocal", factory)
        async with factory() as db:
            db.add(ChatSession(session_id="session", uid="uid"))
            await db.commit()
        yield


@pytest.mark.asyncio
async def test_scheduled_event_uses_fixed_external_session_source(monkeypatch):
    session = type(
        "Session",
        (),
        {
            "source": "weixin-openclaw",
            "reply_target_source": "ws",
            "show_tool_calls": True,
        },
    )()
    enqueue_calls = []
    web_notify_calls = []

    class FakeDb:
        pass

    class SessionContext:
        async def __aenter__(self):
            return FakeDb()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_by_session_id(db, session_id):
        return session

    async def enqueue(db, **kwargs):
        enqueue_calls.append(kwargs)
        return type("OutboxItem", (), {"id": 7})(), True

    async def notify(*args, **kwargs):
        web_notify_calls.append((args, kwargs))
        return True

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(
        notifier_module.session_crud,
        "get_by_session_id",
        get_by_session_id,
    )
    monkeypatch.setattr(
        notifier_module.message_platform_outbox_crud,
        "enqueue",
        enqueue,
    )
    monkeypatch.setattr(notifier_module.session_notifier, "notify", notify)

    event = {
        "event_id": "session-reply-work:59:event",
        "type": "proactive_reply",
        "source": "scheduled_task",
        "session_id": "weixin-openclaw:user-1",
        "work_id": 59,
        "trigger_message_id": 142,
        "content": "done",
    }
    await notifier_module.send_session_event(
        "uid-1",
        "weixin-openclaw:user-1",
        event,
    )

    assert web_notify_calls == []
    assert len(enqueue_calls) == 1
    assert enqueue_calls[0]["source"] == "weixin-openclaw"
    assert enqueue_calls[0]["event"] == event


@pytest.mark.parametrize("upstream_kind", ["valid", "tool_calls"], ids=["valid-text", "tool-calls"])
@pytest.mark.asyncio
async def test_outbound_text_refinement_uses_minimal_independent_request_contract(upstream_kind, monkeypatch):
    model_id = "outbound-refinement-model"
    sentinel = "unrelated-history-sentinel"
    usage_before = {
        "input_tokens": 17,
        "input_tokens_source": "provider",
        "context_window_tokens": 32768,
        "max_output_tokens": 512,
        "output_tokens": 9,
        "total_input_tokens": 17,
        "total_output_tokens": 9,
    }
    policy = OutboundTextPolicy(
        utf8_byte_limit=200,
        max_refinement_attempts=3,
        additional_system_prompt="policy system",
        refinement_prompt="refinement user",
        refinement_failed_message_key=MSG_WEIXIN_OPENCLAW_OUTBOUND_TEXT_REFINEMENT_FAILED,
    )
    profile_configs = ProfileConfig.model_validate(
        {
            "channel": {
                "chat_channel": {
                    "rules": [
                        {"channel_id": 1, "model_id": model_id, "priority": 1, "weight": 1},
                    ]
                }
            },
            "tool": {"enabled_tools": ["execute_shell"]},
        }
    ).model_dump(mode="json")

    monkeypatch.setattr(ModelChannel, "get_decrypted_api_key", lambda _channel: "test-api-key")
    monkeypatch.setattr(channel_cursor_module, "AsyncSessionLocal", AsyncSessionLocal)

    async with AsyncSessionLocal() as db:
        db.add(
            ModelChannel(
                id=1,
                name="outbound-refinement-channel",
                api_key="enc:v1:test-api-key",
                base_url="https://llm.invalid/v1",
                model_ids=[
                    {
                        "model_id": model_id,
                        "usage": "CHAT",
                        "protocol": "OPENAI",
                        "context_window_k": 32,
                        "max_tokens": 512,
                        "is_enabled": True,
                    }
                ],
            )
        )
        db.add(Profile(id=1, uid="uid", name="outbound-refinement-profile", configs=profile_configs))
        session = await db.get(ChatSession, "session")
        assert session is not None
        session.profile_id = 1
        session.llm_request_metadata = usage_before
        db.add(
            Message(
                session_id="session",
                uid="uid",
                role=MessageRole.USER,
                content=sentinel,
                profile_id=1,
                is_processed=True,
            )
        )
        await db.commit()

    payloads: list[dict[str, Any]] = []

    async def fake_post_json(_transformer, *, payload, **_kwargs):
        payloads.append(json.loads(json.dumps(payload, ensure_ascii=False)))
        response_message: dict[str, Any] = {"role": "assistant", "content": "compressed"}
        if upstream_kind == "tool_calls":
            response_message["content"] = "forbidden tool output"
            response_message["tool_calls"] = [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "execute_shell",
                        "arguments": json.dumps({"command": "echo must not run"}),
                    },
                }
            ]
        return {
            "id": "chatcmpl-outbound-refinement",
            "object": "chat.completion",
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": response_message,
                    "finish_reason": "tool_calls" if upstream_kind == "tool_calls" else "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }

    monkeypatch.setattr(OpenAIChatCompletionsTransformer, "_post_json", fake_post_json)

    event = {"event_id": "outbox:minimal-contract", "type": "proactive_reply", "content": "a" * 210}
    first = await process_outbound_text_event("uid", "session", "outbox-test", event, policy)
    if upstream_kind == "valid":
        second = await process_outbound_text_event("uid", "session", "outbox-test", event, policy)
        assert first["content"] == "compressed"
        assert second["content"] == "compressed"
        assert len(payloads) == 1
    else:
        assert first["content"] == t(MSG_WEIXIN_OPENCLAW_OUTBOUND_TEXT_REFINEMENT_FAILED)
        assert len(payloads) == policy.max_refinement_attempts
        assert len(first["content"].encode("utf-8")) <= policy.utf8_byte_limit

    expected_messages = [
        {"role": MessageRole.SYSTEM.value, "content": policy.additional_system_prompt},
        {"role": MessageRole.ASSISTANT.value, "content": "a" * 210},
        {"role": MessageRole.USER.value, "content": policy.refinement_prompt},
    ]
    for payload in payloads:
        assert payload["messages"] == expected_messages
        assert "tools" not in payload
        assert payload["tool_choice"] == "none"
        assert "prompt_cache_key" not in payload
        assert sentinel not in json.dumps(payload, ensure_ascii=False)

    async with AsyncSessionLocal() as db:
        session = await db.get(ChatSession, "session")
        assert session is not None
        assert session.llm_request_metadata == usage_before
        messages = list((await db.execute(select(Message).where(Message.session_id == "session").order_by(Message.id))).scalars())
        assert not any(message.type in {MessageType.TOOL_CALL, MessageType.TOOL_RESULT} for message in messages)
        refinement_prompts = [message for message in messages if message.type == MessageType.OUTBOUND_TEXT_REFINEMENT]
        assert len(refinement_prompts) == (1 if upstream_kind == "valid" else policy.max_refinement_attempts)
        assert [message.content for message in refinement_prompts] == [policy.refinement_prompt] * len(refinement_prompts)
        assistant_contents = [message.content for message in messages if message.role == MessageRole.ASSISTANT]
        if upstream_kind == "valid":
            assert assistant_contents == ["compressed"]
        else:
            assert assistant_contents == [t(MSG_WEIXIN_OPENCLAW_OUTBOUND_TEXT_REFINEMENT_FAILED)]


@pytest.mark.asyncio
async def test_notifier_refines_event_before_enqueueing_outbox(monkeypatch):
    processing_order = []
    enqueued_events = []
    enqueued_deliveries = []

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        assert session_id == "weixin-openclaw:user-1"
        return SimpleNamespace(source="weixin-openclaw", show_tool_calls=True)

    async def process_event(uid, session_id, source, event, policy):
        processing_order.append("process")
        assert (uid, session_id, source) == ("uid-1", "weixin-openclaw:user-1", "weixin-openclaw")
        return {**event, "content": "processed reply"}

    async def enqueue(db, **kwargs):
        processing_order.append("enqueue")
        enqueued_events.append(kwargs["event"])
        enqueued_deliveries.append(kwargs["delivery"])
        return SimpleNamespace(id=7), True

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module, "process_outbound_text_event", process_event)
    monkeypatch.setattr(notifier_module.message_platform_outbox_crud, "enqueue", enqueue)

    await notifier_module.send_session_event(
        "uid-1",
        "weixin-openclaw:user-1",
        {"type": "proactive_reply", "content": "oversized reply"},
    )

    assert processing_order == ["process", "enqueue"]
    assert enqueued_events == [{"type": "proactive_reply", "content": "processed reply"}]
    assert enqueued_deliveries == [MessagePlatformOutboxDelivery.PRIMARY]


@pytest.mark.asyncio
async def test_notifier_keeps_external_event_unchanged_when_tool_calls_are_hidden(monkeypatch):
    enqueued_events = []

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        return SimpleNamespace(source="weixin-openclaw", show_tool_calls=False)

    async def enqueue(db, **kwargs):
        enqueued_events.append(kwargs["event"])
        return SimpleNamespace(id=7), True

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module, "get_outbound_text_policy_registry", lambda: {})
    monkeypatch.setattr(notifier_module.message_platform_outbox_crud, "enqueue", enqueue)
    event = {
        "event_id": "session-reply-work:1:event",
        "type": "proactive_reply",
        "content": "final reply",
        "files": [{"id": "file-1"}],
        "history": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "call-1", "name": "lookup", "arguments": "{}"}],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "tool result"},
        ],
    }

    await notifier_module.send_session_event("uid-1", "weixin-openclaw:user-1", event)

    assert enqueued_events == [event]


@pytest.mark.asyncio
async def test_notifier_does_not_enqueue_blank_external_proactive_reply_without_files(monkeypatch):
    enqueue_calls = []

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        assert session_id == "weixin-openclaw:user-1"
        return SimpleNamespace(source="weixin-openclaw", show_tool_calls=True)

    async def enqueue(db, **kwargs):
        enqueue_calls.append(kwargs)
        return SimpleNamespace(id=7), True

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module, "get_outbound_text_policy_registry", lambda: {})
    monkeypatch.setattr(notifier_module.message_platform_outbox_crud, "enqueue", enqueue)
    await notifier_module.send_session_event(
        "uid-1",
        "weixin-openclaw:user-1",
        {"type": "proactive_reply", "content": " \n\t", "files": []},
    )

    assert enqueue_calls == []


@pytest.mark.asyncio
async def test_notifier_consumes_blank_external_proactive_reply_before_tool_output_conversion(monkeypatch):
    sentinel_policy = object()

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        assert session_id == "weixin-openclaw:user-1"
        return SimpleNamespace(source="weixin-openclaw", show_tool_calls=True)

    async def get_message_platform_language(*args, **kwargs):
        raise AssertionError("language lookup must not run for blank external proactive replies")

    def combine_tool_output(*args, **kwargs):
        raise AssertionError("tool output conversion must not run for blank external proactive replies")

    async def process_event(*args, **kwargs):
        raise AssertionError("text policy must not run for blank external proactive replies")

    async def enqueue(*args, **kwargs):
        raise AssertionError("blank external proactive replies must not be enqueued")

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module, "_get_message_platform_language", get_message_platform_language)
    monkeypatch.setattr(notifier_module, "combine_proactive_reply_tool_output", combine_tool_output)
    monkeypatch.setattr(notifier_module, "get_outbound_text_policy_registry", lambda: {"weixin-openclaw": sentinel_policy})
    monkeypatch.setattr(notifier_module, "process_outbound_text_event", process_event)
    monkeypatch.setattr(notifier_module.message_platform_outbox_crud, "enqueue", enqueue)

    await notifier_module.send_session_event(
        "uid-1",
        "weixin-openclaw:user-1",
        {
            "type": "proactive_reply",
            "content": " \n\t",
            "files": [],
            "history": [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "call-1", "name": "lookup", "arguments": "{}"}],
                }
            ],
        },
    )


@pytest.mark.asyncio
async def test_notifier_consumes_oversized_blank_external_proactive_reply_before_text_policy(monkeypatch):
    sentinel_policy = object()

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        assert session_id == "weixin-openclaw:user-1"
        return SimpleNamespace(source="weixin-openclaw", show_tool_calls=True)

    async def process_event(*args, **kwargs):
        raise AssertionError("text policy must not run for blank external proactive replies")

    async def enqueue(*args, **kwargs):
        raise AssertionError("blank external proactive replies must not be enqueued")

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module, "get_outbound_text_policy_registry", lambda: {"weixin-openclaw": sentinel_policy})
    monkeypatch.setattr(notifier_module, "process_outbound_text_event", process_event)
    monkeypatch.setattr(notifier_module.message_platform_outbox_crud, "enqueue", enqueue)

    await notifier_module.send_session_event(
        "uid-1",
        "weixin-openclaw:user-1",
        {"type": "proactive_reply", "content": " " * 3001, "files": []},
    )


@pytest.mark.asyncio
async def test_notifier_enqueues_blank_external_proactive_reply_with_files(monkeypatch):
    enqueued_events = []

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        assert session_id == "weixin-openclaw:user-1"
        return SimpleNamespace(source="weixin-openclaw", show_tool_calls=True)

    async def enqueue(db, **kwargs):
        enqueued_events.append(kwargs["event"])
        return SimpleNamespace(id=7), True

    content = " \n\t"
    files = [{"id": "file-1"}]
    event = {"type": "proactive_reply", "content": content, "files": files}
    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module, "get_outbound_text_policy_registry", lambda: {})
    monkeypatch.setattr(notifier_module.message_platform_outbox_crud, "enqueue", enqueue)

    await notifier_module.send_session_event("uid-1", "weixin-openclaw:user-1", event)

    assert len(enqueued_events) == 1
    assert enqueued_events[0]["content"] == content
    assert enqueued_events[0]["files"] == files


@pytest.mark.asyncio
async def test_notifier_notifies_web_blank_proactive_reply_without_outbox_filter(monkeypatch):
    notified_events = []

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        assert session_id == "session-1"
        return SimpleNamespace(source="http", show_tool_calls=True)

    async def notify(uid, session_id, event, **kwargs):
        assert (uid, session_id) == ("uid-1", "session-1")
        notified_events.append(event)
        return True

    content = " \n\t"
    event = {"type": "proactive_reply", "content": content, "files": []}
    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module.session_notifier, "notify", notify)

    await notifier_module.send_session_event("uid-1", "session-1", event)

    assert notified_events == [event]
    assert notified_events[0]["content"] == content


@pytest.mark.asyncio
async def test_notifier_enqueues_sanitized_stream_tool_summary_for_external_session(monkeypatch):
    enqueued_events = []

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        assert session_id == "weixin-openclaw:user-1"
        return SimpleNamespace(source="weixin-openclaw", show_tool_calls=True)

    async def enqueue(db, **kwargs):
        enqueued_events.append(kwargs["event"])
        return SimpleNamespace(id=7), True

    async def get_platform_for_session(db, *, uid, session_id, source):
        assert (uid, session_id, source) == ("uid-1", "weixin-openclaw:user-1", "weixin-openclaw")
        return SimpleNamespace(language="en")

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module.message_platform_crud, "get_platform_for_session", get_platform_for_session)
    monkeypatch.setattr(notifier_module, "get_outbound_text_policy_registry", lambda: {})
    monkeypatch.setattr(notifier_module.message_platform_outbox_crud, "enqueue", enqueue)
    event = {
        "type": "tool_start",
        "session_id": "weixin-openclaw:user-1",
        "work_id": 17,
        "event_sequence_no": 9,
        "content": " 我先检查 ",
        "tool_names": ["execute_shell", "read_text_file"],
        "arguments": {"command": "type C:\\secret.txt", "access_token": "sensitive-token"},
        "result": "sensitive tool result",
        "history": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "name": "execute_shell",
                        "arguments": '{"command": "type C:\\\\secret.txt"}',
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "sensitive history result"},
        ],
        "tool_call_id": "call-1",
    }

    locale_token = set_current_locale("zh")
    try:
        await notifier_module.send_session_stream_event("uid-1", "weixin-openclaw:user-1", event)
    finally:
        reset_current_locale(locale_token)

    assert len(enqueued_events) == 1
    enqueued_event = enqueued_events[0]
    assert enqueued_event["type"] == "proactive_reply"
    assert enqueued_event["content"] == "我先检查\n\nUsing tool:execute_shell\n\nUsing tool:read_text_file"
    assert enqueued_event["event_id"] == "stream_tool_call:17:9"
    assert enqueued_event["work_id"] == 17
    assert enqueued_event["session_id"] == "weixin-openclaw:user-1"
    serialized_event = json.dumps(enqueued_event)
    assert "arguments" not in serialized_event
    assert "result" not in serialized_event
    assert "history" not in serialized_event
    assert "tool_call_id" not in serialized_event


@pytest.mark.asyncio
async def test_notifier_ignores_stream_reasoning_events(monkeypatch):
    class UnexpectedSessionContext:
        async def __aenter__(self):
            raise AssertionError("reasoning events must not enter message-platform delivery")

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", UnexpectedSessionContext)

    await notifier_module.send_session_stream_event(
        "uid-1",
        "weixin-openclaw:user-1",
        {
            "type": "reasoning",
            "session_id": "weixin-openclaw:user-1",
            "work_id": 17,
            "event_sequence_no": 8,
            "response_id": "response-1",
            "content": "private reasoning",
        },
    )


@pytest.mark.asyncio
async def test_notifier_does_not_enqueue_stream_tool_summary_when_tool_calls_are_hidden(monkeypatch):
    enqueue_calls = []

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        assert session_id == "weixin-openclaw:user-1"
        return SimpleNamespace(source="weixin-openclaw", show_tool_calls=False)

    async def enqueue(db, **kwargs):
        enqueue_calls.append(kwargs)
        return SimpleNamespace(id=7), True

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module, "get_outbound_text_policy_registry", lambda: {})
    monkeypatch.setattr(notifier_module.message_platform_outbox_crud, "enqueue", enqueue)

    await notifier_module.send_session_stream_event(
        "uid-1",
        "weixin-openclaw:user-1",
        {
            "type": "tool_start",
            "session_id": "weixin-openclaw:user-1",
            "work_id": 17,
            "event_sequence_no": 9,
            "content": " 我先检查 ",
            "tool_names": ["execute_shell", "read_text_file"],
        },
    )

    assert enqueue_calls == []


@pytest.mark.asyncio
async def test_notifier_uses_stream_terminal_content_without_combining_tool_history(monkeypatch):
    enqueued_events = []

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        assert session_id == "weixin-openclaw:user-1"
        return SimpleNamespace(source="weixin-openclaw", show_tool_calls=True)

    async def enqueue(db, **kwargs):
        enqueued_events.append(kwargs["event"])
        return SimpleNamespace(id=7), True

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module, "get_outbound_text_policy_registry", lambda: {})
    monkeypatch.setattr(notifier_module.message_platform_outbox_crud, "enqueue", enqueue)
    event = {
        "event_id": "session-reply-work:17:event",
        "type": "proactive_reply",
        "session_id": "weixin-openclaw:user-1",
        "work_id": 17,
        "_stream_requested": True,
        "content": "最终回复",
        "files": [{"id": "file-1"}],
        "request_ids": ["request-1"],
        "history": [
            {
                "role": "assistant",
                "content": " 我先检查 ",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "name": "execute_shell",
                        "arguments": '{"command": "type C:\\\\secret.txt"}',
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "sensitive tool result"},
        ],
    }

    await notifier_module.send_session_event("uid-1", "weixin-openclaw:user-1", event)

    assert len(enqueued_events) == 1
    enqueued_event = enqueued_events[0]
    assert enqueued_event["content"] == "最终回复"
    assert t(MSG_MESSAGE_PLATFORM_TOOL_USED, name="execute_shell") not in enqueued_event["content"]
    assert "history" not in enqueued_event
    assert "_stream_requested" not in enqueued_event
    assert enqueued_event["files"] == [{"id": "file-1"}]
    assert enqueued_event["request_ids"] == ["request-1"]
    assert enqueued_event["event_id"] == "session-reply-work:17:event"
    assert enqueued_event["work_id"] == 17
    assert enqueued_event["session_id"] == "weixin-openclaw:user-1"


@pytest.mark.asyncio
async def test_notifier_combines_tool_output_before_external_text_policy(monkeypatch):
    policy_events = []
    enqueued_events = []

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        return SimpleNamespace(source="weixin-openclaw", show_tool_calls=True)

    async def process_event(uid, session_id, source, event, policy):
        policy_events.append(event)
        return event

    async def enqueue(db, **kwargs):
        enqueued_events.append(kwargs["event"])
        return SimpleNamespace(id=7), True

    async def get_platform_for_session(db, *, uid, session_id, source):
        assert (uid, session_id, source) == ("uid-1", "weixin-openclaw:user-1", "weixin-openclaw")
        return SimpleNamespace(language="zh")

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module.message_platform_crud, "get_platform_for_session", get_platform_for_session)
    monkeypatch.setattr(notifier_module, "process_outbound_text_event", process_event)
    monkeypatch.setattr(notifier_module.message_platform_outbox_crud, "enqueue", enqueue)
    event = {
        "event_id": "session-reply-work:1:event",
        "type": "proactive_reply",
        "content": "final reply",
        "files": [{"id": "file-1"}],
        "history": [
            {
                "role": "assistant",
                "content": "checking",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "name": "lookup",
                        "arguments": '{"z": 1, "a": [2]}',
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "tool result"},
        ],
    }

    locale_token = set_current_locale("en")
    try:
        await notifier_module.send_session_event("uid-1", "weixin-openclaw:user-1", event)
    finally:
        reset_current_locale(locale_token)

    assert len(policy_events) == 1
    content = policy_events[0]["content"]
    assert content == "checking\n\n使用工具:lookup\n\nfinal reply"
    assert "history" not in policy_events[0]
    assert policy_events[0]["event_id"] == "session-reply-work:1:event"
    assert policy_events[0]["files"] == [{"id": "file-1"}]
    assert enqueued_events == policy_events
    assert "history" not in enqueued_events[0]
    serialized_event = json.dumps(enqueued_events[0])
    assert "arguments" not in serialized_event
    assert "tool result" not in serialized_event


@pytest.mark.asyncio
async def test_notifier_does_not_combine_web_event_tool_output(monkeypatch):
    notified_events = []

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def get_session(db, session_id):
        return SimpleNamespace(source="http", show_tool_calls=True)

    async def notify(uid, session_id, event, **kwargs):
        notified_events.append(event)
        return True

    monkeypatch.setattr(notifier_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(notifier_module.session_crud, "get_by_session_id", get_session)
    monkeypatch.setattr(notifier_module.session_notifier, "notify", notify)
    event = {
        "type": "proactive_reply",
        "content": "final reply",
        "history": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "call-1", "name": "lookup", "arguments": "{}"}],
            }
        ],
    }

    await notifier_module.send_session_event("uid-1", "session-1", event)

    assert notified_events == [event]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"type": "audit_confirmation", "plain_text": "confirm this"}', "confirm this"),
        ('{"type": "assistant_files", "text": "file reply", "files": [{"id": "file-1"}]}', "file reply"),
    ],
)
def test_combine_tool_output_uses_structured_final_reply_text(content, expected):
    combined = combine_proactive_reply_tool_output(
        {
            "event_id": "event-1",
            "type": "proactive_reply",
            "content": content,
            "files": [{"id": "file-1"}],
            "history": [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "call-1", "name": "lookup"}],
                }
            ],
        },
        language="zh",
    )

    assert combined["content"] == f"{message_platform_t(MSG_MESSAGE_PLATFORM_TOOL_USED, language='zh', name='lookup')}\n\n{expected}"
    assert "history" not in combined
    assert combined["event_id"] == "event-1"
    assert combined["files"] == [{"id": "file-1"}]


def test_combine_tool_output_does_not_expose_reasoning_content():
    combined = combine_proactive_reply_tool_output(
        {
            "event_id": "event-1",
            "type": "proactive_reply",
            "content": "final reply",
            "history": [
                {
                    "role": "assistant",
                    "content": "tool round body",
                    "reasoning_content": "private tool reasoning",
                    "tool_calls": [
                        {"id": "call-1", "name": "search", "arguments": {"query": "MonoLight"}},
                    ],
                }
            ],
        },
        language="en",
    )

    assert "private tool reasoning" not in combined["content"]
    assert "tool round body" in combined["content"]
    assert "final reply" in combined["content"]
    assert "history" not in combined


def test_combine_tool_output_lists_multiple_tools_without_round_content():
    combined = combine_proactive_reply_tool_output(
        {
            "event_id": "event-1",
            "type": "proactive_reply",
            "content": "final reply",
            "files": [{"id": "file-1"}],
            "history": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call-1", "name": "first"},
                        {"id": "call-2", "name": "second"},
                    ],
                }
            ],
        },
        language="zh",
    )

    assert combined["content"] == (f"{message_platform_t(MSG_MESSAGE_PLATFORM_TOOL_USED, language='zh', name='first')}\n\n{message_platform_t(MSG_MESSAGE_PLATFORM_TOOL_USED, language='zh', name='second')}\n\nfinal reply")
    assert "history" not in combined
    assert combined["event_id"] == "event-1"
    assert combined["files"] == [{"id": "file-1"}]


def test_message_platform_t_uses_explicit_platform_language():
    chinese_locale_token = set_current_locale("en")
    try:
        assert message_platform_t(MSG_MESSAGE_PLATFORM_TOOL_USED, language="zh", name="lookup") == "使用工具:lookup"
        assert message_platform_t(MSG_MESSAGE_PLATFORM_TOOL_USED, language=None, name="lookup") == "使用工具:lookup"
        assert message_platform_t(MSG_MESSAGE_PLATFORM_TOOL_USED, language="invalid", name="lookup") == "使用工具:lookup"
    finally:
        reset_current_locale(chinese_locale_token)

    english_locale_token = set_current_locale("zh")
    try:
        assert message_platform_t(MSG_MESSAGE_PLATFORM_TOOL_USED, language="en", name="lookup") == "Using tool:lookup"
    finally:
        reset_current_locale(english_locale_token)


@pytest.mark.asyncio
async def test_claim_is_atomic_and_requires_matching_owner_to_complete():
    async with AsyncSessionLocal() as db:
        item, _ = await message_platform_outbox_crud.enqueue(
            db,
            dedupe_key="claim-key",
            uid="uid",
            session_id="session",
            source="outbox-test",
            event={"type": "proactive_reply"},
        )

    async with AsyncSessionLocal() as db:
        claimed = await message_platform_outbox_crud.try_claim(db, item_id=item.id, worker_id="worker-a")
    async with AsyncSessionLocal() as db:
        duplicate_claim = await message_platform_outbox_crud.try_claim(db, item_id=item.id, worker_id="worker-b")
        wrong_owner_marked = await message_platform_outbox_crud.mark_sent(db, item_id=item.id, worker_id="worker-b")
        correct_owner_marked = await message_platform_outbox_crud.mark_sent(db, item_id=item.id, worker_id="worker-a")

    assert claimed is not None
    assert claimed.status == MessagePlatformOutboxStatus.PROCESSING
    assert claimed.attempt_count == 1
    assert duplicate_claim is None
    assert wrong_owner_marked is False
    assert correct_owner_marked is True


@pytest.mark.asyncio
async def test_expired_processing_item_can_be_reclaimed():
    async with AsyncSessionLocal() as db:
        item, _ = await message_platform_outbox_crud.enqueue(
            db,
            dedupe_key="expired-key",
            uid="uid",
            session_id="session",
            source="outbox-test",
            event={"type": "proactive_reply"},
        )
        first_claim = await message_platform_outbox_crud.try_claim(db, item_id=item.id, worker_id="worker-a")
        assert first_claim is not None
        await db.execute(update(MessagePlatformOutbox).where(MessagePlatformOutbox.id == item.id).values(lock_until=get_local_time() - timedelta(seconds=1)))
        await db.commit()

    async with AsyncSessionLocal() as db:
        second_claim = await message_platform_outbox_crud.try_claim(db, item_id=item.id, worker_id="worker-b")

    assert second_claim is not None
    assert second_claim.locked_by == "worker-b"
    assert second_claim.attempt_count == 2


@pytest.mark.asyncio
async def test_cleanup_removes_only_expired_terminal_items():
    now = get_local_time()
    expired_sent = MessagePlatformOutbox(
        dedupe_key="expired-sent",
        uid="uid",
        session_id="session",
        source="outbox-test",
        event={},
        status=MessagePlatformOutboxStatus.SENT,
        created_at=now - timedelta(days=10),
        sent_at=now - timedelta(days=8),
    )
    recent_sent = MessagePlatformOutbox(
        dedupe_key="recent-sent",
        uid="uid",
        session_id="session",
        source="outbox-test",
        event={},
        status=MessagePlatformOutboxStatus.SENT,
        sent_at=now,
    )
    expired_failed = MessagePlatformOutbox(
        dedupe_key="expired-failed",
        uid="uid",
        session_id="session",
        source="outbox-test",
        event={},
        status=MessagePlatformOutboxStatus.FAILED,
        created_at=now - timedelta(days=31),
    )
    pending = MessagePlatformOutbox(
        dedupe_key="old-pending",
        uid="uid",
        session_id="session",
        source="outbox-test",
        event={},
        status=MessagePlatformOutboxStatus.PENDING,
        created_at=now - timedelta(days=60),
    )
    async with AsyncSessionLocal() as db:
        db.add_all([expired_sent, recent_sent, expired_failed, pending])
        await db.commit()
        deleted_count = await message_platform_outbox_crud.cleanup_terminal_items(db)

    async with AsyncSessionLocal() as db:
        remaining_keys = {item.dedupe_key for item in (await db.execute(select(MessagePlatformOutbox))).scalars().all()}

    assert deleted_count == 2
    assert remaining_keys == {"recent-sent", "old-pending"}


@pytest.mark.asyncio
async def test_manager_requeues_failed_delivery_then_marks_terminal_failure():
    handler = DeliveringHandler(send_result=False)
    manager = MessagePlatformPollingManager((handler,))

    async with AsyncSessionLocal() as db:
        item, _ = await message_platform_outbox_crud.enqueue(
            db,
            dedupe_key="retry-key",
            uid="uid",
            session_id="session",
            source="outbox-test",
            event={"type": "proactive_reply"},
        )

    await manager.process_outbox_batch()
    async with AsyncSessionLocal() as db:
        retried_item = await message_platform_outbox_crud.get(db, item.id)
        assert retried_item is not None
        assert retried_item.status == MessagePlatformOutboxStatus.PENDING
        assert retried_item.attempt_count == 1
        await db.execute(
            update(MessagePlatformOutbox)
            .where(MessagePlatformOutbox.id == item.id)
            .values(
                status=MessagePlatformOutboxStatus.PROCESSING,
                locked_by=manager._worker_id,
                attempt_count=5,
            )
        )
        await db.commit()
        terminal_item = await message_platform_outbox_crud.get(db, item.id)

    assert terminal_item is not None
    await manager._deliver_outbox_item(terminal_item)

    async with AsyncSessionLocal() as db:
        failed_item = await message_platform_outbox_crud.get(db, item.id)

    assert failed_item is not None
    assert failed_item.status == MessagePlatformOutboxStatus.FAILED
    assert failed_item.last_error


@pytest.mark.asyncio
async def test_primary_outbox_delivery_does_not_enqueue_completed_auxiliary_delivery():
    async with AsyncSessionLocal() as db:
        session = await db.get(ChatSession, "session")
        assert session is not None
        session.source = "outbox-test"
        await db.commit()

    event = {
        "event_id": "outbox-primary-auxiliary:event",
        "type": "proactive_reply",
        "content": "reply",
    }
    await notifier_module.send_session_event("uid", "session", event)

    handler = DeliveringHandler()
    manager = MessagePlatformPollingManager((handler,))

    async with AsyncSessionLocal() as db:
        primary_item = (
            await db.execute(
                select(MessagePlatformOutbox).where(
                    MessagePlatformOutbox.uid == "uid",
                    MessagePlatformOutbox.session_id == "session",
                    MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.PRIMARY,
                )
            )
        ).scalar_one()
        assert primary_item.event == event
        assert primary_item.status == MessagePlatformOutboxStatus.PENDING

    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.PRIMARY) == 1
    assert handler.sent_events == [event]

    async with AsyncSessionLocal() as db:
        outbox_items = list((await db.execute(select(MessagePlatformOutbox).where(MessagePlatformOutbox.uid == "uid", MessagePlatformOutbox.session_id == "session").order_by(MessagePlatformOutbox.id))).scalars().all())
    assert len(outbox_items) == 1
    primary_item = outbox_items[0]
    assert primary_item.delivery == MessagePlatformOutboxDelivery.PRIMARY
    assert primary_item.status == MessagePlatformOutboxStatus.SENT
    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 0
    assert handler.sent_events == [event]


@pytest.mark.asyncio
async def test_update_claimed_notifies_capacity_until_last_foreground_work_completes(monkeypatch):
    notified_events = []

    async with AsyncSessionLocal() as db:
        first_work, first_created = await session_reply_work_item_crud.enqueue(
            db,
            uid="uid",
            session_id="session",
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="first-notification-source",
            dedupe_key="first-notification-work",
            commit=False,
        )
        second_work, second_created = await session_reply_work_item_crud.enqueue(
            db,
            uid="uid",
            session_id="session",
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="second-notification-source",
            dedupe_key="second-notification-work",
            commit=False,
        )
        assert first_created is True
        assert second_created is True
        assert first_work.id is not None
        assert second_work.id is not None
        first_work.status = SessionReplyWorkStatus.RUNNING
        first_work.locked_by = "first-notification-worker"
        first_work.lock_until = 2_000_000_000
        second_work.status = SessionReplyWorkStatus.RUNNING
        second_work.locked_by = "second-notification-worker"
        second_work.lock_until = 2_000_000_000
        db.add_all([first_work, second_work])
        await db.commit()

    def _collect_notification(_db, _topic, *, event, **_kwargs):
        notified_events.append(event)

    monkeypatch.setattr(reply_work_common_module, "notify_after_commit", _collect_notification)

    async with AsyncSessionLocal() as db:
        assert await session_reply_work_item_crud.update_claimed(
            db,
            work_id=first_work.id,
            worker_id="first-notification-worker",
            values={
                "status": SessionReplyWorkStatus.SUCCEEDED,
                "locked_by": None,
                "lock_until": None,
            },
        )

    assert notified_events == ["capacity"]

    async with AsyncSessionLocal() as db:
        assert await session_reply_work_item_crud.update_claimed(
            db,
            work_id=second_work.id,
            worker_id="second-notification-worker",
            values={
                "status": SessionReplyWorkStatus.SUCCEEDED,
                "locked_by": None,
                "lock_until": None,
            },
        )

    assert notified_events[-1] == "idle"
    assert notified_events == ["capacity", "idle"]


@pytest.mark.asyncio
async def test_auxiliary_reply_activity_refresh_reads_current_queue_state_when_delivered():
    handler = DeliveringHandler()
    manager = MessagePlatformPollingManager((handler,))

    async with AsyncSessionLocal() as db:
        session = await db.get(ChatSession, "session")
        assert session is not None
        session.source = "outbox-test"
        busy_work, created = await session_reply_work_item_crud.enqueue(
            db,
            uid="uid",
            session_id="session",
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="busy-refresh-source",
            dedupe_key="busy-refresh-work",
            commit=False,
        )
        assert created is True
        assert busy_work.id is not None
        busy_work.status = SessionReplyWorkStatus.RUNNING
        busy_work.locked_by = "busy-refresh-worker"
        busy_work.lock_until = 2_000_000_000
        db.add(busy_work)
        await db.commit()

    await manager._enqueue_active_reply_activity_refreshes()

    async with AsyncSessionLocal() as db:
        refresh_item = (
            await db.execute(
                select(MessagePlatformOutbox).where(
                    MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.AUXILIARY,
                    MessagePlatformOutbox.session_id == "session",
                )
            )
        ).scalar_one()
        assert refresh_item.event["type"] == "reply_activity_refresh"
        assert refresh_item.event["event_id"].startswith("reply_activity:reconcile:active:uid:session:")
        refresh_event_id = refresh_item.event["event_id"]
        assert await session_reply_work_item_crud.mark_terminal(
            db,
            work_id=busy_work.id,
            worker_id="busy-refresh-worker",
            status=SessionReplyWorkStatus.SUCCEEDED,
        )

    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 1
    assert handler.sent_events == [
        {
            "event_id": refresh_event_id,
            "type": "reply_activity",
            "phase": "completed",
        }
    ]

    async with AsyncSessionLocal() as db:
        sent_refresh = await message_platform_outbox_crud.get(db, refresh_item.id)
        assert sent_refresh is not None
        assert sent_refresh.status == MessagePlatformOutboxStatus.SENT
        assert sent_refresh.event == {
            "event_id": refresh_event_id,
            "type": "reply_activity",
            "phase": "completed",
        }
        ready_work, created = await session_reply_work_item_crud.enqueue(
            db,
            uid="uid",
            session_id="session",
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="ready-refresh-source",
            dedupe_key="ready-refresh-work",
        )
        assert created is True
        assert ready_work.status == SessionReplyWorkStatus.READY_FOR_LLM

    await manager._enqueue_auxiliary_event(
        "uid",
        "session",
        {
            "event_id": "reply-activity-refresh-after-ready",
            "type": "reply_activity_refresh",
        },
    )

    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 1
    assert handler.sent_events[-1] == {
        "event_id": "reply-activity-refresh-after-ready",
        "type": "reply_activity",
        "phase": "thinking",
    }


@pytest.mark.parametrize(
    ("first_send_result", "expected_first_status"),
    [
        (True, MessagePlatformOutboxStatus.SENT),
        (False, MessagePlatformOutboxStatus.FAILED),
    ],
    ids=["first-send-succeeded", "first-send-failed"],
)
@pytest.mark.asyncio
async def test_auxiliary_reply_activity_refresh_requeues_when_ready_work_arrives_during_send(
    first_send_result,
    expected_first_status,
    monkeypatch,
):
    handler = DeliveringHandler(send_result=first_send_result)
    manager = MessagePlatformPollingManager((handler,))
    initial_refresh_event = {
        "event_id": "reply-activity-refresh-initial-idle",
        "type": "reply_activity_refresh",
    }

    async def _list_refreshes():
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(MessagePlatformOutbox)
                .where(
                    MessagePlatformOutbox.uid == "uid",
                    MessagePlatformOutbox.session_id == "session",
                    MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.AUXILIARY,
                )
                .order_by(MessagePlatformOutbox.id)
            )
            return list(result.scalars().all())

    async with AsyncSessionLocal() as db:
        session = await db.get(ChatSession, "session")
        assert session is not None
        session.source = "outbox-test"
        await db.commit()

    await manager._enqueue_auxiliary_event("uid", "session", initial_refresh_event)

    initial_refreshes = await _list_refreshes()
    assert len(initial_refreshes) == 1
    initial_refresh = initial_refreshes[0]
    assert initial_refresh.event == initial_refresh_event
    assert initial_refresh.status == MessagePlatformOutboxStatus.PENDING
    initial_refresh_id = initial_refresh.id

    send_started = asyncio.Event()
    resume_send = asyncio.Event()
    send_session_event = manager.send_session_event

    async def _pause_send(uid, session_id, source, event):
        send_started.set()
        await resume_send.wait()
        return await send_session_event(uid, session_id, source, event)

    monkeypatch.setattr(manager, "send_session_event", _pause_send)
    delivery_task = asyncio.create_task(manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY))
    try:
        await asyncio.wait_for(send_started.wait(), timeout=5)

        async with AsyncSessionLocal() as db:
            ready_work, created = await session_reply_work_item_crud.enqueue(
                db,
                uid="uid",
                session_id="session",
                profile_id=1,
                work_type=SessionReplyWorkType.FOREGROUND_REPLY,
                source_type=SessionReplySourceType.USER_MESSAGE,
                source_id="refresh-during-send-ready-source",
                dedupe_key="refresh-during-send-ready-work",
            )
        assert created is True
        assert ready_work.status == SessionReplyWorkStatus.READY_FOR_LLM

        await manager._enqueue_auxiliary_event(
            "uid",
            "session",
            {
                "event_id": "reply-activity-refresh-during-send-first",
                "type": "reply_activity_refresh",
            },
        )
        await manager._enqueue_auxiliary_event(
            "uid",
            "session",
            {
                "event_id": "reply-activity-refresh-during-send-second",
                "type": "reply_activity_refresh",
            },
        )

        refreshes_during_send = await _list_refreshes()
        assert len(refreshes_during_send) == 2
        assert refreshes_during_send[0].id == initial_refresh_id
        assert [item.status for item in refreshes_during_send] == [
            MessagePlatformOutboxStatus.PROCESSING,
            MessagePlatformOutboxStatus.PENDING,
        ]
        assert refreshes_during_send[1].event["type"] == "reply_activity_refresh"
    finally:
        resume_send.set()
        processed_count = await delivery_task

    assert processed_count == 1
    handler.send_result = True
    expected_first_event = initial_refresh_event
    if first_send_result:
        expected_first_event = {
            "event_id": initial_refresh_event["event_id"],
            "type": "reply_activity",
            "phase": "completed",
        }

    refreshes_after_first_send = await _list_refreshes()
    assert len(refreshes_after_first_send) == 2
    assert [item.status for item in refreshes_after_first_send] == [expected_first_status, MessagePlatformOutboxStatus.PENDING]
    assert refreshes_after_first_send[0].event == expected_first_event
    assert refreshes_after_first_send[0].attempt_count == 1
    assert refreshes_after_first_send[1].event["type"] == "reply_activity_refresh"
    pending_refresh_event_id = refreshes_after_first_send[1].event["event_id"]

    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 1

    final_refreshes = await _list_refreshes()

    assert len(final_refreshes) == 2
    assert [item.status for item in final_refreshes] == [expected_first_status, MessagePlatformOutboxStatus.SENT]
    assert final_refreshes[0].event == expected_first_event
    assert final_refreshes[0].attempt_count == 1
    assert final_refreshes[1].event == {
        "event_id": pending_refresh_event_id,
        "type": "reply_activity",
        "phase": "thinking",
    }
    expected_sent_events = [
        {
            "event_id": initial_refresh_event["event_id"],
            "type": "reply_activity",
            "phase": "completed",
        },
        {
            "event_id": pending_refresh_event_id,
            "type": "reply_activity",
            "phase": "thinking",
        },
    ]
    assert handler.sent_events == expected_sent_events
    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 0
    assert handler.sent_events == expected_sent_events


@pytest.mark.asyncio
async def test_outbox_loop_enqueues_reply_activity_refresh_for_session_reply_notification(monkeypatch):
    uid = "notification-refresh-uid"
    session_id = "notification-refresh-session"

    async with AsyncSessionLocal() as db:
        db.add(ChatSession(session_id=session_id, uid=uid, source="outbox-test"))
        ready_work, created = await session_reply_work_item_crud.enqueue(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="notification-refresh-source",
            dedupe_key="notification-refresh-work",
        )
        assert created is True
        assert ready_work.status == SessionReplyWorkStatus.READY_FOR_LLM

    handler = DeliveringHandler()
    manager = MessagePlatformPollingManager((handler,))
    inbox = NotificationInbox()
    assert inbox.take().full_scan is True
    manager._outbox_inbox = inbox
    notification = Notification(
        notification_id="notification-refresh",
        topic=NotificationTopic.SESSION_REPLY,
        event="ready",
        source="outbox-test",
        scope=NotificationScope(uid=uid, session_id=session_id),
    )
    inbox.wake(notification)

    async def _stop_after_wait(_timeout):
        manager._stopping = True
        return False

    monkeypatch.setattr(inbox, "wait", _stop_after_wait)
    await manager._outbox_loop()

    notification_event_id = "reply_activity_refresh:notification-refresh"
    async with AsyncSessionLocal() as db:
        auxiliary_items = (
            (
                await db.execute(
                    select(MessagePlatformOutbox).where(
                        MessagePlatformOutbox.uid == uid,
                        MessagePlatformOutbox.session_id == session_id,
                        MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.AUXILIARY,
                    )
                )
            )
            .scalars()
            .all()
        )
        notification_refresh_items = [item for item in auxiliary_items if item.event.get("type") == "reply_activity_refresh" and item.event.get("event_id") == notification_event_id]
        assert len(notification_refresh_items) == 1
        refresh_item = notification_refresh_items[0]
        assert refresh_item.delivery == MessagePlatformOutboxDelivery.AUXILIARY
        assert refresh_item.event == {
            "event_id": notification_event_id,
            "type": "reply_activity_refresh",
        }
        assert refresh_item.status == MessagePlatformOutboxStatus.PENDING

    manager._stopping = False
    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 1
    assert handler.sent_events == [
        {
            "event_id": notification_event_id,
            "type": "reply_activity",
            "phase": "thinking",
        }
    ]


@pytest.mark.asyncio
async def test_outbox_loop_enqueues_reply_activity_refresh_for_idle_session_reply_notification(monkeypatch):
    uid = "idle-notification-uid"
    session_id = "idle-notification-session"
    notification_id = "idle-notification"

    async with AsyncSessionLocal() as db:
        db.add(ChatSession(session_id=session_id, uid=uid, source="outbox-test"))
        await db.commit()

    handler = DeliveringHandler()
    manager = MessagePlatformPollingManager((handler,))
    inbox = NotificationInbox()
    assert inbox.take().full_scan is True
    manager._outbox_inbox = inbox
    notification = Notification(
        notification_id=notification_id,
        topic=NotificationTopic.SESSION_REPLY,
        event="idle",
        source="outbox-test",
        scope=NotificationScope(uid=uid, session_id=session_id),
    )
    inbox.wake(notification)

    async def _stop_after_wait(_timeout):
        manager._stopping = True
        return False

    monkeypatch.setattr(inbox, "wait", _stop_after_wait)
    await manager._outbox_loop()

    expected_refresh_event = {
        "event_id": f"reply_activity_refresh:{notification_id}",
        "type": "reply_activity_refresh",
    }
    async with AsyncSessionLocal() as db:
        auxiliary_items = (
            (
                await db.execute(
                    select(MessagePlatformOutbox).where(
                        MessagePlatformOutbox.uid == uid,
                        MessagePlatformOutbox.session_id == session_id,
                        MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.AUXILIARY,
                    )
                )
            )
            .scalars()
            .all()
        )
        notification_refresh_items = [item for item in auxiliary_items if item.event.get("type") == "reply_activity_refresh" and item.event.get("event_id") == expected_refresh_event["event_id"]]
        assert len(notification_refresh_items) == 1
        auxiliary_item = notification_refresh_items[0]
        assert auxiliary_item.event == expected_refresh_event
        assert auxiliary_item.status == MessagePlatformOutboxStatus.PENDING

    manager._stopping = False
    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 1
    assert handler.sent_events == [
        {
            "event_id": expected_refresh_event["event_id"],
            "type": "reply_activity",
            "phase": "completed",
        }
    ]


@pytest.mark.asyncio
async def test_reply_activity_reconciliation_recovers_stale_thinking_and_skips_ready_work():
    uid = "reconcile-idle-uid"
    session_id = "reconcile-idle-session"
    ready_uid = "reconcile-ready-uid"
    ready_session_id = "reconcile-ready-session"
    handler = DeliveringHandler()
    manager = MessagePlatformPollingManager((handler,))

    async with AsyncSessionLocal() as db:
        session = await db.get(ChatSession, "session")
        assert session is not None
        session.source = "outbox-test"
        db.add(ChatSession(session_id=session_id, uid=uid, source="outbox-test"))
        db.add(ChatSession(session_id=ready_session_id, uid=ready_uid, source="outbox-test"))
        await db.commit()

    thinking_event = {
        "event_id": "reconcile-idle-thinking",
        "type": "reply_activity",
        "phase": "thinking",
    }
    async with AsyncSessionLocal() as db:
        thinking_item, created = await message_platform_outbox_crud.enqueue(
            db,
            dedupe_key="reconcile-idle-thinking",
            uid=uid,
            session_id=session_id,
            source="outbox-test",
            event=thinking_event,
            delivery=MessagePlatformOutboxDelivery.AUXILIARY,
        )
    assert created is True
    assert thinking_item.id is not None
    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 1

    async with AsyncSessionLocal() as db:
        sent_thinking = await message_platform_outbox_crud.get(db, thinking_item.id)
    assert sent_thinking is not None
    assert sent_thinking.status == MessagePlatformOutboxStatus.SENT
    assert sent_thinking.event == thinking_event

    await manager._enqueue_reply_activity_reconciliation()

    async with AsyncSessionLocal() as db:
        refresh_items = list(
            (
                await db.execute(
                    select(MessagePlatformOutbox).where(
                        MessagePlatformOutbox.uid == uid,
                        MessagePlatformOutbox.session_id == session_id,
                        MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.AUXILIARY,
                    )
                )
            )
            .scalars()
            .all()
        )
    refresh_items = [item for item in refresh_items if item.event.get("type") == "reply_activity_refresh"]
    assert len(refresh_items) == 1
    refresh_item = refresh_items[0]
    assert refresh_item.event["event_id"].startswith("reply_activity:reconcile:idle:reconcile-idle-thinking:")
    assert refresh_item.event["type"] == "reply_activity_refresh"
    assert refresh_item.status == MessagePlatformOutboxStatus.PENDING

    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 1
    completed_event = {
        "event_id": refresh_item.event["event_id"],
        "type": "reply_activity",
        "phase": "completed",
    }
    assert handler.sent_events == [thinking_event, completed_event]

    async with AsyncSessionLocal() as db:
        sent_refresh = await message_platform_outbox_crud.get(db, refresh_item.id)
    assert sent_refresh is not None
    assert sent_refresh.status == MessagePlatformOutboxStatus.SENT
    assert sent_refresh.event == completed_event

    ready_thinking_event = {
        "event_id": "reconcile-ready-thinking",
        "type": "reply_activity",
        "phase": "thinking",
    }
    async with AsyncSessionLocal() as db:
        ready_work, created = await session_reply_work_item_crud.enqueue(
            db,
            uid=ready_uid,
            session_id=ready_session_id,
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="reconcile-ready-source",
            dedupe_key="reconcile-ready-work",
        )
        assert created is True
        assert ready_work.status == SessionReplyWorkStatus.READY_FOR_LLM
        ready_thinking_item, created = await message_platform_outbox_crud.enqueue(
            db,
            dedupe_key="reconcile-ready-thinking",
            uid=ready_uid,
            session_id=ready_session_id,
            source="outbox-test",
            event=ready_thinking_event,
            delivery=MessagePlatformOutboxDelivery.AUXILIARY,
        )
        assert created is True

    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 1
    assert handler.sent_events[-1] == ready_thinking_event
    await manager._enqueue_reply_activity_reconciliation()

    async with AsyncSessionLocal() as db:
        ready_session_items = list(
            (
                await db.execute(
                    select(MessagePlatformOutbox).where(
                        MessagePlatformOutbox.uid == ready_uid,
                        MessagePlatformOutbox.session_id == ready_session_id,
                        MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.AUXILIARY,
                    )
                )
            )
            .scalars()
            .all()
        )
        sent_ready_thinking = await message_platform_outbox_crud.get(db, ready_thinking_item.id)
    assert sent_ready_thinking is not None
    assert sent_ready_thinking.status == MessagePlatformOutboxStatus.SENT
    assert not any(item.event.get("type") == "reply_activity_refresh" for item in ready_session_items)


@pytest.mark.asyncio
async def test_auxiliary_outbox_delivery_failure_is_terminal_and_not_retried():
    handler = DeliveringHandler(send_result=False)
    manager = MessagePlatformPollingManager((handler,))
    event = {
        "event_id": "auxiliary-delivery-failure",
        "type": "reply_activity",
        "phase": "thinking",
    }

    async with AsyncSessionLocal() as db:
        item, created = await message_platform_outbox_crud.enqueue(
            db,
            dedupe_key="auxiliary-delivery-failure",
            uid="uid",
            session_id="session",
            source="outbox-test",
            event=event,
            delivery=MessagePlatformOutboxDelivery.AUXILIARY,
        )

    assert created is True
    assert item.id is not None
    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 1

    async with AsyncSessionLocal() as db:
        failed_item = await message_platform_outbox_crud.get(db, item.id)

    assert failed_item is not None
    assert failed_item.status == MessagePlatformOutboxStatus.FAILED
    assert failed_item.attempt_count == 1
    assert handler.sent_events == [event]
    assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 0
    assert handler.sent_events == [event]


@pytest.mark.asyncio
async def test_notifier_ignores_auxiliary_enqueue_failure_but_propagates_primary_failure(monkeypatch):
    async with AsyncSessionLocal() as db:
        session = await db.get(ChatSession, "session")
        assert session is not None
        session.source = "outbox-test"
        await db.commit()

    async def _fail_enqueue(*args, **kwargs):
        raise RuntimeError("outbox enqueue failed")

    monkeypatch.setattr(notifier_module.message_platform_outbox_crud, "enqueue", _fail_enqueue)

    await notifier_module.send_session_event(
        "uid",
        "session",
        {"event_id": "outbox-auxiliary-failure", "type": "reply_activity", "phase": "thinking"},
    )

    with pytest.raises(RuntimeError, match="outbox enqueue failed"):
        await notifier_module.send_session_event(
            "uid",
            "session",
            {"event_id": "outbox-primary-failure", "type": "proactive_reply", "content": "reply"},
        )


@pytest.mark.asyncio
async def test_notifier_and_manager_preserve_long_error_across_delivery_and_retries():
    handler = DeliveringHandler(send_result=False)
    handler.sources = frozenset({"weixin-openclaw"})
    manager = MessagePlatformPollingManager((handler,))
    raw_error = "错" * 999 + "\U00020000" + " private raw details" * 200
    prefix = "错" * 999
    event = {
        "event_id": "session-reply-work:17:error",
        "type": "proactive_reply_error",
        "content": raw_error,
        "message": raw_error,
        "error": raw_error,
        "work_id": 17,
        "request_ids": ["request-17-a", "request-17-b"],
    }
    saved_event = {**event, "content": prefix}
    assert len(raw_error.encode("utf-8")) > WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT

    async with AsyncSessionLocal() as db:
        default_settings = await system_setting_crud.get_runtime_settings(db)
        assert default_settings.show_error_details is True
        session = await db.get(ChatSession, "session")
        assert session is not None
        session.source = "weixin-openclaw"
        await db.commit()

    await notifier_module.send_session_event("uid", "session", event)

    async with AsyncSessionLocal() as db:
        item = (
            await db.execute(
                select(MessagePlatformOutbox).where(
                    MessagePlatformOutbox.uid == "uid",
                    MessagePlatformOutbox.session_id == "session",
                )
            )
        ).scalar_one()
        assert item.event == saved_event
        assert item.event["content"] == prefix
        assert len(item.event["content"].encode("utf-8")) <= WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT
        assert item.event["message"] == item.event["error"] == raw_error
        assert event == {**saved_event, "content": raw_error}
        assert item.source == "weixin-openclaw"
        outbox_id = item.id
        dedupe_key = item.dedupe_key
        assert outbox_id is not None

    hint1 = "Friendly failure message 1"
    async with AsyncSessionLocal() as db:
        await system_setting_crud.update_runtime_settings(
            db,
            SystemRuntimeSettings(show_error_details=False, custom_error_message=hint1),
        )

    assert await manager.process_outbox_batch() == 1
    assert len(handler.sent_events) == 1
    assert handler.sent_events[-1] == {
        **event,
        "content": hint1,
        "message": hint1,
        "error": hint1,
    }
    async with AsyncSessionLocal() as db:
        first_retry = await message_platform_outbox_crud.get(db, outbox_id)
    assert first_retry is not None
    assert first_retry.event == saved_event
    assert first_retry.status == MessagePlatformOutboxStatus.PENDING
    assert first_retry.attempt_count == 1

    hint2 = "Friendly failure message 2"
    async with AsyncSessionLocal() as db:
        await system_setting_crud.update_runtime_settings(
            db,
            SystemRuntimeSettings(show_error_details=False, custom_error_message=hint2),
        )
        await db.execute(update(MessagePlatformOutbox).where(MessagePlatformOutbox.id == outbox_id).values(next_attempt_at=get_local_time() - timedelta(seconds=1)))
        await db.commit()

    assert await manager.process_outbox_batch() == 1
    assert len(handler.sent_events) == 2
    assert handler.sent_events[-1] == {
        **event,
        "content": hint2,
        "message": hint2,
        "error": hint2,
    }
    async with AsyncSessionLocal() as db:
        second_retry = await message_platform_outbox_crud.get(db, outbox_id)
    assert second_retry is not None
    assert second_retry.event == saved_event
    assert second_retry.status == MessagePlatformOutboxStatus.PENDING
    assert second_retry.attempt_count == 2

    handler.send_result = True
    async with AsyncSessionLocal() as db:
        await system_setting_crud.update_runtime_settings(
            db,
            SystemRuntimeSettings(show_error_details=True, custom_error_message=hint2),
        )
        await db.execute(update(MessagePlatformOutbox).where(MessagePlatformOutbox.id == outbox_id).values(next_attempt_at=get_local_time() - timedelta(seconds=1)))
        await db.commit()

    assert await manager.process_outbox_batch() == 1
    assert len(handler.sent_events) == 3
    assert handler.sent_events[-1] == saved_event
    async with AsyncSessionLocal() as db:
        sent_item = await message_platform_outbox_crud.get(db, outbox_id)
    assert sent_item is not None
    assert sent_item.event == saved_event
    assert event == {**saved_event, "content": raw_error}
    assert sent_item.status == MessagePlatformOutboxStatus.SENT
    assert sent_item.attempt_count == 3
    assert sent_item.dedupe_key == dedupe_key
    assert sent_item.uid == "uid"
    assert sent_item.session_id == "session"
    assert sent_item.source == "weixin-openclaw"


def test_retry_delay_uses_capped_exponential_backoff():
    assert [calculate_retry_delay_seconds(attempt) for attempt in (1, 2, 3, 4, 5, 10)] == [5, 10, 20, 40, 80, 300]


def test_outbox_lease_exceeds_delivery_timeout():
    assert OUTBOX_LEASE_SECONDS > OUTBOX_DELIVERY_TIMEOUT_SECONDS


def test_outbox_event_normalization_converts_non_json_values():
    timestamp = datetime(2026, 7, 10, tzinfo=UTC)

    normalized = normalize_outbox_event({"type": "proactive_reply", "created_at": timestamp})

    assert normalized == {"type": "proactive_reply", "created_at": "2026-07-10 00:00:00+00:00"}


def test_dedupe_key_is_stable_and_event_sensitive():
    event = {"type": "proactive_reply", "content": "done"}
    reordered_event = {"content": "done", "type": "proactive_reply"}
    changed_event = {**event, "content": "changed"}

    first = build_outbox_dedupe_key("uid", "session", "outbox-test", event)
    second = build_outbox_dedupe_key("uid", "session", "outbox-test", reordered_event)
    changed = build_outbox_dedupe_key("uid", "session", "outbox-test", changed_event)

    assert first == second
    assert first != changed


def test_dedupe_key_uses_stable_background_task_identity():
    first_event = {
        "type": "proactive_reply",
        "source": "background_task",
        "background_task_id": 42,
        "content": "first content",
    }
    repeated_event = {**first_event, "content": "regenerated content"}

    first = build_outbox_dedupe_key("uid", "session", "outbox-test", first_event)
    repeated = build_outbox_dedupe_key("uid", "session", "outbox-test", repeated_event)

    assert first == repeated


def test_dedupe_key_distinguishes_scheduled_task_runs():
    first_run = {
        "type": "proactive_reply",
        "source": "scheduled_task",
        "scheduled_task_id": 7,
        "trigger_message_id": 100,
    }
    second_run = {**first_run, "trigger_message_id": 101}

    first = build_outbox_dedupe_key("uid", "session", "outbox-test", first_run)
    second = build_outbox_dedupe_key("uid", "session", "outbox-test", second_run)

    assert first != second
