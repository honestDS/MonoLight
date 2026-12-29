import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.adapters.weixin_openclaw import media
from app.adapters.weixin_openclaw.adapter import WeixinOpenClawAdapter
from app.adapters.weixin_openclaw.client import WeixinOpenClawClient
from app.adapters.weixin_openclaw.config import WeixinOpenClawConfig
from app.adapters.weixin_openclaw.constants import (
    WEIXIN_OPENCLAW_OUTBOUND_TEXT_ASCII_CHAR_LIMIT,
    WEIXIN_OPENCLAW_OUTBOUND_TEXT_CHINESE_CHAR_LIMIT,
    WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT,
)
from app.adapters.weixin_openclaw.message import extract_text_and_attachments, merge_message_pair
from app.adapters.weixin_openclaw.schemas import WeixinOpenClawChatResult, WeixinOpenClawMessage
from app.core.constants import ERR_FILE_ARGUMENT_INVALID, ERR_SESSION_NO_PERMISSION
from app.core.exceptions import ForbiddenException, ParameterException
from app.core.i18n import t
from app.core.log import logger
from app.core.message_platforms.base import UnsupportedMessagePlatformEvent
from app.core.message_platforms.weixin_openclaw import WeixinOpenClawPlatformHandler
from app.core.prompts import WEIXIN_OPENCLAW_CONCISE_OUTPUT_SYSTEM_PROMPT
from app.core.utils.context_messages import to_jsonable
from app.core.utils.dispatcher.markdown_instruction import materialize_user_environment_prompts
from app.models.message import InternalMessage, MessageRole
from app.models.message_platform import MessagePlatformStatus


class InboundMediaAdapter:
    async def resolve_inbound_image(self, item):
        return Path("temp/temp_owner/inbound.jpg")

    async def resolve_inbound_file(self, item):
        return None


@pytest.mark.parametrize(
    "owner_uid",
    [
        "",
        " \t\n",
        None,
        ".",
        "..",
        "owner/child",
        "owner\\child",
        "bad\x00uid",
        "C:\\owner",
    ],
    ids=["empty", "whitespace", "none", "dot", "dot-dot", "posix-separator", "windows-separator", "nul", "windows-drive"],
)
def test_save_inbound_media_rejects_invalid_owner_uid_without_creating_files(monkeypatch, tmp_path, owner_uid):
    adapter = WeixinOpenClawAdapter(WeixinOpenClawConfig(owner_uid=owner_uid))
    temp_dir = tmp_path / "temp"
    monkeypatch.setattr(media, "TEMP_DIR", temp_dir)

    with pytest.raises(ParameterException) as exc_info:
        adapter.save_inbound_media(
            b"image-data",
            prefix="weixin_openclaw_img",
            file_name="image.jpg",
            fallback_suffix=".jpg",
        )

    assert exc_info.value.message == ERR_FILE_ARGUMENT_INVALID
    assert not temp_dir.exists()


def test_save_inbound_media_rejects_owner_directory_symlink_escape(monkeypatch, tmp_path):
    temp_dir = tmp_path / "temp"
    temp_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    owner_dir = temp_dir / "temp_owner"
    try:
        owner_dir.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Directory symlinks are unsupported: {exc}")

    monkeypatch.setattr(media, "TEMP_DIR", temp_dir)
    adapter = WeixinOpenClawAdapter(WeixinOpenClawConfig(owner_uid="owner"))

    with pytest.raises(ForbiddenException) as exc_info:
        adapter.save_inbound_media(
            b"image-data",
            prefix="weixin_openclaw_img",
            file_name="image.jpg",
            fallback_suffix=".jpg",
        )

    assert exc_info.value.message == ERR_SESSION_NO_PERMISSION
    assert list(outside.iterdir()) == []
    assert not (temp_dir / "weixin_openclaw").exists()


@pytest.mark.asyncio
async def test_text_item_does_not_download_referenced_image_or_add_attachment(monkeypatch):
    adapter = InboundMediaAdapter()

    async def fail_resolve_inbound_image(_item):
        pytest.fail("referenced image must not be downloaded")

    monkeypatch.setattr(adapter, "resolve_inbound_image", fail_resolve_inbound_image)
    item_list = [
        {
            "type": 1,
            "text_item": {"text": "测试一下你的识图能力"},
            "ref_msg": {
                "message_item": {
                    "type": 2,
                    "image_item": {
                        "media": {
                            "encrypt_query_param": "encrypted-image",
                        }
                    },
                }
            },
        }
    ]

    text, attachments = await extract_text_and_attachments(adapter, item_list)

    assert text == "测试一下你的识图能力"
    assert attachments == []


@pytest.mark.asyncio
async def test_converted_referenced_image_reaches_chat_dispatch_as_reference(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {}
    captured = {}
    title_calls = []

    async def resolve_inbound_image(_item):
        pytest.fail("referenced image must not be downloaded")

    async def chat(**kwargs):
        captured.update(kwargs)
        return WeixinOpenClawChatResult()

    async def generate_title(**kwargs):
        title_calls.append(kwargs)
        return None

    monkeypatch.setattr(adapter, "resolve_inbound_image", resolve_inbound_image)
    monkeypatch.setattr(adapter, "chat", chat)
    monkeypatch.setattr("app.adapters.weixin_openclaw.adapter.generate_session_title_for_selected_profile", generate_title)

    converted = await adapter.convert_message(
        {
            "from_user_id": "weixin-user",
            "context_token": "context-token",
            "item_list": [
                {
                    "type": 1,
                    "text_item": {"text": "测试一下你的识图能力"},
                    "ref_msg": {
                        "svr_id": "quoted-image-message-id",
                        "title": "引用图片",
                        "message_item": {
                            "type": 2,
                            "image_item": {
                                "media": {
                                    "encrypt_query_param": "encrypted-image",
                                }
                            },
                        },
                    },
                }
            ],
        }
    )

    assert converted is not None
    assert converted.attachments == []
    assert len(converted.platform_messages) == 1
    reference = converted.platform_messages[0].references[0]
    assert reference.external_message_id == "quoted-image-message-id"
    assert reference.content is None
    assert reference.title == "引用图片"

    handled = await adapter.handle_message(
        SimpleNamespace(),
        converted,
        uid="owner",
    )

    assert handled is True
    assert captured["message"] == "测试一下你的识图能力"
    assert captured["attachments"] is None
    assert captured["has_quote"] is True
    assert captured["platform_messages"] == converted.platform_messages
    assert captured["platform_messages"][0].references[0].content is None
    assert captured["platform_messages"][0].references[0].title == "引用图片"
    assert title_calls[0]["first_message"] == captured["message"]


@pytest.mark.asyncio
async def test_failed_chat_does_not_generate_title(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {}
    reply_calls = []
    title_calls = []

    async def chat(**kwargs):
        return WeixinOpenClawChatResult(text="消息入队失败")

    async def reply_text(user_id, text, *, context_token="", on_send_receipt=None):
        reply_calls.append((user_id, text, context_token))
        return True

    async def generate_title(**kwargs):
        title_calls.append(kwargs)
        return None

    monkeypatch.setattr(adapter, "chat", chat)
    monkeypatch.setattr(adapter, "reply_text", reply_text)
    monkeypatch.setattr("app.adapters.weixin_openclaw.adapter.generate_session_title_for_selected_profile", generate_title)

    handled = await adapter.handle_message(
        SimpleNamespace(),
        WeixinOpenClawMessage(
            user_id="weixin-user",
            text="请帮我分析这个问题",
            session_id="weixin-openclaw:weixin-user",
            context_token="context-token",
        ),
        uid="owner",
    )

    assert handled is True
    assert reply_calls == [("weixin-user", "消息入队失败", "context-token")]
    assert title_calls == []


@pytest.mark.asyncio
async def test_unsupported_session_event_raises_without_reply(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    reply_calls = []
    uid = "owner"
    session_id = "weixin-openclaw:weixin-user"
    event_type = "audit_confirmation_status"
    records = []

    async def _reply_text(*args, **kwargs):
        reply_calls.append((args, kwargs))
        return True

    async def _reply_file_item(*args, **kwargs):
        reply_calls.append((args, kwargs))
        return True

    monkeypatch.setattr(adapter, "reply_text", _reply_text)
    monkeypatch.setattr(adapter, "reply_file_item", _reply_file_item)

    sink_id = logger.add(lambda message: records.append(message.record), level="DEBUG")
    try:
        with pytest.raises(UnsupportedMessagePlatformEvent) as exc_info:
            await adapter.send_session_event(
                uid,
                session_id,
                {"type": event_type, "status": "pending"},
            )
    finally:
        logger.remove(sink_id)

    assert exc_info.value.event_type == event_type
    assert reply_calls == []
    assert len(records) == 1
    record = records[0]
    assert record["level"].name == "DEBUG"
    assert record["message"] == t("LOG_WEIXIN_OPENCLAW_SESSION_EVENT_IGNORED")
    assert record["extra"]["event_type"] == event_type
    assert record["extra"]["uid"] == uid
    assert record["extra"]["session_id"] == session_id


@pytest.mark.asyncio
async def test_chat_passes_concise_system_prompt_to_preflight_and_queue(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    profile = SimpleNamespace(id=1, uid="owner")
    captured = {}

    async def resolve_profile(db, *, uid, session_id, message_platform_id=None):
        assert uid == "owner"
        assert message_platform_id == 7
        return profile

    async def get_platform(db, platform_id):
        return SimpleNamespace(uid="owner", config={})

    async def get_session(db, session_id):
        return None

    async def upsert_profile(db, *, session_id, uid, profile_id, source, stream_requested=False):
        return SimpleNamespace(
            session_id=session_id,
            uid=uid,
            profile_id=profile_id,
            source=source,
        )

    async def update_session(db, *, db_obj, obj_in, commit=True):
        return db_obj

    async def bind_message_platform(*args, **kwargs):
        return True

    async def validate_initial_message_before_save(*args, **kwargs):
        captured["preflight_args"] = args
        captured["preflight_kwargs"] = kwargs

    async def submit_user_message(*args, **kwargs):
        captured["submit_kwargs"] = kwargs

    monkeypatch.setattr("app.adapters.weixin_openclaw.adapter.resolve_profile_for_session", resolve_profile)
    monkeypatch.setattr("app.adapters.weixin_openclaw.adapter.message_platform_crud.get", get_platform)
    monkeypatch.setattr("app.adapters.weixin_openclaw.adapter.session_crud.get_by_session_id", get_session)
    monkeypatch.setattr("app.adapters.weixin_openclaw.adapter.session_crud.upsert_profile", upsert_profile)
    monkeypatch.setattr("app.adapters.weixin_openclaw.adapter.session_crud.update", update_session)
    monkeypatch.setattr("app.adapters.weixin_openclaw.adapter.session_crud.bind_message_platform", bind_message_platform)
    monkeypatch.setattr(
        "app.adapters.weixin_openclaw.adapter.ChatDispatcher.validate_initial_message_before_save",
        validate_initial_message_before_save,
    )
    monkeypatch.setattr(
        "app.adapters.weixin_openclaw.adapter.submit_message_platform_input",
        submit_user_message,
    )

    result = await adapter.chat(
        SimpleNamespace(),
        "hello",
        "owner",
        "weixin-openclaw:weixin-user",
        message_platform_id=7,
    )

    expected_system_prompt = WEIXIN_OPENCLAW_CONCISE_OUTPUT_SYSTEM_PROMPT.format(
        chinese_char_limit=WEIXIN_OPENCLAW_OUTBOUND_TEXT_CHINESE_CHAR_LIMIT,
        ascii_char_limit=WEIXIN_OPENCLAW_OUTBOUND_TEXT_ASCII_CHAR_LIMIT,
        utf8_byte_limit=WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT,
    )
    assert result == WeixinOpenClawChatResult()
    assert "1000" in expected_system_prompt
    assert "3000" in expected_system_prompt
    assert captured["preflight_kwargs"]["additional_system_prompt"] == expected_system_prompt
    assert captured["submit_kwargs"]["additional_system_prompt"] == expected_system_prompt
    assert captured["submit_kwargs"]["stream_requested"] is False


@pytest.mark.asyncio
async def test_chat_passes_explicit_stream_request_to_queue(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    captured = {}

    async def resolve_profile(*args, **kwargs):
        return SimpleNamespace(id=1, uid="owner")

    async def validate_initial_message_before_save(*args, **kwargs):
        return None

    async def submit_user_message(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr("app.adapters.weixin_openclaw.adapter.resolve_profile_for_session", resolve_profile)
    monkeypatch.setattr(
        "app.adapters.weixin_openclaw.adapter.ChatDispatcher.validate_initial_message_before_save",
        validate_initial_message_before_save,
    )
    monkeypatch.setattr(
        "app.adapters.weixin_openclaw.adapter.submit_message_platform_input",
        submit_user_message,
    )

    result = await adapter.chat(
        SimpleNamespace(),
        "hello",
        "owner",
        "weixin-openclaw:weixin-user",
        stream_requested=True,
    )

    assert result == WeixinOpenClawChatResult()
    assert captured["stream_requested"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("use_stream_dispatch", [False, True])
async def test_platform_handler_passes_explicit_stream_dispatch_setting_to_adapter(monkeypatch, use_stream_dispatch):
    handler = WeixinOpenClawPlatformHandler()
    captured = {}

    class FakeAdapter:
        async def handle_message(self, *args, **kwargs):
            captured.update(kwargs)

    class SessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, _exc_type, _exc, _traceback):
            return False

    async def save_context_token(*args, **kwargs):
        return None

    async def is_current_adapter(*args, **kwargs):
        return True

    monkeypatch.setattr(handler, "_save_context_token", save_context_token)
    monkeypatch.setattr(handler, "_is_current_adapter", is_current_adapter)
    monkeypatch.setattr("app.core.message_platforms.weixin_openclaw.AsyncSessionLocal", lambda: SessionContext())

    await handler._handle_message(
        FakeAdapter(),
        WeixinOpenClawMessage(
            user_id="weixin-user",
            text="hello",
            session_id="weixin-openclaw:weixin-user",
        ),
        uid="owner",
        platform_id=7,
        adapter_signature=("adapter",),
        use_stream_dispatch=use_stream_dispatch,
    )

    assert captured["stream_requested"] is use_stream_dispatch


@pytest.mark.asyncio
async def test_platform_handler_reads_platform_by_id_and_resolves_stream_dispatch(monkeypatch):
    handler = WeixinOpenClawPlatformHandler()
    db = SimpleNamespace()
    platform = SimpleNamespace(use_stream_dispatch=True)
    get_calls = []

    async def get_platform(actual_db, platform_id):
        get_calls.append((actual_db, platform_id))
        return platform

    monkeypatch.setattr("app.core.message_platforms.base.message_platform_crud.get", get_platform)

    loaded_platform = await handler._get_platform_by_id(db, 7)

    assert loaded_platform is platform
    assert get_calls == [(db, 7)]
    assert handler._resolve_use_stream_dispatch(None) is False
    assert handler._resolve_use_stream_dispatch(SimpleNamespace(use_stream_dispatch=False)) is False
    assert handler._resolve_use_stream_dispatch(SimpleNamespace(use_stream_dispatch=True)) is True


@pytest.mark.asyncio
async def test_platform_handler_run_passes_platform_stream_dispatch_to_collector(monkeypatch):
    handler = WeixinOpenClawPlatformHandler()
    captured_stream_requests = []
    captured_uids = []
    collector_instances = []
    platform_stream_settings = iter([True, True, False, False, False])
    session_enter_count = 0
    message = WeixinOpenClawMessage(
        user_id="weixin-user",
        text="hello",
        session_id="weixin-openclaw:weixin-user",
    )

    class FakeAdapter:
        def __init__(self):
            self.config = WeixinOpenClawConfig(poll_interval_ms=0, owner_uid="owner")
            self.sync_buf = ""
            self.poll_count = 0

        async def poll_messages_once(self):
            self.poll_count += 1
            if self.poll_count <= 2:
                return [message]
            raise asyncio.CancelledError

        async def close(self):
            return None

    class FakeCollector:
        def __init__(self, *, dispatch, **_kwargs):
            self.dispatch = dispatch
            self.pending_messages = []
            collector_instances.append(self)

        async def add(self, _key, collected_message):
            self.pending_messages.append(collected_message)

        async def dispatch_next(self):
            await self.dispatch(self.pending_messages.pop(0))

        async def flush_and_wait(self, _key):
            return None

        async def set_quiet_period(self, _quiet_period_seconds):
            return None

        async def close(self):
            return None

    class SessionContext:
        async def __aenter__(self):
            nonlocal session_enter_count
            session_enter_count += 1
            if session_enter_count in {3, 5}:
                await collector_instances[0].dispatch_next()
            return SimpleNamespace()

        async def __aexit__(self, _exc_type, _exc, _traceback):
            return False

    adapter = FakeAdapter()

    async def get_platform(_db, _platform_id):
        return SimpleNamespace(
            id=7,
            uid="owner",
            status=MessagePlatformStatus.CONNECTED,
            last_error="",
            state={},
            config={},
            use_stream_dispatch=next(platform_stream_settings),
        )

    async def get_platform_for_update(db, *, platform_id):
        return await get_platform(db, platform_id)

    async def handle_message(_adapter, _message, **kwargs):
        captured_stream_requests.append(kwargs["use_stream_dispatch"])
        captured_uids.append(kwargs["uid"])

    monkeypatch.setattr(handler, "is_pollable", lambda current_platform: current_platform is not None)
    monkeypatch.setattr(handler, "_adapter_signature", lambda _platform: ("adapter",))
    monkeypatch.setattr(handler, "_build_adapter", lambda _platform: adapter)
    monkeypatch.setattr(handler, "_handle_message", handle_message)
    monkeypatch.setattr("app.core.message_platforms.weixin_openclaw.AsyncSessionLocal", lambda: SessionContext())
    monkeypatch.setattr("app.core.message_platforms.weixin_openclaw.InboundMessageCollector", FakeCollector)
    monkeypatch.setattr("app.core.message_platforms.weixin_openclaw.message_platform_crud.get", get_platform)
    monkeypatch.setattr("app.core.message_platforms.weixin_openclaw.message_platform_crud.get_for_update", get_platform_for_update)

    with pytest.raises(asyncio.CancelledError):
        await handler.run(7)

    assert captured_stream_requests == [True, False]
    assert captured_uids == ["owner", "owner"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phase", "expected_status"),
    [("thinking", 1), ("completed", 2)],
    ids=["thinking-starts-typing", "completed-stops-typing"],
)
@pytest.mark.parametrize(
    ("session_id", "message_platform_user_id", "expected_user_id"),
    [
        ("weixin-openclaw:weixin-user", None, "weixin-user"),
        ("opaque-session-id", "weixin-user", "weixin-user"),
        ("opaque-session-id", "  weixin-user  ", "weixin-user"),
    ],
    ids=["legacy-session-fallback", "opaque-session-explicit", "opaque-session-trimmed-explicit"],
)
async def test_send_session_event_sends_typing_protocol_for_reply_activity_phase(
    monkeypatch,
    phase,
    expected_status,
    session_id,
    message_platform_user_id,
    expected_user_id,
):
    adapter = WeixinOpenClawAdapter(WeixinOpenClawConfig(channel_version="1.2.3"))
    adapter.context_tokens = {"weixin-user": "context-token"}
    request_calls = []

    async def _request_json(method, path, **kwargs):
        request_calls.append((method, path, kwargs))
        if path == "ilink/bot/getconfig":
            return {"typing_ticket": "typing-ticket"}
        return {}

    monkeypatch.setattr(adapter, "request_json", _request_json)

    try:
        sent = await adapter.send_session_event(
            uid="owner",
            session_id=session_id,
            event={"type": "reply_activity", "phase": phase},
            message_platform_user_id=message_platform_user_id,
        )
    finally:
        await adapter.close()

    assert sent is True
    assert len(request_calls) == 2
    requests_by_path = {path: (method, kwargs["payload"]) for method, path, kwargs in request_calls}
    assert set(requests_by_path) == {"ilink/bot/getconfig", "ilink/bot/sendtyping"}
    assert requests_by_path["ilink/bot/getconfig"] == (
        "POST",
        {
            "ilink_user_id": expected_user_id,
            "context_token": "context-token",
            "base_info": {"channel_version": "1.2.3"},
        },
    )
    assert requests_by_path["ilink/bot/sendtyping"] == (
        "POST",
        {
            "ilink_user_id": expected_user_id,
            "typing_ticket": "typing-ticket",
            "status": expected_status,
            "base_info": {"channel_version": "1.2.3"},
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message_platform_user_id", "event", "expected_sent"),
    [
        ("", {"type": "proactive_reply", "content": "reply text"}, False),
        ("", {"type": "reply_activity", "phase": "thinking"}, True),
        (" \t ", {"type": "proactive_reply", "content": "reply text"}, False),
        (" \t ", {"type": "reply_activity", "phase": "thinking"}, True),
    ],
    ids=[
        "empty-user-body-not-sent",
        "empty-user-typing-returned",
        "whitespace-user-body-not-sent",
        "whitespace-user-typing-returned",
    ],
)
async def test_send_session_event_does_not_fallback_for_explicit_empty_platform_user_id(
    monkeypatch,
    message_platform_user_id,
    event,
    expected_sent,
):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {"weixin-user": "context-token"}
    request_calls = []
    reply_calls = []

    async def _request_json(method, path, **kwargs):
        request_calls.append((method, path, kwargs))
        return {}

    async def _reply_text(*args, **kwargs):
        reply_calls.append((args, kwargs))
        return True

    monkeypatch.setattr(adapter, "request_json", _request_json)
    monkeypatch.setattr(adapter, "reply_text", _reply_text)

    sent = await adapter.send_session_event(
        uid="owner",
        session_id="weixin-openclaw:weixin-user",
        event=event,
        message_platform_user_id=message_platform_user_id,
    )

    assert sent is expected_sent
    assert request_calls == []
    assert reply_calls == []


@pytest.mark.asyncio
async def test_send_session_event_sends_text_without_stopping_typing(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {}
    reply_calls = []
    typing_calls = []

    async def _reply_text(user_id, text, *, context_token="", on_send_receipt=None):
        reply_calls.append((user_id, text, context_token))
        return True

    async def _send_typing(user_id, status):
        typing_calls.append((user_id, status))

    monkeypatch.setattr(adapter, "reply_text", _reply_text)
    monkeypatch.setattr(adapter, "_send_typing", _send_typing)

    sent = await adapter.send_session_event(
        "owner",
        "weixin-openclaw:weixin-user",
        {"type": "proactive_reply", "content": "reply text"},
    )

    assert sent is True
    assert reply_calls == [("weixin-user", "reply text", "")]
    assert typing_calls == []


@pytest.mark.asyncio
async def test_send_session_event_consumes_empty_error_reply_without_typing(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {}
    reply_calls = []
    typing_calls = []

    async def _reply_text(*args, **kwargs):
        reply_calls.append((args, kwargs))
        return True

    async def _send_typing(user_id, status):
        typing_calls.append((user_id, status))

    monkeypatch.setattr(adapter, "reply_text", _reply_text)
    monkeypatch.setattr(adapter, "_send_typing", _send_typing)

    sent = await adapter.send_session_event(
        "owner",
        "weixin-openclaw:weixin-user",
        {"type": "proactive_reply_error", "content": "  \n\t"},
    )

    assert sent is True
    assert reply_calls == []
    assert typing_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failed_path",
    ["ilink/bot/getconfig", "ilink/bot/sendtyping"],
)
async def test_send_session_event_propagates_thinking_typing_request_failure(monkeypatch, failed_path):
    adapter = WeixinOpenClawAdapter(WeixinOpenClawConfig(channel_version="1"))
    adapter.context_tokens = {"weixin-user": "context-token"}
    request_calls = []

    async def _request_json(method, path, **kwargs):
        request_calls.append((method, path, kwargs))
        if path == failed_path:
            raise RuntimeError("typing request failed")
        return {"typing_ticket": "typing-ticket"}

    monkeypatch.setattr(adapter, "request_json", _request_json)

    try:
        with pytest.raises(RuntimeError, match="typing request failed"):
            await adapter.send_session_event(
                "owner",
                "weixin-openclaw:weixin-user",
                {"type": "reply_activity", "phase": "thinking"},
            )
    finally:
        await adapter.close()

    assert failed_path in [path for _method, path, _kwargs in request_calls]


@pytest.mark.asyncio
async def test_send_session_event_sends_normal_short_text(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {}
    reply_calls = []

    async def reply_text(user_id, text, *, context_token="", on_send_receipt=None):
        reply_calls.append((user_id, text, context_token))
        return True

    monkeypatch.setattr(adapter, "reply_text", reply_text)

    sent = await adapter.send_session_event(
        "owner",
        "weixin-openclaw:weixin-user",
        {"type": "proactive_reply", "content": "short reply"},
    )

    assert sent is True
    assert reply_calls == [("weixin-user", "short reply", "")]


@pytest.mark.asyncio
async def test_send_session_event_consumes_whitespace_only_content_without_sending(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {}
    reply_text_calls = []
    reply_text_parts_calls = []
    reply_file_item_calls = []

    async def reply_text(*args, **kwargs):
        reply_text_calls.append((args, kwargs))
        return True

    async def reply_text_parts(*args, **kwargs):
        reply_text_parts_calls.append((args, kwargs))
        return True

    async def reply_file_item(*args, **kwargs):
        reply_file_item_calls.append((args, kwargs))
        return True

    monkeypatch.setattr(adapter, "reply_text", reply_text)
    monkeypatch.setattr(adapter, "reply_text_parts", reply_text_parts)
    monkeypatch.setattr(adapter, "reply_file_item", reply_file_item)

    sent = await adapter.send_session_event(
        "owner",
        "weixin-openclaw:weixin-user",
        {"type": "proactive_reply", "content": " \n\t"},
    )

    assert sent is True
    assert reply_text_calls == []
    assert reply_text_parts_calls == []
    assert reply_file_item_calls == []


@pytest.mark.asyncio
async def test_send_session_event_sends_file_for_whitespace_only_content(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {}
    reply_text_calls = []
    reply_text_parts_calls = []
    reply_file_item_calls = []
    file_item = {"id": "file-id", "name": "result.txt", "url": "https://example.test/result.txt"}

    async def reply_text(*args, **kwargs):
        reply_text_calls.append((args, kwargs))
        return True

    async def reply_text_parts(*args, **kwargs):
        reply_text_parts_calls.append((args, kwargs))
        return True

    async def reply_file_item(user_id, received_file_item, *, context_token="", on_send_receipt=None):
        reply_file_item_calls.append((user_id, received_file_item, context_token))
        return True

    monkeypatch.setattr(adapter, "reply_text", reply_text)
    monkeypatch.setattr(adapter, "reply_text_parts", reply_text_parts)
    monkeypatch.setattr(adapter, "reply_file_item", reply_file_item)

    sent = await adapter.send_session_event(
        "owner",
        "weixin-openclaw:weixin-user",
        {"type": "proactive_reply", "content": " \n\t", "files": [file_item]},
    )

    assert sent is True
    assert reply_text_calls == []
    assert reply_text_parts_calls == []
    assert reply_file_item_calls == [("weixin-user", file_item, "")]
    assert reply_file_item_calls[0][1] is file_item


@pytest.mark.asyncio
async def test_send_session_event_sends_oversized_newline_text_as_separate_requests(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {"weixin-user": "context-token"}
    adapter.config = SimpleNamespace(channel_version="1", account_id="bot-account")
    request_calls = []
    first_part = "测" * 1000
    second_part = "a" * 3000

    async def request_json(*args, **kwargs):
        request_calls.append((args, kwargs))
        return {}

    monkeypatch.setattr(adapter, "request_json", request_json)

    sent = await adapter.send_session_event(
        "owner",
        "weixin-openclaw:weixin-user",
        {"type": "proactive_reply", "content": first_part + "\n" + second_part},
    )

    assert sent is True
    assert len(request_calls) == 2
    assert all(args == ("POST", "ilink/bot/sendmessage") for args, _ in request_calls)
    payloads = [kwargs["payload"] for _, kwargs in request_calls]
    assert [payload["msg"]["item_list"] for payload in payloads] == [
        [{"type": 1, "text_item": {"text": first_part}}],
        [{"type": 1, "text_item": {"text": second_part}}],
    ]
    assert all(len(payload["msg"]["item_list"][0]["text_item"]["text"].encode("utf-8")) <= WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT for payload in payloads)
    assert payloads[0]["msg"]["client_id"] != payloads[1]["msg"]["client_id"]
    assert all(payload["msg"]["context_token"] == "context-token" for payload in payloads)


@pytest.mark.asyncio
async def test_send_session_event_returns_false_for_oversized_text(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {}

    async def reply_items(*args, **kwargs):
        raise AssertionError("reply_items must not be called for oversized text")

    monkeypatch.setattr(adapter, "reply_items", reply_items)

    sent = await adapter.send_session_event(
        "owner",
        "weixin-openclaw:weixin-user",
        {"type": "proactive_reply_error", "content": "测" * 1001},
    )

    assert sent is False


@pytest.mark.asyncio
async def test_reply_text_rejects_oversized_text_without_sending_items(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)

    async def reply_items(*args, **kwargs):
        raise AssertionError("reply_items must not be called for oversized text")

    monkeypatch.setattr(adapter, "reply_items", reply_items)

    sent = await adapter.reply_text("weixin-user", "测" * 1001)

    assert sent is False


@pytest.mark.asyncio
async def test_reply_text_parts_waits_for_each_reply_item_before_continuing(monkeypatch):
    adapter = object.__new__(WeixinOpenClawAdapter)
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    call_events = []

    async def reply_items(_user_id, item_list, *, context_token="", on_send_receipt=None):
        text = item_list[0]["text_item"]["text"]
        call_events.append(("start", text))
        if text == "first part":
            first_started.set()
            await release_first.wait()
        call_events.append(("complete", text))
        return True

    monkeypatch.setattr(adapter, "reply_items", reply_items)

    reply_task = asyncio.create_task(
        adapter.reply_text_parts(
            "weixin-user",
            ("first part", "second part"),
            context_token="context-token",
        )
    )

    await first_started.wait()
    assert call_events == [("start", "first part")]

    release_first.set()
    assert await reply_task is True
    assert call_events == [
        ("start", "first part"),
        ("complete", "first part"),
        ("start", "second part"),
        ("complete", "second part"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected_sent"),
    [
        ("测" * 1000, True),
        ("测" * 1001, False),
        ("a" * 3000, True),
        ("a" * 3001, False),
        ("测" * 999 + "abc", True),
        ("测" * 999 + "abcd", False),
    ],
    ids=[
        "chinese-at-limit",
        "chinese-over-limit",
        "ascii-at-limit",
        "ascii-over-limit",
        "mixed-at-limit",
        "mixed-over-limit",
    ],
)
async def test_reply_text_enforces_utf8_byte_limit(monkeypatch, text, expected_sent):
    adapter = object.__new__(WeixinOpenClawAdapter)
    reply_calls = []

    async def reply_items(*args, **kwargs):
        reply_calls.append((args, kwargs))
        return True

    monkeypatch.setattr(adapter, "reply_items", reply_items)

    sent = await adapter.reply_text("weixin-user", text)

    assert sent is expected_sent
    assert bool(reply_calls) is expected_sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response_text", "expected_result", "expected_error"),
    [
        ('{"ret":1,"errcode":0,"errmsg":"业务失败"}', None, True),
        ('{"ret":0,"errcode":9,"errmsg":"业务失败"}', None, True),
        ('{"ret":0,"errcode":0,"data":{"ok":true}}', {"ret": 0, "errcode": 0, "data": {"ok": True}}, False),
        ('{"ret":"0","errcode":"0","data":{"ok":true}}', {"ret": "0", "errcode": "0", "data": {"ok": True}}, False),
        ('{"ret":"","errcode":"","data":{"ok":true}}', {"ret": "", "errcode": "", "data": {"ok": True}}, False),
    ],
)
async def test_request_json_handles_client_business_codes(monkeypatch, response_text, expected_result, expected_error):
    class FakeResponse:
        status = 200

        def __init__(self, text):
            self._text = text

        async def __aenter__(self):
            return self

        async def __aexit__(self, _exc_type, _exc, _traceback):
            return False

        async def text(self):
            return self._text

    class FakeSession:
        closed = False

        def __init__(self, text):
            self.response = FakeResponse(text)

        def request(self, *_args, **_kwargs):
            return self.response

    class FakeLogger:
        def __init__(self):
            self.error_messages = []

        def bind(self, **_kwargs):
            return self

        def error(self, message):
            self.error_messages.append(message)

    fake_logger = FakeLogger()
    monkeypatch.setattr("app.adapters.weixin_openclaw.client.logger", fake_logger)
    client = WeixinOpenClawClient(SimpleNamespace(base_url="https://example.test", cdn_base_url="https://example.test", token="", api_timeout_ms=1000))
    client.session = FakeSession(response_text)

    if expected_error:
        with pytest.raises(RuntimeError) as exc_info:
            await client.request_json("POST", "ilink/bot/test", token_required=False)

        assert response_text in str(exc_info.value)
        assert fake_logger.error_messages == [response_text]
    else:
        assert await client.request_json("POST", "ilink/bot/test", token_required=False) == expected_result
        assert fake_logger.error_messages == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("voice_item", "expected_user_message", "expected_title"),
    [
        (
            {"text": "  你好，微信  "},
            [{"type": "text", "text": "你好，微信", "input_source": "voice"}],
            "你好，微信",
        ),
        ({"text": ""}, "[语音]", "[语音]"),
        ({"text": " \n\t"}, "[语音]", "[语音]"),
        ({"text": None}, "[语音]", "[语音]"),
        ({}, "[语音]", "[语音]"),
    ],
    ids=["trimmed-voice-text", "empty-voice-text", "whitespace-voice-text", "null-voice-text", "missing-voice-text"],
)
async def test_voice_item_reaches_llm_json_with_voice_marker(
    monkeypatch,
    voice_item,
    expected_user_message,
    expected_title,
):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {}
    captured = {}
    title_calls = []

    async def chat(**kwargs):
        captured.update(kwargs)
        return WeixinOpenClawChatResult()

    async def generate_title(**kwargs):
        title_calls.append(kwargs)
        return None

    monkeypatch.setattr(adapter, "chat", chat)
    monkeypatch.setattr("app.adapters.weixin_openclaw.adapter.generate_session_title_for_selected_profile", generate_title)

    converted = await adapter.convert_message(
        {
            "from_user_id": "weixin-user",
            "context_token": "context-token",
            "item_list": [{"type": 3, "voice_item": voice_item}],
        }
    )

    assert converted is not None
    handled = await adapter.handle_message(SimpleNamespace(), converted, uid="owner")

    assert handled is True
    assert converted.attachments == []
    assert not captured["attachments"]

    materialized = materialize_user_environment_prompts(
        [
            InternalMessage(
                role=MessageRole.USER,
                content=captured["message"],
                attachments=captured["attachments"],
            )
        ]
    )
    payload = json.loads(materialized[0].content)
    assert payload["user_message"] == expected_user_message
    assert "attachment_paths" not in payload

    first_message = title_calls[0]["first_message"]
    assert type(first_message) is str
    assert first_message == expected_title


@pytest.mark.asyncio
async def test_referenced_voice_text_stays_out_of_current_user_message():
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {}
    raw_message = {
        "from_user_id": "weixin-user",
        "context_token": "context-token",
        "item_list": [
            {
                "type": 1,
                "text_item": {"text": "复述引用"},
                "ref_msg": {
                    "svr_id": "quoted-voice-message-id",
                    "title": "之前语音",
                    "message_item": {
                        "type": 3,
                        "voice_item": {"text": "之前语音"},
                    },
                },
            }
        ],
    }

    converted = await adapter.convert_message(raw_message)

    assert converted is not None
    assert converted.attachments == []
    payload = json.loads(materialize_user_environment_prompts([InternalMessage(role=MessageRole.USER, content=converted.text, attachments=converted.attachments)])[0].content)
    assert payload["user_message"] == "复述引用"
    assert "attachment_paths" not in payload
    assert len(converted.platform_messages) == 1
    reference = converted.platform_messages[0].references[0]
    assert reference.external_message_id == "quoted-voice-message-id"
    assert reference.content is None
    assert reference.title == "之前语音"
    assert converted.raw["item_list"][0]["ref_msg"]["message_item"]["voice_item"]["text"] == "之前语音"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("item_list", "expected_user_message"),
    [
        (
            [
                {"type": 3, "voice_item": {"text": "说话"}},
                {"type": 1, "text_item": {"text": "键入"}},
            ],
            [
                {"type": "text", "text": "说话", "input_source": "voice"},
                {"type": "text", "text": "键入"},
            ],
        ),
        (
            [
                {"type": 1, "text_item": {"text": "键入"}},
                {"type": 3, "voice_item": {"text": "说话"}},
            ],
            [
                {"type": "text", "text": "键入"},
                {"type": "text", "text": "说话", "input_source": "voice"},
            ],
        ),
        (
            [
                {"type": 1, "text_item": {"text": "first"}},
                {"type": 1, "text_item": {"text": "second"}},
            ],
            "first\nsecond",
        ),
    ],
    ids=["voice-first", "voice-last", "plain-only"],
)
async def test_merge_message_pair_preserves_voice_source_order_and_metadata(item_list, expected_user_message):
    adapter = object.__new__(WeixinOpenClawAdapter)
    adapter.context_tokens = {}

    left = await adapter.convert_message(
        {
            "from_user_id": "weixin-user",
            "context_token": "older",
            "item_list": [item_list[0]],
        }
    )
    right = await adapter.convert_message(
        {
            "from_user_id": "weixin-user",
            "context_token": "newer",
            "item_list": [item_list[1]],
        }
    )

    assert left is not None
    assert right is not None
    left.created_at = 1.0
    right.created_at = 2.0
    left.attachments = ["first.virtual"]
    right.attachments = ["second.virtual"]
    left_text_snapshot = to_jsonable(left.text)
    right_text_snapshot = to_jsonable(right.text)
    merged = merge_message_pair(left, right)

    payload = json.loads(materialize_user_environment_prompts([InternalMessage(role=MessageRole.USER, content=merged.text, attachments=merged.attachments)])[0].content)
    assert payload["user_message"] == expected_user_message
    assert payload["attachment_paths"] == ["first.virtual", "second.virtual"]
    assert merged.attachments == ["first.virtual", "second.virtual"]
    assert merged.context_token == "newer"
    assert merged.created_at == 1.0
    assert merged.raw["messages"] == [left.raw, right.raw]
    assert to_jsonable(left.text) == left_text_snapshot
    assert to_jsonable(right.text) == right_text_snapshot
