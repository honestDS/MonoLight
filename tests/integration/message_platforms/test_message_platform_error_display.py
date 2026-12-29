from typing import Any

import pytest
from sqlmodel import select

import app.adapters.weixin_openclaw.adapter as weixin_openclaw_adapter
import app.core.message_platforms.manager as manager_module
import app.core.message_platforms.notifier as notifier_module
import app.core.message_platforms.weixin_openclaw as weixin_openclaw_platform
from app.adapters.weixin_openclaw import WeixinOpenClawAdapter, WeixinOpenClawMessage
from app.adapters.weixin_openclaw.constants import WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT
from app.core.constants import ERR_LLM_UNEXPECTED_ERROR
from app.core.crud.system.setting import system_setting_crud
from app.core.exceptions import BaseBusinessException
from app.core.i18n import t
from app.core.message_platforms.base import MessagePlatformHandler
from app.core.message_platforms.manager import MessagePlatformPollingManager
from app.core.message_platforms.weixin_openclaw import WeixinOpenClawPlatformHandler
from app.models.message import Message, MessageRole
from app.models.message_platform import MessagePlatform, MessagePlatformStatus, MessagePlatformType
from app.models.message_platform_outbox import MessagePlatformOutbox, MessagePlatformOutboxDelivery, MessagePlatformOutboxStatus
from app.models.profile import Profile
from app.models.session import ChatSession
from app.models.system_log import SystemLog
from app.models.system_setting import SystemRuntimeSettings, SystemSetting
from app.models.user import User
from app.schemas.message_platform import MessagePlatformSendReceiptHandler


class StubMessagePlatformHandler(MessagePlatformHandler):
    platform_type = MessagePlatformType.WEIXIN_OPENCLAW
    sources = frozenset({"error-display-test"})

    def is_pollable(self, platform: MessagePlatform | None) -> bool:
        return False

    async def run(self, platform_id: int) -> None:
        pass

    async def send_session_event(
        self,
        uid: str,
        session_id: str,
        source: str,
        event: dict[str, Any],
        *,
        on_send_receipt: MessagePlatformSendReceiptHandler | None = None,
    ) -> bool:
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["business", "unexpected"])
@pytest.mark.parametrize("show_error_details", [True, False])
@pytest.mark.parametrize("reply_outcome", ["sent", "declined", "raised"])
async def test_inbound_error_display_rolls_back_failed_dispatch(
    database_factory,
    failure_kind: str,
    show_error_details: bool,
    reply_outcome: str,
) -> None:
    raw_error = "raw inbound failure"
    custom_error = "自定义提示"
    marker_key = "message-platform-error-display-uncommitted"
    failure: Exception = RuntimeError(raw_error)
    if failure_kind == "business":
        failure = BaseBusinessException(message=raw_error)
    replies: list[str] = []

    async with database_factory(foreign_keys=True, wal=True) as factory:
        async with factory() as db:
            await system_setting_crud.update_runtime_settings(
                db,
                SystemRuntimeSettings(
                    show_error_details=show_error_details,
                    custom_error_message=custom_error,
                ),
            )

            async def dispatch() -> bool:
                db.add(SystemSetting(key=marker_key, value="uncommitted"))
                await db.flush()
                raise failure

            async def reply_error(message: str) -> bool:
                assert not db.in_transaction()
                replies.append(message)
                if reply_outcome == "raised":
                    raise RuntimeError("external reply failed")
                return reply_outcome == "sent"

            result = await StubMessagePlatformHandler()._dispatch_inbound_message(
                db,
                uid="owner",
                session_id="session",
                dispatch=dispatch,
                reply_error=reply_error,
            )

            expected_message = t(ERR_LLM_UNEXPECTED_ERROR)
            if failure_kind == "business":
                expected_message = raw_error
            if not show_error_details:
                expected_message = custom_error
            assert result is (reply_outcome == "sent")
            assert replies == [expected_message]
            assert await system_setting_crud.get_by_key(db, marker_key) is None
            await db.commit()

        async with factory() as verification_db:
            assert await system_setting_crud.get_by_key(verification_db, marker_key) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_error", "expected_text", "custom_message"),
    [
        pytest.param("raw outbound failure", "raw outbound failure", None, id="short"),
        pytest.param(
            "x" * WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT,
            "x" * WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT,
            None,
            id="ascii-limit",
        ),
        pytest.param(
            "x" * (WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT + 1),
            "x" * WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT,
            None,
            id="ascii-over-limit",
        ),
        pytest.param("错" * 999 + "\U00020000" + "x" * 32, "错" * 999, None, id="four-byte-boundary"),
        pytest.param(
            "private outbound failure",
            "private outbound failure",
            '{"type":"assistant_files","files":[]}',
            id="custom-assistant-files-json",
        ),
        pytest.param(
            "private outbound failure",
            "private outbound failure",
            '{"type":"audit_confirmation","plain_text":"unexpected replacement"}',
            id="custom-audit-confirmation-json",
        ),
    ],
)
async def test_weixin_openclaw_outbound_error_is_truncated_before_enqueue(
    database_factory,
    monkeypatch,
    raw_error: str,
    expected_text: str,
    custom_message: str | None,
) -> None:
    sent_payloads: list[dict[str, Any]] = []

    async def capture_send(self: WeixinOpenClawAdapter, method: str, endpoint: str, **kwargs: Any) -> dict[str, Any]:
        assert method == "POST"
        assert endpoint == "ilink/bot/sendmessage"
        payload = kwargs.get("payload")
        assert isinstance(payload, dict)
        sent_payloads.append(payload)
        return {}

    monkeypatch.setattr(WeixinOpenClawAdapter, "request_json", capture_send)

    async with database_factory(foreign_keys=True, wal=True) as factory:
        monkeypatch.setattr(weixin_openclaw_platform, "AsyncSessionLocal", factory)
        monkeypatch.setattr(manager_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(notifier_module, "AsyncSessionLocal", factory)

        async with factory() as db:
            db.add(User(uid="owner", username="outbound-error-owner"))
            profile = Profile(uid="owner", name="Outbound error profile", configs={})
            db.add(profile)
            await db.flush()
            assert profile.id is not None
            profile_id = profile.id

            platform = MessagePlatform(
                name="Outbound error test",
                platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                status=MessagePlatformStatus.CONNECTED,
                is_enabled=True,
                uid="owner",
                profile_id=profile_id,
                config={"token": "test-platform-token"},
                state={"context_tokens": {"external-user": "context-token"}},
            )
            db.add(platform)
            await db.flush()
            assert platform.id is not None
            platform_id = platform.id
            await db.commit()

            db.add(
                ChatSession(
                    session_id="error-platform-session",
                    uid="owner",
                    profile_id=profile_id,
                    source="weixin-openclaw",
                    message_platform_id=platform_id,
                    message_platform_user_id="external-user",
                )
            )
            await db.flush()
            message = Message(
                session_id="error-platform-session",
                uid="owner",
                profile_id=profile_id,
                role=MessageRole.ERR,
                content=raw_error,
                is_processed=True,
            )
            log = SystemLog(level="ERROR", module="outbound-error-test", message=raw_error)
            db.add_all([message, log])
            await db.flush()
            assert message.id is not None
            assert log.id is not None
            message_id, log_id = message.id, log.id
            await db.commit()

        if custom_message is not None:
            async with factory() as db:
                await system_setting_crud.update_runtime_settings(
                    db,
                    SystemRuntimeSettings(show_error_details=False, custom_error_message=custom_message),
                )

        event = {
            "event_id": "outbound-error-test-event",
            "type": "proactive_reply_error",
            "content": raw_error,
            "message": raw_error,
            "error": raw_error,
        }
        original_event = event.copy()
        await notifier_module.send_session_event("owner", "error-platform-session", event)

        async with factory() as verification_db:
            outbox_items = (await verification_db.execute(select(MessagePlatformOutbox))).scalars().all()
            primary_items = [item for item in outbox_items if item.delivery == MessagePlatformOutboxDelivery.PRIMARY]
            auxiliary_items = [item for item in outbox_items if item.delivery == MessagePlatformOutboxDelivery.AUXILIARY]
            assert len(primary_items) == 1
            assert len(auxiliary_items) == 0
            primary_outbox = primary_items[0]
            assert primary_outbox.status == MessagePlatformOutboxStatus.PENDING
            assert primary_outbox.event == {**original_event, "content": expected_text}

        expected_sent_text = expected_text
        if custom_message is not None:
            expected_sent_text = custom_message
        manager = MessagePlatformPollingManager((WeixinOpenClawPlatformHandler(),))
        assert await manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.PRIMARY) == 1
        assert len(sent_payloads) == 1
        sent_message = sent_payloads[0]["msg"]
        assert sent_message["to_user_id"] == "external-user"
        assert sent_message["context_token"] == "context-token"
        assert sent_message["item_list"] == [{"type": 1, "text_item": {"text": expected_sent_text}}]
        assert len(sent_message["item_list"][0]["text_item"]["text"].encode("utf-8")) <= WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT
        assert event == original_event

        async with factory() as verification_db:
            outbox_items = (await verification_db.execute(select(MessagePlatformOutbox))).scalars().all()
            primary_items = [item for item in outbox_items if item.delivery == MessagePlatformOutboxDelivery.PRIMARY]
            auxiliary_items = [item for item in outbox_items if item.delivery == MessagePlatformOutboxDelivery.AUXILIARY]
            assert len(primary_items) == 1
            assert len(auxiliary_items) == 0
            outbox = primary_items[0]
            assert outbox.status == MessagePlatformOutboxStatus.SENT
            assert outbox.attempt_count == 1
            assert outbox.event["content"] == expected_text
            assert outbox.event["message"] == raw_error
            assert outbox.event["error"] == raw_error
            saved_message = await verification_db.get(Message, message_id)
            saved_log = await verification_db.get(SystemLog, log_id)
            assert saved_message is not None and saved_message.content == raw_error
            assert saved_log is not None and saved_log.message == raw_error


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_stage", ["session_selection", "chat_preparation"])
@pytest.mark.parametrize("failure_kind", ["business", "unexpected"])
@pytest.mark.parametrize("show_error_details", [True, False])
async def test_weixin_openclaw_inbound_error_display_rolls_back_failed_dispatch(
    database_factory,
    monkeypatch,
    failure_stage: str,
    failure_kind: str,
    show_error_details: bool,
) -> None:
    raw_error = "raw inbound failure"
    custom_error = "Friendly inbound error"
    marker_key = "weixin-openclaw-inbound-error-uncommitted"
    failure: Exception = RuntimeError(raw_error)
    if failure_kind == "business":
        failure = BaseBusinessException(message=raw_error)

    async with database_factory(foreign_keys=True, wal=True) as factory:
        monkeypatch.setattr(weixin_openclaw_platform, "AsyncSessionLocal", factory)

        async with factory() as db:
            db.add(User(uid="owner", username="inbound-error-owner"))
            profile = Profile(uid="owner", name="Inbound error profile", configs={})
            db.add(profile)
            await db.flush()
            assert profile.id is not None

            platform = MessagePlatform(
                name="Inbound error display test",
                platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                status=MessagePlatformStatus.CONNECTED,
                is_enabled=True,
                uid="owner",
                profile_id=profile.id,
                config={"token": "test-platform-token"},
                state={"context_tokens": {"external-user": "context-token"}},
            )
            db.add(platform)
            await system_setting_crud.update_runtime_settings(
                db,
                SystemRuntimeSettings(
                    show_error_details=show_error_details,
                    custom_error_message=custom_error,
                ),
            )
            await db.commit()

            assert platform.id is not None
            platform_id = platform.id
            handler = WeixinOpenClawPlatformHandler()
            signature = handler._adapter_signature(platform)
            adapter = handler._build_adapter(platform)

        async def _fail(db, *args, **kwargs):
            db.add(SystemSetting(key=marker_key, value="pending"))
            await db.flush()
            raise failure

        if failure_stage == "session_selection":
            monkeypatch.setattr(weixin_openclaw_adapter.session_crud, "get_latest_for_message_platform", _fail)
        if failure_stage == "chat_preparation":
            monkeypatch.setattr(weixin_openclaw_adapter, "resolve_profile_for_session", _fail)

        sent_payloads: list[dict[str, Any]] = []

        async def capture_send(method: str, endpoint: str, **kwargs: Any) -> dict[str, Any]:
            assert method == "POST"
            assert endpoint == "ilink/bot/sendmessage"
            payload = kwargs.get("payload")
            assert isinstance(payload, dict)
            sent_payloads.append(payload)
            return {"ret": 0}

        monkeypatch.setattr(adapter, "request_json", capture_send)
        message = WeixinOpenClawMessage(
            user_id="external-user",
            text="hello",
            session_id="weixin-openclaw:external-user",
            context_token="context-token",
        )
        try:
            await handler._handle_message(
                adapter,
                message,
                uid="owner",
                platform_id=platform_id,
                adapter_signature=signature,
                use_stream_dispatch=False,
            )
        finally:
            await adapter.close()

        expected_error = t(ERR_LLM_UNEXPECTED_ERROR)
        if failure_kind == "business":
            expected_error = raw_error
        if not show_error_details:
            expected_error = custom_error

        assert len(sent_payloads) == 1
        sent_message = sent_payloads[0]["msg"]
        assert sent_message["to_user_id"] == "external-user"
        assert sent_message["context_token"] == "context-token"
        assert sent_message["item_list"] == [{"type": 1, "text_item": {"text": expected_error}}]

        async with factory() as verification_db:
            assert await system_setting_crud.get_by_key(verification_db, marker_key) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply_text", "expected_parts"),
    [
        pytest.param("实际回复", ("实际回复",), id="short"),
        pytest.param(
            "a" * 1800 + "\n" + "b" * 1800,
            ("a" * 1800, "b" * 1800),
            id="split",
        ),
    ],
)
async def test_send_receipt_storage_failure_keeps_successful_weixin_outbox_sent(
    database_factory,
    monkeypatch,
    reply_text: str,
    expected_parts: tuple[str, ...],
) -> None:
    sent_texts: list[str] = []
    request_payloads: list[dict[str, Any]] = []

    async def capture_send(
        self: WeixinOpenClawAdapter,
        method: str,
        endpoint: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        assert method == "POST"
        assert endpoint == "ilink/bot/sendmessage"
        payload = kwargs.get("payload")
        assert isinstance(payload, dict)
        message = payload.get("msg")
        assert isinstance(message, dict)
        item_list = message.get("item_list")
        assert isinstance(item_list, list)
        assert len(item_list) == 1
        item = item_list[0]
        assert isinstance(item, dict)
        text_item = item.get("text_item")
        assert isinstance(text_item, dict)
        text = text_item.get("text")
        assert isinstance(text, str)
        sent_texts.append(text)
        request_payloads.append(payload)
        return {"ret": 0, "message_id": f"receipt-failure-message-{len(sent_texts)}"}

    async def fail_save_send_receipt(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("receipt storage failed")

    monkeypatch.setattr(WeixinOpenClawAdapter, "request_json", capture_send)
    monkeypatch.setattr(manager_module, "save_message_platform_send_receipt", fail_save_send_receipt)

    session_id = "send-receipt-failure-session"
    async with database_factory(foreign_keys=True, wal=True) as factory:
        monkeypatch.setattr(weixin_openclaw_platform, "AsyncSessionLocal", factory)
        monkeypatch.setattr(manager_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(notifier_module, "AsyncSessionLocal", factory)

        async with factory() as db:
            db.add(User(uid="owner", username="send-receipt-owner"))
            profile = Profile(uid="owner", name="Send receipt profile", configs={})
            db.add(profile)
            await db.flush()
            assert profile.id is not None
            profile_id = profile.id

            platform = MessagePlatform(
                name="Send receipt failure test",
                platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                status=MessagePlatformStatus.CONNECTED,
                is_enabled=True,
                uid="owner",
                profile_id=profile_id,
                config={"token": "test-platform-token"},
                state={"context_tokens": {"external-user": "context-token"}},
            )
            db.add(platform)
            await db.flush()
            assert platform.id is not None
            platform_id = platform.id
            db.add(
                ChatSession(
                    session_id=session_id,
                    uid="owner",
                    profile_id=profile_id,
                    source="weixin-openclaw",
                    message_platform_id=platform_id,
                    message_platform_user_id="external-user",
                )
            )
            await db.commit()

        await notifier_module.send_session_event(
            "owner",
            session_id,
            {
                "event_id": "send-receipt-storage-failure-event",
                "type": "proactive_reply",
                "content": reply_text,
            },
        )

        async with factory() as verification_db:
            outbox_items = (await verification_db.execute(select(MessagePlatformOutbox))).scalars().all()
            assert len(outbox_items) == 1
            outbox = outbox_items[0]
            assert outbox.delivery == MessagePlatformOutboxDelivery.PRIMARY
            assert outbox.status == MessagePlatformOutboxStatus.PENDING
            assert outbox.id is not None
            outbox_id = outbox.id

        manager = MessagePlatformPollingManager((WeixinOpenClawPlatformHandler(),))
        assert await manager.process_outbox_batch() == 1
        assert sent_texts == list(expected_parts)
        assert len(request_payloads) == len(expected_parts)

        async with factory() as verification_db:
            outbox = await verification_db.get(MessagePlatformOutbox, outbox_id)
            assert outbox is not None
            assert outbox.status == MessagePlatformOutboxStatus.SENT
            assert outbox.attempt_count == 1

        assert await manager.process_outbox_batch() == 0
        assert sent_texts == list(expected_parts)
        assert len(request_payloads) == len(expected_parts)
