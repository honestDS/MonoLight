from typing import Any

import pytest
from sqlmodel import select

from app.core.message_platforms import manager as manager_module
from app.core.message_platforms import notifier as notifier_module
from app.core.message_platforms.base import MessagePlatformHandler, UnsupportedMessagePlatformEvent
from app.core.message_platforms.manager import MessagePlatformPollingManager
from app.models.message_platform import MessagePlatform, MessagePlatformCreate, MessagePlatformType
from app.models.message_platform_outbox import MessagePlatformOutbox, MessagePlatformOutboxStatus
from app.models.profile import Profile
from app.models.prompt import PromptLibrary
from app.models.session import ChatSession
from app.schemas.message_platform import MessagePlatformSendReceiptHandler


def test_message_platform_create_defaults_and_accepts_stream_dispatch_setting():
    assert MessagePlatformCreate(name="default-platform").use_stream_dispatch is False
    assert MessagePlatformCreate(name="stream-platform", use_stream_dispatch=True).use_stream_dispatch is True


@pytest.mark.asyncio
async def test_message_platform_orm_saves_and_reads_stream_dispatch_setting(database_factory):
    async with database_factory(tables=[MessagePlatform.__table__]) as session_factory:
        async with session_factory() as session:
            default_platform = MessagePlatform(
                name="default-platform",
                platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
            )
            stream_platform = MessagePlatform(
                name="stream-platform",
                platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                use_stream_dispatch=True,
            )
            session.add_all([default_platform, stream_platform])
            await session.commit()
            platform_ids = [default_platform.id, stream_platform.id]

        async with session_factory() as session:
            saved_platforms = [await session.get(MessagePlatform, platform_id) for platform_id in platform_ids]

        assert [platform.use_stream_dispatch for platform in saved_platforms if platform is not None] == [False, True]


class RecordingRetractionHandler(MessagePlatformHandler):
    platform_type = MessagePlatformType.WEIXIN_OPENCLAW
    sources = frozenset({"future-stream"})

    def __init__(self) -> None:
        self.sent_events: list[tuple[str, str, str, dict[str, Any]]] = []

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
        self.sent_events.append((uid, session_id, source, event))
        return True


class UnsupportedRetractionHandler(MessagePlatformHandler):
    platform_type = MessagePlatformType.WEIXIN_OPENCLAW
    sources = frozenset({"weixin-openclaw"})

    def __init__(self) -> None:
        self.received_events: list[tuple[str, str, str, dict[str, Any]]] = []
        self.sent_events: list[tuple[str, str, str, dict[str, Any]]] = []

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
        self.received_events.append((uid, session_id, source, event))
        if event.get("type") == "response_retracted":
            raise UnsupportedMessagePlatformEvent("response_retracted")
        self.sent_events.append((uid, session_id, source, event))
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["future-stream", "weixin-openclaw"])
async def test_response_retraction_is_deduplicated_and_dispatched(database_factory, monkeypatch, source):
    async with database_factory(
        tables=[PromptLibrary.__table__, Profile.__table__, ChatSession.__table__, MessagePlatformOutbox.__table__],
        foreign_keys=True,
    ) as factory:
        monkeypatch.setattr(notifier_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(manager_module, "AsyncSessionLocal", factory)

        async def _unexpected_refinement(*args, **kwargs):
            pytest.fail("control event must not be refined")

        monkeypatch.setattr(notifier_module, "process_outbound_text_event", _unexpected_refinement)

        async with factory() as db:
            db.add(ChatSession(session_id="session", uid="uid", source=source, show_tool_calls=False))
            await db.commit()

        event = {
            "type": "response_retracted",
            "session_id": "session",
            "work_id": 41,
            "work_sequence_no": 3,
            "response_id": "response-1",
            "turn": 2,
            "event_sequence_no": 7,
            "content": "拒绝说明" * 1200,
            "reasoning_content": "安全快照",
            "message_id": 123,
            "finish_reason": "refusal",
        }
        await notifier_module.send_session_stream_event("uid", "session", event)
        await notifier_module.send_session_stream_event("uid", "session", event)

        expected_event = {**event, "event_id": "stream_response_retracted:41:7"}
        async with factory() as db:
            items = list((await db.execute(select(MessagePlatformOutbox))).scalars().all())
        assert len(items) == 1
        assert (items[0].uid, items[0].session_id, items[0].source, items[0].event) == ("uid", "session", source, expected_event)

        recording_handler = RecordingRetractionHandler()
        unsupported_handler = UnsupportedRetractionHandler()
        handler = unsupported_handler
        expected_sent = []
        if source == "future-stream":
            handler = recording_handler
            expected_sent = [("uid", "session", source, expected_event)]
        manager = MessagePlatformPollingManager((handler,))

        assert await manager.process_outbox_batch() == 1
        assert recording_handler.sent_events == expected_sent
        if source == "weixin-openclaw":
            assert unsupported_handler.received_events == [("uid", "session", source, expected_event)]
            assert unsupported_handler.sent_events == []
        async with factory() as db:
            saved = await db.get(MessagePlatformOutbox, items[0].id)
            assert saved.status == MessagePlatformOutboxStatus.SENT
            assert saved.attempt_count == 1

        assert await manager.process_outbox_batch() == 0
        assert recording_handler.sent_events == expected_sent
