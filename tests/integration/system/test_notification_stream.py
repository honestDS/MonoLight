import asyncio
import json
import secrets
from types import SimpleNamespace

import pytest
import pytest_asyncio

import app.core.notifications.stream as notification_stream_module
from app.core.constants import NOTIFICATION_MAX_FRAME_BYTES
from app.core.notifications.client import NotificationClient
from app.core.notifications.config import NotificationConfig
from app.core.notifications.protocol import (
    Notification,
    NotificationResource,
    NotificationScope,
    NotificationTopic,
)
from app.core.notifications.runtime import NotificationRuntime
from app.core.notifications.server import NotificationServer

_WAIT_SECONDS = 5.0
_STREAM_TOPIC = NotificationTopic.SESSION_REPLY_STREAM.value
_RESOURCE = NotificationResource(type="session_reply_work", id="stream-work-1")
_SCOPE = NotificationScope(uid="stream-user", session_id="stream-session")
_RUNTIME_TASK_NAMES = frozenset(
    {
        "notification-runtime-listener",
        "notification-stream-sender",
        "transaction-notification-publisher",
    }
)


def _stream_notification(
    marker: str,
    *,
    content: str | None = None,
    event_type: str = "content",
) -> Notification:
    event: dict[str, object] = {"type": event_type, "marker": marker}
    if content is not None:
        event["fragment_id"] = marker
        event["content"] = content
    return Notification(
        topic=_STREAM_TOPIC,
        event="event",
        source="test-stream-source",
        scope=_SCOPE,
        resource=_RESOURCE,
        data={"event": event},
    )


def _stream_events(notifications: list[Notification]) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for notification in notifications:
        event = notification.data.get("event")
        assert isinstance(event, dict)
        events.append(event)
    return events


async def _collect_stream(
    inbox,
    expected_count: int,
) -> list[Notification]:
    deadline = asyncio.get_running_loop().time() + _WAIT_SECONDS
    notifications: list[Notification] = []
    while len(notifications) < expected_count:
        remaining = deadline - asyncio.get_running_loop().time()
        assert remaining > 0, "timed out waiting for stream notification delivery"
        assert await inbox.wait(remaining), "timed out waiting for stream notification delivery"
        batch = inbox.take()
        assert not batch.full_scan
        notifications.extend(batch.notifications)
    assert len(notifications) == expected_count
    return notifications


def _live_notification_tasks() -> list[asyncio.Task]:
    current_task = asyncio.current_task()
    return [task for task in asyncio.all_tasks() if task is not current_task and not task.done() and task.get_name() in _RUNTIME_TASK_NAMES]


@pytest_asyncio.fixture
async def notification_stream_context():
    token = secrets.token_hex(32)
    server = NotificationServer(NotificationConfig(host="127.0.0.1", port=0, token=token))
    runtimes: list[NotificationRuntime] = []
    try:
        await asyncio.wait_for(server.start(), timeout=_WAIT_SECONDS)
        host, port = server.address
        config = NotificationConfig(host=host, port=port, token=token)

        sender = NotificationRuntime(NotificationClient(config, "ordered-stream-sender"))
        first_receiver = NotificationRuntime(NotificationClient(config, "ordered-stream-receiver-one"))
        second_receiver = NotificationRuntime(NotificationClient(config, "ordered-stream-receiver-two"))
        first_inbox = first_receiver.subscribe_stream((_STREAM_TOPIC,))
        second_inbox = second_receiver.subscribe_stream((_STREAM_TOPIC,))
        runtimes.extend((sender, first_receiver, second_receiver))

        sender.start()
        first_receiver.start()
        second_receiver.start()
        await asyncio.wait_for(
            asyncio.gather(first_receiver.wait_ready(), second_receiver.wait_ready()),
            timeout=_WAIT_SECONDS,
        )

        for inbox in (first_inbox, second_inbox):
            initial_batch = inbox.take()
            assert initial_batch.full_scan
            assert not initial_batch.notifications

        yield SimpleNamespace(
            sender=sender,
            first_receiver=first_receiver,
            second_receiver=second_receiver,
            first_inbox=first_inbox,
            second_inbox=second_inbox,
            runtimes=runtimes,
        )
    finally:
        await asyncio.wait_for(
            asyncio.gather(
                *(runtime.stop() for runtime in reversed(runtimes)),
                return_exceptions=True,
            ),
            timeout=_WAIT_SECONDS * 2,
        )
        await asyncio.wait_for(server.stop(), timeout=_WAIT_SECONDS * 2)


@pytest.mark.asyncio
async def test_ordered_stream_delivers_same_resource_fragments_in_order(
    notification_stream_context,
):
    context = notification_stream_context
    markers = [f"fragment-{index:02d}" for index in range(1000)]
    notifications = [_stream_notification(marker, content=f"片段正文-{marker}") for marker in markers]

    collection_tasks = [
        asyncio.create_task(_collect_stream(context.first_inbox, len(notifications))),
        asyncio.create_task(_collect_stream(context.second_inbox, len(notifications))),
    ]
    try:
        for notification in notifications:
            assert context.sender.publish_stream(notification)
        await asyncio.wait_for(context.sender.flush(), timeout=_WAIT_SECONDS)
        first_delivery, second_delivery = await asyncio.gather(*collection_tasks)
    finally:
        for task in collection_tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*collection_tasks, return_exceptions=True)

    expected_content = [f"片段正文-{marker}" for marker in markers]
    for delivery in (first_delivery, second_delivery):
        events = _stream_events(delivery)
        assert len(delivery) == len(notifications)
        assert [event["type"] for event in events] == ["content"] * len(notifications)
        assert [event["fragment_id"] for event in events] == markers
        assert [event["content"] for event in events] == expected_content
        assert all(notification.resource == _RESOURCE for notification in delivery)
    assert first_delivery == second_delivery


@pytest.mark.asyncio
async def test_stream_queue_rejects_over_byte_budget_and_releases_after_send(
    notification_stream_context,
    monkeypatch: pytest.MonkeyPatch,
):
    context = notification_stream_context
    markers = ["byte-1", "byte-2", "byte-3"]
    content = "短中文正文"
    notifications = [_stream_notification(marker, content=content) for marker in markers]
    queue_bytes = sum(
        len(
            json.dumps(
                notification.data,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        for notification in notifications[:2]
    )
    monkeypatch.setattr(notification_stream_module, "NOTIFICATION_STREAM_QUEUE_BYTES", queue_bytes)

    assert context.sender.publish_stream(notifications[0]) is True
    assert context.sender.publish_stream(notifications[1]) is True
    assert context.sender.publish_stream(notifications[2]) is False

    await asyncio.wait_for(context.sender.flush(), timeout=_WAIT_SECONDS)
    first_delivery = await _collect_stream(context.first_inbox, 2)
    second_delivery = await _collect_stream(context.second_inbox, 2)

    for delivery in (first_delivery, second_delivery):
        events = _stream_events(delivery)
        assert [event["marker"] for event in events] == markers[:2]
        assert [event["content"] for event in events] == [content, content]
        assert markers[2] not in [event["marker"] for event in events]

    assert context.sender.publish_stream(notifications[2]) is True
    await asyncio.wait_for(context.sender.flush(), timeout=_WAIT_SECONDS)
    first_retry = await _collect_stream(context.first_inbox, 1)
    second_retry = await _collect_stream(context.second_inbox, 1)

    for delivery in (first_retry, second_retry):
        events = _stream_events(delivery)
        assert len(delivery) == 1
        assert [event["marker"] for event in events] == [markers[2]]
        assert [event["content"] for event in events] == [content]
        assert [event["marker"] for event in events].count(markers[2]) == 1


@pytest.mark.asyncio
async def test_ordered_stream_reassembles_large_chinese_body_before_control_message(
    notification_stream_context,
):
    context = notification_stream_context
    large_body = "中文流式正文片段" * 8_000
    assert len(large_body.encode("utf-8")) > NOTIFICATION_MAX_FRAME_BYTES
    large_notification = _stream_notification("large-fragment", content=large_body)
    control_notification = _stream_notification("after-large-control", event_type="control")

    assert context.sender.publish_stream(large_notification)
    assert context.sender.publish_stream(control_notification)
    await asyncio.wait_for(context.sender.flush(), timeout=_WAIT_SECONDS)

    first_delivery = await _collect_stream(context.first_inbox, 2)
    second_delivery = await _collect_stream(context.second_inbox, 2)

    for delivery in (first_delivery, second_delivery):
        events = _stream_events(delivery)
        assert [event["type"] for event in events] == ["content", "control"]
        assert events[0]["fragment_id"] == "large-fragment"
        assert events[0]["content"] == large_body
        assert events[1]["marker"] == "after-large-control"
        assert [event.get("content") for event in events].count(large_body) == 1
    assert first_delivery == second_delivery


@pytest.mark.asyncio
async def test_slow_stream_inbox_overflows_without_blocking_ordered_fast_receiver(
    notification_stream_context,
    monkeypatch: pytest.MonkeyPatch,
):
    context = notification_stream_context
    monkeypatch.setattr(notification_stream_module, "NOTIFICATION_INBOX_MAX_ITEMS", 8)
    markers = [f"pressure-{index:02d}" for index in range(9)]
    fast_delivery: list[Notification] = []
    fast_batches: asyncio.Queue[int] = asyncio.Queue()

    async def consume_fast_receiver() -> None:
        while len(fast_delivery) < len(markers):
            assert await context.first_inbox.wait(_WAIT_SECONDS)
            batch = context.first_inbox.take()
            assert not batch.full_scan
            fast_delivery.extend(batch.notifications)
            await fast_batches.put(len(fast_delivery))

    consumer_task = asyncio.create_task(
        consume_fast_receiver(),
        name="test-fast-notification-stream-consumer",
    )
    try:
        for index, marker in enumerate(markers):
            assert context.sender.publish_stream(_stream_notification(marker, content=marker))
            await asyncio.wait_for(context.sender.flush(), timeout=_WAIT_SECONDS)
            assert await asyncio.wait_for(fast_batches.get(), timeout=_WAIT_SECONDS) == index + 1

        await asyncio.wait_for(consumer_task, timeout=_WAIT_SECONDS)
        assert await context.second_inbox.wait(_WAIT_SECONDS)
        slow_batch = context.second_inbox.take()
        assert slow_batch.full_scan
        assert not slow_batch.notifications
    finally:
        if not consumer_task.done():
            consumer_task.cancel()
        await asyncio.gather(consumer_task, return_exceptions=True)

    fast_events = _stream_events(fast_delivery)
    assert [event["marker"] for event in fast_events] == markers
    assert [event["content"] for event in fast_events] == markers


@pytest.mark.asyncio
async def test_stream_runtime_restart_signals_full_scan_and_stops_without_tasks(
    notification_stream_context,
):
    context = notification_stream_context
    await asyncio.wait_for(context.first_receiver.stop(), timeout=_WAIT_SECONDS * 2)

    context.first_receiver.start()
    await asyncio.wait_for(context.first_receiver.wait_ready(), timeout=_WAIT_SECONDS)
    reset_batch = context.first_inbox.take()
    assert reset_batch.full_scan
    assert not reset_batch.notifications

    await asyncio.wait_for(
        asyncio.gather(*(runtime.stop() for runtime in reversed(context.runtimes))),
        timeout=_WAIT_SECONDS * 2,
    )
    assert not _live_notification_tasks()
