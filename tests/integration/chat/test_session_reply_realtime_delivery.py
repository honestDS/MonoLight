import asyncio
import json
import secrets
from collections.abc import Awaitable
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from sqlmodel import select

import app.core.notifications.stream as notification_stream_module
import app.core.session_reply_queue.manager_result as manager_result_module
from app.core.constants import ERR_SESSION_NO_PERMISSION
from app.core.crud.session.reply_stream_event import session_reply_stream_event_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.i18n import t
from app.core.notifications.client import NotificationClient
from app.core.notifications.config import NotificationConfig
from app.core.notifications.protocol import Notification, NotificationResource, NotificationScope, NotificationTopic
from app.core.notifications.runtime import NotificationRuntime
from app.core.notifications.server import NotificationServer
from app.core.notifications.transactions import notify_after_commit
from app.core.session_reply_queue import stream_writer as stream_writer_module
from app.core.session_reply_queue.stream_hub import SessionReplyStreamHub
from app.core.session_reply_queue.stream_writer import SessionReplyStreamWriter
from app.models.message import Message, MessageRole, MessageType
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus
from tests.integration.chat.test_chat_websocket_permissions import (
    _close_socket,
    _open_socket,
    _Runtime,
    _seed_sessions,
)
from tests.integration.chat.test_chat_websocket_stream_workflow import (
    _persist_stream_outcome,
    _submit_real_work,
)
from tests.integration.chat.test_chat_websocket_stream_workflow import (
    websocket_runtime as _websocket_runtime,
)

websocket_runtime = _websocket_runtime

_TIMEOUT_SECONDS = 5


async def _wait(awaitable: Awaitable[Any]) -> Any:
    return await asyncio.wait_for(awaitable, timeout=_TIMEOUT_SECONDS)


async def _load_stream_rows(
    runtime: _Runtime,
    work_id: int,
) -> list[SessionReplyStreamEvent]:
    async with runtime.factory() as db:
        result = await db.execute(select(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id == work_id).order_by(SessionReplyStreamEvent.sequence_no))
        return list(result.scalars().all())


def _matching_events(
    socket: Any,
    *,
    work_id: int,
    event_type: str,
) -> list[dict[str, Any]]:
    return [event for event in socket.sent if event.get("work_id") == work_id and event.get("type") == event_type]


@pytest_asyncio.fixture
async def session_reply_stream_harness(websocket_runtime: _Runtime):
    token = secrets.token_hex(32)
    server = NotificationServer(NotificationConfig(host="127.0.0.1", port=0, token=token))
    notifications: NotificationRuntime | None = None
    hub: SessionReplyStreamHub | None = None
    try:
        await _wait(server.start())
        host, port = server.address
        notification_config = NotificationConfig(host=host, port=port, token=token)
        engine = websocket_runtime.factory.kw["bind"]
        assert engine is not None
        notifications = NotificationRuntime(
            NotificationClient(notification_config, "session-reply-realtime-harness"),
            bind=engine.sync_engine,
        )
        inbox = notifications.subscribe_stream(
            (
                NotificationTopic.SESSION_REPLY_STREAM,
                NotificationTopic.SESSION_REPLY,
            )
        )
        hub = SessionReplyStreamHub(inbox)
        notifications.start()
        await _wait(notifications.wait_ready())
        hub.start()
        yield SimpleNamespace(notifications=notifications, hub=hub, inbox=inbox)
    finally:
        if hub is not None:
            await _wait(hub.stop())
        if notifications is not None:
            await _wait(notifications.stop())
        await _wait(server.stop())


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_reply", [False, True])
async def test_idle_websocket_receives_unsaved_content_after_cross_connection_submission(
    websocket_runtime: _Runtime,
    session_reply_stream_harness: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    prior_reply: bool,
) -> None:
    runtime = websocket_runtime
    session_id = "ws-idle-unsaved-content"
    worker_id = "ws-idle-unsaved-content-worker"
    response_id = "ws-idle-unsaved-content-response"
    content_text = "unsaved realtime content"
    await _seed_sessions(runtime, [(session_id, "owner", "ws")])
    if prior_reply:
        prior_work_id = await _submit_real_work(
            runtime,
            session_id,
            message="previous completed input",
            request_id="ws-idle-unsaved-content-prior-request",
        )
        await _persist_stream_outcome(
            runtime,
            prior_work_id,
            status=SessionReplyWorkStatus.SUCCEEDED,
            content="previous completed reply",
        )

    observer_socket = observer_task = None
    secondary_socket = secondary_task = None
    writer: SessionReplyStreamWriter | None = None
    try:
        observer_socket, observer_task = await _wait(_open_socket(uid="owner", is_superuser=False))
        observer_socket.app.state.session_reply_stream_hub = session_reply_stream_harness.hub
        await observer_socket.feed(
            {
                "type": "resume",
                "session_id": session_id,
                "history_message_id": 0,
            }
        )
        await _wait(observer_socket.wait_for(lambda event: event.get("type") == "resume_complete" and event.get("session_id") == session_id))

        secondary_socket, secondary_task = await _wait(_open_socket(uid="owner", is_superuser=False))
        secondary_socket.app.state.session_reply_stream_hub = session_reply_stream_harness.hub
        request_id = "ws-idle-unsaved-content-request"
        await secondary_socket.feed(
            {
                "message": "new cross connection input",
                "session_id": session_id,
                "request_id": request_id,
            }
        )
        accepted = await _wait(secondary_socket.wait_for_request(request_id))
        assert accepted["type"] == "input_accepted"
        work_id = accepted["work_id"]
        assert isinstance(work_id, int)

        async with runtime.factory() as db:
            claimed_work = await session_reply_work_item_crud.claim_next(
                db,
                worker_id=worker_id,
                lease_seconds=3600,
                independent_only=False,
                session_ids={session_id},
            )
        assert claimed_work is not None
        assert claimed_work.id == work_id
        assert claimed_work.status == SessionReplyWorkStatus.RUNNING

        monkeypatch.setattr(
            stream_writer_module,
            "SESSION_REPLY_STREAM_BATCH_INTERVAL_SECONDS",
            3600,
        )
        writer = SessionReplyStreamWriter(
            work_id=work_id,
            uid="owner",
            session_id=session_id,
            work_sequence_no=claimed_work.sequence_no,
            worker_id=worker_id,
            next_sequence=1,
            session_factory=runtime.factory,
            publisher=session_reply_stream_harness.notifications.publish_stream,
        )

        stream_start = await _wait(writer.publish({"type": "stream_start"}))
        await _wait(session_reply_stream_harness.notifications.flush())
        await _wait(observer_socket.wait_for(lambda event: event.get("event_id") == stream_start["event_id"]))
        await _wait(secondary_socket.wait_for(lambda event: event.get("event_id") == stream_start["event_id"]))

        content_fragment = await _wait(
            writer.publish(
                {
                    "type": "content",
                    "response_id": response_id,
                    "content": content_text,
                }
            )
        )
        await _wait(session_reply_stream_harness.notifications.flush())
        observer_content, secondary_content = await _wait(
            asyncio.gather(
                observer_socket.wait_for(lambda event: event.get("event_id") == content_fragment["event_id"]),
                secondary_socket.wait_for(lambda event: event.get("event_id") == content_fragment["event_id"]),
            )
        )
        assert observer_content["event_id"] == secondary_content["event_id"] == content_fragment["event_id"]
        assert observer_content["fragment_id"] == secondary_content["fragment_id"] == content_fragment["fragment_id"]
        assert observer_content["content"] == secondary_content["content"] == content_text

        before_flush_rows = await _load_stream_rows(runtime, work_id)
        assert [row.sequence_no for row in before_flush_rows] == [1]
        assert [row.event["type"] for row in before_flush_rows] == ["stream_start"]
        async with runtime.factory() as db:
            running_work = await db.get(SessionReplyWorkItem, work_id)
        assert running_work is not None
        assert running_work.status == SessionReplyWorkStatus.RUNNING
        assert not any(event.get("type") == "done" and event.get("work_id") == work_id for event in observer_socket.sent)

        await _wait(writer.flush())
        await _wait(session_reply_stream_harness.notifications.flush())
        persisted_rows = await _load_stream_rows(runtime, work_id)
        assert [row.sequence_no for row in persisted_rows] == [1, 2]
        assert [row.event["type"] for row in persisted_rows] == ["stream_start", "content"]
    finally:
        if secondary_socket is not None and secondary_task is not None:
            await _wait(_close_socket(secondary_socket, secondary_task))
        if observer_socket is not None and observer_task is not None:
            await _wait(_close_socket(observer_socket, observer_task))
        if writer is not None:
            await _wait(writer.close(abort=True))

    assert session_reply_stream_harness.hub._subscribers == {}
    assert session_reply_stream_harness.hub._subscriber_wakeups == {}


@pytest.mark.asyncio
async def test_persisted_content_replays_when_live_content_and_checkpoint_hit_stream_budget(
    websocket_runtime: _Runtime,
    session_reply_stream_harness: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocker: Notification | None = None
    blocker_started = asyncio.Event()
    blocker_gate = asyncio.Event()
    original_publisher = NotificationClient.publisher

    @asynccontextmanager
    async def gated_publisher(self: NotificationClient):
        async with original_publisher(self) as publish:

            async def _publish(notification: Notification):
                if blocker is not None and notification.notification_id == blocker.notification_id:
                    blocker_started.set()
                    await blocker_gate.wait()
                return await publish(notification)

            yield _publish

    monkeypatch.setattr(NotificationClient, "publisher", gated_publisher)

    runtime = websocket_runtime
    session_id = "ws-persisted-replay-under-stream-pressure"
    worker_id = "ws-persisted-replay-under-stream-pressure-worker"
    response_id = "ws-persisted-replay-under-stream-pressure-response"
    content_text = "persisted content after realtime budget rejection"
    socket: Any | None = None
    socket_task: asyncio.Task[Any] | None = None
    writer: SessionReplyStreamWriter | None = None
    try:
        await _seed_sessions(runtime, [(session_id, "owner", "ws")])
        work_id = await _submit_real_work(
            runtime,
            session_id,
            message="replay persisted content when realtime delivery is full",
            request_id="ws-persisted-replay-under-stream-pressure-request",
        )
        async with runtime.factory() as db:
            claimed_work = await session_reply_work_item_crud.claim_next(
                db,
                worker_id=worker_id,
                lease_seconds=3600,
                independent_only=False,
                session_ids={session_id},
            )
        assert claimed_work is not None
        assert claimed_work.id == work_id
        assert claimed_work.status == SessionReplyWorkStatus.RUNNING

        monkeypatch.setattr(manager_result_module, "NOTIFICATION_RECONCILE_INTERVAL_SECONDS", 3600)
        persisted_read_waiting = asyncio.Event()
        current_work_id = work_id
        original_list_after_sequence = session_reply_stream_event_crud.list_after_sequence

        async def observe_empty_read(
            db: Any,
            *,
            work_id: int,
            after_sequence_no: int,
            limit: int = 100,
        ) -> list[SessionReplyStreamEvent]:
            events = await original_list_after_sequence(
                db,
                work_id=work_id,
                after_sequence_no=after_sequence_no,
                limit=limit,
            )
            if work_id == current_work_id and not events:
                persisted_read_waiting.set()
            return events

        monkeypatch.setattr(session_reply_stream_event_crud, "list_after_sequence", observe_empty_read)

        socket, socket_task = await _wait(_open_socket(uid="owner", is_superuser=False))
        socket.app.state.session_reply_stream_hub = session_reply_stream_harness.hub
        await socket.feed(
            {
                "type": "resume",
                "session_id": session_id,
                "history_message_id": 0,
            }
        )
        await _wait(persisted_read_waiting.wait())

        monkeypatch.setattr(
            stream_writer_module,
            "SESSION_REPLY_STREAM_BATCH_INTERVAL_SECONDS",
            3600,
        )
        writer = SessionReplyStreamWriter(
            work_id=work_id,
            uid="owner",
            session_id=session_id,
            work_sequence_no=claimed_work.sequence_no,
            worker_id=worker_id,
            next_sequence=1,
            session_factory=runtime.factory,
            publisher=session_reply_stream_harness.notifications.publish_stream,
        )

        stream_start = await _wait(writer.publish({"type": "stream_start"}))
        await _wait(session_reply_stream_harness.notifications.flush())
        await _wait(socket.wait_for(lambda event: event.get("event_id") == stream_start["event_id"]))

        blocker = Notification(
            topic=NotificationTopic.SESSION_REPLY_STREAM,
            event="event",
            source="test-stream-blocker",
            scope=NotificationScope(uid="other", session_id="other-session"),
            resource=NotificationResource(type="session_reply_work", id="1"),
            data={
                "event": {
                    "type": "content",
                    "session_id": "other-session",
                    "work_id": 1,
                    "work_sequence_no": 1,
                    "event_sequence_no": 1,
                    "response_id": "test-stream-blocker-response",
                    "fragment_id": "test-stream-blocker-fragment",
                    "event_id": "test-stream-blocker-event",
                    "content": "b" * 1000,
                }
            },
        )
        blocker_size = len(
            json.dumps(
                blocker.data,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        assert blocker_size >= 1000
        monkeypatch.setattr(notification_stream_module, "NOTIFICATION_STREAM_QUEUE_BYTES", blocker_size)
        assert session_reply_stream_harness.notifications.publish_stream(blocker) is True
        await _wait(blocker_started.wait())

        content_fragment = await _wait(
            writer.publish(
                {
                    "type": "content",
                    "response_id": response_id,
                    "content": content_text,
                }
            )
        )
        await _wait(writer.flush())
        await _wait(session_reply_stream_harness.notifications.publisher.flush())

        delivered_content = await _wait(socket.wait_for(lambda event: event.get("event_id") == content_fragment["event_id"]))
        assert delivered_content["type"] == "content"
        assert delivered_content["work_id"] == work_id
        assert delivered_content["event_id"] == content_fragment["event_id"]
        assert delivered_content["fragment_id"] == content_fragment["fragment_id"]
        assert delivered_content["content"] == content_text
        assert delivered_content["persisted"] is True

        persisted_rows = await _load_stream_rows(runtime, work_id)
        assert [row.sequence_no for row in persisted_rows] == [1, 2]
        assert [row.event["type"] for row in persisted_rows] == ["stream_start", "content"]
        assert persisted_rows[1].event["fragment_id"] == content_fragment["fragment_id"]
        assert persisted_rows[1].event["content"] == content_text

        async with runtime.factory() as db:
            running_work = await db.get(SessionReplyWorkItem, work_id)
        assert running_work is not None
        assert running_work.status == SessionReplyWorkStatus.RUNNING
        assert not _matching_events(socket, work_id=work_id, event_type="done")
        assert len([event for event in socket.sent if event.get("event_id") == content_fragment["event_id"]]) == 1
        assert not blocker_gate.is_set()
    finally:
        blocker_gate.set()
        if socket is not None and socket_task is not None:
            await _wait(_close_socket(socket, socket_task))
        if writer is not None:
            await _wait(writer.close(abort=True))
        await _wait(session_reply_stream_harness.notifications.flush())


@pytest.mark.asyncio
async def test_session_reply_realtime_delivery_is_shared_persisted_replayed_and_owner_scoped(
    websocket_runtime: _Runtime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = websocket_runtime
    session_id = "ws-realtime-delivery"
    response_id = "ws-realtime-response"
    worker_id = "ws-realtime-worker"
    content_text = "realtime answer"
    reasoning_text = "realtime reasoning"

    await _seed_sessions(runtime, [(session_id, "owner", "ws")])
    work_id = await _submit_real_work(
        runtime,
        session_id,
        message="deliver this response in real time",
        request_id="ws-realtime-delivery-request",
    )
    async with runtime.factory() as db:
        claimed_work = await session_reply_work_item_crud.claim_next(
            db,
            worker_id=worker_id,
            lease_seconds=3600,
            independent_only=False,
            session_ids={session_id},
        )
    assert claimed_work is not None
    assert claimed_work.id == work_id
    assert claimed_work.status == SessionReplyWorkStatus.RUNNING
    assert claimed_work.locked_by == worker_id
    assert claimed_work.lock_until is not None

    token = secrets.token_hex(32)
    server = NotificationServer(NotificationConfig(host="127.0.0.1", port=0, token=token))
    notification_runtimes: list[NotificationRuntime] = []
    hubs: list[SessionReplyStreamHub] = []
    sockets: list[tuple[Any, asyncio.Task[Any]]] = []
    writer: SessionReplyStreamWriter | None = None

    try:
        await _wait(server.start())
        host, port = server.address
        notification_config = NotificationConfig(host=host, port=port, token=token)
        engine = runtime.factory.kw["bind"]
        assert engine is not None

        general_runtime = NotificationRuntime(
            NotificationClient(notification_config, "realtime-delivery-general"),
            bind=engine.sync_engine,
        )
        first_web_runtime = NotificationRuntime(NotificationClient(notification_config, "realtime-delivery-web-one"))
        second_web_runtime = NotificationRuntime(NotificationClient(notification_config, "realtime-delivery-web-two"))
        notification_runtimes.extend([general_runtime, first_web_runtime, second_web_runtime])

        for notification_runtime in notification_runtimes:
            inbox = notification_runtime.subscribe_stream(
                (
                    NotificationTopic.SESSION_REPLY_STREAM,
                    NotificationTopic.SESSION_REPLY,
                )
            )
            hubs.append(SessionReplyStreamHub(inbox))
            notification_runtime.start()
        await _wait(asyncio.gather(*(item.wait_ready() for item in notification_runtimes)))
        for hub in hubs:
            hub.start()

        first_socket, first_socket_task = await _wait(_open_socket(uid="owner", is_superuser=False))
        first_socket.app.state.session_reply_stream_hub = hubs[1]
        sockets.append((first_socket, first_socket_task))

        second_socket, second_socket_task = await _wait(_open_socket(uid="owner", is_superuser=False))
        second_socket.app.state.session_reply_stream_hub = hubs[2]
        sockets.append((second_socket, second_socket_task))

        other_socket, other_socket_task = await _wait(_open_socket(uid="other", is_superuser=False))
        other_socket.app.state.session_reply_stream_hub = hubs[1]
        sockets.append((other_socket, other_socket_task))
        await other_socket.feed(
            {
                "type": "resume",
                "session_id": session_id,
                "history_message_id": 0,
            }
        )
        permission_error = await _wait(other_socket.wait_for(lambda event: event.get("type") == "error" and event.get("session_id") == session_id))
        assert permission_error["message"] == t(ERR_SESSION_NO_PERMISSION)

        await _wait(
            asyncio.gather(
                first_socket.feed(
                    {
                        "type": "resume",
                        "session_id": session_id,
                        "history_message_id": 0,
                    }
                ),
                second_socket.feed(
                    {
                        "type": "resume",
                        "session_id": session_id,
                        "history_message_id": 0,
                    }
                ),
            )
        )

        monkeypatch.setattr(
            stream_writer_module,
            "SESSION_REPLY_STREAM_BATCH_INTERVAL_SECONDS",
            3600,
        )
        writer = SessionReplyStreamWriter(
            work_id=work_id,
            uid="owner",
            session_id=session_id,
            work_sequence_no=claimed_work.sequence_no,
            worker_id=worker_id,
            next_sequence=1,
            session_factory=runtime.factory,
            publisher=general_runtime.publish_stream,
        )

        stream_start = await _wait(writer.publish({"type": "stream_start"}))
        await _wait(general_runtime.flush())
        first_start, second_start = await _wait(
            asyncio.gather(
                first_socket.wait_for(lambda event: event.get("event_id") == stream_start["event_id"]),
                second_socket.wait_for(lambda event: event.get("event_id") == stream_start["event_id"]),
            )
        )
        assert first_start["event_id"] == second_start["event_id"]
        assert first_start["work_id"] == second_start["work_id"] == work_id

        content_fragment = await _wait(
            writer.publish(
                {
                    "type": "content",
                    "response_id": response_id,
                    "content": content_text,
                }
            )
        )
        reasoning_fragment = await _wait(
            writer.publish(
                {
                    "type": "reasoning",
                    "response_id": response_id,
                    "content": reasoning_text,
                }
            )
        )
        await _wait(general_runtime.flush())
        (
            first_content,
            second_content,
            first_reasoning,
            second_reasoning,
        ) = await _wait(
            asyncio.gather(
                first_socket.wait_for(lambda event: event.get("event_id") == content_fragment["event_id"]),
                second_socket.wait_for(lambda event: event.get("event_id") == content_fragment["event_id"]),
                first_socket.wait_for(lambda event: event.get("event_id") == reasoning_fragment["event_id"]),
                second_socket.wait_for(lambda event: event.get("event_id") == reasoning_fragment["event_id"]),
            )
        )
        assert first_content["event_id"] == second_content["event_id"]
        assert first_content["fragment_id"] == second_content["fragment_id"]
        assert first_content["event_id"] == content_fragment["event_id"]
        assert first_content["fragment_id"] == content_fragment["fragment_id"]
        assert first_reasoning["event_id"] == second_reasoning["event_id"]
        assert first_reasoning["fragment_id"] == second_reasoning["fragment_id"]
        assert first_reasoning["event_id"] == reasoning_fragment["event_id"]
        assert first_reasoning["fragment_id"] == reasoning_fragment["fragment_id"]

        before_flush_rows = await _load_stream_rows(runtime, work_id)
        assert [row.sequence_no for row in before_flush_rows] == [1]
        assert [row.event["type"] for row in before_flush_rows] == ["stream_start"]

        await _wait(writer.flush())
        await _wait(general_runtime.flush())
        persisted_rows = await _load_stream_rows(runtime, work_id)
        assert [row.sequence_no for row in persisted_rows] == [1, 2, 3]
        assert [row.event["type"] for row in persisted_rows] == [
            "stream_start",
            "content",
            "reasoning",
        ]
        assert [row.event["content"] for row in persisted_rows[1:]] == [
            content_text,
            reasoning_text,
        ]
        assert persisted_rows[1].event["fragment_id"] == content_fragment["fragment_id"]
        assert persisted_rows[2].event["fragment_id"] == reasoning_fragment["fragment_id"]

        async with runtime.factory() as db:
            assistant_message = Message(
                session_id=session_id,
                uid="owner",
                profile_id=runtime.owner_profile_id,
                work_id=work_id,
                role=MessageRole.ASSISTANT,
                type=MessageType.TEXT,
                content=content_text,
                reasoning_content=reasoning_text,
                is_processed=True,
            )
            db.add(assistant_message)
            await db.commit()
            assert assistant_message.id is not None
            message_id = assistant_message.id

        turn_end = await _wait(
            writer.publish(
                {
                    "type": "turn_end",
                    "response_id": response_id,
                    "message_id": message_id,
                    "content": content_text,
                    "finish_reason": "stop",
                }
            )
        )
        await _wait(general_runtime.flush())
        first_turn_end, second_turn_end, first_saved, second_saved = await _wait(
            asyncio.gather(
                first_socket.wait_for(lambda event: event.get("event_id") == turn_end["event_id"]),
                second_socket.wait_for(lambda event: event.get("event_id") == turn_end["event_id"]),
                first_socket.wait_for(lambda event: event.get("type") == "response_saved" and event.get("work_id") == work_id),
                second_socket.wait_for(lambda event: event.get("type") == "response_saved" and event.get("work_id") == work_id),
            )
        )
        assert first_turn_end["event_id"] == second_turn_end["event_id"]
        assert first_saved["event_id"] == second_saved["event_id"]
        assert first_saved["message_id"] == second_saved["message_id"] == message_id
        assert first_saved["response_id"] == second_saved["response_id"] == response_id

        persisted_rows = await _load_stream_rows(runtime, work_id)
        assert [row.sequence_no for row in persisted_rows] == [1, 2, 3, 4, 5]
        assert [row.event["type"] for row in persisted_rows] == [
            "stream_start",
            "content",
            "reasoning",
            "turn_end",
            "response_saved",
        ]
        assert persisted_rows[-1].event["through_event_sequence_no"] == turn_end["event_sequence_no"]
        async with runtime.factory() as db:
            persisted_message = await db.get(Message, message_id)
        assert persisted_message is not None
        assert persisted_message.content == content_text
        assert persisted_message.reasoning_content == reasoning_text

        async with runtime.factory() as db:
            work = await db.get(SessionReplyWorkItem, work_id)
            assert work is not None
            execution_state = dict(work.execution_state or {})
            execution_state["response"] = {
                "content": content_text,
                "reasoning_content": reasoning_text,
                "history": [],
                "files": None,
                "response_id": response_id,
            }
            work.execution_state = execution_state
            work.status = SessionReplyWorkStatus.SUCCEEDED
            work.result_message_id = message_id
            work.event_sent = True
            work.locked_by = None
            work.lock_until = None
            db.add(work)
            notify_after_commit(
                db,
                NotificationTopic.SESSION_REPLY,
                event="capacity",
                resource_type="session_reply_work",
                resource_id=work_id,
                uid="owner",
                session_id=session_id,
                profile_id=runtime.owner_profile_id,
            )
            await db.commit()
        await _wait(asyncio.gather(*(item.flush() for item in notification_runtimes)))

        first_done, second_done = await _wait(
            asyncio.gather(
                first_socket.wait_for(lambda event: event.get("type") == "done" and event.get("work_id") == work_id),
                second_socket.wait_for(lambda event: event.get("type") == "done" and event.get("work_id") == work_id),
            )
        )
        assert first_done == second_done
        assert first_done["response_id"] == response_id
        assert first_done["message_id"] == message_id
        assert first_done["response"]["content"] == content_text

        await _wait(
            asyncio.gather(
                first_socket.wait_for(lambda event: event.get("type") == "resume_complete" and event.get("session_id") == session_id),
                second_socket.wait_for(lambda event: event.get("type") == "resume_complete" and event.get("session_id") == session_id),
            )
        )
        for socket in (first_socket, second_socket):
            assert len([event for event in socket.sent if event.get("event_id") == content_fragment["event_id"]]) == 1
            assert len([event for event in socket.sent if event.get("event_id") == reasoning_fragment["event_id"]]) == 1
            assert len(_matching_events(socket, work_id=work_id, event_type="response_saved")) == 1
            assert len(_matching_events(socket, work_id=work_id, event_type="done")) == 1

        await _wait(_close_socket(first_socket, first_socket_task))
        replay_socket, replay_socket_task = await _wait(_open_socket(uid="owner", is_superuser=False))
        replay_socket.app.state.session_reply_stream_hub = hubs[1]
        sockets.append((replay_socket, replay_socket_task))
        await replay_socket.feed(
            {
                "type": "resume",
                "session_id": session_id,
                "history_message_id": 0,
            }
        )

        replayed_content, replayed_reasoning, replayed_saved, replayed_done = await _wait(
            asyncio.gather(
                replay_socket.wait_for(lambda event: event.get("event_id") == content_fragment["event_id"]),
                replay_socket.wait_for(lambda event: event.get("event_id") == reasoning_fragment["event_id"]),
                replay_socket.wait_for(lambda event: event.get("type") == "response_saved" and event.get("work_id") == work_id),
                replay_socket.wait_for(lambda event: event.get("type") == "done" and event.get("work_id") == work_id),
            )
        )
        await _wait(replay_socket.wait_for(lambda event: event.get("type") == "resume_complete" and event.get("session_id") == session_id))
        assert replayed_content["event_id"] == content_fragment["event_id"]
        assert replayed_content["fragment_id"] == content_fragment["fragment_id"]
        assert replayed_reasoning["event_id"] == reasoning_fragment["event_id"]
        assert replayed_reasoning["fragment_id"] == reasoning_fragment["fragment_id"]
        assert replayed_saved == first_saved
        assert replayed_done == first_done
        assert len([event for event in replay_socket.sent if event.get("event_id") == content_fragment["event_id"]]) == 1
        assert len([event for event in replay_socket.sent if event.get("event_id") == reasoning_fragment["event_id"]]) == 1
        assert (
            len(
                _matching_events(
                    replay_socket,
                    work_id=work_id,
                    event_type="response_saved",
                )
            )
            == 1
        )
        assert len(_matching_events(replay_socket, work_id=work_id, event_type="done")) == 1

        assert other_socket.sent == [permission_error]
    finally:
        open_sockets = [(socket, task) for socket, task in sockets if not task.done()]
        if open_sockets:
            await _wait(
                asyncio.gather(
                    *(_close_socket(socket, task) for socket, task in open_sockets),
                    return_exceptions=True,
                )
            )
        if writer is not None:
            await _wait(writer.close(abort=True))
        if hubs:
            await _wait(
                asyncio.gather(
                    *(hub.stop() for hub in reversed(hubs)),
                    return_exceptions=True,
                )
            )
        if notification_runtimes:
            await _wait(
                asyncio.gather(
                    *(item.stop() for item in reversed(notification_runtimes)),
                    return_exceptions=True,
                )
            )
        await _wait(server.stop())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "expected_names"),
    [
        pytest.param(
            NotificationScope(uid="owner", session_id="target"),
            {"owner_target_one", "owner_target_two"},
            id="uid-and-session",
        ),
        pytest.param(
            NotificationScope(session_id="target"),
            {"owner_target_one", "owner_target_two"},
            id="session-only",
        ),
        pytest.param(
            NotificationScope(),
            set(),
            id="empty-scope",
        ),
        pytest.param(
            NotificationScope(uid="owner"),
            set(),
            id="uid-only",
        ),
    ],
)
async def test_session_reply_stream_hub_database_wakeup_scope_and_recovery(
    session_reply_stream_harness: SimpleNamespace,
    scope: NotificationScope,
    expected_names: set[str],
) -> None:
    async def _wait_notification_id(inbox: Any, notification_id: str) -> Notification:
        while True:
            batch = inbox.take()
            for notification in batch.notifications:
                if notification.notification_id == notification_id:
                    return notification
            await inbox.wait(None)

    business_names = (
        "owner_target_one",
        "owner_target_two",
        "owner_other_session",
        "other_third_session",
    )
    subscriber_specs = (
        ("owner_target_one", "owner", "target"),
        ("owner_target_two", "owner", "target"),
        ("owner_other_session", "owner", "other-session"),
        ("other_third_session", "other", "third-session"),
        ("control", "control", "control-session"),
    )
    subscriptions: dict[str, tuple[Any, asyncio.Event]] = {}
    control_scope = NotificationScope(uid="control", session_id="control-session")
    control_source = "session-reply-realtime-harness"

    async with AsyncExitStack() as stack:
        for name, uid, session_id in subscriber_specs:
            wakeup = asyncio.Event()
            subscriber = await stack.enter_async_context(
                session_reply_stream_harness.hub.subscribe(
                    uid,
                    session_id,
                    wakeup=wakeup,
                )
            )
            subscriptions[name] = (subscriber, wakeup)

        for subscriber, _ in subscriptions.values():
            assert subscriber.take().full_scan is True

        control_before = Notification(
            topic=NotificationTopic.SESSION_REPLY,
            event="control",
            source=control_source,
            scope=control_scope,
            data={"marker": "before-capacity"},
        )
        capacity = Notification(
            topic=NotificationTopic.SESSION_REPLY,
            event="capacity",
            source=control_source,
            scope=scope,
            resource=NotificationResource(type="session_reply_work", id="17"),
            data={"test_marker": "clear-me"},
        )
        control_after = Notification(
            topic=NotificationTopic.SESSION_REPLY,
            event="control",
            source=control_source,
            scope=control_scope,
            data={"marker": capacity.notification_id},
        )
        control_inbox = subscriptions["control"][0]

        async with session_reply_stream_harness.notifications.client.publisher() as publish:
            await _wait(publish(control_before))
            received_before = await _wait(_wait_notification_id(control_inbox, control_before.notification_id))
            assert received_before.notification_id == control_before.notification_id

            for subscriber, wakeup in subscriptions.values():
                subscriber.take()
                wakeup.clear()

            await _wait(publish(capacity))
            await _wait(publish(control_after))
            received_after = await _wait(_wait_notification_id(control_inbox, control_after.notification_id))
            assert received_after.notification_id == control_after.notification_id

        batches: dict[str, Any] = {}
        for name in business_names:
            batches[name] = subscriptions[name][0].take()

        for name in business_names:
            batch = batches[name]
            wakeup = subscriptions[name][1]
            assert batch.full_scan is False
            if name not in expected_names:
                assert batch.notifications == ()
                assert not wakeup.is_set()
                continue
            assert len(batch.notifications) == 1
            delivered = batch.notifications[0]
            assert delivered.notification_id == capacity.notification_id
            assert delivered.topic == capacity.topic
            assert delivered.event == capacity.event
            assert delivered.source == capacity.source
            assert delivered.scope == capacity.scope
            assert delivered.resource == capacity.resource
            assert delivered.data == {}
            assert wakeup.is_set()

        for subscriber, wakeup in subscriptions.values():
            subscriber.take()
            wakeup.clear()
        session_reply_stream_harness.inbox.wake()
        await _wait(
            asyncio.gather(
                *(subscriptions[name][1].wait() for name in business_names),
            )
        )

        for name in business_names:
            recovery_batch = subscriptions[name][0].take()
            assert recovery_batch.full_scan is True
            assert recovery_batch.notifications == ()
