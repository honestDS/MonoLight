import asyncio
import secrets
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from sqlmodel import select

import app.adapters.weixin_openclaw.adapter as adapter_module
import app.core.message_platforms.manager as manager_module
import app.core.message_platforms.notifier as notifier_module
import app.core.message_platforms.weixin_openclaw as weixin_module
import app.core.session.notifier as session_notifier_module
from app.adapters.weixin_openclaw.adapter import WeixinOpenClawAdapter
from app.core.crud.message_platform.outbox import message_platform_outbox_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.message_platforms.manager import MessagePlatformPollingManager
from app.core.notifications.client import NotificationClient
from app.core.notifications.config import NotificationConfig
from app.core.notifications.inbox import NotificationInbox
from app.core.notifications.protocol import Notification, NotificationScope, NotificationTopic
from app.core.notifications.runtime import NotificationRuntime
from app.core.notifications.server import NotificationServer
from app.core.session.cleanup import delete_session_data
from app.models.message_platform import MessagePlatform, MessagePlatformStatus, MessagePlatformType
from app.models.message_platform_outbox import MessagePlatformOutbox, MessagePlatformOutboxDelivery, MessagePlatformOutboxStatus
from app.models.profile import Profile
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplySourceType, SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from app.models.user import User

_UID = "weixin-typing-user"
_PROFILE_ID = 1
_PLATFORM_ID = 1
_PLATFORM_USER_ID = "weixin-typing-external-user"
_SESSION_A = "weixin-typing-session-a"
_SESSION_B = "weixin-typing-session-b"
_SOURCE = "weixin-openclaw"
_WAIT_SECONDS = 15.0
_NEGATIVE_WAIT_SECONDS = 0.5


@pytest_asyncio.fixture
async def typing_runtime(database_factory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async with database_factory(foreign_keys=True, wal=True) as factory:
        for module in (weixin_module, manager_module, notifier_module, session_notifier_module):
            monkeypatch.setattr(module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(notifier_module, "TEMP_DIR", tmp_path / "message-platform-typing-temp")
        monkeypatch.setattr(adapter_module, "_TYPING_REFRESH_INTERVAL_SECONDS", 0.1)
        monkeypatch.setattr(adapter_module, "_TYPING_REFRESH_TIMEOUT_SECONDS", 1.0)
        monkeypatch.setattr(manager_module, "NOTIFICATION_RECONCILE_INTERVAL_SECONDS", 0.1)

        async with factory() as db:
            db.add(User(uid=_UID, username="weixin_typing_user"))
            await db.flush()
            db.add(Profile(id=_PROFILE_ID, uid=_UID, name="weixin typing profile", configs={}))
            await db.flush()
            db.add(
                MessagePlatform(
                    id=_PLATFORM_ID,
                    name="weixin typing platform",
                    platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                    uid=_UID,
                    profile_id=_PROFILE_ID,
                    is_enabled=True,
                    status=MessagePlatformStatus.CONNECTED,
                    account_id="weixin-typing-account",
                    config={"token": "weixin-typing-token", "poll_interval_ms": 0},
                    state={"context_tokens": {_PLATFORM_USER_ID: "weixin-typing-context"}},
                )
            )
            await db.flush()
            db.add_all(
                [
                    ChatSession(
                        session_id=_SESSION_A,
                        uid=_UID,
                        profile_id=_PROFILE_ID,
                        source=_SOURCE,
                        reply_target_source=_SOURCE,
                        message_platform_id=_PLATFORM_ID,
                        message_platform_user_id=_PLATFORM_USER_ID,
                        show_tool_calls=True,
                    ),
                    ChatSession(
                        session_id=_SESSION_B,
                        uid=_UID,
                        profile_id=_PROFILE_ID,
                        source=_SOURCE,
                        reply_target_source=_SOURCE,
                        message_platform_id=_PLATFORM_ID,
                        message_platform_user_id=_PLATFORM_USER_ID,
                        show_tool_calls=True,
                    ),
                ]
            )
            await db.commit()

        runtime = SimpleNamespace(
            factory=factory,
            uid=_UID,
            profile_id=_PROFILE_ID,
            platform_id=_PLATFORM_ID,
            platform_user_id=_PLATFORM_USER_ID,
            session_a=_SESSION_A,
            session_b=_SESSION_B,
            http_payloads=[],
            typing_events=[],
            typing_queue=asyncio.Queue(),
            message_events=[],
            message_queue=asyncio.Queue(),
            poll_started=asyncio.Queue(),
            poll_stopped=asyncio.Queue(),
            poll_release=asyncio.Event(),
            poll_adapters={},
            failure_endpoint=None,
            failure_error=None,
            extra_handlers=[],
        )

        async def request_poll(adapter: WeixinOpenClawAdapter) -> dict[str, Any]:
            adapter_id = id(adapter)
            if adapter_id not in runtime.poll_adapters:
                runtime.poll_adapters[adapter_id] = adapter
                runtime.poll_started.put_nowait(adapter_id)
            try:
                await runtime.poll_release.wait()
            finally:
                runtime.poll_stopped.put_nowait(adapter_id)
            return {"ret": 0, "get_updates_buf": adapter.sync_buf, "msgs": []}

        async def request_json(
            adapter: WeixinOpenClawAdapter,
            method: str,
            endpoint: str,
            *,
            params: dict[str, Any] | None = None,
            payload: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            runtime.http_payloads.append(
                {
                    "adapter_id": id(adapter),
                    "method": method,
                    "endpoint": endpoint,
                    "params": params,
                    "payload": payload,
                    "kwargs": kwargs,
                }
            )
            if runtime.failure_endpoint == endpoint:
                runtime.failure_endpoint = None
                error = runtime.failure_error
                runtime.failure_error = None
                raise error
            if endpoint == "ilink/bot/getupdates":
                return await request_poll(adapter)
            if endpoint == "ilink/bot/getconfig":
                return {"typing_ticket": "weixin-typing-ticket"}
            if endpoint == "ilink/bot/sendtyping":
                event = {"adapter_id": id(adapter), "payload": dict(payload or {})}
                runtime.typing_events.append(event)
                runtime.typing_queue.put_nowait(event)
                return {}
            if endpoint == "ilink/bot/sendmessage":
                event = {"adapter_id": id(adapter), "payload": dict(payload or {})}
                runtime.message_events.append(event)
                runtime.message_queue.put_nowait(event)
                return {}
            raise AssertionError(f"unexpected Weixin OpenClaw endpoint: {endpoint}")

        monkeypatch.setattr(WeixinOpenClawAdapter, "request_json", request_json)
        handler = weixin_module.WeixinOpenClawPlatformHandler()
        manager = MessagePlatformPollingManager((handler,))
        runtime.handler = handler
        runtime.manager = manager

        try:
            yield runtime
        finally:
            await manager.stop()
            await handler.close()
            for extra_handler in runtime.extra_handlers:
                await extra_handler.close()


async def _enqueue_work(runtime, session_id: str, status: SessionReplyWorkStatus) -> int:
    async with runtime.factory() as db:
        work, created = await session_reply_work_item_crud.enqueue(
            db,
            uid=runtime.uid,
            session_id=session_id,
            profile_id=runtime.profile_id,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id=f"typing-source-{uuid.uuid4().hex}",
            dedupe_key=f"typing-work-{uuid.uuid4().hex}",
            commit=False,
        )
        assert created is True
        work.status = status
        db.add(work)
        await db.commit()
        assert work.id is not None
        return work.id


async def _set_work_status(runtime, work_id: int, status: SessionReplyWorkStatus) -> None:
    async with runtime.factory() as db:
        work = await db.get(SessionReplyWorkItem, work_id)
        assert work is not None
        work.status = status
        db.add(work)
        await db.commit()


async def _find_outbox_item(runtime, session_id: str, event_id: str, delivery: MessagePlatformOutboxDelivery) -> MessagePlatformOutbox:
    async with runtime.factory() as db:
        result = await db.execute(
            select(MessagePlatformOutbox).where(
                MessagePlatformOutbox.uid == runtime.uid,
                MessagePlatformOutbox.session_id == session_id,
                MessagePlatformOutbox.delivery == delivery,
            )
        )
        items = list(result.scalars().all())
    matches = []
    for item in items:
        if item.event.get("event_id") == event_id:
            matches.append(item)
    assert len(matches) == 1
    return matches[0]


async def _list_auxiliary_items(runtime, session_id: str) -> list[MessagePlatformOutbox]:
    async with runtime.factory() as db:
        result = await db.execute(
            select(MessagePlatformOutbox)
            .where(
                MessagePlatformOutbox.uid == runtime.uid,
                MessagePlatformOutbox.session_id == session_id,
                MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.AUXILIARY,
            )
            .order_by(MessagePlatformOutbox.id)
        )
        return list(result.scalars().all())


async def _wait_for_sent_auxiliary_items(runtime, session_id: str) -> list[MessagePlatformOutbox]:
    async with asyncio.timeout(_WAIT_SECONDS):
        while True:
            items = await _list_auxiliary_items(runtime, session_id)
            all_sent = len(items) == 2
            for item in items:
                if item.status != MessagePlatformOutboxStatus.SENT:
                    all_sent = False
            if all_sent:
                return items
            await asyncio.sleep(0.05)


async def _deliver_fresh(runtime, session_id: str, event_id: str) -> MessagePlatformOutbox:
    event = {"event_id": event_id, "type": "reply_activity_refresh"}
    await runtime.manager._enqueue_auxiliary_event(runtime.uid, session_id, event)
    item = await _find_outbox_item(runtime, session_id, event_id, MessagePlatformOutboxDelivery.AUXILIARY)
    assert item.status == MessagePlatformOutboxStatus.PENDING
    assert item.id is not None
    processed = await runtime.manager.process_outbox_batch(
        item_ids={item.id},
        delivery=MessagePlatformOutboxDelivery.AUXILIARY,
    )
    assert processed == 1
    return item


async def _wait_for_typing(runtime, status: int, adapter_id: int | None = None) -> dict[str, Any]:
    async with asyncio.timeout(_WAIT_SECONDS):
        while True:
            event = await runtime.typing_queue.get()
            if event["payload"].get("status") != status:
                continue
            if adapter_id is not None and event["adapter_id"] != adapter_id:
                continue
            return event


async def _wait_for_typing_on_other_adapter(runtime, status: int, adapter_id: int) -> dict[str, Any]:
    async with asyncio.timeout(_WAIT_SECONDS):
        while True:
            event = await runtime.typing_queue.get()
            if event["payload"].get("status") != status:
                continue
            if event["adapter_id"] == adapter_id:
                continue
            return event


async def _wait_for_message(runtime) -> dict[str, Any]:
    return await asyncio.wait_for(runtime.message_queue.get(), timeout=_WAIT_SECONDS)


async def _assert_no_typing_status(runtime, status: int, timeout: float = _NEGATIVE_WAIT_SECONDS) -> None:
    try:
        async with asyncio.timeout(timeout):
            while True:
                event = await runtime.typing_queue.get()
                if event["payload"].get("status") == status:
                    raise AssertionError(f"unexpected typing status {status}")
    except TimeoutError:
        return


async def _drain_queue(queue: asyncio.Queue) -> None:
    while True:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            return


async def _assert_queue_empty(queue: asyncio.Queue) -> None:
    try:
        await asyncio.wait_for(queue.get(), timeout=_NEGATIVE_WAIT_SECONDS)
    except TimeoutError:
        return
    raise AssertionError("unexpected queued protocol output")


async def _wait_for_cancelled(task: asyncio.Task) -> None:
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(asyncio.shield(task), timeout=_WAIT_SECONDS)


def _start_outbox_loops(runtime) -> NotificationInbox:
    inbox = NotificationInbox()
    inbox.take()
    runtime.manager._outbox_inbox = inbox
    runtime.manager._outbox_task = asyncio.create_task(runtime.manager._outbox_loop())
    runtime.manager._auxiliary_outbox_task = asyncio.create_task(runtime.manager._auxiliary_outbox_loop())
    return inbox


async def _send_body(runtime, session_id: str, show_tool_calls: bool) -> dict[str, Any]:
    async with runtime.factory() as db:
        session = await db.get(ChatSession, session_id)
        assert session is not None
        session.show_tool_calls = show_tool_calls
        db.add(session)
        await db.commit()

    event = {
        "event_id": f"typing-body-{session_id}-{show_tool_calls}",
        "type": "proactive_reply",
        "content": "正文消息",
        "files": [],
        "history": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "typing-call", "name": "lookup", "arguments": {}}],
            }
        ],
    }
    await notifier_module.send_session_event(runtime.uid, session_id, event)
    item = await _find_outbox_item(runtime, session_id, event["event_id"], MessagePlatformOutboxDelivery.PRIMARY)
    assert item.id is not None
    processed = await runtime.manager.process_outbox_batch(
        item_ids={item.id},
        delivery=MessagePlatformOutboxDelivery.PRIMARY,
    )
    assert processed == 1
    message_event = await _wait_for_message(runtime)
    text = message_event["payload"]["msg"]["item_list"][0]["text_item"]["text"]
    assert "正文消息" in text
    return message_event


async def _wait_for_poll(runtime) -> int:
    return await asyncio.wait_for(runtime.poll_started.get(), timeout=_WAIT_SECONDS)


async def _wait_for_poll_stop(runtime) -> int:
    return await asyncio.wait_for(runtime.poll_stopped.get(), timeout=_WAIT_SECONDS)


async def _delete_with_remote_handler(runtime, monkeypatch: pytest.MonkeyPatch) -> tuple[int, asyncio.Task]:
    activity_adapter = runtime.handler._activity_adapters[runtime.platform_id][1]
    renewal_task = activity_adapter._typing_tasks.get(runtime.platform_user_id)
    assert renewal_task is not None
    owner_adapter_id = id(activity_adapter)

    remote_handler = weixin_module.WeixinOpenClawPlatformHandler()
    runtime.extra_handlers.append(remote_handler)
    monkeypatch.setattr(manager_module, "WeixinOpenClawPlatformHandler", lambda: remote_handler)

    async with runtime.factory() as db:
        deleted = await delete_session_data(
            db,
            session_id=runtime.session_a,
            uid=runtime.uid,
            is_admin=False,
        )
        assert deleted is True
        await db.commit()
    return owner_adapter_id, renewal_task


def _protocol_status_events(runtime, status: int) -> list[dict[str, Any]]:
    events = []
    for event in runtime.typing_events:
        if event["payload"].get("status") == status:
            events.append(event)
    return events


@pytest.mark.parametrize("show_tool_calls", [False, True], ids=["tool-tips-hidden", "tool-tips-visible"])
@pytest.mark.asyncio
async def test_active_work_renews_without_queue_events_and_body_delivery_survives(
    typing_runtime,
    show_tool_calls: bool,
) -> None:
    runtime = typing_runtime
    work_id = await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)

    await _deliver_fresh(runtime, runtime.session_a, "typing-active-fresh")
    first = await _wait_for_typing(runtime, 1)
    second = await _wait_for_typing(runtime, 1)
    third = await _wait_for_typing(runtime, 1)
    assert first["adapter_id"] == second["adapter_id"] == third["adapter_id"]

    await _send_body(runtime, runtime.session_a, show_tool_calls)
    await _assert_no_typing_status(runtime, 2)

    await _set_work_status(runtime, work_id, SessionReplyWorkStatus.SUCCEEDED)
    await _deliver_fresh(runtime, runtime.session_a, "typing-active-completed")
    completed = await _wait_for_typing(runtime, 2)
    assert completed["payload"]["ilink_user_id"] == runtime.platform_user_id
    await _assert_no_typing_status(runtime, 1)


@pytest.mark.asyncio
async def test_same_platform_user_scopes_share_one_renewal_until_all_work_finishes(typing_runtime) -> None:
    runtime = typing_runtime
    first_work_id = await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)
    second_work_id = await _enqueue_work(runtime, runtime.session_b, SessionReplyWorkStatus.WAITING_EXTERNAL_WORK)

    await _deliver_fresh(runtime, runtime.session_a, "typing-shared-a-start")
    first_start = await _wait_for_typing(runtime, 1)
    await _deliver_fresh(runtime, runtime.session_b, "typing-shared-b-start")
    second_start = await _wait_for_typing(runtime, 1)
    assert first_start["adapter_id"] == second_start["adapter_id"]

    activity_adapter = runtime.handler._activity_adapters[runtime.platform_id][1]
    assert len(activity_adapter._typing_tasks) == 1

    await _set_work_status(runtime, first_work_id, SessionReplyWorkStatus.SUCCEEDED)
    await _deliver_fresh(runtime, runtime.session_a, "typing-shared-a-still-active")
    still_thinking = await _wait_for_typing(runtime, 1)
    assert still_thinking["adapter_id"] == first_start["adapter_id"]
    await _assert_no_typing_status(runtime, 2)

    await _set_work_status(runtime, second_work_id, SessionReplyWorkStatus.SUCCEEDED)
    await _deliver_fresh(runtime, runtime.session_b, "typing-shared-all-completed")
    completed = await _wait_for_typing(runtime, 2)
    assert completed["adapter_id"] == first_start["adapter_id"]
    await _assert_no_typing_status(runtime, 1)


@pytest.mark.asyncio
async def test_failed_initial_refresh_recovers_periodically_and_fresh_completed_refresh_is_new_delivery(typing_runtime) -> None:
    runtime = typing_runtime
    work_id = await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)
    runtime.failure_endpoint = "ilink/bot/getconfig"
    runtime.failure_error = ConnectionError("initial typing network failure")

    initial_item = await _deliver_fresh(runtime, runtime.session_a, "typing-failed-initial")
    failed_initial = await _find_outbox_item(runtime, runtime.session_a, "typing-failed-initial", MessagePlatformOutboxDelivery.AUXILIARY)
    assert failed_initial.status == MessagePlatformOutboxStatus.FAILED
    assert failed_initial.attempt_count == 1
    assert initial_item.id == failed_initial.id
    all_items = await _list_auxiliary_items(runtime, runtime.session_a)
    for item in all_items:
        assert item.status != MessagePlatformOutboxStatus.SENT

    recovered = await _wait_for_typing(runtime, 1)
    assert recovered["payload"]["status"] == 1

    await _set_work_status(runtime, work_id, SessionReplyWorkStatus.SUCCEEDED)
    await runtime.manager._enqueue_reply_activity_reconciliation()
    refresh_items = await _list_auxiliary_items(runtime, runtime.session_a)
    assert len(refresh_items) == 2
    new_refresh = None
    for item in refresh_items:
        if item.id != initial_item.id:
            new_refresh = item
    assert new_refresh is not None
    assert new_refresh.id is not None
    processed = await runtime.manager.process_outbox_batch(
        item_ids={new_refresh.id},
        delivery=MessagePlatformOutboxDelivery.AUXILIARY,
    )
    assert processed == 1
    completed = await _wait_for_typing(runtime, 2)
    assert completed["payload"]["status"] == 2

    failed_after_recovery = await _find_outbox_item(runtime, runtime.session_a, "typing-failed-initial", MessagePlatformOutboxDelivery.AUXILIARY)
    assert failed_after_recovery.status == MessagePlatformOutboxStatus.FAILED
    assert failed_after_recovery.attempt_count == 1
    sent_refresh = await _find_outbox_item(runtime, runtime.session_a, new_refresh.event["event_id"], MessagePlatformOutboxDelivery.AUXILIARY)
    assert sent_refresh.status == MessagePlatformOutboxStatus.SENT
    assert await runtime.manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY) == 0


@pytest.mark.asyncio
async def test_deleted_session_uses_remote_completion_then_owner_notification_closes_without_second_stop(
    typing_runtime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = typing_runtime
    await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)
    await _deliver_fresh(runtime, runtime.session_a, "typing-delete-notification-start")
    await _wait_for_typing(runtime, 1)
    owner_adapter_id, renewal_task = await _delete_with_remote_handler(runtime, monkeypatch)

    completion_events = _protocol_status_events(runtime, 2)
    assert len(completion_events) == 1
    assert completion_events[0]["adapter_id"] != owner_adapter_id
    assert not renewal_task.done()

    inbox = _start_outbox_loops(runtime)
    inbox.wake(
        Notification(
            notification_id="typing-delete-session",
            topic=NotificationTopic.SESSION_REPLY,
            event="deleted",
            source="typing-workflow-test",
            scope=NotificationScope(uid=None, session_id=runtime.session_a),
        )
    )
    await _wait_for_cancelled(renewal_task)
    await _drain_queue(runtime.typing_queue)
    await _assert_queue_empty(runtime.typing_queue)

    assert runtime.handler._activity_adapters == {}
    assert runtime.handler._activity_sessions == {}
    assert runtime.manager._activity_scopes == {}
    assert len(_protocol_status_events(runtime, 2)) == 1
    async with runtime.factory() as db:
        assert await db.get(ChatSession, runtime.session_a) is None


@pytest.mark.asyncio
async def test_deleted_session_reconciliation_cleans_owner_when_notification_is_lost(
    typing_runtime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = typing_runtime
    await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)
    await _deliver_fresh(runtime, runtime.session_a, "typing-delete-reconciliation-start")
    await _wait_for_typing(runtime, 1)
    owner_adapter_id, renewal_task = await _delete_with_remote_handler(runtime, monkeypatch)

    completion_events = _protocol_status_events(runtime, 2)
    assert len(completion_events) == 1
    assert completion_events[0]["adapter_id"] != owner_adapter_id

    await runtime.manager._enqueue_reply_activity_reconciliation()
    await _wait_for_cancelled(renewal_task)
    await _drain_queue(runtime.typing_queue)
    await _assert_queue_empty(runtime.typing_queue)
    assert runtime.handler._activity_adapters == {}
    assert runtime.handler._activity_sessions == {}
    assert runtime.manager._activity_scopes == {}
    assert len(_protocol_status_events(runtime, 2)) == 1


@pytest.mark.asyncio
async def test_restart_platform_stops_old_poll_and_wake_reconciliation_builds_new_typing_adapter(typing_runtime) -> None:
    runtime = typing_runtime
    await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)
    await runtime.manager.reload(platform_ids={runtime.platform_id})
    old_poll_adapter_id = await _wait_for_poll(runtime)

    await _deliver_fresh(runtime, runtime.session_a, "typing-restart-before")
    await _wait_for_typing(runtime, 1)
    old_activity_adapter = runtime.handler._activity_adapters[runtime.platform_id][1]
    old_activity_adapter_id = id(old_activity_adapter)
    old_renewal_task = old_activity_adapter._typing_tasks.get(runtime.platform_user_id)
    assert old_renewal_task is not None

    _start_outbox_loops(runtime)
    await runtime.manager.restart_platform(runtime.platform_id)
    assert await _wait_for_poll_stop(runtime) == old_poll_adapter_id
    new_poll_adapter_id = await _wait_for_poll(runtime)
    assert new_poll_adapter_id != old_poll_adapter_id

    new_thinking = await _wait_for_typing_on_other_adapter(runtime, 1, old_activity_adapter_id)
    new_activity_adapter_id = new_thinking["adapter_id"]
    await _wait_for_typing(runtime, 1, adapter_id=new_activity_adapter_id)
    await _wait_for_cancelled(old_renewal_task)
    assert not any(event["payload"].get("status") == 2 for event in runtime.typing_events)


@pytest.mark.asyncio
async def test_disabled_platform_reload_stops_poll_and_activity_without_protocol_stop(typing_runtime) -> None:
    runtime = typing_runtime
    await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)
    await runtime.manager.reload(platform_ids={runtime.platform_id})
    poll_adapter_id = await _wait_for_poll(runtime)
    await _deliver_fresh(runtime, runtime.session_a, "typing-disable-before")
    await _wait_for_typing(runtime, 1)
    activity_adapter = runtime.handler._activity_adapters[runtime.platform_id][1]
    renewal_task = activity_adapter._typing_tasks.get(runtime.platform_user_id)
    assert renewal_task is not None

    await _drain_queue(runtime.typing_queue)
    async with runtime.factory() as db:
        platform = await db.get(MessagePlatform, runtime.platform_id)
        assert platform is not None
        platform.is_enabled = False
        db.add(platform)
        await db.commit()

    await runtime.manager.reload(platform_ids={runtime.platform_id})
    assert await _wait_for_poll_stop(runtime) == poll_adapter_id
    await _wait_for_cancelled(renewal_task)
    await _drain_queue(runtime.typing_queue)
    await _assert_queue_empty(runtime.typing_queue)
    assert not any(event["payload"].get("status") == 2 for event in runtime.typing_events)
    assert runtime.handler._activity_adapters == {}
    assert runtime.handler._activity_sessions == {}


@pytest.mark.asyncio
async def test_manager_stop_closes_activity_adapter_without_sending_completed(typing_runtime) -> None:
    runtime = typing_runtime
    await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)
    await _deliver_fresh(runtime, runtime.session_a, "typing-manager-stop")
    await _wait_for_typing(runtime, 1)
    activity_adapter = runtime.handler._activity_adapters[runtime.platform_id][1]
    renewal_task = activity_adapter._typing_tasks.get(runtime.platform_user_id)
    assert renewal_task is not None
    await _drain_queue(runtime.typing_queue)

    await runtime.manager.stop()
    await _wait_for_cancelled(renewal_task)
    await _assert_queue_empty(runtime.typing_queue)
    assert not any(event["payload"].get("status") == 2 for event in runtime.typing_events)
    assert runtime.handler._activity_adapters == {}
    assert runtime.handler._activity_sessions == {}
    assert runtime.manager._activity_scopes == {}


@pytest.mark.asyncio
async def test_each_manager_owns_an_independent_default_handler(typing_runtime) -> None:
    runtime = typing_runtime
    owner = MessagePlatformPollingManager()
    other = MessagePlatformPollingManager()
    try:
        await owner.send_session_event(
            runtime.uid,
            runtime.session_a,
            _SOURCE,
            {"type": "reply_activity", "phase": "thinking"},
        )
        await _wait_for_typing(runtime, 1)
        await other.stop()
        await _wait_for_typing(runtime, 1)
        await owner.stop()
        await _drain_queue(runtime.typing_queue)
        await _assert_queue_empty(runtime.typing_queue)
        assert not any(event["payload"].get("status") == 2 for event in runtime.typing_events)
    finally:
        await owner.stop()
        await other.stop()


@pytest.mark.asyncio
async def test_notification_runtime_drives_typing_outbox_thinking_and_completion(typing_runtime, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = typing_runtime
    monkeypatch.setattr(manager_module, "NOTIFICATION_RECONCILE_INTERVAL_SECONDS", 3600.0)
    scan_done = asyncio.Event()
    original_reconciliation = runtime.manager._enqueue_reply_activity_reconciliation

    async def observe_reconciliation(*args: Any, **kwargs: Any) -> Any:
        result = await original_reconciliation(*args, **kwargs)
        scan_done.set()
        return result

    runtime.manager._enqueue_reply_activity_reconciliation = observe_reconciliation
    token = secrets.token_hex(32)
    server = NotificationServer(NotificationConfig(host="127.0.0.1", port=0, token=token))
    notification_runtime = None
    try:
        await server.start()
        host, port = server.address
        client = NotificationClient(
            NotificationConfig(host=host, port=port, token=token),
            f"weixin-typing-workflow:{secrets.token_hex(8)}",
        )
        notification_runtime = NotificationRuntime(
            client,
            bind=runtime.factory.kw["bind"].sync_engine,
        )
        outbox_inbox = notification_runtime.subscribe((NotificationTopic.OUTBOX, NotificationTopic.SESSION_REPLY))
        config_inbox = notification_runtime.subscribe((NotificationTopic.MESSAGE_PLATFORM,))
        notification_runtime.start()
        await asyncio.wait_for(notification_runtime.wait_ready(), timeout=_WAIT_SECONDS)
        await runtime.manager.reload(platform_ids={runtime.platform_id})
        await _wait_for_poll(runtime)
        runtime.manager.start(config_inbox=config_inbox, outbox_inbox=outbox_inbox)
        await asyncio.wait_for(scan_done.wait(), timeout=_WAIT_SECONDS)

        work_id = await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)
        await notification_runtime.flush()
        first_thinking = await _wait_for_typing(runtime, 1)
        second_thinking = await _wait_for_typing(runtime, 1)
        assert first_thinking["payload"]["status"] == 1
        assert first_thinking["payload"]["ilink_user_id"] == runtime.platform_user_id
        assert second_thinking["payload"]["status"] == 1

        async with runtime.factory() as db:
            cancelled_count = await session_reply_work_item_crud.cancel_session(
                db,
                uid=runtime.uid,
                session_id=runtime.session_a,
            )
        assert cancelled_count == 1
        await notification_runtime.flush()
        completed = await _wait_for_typing(runtime, 2)
        assert completed["payload"]["status"] == 2
        assert completed["payload"]["ilink_user_id"] == runtime.platform_user_id
        await _assert_no_typing_status(runtime, 1)
        outbox_items = await _wait_for_sent_auxiliary_items(runtime, runtime.session_a)

        async with runtime.factory() as db:
            work = await db.get(SessionReplyWorkItem, work_id)
            assert work is not None
            assert work.status == SessionReplyWorkStatus.CANCELLED
        assert len(outbox_items) == 2
        phases = []
        for item in outbox_items:
            assert item.status == MessagePlatformOutboxStatus.SENT
            assert item.event.get("type") == "reply_activity"
            phases.append(item.event.get("phase"))
        assert sorted(phases) == ["completed", "thinking"]
    finally:
        await runtime.manager.stop()
        if notification_runtime is not None:
            await notification_runtime.stop()
        await server.stop()


@pytest.mark.asyncio
async def test_auxiliary_delivery_is_failed_on_graceful_manager_stop_and_recovered_by_new_manager(
    typing_runtime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = typing_runtime
    await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)
    old_event_id = "typing-interrupted-graceful-refresh"
    await runtime.manager._enqueue_auxiliary_event(
        runtime.uid,
        runtime.session_a,
        {"event_id": old_event_id, "type": "reply_activity_refresh"},
    )
    old_item = await _find_outbox_item(runtime, runtime.session_a, old_event_id, MessagePlatformOutboxDelivery.AUXILIARY)
    assert old_item.id is not None

    getconfig_started = asyncio.Event()
    block_getconfig = asyncio.Event()
    original_request_json = WeixinOpenClawAdapter.request_json

    async def block_first_getconfig(
        adapter: WeixinOpenClawAdapter,
        method: str,
        endpoint: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if endpoint == "ilink/bot/getconfig" and not getconfig_started.is_set():
            getconfig_started.set()
            await block_getconfig.wait()
        return await original_request_json(adapter, method, endpoint, **kwargs)

    monkeypatch.setattr(WeixinOpenClawAdapter, "request_json", block_first_getconfig)
    _start_outbox_loops(runtime)
    await asyncio.wait_for(getconfig_started.wait(), timeout=_WAIT_SECONDS)
    await asyncio.wait_for(runtime.manager.stop(), timeout=_WAIT_SECONDS)

    failed_item = await _find_outbox_item(runtime, runtime.session_a, old_event_id, MessagePlatformOutboxDelivery.AUXILIARY)
    assert failed_item.status == MessagePlatformOutboxStatus.FAILED
    assert failed_item.attempt_count == 1
    assert failed_item.locked_by is None
    assert failed_item.lock_until is None

    new_manager = MessagePlatformPollingManager()
    try:
        await new_manager._enqueue_reply_activity_reconciliation(force_refresh=True)
        auxiliary_items = await _list_auxiliary_items(runtime, runtime.session_a)
        pending_items = []
        for item in auxiliary_items:
            if item.id == old_item.id:
                continue
            if item.status != MessagePlatformOutboxStatus.PENDING:
                continue
            pending_items.append(item)
        assert len(pending_items) == 1
        new_item = pending_items[0]
        new_event_id = new_item.event["event_id"]
        assert new_item.id != old_item.id
        assert new_item.status == MessagePlatformOutboxStatus.PENDING

        processed = await new_manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY)
        assert processed == 1
        first_thinking = await _wait_for_typing(runtime, 1)
        second_thinking = await _wait_for_typing(runtime, 1)
        assert first_thinking["payload"]["status"] == 1
        assert second_thinking["payload"]["status"] == 1

        recovered_item = await _find_outbox_item(runtime, runtime.session_a, new_event_id, MessagePlatformOutboxDelivery.AUXILIARY)
        assert recovered_item.status == MessagePlatformOutboxStatus.SENT
        unchanged_failed_item = await _find_outbox_item(runtime, runtime.session_a, old_event_id, MessagePlatformOutboxDelivery.AUXILIARY)
        assert unchanged_failed_item.status == MessagePlatformOutboxStatus.FAILED
        assert unchanged_failed_item.attempt_count == 1
        assert unchanged_failed_item.locked_by is None
        assert unchanged_failed_item.lock_until is None
    finally:
        await asyncio.wait_for(new_manager.stop(), timeout=_WAIT_SECONDS)


@pytest.mark.asyncio
async def test_force_reconciliation_fails_only_abandoned_auxiliary_delivery_and_requeues_fresh_refresh(typing_runtime) -> None:
    runtime = typing_runtime
    previous_worker = "previous-worker"
    current_worker = runtime.manager._worker_id
    await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)

    old_event_id = "typing-interrupted-abandoned-refresh"
    await runtime.manager._enqueue_auxiliary_event(
        runtime.uid,
        runtime.session_a,
        {"event_id": old_event_id, "type": "reply_activity_refresh"},
    )
    old_item = await _find_outbox_item(runtime, runtime.session_a, old_event_id, MessagePlatformOutboxDelivery.AUXILIARY)
    assert old_item.id is not None
    async with runtime.factory() as db:
        old_claim = await message_platform_outbox_crud.try_claim(
            db,
            item_id=old_item.id,
            worker_id=previous_worker,
        )
    assert old_claim is not None
    assert old_claim.status == MessagePlatformOutboxStatus.PROCESSING
    assert old_claim.attempt_count == 1
    assert old_claim.locked_by == previous_worker
    assert old_claim.lock_until is not None

    async with runtime.factory() as db:
        primary_item, primary_created = await message_platform_outbox_crud.enqueue(
            db,
            dedupe_key="typing-interrupted-primary-processing",
            uid=runtime.uid,
            session_id=runtime.session_a,
            source=_SOURCE,
            event={
                "event_id": "typing-interrupted-primary-processing",
                "type": "proactive_reply",
                "content": "primary remains processing",
            },
            delivery=MessagePlatformOutboxDelivery.PRIMARY,
        )
        assert primary_created is True
        assert primary_item.id is not None
    async with runtime.factory() as db:
        primary_claim = await message_platform_outbox_crud.try_claim(
            db,
            item_id=primary_item.id,
            worker_id=previous_worker,
        )
    assert primary_claim is not None
    assert primary_claim.status == MessagePlatformOutboxStatus.PROCESSING
    assert primary_claim.attempt_count == 1
    assert primary_claim.locked_by == previous_worker
    assert primary_claim.lock_until is not None

    async with runtime.factory() as db:
        current_item, current_created = await message_platform_outbox_crud.enqueue(
            db,
            dedupe_key="typing-interrupted-current-worker-processing",
            uid=runtime.uid,
            session_id=runtime.session_b,
            source=_SOURCE,
            event={
                "event_id": "typing-interrupted-current-worker-processing",
                "type": "reply_activity_refresh",
            },
            delivery=MessagePlatformOutboxDelivery.AUXILIARY,
        )
        assert current_created is True
        assert current_item.id is not None
    async with runtime.factory() as db:
        current_claim = await message_platform_outbox_crud.try_claim(
            db,
            item_id=current_item.id,
            worker_id=current_worker,
        )
    assert current_claim is not None
    assert current_claim.status == MessagePlatformOutboxStatus.PROCESSING
    assert current_claim.attempt_count == 1
    assert current_claim.locked_by == current_worker
    assert current_claim.lock_until is not None

    await runtime.manager._enqueue_reply_activity_reconciliation(force_refresh=True)
    async with runtime.factory() as db:
        old_after_reconciliation = await db.get(MessagePlatformOutbox, old_item.id)
        primary_after_reconciliation = await db.get(MessagePlatformOutbox, primary_item.id)
        current_after_reconciliation = await db.get(MessagePlatformOutbox, current_item.id)
        assert old_after_reconciliation is not None
        assert primary_after_reconciliation is not None
        assert current_after_reconciliation is not None
        assert old_after_reconciliation.status == MessagePlatformOutboxStatus.FAILED
        assert old_after_reconciliation.attempt_count == 1
        assert old_after_reconciliation.locked_by is None
        assert old_after_reconciliation.lock_until is None
        assert primary_after_reconciliation.status == MessagePlatformOutboxStatus.PROCESSING
        assert primary_after_reconciliation.attempt_count == 1
        assert primary_after_reconciliation.locked_by == previous_worker
        assert primary_after_reconciliation.lock_until == primary_claim.lock_until
        assert current_after_reconciliation.status == MessagePlatformOutboxStatus.PROCESSING
        assert current_after_reconciliation.attempt_count == 1
        assert current_after_reconciliation.locked_by == current_worker
        assert current_after_reconciliation.lock_until == current_claim.lock_until
        result = await db.execute(
            select(MessagePlatformOutbox).where(
                MessagePlatformOutbox.uid == runtime.uid,
                MessagePlatformOutbox.session_id == runtime.session_a,
                MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.AUXILIARY,
                MessagePlatformOutbox.event["type"].as_string() == "reply_activity_refresh",
                MessagePlatformOutbox.status == MessagePlatformOutboxStatus.PENDING,
            )
        )
        pending_items = list(result.scalars().all())
    assert len(pending_items) == 1
    pending_item = pending_items[0]
    new_event_id = pending_item.event["event_id"]
    assert new_event_id != old_event_id

    try:
        processed = await runtime.manager.process_outbox_batch(delivery=MessagePlatformOutboxDelivery.AUXILIARY)
        assert processed == 1
        first_thinking = await _wait_for_typing(runtime, 1)
        assert first_thinking["payload"]["status"] == 1

        async with runtime.factory() as db:
            old_after_delivery = await db.get(MessagePlatformOutbox, old_item.id)
            primary_after_delivery = await db.get(MessagePlatformOutbox, primary_item.id)
            current_after_delivery = await db.get(MessagePlatformOutbox, current_item.id)
            new_after_delivery = await db.get(MessagePlatformOutbox, pending_item.id)
        assert old_after_delivery is not None
        assert old_after_delivery.status == MessagePlatformOutboxStatus.FAILED
        assert old_after_delivery.attempt_count == 1
        assert primary_after_delivery is not None
        assert primary_after_delivery.status == MessagePlatformOutboxStatus.PROCESSING
        assert primary_after_delivery.locked_by == previous_worker
        assert current_after_delivery is not None
        assert current_after_delivery.status == MessagePlatformOutboxStatus.PROCESSING
        assert current_after_delivery.locked_by == current_worker
        assert new_after_delivery is not None
        assert new_after_delivery.status == MessagePlatformOutboxStatus.SENT
    finally:
        await asyncio.wait_for(runtime.manager.stop(), timeout=_WAIT_SECONDS)


@pytest.mark.asyncio
async def test_deleting_one_shared_recipient_session_keeps_other_activity_alive(
    typing_runtime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = typing_runtime
    work_a_id = await _enqueue_work(runtime, runtime.session_a, SessionReplyWorkStatus.RUNNING)
    work_b_id = await _enqueue_work(runtime, runtime.session_b, SessionReplyWorkStatus.WAITING_EXTERNAL_WORK)

    await _deliver_fresh(runtime, runtime.session_a, "typing-shared-delete-a-start")
    await _wait_for_typing(runtime, 1)
    await _deliver_fresh(runtime, runtime.session_b, "typing-shared-delete-b-start")
    await _wait_for_typing(runtime, 1)
    shared_adapter = runtime.handler._activity_adapters[runtime.platform_id][1]
    renewal_task = shared_adapter._typing_tasks.get(runtime.platform_user_id)
    assert renewal_task is not None

    await _delete_with_remote_handler(runtime, monkeypatch)
    assert _protocol_status_events(runtime, 2) == []
    await _assert_no_typing_status(runtime, 2)

    await runtime.manager._enqueue_reply_activity_reconciliation()
    async with runtime.factory() as db:
        deleted_work = await db.get(SessionReplyWorkItem, work_a_id)
        surviving_work = await db.get(SessionReplyWorkItem, work_b_id)
        assert deleted_work is None
        assert surviving_work is not None
        assert surviving_work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        assert await db.get(ChatSession, runtime.session_a) is None
        assert await db.get(ChatSession, runtime.session_b) is not None
    assert (runtime.uid, runtime.session_a) not in runtime.manager._activity_scopes
    assert (runtime.uid, runtime.session_b) in runtime.manager._activity_scopes
    assert not renewal_task.done()
    continued_thinking = await _wait_for_typing(runtime, 1)
    assert continued_thinking["payload"]["status"] == 1

    await _set_work_status(runtime, work_b_id, SessionReplyWorkStatus.SUCCEEDED)
    await _deliver_fresh(runtime, runtime.session_b, "typing-shared-delete-b-completed")
    completed = await _wait_for_typing(runtime, 2)
    assert completed["payload"]["status"] == 2
    await _assert_no_typing_status(runtime, 1)
    assert renewal_task.done()

    async with runtime.factory() as db:
        surviving_work = await db.get(SessionReplyWorkItem, work_b_id)
        assert surviving_work is not None
        assert surviving_work.status == SessionReplyWorkStatus.SUCCEEDED
