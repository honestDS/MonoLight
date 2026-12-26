import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from app.core.notifications.protocol import Notification, NotificationTopic
from app.core.notifications.stream import NotificationStreamInbox


class SessionReplyStreamHub:
    def __init__(self, inbox: NotificationStreamInbox) -> None:
        self._inbox = inbox
        self._subscribers: dict[tuple[str, str], set[NotificationStreamInbox]] = {}
        self._subscriber_wakeups: dict[NotificationStreamInbox, asyncio.Event] = {}
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is not None:
            return
        self._task = asyncio.create_task(self._run(), name="session-reply-stream-hub")

    async def stop(self) -> None:
        task = self._task
        self._task = None
        try:
            if task is None:
                return
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        finally:
            self._subscribers.clear()
            self._subscriber_wakeups.clear()

    @asynccontextmanager
    async def subscribe(
        self,
        uid: str,
        session_id: str,
        *,
        wakeup: asyncio.Event | None = None,
    ) -> AsyncIterator[NotificationStreamInbox]:
        subscriber = NotificationStreamInbox()
        key = (uid, session_id)
        self._subscribers.setdefault(key, set()).add(subscriber)
        if wakeup is not None:
            self._subscriber_wakeups[subscriber] = wakeup
        try:
            yield subscriber
        finally:
            self._remove_subscriber(key, subscriber)

    async def _run(self) -> None:
        while True:
            batch = self._inbox.take()
            if batch.full_scan:
                self._wake_all_for_recovery()
            for notification in batch.notifications:
                if notification.topic == NotificationTopic.SESSION_REPLY_STREAM:
                    self._dispatch_stream_event(notification)
                    continue
                if notification.topic == NotificationTopic.SESSION_REPLY:
                    self._dispatch_database_wakeup(notification)
            await self._inbox.wait(None)

    def _dispatch_stream_event(self, notification: Notification) -> None:
        uid = notification.scope.uid
        session_id = notification.scope.session_id
        if uid is None or session_id is None:
            return
        resource = notification.resource
        if resource is None or resource.type != "session_reply_work":
            return
        try:
            resource_work_id = int(resource.id)
        except ValueError:
            return
        if resource_work_id <= 0:
            return
        if notification.event == "persisted":
            self._dispatch_database_wakeup(notification)
            return
        event = notification.data.get("event")
        if not isinstance(event, dict):
            return
        if event.get("session_id") != session_id:
            return
        work_id = event.get("work_id")
        if type(work_id) is not int or work_id <= 0:
            return
        if resource_work_id != work_id:
            return
        subscribers = self._subscribers.get((uid, session_id))
        if subscribers is None:
            return
        for subscriber in subscribers:
            self._wake_subscriber(subscriber, notification)

    def _dispatch_database_wakeup(self, notification: Notification) -> None:
        wakeup = notification.model_copy(update={"data": {}})
        uid = notification.scope.uid
        session_id = notification.scope.session_id
        if session_id is None:
            return
        if uid is not None:
            subscribers = self._subscribers.get((uid, session_id), ())
            for subscriber in subscribers:
                self._wake_subscriber(subscriber, wakeup)
            return
        for (_, subscribed_session_id), subscribers in self._subscribers.items():
            if subscribed_session_id != session_id:
                continue
            for subscriber in subscribers:
                self._wake_subscriber(subscriber, wakeup)

    def _wake_all_for_recovery(self) -> None:
        for subscribers in self._subscribers.values():
            for subscriber in subscribers:
                self._wake_subscriber(subscriber)

    def _wake_subscriber(
        self,
        subscriber: NotificationStreamInbox,
        notification: Notification | None = None,
    ) -> None:
        subscriber.wake(notification)
        wakeup = self._subscriber_wakeups.get(subscriber)
        if wakeup is not None:
            wakeup.set()

    def _remove_subscriber(self, key: tuple[str, str], subscriber: NotificationStreamInbox) -> None:
        self._subscriber_wakeups.pop(subscriber, None)
        subscribers = self._subscribers.get(key)
        if subscribers is None:
            return
        subscribers.discard(subscriber)
        if subscribers:
            return
        self._subscribers.pop(key, None)
