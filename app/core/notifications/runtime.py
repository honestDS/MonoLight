"""Coordinate notification publishing and subscribed inbox wake-ups."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterable
from typing import TYPE_CHECKING
from uuid import uuid4

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.core.notifications.client import NotificationClient
from app.core.notifications.config import load_notification_config
from app.core.notifications.inbox import NotificationInbox
from app.core.notifications.protocol import Notification, ReadyFrame
from app.core.notifications.stream import NotificationStreamInbox, OrderedNotificationPublisher
from app.core.notifications.transactions import TransactionNotificationPublisher

if TYPE_CHECKING:
    from types import TracebackType


class NotificationRuntime:
    def __init__(
        self,
        client: NotificationClient,
        *,
        bind: Engine | None = None,
        session_class: type[Session] = Session,
    ) -> None:
        """装配事务与实时流发布器，初始化主题路由、监听及就绪状态。"""
        self.client = client
        self.publisher = TransactionNotificationPublisher(
            client,
            bind=bind,
            session_class=session_class,
        )
        self.stream_publisher = OrderedNotificationPublisher(client)
        self.routes: dict[str, list[NotificationInbox | NotificationStreamInbox]] = {}
        self.listener_task: asyncio.Task[None] | None = None
        self.ready = asyncio.Event()
        self._started = False
        self._subscriptions_frozen = False

    def subscribe(self, topics: Iterable[str]) -> NotificationInbox:
        """为给定主题创建合并通知收件箱并登记进程路由。"""
        if self._subscriptions_frozen:
            raise RuntimeError("cannot_subscribe_after_start")

        inbox = NotificationInbox()
        for topic in dict.fromkeys(topics):
            self.routes.setdefault(topic, []).append(inbox)
        return inbox

    def subscribe_stream(self, topics: Iterable[str]) -> NotificationStreamInbox:
        """为给定主题创建顺序流收件箱并登记进程路由。"""
        if self._subscriptions_frozen:
            raise RuntimeError("cannot_subscribe_after_start")

        inbox = NotificationStreamInbox()
        for topic in dict.fromkeys(topics):
            self.routes.setdefault(topic, []).append(inbox)
        return inbox

    def publish_stream(self, notification: Notification) -> bool:
        """将实时通知加入有序发布队列并返回接收结果。"""
        return self.stream_publisher.enqueue(notification)

    def start(self) -> None:
        """启动发布器和订阅监听并固定本次运行的主题路由。"""
        if self._started:
            return

        self.publisher.start()
        self.stream_publisher.start()
        if self.routes:
            self.listener_task = asyncio.get_running_loop().create_task(
                self._listen(),
                name="notification-runtime-listener",
            )
        self._subscriptions_frozen = True
        self._started = True

    async def _listen(self) -> None:
        """接收连接就绪信号与通知，按主题唤醒进程收件箱。"""
        async for frame in self.client.listen(tuple(self.routes)):
            if isinstance(frame, ReadyFrame):
                self.ready.set()
                self._wake_all()
                continue

            for inbox in self.routes.get(frame.topic, ()):
                inbox.wake(frame)

    def _wake_all(self) -> None:
        """唤醒全部已登记收件箱进行全量核对。"""
        inboxes = dict.fromkeys(inbox for topic_inboxes in self.routes.values() for inbox in topic_inboxes)
        for inbox in inboxes:
            inbox.wake()

    async def wait_ready(self) -> None:
        """等待订阅连接完成握手。"""
        await self.ready.wait()

    async def flush(self) -> None:
        """等待事务和实时流发布队列处理完成。"""
        await self.publisher.flush()
        await self.stream_publisher.flush()

    async def stop(self) -> None:
        """结束监听并依次关闭发布器，重置运行和就绪状态。"""
        task = self.listener_task
        try:
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        finally:
            self.listener_task = None
            try:
                await self.publisher.stop()
            finally:
                try:
                    await self.stream_publisher.stop()
                finally:
                    self._started = False
                    self.ready.clear()

    async def __aenter__(self) -> NotificationRuntime:
        """启动通知接入并提供上下文内实例。"""
        self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """在上下文结束时关闭通知接入。"""
        await self.stop()


async def create_notification_runtime(
    process_name: str,
    *,
    bind: Engine | None = None,
    session_class: type[Session] = Session,
) -> NotificationRuntime:
    """在线程中加载配置并按进程身份创建通知接入实例。"""
    config = await asyncio.to_thread(load_notification_config)
    client = NotificationClient(
        config,
        f"{process_name}:{os.getpid()}:{uuid4().hex}",
    )
    return NotificationRuntime(client, bind=bind, session_class=session_class)


__all__ = ["NotificationRuntime", "create_notification_runtime"]
