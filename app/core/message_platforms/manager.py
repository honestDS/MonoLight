"""
管理消息平台轮询任务与配置同步，通过主消息和辅助事件发件箱协调会话事件投递、回复活动状态与发送记录维护。
"""

import asyncio
import hashlib
import uuid
from contextlib import AsyncExitStack
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_MESSAGE_PLATFORM_EVENT_NOT_SENT,
    NOTIFICATION_ERROR_RETRY_SECONDS,
    NOTIFICATION_RECONCILE_INTERVAL_SECONDS,
)
from app.core.crud.message_platform.outbox import message_platform_outbox_crud
from app.core.crud.message_platform.platform import message_platform_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.session import session_crud
from app.core.crud.system.setting import system_setting_crud
from app.core.error_display import present_error_payload
from app.core.i18n import t
from app.core.log import get_logger
from app.core.message_platforms.base import MessagePlatformHandler, UnsupportedMessagePlatformEvent
from app.core.message_platforms.message_flow import save_message_platform_send_receipt
from app.core.message_platforms.notifier import get_session_activity_delivery_lock
from app.core.message_platforms.weixin_openclaw import WeixinOpenClawPlatformHandler
from app.core.notifications.inbox import NotificationInbox
from app.core.notifications.protocol import NotificationTopic
from app.core.utils.reply_activity import ReplyPhase
from app.core.utils.time import get_local_time
from app.models.message_platform import MessagePlatformType
from app.models.message_platform_outbox import MessagePlatformOutbox, MessagePlatformOutboxDelivery, MessagePlatformOutboxStatus
from app.models.session import ChatSession
from app.providers.database import AsyncSessionLocal
from app.schemas.message_platform import MessagePlatformSendReceipt

logger = get_logger(__name__)

OUTBOX_FETCH_LIMIT = 20
OUTBOX_CLEANUP_INTERVAL_SECONDS = 24 * 60 * 60
OUTBOX_DELIVERY_TIMEOUT_SECONDS = 300


class MessagePlatformPollingManager:
    def __init__(self, handlers: tuple[MessagePlatformHandler, ...] | None = None) -> None:
        """注册平台和来源处理器，初始化轮询、投递及通知状态。"""
        registered_handlers = handlers if handlers is not None else (WeixinOpenClawPlatformHandler(),)
        self._handlers = {handler.platform_type: handler for handler in registered_handlers}
        self._source_handlers = {source: handler for handler in registered_handlers for source in handler.sources}
        self._activity_scopes: dict[tuple[str, str], str] = {}
        self._platform_tasks: dict[int, asyncio.Task] = {}
        self._platform_configs: dict[int, dict[str, Any]] = {}
        self._supervisor_task: asyncio.Task | None = None
        self._outbox_task: asyncio.Task | None = None
        self._primary_outbox_task: asyncio.Task | None = None
        self._auxiliary_outbox_task: asyncio.Task | None = None
        self._config_inbox = NotificationInbox()
        self._outbox_inbox = NotificationInbox()
        self._primary_outbox_wakeup = asyncio.Event()
        self._auxiliary_outbox_wakeup = asyncio.Event()
        self._stopping = False
        self._reload_lock = asyncio.Lock()
        self._worker_id = uuid.uuid4().hex

    @property
    def is_running(self) -> bool:
        """判断配置监督和两类投递任务的运行状态。"""
        return all(
            task is not None and not task.done()
            for task in (
                self._supervisor_task,
                self._outbox_task,
                self._primary_outbox_task,
                self._auxiliary_outbox_task,
            )
        )

    def start(
        self,
        *,
        config_inbox: NotificationInbox | None = None,
        outbox_inbox: NotificationInbox | None = None,
    ) -> None:
        """启动配置监督、发件箱通知和两类投递循环并接入通知收件箱。"""
        self._stopping = False
        if self._supervisor_task is None or self._supervisor_task.done():
            self._config_inbox = config_inbox if config_inbox is not None else NotificationInbox()
            self._config_inbox.wake()
            self._supervisor_task = asyncio.create_task(self._supervisor_loop())
        if self._outbox_task is None or self._outbox_task.done():
            self._outbox_inbox = outbox_inbox if outbox_inbox is not None else NotificationInbox()
            self._outbox_inbox.wake()
            self._outbox_task = asyncio.create_task(self._outbox_loop())
        if self._primary_outbox_task is None or self._primary_outbox_task.done():
            self._primary_outbox_task = asyncio.create_task(self._primary_outbox_loop())
        if self._auxiliary_outbox_task is None or self._auxiliary_outbox_task.done():
            self._auxiliary_outbox_task = asyncio.create_task(self._auxiliary_outbox_loop())
        self._primary_outbox_wakeup.set()
        self._auxiliary_outbox_wakeup.set()

    async def stop(self) -> None:
        """停止全部循环和平台任务，关闭处理器并清理活动跟踪。"""
        self._stopping = True
        tasks = list(self._platform_tasks.values())
        self._platform_tasks.clear()
        self._platform_configs.clear()
        for task in (
            self._supervisor_task,
            self._outbox_task,
            self._primary_outbox_task,
            self._auxiliary_outbox_task,
        ):
            if task is not None:
                tasks.append(task)
        self._supervisor_task = None
        self._outbox_task = None
        self._primary_outbox_task = None
        self._auxiliary_outbox_task = None

        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*(handler.close() for handler in self._handlers.values()), return_exceptions=True)
        self._activity_scopes.clear()

    async def reload(
        self,
        *,
        platform_ids: set[int] | None = None,
        restart_ids: set[int] | None = None,
    ) -> None:
        """在配置重载锁内同步指定或全部平台任务。"""
        async with self._reload_lock:
            await self._sync_platform_tasks(platform_ids=platform_ids, restart_ids=restart_ids)

    async def restart_platform(self, platform_id: int) -> None:
        """重载并重新启动指定平台任务。"""
        await self.reload(platform_ids={platform_id}, restart_ids={platform_id})

    async def _supervisor_loop(self) -> None:
        """接收配置通知并按周期核对平台轮询任务。"""
        next_reconcile_at = 0.0
        while not self._stopping:
            try:
                loop = asyncio.get_running_loop()
                now = loop.time()
                batch = self._config_inbox.take()
                full_scan = batch.full_scan or now >= next_reconcile_at
                if full_scan:
                    next_reconcile_at = now + NOTIFICATION_RECONCILE_INTERVAL_SECONDS
                    platform_ids = None
                else:
                    platform_ids = batch.resource_ids(NotificationTopic.MESSAGE_PLATFORM, "message_platform")

                if platform_ids is None or platform_ids:
                    await self.reload(platform_ids=platform_ids)
                await self._config_inbox.wait(max(0.0, next_reconcile_at - loop.time()))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(t("LOG_MESSAGE_PLATFORM_REFRESH_FAILED"))
                self._config_inbox.wake()
                await asyncio.sleep(NOTIFICATION_ERROR_RETRY_SECONDS)

    async def _sync_platform_tasks(
        self,
        *,
        platform_ids: set[int] | None = None,
        restart_ids: set[int] | None = None,
    ) -> None:
        """依据启用状态、配置变化与指定重启要求协调轮询任务创建和停止。"""
        async with AsyncSessionLocal() as db:
            platforms = await message_platform_crud.list_enabled(db, platform_ids=platform_ids)

        runnable_platforms: dict[int, MessagePlatformHandler] = {}
        platform_configs: dict[int, dict[str, Any]] = {}
        for platform in platforms:
            if platform.id is None:
                continue
            handler = self._handlers.get(platform.platform_type)
            if handler is None or not handler.is_pollable(platform):
                continue
            runnable_platforms[platform.id] = handler
            platform_config = platform.model_dump(include={"platform_type", "uid", "profile_id", "config", "language", "account_id", "use_stream_dispatch"})
            platform_config["recovery_request_id"] = (platform.state or {}).get("recovery_request_id")
            platform_configs[platform.id] = platform_config

        tasks_to_wait: list[asyncio.Task] = []
        platform_task_created = False
        for platform_id, task in list(self._platform_tasks.items()):
            if platform_ids is not None and platform_id not in platform_ids:
                continue
            should_stop = platform_id not in runnable_platforms or task.done() or self._platform_configs.get(platform_id) != platform_configs.get(platform_id) or (restart_ids is not None and platform_id in restart_ids)
            if not should_stop:
                continue
            self._platform_tasks.pop(platform_id, None)
            self._platform_configs.pop(platform_id, None)
            if task.done():
                continue
            task.cancel()
            tasks_to_wait.append(task)
        if tasks_to_wait:
            await asyncio.gather(*tasks_to_wait, return_exceptions=True)

        for platform_id, handler in runnable_platforms.items():
            if platform_id in self._platform_tasks:
                continue
            self._platform_configs[platform_id] = platform_configs[platform_id]
            self._platform_tasks[platform_id] = asyncio.create_task(self._run_platform(handler, platform_id))
            platform_task_created = True
        if platform_task_created:
            self._outbox_inbox.wake()

    async def _run_platform(self, handler: MessagePlatformHandler, platform_id: int) -> None:
        """执行平台接收循环并在结束后唤醒配置核对。"""
        try:
            await handler.run(platform_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(t("LOG_MESSAGE_PLATFORM_REFRESH_FAILED"))
        await asyncio.sleep(NOTIFICATION_ERROR_RETRY_SECONDS)
        self._config_inbox.wake()

    async def _outbox_loop(self) -> None:
        """合并发件箱和回复通知，唤醒投递并提交回复活动刷新。"""
        next_reconcile_at: float | None = None
        while not self._stopping:
            try:
                loop = asyncio.get_running_loop()
                batch = self._outbox_inbox.take()
                now = loop.time()
                should_reconcile = batch.full_scan
                if next_reconcile_at is not None and now >= next_reconcile_at:
                    should_reconcile = True
                if should_reconcile:
                    next_reconcile_at = now + NOTIFICATION_RECONCILE_INTERVAL_SECONDS
                if batch.full_scan or batch.notifications:
                    self._primary_outbox_wakeup.set()
                    self._auxiliary_outbox_wakeup.set()
                if should_reconcile:
                    await self._enqueue_reply_activity_reconciliation(force_refresh=batch.full_scan)
                reply_activity_scopes: dict[tuple[str, str], str] = {}
                for notification in batch.notifications:
                    uid = notification.scope.uid
                    session_id = notification.scope.session_id
                    if notification.topic != NotificationTopic.SESSION_REPLY or session_id is None:
                        continue
                    if uid is not None:
                        reply_activity_scopes[(uid, session_id)] = notification.notification_id
                        continue
                    for activity_uid, activity_session_id in self._activity_scopes:
                        if activity_session_id != session_id:
                            continue
                        reply_activity_scopes[(activity_uid, activity_session_id)] = notification.notification_id
                for (uid, session_id), notification_id in reply_activity_scopes.items():
                    event_id = f"reply_activity_refresh:{notification_id}"
                    event = {
                        "event_id": event_id,
                        "type": "reply_activity_refresh",
                    }
                    await self._enqueue_auxiliary_event(
                        uid,
                        session_id,
                        event,
                    )
                wait = NOTIFICATION_RECONCILE_INTERVAL_SECONDS
                if next_reconcile_at is not None:
                    wait = max(0.0, next_reconcile_at - loop.time())
                await self._outbox_inbox.wait(wait)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(t("LOG_MESSAGE_PLATFORM_OUTBOX_POLL_FAILED"))
                self._outbox_inbox.wake()
                await asyncio.sleep(NOTIFICATION_ERROR_RETRY_SECONDS)

    async def _enqueue_active_reply_activity_refreshes(self) -> None:
        """提交活动会话回复状态核对。"""
        await self._enqueue_reply_activity_reconciliation()

    async def _enqueue_reply_activity_reconciliation(self, *, force_refresh: bool = False) -> None:
        """核对活动工作和已发送状态，为会话补充活动刷新并释放已结束关联。"""
        tracked_activity_scopes = dict(self._activity_scopes)
        scopes_to_close: set[tuple[str, str]] = set()
        async with AsyncSessionLocal() as db:
            if force_refresh:
                await message_platform_outbox_crud.fail_abandoned_auxiliary_deliveries(db, worker_id=self._worker_id)
            active_scopes = await session_reply_work_item_crud.list_active_interactive_scopes(db)
            active_scope_set = set(active_scopes)
            latest_events = await message_platform_outbox_crud.list_latest_sent_reply_activity(db)
            latest_sent_by_scope: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
            for uid, session_id, source, last_event in latest_events:
                latest_sent_by_scope[(uid, session_id)] = (source, last_event)

            events_to_enqueue: list[tuple[str, str, dict[str, str]]] = []
            queued_scopes: set[tuple[str, str]] = set()
            for uid, session_id in sorted(active_scope_set | set(tracked_activity_scopes)):
                scope = (uid, session_id)
                latest_sent = latest_sent_by_scope.get(scope)
                tracked_source = tracked_activity_scopes.get(scope)
                session = await session_crud.get_by_session_id(db, session_id)
                if session is None or session.uid != uid or self._source_handlers.get(session.source) is None:
                    scopes_to_close.add(scope)
                    continue
                if tracked_source is not None and session.source != tracked_source:
                    scopes_to_close.add(scope)
                    continue
                if latest_sent is not None and session.source != latest_sent[0]:
                    continue
                if latest_sent is not None and isinstance(latest_sent[1], dict) and latest_sent[1].get("phase") == ReplyPhase.THINKING.value and (scope not in active_scope_set or not force_refresh):
                    continue
                if await message_platform_outbox_crud.has_pending_reply_activity_refresh(
                    db,
                    uid=uid,
                    session_id=session_id,
                    include_processing=not force_refresh,
                ):
                    continue

                events_to_enqueue.append(
                    (
                        uid,
                        session_id,
                        {
                            "event_id": f"reply_activity:reconcile:active:{uid}:{session_id}:{uuid.uuid4().hex}",
                            "type": "reply_activity_refresh",
                        },
                    )
                )
                queued_scopes.add(scope)

            for (uid, session_id), (source, last_event) in latest_sent_by_scope.items():
                if not isinstance(last_event, dict) or last_event.get("phase") != ReplyPhase.THINKING.value:
                    continue
                if (uid, session_id) in queued_scopes:
                    continue
                last_event_id = last_event.get("event_id")
                if not isinstance(last_event_id, str) or not last_event_id:
                    continue
                session = await session_crud.get_by_session_id(db, session_id)
                if session is None or session.uid != uid or session.source != source or self._source_handlers.get(session.source) is None:
                    scopes_to_close.add((uid, session_id))
                    continue
                if await message_platform_outbox_crud.has_pending_reply_activity_refresh(
                    db,
                    uid=uid,
                    session_id=session_id,
                    include_processing=not force_refresh,
                ):
                    continue
                if await self._has_active_interactive_work(db, uid=uid, session=session):
                    continue
                events_to_enqueue.append(
                    (
                        uid,
                        session_id,
                        {
                            "event_id": f"reply_activity:reconcile:idle:{last_event_id}:{uuid.uuid4().hex}",
                            "type": "reply_activity_refresh",
                        },
                    )
                )
                queued_scopes.add((uid, session_id))
        for uid, session_id in scopes_to_close:
            await self._close_session_activity(uid, session_id)
        for uid, session_id, event in events_to_enqueue:
            await self._enqueue_auxiliary_event(uid, session_id, event)

    async def _enqueue_auxiliary_event(self, uid: str, session_id: str, event: dict[str, str]) -> None:
        """校验会话来源并合并辅助刷新请求后写入发件箱。"""
        async with AsyncSessionLocal() as db:
            session = await session_crud.get_by_session_id(db, session_id)
        if session is None or session.uid != uid or self._source_handlers.get(session.source) is None:
            await self._close_session_activity(uid, session_id)
            return
        source = session.source
        async with AsyncSessionLocal() as db:
            event_id = event["event_id"]
            dedupe_key = hashlib.sha256(f"{uid}:{session_id}:{event_id}".encode()).hexdigest()
            try:
                has_pending_refresh = False
                if event.get("type") == "reply_activity_refresh":
                    has_pending_refresh = await message_platform_outbox_crud.has_pending_reply_activity_refresh(
                        db,
                        uid=uid,
                        session_id=session_id,
                        include_processing=False,
                    )
                if has_pending_refresh:
                    return
                await message_platform_outbox_crud.enqueue(
                    db,
                    dedupe_key=dedupe_key,
                    uid=uid,
                    session_id=session_id,
                    source=source,
                    event=event,
                    delivery=MessagePlatformOutboxDelivery.AUXILIARY,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.bind(
                    uid=uid,
                    session_id=session_id,
                    session_source=source,
                    event_id=event_id,
                ).exception("Failed to enqueue auxiliary message platform event")
                return

        self._auxiliary_outbox_wakeup.set()

    async def _primary_outbox_loop(self) -> None:
        """执行主消息投递与发送历史清理循环。"""
        await self._outbox_delivery_loop(
            delivery=MessagePlatformOutboxDelivery.PRIMARY,
            wakeup=self._primary_outbox_wakeup,
            cleanup=True,
        )

    async def _auxiliary_outbox_loop(self) -> None:
        """执行辅助事件投递循环。"""
        await self._outbox_delivery_loop(
            delivery=MessagePlatformOutboxDelivery.AUXILIARY,
            wakeup=self._auxiliary_outbox_wakeup,
            cleanup=False,
        )

    async def _outbox_delivery_loop(
        self,
        *,
        delivery: MessagePlatformOutboxDelivery,
        wakeup: asyncio.Event,
        cleanup: bool,
    ) -> None:
        """按通知、发送到期时间与核对周期驱动发件箱批次处理。"""
        next_cleanup_at = 0.0
        next_reconcile_at = 0.0
        next_due_at = 0.0
        if not cleanup:
            next_cleanup_at = float("inf")
        while not self._stopping:
            try:
                loop = asyncio.get_running_loop()
                wakeup.clear()
                if cleanup and loop.time() >= next_cleanup_at:
                    await self.cleanup_outbox()
                    next_cleanup_at = loop.time() + OUTBOX_CLEANUP_INTERVAL_SECONDS

                await self.process_outbox_batch(delivery=delivery)
                next_reconcile_at = loop.time() + NOTIFICATION_RECONCILE_INTERVAL_SECONDS

                async with AsyncSessionLocal() as db:
                    next_attempt_at = await message_platform_outbox_crud.get_next_attempt_at(db, delivery=delivery)
                local_time = get_local_time()
                if next_attempt_at is not None and next_attempt_at.tzinfo is None:
                    next_attempt_at = next_attempt_at.replace(tzinfo=local_time.tzinfo)
                next_due_at = float("inf")
                if next_attempt_at is not None:
                    next_due_at = loop.time() + max(0.0, (next_attempt_at - local_time).total_seconds())

                wait = max(0.0, min(next_cleanup_at, next_reconcile_at, next_due_at) - loop.time())
                try:
                    await asyncio.wait_for(wakeup.wait(), wait)
                except TimeoutError:
                    pass
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(t("LOG_MESSAGE_PLATFORM_OUTBOX_POLL_FAILED"))
                wakeup.set()
                await asyncio.sleep(NOTIFICATION_ERROR_RETRY_SECONDS)

    async def cleanup_outbox(self) -> int:
        """清理已结束发件箱记录并返回清理数量。"""
        async with AsyncSessionLocal() as db:
            return await message_platform_outbox_crud.cleanup_terminal_items(db)

    async def process_outbox_batch(
        self,
        *,
        limit: int = OUTBOX_FETCH_LIMIT,
        item_ids: set[int] | None = None,
        delivery: MessagePlatformOutboxDelivery = MessagePlatformOutboxDelivery.PRIMARY,
    ) -> int:
        """领取指定投递类型的待发送记录，逐条投递并返回处理数量。"""
        async with AsyncSessionLocal() as db:
            candidate_ids = await message_platform_outbox_crud.list_claimable_ids(db, limit=limit, item_ids=item_ids, delivery=delivery)

        processed_count = 0
        for item_id in candidate_ids:
            if self._stopping:
                break
            async with AsyncSessionLocal() as db:
                item = await message_platform_outbox_crud.try_claim(db, item_id=item_id, worker_id=self._worker_id)
            if item is None:
                continue
            processed_count += 1
            await self._deliver_outbox_item(item)
        return processed_count

    async def _deliver_outbox_item(self, item: MessagePlatformOutbox) -> None:
        """执行单条限时投递并持久化发送结果或后续尝试状态。"""
        if item.id is None:
            return
        try:
            event = await asyncio.wait_for(
                self._send_outbox_event(item),
                timeout=OUTBOX_DELIVERY_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            if item.delivery == MessagePlatformOutboxDelivery.AUXILIARY:
                async with AsyncSessionLocal() as db:
                    await message_platform_outbox_crud.mark_retry_or_failed(
                        db,
                        item_id=item.id,
                        worker_id=self._worker_id,
                        attempt_count=item.attempt_count,
                        error="Auxiliary delivery interrupted",
                        delivery=item.delivery,
                    )
            raise
        except Exception as exc:
            async with AsyncSessionLocal() as db:
                next_status = await message_platform_outbox_crud.mark_retry_or_failed(
                    db,
                    item_id=item.id,
                    worker_id=self._worker_id,
                    attempt_count=item.attempt_count,
                    error=str(exc),
                    delivery=item.delivery,
                )
            log = logger.bind(
                outbox_id=item.id,
                uid=item.uid,
                session_id=item.session_id,
                session_source=item.source,
                attempt_count=item.attempt_count,
                error=str(exc),
            )
            if next_status == MessagePlatformOutboxStatus.FAILED:
                log.error(t("LOG_MESSAGE_PLATFORM_OUTBOX_FAILED"))
            elif next_status == MessagePlatformOutboxStatus.PENDING:
                log.warning(t("LOG_MESSAGE_PLATFORM_OUTBOX_RETRY"))
            return

        await self._mark_outbox_item_sent(item, event=event)

    async def _send_outbox_event(self, item: MessagePlatformOutbox) -> dict[str, Any] | None:
        """准备并发送事件，在辅助投递时持有会话活动锁。"""
        async with AsyncExitStack() as stack:
            if item.delivery == MessagePlatformOutboxDelivery.AUXILIARY:
                lock = await get_session_activity_delivery_lock(item.uid, item.session_id)
                await stack.enter_async_context(lock)
            event = await self._prepare_outbox_event(item)
            if event is None:
                return None
            sent = await self.send_session_event(item.uid, item.session_id, item.source, event)
            if not sent:
                raise RuntimeError(t(ERR_MESSAGE_PLATFORM_EVENT_NOT_SENT))
            return event

    async def _has_active_interactive_work(self, db: AsyncSession, *, uid: str, session: ChatSession) -> bool:
        """查询会话及同一平台用户关联会话的交互工作状态。"""
        busy = await session_reply_work_item_crud.has_active_interactive_work(
            db,
            uid=uid,
            session_id=session.session_id,
        )
        if busy:
            return True
        if session.message_platform_id is None or session.message_platform_user_id is None:
            return False
        return await session_crud.has_active_interactive_work_for_platform_user(
            db,
            uid=uid,
            source=session.source,
            message_platform_id=session.message_platform_id,
            message_platform_user_id=session.message_platform_user_id,
        )

    async def _prepare_outbox_event(self, item: MessagePlatformOutbox) -> dict[str, Any] | None:
        """核对辅助事件会话并按当前交互工作状态生成回复活动事件。"""
        if item.delivery == MessagePlatformOutboxDelivery.PRIMARY and item.event.get("type") != "reply_activity_refresh":
            return item.event

        async with AsyncSessionLocal() as db:
            session = await session_crud.get_by_session_id(db, item.session_id)
            if session is None or session.uid != item.uid:
                return None
            if item.event.get("type") != "reply_activity_refresh":
                return item.event
            if session.source != item.source or self._source_handlers.get(session.source) is None:
                return None
            busy = await self._has_active_interactive_work(db, uid=item.uid, session=session)

        phase = ReplyPhase.COMPLETED.value
        if busy:
            phase = ReplyPhase.THINKING.value
        return {
            "event_id": item.event.get("event_id"),
            "type": "reply_activity",
            "phase": phase,
        }

    async def _mark_outbox_item_sent(self, item: MessagePlatformOutbox, event: dict[str, Any] | None = None) -> None:
        """记录当前工作进程发送完成结果并写入日志。"""
        async with AsyncSessionLocal() as db:
            marked = await message_platform_outbox_crud.mark_sent(db, item_id=item.id, worker_id=self._worker_id, event=event)
        if marked:
            logger.bind(
                outbox_id=item.id,
                uid=item.uid,
                session_id=item.session_id,
                session_source=item.source,
                attempt_count=item.attempt_count,
            ).info(t("LOG_MESSAGE_PLATFORM_OUTBOX_SENT"))

    async def send_session_event(self, uid: str, session_id: str, source: str, event: dict[str, Any]) -> bool:
        """按来源交由平台发送事件，同步活动跟踪并应用用户提示展示设置。"""
        handler = self._source_handlers.get(source)
        if handler is None:
            return False
        if event.get("type") == "reply_activity" and event.get("phase") == ReplyPhase.THINKING.value:
            self._activity_scopes[(uid, session_id)] = source
        if event.get("type") == "reply_activity" and event.get("phase") == ReplyPhase.COMPLETED.value:
            self._activity_scopes.pop((uid, session_id), None)
        display_event = event
        if event.get("type") == "proactive_reply_error":
            async with AsyncSessionLocal() as db:
                settings = await system_setting_crud.get_error_display_settings(db)
            display_event = present_error_payload(event, settings)

        async def _save_send_receipt(receipt: MessagePlatformSendReceipt) -> None:
            """在独立事务中保存平台发送回执及出站消息快照，关联当前展示事件并记录保存问题。"""
            try:
                async with AsyncSessionLocal() as db:
                    await save_message_platform_send_receipt(
                        db,
                        uid=uid,
                        session_id=session_id,
                        source=source,
                        receipt=receipt,
                        internal_message_id=display_event.get("message_id"),
                    )
                    await db.commit()
            except Exception:
                logger.bind(uid=uid, session_id=session_id, source=source).exception("Failed to save message platform send receipt")
                return

        try:
            return await handler.send_session_event(
                uid,
                session_id,
                source,
                display_event,
                on_send_receipt=_save_send_receipt,
            )
        except UnsupportedMessagePlatformEvent as exc:
            logger.bind(uid=uid, session_id=session_id, source=source, event_type=exc.event_type).debug("Unsupported message platform event ignored")
            return True

    async def _close_session_activity(self, uid: str, session_id: str) -> None:
        """结束会话活动跟踪并交由对应处理器释放资源。"""
        source = self._activity_scopes.pop((uid, session_id), None)
        if source is None:
            return
        handler = self._source_handlers.get(source)
        if handler is None:
            return
        await handler.close_session(uid, session_id)

    def get_handler(self, platform_type: MessagePlatformType) -> MessagePlatformHandler | None:
        """按平台类型取得注册处理器。"""
        return self._handlers.get(platform_type)
