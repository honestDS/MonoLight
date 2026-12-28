"""
负责消息平台发件箱的数据访问。
覆盖入队去重、按投递类型领取与租约管理、重试安排、状态保存、会话删除及按结果保留期限清理。
"""

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import case, delete, func, or_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.crud.base import CRUDBase
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.core.utils.time import get_local_time
from app.models.message_platform_outbox import MessagePlatformOutbox, MessagePlatformOutboxDelivery, MessagePlatformOutboxStatus

OUTBOX_MAX_ATTEMPTS = 5
OUTBOX_LEASE_SECONDS = 330
OUTBOX_RETRY_BASE_SECONDS = 5
OUTBOX_RETRY_MAX_SECONDS = 300
OUTBOX_SENT_RETENTION_DAYS = 7
OUTBOX_FAILED_RETENTION_DAYS = 30


def calculate_retry_delay_seconds(attempt_count: int) -> int:
    """根据尝试次数计算带上限的指数等待秒数。"""
    exponent = max(0, attempt_count - 1)
    return min(OUTBOX_RETRY_MAX_SECONDS, OUTBOX_RETRY_BASE_SECONDS * (2**exponent))


class CRUDMessagePlatformOutbox(CRUDBase[MessagePlatformOutbox, MessagePlatformOutbox, MessagePlatformOutbox]):
    async def enqueue(
        self,
        db: AsyncSession,
        *,
        dedupe_key: str,
        uid: str,
        session_id: str,
        source: str,
        event: dict[str, Any],
        delivery: MessagePlatformOutboxDelivery = MessagePlatformOutboxDelivery.PRIMARY,
    ) -> tuple[MessagePlatformOutbox, bool]:
        """按去重键提交发件箱记录，返回记录与新增标记，并安排提交后的通知。"""
        item = MessagePlatformOutbox(
            dedupe_key=dedupe_key,
            uid=uid,
            session_id=session_id,
            source=source,
            event=event,
            delivery=delivery,
        )
        db.add(item)
        try:
            await db.flush()
            notify_after_commit(
                db,
                NotificationTopic.OUTBOX,
                resource_type="message_platform_outbox",
                resource_id=item.id,
                uid=uid,
                session_id=session_id,
            )
            await db.commit()
        except IntegrityError:
            await db.rollback()
            existing = await self.get_by_dedupe_key(db, dedupe_key)
            if existing is None:
                raise
            return existing, False
        await db.refresh(item)
        return item, True

    async def get_by_dedupe_key(self, db: AsyncSession, dedupe_key: str) -> MessagePlatformOutbox | None:
        """按去重键查询发件箱记录并返回匹配记录。"""
        result = await db.execute(select(MessagePlatformOutbox).where(MessagePlatformOutbox.dedupe_key == dedupe_key))
        return result.scalars().first()

    async def has_pending_reply_activity_refresh(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        include_processing: bool = True,
    ) -> bool:
        """查询会话范围内是否存在待处理的回复活动刷新辅助投递记录。"""
        statuses = (MessagePlatformOutboxStatus.PENDING,)
        if include_processing:
            statuses += (MessagePlatformOutboxStatus.PROCESSING,)

        result = await db.execute(
            select(MessagePlatformOutbox.id)
            .where(
                MessagePlatformOutbox.uid == uid,
                MessagePlatformOutbox.session_id == session_id,
                MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.AUXILIARY,
                MessagePlatformOutbox.status.in_(statuses),
                MessagePlatformOutbox.event["type"].as_string() == "reply_activity_refresh",
            )
            .limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def list_claimable_ids(
        self,
        db: AsyncSession,
        *,
        limit: int = 20,
        item_ids: set[int] | None = None,
        delivery: MessagePlatformOutboxDelivery = MessagePlatformOutboxDelivery.PRIMARY,
    ) -> list[int]:
        """按投递类型与租约时间筛选可领取的发件箱记录编号。"""
        if item_ids is not None and not item_ids:
            return []
        now = get_local_time()
        statement = select(MessagePlatformOutbox.id).where(
            or_(
                (MessagePlatformOutbox.status == MessagePlatformOutboxStatus.PENDING) & (MessagePlatformOutbox.next_attempt_at <= now),
                (MessagePlatformOutbox.status == MessagePlatformOutboxStatus.PROCESSING) & (MessagePlatformOutbox.lock_until < now),
            ),
            MessagePlatformOutbox.delivery == delivery,
        )
        if item_ids is not None:
            statement = statement.where(MessagePlatformOutbox.id.in_(item_ids))
        result = await db.execute(statement.order_by(MessagePlatformOutbox.created_at.asc(), MessagePlatformOutbox.id.asc()).limit(limit))
        return [item_id for item_id in result.scalars().all() if item_id is not None]

    async def get_next_attempt_at(
        self,
        db: AsyncSession,
        *,
        delivery: MessagePlatformOutboxDelivery = MessagePlatformOutboxDelivery.PRIMARY,
    ) -> datetime | None:
        """返回对应投递类型最早的计划投递时间或租约到期时间。"""
        result = await db.execute(
            select(
                func.min(
                    case(
                        (MessagePlatformOutbox.status == MessagePlatformOutboxStatus.PENDING, MessagePlatformOutbox.next_attempt_at),
                        (MessagePlatformOutbox.status == MessagePlatformOutboxStatus.PROCESSING, MessagePlatformOutbox.lock_until),
                        else_=None,
                    )
                )
            ).where(
                MessagePlatformOutbox.status.in_((MessagePlatformOutboxStatus.PENDING, MessagePlatformOutboxStatus.PROCESSING)),
                MessagePlatformOutbox.delivery == delivery,
            )
        )
        return result.scalar_one_or_none()

    async def try_claim(
        self,
        db: AsyncSession,
        *,
        item_id: int,
        worker_id: str,
        lease_seconds: int = OUTBOX_LEASE_SECONDS,
    ) -> MessagePlatformOutbox | None:
        """按可领取条件占用发件箱记录，累计尝试次数并提交租约状态，返回当前记录。"""
        now = get_local_time()
        claimable = or_(
            (MessagePlatformOutbox.status == MessagePlatformOutboxStatus.PENDING) & (MessagePlatformOutbox.next_attempt_at <= now),
            (MessagePlatformOutbox.status == MessagePlatformOutboxStatus.PROCESSING) & (MessagePlatformOutbox.lock_until < now),
        )
        result = await db.execute(
            update(MessagePlatformOutbox)
            .where(MessagePlatformOutbox.id == item_id, claimable)
            .values(
                status=MessagePlatformOutboxStatus.PROCESSING,
                locked_by=worker_id,
                lock_until=now + timedelta(seconds=lease_seconds),
                attempt_count=MessagePlatformOutbox.attempt_count + 1,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        if result.rowcount != 1:
            return None
        return await self.get(db, item_id)

    async def fail_abandoned_auxiliary_deliveries(self, db: AsyncSession, *, worker_id: str) -> int:
        """为其他工作进程占用的辅助投递登记结束状态，释放租约并提交。"""
        result = await db.execute(
            update(MessagePlatformOutbox)
            .where(
                MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.AUXILIARY,
                MessagePlatformOutbox.status == MessagePlatformOutboxStatus.PROCESSING,
                MessagePlatformOutbox.locked_by != worker_id,
            )
            .values(
                status=MessagePlatformOutboxStatus.FAILED,
                locked_by=None,
                lock_until=None,
                last_error="Auxiliary delivery interrupted by worker restart",
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount or 0

    async def mark_sent(self, db: AsyncSession, *, item_id: int, worker_id: str, event: dict[str, Any] | None = None) -> bool:
        """按当前工作进程的占用条件提交送达结果，并释放租约。"""
        now = get_local_time()
        values: dict[str, Any] = {
            "status": MessagePlatformOutboxStatus.SENT,
            "sent_at": now,
            "locked_by": None,
            "lock_until": None,
            "last_error": None,
        }
        if event is not None:
            values["event"] = event
        result = await db.execute(
            update(MessagePlatformOutbox)
            .where(
                MessagePlatformOutbox.id == item_id,
                MessagePlatformOutbox.status == MessagePlatformOutboxStatus.PROCESSING,
                MessagePlatformOutbox.locked_by == worker_id,
            )
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount == 1

    async def list_latest_sent_reply_activity(
        self,
        db: AsyncSession,
    ) -> list[tuple[str, str, str, dict[str, Any]]]:
        """返回各用户会话最近送达的活动事件及其来源。"""
        result = await db.execute(
            select(
                MessagePlatformOutbox.uid,
                MessagePlatformOutbox.session_id,
                MessagePlatformOutbox.source,
                MessagePlatformOutbox.event,
            )
            .where(
                MessagePlatformOutbox.delivery == MessagePlatformOutboxDelivery.AUXILIARY,
                MessagePlatformOutbox.status == MessagePlatformOutboxStatus.SENT,
                MessagePlatformOutbox.event["type"].as_string() == "reply_activity",
            )
            .order_by(MessagePlatformOutbox.sent_at.desc(), MessagePlatformOutbox.id.desc())
        )
        latest_by_scope: dict[tuple[str, str], tuple[str, str, str, dict[str, Any]]] = {}
        for uid, session_id, source, event in result.all():
            scope = (uid, session_id)
            if scope in latest_by_scope:
                continue
            latest_by_scope[scope] = (uid, session_id, source, event)
        return list(latest_by_scope.values())

    async def delete_by_session(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str | None = None,
        is_admin: bool = False,
        commit: bool = True,
    ) -> int:
        """按用户或管理员范围删除会话发件箱记录，并按参数提交事务。"""
        conditions = [MessagePlatformOutbox.session_id == session_id]
        if not is_admin:
            conditions.append(MessagePlatformOutbox.uid == uid)
        result = await db.execute(delete(MessagePlatformOutbox).where(*conditions).execution_options(synchronize_session=False))
        if commit:
            await db.commit()
        return result.rowcount or 0

    async def cleanup_terminal_items(
        self,
        db: AsyncSession,
        *,
        sent_retention_days: int = OUTBOX_SENT_RETENTION_DAYS,
        failed_retention_days: int = OUTBOX_FAILED_RETENTION_DAYS,
    ) -> int:
        """按投递结果对应的保留期限清理结束状态记录并提交。"""
        now = get_local_time()
        result = await db.execute(
            delete(MessagePlatformOutbox)
            .where(
                or_(
                    (MessagePlatformOutbox.status == MessagePlatformOutboxStatus.SENT) & (MessagePlatformOutbox.sent_at < now - timedelta(days=sent_retention_days)),
                    (MessagePlatformOutbox.status == MessagePlatformOutboxStatus.FAILED) & (MessagePlatformOutbox.created_at < now - timedelta(days=failed_retention_days)),
                )
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount or 0

    async def mark_retry_or_failed(
        self,
        db: AsyncSession,
        *,
        item_id: int,
        worker_id: str,
        attempt_count: int,
        error: str,
        delivery: MessagePlatformOutboxDelivery = MessagePlatformOutboxDelivery.PRIMARY,
        max_attempts: int = OUTBOX_MAX_ATTEMPTS,
    ) -> MessagePlatformOutboxStatus | None:
        """按投递类型与尝试次数保存处理状态，释放占用，安排主消息下次投递并登记事务后通知。"""
        now = get_local_time()
        failed = delivery == MessagePlatformOutboxDelivery.AUXILIARY or attempt_count >= max_attempts
        next_status = MessagePlatformOutboxStatus.FAILED if failed else MessagePlatformOutboxStatus.PENDING
        values: dict[str, Any] = {
            "status": next_status,
            "locked_by": None,
            "lock_until": None,
            "last_error": error[:1000],
        }
        if not failed:
            values["next_attempt_at"] = now + timedelta(seconds=calculate_retry_delay_seconds(attempt_count))
        result = await db.execute(
            update(MessagePlatformOutbox)
            .where(
                MessagePlatformOutbox.id == item_id,
                MessagePlatformOutbox.status == MessagePlatformOutboxStatus.PROCESSING,
                MessagePlatformOutbox.locked_by == worker_id,
            )
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        if result.rowcount == 1 and delivery == MessagePlatformOutboxDelivery.PRIMARY and next_status == MessagePlatformOutboxStatus.PENDING:
            notify_after_commit(
                db,
                NotificationTopic.OUTBOX,
                event="retry",
                resource_type="message_platform_outbox",
                resource_id=item_id,
            )
        await db.commit()
        return next_status if result.rowcount == 1 else None


message_platform_outbox_crud = CRUDMessagePlatformOutbox(MessagePlatformOutbox)
