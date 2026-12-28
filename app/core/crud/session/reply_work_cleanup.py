"""
负责已结束会话回复工作、会话范围及关联数据的清理数据访问，维护清理条件、事务提交与工作变更通知。
"""

from dataclasses import dataclass
from typing import Any

from sqlalchemy import and_, delete, exists, func, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import (
    SESSION_REPLY_CLEANUP_BATCH_SIZE,
    SESSION_REPLY_WORK_RETENTION_LIMIT,
)
from app.core.crud.session.reply_checkpoint_message import session_reply_checkpoint_message_crud
from app.core.crud.session.reply_work_common import _notify_work_change
from app.core.crud.session.reply_work_protection import (
    _completed_work_cleanup_conditions,
    _terminal_non_subagent_conditions,
)
from app.models.message import Message
from app.models.session import ChatSession
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SessionReplyCheckpointMessageReference,
    SessionReplySequence,
    SessionReplyWorkCheckpoint,
    SessionReplyWorkItem,
)


@dataclass(frozen=True)
class SessionReplyCleanupResult:
    work_items: int = 0
    stream_events: int = 0
    private_messages: int = 0
    sequences: int = 0
    checkpoint_messages: int = 0
    checkpoints: int = 0

    @property
    def total(self) -> int:
        # 汇总本次清理涉及的各类数据数量。
        return self.work_items + self.stream_events + self.private_messages + self.sequences + self.checkpoint_messages + self.checkpoints


class CRUDSessionReplyWorkCleanup:
    async def delete_by_session(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str | None = None,
        is_admin: bool = False,
        commit: bool = True,
    ) -> int:
        # 清理指定会话范围的工作、事件与会话序号，按参数提交并登记容量通知。
        work_conditions = [SessionReplyWorkItem.session_id == session_id]
        if not is_admin:
            work_conditions.append(SessionReplyWorkItem.uid == uid)

        work_ids = select(SessionReplyWorkItem.id).where(*work_conditions)
        await db.execute(delete(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id.in_(work_ids)).execution_options(synchronize_session=False))
        result = await db.execute(delete(SessionReplyWorkItem).where(*work_conditions).execution_options(synchronize_session=False))
        await db.execute(delete(SessionReplySequence).where(SessionReplySequence.session_id == session_id).execution_options(synchronize_session=False))
        deleted_count = result.rowcount or 0
        notification_uid = uid
        if is_admin:
            notification_uid = None
        if deleted_count > 0:
            await _notify_work_change(db, uid=notification_uid, session_id=session_id, event="capacity")
        if commit:
            await db.commit()
        return deleted_count

    async def release_completed_checkpoints(
        self,
        db: AsyncSession,
        *,
        work_ids: list[int] | None = None,
        batch_size: int = SESSION_REPLY_CLEANUP_BATCH_SIZE,
    ) -> int:
        # 批量释放符合保留条件的已结束普通工作检查点、正文引用与冻结消息编号，由调用方提交。
        if batch_size <= 0 or work_ids == []:
            return 0

        checkpoint_work_ids = select(SessionReplyWorkCheckpoint.work_id)
        message_reference_work_ids = select(SessionReplyCheckpointMessageReference.work_id)
        if work_ids is not None:
            checkpoint_work_ids = checkpoint_work_ids.where(SessionReplyWorkCheckpoint.work_id.in_(work_ids))
            message_reference_work_ids = message_reference_work_ids.where(SessionReplyCheckpointMessageReference.work_id.in_(work_ids))
        has_checkpoint = SessionReplyWorkItem.id.in_(checkpoint_work_ids.union(message_reference_work_ids))
        precheck = select(SessionReplyWorkItem.id).where(*_terminal_non_subagent_conditions(), has_checkpoint).limit(1)
        if work_ids is None and await db.scalar(precheck) is None:
            return 0

        dialect_name = db.get_bind().dialect.name
        conditions = _completed_work_cleanup_conditions(dialect_name=dialect_name)
        conditions.append(has_checkpoint)
        if work_ids is not None:
            conditions.append(SessionReplyWorkItem.id.in_(work_ids))

        result = await db.execute(select(SessionReplyWorkItem.id, SessionReplyWorkItem.execution_state).where(*conditions).order_by(SessionReplyWorkItem.id).limit(batch_size).with_for_update())
        candidates = result.all()
        candidate_ids = [row.id for row in candidates]
        if not candidate_ids:
            return 0

        locked_ids = candidate_ids
        if dialect_name == "sqlite":
            locked_result = await db.execute(update(SessionReplyWorkItem).where(SessionReplyWorkItem.id.in_(candidate_ids), *conditions).values(updated_at=SessionReplyWorkItem.updated_at).returning(SessionReplyWorkItem.id, SessionReplyWorkItem.execution_state).execution_options(synchronize_session=False))
            candidates = locked_result.all()
            locked_ids = [row.id for row in candidates]
        if not locked_ids:
            return 0

        await db.execute(delete(SessionReplyWorkCheckpoint).where(SessionReplyWorkCheckpoint.work_id.in_(locked_ids)).execution_options(synchronize_session=False))
        await db.execute(delete(SessionReplyCheckpointMessageReference).where(SessionReplyCheckpointMessageReference.work_id.in_(locked_ids)).execution_options(synchronize_session=False))
        for work_id, execution_state in candidates:
            state = dict(execution_state or {})
            if "frozen_context_message_ids" in state:
                state.pop("frozen_context_message_ids")
                await db.execute(update(SessionReplyWorkItem).where(SessionReplyWorkItem.id == work_id).values(execution_state=state))
        return len(locked_ids)

    async def _cleanup_excess_work(
        self,
        db: AsyncSession,
        *,
        retention_limit: int,
        batch_size: int,
    ) -> tuple[int, int, int]:
        # 按每用户保留数与批量预算依次清理事件、工作专属消息与工作，返回三个数量。
        if batch_size <= 0:
            return 0, 0, 0

        precheck_result = await db.execute(
            select(SessionReplyWorkItem.uid)
            .where(
                *_terminal_non_subagent_conditions(),
            )
            .group_by(SessionReplyWorkItem.uid)
            .having(func.count(SessionReplyWorkItem.id) > max(retention_limit, 0))
            .limit(1)
        )
        if precheck_result.scalar_one_or_none() is None:
            return 0, 0, 0

        dialect_name = db.get_bind().dialect.name
        candidate_conditions = _completed_work_cleanup_conditions(dialect_name=dialect_name)

        ranked_candidates = (
            select(
                SessionReplyWorkItem.id,
                func.row_number()
                .over(
                    partition_by=SessionReplyWorkItem.uid,
                    order_by=(
                        SessionReplyWorkItem.updated_at.desc(),
                        SessionReplyWorkItem.id.desc(),
                    ),
                )
                .label("retention_rank"),
            )
            .where(*candidate_conditions)
            .subquery()
        )

        candidate_result = await db.execute(
            select(SessionReplyWorkItem.id)
            .where(
                SessionReplyWorkItem.id.in_(select(ranked_candidates.c.id).where(ranked_candidates.c.retention_rank > max(retention_limit, 0))),
                *candidate_conditions,
            )
            .order_by(SessionReplyWorkItem.updated_at.asc(), SessionReplyWorkItem.id.asc())
            .limit(batch_size)
            .with_for_update()
        )
        candidate_ids = [work_id for work_id in candidate_result.scalars().all() if work_id is not None]
        if not candidate_ids:
            return 0, 0, 0

        if dialect_name == "sqlite":
            locked_result = await db.execute(update(SessionReplyWorkItem).where(SessionReplyWorkItem.id.in_(candidate_ids), *candidate_conditions).values(updated_at=SessionReplyWorkItem.updated_at).returning(SessionReplyWorkItem.id).execution_options(synchronize_session=False))
            locked_id_set = {work_id for work_id in locked_result.scalars().all() if work_id is not None}
            locked_ids = [work_id for work_id in candidate_ids if work_id in locked_id_set]
        else:
            locked_ids = candidate_ids
        if not locked_ids:
            return 0, 0, 0

        event_result = await db.execute(
            select(SessionReplyStreamEvent.id)
            .join(SessionReplyWorkItem, SessionReplyWorkItem.id == SessionReplyStreamEvent.work_id)
            .where(SessionReplyStreamEvent.work_id.in_(locked_ids))
            .order_by(
                SessionReplyWorkItem.updated_at.asc(),
                SessionReplyWorkItem.id.asc(),
                SessionReplyStreamEvent.id.asc(),
            )
            .limit(batch_size)
            .with_for_update()
        )
        event_ids = [event_id for event_id in event_result.scalars().all() if event_id is not None]
        stream_event_count = 0
        if event_ids:
            deleted_event_result = await db.execute(delete(SessionReplyStreamEvent).where(SessionReplyStreamEvent.id.in_(event_ids)).execution_options(synchronize_session=False))
            stream_event_count = deleted_event_result.rowcount or 0

        remaining = batch_size - stream_event_count
        if remaining <= 0:
            return 0, stream_event_count, 0

        private_message_result = await db.execute(
            select(Message.id)
            .join(
                SessionReplyWorkItem,
                and_(
                    SessionReplyWorkItem.id == Message.work_id,
                    SessionReplyWorkItem.uid == Message.uid,
                    SessionReplyWorkItem.session_id == Message.session_id,
                    SessionReplyWorkItem.profile_id == Message.profile_id,
                ),
            )
            .where(
                SessionReplyWorkItem.id.in_(locked_ids),
                Message.work_id.is_not(None),
            )
            .order_by(
                SessionReplyWorkItem.updated_at.asc(),
                SessionReplyWorkItem.id.asc(),
                Message.id.asc(),
            )
            .limit(remaining)
            .with_for_update()
        )
        private_message_ids = [message_id for message_id in private_message_result.scalars().all() if message_id is not None]
        private_message_count = 0
        if private_message_ids:
            deleted_message_result = await db.execute(
                delete(Message)
                .where(
                    Message.id.in_(private_message_ids),
                    Message.work_id.is_not(None),
                )
                .execution_options(synchronize_session=False)
            )
            private_message_count = deleted_message_result.rowcount or 0

        remaining -= private_message_count
        if remaining <= 0:
            return 0, stream_event_count, private_message_count

        work_result = await db.execute(
            select(SessionReplyWorkItem.id)
            .where(
                SessionReplyWorkItem.id.in_(locked_ids),
                ~exists(select(1).select_from(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id == SessionReplyWorkItem.id)),
                ~exists(
                    select(1)
                    .select_from(Message)
                    .where(
                        Message.work_id == SessionReplyWorkItem.id,
                        Message.uid == SessionReplyWorkItem.uid,
                        Message.session_id == SessionReplyWorkItem.session_id,
                        Message.profile_id == SessionReplyWorkItem.profile_id,
                    )
                ),
            )
            .order_by(SessionReplyWorkItem.updated_at.asc(), SessionReplyWorkItem.id.asc())
            .limit(remaining)
            .with_for_update()
        )
        work_ids = [work_id for work_id in work_result.scalars().all() if work_id is not None]
        if not work_ids:
            return 0, stream_event_count, private_message_count

        deleted_work_result = await db.execute(delete(SessionReplyWorkItem).where(SessionReplyWorkItem.id.in_(work_ids)).execution_options(synchronize_session=False))
        return deleted_work_result.rowcount or 0, stream_event_count, private_message_count

    async def _cleanup_orphan_rows(
        self,
        db: AsyncSession,
        *,
        model: Any,
        primary_key: Any,
        conditions: list[Any],
        limit: int,
    ) -> int:
        # 按条件限量删除关联已释放的数据行。
        orphan_result = await db.execute(select(primary_key).where(*conditions).order_by(primary_key).limit(limit).with_for_update())
        orphan_ids = [value for value in orphan_result.scalars().all() if value is not None]
        if not orphan_ids:
            return 0

        deleted_result = await db.execute(delete(model).where(primary_key.in_(orphan_ids), *conditions).execution_options(synchronize_session=False))
        return deleted_result.rowcount or 0

    async def cleanup_terminal_items(
        self,
        db: AsyncSession,
        *,
        retention_limit: int = SESSION_REPLY_WORK_RETENTION_LIMIT,
        batch_size: int = SESSION_REPLY_CLEANUP_BATCH_SIZE,
    ) -> SessionReplyCleanupResult:
        # 按总批量预算清理已结束历史及关联已释放的数据，提交更新并返回各类数量。
        if batch_size <= 0:
            return SessionReplyCleanupResult()

        try:
            work_item_count, stream_event_count, private_message_count = await self._cleanup_excess_work(
                db,
                retention_limit=retention_limit,
                batch_size=batch_size,
            )
            remaining = max(0, batch_size - work_item_count - stream_event_count - private_message_count)
            sequence_count = 0
            checkpoint_message_count = 0
            checkpoint_count = 0

            if remaining > 0:
                deleted = await self._cleanup_orphan_rows(
                    db,
                    model=SessionReplyStreamEvent,
                    primary_key=SessionReplyStreamEvent.id,
                    conditions=[~exists(select(1).select_from(SessionReplyWorkItem).where(SessionReplyWorkItem.id == SessionReplyStreamEvent.work_id))],
                    limit=remaining,
                )
                stream_event_count += deleted
                remaining -= deleted

            if remaining > 0:
                deleted = await self._cleanup_orphan_rows(
                    db,
                    model=SessionReplySequence,
                    primary_key=SessionReplySequence.session_id,
                    conditions=[
                        ~exists(select(1).select_from(ChatSession).where(ChatSession.session_id == SessionReplySequence.session_id)),
                        ~exists(select(1).select_from(SessionReplyWorkItem).where(SessionReplyWorkItem.session_id == SessionReplySequence.session_id)),
                    ],
                    limit=remaining,
                )
                sequence_count += deleted
                remaining -= deleted

            if remaining > 0:
                checkpoint_count = await self.release_completed_checkpoints(db, batch_size=remaining)
                remaining -= checkpoint_count

            if remaining > 0:
                checkpoint_message_count = await session_reply_checkpoint_message_crud.cleanup_unreferenced(db, limit=remaining)
                remaining -= checkpoint_message_count

            await db.commit()
        except BaseException:
            await db.rollback()
            raise

        return SessionReplyCleanupResult(
            work_items=work_item_count,
            stream_events=stream_event_count,
            private_messages=private_message_count,
            sequences=sequence_count,
            checkpoint_messages=checkpoint_message_count,
            checkpoints=checkpoint_count,
        )
