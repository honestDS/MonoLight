"""回复事件职责涵盖回复事件的顺序持久化、恢复边界查询与会话活动阶段读取。
事件分发由上层承接，模块提供事件记录访问与活动阶段快照构建。
"""

from typing import Any

from sqlalchemy import func, insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import SESSION_REPLY_NON_OUTPUT_EVENTS
from app.core.crud.session import activity_query
from app.core.crud.session.activity_query import context_summary_running_expression as context_summary_running_expression
from app.core.utils.reply_activity import build_reply_activity
from app.core.utils.time import get_local_time
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.providers.database import ensure_sqlite_outer_transaction


class CRUDSessionReplyStreamEvent:
    async def publish_batch(
        self,
        db: AsyncSession,
        *,
        work_id: int,
        events: list[dict[str, Any]],
        commit: bool = True,
    ) -> None:
        # 校验递增事件序号，批量写入并按参数提交
        if not events:
            return

        created_at = get_local_time()
        mappings = []
        previous_sequence_no = 0
        for item in events:
            sequence_no = item["event_sequence_no"]
            if not isinstance(sequence_no, int) or isinstance(sequence_no, bool) or sequence_no <= previous_sequence_no:
                raise ValueError("session_reply_stream_event_batch_sequence_no_invalid")
            mappings.append({"work_id": work_id, "sequence_no": sequence_no, "event": item, "created_at": created_at})
            previous_sequence_no = sequence_no

        await db.execute(insert(SessionReplyStreamEvent), mappings)
        if commit:
            await db.commit()

    async def publish(
        self,
        db: AsyncSession,
        *,
        work_id: int,
        sequence_no: int,
        event: dict[str, Any],
        commit: bool = True,
    ) -> tuple[SessionReplyStreamEvent, bool]:
        # 按工作及序号去重写入，返回记录与新增标记并按参数提交
        item = SessionReplyStreamEvent(work_id=work_id, sequence_no=sequence_no, event=event)
        await ensure_sqlite_outer_transaction(db)
        try:
            async with db.begin_nested():
                db.add(item)
                await db.flush()
        except IntegrityError:
            existing = await db.execute(
                select(SessionReplyStreamEvent)
                .where(
                    SessionReplyStreamEvent.work_id == work_id,
                    SessionReplyStreamEvent.sequence_no == sequence_no,
                )
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            item = existing.scalars().first()
            if item is None:
                raise
            created = False
        else:
            created = True
        if commit:
            await db.commit()
        return item, created

    async def get_latest_sequence(self, db: AsyncSession, *, work_id: int) -> int:
        # 读取工作最大事件序号
        result = await db.execute(select(func.max(SessionReplyStreamEvent.sequence_no)).where(SessionReplyStreamEvent.work_id == work_id))
        return int(result.scalar() or 0)

    async def get_reply_activities_for_sessions(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_ids: list[str],
        is_admin: bool = False,
    ) -> dict[str, dict[str, Any]]:
        # 按用户或管理员范围读取回复活动原始字段并构建阶段快照
        if not session_ids:
            return {}

        reply_activity_fields = await activity_query.query_reply_activity_fields(
            db,
            session_ids=session_ids,
            uid=uid,
            is_admin=is_admin,
        )

        activities: dict[str, dict[str, Any]] = {}
        for session_id, fields in reply_activity_fields.items():
            activities[session_id] = build_reply_activity(
                phase=fields["reply_phase"],
                work_id=fields["reply_work_id"],
                work_sequence_no=fields["reply_work_sequence_no"],
                event_sequence_no=fields["reply_event_sequence_no"],
                updated_at=fields["reply_revision_at"],
            )
        return activities

    async def get_latest_resume_boundary_sequence(self, db: AsyncSession, *, work_id: int, history_message_id: int) -> int:
        # 读取历史消息范围内最近轮次结束序号
        result = await db.execute(
            select(func.max(SessionReplyStreamEvent.sequence_no)).where(
                SessionReplyStreamEvent.work_id == work_id,
                SessionReplyStreamEvent.event["type"].as_string() == "turn_end",
                SessionReplyStreamEvent.event["message_id"].as_integer() <= history_message_id,
            )
        )
        return int(result.scalar() or 0)

    async def has_unseen_persisted_turn(self, db: AsyncSession, *, work_id: int, history_message_id: int) -> bool:
        # 读取指定历史消息位置之后的持久化轮次标记
        result = await db.execute(
            select(SessionReplyStreamEvent.id)
            .where(
                SessionReplyStreamEvent.work_id == work_id,
                SessionReplyStreamEvent.event["type"].as_string() == "turn_end",
                SessionReplyStreamEvent.event["message_id"].as_integer() > history_message_id,
            )
            .limit(1)
        )
        return result.scalar() is not None

    async def has_events(self, db: AsyncSession, *, work_id: int) -> bool:
        # 读取工作输出类事件的存在标记
        result = await db.execute(
            select(SessionReplyStreamEvent.id)
            .where(
                SessionReplyStreamEvent.work_id == work_id,
                func.coalesce(SessionReplyStreamEvent.event["type"].as_string(), "").not_in(SESSION_REPLY_NON_OUTPUT_EVENTS),
            )
            .limit(1)
        )
        return result.scalar() is not None

    async def list_after_sequence(
        self,
        db: AsyncSession,
        *,
        work_id: int,
        after_sequence_no: int,
        limit: int = 100,
    ) -> list[SessionReplyStreamEvent]:
        # 按递增序号分页读取工作后续事件
        result = await db.execute(
            select(SessionReplyStreamEvent)
            .where(
                SessionReplyStreamEvent.work_id == work_id,
                SessionReplyStreamEvent.sequence_no > after_sequence_no,
            )
            .order_by(SessionReplyStreamEvent.sequence_no)
            .limit(limit)
        )
        return list(result.scalars().all())


session_reply_stream_event_crud = CRUDSessionReplyStreamEvent()
