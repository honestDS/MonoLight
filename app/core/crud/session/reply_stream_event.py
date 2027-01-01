"""回复事件职责涵盖回复事件的顺序持久化、恢复边界查询与会话活动阶段读取。
事件分发由上层承接，模块提供事件记录访问与活动阶段快照构建。
"""

from typing import Any

from sqlalchemy import and_, case, exists, func, insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import SESSION_REPLY_ACTIVITY_EVENTS, SESSION_REPLY_NON_OUTPUT_EVENTS
from app.core.utils.reply_activity import build_reply_activity, resolve_reply_event_phase, resolve_reply_work_phase
from app.core.utils.time import get_local_time
from app.models.session import ChatSession
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from app.models.subagent import SubagentWork
from app.providers.database import ensure_sqlite_outer_transaction


def _child_work_id(slot: Any) -> int | None:
    # 读取有效的子工作编号
    if not isinstance(slot, dict):
        return None
    child_work_id = slot.get("child_work_id")
    if not isinstance(child_work_id, int) or isinstance(child_work_id, bool) or child_work_id <= 0:
        return None
    return child_work_id


def context_summary_running_expression():
    # 构建会话主回复当前序号上的上下文总结数据库表达式
    latest_summary_type = (
        select(SessionReplyStreamEvent.event["type"].as_string())
        .where(
            SessionReplyStreamEvent.work_id == SessionReplyWorkItem.id,
            SessionReplyStreamEvent.event["type"].as_string().in_(["context_summary_start", "context_summary_end"]),
            SessionReplyStreamEvent.event["work_sequence_no"].as_integer() == SessionReplyWorkItem.sequence_no,
        )
        .order_by(SessionReplyStreamEvent.sequence_no.desc())
        .limit(1)
        .correlate(SessionReplyWorkItem)
        .scalar_subquery()
    )
    return exists(
        select(SessionReplyWorkItem.id)
        .where(
            SessionReplyWorkItem.session_id == ChatSession.session_id,
            SessionReplyWorkItem.uid == ChatSession.uid,
            SessionReplyWorkItem.status == SessionReplyWorkStatus.RUNNING,
            SessionReplyWorkItem.work_type.in_(
                [
                    SessionReplyWorkType.FOREGROUND_REPLY,
                    SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                ]
            ),
            latest_summary_type == "context_summary_start",
        )
        .correlate(ChatSession)
    ).label("is_context_summarizing")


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
        # 按用户或管理员范围选取各会话优先前台工作，结合当前序号事件与工具、子代理等待状态构建阶段快照
        if not session_ids:
            return {}

        latest_event_id = (
            select(SessionReplyStreamEvent.id)
            .where(
                SessionReplyStreamEvent.work_id == SessionReplyWorkItem.id,
                SessionReplyStreamEvent.event["type"].as_string().in_(SESSION_REPLY_ACTIVITY_EVENTS),
                SessionReplyStreamEvent.event["work_sequence_no"].as_integer() == SessionReplyWorkItem.sequence_no,
            )
            .order_by(SessionReplyStreamEvent.sequence_no.desc())
            .limit(1)
            .correlate(SessionReplyWorkItem)
            .scalar_subquery()
        )
        statement = (
            select(
                SessionReplyWorkItem.session_id.label("session_id"),
                func.max(SessionReplyWorkItem.updated_at).label("revision_at"),
                func.coalesce(
                    func.max(
                        case(
                            (
                                SessionReplyWorkItem.status == SessionReplyWorkStatus.RUNNING,
                                SessionReplyWorkItem.sequence_no,
                            )
                        )
                    ),
                    func.max(
                        case(
                            (
                                SessionReplyWorkItem.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
                                SessionReplyWorkItem.sequence_no,
                            )
                        )
                    ),
                    func.max(
                        case(
                            (
                                SessionReplyWorkItem.status == SessionReplyWorkStatus.READY_FOR_LLM,
                                SessionReplyWorkItem.sequence_no,
                            )
                        )
                    ),
                    func.max(SessionReplyWorkItem.sequence_no),
                ).label("sequence_no"),
            )
            .select_from(SessionReplyWorkItem)
            .join(
                ChatSession,
                and_(
                    ChatSession.session_id == SessionReplyWorkItem.session_id,
                    ChatSession.uid == SessionReplyWorkItem.uid,
                ),
            )
            .where(
                ChatSession.session_id.in_(session_ids),
                SessionReplyWorkItem.subagent_id.is_(None),
                SessionReplyWorkItem.work_type.in_(
                    (
                        SessionReplyWorkType.FOREGROUND_REPLY,
                        SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                    )
                ),
                func.coalesce(SessionReplyWorkItem.execution_state["work_category"].as_string(), "foreground") == "foreground",
            )
            .group_by(SessionReplyWorkItem.session_id)
        )
        if not is_admin:
            statement = statement.where(ChatSession.uid == uid)

        grouped_works = statement.subquery()
        result = await db.execute(
            select(
                SessionReplyWorkItem.session_id.label("session_id"),
                SessionReplyWorkItem.id.label("work_id"),
                SessionReplyWorkItem.sequence_no.label("work_sequence_no"),
                SessionReplyWorkItem.status.label("status"),
                SessionReplyWorkItem.work_type.label("work_type"),
                SessionReplyWorkItem.execution_state["pending_tools"].label("pending_tools"),
                SessionReplyWorkItem.execution_state["terminal_watch_waits"].label("terminal_watch_waits"),
                SessionReplyWorkItem.execution_state["child_work_waits"].label("child_work_waits"),
                SessionReplyStreamEvent.sequence_no.label("event_sequence_no"),
                SessionReplyStreamEvent.event["type"].as_string().label("event_type"),
                SessionReplyStreamEvent.event["phase"].as_string().label("event_phase"),
                grouped_works.c.revision_at,
            )
            .select_from(grouped_works)
            .join(
                SessionReplyWorkItem,
                and_(
                    SessionReplyWorkItem.session_id == grouped_works.c.session_id,
                    SessionReplyWorkItem.sequence_no == grouped_works.c.sequence_no,
                ),
            )
            .outerjoin(SessionReplyStreamEvent, SessionReplyStreamEvent.id == latest_event_id)
        )
        rows = result.mappings().all()

        child_work_ids: set[int] = set()
        for row in rows:
            if row["status"] != SessionReplyWorkStatus.WAITING_EXTERNAL_WORK:
                continue
            child_work_waits = row["child_work_waits"]
            if not isinstance(child_work_waits, list) or not child_work_waits:
                continue
            for slot in child_work_waits:
                child_work_id = _child_work_id(slot)
                if child_work_id is None:
                    continue
                child_work_ids.add(child_work_id)

        waiting_confirmation_ids: set[int] = set()
        if child_work_ids:
            child_result = await db.execute(
                select(SubagentWork.child_work_id).where(
                    SubagentWork.child_work_id.in_(child_work_ids),
                    SubagentWork.waiting_confirmation.is_(True),
                )
            )
            waiting_confirmation_ids = set(child_result.scalars().all())

        activities: dict[str, dict[str, Any]] = {}
        for row in rows:
            status = row["status"]
            work_type = row["work_type"]
            pending_tools = row["pending_tools"]
            terminal_watch_waits = row["terminal_watch_waits"]
            child_work_waits = row["child_work_waits"]
            if not isinstance(pending_tools, list):
                pending_tools = []
            if not isinstance(terminal_watch_waits, list):
                terminal_watch_waits = []
            if not isinstance(child_work_waits, list):
                child_work_waits = []

            has_other_backend_wait = bool(pending_tools) or bool(terminal_watch_waits)
            has_child_waits = bool(child_work_waits)
            all_children_waiting_confirmation = has_child_waits
            for slot in child_work_waits:
                if _child_work_id(slot) not in waiting_confirmation_ids:
                    all_children_waiting_confirmation = False
                    break

            event_phase = resolve_reply_event_phase(row["event_type"], row["event_phase"])
            phase = resolve_reply_work_phase(
                status=status,
                work_type=work_type,
                event_phase=event_phase,
                has_other_backend_wait=has_other_backend_wait,
                has_child_waits=has_child_waits,
                all_children_waiting_confirmation=all_children_waiting_confirmation,
            )

            activities[row["session_id"]] = build_reply_activity(
                phase=phase,
                work_id=row["work_id"],
                work_sequence_no=row["work_sequence_no"],
                event_sequence_no=row["event_sequence_no"] or 0,
                updated_at=row["revision_at"],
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
