"""
提供会话活动摘要与回复阶段的只读查询。
模块按会话归属聚合回复工作、后台任务、完成结果和实时阶段，并返回原始时间与枚举值。
"""

from typing import Any

from sqlalchemy import and_, case, exists, func, or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import SESSION_REPLY_ACTIVITY_EVENTS
from app.core.utils.reply_activity import resolve_reply_event_phase, resolve_reply_work_phase
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.session import ChatSession
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import SESSION_REPLY_ACTIVE_STATUSES, SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from app.models.subagent import SubagentWork


def context_summary_running_expression():
    """构建会话主回复当前序号上的上下文总结数据库表达式。"""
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


def _child_work_id(slot: Any) -> int | None:
    """读取等待槽中的合法正整数子工作编号。"""
    if not isinstance(slot, dict):
        return None
    child_work_id = slot.get("child_work_id")
    if not isinstance(child_work_id, int) or isinstance(child_work_id, bool) or child_work_id <= 0:
        return None
    return child_work_id


def _normalize_wait_values(value: Any) -> list[Any]:
    """将执行状态中的等待字段规范为列表供阶段判定使用。"""
    if not isinstance(value, list):
        return []
    return value


async def _load_waiting_confirmation_ids(db: AsyncSession, child_work_ids: set[int]) -> set[int]:
    """读取正在等待确认的合法子工作编号集合。"""
    if not child_work_ids:
        return set()
    result = await db.execute(
        select(SubagentWork.child_work_id).where(
            SubagentWork.child_work_id.in_(child_work_ids),
            SubagentWork.waiting_confirmation.is_(True),
        )
    )
    return set(result.scalars().all())


def _all_children_waiting_confirmation(child_work_waits: list[Any], waiting_confirmation_ids: set[int]) -> bool:
    """判定等待列表中的每个合法子工作是否都处于确认等待状态。"""
    all_waiting = bool(child_work_waits)
    for slot in child_work_waits:
        if _child_work_id(slot) not in waiting_confirmation_ids:
            all_waiting = False
            break
    return all_waiting


async def query_reply_activity_fields(
    db: AsyncSession,
    *,
    session_ids: list[str],
    uid: str | None = None,
    is_admin: bool = False,
) -> dict[str, dict[str, Any]]:
    """按会话可见范围读取回复阶段及原始工作、事件顺序和版本字段。"""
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
        child_work_waits = _normalize_wait_values(row["child_work_waits"])
        for slot in child_work_waits:
            child_work_id = _child_work_id(slot)
            if child_work_id is None:
                continue
            child_work_ids.add(child_work_id)

    waiting_confirmation_ids = await _load_waiting_confirmation_ids(db, child_work_ids)

    activities: dict[str, dict[str, Any]] = {}
    for row in rows:
        pending_tools = _normalize_wait_values(row["pending_tools"])
        terminal_watch_waits = _normalize_wait_values(row["terminal_watch_waits"])
        child_work_waits = _normalize_wait_values(row["child_work_waits"])
        has_other_backend_wait = bool(pending_tools) or bool(terminal_watch_waits)
        has_child_waits = bool(child_work_waits)
        all_children_waiting_confirmation = _all_children_waiting_confirmation(child_work_waits, waiting_confirmation_ids)
        event_phase = resolve_reply_event_phase(row["event_type"], row["event_phase"])
        phase = resolve_reply_work_phase(
            status=row["status"],
            work_type=row["work_type"],
            event_phase=event_phase,
            has_other_backend_wait=has_other_backend_wait,
            has_child_waits=has_child_waits,
            all_children_waiting_confirmation=all_children_waiting_confirmation,
        )
        activities[row["session_id"]] = {
            "reply_work_id": row["work_id"],
            "reply_work_sequence_no": row["work_sequence_no"],
            "reply_event_sequence_no": row["event_sequence_no"] or 0,
            "reply_phase": phase,
            "reply_revision_at": row["revision_at"],
        }
    return activities


async def query_session_activity_summaries(
    db: AsyncSession,
    *,
    session_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """读取指定会话的活动摘要字段并合并回复阶段计算结果。"""
    if not session_ids:
        return {}

    active_reply_work = select(1).where(
        SessionReplyWorkItem.session_id == ChatSession.session_id,
        SessionReplyWorkItem.uid == ChatSession.uid,
        SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
    )
    is_loading = exists(active_reply_work).label("is_loading")
    is_reply_running = exists(
        active_reply_work.where(
            SessionReplyWorkItem.work_type.in_(
                [
                    SessionReplyWorkType.FOREGROUND_REPLY,
                    SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                ]
            )
        )
    ).label("is_reply_running")
    active_background_task = select(1).where(
        BackgroundTask.session_id == ChatSession.session_id,
        BackgroundTask.uid == ChatSession.uid,
        or_(
            BackgroundTask.status.in_((BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING)),
            and_(
                BackgroundTask.auto_reply.is_(True),
                BackgroundTask.reply_status.in_((BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING)),
                BackgroundTask.status != BackgroundTaskStatus.CANCELLED,
            ),
        ),
    )
    is_running = or_(exists(active_reply_work), exists(active_background_task)).label("is_running")
    completed_work = SessionReplyWorkItem.__table__.alias("completed_work")
    completed_work_id = (
        select(SessionReplyWorkItem.id)
        .where(
            SessionReplyWorkItem.session_id == ChatSession.session_id,
            SessionReplyWorkItem.uid == ChatSession.uid,
            SessionReplyWorkItem.status.in_((SessionReplyWorkStatus.SUCCEEDED, SessionReplyWorkStatus.FAILED)),
            SessionReplyWorkItem.result_message_id.is_not(None),
        )
        .order_by(SessionReplyWorkItem.result_message_id.desc(), SessionReplyWorkItem.id.desc())
        .limit(1)
        .correlate(ChatSession)
        .scalar_subquery()
    )
    completed_message_id = completed_work.c.result_message_id.label("completed_message_id")
    completed_status = completed_work.c.status.label("completed_status")
    statement = (
        select(
            ChatSession.session_id,
            ChatSession.uid,
            is_loading,
            is_reply_running,
            context_summary_running_expression(),
            is_running,
            completed_message_id,
            completed_status,
        )
        .select_from(ChatSession)
        .outerjoin(completed_work, completed_work.c.id == completed_work_id)
        .where(ChatSession.session_id.in_(session_ids))
    )
    result = await db.execute(statement)
    rows = result.mappings().all()

    activities: dict[str, dict[str, Any]] = {}
    for row in rows:
        activities[row["session_id"]] = {
            "is_loading": row["is_loading"],
            "is_reply_running": row["is_reply_running"],
            "is_context_summarizing": row["is_context_summarizing"],
            "is_running": row["is_running"],
            "completed_message_id": row["completed_message_id"],
            "completed_status": row["completed_status"],
            "reply_work_id": None,
            "reply_work_sequence_no": None,
            "reply_event_sequence_no": 0,
            "reply_phase": None,
            "reply_revision_at": None,
        }

    reply_activities = await query_reply_activity_fields(
        db,
        session_ids=session_ids,
        is_admin=True,
    )
    for session_id, reply_activity in reply_activities.items():
        if session_id not in activities:
            continue
        activities[session_id].update(reply_activity)
    return activities
