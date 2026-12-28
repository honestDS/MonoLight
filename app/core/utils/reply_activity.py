"""
统一定义回复活动阶段，接入按回复绑定的通知回调，并结合工作状态与等待情况构建带顺序和版本的阶段快照。
"""

from collections.abc import Awaitable, Callable
from datetime import datetime
from enum import StrEnum
from typing import Any

from app.core.constants import SESSION_REPLY_ACTIVITY_EVENT
from app.models.session_reply_work_item import SessionReplyWorkStatus, SessionReplyWorkType


class ReplyPhase(StrEnum):
    THINKING = "thinking"
    TOOLS = "tools"
    SUBAGENTS = "subagents"
    CONTEXT_SUMMARY = "context_summary"
    COMPLETED = "completed"


ReplyActivityCallback = Callable[[dict[str, Any]], Awaitable[None]]
ReplyPhaseNotifier = Callable[[ReplyPhase], Awaitable[None]]


def create_reply_phase_notifier(
    callback: ReplyActivityCallback | None,
) -> ReplyPhaseNotifier:
    """业务只声明阶段，原发送回调负责事件交付。"""

    async def _notify_phase(phase: ReplyPhase) -> None:
        """将声明的回复阶段转换为事件并交给已绑定的回调。"""

        if callback is None:
            return
        await callback({"type": SESSION_REPLY_ACTIVITY_EVENT, "phase": phase.value})

    return _notify_phase


def resolve_reply_event_phase(
    event_type: str | None,
    phase: str | None,
) -> str | None:
    """从回复活动或上下文总结事件中提取当前阶段。"""

    if event_type == SESSION_REPLY_ACTIVITY_EVENT:
        return phase
    if event_type == "context_summary_start":
        return ReplyPhase.CONTEXT_SUMMARY.value
    if event_type == "context_summary_end":
        return ReplyPhase.THINKING.value
    return None


def resolve_reply_work_phase(
    *,
    status: SessionReplyWorkStatus,
    work_type: SessionReplyWorkType,
    event_phase: str | None,
    has_other_backend_wait: bool,
    has_child_waits: bool,
    all_children_waiting_confirmation: bool,
) -> str | None:
    """结合工作状态、执行类型和后台及子代理等待情况确定展示阶段。"""

    if status == SessionReplyWorkStatus.READY_FOR_LLM:
        return ReplyPhase.THINKING.value
    if status == SessionReplyWorkStatus.RUNNING and event_phase:
        return event_phase
    if status == SessionReplyWorkStatus.RUNNING and work_type == SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION:
        return ReplyPhase.TOOLS.value
    if status == SessionReplyWorkStatus.RUNNING:
        return ReplyPhase.THINKING.value
    if status != SessionReplyWorkStatus.WAITING_EXTERNAL_WORK:
        return None
    if has_other_backend_wait or not has_child_waits:
        return ReplyPhase.TOOLS.value
    if all_children_waiting_confirmation:
        return None
    return ReplyPhase.SUBAGENTS.value


def build_reply_activity(
    *,
    phase: str | None,
    work_id: int,
    work_sequence_no: int,
    event_sequence_no: int,
    updated_at: datetime,
) -> dict[str, Any]:
    """组装阶段、工作顺序、事件顺序与更新时间对应的活动快照。"""

    return {
        "phase": phase,
        "work_id": work_id,
        "work_sequence_no": work_sequence_no,
        "event_sequence_no": event_sequence_no,
        "revision": updated_at.replace(tzinfo=None).isoformat(timespec="microseconds"),
    }
