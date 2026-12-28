"""
汇总会话或独立工作中的终端观察任务，构建包含运行进度与待回传结果的模型快照，并提供关联和用量统计入口。
"""

import copy
import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.session.terminal_watch import terminal_watch_reply_crud
from app.core.prompts import TERMINAL_WATCH_STATE_INSTRUCTION_PROMPT
from app.core.utils.tokenizer import estimate_tokens
from app.models.message import InternalMessage, MessageRole

__all__ = [
    "append_terminal_watch_snapshot",
    "load_current_terminal_watch_snapshot",
    "measure_terminal_watch_snapshot_tokens",
    "strip_terminal_watch_snapshots",
]


_ACTIVE_STATUSES = {"pending", "running"}
_PENDING_RESULT_STATUSES = {"succeeded", "failed"}
_PENDING_REPLY_STATUSES = {"pending", "running"}


def _is_positive_int(value: Any) -> bool:
    """判断值是否为可用的正整数编号。"""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _enum_value(value: Any) -> Any:
    """取得枚举值或原始字段值。"""
    return getattr(value, "value", value)


def _created_at_value(value: Any) -> str | None:
    """将任务创建时间整理为快照文本。"""
    value = _enum_value(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, str):
        return value
    return None


def _latest_task(row: Mapping[str, Any]) -> dict[str, Any]:
    """提取最近观察任务的调用、结果与时间信息。"""
    arguments = row.get("arguments")
    return {
        "task_id": row.get("id"),
        "tool_call_id": row.get("tool_call_id"),
        "arguments": dict(arguments),
        "status": _enum_value(row.get("status")),
        "event": _enum_value(row.get("event")),
        "reply_status": _enum_value(row.get("reply_status")),
        "created_at": _created_at_value(row.get("created_at")),
        "matched": _enum_value(row.get("event")) == "output_contains",
    }


def _new_terminal_state(terminal_session_id: str) -> dict[str, Any]:
    """初始化单个终端的观察次数和运行状态快照。"""
    return {
        "terminal_session_id": terminal_session_id,
        "manual_call_count": 0,
        "automatic_observation_count": 0,
        "manual_condition_counts": {},
        "manual_event_counts": {},
        "automatic_event_counts": {},
        "active_task_ids": [],
        "pending_result_task_ids": [],
        "latest_manual": None,
        "latest_automatic": None,
        "status": None,
        "command": None,
        "working_directory": None,
        "next_output_offset": None,
        "request_context": [],
        "purpose": None,
    }


def _increment(mapping: dict[str, int], value: Any) -> None:
    """累加指定观察条件或事件的次数。"""
    value = _enum_value(value)
    if isinstance(value, str) and value:
        mapping[value] = mapping.get(value, 0) + 1


def _append_task_id(task_ids: list[int], task_id: Any) -> None:
    """按出现顺序收集有效任务编号。"""
    if _is_positive_int(task_id) and task_id not in task_ids:
        task_ids.append(task_id)


async def load_current_terminal_watch_snapshot(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    message_work_id: int | None = None,
) -> dict[str, Any] | None:
    """按用户、会话和工作归属汇总终端观察任务及当前终端信息。"""
    if not isinstance(db, AsyncSession):
        return None
    if not _is_positive_int(profile_id):
        return None

    try:
        rows = await terminal_watch_reply_crud.list_watch_states(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            message_work_id=message_work_id,
        )
    except OperationalError as exc:
        error_message = str(exc).lower()
        if "no such table: background_task" in error_message or "no such table: terminal_session" in error_message:
            return None
        raise
    if not rows:
        return None

    terminals: dict[str, dict[str, Any]] = {}
    manual_call_count = 0
    automatic_observation_count = 0
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        arguments = row.get("arguments")
        if not isinstance(arguments, Mapping):
            continue
        terminal_session_id = arguments.get("terminal_session_id")
        if not isinstance(terminal_session_id, str) or not terminal_session_id.strip():
            continue

        state = terminals.setdefault(terminal_session_id, _new_terminal_state(terminal_session_id))
        for field in ("command", "working_directory", "next_output_offset"):
            value = row.get(field)
            if value is not None:
                state[field] = value
        terminal_status = row.get("terminal_status")
        if terminal_status is not None:
            state["status"] = _enum_value(terminal_status)
        request_context = row.get("request_context")
        if isinstance(request_context, list) and request_context:
            state["request_context"] = request_context
        purpose = row.get("purpose")
        if purpose:
            state["purpose"] = purpose

        automatic = row.get("auto_terminal_watch") is True
        task_id = row.get("id")
        event = row.get("event")
        status = _enum_value(row.get("status"))
        reply_status = _enum_value(row.get("reply_status"))

        if automatic:
            automatic_observation_count += 1
            state["automatic_observation_count"] += 1
            _increment(state["automatic_event_counts"], event)
            state["latest_automatic"] = _latest_task(row)
        else:
            manual_call_count += 1
            state["manual_call_count"] += 1
            _increment(state["manual_condition_counts"], arguments.get("condition"))
            _increment(state["manual_event_counts"], event)
            state["latest_manual"] = _latest_task(row)

        if status in _ACTIVE_STATUSES:
            _append_task_id(state["active_task_ids"], task_id)
        if status in _PENDING_RESULT_STATUSES and row.get("auto_reply") is True and reply_status in _PENDING_REPLY_STATUSES:
            _append_task_id(state["pending_result_task_ids"], task_id)

    if not terminals:
        return None

    return {
        "type": "terminal_watch_state",
        "instruction": TERMINAL_WATCH_STATE_INSTRUCTION_PROMPT,
        "manual_call_count": manual_call_count,
        "automatic_observation_count": automatic_observation_count,
        "terminals": list(terminals.values()),
    }


def strip_terminal_watch_snapshots(messages: list[InternalMessage]) -> list[InternalMessage]:
    """复制消息并清除其中的终端观察快照。"""
    stripped: list[InternalMessage] = []
    for message in messages:
        stripped_message = message.model_copy(deep=True)
        stripped_message.current_terminal_watch = None
        stripped.append(stripped_message)
    return stripped


def append_terminal_watch_snapshot(
    messages: list[InternalMessage],
    snapshot: dict[str, Any] | None,
) -> list[InternalMessage]:
    """将当前观察快照关联到最新工具结果或摘要消息。"""
    updated = strip_terminal_watch_snapshots(messages)
    if snapshot is None:
        return updated

    target = None
    for message in reversed(updated):
        if message.role != MessageRole.TOOL:
            continue
        target = message
        break
    if target is None:
        for message in updated:
            if message.conversation_summary is not None:
                target = message
                break
    if target is None:
        return updated

    target.current_terminal_watch = copy.deepcopy(snapshot)
    return updated


def measure_terminal_watch_snapshot_tokens(snapshot: dict[str, Any] | None) -> int:
    """估算终端观察快照作为模型输入时的 Token 用量。"""
    if snapshot is None:
        return 0
    serialized = json.dumps(
        {"current_terminal_watch": snapshot},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return estimate_tokens(serialized)
