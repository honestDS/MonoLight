"""
提供子代理通知身份、检查点消息、父工作唤醒和回执校验公共支持。
"""

import hashlib
import json
from copy import deepcopy
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import AGENT_WORK_TOOL_NAME, ERR_SUBAGENT_CONTEXT_INVALID, GOAL_EXECUTION_PHASE_RUNNING
from app.core.crud.audit.audit import audit_crud
from app.core.crud.session.event import session_event_crud
from app.core.crud.session.external_work import external_work_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud as reply_work_crud
from app.core.exceptions import ParameterException
from app.core.prompts import EXTERNAL_WORK_RESUME_INSTRUCTION_PROMPT
from app.models.message import InternalMessage, Message, MessageRole, MessageType
from app.models.session_reply_work_item import SessionReplyWorkItem

__all__ = ["build_subagent_notification_key"]


def _is_positive_int(value: Any) -> bool:
    """判断工作或消息标识是否为正整数。"""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def build_subagent_notification_key(work: SessionReplyWorkItem, kind: str, source: str | int) -> str:
    """按父工作业务身份、通知类别和来源生成重复通知识别键。"""
    payload = json.dumps(
        [kind, work.uid, work.session_id, work.profile_id, work.dedupe_key, work.created_at.replace(tzinfo=None).isoformat(timespec="microseconds"), source],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _invalid_context() -> None:
    """触发子代理上下文校验提示，交由调用方处理。"""
    raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)


def _parse_checkpoint_messages(value: Any) -> list[InternalMessage]:
    """校验检查点数据并还原为内部消息列表。"""
    if not isinstance(value, list):
        _invalid_context()
    parsed: list[InternalMessage] = []
    for item in value:
        try:
            parsed.append(InternalMessage.model_validate(item))
        except (TypeError, ValueError):
            _invalid_context()
    return parsed


def _serialize_checkpoint_messages(messages: list[InternalMessage]) -> list[dict[str, Any]]:
    """将内部消息转换为检查点保存数据。"""
    return [message.model_dump(mode="json", exclude_none=True) for message in messages]


def _read_subagent_notification(
    message: Message,
    *,
    work: SessionReplyWorkItem,
    child_work_id: int,
) -> tuple[bool, bool]:
    """核对通知范围并识别指定子代理工作及通知类型。"""
    if message.uid != work.uid or message.session_id != work.session_id or message.profile_id != work.profile_id or message.role != MessageRole.USER or message.type != MessageType.SUBAGENT_RESULT:
        return False, False
    try:
        payload = json.loads(message.content or "")
    except (TypeError, ValueError):
        return False, False
    if not isinstance(payload, dict) or payload.get("source") != "subagent":
        return False, False

    if payload.get("type") in ("subagent_board_update", "subagent_result_ready"):
        return _is_positive_int(payload.get("work_id")) and payload.get("work_id") == child_work_id, True
    if payload.get("type") != "external_work_resume":
        return False, False
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict):
        return False, True
    result = results[0]
    return _is_positive_int(result.get("work_id")) and result.get("work_id") == child_work_id, True


def _has_other_child_waits(state: dict[str, Any]) -> bool:
    """判断工作是否仍持有子代理或其他工具等待。"""
    return any(isinstance(state.get(key), list) and state[key] for key in ("child_work_waits", "pending_tools", "terminal_watch_waits", "terminal_auto_watch_task_ids"))


def _has_other_external_delivery(state: dict[str, Any], checkpoint: dict[str, Any] | None) -> bool:
    """判断执行状态和检查点是否仍有其他外部结果待处理。"""
    if state.get("terminal_auto_resume") is True:
        return True
    if any(isinstance(state.get(key), list) and state[key] for key in ("external_resume_context", "completed_task_ids", "external_results", "deferred_external_results")):
        return True
    return isinstance(checkpoint, dict) and (checkpoint.get("deferred_external_results") is True or bool(checkpoint.get("external_resume_messages")))


async def _wake_waiting_parent(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
    state: dict[str, Any],
    checkpoint: dict[str, Any],
    event_dedupe_key: str,
) -> bool:
    """设置父工作恢复状态、保存检查点并发布就绪事件。"""
    state["external_resume_pending"] = True
    checkpoint["current_turn"] = 0
    checkpoint["execution_phase"] = GOAL_EXECUTION_PHASE_RUNNING
    checkpoint["turn_messages"] = []
    checkpoint["reload_history"] = True
    checkpoint.pop("reply_skipped", None)
    if not await external_work_crud.wake_waiting(
        db,
        work=work,
        execution_state=state,
        commit=False,
    ):
        return False
    await reply_work_crud.save_checkpoint(db, work.id, checkpoint)
    await session_event_crud.publish(
        db,
        dedupe_key=event_dedupe_key,
        uid=work.uid,
        session_id=work.session_id,
        event={"type": "work_ready", "session_id": work.session_id, "work_id": work.id},
        commit=False,
    )
    return True


def _build_resume_message(
    *,
    call_id: str,
    arguments: dict[str, Any],
    result: dict[str, Any],
) -> InternalMessage:
    """组装携带原工具调用与子代理结果的续接消息。"""
    return InternalMessage(
        role=MessageRole.USER,
        type=MessageType.SUBAGENT_RESULT,
        content=json.dumps(
            {
                "type": "external_work_resume",
                "source": "subagent",
                "instruction": EXTERNAL_WORK_RESUME_INSTRUCTION_PROMPT,
                "tool_call": {
                    "id": call_id,
                    "name": AGENT_WORK_TOOL_NAME,
                    "arguments": deepcopy(arguments),
                },
                "results": [deepcopy(result)],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ),
    )


async def _load_child_receipt_call_id(
    db: AsyncSession,
    *,
    parent,
    call,
    round_row,
) -> str:
    """校验原排队回执及审计执行关联并取得结果对应调用标识。"""
    message = await message_crud.get(db, call.tool_result_message_id)
    if message is None or message.id != call.tool_result_message_id or message.uid != parent.uid or message.session_id != parent.session_id or message.profile_id != parent.profile_id or message.role != MessageRole.TOOL or message.type != MessageType.TOOL_RESULT:
        _invalid_context()

    try:
        stored = InternalMessage.model_validate_json(message.content or "{}")
        payload = json.loads(stored.content or "{}")
    except (TypeError, ValueError):
        _invalid_context()

    if stored.role != MessageRole.TOOL or not isinstance(stored.tool_call_id, str) or not stored.tool_call_id.strip() or not isinstance(payload, dict):
        _invalid_context()
    if message.audit_tool_call_id is not None and message.audit_tool_call_id != stored.tool_call_id:
        _invalid_context()

    audit_record_id = message.audit_record_id
    execution_unknown = stored.tool_execution_status == "execution_unknown" and payload.get("status") == "execution_unknown" and "work_id" not in payload and "subagent_id" not in payload
    if audit_record_id is None and stored.tool_call_id != call.tool_call_id:
        _invalid_context()
    if audit_record_id is None and execution_unknown:
        return stored.tool_call_id
    if not _is_positive_int(payload.get("work_id")) or payload.get("work_id") != round_row.child_work_id or payload.get("subagent_id") != call.subagent_id:
        _invalid_context()
    if audit_record_id is None:
        return stored.tool_call_id
    if not _is_positive_int(audit_record_id):
        _invalid_context()
    binding = await audit_crud.get_execution_binding_for_tool_call(
        db,
        new_tool_call_id=call.tool_call_id,
    )
    if binding is None:
        _invalid_context()
    record, execution = binding
    if record is None or execution is None or record.id != audit_record_id or record.uid != parent.uid or record.session_id != parent.session_id or execution.audit_record_id != record.id or execution.new_tool_call_id != call.tool_call_id:
        _invalid_context()
    details = await audit_crud.list_tool_details(db, record.id)
    detail = next((item for item in details if item.id == execution.audit_tool_detail_id), None)
    if detail is None or detail.original_tool_call_id != stored.tool_call_id or detail.tool_name != AGENT_WORK_TOOL_NAME:
        _invalid_context()

    return stored.tool_call_id
