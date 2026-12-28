"""
协调子代理结果和看板进度向父工作交付，维护通知身份、工具回执与检查点关联，并按父工作状态安排复核或收尾。
"""

import hashlib
import json
from copy import deepcopy
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    AGENT_WORK_TOOL_NAME,
    ERR_SUBAGENT_CONTEXT_INVALID,
    GOAL_EXECUTION_PHASE_RUNNING,
    SUBAGENT_BOARD_NOTIFICATION_KIND,
    SUBAGENT_BOARD_READY_EVENT_KIND,
    SUBAGENT_RESULT_NOTIFICATION_KIND,
    SUBAGENT_TRANSFER_FILE_READY_EVENT_KIND,
    SUBAGENT_WORK_READY_EVENT_KIND,
)
from app.core.crud.audit.audit import audit_crud
from app.core.crud.session.event import session_event_crud
from app.core.crud.session.external_work import external_work_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud as reply_work_crud
from app.core.crud.session.subagent import subagent_crud
from app.core.exceptions import ParameterException
from app.core.prompts import EXTERNAL_WORK_RESUME_INSTRUCTION_PROMPT
from app.core.session_reply_queue.child_result import (
    build_subagent_work_result,
    get_child_snapshot,
    load_child_work,
)
from app.core.session_reply_queue.executor_common import _event_for_work
from app.core.session_reply_queue.manager import build_identified_work_response
from app.core.utils.dispatcher.save_message import save_message
from app.models.message import InternalMessage, Message, MessageRole, MessageType
from app.models.session_reply_work_item import SessionReplyWorkCategory, SessionReplyWorkItem, SessionReplyWorkStatus
from app.models.subagent import SubagentBoardPost

__all__ = [
    "acknowledge_observed_child_results",
    "complete_failed_parent_child_results",
    "supersede_child_reports",
    "resume_child_work_for_parent",
    "deliver_child_work_results",
    "build_subagent_notification_key",
]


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


def _child_delivery_key(value: Any) -> tuple[int, str, str] | None:
    """从交付记录提取子工作、子代理及调用组合标识。"""
    if not isinstance(value, dict):
        return None
    child_work_id = value.get("child_work_id")
    subagent_id = value.get("subagent_id")
    tool_call_id = value.get("tool_call_id")
    if not isinstance(child_work_id, int) or isinstance(child_work_id, bool) or not isinstance(subagent_id, str) or not isinstance(tool_call_id, str):
        return None
    return child_work_id, subagent_id, tool_call_id


def _remove_completed_failed_child_slots(
    state: dict[str, Any],
    *,
    completed_keys: set[tuple[int, str, str]],
) -> None:
    """清理已交付子代理的等待、回执和看板读取进度。"""
    for key in ("child_work_waits", "child_work_receipts"):
        slots = state.get(key)
        if not isinstance(slots, list):
            continue
        state.pop(key, None)
        remaining_slots: list[Any] = []
        for slot in slots:
            if _child_delivery_key(slot) not in completed_keys:
                remaining_slots.append(slot)
        if remaining_slots:
            state[key] = remaining_slots

    board_cursors = state.get("subagent_board_cursors")
    if not isinstance(board_cursors, dict):
        return
    state.pop("subagent_board_cursors", None)
    board_cursors = dict(board_cursors)
    for completed_key in completed_keys:
        child_work_id = completed_key[0]
        board_cursors.pop(str(child_work_id), None)
        board_cursors.pop(child_work_id, None)
    if board_cursors:
        state["subagent_board_cursors"] = board_cursors


async def _save_failed_parent_child_result(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
    call,
    round_row,
    snapshot: dict[str, Any],
    message_work_id: int | None,
) -> None:
    """为已结束父工作保存子代理完成结果的通知消息。"""
    try:
        child_result = build_subagent_work_result(call.subagent_id, snapshot)
    except (KeyError, TypeError, ValueError) as exc:
        raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID) from exc
    call_id = call.tool_call_id
    if call.tool_result_message_id is not None:
        call_id = await _load_child_receipt_call_id(
            db,
            parent=work,
            call=call,
            round_row=round_row,
        )
    notification = _build_resume_message(
        call_id=call_id,
        arguments=call.arguments,
        result=child_result,
    )
    marker = await save_message(
        db,
        work.session_id,
        work.uid,
        MessageRole.USER,
        MessageType.SUBAGENT_RESULT,
        notification,
        work.profile_id,
        is_processed=True,
        dedupe_key=build_subagent_notification_key(work, SUBAGENT_RESULT_NOTIFICATION_KIND, f"{call.subagent_id}:{call.tool_call_id}"),
        commit=False,
        work_id=message_work_id,
    )
    if not _is_positive_int(marker.id):
        _invalid_context()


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


async def complete_failed_parent_child_results(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
) -> None:
    """在父工作结束收尾时补存已完成子代理结果，并清理对应等待关联。"""
    if work.status != SessionReplyWorkStatus.FAILED or work.subagent_id is not None:
        return

    calls = await subagent_crud.list_calls(
        db,
        parent_work_id=work.id,
        undelivered_only=True,
    )
    if not calls:
        return

    original_state = work.execution_state
    state = dict(original_state) if isinstance(original_state, dict) else {}
    raw_receipt_slots = state.get("child_work_receipts")
    receipt_slots = raw_receipt_slots if isinstance(raw_receipt_slots, list) else []
    receipt_keys: set[tuple[int, str, str]] = set()
    for slot in receipt_slots:
        slot_key = _child_delivery_key(slot)
        if slot_key is None:
            continue
        receipt_keys.add(slot_key)
    message_work_id = await reply_work_crud.get_message_work_id(db, work)

    completed_keys: set[tuple[int, str, str]] = set()
    for call in calls:
        if (
            call.parent_work_id != work.id
            or call.delivered is not False
            or not _is_positive_int(call.child_work_id)
            or not isinstance(call.subagent_id, str)
            or not call.subagent_id.strip()
            or not isinstance(call.tool_call_id, str)
            or not call.tool_call_id.strip()
            or not isinstance(call.arguments, dict)
            or (call.tool_result_message_id is not None and not _is_positive_int(call.tool_result_message_id))
        ):
            _invalid_context()

        subagent = await subagent_crud.get_scoped(
            db,
            subagent_id=call.subagent_id,
            uid=work.uid,
            session_id=work.session_id,
            profile_id=work.profile_id,
            lock=False,
            touch=False,
        )
        if subagent is None:
            _invalid_context()
        round_row = await subagent_crud.get_round(
            db,
            child_work_id=call.child_work_id,
            subagent_id=call.subagent_id,
        )
        if round_row is None:
            _invalid_context()
        await load_child_work(db, subagent=subagent, round_row=round_row)
        snapshot = round_row.result
        if not isinstance(snapshot, dict) or snapshot.get("completed") is not True:
            continue

        call_key = (call.child_work_id, call.subagent_id, call.tool_call_id)
        if call_key not in receipt_keys:
            await _save_failed_parent_child_result(
                db,
                work=work,
                call=call,
                round_row=round_row,
                snapshot=snapshot,
                message_work_id=message_work_id,
            )
        call.delivered = True
        db.add(call)
        completed_keys.add(call_key)

    if not completed_keys:
        return
    _remove_completed_failed_child_slots(state, completed_keys=completed_keys)
    if state != original_state:
        work.execution_state = state
    db.add(work)


async def acknowledge_observed_child_results(
    db: AsyncSession,
    *,
    parent,
    checkpoint: dict[str, Any],
    execution_state: dict[str, Any],
) -> None:
    """核对父工作已读取的查询或取消结果，并登记对应子代理交付完成。"""
    if parent.subagent_id is not None:
        return

    child_work_waits = execution_state.get("child_work_waits")
    if not isinstance(child_work_waits, list) or not child_work_waits:
        return

    messages = _parse_checkpoint_messages(checkpoint.get("messages"))
    if "turn_messages" not in checkpoint:
        return
    turn_messages = _parse_checkpoint_messages(checkpoint["turn_messages"])
    turn_result_ids = {message.id for message in turn_messages if message.role == MessageRole.TOOL and _is_positive_int(message.id)}
    if not turn_result_ids:
        return

    observed_calls: dict[str, Any] = {}
    observed_results: dict[int, tuple[InternalMessage, Any]] = {}
    for message in messages:
        if message.role == MessageRole.ASSISTANT:
            observed_calls = {}
            for tool_call in message.tool_calls or []:
                if tool_call.name != AGENT_WORK_TOOL_NAME or not isinstance(tool_call.arguments, dict) or tool_call.arguments.get("operation") not in ("query_result", "cancel"):
                    continue
                subagent_id = tool_call.arguments.get("subagent_id")
                if not isinstance(subagent_id, str) or not subagent_id.strip():
                    continue
                observed_calls[tool_call.id] = tool_call
            continue
        if message.role != MessageRole.TOOL:
            observed_calls = {}
            continue

        observed_call = observed_calls.get(message.tool_call_id) if isinstance(message.tool_call_id, str) else None
        if observed_call is None or not _is_positive_int(message.id) or message.id not in turn_result_ids:
            continue
        observed_results.setdefault(message.id, (message, observed_call))

    if not observed_results:
        return

    calls = await subagent_crud.list_calls(
        db,
        parent_work_id=parent.id,
        undelivered_only=True,
    )
    if not calls:
        return

    message_work_id = await reply_work_crud.get_message_work_id(db, parent)
    candidates: dict[tuple[str, int], list[tuple[int, dict[str, Any]]]] = {}
    for observed_message, observed_call in observed_results.values():
        persisted = await message_crud.get(db, observed_message.id)
        if persisted is None:
            continue
        if (
            persisted.id != observed_message.id
            or persisted.uid != parent.uid
            or persisted.session_id != parent.session_id
            or persisted.profile_id != parent.profile_id
            or persisted.role != MessageRole.TOOL
            or persisted.type != MessageType.TOOL_RESULT
            or persisted.work_id != message_work_id
            or persisted.audit_record_id is not None
        ):
            _invalid_context()
        try:
            stored = InternalMessage.model_validate_json(persisted.content or "{}")
        except (TypeError, ValueError):
            continue
        if stored.role != MessageRole.TOOL or stored.tool_call_id != observed_message.tool_call_id:
            continue

        if stored.content != observed_message.content:
            continue

        try:
            payload = json.loads(stored.content or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue

        arguments = observed_call.arguments
        subagent_id = arguments["subagent_id"]
        if payload.get("subagent_id") != subagent_id:
            continue
        child_work_id = payload.get("work_id")
        if not _is_positive_int(child_work_id):
            continue
        if "work_id" in arguments and arguments.get("work_id") != child_work_id:
            continue

        candidates.setdefault((subagent_id, child_work_id), []).append((observed_message.id, payload))

    if not candidates:
        return

    accepted_tool_call_ids: set[str] = set()
    for call in calls:
        call_candidates = candidates.get((call.subagent_id, call.child_work_id))
        if not call_candidates:
            continue

        matching_wait = False
        has_tool_binding = False
        for slot in child_work_waits:
            if not isinstance(slot, dict):
                continue
            if slot.get("tool_call_id") == call.tool_call_id:
                has_tool_binding = True
            if slot.get("child_work_id") == call.child_work_id and slot.get("subagent_id") == call.subagent_id and slot.get("tool_call_id") == call.tool_call_id and slot.get("tool_result_message_id") == call.tool_result_message_id:
                matching_wait = True
                break
        if not matching_wait:
            if has_tool_binding:
                _invalid_context()
            continue

        if (
            call.parent_work_id != parent.id
            or call.delivered is not False
            or not isinstance(call.tool_call_id, str)
            or not call.tool_call_id.strip()
            or not isinstance(call.arguments, dict)
            or not isinstance(call.arguments.get("operation"), str)
            or not call.arguments["operation"].strip()
            or not _is_positive_int(call.tool_result_message_id)
        ):
            _invalid_context()

        subagent = await subagent_crud.get_scoped(
            db,
            subagent_id=call.subagent_id,
            uid=parent.uid,
            session_id=parent.session_id,
            profile_id=parent.profile_id,
            lock=False,
            touch=False,
        )
        if subagent is None:
            _invalid_context()
        round_row = await subagent_crud.get_round(
            db,
            child_work_id=call.child_work_id,
            subagent_id=call.subagent_id,
        )
        if round_row is None:
            _invalid_context()
        await load_child_work(db, subagent=subagent, round_row=round_row)
        snapshot = await get_child_snapshot(db, subagent=subagent, round_row=round_row)
        if not isinstance(snapshot, dict) or snapshot.get("completed") is not True:
            continue

        for observed_message_id, payload in call_candidates:
            if payload != build_subagent_work_result(call.subagent_id, snapshot):
                continue
            if observed_message_id <= call.tool_result_message_id:
                continue

            await _load_child_receipt_call_id(
                db,
                parent=parent,
                call=call,
                round_row=round_row,
            )
            call.delivered = True
            db.add(call)
            accepted_tool_call_ids.add(call.tool_call_id)
            break

    if not accepted_tool_call_ids:
        return

    remaining_waits = [slot for slot in child_work_waits if not isinstance(slot, dict) or not isinstance(slot.get("tool_call_id"), str) or slot.get("tool_call_id") not in accepted_tool_call_ids]
    if remaining_waits:
        execution_state["child_work_waits"] = remaining_waits
    else:
        execution_state.pop("child_work_waits", None)


async def supersede_child_reports(
    db: AsyncSession,
    *,
    parent: SessionReplyWorkItem,
    child_work_id: int,
) -> None:
    """调整其他前台父工作的子代理等待与回执归属，协调对应通知和工作状态。"""
    if not _is_positive_int(child_work_id):
        return

    parent_work_ids = await subagent_crud.list_parent_ids_for_child(
        db,
        child_work_id=child_work_id,
        undelivered_only=False,
    )
    for parent_work_id in parent_work_ids:
        if parent_work_id == parent.id:
            continue

        candidate = await reply_work_crud.get(db, parent_work_id)
        if candidate is None:
            continue
        work = await subagent_crud.lock_parent_for_delivery(
            db,
            work_id=parent_work_id,
            uid=parent.uid,
            session_id=parent.session_id,
            profile_id=parent.profile_id,
            identity=candidate.dedupe_key,
        )
        if work is None or work.status == SessionReplyWorkStatus.FAILED or work.work_category != SessionReplyWorkCategory.FOREGROUND:
            continue

        state = dict(work.execution_state) if isinstance(work.execution_state, dict) else {}
        raw_child_slots = state.get("child_work_waits")
        child_slots = raw_child_slots if isinstance(raw_child_slots, list) else []
        moved_slots = [slot for slot in child_slots if isinstance(slot, dict) and _is_positive_int(slot.get("child_work_id")) and slot.get("child_work_id") == child_work_id]

        checkpoint = await reply_work_crud.get_checkpoint(db, work.id)
        raw_pending_ids = checkpoint.get("pending_resume_message_ids") if isinstance(checkpoint, dict) else None
        pending_ids = list(raw_pending_ids) if isinstance(raw_pending_ids, list) else []
        target_message_ids: set[int] = set()
        has_other_subagent_notification = False
        if pending_ids:
            for pending_id in pending_ids:
                if not _is_positive_int(pending_id):
                    continue
                marker = await message_crud.get(db, pending_id)
                if marker is None:
                    continue
                is_target, is_subagent_notification = _read_subagent_notification(
                    marker,
                    work=work,
                    child_work_id=child_work_id,
                )
                if is_target:
                    target_message_ids.add(pending_id)
                elif is_subagent_notification:
                    has_other_subagent_notification = True

        if not moved_slots and not target_message_ids:
            continue

        if moved_slots:
            remaining_child_slots = [slot for slot in child_slots if slot not in moved_slots]
            if remaining_child_slots:
                state["child_work_waits"] = remaining_child_slots
            else:
                state.pop("child_work_waits", None)
            raw_receipt_slots = state.get("child_work_receipts")
            if raw_receipt_slots is None:
                receipt_slots: list[Any] = []
            elif isinstance(raw_receipt_slots, list):
                receipt_slots = raw_receipt_slots
            else:
                _invalid_context()
            state["child_work_receipts"] = [*receipt_slots, *moved_slots]

        if isinstance(state.get("subagent_board_cursors"), dict):
            board_cursors = dict(state["subagent_board_cursors"])
            board_cursors.pop(str(child_work_id), None)
            board_cursors.pop(child_work_id, None)
            if board_cursors:
                state["subagent_board_cursors"] = board_cursors
            else:
                state.pop("subagent_board_cursors", None)

        remaining_pending_ids = pending_ids
        if target_message_ids:
            if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("messages"), list):
                _invalid_context()
            messages = _parse_checkpoint_messages(checkpoint["messages"])
            turn_messages = None
            if "turn_messages" in checkpoint:
                turn_messages = _parse_checkpoint_messages(checkpoint["turn_messages"])
            remaining_pending_ids = [message_id for message_id in pending_ids if message_id not in target_message_ids]
            messages = [message for message in messages if message.id not in target_message_ids]
            checkpoint["messages"] = _serialize_checkpoint_messages(messages)
            if turn_messages is not None:
                checkpoint["turn_messages"] = _serialize_checkpoint_messages([message for message in turn_messages if message.id not in target_message_ids])
            if remaining_pending_ids:
                checkpoint["pending_resume_message_ids"] = remaining_pending_ids
            else:
                checkpoint.pop("pending_resume_message_ids", None)

        was_board_review_pending = state.get("subagent_board_review_pending") is True
        unique_child_review = was_board_review_pending and bool(target_message_ids) and not has_other_subagent_notification
        has_other_ready = bool(remaining_pending_ids) or _has_other_external_delivery(state, checkpoint if isinstance(checkpoint, dict) else None)
        lost_ready = work.status == SessionReplyWorkStatus.READY_FOR_LLM and unique_child_review and not has_other_ready
        must_wait_or_finish = lost_ready or (work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK and not has_other_ready)
        if unique_child_review or must_wait_or_finish:
            state.pop("subagent_board_review_pending", None)
        if must_wait_or_finish:
            if _has_other_child_waits(state):
                state.pop("external_resume_pending", None)
                if lost_ready:
                    work.status = SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
                    work.locked_by = None
                    work.lock_until = None
            elif isinstance(checkpoint, dict) and checkpoint.get("files_to_user"):
                if work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK:
                    if not await _wake_waiting_parent(
                        db,
                        work=work,
                        state=state,
                        checkpoint=checkpoint,
                        event_dedupe_key=build_subagent_notification_key(work, SUBAGENT_TRANSFER_FILE_READY_EVENT_KIND, child_work_id),
                    ):
                        _invalid_context()
                    continue
            else:
                state.pop("external_resume_pending", None)
                work.result_message_id = None
                work.error = None
                response = build_identified_work_response(
                    work,
                    {
                        "skip_reply": True,
                        "history": [],
                    },
                )
                state["response"] = response
                work.status = SessionReplyWorkStatus.SUCCEEDED
                work.locked_by = None
                work.lock_until = None
                await external_work_crud.finish_received_results(
                    db,
                    work=work,
                    allow_prior_sequence=True,
                )
                message_work_id = await reply_work_crud.get_message_work_id(db, work)
                work.event_sent = False
                if message_work_id is None:
                    event = _event_for_work(work, response)
                    event.update({"type": "done", "skip_reply": True, "response": response})
                    await session_event_crud.publish(
                        db,
                        dedupe_key=event["event_id"],
                        uid=work.uid,
                        session_id=work.session_id,
                        event=event,
                        commit=False,
                    )
                    work.event_sent = True

        work.execution_state = state
        db.add(work)
        if target_message_ids:
            await reply_work_crud.save_checkpoint(db, work.id, checkpoint)


async def resume_child_work_for_parent(
    db: AsyncSession,
    *,
    parent_work_id: int,
) -> bool:
    """核对父子工作与回执关联，保存完成结果及看板通知，并按父工作状态安排复核唤醒。"""
    parent = await reply_work_crud.get(db, parent_work_id)
    if parent is None:
        return False
    try:
        await db.refresh(parent)
        work = await subagent_crud.lock_parent_for_delivery(
            db,
            work_id=parent_work_id,
            uid=parent.uid,
            session_id=parent.session_id,
            profile_id=parent.profile_id,
            identity=parent.dedupe_key,
        )
        if work is None:
            await db.rollback()
            return False
        parent = work

        if work.status == SessionReplyWorkStatus.FAILED:
            await complete_failed_parent_child_results(db, work=work)
            await db.commit()
            return False

        state = dict(work.execution_state) if isinstance(work.execution_state, dict) else {}
        child_slots = state.get("child_work_waits")
        receipt_slots = state.get("child_work_receipts")
        if not isinstance(child_slots, list):
            child_slots = []
        if not isinstance(receipt_slots, list):
            receipt_slots = []
        if not child_slots and not receipt_slots:
            await db.rollback()
            return False

        validated_slots: list[tuple[dict[str, Any], Any, Any, bool]] = []
        seen_slot_keys: set[tuple[int, str]] = set()
        for index, slot in enumerate([*child_slots, *receipt_slots]):
            wakeable = index < len(child_slots)
            if not isinstance(slot, dict):
                _invalid_context()
            child_work_id = slot.get("child_work_id")
            subagent_id = slot.get("subagent_id")
            tool_call_id = slot.get("tool_call_id")
            message_id = slot.get("tool_result_message_id")
            if not _is_positive_int(child_work_id) or not isinstance(subagent_id, str) or not subagent_id.strip() or not isinstance(tool_call_id, str) or not tool_call_id.strip() or not _is_positive_int(message_id) or ("tool_name" in slot and slot.get("tool_name") != AGENT_WORK_TOOL_NAME):
                _invalid_context()
            slot_key = (child_work_id, tool_call_id)
            if slot_key in seen_slot_keys:
                _invalid_context()
            seen_slot_keys.add(slot_key)

            call = await subagent_crud.get_call(
                db,
                parent_work_id=parent_work_id,
                tool_call_id=tool_call_id,
            )
            if call is None or call.parent_work_id != parent_work_id or call.tool_call_id != tool_call_id or call.child_work_id != child_work_id or call.subagent_id != subagent_id or call.tool_result_message_id != message_id:
                _invalid_context()

            subagent = await subagent_crud.get_scoped(
                db,
                subagent_id=subagent_id,
                uid=parent.uid,
                session_id=parent.session_id,
                profile_id=parent.profile_id,
                lock=False,
                touch=False,
            )
            if subagent is None:
                _invalid_context()

            round_row = await subagent_crud.get_round(
                db,
                child_work_id=child_work_id,
                subagent_id=subagent_id,
            )
            if round_row is None or not _is_positive_int(round_row.current_work_id):
                _invalid_context()
            child_work = await reply_work_crud.get(db, round_row.current_work_id)
            child_state = child_work.execution_state if child_work is not None and isinstance(child_work.execution_state, dict) else {}
            if child_work is None or child_work.id != round_row.current_work_id or child_work.uid != parent.uid or child_work.session_id != parent.session_id or child_work.profile_id != parent.profile_id or child_work.subagent_id != subagent_id or child_state.get("child_work_id", child_work.id) != child_work_id:
                _invalid_context()
            validated_slots.append((slot, call, round_row, wakeable))

        existing_board_cursors = state.get("subagent_board_cursors")
        if existing_board_cursors is None:
            board_cursors: dict[str, Any] = {}
        elif not isinstance(existing_board_cursors, dict):
            _invalid_context()
        else:
            board_cursors = dict(existing_board_cursors)

        has_new_result = False
        has_receipt_result = False
        new_board_posts: list[SubagentBoardPost] = []
        checked_board_work_ids: set[int] = set()
        for _slot, call, round_row, wakeable in validated_slots:
            if not wakeable:
                if call.delivered or isinstance(round_row.result, dict):
                    has_receipt_result = True
                continue
            if isinstance(round_row.result, dict) and call.delivered is False:
                has_new_result = True
            if isinstance(round_row.result, dict) or call.delivered is not False or round_row.child_work_id in checked_board_work_ids:
                continue
            checked_board_work_ids.add(round_row.child_work_id)
            latest_post = await subagent_crud.get_latest_board_post(
                db,
                uid=parent.uid,
                session_id=parent.session_id,
                profile_id=parent.profile_id,
                subagent_id=call.subagent_id,
                child_work_id=round_row.child_work_id,
            )
            if latest_post is None:
                continue
            if not _is_positive_int(latest_post.id):
                _invalid_context()
            child_work_key = str(round_row.child_work_id)
            cursor = board_cursors.get(child_work_key, 0)
            if not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < 0:
                _invalid_context()
            if latest_post.id > cursor:
                board_cursors[child_work_key] = latest_post.id
                new_board_posts.append(latest_post)

        if not has_new_result and not new_board_posts and not has_receipt_result:
            await db.rollback()
            return False

        has_active_progress = has_new_result or bool(new_board_posts)
        if has_active_progress and work.status == SessionReplyWorkStatus.SUCCEEDED:
            if not await external_work_crud.reopen_completed_waiting(db, work=work):
                await db.rollback()
                return False
            await db.refresh(work)
            state = dict(work.execution_state) if isinstance(work.execution_state, dict) else {}
            child_slots = state.get("child_work_waits")
            if not isinstance(child_slots, list) or not child_slots:
                _invalid_context()
        checkpoint = await reply_work_crud.get_checkpoint(db, parent_work_id)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("messages"), list):
            _invalid_context()
        messages = checkpoint["messages"]
        checkpoint_message_ids: set[int] = set()
        for message in messages:
            if not isinstance(message, dict):
                _invalid_context()
            if _is_positive_int(message.get("id")):
                checkpoint_message_ids.add(message["id"])
        pending_resume_message_ids: list[Any] = []
        existing_pending_resume_message_ids = checkpoint.get("pending_resume_message_ids")
        if isinstance(existing_pending_resume_message_ids, list):
            for message_id in existing_pending_resume_message_ids:
                if message_id not in pending_resume_message_ids:
                    pending_resume_message_ids.append(message_id)

        remaining_slots: list[dict[str, Any]] = []
        remaining_receipts: list[dict[str, Any]] = []
        delivered_child_work_ids: list[int] = []
        pending_notifications: list[tuple[InternalMessage, str]] = []
        for slot, call, round_row, wakeable in validated_slots:
            snapshot = round_row.result
            has_result = isinstance(snapshot, dict)
            if not has_result and wakeable:
                remaining_slots.append(slot)
            if not has_result and not wakeable and not call.delivered:
                remaining_receipts.append(slot)
            if not has_result or call.delivered:
                continue

            call_id = await _load_child_receipt_call_id(
                db,
                parent=parent,
                call=call,
                round_row=round_row,
            )
            if wakeable:
                delivered_child_work_ids.append(round_row.child_work_id)
                try:
                    child_result = build_subagent_work_result(call.subagent_id, snapshot)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID) from exc
                notification = _build_resume_message(
                    call_id=call_id,
                    arguments=call.arguments,
                    result=child_result,
                )
                pending_notifications.append(
                    (
                        notification,
                        build_subagent_notification_key(work, SUBAGENT_RESULT_NOTIFICATION_KIND, f"{call.subagent_id}:{call.tool_call_id}"),
                    )
                )
            call.delivered = True
            db.add(call)

        for post in new_board_posts:
            board_message = InternalMessage(
                role=MessageRole.USER,
                type=MessageType.SUBAGENT_RESULT,
                content=json.dumps(
                    {
                        "type": "subagent_board_update",
                        "source": "subagent",
                        "subagent_id": post.subagent_id,
                        "work_id": post.child_work_id,
                        "post_id": post.id,
                        "stage": post.stage,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )
            pending_notifications.append(
                (
                    board_message,
                    build_subagent_notification_key(work, SUBAGENT_BOARD_NOTIFICATION_KIND, f"{post.subagent_id}:{post.id}"),
                )
            )

        if pending_notifications:
            message_work_id = await reply_work_crud.get_message_work_id(db, parent)
            for notification, dedupe_key in pending_notifications:
                marker = await save_message(
                    db,
                    parent.session_id,
                    parent.uid,
                    MessageRole.USER,
                    MessageType.SUBAGENT_RESULT,
                    notification,
                    parent.profile_id,
                    is_processed=True,
                    dedupe_key=dedupe_key,
                    commit=False,
                    work_id=message_work_id,
                )
                if not _is_positive_int(marker.id):
                    _invalid_context()
                notification.id = marker.id
                notification.created_at = marker.created_at
                if marker.id not in pending_resume_message_ids:
                    pending_resume_message_ids.append(marker.id)
                if marker.id not in checkpoint_message_ids:
                    messages.append(notification.model_dump(mode="json", exclude_none=True))
                    checkpoint_message_ids.add(marker.id)

        if pending_resume_message_ids:
            checkpoint["pending_resume_message_ids"] = pending_resume_message_ids
        else:
            checkpoint.pop("pending_resume_message_ids", None)

        state.pop("child_work_waits", None)
        if remaining_slots:
            state["child_work_waits"] = remaining_slots
        state.pop("child_work_receipts", None)
        if remaining_receipts:
            state["child_work_receipts"] = remaining_receipts
        remaining_child_work_keys: set[str] = set()
        for slot in remaining_slots:
            if isinstance(slot, dict) and _is_positive_int(slot.get("child_work_id")):
                remaining_child_work_keys.add(str(slot["child_work_id"]))
        for child_work_key in list(board_cursors):
            if child_work_key not in remaining_child_work_keys:
                board_cursors.pop(child_work_key, None)
        if board_cursors:
            state["subagent_board_cursors"] = board_cursors
        else:
            state.pop("subagent_board_cursors", None)

        if not has_active_progress:
            work.execution_state = state
            db.add(work)
            await reply_work_crud.save_checkpoint(db, parent_work_id, checkpoint)
            await db.commit()
            return False

        was_board_review_pending = state.get("subagent_board_review_pending") is True
        state["subagent_board_review_pending"] = True
        checkpoint.pop("reply_skipped", None)

        if work.status == SessionReplyWorkStatus.READY_FOR_LLM:
            if not await external_work_crud.update_active_reply(
                db,
                work=work,
                values={"execution_state": state},
            ):
                await db.rollback()
                return False
            if not was_board_review_pending and work.work_category == SessionReplyWorkCategory.FOREGROUND:
                await reply_work_crud.defer_ready_board_reviews(db, uid=parent.uid, session_id=parent.session_id)
            await reply_work_crud.save_checkpoint(db, parent_work_id, checkpoint)
            await db.commit()
            return False

        if new_board_posts:
            latest_post = max(new_board_posts, key=lambda post: post.id)
            event_dedupe_key = build_subagent_notification_key(work, SUBAGENT_BOARD_READY_EVENT_KIND, f"{latest_post.subagent_id}:{latest_post.id}")
        else:
            event_dedupe_key = build_subagent_notification_key(work, SUBAGENT_WORK_READY_EVENT_KIND, max(delivered_child_work_ids))
        if not await _wake_waiting_parent(
            db,
            work=work,
            state=state,
            checkpoint=checkpoint,
            event_dedupe_key=event_dedupe_key,
        ):
            await db.rollback()
            return False
        await db.commit()
        return True
    except Exception:
        await db.rollback()
        raise


async def deliver_child_work_results(
    db: AsyncSession,
    *,
    child_work_id: int,
) -> int:
    """依次为关联父工作处理结果交付并返回唤醒数量。"""
    parent_work_ids = await subagent_crud.list_parent_ids_for_child(
        db,
        child_work_id=child_work_id,
    )
    delivered_count = 0
    for parent_work_id in parent_work_ids:
        if await resume_child_work_for_parent(db, parent_work_id=parent_work_id):
            delivered_count += 1
    return delivered_count
