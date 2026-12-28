"""
恢复父工作中的子代理排队回执与等待关联，核对原调用组和持久化消息，并协调检查点与外部等待状态。
"""

import json
from copy import deepcopy

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import AGENT_WORK_TOOL_NAME, ERR_SUBAGENT_CONTEXT_INVALID, SUBAGENT_QUEUED_RECOVERY_MESSAGE_KIND
from app.core.crud.session.external_work import external_work_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import ensure_session_reply_work_claim, session_reply_work_item_crud
from app.core.crud.session.subagent import subagent_crud
from app.core.exceptions import ParameterException
from app.core.session_reply_queue.child_delivery import build_subagent_notification_key
from app.core.session_reply_queue.child_work import build_subagent_queued_result
from app.core.utils.dispatcher.save_message import save_message
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.models.message import InternalMessage, Message, MessageRole, MessageType
from app.models.session_reply_work_item import SessionReplyWorkItem
from app.models.subagent import SubagentToolCall

__all__ = ["recover_child_work_wait"]


def _bad() -> None:
    """触发子代理上下文校验提示，交由调用方处理。"""
    raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)


def _valid_id(value: object) -> bool:
    """判断消息或工作标识是否为正整数。"""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _messages(value: object) -> list[InternalMessage]:
    """将检查点数据校验并还原为内部消息列表。"""
    if not isinstance(value, list):
        _bad()
    try:
        return [InternalMessage.model_validate(item) for item in value]
    except (TypeError, ValueError):
        _bad()


def _bounds(messages: list[InternalMessage], assistant_id: int, call_id: str) -> tuple[int, int] | None:
    """定位指定助手工具调用及其连续回执范围。"""
    found = [i for i, item in enumerate(messages) if item.role == MessageRole.ASSISTANT and item.id == assistant_id and any(call.id == call_id for call in item.tool_calls or [])]
    if len(found) > 1:
        _bad()
    if not found:
        return None
    end = found[0] + 1
    while end < len(messages) and messages[end].role == MessageRole.TOOL:
        end += 1
    return found[0], end


def _group_result(messages: list[InternalMessage], assistant_id: int, call_id: str, result_id: int | None) -> InternalMessage | None:
    """在指定调用组中查找匹配的工具回执。"""
    bounds = _bounds(messages, assistant_id, call_id)
    if bounds is None:
        return None
    start, end = bounds
    found = [item for item in messages[start + 1 : end] if item.role == MessageRole.TOOL and (item.tool_call_id == call_id or item.id == result_id)]
    if len(found) > 1:
        _bad()
    return found[0] if found else None


def _put_group_result(messages: list[InternalMessage], assistant_id: int, call_id: str, result: InternalMessage) -> None:
    """在所属助手调用组中替换或补入工具回执。"""
    bounds = _bounds(messages, assistant_id, call_id)
    if bounds is None:
        _bad()
    start, end = bounds
    found = [i for i in range(start + 1, end) if messages[i].role == MessageRole.TOOL and (messages[i].id == result.id or messages[i].tool_call_id == call_id)]
    if len(found) > 1:
        _bad()
    if any(i < start or i >= end for i, item in enumerate(messages) if item.id == result.id or (item.role == MessageRole.TOOL and item.tool_call_id == call_id)):
        _bad()
    if found:
        messages[found[0]] = result.model_copy(deep=True)
    else:
        messages.insert(end, result.model_copy(deep=True))


def _tail_tool_group(messages: list[InternalMessage]) -> tuple[InternalMessage, list[InternalMessage]] | None:
    """读取消息末尾的助手调用及连续工具回执。"""
    assistant_index = next((index for index in range(len(messages) - 1, -1, -1) if messages[index].role == MessageRole.ASSISTANT), None)
    if assistant_index is None:
        return None
    tool_messages = messages[assistant_index + 1 :]
    if any(message.role != MessageRole.TOOL for message in tool_messages):
        return None
    return messages[assistant_index], tool_messages


def _row_result(row: Message) -> InternalMessage:
    """将持久化工具回执还原为内部消息并附加记录标识。"""
    try:
        result = InternalMessage.model_validate_json(row.content or "{}")
    except (TypeError, ValueError):
        _bad()
    result.id = row.id
    return result


def _check_row(row: Message, work: SessionReplyWorkItem, scope_work_id: int | None) -> None:
    """核对工具回执的用户、会话、配置和工作归属。"""
    if not _valid_id(row.id) or row.uid != work.uid or row.session_id != work.session_id or row.profile_id != work.profile_id or row.role != MessageRole.TOOL or row.type != MessageType.TOOL_RESULT or row.work_id != scope_work_id or row.audit_record_id is not None:
        _bad()


async def _history_result(db: AsyncSession, work: SessionReplyWorkItem, assistant: Message, call_id: str) -> Message | None:
    """在原助手调用区间内分页查找对应工具回执。"""
    cursor: int | None = None
    while True:
        page = await message_crud.get_history_forward_by_id(db, session_id=work.session_id, uid=work.uid, work_id=assistant.work_id, after_id=assistant.id, page_after_id=cursor, limit=200)
        found: Message | None = None
        for row in page:
            if not _valid_id(row.id) or row.uid != work.uid or row.session_id != work.session_id or row.profile_id != work.profile_id or row.work_id != assistant.work_id:
                _bad()
            if row.role == MessageRole.ASSISTANT:
                break
            if row.role != MessageRole.TOOL or row.type != MessageType.TOOL_RESULT:
                continue
            if _row_result(row).tool_call_id == call_id:
                if found is not None:
                    _bad()
                found = row
        if found is not None:
            return found
        if not page or len(page) < 200 or any(row.role == MessageRole.ASSISTANT for row in page):
            return None
        cursor = page[-1].id


async def _recover_result(db: AsyncSession, work: SessionReplyWorkItem, call: SubagentToolCall, assistant: Message, checkpoint_result: InternalMessage | None, message_work_id: int | None) -> InternalMessage:
    """复用已有工具回执或补写子代理排队回执，并核对调用与轮次归属。"""
    row = await message_crud.get(db, checkpoint_result.id) if checkpoint_result and _valid_id(checkpoint_result.id) else None
    if row is None and _valid_id(call.tool_result_message_id):
        row = await message_crud.get(db, call.tool_result_message_id)
    if row is None:
        row = await _history_result(db, work, assistant, call.tool_call_id)

    if row is None:
        queued = build_subagent_queued_result(call)
        queued_content = json.dumps(queued, ensure_ascii=False)
        result = InternalMessage(role=MessageRole.TOOL, tool_call_id=call.tool_call_id, content=queued_content)
        dedupe_key = build_subagent_notification_key(work, SUBAGENT_QUEUED_RECOVERY_MESSAGE_KIND, f"{call.subagent_id}:{call.tool_call_id}")
        saved = await save_message(
            db,
            work.session_id,
            work.uid,
            MessageRole.TOOL,
            MessageType.TOOL_RESULT,
            result,
            work.profile_id,
            is_processed=True,
            dedupe_key=dedupe_key,
            commit=False,
            work_id=message_work_id,
        )
        if not _valid_id(saved.id):
            _bad()
        result.id = saved.id
        result.created_at = saved.created_at
        return result

    _check_row(row, work, assistant.work_id)
    result = _row_result(row)
    if result.tool_call_id != call.tool_call_id:
        _bad()
    try:
        payload = json.loads(result.content or "{}")
    except (TypeError, ValueError):
        _bad()
    if not isinstance(payload, dict):
        _bad()
    if payload.get("status") == "queued" and (not _valid_id(payload.get("work_id")) or payload.get("work_id") != call.child_work_id or payload.get("subagent_id") != call.subagent_id):
        _bad()
    if payload.get("status") != "queued" and not (result.tool_execution_status == "execution_unknown" and payload.get("status") == "execution_unknown" and "work_id" not in payload and "subagent_id" not in payload):
        _bad()

    parsed_results = parse_db_messages_to_internal([row])
    if len(parsed_results) != 1:
        _bad()
    restored_result = parsed_results[0]
    if checkpoint_result is not None and checkpoint_result.id == row.id and checkpoint_result.created_at is not None:
        restored_result.created_at = checkpoint_result.created_at
    return restored_result


async def recover_child_work_wait(db: AsyncSession, *, work: SessionReplyWorkItem, worker_id: str) -> dict | None:
    """恢复父工作子代理调用回执及等待关联，并按当前工具组返回需要继续等待的工具清单。"""
    if work.subagent_id is not None or not _valid_id(work.id):
        return None
    calls = await subagent_crud.list_calls(db, parent_work_id=work.id, undelivered_only=True)
    if not calls:
        return None
    execution_state = work.execution_state if isinstance(work.execution_state, dict) else {}
    registered_call_keys: set[tuple[object, object, object]] = set()
    for slot_list_name in ("child_work_waits", "child_work_receipts"):
        slots = execution_state.get(slot_list_name)
        if isinstance(slots, list):
            for slot in slots:
                if isinstance(slot, dict):
                    key = (slot.get("child_work_id"), slot.get("tool_call_id"), slot.get("tool_result_message_id"))
                    registered_call_keys.add(key)

    await ensure_session_reply_work_claim(db)
    checkpoint = await session_reply_work_item_crud.get_checkpoint(db, work.id)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("messages"), list):
        _bad()
    messages = _messages(checkpoint["messages"])
    turn_messages = _messages(checkpoint["turn_messages"]) if "turn_messages" in checkpoint else None
    recover_calls = [call for call in calls if (call.child_work_id, call.tool_call_id, call.tool_result_message_id) not in registered_call_keys]

    message_work_id = await session_reply_work_item_crud.get_message_work_id(db, work)
    recovered_slots: list[dict] = []
    turn_changed = False

    for call in recover_calls:
        if call.parent_work_id != work.id or call.delivered is not False or not isinstance(call.tool_call_id, str) or not call.tool_call_id.strip() or not isinstance(call.arguments, dict) or not isinstance(call.arguments.get("operation"), str) or not call.arguments["operation"].strip() or not _valid_id(call.id):
            _bad()
        matches = [(assistant, tool_call) for assistant in messages if assistant.role == MessageRole.ASSISTANT for tool_call in assistant.tool_calls or [] if tool_call.id == call.tool_call_id and tool_call.name == AGENT_WORK_TOOL_NAME and tool_call.arguments == call.arguments]
        if len(matches) != 1:
            _bad()
        assistant_internal, _ = matches[0]
        if not _valid_id(assistant_internal.id):
            _bad()
        assistant = await message_crud.get(db, assistant_internal.id)
        if assistant is None or assistant.uid != work.uid or assistant.session_id != work.session_id or assistant.profile_id != work.profile_id or assistant.role != MessageRole.ASSISTANT or assistant.type != MessageType.TOOL_CALL:
            _bad()
        if _bounds(messages, assistant_internal.id, call.tool_call_id) is None:
            _bad()
        existing = _group_result(messages, assistant_internal.id, call.tool_call_id, call.tool_result_message_id)
        if existing is None and turn_messages is not None:
            existing = _group_result(turn_messages, assistant_internal.id, call.tool_call_id, call.tool_result_message_id)
        result = await _recover_result(db, work, call, assistant, existing, message_work_id)
        if not _valid_id(result.id):
            _bad()
        _put_group_result(messages, assistant_internal.id, call.tool_call_id, result)
        if turn_messages is not None and _bounds(turn_messages, assistant_internal.id, call.tool_call_id) is not None:
            _put_group_result(turn_messages, assistant_internal.id, call.tool_call_id, result)
            turn_changed = True
        call.tool_result_message_id = result.id
        call.response_id = call.response_id or None
        db.add(call)
        recovered_slots.append({"child_work_id": call.child_work_id, "subagent_id": call.subagent_id, "tool_call_id": call.tool_call_id, "tool_name": AGENT_WORK_TOOL_NAME, "tool_result_message_id": result.id, "response_id": call.response_id})

    new_checkpoint = deepcopy(checkpoint)
    new_execution_state = dict(execution_state)
    if recover_calls:
        new_checkpoint["messages"] = [item.model_dump(mode="json", exclude_none=True) for item in messages]
        if turn_messages is not None and turn_changed:
            new_checkpoint["turn_messages"] = [item.model_dump(mode="json", exclude_none=True) for item in turn_messages]
        await external_work_crud.register_child_tools(
            db,
            work=work,
            execution_state=new_execution_state,
            slots=recovered_slots,
        )
        claimed = await session_reply_work_item_crud.update_claimed(
            db,
            work_id=work.id,
            worker_id=worker_id,
            values={"execution_state": new_execution_state},
            checkpoint=new_checkpoint,
            commit=False,
        )
        if not claimed:
            await db.rollback()
            return None
        await db.commit()
        work.execution_state = new_execution_state

    if checkpoint.get("reload_history") is True:
        return None

    tail_group = _tail_tool_group(_messages(new_checkpoint["messages"]))
    if tail_group is None:
        return None
    tail_assistant, _ = tail_group
    tail_child_call_ids = {call.tool_call_id for call in calls if any(tool_call.id == call.tool_call_id and tool_call.name == AGENT_WORK_TOOL_NAME and tool_call.arguments == call.arguments for tool_call in tail_assistant.tool_calls or [])}
    if not tail_child_call_ids:
        return None

    saved_child_work_waits = new_execution_state.get("child_work_waits")
    if not isinstance(saved_child_work_waits, list):
        return None
    tail_child_slots = [dict(slot) for slot in saved_child_work_waits if isinstance(slot, dict) and slot.get("tool_call_id") in tail_child_call_ids]
    if not tail_child_slots:
        return None

    from app.core.session_reply_queue.executor_resume import restore_interactive_tool_replies
    from app.core.utils.dispatcher.external_work import build_terminal_wait_response

    restored_checkpoint = await restore_interactive_tool_replies(db, work=work, worker_id=worker_id, checkpoint=new_checkpoint)
    restored_messages = _messages(restored_checkpoint["messages"])
    restored_tail_group = _tail_tool_group(restored_messages)
    if restored_tail_group is None:
        return None
    restored_assistant, tool_results = restored_tail_group
    non_child_tool_calls = [tool_call for tool_call in restored_assistant.tool_calls or [] if tool_call.id not in tail_child_call_ids and tool_call.name != AGENT_WORK_TOOL_NAME]
    non_child_tool_results = [result for result in tool_results if result.tool_call_id not in tail_child_call_ids]
    latest_child_work_waits = work.execution_state.get("child_work_waits")
    if isinstance(latest_child_work_waits, list):
        tail_child_slots = [dict(slot) for slot in latest_child_work_waits if isinstance(slot, dict) and slot.get("tool_call_id") in tail_child_call_ids]
    else:
        tail_child_slots = []
    external_wait = await build_terminal_wait_response(
        db,
        uid=work.uid,
        session_id=work.session_id,
        profile_id=work.profile_id,
        tool_calls=non_child_tool_calls,
        tool_results=non_child_tool_results,
    )
    pending_tools = list(tail_child_slots)
    if external_wait is not None:
        pending_tools.extend(external_wait["pending_tools"])
    if not pending_tools:
        return None
    return {"status": "waiting_external_work", "pending_tools": pending_tools}
