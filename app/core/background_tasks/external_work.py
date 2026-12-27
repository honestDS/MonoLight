"""
负责回复工作等待后台结果时的关联校验、结果组装、消息保存和继续执行准备。
协调任务取消、中断恢复及结果到达后的唤醒，不负责后台工具的实际执行。
"""

import json
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.background_tasks.terminal_watch_coordinator import remove_terminal_output_waiters_for_work
from app.core.confirmation import update_confirmation_message_status
from app.core.confirmation.results import replace_pending_tool_result
from app.core.constants import (
    ERR_BACKGROUND_TASK_CANCELLED_BEFORE_EXECUTION,
    ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    TERMINAL_WATCH_TOOL_NAME,
)
from app.core.crud.audit.audit import audit_crud
from app.core.crud.profile.profile import profile_crud
from app.core.crud.session.event import session_event_crud
from app.core.crud.session.external_work import external_work_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_stream_event import session_reply_stream_event_crud
from app.core.crud.session.reply_work_item import ensure_session_reply_work_claim, session_reply_work_item_crud
from app.core.crud.session.session import session_crud
from app.core.crud.session.terminal_watch import terminal_watch_reply_crud
from app.core.crud.task.background import background_task_crud
from app.core.crud.task.interrupted import interrupt_background_tasks
from app.core.i18n import t
from app.core.log import get_logger
from app.core.prompts import EXTERNAL_WORK_RESUME_INSTRUCTION_PROMPT, PROMPT_TOOL_INTERRUPTED, TERMINAL_AUTO_WATCH_RESUME_INSTRUCTION_PROMPT
from app.core.retrieval.chat_cache import refresh_chat_history_cache
from app.core.utils.background_task_result import build_background_task_failure_result
from app.core.utils.dispatcher.save_message import save_message
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.core.utils.time import get_local_time
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.message import InternalMessage, MessageRole, MessageType
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus
from app.providers.database import AsyncSessionLocal

__all__ = [
    "build_external_work_result",
    "cancel_origin_work_background_tasks",
    "resume_external_work_for_task",
    "reconcile_external_work",
    "recover_interrupted_external_work",
    "complete_stopped_task_replies",
    "prepare_external_work_resume",
]

logger = get_logger(__name__)
_PENDING_STATUSES = {BackgroundTaskStatus.PENDING.value, BackgroundTaskStatus.RUNNING.value}


async def cancel_origin_work_background_tasks(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    work_ids: list[int],
    commit: bool = True,
) -> list[int]:
    # 移除原回复工作的终端等待关联，并按工作范围取消后台任务。
    if not work_ids:
        return []
    await remove_terminal_output_waiters_for_work(db, uid=uid, session_id=session_id, profile_id=profile_id, work_ids=work_ids)
    return await background_task_crud.cancel_by_origin_work(db, uid=uid, session_id=session_id, profile_id=profile_id, work_ids=work_ids, commit=commit)


def _unknown_error() -> str:
    # 生成后台执行结果未知的本地化错误提示。
    return t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN)


def _is_positive_int(value: Any) -> bool:
    # 判断编号是否为正整数并排除布尔值。
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _slot(value: Any) -> tuple[int, str, str, int, str | None]:
    # 校验挂起工具关联并提取任务、调用、回执及响应编号。
    if not isinstance(value, dict):
        raise ValueError(_unknown_error())
    task_id, call_id, name, message_id, response_id = (value.get(key) for key in ("task_id", "tool_call_id", "tool_name", "tool_result_message_id", "response_id"))
    if not _is_positive_int(task_id) or not isinstance(call_id, str) or not call_id.strip() or not isinstance(name, str) or not name.strip() or not _is_positive_int(message_id) or (response_id is not None and not isinstance(response_id, str)):
        raise ValueError(_unknown_error())
    return task_id, call_id, name, message_id, response_id


def _status_value(status: Any) -> Any:
    # 取得状态枚举或原始值以统一比较。
    return getattr(status, "value", status)


def _remove_consumed_slots(state: dict[str, Any], consumed_slot_keys: set[tuple[int, str]]) -> None:
    # 从工作状态中移除已接收的普通工具与终端观察等待项。
    for state_key in ("pending_tools", "terminal_watch_waits"):
        raw_state_slots = state.get(state_key)
        if not isinstance(raw_state_slots, list):
            continue
        remaining_slots = [slot for slot in raw_state_slots if not (isinstance(slot, dict) and (slot.get("task_id"), slot.get("tool_call_id")) in consumed_slot_keys)]
        if remaining_slots:
            state[state_key] = remaining_slots
        else:
            state.pop(state_key, None)


async def complete_stopped_task_replies(db: AsyncSession, *, work_id: int) -> None:
    # 在停止任务的结果已发送后清理其他回复中的相应等待，并标记结果已交付。
    work = await session_reply_work_item_crud.get(db, work_id)
    if work is None:
        return
    await db.refresh(work)
    if _status_value(work.status) != SessionReplyWorkStatus.SUCCEEDED.value or work.event_sent is not True or work.result_message_id is None or work.id is None:
        return

    state = work.execution_state if isinstance(work.execution_state, dict) else {}
    raw_stopped_task_ids = state.get("stopped_task_ids")
    if not isinstance(raw_stopped_task_ids, list):
        return
    stopped_task_ids = list(dict.fromkeys(task_id for task_id in raw_stopped_task_ids if _is_positive_int(task_id)))
    if not stopped_task_ids:
        return

    tasks, candidates = await external_work_crud.list_stopped_task_replies(
        db,
        uid=work.uid,
        task_ids=stopped_task_ids,
        exclude_work_id=work.id,
    )
    actual_task_ids = list(dict.fromkeys(task.id for task in tasks if _is_positive_int(task.id)))
    if not actual_task_ids:
        return
    delivered_task_ids = set(actual_task_ids)

    for candidate in candidates:
        candidate_state = dict(candidate.execution_state) if isinstance(candidate.execution_state, dict) else {}
        checkpoint: dict[str, Any] | None = None
        has_other_wait = False
        for state_key in ("pending_tools", "terminal_watch_waits", "external_resume_context"):
            raw_slots = candidate_state.get(state_key)
            if not isinstance(raw_slots, list):
                continue
            remaining_slots = []
            for slot in raw_slots:
                if state_key == "external_resume_context" and isinstance(slot, dict) and isinstance(slot.get("tasks"), list):
                    remaining_tasks = [item for item in slot["tasks"] if not (isinstance(item, dict) and _is_positive_int(item.get("task_id")) and item["task_id"] in delivered_task_ids)]
                    task_id = slot.get("task_id")
                    top_task_stopped = _is_positive_int(task_id) and task_id in delivered_task_ids
                    if top_task_stopped and not remaining_tasks:
                        continue
                    updated_slot = dict(slot)
                    updated_slot["tasks"] = remaining_tasks
                    if top_task_stopped:
                        first_remaining_payload = next(
                            (item for item in remaining_tasks if isinstance(item, dict) and _is_positive_int(item.get("task_id"))),
                            None,
                        )
                        if first_remaining_payload is not None:
                            updated_slot = {**slot, **first_remaining_payload}
                            updated_slot["tasks"] = remaining_tasks
                    remaining_slots.append(updated_slot)
                    has_other_wait = True
                    continue
                task_id = slot.get("task_id") if isinstance(slot, dict) else slot
                if _is_positive_int(task_id):
                    if task_id in delivered_task_ids:
                        continue
                remaining_slots.append(slot)
                has_other_wait = True
            if remaining_slots:
                candidate_state[state_key] = remaining_slots
            else:
                candidate_state.pop(state_key, None)

        raw_auto_task_ids = candidate_state.get("terminal_auto_watch_task_ids")
        if isinstance(raw_auto_task_ids, list):
            remaining_auto_task_ids = []
            for task_id in raw_auto_task_ids:
                if _is_positive_int(task_id) and task_id in delivered_task_ids:
                    continue
                remaining_auto_task_ids.append(task_id)
                has_other_wait = True
            if remaining_auto_task_ids:
                candidate_state["terminal_auto_watch_task_ids"] = remaining_auto_task_ids
            else:
                candidate_state.pop("terminal_auto_watch_task_ids", None)

        if not candidate_state.get("external_resume_context"):
            candidate_state.pop("external_resume_pending", None)
            candidate_state.pop("terminal_auto_resume", None)
            checkpoint_raw = await session_reply_work_item_crud.get_checkpoint(db, candidate.id)
            if isinstance(checkpoint_raw, dict):
                checkpoint = dict(checkpoint_raw)
                checkpoint.pop("deferred_external_results", None)

        values: dict[str, Any] = {"execution_state": candidate_state}
        if has_other_wait:
            pending_results = await terminal_watch_reply_crud.list_pending_results(db, candidate)
            if not any(_is_positive_int(task.id) and task.id not in delivered_task_ids for task in pending_results):
                candidate_state.pop("terminal_auto_resume", None)
                if not candidate_state.get("external_resume_context") and _status_value(candidate.status) == SessionReplyWorkStatus.READY_FOR_LLM.value:
                    values.update(
                        {
                            "status": SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
                            "locked_by": None,
                            "lock_until": None,
                        }
                    )
                    candidate_state["external_resume_pending"] = False
        if not has_other_wait:
            values.update({"status": SessionReplyWorkStatus.CANCELLED, "locked_by": None, "lock_until": None})
        updated = await external_work_crud.update_active_reply(db, work=candidate, values=values)
        if updated and checkpoint is not None:
            await session_reply_work_item_crud.save_checkpoint(db, candidate.id, checkpoint)

    await external_work_crud.mark_stopped_results_delivered(db, uid=work.uid, task_ids=actual_task_ids)
    await db.flush()


def _build_result(task: BackgroundTask) -> tuple[Any, str, str]:
    # 按成功、失败、取消或执行结果未知状态构造续接结果、文本和执行状态。
    status = _status_value(task.status)
    extra = task.extra if isinstance(task.extra, dict) else {}
    if extra.get("audit_execution_unknown") or extra.get("execution_unknown"):
        payload, execution_status = {"status": "execution_unknown", "error": PROMPT_TOOL_INTERRUPTED}, "execution_unknown"
    elif status == BackgroundTaskStatus.CANCELLED.value:
        if task.started_at is not None and task.tool_name != TERMINAL_WATCH_TOOL_NAME:
            payload, execution_status = {"status": "execution_unknown", "error": PROMPT_TOOL_INTERRUPTED}, "execution_unknown"
        else:
            payload, execution_status = {"status": "cancelled", "error": t(ERR_BACKGROUND_TASK_CANCELLED_BEFORE_EXECUTION)}, "failed"
    elif status == BackgroundTaskStatus.SUCCEEDED.value:
        result = task.result
        payload, execution_status = (result.get("content") if isinstance(result, dict) and "content" in result else result), "succeeded"
    elif status == BackgroundTaskStatus.FAILED.value:
        error = task.error if isinstance(task.error, str) else str(task.error or "")
        result = task.result if isinstance(task.result, dict) else None
        payload, execution_status = (result.get("content") if result is not None and result.get("content") is not None else result or build_background_task_failure_result(task.tool_name, error)), "failed"
    else:
        raise ValueError(_unknown_error())
    return payload, payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False), execution_status


async def build_external_work_result(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
    slot: dict[str, Any],
    task: BackgroundTask,
) -> tuple[dict[str, Any], str, str]:
    # 核对任务、原回复与排队回执的关联，按需更新审计回执，返回续接载荷、结果文本和原工具调用编号。
    task_id, call_id, name, message_id, _response_id = _slot(slot)
    extra = task.extra if isinstance(task.extra, dict) else {}
    if task.id != task_id or task.uid != work.uid or task.session_id != work.session_id or task.profile_id != work.profile_id or extra.get("origin_work_id") != work.id or extra.get("origin_work_identity") != work.dedupe_key or task.tool_call_id != call_id or task.tool_name != name:
        raise ValueError(_unknown_error())

    pending_message = await message_crud.get(db, message_id)
    if pending_message is None or pending_message.uid != work.uid or pending_message.session_id != work.session_id or pending_message.profile_id != work.profile_id or pending_message.role != MessageRole.TOOL or pending_message.type != MessageType.TOOL_RESULT:
        raise ValueError(_unknown_error())
    try:
        stored = InternalMessage.model_validate_json(pending_message.content or "{}")
    except (TypeError, ValueError) as exc:
        raise ValueError(_unknown_error()) from exc
    try:
        stored_payload = json.loads(stored.content or "{}")
    except (TypeError, ValueError) as exc:
        raise ValueError(_unknown_error()) from exc
    stored_task_id = stored_payload.get("task_id") if isinstance(stored_payload, dict) else None
    if not isinstance(stored_payload, dict) or stored_payload.get("status") != "queued" or not _is_positive_int(stored_task_id) or stored_task_id != task.id:
        raise ValueError(_unknown_error())
    if stored.role != MessageRole.TOOL or not isinstance(stored.tool_call_id, str) or not stored.tool_call_id or (pending_message.audit_tool_call_id is not None and pending_message.audit_tool_call_id != stored.tool_call_id):
        raise ValueError(_unknown_error())
    if pending_message.audit_record_id is None:
        if stored.tool_call_id != call_id:
            raise ValueError(_unknown_error())
    else:
        audit_record_id = pending_message.audit_record_id
        if audit_record_id != task.audit_record_id or not _is_positive_int(task.audit_execution_record_id):
            raise ValueError(_unknown_error())
        execution = await audit_crud.get_execution_record(db, task.audit_execution_record_id)
        if execution is None or execution.audit_record_id != audit_record_id or execution.new_tool_call_id != call_id:
            raise ValueError(_unknown_error())
        details = await audit_crud.list_tool_details(db, audit_record_id)
        detail = next((item for item in details if item.id == execution.audit_tool_detail_id), None)
        if detail is None or detail.original_tool_call_id != stored.tool_call_id or detail.tool_name != task.tool_name:
            raise ValueError(_unknown_error())
    payload, result_text, execution_status = _build_result(task)
    if pending_message.audit_record_id is not None:
        replacement = await replace_pending_tool_result(
            db,
            pending_message=pending_message,
            original_tool_call_id=stored.tool_call_id,
            content=result_text,
            tool_execution_status=execution_status,
            audit_record_id=pending_message.audit_record_id,
        )
        result_text = replacement if isinstance(replacement, str) else result_text
    instruction = TERMINAL_AUTO_WATCH_RESUME_INSTRUCTION_PROMPT if extra.get("auto_terminal_watch") is True else EXTERNAL_WORK_RESUME_INSTRUCTION_PROMPT
    marker_payload = {
        "type": "background_tool_result",
        "ui_only": True,
        "original_tool_result_message_id": pending_message.id,
        "task_id": task.id,
        "tool_name": task.tool_name,
        "execution_status": execution_status,
        "instruction": instruction,
        "task": payload,
        "tool_call": {"id": stored.tool_call_id, "name": task.tool_name, "arguments": dict(task.arguments or {})},
        "request_context": extra.get("request_context") if isinstance(extra.get("request_context"), list) else [],
        "purpose": extra.get("purpose"),
    }
    return marker_payload, result_text, stored.tool_call_id


async def _load_work_session(db: AsyncSession, work: SessionReplyWorkItem) -> ChatSession:
    # 校验回复工作的会话与配置归属并返回所属会话。
    session = await session_crud.get_by_session_id(db, work.session_id)
    if session is None or session.uid != work.uid:
        raise ValueError(_unknown_error())
    message_work_id = await session_reply_work_item_crud.get_message_work_id(db, work)
    if message_work_id is not None:
        profile = await profile_crud.get(db, work.profile_id)
        if profile is None or profile.uid != work.uid:
            raise ValueError(_unknown_error())
    elif session.profile_id != work.profile_id:
        raise ValueError(_unknown_error())
    return session


async def _persist_external_work_markers(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
    state: dict[str, Any],
    payloads: list[dict[str, Any]],
) -> list[int]:
    # 保存后台结果标记消息，更新工作消息引用并按展示规则写入会话事件。
    session = await _load_work_session(db, work)
    if not _is_positive_int(work.id):
        raise ValueError(_unknown_error())
    message_work_id = await session_reply_work_item_crud.get_message_work_id(db, work)

    marker_ids: list[int] = []
    ui_only_marker_ids: list[int] = []
    message_snapshots: list[dict[str, Any]] = []
    original_message_ids: set[int] = set()
    for payload in payloads:
        if not isinstance(payload, dict) or not _is_positive_int(payload.get("task_id")):
            raise ValueError(_unknown_error())
        if "original_tool_result_message_id" in payload:
            original_message_id = payload["original_tool_result_message_id"]
            if not _is_positive_int(original_message_id):
                raise ValueError(_unknown_error())
            original_message_ids.add(original_message_id)
        marker = await save_message(
            db,
            work.session_id,
            work.uid,
            MessageRole.USER,
            MessageType.BACKGROUND_TASK_RESULT,
            json.dumps(payload, ensure_ascii=False),
            work.profile_id,
            is_processed=True,
            dedupe_key=f"background-task:{payload['task_id']}:result",
            commit=False,
            work_id=message_work_id,
        )
        if not _is_positive_int(marker.id):
            raise ValueError(_unknown_error())
        marker_ids.append(marker.id)
        if payload.get("ui_only") is not True:
            continue
        ui_only_marker_ids.append(marker.id)
        marker_content = marker.content if isinstance(marker.content, str) else json.dumps(payload, ensure_ascii=False)
        message_snapshots.append(
            {
                "id": marker.id,
                "db_id": marker.id,
                "role": "assistant",
                "type": MessageType.BACKGROUND_TASK_RESULT.value,
                "content": marker_content,
                "created_at": marker.created_at,
            }
        )

    if ui_only_marker_ids:
        existing_message_ids = state.get("external_tool_result_message_ids")
        external_tool_result_message_ids: list[int] = []
        seen_message_ids: set[int] = set()
        if isinstance(existing_message_ids, list):
            for message_id in existing_message_ids:
                if _is_positive_int(message_id) and message_id not in original_message_ids and message_id not in seen_message_ids:
                    seen_message_ids.add(message_id)
                    external_tool_result_message_ids.append(message_id)
        for marker_id in ui_only_marker_ids:
            if marker_id not in seen_message_ids:
                seen_message_ids.add(marker_id)
                external_tool_result_message_ids.append(marker_id)
        state["external_tool_result_message_ids"] = external_tool_result_message_ids

    if message_work_id is None and ui_only_marker_ids and bool(state.get("show_tool_calls", True)) and session.show_tool_calls:
        latest_marker_id = max(ui_only_marker_ids)
        results_event_id = f"external-work-results:{work.id}:{latest_marker_id}"
        await session_event_crud.publish(
            db,
            dedupe_key=results_event_id,
            uid=work.uid,
            session_id=work.session_id,
            event={
                "type": "tool_results_update",
                "event_id": results_event_id,
                "session_id": work.session_id,
                "work_id": work.id,
                "messages": message_snapshots,
            },
            commit=False,
        )
    return marker_ids


async def prepare_external_work_resume(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    checkpoint: dict[str, Any],
) -> dict[str, Any]:
    # 校验当前工作占用与外部结果，保存标记消息并更新检查点及恢复上下文。
    if checkpoint.get("deferred_external_results") is not True:
        return checkpoint

    claim_info = getattr(db, "info", {}).get(SESSION_REPLY_WORK_CLAIM_INFO_KEY)
    if not isinstance(claim_info, (tuple, list)) or len(claim_info) != 2 or not _is_positive_int(claim_info[0]) or not isinstance(claim_info[1], str) or not claim_info[1].strip():
        raise ValueError(_unknown_error())
    work_id, worker_id = claim_info
    await ensure_session_reply_work_claim(db)
    work = await session_reply_work_item_crud.get(db, work_id)
    if work is None:
        raise ValueError(_unknown_error())
    await db.refresh(work)
    if work.uid != uid or work.session_id != session_id or work.profile_id != profile_id or _status_value(work.status) != SessionReplyWorkStatus.RUNNING.value or work.locked_by != worker_id:
        raise ValueError(_unknown_error())

    state = dict(work.execution_state) if isinstance(work.execution_state, dict) else {}
    payloads = state.get("external_resume_context")
    if not isinstance(payloads, list) or not payloads:
        raise ValueError(_unknown_error())
    for payload in payloads:
        if (
            not isinstance(payload, dict)
            or payload.get("type") != "background_tool_result"
            or not _is_positive_int(payload.get("task_id"))
            or "task" not in payload
            or not isinstance(payload.get("instruction"), str)
            or not payload["instruction"].strip()
            or (payload.get("ui_only") is True and not _is_positive_int(payload.get("original_tool_result_message_id")))
        ):
            raise ValueError(_unknown_error())
        tool_call = payload.get("tool_call")
        if not isinstance(tool_call, dict) or not isinstance(tool_call.get("id"), str) or not tool_call["id"].strip() or not isinstance(tool_call.get("name"), str) or not tool_call["name"].strip() or not isinstance(tool_call.get("arguments"), dict):
            raise ValueError(_unknown_error())

    marker_ids = await _persist_external_work_markers(db, work=work, state=state, payloads=payloads)
    if not marker_ids:
        raise ValueError(_unknown_error())
    new_checkpoint = dict(checkpoint)
    new_checkpoint.pop("deferred_external_results", None)
    new_checkpoint["pending_resume_message_ids"] = list(
        dict.fromkeys(
            [
                *new_checkpoint.get("pending_resume_message_ids", []),
                *marker_ids,
            ]
        )
    )
    if isinstance(state.get("frozen_context_message_ids"), list):
        checkpoint_messages = new_checkpoint.get("messages")
        had_checkpoint_messages = isinstance(checkpoint_messages, list) and bool(checkpoint_messages)
        if had_checkpoint_messages:
            resume_messages = [InternalMessage.model_validate(item) for item in checkpoint_messages]
        else:
            frozen_context = await session_reply_work_item_crud.get_frozen_context(db, work)
            resume_messages = [InternalMessage.model_validate(item) for item in frozen_context]
        existing_ids = {message.id for message in resume_messages if isinstance(message.id, int) and not isinstance(message.id, bool)}
        for marker_id in marker_ids:
            if marker_id in existing_ids:
                continue
            marker = await message_crud.get(db, marker_id)
            if marker is None:
                raise ValueError(_unknown_error())
            parsed = parse_db_messages_to_internal([marker])
            if not parsed:
                raise ValueError(_unknown_error())
            resume_messages.extend(parsed)
            existing_ids.add(marker_id)
        new_checkpoint["messages"] = [message.model_dump(mode="json", exclude_none=True) for message in resume_messages]
        new_checkpoint["reload_history"] = not had_checkpoint_messages
    else:
        new_checkpoint.update(
            {
                "context_summary_trigger_mode": "user_message",
                "context_summary_fixed_upper_message_id": max(marker_ids),
            }
        )
    updated = await session_reply_work_item_crud.update_claimed(
        db,
        work_id=work_id,
        worker_id=worker_id,
        values={"execution_state": state},
        checkpoint=new_checkpoint,
        commit=False,
    )
    if not updated:
        raise ValueError(_unknown_error())
    work.execution_state = state
    return new_checkpoint


async def _resume_waiting(work_id: int, uid: str, session_id: str, identity: str) -> bool:
    # 在事务内收集完成结果，更新回执、检查点及事件，并唤醒原回复或登记中断。
    async with AsyncSessionLocal() as db:
        try:
            work = await external_work_crud.lock_waiting(db, work_id=work_id, uid=uid, session_id=session_id, identity=identity)
            if work is None:
                await db.rollback()
                return False
            await _load_work_session(db, work)
            message_work_id = await session_reply_work_item_crud.get_message_work_id(db, work)
            state = dict(work.execution_state) if isinstance(work.execution_state, dict) else {}
            pending_tools = state.get("pending_tools", [])
            terminal_watch_waits = state.get("terminal_watch_waits")
            pending_tools = pending_tools if isinstance(pending_tools, list) else []
            terminal_watch_waits = terminal_watch_waits if isinstance(terminal_watch_waits, list) else []
            raw_slots = [*pending_tools, *[item for item in terminal_watch_waits if not (isinstance(item, dict) and item.get("terminal_auto_watch") is True)]]
            if not raw_slots:
                if terminal_watch_waits:
                    await db.rollback()
                    return False
                raise ValueError(_unknown_error())

            slots = [_slot(item) for item in raw_slots]
            seen_task_ids: set[int] = set()
            seen_call_ids: set[str] = set()
            task_entries: list[tuple[dict[str, Any], tuple[int, str, str, int, str | None], BackgroundTask]] = []
            for raw_slot, slot in zip(raw_slots, slots):
                task_id, call_id, name, _message_id, _response_id = slot
                if task_id in seen_task_ids or call_id in seen_call_ids:
                    raise ValueError(_unknown_error())
                seen_task_ids.add(task_id)
                seen_call_ids.add(call_id)
                task = await background_task_crud.get(db, task_id)
                extra = task.extra if task is not None and isinstance(task.extra, dict) else {}
                if task is None or task.uid != uid or task.session_id != session_id or task.profile_id != work.profile_id or extra.get("origin_work_id") != work.id or extra.get("origin_work_identity") != work.dedupe_key or task.tool_call_id != call_id or task.tool_name != name:
                    raise ValueError(_unknown_error())
                task_entries.append((raw_slot, slot, task))
            ready_task_entries = [entry for entry in task_entries if _status_value(entry[2].status) not in _PENDING_STATUSES]
            if not ready_task_entries:
                await db.rollback()
                return False
            consumed_slot_keys = {(slot[1][0], slot[1][1]) for slot in ready_task_entries}
            interrupted = any(isinstance(task.extra, dict) and task.extra.get("restart_interrupted") is True for _raw_slot, _slot_data, task in ready_task_entries)

            marker_payloads: list[dict[str, Any]] = []
            result_entries: list[tuple[tuple[int, str, str, int, str | None], str, str]] = []
            for raw_slot, slot, task in ready_task_entries:
                marker_payload, result_text, original_call_id = await build_external_work_result(db, work=work, slot=raw_slot, task=task)
                marker_payloads.append(marker_payload)
                result_entries.append((slot, original_call_id, result_text))

            if message_work_id is None and bool(state.get("show_tool_calls")):
                sequence_no = await session_reply_stream_event_crud.get_latest_sequence(db, work_id=work.id)
                for slot, original_call_id, result_text in result_entries:
                    sequence_no += 1
                    await session_reply_stream_event_crud.publish(
                        db,
                        work_id=work.id,
                        sequence_no=sequence_no,
                        event={"type": "tool_end", "work_id": work.id, "work_sequence_no": work.sequence_no, "session_id": session_id, "event_sequence_no": sequence_no, "tool_call_id": original_call_id, "name": slot[2], "result": result_text, "response_id": slot[4]},
                        commit=False,
                    )

            if interrupted:
                marker_ids = await _persist_external_work_markers(db, work=work, state=state, payloads=marker_payloads)
                latest_marker_id = max(marker_ids)
                _remove_consumed_slots(state, consumed_slot_keys)
                state.pop("active_audit_execution", None)
                state.pop("external_resume_context", None)
                state.pop("external_resume_pending", None)
                if not await external_work_crud.interrupt_waiting(db, work=work, execution_state=state, error=_unknown_error(), commit=False):
                    await db.rollback()
                    return False
                await session_reply_work_item_crud.delete_checkpoint(db, work.id)
                await session_event_crud.publish(db, dedupe_key=f"external-work-interrupted:{work.id}:{latest_marker_id}", uid=uid, session_id=session_id, event={"type": "work_ready", "session_id": session_id, "work_id": work.id}, commit=False)
                await refresh_chat_history_cache(db, uid=uid)
                await db.commit()
                return True

            checkpoint_raw = await session_reply_work_item_crud.get_checkpoint(db, work.id)
            checkpoint = dict(checkpoint_raw) if isinstance(checkpoint_raw, dict) else {}
            from app.core.utils.assistant_files import merge_assistant_files
            from app.core.utils.dispatcher.helpers import extract_files_to_user

            for _slot_data, original_call_id, result_text in result_entries:
                files = extract_files_to_user([InternalMessage(role=MessageRole.TOOL, tool_call_id=original_call_id, content=result_text)])
                if files:
                    checkpoint["files_to_user"] = merge_assistant_files(checkpoint.get("files_to_user", []), files)
            checkpoint.pop("external_resume_messages", None)
            if isinstance(state.get("frozen_context_message_ids"), list):
                checkpoint.update(
                    {
                        "turn_messages": [],
                        "reload_history": True,
                        "deferred_external_results": True,
                    }
                )
            else:
                checkpoint.update(
                    {
                        "messages": [],
                        "turn_messages": [],
                        "reload_history": True,
                        "deferred_external_results": True,
                    }
                )
            _remove_consumed_slots(state, consumed_slot_keys)
            state.pop("active_audit_execution", None)
            state["external_resume_pending"] = True
            state["external_resume_context"] = marker_payloads

            if not await external_work_crud.wake_waiting(db, work=work, execution_state=state, commit=False):
                await db.rollback()
                return False
            await session_reply_work_item_crud.save_checkpoint(db, work.id, checkpoint)
            latest_task_id = max(slot[0] for slot, _call_id, _result_text in result_entries)
            await session_event_crud.publish(db, dedupe_key=f"external-work-ready:{work.id}:{latest_task_id}", uid=uid, session_id=session_id, event={"type": "work_ready", "session_id": session_id, "work_id": work.id}, commit=False)
            await db.commit()
            return True
        except Exception:
            await db.rollback()
            raise


async def _origin_work_status(
    db: Any,
    *,
    work_id: int,
    uid: str,
    session_id: str,
    profile_id: int,
    identity: str,
) -> Any:
    # 核对原工作范围与身份后读取最新状态。
    work = await session_reply_work_item_crud.get(db, work_id)
    if work is None or work.uid != uid or work.session_id != session_id or work.profile_id != profile_id or work.dedupe_key != identity:
        return None
    await db.refresh(work)
    return _status_value(work.status)


async def _is_active_received_owner(
    db: AsyncSession,
    *,
    owner: Any,
    uid: str,
    session_id: str,
    profile_id: int,
) -> bool:
    # 校验结果接收方的身份和工作序号，判断其是否仍可处理该结果。
    if not isinstance(owner, dict) or owner.get("status") != "received":
        return False
    owner_work_id = owner.get("work_id")
    owner_identity = owner.get("identity")
    owner_sequence_no = owner.get("sequence_no")
    if not _is_positive_int(owner_work_id) or not isinstance(owner_identity, str) or not owner_identity.strip() or not isinstance(owner_sequence_no, int) or isinstance(owner_sequence_no, bool):
        return False
    owner_work = await session_reply_work_item_crud.get(db, owner_work_id)
    if owner_work is None:
        return False
    await db.refresh(owner_work)
    return (
        owner_work.uid == uid
        and owner_work.session_id == session_id
        and owner_work.profile_id == profile_id
        and owner_work.dedupe_key == owner_identity
        and owner_work.sequence_no == owner_sequence_no
        and _status_value(owner_work.status)
        in {
            SessionReplyWorkStatus.READY_FOR_LLM.value,
            SessionReplyWorkStatus.RUNNING.value,
            SessionReplyWorkStatus.WAITING_EXTERNAL_WORK.value,
        }
    )


async def resume_external_work_for_task(task_id: int) -> bool:
    # 按任务来源路由终端观察结果或恢复原回复，返回恢复处理结果。
    async with AsyncSessionLocal() as db:
        task = await background_task_crud.get(db, task_id)
        if task is None:
            return False
        extra = task.extra if isinstance(task.extra, dict) else {}
        work_id, identity = extra.get("origin_work_id"), extra.get("origin_work_identity")
        if not _is_positive_int(work_id) or not isinstance(identity, str) or not identity.strip():
            return False
        uid, session_id, profile_id = task.uid, task.session_id, task.profile_id

        if extra.get("auto_terminal_watch") is True:
            if (
                _status_value(task.status) not in {BackgroundTaskStatus.SUCCEEDED.value, BackgroundTaskStatus.FAILED.value}
                or task.auto_reply is not True
                or _status_value(task.reply_status)
                not in {
                    BackgroundTaskReplyStatus.PENDING.value,
                    BackgroundTaskReplyStatus.RUNNING.value,
                }
            ):
                return False
            from app.core.background_tasks.terminal_watch_reply import route_terminal_auto_watch_reply

            before_status = await _origin_work_status(db, work_id=work_id, uid=uid, session_id=session_id, profile_id=profile_id, identity=identity)
            await route_terminal_auto_watch_reply(db, task)
            after_status = await _origin_work_status(db, work_id=work_id, uid=uid, session_id=session_id, profile_id=profile_id, identity=identity)
            return before_status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK.value and after_status == SessionReplyWorkStatus.READY_FOR_LLM.value

        if extra.get("terminal_watch_subscription") is True:
            from app.core.background_tasks.terminal_watch_reply import route_terminal_auto_watch_reply

            pending_results = await background_task_crud.list_pending_terminal_watch_results(
                db,
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                origin_work_id=work_id,
                origin_work_identity=identity,
            )
            if not (_status_value(task.status) in {BackgroundTaskStatus.CANCELLED.value, BackgroundTaskStatus.FAILED.value} and not pending_results):
                before_status = await _origin_work_status(db, work_id=work_id, uid=uid, session_id=session_id, profile_id=profile_id, identity=identity)
                for pending_result in pending_results:
                    await route_terminal_auto_watch_reply(db, pending_result)
                after_status = await _origin_work_status(db, work_id=work_id, uid=uid, session_id=session_id, profile_id=profile_id, identity=identity)
                return before_status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK.value and after_status == SessionReplyWorkStatus.READY_FOR_LLM.value

        if extra.get("auto_terminal_watch") is not True and extra.get("terminal_watch_subscription") is not True:
            work = await session_reply_work_item_crud.get(db, work_id)
            if work is not None:
                await db.refresh(work)
                if (
                    work.uid == uid
                    and work.session_id == session_id
                    and work.profile_id == profile_id
                    and work.dedupe_key == identity
                    and _status_value(work.status) == SessionReplyWorkStatus.SUCCEEDED.value
                    and _status_value(task.status)
                    in {
                        BackgroundTaskStatus.SUCCEEDED.value,
                        BackgroundTaskStatus.FAILED.value,
                        BackgroundTaskStatus.CANCELLED.value,
                    }
                ):
                    state = work.execution_state if isinstance(work.execution_state, dict) else {}
                    has_pending_slot = any(isinstance(slot, dict) and slot.get("task_id") == task.id for state_key in ("pending_tools", "terminal_watch_waits") for slot in (state.get(state_key) if isinstance(state.get(state_key), list) else []))
                    if has_pending_slot:
                        owner = extra.get("reply_owner")
                        owner_status = owner.get("status") if isinstance(owner, dict) else None
                        active_received_owner = await _is_active_received_owner(
                            db,
                            owner=owner,
                            uid=uid,
                            session_id=session_id,
                            profile_id=profile_id,
                        )
                        if owner_status != "handled" and not active_received_owner:
                            if await external_work_crud.reopen_completed_waiting(db, work=work):
                                await db.commit()

    return await _resume_waiting(work_id, uid, session_id, identity)


async def recover_interrupted_external_work() -> int:
    # 登记中断任务的执行未知结果，同步审计状态并补查等待回复，返回中断任务数量。
    cutoff = get_local_time()
    async with AsyncSessionLocal() as db:
        interrupted = await interrupt_background_tasks(db, before=cutoff)
        audit_record_ids: list[int] = []
        seen_audit_record_ids: set[int] = set()
        for _task_id, audit_record_id, execution_id in interrupted:
            if audit_record_id is None or execution_id is None:
                continue
            execution = await audit_crud.get_execution_record(db, execution_id)
            if execution is None:
                continue
            await audit_crud.mark_execution_unknown(
                db,
                audit_record_id=audit_record_id,
                claim_token=execution.claim_token,
                execution_record_id=execution_id,
                error_reason=_unknown_error(),
                commit=False,
            )
            if audit_record_id not in seen_audit_record_ids:
                seen_audit_record_ids.add(audit_record_id)
                audit_record_ids.append(audit_record_id)
        await db.commit()
        for audit_record_id in audit_record_ids:
            await update_confirmation_message_status(db, audit_record_id=audit_record_id)
    await reconcile_external_work()
    return len(interrupted)


async def reconcile_external_work() -> int:
    # 分页检查等待后台结果的工作，按任务尝试恢复并返回恢复数量。
    resumed_count, after_id = 0, 0
    while True:
        async with AsyncSessionLocal() as db:
            works = await external_work_crud.list_waiting(db, limit=100, after_id=after_id)
        if not works:
            break
        for work in works:
            if work.id is None:
                continue
            after_id = max(after_id, work.id)
            try:
                state = work.execution_state if isinstance(work.execution_state, dict) else {}
                task_ids: list[int] = []
                seen_task_ids: set[int] = set()
                for state_key in ("pending_tools", "terminal_watch_waits"):
                    raw_slots = state.get(state_key)
                    if not isinstance(raw_slots, list):
                        continue
                    for slot in raw_slots:
                        task_id = slot.get("task_id") if isinstance(slot, dict) else None
                        if _is_positive_int(task_id) and task_id not in seen_task_ids:
                            seen_task_ids.add(task_id)
                            task_ids.append(task_id)
                for task_id in task_ids:
                    try:
                        resumed = await resume_external_work_for_task(task_id)
                    except Exception:
                        logger.bind(work_id=work.id, task_id=task_id, uid=work.uid, session_id=work.session_id).exception("External work task reconciliation failed")
                        continue
                    if resumed:
                        resumed_count += 1
                        break
            except Exception:
                logger.bind(work_id=work.id, uid=work.uid, session_id=work.session_id).exception("External work reconciliation failed")
        if len(works) < 100:
            break
    return resumed_count
