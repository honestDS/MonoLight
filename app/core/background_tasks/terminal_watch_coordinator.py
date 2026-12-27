"""
负责终端自动观察任务、显式观察订阅及按工作隔离的输出等待协调。
保存观察轮次、进程结束与失联结果，生成交付记录并安排后续观察；结果回复由专用路由处理。
"""

import hashlib
from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    SHELL_TOOL_NAME,
    TERMINAL_WATCH_CONTINUABLE_EVENTS,
    TERMINAL_WATCH_OUTPUT_EVENTS,
    TERMINAL_WATCH_TOOL_NAME,
)
from app.core.crud.audit.audit import audit_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.terminal_watch import get_terminal_watch_deliveries, terminal_watch_reply_crud
from app.core.crud.task.background import background_task_crud
from app.core.crud.terminal.session import terminal_session_crud
from app.core.log import get_logger
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.core.terminal.schemas import TERMINAL_SESSION_FINAL_STATUSES, TerminalSessionStatus
from app.core.utils.background_task_result import build_background_task_success_result
from app.core.utils.dispatcher.frozen_context import capture_frozen_context_messages, serialize_frozen_context_messages
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.core.utils.time import get_local_time
from app.models.background_task import BackgroundTask, BackgroundTaskReplyMode, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.message import InternalMessage, MessageRole, MessageType
from app.models.session_reply_work_item import SessionReplyWorkItem
from app.models.terminal_session import TerminalSession

__all__ = [
    "complete_terminal_watch_round",
    "create_terminal_auto_watch",
    "create_terminal_watch_subscription",
    "persist_terminal_completion",
    "persist_terminal_loss",
    "remove_terminal_output_waiters_for_work",
]


def _is_non_negative_int(value: Any) -> bool:
    # 判断偏移值是否为非负整数，并排除布尔值。
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _serialize_terminal_request_message(message: InternalMessage) -> dict[str, Any]:
    # 提取用户请求的身份、角色、正文和附件，生成快照。
    serialized = message.model_dump(mode="json", exclude_none=True)
    return {key: serialized[key] for key in ("id", "role", "content", "attachments") if key in serialized}


async def _find_terminal_creator_shell_tool_call(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    uid: str,
    session_id: str,
    profile_id: int,
    candidate_message_ids: list[Any],
) -> InternalMessage | None:
    # 从候选消息中核对并定位创建终端的 Shell 调用消息。
    for message_id in candidate_message_ids:
        if not isinstance(message_id, int) or isinstance(message_id, bool) or message_id <= 0:
            continue
        message = await message_crud.get(db, message_id)
        if message is None or message.uid != uid or message.session_id != session_id or message.profile_id != profile_id or message.role != MessageRole.ASSISTANT or message.type != MessageType.TOOL_CALL:
            continue
        parsed_messages = parse_db_messages_to_internal([message])
        if not parsed_messages:
            continue
        parsed_message = parsed_messages[0]
        if not isinstance(parsed_message.id, int) or isinstance(parsed_message.id, bool) or parsed_message.id <= 0 or parsed_message.role != MessageRole.ASSISTANT or parsed_message.type != MessageType.TOOL_CALL:
            continue
        for tool_call in parsed_message.tool_calls or []:
            if tool_call.id == terminal_session.original_tool_call_id and tool_call.name == SHELL_TOOL_NAME:
                return parsed_message
    return None


async def _find_audited_terminal_creator_shell_tool_call(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    uid: str,
    session_id: str,
    profile_id: int,
) -> InternalMessage | None:
    # 沿终端关联的审计记录定位创建终端的 Shell 调用消息。
    audit_record_id = terminal_session.audit_record_id
    if not isinstance(audit_record_id, int) or isinstance(audit_record_id, bool) or audit_record_id <= 0:
        return None
    audit_record = await audit_crud.get_record(db, audit_record_id)
    if audit_record is None or audit_record.uid != uid or audit_record.session_id != session_id:
        return None
    return await _find_terminal_creator_shell_tool_call(
        db,
        terminal_session=terminal_session,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        candidate_message_ids=[audit_record.source_assistant_message_id],
    )


async def _find_terminal_request_context_before(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    before_message_id: int,
) -> dict[str, Any] | None:
    # 从指定消息之前的同范围历史中读取用户请求快照。
    history = await message_crud.get_history_backward_by_id(
        db,
        session_id=session_id,
        uid=uid,
        before_id=before_message_id,
        limit=200,
    )
    for message in history:
        if not isinstance(message.id, int) or isinstance(message.id, bool) or message.id >= before_message_id:
            continue
        if message.uid != uid or message.session_id != session_id or message.profile_id != profile_id:
            continue
        if message.role != MessageRole.USER or message.type != MessageType.TEXT:
            continue
        parsed_messages = parse_db_messages_to_internal([message])
        if not parsed_messages or parsed_messages[0].role != MessageRole.USER:
            return None
        return _serialize_terminal_request_message(parsed_messages[0])
    return None


async def _build_terminal_creator_background(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    uid: str,
    session_id: str,
    profile_id: int,
    origin_work: SessionReplyWorkItem | None,
    origin_state: dict[str, Any],
    request_context: list[dict[str, Any]],
    frozen_context_messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], Any, list[dict[str, Any]]]:
    # 仅按终端创建工作的来源还原用户请求、创建目的和冻结上下文。
    if origin_work is None:
        return [], None, []
    is_independent_work = (await session_reply_work_item_crud.get_message_work_id(db, origin_work)) is not None
    audit_record_id = terminal_session.audit_record_id
    has_audit_source = isinstance(audit_record_id, int) and not isinstance(audit_record_id, bool) and audit_record_id > 0
    tool_call_message = None
    if has_audit_source:
        tool_call_message = await _find_audited_terminal_creator_shell_tool_call(
            db,
            terminal_session=terminal_session,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
        )
    if not has_audit_source:
        tool_call_message_ids = origin_state.get("tool_call_message_ids")
        tool_call_message_ids = tool_call_message_ids if isinstance(tool_call_message_ids, list) else []
        tool_call_message = await _find_terminal_creator_shell_tool_call(
            db,
            terminal_session=terminal_session,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            candidate_message_ids=tool_call_message_ids,
        )
    purpose = tool_call_message.content if tool_call_message is not None else None
    if is_independent_work:
        return request_context, purpose, frozen_context_messages
    source_message_id = tool_call_message.id if tool_call_message is not None else None
    if not request_context and isinstance(source_message_id, int) and not isinstance(source_message_id, bool) and source_message_id > 0:
        preceding_request = await _find_terminal_request_context_before(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            before_message_id=source_message_id,
        )
        request_context.extend([preceding_request] if preceding_request is not None else [])
    input_message_ids = [message.get("id") for message in request_context if isinstance(message, dict) and isinstance(message.get("id"), int) and not isinstance(message.get("id"), bool) and message.get("id") > 0]
    context_upper_message_id = source_message_id if isinstance(source_message_id, int) and not isinstance(source_message_id, bool) and source_message_id > 0 else max(input_message_ids, default=None)
    if not frozen_context_messages and context_upper_message_id is not None:
        frozen_context_messages = await capture_frozen_context_messages(
            db,
            session_id=session_id,
            uid=uid,
            before_id=context_upper_message_id + 1,
        )
    return request_context, purpose, frozen_context_messages


async def _load_terminal_watch_origin_context(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    origin_work_id: int | None,
    origin_work_identity: str | None,
) -> tuple[SessionReplyWorkItem | None, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    # 校验原工作身份与范围，并读取来源状态、用户请求和冻结上下文。
    if not isinstance(origin_work_id, int) or isinstance(origin_work_id, bool) or origin_work_id <= 0:
        return None, {}, [], []
    if not isinstance(origin_work_identity, str) or not origin_work_identity.strip():
        return None, {}, [], []
    candidate_work = await session_reply_work_item_crud.get(db, origin_work_id)
    if candidate_work is None:
        return None, {}, [], []
    if candidate_work.uid != uid or candidate_work.session_id != session_id or candidate_work.profile_id != profile_id or candidate_work.dedupe_key != origin_work_identity:
        return None, {}, [], []

    origin_state = candidate_work.execution_state if isinstance(candidate_work.execution_state, dict) else {}
    origin_checkpoint = await session_reply_work_item_crud.get_checkpoint(db, candidate_work.id)
    has_checkpoint_messages = isinstance(origin_checkpoint, dict) and isinstance(origin_checkpoint.get("messages"), list) and bool(origin_checkpoint["messages"])
    frozen_context_messages: list[dict[str, Any]] = []
    if has_checkpoint_messages:
        frozen_context_messages = serialize_frozen_context_messages(origin_checkpoint["messages"])
    if not has_checkpoint_messages and isinstance(origin_state.get("frozen_context_message_ids"), list):
        frozen_context_messages = serialize_frozen_context_messages(await session_reply_work_item_crud.get_frozen_context(db, candidate_work))

    request_context: list[dict[str, Any]] = []
    for message_id in candidate_work.input_message_ids or []:
        if not isinstance(message_id, int) or isinstance(message_id, bool) or message_id <= 0:
            continue
        message = await message_crud.get(db, message_id)
        if message is None or message.uid != uid or message.session_id != session_id or message.profile_id != profile_id or message.role != MessageRole.USER or message.type != MessageType.TEXT:
            continue
        parsed_messages = parse_db_messages_to_internal([message])
        if parsed_messages and parsed_messages[0].role == MessageRole.USER:
            request_context.append(_serialize_terminal_request_message(parsed_messages[0]))
    return candidate_work, origin_state, request_context, frozen_context_messages


async def _build_terminal_watch_background(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    uid: str,
    session_id: str,
    profile_id: int,
    origin_work_id: int | None,
    origin_work_identity: str | None,
    creator_only: bool = False,
) -> tuple[list[dict[str, Any]], Any, list[dict[str, Any]]]:
    # 组合原工作与终端创建历史，构建观察任务的请求、目的及冻结上下文。
    origin_work, origin_state, request_context, frozen_context_messages = await _load_terminal_watch_origin_context(
        db,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        origin_work_id=origin_work_id,
        origin_work_identity=origin_work_identity,
    )

    if creator_only:
        return await _build_terminal_creator_background(
            db,
            terminal_session=terminal_session,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            origin_work=origin_work,
            origin_state=origin_state,
            request_context=request_context,
            frozen_context_messages=frozen_context_messages,
        )

    history = await message_crud.get_history_backward_by_id(
        db,
        session_id=session_id,
        uid=uid,
        limit=200,
    )
    parsed_history = parse_db_messages_to_internal(history)
    tool_call_message = next(
        (message for message in parsed_history if message.role == MessageRole.ASSISTANT and message.tool_calls and any(tool_call.id == terminal_session.original_tool_call_id for tool_call in message.tool_calls)),
        None,
    )
    purpose = tool_call_message.content if tool_call_message is not None else None
    if not request_context and tool_call_message is not None and isinstance(tool_call_message.id, int) and not isinstance(tool_call_message.id, bool):
        preceding_user = max(
            (
                message
                for message in history
                if isinstance(message.id, int) and not isinstance(message.id, bool) and message.id < tool_call_message.id and message.uid == uid and message.session_id == session_id and message.profile_id == profile_id and message.role == MessageRole.USER and message.type == MessageType.TEXT
            ),
            key=lambda message: message.id,
            default=None,
        )
        if preceding_user is not None:
            parsed_messages = parse_db_messages_to_internal([preceding_user])
            if parsed_messages and parsed_messages[0].role == MessageRole.USER:
                request_context.append(_serialize_terminal_request_message(parsed_messages[0]))
    if not frozen_context_messages:
        related_ids = [message.id for message in parsed_history if isinstance(message.id, int) and not isinstance(message.id, bool) and (message is tool_call_message or (message.role == MessageRole.TOOL and message.tool_call_id == terminal_session.original_tool_call_id))]
        if not related_ids:
            related_ids = [message.get("id") for message in request_context if isinstance(message, dict) and isinstance(message.get("id"), int) and not isinstance(message.get("id"), bool)]
        if related_ids:
            frozen_context_messages = await capture_frozen_context_messages(
                db,
                session_id=session_id,
                uid=uid,
                before_id=max(related_ids) + 1,
            )
    return request_context, purpose, frozen_context_messages


def _inherit_terminal_watch_background(extra: Any) -> tuple[list[dict[str, Any]], Any, list[dict[str, Any]]]:
    # 从前一观察任务继承用户请求、目的和冻结上下文副本。
    source = extra if isinstance(extra, dict) else {}
    request_context = source.get("request_context")
    frozen_context_messages = source.get("frozen_context_messages")
    return (
        list(request_context) if isinstance(request_context, list) else [],
        source.get("purpose"),
        serialize_frozen_context_messages(frozen_context_messages),
    )


def _split_terminal_output_waiters(
    extra: Any,
    content: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    # 按本轮输出覆盖范围和各工作起点划分已满足与继续等待的输出等待项。
    source = extra if isinstance(extra, dict) else {}
    raw_waiters = source.get("output_waiters")
    if not isinstance(raw_waiters, dict):
        return {}, {}
    completed: dict[str, dict[str, Any]] = {}
    remaining: dict[str, dict[str, Any]] = {}
    matched = content.get("event") in TERMINAL_WATCH_OUTPUT_EVENTS and content.get("matched") is True
    next_offset = content.get("next_offset")
    start_offset = content.get("start_offset")
    oldest_available_offset = content.get("oldest_available_offset")
    output = content.get("output")
    output_byte_length = len(output.encode("utf-8")) if matched and isinstance(output, str) else None
    waiter_results = source.get("output_waiter_results")
    for work_id, waiter in raw_waiters.items():
        if not isinstance(work_id, str) or not work_id.isdecimal() or not isinstance(waiter, dict):
            continue
        identity = waiter.get("identity")
        after_offset = waiter.get("after_offset")
        if not isinstance(identity, str) or not identity.strip() or not _is_non_negative_int(after_offset):
            continue
        if not matched or not _is_non_negative_int(next_offset) or next_offset <= after_offset:
            remaining[work_id] = waiter
            continue
        if _is_non_negative_int(start_offset) and _is_non_negative_int(oldest_available_offset) and start_offset > max(after_offset, oldest_available_offset):
            remaining[work_id] = waiter
            continue
        waiter_result = waiter_results.get(work_id) if isinstance(waiter_results, dict) else None
        if (
            _is_non_negative_int(start_offset)
            and start_offset < after_offset < next_offset
            and output_byte_length is not None
            and output_byte_length != next_offset - start_offset
            and (not isinstance(waiter_result, dict) or waiter_result.get("output_read_error") is True or waiter_result.get("identity") != identity or not _is_non_negative_int(waiter_result.get("after_offset")) or waiter_result.get("after_offset") != after_offset)
        ):
            remaining[work_id] = waiter
            continue
        completed[work_id] = waiter
    return completed, remaining


def _earliest_terminal_output_offset(waiters: dict[str, dict[str, Any]]) -> int:
    # 取得输出等待项中最早的读取偏移。
    offsets: list[int] = []
    for waiter in waiters.values():
        offsets.append(waiter["after_offset"])
    return min(offsets)


def _extract_terminal_output_waiter_results(task: BackgroundTask, content: dict[str, Any]) -> dict[str, Any]:
    # 提取并存储工作专属输出及字节信息，返回移除内部字段的公共结果。
    clean_content = dict(content)
    waiter_results = clean_content.pop("_output_waiter_results", None)
    output_bytes = clean_content.pop("_terminal_output_bytes", None)
    has_waiter_results = isinstance(waiter_results, dict) and bool(waiter_results)
    has_output_bytes = isinstance(output_bytes, str) and bool(output_bytes)
    task_extra = dict(task.extra) if isinstance(task.extra, dict) else {}
    if has_waiter_results:
        task_extra["output_waiter_results"] = waiter_results
    if has_output_bytes:
        task_extra["terminal_output_bytes"] = output_bytes
    if has_waiter_results or has_output_bytes:
        task.extra = task_extra
    return clean_content


def _clear_terminal_watch_background_context(extra: dict[str, Any]) -> None:
    # 清空共享观察任务中的请求、目的和冻结上下文，避免沿用单一工作的上下文。
    extra["request_context"] = []
    extra["purpose"] = None
    extra.pop("frozen_context_messages", None)


def _update_active_terminal_watch_arguments(
    active_watch: BackgroundTask,
    *,
    after_offset: int,
    condition: Literal["output", "process_exit"],
    output_waiters: dict[str, dict[str, Any]],
) -> None:
    # 合并输出观察读取起点，并按等待项调整活动任务参数。
    active_arguments = dict(active_watch.arguments) if isinstance(active_watch.arguments, dict) else {}
    if condition == "output" and active_arguments.get("condition") == "output":
        after_offset = min(active_arguments["after_offset"], after_offset)
    if condition == "output" and output_waiters:
        after_offset = _earliest_terminal_output_offset(output_waiters)
    if condition == "output":
        active_arguments.update({"after_offset": after_offset, "condition": condition})
        active_watch.arguments = active_arguments


def _merge_active_terminal_watch(
    active_watch: BackgroundTask,
    *,
    after_offset: int,
    condition: Literal["output", "process_exit"],
    output_waiters: dict[str, dict[str, Any]],
    origin_work_id: int | None,
    origin_work_identity: str | None,
    update_origin: bool,
) -> None:
    # 将新输出等待项及可选来源工作合入活动观察任务，同步读取起点和上下文范围。
    active_extra = dict(active_watch.extra) if isinstance(active_watch.extra, dict) else {}
    _, active_waiters = _split_terminal_output_waiters(active_extra, {})
    for work_id, waiter in output_waiters.items():
        active_waiters[work_id] = waiter
    if active_waiters:
        active_extra["output_waiters"] = active_waiters
    _update_active_terminal_watch_arguments(active_watch, after_offset=after_offset, condition=condition, output_waiters=active_waiters)
    active_arguments = active_watch.arguments if isinstance(active_watch.arguments, dict) else {}
    if active_waiters and active_arguments.get("condition") == "output":
        _clear_terminal_watch_background_context(active_extra)
    if update_origin and isinstance(origin_work_id, int) and not isinstance(origin_work_id, bool) and origin_work_id > 0 and isinstance(origin_work_identity, str) and origin_work_identity.strip():
        active_extra.update(
            {
                "origin_work_id": origin_work_id,
                "origin_work_identity": origin_work_identity,
            }
        )
    if active_extra != active_watch.extra:
        active_watch.extra = active_extra


async def _attach_terminal_output_to_final_result(
    db: AsyncSession,
    task: BackgroundTask,
    *,
    work_id: int,
    identity: str,
    after_offset: int,
) -> BackgroundTask | None:
    # 为已有结束结果登记工作专属输出和交付记录，恢复待回传状态。
    task = await terminal_watch_reply_crud.lock_result(db, task)
    if task is None:
        return None
    await db.refresh(task)
    key = str(work_id)
    deliveries = get_terminal_watch_deliveries(task)
    delivery = deliveries.get(key)
    if delivery is not None and delivery["identity"] == identity and delivery["consumed"]:
        return None

    result = task.result if isinstance(task.result, dict) else {}
    content = result.get("content")
    content = content if isinstance(content, dict) else {}
    start = content.get("start_offset")
    end = content.get("next_offset")
    latest = content.get("latest_offset")
    oldest = content.get("oldest_available_offset")
    output = content.get("output")
    if not all(_is_non_negative_int(offset) for offset in (start, end, latest, oldest)) or end < start or not isinstance(output, str):
        return None

    extra = dict(task.extra) if isinstance(task.extra, dict) else {}
    waiters = dict(extra["output_waiters"]) if isinstance(extra.get("output_waiters"), dict) else {}
    results = dict(extra["output_waiter_results"]) if isinstance(extra.get("output_waiter_results"), dict) else {}
    if task.auto_reply is not True:
        deliveries = {}
    waiter = waiters.get(key)
    if isinstance(waiter, dict) and waiter.get("identity") == identity and _is_non_negative_int(waiter.get("after_offset")):
        after_offset = waiter["after_offset"]

    raw_bytes = extra.get("terminal_output_bytes")
    output_bytes = bytes.fromhex(raw_bytes) if isinstance(raw_bytes, str) else output.encode("utf-8")
    work_start = min(end, max(start, after_offset))
    work_output = ""
    if after_offset < end:
        work_output = output_bytes[work_start - start : end - start].decode("utf-8", errors="replace")
    waiters[key] = {"identity": identity, "after_offset": after_offset}
    results[key] = {
        "identity": identity,
        "after_offset": after_offset,
        "output": work_output,
        "start_offset": work_start,
        "next_offset": end,
        "latest_offset": latest,
        "oldest_available_offset": oldest,
        "output_truncated": content.get("output_truncated") is True or work_start > after_offset or end < latest,
    }
    deliveries[key] = {"identity": identity, "consumed": False, "routed": False}
    extra["output_waiters"] = waiters
    extra["output_waiter_results"] = results
    extra["terminal_watch_deliveries"] = deliveries
    extra["terminal_auto_watch_routed"] = False
    _clear_terminal_watch_background_context(extra)
    task.extra = extra
    task.auto_reply = True
    task.reply_status = BackgroundTaskReplyStatus.PENDING
    task.reply_locked_by = None
    task.reply_lock_until = None
    db.add(task)
    await db.flush()
    notify_after_commit(
        db,
        NotificationTopic.BACKGROUND_TASK,
        resource_type="background_task",
        resource_id=task.id,
        uid=task.uid,
        session_id=task.session_id,
        profile_id=task.profile_id,
    )
    return task


async def _finish_terminal_watch_transaction(db: AsyncSession, *, commit: bool) -> None:
    # 按调用参数提交事务或仅刷新当前修改。
    if commit:
        await db.commit()
        return
    await db.flush()


async def _load_previous_terminal_auto_watch(
    db: AsyncSession,
    *,
    previous_task_id: int,
    uid: str,
    session_id: str,
    profile_id: int,
    terminal_session_id: str,
) -> BackgroundTask | None:
    # 校验上一自动观察结果的归属、事件与可继续读取条件。
    previous_task = await background_task_crud.get(db, previous_task_id)
    if previous_task is None:
        return None
    await db.refresh(previous_task)
    previous_extra = previous_task.extra if isinstance(previous_task.extra, dict) else {}
    previous_arguments = previous_task.arguments if isinstance(previous_task.arguments, dict) else {}
    previous_result_data = previous_task.result if isinstance(previous_task.result, dict) else {}
    candidate_content = previous_result_data.get("content")
    if (
        previous_task.uid != uid
        or previous_task.session_id != session_id
        or previous_task.profile_id != profile_id
        or previous_task.tool_name != TERMINAL_WATCH_TOOL_NAME
        or previous_extra.get("terminal_session_id") != terminal_session_id
        or previous_arguments.get("terminal_session_id") != terminal_session_id
        or previous_extra.get("auto_terminal_watch") is not True
        or previous_task.status != BackgroundTaskStatus.SUCCEEDED
        or previous_task.auto_reply is not True
        or not isinstance(candidate_content, dict)
        or candidate_content.get("event") not in TERMINAL_WATCH_CONTINUABLE_EVENTS
        or candidate_content.get("eof") is True
        or not _is_non_negative_int(candidate_content.get("next_offset"))
    ):
        return None
    return previous_task


async def _load_next_terminal_auto_watch(
    db: AsyncSession,
    *,
    next_auto_watch_task_id: int,
    uid: str,
    session_id: str,
    profile_id: int,
    terminal_session_id: str,
) -> BackgroundTask | None:
    # 读取并核对已关联的后续自动观察任务。
    next_task = await background_task_crud.get(db, next_auto_watch_task_id)
    if next_task is None:
        return None
    await db.refresh(next_task)
    next_extra = next_task.extra if isinstance(next_task.extra, dict) else {}
    next_arguments = next_task.arguments if isinstance(next_task.arguments, dict) else {}
    if not (
        next_task.uid == uid
        and next_task.session_id == session_id
        and next_task.profile_id == profile_id
        and next_task.tool_name == TERMINAL_WATCH_TOOL_NAME
        and next_extra.get("auto_terminal_watch") is True
        and next_extra.get("terminal_session_id") == terminal_session_id
        and next_arguments.get("terminal_session_id") == terminal_session_id
    ):
        return None
    return next_task


async def create_terminal_auto_watch(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    terminal_session_id: str,
    after_offset: int,
    condition: Literal["output", "process_exit"] = "process_exit",
    previous_task_id: int | None = None,
    origin_work_id: int | None = None,
    origin_work_identity: str | None = None,
    commit: bool = True,
) -> BackgroundTask | None:
    # 创建或复用自动观察，合并输出等待项，按需复用结束结果并维护前后轮次关联。
    locked = await background_task_crud.lock_terminal_watch(
        db,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        terminal_session_id=terminal_session_id,
    )
    terminal_session = await background_task_crud.get_terminal_watch_session(
        db,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        terminal_session_id=terminal_session_id,
    )
    new_output_origin = previous_task_id is None and condition == "output" and isinstance(origin_work_id, int) and not isinstance(origin_work_id, bool) and origin_work_id > 0 and isinstance(origin_work_identity, str) and bool(origin_work_identity.strip())
    terminal_final = terminal_session is None or terminal_session.status in TERMINAL_SESSION_FINAL_STATUSES
    final_task = None
    if new_output_origin and terminal_final:
        final_task = await background_task_crud.get_latest_terminal_watch_final_result(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            terminal_session_id=terminal_session_id,
        )
    attached_final_task = None
    if final_task is not None:
        attached_final_task = await _attach_terminal_output_to_final_result(
            db,
            final_task,
            work_id=origin_work_id,
            identity=origin_work_identity,
            after_offset=after_offset,
        )
    if final_task is not None:
        await _finish_terminal_watch_transaction(db, commit=commit)
        return attached_final_task

    if not locked or terminal_session is None or (previous_task_id is None and terminal_final and not new_output_origin):
        await _finish_terminal_watch_transaction(db, commit=commit)
        return None

    previous_task: BackgroundTask | None = None
    if previous_task_id is not None:
        previous_task = await _load_previous_terminal_auto_watch(
            db,
            previous_task_id=previous_task_id,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            terminal_session_id=terminal_session_id,
        )
    if previous_task_id is not None and previous_task is None:
        await _finish_terminal_watch_transaction(db, commit=commit)
        return None

    previous_extra: dict[str, Any] = {}
    previous_content: dict[str, Any] | None = None
    if previous_task is not None:
        previous_extra = previous_task.extra if isinstance(previous_task.extra, dict) else {}
        previous_content = previous_task.result["content"]

    next_auto_watch_task_id = previous_extra.get("next_auto_watch_task_id")
    if next_auto_watch_task_id is not None:
        next_task = await _load_next_terminal_auto_watch(
            db,
            next_auto_watch_task_id=next_auto_watch_task_id,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            terminal_session_id=terminal_session_id,
        )
        await _finish_terminal_watch_transaction(db, commit=commit)
        return next_task

    if origin_work_id is None:
        origin_work_id = previous_extra.get("origin_work_id")
    if origin_work_identity is None:
        origin_work_identity = previous_extra.get("origin_work_identity")

    output_waiters: dict[str, dict[str, Any]] = {}
    previous_output_waiters = previous_extra.get("output_waiters")
    inherited_output_waiter_task = isinstance(previous_output_waiters, dict)
    if previous_content is not None:
        _, output_waiters = _split_terminal_output_waiters(previous_extra, previous_content)
    if condition == "output" and previous_task_id is None and isinstance(origin_work_id, int) and not isinstance(origin_work_id, bool) and origin_work_id > 0 and isinstance(origin_work_identity, str) and origin_work_identity.strip():
        output_waiters[str(origin_work_id)] = {"identity": origin_work_identity, "after_offset": after_offset}

    active_watch = await background_task_crud.get_active_terminal_watch(
        db,
        uid,
        session_id,
        terminal_session_id,
        automatic_only=True,
    )
    if active_watch is not None:
        _merge_active_terminal_watch(
            active_watch,
            after_offset=after_offset,
            condition=condition,
            output_waiters=output_waiters,
            origin_work_id=origin_work_id,
            origin_work_identity=origin_work_identity,
            update_origin=previous_task_id is None,
        )
        db.add(active_watch)
    if active_watch is not None:
        await _finish_terminal_watch_transaction(db, commit=commit)
        return active_watch

    cursor = after_offset
    if previous_content is not None and condition != "output":
        cursor = previous_content["next_offset"]
    if condition == "output" and output_waiters:
        cursor = _earliest_terminal_output_offset(output_waiters)
    digest = hashlib.sha256(f"{terminal_session_id}:{cursor}:{previous_task_id}:{condition}".encode()).hexdigest()[:32]
    extra: dict[str, Any] = {
        "source": "terminal_auto_watch",
        "auto_terminal_watch": True,
        "reply_mode": BackgroundTaskReplyMode.RESUME_AGENT.value,
        "terminal_session_id": terminal_session_id,
    }
    isolated_output_waiter_task = inherited_output_waiter_task or bool(output_waiters)
    request_context: list[dict[str, Any]] = []
    purpose: Any = None
    frozen_context_messages: list[dict[str, Any]] = []
    if not isolated_output_waiter_task and previous_task is not None:
        request_context, purpose, frozen_context_messages = _inherit_terminal_watch_background(previous_extra)
    if not isolated_output_waiter_task and previous_task is None:
        request_context, purpose, frozen_context_messages = await _build_terminal_watch_background(
            db,
            terminal_session=terminal_session,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            origin_work_id=origin_work_id,
            origin_work_identity=origin_work_identity,
        )
    extra["request_context"] = request_context
    extra["purpose"] = purpose
    if frozen_context_messages:
        extra["frozen_context_messages"] = frozen_context_messages
    if previous_content is not None and isinstance(previous_content.get("watch_states"), dict):
        extra["watch_states"] = previous_content["watch_states"]
    if isolated_output_waiter_task:
        extra["output_waiters"] = output_waiters
    if isinstance(origin_work_id, int) and not isinstance(origin_work_id, bool) and origin_work_id > 0:
        extra["origin_work_id"] = origin_work_id
    if isinstance(origin_work_identity, str) and origin_work_identity.strip():
        extra["origin_work_identity"] = origin_work_identity
    task = await background_task_crud.create_task(
        db,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        tool_call_id=f"terminal-auto-watch:{digest}",
        tool_name=TERMINAL_WATCH_TOOL_NAME,
        arguments={
            "terminal_session_id": terminal_session_id,
            "after_offset": cursor,
            "condition": condition,
        },
        auto_reply=True,
        extra=extra,
        commit=False,
    )
    if previous_task is not None:
        previous_task.extra = {
            **(previous_task.extra if isinstance(previous_task.extra, dict) else {}),
            "next_auto_watch_task_id": task.id,
        }
        db.add(previous_task)
        await db.flush()
    await _finish_terminal_watch_transaction(db, commit=commit)
    return task


async def create_terminal_watch_subscription(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    tool_call_id: str,
    arguments: dict[str, Any],
    extra: dict[str, Any],
    commit: bool = True,
) -> BackgroundTask | None:
    # 为显式终端观察创建或复用订阅，协调共享观察及已结束结果的补发。
    subscription_arguments = dict(arguments) if isinstance(arguments, dict) else {}
    terminal_session_id = subscription_arguments.get("terminal_session_id")
    after_offset = subscription_arguments.get("after_offset")
    if not isinstance(terminal_session_id, str) or not terminal_session_id.strip() or not _is_non_negative_int(after_offset):
        if commit:
            await db.commit()
        else:
            await db.flush()
        return None

    locked = await background_task_crud.lock_terminal_watch(
        db,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        terminal_session_id=terminal_session_id,
    )
    terminal_session = await background_task_crud.get_terminal_watch_session(
        db,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        terminal_session_id=terminal_session_id,
    )
    if not locked or terminal_session is None:
        if commit:
            await db.commit()
        else:
            await db.flush()
        return None

    existing = await background_task_crud.get_terminal_watch_by_call_id(
        db,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        tool_call_id=tool_call_id,
    )
    if existing is not None:
        if commit:
            await db.commit()
        else:
            await db.flush()
        return existing

    origin_work_id = extra.get("origin_work_id") if isinstance(extra, dict) else None
    origin_work_identity = extra.get("origin_work_identity") if isinstance(extra, dict) else None
    background_context_payload = {key: extra[key] for key in ("request_context", "purpose", "frozen_context_messages") if isinstance(extra, dict) and key in extra}
    valid_origin = isinstance(origin_work_id, int) and not isinstance(origin_work_id, bool) and origin_work_id > 0 and isinstance(origin_work_identity, str) and bool(origin_work_identity.strip())
    origin_payload: dict[str, Any] = {}
    if valid_origin:
        origin_payload = {
            "origin_work_id": origin_work_id,
            "origin_work_identity": origin_work_identity,
        }

    cached_final_task: BackgroundTask | None = None
    if terminal_session.status not in TERMINAL_SESSION_FINAL_STATUSES:
        await create_terminal_auto_watch(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            terminal_session_id=terminal_session_id,
            after_offset=after_offset,
            origin_work_id=origin_payload.get("origin_work_id"),
            origin_work_identity=origin_payload.get("origin_work_identity"),
            commit=False,
        )
    else:
        active_watch = await background_task_crud.get_active_terminal_watch(
            db,
            uid,
            session_id,
            terminal_session_id,
            automatic_only=True,
        )
        if active_watch is not None:
            if valid_origin:
                active_extra = dict(active_watch.extra) if isinstance(active_watch.extra, dict) else {}
                active_extra.update(origin_payload)
                active_extra.update(background_context_payload)
                active_watch.extra = active_extra
                db.add(active_watch)
                await db.flush()
        else:
            cached_final_task = await background_task_crud.get_latest_terminal_watch_final_result(
                db,
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                terminal_session_id=terminal_session_id,
            )
            if cached_final_task is None:
                digest = hashlib.sha256(f"{terminal_session_id}:{after_offset}:None".encode()).hexdigest()[:32]
                auto_extra: dict[str, Any] = {
                    "source": "terminal_auto_watch",
                    "auto_terminal_watch": True,
                    "reply_mode": BackgroundTaskReplyMode.RESUME_AGENT.value,
                    "terminal_session_id": terminal_session_id,
                }
                auto_extra.update(origin_payload)
                auto_extra.update(background_context_payload)
                await background_task_crud.create_task(
                    db,
                    uid=uid,
                    session_id=session_id,
                    profile_id=profile_id,
                    tool_call_id=f"terminal-auto-watch:{digest}",
                    tool_name=TERMINAL_WATCH_TOOL_NAME,
                    arguments={
                        "terminal_session_id": terminal_session_id,
                        "after_offset": after_offset,
                        "condition": "process_exit",
                    },
                    auto_reply=True,
                    extra=auto_extra,
                    commit=False,
                )

    subscription_extra = {
        **(extra if isinstance(extra, dict) else {}),
        "terminal_watch_subscription": True,
        "terminal_session_id": terminal_session_id,
    }
    subscription = await background_task_crud.create_task(
        db,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        tool_call_id=tool_call_id,
        tool_name=TERMINAL_WATCH_TOOL_NAME,
        arguments=subscription_arguments,
        auto_reply=False,
        extra=subscription_extra,
        commit=False,
    )

    if cached_final_task is not None and subscription.id is not None:
        cached_result_data = cached_final_task.result if isinstance(cached_final_task.result, dict) else {}
        cached_content = cached_result_data.get("content") if isinstance(cached_result_data, dict) else None
        if isinstance(cached_content, dict):
            locked_cached_task = await terminal_watch_reply_crud.lock_result(db, cached_final_task)
            if locked_cached_task is not None:
                await db.refresh(locked_cached_task)
                cached_extra = dict(locked_cached_task.extra) if isinstance(locked_cached_task.extra, dict) else {}
                cached_ids = cached_extra.get("cached_completed_watch_task_ids")
                cached_ids = list(cached_ids) if isinstance(cached_ids, list) else []
                if subscription.id not in cached_ids:
                    cached_ids.append(subscription.id)
                cached_extra["cached_completed_watch_task_ids"] = cached_ids

                if valid_origin:
                    deliveries = get_terminal_watch_deliveries(locked_cached_task)
                    deliveries[str(origin_work_id)] = {
                        "identity": origin_work_identity,
                        "consumed": False,
                        "routed": False,
                    }
                    cached_extra.update(origin_payload)
                    cached_extra["terminal_watch_deliveries"] = deliveries
                    cached_extra["terminal_auto_watch_routed"] = False
                    locked_cached_task.auto_reply = True
                    locked_cached_task.reply_status = BackgroundTaskReplyStatus.PENDING
                    locked_cached_task.reply_locked_by = None
                    locked_cached_task.reply_lock_until = None

                locked_cached_task.extra = cached_extra
                db.add(locked_cached_task)
                await db.flush()

            cached_event = cached_content.get("event")
            child_condition = subscription_arguments.get("condition")
            child_content = {
                key: value
                for key, value in cached_content.items()
                if key
                not in {
                    "matched_watch_task_ids",
                    "watch_results",
                    "watch_states",
                    "completed_watch_task_ids",
                    "matched_text",
                    "match_context",
                }
            }
            child_content["condition"] = child_condition
            child_content["after_offset"] = after_offset
            child_matched = child_condition == "process_exit" and cached_event == "process_exit"
            child_content["matched"] = child_matched
            latest_offset = max(after_offset, terminal_session.next_output_offset)
            child_content["output"] = ""
            child_content["start_offset"] = after_offset
            child_content["next_offset"] = after_offset
            child_content["latest_offset"] = latest_offset
            child_content["output_truncated"] = latest_offset > after_offset
            child_content["eof"] = True

            child_result = build_background_task_success_result(subscription.tool_name, child_content)
            finished_subscription = await background_task_crud.finish_terminal_watch_subscription(
                db,
                task_id=subscription.id,
                result=child_result,
            )
            if finished_subscription is not None:
                subscription = finished_subscription

    if commit:
        await db.commit()
    else:
        await db.flush()
    return subscription


def _terminal_watch_origin(value: BackgroundTask) -> tuple[int, str] | None:
    # 读取观察任务绑定的有效原工作编号和身份。
    extra = value.extra if isinstance(value.extra, dict) else {}
    work_id = extra.get("origin_work_id")
    identity = extra.get("origin_work_identity")
    if not isinstance(work_id, int) or isinstance(work_id, bool) or work_id <= 0 or not isinstance(identity, str) or not identity.strip():
        return None
    return work_id, identity


def _terminal_watch_fallback_origin(subscriptions: list[BackgroundTask], work_ids: list[int]) -> tuple[int, str] | None:
    # 从未被移除的普通观察订阅中选择替补来源工作。
    for subscription in subscriptions:
        extra = subscription.extra if isinstance(subscription.extra, dict) else {}
        if extra.get("auto_terminal_watch") is True:
            continue
        origin = _terminal_watch_origin(subscription)
        if origin is None:
            continue
        if origin[0] in work_ids:
            continue
        return origin
    return None


def _remove_terminal_output_waiters(task: BackgroundTask, work_ids: list[int], *, fallback_origin: tuple[int, str] | None = None) -> bool:
    # 移除指定工作的输出等待、专属结果与交付记录，按剩余接收方更新来源和回传状态。
    extra = dict(task.extra) if isinstance(task.extra, dict) else {}
    raw_waiters = extra.get("output_waiters")
    if not isinstance(raw_waiters, dict):
        return False
    if extra.get("origin_work_id") not in work_ids and not any(str(work_id) in raw_waiters for work_id in work_ids):
        return False
    waiters = dict(raw_waiters)
    for work_id in work_ids:
        waiters.pop(str(work_id), None)

    extra["output_waiters"] = waiters
    for name in ("output_waiter_results", "terminal_watch_deliveries"):
        raw_values = extra.get(name)
        if not isinstance(raw_values, dict):
            continue
        values = dict(raw_values)
        for work_id in work_ids:
            values.pop(str(work_id), None)
        extra[name] = values

    remaining_origin = None
    for key, waiter in waiters.items():
        if not isinstance(key, str) or not key.isdecimal() or int(key) <= 0 or not isinstance(waiter, dict):
            continue
        identity = waiter.get("identity")
        offset = waiter.get("after_offset")
        if not isinstance(identity, str) or not identity.strip() or not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            continue
        remaining_origin = (int(key), identity)
        break
    if remaining_origin is None:
        remaining_origin = fallback_origin
    deliveries = extra.get("terminal_watch_deliveries")
    pending_deliveries = {}
    if remaining_origin is None and isinstance(deliveries, dict):
        pending_deliveries = deliveries
    for key, delivery in pending_deliveries.items():
        if not isinstance(key, str) or not key.isdecimal() or int(key) <= 0 or int(key) in work_ids:
            continue
        if not isinstance(delivery, dict) or delivery.get("consumed") is True:
            continue
        identity = delivery.get("identity")
        if not isinstance(identity, str) or not identity.strip():
            continue
        remaining_origin = (int(key), identity)
        break
    if extra.get("origin_work_id") in work_ids and remaining_origin is not None:
        extra["origin_work_id"], extra["origin_work_identity"] = remaining_origin

    if task.status in (BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED) and isinstance(deliveries, dict):
        extra["terminal_auto_watch_routed"] = all(isinstance(delivery, dict) and (delivery.get("routed") is True or delivery.get("consumed") is True) for delivery in deliveries.values())
    if task.status in (BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED) and isinstance(deliveries, dict) and all(isinstance(delivery, dict) and delivery.get("consumed") is True for delivery in deliveries.values()):
        task.reply_status = BackgroundTaskReplyStatus.SUCCEEDED
        task.reply_locked_by = None
        task.reply_lock_until = None
    task.extra = extra
    return True


async def remove_terminal_output_waiters_for_work(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    work_ids: list[int],
) -> None:
    # 锁定同范围观察任务，清理指定工作的输出等待关联并保存。
    if not work_ids:
        return

    watches = await background_task_crud.list_terminal_output_waiter_watches(db, uid=uid, session_id=session_id, profile_id=profile_id)
    for watch in watches:
        extra = watch.extra if isinstance(watch.extra, dict) else {}
        waiters = extra.get("output_waiters")
        if not isinstance(waiters, dict):
            continue
        if extra.get("origin_work_id") not in work_ids and not any(str(work_id) in waiters for work_id in work_ids):
            continue
        locked_watch = await background_task_crud.lock_terminal_output_waiter_watch(
            db,
            task_id=watch.id,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
        )
        if locked_watch is None:
            continue
        locked_extra = locked_watch.extra if isinstance(locked_watch.extra, dict) else {}
        locked_waiters = locked_extra.get("output_waiters")
        if not isinstance(locked_waiters, dict):
            continue
        if locked_extra.get("origin_work_id") not in work_ids and not any(str(work_id) in locked_waiters for work_id in work_ids):
            continue
        arguments = locked_watch.arguments if isinstance(locked_watch.arguments, dict) else {}
        terminal_session_id = arguments.get("terminal_session_id")
        fallback_origin = None
        if locked_extra.get("origin_work_id") in work_ids and isinstance(terminal_session_id, str) and terminal_session_id.strip():
            subscriptions = await background_task_crud.list_terminal_watch_subscriptions(
                db,
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                terminal_session_id=terminal_session_id,
            )
            fallback_origin = _terminal_watch_fallback_origin(subscriptions, work_ids)
        if not _remove_terminal_output_waiters(locked_watch, work_ids, fallback_origin=fallback_origin):
            continue
        await background_task_crud.save_terminal_output_waiter_watch(db, locked_watch)


def _build_terminal_watch_deliveries(
    task: BackgroundTask,
    subscriptions: list[BackgroundTask],
    waiting_work: list[SessionReplyWorkItem],
    *,
    terminal_session_id: str,
) -> dict[str, dict[str, Any]]:
    # 依据事件、匹配订阅与等待工作生成按工作身份区分的结果交付清单。
    task_result = task.result if isinstance(task.result, dict) else {}
    task_content = task_result.get("content")
    task_content = task_content if isinstance(task_content, dict) else {}
    event = task_content.get("event")
    ordinary_output = event in TERMINAL_WATCH_OUTPUT_EVENTS
    task_arguments = task.arguments if isinstance(task.arguments, dict) else {}
    main_output_complete = task_arguments.get("condition") == "output" and task_content.get("matched") is True
    task_extra = task.extra if isinstance(task.extra, dict) else {}
    raw_output_waiters = task_extra.get("output_waiters")
    has_output_waiters = isinstance(raw_output_waiters, dict) and bool(raw_output_waiters)
    completed_output_waiters, remaining_output_waiters = _split_terminal_output_waiters(task_extra, task_content)
    raw_completed_ids = task_content.get("completed_watch_task_ids")
    if not isinstance(raw_completed_ids, list):
        raw_completed_ids = []
    completed_subscription_ids: set[int] = set()
    for completed_id in raw_completed_ids:
        if isinstance(completed_id, int) and not isinstance(completed_id, bool) and completed_id > 0:
            completed_subscription_ids.add(completed_id)

    selected_subscriptions: list[BackgroundTask] = []
    subscription_ids: set[int] = set()
    unmatched_subscription_origins: set[tuple[int, str]] = set()
    for subscription in subscriptions:
        subscription_id = subscription.id
        origin = _terminal_watch_origin(subscription)
        if subscription_id not in completed_subscription_ids and origin is not None:
            unmatched_subscription_origins.add(origin)
        if ordinary_output and subscription_id not in completed_subscription_ids:
            continue
        selected_subscriptions.append(subscription)
        if isinstance(subscription_id, int) and not isinstance(subscription_id, bool) and subscription_id > 0:
            subscription_ids.add(subscription_id)

    deliveries: dict[str, dict[str, Any]] = {}
    sources: list[BackgroundTask] = []
    include_task_origin = not has_output_waiters
    if ordinary_output:
        task_origin = _terminal_watch_origin(task)
        include_task_origin = not has_output_waiters and main_output_complete and task_origin not in unmatched_subscription_origins
    if include_task_origin:
        sources.append(task)
    for subscription in selected_subscriptions:
        sources.append(subscription)
    for source in sources:
        origin = _terminal_watch_origin(source)
        if origin is not None:
            deliveries.setdefault(
                str(origin[0]),
                {
                    "identity": origin[1],
                    "consumed": False,
                    "routed": False,
                },
            )

    output_deliveries = completed_output_waiters
    if event in {"process_exit", "terminal_error", "observation_error", "timeout"}:
        output_deliveries = remaining_output_waiters
    for work_id, waiter in output_deliveries.items():
        deliveries.setdefault(
            work_id,
            {
                "identity": waiter["identity"],
                "consumed": False,
                "routed": False,
            },
        )

    for work in waiting_work:
        if work.id is None or not isinstance(work.dedupe_key, str) or not work.dedupe_key.strip():
            continue
        state = work.execution_state if isinstance(work.execution_state, dict) else {}
        slots: list[dict[str, Any]] = []
        for state_key in ("terminal_watch_waits", "pending_tools"):
            raw_slots = state.get(state_key)
            if isinstance(raw_slots, list):
                slots.extend(slot for slot in raw_slots if isinstance(slot, dict))
        has_matching_slot = False
        for slot in slots:
            matches_subscription = slot.get("task_id") in subscription_ids
            matches_auto_watch = not isinstance(raw_output_waiters, dict) and (not ordinary_output or main_output_complete) and slot.get("terminal_auto_watch") is True and slot.get("terminal_session_id") == terminal_session_id
            if matches_subscription or matches_auto_watch:
                has_matching_slot = True
                break
        if not has_matching_slot:
            continue
        deliveries.setdefault(
            str(work.id),
            {
                "identity": work.dedupe_key,
                "consumed": False,
                "routed": False,
            },
        )
    return deliveries


async def _complete_terminal_watch_subscriptions(
    db: AsyncSession,
    *,
    subscriptions: list[BackgroundTask],
    content: dict[str, Any],
) -> list[BackgroundTask]:
    # 根据命中以及结束、异常事件保存各订阅结果，单纯超时则继续等待。
    raw_matched_ids = content.get("matched_watch_task_ids")
    matched_ids = {matched_id for matched_id in raw_matched_ids if isinstance(matched_id, int) and not isinstance(matched_id, bool) and matched_id > 0} if isinstance(raw_matched_ids, (list, tuple, set)) else set()
    event = content.get("event")
    terminal_event = event in {"process_exit", "terminal_error", "observation_error"}
    if event == "timeout" or (not terminal_event and not matched_ids):
        return []

    watch_results = content.get("watch_results")
    base_content = {key: value for key, value in content.items() if key not in {"matched_watch_task_ids", "watch_results"}}
    completed: list[BackgroundTask] = []
    for subscription in subscriptions:
        subscription_id = subscription.id
        if not isinstance(subscription_id, int) or isinstance(subscription_id, bool) or subscription_id <= 0:
            continue
        if not terminal_event and subscription_id not in matched_ids:
            continue

        child_content: Any = None
        if isinstance(watch_results, dict):
            child_content = watch_results.get(str(subscription_id))
            if not isinstance(child_content, dict):
                child_content = watch_results.get(subscription_id)
        if not isinstance(child_content, dict):
            subscription_arguments = subscription.arguments if isinstance(subscription.arguments, dict) else {}
            child_content = dict(base_content)
            child_content["condition"] = subscription_arguments.get("condition")
            child_content["matched"] = subscription_id in matched_ids

        finished = await background_task_crud.finish_terminal_watch_subscription(
            db,
            task_id=subscription_id,
            result=build_background_task_success_result(subscription.tool_name, child_content),
        )
        if finished is not None:
            completed.append(finished)
    return completed


async def _build_terminal_completion_extra(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    history: list[BackgroundTask],
) -> dict[str, Any]:
    # 为终端结束结果继承历史观察上下文，缺少历史时从创建工作还原来源。
    terminal_session_id = terminal_session.terminal_session_id
    inherited_request_context, inherited_purpose, inherited_frozen_context = _inherit_terminal_watch_background(history[-1].extra if history else None)
    extra: dict[str, Any] = {
        "source": "terminal_auto_watch",
        "auto_terminal_watch": True,
        "reply_mode": BackgroundTaskReplyMode.RESUME_AGENT.value,
        "terminal_session_id": terminal_session_id,
    }
    creator_work_id = terminal_session.creator_work_id
    creator_work_identity = terminal_session.creator_work_identity
    if not history and isinstance(creator_work_id, int) and not isinstance(creator_work_id, bool) and creator_work_id > 0 and isinstance(creator_work_identity, str) and creator_work_identity.strip():
        extra["origin_work_id"] = creator_work_id
        extra["origin_work_identity"] = creator_work_identity
        inherited_request_context, inherited_purpose, inherited_frozen_context = await _build_terminal_watch_background(
            db,
            terminal_session=terminal_session,
            uid=terminal_session.uid,
            session_id=terminal_session.session_id,
            profile_id=terminal_session.profile_id,
            origin_work_id=creator_work_id,
            origin_work_identity=creator_work_identity,
            creator_only=True,
        )
    extra["request_context"] = inherited_request_context
    extra["purpose"] = inherited_purpose
    if inherited_frozen_context:
        extra["frozen_context_messages"] = inherited_frozen_context
    return extra


async def persist_terminal_completion(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    content: dict[str, Any],
    command_results: dict[str, Any],
) -> BackgroundTask | None:
    # 保存或补充终端结束结果，按需完成订阅、生成交付清单并登记提交后通知。
    terminal_session_id = terminal_session.terminal_session_id
    active_task = await background_task_crud.get_active_terminal_watch(
        db,
        terminal_session.uid,
        terminal_session.session_id,
        terminal_session_id,
        automatic_only=True,
    )
    final_task = None
    if active_task is None:
        final_task = await background_task_crud.get_latest_terminal_watch_final_result(
            db,
            uid=terminal_session.uid,
            session_id=terminal_session.session_id,
            profile_id=terminal_session.profile_id,
            terminal_session_id=terminal_session_id,
        )
    if final_task is not None:
        final_extra = dict(final_task.extra) if isinstance(final_task.extra, dict) else {}
        terminal_command_results = final_extra.get("terminal_command_results")
        merged_command_results = dict(terminal_command_results) if isinstance(terminal_command_results, dict) else {}
        merged_command_results.update({str(command_id): value for command_id, value in command_results.items()})
        final_extra["terminal_command_results"] = merged_command_results
        final_task.extra = final_extra
        db.add(final_task)
        await db.flush()
        return final_task

    if active_task is None:
        history = await background_task_crud.list_terminal_watches(
            db,
            uid=terminal_session.uid,
            session_id=terminal_session.session_id,
            terminal_session_id=terminal_session_id,
        )
        has_cancelled_watch = any(task.tool_name == TERMINAL_WATCH_TOOL_NAME and task.status == BackgroundTaskStatus.CANCELLED and isinstance(task.extra, dict) and task.extra.get("auto_terminal_watch") is True for task in history)
        active_extra = await _build_terminal_completion_extra(
            db,
            terminal_session=terminal_session,
            history=history,
        )

        active_task = await background_task_crud.create_task(
            db,
            uid=terminal_session.uid,
            session_id=terminal_session.session_id,
            profile_id=terminal_session.profile_id,
            tool_call_id=f"terminal-final:{terminal_session_id}",
            tool_name=TERMINAL_WATCH_TOOL_NAME,
            arguments={
                "terminal_session_id": terminal_session_id,
                "after_offset": content["after_offset"],
                "condition": "process_exit",
            },
            auto_reply=not has_cancelled_watch,
            extra=active_extra,
            commit=False,
        )

    content = _extract_terminal_output_waiter_results(active_task, content)
    result = build_background_task_success_result(active_task.tool_name, content)
    active_task.status = BackgroundTaskStatus.SUCCEEDED
    active_task.result = result
    active_task.error = None
    active_task.finished_at = get_local_time()
    active_task.locked_by = None
    active_task.lock_until = None
    active_task.reply_status = BackgroundTaskReplyStatus.PENDING if active_task.auto_reply else BackgroundTaskReplyStatus.NONE
    active_task.reply_locked_by = None
    active_task.reply_lock_until = None
    task_extra = dict(active_task.extra) if isinstance(active_task.extra, dict) else {}
    task_extra["terminal_command_results"] = {str(command_id): value for command_id, value in command_results.items()}
    active_task.extra = task_extra
    db.add(active_task)
    await db.flush()
    notify_after_commit(
        db,
        NotificationTopic.BACKGROUND_TASK,
        resource_type="background_task",
        resource_id=active_task.id,
        uid=active_task.uid,
        session_id=active_task.session_id,
        profile_id=active_task.profile_id,
    )

    subscriptions = await background_task_crud.list_terminal_watch_subscriptions(
        db,
        uid=terminal_session.uid,
        session_id=terminal_session.session_id,
        profile_id=terminal_session.profile_id,
        terminal_session_id=terminal_session_id,
    )
    completed = await _complete_terminal_watch_subscriptions(
        db,
        subscriptions=subscriptions,
        content=content,
    )
    completed_ids = [subscription.id for subscription in completed if subscription.id is not None]
    if completed_ids:
        completed_content = {**content, "completed_watch_task_ids": completed_ids}
        active_task.result = {**result, "content": completed_content}

    waiting_work = await terminal_watch_reply_crud.list_terminal_watch_waiting_work(
        db,
        uid=terminal_session.uid,
        session_id=terminal_session.session_id,
        profile_id=terminal_session.profile_id,
    )
    deliveries = _build_terminal_watch_deliveries(
        active_task,
        subscriptions,
        waiting_work,
        terminal_session_id=terminal_session_id,
    )
    if deliveries:
        task_extra = {**task_extra, "terminal_watch_deliveries": deliveries}
    active_task.extra = task_extra
    db.add(active_task)
    await db.flush()
    await terminal_watch_reply_crud.supersede_pending_timeouts(db, active_task)
    return active_task


async def persist_terminal_loss(
    db: AsyncSession,
    *,
    terminal_session_id: str,
    worker_id: str,
) -> BackgroundTask | None:
    # 锁定已失联终端，将结果未知与输出边界记录为终端异常完成结果。
    terminal_session = await terminal_session_crud.lock_session(db, terminal_session_id, worker_id=worker_id)
    if terminal_session is None or terminal_session.status != TerminalSessionStatus.LOST:
        return None

    offset = terminal_session.next_output_offset
    content = {
        "event": "terminal_error",
        "session_status": TerminalSessionStatus.LOST.value,
        "exit_code": None,
        "command_outcome": "unknown",
        "failure_reason": terminal_session.failure_reason,
        "terminal_session_id": terminal_session_id,
        "after_offset": offset,
        "start_offset": offset,
        "next_offset": offset,
        "latest_offset": offset,
        "oldest_available_offset": terminal_session.oldest_output_offset,
        "output": "",
        "output_truncated": offset > 0,
        "eof": True,
        "condition": "process_exit",
        "matched": False,
        "watch_results": {},
    }
    return await persist_terminal_completion(db, terminal_session=terminal_session, content=content, command_results={})


async def complete_terminal_watch_round(
    db: AsyncSession,
    *,
    task: BackgroundTask,
    worker_id: str,
    content: dict[str, Any],
) -> bool:
    # 保存本轮观察及订阅结果，维护交付清单、后续观察和超时替换并提交事务。
    await db.refresh(task)
    persisted_result = task.result if isinstance(task.result, dict) else {}
    persisted_content = persisted_result.get("content") if isinstance(persisted_result, dict) else None
    if task.status == BackgroundTaskStatus.SUCCEEDED and isinstance(persisted_content, dict) and persisted_content.get("event") in {"process_exit", "terminal_error"} and persisted_content.get("eof") is True:
        await db.commit()
        return True

    arguments = task.arguments if isinstance(task.arguments, dict) else {}
    terminal_session_id = arguments.get("terminal_session_id")
    if not await background_task_crud.lock_terminal_watch(
        db,
        uid=task.uid,
        session_id=task.session_id,
        profile_id=task.profile_id,
        terminal_session_id=terminal_session_id,
    ):
        await db.rollback()
        return False

    await db.refresh(task)
    content = _extract_terminal_output_waiter_results(task, content)
    result = build_background_task_success_result(task.tool_name, content)
    marked = await background_task_crud.mark_succeeded(
        db,
        task_id=task.id,
        worker_id=worker_id,
        result=result,
        auto_reply=task.auto_reply,
        commit=False,
    )
    if not marked:
        await db.rollback()
        return False

    task.result = result
    subscriptions = await background_task_crud.list_terminal_watch_subscriptions(
        db,
        uid=task.uid,
        session_id=task.session_id,
        profile_id=task.profile_id,
        terminal_session_id=terminal_session_id,
    )
    completed = await _complete_terminal_watch_subscriptions(
        db,
        subscriptions=subscriptions,
        content=content,
    )
    completed_ids = [subscription.id for subscription in completed if subscription.id is not None]
    if completed_ids:
        completed_content = {**content, "completed_watch_task_ids": completed_ids}
        task.result = {**result, "content": completed_content}

    waiting_work = await terminal_watch_reply_crud.list_terminal_watch_waiting_work(
        db,
        uid=task.uid,
        session_id=task.session_id,
        profile_id=task.profile_id,
    )
    deliveries = _build_terminal_watch_deliveries(
        task,
        subscriptions,
        waiting_work,
        terminal_session_id=terminal_session_id,
    )
    ordinary_output = content.get("event") in TERMINAL_WATCH_OUTPUT_EVENTS
    task_extra = task.extra if isinstance(task.extra, dict) else {}
    raw_output_waiters = task_extra.get("output_waiters")
    has_output_waiters = isinstance(raw_output_waiters, dict) and bool(raw_output_waiters)
    if deliveries or ordinary_output or has_output_waiters:
        task_extra = dict(task.extra) if isinstance(task.extra, dict) else {}
        task_extra["terminal_watch_deliveries"] = deliveries
        task.extra = task_extra

    if ordinary_output and not deliveries:
        task.reply_status = BackgroundTaskReplyStatus.SUCCEEDED
        task.reply_locked_by = None
        task.reply_lock_until = None

    if completed_ids or deliveries or ordinary_output:
        db.add(task)
        await db.flush()

    next_task = None
    next_offset = content.get("next_offset")
    event = content.get("event")
    arguments = task.arguments if isinstance(task.arguments, dict) else {}
    _, remaining_output_waiters = _split_terminal_output_waiters(task.extra, content)
    next_condition: Literal["output", "process_exit"] = "process_exit"
    if ordinary_output and arguments.get("condition") == "output" and content.get("matched") is not True:
        next_condition = "output"
    if ordinary_output and remaining_output_waiters:
        next_condition = "output"
        next_offset = _earliest_terminal_output_offset(remaining_output_waiters)
    if _is_non_negative_int(next_offset) and isinstance(event, str) and event in TERMINAL_WATCH_CONTINUABLE_EVENTS and content.get("eof") is not True:
        next_task = await create_terminal_auto_watch(
            db,
            uid=task.uid,
            session_id=task.session_id,
            profile_id=task.profile_id,
            terminal_session_id=terminal_session_id,
            after_offset=next_offset,
            condition=next_condition,
            previous_task_id=task.id,
            commit=False,
        )

    replaced_timeouts = await terminal_watch_reply_crud.supersede_pending_timeouts(db, task)
    await db.commit()
    get_logger(__name__).bind(
        uid=task.uid,
        session_id=task.session_id,
        terminal_session_id=terminal_session_id,
        task_id=task.id,
        event=event,
        next_task_id=getattr(next_task, "id", None),
        replaced_timeouts=replaced_timeouts,
    ).info("Terminal watch observation completed")
    return True
