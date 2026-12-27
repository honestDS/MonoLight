"""
负责将终端自动观察结果路由到原回复或合并后的工作，并准备继续执行上下文。
维护各工作的交付记录、已读范围与结果消息，不执行终端命令或模型生成。
"""

import json
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.profile.profile import profile_crud
from app.core.crud.session.event import session_event_crud
from app.core.crud.session.external_work import external_work_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_stream_event import session_reply_stream_event_crud
from app.core.crud.session.reply_work_item import (
    ensure_session_reply_work_claim,
    session_reply_work_item_crud,
)
from app.core.crud.session.session import session_crud
from app.core.crud.session.subagent import subagent_crud
from app.core.crud.session.terminal_watch import get_terminal_watch_deliveries, terminal_watch_reply_crud
from app.core.crud.task.background import background_task_crud
from app.core.log import get_logger
from app.core.prompts import TERMINAL_AUTO_WATCH_RESUME_INSTRUCTION_PROMPT
from app.core.retrieval.chat_cache import refresh_chat_history_cache
from app.core.terminal.read_progress import (
    get_terminal_read_progress,
    record_terminal_output,
    store_terminal_read_progress,
)
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.core.utils.time import to_timestamp
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.message import InternalMessage, Message, MessageRole, MessageType
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType

__all__ = ["route_terminal_auto_watch_reply", "prepare_terminal_auto_watch_resume"]

logger = get_logger(__name__)


def _status_value(value: Any) -> Any:
    # 取得状态枚举或原始值以统一比较。
    return getattr(value, "value", value)


def _positive_int(value: Any) -> bool:
    # 判断编号是否为正整数并排除布尔值。
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _watch_arguments(task: BackgroundTask) -> tuple[str, int] | None:
    # 校验终端会话编号与输出偏移，返回有效观察范围。
    arguments = task.arguments if isinstance(task.arguments, dict) else {}
    terminal_session_id = arguments.get("terminal_session_id")
    after_offset = arguments.get("after_offset")
    if not isinstance(terminal_session_id, str) or not terminal_session_id.strip() or not isinstance(after_offset, int) or isinstance(after_offset, bool) or after_offset < 0:
        return None
    return terminal_session_id, after_offset


async def _consume_and_commit(
    db: AsyncSession,
    task: BackgroundTask,
    *,
    work_id: int,
    identity: str,
) -> None:
    # 按工作身份消费结果交付记录，必要时恢复回传状态并提交。
    if _status_value(task.reply_status) == BackgroundTaskReplyStatus.RUNNING.value:
        task.reply_status = BackgroundTaskReplyStatus.PENDING
        task.reply_locked_by = None
        task.reply_lock_until = None
        db.add(task)
        await db.flush()
    await terminal_watch_reply_crud.consume_result(db, task, work_id=work_id, identity=identity)
    await db.commit()


async def _restore_reply_inbox(db: AsyncSession, task: BackgroundTask) -> None:
    # 将运行中的结果回传恢复为待处理并释放占用，写入当前事务。
    if _status_value(task.reply_status) != BackgroundTaskReplyStatus.RUNNING.value:
        return
    task.reply_status = BackgroundTaskReplyStatus.PENDING
    task.reply_locked_by = None
    task.reply_lock_until = None
    db.add(task)
    await db.flush()


def _mark_routed(task: BackgroundTask, *, work_id: int, identity: str) -> bool:
    # 标记指定工作的结果已路由并汇总任务整体路由状态。
    extra = task.extra if isinstance(task.extra, dict) else {}
    deliveries = get_terminal_watch_deliveries(task)
    delivery = deliveries.get(str(work_id))
    if delivery is None or delivery["identity"] != identity:
        return False

    updated_deliveries = {key: dict(value) for key, value in deliveries.items()}
    updated_deliveries[str(work_id)] = {
        "identity": delivery["identity"],
        "consumed": delivery["consumed"],
        "routed": True,
    }
    updated_extra = dict(extra)
    updated_extra["terminal_watch_deliveries"] = updated_deliveries
    updated_extra["terminal_auto_watch_routed"] = all(candidate["routed"] or candidate["consumed"] for candidate in updated_deliveries.values())
    task.extra = updated_extra
    return True


async def _route_terminal_auto_watch_delivery(
    db: AsyncSession,
    task: BackgroundTask,
    *,
    work_id: int,
    identity: str,
) -> bool:
    # 锁定单个结果接收工作，校验归属并处理失效、工作合并和唤醒后提交。
    work = await terminal_watch_reply_crud.lock_origin(db, task, work_id=work_id, identity=identity)
    await terminal_watch_reply_crud.supersede_pending_timeouts(db, task)

    locked_task = await terminal_watch_reply_crud.lock_result(db, task)
    if locked_task is None:
        await db.commit()
        return True
    await db.refresh(locked_task)
    task = locked_task

    deliveries = get_terminal_watch_deliveries(task)
    delivery = deliveries.get(str(work_id))
    if delivery is None or delivery["identity"] != identity or delivery["consumed"]:
        await db.commit()
        return True

    task_status = _status_value(task.status)
    if task.auto_reply is not True or _status_value(task.reply_status) not in {BackgroundTaskReplyStatus.PENDING.value, BackgroundTaskReplyStatus.RUNNING.value} or task_status not in {BackgroundTaskStatus.SUCCEEDED.value, BackgroundTaskStatus.FAILED.value}:
        await _restore_reply_inbox(db, task)
        await db.commit()
        return True

    work_status = _status_value(work.status) if work is not None else None
    invalid_work = work_status not in {
        SessionReplyWorkStatus.SUCCEEDED.value,
        SessionReplyWorkStatus.READY_FOR_LLM.value,
        SessionReplyWorkStatus.RUNNING.value,
        SessionReplyWorkStatus.WAITING_EXTERNAL_WORK.value,
        SessionReplyWorkStatus.MERGED.value,
    }
    if invalid_work:
        await _consume_and_commit(db, task, work_id=work_id, identity=identity)
        return True

    child_round = None
    if work.subagent_id is not None:
        execution_state = work.execution_state if isinstance(work.execution_state, dict) else {}
        child_work_id = execution_state.get("child_work_id", work.id)
        child_round = await subagent_crud.get_round(
            db,
            child_work_id=child_work_id,
            subagent_id=work.subagent_id,
        )
    if work.subagent_id is not None and (child_round is None or child_round.result is not None):
        await _consume_and_commit(db, task, work_id=work_id, identity=identity)
        return True

    is_independent_work = (await session_reply_work_item_crud.get_message_work_id(db, work)) is not None
    session = await session_crud.get_by_session_id(db, task.session_id)
    if session is None or session.uid != task.uid or (not is_independent_work and session.profile_id != task.profile_id):
        await _consume_and_commit(db, task, work_id=work_id, identity=identity)
        return True
    if is_independent_work:
        profile = await profile_crud.get_with_relations(db, work.profile_id)
        if profile is None or profile.uid != work.uid:
            await _consume_and_commit(db, task, work_id=work_id, identity=identity)
            return True

    if work_status == SessionReplyWorkStatus.MERGED.value:
        target = await session_reply_work_item_crud.resolve_merged_target(db, work_id)
        source_state = work.execution_state if isinstance(work.execution_state, dict) else {}
        target_state = target.execution_state if target is not None and isinstance(target.execution_state, dict) else {}
        source_actor_uid = source_state.get("actor_uid") or work.uid
        target_actor_uid = None
        if target is not None:
            target_actor_uid = target_state.get("actor_uid") or target.uid
        target_status = _status_value(target.status) if target is not None else None
        if (
            target is None
            or target.uid != work.uid
            or target.session_id != work.session_id
            or target.profile_id != work.profile_id
            or target_actor_uid != source_actor_uid
            or target_status
            not in {
                SessionReplyWorkStatus.SUCCEEDED.value,
                SessionReplyWorkStatus.READY_FOR_LLM.value,
                SessionReplyWorkStatus.RUNNING.value,
                SessionReplyWorkStatus.WAITING_EXTERNAL_WORK.value,
            }
        ):
            await _consume_and_commit(db, task, work_id=work_id, identity=identity)
            return True

        extra = task.extra if isinstance(task.extra, dict) else {}
        updated_extra = dict(extra)
        updated_deliveries = {key: dict(value) for key, value in get_terminal_watch_deliveries(task).items()}
        updated_deliveries[str(work_id)] = {"identity": identity, "consumed": True, "routed": True}
        target_key = str(target.id)
        existing_target_delivery = updated_deliveries.get(target_key)
        if not (isinstance(existing_target_delivery, dict) and existing_target_delivery.get("identity") == target.dedupe_key and existing_target_delivery.get("consumed") is True):
            updated_deliveries[target_key] = {
                "identity": target.dedupe_key,
                "consumed": False,
                "routed": False,
            }
        updated_extra["terminal_watch_deliveries"] = updated_deliveries
        updated_extra["terminal_auto_watch_routed"] = all(candidate["routed"] or candidate["consumed"] for candidate in updated_deliveries.values())
        task.extra = updated_extra
        task.reply_status = BackgroundTaskReplyStatus.PENDING
        task.reply_locked_by = None
        task.reply_lock_until = None
        db.add(task)
        await db.flush()
        await db.commit()
        return await _route_terminal_auto_watch_delivery(
            db,
            task,
            work_id=target.id,
            identity=target.dedupe_key,
        )

    watch = _watch_arguments(task)
    result = task.result if isinstance(task.result, dict) else {}
    result_content = result.get("content")
    result_next_offset = result_content.get("next_offset") if isinstance(result_content, dict) else None
    if (
        work_status == SessionReplyWorkStatus.SUCCEEDED.value
        and isinstance(result_content, dict)
        and result_content.get("event") == "process_exit"
        and result_content.get("eof") is True
        and watch is not None
        and isinstance(result_next_offset, int)
        and not isinstance(result_next_offset, bool)
        and result_next_offset >= 0
        and await terminal_watch_reply_crud.has_delivered_terminal_read(
            db,
            uid=task.uid,
            session_id=task.session_id,
            profile_id=task.profile_id,
            terminal_session_id=watch[0],
            start_offset=watch[1],
            next_offset=result_next_offset,
        )
    ):
        await _restore_reply_inbox(db, task)
        _mark_routed(task, work_id=work_id, identity=identity)
        db.add(task)
        await terminal_watch_reply_crud.consume_result(db, task, work_id=work_id, identity=identity)
        await db.commit()
        return True

    await _restore_reply_inbox(db, task)
    _mark_routed(task, work_id=work_id, identity=identity)
    db.add(task)
    if work_status == SessionReplyWorkStatus.SUCCEEDED.value:
        reopened = await terminal_watch_reply_crud.reopen_completed(db, work)
        if reopened:
            _event, created = await session_event_crud.publish(
                db,
                dedupe_key=f"terminal-auto-watch-ready:{work.id}:{task.id}",
                uid=work.uid,
                session_id=work.session_id,
                event={"type": "work_ready", "session_id": work.session_id, "work_id": work.id},
                commit=False,
            )
            if created:
                logger.bind(work_id=work.id, task_id=task.id, event=result_content.get("event") if isinstance(result_content, dict) else None).info("Terminal auto-watch work awakened")
    elif work_status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK.value:
        state = dict(work.execution_state) if isinstance(work.execution_state, dict) else {}
        state.update({"terminal_auto_resume": True, "external_resume_pending": True})
        woke = await external_work_crud.wake_waiting(db, work=work, execution_state=state, commit=False)
        if woke:
            _event, created = await session_event_crud.publish(
                db,
                dedupe_key=f"terminal-auto-watch-ready:{work.id}:{task.id}",
                uid=work.uid,
                session_id=work.session_id,
                event={"type": "work_ready", "session_id": work.session_id, "work_id": work.id},
                commit=False,
            )
            if created:
                logger.bind(work_id=work.id, task_id=task.id, event=result_content.get("event") if isinstance(result_content, dict) else None).info("Terminal auto-watch work awakened")
    else:
        state = dict(work.execution_state) if isinstance(work.execution_state, dict) else {}
        state["terminal_auto_resume"] = True
        work.execution_state = state
        db.add(work)
    await db.commit()
    return True


async def route_terminal_auto_watch_reply(db: AsyncSession, task: BackgroundTask) -> bool:
    # 遍历自动观察结果尚未消费的交付记录，逐个路由到对应工作。
    extra = task.extra if isinstance(task.extra, dict) else {}
    if extra.get("auto_terminal_watch") is not True:
        return False

    deliveries = get_terminal_watch_deliveries(task)
    if not deliveries:
        return False
    pending_deliveries = [(int(raw_work_id), delivery["identity"]) for raw_work_id, delivery in deliveries.items() if delivery["consumed"] is not True]
    for work_id, identity in pending_deliveries:
        await _route_terminal_auto_watch_delivery(db, task, work_id=work_id, identity=identity)
    return True


def _output_waiters(task: BackgroundTask) -> dict[str, Any]:
    # 读取按工作登记的终端输出等待条件。
    extra = task.extra if isinstance(task.extra, dict) else {}
    waiters = extra.get("output_waiters")
    return waiters if isinstance(waiters, dict) else {}


def _apply_output_waiter_result(
    task_result: Any,
    extra: dict[str, Any],
    waiter: Any,
    work: SessionReplyWorkItem | None,
) -> Any:
    # 按工作身份和起始偏移应用专属输出结果，保留其余结果字段。
    if not isinstance(task_result, dict) or not isinstance(waiter, dict) or work is None:
        return task_result
    if waiter.get("identity") != work.dedupe_key:
        return task_result
    results = extra.get("output_waiter_results")
    if not isinstance(results, dict):
        return task_result
    result = results.get(str(work.id))
    if not isinstance(result, dict) or result.get("identity") != work.dedupe_key:
        return task_result
    after_offset = waiter.get("after_offset")
    result_after_offset = result.get("after_offset")
    if not isinstance(after_offset, int) or isinstance(after_offset, bool) or after_offset < 0:
        return task_result
    if not isinstance(result_after_offset, int) or isinstance(result_after_offset, bool) or result_after_offset != after_offset:
        return task_result

    updated = dict(task_result)
    for key in ("after_offset", "output", "start_offset", "next_offset", "latest_offset", "oldest_available_offset", "output_truncated", "error", "output_read_error"):
        if key in result:
            updated[key] = result[key]
    return updated


def _slice_terminal_output(
    task_result: Any,
    waiter: Any,
    work: SessionReplyWorkItem | None,
) -> Any:
    # 按工作登记的输出起点裁剪终端结果并更新偏移和截断标记。
    if not isinstance(task_result, dict) or not isinstance(waiter, dict) or work is None:
        return task_result
    if waiter.get("identity") != work.dedupe_key:
        return task_result
    output = task_result.get("output")
    start = task_result.get("start_offset")
    end = task_result.get("next_offset")
    after_offset = waiter.get("after_offset")
    if not isinstance(output, str):
        return task_result
    for offset in (start, end, after_offset):
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            return task_result
    if end < start:
        return task_result
    work_start = min(end, max(start, after_offset))
    if after_offset >= end:
        output = ""
    if start < after_offset < end:
        output = output.encode("utf-8")[work_start - start :].decode("utf-8", errors="replace")
    return {
        **task_result,
        "output": output,
        "start_offset": work_start,
        "after_offset": after_offset,
        "output_truncated": task_result.get("output_truncated") is True or work_start > after_offset,
    }


def _result_payload(
    task: BackgroundTask,
    *,
    work: SessionReplyWorkItem | None = None,
    original_tool_result_message_id: int | None = None,
) -> dict[str, Any]:
    # 剔除内部观察状态并按工作裁剪结果，构造用于继续执行的后台结果载荷。
    extra = task.extra if isinstance(task.extra, dict) else {}
    result: Any = task.result
    if result is None:
        result = {"status": _status_value(task.status), "tool_name": task.tool_name, "error": task.error}
    task_result = result.get("content") if isinstance(result, dict) and result.get("content") is not None else result
    result_fields: dict[str, Any] = {}
    if isinstance(task_result, dict):
        result_fields = task_result
        task_result = {}
    for key, value in result_fields.items():
        if key not in ("watch_states", "watch_results", "matched_watch_task_ids", "completed_watch_task_ids"):
            task_result[key] = value
    waiter = _output_waiters(task).get(str(work.id)) if work is not None else None
    task_result = _apply_output_waiter_result(task_result, extra, waiter, work)
    task_result = _slice_terminal_output(task_result, waiter, work)
    payload = {
        "type": "background_tool_result",
        "ui_only": True,
        "instruction": TERMINAL_AUTO_WATCH_RESUME_INSTRUCTION_PROMPT,
        "task": task_result,
        "task_id": task.id,
        "tool_name": task.tool_name,
        "execution_status": "succeeded" if _status_value(task.status) == BackgroundTaskStatus.SUCCEEDED.value else "failed",
        "tool_call": {
            "id": task.tool_call_id,
            "name": task.tool_name,
            "arguments": task.arguments or {},
        },
        "request_context": extra.get("request_context") if isinstance(extra.get("request_context"), list) else [],
        "purpose": extra.get("purpose"),
    }
    if _positive_int(original_tool_result_message_id):
        payload["original_tool_result_message_id"] = original_tool_result_message_id
    return payload


async def _result_payload_for_work(
    db: AsyncSession,
    task: BackgroundTask,
    *,
    work: SessionReplyWorkItem,
    original_tool_result_message_id: int | None = None,
) -> dict[str, Any]:
    # 构造工作专属载荷，并为共享输出等待者还原各自的原始用户请求。
    payload = _result_payload(task, work=work, original_tool_result_message_id=original_tool_result_message_id)
    if not _output_waiters(task):
        return payload

    request_context: list[dict[str, Any]] = []
    for message_id in work.input_message_ids or []:
        if not _positive_int(message_id):
            continue
        message = await message_crud.get(db, message_id)
        if message is None or message.uid != work.uid or message.session_id != work.session_id or message.profile_id != work.profile_id or message.role != MessageRole.USER or message.type != MessageType.TEXT:
            continue
        parsed = parse_db_messages_to_internal([message])
        if not parsed or parsed[0].role != MessageRole.USER:
            continue
        serialized = parsed[0].model_dump(mode="json", exclude_none=True)
        request_message: dict[str, Any] = {}
        for key in ("id", "role", "content", "attachments"):
            if key in serialized:
                request_message[key] = serialized[key]
        request_context.append(request_message)
    payload["request_context"] = request_context
    payload["purpose"] = None
    return payload


def _marker_key(task: BackgroundTask, work: SessionReplyWorkItem) -> str:
    # 为结果消息生成去重标识，共享观察时按工作隔离。
    key = f"background-task:{task.id}:result"
    return f"{key}:{work.id}" if _output_waiters(task) else key


def _result_text(payload: dict[str, Any]) -> str:
    # 将载荷中的任务结果转换为文本。
    task_result = payload.get("task")
    return task_result if isinstance(task_result, str) else json.dumps(task_result, ensure_ascii=False)


def _sync_terminal_read_progress(
    state: dict[str, Any],
    work: SessionReplyWorkItem,
    payload: dict[str, Any],
) -> None:
    # 将结果中的终端输出登记到当前输入批次的已读进度。
    task = payload.get("task")
    terminal_session_id = task.get("terminal_session_id") if isinstance(task, dict) else None
    if not isinstance(task, dict) or not isinstance(terminal_session_id, str) or not terminal_session_id.strip():
        return
    input_message_ids = work.input_message_ids
    if not isinstance(input_message_ids, list):
        return
    progress = get_terminal_read_progress(state, input_message_ids, terminal_session_id)
    record_terminal_output(progress, task)
    store_terminal_read_progress(state, input_message_ids, terminal_session_id, progress)


async def _persist_result_marker(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
    task: BackgroundTask,
    payload: dict[str, Any],
) -> Message:
    # 复用或保存所属工作的结果标记消息并核验已有消息归属。
    dedupe_key = _marker_key(task, work)
    marker = await message_crud.get_by_dedupe_key(db, dedupe_key)
    if marker is None:
        message_work_id = await session_reply_work_item_crud.get_message_work_id(db, work)
        marker = Message(
            session_id=work.session_id,
            uid=work.uid,
            role=MessageRole.USER,
            type=MessageType.BACKGROUND_TASK_RESULT,
            content=json.dumps(payload, ensure_ascii=False),
            profile_id=work.profile_id,
            work_id=message_work_id,
            is_processed=True,
            dedupe_key=dedupe_key,
        )
        await message_crud.persist(db, message=marker, commit=False)
    elif marker.uid != work.uid or marker.session_id != work.session_id or marker.profile_id != work.profile_id or marker.role not in {MessageRole.USER, MessageRole.ASSISTANT} or marker.type != MessageType.BACKGROUND_TASK_RESULT:
        raise RuntimeError("Terminal auto-watch result marker identity mismatch")
    if not _positive_int(marker.id):
        raise RuntimeError("Terminal auto-watch result marker was not persisted")
    return marker


async def prepare_terminal_auto_watch_resume(
    db: AsyncSession,
    work: SessionReplyWorkItem,
    worker_id: str,
) -> bool:
    # 接收观察结果，更新消息、已读进度与检查点，决定继续回复或完成无需输出的工作。
    await ensure_session_reply_work_claim(db)
    await db.refresh(work)
    message_work_id = await session_reply_work_item_crud.get_message_work_id(db, work)

    state = dict(work.execution_state) if isinstance(work.execution_state, dict) else {}
    raw_terminal_watch_waits = state.get("terminal_watch_waits")
    terminal_watch_waits = list(raw_terminal_watch_waits) if isinstance(raw_terminal_watch_waits, list) else []
    payloads: list[dict[str, Any]] = []
    marker_ids: list[int] = []
    delivered_subscription_ids: set[int] = set()
    delivered_auto_task_ids: set[int] = set()
    delivered_terminal_session_ids: set[str] = set()
    subscription_entries: list[tuple[dict[str, Any], BackgroundTask, dict[str, Any], Message]] = []
    subscription_marker_ids: list[int] = []
    subscription_original_message_ids: set[int] = set()

    for task in await terminal_watch_reply_crud.list_pending_results(db, work):
        if not await terminal_watch_reply_crud.consume_result(db, task, work_id=work.id, identity=work.dedupe_key):
            continue
        result = task.result if isinstance(task.result, dict) else {}
        content = result.get("content") if isinstance(result.get("content"), dict) else {}
        task_extra = task.extra if isinstance(task.extra, dict) else {}
        task_arguments = task.arguments if isinstance(task.arguments, dict) else {}
        terminal_session_id = content.get("terminal_session_id")
        if not isinstance(terminal_session_id, str) or not terminal_session_id.strip():
            terminal_session_id = task_extra.get("terminal_session_id")
        if not isinstance(terminal_session_id, str) or not terminal_session_id.strip():
            terminal_session_id = task_arguments.get("terminal_session_id")

        completed_subscription_ids: list[int] = []
        for completed_ids in (content.get("completed_watch_task_ids"), task_extra.get("cached_completed_watch_task_ids")):
            if isinstance(completed_ids, list):
                for completed_id in completed_ids:
                    if _positive_int(completed_id) and completed_id not in completed_subscription_ids:
                        completed_subscription_ids.append(completed_id)

        delivered_subscription_for_task = False
        for subscription_id in completed_subscription_ids:
            subscription = await background_task_crud.get(db, subscription_id)
            subscription_extra = subscription.extra if subscription is not None and isinstance(subscription.extra, dict) else {}
            subscription_arguments = subscription.arguments if subscription is not None and isinstance(subscription.arguments, dict) else {}
            if (
                subscription is None
                or subscription.uid != work.uid
                or subscription.session_id != work.session_id
                or subscription.profile_id != work.profile_id
                or subscription.tool_name != task.tool_name
                or subscription.auto_reply is not False
                or _status_value(subscription.status) != BackgroundTaskStatus.SUCCEEDED.value
                or subscription_extra.get("terminal_watch_subscription") is not True
                or subscription_extra.get("origin_work_id") != work.id
                or subscription_extra.get("origin_work_identity") != work.dedupe_key
                or (isinstance(terminal_session_id, str) and subscription_arguments.get("terminal_session_id") != terminal_session_id)
            ):
                continue

            slot = next(
                (candidate for candidate in terminal_watch_waits if isinstance(candidate, dict) and candidate.get("task_id") == subscription_id),
                None,
            )
            original_message_id = slot.get("tool_result_message_id") if isinstance(slot, dict) else None
            if slot is None or slot.get("terminal_watch") is not True or subscription.tool_call_id != slot.get("tool_call_id") or not _positive_int(original_message_id):
                continue

            payload = await _result_payload_for_work(db, subscription, work=work, original_tool_result_message_id=original_message_id)
            existing_marker = await message_crud.get_by_dedupe_key(db, _marker_key(subscription, work))
            marker = await _persist_result_marker(db, work=work, task=subscription, payload=payload)
            payloads.append(payload)
            _sync_terminal_read_progress(state, work, payload)
            marker_ids.append(marker.id)
            subscription_marker_ids.append(marker.id)
            subscription_original_message_ids.add(original_message_id)
            delivered_subscription_ids.add(subscription_id)
            delivered_subscription_for_task = True
            if isinstance(terminal_session_id, str) and terminal_session_id.strip():
                delivered_terminal_session_ids.add(terminal_session_id)
            if existing_marker is None:
                subscription_entries.append((slot, subscription, payload, marker))

        if not delivered_subscription_for_task:
            payload = await _result_payload_for_work(db, task, work=work)
            marker = await _persist_result_marker(db, work=work, task=task, payload=payload)
            payloads.append(payload)
            _sync_terminal_read_progress(state, work, payload)
            marker_ids.append(marker.id)
        if _positive_int(task.id):
            delivered_auto_task_ids.add(task.id)
        if isinstance(terminal_session_id, str) and terminal_session_id.strip():
            delivered_terminal_session_ids.add(terminal_session_id)

    if delivered_subscription_ids or delivered_auto_task_ids:
        state["terminal_watch_waits"] = [
            slot for slot in terminal_watch_waits if not (isinstance(slot, dict) and (slot.get("task_id") in delivered_subscription_ids or (slot.get("terminal_auto_watch") is True and (slot.get("task_id") in delivered_auto_task_ids or slot.get("terminal_session_id") in delivered_terminal_session_ids))))
        ]

    if subscription_entries and _positive_int(work.id):
        session = await session_crud.get_by_session_id(db, work.session_id)
        if session is not None and session.uid == work.uid and session.profile_id == work.profile_id:
            if message_work_id is None and bool(state.get("show_tool_calls")):
                sequence_no = await session_reply_stream_event_crud.get_latest_sequence(db, work_id=work.id)
                for slot, _subscription, payload, _marker in subscription_entries:
                    sequence_no += 1
                    await session_reply_stream_event_crud.publish(
                        db,
                        work_id=work.id,
                        sequence_no=sequence_no,
                        event={
                            "type": "tool_end",
                            "work_id": work.id,
                            "work_sequence_no": work.sequence_no,
                            "session_id": work.session_id,
                            "event_sequence_no": sequence_no,
                            "tool_call_id": slot.get("tool_call_id"),
                            "name": slot.get("tool_name"),
                            "result": _result_text(payload),
                            "response_id": slot.get("response_id"),
                        },
                        commit=False,
                    )
            if message_work_id is None and bool(state.get("show_tool_calls", True)) and session.show_tool_calls:
                latest_marker_id = max(marker.id for _slot, _subscription, _payload, marker in subscription_entries)
                event_id = f"terminal-auto-watch-subscriptions:{work.id}:{latest_marker_id}"
                await session_event_crud.publish(
                    db,
                    dedupe_key=event_id,
                    uid=work.uid,
                    session_id=work.session_id,
                    event={
                        "type": "tool_results_update",
                        "event_id": event_id,
                        "session_id": work.session_id,
                        "work_id": work.id,
                        "messages": [
                            {
                                "id": marker.id,
                                "db_id": marker.id,
                                "role": "assistant",
                                "type": MessageType.BACKGROUND_TASK_RESULT.value,
                                "content": marker.content,
                                "created_at": to_timestamp(marker.created_at) if marker.created_at is not None else None,
                            }
                            for _slot, _subscription, _payload, marker in subscription_entries
                        ],
                    },
                    commit=False,
                )

    if payloads:
        if subscription_marker_ids:
            existing_message_ids = state.get("external_tool_result_message_ids")
            external_tool_result_message_ids: list[int] = []
            seen_message_ids: set[int] = set()
            if isinstance(existing_message_ids, list):
                for message_id in existing_message_ids:
                    if _positive_int(message_id) and message_id not in subscription_original_message_ids and message_id not in seen_message_ids:
                        seen_message_ids.add(message_id)
                        external_tool_result_message_ids.append(message_id)
            for message_id in subscription_marker_ids:
                if message_id not in seen_message_ids:
                    seen_message_ids.add(message_id)
                    external_tool_result_message_ids.append(message_id)
            state["external_tool_result_message_ids"] = external_tool_result_message_ids
        raw_checkpoint = await session_reply_work_item_crud.get_checkpoint(db, work.id)
        checkpoint = dict(raw_checkpoint) if isinstance(raw_checkpoint, dict) else {}
        checkpoint.pop("external_resume_messages", None)
        checkpoint["pending_resume_message_ids"] = list(
            dict.fromkeys(
                [
                    *checkpoint.get("pending_resume_message_ids", []),
                    *marker_ids,
                ]
            )
        )
        if isinstance(state.get("frozen_context_message_ids"), list):
            checkpoint_messages = checkpoint.get("messages")
            had_checkpoint_messages = isinstance(checkpoint_messages, list) and bool(checkpoint_messages)
            if had_checkpoint_messages:
                resume_messages = [InternalMessage.model_validate(item) for item in checkpoint_messages]
            else:
                frozen_context = await session_reply_work_item_crud.get_frozen_context(db, work)
                resume_messages = [InternalMessage.model_validate(item) for item in frozen_context]
            existing_ids = {message.id for message in resume_messages if _positive_int(message.id)}
            for marker_id in marker_ids:
                if marker_id in existing_ids:
                    continue
                marker = await message_crud.get(db, marker_id)
                if marker is None:
                    raise RuntimeError("Terminal auto-watch result marker is missing")
                parsed = parse_db_messages_to_internal([marker])
                if not parsed:
                    raise RuntimeError("Terminal auto-watch result marker is invalid")
                resume_messages.extend(parsed)
                existing_ids.add(marker_id)
            checkpoint["messages"] = [message.model_dump(mode="json", exclude_none=True) for message in resume_messages]
            checkpoint.update({"turn_messages": [], "reload_history": not had_checkpoint_messages})
        else:
            checkpoint.update({"messages": [], "turn_messages": [], "reload_history": True})
            checkpoint["context_summary_trigger_mode"] = "user_message"
            old_upper = checkpoint.get("context_summary_fixed_upper_message_id")
            upper_bounds = [*marker_ids, old_upper] if _positive_int(old_upper) else marker_ids
            checkpoint["context_summary_fixed_upper_message_id"] = max(upper_bounds)
        state.pop("external_resume_pending", None)
        if work.input_message_ids or (work.work_type == SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION and _positive_int(state.get("decision_message_id"))):
            state["external_resume_pending"] = True
        state.pop("terminal_auto_resume", None)
        updated = await session_reply_work_item_crud.update_claimed(
            db,
            work_id=work.id,
            worker_id=worker_id,
            values={"execution_state": state},
            checkpoint=checkpoint,
            commit=False,
        )
        if not updated:
            raise RuntimeError("Terminal auto-watch resume lost its work claim")
        work.execution_state = state
        await db.commit()
        return True

    if state.get("terminal_auto_resume") is True:
        state.pop("terminal_auto_resume", None)
        state.pop("external_resume_pending", None)
        updated = await session_reply_work_item_crud.update_claimed(
            db,
            work_id=work.id,
            worker_id=worker_id,
            values={"execution_state": state},
            commit=False,
        )
        if not updated:
            raise RuntimeError("Terminal auto-watch resume lost its work claim")
        work.execution_state = state
        marked = await session_reply_work_item_crud.mark_terminal(
            db,
            work_id=work.id,
            worker_id=worker_id,
            status=SessionReplyWorkStatus.SUCCEEDED,
            event_sent=True,
            commit=False,
        )
        if not marked:
            raise RuntimeError("Terminal auto-watch work could not be completed")
        await refresh_chat_history_cache(db, uid=work.uid)
        await db.commit()
        return False

    await db.commit()
    return True
