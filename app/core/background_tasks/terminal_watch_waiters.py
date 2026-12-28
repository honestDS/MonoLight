"""
负责终端观察任务中的工作专属输出等待与交付对象判定。
维护输出等待项、工作专属结果和交付清单，并处理输出等待关联的清理；观察轮次由协调器承接。
"""

from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import TERMINAL_WATCH_OUTPUT_EVENTS
from app.core.crud.session.terminal_watch import get_terminal_watch_deliveries, terminal_watch_reply_crud
from app.core.crud.task.background import background_task_crud
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.session_reply_work_item import SessionReplyWorkItem


def _is_non_negative_int(value: Any) -> bool:
    # 判断偏移值是否为非负整数，并排除布尔值。
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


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
