"""
负责终端自动观察任务、显式观察订阅及按工作隔离的输出等待协调。
保存观察轮次、进程结束与失联结果，生成交付记录并安排后续观察；结果回复由专用路由处理。
"""

import hashlib
from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.background_tasks.terminal_watch_context import (
    _build_terminal_completion_extra,
    _build_terminal_watch_background,
    _inherit_terminal_watch_background,
)
from app.core.background_tasks.terminal_watch_waiters import (
    _attach_terminal_output_to_final_result,
    _build_terminal_watch_deliveries,
    _earliest_terminal_output_offset,
    _extract_terminal_output_waiter_results,
    _is_non_negative_int,
    _merge_active_terminal_watch,
    _split_terminal_output_waiters,
    remove_terminal_output_waiters_for_work,
)
from app.core.constants import (
    TERMINAL_WATCH_CONTINUABLE_EVENTS,
    TERMINAL_WATCH_OUTPUT_EVENTS,
    TERMINAL_WATCH_TOOL_NAME,
)
from app.core.crud.session.terminal_watch import get_terminal_watch_deliveries, terminal_watch_reply_crud
from app.core.crud.task.background import background_task_crud
from app.core.crud.terminal.session import terminal_session_crud
from app.core.log import get_logger
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.core.terminal.schemas import TERMINAL_SESSION_FINAL_STATUSES, TerminalSessionStatus
from app.core.utils.background_task_result import build_background_task_success_result
from app.core.utils.time import get_local_time
from app.models.background_task import BackgroundTask, BackgroundTaskReplyMode, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.terminal_session import TerminalSession

__all__ = [
    "complete_terminal_watch_round",
    "create_terminal_auto_watch",
    "create_terminal_watch_subscription",
    "persist_terminal_completion",
    "persist_terminal_loss",
    "remove_terminal_output_waiters_for_work",
]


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
