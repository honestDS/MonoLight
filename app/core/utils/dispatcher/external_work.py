"""
根据工具回执构建后台任务与子代理的等待状态，并协调交互终端的读取进度、自动观察及等待轮次恢复。
"""

import json

from app.core.constants import (
    AGENT_WORK_TOOL_NAME,
    ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    SHELL_TOOL_NAME,
    TERMINAL_TOOL_NAME,
    TERMINAL_WATCH_TOOL_NAME,
)
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.subagent import subagent_crud
from app.core.crud.task.background import background_task_crud
from app.core.i18n import t
from app.core.terminal.read_progress import (
    get_terminal_read_progress,
    store_terminal_read_progress,
    terminal_read_wait_offset,
)
from app.core.terminal.schemas import ShellInteractiveHandoffResult
from app.core.tools.terminal_watch import ensure_terminal_auto_watch
from app.models.background_task import (
    BackgroundTask,
    BackgroundTaskReplyStatus,
    BackgroundTaskStatus,
)
from app.models.message import InternalMessage, InternalToolCall
from app.models.session_reply_work_item import SessionReplyWorkStatus


def _build_external_wait_response(
    tool_calls: list[InternalToolCall],
    tool_results: list[InternalMessage],
    response_id: str | None = None,
) -> dict | None:
    """将已入队工具回执关联为后台任务或子代理的待交付项目。"""
    tool_calls_by_id = {tool_call.id: tool_call for tool_call in tool_calls}
    pending_tools: list[dict] = []

    for tool_result in tool_results:
        try:
            payload = json.loads(tool_result.content or "")
        except (TypeError, ValueError):
            continue

        if not isinstance(payload, dict) or payload.get("status") != "queued":
            continue
        tool_call = tool_calls_by_id.get(tool_result.tool_call_id)
        if tool_call is None:
            continue

        if tool_call.name == AGENT_WORK_TOOL_NAME:
            operation = tool_call.arguments.get("operation")
            if operation not in ("create", "send_message"):
                continue
            child_work_id = payload.get("work_id")
            subagent_id = payload.get("subagent_id")
            if not isinstance(child_work_id, int) or isinstance(child_work_id, bool) or child_work_id <= 0 or not isinstance(subagent_id, str) or not subagent_id.strip():
                continue
            pending_tools.append(
                {
                    "child_work_id": child_work_id,
                    "subagent_id": subagent_id,
                    "tool_call_id": tool_call.id,
                    "tool_name": tool_call.name,
                    "tool_result_message_id": tool_result.id,
                    "response_id": response_id,
                }
            )
            continue

        task_id = payload.get("task_id")
        if not isinstance(task_id, int) or isinstance(task_id, bool) or task_id <= 0:
            continue
        pending_tools.append(
            {
                "task_id": task_id,
                "tool_call_id": tool_call.id,
                "tool_name": tool_call.name,
                "tool_result_message_id": tool_result.id,
                "response_id": response_id,
            }
        )

    if not pending_tools:
        return None
    return {
        "status": "waiting_external_work",
        "pending_tools": pending_tools,
    }


async def _get_replayed_terminal_watch(
    db,
    *,
    task_id: object,
    uid: str,
    session_id: str,
    profile_id: int,
    terminal_session_id: str,
) -> BackgroundTask | None:
    """复核已保存观察任务的归属和可继续等待状态。"""
    if not isinstance(task_id, int) or isinstance(task_id, bool) or task_id <= 0:
        return None
    task = await background_task_crud.get(db, task_id)
    if task is None:
        return None
    await db.refresh(task)

    extra = task.extra if isinstance(task.extra, dict) else {}
    arguments = task.arguments if isinstance(task.arguments, dict) else {}
    if (
        task.id != task_id
        or task.uid != uid
        or task.session_id != session_id
        or task.profile_id != profile_id
        or task.tool_name != TERMINAL_WATCH_TOOL_NAME
        or extra.get("auto_terminal_watch") is not True
        or extra.get("terminal_session_id") != terminal_session_id
        or arguments.get("terminal_session_id") != terminal_session_id
    ):
        return None
    if task.status in {BackgroundTaskStatus.CANCELLED, BackgroundTaskStatus.FAILED} or task.reply_status == BackgroundTaskReplyStatus.SUCCEEDED:
        return None
    if task.status in {BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING}:
        return task
    if task.status == BackgroundTaskStatus.SUCCEEDED and task.reply_status in {BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING}:
        return task
    return None


async def _replay_terminal_wait_round(
    db,
    *,
    state: dict,
    identity: dict,
    terminal_candidates: list[tuple[InternalToolCall, InternalMessage, dict]],
    uid: str,
    session_id: str,
    profile_id: int,
    response_id: str | None,
) -> tuple[bool, list[dict]]:
    """根据已保存轮次身份恢复仍需等待的终端观察项目。"""
    saved_round = state.get("terminal_wait_round")
    if not isinstance(saved_round, dict) or saved_round.get("identity") != identity:
        return False, []

    saved_observed_tools = saved_round.get("observed_tools")
    if not isinstance(saved_observed_tools, list):
        return True, []

    candidates_by_id = {(tool_call.id, tool_result.id): (tool_call, tool_result, payload) for tool_call, tool_result, payload in terminal_candidates}
    observed_tools: list[dict] = []
    for saved_tool in saved_observed_tools:
        if not isinstance(saved_tool, dict):
            continue
        candidate = candidates_by_id.get((saved_tool.get("tool_call_id"), saved_tool.get("tool_result_message_id")))
        if candidate is None:
            continue
        tool_call, tool_result, payload = candidate
        terminal_session_id = payload["terminal_session_id"]
        watch_task = await _get_replayed_terminal_watch(
            db,
            task_id=saved_tool.get("task_id"),
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            terminal_session_id=terminal_session_id,
        )
        if watch_task is None:
            continue
        observed_tools.append(
            {
                "task_id": watch_task.id,
                "tool_call_id": tool_call.id,
                "tool_name": tool_call.name,
                "tool_result_message_id": tool_result.id,
                "response_id": response_id,
                "terminal_watch": True,
                "terminal_auto_watch": True,
                "terminal_session_id": terminal_session_id,
            }
        )
    return True, observed_tools


async def _store_claimed_terminal_execution_state(
    db,
    *,
    work_id: int,
    worker_id: str,
    origin_work,
    state: dict,
) -> None:
    """在工作占用归属校验后保存终端执行状态。"""
    claimed = await session_reply_work_item_crud.update_claimed(
        db,
        work_id=work_id,
        worker_id=worker_id,
        values={"execution_state": state},
        commit=False,
    )
    if not claimed:
        raise RuntimeError(t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
    origin_work.execution_state = state


def _merge_terminal_wait_response(
    pure_response: dict | None,
    observed_tools: list[dict],
) -> dict | None:
    """合并外部任务与终端观察项目并按关联身份整理等待清单。"""
    pending_tools = []
    if pure_response is not None:
        pending_tools = pure_response["pending_tools"]

    pending_tools_by_key: dict[tuple, dict] = {}
    for pending_tool in pending_tools:
        key = ("task", pending_tool.get("task_id"))
        if "child_work_id" in pending_tool:
            key = ("child", pending_tool.get("child_work_id"), pending_tool.get("tool_call_id"))
        pending_tools_by_key.setdefault(key, pending_tool)
    for observed_tool in observed_tools:
        pending_tools_by_key.setdefault(("task", observed_tool["task_id"]), observed_tool)

    if not pending_tools_by_key:
        return None
    return {
        "status": "waiting_external_work",
        "pending_tools": list(pending_tools_by_key.values()),
    }


async def build_terminal_wait_response(
    db,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    tool_calls: list[InternalToolCall],
    tool_results: list[InternalMessage],
    response_id: str | None = None,
) -> dict | None:
    """核对已交付子代理与终端读写进度，创建或复用自动观察并保存本轮等待状态。"""
    pure_response = _build_external_wait_response(tool_calls, tool_results, response_id)
    if pure_response is not None:
        for pending_tool in pure_response["pending_tools"]:
            if pending_tool.get("tool_name") == TERMINAL_WATCH_TOOL_NAME:
                pending_tool["terminal_watch"] = True

    claim_info = db.info.get(SESSION_REPLY_WORK_CLAIM_INFO_KEY)
    if claim_info is None:
        return pure_response
    if not isinstance(claim_info, (tuple, list)) or len(claim_info) != 2 or not isinstance(claim_info[0], int) or isinstance(claim_info[0], bool) or claim_info[0] <= 0 or not isinstance(claim_info[1], str) or not claim_info[1]:
        raise RuntimeError(t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))

    origin_work_id, worker_id = claim_info
    if pure_response is not None:
        filtered_pending_tools: list[dict] = []
        # 派发回执保持原样，是否还需等待以已保存的交付状态为准。
        for slot in pure_response["pending_tools"]:
            call = None
            if "child_work_id" in slot:
                call = await subagent_crud.get_call(
                    db,
                    parent_work_id=origin_work_id,
                    tool_call_id=slot["tool_call_id"],
                )
            if call is not None and call.delivered is True and call.child_work_id == slot.get("child_work_id") and call.subagent_id == slot.get("subagent_id"):
                continue
            filtered_pending_tools.append(slot)
        if filtered_pending_tools:
            pure_response["pending_tools"] = filtered_pending_tools
        else:
            pure_response = None

    tool_calls_by_id = {tool_call.id: tool_call for tool_call in tool_calls}
    terminal_candidates: list[tuple[InternalToolCall, InternalMessage, dict]] = []
    terminal_created = False
    for tool_result in tool_results:
        tool_call = tool_calls_by_id.get(tool_result.tool_call_id)
        if tool_call is None:
            continue
        if tool_call.name != SHELL_TOOL_NAME and (tool_call.name != TERMINAL_TOOL_NAME or tool_call.arguments.get("operation") not in ("read", "write")):
            continue

        try:
            payload = json.loads(tool_result.content or "")
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("error") or payload.get("status") in ("failed", "execution_unknown") or tool_result.tool_execution_status in ("failed", "execution_unknown"):
            continue
        if tool_call.name == SHELL_TOOL_NAME and (tool_call.arguments.get("execution_mode") != "interactive" or payload.get("status") == "lost" or payload.get("exit_code") not in (None, 0)):
            continue
        if tool_call.name == SHELL_TOOL_NAME:
            try:
                ShellInteractiveHandoffResult.model_validate(payload)
            except (TypeError, ValueError):
                continue
            terminal_created = True
            continue

        terminal_session_id = payload.get("terminal_session_id")
        if not isinstance(terminal_session_id, str) or not terminal_session_id:
            continue
        terminal_candidates.append((tool_call, tool_result, payload))
    if not terminal_candidates:
        return pure_response

    origin_work = await session_reply_work_item_crud.get(db, origin_work_id)
    if origin_work is None:
        raise RuntimeError(t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
    await db.refresh(origin_work)
    if origin_work.uid != uid or origin_work.session_id != session_id or origin_work.profile_id != profile_id or origin_work.status != SessionReplyWorkStatus.RUNNING or origin_work.locked_by != worker_id:
        raise RuntimeError(t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
    state = dict(origin_work.execution_state) if isinstance(origin_work.execution_state, dict) else {}
    input_message_ids = list(origin_work.input_message_ids or [])
    round_identity = {
        "input_message_ids": input_message_ids,
        "terminal_candidates": [[tool_call.id, tool_result.id] for tool_call, tool_result, _ in terminal_candidates],
        "terminal_created": terminal_created,
    }
    is_replay, observed_tools = await _replay_terminal_wait_round(
        db,
        state=state,
        identity=round_identity,
        terminal_candidates=terminal_candidates,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        response_id=response_id,
    )
    if is_replay:
        return _merge_terminal_wait_response(pure_response, observed_tools)

    terminal_ids_with_progress: set[str] = set()
    pending_reads: dict[str, tuple[InternalToolCall, InternalMessage, dict, dict, int, str | None]] = {}
    for tool_call, tool_result, payload in terminal_candidates:
        terminal_session_id = payload["terminal_session_id"]
        progress = get_terminal_read_progress(state, input_message_ids, terminal_session_id)
        previous_call_id = progress.get("last_tool_call_id")
        previous_status = progress.get("status")
        is_write = tool_call.arguments.get("operation") == "write"
        if is_write and payload.get("duplicate") is not False:
            continue
        is_new_read = not is_write and previous_call_id != tool_call.id
        if is_new_read:
            progress.pop("last_watch_task_id", None)
        if is_write:
            terminal_ids_with_progress.add(terminal_session_id)
            progress.pop("status", None)
            offset = None
        if not is_write:
            offset = terminal_read_wait_offset(
                progress,
                payload,
                tool_call_id=tool_call.id,
                read_output=tool_call.arguments.get("read_output", True),
            )
        if is_new_read and (offset is None or (previous_status is not None and progress.get("status") != previous_status)):
            terminal_ids_with_progress.add(terminal_session_id)
        store_terminal_read_progress(state, input_message_ids, terminal_session_id, progress)
        await _store_claimed_terminal_execution_state(
            db,
            work_id=origin_work_id,
            worker_id=worker_id,
            origin_work=origin_work,
            state=state,
        )
        if is_write:
            continue
        if offset is None:
            continue
        if previous_call_id == tool_call.id and terminal_session_id in pending_reads:
            continue
        pending_reads[terminal_session_id] = (tool_call, tool_result, payload, progress, offset, previous_call_id)

    if terminal_ids_with_progress or terminal_created:
        state["terminal_wait_round"] = {
            "identity": round_identity,
            "observed_tools": [],
        }
        await _store_claimed_terminal_execution_state(
            db,
            work_id=origin_work_id,
            worker_id=worker_id,
            origin_work=origin_work,
            state=state,
        )
        await db.commit()
        return pure_response

    observed_tools = []
    for terminal_session_id, (tool_call, tool_result, payload, progress, offset, previous_call_id) in pending_reads.items():
        watch_task = None
        if previous_call_id == tool_call.id:
            watch_task = await _get_replayed_terminal_watch(
                db,
                task_id=progress.get("last_watch_task_id"),
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                terminal_session_id=terminal_session_id,
            )
        if previous_call_id == tool_call.id and watch_task is None:
            continue
        if previous_call_id != tool_call.id:
            watch_task = await ensure_terminal_auto_watch(
                db,
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                terminal_session_id=terminal_session_id,
                after_offset=offset,
                session_status=payload["status"],
                condition="output",
            )
        if previous_call_id != tool_call.id and watch_task is None:
            continue
        if previous_call_id != tool_call.id:
            progress["last_watch_task_id"] = watch_task.id
            store_terminal_read_progress(state, input_message_ids, terminal_session_id, progress)
            await _store_claimed_terminal_execution_state(
                db,
                work_id=origin_work_id,
                worker_id=worker_id,
                origin_work=origin_work,
                state=state,
            )
        observed_tools.append(
            {
                "task_id": watch_task.id,
                "tool_call_id": tool_call.id,
                "tool_name": tool_call.name,
                "tool_result_message_id": tool_result.id,
                "response_id": response_id,
                "terminal_watch": True,
                "terminal_auto_watch": True,
                "terminal_session_id": terminal_session_id,
            }
        )

    state["terminal_wait_round"] = {
        "identity": round_identity,
        "observed_tools": observed_tools,
    }
    await _store_claimed_terminal_execution_state(
        db,
        work_id=origin_work_id,
        worker_id=worker_id,
        origin_work=origin_work,
        state=state,
    )
    await db.commit()
    return _merge_terminal_wait_response(pure_response, observed_tools)


__all__ = ["build_terminal_wait_response"]
