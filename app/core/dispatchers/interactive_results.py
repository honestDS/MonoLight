"""
负责交互运行中的恢复通知、外部结果接入与回复对象组装。
"""

import json
import time
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import END_SESSION_SCOPE_FOREGROUND, SESSION_REPLY_WORK_CLAIM_INFO_KEY
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.dispatchers.interactive_state import InteractiveDispatchState
from app.core.utils.assistant_files import merge_assistant_files
from app.core.utils.dispatcher.helpers import dump_output_history, extract_files_to_user
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.models.message import InternalMessage, MessageRole, MessageType
from app.schemas.response import LLMChoice, LLMChoiceMessage, LLMResponse


async def _restore_pending_resume_messages(
    db: AsyncSession,
    messages: list[InternalMessage],
    pending_message_ids: list[Any],
    uid: str,
    session_id: str,
    profile_id: int,
    execution_scope: str | None,
    frozen_context_messages: list[InternalMessage] | None,
    upper_message_id: int | None,
) -> int | None:
    # 依用户会话配置补入后台与子代理恢复通知，按执行范围更新总结边界
    existing_message_ids = {item.id for item in messages if isinstance(item.id, int) and not isinstance(item.id, bool) and item.id > 0}
    pending_rows = []
    for pending_message_id in pending_message_ids:
        if not isinstance(pending_message_id, int) or isinstance(pending_message_id, bool) or pending_message_id <= 0:
            continue
        if pending_message_id in existing_message_ids:
            continue
        pending_row = await message_crud.get(db, pending_message_id)
        if pending_row is None:
            continue
        if pending_row.uid != uid or pending_row.session_id != session_id or pending_row.profile_id != profile_id:
            continue
        if pending_row.type not in {MessageType.BACKGROUND_TASK_RESULT, MessageType.SUBAGENT_RESULT}:
            continue
        pending_rows.append(pending_row)
        existing_message_ids.add(pending_message_id)

    if pending_rows:
        messages.extend(parse_db_messages_to_internal(pending_rows))

    if execution_scope != END_SESSION_SCOPE_FOREGROUND or frozen_context_messages is not None:
        return upper_message_id

    latest_user_message_id = None
    for item in messages:
        if item.role != MessageRole.USER:
            continue
        if not isinstance(item.id, int) or isinstance(item.id, bool) or item.id <= 0:
            continue
        if latest_user_message_id is None or item.id > latest_user_message_id:
            latest_user_message_id = item.id

    if latest_user_message_id is None:
        return upper_message_id
    if isinstance(upper_message_id, int) and not isinstance(upper_message_id, bool) and upper_message_id > latest_user_message_id:
        return upper_message_id
    return latest_user_message_id


async def _append_external_results(state: InteractiveDispatchState) -> bool:
    # 接收主会话外部任务结果通知，更新恢复标记并提取文件
    db = state.db
    uid = state.uid
    session_id = state.session_id
    profile = state.profile
    if state.execution_scope != END_SESSION_SCOPE_FOREGROUND:
        return False

    from app.core.background_tasks.result_delivery import receive_pending_external_results

    markers = await receive_pending_external_results(
        db,
        uid=uid,
        session_id=session_id,
        profile_id=profile.id,
    )
    if not markers:
        return False

    existing_message_ids = {item.id for item in state.messages if isinstance(item.id, int) and not isinstance(item.id, bool) and item.id > 0}
    pending_message_ids = list(state.checkpoint_state.pending_resume_message_ids)
    seen_pending_ids = set(pending_message_ids)
    file_result_messages: list[InternalMessage] = []
    received = False
    for marker in markers:
        marker_id = marker.id
        if not isinstance(marker_id, int) or isinstance(marker_id, bool) or marker_id <= 0:
            continue
        received = True
        if marker_id not in seen_pending_ids:
            seen_pending_ids.add(marker_id)
            pending_message_ids.append(marker_id)
        if marker_id not in existing_message_ids:
            state.messages.append(marker)
            existing_message_ids.add(marker_id)

        if not isinstance(marker.content, str):
            continue
        try:
            payload = json.loads(marker.content)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue

        if payload.get("type") == "external_work_resume":
            task_entries = payload.get("tasks")
        elif payload.get("type") == "background_tool_result":
            task_entries = [payload]
            if isinstance(payload.get("tasks"), list):
                task_entries.extend(payload["tasks"])
        elif isinstance(payload.get("tasks"), list):
            task_entries = payload["tasks"]
        else:
            task_entries = [payload]
        if not isinstance(task_entries, list):
            continue
        for task_entry in task_entries:
            task_payload = task_entry.get("task") if isinstance(task_entry, dict) and "task" in task_entry else task_entry
            if isinstance(task_payload, dict) and "content" in task_payload:
                task_payload = task_payload["content"]
            task_payloads = task_payload if isinstance(task_payload, list) else [task_payload]
            for item in task_payloads:
                if isinstance(item, (dict, list)):
                    item = json.dumps(item, ensure_ascii=False)
                if isinstance(item, str):
                    file_result_messages.append(InternalMessage(role=MessageRole.TOOL, content=item))

    state.checkpoint_state.pending_resume_message_ids = pending_message_ids
    if file_result_messages:
        state.files_to_user[:] = merge_assistant_files(
            state.files_to_user,
            extract_files_to_user(file_result_messages),
        )
    return received


async def _get_received_task_ids(state: InteractiveDispatchState) -> list[int]:
    # 在当前工作身份范围读取去重后的已接收任务 ID
    db = state.db
    uid = state.uid
    session_id = state.session_id
    profile = state.profile
    claim = getattr(db, "info", {}).get(SESSION_REPLY_WORK_CLAIM_INFO_KEY)
    if not isinstance(claim, tuple) or len(claim) != 2 or not isinstance(claim[0], int) or isinstance(claim[0], bool) or claim[0] <= 0 or not isinstance(claim[1], str) or not claim[1].strip():
        return []
    work = await session_reply_work_item_crud.get(db, claim[0])
    if work is None or work.uid != uid or work.session_id != session_id or work.profile_id != profile.id or work.locked_by != claim[1]:
        return []
    await db.refresh(work)
    execution_state = work.execution_state if isinstance(work.execution_state, dict) else {}
    task_ids = execution_state.get("received_external_task_ids")
    if not isinstance(task_ids, list):
        return []
    return list(dict.fromkeys(task_id for task_id in task_ids if isinstance(task_id, int) and not isinstance(task_id, bool) and task_id > 0))


def _build_skip_reply_response(state: InteractiveDispatchState, show_tool_calls: bool) -> dict[str, Any]:
    # 按静默回复标记组装历史与请求用量回执
    response: dict[str, Any] = {
        "skip_reply": True,
        "choices": [],
        "history": dump_output_history(
            state.turn_messages,
            show_tool_calls=show_tool_calls,
        ),
        "files": None,
    }
    if state.latest_llm_request_metadata is not None:
        response["llm_request_metadata"] = state.latest_llm_request_metadata
    return response


def _build_interactive_response(state: InteractiveDispatchState, show_tool_calls: bool) -> dict[str, Any]:
    # 组装交互轮次的模型回复、历史、文件与请求用量信息
    response = LLMResponse(
        choices=[
            LLMChoice(
                message=LLMChoiceMessage(
                    role=MessageRole.ASSISTANT,
                    content=state.final_ai_content,
                    reasoning_content=state.final_reasoning_content,
                    refusal=state.final_refusal,
                    provider_metadata=state.final_message_provider_metadata,
                ),
                finish_reason=state.final_finish_reason or "stop",
                finish_details=state.final_finish_details,
                provider_metadata=state.final_provider_metadata,
                created_at=time.time(),
            )
        ],
        history=dump_output_history(
            state.turn_messages,
            show_tool_calls=show_tool_calls,
        ),
        files=state.files_to_user or None,
    ).model_dump()
    if state.latest_llm_request_metadata is not None:
        response["llm_request_metadata"] = state.latest_llm_request_metadata
    return response
