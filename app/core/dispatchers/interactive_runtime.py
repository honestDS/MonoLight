"""交互对话运行时负责配置解析与消息准备、恢复状态构建、用户追加输入、前置记忆召回以及生成与工具轮次协调。
统一处理阶段通知、执行检查点、结果消息与文件整理和回复输出，具体生成与工具执行由对应组件承接。
"""

import asyncio
import hashlib
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable, MutableSet
from datetime import datetime
from typing import Any, Literal

from pydantic import TypeAdapter
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.channel.router import select_channel
from app.core.constants import (
    END_SESSION_SCOPE_FOREGROUND,
    ERR_CHAT_CHANNEL_NOT_FOUND,
    ERR_INTERNAL_SERVER_ERROR,
    ERR_MESSAGE_PLATFORM_NOT_FOUND,
    ERR_SESSION_REPLY_LEASE_LOST,
    GOAL_EXECUTION_PHASE_FINALIZING,
    GOAL_EXECUTION_PHASE_RUNNING,
    LOG_DISPATCHER_LLM_LOOP_TERMINATED,
    LOG_DISPATCHER_LLM_LOOP_TERMINATED_SKIP_REPLY,
    LOG_DISPATCHER_MAIN_AGENT_MESSAGE,
    SESSION_REPLY_INPUT_WAKEUP_INFO_KEY,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    TOOL_WORKFLOW_SUBAGENT,
)
from app.core.crud.account.user import user_crud
from app.core.crud.message_platform.platform import message_platform_crud
from app.core.crud.profile.profile import profile_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.session import session_crud
from app.core.dispatchers.interactive_generation import (
    InteractiveGenerationResult,
    generate_interactive_turn,
)
from app.core.dispatchers.interactive_state import build_interactive_dispatch_state
from app.core.dispatchers.memory import MemoryRecallContext, run_memory_recall_precheck
from app.core.exceptions import BaseBusinessException, LLMException, ServerException
from app.core.i18n import t
from app.core.log import get_logger
from app.core.profile.selection import resolve_profile_for_session
from app.core.prompts import PROMPT_MAX_TURNS_REACHED
from app.core.tools import get_tools_for_profile
from app.core.tools.end_session import (
    is_end_session_signal,
    is_skip_reply_signal,
    persist_end_session_control,
)
from app.core.utils.assistant_files import build_assistant_files_content as build_assistant_content
from app.core.utils.assistant_files import materialize_generated_images, merge_assistant_files
from app.core.utils.context_summary.common import ContextSummaryWorkValidityChecker
from app.core.utils.dispatcher.append_new_user_messages import append_new_user_messages
from app.core.utils.dispatcher.helpers import (
    dump_output_history,
    extract_files_to_user,
    get_multimodal_from_entry,
    resolve_chat_params,
)
from app.core.utils.dispatcher.mark_initial_message_processed import mark_initial_message_processed
from app.core.utils.dispatcher.prepare_messages import prepare_messages
from app.core.utils.dispatcher.process_single_tool import prevalidate_tool_round
from app.core.utils.dispatcher.save_assistant_message import save_assistant_message
from app.core.utils.dispatcher.save_initial_message import save_initial_message
from app.core.utils.dispatcher.user_input_batch import UserInputBatch
from app.core.utils.dispatcher.validate_profile_and_cfg import validate_profile_and_cfg
from app.core.utils.message_assembler import MessageAssembler
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.core.utils.message_references import format_message_for_log
from app.core.utils.reply_activity import ReplyActivityCallback, ReplyPhase, create_reply_phase_notifier
from app.core.utils.time import get_local_time
from app.models.message import InternalMessage, MessageRole, MessageType
from app.schemas.response import LLMChoice, LLMChoiceMessage, LLMResponse

from .interactive_helpers import (
    _AdditionalUserMessagesContext,
    _fetch_additional_user_messages,
    _save_execution_checkpoint,
    memory_recall_needs_precheck,
    update_memory_recall_boundary,
)
from .interactive_tools import handle_interactive_tool_round

__all__ = [
    "dispatch_interactive",
]

logger = get_logger(__name__)


async def _save_generated_response(
    db: AsyncSession,
    session_id: str,
    uid: str,
    profile_id: int,
    display_msg: InternalMessage,
    dedupe_key: str | None,
    created_at: datetime | None,
    response_id: str,
    turn: int,
    stream_event_callback: Callable[[dict[str, Any]], Awaitable[None]] | None,
):
    # 按去重键保存助手生成消息，协调片段撤回与再次保存
    original_content = display_msg.content
    try:
        return await save_assistant_message(
            db,
            session_id,
            uid,
            profile_id,
            display_msg,
            dedupe_key=dedupe_key,
            created_at=created_at,
        )
    except SQLAlchemyError:
        await db.rollback()
        if stream_event_callback is None:
            raise
        await stream_event_callback(
            {
                "type": "response_retracted",
                "reason": "persistence_failed",
                "response_id": response_id,
                "turn": turn,
            }
        )
        display_msg.content = original_content
        return await save_assistant_message(
            db,
            session_id,
            uid,
            profile_id,
            display_msg,
            dedupe_key=dedupe_key,
            created_at=created_at,
        )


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


async def dispatch_interactive(
    db: AsyncSession,
    message: str | list[dict[str, Any]],
    uid: str,
    session_id: str = "default",
    attachments: list[str] | None = None,
    active_tasks: MutableSet[asyncio.Task] | None = None,
    session_source: str = "http",
    persisted_initial_message: InternalMessage | None = None,
    history_before_id: int | None = None,
    frozen_user_message_ids: list[int] | None = None,
    final_message_dedupe_key: str | None = None,
    persisted_profile_id: int | None = None,
    stream_event_callback: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    reply_activity_callback: ReplyActivityCallback | None = None,
    context_summary_lifecycle_callback: Callable[[dict[str, object]], Awaitable[None]] | None = None,
    additional_user_messages_fetcher: Callable[[], Awaitable[UserInputBatch | list[InternalMessage] | None]] | None = None,
    execution_resume_state: dict[str, Any] | None = None,
    execution_checkpoint_callback: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    execution_yield_checker: Callable[[], Awaitable[bool]] | None = None,
    context_summary_work_validity_checker: ContextSummaryWorkValidityChecker | None = None,
    expose_tool_call_content: bool = True,
    show_tool_calls: bool = True,
    additional_system_prompt: str | None = None,
    dispatcher_mode: Literal["non_stream", "stream"] = "non_stream",
    request_metadata_callback: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    actor_uid: str | None = None,
    actor_username: str | None = None,
    initial_message_type: MessageType = MessageType.TEXT,
    execution_scope: str | None = None,
    tool_workflow: str | None = None,
    frozen_context_messages: list[InternalMessage] | None = None,
    call_context: str | None = None,
    cache_key: str | None = None,
    *,
    validate_initial_message_before_save: Callable[..., Awaitable[None]],
):
    # 解析可信身份与配置，构建或恢复上下文，协调追加输入、记忆召回、生成、工具、阶段与检查点，并返回完整回复或外部等待、让出执行结果
    try:
        activity_callback = stream_event_callback
        if reply_activity_callback is not None:
            activity_callback = reply_activity_callback
        notify_phase = create_reply_phase_notifier(activity_callback)
        await notify_phase(ReplyPhase.THINKING)

        dispatch_logger = logger if dispatcher_mode == "non_stream" else get_logger("app.core.dispatchers.stream")
        if actor_username:
            username = actor_username
        else:
            user = await user_crud.get_by_uid(db, actor_uid if actor_uid is not None else uid)
            username = user.username if user else "Unknown"
        profile = await profile_crud.get_with_relations(db, persisted_profile_id) if persisted_profile_id is not None else await resolve_profile_for_session(db, uid=uid, session_id=session_id)

        log_content = message
        if execution_resume_state is None and persisted_initial_message is not None and persisted_initial_message.message_references:
            log_content = format_message_for_log(persisted_initial_message)
        log_key = "LOG_DISPATCHER_USER_MESSAGE"
        if tool_workflow == TOOL_WORKFLOW_SUBAGENT:
            log_key = LOG_DISPATCHER_MAIN_AGENT_MESSAGE
        if execution_resume_state is None:
            log_message = t(
                log_key,
                username=username,
                message=log_content,
                attachments=str(attachments),
            )
            dispatch_logger.bind(uid=uid, session_id=session_id).info(log_message)

        await validate_initial_message_before_save(
            db,
            message,
            uid,
            session_id,
            profile,
            attachments,
            tool_workflow=tool_workflow,
        )

        initial_msg = persisted_initial_message or await save_initial_message(db, session_id, uid, profile, message, attachments, source=session_source)

        queue_managed = persisted_initial_message is not None
        additional_user_messages_context = _AdditionalUserMessagesContext(
            db=db,
            session_id=session_id,
            uid=uid,
            queue_managed=queue_managed,
            fetcher=additional_user_messages_fetcher,
        )
        state = build_interactive_dispatch_state(
            db=db,
            uid=uid,
            actor_uid=actor_uid,
            session_id=session_id,
            active_tasks=active_tasks,
            session_source=session_source,
            frozen_user_message_ids=frozen_user_message_ids,
            final_message_dedupe_key=final_message_dedupe_key,
            context_summary_lifecycle_callback=context_summary_lifecycle_callback,
            context_summary_work_validity_checker=context_summary_work_validity_checker,
            expose_tool_call_content=expose_tool_call_content,
            show_tool_calls=show_tool_calls,
            dispatcher_mode=dispatcher_mode,
            request_metadata_callback=request_metadata_callback,
            stream_event_callback=stream_event_callback,
            notify_phase=notify_phase,
            dispatch_logger=dispatch_logger,
            username=username,
            profile=profile,
            initial_msg=initial_msg,
            queue_managed=queue_managed,
            additional_user_messages_context=additional_user_messages_context,
            execution_resume_state=execution_resume_state,
            execution_checkpoint_callback=execution_checkpoint_callback,
            initial_message_type=initial_message_type,
            execution_scope=execution_scope,
            tool_workflow=tool_workflow,
            context_frozen=frozen_context_messages is not None,
            call_context=call_context,
        )
        is_subagent_work = state.tool_workflow == TOOL_WORKFLOW_SUBAGENT
        accepts_additional_messages = state.execution_scope == END_SESSION_SCOPE_FOREGROUND or is_subagent_work
        generation_result_adapter = TypeAdapter(InteractiveGenerationResult)
        pending_generation = execution_resume_state.get("pending_generation") if execution_resume_state is not None else None
        if pending_generation is not None:
            state.latest_llm_request_metadata = pending_generation["llm_request_metadata"]

        async def _send_yielded_turn_end(saved_msg: Any, response_id: str) -> None:
            # 发布因新输入让出执行的已保存轮次结束事件
            if stream_event_callback is None:
                return
            await stream_event_callback(
                {
                    "type": "turn_end",
                    "message_id": saved_msg.id,
                    "response_id": response_id,
                    "turn": state.current_turn,
                    "content": saved_msg.content,
                    "reasoning_content": saved_msg.reasoning_content,
                    "finish_reason": "stop",
                    "finish_details": {"reason": "user_input"},
                }
            )

        async def _save_yielded_generation(
            response_id: str,
            content_parts: list[str],
            reasoning_content_parts: list[str],
            created_at: datetime,
        ) -> None:
            # 保存已捕获正文与思考片段，登记让出执行检查点
            content = "".join(content_parts)
            reasoning_content = "".join(reasoning_content_parts)
            if not content.strip() and not reasoning_content.strip():
                await _save_execution_checkpoint(
                    state.checkpoint_state,
                    state.messages,
                    state.current_turn,
                    pending_generation=None,
                    yield_to_user_pending=True,
                )
                return

            display_msg = InternalMessage(
                role=MessageRole.ASSISTANT,
                content=content,
                reasoning_content=reasoning_content,
                type=MessageType.TEXT,
                tool_calls=[],
            )
            saved_msg = await _save_generated_response(
                db,
                session_id,
                uid,
                profile.id,
                display_msg,
                dedupe_key=hashlib.sha256(f"yielded:{response_id}".encode()).hexdigest(),
                created_at=created_at,
                response_id=response_id,
                turn=state.current_turn,
                stream_event_callback=stream_event_callback,
            )
            display_msg.id = saved_msg.id
            display_msg.type = saved_msg.type
            display_msg.created_at = saved_msg.created_at
            state.messages.append(display_msg)
            state.turn_messages.append(display_msg)
            await _send_yielded_turn_end(saved_msg, response_id)
            await _save_execution_checkpoint(
                state.checkpoint_state,
                state.messages,
                state.current_turn,
                pending_generation=None,
                yield_to_user_pending=True,
            )

        async def _yield_captured_generation_if_requested(
            response_id: str,
            content: list[str],
            reasoning_content: list[str],
            created_at: datetime,
        ) -> bool:
            # 查询让出请求并保存已捕获片段
            if not await execution_yield_checker():
                return False
            await _save_yielded_generation(response_id, content, reasoning_content, created_at)
            return True

        async def _yield_to_user_if_requested() -> bool:
            # 检查用户输入让出条件并保存执行检查点
            if execution_yield_checker is None or not await execution_yield_checker():
                return False
            await _save_execution_checkpoint(
                state.checkpoint_state,
                state.messages,
                state.current_turn,
                pending_generation=None,
                yield_to_user_pending=True,
            )
            return True

        async def _run_generation(response_id: str) -> InteractiveGenerationResult | None:
            # 协调单轮生成与用户输入唤醒，按需保存阶段输出并让出执行
            if execution_yield_checker is None:
                return await generate_interactive_turn(
                    state,
                    current_tools=state.tools,
                    tool_choice="auto",
                    response_id=response_id,
                    cache_key=cache_key,
                    preserve_resume_context=False,
                )

            original_stream_event_callback = state.stream_event_callback
            captured_content: list[str] = []
            captured_reasoning_content: list[str] = []
            request_started_at = get_local_time()
            tasks: list[asyncio.Task] = []

            async def _capture_stream_event(event: dict[str, Any]) -> None:
                # 转发流事件，按当前响应累计正文与思考内容，撤回时同步清理累计
                nonlocal captured_content, captured_reasoning_content
                await original_stream_event_callback(event)
                if event.get("response_id") != response_id:
                    return
                if event.get("type") == "response_retracted" and event.get("reason") == "generation_discarded":
                    captured_content.clear()
                    captured_reasoning_content.clear()
                    return
                content = event.get("content")
                if event.get("type") == "content" and isinstance(content, str):
                    captured_content.append(content)
                if event.get("type") == "reasoning" and isinstance(content, str):
                    captured_reasoning_content.append(content)

            async def _generate() -> InteractiveGenerationResult:
                # 以保留恢复通知的方式请求单轮生成
                return await generate_interactive_turn(
                    state,
                    current_tools=state.tools,
                    # 最终阶段由本地阶段拦截，避免依赖上游对 none 的处理差异。
                    tool_choice="auto",
                    response_id=response_id,
                    cache_key=cache_key,
                    preserve_resume_context=True,
                )

            async def _run_without_input_wakeup() -> InteractiveGenerationResult | None:
                # 生成完成后复核用户让出请求并返回本轮结果
                generation_result = await _generate()
                if await _yield_captured_generation_if_requested(
                    response_id,
                    captured_content,
                    captured_reasoning_content,
                    request_started_at,
                ):
                    return None
                return generation_result

            input_wakeup = getattr(db, "info", {}).get(SESSION_REPLY_INPUT_WAKEUP_INFO_KEY)
            if state.stream_event_callback is not None:
                state.stream_event_callback = _capture_stream_event

            try:
                if not isinstance(input_wakeup, asyncio.Event):
                    return await _run_without_input_wakeup()

                async def _wait_for_user_input() -> bool:
                    # 等待输入唤醒并复核让出条件
                    while True:
                        input_wakeup.clear()
                        if await execution_yield_checker():
                            return True
                        await input_wakeup.wait()

                generation_task = asyncio.create_task(_generate())
                tasks.append(generation_task)
                input_task = asyncio.create_task(_wait_for_user_input())
                tasks.append(input_task)
                done, _ = await asyncio.wait(
                    (generation_task, input_task),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if input_task in done:
                    await input_task
                    generation_task.cancel()
                    await asyncio.gather(generation_task, return_exceptions=True)
                    await _save_yielded_generation(
                        response_id,
                        captured_content,
                        captured_reasoning_content,
                        request_started_at,
                    )
                    return None

                generation_result = await generation_task
                input_task.cancel()
                await asyncio.gather(input_task, return_exceptions=True)
                if await _yield_captured_generation_if_requested(
                    response_id,
                    captured_content,
                    captured_reasoning_content,
                    request_started_at,
                ):
                    return None
                return generation_result
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                try:
                    if tasks:
                        await asyncio.gather(*tasks, return_exceptions=True)
                finally:
                    state.stream_event_callback = original_stream_event_callback

        async def append_external_results() -> bool:
            # 接收主会话外部任务结果通知，更新恢复标记并提取文件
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

        async def get_received_task_ids() -> list[int]:
            # 在当前工作身份范围读取去重后的已接收任务 ID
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

        def build_skip_reply_response() -> dict[str, Any]:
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

        if state.checkpoint_state.reply_skipped:
            return build_skip_reply_response()

        session = await session_crud.get_by_session_id(db, session_id)
        if session is not None:
            await db.refresh(session)
            state.goal_mode = session.goal_mode
            state.max_turns = session.max_turns
            if session.stream_llm_request is not None:
                state.stream_llm_request = session.stream_llm_request
            if session.source not in {"http", "ws"}:
                platform = await message_platform_crud.get_platform_for_session(db, uid=uid, session_id=session_id, source=session.source)
                if platform is None:
                    if session.source == "weixin-openclaw":
                        raise BaseBusinessException(message=ERR_MESSAGE_PLATFORM_NOT_FOUND)
                else:
                    platform_config = platform.config or {}
                    if session.stream_llm_request is None:
                        state.stream_llm_request = platform_config.get("stream_llm_request", False)

        initial_memory_recall_boundary = state.checkpoint_state.memory_recall_boundary_message_id
        resumed_memory_recall_boundary = execution_resume_state.get("memory_recall_boundary_message_id") if execution_resume_state else None
        resumed_memory_recall_status = execution_resume_state.get("memory_recall_status") if execution_resume_state else None
        reuse_saved_input = execution_resume_state is not None and execution_resume_state.get("reload_history") is not True

        while True:
            try:
                state.cfg = await validate_profile_and_cfg(db, profile)
                memory_config = getattr(state.cfg, "memory", None)
                state.memory_enabled = bool(getattr(memory_config, "enabled", False))
                state.memory_precheck_enabled = state.memory_enabled and not is_subagent_work and bool(getattr(memory_config, "precheck_enabled", True))
                if not state.memory_enabled:
                    state.checkpoint_state.memory_recall_boundary_message_id = None
                    state.checkpoint_state.memory_recall_status = None
                elif state.checkpoint_state.memory_recall_boundary_message_id is None:
                    update_memory_recall_boundary(state.checkpoint_state, initial_memory_recall_boundary)
                    if resumed_memory_recall_boundary == initial_memory_recall_boundary:
                        state.checkpoint_state.memory_recall_status = resumed_memory_recall_status

                if state.is_first_iter:
                    await mark_initial_message_processed(db, state.initial_msg.id)

                if is_subagent_work:
                    state.chat_channel = state.cfg.channel.resolve_subagent_channel()
                    state.chat_cursor_key = f"{profile.id}:SUBAGENT"
                    channel_call_context = f"subagent_dispatch_{dispatcher_mode}"
                else:
                    state.chat_channel = state.cfg.channel.chat_channel
                    state.chat_cursor_key = f"{profile.id}:CHAT"
                    channel_call_context = f"chat_dispatch_{dispatcher_mode}"

                selection = await select_channel(
                    db,
                    state.chat_channel,
                    "CHAT",
                    call_context=channel_call_context,
                    cursor_key=state.chat_cursor_key,
                )
                if not selection:
                    raise LLMException(message=ERR_CHAT_CHANNEL_NOT_FOUND)

                state.chat_channel_obj, state.model_entry, state.channel_rule = selection
                state.img_understanding, state.audio_understanding, state.video_understanding = get_multimodal_from_entry(state.model_entry)
                state.chat_params = resolve_chat_params(state.model_entry, state.chat_channel)
                state.tools, state.allowed_knowledge_base_ids = await get_tools_for_profile(
                    db,
                    profile,
                    actor_uid=actor_uid,
                    goal_mode=state.goal_mode,
                    tool_workflow=state.tool_workflow,
                )

                reload_history = False
                if state.execution_resume_state is not None:
                    resume_state = state.execution_resume_state
                    if resume_state.get("reload_history") is True:
                        reload_history = True
                        from app.core.background_tasks.external_work import prepare_external_work_resume

                        resume_state = await prepare_external_work_resume(
                            db,
                            uid=uid,
                            session_id=session_id,
                            profile_id=profile.id,
                            checkpoint=resume_state,
                        )
                        state.checkpoint_state.pending_resume_message_ids = list(resume_state.get("pending_resume_message_ids", []))
                        upper_message_id = resume_state.get("context_summary_fixed_upper_message_id")
                        if isinstance(upper_message_id, int) and not isinstance(upper_message_id, bool) and upper_message_id > 0:
                            state.checkpoint_state.upper_message_id = upper_message_id
                        if resume_state.get("reload_history") is True:
                            if frozen_context_messages is not None:
                                resume_messages = [InternalMessage.model_validate(item) for item in resume_state.get("messages", [])]
                                frozen_resume_messages = [item for item in resume_messages if item.role != MessageRole.SYSTEM]
                                bootstrap_initial_message = not frozen_resume_messages
                                if bootstrap_initial_message:
                                    frozen_resume_messages = [item.model_copy(deep=True) for item in frozen_context_messages]
                                state.messages = await prepare_messages(
                                    db,
                                    session_id,
                                    uid,
                                    profile,
                                    state.cfg,
                                    state.initial_msg if bootstrap_initial_message else None,
                                    message if bootstrap_initial_message else "",
                                    bootstrap_initial_message,
                                    context_window_k=state.chat_params["context_window_k"],
                                    max_tokens=state.chat_params["max_tokens"],
                                    tools=state.tools,
                                    additional_system_prompt=additional_system_prompt,
                                    processed_only=True,
                                    submission_context=frozen_resume_messages,
                                )
                            else:
                                reload_history_before_id = (history_before_id + 1) if state.execution_scope != END_SESSION_SCOPE_FOREGROUND and history_before_id is not None else None
                                state.messages = await prepare_messages(
                                    db,
                                    session_id,
                                    uid,
                                    profile,
                                    state.cfg,
                                    state.initial_msg,
                                    message,
                                    False,
                                    context_window_k=state.chat_params["context_window_k"],
                                    max_tokens=state.chat_params["max_tokens"],
                                    tools=state.tools,
                                    history_before_id=reload_history_before_id,
                                    additional_system_prompt=additional_system_prompt,
                                    processed_only=True,
                                )
                        else:
                            state.messages = [InternalMessage.model_validate(item) for item in resume_state.get("messages", [])]
                        state.checkpoint_state.upper_message_id = await _restore_pending_resume_messages(
                            db,
                            state.messages,
                            state.checkpoint_state.pending_resume_message_ids,
                            uid,
                            session_id,
                            profile.id,
                            state.execution_scope,
                            frozen_context_messages,
                            state.checkpoint_state.upper_message_id,
                        )
                    else:
                        state.messages = [InternalMessage.model_validate(item) for item in resume_state.get("messages", [])]
                    state.current_turn = int(resume_state.get("current_turn", 0))
                    state.execution_resume_state = None
                else:
                    state.messages = await prepare_messages(
                        db,
                        session_id,
                        uid,
                        profile,
                        state.cfg,
                        state.initial_msg,
                        message,
                        state.is_first_iter,
                        context_window_k=state.chat_params["context_window_k"],
                        max_tokens=state.chat_params["max_tokens"],
                        tools=state.tools,
                        history_before_id=history_before_id,
                        additional_system_prompt=additional_system_prompt,
                        submission_context=frozen_context_messages,
                    )
                    state.current_turn = 0

                for idx, current_message in enumerate(state.messages):
                    if current_message.role == MessageRole.USER and (current_message.attachments or isinstance(current_message.content, list)):
                        is_history = idx != len(state.messages) - 1
                        state.messages[idx] = MessageAssembler.assemble(
                            current_message,
                            image_understanding=state.img_understanding,
                            audio_understanding=state.audio_understanding,
                            video_understanding=state.video_understanding,
                            is_history=is_history,
                            tool_config=state.cfg.tool,
                        )

                if reload_history:
                    await _save_execution_checkpoint(
                        state.checkpoint_state,
                        state.messages,
                        state.current_turn,
                        pending_generation=pending_generation,
                    )

                max_turns = state.max_turns
                goal_mode = state.goal_mode
                if not goal_mode and pending_generation is None and state.current_turn >= max_turns:
                    state.current_turn = max_turns - 1

                while pending_generation is not None or goal_mode or state.current_turn <= max_turns:
                    if await _yield_to_user_if_requested():
                        return {"status": "yielded_to_user"}
                    if context_summary_work_validity_checker is not None and not await context_summary_work_validity_checker():
                        raise RuntimeError(t(ERR_SESSION_REPLY_LEASE_LOST))
                    new_user_batch = None
                    generation_was_resumed = pending_generation is not None
                    if generation_was_resumed:
                        response_id = pending_generation["response_id"]
                        state.latest_llm_request_metadata = pending_generation["llm_request_metadata"]
                        generation_result = generation_result_adapter.validate_python(pending_generation["result"])
                        await _save_execution_checkpoint(
                            state.checkpoint_state,
                            state.messages,
                            state.current_turn,
                            pending_generation=pending_generation,
                        )
                        pending_generation = None
                    else:
                        reuse_input = reuse_saved_input
                        reuse_saved_input = False
                        if accepts_additional_messages and (not reuse_input or is_subagent_work):
                            new_user_batch = await _fetch_additional_user_messages(state.additional_user_messages_context, state.chat_params["max_tokens"])
                            if new_user_batch is not None:
                                state.current_turn = 0
                                state.checkpoint_state.execution_phase = GOAL_EXECUTION_PHASE_RUNNING
                                append_new_user_messages(
                                    state.cfg,
                                    state.messages,
                                    new_user_batch.messages,
                                    state.img_understanding,
                                    state.audio_understanding,
                                    state.video_understanding,
                                )
                                state.checkpoint_state.upper_message_id = new_user_batch.summary_boundary_message_id
                                if state.memory_enabled:
                                    update_memory_recall_boundary(state.checkpoint_state, new_user_batch.latest_message_id)
                        external_results_received = await append_external_results()
                        if new_user_batch is not None or external_results_received:
                            await _save_execution_checkpoint(state.checkpoint_state, state.messages, state.current_turn)
                        if state.memory_precheck_enabled and memory_recall_needs_precheck(state.checkpoint_state):
                            state.checkpoint_state.memory_recall_status = "pending"
                            await _save_execution_checkpoint(state.checkpoint_state, state.messages, state.current_turn)
                            memory_recall_result = await run_memory_recall_precheck(
                                MemoryRecallContext(
                                    db=db,
                                    uid=uid,
                                    session_id=session_id,
                                    profile=profile,
                                    cfg=state.cfg,
                                    username=username,
                                    messages=state.messages,
                                    turn_messages=state.turn_messages,
                                    current_user_boundary_message_id=state.checkpoint_state.memory_recall_boundary_message_id,
                                    upper_message_id=state.checkpoint_state.upper_message_id,
                                    chat_channel=state.chat_channel,
                                    chat_cursor_key=state.chat_cursor_key,
                                    chat_channel_obj=state.chat_channel_obj,
                                    model_entry=state.model_entry,
                                    channel_rule=state.channel_rule,
                                    chat_params=state.chat_params,
                                    dispatcher_mode=dispatcher_mode,
                                    stream_event_callback=stream_event_callback,
                                    show_tool_calls=show_tool_calls,
                                    expose_tool_call_content=expose_tool_call_content,
                                    allowed_knowledge_base_ids=state.allowed_knowledge_base_ids,
                                    main_tools=state.tools,
                                    total_output_tokens=state.checkpoint_state.total_output_tokens,
                                    session_total_output_tokens=state.checkpoint_state.session_total_output_tokens,
                                    session_total_input_tokens=state.checkpoint_state.session_total_input_tokens,
                                    session_total_cached_tokens=state.checkpoint_state.session_total_cached_tokens,
                                )
                            )
                            state.messages = memory_recall_result.messages
                            state.turn_messages = memory_recall_result.turn_messages
                            state.checkpoint_state.turn_messages = state.turn_messages
                            state.chat_channel = memory_recall_result.chat_channel
                            state.chat_cursor_key = memory_recall_result.chat_cursor_key
                            state.chat_channel_obj = memory_recall_result.chat_channel_obj
                            state.model_entry = memory_recall_result.model_entry
                            state.channel_rule = memory_recall_result.channel_rule
                            state.chat_params = memory_recall_result.chat_params
                            state.checkpoint_state.total_output_tokens = memory_recall_result.total_output_tokens
                            state.checkpoint_state.session_total_output_tokens = memory_recall_result.session_total_output_tokens
                            state.checkpoint_state.session_total_input_tokens = memory_recall_result.session_total_input_tokens
                            state.checkpoint_state.session_total_cached_tokens = memory_recall_result.session_total_cached_tokens
                            state.img_understanding, state.audio_understanding, state.video_understanding = get_multimodal_from_entry(state.model_entry)
                            state.checkpoint_state.memory_recall_status = memory_recall_result.status
                            await _save_execution_checkpoint(state.checkpoint_state, state.messages, state.current_turn)

                        state.current_turn += 1

                        if not goal_mode and state.current_turn == max_turns and state.checkpoint_state.execution_phase != GOAL_EXECUTION_PHASE_FINALIZING:
                            summary_notice = PROMPT_MAX_TURNS_REACHED.format(max_turns=max_turns)
                            state.messages.append(InternalMessage(role=MessageRole.USER, content=summary_notice))
                            state.checkpoint_state.execution_phase = GOAL_EXECUTION_PHASE_FINALIZING

                        await _save_execution_checkpoint(state.checkpoint_state, state.messages, state.current_turn)
                        response_id = str(uuid.uuid4())
                        generation_result = await _run_generation(response_id)
                        if generation_result is None:
                            return {"status": "yielded_to_user"}

                    ai_msg = generation_result.message

                    end_session_signal = (state.checkpoint_state.execution_phase == GOAL_EXECUTION_PHASE_RUNNING and is_end_session_signal(ai_msg)) or (state.checkpoint_state.execution_phase == GOAL_EXECUTION_PHASE_FINALIZING and is_skip_reply_signal(ai_msg))
                    if end_session_signal:
                        end_session_signal = not prevalidate_tool_round(
                            ai_msg.tool_calls,
                            state.cfg,
                            tool_schemas=state.tools,
                            goal_mode=state.goal_mode,
                            execution_scope=state.execution_scope,
                            tool_workflow=state.tool_workflow,
                        )
                    if end_session_signal:
                        if accepts_additional_messages:
                            new_user_batch = await _fetch_additional_user_messages(state.additional_user_messages_context, state.chat_params["max_tokens"])
                            if new_user_batch is not None:
                                append_new_user_messages(
                                    state.cfg,
                                    state.messages,
                                    new_user_batch.messages,
                                    state.img_understanding,
                                    state.audio_understanding,
                                    state.video_understanding,
                                )
                                state.checkpoint_state.upper_message_id = new_user_batch.summary_boundary_message_id
                                if state.memory_enabled:
                                    update_memory_recall_boundary(state.checkpoint_state, new_user_batch.latest_message_id)
                            external_results_received = await append_external_results()
                            if new_user_batch is not None or external_results_received:
                                state.current_turn = 0
                                state.checkpoint_state.execution_phase = GOAL_EXECUTION_PHASE_RUNNING
                                await _save_execution_checkpoint(state.checkpoint_state, state.messages, state.current_turn)
                                continue

                        effective_skip = is_skip_reply_signal(ai_msg) and not state.files_to_user
                        call_message, result_message = await persist_end_session_control(
                            db,
                            uid=uid,
                            session_id=session_id,
                            profile_id=profile.id,
                            message=ai_msg,
                            skip_reply=effective_skip,
                            received_task_ids=await get_received_task_ids(),
                            dedupe_scope=final_message_dedupe_key or f"{session_id}:{initial_msg.id}:{state.current_turn}",
                            execution_scope=state.execution_scope,
                        )
                        state.messages.extend((call_message, result_message))
                        if effective_skip:
                            state.checkpoint_state.reply_skipped = True
                        else:
                            state.checkpoint_state.execution_phase = GOAL_EXECUTION_PHASE_FINALIZING
                        await _save_execution_checkpoint(state.checkpoint_state, state.messages, state.current_turn)
                        await db.commit()
                        if effective_skip:
                            state.dispatch_logger.bind(
                                uid=uid,
                                session_id=session_id,
                                turn=state.current_turn,
                                response_id=response_id,
                                tool_call_id=ai_msg.tool_calls[0].id,
                                tool_name=ai_msg.tool_calls[0].name,
                                execution_phase=state.checkpoint_state.execution_phase,
                                execution_scope=state.execution_scope,
                                skip_reply=True,
                            ).info(t(LOG_DISPATCHER_LLM_LOOP_TERMINATED_SKIP_REPLY, username=username, turn=state.current_turn))
                            return build_skip_reply_response()
                        state.dispatch_logger.bind(
                            uid=uid,
                            session_id=session_id,
                            turn=state.current_turn,
                            response_id=response_id,
                            tool_call_id=ai_msg.tool_calls[0].id,
                            tool_name=ai_msg.tool_calls[0].name,
                            execution_phase=state.checkpoint_state.execution_phase,
                            execution_scope=state.execution_scope,
                        ).info(t(LOG_DISPATCHER_LLM_LOOP_TERMINATED, username=username, turn=state.current_turn))
                        continue

                    generated_image_files = await materialize_generated_images(
                        ai_msg,
                        project_root=os.getcwd(),
                        uid=uid,
                        session_id=session_id,
                        cfg=state.cfg,
                    )
                    display_msg = ai_msg.model_copy(deep=True)
                    state.files_to_user[:] = merge_assistant_files(state.files_to_user, generated_image_files)

                    if not display_msg.tool_calls and state.files_to_user:
                        display_msg.content = build_assistant_content(display_msg.content, state.files_to_user)

                    state.dispatch_logger.bind(uid=uid, session_id=session_id).info(
                        t(
                            "LOG_DISPATCHER_LLM_RESPONSE",
                            username=username,
                            turn=state.current_turn,
                            content=display_msg.content or "[工具调用]",
                        )
                    )

                    state.messages.append(ai_msg)
                    state.turn_messages.append(display_msg)

                    new_user_batch = await _fetch_additional_user_messages(state.additional_user_messages_context, state.chat_params["max_tokens"]) if not ai_msg.tool_calls and accepts_additional_messages else None
                    message_dedupe_key = None
                    if not ai_msg.tool_calls and new_user_batch is None:
                        message_dedupe_key = final_message_dedupe_key
                    elif generation_was_resumed and ai_msg.tool_calls and final_message_dedupe_key is not None:
                        message_dedupe_key = hashlib.sha256(f"{final_message_dedupe_key}:response:{response_id}".encode()).hexdigest()
                    response_uid = uid
                    response_session_id = session_id
                    response_profile_id = profile.id
                    response_created_at = generation_result.attempt_started_at if stream_event_callback is not None else None
                    response_turn = state.current_turn
                    saved_msg = await _save_generated_response(
                        db,
                        response_session_id,
                        response_uid,
                        response_profile_id,
                        display_msg,
                        dedupe_key=message_dedupe_key,
                        created_at=response_created_at,
                        response_id=response_id,
                        turn=response_turn,
                        stream_event_callback=stream_event_callback,
                    )
                    ai_msg.id = display_msg.id
                    ai_msg.created_at = display_msg.created_at
                    ai_msg.type = display_msg.type
                    if stream_event_callback is not None and not (ai_msg.tool_calls and not show_tool_calls):
                        turn_end_content = saved_msg.content if saved_msg is not None else display_msg.content
                        if ai_msg.tool_calls:
                            turn_end_content = display_msg.content if expose_tool_call_content else None
                        if isinstance(turn_end_content, str) and not turn_end_content.strip():
                            turn_end_content = None
                        turn_end_event: dict[str, Any] = {
                            "type": "turn_end",
                            "turn": state.current_turn,
                            "response_id": response_id,
                        }
                        saved_message_id = getattr(saved_msg, "id", None)
                        if saved_message_id is not None:
                            turn_end_event["message_id"] = saved_message_id
                        turn_end_values = {
                            "content": turn_end_content,
                            "reasoning_content": display_msg.reasoning_content,
                            "finish_reason": generation_result.finish_reason,
                            "finish_details": generation_result.finish_details,
                            "refusal": generation_result.refusal,
                            "provider_metadata": generation_result.provider_metadata,
                            "message_provider_metadata": generation_result.message_provider_metadata,
                        }
                        turn_end_event.update({key: value for key, value in turn_end_values.items() if value is not None})
                        await stream_event_callback(turn_end_event)

                    if not ai_msg.tool_calls:
                        state.final_ai_content = display_msg.content
                        state.final_reasoning_content = display_msg.reasoning_content
                        state.final_finish_reason = generation_result.finish_reason
                        state.final_finish_details = generation_result.finish_details
                        state.final_provider_metadata = generation_result.provider_metadata
                        state.final_refusal = generation_result.refusal
                        state.final_message_provider_metadata = generation_result.message_provider_metadata
                        if new_user_batch is None:
                            break

                        state.dispatch_logger.bind(uid=uid, session_id=session_id).info(t("LOG_DISPATCHER_NON_STREAM_RESPONSE_CONTINUE"))
                        append_new_user_messages(
                            state.cfg,
                            state.messages,
                            new_user_batch.messages,
                            state.img_understanding,
                            state.audio_understanding,
                            state.video_understanding,
                        )
                        state.checkpoint_state.upper_message_id = new_user_batch.summary_boundary_message_id
                        if state.memory_enabled:
                            update_memory_recall_boundary(state.checkpoint_state, new_user_batch.latest_message_id)

                        state.current_turn = 0
                        state.checkpoint_state.execution_phase = GOAL_EXECUTION_PHASE_RUNNING
                        await _save_execution_checkpoint(state.checkpoint_state, state.messages, state.current_turn)
                        continue

                    tool_response = await handle_interactive_tool_round(
                        state,
                        ai_msg=ai_msg,
                        saved_msg=saved_msg,
                        response_id=response_id,
                    )
                    if tool_response is not None:
                        return tool_response
                    await state.notify_phase(ReplyPhase.THINKING)

            finally:
                state.is_first_iter = False

            if state.queue_managed:
                break
            new_user_batch = await _fetch_additional_user_messages(state.additional_user_messages_context, state.chat_params["max_tokens"])
            if new_user_batch is None:
                break
            state.checkpoint_state.execution_phase = GOAL_EXECUTION_PHASE_RUNNING
            state.checkpoint_state.upper_message_id = new_user_batch.summary_boundary_message_id
            if state.memory_enabled:
                update_memory_recall_boundary(state.checkpoint_state, new_user_batch.latest_message_id)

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

    except BaseBusinessException:
        raise
    except Exception as e:
        dispatch_logger.bind(uid=uid, session_id=session_id).error(t("LOG_DISPATCHER_ERROR"), exc_info=True)
        raise ServerException(message=ERR_INTERNAL_SERVER_ERROR, cause=str(e))
