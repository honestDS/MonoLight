import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Any

from app.core.channel.router import select_channel
from app.core.constants import (
    CONTEXT_WINDOW_TOKENS_PER_K,
    ERR_LLM_EMPTY_RESPONSE,
    ERR_LLM_FINAL_REPLY_TOOL_CORRECTION_FAILED,
    ERR_LLM_MULTIMODAL_INPUT_UNSUPPORTED,
    ERR_SESSION_REPLY_LEASE_LOST,
    FINAL_REPLY_TOOL_CORRECTION_MAX_ATTEMPTS,
    GOAL_EXECUTION_PHASE_FINALIZING,
    GOAL_EXECUTION_PHASE_RUNNING,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    TOOL_WORKFLOW_SUBAGENT,
)
from app.core.context import ContextManager
from app.core.crud.session.session import session_crud
from app.core.dispatchers.interactive_state import InteractiveDispatchState
from app.core.exceptions import (
    ApiKeyException,
    LLMContextLengthException,
    LLMException,
    LLMModelCapabilityException,
    LLMOutputLimitException,
    LLMRequestRejectedException,
    LLMResponseIncompleteException,
    LLMResponseRefusedException,
)
from app.core.i18n import t
from app.core.log import channel_log_extra
from app.core.prompts import (
    GOAL_MODE_FINAL_RESPONSE_PROMPT,
    GOAL_MODE_SYSTEM_PROMPT,
    SUBAGENT_CONTEXT_EXHAUSTED_PROMPT,
    TEXT_ONLY_REPLY_TOOL_CORRECTION_PROMPT,
)
from app.core.provider_usage import build_reply_usage_snapshot
from app.core.tools.end_session import END_SESSION_TOOL_NAME, is_end_session_signal, is_skip_reply_signal
from app.core.utils.context_budget import calculate_context_summary_trigger_tokens
from app.core.utils.context_summary import ContextSummaryTriggerMode
from app.core.utils.dispatcher.context_summary_checkpoint import apply_context_summary_checkpoint
from app.core.utils.dispatcher.frozen_context import compact_frozen_context_messages
from app.core.utils.dispatcher.helpers import (
    format_exception_message,
    get_multimodal_from_entry,
    reassemble_multimodal_messages,
    resolve_chat_params,
)
from app.core.utils.dispatcher.markdown_instruction import materialize_user_environment_prompts, refresh_latest_user_max_output_tokens_instruction
from app.core.utils.dispatcher.response_outcome import build_response_error, save_unfinished_response
from app.core.utils.dispatcher.tool_call_correction import build_virtual_tool_feedback_messages
from app.core.utils.http_proxy import get_channel_http_proxy
from app.core.utils.llm_request_params import build_session_cache_key
from app.core.utils.message_assembler import MessageAssembler
from app.core.utils.model_request_headers import get_model_custom_headers
from app.core.utils.request_token_baseline import (
    MAIN_DIALOGUE_REQUEST_PURPOSE,
    accumulate_session_cache_metrics,
    build_provider_request_usage_metadata,
    build_session_cache_metrics,
    extract_provider_token_metrics,
    extract_reusable_token_metrics,
    extract_session_total_output_tokens,
    merge_session_cache_token_totals,
)
from app.core.utils.time import get_local_time
from app.models.channel import get_model_tool_call_placeholder, resolve_model_protocol
from app.models.message import InternalMessage, MessageRole, MessageType
from app.providers.llm.client import LLMClient, estimate_request_context_tokens

from .interactive_helpers import (
    _AgentLoopStreamState,
    _emit_agent_loop_output,
    _flush_buffered_stream_content,
    _flush_buffered_stream_reasoning,
    _handle_stream_content,
    _handle_stream_reasoning,
    _save_execution_checkpoint,
    build_pending_multimodal_input_message,
    collect_current_resume_message_ids,
    collect_pending_multimodal_file_inputs,
)

__all__ = [
    "InteractiveGenerationResult",
    "generate_interactive_turn",
]


@dataclass
class InteractiveGenerationResult:
    message: InternalMessage
    attempt_started_at: datetime
    finish_reason: str | None
    finish_details: dict[str, Any] | None
    provider_metadata: dict[str, Any] | None
    refusal: str | None
    message_provider_metadata: dict[str, Any] | None


async def generate_interactive_turn(
    state: InteractiveDispatchState,
    *,
    current_tools,
    tool_choice: str = "auto",
    response_id: str,
    cache_key: str | None = None,
    preserve_resume_context: bool = False,
) -> InteractiveGenerationResult:
    if cache_key is None:
        cache_key = build_session_cache_key(uid=state.uid, session_id=state.session_id)
    excluded_priorities: set[int] = set()
    context_length_recovery_priorities: set[int] = set()
    tool_call_correction_attempts = 0
    tool_call_correction_messages: list[InternalMessage] = []
    emitted_agent_loop_start = False
    has_end_session_tool = any(isinstance(tool, dict) and isinstance(tool.get("function"), dict) and tool["function"].get("name") == END_SESSION_TOOL_NAME for tool in current_tools or [])
    stream_state = _AgentLoopStreamState(
        callback=state.stream_event_callback,
        current_turn=state.current_turn,
        response_id=response_id,
        expose_tool_call_content=state.expose_tool_call_content,
        show_tool_calls=state.show_tool_calls,
        defer_output_until_response=(state.checkpoint_state.execution_phase == GOAL_EXECUTION_PHASE_FINALIZING or tool_choice == "none" or has_end_session_tool),
    )
    goal_mode = state.goal_mode is True
    is_subagent_work = state.tool_workflow == TOOL_WORKFLOW_SUBAGENT
    execution_phase = state.checkpoint_state.execution_phase
    exhausted_phase_repaired = False
    if is_subagent_work and state.checkpoint_state.subagent_context_exhausted:
        if execution_phase != GOAL_EXECUTION_PHASE_FINALIZING:
            execution_phase = GOAL_EXECUTION_PHASE_FINALIZING
            state.checkpoint_state.execution_phase = execution_phase
            exhausted_phase_repaired = True
        stream_state.defer_output_until_response = True

    def _build_request_messages(messages: list[InternalMessage]) -> list[InternalMessage]:
        pending_file_inputs = collect_pending_multimodal_file_inputs(messages)
        pending_modalities = {item["modality"] for item in pending_file_inputs}
        if ("image" in pending_modalities and not state.img_understanding) or ("audio" in pending_modalities and not state.audio_understanding) or ("video" in pending_modalities and not state.video_understanding):
            raise LLMException(message=ERR_LLM_MULTIMODAL_INPUT_UNSUPPORTED)
        request_messages = materialize_user_environment_prompts([MessageAssembler.prepare_inline_images(message, state.cfg.tool) for message in [*messages, *tool_call_correction_messages]])
        pending_multimodal_message = build_pending_multimodal_input_message(
            pending_file_inputs,
            image_understanding=state.img_understanding,
            audio_understanding=state.audio_understanding,
            video_understanding=state.video_understanding,
            tool_config=state.cfg.tool,
        )
        if pending_multimodal_message is not None:
            request_messages.append(materialize_user_environment_prompts([pending_multimodal_message])[0])
        return request_messages

    def _refresh_goal_mode_messages() -> None:
        state.messages = [message for message in state.messages if not (message.role == MessageRole.SYSTEM and message.content in {GOAL_MODE_SYSTEM_PROMPT, GOAL_MODE_FINAL_RESPONSE_PROMPT})]
        if execution_phase == GOAL_EXECUTION_PHASE_FINALIZING:
            system_prompt_index = 1 if state.messages and state.messages[0].role == MessageRole.SYSTEM else 0
            state.messages.insert(system_prompt_index, InternalMessage(role=MessageRole.SYSTEM, content=GOAL_MODE_FINAL_RESPONSE_PROMPT))
        elif goal_mode:
            system_prompt_index = 1 if state.messages and state.messages[0].role == MessageRole.SYSTEM else 0
            state.messages.insert(system_prompt_index, InternalMessage(role=MessageRole.SYSTEM, content=GOAL_MODE_SYSTEM_PROMPT))

    async def _compact_current_context(*, force: bool, channel_id: int | None, model_id: str, protocol: str) -> bool:
        claim_info = getattr(state.db, "info", {}).get(SESSION_REPLY_WORK_CLAIM_INFO_KEY)
        work_id = claim_info[0] if isinstance(claim_info, (tuple, list)) and len(claim_info) == 2 and isinstance(claim_info[0], int) and not isinstance(claim_info[0], bool) and claim_info[0] > 0 else None
        previous_messages = state.messages
        pending_multimodal_tool_call_ids = {item["tool_call_id"] for item in collect_pending_multimodal_file_inputs(previous_messages)}
        try:
            recovered_messages = await compact_frozen_context_messages(
                state.db,
                session_id=state.session_id,
                uid=state.uid,
                profile=state.profile,
                cfg=state.cfg,
                messages=previous_messages,
                pending_multimodal_tool_call_ids=pending_multimodal_tool_call_ids,
                context_window_k=state.chat_params["context_window_k"],
                max_tokens=state.chat_params["max_tokens"],
                tools=current_tools,
                model_id=model_id,
                protocol=protocol,
                channel_id=channel_id,
                work_id=work_id,
                measure_request_tokens=lambda candidate: estimate_request_context_tokens(
                    _build_request_messages(candidate),
                    current_tools,
                    model_id=model_id,
                    protocol=protocol,
                    channel_id=channel_id,
                ),
                work_validity_checker=state.context_summary_work_validity_checker,
                force=force,
            )
        except LLMException as exc:
            if isinstance(exc, LLMRequestRejectedException) and not exc.allow_channel_fallback:
                raise
            state.dispatch_logger.bind(
                uid=state.uid,
                session_id=state.session_id,
                **channel_log_extra(state.chat_channel_obj, state.model_entry),
            ).warning(
                t(
                    "LOG_CONTEXT_SUMMARY_CHANNEL_FAILED",
                    default="Context summary channel failed: {error}",
                    error=format_exception_message(exc),
                )
            )
            return False
        if recovered_messages == previous_messages:
            return False
        state.messages = recovered_messages
        await _save_execution_checkpoint(state.checkpoint_state, state.messages, state.current_turn)
        return True

    _refresh_goal_mode_messages()

    pending_resume_ids = set(getattr(state.checkpoint_state, "pending_resume_message_ids", []))
    protected_resume_ids = set(pending_resume_ids)
    if preserve_resume_context:
        protected_resume_ids.update(collect_current_resume_message_ids(state.messages, state.turn_messages))
    if pending_resume_ids:
        resume_messages: list[InternalMessage] = []
        other_messages: list[InternalMessage] = []
        seen_resume_ids: set[int] = set()
        for message in state.messages:
            is_resume_message = (
                message.id in pending_resume_ids
                and message.role == MessageRole.USER
                and message.type
                in {
                    MessageType.BACKGROUND_TASK_RESULT,
                    MessageType.SUBAGENT_RESULT,
                }
            )
            if is_resume_message:
                if message.id not in seen_resume_ids:
                    resume_messages.append(message)
                    seen_resume_ids.add(message.id)
                continue
            other_messages.append(message)
        if resume_messages:
            state.messages = [*other_messages, *resume_messages]
    if exhausted_phase_repaired:
        await _save_execution_checkpoint(state.checkpoint_state, state.messages, state.current_turn)

    while True:
        stream_state.emitted_stream_content = False
        stream_state.buffered_content_chunks.clear()
        stream_state.buffered_reasoning_chunks.clear()
        try:
            if state.context_summary_work_validity_checker is not None and not await state.context_summary_work_validity_checker():
                raise RuntimeError(t(ERR_SESSION_REPLY_LEASE_LOST))
            current_channel_id = getattr(state.chat_channel_obj, "id", None)
            current_channel_id = current_channel_id if isinstance(current_channel_id, int) and not isinstance(current_channel_id, bool) and current_channel_id > 0 else None
            model_id = state.model_entry["model_id"]
            protocol = resolve_model_protocol(state.model_entry)
            if is_subagent_work:
                if not state.checkpoint_state.subagent_context_exhausted:
                    candidate_request_messages = _build_request_messages(state.messages)
                    request_context_tokens = estimate_request_context_tokens(
                        candidate_request_messages,
                        current_tools,
                        model_id=model_id,
                        protocol=protocol,
                        channel_id=current_channel_id,
                    )
                    summary_trigger_tokens = calculate_context_summary_trigger_tokens(
                        context_window_k=state.chat_params["context_window_k"],
                        max_tokens=state.chat_params["max_tokens"],
                        threshold_percent=state.cfg.other.context_summary_threshold_percent,
                    )
                    if request_context_tokens >= summary_trigger_tokens:
                        state.messages.append(InternalMessage(role=MessageRole.USER, content=SUBAGENT_CONTEXT_EXHAUSTED_PROMPT))
                        state.checkpoint_state.subagent_context_exhausted = True
                        execution_phase = GOAL_EXECUTION_PHASE_FINALIZING
                        state.checkpoint_state.execution_phase = execution_phase
                        stream_state.defer_output_until_response = True
                        _refresh_goal_mode_messages()
                        await _save_execution_checkpoint(state.checkpoint_state, state.messages, state.current_turn)
            elif state.context_frozen:
                await _compact_current_context(
                    force=False,
                    channel_id=current_channel_id,
                    model_id=model_id,
                    protocol=protocol,
                )
            elif state.checkpoint_state.upper_message_id is not None:
                state.messages = await apply_context_summary_checkpoint(
                    state.db,
                    session_id=state.session_id,
                    uid=state.uid,
                    profile=state.profile,
                    cfg=state.cfg,
                    messages=state.messages,
                    protected_tool_call_ids={item["tool_call_id"] for item in collect_pending_multimodal_file_inputs(state.messages)},
                    protected_message_ids=protected_resume_ids,
                    trigger_mode=ContextSummaryTriggerMode.USER_MESSAGE,
                    fixed_upper_message_id=state.checkpoint_state.upper_message_id,
                    context_window_k=state.chat_params["context_window_k"],
                    max_tokens=state.chat_params["max_tokens"],
                    tools=current_tools,
                    work_validity_checker=state.context_summary_work_validity_checker,
                    lifecycle_event_callback=state.context_summary_lifecycle_callback,
                    channel_id=current_channel_id,
                    model_id=model_id,
                    protocol=protocol,
                    previous_llm_request_metadata=(state.latest_llm_request_metadata if isinstance(state.latest_llm_request_metadata, dict) and state.latest_llm_request_metadata.get("input_tokens_source") == "provider" else None),
                )
            request_messages = _build_request_messages(state.messages)
            previous_in_memory_llm_request_metadata = state.latest_llm_request_metadata
            session = None
            if hasattr(state.db, "execute"):
                session = await session_crud.get_by_session_id(state.db, state.session_id)
                if session is not None:
                    await state.db.refresh(session)
            effective_reasoning_effort = state.chat_params.get("reasoning_effort")
            context_summary_revision = session.context_summary_revision if session is not None else 0
            context_content_revision = session.context_content_revision if session is not None else 0
            previous_session_llm_request_metadata = session.llm_request_metadata if session is not None else None
            state.checkpoint_state.session_total_input_tokens, state.checkpoint_state.session_total_cached_tokens = merge_session_cache_token_totals(
                previous_session_llm_request_metadata,
                total_input_tokens=state.checkpoint_state.session_total_input_tokens,
                total_cached_tokens=state.checkpoint_state.session_total_cached_tokens,
            )
            persisted_session_total_output_tokens = extract_session_total_output_tokens(previous_session_llm_request_metadata)
            if state.checkpoint_state.session_total_output_tokens is None:
                state.checkpoint_state.session_total_output_tokens = persisted_session_total_output_tokens
            else:
                state.checkpoint_state.session_total_output_tokens = max(
                    state.checkpoint_state.session_total_output_tokens,
                    persisted_session_total_output_tokens,
                )
            previous_display_token_metadata = previous_in_memory_llm_request_metadata if isinstance(previous_in_memory_llm_request_metadata, dict) else previous_session_llm_request_metadata
            api_key = state.chat_channel_obj.get_decrypted_api_key()
            base_url = state.chat_channel_obj.base_url
            http_proxy = get_channel_http_proxy(state.chat_channel_obj)
            custom_headers = get_model_custom_headers(state.model_entry)

            request_messages = ContextManager.prepare_messages_for_model_request(
                messages=request_messages,
                context_window_k=state.chat_params["context_window_k"],
                max_tokens=state.chat_params["max_tokens"],
            )
            generation_kwargs = {
                "api_key": api_key,
                "base_url": base_url,
                "cache_key": cache_key,
                "channel_id": current_channel_id,
                "model_id": model_id,
                "messages": request_messages,
                "temperature": None if effective_reasoning_effort is not None else state.chat_params["temperature"],
                "top_p": None if effective_reasoning_effort is not None else state.chat_params["top_p"],
                "reasoning_effort": effective_reasoning_effort,
                "max_tokens": state.chat_params["max_tokens"],
                "tools": current_tools,
                "tool_call_placeholder": get_model_tool_call_placeholder(state.model_entry),
                "tool_choice": tool_choice,
                "protocol": protocol,
                "timeout": state.chat_params["chat_timeout"],
                "http_proxy": http_proxy,
                "custom_headers": custom_headers,
            }
            state.latest_llm_request_metadata = {
                "type": "llm_request_metadata",
                "turn": state.current_turn,
                "response_id": response_id,
                "request_purpose": MAIN_DIALOGUE_REQUEST_PURPOSE,
                "input_tokens": 0,
                "input_tokens_source": "estimated",
                "total_output_tokens": state.checkpoint_state.session_total_output_tokens,
                "context_window_tokens": max(1, int(state.chat_params["context_window_k"]) * CONTEXT_WINDOW_TOKENS_PER_K),
                "max_output_tokens": max(0, int(state.chat_params["max_tokens"])),
                "summary_trigger_tokens": calculate_context_summary_trigger_tokens(
                    context_window_k=state.chat_params["context_window_k"],
                    max_tokens=state.chat_params["max_tokens"],
                    threshold_percent=state.cfg.other.context_summary_threshold_percent,
                ),
                **({"channel_id": current_channel_id} if current_channel_id is not None else {}),
                "model_id": model_id,
                "protocol": protocol,
                "context_summary_revision": context_summary_revision,
                "context_content_revision": context_content_revision,
                **extract_reusable_token_metrics(previous_display_token_metadata),
                **build_session_cache_metrics(
                    state.checkpoint_state.session_total_input_tokens,
                    state.checkpoint_state.session_total_cached_tokens,
                ),
            }
            # 跨会话事件写入前先提交主事务，释放主事务占用。
            await state.db.commit()
            if state.stream_event_callback is not None:
                await state.stream_event_callback(dict(state.latest_llm_request_metadata))
            provider_request_id = str(uuid.uuid4())
            attempt_started_at = get_local_time()
            upstream_streaming = state.stream_event_callback is not None
            if state.stream_llm_request is not None:
                upstream_streaming = state.stream_llm_request
            if state.stream_event_callback is not None and not emitted_agent_loop_start:
                await state.stream_event_callback(
                    {
                        "type": "agent_loop_start",
                        "turn": state.current_turn,
                        "response_id": response_id,
                    }
                )
                emitted_agent_loop_start = True

            pending_ids = set(getattr(state.checkpoint_state, "pending_resume_message_ids", []))
            if pending_ids:
                for message in request_messages:
                    if message.id in pending_ids:
                        resume_message = json.dumps(
                            message.model_dump(mode="json", include={"role", "content"}, exclude_none=True),
                            ensure_ascii=False,
                        )
                        state.dispatch_logger.bind(
                            uid=state.uid,
                            session_id=state.session_id,
                            turn=state.current_turn,
                            response_id=response_id,
                            resume_message_id=message.id,
                        ).info(f"External work resume notice in model request: {resume_message}")
                state.checkpoint_state.pending_resume_message_ids.clear()

            if upstream_streaming:
                response = await LLMClient.generate_with_stream_callback(
                    **generation_kwargs,
                    on_content=partial(_handle_stream_content, stream_state),
                    on_reasoning=partial(_handle_stream_reasoning, stream_state),
                )
            else:
                response = await LLMClient.generate(**generation_kwargs)
                if state.stream_event_callback is not None:
                    await _handle_stream_reasoning(stream_state, getattr(response.message, "reasoning_content", None))
            if state.context_summary_work_validity_checker is not None and not await state.context_summary_work_validity_checker():
                raise RuntimeError(t(ERR_SESSION_REPLY_LEASE_LOST))
            ai_msg = response.message
            response_finish_reason = getattr(response, "finish_reason", None)
            response_finish_details = getattr(response, "finish_details", None)
            response_provider_metadata = getattr(response, "provider_metadata", None)
            ai_refusal = getattr(ai_msg, "refusal", None)
            ai_provider_metadata = getattr(ai_msg, "provider_metadata", None)
            provider_token_metrics = extract_provider_token_metrics(getattr(response, "usage", None))
            provider_request_usage_metadata = build_provider_request_usage_metadata(provider_request_id, provider_token_metrics)
            state.checkpoint_state.session_total_input_tokens, state.checkpoint_state.session_total_cached_tokens = accumulate_session_cache_metrics(
                provider_token_metrics,
                total_input_tokens=state.checkpoint_state.session_total_input_tokens,
                total_cached_tokens=state.checkpoint_state.session_total_cached_tokens,
            )
            if "output_tokens" in provider_token_metrics:
                state.checkpoint_state.total_output_tokens += provider_token_metrics["output_tokens"]
                state.checkpoint_state.session_total_output_tokens += provider_token_metrics["output_tokens"]
                provider_token_metrics["output_tokens"] = state.checkpoint_state.total_output_tokens
                provider_token_metrics["total_output_tokens"] = state.checkpoint_state.session_total_output_tokens
            provider_metadata_updates = dict(provider_token_metrics)
            metadata_changed = any(state.latest_llm_request_metadata.get(field) != value for field, value in provider_metadata_updates.items())
            state.latest_llm_request_metadata.update(provider_metadata_updates)
            if state.request_metadata_callback is not None:
                await state.request_metadata_callback({**state.latest_llm_request_metadata, **provider_request_usage_metadata, **build_reply_usage_snapshot(state.chat_channel_obj, response)})
            if metadata_changed and state.stream_event_callback is not None:
                await state.stream_event_callback(dict(state.latest_llm_request_metadata))
            response_error = build_response_error(response, max_output_tokens=state.chat_params["max_tokens"], model_id=model_id)
            if isinstance(response_error, LLMResponseRefusedException):
                stream_state.buffered_content_chunks.clear()
            if response_error is not None:
                await save_unfinished_response(
                    state.db,
                    session_id=state.session_id,
                    uid=state.uid,
                    profile_id=state.profile.id,
                    response=response,
                    final_message_dedupe_key=state.final_message_dedupe_key,
                    turn=state.current_turn,
                    response_id=response_id,
                    created_at=attempt_started_at,
                    stream_event_callback=state.stream_event_callback,
                    retract_content=upstream_streaming,
                )
                raise response_error
            end_session_signal = (execution_phase == GOAL_EXECUTION_PHASE_RUNNING and is_end_session_signal(ai_msg)) or (execution_phase == GOAL_EXECUTION_PHASE_FINALIZING and not (is_subagent_work and state.checkpoint_state.subagent_context_exhausted) and not state.files_to_user and is_skip_reply_signal(ai_msg))
            tool_calls_forbidden = execution_phase == GOAL_EXECUTION_PHASE_FINALIZING and bool(ai_msg.tool_calls) and not end_session_signal
            if tool_calls_forbidden or end_session_signal:
                stream_state.buffered_content_chunks.clear()
                stream_state.buffered_reasoning_chunks.clear()
            elif stream_state.defer_output_until_response and state.show_tool_calls:
                await _flush_buffered_stream_reasoning(stream_state)
                if state.expose_tool_call_content:
                    await _flush_buffered_stream_content(stream_state)
            if tool_calls_forbidden:
                if tool_call_correction_attempts >= FINAL_REPLY_TOOL_CORRECTION_MAX_ATTEMPTS:
                    raise LLMModelCapabilityException(message=ERR_LLM_FINAL_REPLY_TOOL_CORRECTION_FAILED)
                tool_call_correction_attempts += 1
                ignored_tool_names = sorted({tool_call.name for tool_call in ai_msg.tool_calls or []})
                tool_call_correction_messages.extend(
                    build_virtual_tool_feedback_messages(
                        ai_msg,
                        {
                            "type": "interactive_final_reply_tool_correction",
                            "status": "rejected",
                            "executed": False,
                            "error": "Tool calls are forbidden during the final response stage and were not executed.",
                            "instruction": TEXT_ONLY_REPLY_TOOL_CORRECTION_PROMPT,
                            "ignored_tool_calls": ignored_tool_names,
                        },
                    )
                )
                continue
            if end_session_signal:
                return InteractiveGenerationResult(
                    message=ai_msg,
                    attempt_started_at=attempt_started_at,
                    finish_reason=response_finish_reason,
                    finish_details=response_finish_details,
                    provider_metadata=response_provider_metadata,
                    refusal=ai_refusal,
                    message_provider_metadata=ai_provider_metadata,
                )
            has_content = bool(ai_msg.content.strip()) if isinstance(ai_msg.content, str) else bool(ai_msg.content)
            has_refusal = bool(ai_refusal.strip()) if isinstance(ai_refusal, str) else False
            if not ai_msg.tool_calls and not has_content and not has_refusal and not ai_msg.generated_images:
                raise LLMException(message=ERR_LLM_EMPTY_RESPONSE)
            hidden_tool_round = bool(ai_msg.tool_calls) and not state.show_tool_calls
            if not state.show_tool_calls:
                if hidden_tool_round:
                    stream_state.buffered_reasoning_chunks.clear()
                else:
                    await _flush_buffered_stream_reasoning(stream_state)
            if not hidden_tool_round:
                await _emit_agent_loop_output(stream_state)
            if state.stream_event_callback is not None and state.show_tool_calls and not hidden_tool_round and state.expose_tool_call_content and not end_session_signal and not stream_state.emitted_stream_content and isinstance(ai_msg.content, str) and ai_msg.content.strip():
                await state.stream_event_callback(
                    {
                        "type": "content",
                        "content": ai_msg.content,
                        "turn": state.current_turn,
                        "response_id": response_id,
                    }
                )
                stream_state.emitted_stream_content = True
            if state.stream_event_callback is not None and (not state.expose_tool_call_content or not state.show_tool_calls) and not ai_msg.tool_calls:
                buffered_content_chunks = stream_state.buffered_content_chunks or ([ai_msg.content] if isinstance(ai_msg.content, str) and ai_msg.content else [])
                if "".join(buffered_content_chunks).strip():
                    for content_chunk in buffered_content_chunks:
                        await state.stream_event_callback(
                            {
                                "type": "content",
                                "content": content_chunk,
                                "turn": state.current_turn,
                                "response_id": response_id,
                            }
                        )
            return InteractiveGenerationResult(
                message=ai_msg,
                attempt_started_at=attempt_started_at,
                finish_reason=response_finish_reason,
                finish_details=response_finish_details,
                provider_metadata=response_provider_metadata,
                refusal=ai_refusal,
                message_provider_metadata=ai_provider_metadata,
            )
        except ApiKeyException:
            raise
        except (LLMModelCapabilityException, LLMOutputLimitException, LLMResponseRefusedException, LLMResponseIncompleteException):
            raise
        except LLMException as exc:
            if isinstance(exc, LLMRequestRejectedException) and not exc.allow_channel_fallback:
                raise
            if is_subagent_work and execution_phase == GOAL_EXECUTION_PHASE_FINALIZING:
                raise
            if stream_state.emitted_stream_content:
                raise

            current_priority = state.channel_rule.priority
            context_recovery_required = isinstance(exc, LLMContextLengthException) and not is_subagent_work
            if context_recovery_required and state.context_frozen and current_priority not in context_length_recovery_priorities:
                context_length_recovery_priorities.add(current_priority)
                if await _compact_current_context(
                    force=True,
                    channel_id=current_channel_id,
                    model_id=model_id,
                    protocol=protocol,
                ):
                    continue
            elif context_recovery_required and current_priority not in context_length_recovery_priorities and state.checkpoint_state.upper_message_id is not None:
                context_length_recovery_priorities.add(current_priority)
                previous_messages = state.messages
                try:
                    recovered_messages = await apply_context_summary_checkpoint(
                        state.db,
                        session_id=state.session_id,
                        uid=state.uid,
                        profile=state.profile,
                        cfg=state.cfg,
                        messages=state.messages,
                        protected_tool_call_ids={item["tool_call_id"] for item in collect_pending_multimodal_file_inputs(state.messages)},
                        protected_message_ids=protected_resume_ids,
                        trigger_mode=ContextSummaryTriggerMode.USER_MESSAGE,
                        fixed_upper_message_id=state.checkpoint_state.upper_message_id,
                        context_window_k=state.chat_params["context_window_k"],
                        max_tokens=state.chat_params["max_tokens"],
                        tools=current_tools,
                        work_validity_checker=state.context_summary_work_validity_checker,
                        lifecycle_event_callback=state.context_summary_lifecycle_callback,
                        channel_id=current_channel_id,
                        model_id=model_id,
                        protocol=protocol,
                        force=True,
                    )
                except LLMRequestRejectedException:
                    raise
                except Exception:
                    recovered_messages = previous_messages
                if recovered_messages != previous_messages:
                    state.messages = recovered_messages
                    continue

            excluded_priorities.add(current_priority)
            state.dispatch_logger.bind(
                uid=state.uid,
                session_id=state.session_id,
                **channel_log_extra(state.chat_channel_obj, state.model_entry),
            ).warning(t("LOG_DISPATCHER_NON_STREAM_CHANNEL_FAILED", error=format_exception_message(exc)))
            if is_subagent_work:
                retry_call_context = f"subagent_dispatch_{state.dispatcher_mode}_retry"
            else:
                retry_call_context = f"chat_dispatch_{state.dispatcher_mode}_retry"

            selection = await select_channel(
                state.db,
                state.chat_channel,
                "CHAT",
                call_context=retry_call_context,
                excluded_priorities=excluded_priorities,
                cursor_key=state.chat_cursor_key,
            )
            if not selection:
                if isinstance(exc, LLMContextLengthException):
                    raise LLMContextLengthException(provider_message=exc.provider_message) from exc
                raise
            previous_max_tokens = state.chat_params["max_tokens"]
            state.chat_channel_obj, state.model_entry, state.channel_rule = selection
            state.img_understanding, state.audio_understanding, state.video_understanding = get_multimodal_from_entry(state.model_entry)
            state.chat_params = resolve_chat_params(state.model_entry, state.chat_channel)
            if state.chat_params["max_tokens"] != previous_max_tokens:
                await refresh_latest_user_max_output_tokens_instruction(
                    state.db,
                    state.messages,
                    state.chat_params["max_tokens"],
                )
            reassemble_multimodal_messages(
                state.messages,
                state.img_understanding,
                state.audio_understanding,
                state.video_understanding,
                tool_config=state.cfg.tool,
            )
