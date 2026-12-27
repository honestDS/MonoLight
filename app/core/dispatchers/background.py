"""
负责基于历史或提交快照生成后台主动回复，协调工作流工具范围、公共确认与审计执行关联、
结果消息、文件和最终回复，模型调用及单工具执行由公共能力承接。
"""

import asyncio
import json
import os
import socket
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.confirmation import persist_pending_confirmation_bundle, update_confirmation_message_status
from app.core.confirmation.service import prepare_tool_round
from app.core.constants import (
    END_SESSION_SCOPE_FOREGROUND,
    ERR_AUDIT_EXECUTION_CLAIM_FAILED,
    ERR_BACKGROUND_FINAL_REPLY_TOOL_CALL_FORBIDDEN,
    ERR_BACKGROUND_TASK_NOT_FOUND,
    ERR_BACKGROUND_TASK_PROFILE_UNAVAILABLE,
    ERR_LLM_EMPTY_RESPONSE,
    ERR_LLM_FINAL_REPLY_TOOL_CORRECTION_FAILED,
    ERR_SESSION_REPLY_AUDIT_EXECUTION_UNKNOWN,
    ERR_TOOL_ROUND_PRECHECK_FAILED,
    FINAL_REPLY_TOOL_CORRECTION_MAX_ATTEMPTS,
    TOOL_WORKFLOW_BACKGROUND_PROACTIVE,
)
from app.core.context import ContextManager
from app.core.crud.account.user import user_crud
from app.core.crud.audit.audit import audit_crud
from app.core.crud.profile.profile import profile_crud
from app.core.crud.task.background import background_task_crud
from app.core.exceptions import LLMException, LLMModelCapabilityException, ServerException
from app.core.i18n import get_current_locale, t
from app.core.log import get_logger
from app.core.prompts import (
    BACKGROUND_PROACTIVE_FINAL_REPLY_GUIDANCE_PROMPT,
    BACKGROUND_PROACTIVE_FINAL_TOOL_CORRECTION_PROMPT,
    BACKGROUND_PROACTIVE_TEXT_ONLY_FALLBACK_PROMPT,
    BACKGROUND_PROACTIVE_TOOL_CORRECTION_PROMPT,
    BACKGROUND_PROACTIVE_TOOL_USAGE_GUIDANCE_PROMPT,
)
from app.core.tools import (
    filter_tools_for_workflow,
    get_tools_for_profile,
)
from app.core.utils.assistant_files import (
    build_assistant_files_content,
    materialize_generated_images,
    merge_assistant_files,
    parse_assistant_files_content,
)
from app.core.utils.background_task_result import serialize_execution_summary
from app.core.utils.context_summary import ContextSummaryTriggerMode
from app.core.utils.dispatcher.channel_call import generate_chat_with_fallback
from app.core.utils.dispatcher.context_summary_checkpoint import apply_context_summary_checkpoint
from app.core.utils.dispatcher.handle_parallel_tool_limit import handle_parallel_tool_limit
from app.core.utils.dispatcher.helpers import (
    dump_background_proactive_history,
    extract_files_to_user,
    get_unsupported_background_proactive_tool_names,
    process_single_tool_with_isolated_db,
    validate_background_proactive_tool_calls,
)
from app.core.utils.dispatcher.inject_system_prompt import build_system_prompt, inject_system_prompt_text
from app.core.utils.dispatcher.markdown_instruction import apply_platform_constraints_to_message, materialize_user_environment_prompts
from app.core.utils.dispatcher.prepare_messages import prepare_messages
from app.core.utils.dispatcher.process_single_tool import (
    get_tool_execution_status,
    prevalidate_tool_round,
    prevalidate_tool_round_protocol,
)
from app.core.utils.dispatcher.response_outcome import save_unfinished_response
from app.core.utils.dispatcher.save_assistant_message import save_assistant_message
from app.core.utils.dispatcher.save_tool_response import save_tool_response
from app.core.utils.dispatcher.session_todo_snapshot import persist_session_todo_snapshot_on_tool_results
from app.core.utils.dispatcher.tool_call_correction import build_virtual_tool_feedback_messages
from app.core.utils.dispatcher.validate_profile_and_cfg import validate_profile_and_cfg
from app.core.utils.llm_request_params import build_session_cache_key
from app.models.audit import AuditExecutionStatus, AuditRecordStatus
from app.models.channel import resolve_model_protocol
from app.models.message import InternalMessage, InternalResponse, MessageRole
from app.providers.database import AsyncSessionLocal

logger = get_logger(__name__)


def _materialize_reply_request_messages(messages: list[InternalMessage], *, tools_available: bool) -> list[InternalMessage]:
    # 合并当前用户指导、后台工具指导与最终回复指导，并转换为模型请求消息。
    guidance_prompts: list[str] = []
    for message in reversed(messages):
        if message.role != MessageRole.USER:
            continue
        if isinstance(message.guidance_prompt, str):
            guidance_prompt = message.guidance_prompt.strip()
            if guidance_prompt:
                guidance_prompts.append(guidance_prompt)
        break

    guidance_prompts.append(BACKGROUND_PROACTIVE_TOOL_USAGE_GUIDANCE_PROMPT)
    if not tools_available:
        guidance_prompts.append(BACKGROUND_PROACTIVE_FINAL_REPLY_GUIDANCE_PROMPT)

    guidance_message = InternalMessage(
        role=MessageRole.USER,
        content=None,
        guidance_prompt="\n\n".join(guidance_prompts),
    )
    return materialize_user_environment_prompts([*messages, guidance_message])


class BackgroundDispatcherMixin:
    @staticmethod
    async def _build_text_only_correction_request(
        retry_chat_params,
        _chat_channel_obj,
        _model_entry,
        *,
        db: AsyncSession,
        messages: list[InternalMessage],
        uid: str,
        session_id: str,
    ) -> list[InternalMessage]:
        # 构建符合最终回复要求的纠正请求，并按上下文容量准备消息。
        request_messages = _materialize_reply_request_messages(messages, tools_available=False)
        return ContextManager.prepare_messages_for_model_request(
            messages=request_messages,
            context_window_k=retry_chat_params["context_window_k"],
            max_tokens=retry_chat_params["max_tokens"],
        )

    @classmethod
    async def _generate_reply_from_history(
        cls,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile,
        call_context: str,
        allow_tools: bool,
        extra_messages: list[InternalMessage] | None = None,
        submission_context: list[InternalMessage] | None = None,
        history_before_id: int | None = None,
        additional_system_prompt: str | None = None,
        guidance_prompt: str | None = None,
        persist_response: bool = True,
        initial_trigger_mode: ContextSummaryTriggerMode | None = None,
        initial_fixed_upper_message_id: int | None = None,
        tool_workflow: str = TOOL_WORKFLOW_BACKGROUND_PROACTIVE,
        reply_source: str = "background_task",
        final_message_dedupe_key: str | None = None,
        cache_key: str | None = None,
        audit_execution_binding_callback: Callable[[dict[str, Any] | None], Awaitable[None]] | None = None,
        request_metadata_callback: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> tuple[InternalMessage, list[InternalMessage], list[dict[str, Any]]]:
        """根据历史生成后台回复，并持久化可能执行工具的审计绑定。"""
        user = await user_crud.get_by_uid(db, uid)
        username = user.username if user else "Unknown"
        cfg = await validate_profile_and_cfg(db, profile)
        chat_channel = cfg.channel.chat_channel
        chat_cursor_key = f"{profile.id}:CHAT"
        messages: list[InternalMessage] = []
        cleaned_platform_constraints = additional_system_prompt.strip() if isinstance(additional_system_prompt, str) else ""
        cleaned_guidance_prompt = guidance_prompt.strip() if isinstance(guidance_prompt, str) else ""

        async def _save_response_error(response: InternalResponse) -> None:
            # 按保存开关记录模型响应及结束信息。
            if not persist_response:
                return
            await save_unfinished_response(
                db,
                session_id=session_id,
                uid=uid,
                profile_id=profile.id,
                response=response,
                final_message_dedupe_key=final_message_dedupe_key,
            )

        tools = None
        allowed_knowledge_base_ids = None
        allowed_tool_names = None
        if allow_tools:
            profile_tools, allowed_knowledge_base_ids = await get_tools_for_profile(
                db,
                profile,
                allow_background=False,
                tool_workflow=tool_workflow,
            )
            profile_tools = filter_tools_for_workflow(profile_tools, tool_workflow)
            allowed_tool_names = {tool["function"]["name"] for tool in profile_tools if isinstance(tool.get("function", {}).get("name"), str)}
            tools = profile_tools or None

        async def recover_context_length(chat_params, chat_channel_obj, model_entry, *, active_tools, target_messages=None):
            # 按固定用户边界生成压缩摘要，更新指定上下文并返回生效标记。
            nonlocal messages
            if not (initial_trigger_mode == ContextSummaryTriggerMode.USER_MESSAGE and isinstance(initial_fixed_upper_message_id, int) and not isinstance(initial_fixed_upper_message_id, bool) and initial_fixed_upper_message_id > 0):
                return False
            recovery_messages = messages if target_messages is None else target_messages
            recovered_messages = await apply_context_summary_checkpoint(
                db,
                session_id=session_id,
                uid=uid,
                profile=profile,
                cfg=cfg,
                messages=recovery_messages,
                trigger_mode=ContextSummaryTriggerMode.USER_MESSAGE,
                fixed_upper_message_id=initial_fixed_upper_message_id,
                context_window_k=chat_params["context_window_k"],
                max_tokens=chat_params["max_tokens"],
                tools=active_tools,
                channel_id=chat_channel_obj.id,
                model_id=model_entry["model_id"],
                protocol=resolve_model_protocol(model_entry),
                force=True,
            )
            if recovered_messages == recovery_messages:
                return False
            recovery_messages[:] = recovered_messages
            if target_messages is None:
                messages = recovery_messages
            return True

        async def correct_final_reply(
            ai_msg: InternalMessage,
            *,
            context_messages: list[InternalMessage],
            correction_call_context: str,
        ) -> InternalMessage:
            # 基于工具反馈补充最终回复指导，并按次数要求重新生成最终回复。
            if not ai_msg.tool_calls:
                return ai_msg
            correction_context_messages = [*context_messages]
            for attempt in range(FINAL_REPLY_TOOL_CORRECTION_MAX_ATTEMPTS):
                repeated_tool_names = sorted({tool_call.name for tool_call in ai_msg.tool_calls})
                logger.bind(
                    uid=uid,
                    session_id=session_id,
                    reply_source=reply_source,
                    repeated_tools=repeated_tool_names,
                ).warning(t("LOG_BACKGROUND_PROACTIVE_FINAL_TOOL_RETRY"))
                correction_context_messages.extend(
                    build_virtual_tool_feedback_messages(
                        ai_msg,
                        {
                            "type": "background_proactive_final_tool_correction",
                            "error": t(ERR_BACKGROUND_FINAL_REPLY_TOOL_CALL_FORBIDDEN),
                            "instruction": BACKGROUND_PROACTIVE_FINAL_TOOL_CORRECTION_PROMPT,
                            "ignored_tool_calls": repeated_tool_names,
                            "status": "rejected",
                            "executed": False,
                        },
                    )
                )
                build_correction_request = partial(
                    cls._build_text_only_correction_request,
                    db=db,
                    messages=correction_context_messages,
                    uid=uid,
                    session_id=session_id,
                )
                corrected_response, _chat_channel_obj, _model_entry, _channel_rule, _chat_params = await generate_chat_with_fallback(
                    db,
                    chat_channel=chat_channel,
                    request_builder=build_correction_request,
                    call_context=f"{correction_call_context}_{attempt + 1}",
                    cursor_key=chat_cursor_key,
                    uid=uid,
                    session_id=session_id,
                    tools=tools,
                    tool_choice="auto",  # 最终阶段由本地拦截，避免上游 none 处理差异。
                    require_content_or_tools=False,
                    cache_key=cache_key,
                    request_metadata_callback=request_metadata_callback,
                    response_error_callback=_save_response_error,
                    context_length_recovery_callback=partial(
                        recover_context_length,
                        active_tools=tools,
                        target_messages=correction_context_messages,
                    ),
                )
                ai_msg = corrected_response.message
                if not ai_msg.tool_calls:
                    return ai_msg

            logger.bind(
                uid=uid,
                session_id=session_id,
                reply_source=reply_source,
                repeated_tools=sorted({tool_call.name for tool_call in ai_msg.tool_calls}),
            ).warning(t(ERR_LLM_FINAL_REPLY_TOOL_CORRECTION_FAILED))
            raise LLMModelCapabilityException(message=ERR_LLM_FINAL_REPLY_TOOL_CORRECTION_FAILED)

        async def build_initial_request(chat_params, chat_channel_obj, model_entry):
            # 使用历史或提交快照组装系统信息、额外输入、平台约束、摘要和指导，按预算准备请求。
            nonlocal messages
            if submission_context is None:
                messages = await prepare_messages(
                    db,
                    session_id,
                    uid,
                    profile,
                    cfg,
                    None,
                    "",
                    history_before_id is not None,
                    context_window_k=chat_params["context_window_k"],
                    max_tokens=chat_params["max_tokens"],
                    tools=tools,
                    history_before_id=history_before_id,
                    additional_system_prompt=cleaned_platform_constraints or None,
                    include_longterm_memory=False,
                    processed_only=True,
                )
            else:
                system_prompt = await build_system_prompt(db, profile, include_longterm_memory=False)
                if cleaned_platform_constraints:
                    system_prompt = json.loads(system_prompt)
                    system_prompt["platform_constraints"] = cleaned_platform_constraints
                    system_prompt = json.dumps(system_prompt, ensure_ascii=False, separators=(",", ":"))
                messages = inject_system_prompt_text(
                    [message.model_copy(deep=True) for message in submission_context],
                    system_prompt,
                )
            if extra_messages:
                messages.extend(message.model_copy(deep=True) for message in extra_messages)
            if cleaned_platform_constraints:
                for message in reversed(messages):
                    if message.role == MessageRole.USER:
                        apply_platform_constraints_to_message(message, cleaned_platform_constraints)
                        break
            if submission_context is None and initial_trigger_mode == ContextSummaryTriggerMode.USER_MESSAGE and isinstance(initial_fixed_upper_message_id, int) and not isinstance(initial_fixed_upper_message_id, bool) and initial_fixed_upper_message_id > 0:
                messages = await apply_context_summary_checkpoint(
                    db,
                    session_id=session_id,
                    uid=uid,
                    profile=profile,
                    cfg=cfg,
                    messages=messages,
                    trigger_mode=ContextSummaryTriggerMode.USER_MESSAGE,
                    fixed_upper_message_id=initial_fixed_upper_message_id,
                    context_window_k=chat_params["context_window_k"],
                    max_tokens=chat_params["max_tokens"],
                    tools=tools,
                    channel_id=chat_channel_obj.id,
                    model_id=model_entry["model_id"],
                    protocol=resolve_model_protocol(model_entry),
                )
            if cleaned_guidance_prompt:
                for message in reversed(messages):
                    if message.role == MessageRole.USER:
                        message.guidance_prompt = cleaned_guidance_prompt
                        break
            return ContextManager.prepare_messages_for_model_request(
                messages=_materialize_reply_request_messages(messages, tools_available=allow_tools and bool(tools)),
                context_window_k=chat_params["context_window_k"],
                max_tokens=chat_params["max_tokens"],
            )

        logger.bind(uid=uid, session_id=session_id, reply_source=reply_source, allow_tools=allow_tools).info(t("LOG_PROACTIVE_REPLY_GENERATION_STARTED"))
        response, _chat_channel_obj, model_entry, _channel_rule, chat_params = await generate_chat_with_fallback(
            db,
            chat_channel=chat_channel,
            request_builder=build_initial_request,
            call_context=call_context,
            cursor_key=chat_cursor_key,
            uid=uid,
            session_id=session_id,
            tools=tools,
            tool_choice="auto",
            cache_key=cache_key,
            request_metadata_callback=request_metadata_callback,
            response_error_callback=_save_response_error,
            context_length_recovery_callback=partial(
                recover_context_length,
                active_tools=tools,
            ),
        )
        ai_msg = response.message

        if not allow_tools or not tools:
            ai_msg = await correct_final_reply(
                ai_msg,
                context_messages=messages,
                correction_call_context=f"{call_context}_text_only_tool_correction",
            )

        if allow_tools and ai_msg.tool_calls:
            unsupported_tool_names = get_unsupported_background_proactive_tool_names(ai_msg.tool_calls, allowed_tool_names=allowed_tool_names)
            if unsupported_tool_names:
                logger.bind(uid=uid, session_id=session_id, reply_source=reply_source, unsupported_tools=unsupported_tool_names).warning(t("LOG_BACKGROUND_PROACTIVE_UNSUPPORTED_TOOL_RETRY"))
                correction_messages = build_virtual_tool_feedback_messages(
                    ai_msg,
                    {
                        "type": "background_proactive_tool_correction",
                        "error": "Unsupported tool call in background proactive reply.",
                        "instruction": BACKGROUND_PROACTIVE_TOOL_CORRECTION_PROMPT,
                        "unsupported_tool_calls": unsupported_tool_names,
                        "allowed_tool_calls": sorted(allowed_tool_names or []),
                    },
                )
                correction_context_messages = [*messages, *correction_messages]

                async def build_correction_request(retry_chat_params, _chat_channel_obj, _model_entry):
                    # 以工具范围指导和虚拟反馈准备纠正请求。
                    return ContextManager.prepare_messages_for_model_request(
                        messages=_materialize_reply_request_messages(correction_context_messages, tools_available=bool(tools)),
                        context_window_k=retry_chat_params["context_window_k"],
                        max_tokens=retry_chat_params["max_tokens"],
                    )

                retry_response, _chat_channel_obj, model_entry, _channel_rule, chat_params = await generate_chat_with_fallback(
                    db,
                    chat_channel=chat_channel,
                    request_builder=build_correction_request,
                    call_context=f"{call_context}_tool_correction",
                    cursor_key=chat_cursor_key,
                    uid=uid,
                    session_id=session_id,
                    tools=tools,
                    tool_choice="auto",
                    cache_key=cache_key,
                    request_metadata_callback=request_metadata_callback,
                    response_error_callback=_save_response_error,
                    context_length_recovery_callback=partial(
                        recover_context_length,
                        active_tools=tools,
                        target_messages=correction_context_messages,
                    ),
                )
                ai_msg = retry_response.message
                if not ai_msg.tool_calls and not (ai_msg.content or "").strip() and not ai_msg.generated_images:
                    raise LLMException(message=ERR_LLM_EMPTY_RESPONSE)
                remaining_unsupported_tool_names = get_unsupported_background_proactive_tool_names(ai_msg.tool_calls or [], allowed_tool_names=allowed_tool_names)
                if remaining_unsupported_tool_names:
                    logger.bind(uid=uid, session_id=session_id, reply_source=reply_source, unsupported_tools=remaining_unsupported_tool_names).warning(t("LOG_BACKGROUND_PROACTIVE_UNSUPPORTED_TOOL_TEXT_ONLY"))
                    text_only_messages = build_virtual_tool_feedback_messages(
                        ai_msg,
                        {
                            "type": "background_proactive_text_only_fallback",
                            "error": "Unsupported tool call in background proactive retry.",
                            "instruction": BACKGROUND_PROACTIVE_TEXT_ONLY_FALLBACK_PROMPT,
                            "unsupported_tool_calls": remaining_unsupported_tool_names,
                        },
                    )
                    text_only_context_messages = [*correction_context_messages, *text_only_messages]

                    async def build_text_only_request(retry_chat_params, _chat_channel_obj, _model_entry):
                        # 以最终回复指导与预算准备完整回复请求。
                        return ContextManager.prepare_messages_for_model_request(
                            messages=_materialize_reply_request_messages(text_only_context_messages, tools_available=False),
                            context_window_k=retry_chat_params["context_window_k"],
                            max_tokens=retry_chat_params["max_tokens"],
                        )

                    text_only_response, _chat_channel_obj, model_entry, _channel_rule, chat_params = await generate_chat_with_fallback(
                        db,
                        chat_channel=chat_channel,
                        request_builder=build_text_only_request,
                        call_context=f"{call_context}_text_only",
                        cursor_key=chat_cursor_key,
                        uid=uid,
                        session_id=session_id,
                        tools=tools,
                        tool_choice="auto",  # 最终阶段由本地拦截，避免上游 none 处理差异。
                        cache_key=cache_key,
                        request_metadata_callback=request_metadata_callback,
                        response_error_callback=_save_response_error,
                        context_length_recovery_callback=partial(
                            recover_context_length,
                            active_tools=tools,
                            target_messages=text_only_context_messages,
                        ),
                    )
                    ai_msg = text_only_response.message
                    if ai_msg.tool_calls:
                        ai_msg = await correct_final_reply(
                            ai_msg,
                            context_messages=text_only_context_messages,
                            correction_call_context=f"{call_context}_unsupported_final_tool_correction",
                        )
                    if not (ai_msg.content or "").strip() and not ai_msg.generated_images:
                        raise LLMException(message=ERR_LLM_EMPTY_RESPONSE)

        safe_content = parse_assistant_files_content(ai_msg.content)
        if not ai_msg.tool_calls and not safe_content.strip() and not ai_msg.generated_images:
            raise LLMException(message=ERR_LLM_EMPTY_RESPONSE)
        ai_msg.content = safe_content
        generated_image_files = await materialize_generated_images(
            ai_msg,
            project_root=os.getcwd(),
            uid=uid,
            session_id=session_id,
            cfg=cfg,
        )
        display_ai_msg = ai_msg.model_copy(deep=True)
        if not ai_msg.tool_calls and generated_image_files:
            display_ai_msg.content = build_assistant_files_content(safe_content, generated_image_files)
        logger.bind(uid=uid, session_id=session_id, reply_source=reply_source).info(t("LOG_DISPATCHER_LLM_RESPONSE", username=username, turn=0, content=display_ai_msg.content or "[工具调用]"))
        messages.append(ai_msg)
        turn_messages = [display_ai_msg]
        if persist_response:
            await save_assistant_message(
                db,
                session_id,
                uid,
                profile.id,
                display_ai_msg,
                dedupe_key=final_message_dedupe_key if not ai_msg.tool_calls else None,
            )
            ai_msg.id = display_ai_msg.id
            ai_msg.created_at = display_ai_msg.created_at
        if not allow_tools or not ai_msg.tool_calls:
            return display_ai_msg, turn_messages, generated_image_files

        validate_background_proactive_tool_calls(ai_msg.tool_calls, allowed_tool_names=allowed_tool_names)
        audit_round = None
        audit_claim_token = None
        audit_execution_ids: dict[str, int] = {}
        stored_tool_responses: list[InternalMessage] = []
        protocol_precheck_errors = prevalidate_tool_round_protocol(ai_msg.tool_calls, cfg)
        precheck_errors: dict[str, str] = {}
        if protocol_precheck_errors:
            tool_responses = [
                InternalMessage(
                    role=MessageRole.TOOL,
                    tool_call_id=tool_call.id,
                    content=protocol_precheck_errors.get(tool_call.id)
                    or json.dumps(
                        {
                            "status": "failed",
                            "tool_name": tool_call.name,
                            "error": t(ERR_TOOL_ROUND_PRECHECK_FAILED),
                        },
                        ensure_ascii=False,
                    ),
                )
                for tool_call in ai_msg.tool_calls
            ]
        else:
            executable_tool_calls, rejected_tool_results = handle_parallel_tool_limit(
                ai_msg.tool_calls,
                cfg.tool.max_parallel_tools,
            )
            precheck_errors = prevalidate_tool_round(
                executable_tool_calls,
                cfg,
                allow_background_submission=False,
                tool_schemas=tools,
                tool_workflow=tool_workflow,
            )
            if precheck_errors:
                prefix_tool_responses = {
                    tool_call.id: InternalMessage(
                        role=MessageRole.TOOL,
                        tool_call_id=tool_call.id,
                        content=precheck_errors.get(tool_call.id)
                        or json.dumps(
                            {
                                "status": "failed",
                                "tool_name": tool_call.name,
                                "error": t(ERR_TOOL_ROUND_PRECHECK_FAILED),
                            },
                            ensure_ascii=False,
                        ),
                    )
                    for tool_call in executable_tool_calls
                }
                rejected_tool_responses = {tool_result.tool_call_id: tool_result for tool_result in rejected_tool_results}
                tool_responses = [prefix_tool_responses.get(tool_call.id) or rejected_tool_responses[tool_call.id] for tool_call in ai_msg.tool_calls]
            else:
                for rejected_tool_result in rejected_tool_results:
                    stored_tool_responses.append(
                        await save_tool_response(
                            db,
                            session_id,
                            uid,
                            profile.id,
                            rejected_tool_result,
                            messages,
                            turn_messages,
                        )
                    )
                audit_round = await prepare_tool_round(
                    db,
                    cfg=cfg,
                    tool_calls=executable_tool_calls,
                    source_assistant_message_id=ai_msg.id,
                    uid=uid,
                    operator_username=username,
                    session_id=session_id,
                    source=reply_source,
                    language=get_current_locale(),
                    execution_scope=END_SESSION_SCOPE_FOREGROUND,
                )
        if not protocol_precheck_errors and not precheck_errors:
            if audit_round is not None and not audit_round.may_execute:
                tool_responses = list(audit_round.tool_results)
            else:
                claimed_record = None
                if audit_round is not None:
                    claimed_record, audit_claim_token = await audit_crud.claim_passed_for_execution(
                        db,
                        audit_record_id=audit_round.audit_record_id,
                    )
                    if claimed_record is not None and audit_claim_token is not None:
                        if audit_execution_binding_callback is not None:
                            try:
                                await audit_execution_binding_callback(
                                    {
                                        "audit_record_id": audit_round.audit_record_id,
                                        "claim_token": audit_claim_token,
                                    }
                                )
                            except asyncio.CancelledError:
                                await audit_crud.mark_execution_unknown(
                                    db,
                                    audit_record_id=audit_round.audit_record_id,
                                    claim_token=audit_claim_token,
                                    error_reason=t(ERR_SESSION_REPLY_AUDIT_EXECUTION_UNKNOWN),
                                )
                                await update_confirmation_message_status(db, audit_record_id=audit_round.audit_record_id)
                                raise
                            except Exception:
                                await audit_crud.mark_execution_unknown(
                                    db,
                                    audit_record_id=audit_round.audit_record_id,
                                    claim_token=audit_claim_token,
                                    error_reason=t(ERR_SESSION_REPLY_AUDIT_EXECUTION_UNKNOWN),
                                )
                                await update_confirmation_message_status(db, audit_record_id=audit_round.audit_record_id)
                                raise
                        audit_details = await audit_crud.list_tool_details(db, audit_round.audit_record_id)
                        detail_by_call_id = {detail.original_tool_call_id: detail for detail in audit_details}
                        for tool_call in executable_tool_calls:
                            detail = detail_by_call_id.get(tool_call.id)
                            if detail is None:
                                audit_claim_token = None
                                break
                            execution = await audit_crud.create_execution_attempt(
                                db,
                                audit_record_id=audit_round.audit_record_id,
                                audit_tool_detail_id=detail.id,
                                claim_token=audit_claim_token,
                                execution_node=socket.gethostname(),
                                new_tool_call_id=tool_call.id,
                            )
                            if execution is None:
                                audit_claim_token = None
                                break
                            audit_execution_ids[tool_call.id] = execution.id
                claim_failed = audit_round is not None and (audit_claim_token is None or len(audit_execution_ids) != len(executable_tool_calls))
                if claim_failed:
                    claim_closed = True
                    for execution_id in audit_execution_ids.values():
                        await audit_crud.finish_execution_attempt(
                            db,
                            execution_record_id=execution_id,
                            status=AuditExecutionStatus.CANCELLED,
                            error=t(ERR_AUDIT_EXECUTION_CLAIM_FAILED),
                        )
                    if claimed_record is not None and claimed_record.execution_claim_token:
                        claim_closed = await audit_crud.finish_execution_round(
                            db,
                            audit_record_id=audit_round.audit_record_id,
                            claim_token=claimed_record.execution_claim_token,
                            status=AuditRecordStatus.FAILED,
                            error_reason=t(ERR_AUDIT_EXECUTION_CLAIM_FAILED),
                        )
                        if not claim_closed:
                            raise RuntimeError(t(ERR_AUDIT_EXECUTION_CLAIM_FAILED))
                        await update_confirmation_message_status(db, audit_record_id=audit_round.audit_record_id)
                    if audit_execution_binding_callback is not None and claim_closed:
                        await audit_execution_binding_callback(None)
                    audit_claim_token = None
                    tool_responses = [
                        InternalMessage(
                            role=MessageRole.TOOL,
                            tool_call_id=tool_call.id,
                            content=json.dumps(
                                {
                                    "status": "failed",
                                    "tool_name": tool_call.name,
                                    "error": t(ERR_AUDIT_EXECUTION_CLAIM_FAILED),
                                },
                                ensure_ascii=False,
                            ),
                        )
                        for tool_call in executable_tool_calls
                    ]
                else:
                    tool_responses = await asyncio.gather(
                        *[
                            process_single_tool_with_isolated_db(
                                tool_call,
                                profile,
                                cfg,
                                messages,
                                username,
                                session_id,
                                0,
                                uid,
                                allowed_knowledge_base_ids=allowed_knowledge_base_ids,
                                context_window_k=chat_params["context_window_k"],
                                model_id=model_entry["model_id"],
                                protocol=resolve_model_protocol(model_entry),
                                allow_background_submission=False,
                                tool_schemas=tools,
                                tool_workflow=tool_workflow,
                                dispatch_mode="background",
                                dispatch_source=reply_source,
                            )
                            for tool_call in executable_tool_calls
                        ]
                    )

        if audit_round is not None and audit_claim_token is not None:
            for tool_response in tool_responses:
                execution_status = AuditExecutionStatus(get_tool_execution_status(tool_response))
                execution_succeeded = execution_status == AuditExecutionStatus.SUCCEEDED
                result_summary = serialize_execution_summary(
                    tool_response.content,
                    max_chars=1000,
                )
                await audit_crud.finish_execution_attempt(
                    db,
                    execution_record_id=audit_execution_ids[tool_response.tool_call_id],
                    status=execution_status,
                    result_summary=result_summary,
                    error=None if execution_succeeded else result_summary,
                )
            actual_record = await audit_crud.finish_execution_round_if_complete(
                db,
                audit_record_id=audit_round.audit_record_id,
                claim_token=audit_claim_token,
            )
            if actual_record is None:
                raise RuntimeError(t(ERR_AUDIT_EXECUTION_CLAIM_FAILED))
            await update_confirmation_message_status(db, audit_record_id=audit_round.audit_record_id)
            if audit_execution_binding_callback is not None:
                await audit_execution_binding_callback(None)

        files_to_user = merge_assistant_files(generated_image_files, extract_files_to_user(tool_responses))
        confirmation_message = None
        if audit_round is not None and audit_round.confirmation_payload is not None:
            audited_stored_tool_responses, confirmation_message = await persist_pending_confirmation_bundle(
                db,
                audit_record_id=audit_round.audit_record_id,
                uid=uid,
                session_id=session_id,
                profile_id=profile.id,
                tool_results=tool_responses,
                confirmation_payload=audit_round.confirmation_payload,
                dedupe_key=final_message_dedupe_key,
            )
            stored_tool_responses.extend(audited_stored_tool_responses)
            messages.extend(audited_stored_tool_responses)
            turn_messages.extend(audited_stored_tool_responses)
        else:
            for tool_response in tool_responses:
                stored_tool_responses.append(await save_tool_response(db, session_id, uid, profile.id, tool_response, messages, turn_messages))

        await persist_session_todo_snapshot_on_tool_results(
            db,
            uid=uid,
            session_id=session_id,
            tool_results=stored_tool_responses,
        )

        if audit_round is not None and audit_round.confirmation_payload is not None:
            confirmation_content = json.dumps(audit_round.confirmation_payload, ensure_ascii=False)
            await update_confirmation_message_status(db, audit_record_id=audit_round.audit_record_id)
            if confirmation_message is None:
                confirmation_message = InternalMessage(role=MessageRole.ASSISTANT, content=confirmation_content)
            turn_messages.append(confirmation_message)
            return confirmation_message, turn_messages, []

        async def build_final_request(final_chat_params, chat_channel_obj, model_entry):
            # 结合当前历史和工具结果，按需应用摘要并准备最终回复请求。
            nonlocal messages
            if submission_context is None and initial_trigger_mode == ContextSummaryTriggerMode.USER_MESSAGE and isinstance(initial_fixed_upper_message_id, int) and not isinstance(initial_fixed_upper_message_id, bool) and initial_fixed_upper_message_id > 0:
                messages = await apply_context_summary_checkpoint(
                    db,
                    session_id=session_id,
                    uid=uid,
                    profile=profile,
                    cfg=cfg,
                    messages=messages,
                    trigger_mode=ContextSummaryTriggerMode.USER_MESSAGE,
                    fixed_upper_message_id=initial_fixed_upper_message_id,
                    context_window_k=final_chat_params["context_window_k"],
                    max_tokens=final_chat_params["max_tokens"],
                    tools=tools,
                    channel_id=chat_channel_obj.id,
                    model_id=model_entry["model_id"],
                    protocol=resolve_model_protocol(model_entry),
                )
            # 避免长上下文诱发工具调用模仿，指导仅加入本次请求副本，不持久化。
            request_messages = _materialize_reply_request_messages(messages, tools_available=False)
            return ContextManager.prepare_messages_for_model_request(
                messages=request_messages,
                context_window_k=final_chat_params["context_window_k"],
                max_tokens=final_chat_params["max_tokens"],
            )

        final_response, _chat_channel_obj, model_entry, _channel_rule, chat_params = await generate_chat_with_fallback(
            db,
            chat_channel=chat_channel,
            request_builder=build_final_request,
            call_context=f"{call_context}_final",
            cursor_key=chat_cursor_key,
            uid=uid,
            session_id=session_id,
            tools=tools,
            tool_choice="auto",  # 最终阶段由本地拦截，避免上游 none 处理差异。
            require_content_or_tools=False,
            cache_key=cache_key,
            request_metadata_callback=request_metadata_callback,
            response_error_callback=_save_response_error,
            context_length_recovery_callback=partial(
                recover_context_length,
                active_tools=tools,
            ),
        )
        final_msg = final_response.message
        final_msg = await correct_final_reply(
            final_msg,
            context_messages=messages,
            correction_call_context=f"{call_context}_final_tool_correction",
        )
        final_generated_image_files = await materialize_generated_images(
            final_msg,
            project_root=os.getcwd(),
            uid=uid,
            session_id=session_id,
            cfg=cfg,
        )
        files_to_user = merge_assistant_files(files_to_user, final_generated_image_files)
        final_text = parse_assistant_files_content(final_msg.content)
        final_msg.content = final_text
        if not final_text.strip() and not files_to_user:
            raise LLMException(message=ERR_LLM_EMPTY_RESPONSE)

        logger.bind(uid=uid, session_id=session_id, reply_source=reply_source).info(t("LOG_DISPATCHER_LLM_RESPONSE", username=username, turn=1, content=final_text))
        display_final_msg = final_msg.model_copy(deep=True)
        if files_to_user:
            display_final_msg.content = build_assistant_files_content(final_text, files_to_user)
        messages.append(final_msg)
        turn_messages.append(display_final_msg)
        if persist_response:
            await save_assistant_message(
                db,
                session_id,
                uid,
                profile.id,
                display_final_msg,
                dedupe_key=final_message_dedupe_key,
            )
        return display_final_msg, turn_messages, files_to_user

    @classmethod
    async def dispatch_proactive_reply(cls, task_id: int) -> dict[str, Any]:
        # 按后台任务归属加载配置生成主动回复，返回用户会话、正文、文件与本次历史。
        async with AsyncSessionLocal() as db:
            task = await background_task_crud.get(db, task_id)
            if not task:
                raise ServerException(message=ERR_BACKGROUND_TASK_NOT_FOUND)
            task_uid = task.uid
            task_session_id = task.session_id
            task_profile_id = task.profile_id

            profile = await profile_crud.get_with_relations(db, task_profile_id)
            if not profile or profile.uid != task_uid:
                logger.bind(
                    task_id=task_id,
                    uid=task_uid,
                    session_id=task_session_id,
                    profile_id=task_profile_id,
                ).error(t("LOG_BACKGROUND_TASK_PROFILE_UNAVAILABLE"))
                raise ServerException(message=ERR_BACKGROUND_TASK_PROFILE_UNAVAILABLE)
            ai_msg, turn_messages, files = await cls._generate_reply_from_history(
                db,
                uid=task_uid,
                session_id=task_session_id,
                profile=profile,
                call_context="background_task_proactive_reply",
                allow_tools=True,
                reply_source="background_task",
                cache_key=build_session_cache_key(uid=task_uid, session_id=task_session_id),
            )
            content = parse_assistant_files_content(ai_msg.content)
            return {
                "uid": task_uid,
                "session_id": task_session_id,
                "content": content,
                "files": files,
                "history": dump_background_proactive_history(turn_messages),
            }
