"""
协调对话前置召回流程，按用户输入边界复用记录或经辅助模型生成单次召回调用，
组合渠道续接、输出校验及工具执行，返回召回状态与消息供主对话承接。
"""

import uuid

from app.core.constants import LOG_MEMORY_RECALL_CHANNEL_FAILED
from app.core.exceptions import LLMException, LLMRequestRejectedException
from app.core.i18n import t
from app.core.log import channel_log_extra, get_logger
from app.core.utils.auxiliary_request import (
    AuxiliaryRequestOutputBudgetError,
    ensure_auxiliary_output_budget,
)
from app.core.utils.dispatcher.helpers import (
    format_exception_message,
    resolve_chat_params,
)
from app.models.message import InternalMessage

from .persistence import (
    append_once,
    load_dedupe_messages,
    save_and_execute_recall,
)
from .request import (
    build_correction_messages,
    fallback_channel,
    generate,
    get_precheck_user_input,
    prepare_request_messages,
    response_is_valid,
    select_initial_channel,
    update_output_metadata,
)
from .types import (
    MemoryRecallContext,
    MemoryRecallPrecheckResult,
    build_result,
    get_profile_id,
)

logger = get_logger(__name__)


def _log_failure(context: MemoryRecallContext, error_type: str) -> None:
    # 职责说明：记录召回预检查的处理状态、用户会话及输入边界标识。
    logger.bind(
        uid=context.uid,
        session_id=context.session_id,
        boundary=context.current_user_boundary_message_id,
        status="failed",
        error_type=error_type,
    ).warning("long-term memory recall precheck failed")


def _valid_entry_context(context: MemoryRecallContext) -> bool:
    # 职责说明：校验配置与当前用户输入边界。
    return get_profile_id(context) is not None and isinstance(context.current_user_boundary_message_id, int) and not isinstance(context.current_user_boundary_message_id, bool) and context.current_user_boundary_message_id > 0


async def run_memory_recall_precheck(
    context: MemoryRecallContext,
) -> MemoryRecallPrecheckResult:
    # 职责说明：按输入边界复用记录或生成召回调用，协调辅助渠道和预算、回复结构校验及纠正、公共工具执行，返回消息和处理状态。
    if not _valid_entry_context(context):
        _log_failure(context, "invalid_context")
        return build_result(context, "failed", "invalid_context")

    try:
        assistant_message, tool_message, assistant_key, tool_key = await load_dedupe_messages(
            context,
        )
        if assistant_message is not None:
            if tool_message is not None:
                append_once(context.messages, assistant_message)
                append_once(context.turn_messages, assistant_message)
                append_once(context.messages, tool_message)
                append_once(context.turn_messages, tool_message)
                return build_result(context, "completed")
            if not context.chat_params:
                context.chat_params = resolve_chat_params(
                    context.model_entry or {},
                    context.chat_channel,
                )
            await save_and_execute_recall(
                context,
                assistant_message,
                assistant_key=assistant_key,
                tool_key=tool_key,
                response_id=str(uuid.uuid4()),
                assistant_already_saved=True,
            )
            return build_result(context, "completed")
        if tool_message is not None:
            _log_failure(context, "orphan_tool_dedupe_record")
            return build_result(context, "failed", "orphan_tool_dedupe_record")

        # 按本轮用户正文、附件和引用判断预检查范围。
        if get_precheck_user_input(context.messages) is None:
            return build_result(context, "completed")

        if not await select_initial_channel(context):
            _log_failure(context, "channel_unavailable")
            return build_result(context, "failed", "channel_unavailable")

        base_messages = context.messages
        correction_messages: list[InternalMessage] | None = None
        excluded_priorities: set[int] = set()
        output_budget_exhausted = False
        for attempt in range(2):
            working_messages = base_messages if correction_messages is None else correction_messages
            while True:
                try:
                    request_messages, metadata, response_id = await prepare_request_messages(
                        context,
                        working_messages,
                        is_main_context=correction_messages is None,
                    )
                    response = await generate(context, request_messages, metadata)
                    await update_output_metadata(context, response)
                    ensure_auxiliary_output_budget(
                        response,
                        max_output_tokens=context.auxiliary_params["max_tokens"],
                    )
                    break
                except LLMException as exc:
                    if isinstance(exc, LLMRequestRejectedException) and not exc.allow_channel_fallback:
                        raise
                    if isinstance(exc, AuxiliaryRequestOutputBudgetError):
                        output_budget_exhausted = True
                    priority = getattr(context.auxiliary_channel_rule, "priority", None)
                    if isinstance(priority, int) and not isinstance(priority, bool):
                        excluded_priorities.add(priority)
                    logger.bind(
                        uid=context.uid,
                        session_id=context.session_id,
                        priority=priority,
                        call_context=f"chat_dispatch_{context.dispatcher_mode}_memory_recall",
                        **channel_log_extra(
                            context.auxiliary_channel_obj,
                            context.auxiliary_model_entry or {},
                        ),
                    ).warning(
                        t(
                            LOG_MEMORY_RECALL_CHANNEL_FAILED,
                            error=format_exception_message(exc),
                        ),
                    )
                    if not await fallback_channel(context, excluded_priorities):
                        if isinstance(exc, LLMRequestRejectedException):
                            raise
                        error_type = "output_budget_exhausted" if output_budget_exhausted else "llm_exception"
                        _log_failure(context, error_type)
                        return build_result(context, "failed", error_type)
            if response_is_valid(response):
                await save_and_execute_recall(
                    context,
                    response.message,
                    assistant_key=assistant_key,
                    tool_key=tool_key,
                    response_id=response_id,
                )
                return build_result(context, "completed")
            if attempt == 0:
                correction_messages = build_correction_messages(request_messages, response)

        _log_failure(context, "invalid_recall_response")
        return build_result(context, "failed", "invalid_recall_response")
    except LLMRequestRejectedException:
        raise
    except Exception as exc:
        error_type = type(exc).__name__
        _log_failure(context, error_type)
        return build_result(context, "failed", error_type)


memory_recall_precheck = run_memory_recall_precheck


__all__ = [
    "MemoryRecallContext",
    "MemoryRecallPrecheckResult",
    "memory_recall_precheck",
    "run_memory_recall_precheck",
]
