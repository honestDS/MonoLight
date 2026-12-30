"""
记忆召回请求调度模块。

负责前置记忆召回的文字、附件路径、引用、摘要、待办与近期对话组装，选择辅助渠道，
准备模型请求并记录独立用量，承接辅助响应的正文片段与输出元数据。
主对话生成由交互流程承接。
"""

import json
import uuid
from copy import deepcopy
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.channel.router import select_channel
from app.core.constants import (
    CONTEXT_WINDOW_TOKENS_PER_K,
    MEMORY_RECALL_PRECHECK_MAX_USER_TURNS,
)
from app.core.context import ContextManager
from app.core.crud.session.session import session_crud
from app.core.prompts import (
    LONGTERM_MEMORY_RECALL_CORRECTION_PROMPT,
    LONGTERM_MEMORY_RECALL_PRECHECK_PROMPT,
)
from app.core.tools.longterm_memory import (
    MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME,
    MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_SCHEMA,
    validate_longterm_memory_arguments,
)
from app.core.utils.assistant_files import parse_assistant_files_content
from app.core.utils.context_messages import is_context_summary_message
from app.core.utils.dispatcher.helpers import resolve_chat_params
from app.core.utils.dispatcher.markdown_instruction import materialize_user_environment_prompts
from app.core.utils.dispatcher.session_todo_snapshot import (
    load_current_session_todo_snapshot,
    parse_session_todo_snapshot,
)
from app.core.utils.http_proxy import get_channel_http_proxy
from app.core.utils.llm_request_params import build_memory_recall_precheck_generation_params
from app.core.utils.model_request_headers import get_model_custom_headers
from app.core.utils.request_token_baseline import (
    build_session_cache_metrics,
    extract_provider_token_metrics,
    extract_session_total_output_tokens,
    merge_session_cache_token_totals,
)
from app.models.channel import resolve_model_protocol
from app.models.message import InternalConversationSummary, InternalMessage, InternalMessageReference, MessageRole, TextPart
from app.providers.llm.client import LLMClient

from .types import MemoryRecallContext

MEMORY_RECALL_REQUEST_PURPOSE = "memory_recall"


def _precheck_message_text(message: InternalMessage) -> str:
    # 提取消息原始用户文字范围内的文本内容。
    content = message.content
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    attachment_part_count = message.assembled_attachment_part_count
    if attachment_part_count is None:
        attachment_part_count = len(message.attachments or [])
    original_count = max(0, len(content) - attachment_part_count)
    return "\n".join(part.text for part in content[:original_count] if isinstance(part, TextPart))


def get_precheck_user_input(messages: list[InternalMessage]) -> tuple[int, str] | None:
    # 识别最近实际用户消息，返回其原始文字及消息索引，并将附件或引用消息纳入召回边界。
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.role != MessageRole.USER or is_context_summary_message(message):
            continue
        text = _precheck_message_text(message)
        if not text.strip() and not message.attachments and not message.message_references:
            return None
        return index, text
    return None


def build_precheck_request_messages(
    messages: list[InternalMessage],
    *,
    todo_snapshot: dict[str, object] | None = None,
) -> list[InternalMessage]:
    # 组装最新摘要、待办、受轮数限制的历史与当前用户输入。
    precheck_user_input = get_precheck_user_input(messages)
    if precheck_user_input is None:
        return []
    current_index, current_user_text = precheck_user_input

    latest_summary: InternalConversationSummary | None = None
    latest_summary_user_text: str | None = None
    latest_summary_references: list[InternalMessageReference] | None = None
    latest_todo: dict[str, object] | None = None
    for message in messages[: current_index + 1]:
        if is_context_summary_message(message):
            summary = message.conversation_summary.model_copy(deep=True)
            latest_summary = summary
            latest_summary_user_text = None
            latest_summary_references = deepcopy(message.message_references)
            if message.content is not None:
                latest_summary_user_text = _precheck_message_text(message)
            message_todo = parse_session_todo_snapshot(message.current_session_todo)
            if message_todo is not None:
                latest_todo = message_todo
        elif message.role == MessageRole.TOOL:
            message_todo = parse_session_todo_snapshot(message.current_session_todo)
            if message_todo is not None:
                latest_todo = message_todo

    selected_todo = parse_session_todo_snapshot(todo_snapshot)
    if selected_todo is None:
        selected_todo = latest_todo

    current_source_message = messages[current_index]
    current_message = InternalMessage(
        role=MessageRole.USER,
        content=current_user_text,
        attachments=deepcopy(current_source_message.attachments),
        message_references=deepcopy(current_source_message.message_references),
    )
    summary_message = None
    if latest_summary is not None:
        summary_message = InternalMessage(
            role=MessageRole.USER,
            content=latest_summary_user_text,
            conversation_summary=latest_summary,
            message_references=latest_summary_references,
        )
    todo_message = (
        InternalMessage(
            role=MessageRole.USER,
            content=json.dumps(
                {"current_session_todo": selected_todo},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        )
        if selected_todo is not None
        else None
    )

    def _build_history_message(message: InternalMessage) -> InternalMessage | None:
        # 复制用于预检查的对话内容、用户附件引用及助手元数据。
        text = _precheck_message_text(message)
        if message.role == MessageRole.ASSISTANT and isinstance(message.content, str):
            text = parse_assistant_files_content(text)
        if message.role == MessageRole.ASSISTANT and not text.strip():
            return None
        if message.role == MessageRole.USER and not text.strip() and not message.attachments and not message.message_references:
            return None
        if message.role == MessageRole.ASSISTANT:
            return InternalMessage(
                role=message.role,
                content=text,
                reasoning_content=message.reasoning_content,
                provider_metadata=deepcopy(message.provider_metadata),
            )
        return InternalMessage(
            role=message.role,
            content=text,
            attachments=deepcopy(message.attachments),
            message_references=deepcopy(message.message_references),
        )

    history_limit = max(0, MEMORY_RECALL_PRECHECK_MAX_USER_TURNS - 1)
    user_indices = [index for index in range(current_index) if messages[index].role == MessageRole.USER and not is_context_summary_message(messages[index])]
    user_indices = user_indices[-history_limit:] if history_limit else []
    history_rounds: list[list[InternalMessage]] = []
    for round_index, start_index in enumerate(user_indices):
        end_index = user_indices[round_index + 1] if round_index + 1 < len(user_indices) else current_index
        history_round = []
        for message in messages[start_index:end_index]:
            if message.role not in {MessageRole.USER, MessageRole.ASSISTANT} or is_context_summary_message(message):
                continue
            history_message = _build_history_message(message)
            if history_message is not None:
                history_round.append(history_message)
        history_rounds.append(history_round)

    return ([summary_message] if summary_message is not None else []) + ([todo_message] if todo_message is not None else []) + [message for history_round in history_rounds for message in history_round] + [current_message]


async def select_initial_channel(context: MemoryRecallContext) -> bool:
    # 选择记忆召回使用的辅助渠道、模型与请求参数。
    auxiliary_channel = context.auxiliary_channel
    if auxiliary_channel is None:
        auxiliary_channel = context.cfg.channel.resolve_auxiliary_channel()
        context.auxiliary_channel = auxiliary_channel
    selection = await select_channel(
        context.db,
        auxiliary_channel,
        "CHAT",
        call_context=f"chat_dispatch_{context.dispatcher_mode}_memory_recall",
        cursor_key=f"{context.profile.id}:CHAT:AUXILIARY",
    )
    if not selection:
        return False
    context.auxiliary_channel_obj, context.auxiliary_model_entry, context.auxiliary_channel_rule = selection
    context.auxiliary_params = resolve_chat_params(
        context.auxiliary_model_entry,
        auxiliary_channel,
    )
    return True


async def fallback_channel(
    context: MemoryRecallContext,
    excluded_priorities: set[int],
) -> bool:
    # 按已使用优先级集合选择下一辅助渠道并更新辅助运行数据。
    auxiliary_channel = context.auxiliary_channel
    selection = await select_channel(
        context.db,
        auxiliary_channel,
        "CHAT",
        call_context=f"chat_dispatch_{context.dispatcher_mode}_memory_recall_retry",
        excluded_priorities=excluded_priorities,
        cursor_key=f"{context.profile.id}:CHAT:AUXILIARY",
    )
    if not selection:
        return False
    context.auxiliary_channel_obj, context.auxiliary_model_entry, context.auxiliary_channel_rule = selection
    context.auxiliary_params = resolve_chat_params(
        context.auxiliary_model_entry,
        auxiliary_channel,
    )
    return True


async def prepare_request_messages(
    context: MemoryRecallContext,
    messages: list[InternalMessage],
    *,
    is_main_context: bool,
) -> tuple[list[InternalMessage], dict[str, Any], str]:
    # 结合最新待办与摘要准备预检查或纠正请求，设置辅助模型预算，发送用途独立元数据并返回请求、元数据与响应标识。
    todo_snapshot = None
    if is_main_context and isinstance(context.db, AsyncSession):
        todo_snapshot = await load_current_session_todo_snapshot(
            context.db,
            uid=context.uid,
            session_id=context.session_id,
        )
    precheck_messages = build_precheck_request_messages(messages, todo_snapshot=todo_snapshot) if is_main_context else messages
    if is_main_context:
        precheck_messages = [
            InternalMessage(role=MessageRole.SYSTEM, content=LONGTERM_MEMORY_RECALL_PRECHECK_PROMPT),
            *precheck_messages,
        ]
    request_messages = []
    for message in precheck_messages:
        if is_main_context and (message.conversation_summary is not None or message.attachments or message.message_references):
            request_messages.append(materialize_user_environment_prompts([message])[0])
            continue
        request_messages.append(message.model_copy(deep=True))
    model_entry = context.auxiliary_model_entry
    auxiliary_params = context.auxiliary_params
    protocol = resolve_model_protocol(model_entry)
    precheck_generation_params = build_memory_recall_precheck_generation_params(
        model_entry=model_entry,
        protocol=protocol,
    )
    request_messages = ContextManager.prepare_messages_for_model_request(
        messages=request_messages,
        context_window_k=auxiliary_params["context_window_k"],
        max_tokens=precheck_generation_params["max_tokens"],
    )
    session = await session_crud.get_by_session_id(context.db, context.session_id)
    if session is not None and hasattr(context.db, "refresh"):
        await context.db.refresh(session)
    session_metadata = getattr(session, "llm_request_metadata", None)
    context.session_total_input_tokens, context.session_total_cached_tokens = merge_session_cache_token_totals(
        session_metadata,
        total_input_tokens=context.session_total_input_tokens,
        total_cached_tokens=context.session_total_cached_tokens,
    )
    persisted_total = extract_session_total_output_tokens(
        session_metadata,
    )
    if context.session_total_output_tokens is None:
        context.session_total_output_tokens = persisted_total
    else:
        context.session_total_output_tokens = max(
            context.session_total_output_tokens,
            persisted_total,
        )

    model_id = model_entry["model_id"]
    protocol = resolve_model_protocol(model_entry)
    response_id = str(uuid.uuid4())
    metadata = {
        "type": "llm_request_metadata",
        "turn": 0,
        "response_id": response_id,
        "request_purpose": MEMORY_RECALL_REQUEST_PURPOSE,
        "channel_id": context.auxiliary_channel_obj.id,
        "input_tokens": 0,
        "input_tokens_source": "estimated",
        "total_output_tokens": context.session_total_output_tokens,
        "context_window_tokens": max(
            1,
            int(auxiliary_params["context_window_k"]) * CONTEXT_WINDOW_TOKENS_PER_K,
        ),
        "max_output_tokens": max(0, int(precheck_generation_params["max_tokens"])),
        "model_id": model_id,
        "protocol": protocol,
        **build_session_cache_metrics(
            context.session_total_input_tokens,
            context.session_total_cached_tokens,
        ),
    }
    context.latest_precheck_request_metadata = metadata
    if context.stream_event_callback is not None:
        await context.stream_event_callback(dict(metadata))
    return request_messages, metadata, response_id


async def generate(
    context: MemoryRecallContext,
    request_messages: list[InternalMessage],
    metadata: dict[str, Any],
) -> Any:
    # 提交当前事务后按辅助渠道调用模型，并独立记录前置召回提供商用量。
    from app.core.provider_usage import ProviderUsageSource, record_provider_response_usage
    from app.models.provider_usage import ProviderUsageType

    await context.db.commit()
    channel = context.auxiliary_channel_obj
    model_entry = context.auxiliary_model_entry
    protocol = resolve_model_protocol(model_entry)
    generation_kwargs = {
        "api_key": channel.get_decrypted_api_key(),
        "base_url": channel.base_url,
        "model_id": model_entry["model_id"],
        "channel_id": channel.id,
        "messages": request_messages,
        **build_memory_recall_precheck_generation_params(
            model_entry=model_entry,
            protocol=protocol,
        ),
        "tools": [MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_SCHEMA],
        "protocol": protocol,
        "timeout": context.auxiliary_params["chat_timeout"],
        "http_proxy": get_channel_http_proxy(channel),
        "custom_headers": get_model_custom_headers(model_entry),
    }
    if context.dispatcher_mode == "stream":

        async def discard_content(_content: str) -> None:
            # 承接辅助模型的正文片段回调。
            return None

        response = await LLMClient.generate_with_stream_callback(
            **generation_kwargs,
            on_content=discard_content,
        )
    else:
        response = await LLMClient.generate(**generation_kwargs)
    await record_provider_response_usage(
        response,
        usage_type=ProviderUsageType.MEMORY_RECALL_PRECHECK,
        source=ProviderUsageSource.from_channel(
            channel,
            model_id=model_entry["model_id"],
            protocol=protocol,
        ),
        uid=context.uid,
        session_id=context.session_id,
    )
    return response


async def update_output_metadata(context: MemoryRecallContext, response: Any) -> None:
    # 把提供商用量写入本次辅助请求元数据，更新本轮输出累计并发送变更。
    provider_metrics = extract_provider_token_metrics(getattr(response, "usage", None))
    provider_metrics.pop("cache_hit_rate", None)
    if "output_tokens" in provider_metrics:
        output_tokens = provider_metrics["output_tokens"]
        context.total_output_tokens += output_tokens
        provider_metrics["output_tokens"] = context.total_output_tokens
        provider_metrics["total_output_tokens"] = context.session_total_output_tokens
    if context.latest_precheck_request_metadata is None:
        return
    changed = any(context.latest_precheck_request_metadata.get(key) != value for key, value in provider_metrics.items())
    context.latest_precheck_request_metadata.update(provider_metrics)
    if changed and context.stream_event_callback is not None:
        await context.stream_event_callback(dict(context.latest_precheck_request_metadata))


def response_is_valid(response: Any) -> bool:
    # 校验单次记忆召回工具调用及知识查询文字。
    message = getattr(response, "message", None)
    if not isinstance(message, InternalMessage) or message.role != MessageRole.ASSISTANT:
        return False
    if _has_content(message.content_without_tool_call_placeholder()) or _has_content(message.refusal) or len(message.tool_calls or []) != 1:
        return False
    tool_call = message.tool_calls[0]
    operation, error = validate_longterm_memory_arguments(tool_call.arguments)
    knowledge_query = tool_call.arguments.get("knowledge_query")
    return tool_call.name == MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME and operation == "recall" and error is None and isinstance(knowledge_query, str) and bool(knowledge_query.strip())


def _has_content(value: Any) -> bool:
    # 判定正文内容的存在状态。
    if isinstance(value, str):
        return bool(value.strip())
    return bool(value)


def build_correction_messages(
    base_messages: list[InternalMessage],
    response: Any,
) -> list[InternalMessage]:
    """Copies the already prepared precheck request before appending corrections."""
    correction_messages = [message.model_copy(deep=True) for message in base_messages]
    response_message = getattr(response, "message", None)
    if isinstance(response_message, InternalMessage) and (_has_content(response_message.content) or response_message.tool_calls):
        correction_messages.append(response_message.model_copy(deep=True))
        for tool_call in response_message.tool_calls or []:
            correction_messages.extend(
                materialize_user_environment_prompts(
                    [
                        InternalMessage(
                            role=MessageRole.TOOL,
                            tool_call_id=tool_call.id,
                            content='{"status":"ignored"}',
                        )
                    ]
                )
            )
    correction_messages.append(
        InternalMessage(
            role=MessageRole.USER,
            content=LONGTERM_MEMORY_RECALL_CORRECTION_PROMPT,
        )
    )
    return correction_messages


__all__ = [
    "build_correction_messages",
    "fallback_channel",
    "generate",
    "get_precheck_user_input",
    "prepare_request_messages",
    "response_is_valid",
    "select_initial_channel",
    "update_output_metadata",
]
