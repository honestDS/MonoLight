"""
提供上下文总结的状态还原、任务资格检查、结构化输入与预算统计，供总结生成和请求准备共用。
"""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from app.core.constants import (
    CONTEXT_WINDOW_TOKENS_PER_K,
    ERR_CONTEXT_SUMMARY_OUTPUT_BUDGET_EXHAUSTED,
    ERR_CONTEXT_SUMMARY_WORK_INVALID,
)
from app.core.exceptions import LLMException
from app.core.i18n import t
from app.core.prompts import CONTEXT_SUMMARY_COMPRESS_PROMPT, CONTEXT_SUMMARY_PROMPT
from app.core.utils import context_messages
from app.core.utils.assistant_files import model_visible_message_content
from app.core.utils.message_references import load_message_references, message_references_for_model
from app.core.utils.tokenizer import estimate_tokens
from app.models.message import (
    InternalConversationSummary,
    InternalMessage,
    MessageRole,
    StoredConversationSummary,
)

ContextSummaryWorkValidityChecker = Callable[[], Awaitable[bool]]


class ContextSummaryWorkInvalidError(RuntimeError):
    pass


class ContextSummaryOutputBudgetError(LLMException):
    def __init__(self) -> None:
        """绑定总结输出预算提示。"""
        super().__init__(message=ERR_CONTEXT_SUMMARY_OUTPUT_BUDGET_EXHAUSTED)


async def ensure_context_summary_work_valid(
    checker: ContextSummaryWorkValidityChecker | None,
) -> None:
    """按调用方检查器复核任务执行资格。"""
    if checker is not None and not await checker():
        raise ContextSummaryWorkInvalidError(t(ERR_CONTEXT_SUMMARY_WORK_INVALID))


def contains_context_summary_work_invalid(exc: BaseException) -> bool:
    """识别异常及异常组中的任务资格变化。"""
    if isinstance(exc, ContextSummaryWorkInvalidError):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return any(contains_context_summary_work_invalid(nested) for nested in exc.exceptions)
    return False


def find_context_summary_output_budget_error(
    exc: BaseException,
) -> ContextSummaryOutputBudgetError | None:
    """定位异常组和关联原因中的总结输出预算提示。"""
    if isinstance(exc, ContextSummaryOutputBudgetError):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        for nested in exc.exceptions:
            error = find_context_summary_output_budget_error(nested)
            if error is not None:
                return error
    if exc.__cause__ is not None:
        return find_context_summary_output_budget_error(exc.__cause__)
    return None


@dataclass(frozen=True)
class ContextSummaryState:
    content: str | None
    message_id: int | None
    revision: int = field(default=0, compare=False, repr=False)
    content_revision: int = field(default=0, compare=False, repr=False)
    covered_user_request: InternalMessage | None = field(default=None, compare=False, repr=False)
    late_cancelled_result_ids: frozenset[int] = field(default_factory=frozenset, compare=False, repr=False)

    def as_message(self) -> InternalMessage | None:
        """将持久化摘要还原为携带原始用户请求与任务快照的模型消息。"""
        if not self.content or self.message_id is None:
            return None
        stored = StoredConversationSummary.model_validate_json(self.content)
        message = InternalMessage(
            role=MessageRole.USER,
            content=stored.user_message,
            conversation_summary=InternalConversationSummary(
                through_message_id=self.message_id,
                content=stored.conversation_summary,
                covered_user_message_id=stored.covered_user_message_id,
            ),
            current_session_todo=stored.current_session_todo,
            current_terminal_watch=stored.current_terminal_watch,
            message_references=load_message_references(stored.message_references),
        )
        if self.covered_user_request is not None:
            message.environment_prompt = self.covered_user_request.environment_prompt
            message.guidance_prompt = self.covered_user_request.guidance_prompt
            message.execution_guidance = self.covered_user_request.execution_guidance
        return message


def serialize_message(message: InternalMessage) -> str:
    """提取模型可见内容并序列化单条总结输入。"""
    serializable_message = message.model_copy(update={"content": model_visible_message_content(message)})
    payload = serializable_message.model_dump(
        mode="json",
        exclude={
            "id",
            "attachments",
            "created_at",
            "assembled_attachment_part_count",
            "conversation_summary",
        },
        exclude_none=True,
    )
    if message.message_references:
        payload["message_references"] = message_references_for_model(message.message_references)
    if message.conversation_summary is not None:
        payload["user_message"] = payload.pop("content", None)
        payload["conversation_summary"] = message.conversation_summary.content
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def join_messages(messages: list[InternalMessage]) -> str:
    """组装多条消息的结构化总结输入。"""
    return json.dumps(
        {"message_chunks": [json.loads(serialize_message(message)) for message in messages]},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_context_summary_prompt(
    *,
    message_chunks: list[dict] | None = None,
    summary_fragments: list[dict] | None = None,
    existing_summary: str | None = None,
) -> str:
    """分别组织历史片段、摘要片段及已有摘要。"""
    payload: dict[str, object] = {
        "instructions": CONTEXT_SUMMARY_PROMPT,
        "conversation_summary": existing_summary,
    }
    if message_chunks is not None:
        payload["message_chunks"] = message_chunks
    if summary_fragments is not None:
        payload["summary_fragments"] = summary_fragments
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_context_summary_compress_prompt(summary: str) -> str:
    """组装已有摘要的再次压缩输入。"""
    return json.dumps(
        {
            "instructions": CONTEXT_SUMMARY_COMPRESS_PROMPT,
            "conversation_summary": summary,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def estimate_summary_tokens(
    content: str | None,
    *,
    model_id: str | None = None,
    protocol: str | None = None,
) -> int:
    """估算还原后摘要消息的 Token 用量。"""
    if not content:
        return 0
    message = ContextSummaryState(content=content, message_id=0).as_message()
    return estimate_tokens(
        context_messages.message_token_text(message),
        model_id=model_id,
        protocol=protocol,
    )


def select_summary_segment(
    messages: list[InternalMessage],
    target_tokens: int,
) -> list[InternalMessage]:
    """按预算选取以用户轮次边界结束的历史前缀。"""
    if len(messages) < 2:
        return []

    running_tokens = 0
    preferred_end = 0
    safe_ends: list[int] = []
    for index, message in enumerate(messages):
        running_tokens += estimate_tokens(serialize_message(message))
        next_message = messages[index + 1] if index + 1 < len(messages) else None
        if message.id is not None and next_message is not None and next_message.role == MessageRole.USER:
            safe_ends.append(index + 1)
        if running_tokens <= target_tokens:
            preferred_end = index + 1

    eligible_ends = [end for end in safe_ends if end <= preferred_end]
    if eligible_ends:
        return messages[: eligible_ends[-1]]
    return []


def select_recent_rounds(
    messages: list[InternalMessage],
    round_count: int = 2,
) -> list[InternalMessage]:
    """提取指定数量最近用户轮次及其后续消息。"""
    if not messages or round_count <= 0:
        return []
    user_indices = [index for index, message in enumerate(messages) if message.role == MessageRole.USER]
    if not user_indices:
        return []
    start_index = user_indices[-min(round_count, len(user_indices))]
    return messages[start_index:]


def calc_token_usage(
    *,
    messages: list[InternalMessage],
    summary_content: str | None,
    current_message: str,
    reserved_tokens: int,
    tools: list[dict] | None,
    context_window_k: int,
    max_tokens: int,
    safety_margin_tokens: int,
    history_tokens_override: int | None = None,
    history_message_count_override: int | None = None,
    model_id: str | None = None,
    protocol: str | None = None,
) -> dict[str, int]:
    """汇总摘要、历史、当前输入与工具的用量及可用输入预算。"""
    summary_tokens = estimate_summary_tokens(
        summary_content,
        model_id=model_id,
        protocol=protocol,
    )
    history_tokens = (
        history_tokens_override
        if history_tokens_override is not None
        else sum(
            estimate_tokens(
                serialize_message(message),
                model_id=model_id,
                protocol=protocol,
            )
            for message in messages
        )
    )
    tools_tokens = (
        estimate_tokens(
            json.dumps(tools, ensure_ascii=False),
            model_id=model_id,
            protocol=protocol,
        )
        if tools
        else 0
    )
    context_window_tokens = context_window_k * CONTEXT_WINDOW_TOKENS_PER_K
    output_tokens = max(max_tokens, 0)
    safety_tokens = max(safety_margin_tokens, 0)
    input_budget = max(1, context_window_tokens - output_tokens - safety_tokens)
    current_message_tokens = estimate_tokens(
        current_message,
        model_id=model_id,
        protocol=protocol,
    )
    required_tokens = reserved_tokens + summary_tokens + history_tokens + current_message_tokens + tools_tokens
    return {
        "summary_tokens": summary_tokens,
        "history_tokens": history_tokens,
        "tools_tokens": tools_tokens,
        "context_window_tokens": context_window_tokens,
        "output_tokens": output_tokens,
        "safety_tokens": safety_tokens,
        "input_budget": input_budget,
        "current_message_tokens": current_message_tokens,
        "required_tokens": required_tokens,
        "reserved_tokens": reserved_tokens,
        "history_message_count": history_message_count_override if history_message_count_override is not None else len(messages),
    }
