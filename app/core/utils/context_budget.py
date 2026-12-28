"""
估算模型请求的消息与工具 Token 占用，计算输入容量、输出预留和总结触发位置，并为调用流程提供预算判定。
"""

import json
from dataclasses import dataclass

from app.core.constants import (
    CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS,
    CONTEXT_WINDOW_TOKENS_PER_K,
    ERR_CHAT_CONTEXT_BUDGET_EXHAUSTED,
    ERR_VALUE_MUST_BE_BETWEEN,
)
from app.core.exceptions import ParameterException
from app.core.i18n import t
from app.core.utils.context_messages import message_token_text
from app.core.utils.tokenizer import estimate_tokens
from app.models.message import InternalMessage, MessageRole


@dataclass(frozen=True)
class ContextRequestBudget:
    context_window_tokens: int
    output_tokens: int
    tools_tokens: int
    safety_margin_tokens: int
    system_tokens: int
    total_input_budget: int
    non_system_budget: int


@dataclass(frozen=True)
class ContextRequestUsage:
    budget: ContextRequestBudget
    system_tokens: int
    non_system_tokens: int
    message_tokens: int
    required_input_tokens: int
    summary_trigger_tokens: int

    @property
    def exceeds_hard_window(self) -> bool:
        """判断请求输入是否超过预留输出和余量后的上下文容量。"""
        return self.required_input_tokens > self.budget.context_window_tokens - self.budget.output_tokens - self.budget.safety_margin_tokens

    @property
    def reaches_summary_threshold(self) -> bool:
        """判断当前输入量是否达到配置的总结触发位置。"""
        return self.required_input_tokens >= self.summary_trigger_tokens


def calculate_context_input_capacity_tokens(
    *,
    context_window_k: int,
    max_tokens: int,
    safety_margin_tokens: int = CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS,
) -> int:
    """从上下文容量中扣除输出预留与余量，计算输入可用 Token 数。"""
    context_window_tokens = max(1, context_window_k * CONTEXT_WINDOW_TOKENS_PER_K)
    return context_window_tokens - max(max_tokens, 0) - max(safety_margin_tokens, 0)


def calculate_context_summary_trigger_tokens(
    *,
    context_window_k: int,
    threshold_percent: int,
    max_tokens: int = 0,
    safety_margin_tokens: int = CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS,
) -> int:
    """Calculate the summary threshold with a safety margin and any explicit output reserve."""
    if not 1 <= threshold_percent <= 100:
        raise ValueError(
            t(
                ERR_VALUE_MUST_BE_BETWEEN,
                field="threshold_percent",
                minimum=1,
                maximum=100,
            )
        )
    input_capacity_tokens = calculate_context_input_capacity_tokens(
        context_window_k=context_window_k,
        max_tokens=max_tokens,
        safety_margin_tokens=safety_margin_tokens,
    )
    if input_capacity_tokens <= 0:
        raise ParameterException(message=ERR_CHAT_CONTEXT_BUDGET_EXHAUSTED)
    return max(1, input_capacity_tokens * threshold_percent // 100)


def ensure_configured_request_capacity_available(
    *,
    context_window_k: int,
    max_tokens: int,
    safety_margin_tokens: int = CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS,
) -> None:
    """核验配置在预留输出与余量后仍具有输入容量。"""
    if (
        calculate_context_input_capacity_tokens(
            context_window_k=context_window_k,
            max_tokens=max_tokens,
            safety_margin_tokens=safety_margin_tokens,
        )
        <= 0
    ):
        raise ParameterException(message=ERR_CHAT_CONTEXT_BUDGET_EXHAUSTED)


def count_message_tokens(
    messages: list[InternalMessage],
    *,
    model_id: str | None = None,
    protocol: str | None = None,
) -> tuple[int, int]:
    """按模型估算消息用量，并分别汇总系统消息与其余消息的 Token 数。"""
    system_tokens = 0
    non_system_tokens = 0
    for message in messages:
        token_count = estimate_tokens(
            message_token_text(message),
            model_id=model_id,
            protocol=protocol,
        )
        if message.role == MessageRole.SYSTEM:
            system_tokens += token_count
        else:
            non_system_tokens += token_count
    return system_tokens, non_system_tokens


def measure_context_request_usage(
    *,
    messages: list[InternalMessage],
    context_window_k: int,
    max_tokens: int,
    tools: list[dict] | None = None,
    safety_margin_tokens: int = CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS,
    threshold_percent: int = 100,
    additional_non_system_tokens: int = 0,
    model_id: str | None = None,
    protocol: str | None = None,
) -> ContextRequestUsage:
    """汇总消息、工具与额外输入的估算用量，并计算容量及总结触发判定所需信息。"""
    system_tokens, non_system_tokens = count_message_tokens(
        messages,
        model_id=model_id,
        protocol=protocol,
    )
    non_system_tokens += max(additional_non_system_tokens, 0)
    budget = build_context_request_budget(
        context_window_k=context_window_k,
        max_tokens=max_tokens,
        system_tokens=system_tokens,
        tools=tools,
        safety_margin_tokens=safety_margin_tokens,
        model_id=model_id,
        protocol=protocol,
    )
    message_tokens = system_tokens + non_system_tokens
    required_input_tokens = message_tokens + budget.tools_tokens
    return ContextRequestUsage(
        budget=budget,
        system_tokens=system_tokens,
        non_system_tokens=non_system_tokens,
        message_tokens=message_tokens,
        required_input_tokens=required_input_tokens,
        summary_trigger_tokens=calculate_context_summary_trigger_tokens(
            context_window_k=context_window_k,
            threshold_percent=threshold_percent,
            safety_margin_tokens=safety_margin_tokens,
        ),
    )


def build_context_request_budget(
    *,
    context_window_k: int,
    max_tokens: int,
    system_tokens: int = 0,
    tools: list[dict] | None = None,
    safety_margin_tokens: int = CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS,
    model_id: str | None = None,
    protocol: str | None = None,
) -> ContextRequestBudget:
    """预留输出、工具、余量与系统消息占用，构建请求输入预算。"""
    context_window_tokens = max(1, context_window_k * CONTEXT_WINDOW_TOKENS_PER_K)
    output_tokens = max(max_tokens, 0)
    tools_tokens = (
        estimate_tokens(
            json.dumps(tools, ensure_ascii=False),
            model_id=model_id,
            protocol=protocol,
        )
        if tools
        else 0
    )
    safety_tokens = max(safety_margin_tokens, 0)
    normalized_system_tokens = max(system_tokens, 0)
    total_input_budget = context_window_tokens - output_tokens - tools_tokens - safety_tokens
    non_system_budget = total_input_budget - normalized_system_tokens
    return ContextRequestBudget(
        context_window_tokens=context_window_tokens,
        output_tokens=output_tokens,
        tools_tokens=tools_tokens,
        safety_margin_tokens=safety_tokens,
        system_tokens=normalized_system_tokens,
        total_input_budget=total_input_budget,
        non_system_budget=non_system_budget,
    )
