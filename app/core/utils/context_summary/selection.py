"""
按 Profile 的总结渠道规则选择模型，并冻结生成参数、连接设置与可用输入预算。
"""

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.channel.router import select_channel
from app.core.constants import CONTEXT_WINDOW_TOKENS_PER_K
from app.core.utils.dispatcher.helpers import resolve_chat_params
from app.core.utils.http_proxy import get_channel_http_proxy
from app.core.utils.llm_request_params import build_context_summary_generation_params
from app.core.utils.model_request_headers import get_model_custom_headers
from app.models.channel import ChannelConfig, ModelUsage, resolve_model_protocol


@dataclass(frozen=True)
class ContextSummaryModelSnapshot:
    channel_id: int
    channel_name: str
    model_id: str
    protocol: str
    base_url: str | None
    api_key: str
    priority: int
    context_window_tokens: int
    max_output_tokens: int
    temperature: float | None
    top_p: float | None
    safety_margin_tokens: int
    input_budget_tokens: int
    reasoning_effort: str | None = None
    http_proxy: str | None = None
    custom_headers: dict[str, str] | None = None
    channel_usage_key: str | None = None

    def accepts_prompt_tokens(self, prompt_tokens: int) -> bool:
        """判断总结输入用量是否符合当前模型预算。"""
        return prompt_tokens <= self.input_budget_tokens


async def select_context_summary_model(
    db: AsyncSession,
    *,
    profile_id: int,
    channel_config: ChannelConfig,
    safety_margin_tokens: int,
    excluded_priorities: set[int] | None = None,
    call_context: str = "context_summary",
) -> ContextSummaryModelSnapshot | None:
    """选择可用总结渠道并生成携带请求参数与输入预算的模型快照。"""
    selection = await select_channel(
        db,
        channel_config,
        ModelUsage.CHAT.value,
        call_context=call_context,
        excluded_priorities=excluded_priorities,
        cursor_key=f"{profile_id}:{ModelUsage.CHAT.value}:CONTEXT_SUMMARY",
    )
    if selection is None:
        return None

    channel, model_entry, rule = selection
    chat_params = resolve_chat_params(model_entry, channel_config)
    protocol = resolve_model_protocol(model_entry)
    context_window_tokens = chat_params["context_window_k"] * CONTEXT_WINDOW_TOKENS_PER_K
    generation_params = build_context_summary_generation_params(
        model_entry=model_entry,
        protocol=protocol,
        max_output_tokens=chat_params["max_tokens"],
    )
    max_output_tokens = generation_params["max_tokens"]
    normalized_safety_margin = max(safety_margin_tokens, 0)

    return ContextSummaryModelSnapshot(
        channel_id=channel.id,
        channel_name=channel.name,
        model_id=model_entry["model_id"],
        protocol=protocol,
        base_url=channel.base_url,
        api_key=channel.get_decrypted_api_key(),
        priority=rule.priority,
        context_window_tokens=context_window_tokens,
        max_output_tokens=max_output_tokens,
        temperature=generation_params.get("temperature"),
        top_p=generation_params.get("top_p"),
        reasoning_effort=generation_params.get("reasoning_effort"),
        safety_margin_tokens=normalized_safety_margin,
        input_budget_tokens=context_window_tokens - max_output_tokens - normalized_safety_margin,
        http_proxy=get_channel_http_proxy(channel),
        custom_headers=get_model_custom_headers(model_entry),
        channel_usage_key=channel.usage_key,
    )
