"""
封装总结模型的输入计量、固定配置调用与用量登记，并检查生成结果的输出预算。
"""

from app.core.provider_usage import ProviderUsageSource, record_provider_response_usage
from app.core.utils.context_summary.common import ContextSummaryOutputBudgetError
from app.core.utils.context_summary.selection import ContextSummaryModelSnapshot
from app.core.utils.tokenizer import estimate_tokens
from app.models.message import InternalMessage, MessageRole
from app.models.provider_usage import ProviderUsageType
from app.providers.llm.client import LLMClient, estimate_request_context_tokens

CONTEXT_SUMMARY_LLM_TIMEOUT_SECONDS = 600.0


def estimate_context_summary_prompt_tokens(
    model: ContextSummaryModelSnapshot,
    prompt: str,
) -> int:
    """按所选模型协议估算总结请求输入用量。"""
    return estimate_request_context_tokens(
        [InternalMessage(role=MessageRole.USER, content=prompt)],
        None,
        model_id=model.model_id,
        protocol=model.protocol,
    )


def estimate_context_summary_text_tokens(
    model: ContextSummaryModelSnapshot,
    text: str,
) -> int:
    """按所选模型编码估算文本用量。"""
    return estimate_tokens(
        text,
        model_id=model.model_id,
        protocol=model.protocol,
    )


async def call_context_summary_model(
    *,
    model: ContextSummaryModelSnapshot,
    prompt: str,
) -> str | None:
    """使用选定配置请求摘要、登记渠道用量并校验输出完整性。"""
    generation_params = {
        "max_tokens": model.max_output_tokens,
        **({"temperature": model.temperature} if model.temperature is not None else {}),
        **({"top_p": model.top_p} if model.top_p is not None else {}),
        **({"reasoning_effort": model.reasoning_effort} if model.reasoning_effort is not None else {}),
    }
    response = await LLMClient.generate(
        api_key=model.api_key,
        base_url=model.base_url,
        model_id=model.model_id,
        messages=[InternalMessage(role=MessageRole.USER, content=prompt)],
        **generation_params,
        protocol=model.protocol,
        timeout=CONTEXT_SUMMARY_LLM_TIMEOUT_SECONDS,
        http_proxy=model.http_proxy,
        custom_headers=model.custom_headers,
    )
    await record_provider_response_usage(
        response,
        usage_type=ProviderUsageType.CONTEXT_SUMMARY,
        source=ProviderUsageSource(
            channel_id=model.channel_id,
            channel_key=model.channel_usage_key,
            channel_name=model.channel_name,
            model_id=model.model_id,
            protocol=model.protocol,
        ),
    )
    finish_reason = response.finish_reason
    if finish_reason == "length":
        raise ContextSummaryOutputBudgetError()

    completion_tokens = (response.usage or {}).get("completion_tokens")
    if finish_reason in {None, "incomplete"} and model.max_output_tokens > 0 and isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool) and completion_tokens >= model.max_output_tokens:
        raise ContextSummaryOutputBudgetError()

    summary = (response.message.content or "").strip()
    return summary or None
