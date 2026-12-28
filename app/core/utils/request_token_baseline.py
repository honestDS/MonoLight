"""
校验上游请求身份与 Token 用量，将渠道及上下文版本匹配的输入量作为参考，并整理会话累计用量和缓存命中统计。
"""

from typing import Any

from app.core.constants import ERR_PROVIDER_REQUEST_ID_INVALID
from app.core.i18n import t

PROVIDER_REQUEST_ID_METADATA_KEY = "_provider_request_id"
PROVIDER_INPUT_TOKENS_METADATA_KEY = "_provider_input_tokens"
PROVIDER_CACHED_TOKENS_METADATA_KEY = "_provider_cached_tokens"
PROVIDER_OUTPUT_TOKENS_METADATA_KEY = "_provider_output_tokens"
REQUEST_PURPOSE_METADATA_KEY = "request_purpose"
MAIN_DIALOGUE_REQUEST_PURPOSE = "main_dialogue"


def _is_non_negative_int(value: Any) -> bool:
    """判断数值是否为零或正整数。"""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_positive_int(value: Any) -> bool:
    """判断数值是否为正整数。"""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def extract_confirmed_provider_input_tokens(
    metadata: Any,
    *,
    channel_id: int,
    model_id: str,
    protocol: str,
    context_summary_revision: int,
    context_content_revision: int,
) -> int | None:
    """提取渠道、模型、协议和上下文版本均匹配的上游确认输入量。"""
    if not isinstance(metadata, dict) or metadata.get("input_tokens_source") != "provider":
        return None
    if not _is_positive_int(channel_id) or metadata.get("channel_id") != channel_id:
        return None
    if metadata.get("model_id") != model_id or metadata.get("protocol") != protocol:
        return None
    if metadata.get("context_summary_revision") != context_summary_revision or metadata.get("context_content_revision") != context_content_revision:
        return None
    input_tokens = metadata.get("input_tokens")
    return input_tokens if _is_positive_int(input_tokens) else None


def build_provider_request_usage_metadata(provider_request_id: str, provider_metrics: dict[str, Any]) -> dict[str, str | int]:
    """校验请求标识并组装输入、输出及缓存 Token 元数据。"""
    request_id = provider_request_id.strip() if isinstance(provider_request_id, str) else ""
    if not request_id or len(request_id) > 64:
        raise ValueError(t(ERR_PROVIDER_REQUEST_ID_INVALID))

    input_tokens = provider_metrics.get("input_tokens")
    if provider_metrics.get("input_tokens_source") != "provider" or not _is_positive_int(input_tokens):
        input_tokens = 0

    cached_tokens = provider_metrics.get("cached_tokens")
    cached_tokens = min(cached_tokens, input_tokens) if _is_non_negative_int(cached_tokens) and input_tokens > 0 else 0

    output_tokens = provider_metrics.get("output_tokens")
    output_tokens = output_tokens if _is_non_negative_int(output_tokens) else 0

    return {
        PROVIDER_REQUEST_ID_METADATA_KEY: request_id,
        PROVIDER_INPUT_TOKENS_METADATA_KEY: input_tokens,
        PROVIDER_CACHED_TOKENS_METADATA_KEY: cached_tokens,
        PROVIDER_OUTPUT_TOKENS_METADATA_KEY: output_tokens,
    }


def extract_provider_request_usage(metadata: Any) -> tuple[str, int, int, int] | None:
    """校验并提取已保存的请求标识及各类 Token 用量。"""
    if not isinstance(metadata, dict):
        return None

    request_id = metadata.get(PROVIDER_REQUEST_ID_METADATA_KEY)
    request_id = request_id.strip() if isinstance(request_id, str) else ""
    if not request_id or len(request_id) > 64:
        return None

    input_tokens = metadata.get(PROVIDER_INPUT_TOKENS_METADATA_KEY)
    cached_tokens = metadata.get(PROVIDER_CACHED_TOKENS_METADATA_KEY)
    output_tokens = metadata.get(PROVIDER_OUTPUT_TOKENS_METADATA_KEY)
    if not (_is_non_negative_int(input_tokens) and _is_non_negative_int(cached_tokens) and _is_non_negative_int(output_tokens)):
        return None
    if cached_tokens > input_tokens or (input_tokens == 0 and cached_tokens == 0 and output_tokens == 0):
        return None

    return request_id, input_tokens, cached_tokens, output_tokens


def extract_provider_token_metrics(usage: Any) -> dict[str, int | float]:
    """从上游用量中提取有效的输入、输出及缓存指标。"""
    if not isinstance(usage, dict):
        return {}

    metrics: dict[str, Any] = {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    cached_tokens = usage.get("cached_tokens")

    if _is_positive_int(prompt_tokens):
        metrics["input_tokens"] = prompt_tokens
        metrics["input_tokens_source"] = "provider"
        if _is_non_negative_int(cached_tokens):
            metrics["cache_hit_rate"] = min(cached_tokens, prompt_tokens) / prompt_tokens
    if _is_non_negative_int(completion_tokens):
        metrics["output_tokens"] = completion_tokens
    if _is_non_negative_int(cached_tokens):
        metrics["cached_tokens"] = cached_tokens
    return metrics


def extract_session_cache_token_totals(metadata: Any) -> tuple[int, int]:
    """读取符合输入与缓存关系的会话累计 Token 数。"""
    if not isinstance(metadata, dict):
        return 0, 0

    total_input_tokens = metadata.get("total_input_tokens")
    total_cached_tokens = metadata.get("total_cached_tokens")
    if _is_non_negative_int(total_input_tokens) and _is_non_negative_int(total_cached_tokens) and total_cached_tokens <= total_input_tokens:
        return total_input_tokens, total_cached_tokens

    return 0, 0


def merge_session_cache_token_totals(
    metadata: Any,
    *,
    total_input_tokens: Any = 0,
    total_cached_tokens: Any = 0,
) -> tuple[int, int]:
    """合并已保存与当前累计统计并返回各项较大值。"""
    persisted_input_tokens, persisted_cached_tokens = extract_session_cache_token_totals(metadata)
    if not (_is_non_negative_int(total_input_tokens) and _is_non_negative_int(total_cached_tokens) and total_cached_tokens <= total_input_tokens):
        total_input_tokens, total_cached_tokens = 0, 0

    return (
        max(persisted_input_tokens, total_input_tokens),
        max(persisted_cached_tokens, total_cached_tokens),
    )


def build_session_cache_metrics(
    total_input_tokens: Any,
    total_cached_tokens: Any,
) -> dict[str, int | float | None]:
    """校验累计输入和缓存数并计算缓存命中率。"""
    if not (_is_non_negative_int(total_input_tokens) and _is_non_negative_int(total_cached_tokens) and total_cached_tokens <= total_input_tokens):
        total_input_tokens, total_cached_tokens = 0, 0

    return {
        "total_input_tokens": total_input_tokens,
        "total_cached_tokens": total_cached_tokens,
        "cache_hit_rate": total_cached_tokens / total_input_tokens if total_input_tokens > 0 else None,
    }


def accumulate_session_cache_metrics(
    provider_metrics: dict[str, Any],
    *,
    total_input_tokens: Any = 0,
    total_cached_tokens: Any = 0,
) -> tuple[int, int]:
    """累加本次上游确认用量并更新会话缓存统计。"""
    if not (_is_non_negative_int(total_input_tokens) and _is_non_negative_int(total_cached_tokens) and total_cached_tokens <= total_input_tokens):
        total_input_tokens, total_cached_tokens = 0, 0

    input_tokens = provider_metrics.get("input_tokens")
    if provider_metrics.get("input_tokens_source") == "provider" and _is_positive_int(input_tokens):
        cached_tokens = provider_metrics.get("cached_tokens")
        cached_tokens = cached_tokens if _is_non_negative_int(cached_tokens) else 0
        total_input_tokens += input_tokens
        total_cached_tokens += min(cached_tokens, input_tokens)

    provider_metrics.update(build_session_cache_metrics(total_input_tokens, total_cached_tokens))
    return total_input_tokens, total_cached_tokens


def extract_reusable_token_metrics(metadata: Any) -> dict[str, int | float]:
    """提取可继续使用的输出、缓存 Token 及命中率。"""
    if not isinstance(metadata, dict):
        return {}

    metrics: dict[str, int | float] = {}
    for field in ("output_tokens", "cached_tokens"):
        value = metadata.get(field)
        if _is_non_negative_int(value):
            metrics[field] = value

    cache_hit_rate = metadata.get("cache_hit_rate")
    if isinstance(cache_hit_rate, (int, float)) and not isinstance(cache_hit_rate, bool) and 0 <= cache_hit_rate <= 1:
        metrics["cache_hit_rate"] = cache_hit_rate
    return metrics


def extract_session_total_output_tokens(metadata: Any) -> int:
    """读取会话保存的有效累计输出 Token 数。"""
    if not isinstance(metadata, dict):
        return 0

    total_output_tokens = metadata.get("total_output_tokens")
    if _is_non_negative_int(total_output_tokens):
        return total_output_tokens
    return 0
