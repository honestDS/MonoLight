"""
构建会话缓存标识及内部任务的模型生成参数，按记忆预检、会话标题和上下文总结的用途应用采样、输出及思考配置。
"""

import hashlib
import json
from typing import Any

from app.core.constants import (
    CONTEXT_SUMMARY_TOP_P,
    DEFAULT_CHAT_MAX_TOKENS,
    MEMORY_RECALL_PRECHECK_TEMPERATURE,
    MEMORY_RECALL_PRECHECK_TOP_P,
    SESSION_TITLE_TOP_P,
)
from app.models.channel import get_model_tool_call_placeholder


def build_session_cache_key(*, uid: str, session_id: str, subagent_id: str | None = None) -> str:
    """依据用户、会话及可选子代理身份生成缓存分组标识。"""
    identities = [uid, session_id]
    if subagent_id is not None:
        identities.append(subagent_id)
    serialized = json.dumps(identities, ensure_ascii=False, separators=(",", ":"))
    encoded = serialized.encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def clean_generation_params(
    params: dict[str, Any],
    *,
    model_entry: dict[str, Any] | None,
    protocol: str,
) -> dict[str, Any]:
    """清理内部任务生成参数；思考等级由具体任务策略控制。"""
    cleaned = {key: value for key, value in params.items() if value is not None and key != "reasoning_effort"}
    normalized_protocol = protocol.strip().lower()
    if normalized_protocol == "openai" and get_model_tool_call_placeholder(model_entry or {}):
        cleaned["tool_call_placeholder"] = True
    configured_reasoning = (model_entry or {}).get("reasoning_effort")

    if configured_reasoning is not None and normalized_protocol in {"openai", "openai_responses"}:
        cleaned.pop("temperature", None)
        cleaned.pop("top_p", None)

    return cleaned


def build_internal_task_generation_params(
    *,
    model_entry: dict[str, Any] | None,
    protocol: str,
    temperature: float | None,
    top_p: float | None,
    max_tokens: int,
) -> dict[str, Any]:
    """构造内部 LLM 任务参数，不继承或指定思考等级。"""
    params = clean_generation_params(
        {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        },
        model_entry=model_entry,
        protocol=protocol,
    )
    configured_max_tokens = (model_entry or {}).get("max_tokens")
    if isinstance(configured_max_tokens, int) and not isinstance(configured_max_tokens, bool) and configured_max_tokens > 0:
        params["max_tokens"] = min(params["max_tokens"], configured_max_tokens)
    return params


def _build_model_generation_params(
    *,
    model_entry: dict[str, Any] | None,
    protocol: str,
    temperature: float | None,
    top_p: float | None,
) -> dict[str, Any]:
    """结合任务采样参数与模型输出、思考配置组装生成参数。"""
    configured_max_tokens = (model_entry or {}).get("max_tokens")
    params = clean_generation_params(
        {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": DEFAULT_CHAT_MAX_TOKENS if configured_max_tokens is None else configured_max_tokens,
        },
        model_entry=model_entry,
        protocol=protocol,
    )
    configured_reasoning = (model_entry or {}).get("reasoning_effort")
    if configured_reasoning is not None:
        params["reasoning_effort"] = configured_reasoning
    return params


def build_memory_recall_precheck_generation_params(
    *,
    model_entry: dict[str, Any] | None,
    protocol: str,
) -> dict[str, Any]:
    """为记忆召回预检应用固定采样策略及模型生成配置。"""
    return _build_model_generation_params(
        model_entry=model_entry,
        protocol=protocol,
        temperature=MEMORY_RECALL_PRECHECK_TEMPERATURE,
        top_p=MEMORY_RECALL_PRECHECK_TOP_P,
    )


def build_session_title_generation_params(
    *,
    model_entry: dict[str, Any] | None,
    protocol: str,
) -> dict[str, Any]:
    """为会话标题生成应用专用采样策略及模型生成配置。"""
    return _build_model_generation_params(
        model_entry=model_entry,
        protocol=protocol,
        temperature=(model_entry or {}).get("temperature"),
        top_p=SESSION_TITLE_TOP_P,
    )


def build_context_summary_generation_params(
    *,
    model_entry: dict[str, Any] | None,
    protocol: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    """按总结输出预算和采样策略构建参数，并接入模型思考配置。"""
    params = build_internal_task_generation_params(
        model_entry=model_entry,
        protocol=protocol,
        temperature=(model_entry or {}).get("temperature"),
        top_p=CONTEXT_SUMMARY_TOP_P,
        max_tokens=max_output_tokens,
    )
    configured_reasoning = (model_entry or {}).get("reasoning_effort")
    if configured_reasoning is not None:
        params["reasoning_effort"] = configured_reasoning
    return params


__all__ = [
    "build_context_summary_generation_params",
    "build_internal_task_generation_params",
    "build_memory_recall_precheck_generation_params",
    "build_session_cache_key",
    "build_session_title_generation_params",
    "clean_generation_params",
]
