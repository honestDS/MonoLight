"""
负责 DeepSeek Responses 结果的元数据、用量、结束原因与错误整理。
"""

import json
from copy import deepcopy
from typing import Any

from app.core.constants import ERR_LLM_API_RESPONSE_ERROR, ERR_LLM_API_RESPONSE_ERROR_WITH_STATUS
from app.core.exceptions import LLMContextLengthException, LLMException
from app.core.utils.llm_request_policy import build_upstream_rejection


class DeepSeekResponsesResult:
    @classmethod
    def _responses_message_provider_metadata(
        cls,
        output: Any,
        *,
        reasoning_done_items: list[tuple[Any, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        # 按输出索引合并最终输出和思考完成条目，构造消息元数据。
        reasoning_items_by_index: dict[int, dict[str, Any]] = {}
        fallback_items: list[dict[str, Any]] = []
        if isinstance(output, list):
            for index, item in enumerate(output):
                if isinstance(item, dict) and item.get("type") == "reasoning":
                    reasoning_items_by_index[index] = deepcopy(item)
        for index, item in reasoning_done_items or []:
            if isinstance(index, int) and not isinstance(index, bool):
                reasoning_items_by_index.setdefault(index, deepcopy(item))
            else:
                fallback_items.append(deepcopy(item))

        reasoning_items = [reasoning_items_by_index[index] for index in sorted(reasoning_items_by_index)]
        reasoning_items.extend(fallback_items)
        return {"protocol": cls._PROTOCOL, "output": reasoning_items}

    @classmethod
    def _tool_call_provider_metadata(cls, item: dict[str, Any]) -> dict[str, Any] | None:
        # 复制工具条目中供后续回传的附加字段。
        metadata = {key: deepcopy(value) for key, value in item.items() if key not in {"call_id", "name", "arguments"}}
        if not metadata:
            return None
        return {"protocol": cls._PROTOCOL, "item": metadata}

    @classmethod
    def _responses_provider_metadata(cls, response: dict[str, Any]) -> dict[str, Any]:
        # 复制统一字段以外的响应附加信息。
        metadata = {key: deepcopy(value) for key, value in response.items() if key not in {"output", "model", "usage", "status", "incomplete_details", "error"}}
        return {"protocol": cls._PROTOCOL, "response": metadata}

    @classmethod
    def _responses_finish(
        cls,
        response: dict[str, Any],
        *,
        has_tool_calls: bool = False,
        has_refusal: bool = False,
    ) -> tuple[str | None, dict[str, Any] | None]:
        # 结合响应状态、工具调用和拒绝内容确定结束原因并保留细节。
        status = response.get("status")
        incomplete_details = response.get("incomplete_details")
        if status == "completed":
            output = response.get("output")
            if isinstance(output, list):
                has_tool_calls = has_tool_calls or any(isinstance(item, dict) and item.get("type") == "function_call" for item in output)
                has_refusal = has_refusal or any(isinstance(part, dict) and part.get("type") == "refusal" and bool(part.get("refusal")) for item in output if isinstance(item, dict) and item.get("type") == "message" for part in item.get("content") or [])
            finish_reason = "tool_calls" if has_tool_calls else "refusal" if has_refusal else "stop"
        elif status == "incomplete":
            reason = incomplete_details.get("reason") if isinstance(incomplete_details, dict) else incomplete_details
            normalized_reason = str(reason or "incomplete").strip().lower()
            if normalized_reason == "max_output_tokens" or "max_output" in normalized_reason:
                finish_reason = "length"
            elif "content_filter" in normalized_reason or "safety" in normalized_reason:
                finish_reason = "content_filter"
            else:
                finish_reason = "incomplete"
        else:
            finish_reason = None
        details: dict[str, Any] = {}
        if status is not None:
            details["status"] = status
        if incomplete_details is not None:
            details["incomplete_details"] = deepcopy(incomplete_details)
        return finish_reason, details or None

    @classmethod
    def _normalize_responses_usage(cls, usage: Any) -> dict[str, Any]:
        # 转换输入、输出和缓存 Token 到统一计数，并按可用值补充总量。
        normalized = deepcopy(usage) if isinstance(usage, dict) else {}
        input_details = normalized.get("input_tokens_details")
        prompt_tokens = cls._nonnegative_token_count(normalized.get("input_tokens"))
        completion_tokens = cls._nonnegative_token_count(normalized.get("output_tokens"))
        total_tokens = cls._nonnegative_token_count(normalized.get("total_tokens"))
        if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens
        cached_tokens = input_details.get("cached_tokens") if isinstance(input_details, dict) else None
        normalized.update(
            {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": cls._nonnegative_token_count(total_tokens),
                "cached_tokens": cls._nonnegative_token_count(cached_tokens),
            }
        )
        return normalized

    @staticmethod
    def _nonnegative_token_count(value: Any) -> int | None:
        # 提取非布尔的非负整数计数。
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None

    @classmethod
    def _parse_arguments(cls, raw_arguments: Any) -> dict[str, Any]:
        # 解析工具参数 JSON 对象，无有效对象时返回空字典。
        if isinstance(raw_arguments, dict):
            return raw_arguments
        if isinstance(raw_arguments, str) and raw_arguments.strip():
            try:
                parsed = json.loads(raw_arguments)
            except (TypeError, ValueError):
                return {}
            return parsed if isinstance(parsed, dict) else {}
        return {}

    @classmethod
    def _raise_response_error_if_needed(cls, response: dict[str, Any]) -> None:
        # 在响应失败或含错误时转交协议错误处理。
        if response.get("status") == "failed" or response.get("error") is not None:
            cls._raise_provider_error(response, status=None)

    @classmethod
    def _raise_http_error(cls, provider_error: Any, *, status: int | None) -> None:
        # 将 HTTP 错误交给协议错误转换。
        cls._raise_provider_error(provider_error, status=status)

    @classmethod
    def _raise_provider_error(cls, provider_error: Any, *, status: int | None) -> None:
        # 优先识别公共拒绝及上下文超限，否则抛出普通模型异常。
        rejection = build_upstream_rejection(status=status, detail=provider_error)
        if rejection is not None:
            raise rejection
        error = cls._extract_provider_error(provider_error)
        code = error.get("code")
        if isinstance(code, str) and code.strip().lower() == cls._CONTEXT_LENGTH_ERROR_CODE:
            kwargs: dict[str, Any] = {"detail": provider_error}
            if status is not None:
                kwargs["status"] = status
            provider_message = error.get("message")
            raise LLMContextLengthException(
                provider_message=provider_message if isinstance(provider_message, str) else None,
                **kwargs,
            )
        if status is not None:
            raise LLMException(ERR_LLM_API_RESPONSE_ERROR_WITH_STATUS, status=status, detail=provider_error)
        raise LLMException(ERR_LLM_API_RESPONSE_ERROR, detail=provider_error)

    @classmethod
    def _extract_provider_error(cls, provider_error: Any) -> dict[str, Any]:
        # 从响应嵌套结构或 JSON 文本提取错误对象。
        payload = provider_error
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (TypeError, ValueError):
                return {}
        if not isinstance(payload, dict):
            return {}
        response = payload.get("response")
        if isinstance(response, dict) and isinstance(response.get("error"), dict):
            return response["error"]
        error = payload.get("error")
        if isinstance(error, dict):
            return error
        return payload if isinstance(payload.get("code"), str) else {}

    @staticmethod
    def _stringify(value: Any) -> str:
        # 将值转换为紧凑 JSON 文本，序列化失败时使用字符串表示。
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
        except (TypeError, ValueError):
            return str(value)
