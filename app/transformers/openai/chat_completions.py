"""OpenAI Chat Completions 转换器。

负责 OpenAI Chat Completions 请求和响应与内部消息之间的转换，处理多模态输入、工具与思考元数据，并规范化流事件。
网络共用能力由协议基类负责。
"""

import json
from collections.abc import AsyncGenerator
from typing import (
    Any,
)

from app.core.constants import (
    ERR_LLM_EMPTY_RESPONSE,
    TOOL_CALL_PLACEHOLDER,
)
from app.core.exceptions import LLMContextLengthException, LLMException
from app.core.i18n import t
from app.core.log import get_logger
from app.core.utils.model_request_headers import build_model_request_headers
from app.models.message import (
    AudioPart,
    FilePart,
    ImagePart,
    InternalMessage,
    InternalResponse,
    InternalToolCall,
    MessageRole,
    TextPart,
    build_provider_source,
)

from .base import BaseOpenAITransformer

logger = get_logger(__name__)


class OpenAIChatCompletionsTransformer(BaseOpenAITransformer):
    _PROTOCOL_METADATA = "openai_chat_completions"
    _CONTEXT_LENGTH_ERROR_CODE = "context_length_exceeded"

    @classmethod
    def _extract_provider_error(cls, provider_error: Any) -> dict[str, Any]:
        # 从上游错误对象或 JSON 文本中提取错误详情。
        payload = cls._decode_json_payload(provider_error)
        if not isinstance(payload, dict):
            return {}
        error = payload.get("error")
        return error if isinstance(error, dict) else payload

    @classmethod
    def _build_provider_exception(
        cls,
        provider_error: Any,
        *,
        message: str,
        status: int | None,
    ) -> LLMException:
        # 识别上下文超限并构造专用异常，其余错误复用基类异常。
        error = cls._extract_provider_error(provider_error)
        code = error.get("code")
        if isinstance(code, str) and code.strip().lower() == cls._CONTEXT_LENGTH_ERROR_CODE:
            provider_message = error.get("message")
            kwargs: dict[str, Any] = {"detail": provider_error}
            if status is not None:
                kwargs["status"] = status
            return LLMContextLengthException(
                provider_message=provider_message if isinstance(provider_message, str) else None,
                **kwargs,
            )
        return super()._build_provider_exception(
            provider_error,
            message=message,
            status=status,
        )

    @classmethod
    def _normalize_usage(cls, usage: Any) -> dict[str, Any]:
        # 规范化输入、输出、总量和缓存 Token 计数，并保留其他用量字段。
        normalized = dict(usage) if isinstance(usage, dict) else {}
        prompt_details = normalized.get("prompt_tokens_details")
        cached_tokens = prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
        normalized.update(
            {
                "prompt_tokens": cls._nonnegative_token_count(normalized.get("prompt_tokens")),
                "completion_tokens": cls._nonnegative_token_count(normalized.get("completion_tokens")),
                "total_tokens": cls._nonnegative_token_count(normalized.get("total_tokens")),
                "cached_tokens": cls._nonnegative_token_count(cached_tokens),
            }
        )
        return normalized

    @staticmethod
    def _reasoning_content(message: dict[str, Any]) -> str | None:
        # 从标准及备用字段中提取思考文本。
        reasoning_content = message.get("reasoning_content")
        if isinstance(reasoning_content, str):
            return reasoning_content
        reasoning = message.get("reasoning")
        return reasoning if isinstance(reasoning, str) else None

    @classmethod
    def _tool_call_provider_metadata(cls, tool_call: dict[str, Any]) -> dict[str, Any] | None:
        # 保留工具调用及函数的附加协议字段。
        metadata = {key: value for key, value in tool_call.items() if key not in {"id", "function"}}
        function = tool_call.get("function")
        if isinstance(function, dict):
            function_metadata = {key: value for key, value in function.items() if key not in {"name", "arguments"}}
            if function_metadata:
                metadata["function"] = function_metadata
        if not metadata:
            return None
        return {"protocol": cls._PROTOCOL_METADATA, "tool_call": metadata}

    @classmethod
    def _message_provider_metadata(
        cls,
        choice: dict[str, Any],
        message: dict[str, Any],
    ) -> dict[str, Any]:
        # 构造候选项与消息的附加协议元数据。
        return {
            "protocol": cls._PROTOCOL_METADATA,
            "choice": {key: value for key, value in choice.items() if key not in {"message", "finish_reason"}},
            "message": {key: value for key, value in message.items() if key not in {"content", "refusal", "tool_calls"}},
        }

    @classmethod
    def _response_provider_metadata(
        cls,
        provider_response: dict[str, Any],
        choice: dict[str, Any],
        message: dict[str, Any],
    ) -> dict[str, Any]:
        # 组合响应、候选项和消息的附加协议信息。
        message_metadata = cls._message_provider_metadata(choice, message)
        return {
            "protocol": cls._PROTOCOL_METADATA,
            "response": {key: value for key, value in provider_response.items() if key not in {"choices", "model", "usage"}},
            "choice": message_metadata["choice"],
            "message": message_metadata["message"],
        }

    @classmethod
    def build_input_token_payload(
        cls,
        *,
        model_id: str | None,
        messages: list[InternalMessage],
        tools: list[dict[str, Any]] | None,
        channel_id: int | None = None,
    ) -> dict[str, Any]:
        # 构造本地估算使用的消息与工具载荷。
        payload: dict[str, Any] = {"messages": cls.to_provider(messages, model_id=model_id, channel_id=channel_id)}
        if tools:
            payload["tools"] = tools
        return payload

    @classmethod
    def _request_payload(
        cls,
        *,
        model_id: str,
        channel_id: int | None = None,
        messages: list[InternalMessage],
        stream: bool,
        temperature: float | None,
        max_tokens: int,
        tools: list[dict[str, Any]] | None,
        tool_choice: str,
        top_p: Any,
        tool_call_placeholder: bool = False,
        reasoning_effort: Any = None,
        cache_key: str | None = None,
    ) -> dict[str, Any]:
        # 组装对话输入、流选项、采样、工具、思考等级及缓存键。
        payload = {
            "model": model_id,
            "messages": cls.to_provider(
                messages,
                model_id=model_id,
                channel_id=channel_id,
                tool_call_placeholder=tool_call_placeholder,
            ),
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if temperature is not None:
            payload["temperature"] = temperature
        if tools:
            payload["tools"] = tools
        payload["tool_choice"] = tool_choice if tools else "none"
        if max_tokens > 0:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if cache_key:
            payload["prompt_cache_key"] = cache_key
        return payload

    async def generate(
        self,
        api_key: str,
        base_url: str,
        model_id: str,
        messages: list[InternalMessage],
        temperature: float | None = None,
        max_tokens: int = 0,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        timeout: float = 60.0,
        http_proxy: str | None = None,
        custom_headers: dict[str, str] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        # 返回原始响应字典，由 Dispatcher 或 BaseTransformer 处理最终封装

        headers = build_model_request_headers(api_key, custom_headers)
        request_messages = await self._materialize_audio_messages(messages)
        payload = self._request_payload(
            model_id=model_id,
            channel_id=kwargs.get("channel_id"),
            messages=request_messages,
            stream=False,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            top_p=kwargs.get("top_p"),
            tool_call_placeholder=kwargs.get("tool_call_placeholder") is True,
            reasoning_effort=kwargs.get("reasoning_effort"),
            cache_key=kwargs.get("cache_key"),
        )

        url = f"{base_url.rstrip('/')}/chat/completions"
        parsed = await self._post_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout=timeout,
            http_proxy=http_proxy,
            model_id=model_id,
            base_url=base_url,
        )
        if parsed.get("error"):
            self._raise_provider_error(parsed)
        parsed["usage"] = self._normalize_usage(parsed.get("usage"))
        return parsed

    async def generate_stream(
        self,
        api_key: str,
        base_url: str,
        model_id: str,
        messages: list[InternalMessage],
        temperature: float | None = None,
        max_tokens: int = 0,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        timeout: float = 60.0,
        http_proxy: str | None = None,
        custom_headers: dict[str, str] | None = None,
        **kwargs,
    ) -> AsyncGenerator[dict[str, Any]]:
        # 读取音频内容，构造请求并逐项返回规范化流片段。
        headers = build_model_request_headers(api_key, custom_headers)
        request_messages = await self._materialize_audio_messages(messages)
        payload = self._request_payload(
            model_id=model_id,
            channel_id=kwargs.get("channel_id"),
            messages=request_messages,
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            top_p=kwargs.get("top_p"),
            tool_call_placeholder=kwargs.get("tool_call_placeholder") is True,
            reasoning_effort=kwargs.get("reasoning_effort"),
            cache_key=kwargs.get("cache_key"),
        )

        url = f"{base_url.rstrip('/')}/chat/completions"
        async for parsed in self._stream_sse_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout=timeout,
            http_proxy=http_proxy,
            model_id=model_id,
            base_url=base_url,
            normalize_event=self._normalize_stream_event,
        ):
            yield parsed

    @classmethod
    def _normalize_stream_event(cls, event: Any) -> tuple[dict[str, Any] | None, bool]:
        # 处理上游错误，规范化用量和思考字段，并返回是否有有效输出。
        if not isinstance(event, dict):
            return None, False

        parsed = dict(event)
        if parsed.get("error"):
            cls._raise_provider_error(parsed)
        if "usage" in parsed:
            parsed["usage"] = cls._normalize_usage(parsed.get("usage"))
        choices = parsed.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            delta = choice.get("delta")
            if isinstance(delta, dict):
                reasoning_content = cls._reasoning_content(delta)
                if reasoning_content is not None and not isinstance(delta.get("reasoning_content"), str):
                    normalized_delta = dict(delta)
                    normalized_delta["reasoning_content"] = reasoning_content
                    normalized_choice = dict(choice)
                    normalized_choice["delta"] = normalized_delta
                    normalized_choices = list(choices)
                    normalized_choices[0] = normalized_choice
                    parsed["choices"] = normalized_choices
        return parsed, cls._stream_chunk_has_payload(parsed)

    @classmethod
    def _stream_chunk_has_payload(cls, parsed: dict[str, Any]) -> bool:
        """判断流式数据块是否包含实质负载（非空文本、推理内容或工具调用）。

        用于重置覆盖首个有效输出及后续有效输出间隔的流响应超时：role-only 空块、
        usage-only 或 finish-only 块等不视为实质负载，不会重置超时截止时间。
        """
        try:
            delta = parsed["choices"][0].get("delta") or {}
        except (KeyError, IndexError, TypeError):
            return False
        if delta.get("content"):
            return True
        if delta.get("refusal"):
            return True
        if bool(cls._reasoning_content(delta)):
            return True
        if delta.get("tool_calls"):
            return True
        return False

    @classmethod
    def to_provider(cls, internal_messages: list[InternalMessage], **kwargs) -> list[dict[str, Any]]:
        # 按目标来源筛选协议状态，转换多模态消息与工具调用并处理占位正文。
        tool_call_placeholder = kwargs.get("tool_call_placeholder") is True
        source = build_provider_source(
            channel_id=kwargs.get("channel_id"),
            model_id=kwargs.get("model_id"),
            protocol="openai",
        )
        provider_msgs = []
        for original_msg in internal_messages:
            msg = original_msg.for_provider(source)
            if not tool_call_placeholder:
                msg.content = msg.content_without_tool_call_placeholder()
            if isinstance(msg.content, list):
                # 转换 InternalMessage content 列表 为 OpenAI 官方多模态格式
                content = []
                for part in msg.content:
                    if isinstance(part, TextPart) or getattr(part, "type", None) == "text":
                        content.append({"type": "text", "text": getattr(part, "text", "")})
                    elif isinstance(part, ImagePart) or getattr(part, "type", None) == "image_url":
                        content.append({"type": "image_url", "image_url": {"url": getattr(part, "image_url", {}).get("url", "")}})
                    elif isinstance(part, AudioPart) or getattr(part, "type", None) == "audio":
                        content.append(
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": getattr(part, "data", "") or "",
                                    "format": getattr(part, "format", ""),
                                },
                            }
                        )
                    elif isinstance(part, FilePart) or getattr(part, "type", None) == "file":
                        # OpenAI 当前不支持直接传递任意文件，转为文本描述给上下文
                        content.append({"type": "text", "text": f"[Attached File: {getattr(part, 'path', '')}]"})
                    else:
                        # 对于未知 part 尝试调用 model_dump 或回退保留
                        content.append(part.model_dump() if hasattr(part, "model_dump") else part)
                item = {"role": msg.role.value, "content": content}
            else:
                item = {"role": msg.role.value, "content": msg.content}

            if msg.role == MessageRole.ASSISTANT:
                reasoning_content = msg.reasoning_content
                if reasoning_content is None:
                    provider_metadata = msg.provider_metadata
                    if isinstance(provider_metadata, dict) and provider_metadata.get("protocol") == cls._PROTOCOL_METADATA:
                        metadata_message = provider_metadata.get("message")
                        if isinstance(metadata_message, dict):
                            reasoning_content = cls._reasoning_content(metadata_message)
                if isinstance(reasoning_content, str):
                    item["reasoning_content"] = reasoning_content
            if msg.tool_calls and msg.role == MessageRole.ASSISTANT and tool_call_placeholder and (msg.content is None or (isinstance(msg.content, str) and not msg.content.strip()) or (isinstance(msg.content, list) and not msg.content)):
                item["content"] = TOOL_CALL_PLACEHOLDER
            if msg.tool_calls:
                tool_calls = []
                for tool_call in msg.tool_calls:
                    provider_metadata = tool_call.provider_metadata or {}
                    raw_tool_call = provider_metadata.get("tool_call") if provider_metadata.get("protocol") == cls._PROTOCOL_METADATA else None
                    provider_tool_call = dict(raw_tool_call) if isinstance(raw_tool_call, dict) else {}
                    raw_function = provider_tool_call.get("function")
                    provider_function = dict(raw_function) if isinstance(raw_function, dict) else {}
                    provider_function.update(
                        {
                            "name": tool_call.name,
                            "arguments": json.dumps(tool_call.arguments),
                        }
                    )
                    provider_tool_call.update(
                        {
                            "id": tool_call.id,
                            "type": "function",
                            "function": provider_function,
                        }
                    )
                    tool_calls.append(provider_tool_call)
                item["tool_calls"] = tool_calls
            if msg.tool_call_id:
                item["tool_call_id"] = msg.tool_call_id
            if msg.role == MessageRole.ASSISTANT and not item.get("content") and not msg.tool_calls and "reasoning_content" not in item:
                continue
            provider_msgs.append(item)
        return provider_msgs

    @classmethod
    def from_provider(cls, provider_response: Any, *, tool_call_placeholder: bool = False) -> InternalMessage:
        # 从首个候选解析内部正文、思考、拒绝和工具调用，并保留协议附加信息。
        choices = provider_response.get("choices") if isinstance(provider_response, dict) else None
        if not choices:
            raise LLMException(ERR_LLM_EMPTY_RESPONSE)

        first_choice = choices[0] if isinstance(choices[0], dict) else None
        message = first_choice.get("message") if isinstance(first_choice, dict) else None
        if not isinstance(first_choice, dict) or not isinstance(message, dict):
            raise LLMException(ERR_LLM_EMPTY_RESPONSE)

        tool_calls = None
        if "tool_calls" in message and message["tool_calls"] is not None:
            tool_calls = []
            for tc in message["tool_calls"]:
                try:
                    args = tc["function"]["arguments"]
                    if isinstance(args, str):
                        parsed_args = json.loads(args) if args.strip() else {}
                    else:
                        parsed_args = args if isinstance(args, dict) else {}
                    tool_calls.append(
                        InternalToolCall(
                            id=tc["id"],
                            name=tc["function"]["name"],
                            arguments=parsed_args,
                            provider_metadata=cls._tool_call_provider_metadata(tc),
                        )
                    )
                except Exception as e:
                    logger.bind(tool_call=tc).warning(t("LOG_OPENAI_TOOL_ARGS_PARSE_FAILED", error=str(e)))

        refusal = message.get("refusal") if isinstance(message.get("refusal"), str) else None
        if refusal is not None and not refusal.strip():
            refusal = None
        reasoning_content = cls._reasoning_content(message)
        content = message.get("content")
        if not tool_call_placeholder and tool_calls and isinstance(content, str) and content.strip() == TOOL_CALL_PLACEHOLDER:
            content = None
        if not content and refusal:
            content = refusal

        return InternalMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            reasoning_content=reasoning_content,
            refusal=refusal,
            provider_metadata=cls._message_provider_metadata(first_choice, message),
            tool_calls=tool_calls if tool_calls else None,
        )

    @classmethod
    def to_internal_response(cls, provider_response: Any, default_model: str, **kwargs: Any) -> InternalResponse:
        # 封装内部消息、模型、用量和结束原因。
        if not isinstance(provider_response, dict):
            return super().to_internal_response(provider_response, default_model, **kwargs)

        choices = provider_response.get("choices")
        first_choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        message = first_choice.get("message") if isinstance(first_choice, dict) else None
        if not isinstance(first_choice, dict) or not isinstance(message, dict):
            raise LLMException(ERR_LLM_EMPTY_RESPONSE)

        internal_message = cls.from_provider(provider_response, tool_call_placeholder=kwargs.get("tool_call_placeholder") is True)
        finish_reason, finish_details = cls._normalize_finish_reason(first_choice.get("finish_reason"))
        if internal_message.refusal and finish_reason in {None, "stop"}:
            finish_reason = "refusal"
        model = provider_response.get("model")
        return InternalResponse(
            message=internal_message,
            model=str(model) if model is not None else default_model,
            usage=cls._normalize_usage(provider_response.get("usage")),
            finish_reason=finish_reason,
            finish_details=finish_details,
            provider_metadata=cls._response_provider_metadata(provider_response, first_choice, message),
        )
