"""
负责 OpenAI Responses 请求与内部消息的双向转换，处理文本、思考元数据、工具调用及生成图像，协调流式增量与完成快照，并复用协议基类完成传输。
"""

import json
from collections.abc import AsyncGenerator
from typing import Any

from app.core.constants import (
    ERR_LLM_CONNECTION_FAILED,
    ERR_LLM_EMPTY_RESPONSE,
    ERR_LLM_IMAGE_OUTPUT_INVALID,
)
from app.core.exceptions import LLMContextLengthException, LLMException
from app.core.i18n import t
from app.core.log import get_logger
from app.core.utils.model_request_headers import build_model_request_headers
from app.models.message import AudioPart, FilePart, ImagePart, InternalGeneratedImage, InternalMessage, InternalResponse, InternalToolCall, MessageRole, TextPart, build_provider_source

from .base import BaseOpenAITransformer

logger = get_logger(__name__)


class OpenAIResponsesTransformer(BaseOpenAITransformer):
    _PROTOCOL_METADATA = "openai_responses"
    _CONTEXT_LENGTH_ERROR_CODE = "context_length_exceeded"

    @classmethod
    def _extract_provider_error(cls, provider_error: Any) -> dict[str, Any]:
        # 从响应或事件的嵌套结构提取上游错误。
        payload = cls._decode_json_payload(provider_error)
        if not isinstance(payload, dict):
            return {}

        response = payload.get("response")
        if isinstance(response, dict):
            response_error = response.get("error")
            if isinstance(response_error, dict):
                return response_error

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
        # 识别上下文超限并构造专用或共用协议异常。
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
        # 读取音频内容并构造非流式请求后规范化用量。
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
            reasoning_effort=kwargs.get("reasoning_effort"),
            cache_key=kwargs.get("cache_key"),
        )
        url = f"{base_url.rstrip('/')}/responses"
        parsed = await self._post_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout=timeout,
            http_proxy=http_proxy,
            model_id=model_id,
            base_url=base_url,
        )
        parsed["usage"] = self._normalize_responses_usage(parsed.get("usage"))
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
        # 维护本次流的增量与补发标记并输出规范化事件。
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
            reasoning_effort=kwargs.get("reasoning_effort"),
            cache_key=kwargs.get("cache_key"),
        )
        url = f"{base_url.rstrip('/')}/responses"
        argument_delta_indexes: set[tuple[str, int | str | None]] = set()
        argument_fallback_indexes: set[tuple[str, int | str | None]] = set()
        text_delta_indexes: set[tuple[int | str | None, int | str | None]] = set()
        text_fallback_indexes: set[tuple[int | str | None, int | str | None]] = set()
        refusal_delta_indexes: set[tuple[int | str | None, int | str | None]] = set()
        refusal_fallback_indexes: set[tuple[int | str | None, int | str | None]] = set()
        reasoning_delta_indexes: set[tuple[str, int | str | None, int | str | None]] = set()
        reasoning_fallback_indexes: set[tuple[str, int | str | None, int | str | None]] = set()
        image_output_ids: set[str] = set()

        def normalize_event(event: Any) -> tuple[dict[str, Any] | None, bool]:
            # 将当前流的跟踪集合传入事件转换器。
            return self._normalize_stream_event(
                event,
                argument_delta_indexes=argument_delta_indexes,
                argument_fallback_indexes=argument_fallback_indexes,
                text_delta_indexes=text_delta_indexes,
                text_fallback_indexes=text_fallback_indexes,
                refusal_delta_indexes=refusal_delta_indexes,
                refusal_fallback_indexes=refusal_fallback_indexes,
                reasoning_delta_indexes=reasoning_delta_indexes,
                reasoning_fallback_indexes=reasoning_fallback_indexes,
                image_output_ids=image_output_ids,
            )

        async for chunk in self._stream_sse_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout=timeout,
            http_proxy=http_proxy,
            model_id=model_id,
            base_url=base_url,
            normalize_event=normalize_event,
        ):
            yield chunk

    @classmethod
    def to_provider(cls, internal_messages: list[InternalMessage], **kwargs) -> list[dict[str, Any]]:
        # 按目标来源筛选协议附加信息，转换思考条目、消息、工具调用和工具结果。
        source = build_provider_source(
            channel_id=kwargs.get("channel_id"),
            model_id=kwargs.get("model_id"),
            protocol=cls._PROTOCOL_METADATA,
        )
        provider_items: list[dict[str, Any]] = []
        for original_message in internal_messages:
            message = original_message.for_provider(source)
            role = getattr(message.role, "value", message.role)
            role = str(role).lower()

            if role == MessageRole.ASSISTANT.value:
                metadata = message.provider_metadata or {}
                if metadata.get("protocol") == cls._PROTOCOL_METADATA:
                    output_items = metadata.get("output")
                    if isinstance(output_items, list):
                        reasoning_items = [dict(item) for item in output_items if isinstance(item, dict) and item.get("type") == "reasoning"]
                        provider_items.extend(reasoning_items)

            if role == MessageRole.TOOL.value:
                provider_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.tool_call_id,
                        "output": cls._content_as_text(message.content),
                    }
                )
                continue

            content = cls._content_as_input(message.content_without_tool_call_placeholder())
            if content or (role != MessageRole.ASSISTANT.value and not message.tool_calls):
                provider_items.append({"role": role, "content": content})

            if role == MessageRole.ASSISTANT.value and message.tool_calls:
                for tool_call in message.tool_calls:
                    metadata = tool_call.provider_metadata or {}
                    raw_item = metadata.get("item") if metadata.get("protocol") == cls._PROTOCOL_METADATA else None
                    provider_item = dict(raw_item) if isinstance(raw_item, dict) else {}
                    provider_item.update(
                        {
                            "type": "function_call",
                            "call_id": tool_call.id,
                            "name": tool_call.name,
                            "arguments": json.dumps(tool_call.arguments, ensure_ascii=False, separators=(",", ":")),
                        }
                    )
                    provider_items.append(provider_item)
        return provider_items

    @classmethod
    def _reasoning_content_from_output(cls, output: Any) -> str | None:
        # 优先提取思考原文，缺少时回退到思考摘要。
        if not isinstance(output, list):
            return None
        summary_parts: list[str] = []
        reasoning_parts: list[str] = []
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "reasoning":
                continue
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "reasoning_text" and isinstance(part.get("text"), str):
                    reasoning_parts.append(part["text"])
            for part in item.get("summary") or []:
                if isinstance(part, dict) and part.get("type") == "summary_text" and isinstance(part.get("text"), str):
                    summary_parts.append(part["text"])
        content = "\n\n".join(reasoning_parts) or "\n\n".join(summary_parts)
        return content or None

    @classmethod
    def _responses_generated_images(cls, output: Any) -> list[InternalGeneratedImage]:
        # 提取完成图像，校验标识、内容字段和输出格式并按标识去重。
        if not isinstance(output, list):
            return []

        mime_types = {
            "png": "image/png",
            "jpeg": "image/jpeg",
            "webp": "image/webp",
        }
        images: list[InternalGeneratedImage] = []
        seen_ids: set[str] = set()
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "image_generation_call" or item.get("status") != "completed":
                continue
            image_id = item.get("id")
            result = item.get("result")
            if not isinstance(image_id, str) or not image_id or not isinstance(result, str) or not result:
                raise LLMException(ERR_LLM_IMAGE_OUTPUT_INVALID)

            output_format = item.get("output_format")
            if output_format is None:
                mime_type = None
            else:
                mime_type = mime_types.get(output_format) if isinstance(output_format, str) else None
                if mime_type is None:
                    raise LLMException(ERR_LLM_IMAGE_OUTPUT_INVALID)

            if image_id in seen_ids:
                continue
            seen_ids.add(image_id)
            images.append(InternalGeneratedImage(id=image_id, data=result, mime_type=mime_type))
        return images

    @classmethod
    def from_provider(cls, provider_response: Any) -> InternalMessage:
        # 将输出条目解析为内部正文、思考、拒绝、工具和图像消息。
        output = provider_response.get("output") if isinstance(provider_response, dict) else None
        if not isinstance(output, list):
            raise LLMException(ERR_LLM_EMPTY_RESPONSE)

        generated_images = cls._responses_generated_images(output)
        text_parts: list[str] = []
        refusal_parts: list[str] = []
        tool_calls: list[InternalToolCall] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "message":
                message_texts: list[str] = []
                refusals: list[str] = []
                for part in item.get("content") or []:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                        message_texts.append(part["text"])
                    elif part.get("type") == "refusal" and isinstance(part.get("refusal"), str):
                        refusals.append(part["refusal"])
                text_parts.extend(message_texts)
                refusal_parts.extend(refusals)
            elif item.get("type") == "function_call":
                raw_arguments = item.get("arguments")
                if isinstance(raw_arguments, dict):
                    arguments = raw_arguments
                else:
                    try:
                        parsed_arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) and raw_arguments.strip() else {}
                        arguments = parsed_arguments if isinstance(parsed_arguments, dict) else {}
                    except (TypeError, ValueError) as e:
                        logger.bind(tool_call=item).warning(t("LOG_OPENAI_TOOL_ARGS_PARSE_FAILED", error=str(e)))
                        arguments = {}
                tool_calls.append(
                    InternalToolCall(
                        id=str(item.get("call_id") or item.get("id") or ""),
                        name=str(item.get("name") or ""),
                        arguments=arguments,
                        provider_metadata=cls._responses_tool_call_provider_metadata(item),
                    )
                )

        refusal = "".join(refusal_parts)
        if not refusal.strip():
            refusal = None
        reasoning_content = cls._reasoning_content_from_output(output)
        content = "".join(text_parts) or refusal
        has_encrypted_reasoning = any(isinstance(item, dict) and item.get("type") == "reasoning" and isinstance(item.get("encrypted_content"), str) and bool(item["encrypted_content"]) for item in output)
        if not content and not reasoning_content and not tool_calls and not generated_images and not has_encrypted_reasoning and provider_response.get("status") != "incomplete":
            raise LLMException(ERR_LLM_EMPTY_RESPONSE)
        return InternalMessage(
            role=MessageRole.ASSISTANT,
            content=content or None,
            reasoning_content=reasoning_content,
            refusal=refusal,
            provider_metadata=cls._responses_message_provider_metadata(output),
            tool_calls=tool_calls or None,
            generated_images=generated_images or None,
        )

    @classmethod
    def to_internal_response(cls, provider_response: Any, default_model: str, **kwargs: Any) -> InternalResponse:
        # 处理响应错误并封装模型、消息、用量和结束信息。
        if not isinstance(provider_response, dict):
            return super().to_internal_response(provider_response, default_model, **kwargs)
        if provider_response.get("status") == "failed" or provider_response.get("error"):
            cls._raise_response_error(provider_response)

        message = cls.from_provider(provider_response)
        finish_reason, finish_details = cls._responses_finish(provider_response, message)
        model = provider_response.get("model")
        return InternalResponse(
            message=message,
            model=str(model) if model is not None else default_model,
            usage=cls._normalize_responses_usage(provider_response.get("usage")),
            finish_reason=finish_reason,
            finish_details=finish_details,
            provider_metadata=cls._responses_provider_metadata(provider_response),
        )

    @classmethod
    def _responses_tool_call_provider_metadata(cls, item: dict[str, Any]) -> dict[str, Any] | None:
        # 提取工具调用中供后续请求回传的附加协议字段。
        metadata = {key: value for key, value in item.items() if key not in {"call_id", "name", "arguments"}}
        if not metadata:
            return None
        return {"protocol": cls._PROTOCOL_METADATA, "item": metadata}

    @classmethod
    def _responses_output_metadata(cls, output: Any) -> list[dict[str, Any]]:
        # 提取输出附加信息，移除正文、拒绝正文和图像结果并保留思考条目。
        if not isinstance(output, list):
            return []

        output_metadata: list[dict[str, Any]] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "function_call":
                continue
            if item_type == "image_generation_call":
                output_metadata.append({key: value for key, value in item.items() if key != "result"})
                continue
            if item_type != "message":
                output_metadata.append(dict(item))
                continue

            item_metadata = {key: value for key, value in item.items() if key != "content"}
            content_metadata: list[dict[str, Any]] = []
            for part in item.get("content") or []:
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")
                if part_type == "output_text":
                    part_metadata = {key: value for key, value in part.items() if key != "text"}
                elif part_type == "refusal":
                    part_metadata = {key: value for key, value in part.items() if key != "refusal"}
                else:
                    part_metadata = dict(part)
                if len(part_metadata) > 1 or part_type not in {"output_text", "refusal"}:
                    content_metadata.append(part_metadata)
            if content_metadata:
                item_metadata["content"] = content_metadata
            output_metadata.append(item_metadata)
        return output_metadata

    @classmethod
    def _responses_message_provider_metadata(cls, output: Any) -> dict[str, Any] | None:
        # 以协议标记包装输出附加信息，空信息返回 None。
        output_metadata = cls._responses_output_metadata(output)
        if not output_metadata:
            return None
        return {
            "protocol": cls._PROTOCOL_METADATA,
            "output": output_metadata,
        }

    @classmethod
    def _responses_provider_metadata(cls, response: dict[str, Any]) -> dict[str, Any] | None:
        # 提取统一字段之外的响应附加信息。
        response_metadata = {key: value for key, value in response.items() if key not in {"output", "model", "usage", "status", "incomplete_details", "error"}}
        if not response_metadata:
            return None
        return {
            "protocol": cls._PROTOCOL_METADATA,
            "response": response_metadata,
        }

    @classmethod
    def _responses_finish(
        cls,
        response: dict[str, Any],
        message: InternalMessage | None = None,
    ) -> tuple[str | None, dict[str, Any] | None]:
        # 结合响应状态、工具和拒绝确定结束原因并保留详情。
        status = response.get("status")
        incomplete_details = response.get("incomplete_details")
        error = response.get("error")

        output = response.get("output")
        has_tool_calls = isinstance(output, list) and any(isinstance(item, dict) and item.get("type") == "function_call" for item in output)
        has_refusal = cls._responses_output_has_refusal(output)
        if message is not None:
            has_tool_calls = bool(message.tool_calls)
            has_refusal = isinstance(message.refusal, str) and bool(message.refusal.strip())

        raw_reason = status
        if status == "incomplete":
            raw_reason = incomplete_details
        if status == "incomplete" and isinstance(incomplete_details, dict):
            raw_reason = incomplete_details.get("reason")
        if status == "incomplete" and not raw_reason:
            raw_reason = "incomplete"
        if status == "completed":
            raw_reason = "stop"
        if status == "completed" and has_refusal:
            raw_reason = "refusal"
        if status == "completed" and has_tool_calls:
            raw_reason = "tool_calls"

        finish_reason, normalized_details = cls._normalize_finish_reason(raw_reason)
        details = dict(normalized_details or {})
        if status is not None:
            details["status"] = status
        if incomplete_details is not None:
            details["incomplete_details"] = incomplete_details
        if error is not None:
            details["error"] = error
        return finish_reason, details or None

    @staticmethod
    def _responses_output_has_refusal(output: Any) -> bool:
        # 检查输出消息是否含有非空拒绝文本。
        if not isinstance(output, list):
            return False
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "refusal" and isinstance(part.get("refusal"), str) and part["refusal"].strip():
                    return True
        return False

    @classmethod
    def _raise_response_error(cls, response: dict[str, Any]) -> None:
        # 优先处理上下文超限，再转换响应失败异常。
        provider_error = cls._extract_provider_error(response)
        provider_code = provider_error.get("code")
        if isinstance(provider_code, str) and provider_code.strip().lower() == cls._CONTEXT_LENGTH_ERROR_CODE:
            cls._raise_provider_error(response)
        official_error = response.get("error") or response.get("status") or response
        raise LLMException(ERR_LLM_CONNECTION_FAILED, error=official_error, detail=response.get("error") or response)

    @classmethod
    def build_input_token_payload(
        cls,
        *,
        model_id: str | None,
        channel_id: int | None = None,
        messages: list[InternalMessage],
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        # 构造本地估算使用的 Responses 输入及工具载荷。
        payload: dict[str, Any] = {"input": cls.to_provider(messages, model_id=model_id, channel_id=channel_id)}
        if tools:
            payload["tools"] = cls._convert_tools(tools)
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
        reasoning_effort: Any = None,
        cache_key: str | None = None,
    ) -> dict[str, Any]:
        # 组装输入、输出上限、思考、工具和缓存参数，并关闭上游响应存储。
        payload: dict[str, Any] = {
            "model": model_id,
            "input": cls.to_provider(messages, model_id=model_id, channel_id=channel_id),
            "stream": stream,
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if cache_key:
            payload["prompt_cache_key"] = cache_key
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if reasoning_effort is not None:
            reasoning: dict[str, Any] = {"effort": reasoning_effort}
            if not (isinstance(reasoning_effort, str) and reasoning_effort.strip().lower() == "none"):
                reasoning["summary"] = "auto"
            payload["reasoning"] = reasoning
        if max_tokens > 0:
            payload["max_output_tokens"] = max_tokens
        if tools:
            payload["tools"] = cls._convert_tools(tools)
        payload["tool_choice"] = tool_choice if tools else "none"
        return payload

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # 将聊天函数工具转换为 Responses 结构并保留其他工具类型。
        converted: list[dict[str, Any]] = []
        for tool in tools:
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict) or tool.get("type") != "function":
                converted.append(tool)
                continue
            converted_tool: dict[str, Any] = {
                "type": "function",
                "name": function.get("name"),
                "parameters": function.get("parameters", {}),
                "strict": function["strict"] if "strict" in function else False,
            }
            if function.get("description") is not None:
                converted_tool["description"] = function["description"]
            converted.append(converted_tool)
        return converted

    @classmethod
    def _content_as_input(cls, content: Any) -> Any:
        # 将文本、图像、音频和文件内容转换为 Responses 输入部分。
        if not isinstance(content, list):
            return content
        converted: list[dict[str, Any]] = []
        for part in content:
            part_type = getattr(part, "type", None)
            if isinstance(part, dict):
                part_type = part.get("type")
            if isinstance(part, TextPart) or part_type == "text":
                text = part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
                converted.append({"type": "input_text", "text": text})
            elif isinstance(part, ImagePart) or part_type == "image_url":
                image_url = part.get("image_url", {}) if isinstance(part, dict) else getattr(part, "image_url", {})
                url = image_url.get("url", "") if isinstance(image_url, dict) else str(image_url)
                converted.append({"type": "input_image", "image_url": url, "detail": "auto"})
            elif isinstance(part, AudioPart) or part_type == "audio":
                data = part.get("data", "") if isinstance(part, dict) else getattr(part, "data", "")
                audio_format = part.get("format", "") if isinstance(part, dict) else getattr(part, "format", "")
                converted.append(
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": data or "",
                            "format": audio_format,
                        },
                    }
                )
            elif isinstance(part, FilePart) or part_type == "file":
                path = part.get("path", "") if isinstance(part, dict) else getattr(part, "path", "")
                converted.append({"type": "input_text", "text": f"[Attached File: {path}]"})
            else:
                dumped = part.model_dump(mode="json") if hasattr(part, "model_dump") else part
                if isinstance(dumped, dict) and dumped.get("type") in {"input_text", "input_image", "input_audio"}:
                    converted.append(dumped)
                else:
                    converted.append({"type": "input_text", "text": cls._stringify(dumped)})
        return converted

    @classmethod
    def _content_as_text(cls, content: Any) -> str:
        # 将工具内容转换为纯文本或紧凑序列化文本。
        if isinstance(content, str):
            return content
        if content is None:
            return ""
        if not isinstance(content, list):
            return cls._stringify(content)

        text_parts: list[str] = []
        for part in content:
            part_type = getattr(part, "type", None)
            if isinstance(part, dict):
                part_type = part.get("type")
            if isinstance(part, TextPart) or part_type in {"text", "input_text", "output_text"}:
                text = part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
                text_parts.append(str(text))
            elif isinstance(part, FilePart) or part_type == "file":
                path = part.get("path", "") if isinstance(part, dict) else getattr(part, "path", "")
                text_parts.append(f"[Attached File: {path}]")
            else:
                dumped = part.model_dump(mode="json") if hasattr(part, "model_dump") else part
                text_parts.append(cls._stringify(dumped))
        return "".join(text_parts)

    @staticmethod
    def _stringify(value: Any) -> str:
        # 将值转换为紧凑 JSON 文本，失败时使用字符串表示。
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
        except (TypeError, ValueError):
            return str(value)

    @classmethod
    def _normalize_responses_usage(cls, usage: Any) -> dict[str, Any]:
        # 将输入、输出、总量和缓存 Token 规范化为有效计数并保留其他用量信息。
        normalized = dict(usage) if isinstance(usage, dict) else {}
        input_details = normalized.get("input_tokens_details")
        cached_tokens = input_details.get("cached_tokens") if isinstance(input_details, dict) else None
        normalized.update(
            {
                "prompt_tokens": cls._nonnegative_token_count(normalized.get("input_tokens")),
                "completion_tokens": cls._nonnegative_token_count(normalized.get("output_tokens")),
                "total_tokens": cls._nonnegative_token_count(normalized.get("total_tokens")),
                "cached_tokens": cls._nonnegative_token_count(cached_tokens),
            }
        )
        return normalized

    @classmethod
    def _terminal_message_snapshot(cls, output: Any) -> InternalMessage | None:
        # 从完成输出构造正文与拒绝内容的助手消息快照。
        if not isinstance(output, list):
            return None
        text_parts: list[str] = []
        refusal_parts: list[str] = []
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                text = part.get("text")
                refusal = part.get("refusal")
                if part.get("type") == "output_text" and isinstance(text, str) and text:
                    text_parts.append(text)
                if part.get("type") == "refusal" and isinstance(refusal, str):
                    refusal_parts.append(refusal)

        refusal = "".join(refusal_parts)
        if not refusal.strip():
            refusal = None
        if not text_parts and not refusal:
            return None
        return InternalMessage(
            role=MessageRole.ASSISTANT,
            content="".join(text_parts) or None,
            refusal=refusal,
        )

    @classmethod
    def _normalize_stream_event(
        cls,
        event: Any,
        *,
        argument_delta_indexes: set[tuple[str, int | str | None]],
        argument_fallback_indexes: set[tuple[str, int | str | None]],
        text_delta_indexes: set[tuple[int | str | None, int | str | None]] | None = None,
        text_fallback_indexes: set[tuple[int | str | None, int | str | None]] | None = None,
        refusal_delta_indexes: set[tuple[int | str | None, int | str | None]] | None = None,
        refusal_fallback_indexes: set[tuple[int | str | None, int | str | None]] | None = None,
        reasoning_delta_indexes: set[tuple[str, int | str | None, int | str | None]] | None = None,
        reasoning_fallback_indexes: set[tuple[str, int | str | None, int | str | None]] | None = None,
        image_output_ids: set[str] | None = None,
    ) -> tuple[dict[str, Any] | None, bool]:
        # 转换各类流事件，跟踪增量与补发状态并返回有效输出标记。
        if not isinstance(event, dict):
            return None, False
        text_delta_indexes = text_delta_indexes if text_delta_indexes is not None else set()
        text_fallback_indexes = text_fallback_indexes if text_fallback_indexes is not None else set()
        refusal_delta_indexes = refusal_delta_indexes if refusal_delta_indexes is not None else set()
        refusal_fallback_indexes = refusal_fallback_indexes if refusal_fallback_indexes is not None else set()
        reasoning_delta_indexes = reasoning_delta_indexes if reasoning_delta_indexes is not None else set()
        reasoning_fallback_indexes = reasoning_fallback_indexes if reasoning_fallback_indexes is not None else set()
        image_output_ids = image_output_ids if image_output_ids is not None else set()
        event_type = event.get("type")
        if event_type in {"response.failed", "error"}:
            cls._raise_event_error(event)

        if event_type in {"response.reasoning_text.delta", "response.reasoning_summary_text.delta"}:
            delta = event.get("delta")
            if not isinstance(delta, str):
                return None, False
            reasoning_kind = "summary" if event_type == "response.reasoning_summary_text.delta" else "text"
            part_index = event.get("summary_index") if reasoning_kind == "summary" else event.get("content_index")
            reasoning_index = (reasoning_kind, cls._output_index(event), part_index)
            is_new_part = reasoning_index not in reasoning_delta_indexes and reasoning_index not in reasoning_fallback_indexes
            has_previous_part = any(index[0] == reasoning_kind for index in reasoning_delta_indexes | reasoning_fallback_indexes)
            reasoning_delta_indexes.add(reasoning_index)
            if is_new_part and has_previous_part:
                delta = f"\n\n{delta}"
            return {"choices": [{"delta": {"reasoning_content": delta}}]}, True

        if event_type in {"response.reasoning_text.done", "response.reasoning_summary_text.done"}:
            reasoning_kind = "summary" if event_type == "response.reasoning_summary_text.done" else "text"
            part_index = event.get("summary_index") if reasoning_kind == "summary" else event.get("content_index")
            reasoning_index = (reasoning_kind, cls._output_index(event), part_index)
            if reasoning_index in reasoning_delta_indexes or reasoning_index in reasoning_fallback_indexes:
                return None, False
            text = event.get("text")
            if not isinstance(text, str):
                return None, False
            has_previous_part = any(index[0] == reasoning_kind for index in reasoning_delta_indexes | reasoning_fallback_indexes)
            reasoning_fallback_indexes.add(reasoning_index)
            if has_previous_part:
                text = f"\n\n{text}"
            return {"choices": [{"delta": {"reasoning_content": text}}]}, True

        if event_type == "response.output_text.delta":
            delta = event.get("delta")
            if not isinstance(delta, str) or not delta:
                return None, False
            text_delta_indexes.add(cls._content_part_index(event))
            return {"choices": [{"delta": {"content": delta}}]}, True

        if event_type == "response.output_text.done":
            content_index = cls._content_part_index(event)
            if content_index in text_delta_indexes or content_index in text_fallback_indexes:
                return None, False
            text = event.get("text")
            if not isinstance(text, str):
                text = event.get("delta")
            if not isinstance(text, str):
                return None, False
            text_fallback_indexes.add(content_index)
            return {"choices": [{"delta": {"content": text}}]}, True

        if event_type == "response.refusal.delta":
            delta = event.get("delta")
            if not isinstance(delta, str) or not delta:
                return None, False
            refusal_delta_indexes.add(cls._content_part_index(event))
            return {"choices": [{"delta": {"refusal": delta}}]}, True

        if event_type == "response.refusal.done":
            content_index = cls._content_part_index(event)
            if content_index in refusal_delta_indexes or content_index in refusal_fallback_indexes:
                return None, False
            refusal = event.get("refusal")
            if not isinstance(refusal, str):
                refusal = event.get("delta")
            if not isinstance(refusal, str):
                return None, False
            refusal_fallback_indexes.add(content_index)
            return {"choices": [{"delta": {"refusal": refusal}}]}, True

        if event_type == "response.output_item.added":
            item = event.get("item")
            if not isinstance(item, dict) or item.get("type") != "function_call":
                return None, False
            output_index = cls._output_index(event)
            tool_call_id = cls._tool_call_identity(event, item)
            tool_call = {
                "index": output_index,
                "type": "function",
                "function": {"name": item.get("name")},
                "provider_metadata": cls._responses_tool_call_provider_metadata(item),
            }
            if tool_call_id is not None:
                tool_call["id"] = tool_call_id
            return {"choices": [{"delta": {"tool_calls": [tool_call]}}]}, True

        if event_type == "response.function_call_arguments.delta":
            output_index = cls._output_index(event)
            argument_key = cls._argument_event_key(event)
            argument_delta_indexes.add(argument_key)
            delta = event.get("delta")
            if not isinstance(delta, str):
                delta = cls._stringify(delta) if delta is not None else ""
            tool_call = {
                "index": output_index,
                "type": "function",
                "function": {"arguments": delta},
            }
            tool_call_id = cls._tool_call_identity(event)
            if tool_call_id is not None:
                tool_call["id"] = tool_call_id
            return {"choices": [{"delta": {"tool_calls": [tool_call]}}]}, True

        if event_type == "response.output_item.done":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") == "image_generation_call":
                generated_images = [image for image in cls._responses_generated_images([item]) if image.id not in image_output_ids]
                image_output_ids.update(image.id for image in generated_images)
                if not generated_images:
                    return None, False
                return {"generated_images": [image.model_dump() for image in generated_images]}, True
            if not isinstance(item, dict) or item.get("type") != "function_call":
                return None, False
            output_index = cls._output_index(event)
            argument_key = cls._argument_event_key(event, item)
            tool_call = {
                "index": output_index,
                "type": "function",
                "provider_metadata": cls._responses_tool_call_provider_metadata(item),
            }
            tool_call_id = cls._tool_call_identity(event, item)
            if tool_call_id is not None:
                tool_call["id"] = tool_call_id
            if argument_key in argument_delta_indexes or argument_key in argument_fallback_indexes:
                return {"choices": [{"delta": {"tool_calls": [tool_call]}}]}, False
            argument_fallback_indexes.add(argument_key)
            arguments = item.get("arguments")
            if not isinstance(arguments, str):
                arguments = cls._stringify(arguments) if arguments is not None else ""
            tool_call["function"] = {"arguments": arguments}
            return {"choices": [{"delta": {"tool_calls": [tool_call]}}]}, True

        if event_type == "response.function_call_arguments.done":
            output_index = cls._output_index(event)
            argument_key = cls._argument_event_key(event)
            if argument_key in argument_delta_indexes or argument_key in argument_fallback_indexes:
                return None, False
            argument_fallback_indexes.add(argument_key)
            arguments = event.get("arguments")
            if not isinstance(arguments, str):
                arguments = cls._stringify(arguments) if arguments is not None else ""
            tool_call = {
                "index": output_index,
                "type": "function",
                "function": {"arguments": arguments},
            }
            tool_call_id = cls._tool_call_identity(event)
            if tool_call_id is not None:
                tool_call["id"] = tool_call_id
            return {"choices": [{"delta": {"tool_calls": [tool_call]}}]}, True

        if event_type in {"response.completed", "response.incomplete"}:
            response = event.get("response")
            response = dict(response) if isinstance(response, dict) else {}
            response.setdefault("status", "completed" if event_type == "response.completed" else "incomplete")
            if response.get("status") == "failed" or response.get("error"):
                cls._raise_response_error(response)
            finish_reason, finish_details = cls._responses_finish(response)
            delta = {}
            snapshot = cls._terminal_message_snapshot(response.get("output"))
            generated_images = [image for image in cls._responses_generated_images(response.get("output")) if image.id not in image_output_ids]
            image_output_ids.update(image.id for image in generated_images)
            if not reasoning_delta_indexes and not reasoning_fallback_indexes:
                reasoning_content = cls._reasoning_content_from_output(response.get("output"))
                if reasoning_content:
                    delta["reasoning_content"] = reasoning_content
            terminal_payload = {
                "choices": [{"delta": delta, "finish_reason": finish_reason}],
                "model": response.get("model"),
                "usage": cls._normalize_responses_usage(response.get("usage")),
                "finish_details": finish_details,
                "provider_metadata": cls._responses_provider_metadata(response),
                "message_provider_metadata": cls._responses_message_provider_metadata(response.get("output")),
            }
            if generated_images:
                terminal_payload["generated_images"] = [image.model_dump() for image in generated_images]
            if snapshot:
                terminal_payload["message_snapshot"] = snapshot.model_dump(mode="json", include={"role", "content", "refusal"}, exclude_none=True)
            return terminal_payload, bool(delta or generated_images or snapshot)

        return None, False

    @staticmethod
    def _output_index(event: dict[str, Any]) -> int | str | None:
        # 规范化输出项索引用于状态定位。
        output_index = event.get("output_index")
        if isinstance(output_index, bool):
            return str(output_index)
        if isinstance(output_index, (int, str)) or output_index is None:
            return output_index
        return str(output_index)

    @staticmethod
    def _tool_call_identity(event: dict[str, Any], item: dict[str, Any] | None = None) -> str | None:
        # 按协议优先级选择条目标识和调用标识。
        for value in (
            item.get("id") if item is not None else None,
            event.get("item_id"),
            event.get("call_id"),
            item.get("call_id") if item is not None else None,
        ):
            if value is not None:
                identity = str(value)
                if identity:
                    return identity
        return None

    @classmethod
    def _argument_event_key(cls, event: dict[str, Any], item: dict[str, Any] | None = None) -> tuple[str, int | str | None]:
        # 优先用工具身份，否则用输出索引构造参数片段键。
        tool_call_id = cls._tool_call_identity(event, item)
        if tool_call_id is not None:
            return "id", tool_call_id
        return "index", cls._output_index(event)

    @classmethod
    def _content_part_index(cls, event: dict[str, Any]) -> tuple[int | str | None, int | str | None]:
        # 组合输出项与内容索引定位文本部分。
        content_index = event.get("content_index")
        if isinstance(content_index, bool):
            content_index = str(content_index)
        elif not isinstance(content_index, (int, str)) and content_index is not None:
            content_index = str(content_index)
        return cls._output_index(event), content_index

    @classmethod
    def _raise_event_error(cls, event: dict[str, Any]) -> None:
        # 将流失败事件转换为上下文超限或模型连接异常。
        provider_error = cls._extract_provider_error(event)
        provider_code = provider_error.get("code")
        if isinstance(provider_code, str) and provider_code.strip().lower() == cls._CONTEXT_LENGTH_ERROR_CODE:
            cls._raise_provider_error(event)

        event_type = event.get("type")
        response = event.get("response") if isinstance(event.get("response"), dict) else {}
        if event_type == "response.failed":
            official_error = response.get("error") or event.get("error") or event_type
            official_detail = response.get("error") or event.get("detail") or response
        else:
            official_error = event.get("error") or event
            official_detail = event.get("detail") or event.get("message") or official_error
        raise LLMException(ERR_LLM_CONNECTION_FAILED, error=official_error, detail=official_detail)
