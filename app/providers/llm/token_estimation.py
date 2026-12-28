"""通过协议转换器构建模型输入载荷，并在本地估算请求Token。

本模块只供必要的请求前估算，不代表真实用量、上下文总结触发条件或硬性请求限额。
音频编码数据以占位文本参与估算。
"""

import json
from typing import Any

from app.core.utils.tokenizer import estimate_tokens
from app.models.message import InternalMessage


def _redact_audio_payload_data(value: Any) -> Any:
    # 递归复制载荷并将输入音频编码数据替换为估算占位文本。
    if isinstance(value, list):
        return [_redact_audio_payload_data(item) for item in value]
    if not isinstance(value, dict):
        return value

    redacted = {key: _redact_audio_payload_data(item) for key, item in value.items()}
    if value.get("type") == "input_audio" and isinstance(redacted.get("input_audio"), dict):
        redacted["input_audio"]["data"] = "[audio-data]"
    return redacted


def estimate_request_tokens_locally(
    transformer: Any,
    *,
    model_id: str | None,
    protocol: str,
    messages: list[InternalMessage],
    tools: list[dict[str, Any]] | None,
    channel_id: int | None = None,
) -> int:
    """Estimate only where a pre-request local size decision is unavoidable.

    The Transformer owns the provider payload shape. This estimate must not be
    used as authoritative session usage, a context-summary trigger, or a hard
    request limit.
    """
    payload_kwargs = {
        "model_id": model_id,
        "messages": messages,
        "tools": tools,
    }
    if channel_id is not None:
        payload_kwargs["channel_id"] = channel_id
    input_payload = transformer.build_input_token_payload(**payload_kwargs)
    serialized_payload = json.dumps(
        _redact_audio_payload_data(input_payload),
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    raw_local_tokens = estimate_tokens(
        serialized_payload,
        model_id=model_id,
        protocol=protocol,
    )
    return raw_local_tokens
