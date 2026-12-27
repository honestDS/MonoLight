"""对话前置记忆召回的输入上下文与返回结构。

MemoryRecallContext 组织当前会话消息、主对话配置与辅助请求运行数据，承载召回流程的输入信息。
MemoryRecallPrecheckResult 向交互流程返回当前消息、召回状态、主对话渠道参数及 Token 用量，作为召回结果。
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.message import InternalMessage

MemoryRecallStatus = Literal["completed", "failed"]
StreamEventCallback = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass(slots=True)
class MemoryRecallContext:
    db: AsyncSession
    uid: str
    session_id: str
    profile: Any
    cfg: Any
    username: str
    messages: list[InternalMessage]
    turn_messages: list[InternalMessage]
    current_user_boundary_message_id: int | None
    upper_message_id: int | None
    chat_channel: Any
    chat_cursor_key: str
    chat_channel_obj: Any | None = None
    model_entry: dict[str, Any] | None = None
    channel_rule: Any | None = None
    chat_params: dict[str, Any] = field(default_factory=dict)
    auxiliary_channel: Any | None = None
    auxiliary_channel_obj: Any | None = None
    auxiliary_model_entry: dict[str, Any] | None = None
    auxiliary_channel_rule: Any | None = None
    auxiliary_params: dict[str, Any] = field(default_factory=dict)
    dispatcher_mode: Literal["non_stream", "stream"] = "non_stream"
    stream_event_callback: StreamEventCallback | None = None
    show_tool_calls: bool = True
    expose_tool_call_content: bool = True
    latest_precheck_request_metadata: dict[str, Any] | None = None
    total_output_tokens: int = 0
    session_total_output_tokens: int | None = None
    session_total_input_tokens: int = 0
    session_total_cached_tokens: int = 0
    allowed_knowledge_base_ids: list[int] = field(default_factory=list)
    main_tools: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class MemoryRecallPrecheckResult:
    status: MemoryRecallStatus
    messages: list[InternalMessage]
    turn_messages: list[InternalMessage]
    chat_channel: Any
    chat_cursor_key: str
    chat_channel_obj: Any | None
    model_entry: dict[str, Any] | None
    channel_rule: Any | None
    chat_params: dict[str, Any]
    total_output_tokens: int
    session_total_output_tokens: int | None
    session_total_input_tokens: int
    session_total_cached_tokens: int
    error_type: str | None = None


def get_profile_id(context: MemoryRecallContext) -> int | None:
    # 读取有效的配置编号。
    profile_id = getattr(context.profile, "id", None)
    if isinstance(profile_id, int) and not isinstance(profile_id, bool) and profile_id > 0:
        return profile_id
    return None


def build_result(
    context: MemoryRecallContext,
    status: MemoryRecallStatus,
    error_type: str | None = None,
) -> MemoryRecallPrecheckResult:
    # 将当前消息、主对话渠道与参数、用量及处理状态组装为召回结果。
    return MemoryRecallPrecheckResult(
        status=status,
        messages=context.messages,
        turn_messages=context.turn_messages,
        chat_channel=context.chat_channel,
        chat_cursor_key=context.chat_cursor_key,
        chat_channel_obj=context.chat_channel_obj,
        model_entry=context.model_entry,
        channel_rule=context.channel_rule,
        chat_params=context.chat_params,
        total_output_tokens=context.total_output_tokens,
        session_total_output_tokens=context.session_total_output_tokens,
        session_total_input_tokens=context.session_total_input_tokens,
        session_total_cached_tokens=context.session_total_cached_tokens,
        error_type=error_type,
    )


__all__ = [
    "MemoryRecallContext",
    "MemoryRecallPrecheckResult",
    "MemoryRecallStatus",
    "StreamEventCallback",
    "build_result",
    "get_profile_id",
]
