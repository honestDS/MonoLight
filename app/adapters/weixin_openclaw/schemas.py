"""
定义微信适配器内部使用的入站消息与直接回复结果结构。
承载用户会话、协议上下文、附件、原始消息及按原顺序保留的通用消息快照，供消息解析和对话分发共享。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.models.message import TextPart
from app.schemas.message_platform import MessagePlatformMessage


@dataclass
class WeixinOpenClawMessage:
    user_id: str
    text: str | list[TextPart]
    session_id: str
    context_token: str = ""
    attachments: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    platform_messages: list[MessagePlatformMessage] = field(default_factory=list)


@dataclass
class WeixinOpenClawChatResult:
    text: str = ""
    files: list[dict[str, Any]] = field(default_factory=list)
