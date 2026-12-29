"""
定义消息平台通用的收发消息、文字与带类型附件引用和发送回执数据结构。
消息正文与附件复用 InternalMessage，外部标识与引用独立承载。
"""

from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field

from app.models.message import InternalMessage, MessageReferenceAttachment, MessageRole


class MessagePlatformMessageReference(BaseModel):
    """承载外部消息的文字与带类型附件引用，其中 content 保存原文，title 保存独立摘要，attachments 保存附件，role=None 表示作者角色待还原。"""

    external_message_id: str | None = None
    external_conversation_id: str | None = None
    external_sender_id: str | None = None
    role: MessageRole | None = None
    content: str | None = None
    title: str | None = None
    attachments: list[MessageReferenceAttachment] = Field(default_factory=list, exclude_if=lambda value: not value)


class MessagePlatformMessage(BaseModel):
    """承载一条实际收发消息，所属系统用户与平台实例由服务调用上下文提供。"""

    message: InternalMessage
    external_message_id: str | None = None
    external_conversation_id: str | None = None
    external_sender_id: str | None = None
    references: list[MessagePlatformMessageReference] = Field(default_factory=list)


class MessagePlatformSendReceipt(BaseModel):
    """承载整次发送结果，success 表示整次发送结果，messages 按顺序保存已成功发送的片段并保留部分发送中的已完成项。"""

    success: bool
    messages: list[MessagePlatformMessage] = Field(default_factory=list)


MessagePlatformSendReceiptHandler = Callable[[MessagePlatformSendReceipt], Awaitable[None]]
