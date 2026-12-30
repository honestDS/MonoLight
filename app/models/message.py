"""
定义统一内部消息、工具调用、多模态内容及消息持久化结构。
保存会话与工作归属，并提供模型来源隔离、正文解码及接口响应转换。
"""

import json
import time
from datetime import datetime
from enum import StrEnum
from typing import (
    Any,
    Literal,
)

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, TypeAdapter, ValidationInfo, field_validator
from pydantic import Field as PyField
from sqlalchemy import ForeignKeyConstraint, String, Text
from sqlmodel import (
    JSON,
    Column,
    DateTime,
    Field,
    SQLModel,
)

from app.core.constants import (
    SESSION_MAX_TURNS_UPPER_BOUND,
    TOOL_CALL_PLACEHOLDER,
)
from app.core.utils.time import get_local_time, to_timestamp


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    ERR = "err"


class MessageType(StrEnum):
    TEXT = "text"
    GUIDANCE = "guidance"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    AUDIT_CONFIRMATION = "audit_confirmation"
    AUDIT_DECISION = "audit_decision"
    BACKGROUND_TASK_RESULT = "background_result"
    SUBAGENT_RESULT = "subagent_result"
    SCHEDULED_TASK_TRIGGER = "scheduled_task_trigger"
    OUTBOUND_TEXT_REFINEMENT = "outbound_text_refinement"


class MessageContentFormat(StrEnum):
    TEXT = "text"
    PARTS = "parts"


class MessagePart(BaseModel):
    type: str


class TextPart(MessagePart):
    type: Literal["text"] = "text"
    text: str


class VoiceTextPart(TextPart):
    input_source: Literal["voice"]


class ImagePart(MessagePart):
    type: Literal["image_url"] = "image_url"
    image_url: dict[str, str]


class AudioPart(MessagePart):
    type: Literal["audio"] = "audio"
    format: str
    path: str | None = None
    data: str | None = None


class FilePart(MessagePart):
    type: Literal["file"] = "file"
    path: str


def decode_message_content(
    content: str | None,
    content_format: MessageContentFormat,
) -> str | list[MessagePart] | None:
    # 按保存的内容格式还原多模态消息部分，普通文本保持原样。
    if content_format == MessageContentFormat.PARTS and content is not None:
        return TypeAdapter(list[VoiceTextPart | TextPart | ImagePart | AudioPart | FilePart | MessagePart]).validate_json(content)
    return content


class InternalToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]
    provider_metadata: dict[str, Any] | None = None


def build_provider_source(*, channel_id: Any, model_id: Any, protocol: Any) -> dict[str, Any] | None:
    # 校验并组装渠道、模型和协议的来源标识。
    if not (isinstance(channel_id, int) and not isinstance(channel_id, bool) and channel_id > 0):
        return None
    if not isinstance(model_id, str) or not model_id.strip():
        return None
    if not isinstance(protocol, str):
        return None
    normalized_protocol = protocol.strip().lower()
    if not normalized_protocol:
        return None
    return {
        "channel_id": channel_id,
        "model_id": model_id,
        "protocol": normalized_protocol,
    }


def provider_source_matches(provider_metadata: Any, source: Any) -> bool:
    # 比较消息保存的有效模型来源与目标来源。
    if not isinstance(source, dict):
        return False
    valid_source = build_provider_source(
        channel_id=source.get("channel_id"),
        model_id=source.get("model_id"),
        protocol=source.get("protocol"),
    )
    if valid_source is None or not isinstance(provider_metadata, dict):
        return False

    metadata_source = provider_metadata.get("source")
    if not isinstance(metadata_source, dict):
        return False
    valid_metadata_source = build_provider_source(
        channel_id=metadata_source.get("channel_id"),
        model_id=metadata_source.get("model_id"),
        protocol=metadata_source.get("protocol"),
    )
    if valid_metadata_source is None:
        return False
    return valid_source == valid_metadata_source


class InternalGeneratedImage(BaseModel):
    id: str
    data: str = PyField(repr=False)
    mime_type: str | None = None


class InternalConversationSummary(BaseModel):
    through_message_id: int = PyField(ge=0)
    content: str
    covered_user_message_id: int | None = PyField(default=None, gt=0)


class MessageReferenceAttachment(BaseModel):
    """表示引用消息中可供请求准备使用的图片或文件附件。"""

    type: Literal["image", "file"]
    path: str


class InternalQuotedMessage(BaseModel):
    """保存单条平台无关的引用消息，兼容未知角色、缺失正文和空字符串。"""

    role: MessageRole | None = None
    content: str | None = None
    title: str | None = None
    attachments: list[MessageReferenceAttachment] = PyField(default_factory=list, exclude_if=lambda value: not value)


class MessageReferenceAttachmentInput(BaseModel):
    """表示引用附件在当前请求中的临时准备结果。"""

    attachment: MessageReferenceAttachment
    part: ImagePart | FilePart | None = None
    status: Literal["attached", "missing", "unsupported", "unavailable"] = "unavailable"


class InternalMessageReference(BaseModel):
    """按源用户原文分组保存引用消息，便于合并时保持对应关系。"""

    user_message: str | None = None
    quoted_messages: list[InternalQuotedMessage] = PyField(default_factory=list)


class StoredConversationSummary(BaseModel):
    conversation_summary: str
    user_message: str | None = None
    message_references: list[InternalMessageReference] | None = None
    covered_user_message_id: int | None = PyField(default=None, gt=0)
    current_session_todo: dict[str, Any] | None = None
    current_terminal_watch: dict[str, Any] | None = None


class InternalMessage(BaseModel):
    id: int | None = None
    role: MessageRole
    type: MessageType | None = None
    content: str | list[VoiceTextPart | TextPart | ImagePart | AudioPart | FilePart | MessagePart] | None = None
    message_references: list[InternalMessageReference] | None = None
    reference_attachment_inputs: list[MessageReferenceAttachmentInput] | None = PyField(default=None, exclude=True, repr=False)
    conversation_summary: InternalConversationSummary | None = None
    current_session_todo: dict[str, Any] | None = None
    current_terminal_watch: dict[str, Any] | None = None
    reasoning_content: str | None = None
    refusal: str | None = None
    provider_metadata: dict[str, Any] | None = None
    generated_images: list[InternalGeneratedImage] | None = PyField(default=None, repr=False)
    environment_prompt: str | None = None
    guidance_prompt: str | None = None
    execution_guidance: str | None = None
    tool_calls: list[InternalToolCall] | None = None
    tool_call_id: str | None = None
    # 工具执行状态独立于可截断的结果正文。
    tool_execution_status: Literal["succeeded", "failed", "execution_unknown"] | None = None
    attachments: list[str] | None = None
    attachment_types: dict[str, Literal["image", "file"]] = PyField(default_factory=dict, exclude_if=lambda value: not value)
    assembled_attachment_part_count: int | None = PyField(default=None, ge=0, repr=False)
    created_at: float = PyField(default_factory=lambda: time.time())

    @classmethod
    def from_user_input(
        cls,
        *,
        content: Any = None,
        attachments: list[str] | None = None,
        **kwargs: Any,
    ) -> "InternalMessage":
        # 构建保留用户正文和附件的内部消息，并初始化附件组装进度。
        return cls(
            role=MessageRole.USER,
            content=content,
            attachments=attachments,
            assembled_attachment_part_count=0,
            **kwargs,
        )

    def content_without_tool_call_placeholder(
        self,
    ) -> str | list[VoiceTextPart | TextPart | ImagePart | AudioPart | FilePart | MessagePart] | None:
        # 读取模型可见正文，将工具调用专用占位文本按空正文处理。
        if self.role == MessageRole.ASSISTANT and self.tool_calls and isinstance(self.content, str) and self.content.strip() == TOOL_CALL_PLACEHOLDER:
            return None
        return self.content

    def discard_provider_state(self) -> None:
        # 清除消息及工具调用中绑定模型来源的协议状态和推理内容。
        self.reasoning_content = None
        self.provider_metadata = {}
        if self.tool_calls is not None:
            for tool_call in self.tool_calls:
                tool_call.provider_metadata = None

    def for_provider(self, source: dict[str, Any] | None) -> "InternalMessage":
        # 深复制消息，并在来源无法匹配时剥离专属协议状态。
        message = self.model_copy(deep=True)
        if not provider_source_matches(message.provider_metadata, source):
            message.discard_provider_state()
        return message


class InternalResponse(BaseModel):
    message: InternalMessage
    model: str
    usage: dict[str, Any] = PyField(default_factory=dict)
    finish_reason: str | None = None
    finish_details: dict[str, Any] | None = None
    provider_metadata: dict[str, Any] | None = None


class MessageBase(SQLModel):
    session_id: str = Field(index=True, max_length=100)
    uid: str = Field(index=True, max_length=100)
    role: MessageRole = Field(max_length=20)
    type: MessageType = Field(default=MessageType.TEXT, max_length=40)
    content_format: MessageContentFormat = Field(
        default=MessageContentFormat.TEXT,
        sa_column=Column(
            String(20),
            nullable=False,
            server_default=MessageContentFormat.TEXT.value,
        ),
    )
    content: str | None = Field(default=None)
    attachments: list[str] | None = Field(default=None, sa_column=Column(JSON))
    message_references: list[dict[str, Any]] | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    is_processed: bool = Field(default=False)


class Message(MessageBase, table=True):
    __tablename__ = "message"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "uid"],
            ["chat_session.session_id", "chat_session.uid"],
            name="fk_message_session_owner",
            ondelete="CASCADE",
        ),
    )
    id: int | None = Field(default=None, primary_key=True, index=True)
    work_id: int | None = Field(default=None, index=True)
    reasoning_content: str | None = Field(default=None, sa_column=Column(Text))
    provider_metadata: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON))
    profile_id: int = Field()
    environment_prompt: str | None = Field(default=None, sa_column=Column(Text))
    guidance_prompt: str | None = Field(default=None, sa_column=Column(Text))
    model_context_suffix: str | None = Field(default=None, sa_column=Column(Text))
    dedupe_key: str | None = Field(default=None, unique=True, max_length=64)
    audit_record_id: int | None = Field(default=None, index=True)
    audit_tool_call_id: str | None = Field(default=None, index=True, max_length=100)
    content_revision: int = Field(default=0, ge=0)
    created_at: datetime = Field(
        default_factory=get_local_time,
        sa_column=Column(DateTime(timezone=True)),
    )


class MessageCreate(MessageBase):
    profile_id: int
    environment_prompt: str | None = None


class MessageResponse(MessageBase):
    id: int
    reasoning_content: str | None = None
    profile_id: int
    created_at: Any
    content: str | list[Any] | dict[str, Any] | None = None
    model_config = ConfigDict(from_attributes=True)

    @field_validator("content", mode="before")
    @classmethod
    def parse_content(cls, v, info: ValidationInfo):
        # 按消息格式解码多模态正文，并将审计确认 JSON 对象还原为接口结构。
        content_format = info.data.get("content_format", MessageContentFormat.TEXT)
        if isinstance(v, str) and content_format == MessageContentFormat.PARTS:
            parts = decode_message_content(v, content_format)
            if parts is not None:
                return [part.model_dump(mode="json") for part in parts]
        if isinstance(v, str) and info.data.get("type") == MessageType.AUDIT_CONFIRMATION:
            try:
                parsed = json.loads(v)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return v

    @field_validator("created_at", mode="before")
    @classmethod
    def convert_datetime_to_timestamp(cls, v):
        # 将数据库时间对象转换为接口使用的秒级时间戳。
        if isinstance(v, datetime):
            return to_timestamp(v)
        return v


class ChatCompletionRequest(BaseModel):
    message: str | list[VoiceTextPart | TextPart | ImagePart | AudioPart | FilePart | MessagePart]
    attachments: list[str] | None = None
    message_references: list[InternalMessageReference] | None = None
    session_id: str | None = None
    request_id: str | None = None
    stream: bool | None = False
    profile_override_id: int | None = PyField(default=None, gt=0)
    show_tool_calls: bool | None = None
    show_reasoning: bool | None = None
    goal_mode: StrictBool = PyField(default=None)
    max_turns: StrictInt = PyField(default=None, ge=1, le=SESSION_MAX_TURNS_UPPER_BOUND)
    enable_markdown: StrictBool | None = None
