"""
定义会话归属、配置选择和上下文状态的持久化结构。
保存平台来源、展示选项、摘要版本、模型请求信息和已读进度，并声明会话关联键。
"""

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Index
from sqlmodel import Column, DateTime, Field, SQLModel, UniqueConstraint

from app.core.constants import (
    DEFAULT_SESSION_GOAL_MODE,
    DEFAULT_SESSION_MAX_TURNS,
    SESSION_MAX_TURNS_UPPER_BOUND,
)
from app.core.utils.time import get_local_time


class ChatSession(SQLModel, table=True):
    """
    会话元数据表，用于存储 LLM 生成的标题等信息。
    Message 等会话子表通过 (session_id, uid) 复合外键关联。
    """

    __tablename__ = "chat_session"
    __table_args__ = (
        UniqueConstraint("session_id", "uid", name="uq_chat_session_session_uid"),
        Index(
            "ix_chat_session_platform_user",
            "uid",
            "message_platform_id",
            "message_platform_user_id",
            "created_at",
        ),
    )

    session_id: str = Field(primary_key=True, max_length=100, index=True)
    uid: str = Field(index=True, max_length=100)
    profile_id: int | None = Field(default=None, index=True)
    profile_override_id: int | None = Field(
        default=None,
        gt=0,
        index=True,
        foreign_key="profile.id",
        ondelete="RESTRICT",
    )
    source: str = Field(default="http", max_length=50, index=True)
    message_platform_id: int | None = Field(
        default=None,
        description="消息平台实例标识，用于会话来源追溯",
    )
    message_platform_user_id: str | None = Field(
        default=None,
        max_length=255,
        description="平台侧接收用户标识，用于会话来源追溯",
    )
    reply_target_source: str = Field(
        default="http",
        max_length=50,
        index=True,
        description="历史兼容字段，当前不参与会话来源判断、消息投递或网页通信模式切换",
    )
    title: str | None = Field(default=None, max_length=255)
    enable_markdown: bool = Field(default=False)
    stream_llm_request: bool | None = Field(
        default=None,
        description="会话模型请求是否流式；空值兼容历史外部会话的平台配置",
    )
    goal_mode: bool = Field(default=DEFAULT_SESSION_GOAL_MODE)
    max_turns: int = Field(default=DEFAULT_SESSION_MAX_TURNS, ge=1, le=SESSION_MAX_TURNS_UPPER_BOUND)
    show_tool_calls: bool = Field(default=True)
    show_reasoning: bool = Field(default=True)
    context_summary: str | None = Field(default=None)
    context_summary_message_id: int | None = Field(default=None, index=True)
    context_summary_revision: int = Field(default=0, ge=0)
    context_content_revision: int = Field(default=0, ge=0)
    llm_request_metadata: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON))
    llm_request_metadata_work_sequence_no: int | None = Field(default=None, index=True)
    llm_request_metadata_event_sequence_no: int | None = Field(default=None)
    created_at: datetime = Field(
        default_factory=get_local_time,
        sa_column=Column(DateTime(timezone=True)),
    )
    latest_message_id: int | None = Field(
        default=None,
        description="会话全部入库消息的最大编号",
    )
    last_message_at: datetime | None = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True)),
        description="会话全部入库消息 created_at 的最大值",
    )
    last_read_message_id: int | None = Field(
        default=None,
        description="会话所属用户在网页端确认已读的最大消息编号，仅单调递增",
    )
    last_read_at: datetime | None = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True)),
        description="会话所属用户的已读消息编号最近一次向前推进的时间",
    )
