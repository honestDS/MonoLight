"""
定义消息平台单条实际收发快照的持久化结构。
保存外部消息与标准消息正文的归属关联，并记录快照随关联数据维护的生命周期。
"""

from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import ForeignKeyConstraint, Text
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlmodel import JSON, Column, DateTime, Field, SQLModel

from app.core.utils.time import get_local_time


class MessagePlatformMessageDirection(StrEnum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


class MessagePlatformMessage(SQLModel, table=True):
    """保存单条消息平台实际收发快照及其关联数据的生命周期记录。"""

    __tablename__ = "message_platform_message"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "uid"],
            ["chat_session.session_id", "chat_session.uid"],
            name="fk_platform_message_session_owner",
            ondelete="CASCADE",
        ),
        {"sqlite_autoincrement": True},
    )

    id: int | None = Field(default=None, primary_key=True)
    uid: str = Field(max_length=50, index=True, foreign_key="user.uid", ondelete="CASCADE")
    platform_id: int = Field(index=True, foreign_key="message_platform.id", ondelete="CASCADE")
    session_id: str | None = Field(default=None, max_length=100, index=True)
    internal_message_id: int | None = Field(
        default=None,
        index=True,
        foreign_key="message.id",
        ondelete="CASCADE",
    )
    direction: MessagePlatformMessageDirection = Field(max_length=20)
    external_message_id: str | None = Field(default=None, sa_type=Text().with_variant(LONGTEXT(), "mysql"))
    external_conversation_id: str | None = Field(default=None, sa_type=Text().with_variant(LONGTEXT(), "mysql"))
    external_sender_id: str | None = Field(default=None, sa_type=Text().with_variant(LONGTEXT(), "mysql"))
    external_key: str | None = Field(default=None, max_length=64, unique=True, index=True)
    message: dict[str, Any] = Field(sa_column=Column(JSON, nullable=False))
    references: list[dict[str, Any]] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    created_at: datetime = Field(
        default_factory=get_local_time,
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True),
    )
