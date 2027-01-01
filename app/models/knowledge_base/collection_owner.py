"""保存知识库集合归属与清理状态。

事务维护由数据访问层处理。
"""

from datetime import datetime

from sqlalchemy import Integer, Text
from sqlmodel import Column, DateTime, Field, SQLModel

from app.core.utils.time import get_local_time


class KnowledgeBaseCollectionOwner(SQLModel, table=True):
    __tablename__ = "knowledge_base_collection_owner"

    collection_name: str = Field(primary_key=True, max_length=255)
    knowledge_base_id: int | None = Field(
        default=None,
        index=True,
        foreign_key="knowledge_base.id",
        ondelete="SET NULL",
    )
    cleanup_revision: int = Field(
        default=0,
        sa_column=Column(Integer, nullable=False, server_default="0"),
    )
    cleanup_attempt_count: int = Field(default=0, ge=0)
    cleanup_error: str | None = Field(default=None, sa_column=Column(Text))
    created_at: datetime | None = Field(default_factory=get_local_time, sa_column=Column(DateTime(timezone=True)))
    updated_at: datetime | None = Field(
        default_factory=get_local_time,
        sa_column=Column(DateTime(timezone=True), onupdate=get_local_time),
    )
