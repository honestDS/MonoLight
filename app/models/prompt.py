"""
定义按用户归属保存的提示词库及其接口数据结构。
声明用户与名称的唯一约束，并区分创建、更新和查询时的字段要求。
"""

from datetime import (
    datetime,
)

from pydantic import ConfigDict
from sqlalchemy import (
    UniqueConstraint,
)
from sqlmodel import (
    Column,
    DateTime,
    Field,
    SQLModel,
)

from app.core.utils.time import get_local_time


class PromptBase(SQLModel):
    # Allow empty string in base to maintain compatibility with legacy database records
    uid: str | None = Field(default=None, index=True, max_length=50)
    name: str = Field(index=True, nullable=False, min_length=1, max_length=100)
    content: str = Field(nullable=False)


class PromptLibrary(PromptBase, table=True):
    __tablename__ = "prompt"
    __table_args__ = (UniqueConstraint("uid", "name", name="uq_prompt_uid_name"),)
    id: int | None = Field(default=None, primary_key=True, index=True)
    created_at: datetime = Field(
        default_factory=get_local_time,
        sa_column=Column(DateTime(timezone=True)),
    )


class PromptCreate(PromptBase):
    # Enforce strict validation only during creation
    content: str = Field(..., min_length=1)


class PromptUpdate(SQLModel):
    uid: str | None = Field(default=None, min_length=1, max_length=50)
    name: str | None = Field(None, min_length=1, max_length=100)
    content: str | None = Field(None, min_length=1)


class PromptResponse(PromptBase):
    id: int
    created_at: datetime
    username: str | None = None
    model_config = ConfigDict(from_attributes=True)
