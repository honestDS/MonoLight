"""
定义后台工具任务及结果回复的持久化和接口数据结构。
保存任务归属、参数、执行结果、运行占用与回复状态，供任务管理和查询使用。
"""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import ConfigDict
from sqlmodel import JSON, Column, DateTime, Field, SQLModel

from app.core.utils.time import get_local_time


class BackgroundTaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class BackgroundTaskReplyMode(StrEnum):
    SUMMARY = "summary"
    RESUME_AGENT = "resume_agent"
    RESUME_ORIGIN = "resume_origin"


class BackgroundTaskReplyStatus(StrEnum):
    NONE = "none"
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class BackgroundTaskBase(SQLModel):
    uid: str = Field(index=True, max_length=100)
    session_id: str = Field(index=True, max_length=100)
    profile_id: int = Field(index=True)
    tool_call_id: str = Field(index=True, max_length=100)
    tool_name: str = Field(index=True, max_length=100)
    status: BackgroundTaskStatus = Field(default=BackgroundTaskStatus.PENDING, index=True, max_length=20)
    arguments: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    result: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON))
    error: str | None = Field(default=None)
    auto_reply: bool = Field(default=True)
    reply_status: BackgroundTaskReplyStatus = Field(default=BackgroundTaskReplyStatus.NONE, index=True, max_length=20)
    locked_by: str | None = Field(default=None, index=True, max_length=100)
    lock_until: int | None = Field(default=None, index=True)
    reply_locked_by: str | None = Field(default=None, index=True, max_length=100)
    reply_lock_until: int | None = Field(default=None, index=True)
    attempt_count: int = Field(default=0, ge=0)
    extra: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    audit_record_id: int | None = Field(default=None, index=True)
    audit_execution_record_id: int | None = Field(default=None, unique=True, index=True)


class BackgroundTask(BackgroundTaskBase, table=True):
    __tablename__ = "background_task"

    id: int | None = Field(default=None, primary_key=True, index=True)
    created_at: datetime = Field(default_factory=get_local_time, sa_column=Column(DateTime(timezone=True), index=True))
    started_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True)))
    finished_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True), index=True))


class BackgroundTaskCreate(BackgroundTaskBase):
    pass


class BackgroundTaskResponse(SQLModel):
    id: int
    uid: str
    session_id: str
    profile_id: int
    tool_call_id: str
    tool_name: str
    status: BackgroundTaskStatus
    result: dict[str, Any] | None = None
    error: str | None = None
    auto_reply: bool
    reply_status: BackgroundTaskReplyStatus
    attempt_count: int
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    model_config = ConfigDict(from_attributes=True, extra="ignore")
