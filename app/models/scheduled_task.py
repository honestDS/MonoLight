"""
定义会话绑定的定时任务、调度状态及接口响应结构。
保存间隔或 Cron 规则、执行时间和次数，并提供响应时间的时区处理。
"""

from datetime import datetime
from enum import StrEnum

from pydantic import ConfigDict, field_serializer
from sqlalchemy import ForeignKeyConstraint
from sqlmodel import Column, DateTime, Field, SQLModel

from app.core.utils.time import get_local_time


class ScheduledTaskStatus(StrEnum):
    ENABLED = "enabled"
    DISABLED = "disabled"


class ScheduledTaskBase(SQLModel):
    name: str = Field(index=True, max_length=100)
    uid: str = Field(index=True, max_length=100)
    session_id: str = Field(index=True, max_length=100)
    message: str
    interval_seconds: int | None = Field(default=None, ge=60)
    cron_expression: str | None = Field(default=None, max_length=255)
    timezone: str | None = Field(default=None, max_length=100)
    run_once: bool = Field(default=False)
    status: ScheduledTaskStatus = Field(default=ScheduledTaskStatus.ENABLED, index=True, max_length=20)
    next_run_at: datetime = Field(default_factory=get_local_time, sa_column=Column(DateTime(timezone=True), index=True))
    last_run_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True)))
    last_message_id: int | None = Field(default=None, index=True)
    run_count: int = Field(default=0, ge=0)


class ScheduledTask(ScheduledTaskBase, table=True):
    __tablename__ = "scheduled_task"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "uid"],
            ["chat_session.session_id", "chat_session.uid"],
            name="fk_scheduled_task_session_owner",
            ondelete="CASCADE",
        ),
    )

    id: int | None = Field(default=None, primary_key=True, index=True)
    created_at: datetime = Field(default_factory=get_local_time, sa_column=Column(DateTime(timezone=True), index=True))
    updated_at: datetime = Field(default_factory=get_local_time, sa_column=Column(DateTime(timezone=True)))


class ScheduledTaskCreate(ScheduledTaskBase):
    pass


class ScheduledTaskResponse(ScheduledTaskBase):
    id: int
    created_at: datetime
    updated_at: datetime
    username: str | None = None
    model_config = ConfigDict(from_attributes=True)

    @field_serializer(
        "next_run_at",
        "last_run_at",
        "created_at",
        "updated_at",
        when_used="json",
    )
    def serialize_datetime(self, value: datetime | None) -> datetime | None:
        # 为 JSON 输出补齐无时区时间的本地时区，已带时区的值保持原样。
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=get_local_time().tzinfo)
        return value
