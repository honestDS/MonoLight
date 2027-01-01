"""
定义会话活动派生摘要表。
摘要保存会话活动记录与版本字段，变更由事务内写入流程登记，读取流程按需获取摘要。
"""

from datetime import datetime

from sqlalchemy import BigInteger, Boolean, ForeignKeyConstraint, Integer
from sqlmodel import Column, DateTime, Field, SQLModel

from .background_task import BackgroundTask
from .profile import Profile
from .session import ChatSession
from .session_reply_stream_event import SessionReplyStreamEvent
from .session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus
from .subagent import Subagent, SubagentWork


class SessionActivitySummary(SQLModel, table=True):
    """保存会话活动、完成结果、回复阶段和上下文总结状态的派生摘要。"""

    __tablename__ = "session_activity_summary"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "uid"],
            ["chat_session.session_id", "chat_session.uid"],
            name="fk_session_activity_summary_session_owner",
            ondelete="CASCADE",
        ),
    )

    session_id: str = Field(primary_key=True, max_length=100)
    uid: str = Field(max_length=100)
    is_loading: bool = Field(default=False, sa_column=Column(Boolean, nullable=False, server_default="0"))
    is_reply_running: bool = Field(default=False, sa_column=Column(Boolean, nullable=False, server_default="0"))
    is_context_summarizing: bool = Field(default=False, sa_column=Column(Boolean, nullable=False, server_default="0"))
    is_running: bool = Field(default=False, sa_column=Column(Boolean, nullable=False, server_default="0"))
    completed_message_id: int | None = Field(default=None)
    completed_status: SessionReplyWorkStatus | None = Field(default=None, max_length=30)
    reply_work_id: int | None = Field(default=None)
    reply_work_sequence_no: int | None = Field(default=None)
    reply_event_sequence_no: int = Field(default=0, sa_column=Column(Integer, nullable=False, server_default="0"))
    reply_phase: str | None = Field(default=None, max_length=40)
    reply_revision_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True)))
    revision: int = Field(default=0, sa_column=Column(BigInteger, nullable=False, server_default="0"))
    calculated_revision: int = Field(default=0, sa_column=Column(BigInteger, nullable=False, server_default="0"))
    time_revision: int = Field(default=0, sa_column=Column(BigInteger, nullable=False, server_default="0"))


for _source_table in (
    ChatSession,
    SessionReplyWorkItem,
    SessionReplyStreamEvent,
    BackgroundTask,
    SubagentWork,
    Subagent,
    Profile,
):
    SessionActivitySummary.__table__.add_is_dependent_on(_source_table.__table__)
