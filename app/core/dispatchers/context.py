"""
分发上下文结构与构建函数。

负责承载分发模式、来源、用户会话配置及工具任务身份，
携带允许访问的知识库范围，支持工具执行承接。
"""

from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.profile import Profile

DispatchMode = Literal["interactive", "scheduled", "background"]


@dataclass(slots=True)
class DispatchContext:
    mode: DispatchMode
    source: str
    uid: str
    session_id: str
    profile: Profile
    db: AsyncSession | None = None
    tool_call_id: str | None = None
    task_id: int | None = None
    allowed_knowledge_base_ids: list[int] = field(default_factory=list)
    source_message_id: int | None = None

    @property
    def is_background(self) -> bool:
        # 返回后台分发模式标记
        return self.mode == "background"


def build_background_dispatch_context(
    *,
    uid: str,
    session_id: str,
    profile: Profile,
    db: AsyncSession | None = None,
    tool_call_id: str | None = None,
    source_message_id: int | None = None,
    task_id: int | None = None,
    source: str = "background_task",
    allowed_knowledge_base_ids: list[int] | None = None,
) -> DispatchContext:
    """组装固定后台模式的工具与任务上下文，保留传入归属、配置及知识库范围。"""
    return DispatchContext(
        mode="background",
        source=source,
        uid=uid,
        session_id=session_id,
        profile=profile,
        db=db,
        tool_call_id=tool_call_id,
        source_message_id=source_message_id,
        task_id=task_id,
        allowed_knowledge_base_ids=allowed_knowledge_base_ids or [],
    )


def build_dispatch_context(
    *,
    mode: DispatchMode,
    source: str,
    uid: str,
    session_id: str,
    profile: Profile,
    db: AsyncSession | None = None,
    tool_call_id: str | None = None,
    source_message_id: int | None = None,
    task_id: int | None = None,
    allowed_knowledge_base_ids: list[int] | None = None,
) -> DispatchContext:
    """依指定模式与来源组装上下文，保留传入归属、配置及知识库范围。"""
    return DispatchContext(
        mode=mode,
        source=source,
        uid=uid,
        session_id=session_id,
        profile=profile,
        db=db,
        tool_call_id=tool_call_id,
        source_message_id=source_message_id,
        task_id=task_id,
        allowed_knowledge_base_ids=allowed_knowledge_base_ids or [],
    )
