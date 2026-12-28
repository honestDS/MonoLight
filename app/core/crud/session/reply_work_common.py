"""
会话回复工作项通用筛选、子代理看板版本与工作变更通知辅助函数。
"""

from typing import Any

from sqlalchemy import case, false, func, or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.crud.session.subagent_revision import bump_subagent_board_revisions
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkCategory,
    SessionReplyWorkItem,
    SessionReplyWorkType,
)


def _work_category_expression(table: Any) -> Any:
    # 表达工作分类的数据库筛选条件。
    return case(
        (
            table.c.work_type == SessionReplyWorkType.AGENT_WORK,
            case(
                (
                    table.c.source_type == SessionReplySourceType.PARENT_WORK,
                    SessionReplyWorkCategory.SUBAGENT.value,
                ),
                else_=SessionReplyWorkCategory.SCHEDULED_TASK.value,
            ),
        ),
        else_=func.coalesce(
            table.c.execution_state["work_category"].as_string(),
            SessionReplyWorkCategory.FOREGROUND.value,
        ),
    )


def _dispatch_scope_conditions(
    *,
    session_ids: set[str] | None,
    profile_ids: set[int] | None,
) -> list[Any]:
    # 表达指定调度范围的数据库筛选条件。
    if session_ids is None and profile_ids is None:
        return []
    conditions: list[Any] = []
    if session_ids:
        conditions.append(SessionReplyWorkItem.session_id.in_(session_ids))
    if profile_ids:
        conditions.append(SessionReplyWorkItem.profile_id.in_(profile_ids))
    if not conditions:
        return [false()]
    return [or_(*conditions)]


def _is_subagent_board_review() -> Any:
    # 读取子代理看板复核标记的数据库筛选条件。
    return SessionReplyWorkItem.execution_state["subagent_board_review_pending"].as_boolean().is_(True)


async def _bump_subagent_board_revision_for_work(db: AsyncSession, work_id: int) -> None:
    # 更新指定工作的子代理看板版本。
    result = await db.execute(
        select(SessionReplyWorkItem.session_id).where(
            SessionReplyWorkItem.id == work_id,
            SessionReplyWorkItem.subagent_id.is_not(None),
        )
    )
    session_id = result.scalar_one_or_none()
    if session_id is None:
        return
    await bump_subagent_board_revisions(db, [session_id])


async def _notify_work_change(
    db: AsyncSession,
    *,
    work_id: int | None = None,
    uid: str | None = None,
    session_id: str | None = None,
    profile_id: int | None = None,
    event: str = "capacity",
) -> None:
    # 登记工作变更通知，交由事务提交后发送。
    resource_type: str | None = None
    resource_id: int | None = None
    work_scope = None
    if work_id is not None:
        resource_type = "session_reply_work"
        resource_id = work_id
    if work_id is not None and (uid is None or session_id is None):
        result = await db.execute(select(SessionReplyWorkItem.uid, SessionReplyWorkItem.session_id).where(SessionReplyWorkItem.id == work_id))
        work_scope = result.first()
    if work_scope is not None:
        uid, session_id = work_scope
    notify_after_commit(
        db,
        NotificationTopic.SESSION_REPLY,
        event=event,
        resource_type=resource_type,
        resource_id=resource_id,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
    )
