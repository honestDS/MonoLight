"""
为已有数据库创建会话活动摘要并安装 SQLite/MySQL 活动维护机制。
迁移在调用方事务中完成表结构创建、触发器安装和现有会话摘要补齐。
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.session_activity import (
    SessionActivitySummary,
    install_session_activity_triggers,
    refresh_session_activity_summaries,
)

MIGRATION_ID = "20270101_01_add_session_activity_summary"


def _apply_session_activity_summary(sync_connection) -> None:
    """使用同步数据库连接创建摘要表、安装活动触发器并补齐现有会话摘要。"""
    SessionActivitySummary.__table__.create(sync_connection, checkfirst=True)
    install_session_activity_triggers(sync_connection)
    refresh_session_activity_summaries(sync_connection)


async def migrate(session: AsyncSession) -> None:
    """在调用方事务中执行会话活动摘要迁移并保留提交控制。"""
    connection = await session.connection()
    await connection.run_sync(_apply_session_activity_summary)
