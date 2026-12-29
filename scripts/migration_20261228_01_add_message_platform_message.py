"""
负责创建消息平台消息快照表，并复用模型定义维护其数据库结构。
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.message_platform_message import MessagePlatformMessage
from app.providers.database import ensure_sqlite_outer_transaction

MIGRATION_ID = "20261228_01_add_message_platform_message"


async def migrate(session: AsyncSession) -> None:
    """负责在当前迁移会话中创建消息平台消息快照表。"""
    await ensure_sqlite_outer_transaction(session)

    connection = await session.connection()
    await connection.run_sync(MessagePlatformMessage.__table__.create, checkfirst=True)
