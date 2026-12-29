"""
负责为 message 表新增通用会话引用持久化字段。
"""

from __future__ import annotations

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.providers.database import ensure_sqlite_outer_transaction

MIGRATION_ID = "20261228_02_add_message_references"


async def migrate(session: AsyncSession) -> None:
    """负责为 message 表添加可空的消息引用 JSON 列。"""
    await ensure_sqlite_outer_transaction(session)

    connection = await session.connection()
    columns = await connection.run_sync(lambda sync_connection: inspect(sync_connection).get_columns("message"))
    if any(column["name"] == "message_references" for column in columns):
        return

    await connection.execute(text("ALTER TABLE message ADD COLUMN message_references JSON"))
