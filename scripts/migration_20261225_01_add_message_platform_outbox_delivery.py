from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncSession

MIGRATION_ID = "20261225_01_add_message_platform_outbox_delivery"

_TABLE_NAME = "message_platform_outbox"
_COLUMN_NAME = "delivery"
_INDEX_NAME = "ix_message_platform_outbox_delivery"


async def _table_columns(session: AsyncSession) -> set[str] | None:
    connection = await session.connection()

    def _inspect_table(sync_connection) -> set[str] | None:
        inspector = inspect(sync_connection)
        if _TABLE_NAME not in inspector.get_table_names():
            return None
        return {str(column["name"]) for column in inspector.get_columns(_TABLE_NAME)}

    return await connection.run_sync(_inspect_table)


async def migrate(session: AsyncSession) -> None:
    columns = await _table_columns(session)
    if columns is None:
        return

    if _COLUMN_NAME not in columns:
        await session.execute(text(f"ALTER TABLE {_TABLE_NAME} ADD COLUMN {_COLUMN_NAME} VARCHAR(20) NOT NULL DEFAULT 'PRIMARY'"))

    connection = await session.connection()
    if connection.dialect.name != "mysql":
        await session.execute(text(f"CREATE INDEX IF NOT EXISTS {_INDEX_NAME} ON {_TABLE_NAME} ({_COLUMN_NAME})"))
        return

    index_rows = await session.execute(
        text(
            """
            SELECT 1
            FROM information_schema.statistics
            WHERE table_schema = DATABASE()
              AND table_name = :table_name
              AND index_name = :index_name
            LIMIT 1
            """
        ),
        {"table_name": _TABLE_NAME, "index_name": _INDEX_NAME},
    )
    if index_rows.scalar() is not None:
        return

    await session.execute(text(f"CREATE INDEX {_INDEX_NAME} ON {_TABLE_NAME} ({_COLUMN_NAME})"))
