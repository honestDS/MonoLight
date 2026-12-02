from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.providers.database import ensure_sqlite_outer_transaction

MIGRATION_ID = "20261202_01_add_terminal_creator_work_v1"


async def migrate(session: AsyncSession) -> None:
    await ensure_sqlite_outer_transaction(session)
    connection = await session.connection()

    def _inspect_table(sync_connection) -> set[str] | None:
        inspector = inspect(sync_connection)
        if not inspector.has_table("terminal_session"):
            return None
        return {str(column["name"]) for column in inspector.get_columns("terminal_session")}

    columns = await connection.run_sync(_inspect_table)
    if columns is None:
        return

    if "creator_work_id" not in columns:
        await session.execute(text("ALTER TABLE terminal_session ADD COLUMN creator_work_id INTEGER NULL"))
    if "creator_work_identity" not in columns:
        await session.execute(text("ALTER TABLE terminal_session ADD COLUMN creator_work_identity VARCHAR(160) NULL"))
