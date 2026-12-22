import asyncio
import errno
import os
import shutil
from pathlib import Path

from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from app.core.constants import ERR_DATABASE_TYPE_UNSUPPORTED
from app.core.i18n import t

MIGRATION_ID = "20261221_02_compact_database"


async def _checkpoint_wal(connection: AsyncConnection) -> None:
    result = await connection.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)")
    if result.one()[0] != 0:
        raise OSError(errno.EBUSY, os.strerror(errno.EBUSY))


async def _check_free_space(connection: AsyncConnection) -> None:
    databases = await connection.exec_driver_sql("PRAGMA database_list")
    database_path = ""
    for _, name, path in databases:
        if name == "main":
            database_path = path
            break
    if not database_path:
        return

    page_size = (await connection.exec_driver_sql("PRAGMA page_size")).scalar_one()
    page_count = (await connection.exec_driver_sql("PRAGMA page_count")).scalar_one()
    free_space = (await asyncio.to_thread(shutil.disk_usage, Path(database_path).parent)).free
    if free_space < page_size * page_count * 2:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), database_path)


async def _compact_sqlite(connection: AsyncConnection) -> None:
    await _checkpoint_wal(connection)
    await _check_free_space(connection)
    await connection.exec_driver_sql("VACUUM")
    await _checkpoint_wal(connection)


async def _compact_mysql(connection: AsyncConnection) -> None:
    table_names = await connection.run_sync(lambda sync_connection: inspect(sync_connection).get_table_names())
    for table_name in table_names:
        quoted_name = connection.dialect.identifier_preparer.quote_identifier(table_name)
        statement = f"OPTIMIZE TABLE {quoted_name}"
        rows = (await connection.exec_driver_sql(statement)).mappings().all()
        has_success = False
        for row in rows:
            if row["Msg_type"] == "error" or (row["Msg_type"] == "status" and row["Msg_text"] not in {"OK", "Table is already up to date"}):
                raise OperationalError(statement, None, RuntimeError(row["Msg_text"]))
            if row["Msg_type"] == "status":
                has_success = True
        if not has_success:
            raise OperationalError(statement, None, RuntimeError(str(rows)))


async def migrate(session: AsyncSession) -> None:
    dialect_name = session.get_bind().dialect.name
    if dialect_name not in {"sqlite", "mysql"}:
        raise RuntimeError(t(ERR_DATABASE_TYPE_UNSUPPORTED, database_type=dialect_name))

    bind = session.bind
    if isinstance(bind, AsyncConnection):
        bind = bind.engine

    # Release the runner's read transaction before opening the compaction connection.
    await session.commit()
    async with bind.connect() as connection:
        await connection.execution_options(isolation_level="AUTOCOMMIT")
        if dialect_name == "sqlite":
            await _compact_sqlite(connection)
            return
        await _compact_mysql(connection)
