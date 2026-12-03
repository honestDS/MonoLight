import sqlite3

from sqlalchemy import event
from sqlalchemy.exc import DatabaseError
from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.constants import ERR_SQLITE_DATABASE_INTEGRITY_FAILED, SQLITE_INTEGRITY_MAX_ERRORS
from app.core.i18n import t
from app.sqlite_runtime import validate_sqlite_version
from app.sqlite_runtime.platforms import detect_sqlite_component


def configure_sqlite_engine(database_engine: AsyncEngine) -> None:
    if database_engine.dialect.name != "sqlite":
        return

    component = detect_sqlite_component()

    @event.listens_for(database_engine.sync_engine, "connect")
    def _configure_sqlite_connection(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("SELECT sqlite_version(), sqlite_source_id()")
            version, source_id = cursor.fetchone()
            validate_sqlite_version(version, source_id, component=component)
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()


async def check_sqlite_integrity(database_engine: AsyncEngine) -> None:
    if database_engine.dialect.name != "sqlite":
        return

    results: list[str] = []
    try:
        async with database_engine.connect() as connection:
            result = await connection.exec_driver_sql(f"PRAGMA integrity_check({SQLITE_INTEGRITY_MAX_ERRORS})")
            results = [row[0] for row in result.fetchmany(SQLITE_INTEGRITY_MAX_ERRORS)]
    except DatabaseError as error:
        error_code = getattr(error.orig, "sqlite_errorcode", None)
        if isinstance(error_code, int) and (error_code & 0xFF) in (
            sqlite3.SQLITE_CORRUPT,
            sqlite3.SQLITE_NOTADB,
        ):
            raise RuntimeError(t(ERR_SQLITE_DATABASE_INTEGRITY_FAILED, details=str(error.orig))) from error
        raise

    if results != ["ok"]:
        raise RuntimeError(t(ERR_SQLITE_DATABASE_INTEGRITY_FAILED, details="; ".join(results)))
