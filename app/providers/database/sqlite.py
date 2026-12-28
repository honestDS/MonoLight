"""说明 SQLite 连接参数与版本校验、数据库完整性检查及启动恢复协调职责。

本模块负责注册 SQLite 连接初始化配置、执行完整性校验，并在启动阶段协调损坏数据库的释放、恢复与复查；实际的损坏文件恢复由 sqlite_recovery 模块执行。
"""

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.exc import DatabaseError
from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.constants import ERR_SQLITE_DATABASE_INTEGRITY_FAILED, SQLITE_INTEGRITY_MAX_ERRORS
from app.core.i18n import t
from app.sqlite_runtime import validate_sqlite_version
from app.sqlite_runtime.platforms import detect_sqlite_component


class SQLiteIntegrityError(RuntimeError):
    pass


def _file_database_path(database_engine: AsyncEngine) -> Path | None:
    # 识别普通磁盘 SQLite 库路径，并排除内存库和 URI 连接。
    database = database_engine.url.database
    if database_engine.dialect.name != "sqlite" or not database or database == ":memory:" or database.startswith("file:") or database_engine.url.query.get("uri") in (True, "true", "1"):
        return None
    return Path(database)


def _check_sqlite_file_integrity(path: Path) -> None:
    # 以只查询方式检查现有文件完整性，保留 WAL 并在损坏时抛出专用异常。
    try:
        with closing(
            sqlite3.connect(
                path.resolve().as_uri() + "?mode=rw",
                uri=True,
                timeout=30,
                isolation_level=None,
            )
        ) as connection:
            # 仅查询且关闭时保留 WAL；mode=ro 解析 schema 会省略 CHECK 约束校验。
            connection.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
            connection.execute("PRAGMA query_only=ON")
            result = connection.execute(f"PRAGMA integrity_check({SQLITE_INTEGRITY_MAX_ERRORS})")
            results = [row[0] for row in result.fetchmany(SQLITE_INTEGRITY_MAX_ERRORS)]
    except sqlite3.DatabaseError as error:
        error_code = getattr(error, "sqlite_errorcode", None)
        if isinstance(error_code, int) and (error_code & 0xFF) in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            raise SQLiteIntegrityError(t(ERR_SQLITE_DATABASE_INTEGRITY_FAILED, details=str(error))) from error
        raise

    if results != ["ok"]:
        raise SQLiteIntegrityError(t(ERR_SQLITE_DATABASE_INTEGRITY_FAILED, details="; ".join(results)))


def configure_sqlite_engine(database_engine: AsyncEngine) -> None:
    # 为 SQLite 引擎注册连接初始化事件。
    if database_engine.dialect.name != "sqlite":
        return

    component = detect_sqlite_component()

    @event.listens_for(database_engine.sync_engine, "connect")
    def _configure_sqlite_connection(dbapi_connection, _connection_record) -> None:
        # 校验 SQLite 版本与来源，并配置 WAL、同步、等待和外键选项。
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
    # 通过异步引擎检查 SQLite 完整性，并将损坏结果转换为专用异常。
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
            raise SQLiteIntegrityError(t(ERR_SQLITE_DATABASE_INTEGRITY_FAILED, details=str(error.orig))) from error
        raise

    if results != ["ok"]:
        raise SQLiteIntegrityError(t(ERR_SQLITE_DATABASE_INTEGRITY_FAILED, details="; ".join(results)))


async def prepare_sqlite_database(database_engine: AsyncEngine) -> None:
    # 启动前校验 SQLite，磁盘文件损坏时释放连接、调用恢复并复查。
    path = _file_database_path(database_engine)
    try:
        if path is None or not await asyncio.to_thread(path.is_file):
            await check_sqlite_integrity(database_engine)
            return
        await asyncio.to_thread(_check_sqlite_file_integrity, path)
    except SQLiteIntegrityError:
        if path is None:
            raise

        await database_engine.dispose()
        from .sqlite_recovery import recover_sqlite_database

        await asyncio.to_thread(recover_sqlite_database, path)
        await check_sqlite_integrity(database_engine)
