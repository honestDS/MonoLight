"""
配置异步数据库引擎和会话工厂，封装取消时的数据库操作收尾。
提供 SQLite 外层事务支持、MySQL 新连接 InnoDB 会话设置与请求会话依赖，建表及业务数据访问由其他对应模块负责。
"""

import asyncio
import os
import sys
from collections.abc import Awaitable
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import event
from sqlalchemy.engine import Result
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.paths import SQLITE_DB_PATH, TEST_SESSION_DB_PATH, ensure_data_dirs

from .sqlite import configure_sqlite_engine

load_dotenv()


async def _await_cancellation_safe[ResultT](awaitable: Awaitable[ResultT]) -> ResultT:
    # 调用方取消时等待底层操作结束，再向上层传回取消。
    operation = asyncio.ensure_future(awaitable)
    try:
        return await asyncio.shield(operation)
    except asyncio.CancelledError:
        while not operation.done():
            try:
                await asyncio.shield(operation)
            except asyncio.CancelledError:
                continue
        if not operation.cancelled():
            operation.exception()
        raise


class CancellationSafeAsyncSession(AsyncSession):
    async def execute(self, statement: Any, params: Any = None, **kwargs: Any) -> Result[Any]:
        # 执行 SQL，并在取消时等待底层操作完成，返回查询结果。
        return await _await_cancellation_safe(super().execute(statement, params, **kwargs))

    async def scalar(self, statement: Any, params: Any = None, **kwargs: Any) -> Any:
        # 执行标量查询，并等待取消时的底层收尾。
        return await _await_cancellation_safe(super().scalar(statement, params, **kwargs))

    async def commit(self) -> None:
        # 提交当前事务，并等待取消时的提交收尾。
        await _await_cancellation_safe(super().commit())

    async def rollback(self) -> None:
        # 回滚事务，并等待取消时的回滚收尾。
        await _await_cancellation_safe(super().rollback())

    async def close(self) -> None:
        # 关闭会话，并等待取消时的资源释放。
        await _await_cancellation_safe(super().close())


def _configure_mysql_engine(database_engine: AsyncEngine) -> None:
    """为 MySQL 异步引擎注册新连接的 InnoDB 会话设置。"""
    if database_engine.dialect.name != "mysql":
        return

    @event.listens_for(database_engine.sync_engine, "connect")
    def _configure_mysql_connection(dbapi_connection, _connection_record) -> None:
        """为当前 MySQL 连接的新建表设置 InnoDB 默认引擎。"""
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("SET SESSION default_storage_engine=InnoDB")
        finally:
            cursor.close()


ensure_data_dirs()
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    DATABASE_URL = f"sqlite+aiosqlite:///{SQLITE_DB_PATH}"

if "pytest" in sys.modules or os.getenv("PYTEST_CURRENT_TEST"):
    DATABASE_URL = f"sqlite+aiosqlite:///{TEST_SESSION_DB_PATH}"

_engine_kwargs = {
    "echo": False,
    "pool_pre_ping": True,
}
if DATABASE_URL.startswith("sqlite+"):
    _engine_kwargs["connect_args"] = {"timeout": 30}

engine = create_async_engine(DATABASE_URL, **_engine_kwargs)


configure_sqlite_engine(engine)
_configure_mysql_engine(engine)


AsyncSessionLocal = async_sessionmaker(bind=engine, class_=CancellationSafeAsyncSession, expire_on_commit=False)


async def ensure_sqlite_outer_transaction(db: AsyncSession, *, immediate: bool = False) -> None:
    # 仅在 SQLite 尚未进入底层事务时显式开启外层事务，按需使用立即写事务。
    connection = await db.connection()
    if connection.dialect.name != "sqlite":
        return
    raw_connection = await connection.get_raw_connection()
    driver_connection = getattr(raw_connection, "driver_connection", None)
    if driver_connection is None or getattr(driver_connection, "in_transaction", False):
        return
    begin_statement = "BEGIN"
    if immediate:
        begin_statement = "BEGIN IMMEDIATE"
    await connection.exec_driver_sql(begin_statement)


async def get_db():
    # 为请求提供异步会话，并在依赖结束时关闭。
    async with AsyncSessionLocal() as session:
        yield session
