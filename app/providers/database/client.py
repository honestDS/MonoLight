import asyncio
import os
import sys
from collections.abc import Awaitable
from typing import Any

from dotenv import load_dotenv
from sqlalchemy.engine import Result
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.paths import SQLITE_DB_PATH, TEST_SESSION_DB_PATH, ensure_data_dirs

from .sqlite import configure_sqlite_engine

load_dotenv()


async def _await_cancellation_safe[ResultT](awaitable: Awaitable[ResultT]) -> ResultT:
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
        return await _await_cancellation_safe(super().execute(statement, params, **kwargs))

    async def scalar(self, statement: Any, params: Any = None, **kwargs: Any) -> Any:
        return await _await_cancellation_safe(super().scalar(statement, params, **kwargs))

    async def commit(self) -> None:
        await _await_cancellation_safe(super().commit())

    async def rollback(self) -> None:
        await _await_cancellation_safe(super().rollback())

    async def close(self) -> None:
        await _await_cancellation_safe(super().close())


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


AsyncSessionLocal = async_sessionmaker(bind=engine, class_=CancellationSafeAsyncSession, expire_on_commit=False)


async def ensure_sqlite_outer_transaction(db: AsyncSession, *, immediate: bool = False) -> None:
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
    async with AsyncSessionLocal() as session:
        yield session
