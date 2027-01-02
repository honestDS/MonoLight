"""验证 MySQL 启动初始化在建表或建索引中断后恢复唯一约束。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import event, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.schema import CreateIndex, CreateTable
from sqlmodel import select

import app.providers.database.bootstrap as bootstrap
from app.core import paths
from app.core.constants import (
    SETUP_ADMIN_UID_KEY,
    SETUP_STATUS_KEY,
    SETUP_STATUS_PENDING,
)
from app.core.crud.system.setting import DEFAULT_SYSTEM_SETTINGS
from app.models.system_setting import SystemSetting
from app.models.user import User
from app.providers.database.client import (
    CancellationSafeAsyncSession,
    _configure_mysql_engine,
)

_MYSQL_BOOTSTRAP_URL_ENV = "MONOLIGH_TEST_MYSQL_BOOTSTRAP_URL"
_MYSQL_BOOTSTRAP_ALLOWED_DATABASE_ENV = "MONOLIGH_TEST_MYSQL_BOOTSTRAP_ALLOWED_DATABASE"
_MYSQL_BOOTSTRAP_LOCK_NAME = "monolight-test-bootstrap-schema"
_BASELINE_SCRIPT_NAME = "migration_001_mysql_bootstrap_baseline.py"
_BASELINE_MIGRATION_ID = "mysql_bootstrap_baseline_001"


def _write_baseline_migration(migration_scripts_dir: Path) -> None:
    """写入仅供全新部署登记的临时基线迁移。"""
    (migration_scripts_dir / _BASELINE_SCRIPT_NAME).write_text(
        """
MIGRATION_ID = "mysql_bootstrap_baseline_001"


async def migrate(session):
    raise RuntimeError("baseline migration function must not execute")


raise RuntimeError("baseline migration module must not be imported")
""".lstrip(),
        encoding="utf-8",
    )


def _interrupt_after_user_ddl(boundary: str):
    """创建在用户表目标 DDL 成功后中断初始化的 SQLAlchemy 监听器。"""

    def _after_cursor_execute(
        _connection,
        _cursor,
        _statement,
        _parameters,
        execution_context,
        _executemany,
    ) -> None:
        """识别用户表建表或建索引完成事件并抛出中断异常。"""
        compiled = getattr(execution_context, "compiled", None)
        ddl_statement = getattr(compiled, "statement", None)
        if boundary == "table" and isinstance(ddl_statement, CreateTable) and ddl_statement.element.name == User.__tablename__:
            raise RuntimeError("bootstrap interrupted")
        if boundary == "index" and isinstance(ddl_statement, CreateIndex) and ddl_statement.element.table.name == User.__tablename__:
            raise RuntimeError("bootstrap interrupted")

    return _after_cursor_execute


async def _drop_authorized_mysql_tables(connection: AsyncConnection, engine: AsyncEngine) -> None:
    """在已授权的初始空库中逐表删除测试对象并恢复外键检查。"""
    try:
        await connection.execute(text("SET SESSION FOREIGN_KEY_CHECKS=0"))
        table_names = await connection.run_sync(lambda sync_connection: inspect(sync_connection).get_table_names())
        identifier_preparer = engine.sync_engine.dialect.identifier_preparer
        for table_name in sorted(table_names):
            await connection.execute(text(f"DROP TABLE {identifier_preparer.quote(table_name)}"))
        await connection.commit()
    finally:
        await connection.execute(text("SET SESSION FOREIGN_KEY_CHECKS=1"))
        await connection.commit()


@pytest_asyncio.fixture
async def mysql_bootstrap_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AsyncEngine, async_sessionmaker[CancellationSafeAsyncSession]]:
    """创建锁定且独立的 MySQL 初始化测试库，并在授权范围内清理测试表。"""
    raw_url = os.getenv(_MYSQL_BOOTSTRAP_URL_ENV)
    if not raw_url:
        pytest.skip(f"{_MYSQL_BOOTSTRAP_URL_ENV} is not configured")

    url = make_url(raw_url)
    if url.get_backend_name() != "mysql":
        pytest.fail(f"{_MYSQL_BOOTSTRAP_URL_ENV} must use a MySQL URL")
    if url.get_driver_name() not in {"aiomysql", "asyncmy"}:
        pytest.fail(f"{_MYSQL_BOOTSTRAP_URL_ENV} must use an async MySQL driver")
    if not url.database or "test" not in url.database.lower():
        pytest.fail(f"{_MYSQL_BOOTSTRAP_URL_ENV} database name must contain 'test'")
    allowed_database = os.getenv(_MYSQL_BOOTSTRAP_ALLOWED_DATABASE_ENV, "")
    if allowed_database != url.database:
        pytest.fail(f"{_MYSQL_BOOTSTRAP_ALLOWED_DATABASE_ENV} must exactly match the database name")

    migration_scripts_dir = tmp_path / "migrations"
    migration_scripts_dir.mkdir()
    _write_baseline_migration(migration_scripts_dir)
    monkeypatch.setattr(paths, "SKILLS_DIR", tmp_path / "data" / "skills")

    engine: AsyncEngine | None = None
    lock_connection: AsyncConnection | None = None
    lock_acquired = False
    cleanup_authorized = False
    try:
        engine = create_async_engine(
            raw_url,
            pool_pre_ping=True,
            pool_size=8,
            max_overflow=0,
        )
        _configure_mysql_engine(engine)
        session_factory = async_sessionmaker(
            engine,
            class_=CancellationSafeAsyncSession,
            expire_on_commit=False,
        )
        monkeypatch.setattr(bootstrap, "engine", engine)
        monkeypatch.setattr(bootstrap, "MIGRATION_SCRIPTS_DIR", migration_scripts_dir)

        lock_connection = await engine.connect()
        lock_result = await lock_connection.execute(
            text("SELECT GET_LOCK(:lock_name, 120)"),
            {"lock_name": _MYSQL_BOOTSTRAP_LOCK_NAME},
        )
        lock_acquired = lock_result.scalar_one() == 1
        if not lock_acquired:
            pytest.fail(f"unable to acquire MySQL bootstrap lock {_MYSQL_BOOTSTRAP_LOCK_NAME}")
        await lock_connection.commit()

        table_names = (await lock_connection.execute(text("SELECT TABLE_NAME FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE()"))).scalars().all()
        if table_names:
            pytest.fail(f"MySQL bootstrap database must be empty, found tables: {table_names}")
        await lock_connection.commit()
        cleanup_authorized = True

        yield engine, session_factory
    finally:
        try:
            if lock_connection is not None and cleanup_authorized:
                await _drop_authorized_mysql_tables(lock_connection, engine)
        finally:
            try:
                if lock_connection is not None and lock_acquired:
                    await lock_connection.execute(
                        text("SELECT RELEASE_LOCK(:lock_name)"),
                        {"lock_name": _MYSQL_BOOTSTRAP_LOCK_NAME},
                    )
                    await lock_connection.commit()
            finally:
                try:
                    if lock_connection is not None:
                        await lock_connection.close()
                finally:
                    if engine is not None:
                        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["table", "index"], ids=["table", "index"])
async def test_mysql_bootstrap_recovers_unique_constraints_after_ddl_interruption(
    mysql_bootstrap_database: tuple[AsyncEngine, async_sessionmaker[CancellationSafeAsyncSession]],
    boundary: str,
) -> None:
    """验证建表或建索引中断后重复初始化恢复用户唯一约束及基础数据。"""
    engine, session_factory = mysql_bootstrap_database
    interrupt_listener = _interrupt_after_user_ddl(boundary)
    event.listen(engine.sync_engine, "after_cursor_execute", interrupt_listener)
    try:
        async with session_factory() as session:
            with pytest.raises(RuntimeError, match="bootstrap interrupted"):
                await bootstrap.init_system_data(session)
    finally:
        event.remove(engine.sync_engine, "after_cursor_execute", interrupt_listener)

    async with engine.connect() as connection:
        user_table_count = (
            await connection.execute(
                text("SELECT COUNT(*) FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = :table_name"),
                {"table_name": User.__tablename__},
            )
        ).scalar_one()
    assert user_table_count == 1

    async with session_factory() as first_session:
        await bootstrap.init_system_data(first_session)
    async with session_factory() as second_session:
        await bootstrap.init_system_data(second_session)

    async with session_factory() as session:
        settings = {setting.key: setting.value for setting in (await session.execute(select(SystemSetting))).scalars().all()}
        migration_records = (await session.execute(text("SELECT migration_id, script_name FROM migration_record ORDER BY id"))).all()

    assert settings[SETUP_STATUS_KEY] == SETUP_STATUS_PENDING
    assert settings[SETUP_ADMIN_UID_KEY] == ""
    for key, value in DEFAULT_SYSTEM_SETTINGS.items():
        assert settings[key] == value
    assert migration_records == [(_BASELINE_MIGRATION_ID, _BASELINE_SCRIPT_NAME)]

    first_uid = "mysql-bootstrap-uid"
    first_username = "mysql-bootstrap-username"
    async with session_factory() as session:
        session.add(User(uid=first_uid, username=first_username))
        await session.commit()

        session.add(User(uid=first_uid, username="mysql-bootstrap-duplicate"))
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()
        users = (await session.execute(select(User).where(User.uid == first_uid))).scalars().all()

    assert len(users) == 1
    assert users[0].username == first_username

    async with engine.connect() as connection:
        table_engines = (await connection.execute(text("SELECT TABLE_NAME, ENGINE FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE() ORDER BY TABLE_NAME"))).all()
        trigger_count = (await connection.execute(text("SELECT COUNT(*) FROM information_schema.TRIGGERS WHERE TRIGGER_SCHEMA = DATABASE()"))).scalar_one()

    assert table_engines
    assert all(table_engine == "InnoDB" for _, table_engine in table_engines)
    assert trigger_count == 0
