from unittest.mock import Mock, call

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.providers.database import client as database_client


@pytest.mark.parametrize(
    ("database_url", "expected_statements", "expected_close_count"),
    [
        (
            "mysql+aiomysql://user:password@127.0.0.1/test_database",
            ["SET SESSION default_storage_engine=InnoDB"],
            1,
        ),
        ("sqlite+aiosqlite:///:memory:", [], 0),
    ],
)
async def test_connection_setup_is_dialect_specific(monkeypatch, database_url, expected_statements, expected_close_count):
    engine = create_async_engine(database_url)
    try:
        monkeypatch.setattr(engine.sync_engine.dialect, "initialize", lambda _: None)
        database_client._configure_mysql_engine(engine)

        for _ in range(2):
            connection = Mock()
            connection.character_set_name.return_value = None
            cursor = connection.cursor.return_value

            engine.sync_engine.pool.dispatch.connect(connection, None)

            assert cursor.execute.call_args_list == [call(statement) for statement in expected_statements]
            assert cursor.close.call_count == expected_close_count
    finally:
        await engine.dispose()


async def test_mysql_connection_setup_propagates_execute_error(monkeypatch):
    engine = create_async_engine("mysql+aiomysql://user:password@127.0.0.1/test_database")
    try:
        monkeypatch.setattr(engine.sync_engine.dialect, "initialize", lambda _: None)
        database_client._configure_mysql_engine(engine)

        connection = Mock()
        connection.character_set_name.return_value = None
        cursor = connection.cursor.return_value
        cursor.execute.side_effect = RuntimeError("session setup failed")

        with pytest.raises(RuntimeError, match="session setup failed"):
            engine.sync_engine.pool.dispatch.connect(connection, None)

        cursor.close.assert_called_once_with()
    finally:
        await engine.dispose()
