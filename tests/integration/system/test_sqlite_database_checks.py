import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

import app.providers.database.bootstrap as bootstrap
from app.core.constants import SQLITE_RECOVERY_DIRECTORY
from app.providers.database.sqlite import check_sqlite_integrity, configure_sqlite_engine
from app.sqlite_runtime import build_sqlite_environment, validate_sqlite_version
from app.sqlite_runtime.platforms import detect_sqlite_component


def _create_sqlite_engine(database_path: Path, *, timeout: float = 30) -> AsyncEngine:
    return create_async_engine(
        f"sqlite+aiosqlite:///{database_path.as_posix()}",
        connect_args={"timeout": timeout},
    )


def _assert_recovery_failure(error: RuntimeError, database_path: Path) -> None:
    recovery_root = database_path.parent / SQLITE_RECOVERY_DIRECTORY
    reports = list(recovery_root.glob("startup*/report.json"))
    assert len(reports) == 1

    report_path = reports[0]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["state"] == "failed"
    assert report["database"] == database_path.name
    assert database_path.name in {file["name"] for file in report["files"]}
    assert str(report_path.parent) in str(error)


@pytest.mark.asyncio
async def test_configured_sqlite_engine_checks_integrity_and_supports_runtime_features(tmp_path: Path) -> None:
    engine = _create_sqlite_engine(tmp_path / "configured.sqlite3")
    configure_sqlite_engine(engine)

    try:
        async with engine.begin() as connection:
            version, source_id = (await connection.exec_driver_sql("SELECT sqlite_version(), sqlite_source_id()")).one()
            assert version == sqlite3.sqlite_version
            assert source_id
            validate_sqlite_version(version, source_id, component=detect_sqlite_component())
            assert (await connection.exec_driver_sql("PRAGMA journal_mode")).scalar_one().casefold() == "wal"
            assert (await connection.exec_driver_sql("PRAGMA foreign_keys")).scalar_one() == 1

            await connection.exec_driver_sql("CREATE TABLE monolight_behavior_probe (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
            inserted = (
                await connection.exec_driver_sql(
                    "INSERT INTO monolight_behavior_probe (payload) VALUES (json(?)) RETURNING id, json_extract(payload, '$.value')",
                    ('{"value":"persisted"}',),
                )
            ).one()
            assert inserted == (1, "persisted")

        await check_sqlite_integrity(engine)
        async with engine.connect() as connection:
            stored = (await connection.exec_driver_sql("SELECT payload, json_extract(payload, '$.value') FROM monolight_behavior_probe WHERE id = 1")).one()
        assert stored == ('{"value":"persisted"}', "persisted")
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_bootstrap_preserves_historical_sqlite_data_and_migration_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "historical.sqlite3"
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("CREATE TABLE legacy_marker (id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
        connection.execute("INSERT INTO legacy_marker (id, value) VALUES (731, 'preserve-me')")
        connection.execute("CREATE TABLE migration_record (id INTEGER PRIMARY KEY AUTOINCREMENT, migration_id TEXT NOT NULL UNIQUE, script_name TEXT NOT NULL, executed_at TIMESTAMP NOT NULL)")
        connection.execute("INSERT INTO migration_record (id, migration_id, script_name, executed_at) VALUES (88, 'historical_sqlite_marker_v1', 'migration_legacy.py', '2024-01-02 03:04:05')")
        connection.commit()

    engine = _create_sqlite_engine(database_path)
    configure_sqlite_engine(engine)
    monkeypatch.setattr(bootstrap, "engine", engine)

    try:
        await bootstrap.create_database_tables()
        async with engine.connect() as connection:
            marker = (await connection.exec_driver_sql("SELECT id, value FROM legacy_marker")).one()
            migration = (await connection.exec_driver_sql("SELECT id, migration_id, script_name, executed_at FROM migration_record")).one()

        assert marker == (731, "preserve-me")
        assert migration == (
            88,
            "historical_sqlite_marker_v1",
            "migration_legacy.py",
            "2024-01-02 03:04:05",
        )
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_bootstrap_rejects_corrupt_sqlite_without_rewriting_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "corrupt.sqlite3"
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("CREATE TABLE corrupt_probe (id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
        connection.execute("INSERT INTO corrupt_probe (id, value) VALUES (1, 'keep-bytes')")
        connection.commit()
        connection.execute("PRAGMA writable_schema=ON")
        connection.execute(
            "UPDATE sqlite_master SET rootpage = ? WHERE type = 'table' AND name = 'corrupt_probe'",
            (2_147_483_647,),
        )
        connection.commit()
        assert connection.execute("SELECT rootpage FROM sqlite_master WHERE name = 'corrupt_probe'").fetchone() == (2_147_483_647,)

    original_bytes = database_path.read_bytes()
    engine = _create_sqlite_engine(database_path)
    monkeypatch.setattr(bootstrap, "engine", engine)

    try:
        with pytest.raises(RuntimeError) as error:
            await bootstrap.create_database_tables()
        _assert_recovery_failure(error.value, database_path)
    finally:
        await engine.dispose()

    assert database_path.read_bytes() == original_bytes


@pytest.mark.asyncio
async def test_bootstrap_rejects_check_constraint_inconsistency_without_rewriting_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "constraint-inconsistent.sqlite3"
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("CREATE TABLE constraint_probe (value INTEGER NOT NULL CHECK (value > 0))")
        connection.execute("PRAGMA ignore_check_constraints=ON")
        connection.execute("INSERT INTO constraint_probe (value) VALUES (-1)")
        connection.commit()

    original_bytes = database_path.read_bytes()
    engine = _create_sqlite_engine(database_path)
    monkeypatch.setattr(bootstrap, "engine", engine)

    try:
        with pytest.raises(RuntimeError) as error:
            await bootstrap.create_database_tables()
        _assert_recovery_failure(error.value, database_path)
    finally:
        await engine.dispose()

    assert database_path.read_bytes() == original_bytes


@pytest.mark.asyncio
async def test_integrity_check_does_not_relabel_sqlite_lock_errors(tmp_path: Path) -> None:
    database_path = tmp_path / "locked.sqlite3"
    with closing(sqlite3.connect(database_path)) as setup_connection:
        setup_connection.execute("CREATE TABLE lock_probe (id INTEGER PRIMARY KEY)")
        setup_connection.commit()

    engine = _create_sqlite_engine(database_path, timeout=0.05)
    try:
        with closing(sqlite3.connect(database_path, timeout=1)) as lock_connection:
            lock_connection.execute("BEGIN EXCLUSIVE")
            with pytest.raises(OperationalError) as error:
                await check_sqlite_integrity(engine)
            assert error.value.orig.sqlite_errorcode & 0xFF == sqlite3.SQLITE_BUSY
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_sqlite_configuration_and_integrity_check_skip_mysql_without_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_async_engine("mysql+aiomysql://user:password@127.0.0.1:3306/test_database")

    def fail_connect(*_args, **_kwargs) -> None:
        pytest.fail("SQLite helpers must not connect to a MySQL server")

    monkeypatch.setattr(AsyncEngine, "connect", fail_connect)
    try:
        configure_sqlite_engine(engine)
        await check_sqlite_integrity(engine)
    finally:
        await engine.dispose()


_WAL_WRITER_SCRIPT = """
import app
import sqlite3
import sys
from contextlib import closing

database_path, worker_id = sys.argv[1], int(sys.argv[2])
with closing(sqlite3.connect(database_path, timeout=20)) as connection:
    with connection:
        connection.execute("PRAGMA busy_timeout=20000")
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].casefold() == "wal"
        connection.executemany(
            "INSERT INTO wal_probe (worker_id, sequence, payload) VALUES (?, ?, ?)",
            ((worker_id, sequence, f"{worker_id}:{sequence}") for sequence in range(15)),
        )
"""


def test_sqlite_wal_supports_concurrent_process_writes_with_isolated_runtime(tmp_path: Path) -> None:
    database_path = tmp_path / "multiprocess-wal.sqlite3"
    with closing(sqlite3.connect(database_path, timeout=20)) as connection:
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone()[0].casefold() == "wal"
        connection.execute("CREATE TABLE wal_probe (worker_id INTEGER NOT NULL, sequence INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (worker_id, sequence))")
        connection.commit()

    child_environment = build_sqlite_environment(os.environ)
    child_environment.pop("PYTEST_CURRENT_TEST", None)
    child_environment.pop("DATABASE_URL", None)
    child_environment["PYTHONUTF8"] = "1"
    project_root = Path(__file__).resolve().parents[3]

    def run_writer(worker_id: int) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", _WAL_WRITER_SCRIPT, str(database_path), str(worker_id)],
            cwd=project_root,
            env=child_environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            timeout=30,
        )

    with ThreadPoolExecutor(max_workers=3) as executor:
        completed = list(executor.map(run_writer, range(3)))

    assert len(completed) == 3
    with closing(sqlite3.connect(database_path, timeout=20)) as connection:
        rows = connection.execute("SELECT worker_id, sequence, payload FROM wal_probe ORDER BY worker_id, sequence").fetchall()
        integrity_result = connection.execute("PRAGMA integrity_check").fetchone()[0]

    assert len(rows) == 45
    assert len({(worker_id, sequence) for worker_id, sequence, _payload in rows}) == 45
    assert rows == [(worker_id, sequence, f"{worker_id}:{sequence}") for worker_id in range(3) for sequence in range(15)]
    assert integrity_result == "ok"
