import hashlib
import json
import os
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest
from filelock import FileLock
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

import app.providers.database.bootstrap as bootstrap
import app.providers.database.sqlite_rebuild as sqlite_rebuild
import app.providers.database.sqlite_recovery as sqlite_recovery
from app.core.constants import SQLITE_RECOVERY_DIRECTORY
from app.core.utils.dispatcher.checkpoint_message import checkpoint_message_hash
from app.providers.database.sqlite import configure_sqlite_engine, prepare_sqlite_database


def _set_no_checkpoint_on_close(connection: sqlite3.Connection) -> None:
    connection.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)


def _create_database(
    path: Path,
    *,
    retained_by: str | None = None,
    business_size: int = 0,
    page_size: int = 4096,
    wal_only: bool = False,
) -> None:
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(f"PRAGMA page_size={page_size}")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript(
            """
            CREATE TABLE session_reply_work_item (
                id INTEGER PRIMARY KEY,
                execution_state TEXT NOT NULL
            );
            CREATE TABLE session_reply_checkpoint_message (
                id INTEGER PRIMARY KEY,
                uid TEXT NOT NULL,
                session_id TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE TABLE session_reply_checkpoint_message_reference (
                work_id INTEGER NOT NULL REFERENCES session_reply_work_item(id) ON DELETE CASCADE,
                kind TEXT NOT NULL,
                message_id INTEGER NOT NULL REFERENCES session_reply_checkpoint_message(id) ON DELETE CASCADE,
                PRIMARY KEY (work_id, kind, message_id)
            );
            CREATE TABLE session_reply_work_checkpoint (
                work_id INTEGER PRIMARY KEY REFERENCES session_reply_work_item(id) ON DELETE CASCADE,
                checkpoint TEXT NOT NULL
            );
            CREATE TABLE business_probe (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL UNIQUE,
                payload TEXT NOT NULL
            );
            CREATE INDEX business_probe_label_idx ON business_probe(label);
            CREATE TABLE business_marker (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE business_trigger_log (event TEXT NOT NULL);
            CREATE TRIGGER business_probe_insert AFTER INSERT ON business_probe
            BEGIN
                INSERT INTO business_trigger_log(event) VALUES ('insert:' || NEW.id);
            END;
            CREATE VIEW business_probe_view AS
                SELECT id, label FROM business_probe WHERE label != 'retired';
            """
        )

        execution_state = {"frozen_context_message_ids": [211] if retained_by == "frozen" else []}
        checkpoint = {"messages": [], "turn_messages": []}
        if retained_by in ("messages", "turn_messages"):
            checkpoint[retained_by] = [211]
        connection.execute(
            "INSERT INTO session_reply_work_item(id, execution_state) VALUES (?, ?)",
            (1, json.dumps(execution_state, separators=(",", ":"))),
        )
        connection.execute(
            "INSERT INTO session_reply_work_checkpoint(work_id, checkpoint) VALUES (?, ?)",
            (1, json.dumps(checkpoint, separators=(",", ":"))),
        )

        snapshots = [
            (17, "healthy-17"),
            (43, "healthy-43"),
            (89, "healthy-89"),
            (211, "x" * 90_000),
        ]
        for checkpoint_id, content in snapshots:
            payload = {"role": "assistant", "content": content}
            connection.execute(
                "INSERT INTO session_reply_checkpoint_message(id, uid, session_id, content_hash, payload) VALUES (?, ?, ?, ?, ?)",
                (
                    checkpoint_id,
                    "recovery-user",
                    "recovery-session",
                    checkpoint_message_hash(payload),
                    json.dumps(payload, ensure_ascii=True, separators=(",", ":")),
                ),
            )

        reference_id = 211 if retained_by == "reference" else 43
        connection.execute(
            "INSERT INTO session_reply_checkpoint_message_reference(work_id, kind, message_id) VALUES (1, 'context', ?)",
            (reference_id,),
        )
        connection.execute("INSERT INTO business_marker(key, value) VALUES ('status', 'preserve-me')")
        connection.execute("INSERT INTO business_probe(id, label, payload) VALUES (13, 'kept', 'small')")
        connection.execute("INSERT INTO business_probe(id, label, payload) VALUES (97, 'retired', 'small')")
        connection.execute("DELETE FROM business_probe WHERE id=97")
        if business_size:
            connection.execute(
                "INSERT INTO business_probe(label, payload) VALUES ('large', ?)",
                ("b" * business_size,),
            )
        connection.commit()

        if wal_only:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            _set_no_checkpoint_on_close(connection)
            connection.execute("INSERT INTO business_probe(label, payload) VALUES ('wal-only', 'committed-in-wal')")
            connection.commit()


def _assert_payload_corrupt(path: Path, table: str, row_id: int, *, preserve_wal: bool = False) -> None:
    with closing(sqlite3.connect(path)) as connection:
        if preserve_wal:
            _set_no_checkpoint_on_close(connection)
        try:
            connection.execute(f"SELECT payload FROM {table} WHERE id=?", (row_id,)).fetchone()
        except sqlite3.DatabaseError as error:
            error_code = getattr(error, "sqlite_errorcode", None)
            assert isinstance(error_code, int)
            assert error_code & 0xFF == sqlite3.SQLITE_CORRUPT
        else:
            pytest.fail(f"SELECT from {table} id={row_id} did not report SQLITE_CORRUPT")


def _break_first_overflow_page(
    path: Path,
    table: str,
    row_id: int,
    *,
    preserve_wal: bool = False,
) -> None:
    with closing(sqlite3.connect(path)) as connection:
        if preserve_wal:
            _set_no_checkpoint_on_close(connection)
        try:
            overflow_pages = connection.execute(
                "SELECT pageno FROM dbstat WHERE name=? AND pagetype='overflow' ORDER BY pageno",
                (table,),
            ).fetchall()
        except sqlite3.OperationalError as error:
            if "dbstat" in str(error).casefold() and "no such" in str(error).casefold():
                pytest.skip("SQLite runtime does not provide dbstat")
            raise
        page_size = connection.execute("PRAGMA page_size").fetchone()[0]

    assert overflow_pages, f"{table} has no overflow pages to damage"
    first_overflow_page = overflow_pages[0][0]
    with path.open("r+b") as database_file:
        database_file.seek((first_overflow_page - 1) * page_size)
        database_file.write(b"\x00\x00\x00\x00")
        database_file.flush()
        os.fsync(database_file.fileno())

    _assert_payload_corrupt(path, table, row_id, preserve_wal=preserve_wal)


def _configured_engine(path: Path) -> AsyncEngine:
    engine = create_async_engine(f"sqlite+aiosqlite:///{path.as_posix()}")
    configure_sqlite_engine(engine)
    return engine


def _report_for(path: Path) -> tuple[Path, dict]:
    reports = sorted((path.parent / SQLITE_RECOVERY_DIRECTORY).glob("startup-*/report.json"))
    assert len(reports) == 1
    report_path = reports[0]
    return report_path.parent, json.loads(report_path.read_text(encoding="utf-8"))


def _assert_report_backups(backup_dir: Path, report: dict) -> set[str]:
    original_dir = backup_dir / "original"
    names = set()
    for item in report["files"]:
        names.add(item["name"])
        content = (original_dir / item["name"]).read_bytes()
        assert len(content) == item["size"]
        assert hashlib.sha256(content).hexdigest() == item["sha256"]
    return names


@pytest.mark.asyncio
async def test_bootstrap_recovers_unreferenced_corrupt_checkpoint_and_preserves_business_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "recover.sqlite3"
    _create_database(database_path)
    _break_first_overflow_page(database_path, "session_reply_checkpoint_message", 211)
    engine = _configured_engine(database_path)
    monkeypatch.setattr(bootstrap, "engine", engine)

    try:
        await bootstrap.create_database_tables()
        backup_dir, report = _report_for(database_path)
        assert report["state"] == "completed"
        assert report["removed_checkpoint_ids"] == [211]
        names = _assert_report_backups(backup_dir, report)
        assert database_path.name in names
        _assert_payload_corrupt(backup_dir / "original" / database_path.name, "session_reply_checkpoint_message", 211)

        await bootstrap.create_database_tables()
        assert len(list((tmp_path / SQLITE_RECOVERY_DIRECTORY).glob("startup-*/report.json"))) == 1

        async with engine.connect() as connection:
            snapshots = (await connection.exec_driver_sql("SELECT id, payload FROM session_reply_checkpoint_message ORDER BY id")).all()
            assert [row.id for row in snapshots] == [17, 43, 89]
            assert [json.loads(row.payload)["content"] for row in snapshots] == ["healthy-17", "healthy-43", "healthy-89"]
            assert (await connection.exec_driver_sql("SELECT work_id, kind, message_id FROM session_reply_checkpoint_message_reference")).all() == [(1, "context", 43)]
            assert (await connection.exec_driver_sql("SELECT key, value FROM business_marker")).all() == [("status", "preserve-me")]
            assert (await connection.exec_driver_sql("SELECT id, label FROM business_probe_view ORDER BY id")).all() == [(13, "kept")]
            assert (await connection.exec_driver_sql("SELECT event FROM business_trigger_log ORDER BY rowid")).scalars().all() == ["insert:13", "insert:97"]
            assert (await connection.exec_driver_sql("SELECT seq FROM sqlite_sequence WHERE name='business_probe'")).scalar_one() == 97
            assert (await connection.exec_driver_sql("PRAGMA integrity_check")).scalar_one() == "ok"
            assert (await connection.exec_driver_sql("PRAGMA foreign_key_check")).all() == []
            assert (await connection.exec_driver_sql("SELECT r.message_id FROM session_reply_checkpoint_message_reference r LEFT JOIN session_reply_checkpoint_message m ON m.id=r.message_id WHERE m.id IS NULL")).all() == []
            objects = (await connection.exec_driver_sql("SELECT name FROM sqlite_schema WHERE name IN ('business_probe_label_idx', 'business_probe_insert', 'business_probe_view')")).scalars().all()
            assert set(objects) == {"business_probe_label_idx", "business_probe_insert", "business_probe_view"}

        async with engine.begin() as connection:
            inserted_id = (await connection.exec_driver_sql("INSERT INTO business_probe(label, payload) VALUES ('after-recovery', 'persisted') RETURNING id")).scalar_one()
            await connection.exec_driver_sql("DELETE FROM business_probe WHERE id=?", (inserted_id,))
        assert inserted_id == 98
        async with engine.connect() as connection:
            assert (await connection.exec_driver_sql("SELECT 1 FROM business_probe WHERE id=?", (inserted_id,))).all() == []
            assert (await connection.exec_driver_sql("SELECT seq FROM sqlite_sequence WHERE name='business_probe'")).scalar_one() == inserted_id
            assert (await connection.exec_driver_sql("SELECT event FROM business_trigger_log ORDER BY rowid")).scalars().all() == ["insert:13", "insert:97", "insert:98"]
    finally:
        await engine.dispose()


@pytest.mark.parametrize("retained_by", ("reference", "messages", "turn_messages", "frozen"))
def test_recovery_refuses_corrupt_checkpoint_still_referenced(
    tmp_path: Path,
    retained_by: str,
) -> None:
    database_path = tmp_path / "referenced.sqlite3"
    _create_database(database_path, retained_by=retained_by)
    _break_first_overflow_page(database_path, "session_reply_checkpoint_message", 211)
    original_bytes = database_path.read_bytes()

    with pytest.raises(RuntimeError):
        sqlite_recovery.recover_sqlite_database(database_path)

    backup_dir, report = _report_for(database_path)
    assert report["state"] == "failed"
    assert database_path.read_bytes() == original_bytes
    _assert_report_backups(backup_dir, report)
    _assert_payload_corrupt(database_path, "session_reply_checkpoint_message", 211)
    with closing(sqlite3.connect(database_path)) as connection:
        if retained_by == "reference":
            assert connection.execute("SELECT message_id FROM session_reply_checkpoint_message_reference").fetchone() == (211,)
        elif retained_by in ("messages", "turn_messages"):
            stored = json.loads(connection.execute("SELECT checkpoint FROM session_reply_work_checkpoint WHERE work_id=1").fetchone()[0])
            assert stored[retained_by] == [211]
        else:
            stored = json.loads(connection.execute("SELECT execution_state FROM session_reply_work_item WHERE id=1").fetchone()[0])
            assert stored["frozen_context_message_ids"] == [211]


@pytest.mark.parametrize("failure", ("business-corruption", "healthy-hash", "candidate-validation"))
def test_recovery_never_publishes_unverified_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    database_path = tmp_path / "unverified.sqlite3"
    _create_database(database_path, business_size=100_000 if failure == "business-corruption" else 0)
    if failure == "healthy-hash":
        with closing(sqlite3.connect(database_path)) as connection:
            connection.execute("UPDATE session_reply_checkpoint_message SET content_hash='bad-hash' WHERE id=43")
            connection.commit()
    if failure == "business-corruption":
        _break_first_overflow_page(database_path, "business_probe", 98)
    else:
        _break_first_overflow_page(database_path, "session_reply_checkpoint_message", 211)
    if failure == "candidate-validation":
        create_schema_objects = sqlite_rebuild._create_schema_objects

        def alter_candidate(target: sqlite3.Connection, schema: list[tuple[str, str, str, str | None]]) -> None:
            create_schema_objects(target, schema)
            target.execute("UPDATE business_marker SET value='unverified-candidate' WHERE key='status'")

        monkeypatch.setattr(sqlite_rebuild, "_create_schema_objects", alter_candidate)
    original_bytes = database_path.read_bytes()

    with pytest.raises(RuntimeError) as recovery_error:
        sqlite_recovery.recover_sqlite_database(database_path)

    backup_dir, report = _report_for(database_path)
    assert report["state"] == "failed"
    _assert_report_backups(backup_dir, report)
    assert database_path.read_bytes() == original_bytes
    if failure == "candidate-validation":
        assert "business_marker" in str(recovery_error.value)
        candidate_path = backup_dir / "recovered.db"
        with closing(sqlite3.connect(candidate_path)) as candidate:
            assert candidate.execute("SELECT value FROM business_marker WHERE key='status'").fetchone() == ("unverified-candidate",)
            assert candidate.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        with closing(sqlite3.connect(database_path)) as source:
            assert source.execute("SELECT value FROM business_marker WHERE key='status'").fetchone() == ("preserve-me",)
    if failure == "business-corruption":
        _assert_payload_corrupt(database_path, "business_probe", 98)
    else:
        _assert_payload_corrupt(database_path, "session_reply_checkpoint_message", 211)


@pytest.mark.asyncio
async def test_prepare_preserves_wal_only_transaction_in_recovery_backup(tmp_path: Path) -> None:
    database_path = tmp_path / "wal-recover.sqlite3"
    _create_database(database_path, wal_only=True)
    _break_first_overflow_page(
        database_path,
        "session_reply_checkpoint_message",
        211,
        preserve_wal=True,
    )
    wal_path = Path(f"{database_path}-wal")
    assert wal_path.is_file() and wal_path.stat().st_size > 0
    shm_path = Path(f"{database_path}-shm")
    startup_fingerprints = {}
    for startup_path in (database_path, wal_path, shm_path):
        assert startup_path.is_file()
        startup_bytes = startup_path.read_bytes()
        startup_fingerprints[startup_path.name] = (
            len(startup_bytes),
            hashlib.sha256(startup_bytes).hexdigest(),
        )

    engine = _configured_engine(database_path)
    try:
        await prepare_sqlite_database(engine)
        backup_dir, report = _report_for(database_path)
        assert report["state"] == "completed"
        names = _assert_report_backups(backup_dir, report)
        assert {database_path.name, wal_path.name} <= names
        report_files = {item["name"]: item for item in report["files"]}
        assert startup_fingerprints.keys() <= report_files.keys()
        for name, (size, digest) in startup_fingerprints.items():
            assert report_files[name]["size"] == size
            assert report_files[name]["sha256"] == digest
        with closing(sqlite3.connect(backup_dir / "original" / database_path.name)) as backup:
            _set_no_checkpoint_on_close(backup)
            assert backup.execute("SELECT payload FROM business_probe WHERE label='wal-only'").fetchone() == ("committed-in-wal",)

        async with engine.connect() as connection:
            assert (await connection.exec_driver_sql("SELECT payload FROM business_probe WHERE label='wal-only'")).scalar_one() == "committed-in-wal"
            assert (await connection.exec_driver_sql("PRAGMA integrity_check")).scalar_one() == "ok"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_prepare_of_healthy_database_does_not_create_recovery_backup(tmp_path: Path) -> None:
    database_path = tmp_path / "healthy.sqlite3"
    _create_database(database_path)
    engine = _configured_engine(database_path)
    try:
        await prepare_sqlite_database(engine)
        assert not (tmp_path / SQLITE_RECOVERY_DIRECTORY).exists()
    finally:
        await engine.dispose()


def test_recovery_refuses_database_with_an_active_reader_without_modification(tmp_path: Path) -> None:
    database_path = tmp_path / "active-reader.sqlite3"
    _create_database(database_path)
    _break_first_overflow_page(database_path, "session_reply_checkpoint_message", 211)
    original_bytes = database_path.read_bytes()

    with closing(sqlite3.connect(database_path, timeout=0)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT label FROM business_probe WHERE id=13").fetchone()
        with pytest.raises(RuntimeError):
            sqlite_recovery.recover_sqlite_database(database_path)
        reader.rollback()

    assert database_path.read_bytes() == original_bytes
    assert not (tmp_path / SQLITE_RECOVERY_DIRECTORY).exists()
    _assert_payload_corrupt(database_path, "session_reply_checkpoint_message", 211)


def test_recovery_refuses_held_startup_file_lock_without_modification(tmp_path: Path) -> None:
    database_path = tmp_path / "locked.sqlite3"
    _create_database(database_path)
    _break_first_overflow_page(database_path, "session_reply_checkpoint_message", 211)
    original_bytes = database_path.read_bytes()
    lock_acquired = threading.Event()
    release_lock = threading.Event()
    holder_errors: list[BaseException] = []

    def hold_lock() -> None:
        try:
            with FileLock(f"{database_path}.startup-recovery.lock", timeout=0):
                lock_acquired.set()
                release_lock.wait(timeout=10)
        except BaseException as error:
            holder_errors.append(error)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    try:
        assert lock_acquired.wait(timeout=5)
        with pytest.raises(RuntimeError):
            sqlite_recovery.recover_sqlite_database(database_path)
    finally:
        release_lock.set()
        holder.join(timeout=5)

    assert not holder.is_alive()
    assert not holder_errors
    assert database_path.read_bytes() == original_bytes
    assert not (tmp_path / SQLITE_RECOVERY_DIRECTORY).exists()
    _assert_payload_corrupt(database_path, "session_reply_checkpoint_message", 211)


@pytest.mark.asyncio
async def test_failed_candidate_writeback_does_not_publish_partial_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "interrupted-backup.sqlite3"
    _create_database(database_path, page_size=4096, business_size=1_200_000)
    with closing(sqlite3.connect(database_path)) as connection:
        assert connection.execute("PRAGMA page_count").fetchone()[0] > 256
    _break_first_overflow_page(database_path, "session_reply_checkpoint_message", 211)
    original_bytes = database_path.read_bytes()
    progress_calls: list[tuple[int, int]] = []

    def fail_during_backup(_status: int, remaining: int, total: int) -> None:
        if 0 < remaining < total:
            progress_calls.append((remaining, total))
            raise OSError("simulated disk failure during candidate writeback")

    monkeypatch.setattr(sqlite_recovery, "_backup_progress", fail_during_backup)
    with pytest.raises(RuntimeError):
        sqlite_recovery.recover_sqlite_database(database_path)

    backup_dir, report = _report_for(database_path)
    assert report["state"] == "failed"
    assert progress_calls
    _assert_report_backups(backup_dir, report)
    assert database_path.read_bytes() == original_bytes
    _assert_payload_corrupt(database_path, "session_reply_checkpoint_message", 211)


@pytest.mark.asyncio
async def test_raw_backup_failure_preserves_original_wal_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "wal-copy-failure.sqlite3"
    _create_database(database_path, wal_only=True)
    _break_first_overflow_page(
        database_path,
        "session_reply_checkpoint_message",
        211,
        preserve_wal=True,
    )
    original_paths = (
        database_path,
        Path(f"{database_path}-wal"),
        Path(f"{database_path}-shm"),
    )
    for original_path in original_paths:
        assert original_path.is_file()
    original_files = {original_path.name: original_path.read_bytes() for original_path in original_paths}
    engine = _configured_engine(database_path)
    real_copy_file = sqlite_recovery._copy_file

    def fail_copying_wal(source: Path, target: Path) -> dict:
        if source.name.endswith("-wal"):
            raise OSError("simulated disk failure while preserving the WAL file")
        return real_copy_file(source, target)

    monkeypatch.setattr(sqlite_recovery, "_copy_file", fail_copying_wal)
    try:
        with pytest.raises(RuntimeError):
            await prepare_sqlite_database(engine)
    finally:
        await engine.dispose()

    backup_dir, report = _report_for(database_path)
    assert report["state"] == "failed"
    assert {item["name"] for item in report["files"]} == {database_path.name}
    assert _assert_report_backups(backup_dir, report) == {database_path.name}
    database_backup = backup_dir / "original" / database_path.name
    assert database_backup.read_bytes() == original_files[database_path.name]
    database_report = report["files"][0]
    assert database_report["size"] == len(original_files[database_path.name])
    assert database_report["sha256"] == hashlib.sha256(original_files[database_path.name]).hexdigest()
    assert not (backup_dir / "recovered.db").exists()
    assert {original_path.name: original_path.read_bytes() for original_path in original_paths} == original_files
    _assert_payload_corrupt(
        database_path,
        "session_reply_checkpoint_message",
        211,
        preserve_wal=True,
    )
