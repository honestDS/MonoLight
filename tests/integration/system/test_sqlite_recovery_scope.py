import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

import app.providers.database.sqlite_recovery as sqlite_recovery
from tests.integration.system.test_sqlite_recovery import (
    _assert_payload_corrupt,
    _assert_report_backups,
    _break_first_overflow_page,
    _create_database,
    _report_for,
)

_CHECKPOINT_TABLE = "session_reply_checkpoint_message"


def _overflow_pages(path: Path) -> tuple[int, list[int]]:
    with closing(sqlite3.connect(path)) as connection:
        try:
            pages = connection.execute(
                "SELECT pageno FROM dbstat WHERE name=? AND pagetype='overflow' ORDER BY pageno",
                (_CHECKPOINT_TABLE,),
            ).fetchall()
        except sqlite3.OperationalError as error:
            if "dbstat" in str(error).casefold() and "no such" in str(error).casefold():
                pytest.skip("SQLite runtime does not provide dbstat")
            raise
        page_size = connection.execute("PRAGMA page_size").fetchone()[0]
    result = [row[0] for row in pages]
    assert result
    return page_size, result


def _expect_failed_recovery(path: Path, original: bytes, reason_terms: tuple[str, ...]) -> tuple[Path, dict]:
    with pytest.raises(RuntimeError):
        sqlite_recovery.recover_sqlite_database(path)

    backup_dir, report = _report_for(path)
    assert report["state"] == "failed"
    assert path.read_bytes() == original
    assert path.name in _assert_report_backups(backup_dir, report)
    details = report.get("details", "").casefold()
    assert details
    assert any(term in details for term in reason_terms), details
    assert not list(backup_dir.glob("scope-*"))
    return backup_dir, report


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    for index in range(8):
        byte = data[offset + index]
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            return value, offset + index + 1
    return (value << 8) | data[offset + 8], offset + 9


def _remove_cell_pointer(path: Path, row_id: int) -> None:
    with closing(sqlite3.connect(path)) as connection:
        rootpage = connection.execute(
            "SELECT rootpage FROM sqlite_schema WHERE type='table' AND name=?",
            (_CHECKPOINT_TABLE,),
        ).fetchone()[0]
        page_size = connection.execute("PRAGMA page_size").fetchone()[0]

    page_offset = (rootpage - 1) * page_size
    with path.open("rb") as database_file:
        database_file.seek(page_offset)
        page = database_file.read(page_size)

    header = 100 if rootpage == 1 else 0
    cell_count = int.from_bytes(page[header + 3 : header + 5], "big")
    pointer_start = header + 8
    pointers = [int.from_bytes(page[pointer_start + 2 * index : pointer_start + 2 * index + 2], "big") for index in range(cell_count)]
    matching = []
    for index, cell_offset in enumerate(pointers):
        _payload_size, cursor = _read_varint(page, cell_offset)
        cell_row_id, _cursor = _read_varint(page, cursor)
        if cell_row_id == row_id:
            matching.append(index)
    assert len(matching) == 1
    remaining = pointers[: matching[0]] + pointers[matching[0] + 1 :]

    with path.open("r+b") as database_file:
        database_file.seek(page_offset + pointer_start)
        database_file.write(b"".join(pointer.to_bytes(2, "big") for pointer in remaining))
        database_file.seek(page_offset + header + 3)
        database_file.write(len(remaining).to_bytes(2, "big"))
        database_file.flush()
        os.fsync(database_file.fileno())


def _overflow_chain(path: Path, page_size: int, pages: list[int]) -> list[int]:
    page_set = set(pages)
    chain = []
    current = pages[0]
    with path.open("rb") as database_file:
        while current:
            assert current in page_set and current not in chain
            chain.append(current)
            database_file.seek((current - 1) * page_size)
            current = int.from_bytes(database_file.read(4), "big")
    assert set(chain) == page_set
    return chain


def test_all_zero_missing_overflow_tail_is_reconnected_and_checkpoint_removed(tmp_path: Path) -> None:
    database_path = tmp_path / "zero-tail.sqlite3"
    _create_database(database_path, page_size=4096)
    page_size, overflow_pages = _overflow_pages(database_path)
    assert page_size == 4096 and len(overflow_pages) > 1
    _break_first_overflow_page(database_path, _CHECKPOINT_TABLE, 211)

    with database_path.open("r+b") as database_file:
        for page_number in overflow_pages[1:]:
            database_file.seek((page_number - 1) * page_size)
            database_file.write(bytes(page_size))
        database_file.flush()
        os.fsync(database_file.fileno())
    original = database_path.read_bytes()

    backup_dir = sqlite_recovery.recover_sqlite_database(database_path)
    assert backup_dir is not None
    report_dir, report = _report_for(database_path)
    assert report_dir == backup_dir
    assert report["state"] == "completed"
    assert report["removed_checkpoint_ids"] == [211]
    assert database_path.name in _assert_report_backups(backup_dir, report)
    assert (backup_dir / "original" / database_path.name).read_bytes() == original
    assert not list(backup_dir.glob("scope-*"))

    with closing(sqlite3.connect(database_path)) as connection:
        snapshots = connection.execute(f"SELECT id, payload FROM {_CHECKPOINT_TABLE} ORDER BY id").fetchall()
        assert [row[0] for row in snapshots] == [17, 43, 89]
        assert [json.loads(row[1])["content"] for row in snapshots] == ["healthy-17", "healthy-43", "healthy-89"]
        assert connection.execute("SELECT value FROM business_marker WHERE key='status'").fetchone() == ("preserve-me",)
        objects = connection.execute("SELECT name FROM sqlite_schema WHERE name IN ('business_probe_label_idx', 'business_probe_insert', 'business_probe_view')").fetchall()
        assert {row[0] for row in objects} == {
            "business_probe_label_idx",
            "business_probe_insert",
            "business_probe_view",
        }
        connection.execute("INSERT INTO business_probe(label, payload) VALUES ('after-recovery', 'persisted')")
        connection.commit()
        assert connection.execute("SELECT id, label FROM business_probe_view ORDER BY id").fetchall() == [
            (13, "kept"),
            (98, "after-recovery"),
        ]
        assert connection.execute("SELECT event FROM business_trigger_log ORDER BY rowid").fetchall() == [
            ("insert:13",),
            ("insert:97",),
            ("insert:98",),
        ]
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_missing_business_catalog_entry_is_not_scoped_to_checkpoint_damage(tmp_path: Path) -> None:
    database_path = tmp_path / "missing-catalog.sqlite3"
    _create_database(database_path)
    with closing(sqlite3.connect(database_path)) as connection:
        assert connection.execute("SELECT value FROM business_marker WHERE key='status'").fetchone() == ("preserve-me",)
        objects = connection.execute("SELECT name FROM sqlite_schema WHERE name='business_marker' OR tbl_name='business_marker'").fetchall()
        assert {row[0] for row in objects} >= {
            "business_marker",
            "sqlite_autoindex_business_marker_1",
        }
        schema_version = connection.execute("PRAGMA schema_version").fetchone()[0]
        # writable_schema is used only to simulate catalog loss in this fixture.
        connection.execute("PRAGMA writable_schema=ON")
        connection.executemany("DELETE FROM sqlite_schema WHERE name=?", objects)
        connection.execute(f"PRAGMA schema_version={schema_version + 1}")
        connection.commit()
        connection.execute("PRAGMA writable_schema=OFF")

    _break_first_overflow_page(database_path, _CHECKPOINT_TABLE, 211)
    with closing(sqlite3.connect(database_path)) as connection:
        assert connection.execute("PRAGMA schema_version").fetchone()[0] == schema_version + 1
        assert connection.execute("SELECT name FROM sqlite_schema WHERE name='business_marker'").fetchone() is None
        assert connection.execute(f"SELECT id FROM {_CHECKPOINT_TABLE} ORDER BY id").fetchall() == [
            (17,),
            (43,),
            (89,),
            (211,),
        ]
        assert connection.execute(f"SELECT payload FROM {_CHECKPOINT_TABLE} WHERE id IN (17, 43, 89) ORDER BY id").fetchall()
    original = database_path.read_bytes()

    _expect_failed_recovery(database_path, original, ("schema", "integrity", "structural", "unused", "page"))
    _assert_payload_corrupt(database_path, _CHECKPOINT_TABLE, 211)


def test_checkpoint_page_structure_cannot_hide_a_healthy_row(tmp_path: Path) -> None:
    database_path = tmp_path / "missing-row-pointer.sqlite3"
    _create_database(database_path)
    _remove_cell_pointer(database_path, 17)
    _break_first_overflow_page(database_path, _CHECKPOINT_TABLE, 211)

    with closing(sqlite3.connect(database_path)) as connection:
        assert connection.execute(f"SELECT id FROM {_CHECKPOINT_TABLE} ORDER BY id").fetchall() == [
            (43,),
            (89,),
            (211,),
        ]
        assert connection.execute(f"SELECT payload FROM {_CHECKPOINT_TABLE} WHERE id IN (43, 89) ORDER BY id").fetchall()
    original = database_path.read_bytes()

    _expect_failed_recovery(database_path, original, ("integrity", "structural", "malformed", "corrupt", "page"))
    _assert_payload_corrupt(database_path, _CHECKPOINT_TABLE, 211)


def test_nonzero_detached_overflow_tail_must_match_checkpoint_hash(tmp_path: Path) -> None:
    database_path = tmp_path / "tampered-tail.sqlite3"
    _create_database(database_path)
    page_size, overflow_pages = _overflow_pages(database_path)
    chain = _overflow_chain(database_path, page_size, overflow_pages)
    assert len(chain) > 2
    _break_first_overflow_page(database_path, _CHECKPOINT_TABLE, 211)

    tamper_offset = (chain[-1] - 1) * page_size + 4 + 1
    with database_path.open("r+b") as database_file:
        database_file.seek(tamper_offset)
        assert database_file.read(1) == b"x"
        database_file.seek(tamper_offset)
        database_file.write(b"y")
        database_file.flush()
        os.fsync(database_file.fileno())
    original = database_path.read_bytes()

    _expect_failed_recovery(database_path, original, ("content_hash", "mismatch"))
    _assert_payload_corrupt(database_path, _CHECKPOINT_TABLE, 211)


def test_512_byte_pages_exceed_the_recovery_diagnostic_limit(tmp_path: Path) -> None:
    database_path = tmp_path / "diagnostic-limit.sqlite3"
    _create_database(database_path, page_size=512)
    _page_size, overflow_pages = _overflow_pages(database_path)
    assert len(overflow_pages) - 1 > 100
    _break_first_overflow_page(database_path, _CHECKPOINT_TABLE, 211)
    original = database_path.read_bytes()

    _expect_failed_recovery(database_path, original, ("truncated",))
    _assert_payload_corrupt(database_path, _CHECKPOINT_TABLE, 211)
