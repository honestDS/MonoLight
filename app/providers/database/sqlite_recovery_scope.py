"""
在临时数据库副本中核实损坏范围是否仅涉及待移除的检查点快照，解析物理诊断、
验证溢出链归属并校验临时重接结果，同时保持源数据库原样。
"""

import json
import re
import sqlite3
import struct
import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from app.core.constants import (
    SQLITE_INTEGRITY_MAX_ERRORS,
    SQLITE_RECOVERY_CHECKPOINT_TABLE,
    SQLITE_RECOVERY_COPY_BATCH_SIZE,
    SQLITE_RECOVERY_STRUCTURE_ERROR_LIMIT,
)
from app.core.utils.dispatcher.checkpoint_message import checkpoint_message_hash

_OVERFLOW_ERROR = re.compile(r"Tree (\d+) page (\d+) cell (\d+): overflow list length is (\d+) but should be (\d+)")
_UNUSED_PAGE_ERROR = re.compile(r"Page (\d+): never used")
_DATABASE_HEADER = b"SQLite format 3\x00"


@dataclass(frozen=True)
class _OverflowDamage:
    root: int
    page: int
    cell: int
    actual: int
    expected: int


@dataclass(frozen=True)
class _Diagnostics:
    overflows: tuple[_OverflowDamage, ...]
    unused_pages: tuple[int, ...]


@dataclass(frozen=True)
class _DatabaseLayout:
    page_size: int
    usable_size: int
    page_count: int


@dataclass(frozen=True)
class _RowTail:
    checkpoint_id: int
    page: int
    missing_pages: int


def _read_diagnostics(source: sqlite3.Connection, removed_ids: tuple[int, ...]) -> _Diagnostics:
    # 校验允许移除的记录标识并解析限定类型的溢出链与未使用页诊断。
    if any(not isinstance(value, int) or isinstance(value, bool) for value in removed_ids):
        raise ValueError("removed checkpoint IDs must be integers")
    if not removed_ids or len(set(removed_ids)) != len(removed_ids):
        raise ValueError("removed checkpoint IDs must be non-empty and unique")

    result = source.execute("SELECT integrity_check FROM pragma_integrity_check LIMIT 1").fetchone()
    if result is None or not isinstance(result[0], str):
        raise ValueError("integrity_check returned no combined diagnostic")
    lines = result[0].splitlines()
    if not lines or lines[0] != "*** in database main ***":
        raise ValueError("integrity_check diagnostic has no strict main-database header")
    if len(lines) >= SQLITE_RECOVERY_STRUCTURE_ERROR_LIMIT:
        raise ValueError("integrity_check diagnostic may be truncated")

    schema_rows = source.execute(
        "SELECT rootpage FROM sqlite_schema WHERE type = 'table' AND name = ?",
        (SQLITE_RECOVERY_CHECKPOINT_TABLE,),
    ).fetchall()
    if len(schema_rows) != 1 or not isinstance(schema_rows[0][0], int) or schema_rows[0][0] < 1:
        raise ValueError("checkpoint table rootpage is unavailable")
    checkpoint_root = schema_rows[0][0]

    overflows: list[_OverflowDamage] = []
    unused_pages: list[int] = []
    cell_keys: set[tuple[int, int]] = set()
    for line in lines[1:]:
        overflow_match = _OVERFLOW_ERROR.fullmatch(line)
        unused_match = _UNUSED_PAGE_ERROR.fullmatch(line)
        if overflow_match is None and unused_match is None:
            raise ValueError(f"unsupported integrity_check diagnostic: {line!r}")
        if overflow_match is None:
            unused_pages.append(int(unused_match.group(1)))
            continue

        damage = _OverflowDamage(*(int(value) for value in overflow_match.groups()))
        if damage.root != checkpoint_root:
            raise ValueError(f"overflow diagnostic names non-checkpoint root {damage.root}")
        if damage.page < 1 or damage.actual < 1 or damage.expected <= damage.actual:
            raise ValueError("overflow diagnostic has invalid page or chain lengths")
        key = (damage.page, damage.cell)
        if key in cell_keys:
            raise ValueError(f"duplicate damaged cell diagnostic {key!r}")
        cell_keys.add(key)
        overflows.append(damage)

    if len(overflows) != len(removed_ids):
        raise ValueError("damaged checkpoint row count differs from removed IDs")
    if len(set(unused_pages)) != len(unused_pages):
        raise ValueError("integrity_check repeated an unused page")
    if set(unused_pages).intersection(item.page for item in overflows):
        raise ValueError("a checkpoint leaf page is also diagnosed as never used")
    missing_count = sum(item.expected - item.actual for item in overflows)
    if len(unused_pages) != missing_count:
        raise ValueError("unused page count does not match diagnosed overflow gaps")
    return _Diagnostics(tuple(overflows), tuple(unused_pages))


def _read_exact(stream: BinaryIO, offset: int, size: int) -> bytes:
    # 按偏移读取指定长度字节并校验读取完整。
    stream.seek(offset)
    value = stream.read(size)
    if len(value) != size:
        raise ValueError(f"short database read at offset {offset}")
    return value


def _database_layout(stream: BinaryIO) -> _DatabaseLayout:
    # 校验SQLite文件头及页边界并返回页面布局。
    header = _read_exact(stream, 0, 100)
    if header[:16] != _DATABASE_HEADER:
        raise ValueError("temporary backup has an invalid SQLite header")
    page_size = int.from_bytes(header[16:18], "big")
    if page_size == 1:
        page_size = 65536
    if page_size < 512 or page_size > 65536 or page_size & (page_size - 1):
        raise ValueError(f"invalid SQLite page size {page_size}")
    reserved = header[20]
    usable_size = page_size - reserved
    if usable_size < 480:
        raise ValueError(f"invalid SQLite usable page size {usable_size}")

    stream.seek(0, 2)
    file_size = stream.tell()
    if file_size < page_size or file_size % page_size:
        raise ValueError("temporary backup length is not on a SQLite page boundary")
    return _DatabaseLayout(page_size, usable_size, file_size // page_size)


def _read_page(stream: BinaryIO, layout: _DatabaseLayout, page_number: int) -> bytes:
    # 校验页号范围并读取完整数据库页。
    if page_number < 1 or page_number > layout.page_count:
        raise ValueError(f"SQLite page {page_number} is outside the backup")
    return _read_exact(stream, (page_number - 1) * layout.page_size, layout.page_size)


def _read_varint(page: bytes, offset: int, limit: int) -> tuple[int, int]:
    # 在页边界内解码SQLite变长整数并返回新偏移。
    value = 0
    for index in range(8):
        if offset + index >= limit:
            raise ValueError("SQLite varint extends beyond its page")
        byte = page[offset + index]
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            return value, offset + index + 1
    if offset + 8 >= limit:
        raise ValueError("SQLite nine-byte varint extends beyond its page")
    return (value << 8) | page[offset + 8], offset + 9


def _cell_tail(
    stream: BinaryIO,
    layout: _DatabaseLayout,
    damage: _OverflowDamage,
    removed_ids: set[int],
    seen_rows: set[int],
    seen_overflow_pages: set[int],
    unused_pages: set[int],
) -> _RowTail:
    # 核实损坏单元对应允许移除的记录及其溢出链，返回链尾和缺页数。
    page = _read_page(stream, layout, damage.page)
    header_start = 100 if damage.page == 1 else 0
    if header_start + 8 > layout.usable_size or page[header_start] != 0x0D:
        raise ValueError(f"damaged checkpoint page {damage.page} is not a table leaf")
    cell_count = int.from_bytes(page[header_start + 3 : header_start + 5], "big")
    pointer_end = header_start + 8 + 2 * cell_count
    if damage.cell >= cell_count or pointer_end > layout.usable_size:
        raise ValueError(f"damaged cell index {damage.cell} is outside page {damage.page}")

    cell_offset = int.from_bytes(page[header_start + 8 + 2 * damage.cell : header_start + 10 + 2 * damage.cell], "big")
    if cell_offset < pointer_end or cell_offset >= layout.usable_size:
        raise ValueError(f"damaged cell offset is invalid on page {damage.page}")
    payload_size, cursor = _read_varint(page, cell_offset, layout.usable_size)
    rowid, cursor = _read_varint(page, cursor, layout.usable_size)
    if rowid >= 1 << 63:
        rowid -= 1 << 64
    if rowid not in removed_ids or rowid in seen_rows:
        raise ValueError(f"damaged cell resolves to unexpected or repeated checkpoint ID {rowid}")
    seen_rows.add(rowid)

    minimum_local = ((layout.usable_size - 12) * 32 // 255) - 23
    maximum_local = layout.usable_size - 35
    if payload_size <= maximum_local:
        raise ValueError(f"checkpoint {rowid} does not require overflow pages")
    candidate_local = minimum_local + ((payload_size - minimum_local) % (layout.usable_size - 4))
    local_payload = candidate_local if candidate_local <= maximum_local else minimum_local
    overflow_offset = cursor + local_payload
    if overflow_offset + 4 > layout.usable_size:
        raise ValueError(f"checkpoint {rowid} overflow pointer is outside its leaf page")

    page_number = int.from_bytes(page[overflow_offset : overflow_offset + 4], "big")
    tail_page = 0
    for _index in range(damage.actual):
        if page_number <= 1 or page_number in unused_pages or page_number in seen_overflow_pages:
            raise ValueError(f"checkpoint {rowid} has an invalid, repeated, or unused overflow page")
        overflow_page = _read_page(stream, layout, page_number)
        seen_overflow_pages.add(page_number)
        tail_page = page_number
        page_number = int.from_bytes(overflow_page[:4], "big")
    if page_number != 0:
        raise ValueError(f"checkpoint {rowid} overflow chain exceeds diagnosed length")

    bytes_after_local = payload_size - local_payload
    expected_pages = (bytes_after_local + layout.usable_size - 5) // (layout.usable_size - 4)
    if expected_pages != damage.expected:
        raise ValueError(f"checkpoint {rowid} payload size implies {expected_pages} overflow pages")
    return _RowTail(rowid, tail_page, damage.expected - damage.actual)


def _zero_page_mode(
    stream: BinaryIO,
    layout: _DatabaseLayout,
    unused_pages: tuple[int, ...],
) -> bool:
    # 检查诊断中的未使用页是否全部为零。
    for page_number in unused_pages:
        if any(_read_page(stream, layout, page_number)):
            return False
    return True


def _nonzero_chains(
    stream: BinaryIO,
    layout: _DatabaseLayout,
    unused_pages: tuple[int, ...],
    tails: tuple[_RowTail, ...],
) -> dict[int, tuple[int, ...]]:
    # 校验非零未使用页组成的独立链并按长度与损坏记录唯一匹配。
    unused_set = set(unused_pages)
    next_page: dict[int, int] = {}
    indegree = dict.fromkeys(unused_pages, 0)
    for page_number in unused_pages:
        page = _read_page(stream, layout, page_number)
        following = int.from_bytes(page[:4], "big")
        if following != 0 and following not in unused_set:
            raise ValueError(f"unused page {page_number} points outside the unused-page set")
        next_page[page_number] = following
        if following == 0:
            continue
        indegree[following] += 1
        if indegree[following] > 1:
            raise ValueError(f"unused overflow chains cross at page {following}")

    chains: list[tuple[int, ...]] = []
    visited: set[int] = set()
    for start_page, incoming in indegree.items():
        if incoming != 0:
            continue
        chain: list[int] = []
        current = start_page
        while current != 0:
            if current in visited:
                raise ValueError("unused overflow pages contain a cycle or shared chain")
            visited.add(current)
            chain.append(current)
            current = next_page[current]
        chains.append(tuple(chain))
    if visited != unused_set:
        raise ValueError("unused overflow pages contain a cycle")

    chains_by_length: dict[int, tuple[int, ...]] = {}
    for chain in chains:
        if len(chain) in chains_by_length:
            raise ValueError(f"unused overflow chain length {len(chain)} is ambiguous")
        chains_by_length[len(chain)] = chain
    if len({tail.missing_pages for tail in tails}) != len(tails):
        raise ValueError("damaged rows have ambiguous missing-page counts")
    if set(chains_by_length) != {tail.missing_pages for tail in tails}:
        raise ValueError("unused overflow chains do not uniquely match damaged rows")
    return chains_by_length


def _reconnect_tails(
    stream: BinaryIO,
    layout: _DatabaseLayout,
    tails: tuple[_RowTail, ...],
    diagnostics: _Diagnostics,
) -> bool:
    # 在证明用临时副本中接回溢出链，返回是否使用全零页模式。
    zero_mode = _zero_page_mode(stream, layout, diagnostics.unused_pages)
    chains_by_length: dict[int, tuple[int, ...]] = {}
    if not zero_mode:
        chains_by_length = _nonzero_chains(stream, layout, diagnostics.unused_pages, tails)

    page_groups: dict[int, tuple[int, ...]] = {}
    if zero_mode:
        ordered_pages = iter(sorted(diagnostics.unused_pages))
        for tail in sorted(tails, key=lambda item: item.checkpoint_id):
            page_groups[tail.checkpoint_id] = tuple(next(ordered_pages) for _ in range(tail.missing_pages))
    else:
        for tail in tails:
            page_groups[tail.checkpoint_id] = chains_by_length[tail.missing_pages]

    for tail in tails:
        pages = page_groups[tail.checkpoint_id]
        if not pages or tail.page == 0:
            raise ValueError(f"checkpoint {tail.checkpoint_id} has no existing overflow tail")
        stream.seek((tail.page - 1) * layout.page_size)
        stream.write(struct.pack(">I", pages[0]))
        if zero_mode:
            for page_number, following in zip(pages, pages[1:] + (0,)):
                stream.seek((page_number - 1) * layout.page_size)
                stream.write(struct.pack(">I", following))
    stream.flush()
    return zero_mode


def _reject_json_constant(value: str) -> None:
    # 拒绝JSON非标准数值常量。
    raise ValueError(f"invalid JSON constant {value}")


def _validate_payload_hashes(proof: sqlite3.Connection, tails: tuple[_RowTail, ...]) -> None:
    # 校验重接后检查点正文可读取且与保存摘要一致。
    table = SQLITE_RECOVERY_CHECKPOINT_TABLE.replace('"', '""')
    for tail in tails:
        row = proof.execute(f'SELECT payload, content_hash FROM "{table}" WHERE id = ?', (tail.checkpoint_id,)).fetchone()
        if row is None:
            raise ValueError(f"checkpoint {tail.checkpoint_id} is unreadable after reconnecting its overflow chain")
        try:
            payload = json.loads(row[0], parse_constant=_reject_json_constant)
            if not isinstance(payload, dict):
                raise ValueError("payload is not a JSON object")
            actual_hash = checkpoint_message_hash(payload)
        except (TypeError, ValueError, UnicodeDecodeError, RecursionError) as error:
            raise ValueError(f"checkpoint {tail.checkpoint_id} payload validation failed: {error}") from error
        if actual_hash != row[1]:
            raise ValueError(f"checkpoint {tail.checkpoint_id} content_hash mismatch")


def _verify_proof(
    proof_path: Path,
    tails: tuple[_RowTail, ...],
    zero_mode: bool,
    removed_ids: tuple[int, ...],
) -> None:
    # 验证临时副本完整性、按模式校验正文摘要并核对修复标识集合。
    with closing(sqlite3.connect(f"{proof_path.resolve().as_uri()}?mode=rw", uri=True)) as proof:
        proof.execute("PRAGMA query_only = ON")
        results = proof.execute(f"PRAGMA integrity_check({SQLITE_INTEGRITY_MAX_ERRORS})").fetchall()
        if results != [("ok",)]:
            raise ValueError(f"temporary proof integrity_check failed: {results!r}")
        if not zero_mode:
            _validate_payload_hashes(proof, tails)

    repaired_ids = {tail.checkpoint_id for tail in tails}
    if repaired_ids != set(removed_ids):
        raise ValueError("repaired checkpoint IDs do not exactly match removed IDs")


def _prove_temporary_copy(
    source: sqlite3.Connection,
    temporary_parent: Path,
    removed_ids: tuple[int, ...],
) -> None:
    # 建立隔离副本、移除副本视图以取得完整诊断并验证重接后的损坏范围。
    with tempfile.TemporaryDirectory(prefix="scope-", dir=temporary_parent) as directory:
        proof_path = Path(directory) / "proof.db"
        with closing(sqlite3.connect(proof_path)) as proof:
            source.backup(proof, pages=SQLITE_RECOVERY_COPY_BATCH_SIZE)
            views = proof.execute("SELECT name FROM sqlite_schema WHERE type = 'view'").fetchall()
            for (view_name,) in views:
                quoted_name = view_name.replace('"', '""')
                proof.execute(f'DROP VIEW "{quoted_name}"')
            proof.commit()
            # SQLite 3.51.3 skips unused-page diagnostics when a view has rootpage 0.
            # Drop views only from this proof copy to obtain the complete physical diagnosis.
            proof.execute("PRAGMA query_only = ON")
            diagnostics = _read_diagnostics(proof, removed_ids)

        with proof_path.open("r+b") as raw:
            layout = _database_layout(raw)
            unused_set = set(diagnostics.unused_pages)
            seen_rows: set[int] = set()
            seen_overflow_pages: set[int] = set()
            tails = tuple(
                _cell_tail(
                    raw,
                    layout,
                    damage,
                    set(removed_ids),
                    seen_rows,
                    seen_overflow_pages,
                    unused_set,
                )
                for damage in diagnostics.overflows
            )
            if seen_rows != set(removed_ids):
                raise ValueError("diagnosed cell IDs do not exactly match removed IDs")
            zero_mode = _reconnect_tails(raw, layout, tails, diagnostics)

        _verify_proof(proof_path, tails, zero_mode, removed_ids)


def validate_source_damage(
    source: sqlite3.Connection,
    temporary_parent: Path,
    removed_checkpoint_ids: tuple[int, ...],
) -> None:
    # 验证源库损坏仅限于允许移除的检查点记录，验证过程只操作临时副本。
    _prove_temporary_copy(source, temporary_parent, removed_checkpoint_ids)
