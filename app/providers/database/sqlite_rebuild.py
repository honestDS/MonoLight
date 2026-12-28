"""SQLite 恢复候选库重建模块。

本模块从只读损坏快照逐表复制健康数据，构建并校验候选库；仅允许排除经范围验证且无引用的损坏检查点记录，并核对数据库结构、外键、行数和内容摘要。实际写回源库由恢复协调模块负责。
"""

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.constants import (
    ERR_SQLITE_RECOVERY_UNSUPPORTED,
    SQLITE_INTEGRITY_MAX_ERRORS,
    SQLITE_RECOVERY_CHECKPOINT_TABLE,
    SQLITE_RECOVERY_COPY_BATCH_SIZE,
)
from app.core.i18n import t
from app.core.utils.dispatcher.checkpoint_message import checkpoint_message_hash
from app.providers.database.sqlite_recovery_scope import validate_source_damage


@dataclass(frozen=True)
class SQLiteRebuildResult:
    removed_checkpoint_ids: tuple[int, ...]
    table_counts: dict[str, int]


class SQLiteRecoveryUnsupported(RuntimeError):
    pass


def _unsupported(details: str) -> None:
    # 抛出带原因的不支持恢复异常。
    raise SQLiteRecoveryUnsupported(t(ERR_SQLITE_RECOVERY_UNSUPPORTED, details=details))


def _quote_identifier(identifier: str) -> str:
    # 引用并转义 SQLite 标识符。
    return '"' + identifier.replace('"', '""') + '"'


def _source_uri(path: Path) -> str:
    # 生成源库只读 URI。
    return f"{path.resolve().as_uri()}?mode=ro"


def _target_uri(path: Path) -> str:
    # 生成已创建候选库可写 URI。
    return f"{path.resolve().as_uri()}?mode=rw"


def _schema(connection: sqlite3.Connection) -> list[tuple[str, str, str, str | None]]:
    # 读取数据库结构对象定义。
    return connection.execute("SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY rowid").fetchall()


def _table_xinfo(connection: sqlite3.Connection, table_name: str) -> list[tuple[Any, ...]]:
    # 读取含生成列信息的表列元数据。
    return connection.execute(f"PRAGMA table_xinfo({_quote_identifier(table_name)})").fetchall()


def _require_recovery_schema(
    connection: sqlite3.Connection,
    schema: list[tuple[str, str, str, str | None]],
) -> list[str]:
    # 校验支持的恢复结构和必需表列并返回业务表名。
    table_sql: dict[str, str | None] = {}
    for object_type, name, _table_name, sql in schema:
        if object_type != "table":
            continue
        table_sql[name] = sql
        if sql is None:
            continue
        normalized_sql = " ".join(sql.lstrip().upper().split())
        if normalized_sql.startswith("CREATE VIRTUAL TABLE"):
            _unsupported(f"table {name}: virtual tables are outside the supported recovery scope")

    table_names = [name for name in table_sql if not name.startswith("sqlite_")]
    required_columns = {
        SQLITE_RECOVERY_CHECKPOINT_TABLE: ("id", "payload", "content_hash"),
        "session_reply_checkpoint_message_reference": ("message_id",),
        "session_reply_work_checkpoint": ("work_id", "checkpoint"),
        "session_reply_work_item": ("id", "execution_state"),
    }
    for table_name, columns in required_columns.items():
        if table_name not in table_sql or table_sql[table_name] is None:
            _unsupported(f"table {table_name}: required table or CREATE TABLE SQL is missing")
        table_info = _table_xinfo(connection, table_name)
        actual_columns = {column[1] for column in table_info}
        missing_columns = [column for column in columns if column not in actual_columns]
        if missing_columns:
            _unsupported(f"table {table_name}: required columns missing: {', '.join(missing_columns)}")
        non_insertable = [column for column in table_info if column[1] in columns and column[6] != 0]
        if non_insertable:
            _unsupported(f"table {table_name}: required columns must be directly readable and insertable")
    return table_names


def _table_layout(
    connection: sqlite3.Connection,
    table_name: str,
    xinfo: list[tuple[Any, ...]],
) -> tuple[list[str], list[str], str | None, list[str]]:
    # 确定可插入列、摘要列、行标识和稳定排序。
    if not xinfo:
        _unsupported(f"table {table_name}: table_xinfo returned no columns")
    if any(column[6] == 1 for column in xinfo):
        _unsupported(f"table {table_name}: hidden columns are unsupported")
    insert_columns = [column[1] for column in xinfo if column[6] == 0]
    digest_columns = [column[1] for column in xinfo if column[6] != 1]
    if not insert_columns:
        _unsupported(f"table {table_name}: no insertable columns")

    table_rows = connection.execute(f"PRAGMA table_list({_quote_identifier(table_name)})").fetchall()
    table_info = None
    for row in table_rows:
        if row[0] == "main" and row[1] == table_name:
            table_info = row
            break
    if table_info is None:
        _unsupported(f"table {table_name}: table_list metadata is missing")

    if table_info[4]:
        primary_key = [(column[5], column[1]) for column in xinfo if column[5] > 0]
        primary_key.sort()
        order_columns = [column_name for _position, column_name in primary_key]
        if not order_columns:
            _unsupported(f"table {table_name}: WITHOUT ROWID table has no primary key")
        return insert_columns, digest_columns, None, order_columns

    shadowed_names = {column[1].casefold() for column in xinfo}
    rowid_alias = None
    for alias in ("_rowid_", "rowid", "oid"):
        if alias.casefold() not in shadowed_names:
            rowid_alias = alias
            break
    if rowid_alias is None:
        _unsupported(f"table {table_name}: all rowid aliases are shadowed")
    return insert_columns, digest_columns, rowid_alias, [rowid_alias]


def _table_select_sql(
    table_name: str,
    layout: tuple[list[str], list[str], str | None, list[str]],
    order_columns: list[str] | None = None,
) -> str:
    # 生成不经索引且顺序稳定的整表读取语句。
    _insert_columns, digest_columns, rowid_alias, default_order = layout
    selected_columns = list(digest_columns)
    if rowid_alias is not None:
        selected_columns.insert(0, rowid_alias)
    ordering = order_columns or default_order
    selected_sql = ", ".join(_quote_identifier(column) for column in selected_columns)
    order_sql = ", ".join(_quote_identifier(column) for column in ordering)
    return f"SELECT {selected_sql} FROM {_quote_identifier(table_name)} NOT INDEXED ORDER BY {order_sql}"


def _update_digest(digest: Any, row: tuple[Any, ...]) -> None:
    # 按值类型和长度将一行数据计入摘要。
    digest.update(b"R")
    digest.update(len(row).to_bytes(4, "big"))
    for value in row:
        if value is None:
            kind = b"N"
            raw = b""
        elif isinstance(value, bytes):
            kind = b"B"
            raw = value
        elif isinstance(value, int):
            kind = b"I"
            raw = str(value).encode("utf-8")
        elif isinstance(value, float):
            kind = b"F"
            raw = str(value).encode("utf-8")
        else:
            kind = b"T"
            raw = str(value).encode("utf-8")
        digest.update(kind)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)


def _rows(cursor: sqlite3.Cursor):
    # 分批读取游标并逐行提供数据。
    while batch := cursor.fetchmany(SQLITE_RECOVERY_COPY_BATCH_SIZE):
        yield from batch


def _table_digest(
    connection: sqlite3.Connection,
    table_name: str,
    layout: tuple[list[str], list[str], str | None, list[str]],
    order_columns: list[str] | None = None,
) -> tuple[int, str]:
    # 统计稳定顺序下表行数与内容摘要。
    cursor = connection.execute(_table_select_sql(table_name, layout, order_columns))
    digest = hashlib.sha256()
    count = 0
    for row in _rows(cursor):
        _update_digest(digest, row)
        count += 1
    return count, digest.hexdigest()


def _insert_statement(
    table_name: str,
    layout: tuple[list[str], list[str], str | None, list[str]],
) -> tuple[str, list[int]]:
    # 生成保留行标识的插入语句及源行列映射。
    insert_columns, digest_columns, rowid_alias, _order_columns = layout
    columns = list(insert_columns)
    row_offset = 0
    if rowid_alias is not None:
        columns.insert(0, rowid_alias)
        row_offset = 1
    indexes = [digest_columns.index(column) + row_offset for column in insert_columns]
    if rowid_alias is not None:
        indexes.insert(0, 0)
    quoted_columns = ", ".join(_quote_identifier(column) for column in columns)
    placeholders = ", ".join("?" for _column in columns)
    statement = f"INSERT INTO {_quote_identifier(table_name)} ({quoted_columns}) VALUES ({placeholders})"
    return statement, indexes


def _copy_table(
    source: sqlite3.Connection,
    target: sqlite3.Connection,
    table_name: str,
    layout: tuple[list[str], list[str], str | None, list[str]],
) -> tuple[int, str]:
    # 逐行复制普通表并统计行数和摘要。
    cursor = source.execute(_table_select_sql(table_name, layout))
    insert_sql, insert_indexes = _insert_statement(table_name, layout)
    digest = hashlib.sha256()
    count = 0
    for row in _rows(cursor):
        _update_digest(digest, row)
        target.execute(insert_sql, tuple(row[index] for index in insert_indexes))
        count += 1
    return count, digest.hexdigest()


def _is_corrupt(error: sqlite3.DatabaseError) -> bool:
    # 判断是否 SQLite 结构损坏错误。
    code = getattr(error, "sqlite_errorcode", None)
    return isinstance(code, int) and (code & 0xFF) == sqlite3.SQLITE_CORRUPT


def _reject_json_constant(value: str) -> None:
    # 拒绝 JSON 非标准数值常量。
    raise ValueError(f"invalid JSON constant {value}")


def _json_object(raw: Any, table_name: str, row_id: int) -> dict[str, Any]:
    # 解析严格 JSON 对象并为异常附带表行定位。
    try:
        value = json.loads(raw, parse_constant=_reject_json_constant)
    except (TypeError, ValueError, UnicodeDecodeError, RecursionError) as error:
        _unsupported(f"table {table_name}, id {row_id}: invalid JSON: {error}")
    if not isinstance(value, dict):
        _unsupported(f"table {table_name}, id {row_id}: JSON value is not an object")
    return value


def _validate_checkpoint_payload(payload: Any, expected_hash: Any, checkpoint_id: int) -> None:
    # 验证检查点正文对象及保存摘要。
    parsed = _json_object(payload, SQLITE_RECOVERY_CHECKPOINT_TABLE, checkpoint_id)
    try:
        actual_hash = checkpoint_message_hash(parsed)
    except (TypeError, ValueError, RecursionError) as error:
        _unsupported(f"table {SQLITE_RECOVERY_CHECKPOINT_TABLE}, id {checkpoint_id}: invalid payload: {error}")
    if actual_hash != expected_hash:
        _unsupported(f"table {SQLITE_RECOVERY_CHECKPOINT_TABLE}, id {checkpoint_id}: content_hash mismatch")


def _copy_checkpoint_table(
    source: sqlite3.Connection,
    target: sqlite3.Connection,
    layout: tuple[list[str], list[str], str | None, list[str]],
) -> tuple[int, int, str, tuple[int, ...]]:
    # 按主键读取检查点，校验并复制可读行，登记因损坏不可读的行标识。
    table_name = SQLITE_RECOVERY_CHECKPOINT_TABLE
    insert_sql, insert_indexes = _insert_statement(table_name, layout)
    insert_columns, digest_columns, rowid_alias, _order_columns = layout
    if "id" not in insert_columns:
        _unsupported(f"table {table_name}: id is not an insertable column")
    id_info = None
    primary_key_columns = []
    for column in _table_xinfo(source, table_name):
        if column[1] == "id":
            id_info = column
        if column[5] > 0:
            primary_key_columns.append(column[1])
    if id_info is None or (id_info[2] or "").upper() != "INTEGER" or id_info[5] != 1 or len(primary_key_columns) != 1 or rowid_alias is None:
        _unsupported(f"table {table_name}: id is not an INTEGER PRIMARY KEY rowid")
    id_expression = _quote_identifier("id")
    ids_cursor = source.execute(f"SELECT {id_expression} FROM {_quote_identifier(table_name)} NOT INDEXED ORDER BY {id_expression}")
    selected_columns = list(digest_columns)
    if rowid_alias is not None:
        selected_columns.insert(0, rowid_alias)
    full_row_sql = f"SELECT {', '.join(_quote_identifier(column) for column in selected_columns)} FROM {_quote_identifier(table_name)} NOT INDEXED WHERE {id_expression} = ?"
    payload_index = selected_columns.index("payload")
    hash_index = selected_columns.index("content_hash")
    id_index = selected_columns.index("id")
    digest = hashlib.sha256()
    source_count = 0
    copied_count = 0
    removed_ids: list[int] = []
    for id_row in _rows(ids_cursor):
        checkpoint_id = id_row[0]
        source_count += 1
        if not isinstance(checkpoint_id, int) or isinstance(checkpoint_id, bool):
            _unsupported(f"table {table_name}: non-integer checkpoint id {checkpoint_id!r}")
        try:
            row = source.execute(full_row_sql, (checkpoint_id,)).fetchone()
        except sqlite3.DatabaseError as error:
            if not _is_corrupt(error):
                raise
            removed_ids.append(checkpoint_id)
            continue
        if row is None:
            _unsupported(f"table {table_name}, id {checkpoint_id}: row disappeared from the source snapshot")
        if row[id_index] != checkpoint_id:
            _unsupported(f"table {table_name}, id {checkpoint_id}: primary-key lookup returned a different row")
        _validate_checkpoint_payload(row[payload_index], row[hash_index], checkpoint_id)
        _update_digest(digest, row)
        target.execute(insert_sql, tuple(row[index] for index in insert_indexes))
        copied_count += 1
    return source_count, copied_count, digest.hexdigest(), tuple(removed_ids)


def _check_id_list(value: Any, table_name: str, row_id: int, field: str, removed_ids: set[int]) -> None:
    # 检查消息标识列表类型及是否仍引用待移除记录。
    if not isinstance(value, list):
        _unsupported(f"table {table_name}, id {row_id}: {field} is not an ID list")
    for message_id in value:
        if not isinstance(message_id, int) or isinstance(message_id, bool):
            _unsupported(f"table {table_name}, id {row_id}: {field} contains a non-integer ID")
        if message_id in removed_ids:
            _unsupported(f"table {table_name}, id {row_id}: {field} still references checkpoint {message_id}")


def _validate_removed_references(source: sqlite3.Connection, removed_ids: tuple[int, ...]) -> None:
    # 检查关联表、检查点和冻结上下文均未引用待移除记录。
    if not removed_ids:
        return
    reference_table = "session_reply_checkpoint_message_reference"
    quoted_reference = _quote_identifier(reference_table)
    for checkpoint_id in removed_ids:
        reference = source.execute(
            f"SELECT 1 FROM {quoted_reference} WHERE {_quote_identifier('message_id')} = ? LIMIT 1",
            (checkpoint_id,),
        ).fetchone()
        if reference is not None:
            _unsupported(f"table {reference_table}, message_id {checkpoint_id}: reference remains")

    checkpoint_table = "session_reply_work_checkpoint"
    checkpoint_cursor = source.execute(f"SELECT {_quote_identifier('work_id')}, {_quote_identifier('checkpoint')} FROM {_quote_identifier(checkpoint_table)} NOT INDEXED ORDER BY {_quote_identifier('work_id')}")
    removed_set = set(removed_ids)
    for work_id, raw_checkpoint in _rows(checkpoint_cursor):
        checkpoint = _json_object(raw_checkpoint, checkpoint_table, work_id)
        for field in ("messages", "turn_messages"):
            if field not in checkpoint:
                continue
            _check_id_list(checkpoint[field], checkpoint_table, work_id, field, removed_set)

    work_table = "session_reply_work_item"
    work_cursor = source.execute(f"SELECT {_quote_identifier('id')}, {_quote_identifier('execution_state')} FROM {_quote_identifier(work_table)} NOT INDEXED ORDER BY {_quote_identifier('id')}")
    for work_id, raw_state in _rows(work_cursor):
        state = _json_object(raw_state, work_table, work_id)
        if "frozen_context_message_ids" not in state:
            continue
        _check_id_list(state["frozen_context_message_ids"], work_table, work_id, "frozen_context_message_ids", removed_set)


def _integrity_check(connection: sqlite3.Connection, table_name: str | None = None) -> list[str]:
    # 读取全库或指定表的完整性检查结果。
    if table_name is None:
        cursor = connection.execute(f"PRAGMA integrity_check({SQLITE_INTEGRITY_MAX_ERRORS})")
    else:
        cursor = connection.execute(f"PRAGMA integrity_check({_quote_identifier(table_name)})")
    return [row[0] for row in cursor.fetchmany(SQLITE_INTEGRITY_MAX_ERRORS)]


def _check_source_integrity(source: sqlite3.Connection, table_names: list[str]) -> None:
    # 验证其他表健康且检查点表存在预期损坏。
    for table_name in table_names:
        if table_name == SQLITE_RECOVERY_CHECKPOINT_TABLE:
            continue
        try:
            results = _integrity_check(source, table_name)
        except sqlite3.DatabaseError as error:
            if not _is_corrupt(error):
                raise
            _unsupported(f"table {table_name}: integrity_check reported corruption: {error}")
        if results != ["ok"]:
            _unsupported(f"table {table_name}: integrity_check failed: {'; '.join(results)}")

    try:
        checkpoint_results = _integrity_check(source, SQLITE_RECOVERY_CHECKPOINT_TABLE)
    except sqlite3.DatabaseError as error:
        if not _is_corrupt(error):
            raise
        return
    if not checkpoint_results or checkpoint_results == ["ok"]:
        _unsupported(f"table {SQLITE_RECOVERY_CHECKPOINT_TABLE}: scoped integrity_check found no damage")


def _copy_sequence(source: sqlite3.Connection, target: sqlite3.Connection, schema: list[tuple[str, str, str, str | None]]) -> None:
    # 复制并核对自增序列，按需在候选库建立系统序列表。
    source_has_sequence = any(item[0] == "table" and item[1] == "sqlite_sequence" for item in schema)
    if not source_has_sequence:
        return
    sequence_rows = source.execute("SELECT name, seq FROM sqlite_sequence ORDER BY rowid").fetchall()
    target_has_sequence = target.execute("SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'sqlite_sequence'").fetchone()
    if target_has_sequence is None:
        existing_names = {item[1] for item in schema}
        bootstrap_name = "__sqlite_rebuild_sequence_bootstrap"
        suffix = 0
        while bootstrap_name in existing_names:
            suffix += 1
            bootstrap_name = f"__sqlite_rebuild_sequence_bootstrap_{suffix}"
        quoted_bootstrap = _quote_identifier(bootstrap_name)
        target.execute(f"CREATE TABLE {quoted_bootstrap} (id INTEGER PRIMARY KEY AUTOINCREMENT)")
        target.execute(f"DROP TABLE {quoted_bootstrap}")
    target.execute("DELETE FROM sqlite_sequence")
    target.executemany("INSERT INTO sqlite_sequence(name, seq) VALUES (?, ?)", sequence_rows)
    copied_rows = target.execute("SELECT name, seq FROM sqlite_sequence ORDER BY rowid").fetchall()
    if copied_rows != sequence_rows:
        _unsupported("table sqlite_sequence: source sequence values were not preserved")


def _create_schema_tables(target: sqlite3.Connection, schema: list[tuple[str, str, str, str | None]]) -> None:
    # 根据源结构创建业务表。
    for object_type, name, _table_name, sql in schema:
        if object_type != "table" or name.startswith("sqlite_"):
            continue
        if sql is None:
            _unsupported(f"table {name}: CREATE TABLE SQL is missing")
        target.execute(sql)


def _create_schema_objects(target: sqlite3.Connection, schema: list[tuple[str, str, str, str | None]]) -> None:
    # 重建索引、触发器和视图。
    for object_type, name, _table_name, sql in schema:
        if object_type not in ("index", "trigger", "view") or sql is None:
            continue
        target.execute(sql)


def _initialize_target(target: sqlite3.Connection, source: sqlite3.Connection) -> None:
    # 设置候选库页大小、编码及应用版本信息。
    page_size = source.execute("PRAGMA page_size").fetchone()[0]
    encoding = source.execute("PRAGMA encoding").fetchone()[0]
    if encoding not in ("UTF-8", "UTF-16le", "UTF-16be"):
        _unsupported(f"database: unsupported encoding {encoding!r}")
    target.execute("PRAGMA foreign_keys = OFF")
    target.execute("PRAGMA journal_mode = DELETE")
    target.execute(f"PRAGMA page_size = {int(page_size)}")
    target.execute(f"PRAGMA encoding = '{encoding}'")
    for pragma in ("user_version", "application_id"):
        value = source.execute(f"PRAGMA {pragma}").fetchone()[0]
        target.execute(f"PRAGMA {pragma} = {int(value)}")


def _compare_schema(
    source_schema: list[tuple[str, str, str, str | None]],
    target: sqlite3.Connection,
) -> None:
    # 核对候选库结构对象与源库一致。
    target_schema = _schema(target)
    source_objects = sorted((name, object_type, table_name, sql) for object_type, name, table_name, sql in source_schema)
    target_objects = sorted((name, object_type, table_name, sql) for object_type, name, table_name, sql in target_schema)
    if source_objects != target_objects:
        _unsupported("database schema: source and recovery candidate objects differ")


def _verify_candidate(
    source_schema: list[tuple[str, str, str, str | None]],
    target: sqlite3.Connection,
    table_names: list[str],
    layouts: dict[str, tuple[list[str], list[str], str | None, list[str]]],
    signatures: dict[str, tuple[int, str]],
) -> dict[str, int]:
    # 验证候选库完整性、外键、结构及逐表行数摘要并返回计数。
    integrity_results = _integrity_check(target)
    if integrity_results != ["ok"]:
        _unsupported(f"recovery candidate: integrity_check failed: {'; '.join(integrity_results)}")
    foreign_key_error = target.execute("PRAGMA foreign_key_check").fetchone()
    if foreign_key_error is not None:
        _unsupported(f"recovery candidate: foreign_key_check failed: {foreign_key_error!r}")
    _compare_schema(source_schema, target)

    table_counts: dict[str, int] = {}
    for table_name in table_names:
        checkpoint_order = ["id"] if table_name == SQLITE_RECOVERY_CHECKPOINT_TABLE else None
        actual = _table_digest(target, table_name, layouts[table_name], checkpoint_order)
        expected = signatures[table_name]
        if actual != expected:
            _unsupported(f"table {table_name}: count or content digest differs from source")
        table_counts[table_name] = actual[0]
    return table_counts


def rebuild_sqlite_database(source_path: Path, target_path: Path) -> SQLiteRebuildResult:
    # 从源库隔离快照构建并验证新候选库，返回移除的检查点标识和各表行数，源库保持原样。
    if target_path.exists() or target_path.is_symlink():
        raise FileExistsError(target_path)

    with closing(sqlite3.connect(_source_uri(source_path), uri=True)) as source:
        source.execute("PRAGMA query_only = ON")
        source.execute("BEGIN")
        source_schema = _schema(source)
        table_names = _require_recovery_schema(source, source_schema)
        _check_source_integrity(source, table_names)
        layouts: dict[str, tuple[list[str], list[str], str | None, list[str]]] = {}
        for table_name in table_names:
            xinfo = _table_xinfo(source, table_name)
            layouts[table_name] = _table_layout(source, table_name, xinfo)

        target_path.open("xb").close()
        with closing(sqlite3.connect(_target_uri(target_path), uri=True)) as target:
            _initialize_target(target, source)
            target.execute("BEGIN")
            _create_schema_tables(target, source_schema)

            signatures: dict[str, tuple[int, str]] = {}
            source_checkpoint_count = 0
            removed_ids: tuple[int, ...] = ()
            for table_name in table_names:
                if table_name == SQLITE_RECOVERY_CHECKPOINT_TABLE:
                    source_checkpoint_count, copied_count, checkpoint_digest, removed_ids = _copy_checkpoint_table(
                        source,
                        target,
                        layouts[table_name],
                    )
                    signatures[table_name] = (copied_count, checkpoint_digest)
                    continue
                signatures[table_name] = _copy_table(source, target, table_name, layouts[table_name])

            _validate_removed_references(source, removed_ids)
            try:
                validate_source_damage(source, target_path.parent, removed_ids)
            except ValueError as error:
                _unsupported("source structural verification: " + str(error))
            _copy_sequence(source, target, source_schema)
            _create_schema_objects(target, source_schema)
            target.commit()

            table_counts = _verify_candidate(source_schema, target, table_names, layouts, signatures)
            snapshot_difference = source_checkpoint_count - table_counts[SQLITE_RECOVERY_CHECKPOINT_TABLE]
            if snapshot_difference != len(removed_ids):
                _unsupported(f"table {SQLITE_RECOVERY_CHECKPOINT_TABLE}: removed-ID count {len(removed_ids)} does not match source/candidate difference {snapshot_difference}")
            return SQLiteRebuildResult(removed_checkpoint_ids=removed_ids, table_counts=table_counts)
