"""通过独立 Core 迁移承接集合归属和会话活动摘要的数据维护。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NoReturn

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Enum,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    inspect,
    text,
)
from sqlalchemy.dialects.mysql import TINYINT as MySQLTinyInt
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.schema import CreateIndex

from app.core.constants import ERR_DATABASE_TYPE_UNSUPPORTED, ERR_FOREIGN_KEY_MIGRATION_DATA_INVALID
from app.core.i18n import t

MIGRATION_ID = "20270102_01_remove_database_triggers"

_KNOWLEDGE_BASE_TABLE = "knowledge_base"
_COLLECTION_FIELDS = (
    "collection_name",
    "active_collection_name",
    "target_collection_name",
    "old_collection_name",
)
_OWNER_TABLE = "knowledge_base_collection_owner"
_SUMMARY_TABLE = "session_activity_summary"
_CHAT_SESSION_TABLE = "chat_session"
_SUMMARY_STATUS_VALUES = (
    "READY_FOR_LLM",
    "RUNNING",
    "WAITING_EXTERNAL_WORK",
    "MERGED",
    "SUCCEEDED",
    "FAILED",
    "CANCELLED",
)
_OWNER_INDEX_NAMES = ("ix_knowledge_base_collection_owner_knowledge_base_id",)
_OWNER_TRIGGER_NAMES = (
    "trg_knowledge_base_collection_owner_before_insert",
    "trg_knowledge_base_collection_owner_after_insert",
    "trg_knowledge_base_collection_owner_before_update",
    "trg_knowledge_base_collection_owner_after_update",
)
_SESSION_TRIGGER_NAMES = (
    "trg_session_activity_chat_session_insert",
    "trg_session_activity_chat_session_delete",
    "trg_session_activity_work_insert",
    "trg_session_activity_work_update",
    "trg_session_activity_work_delete",
    "trg_session_activity_event_insert",
    "trg_session_activity_event_update",
    "trg_session_activity_event_delete",
    "trg_session_activity_background_insert",
    "trg_session_activity_background_update",
    "trg_session_activity_background_delete",
    "trg_session_activity_subagent_work_insert",
    "trg_session_activity_subagent_work_update",
    "trg_session_activity_subagent_work_delete",
    "trg_session_activity_work_revision_update",
    "trg_session_activity_subagent_delete",
    "trg_session_activity_profile_delete",
)
_TRIGGER_NAMES = _OWNER_TRIGGER_NAMES + _SESSION_TRIGGER_NAMES


def _quote(connection: Connection, identifier: str) -> str:
    """按当前数据库方言引用表名、列名和别名。"""
    return connection.dialect.identifier_preparer.quote(identifier)


def _qualified(connection: Connection, alias: str, column: str) -> str:
    """生成普通表别名与列名组成的限定引用。"""
    return f"{_quote(connection, alias)}.{_quote(connection, column)}"


def _table_exists(connection: Connection, table_name: str) -> bool:
    """反射指定表是否已经存在。"""
    return inspect(connection).has_table(table_name)


def _table_columns(connection: Connection, table_name: str) -> dict[str, Mapping[str, Any]]:
    """反射表字段并按字段名建立可校验映射。"""
    columns: dict[str, Mapping[str, Any]] = {}
    for column in inspect(connection).get_columns(table_name):
        columns[str(column["name"])] = column
    return columns


def _invalid_data(relation: str, count: int = 1) -> RuntimeError:
    """构造迁移数据完整性错误。"""
    return RuntimeError(t(ERR_FOREIGN_KEY_MIGRATION_DATA_INVALID, relation=relation, count=count))


def _raise_invalid_data(relation: str, count: int = 1) -> NoReturn:
    """抛出迁移数据完整性错误并停止当前数据转换。"""
    raise _invalid_data(relation, count)


def _raise_structure_error(table_name: str, detail: str) -> NoReturn:
    """抛出固定英文结构错误以阻止不明确的表结构升级。"""
    raise RuntimeError(f"{MIGRATION_ID}: {table_name} schema mismatch: {detail}")


def _require_table_columns(connection: Connection, table_name: str, columns: tuple[str, ...]) -> None:
    """确认反射表和迁移所需字段完整存在。"""
    if not _table_exists(connection, table_name):
        _raise_invalid_data(f"{table_name}.table")
    actual_columns = _table_columns(connection, table_name)
    missing: list[str] = []
    for column in columns:
        if column not in actual_columns:
            missing.append(column)
    if missing:
        _raise_invalid_data(f"{table_name}.columns", len(missing))


def _normalize_ondelete(value: Any) -> str | None:
    """统一反射结果中的外键删除动作名称。"""
    if value is None:
        return None
    normalized = " ".join(str(value).strip().upper().replace("_", " ").split())
    if normalized in {"", "NO ACTION"}:
        return None
    return normalized


def _foreign_key_signature(record: Mapping[str, Any]) -> tuple[tuple[str, ...], str, tuple[str, ...], str | None]:
    """提取反射外键的字段、父表、父字段和删除动作签名。"""
    options = record.get("options")
    if not isinstance(options, Mapping):
        options = {}
    return (
        tuple(str(column) for column in record.get("constrained_columns") or ()),
        str(record.get("referred_table") or "").lower(),
        tuple(str(column) for column in record.get("referred_columns") or ()),
        _normalize_ondelete(options.get("ondelete", record.get("ondelete"))),
    )


def _is_mysql_boolean(value: Any) -> bool:
    """识别 MySQL 反射出的 TINYINT(1) 布尔字段。"""
    return isinstance(value, MySQLTinyInt) and getattr(value, "display_width", None) == 1


def _type_matches(actual: Any, expected: Any) -> bool:
    """按固定字段语义匹配反射类型并兼容 SQLite/MySQL 表示差异。"""
    if isinstance(expected, Enum) and isinstance(actual, Enum):
        return tuple(actual.enums) == tuple(expected.enums)
    if isinstance(expected, Enum) and isinstance(actual, String) and not isinstance(actual, Enum):
        return getattr(actual, "length", None) == getattr(expected, "length", None)
    if isinstance(expected, Enum):
        return False
    if isinstance(expected, Boolean) and isinstance(actual, Boolean):
        return True
    if isinstance(expected, Boolean):
        return _is_mysql_boolean(actual)
    if isinstance(expected, BigInteger):
        return isinstance(actual, BigInteger)
    if isinstance(expected, Integer) and not isinstance(actual, Integer):
        return False
    if isinstance(expected, Integer) and isinstance(actual, (BigInteger, Boolean)):
        return False
    if isinstance(expected, Integer):
        return not _is_mysql_boolean(actual)
    if isinstance(expected, Text):
        return isinstance(actual, Text)
    if isinstance(expected, String):
        return isinstance(actual, String) and getattr(actual, "length", None) == getattr(expected, "length", None)
    if isinstance(expected, DateTime):
        return isinstance(actual, DateTime)
    return getattr(actual, "_type_affinity", None) is getattr(expected, "_type_affinity", None)


def _validate_columns(connection: Connection, table_name: str, expected: Table) -> None:
    """校验固定表的字段名称、类型和可空属性。"""
    actual_columns = _table_columns(connection, table_name)
    for expected_column in expected.columns:
        actual_column = actual_columns.get(expected_column.name)
        if actual_column is None:
            _raise_structure_error(table_name, f"missing column {expected_column.name}")
        nullable = actual_column.get("nullable")
        if nullable is not None and bool(nullable) != bool(expected_column.nullable):
            _raise_structure_error(table_name, f"nullable differs for {expected_column.name}")
        actual_type = actual_column.get("type")
        if actual_type is None or not _type_matches(actual_type, expected_column.type):
            _raise_structure_error(table_name, f"type differs for {expected_column.name}")


def _owner_definition(connection: Connection) -> Table:
    """使用反射父表构造固定的集合归属表定义。"""
    metadata = MetaData()
    Table(_KNOWLEDGE_BASE_TABLE, metadata, autoload_with=connection)
    return Table(
        _OWNER_TABLE,
        metadata,
        Column("collection_name", String(255), primary_key=True),
        Column(
            "knowledge_base_id",
            Integer,
            ForeignKey(f"{_KNOWLEDGE_BASE_TABLE}.id", ondelete="SET NULL"),
            nullable=True,
        ),
        Column("cleanup_revision", Integer, nullable=False, server_default="0"),
        Column("cleanup_attempt_count", Integer, nullable=False),
        Column("cleanup_error", Text, nullable=True),
        Column("created_at", DateTime(timezone=True), nullable=True),
        Column("updated_at", DateTime(timezone=True), nullable=True),
        Index(_OWNER_INDEX_NAMES[0], "knowledge_base_id"),
    )


def _summary_definition(connection: Connection) -> Table:
    """反射会话父表并构造冻结的活动摘要表定义。"""
    metadata = MetaData()
    Table(_CHAT_SESSION_TABLE, metadata, autoload_with=connection)
    completed_status = Enum(*_SUMMARY_STATUS_VALUES, name="sessionreplyworkstatus", length=21)
    return Table(
        _SUMMARY_TABLE,
        metadata,
        Column("session_id", String(100), primary_key=True),
        Column("uid", String(100), nullable=False),
        Column("is_loading", Boolean, nullable=False, server_default="0"),
        Column("is_reply_running", Boolean, nullable=False, server_default="0"),
        Column("is_context_summarizing", Boolean, nullable=False, server_default="0"),
        Column("is_running", Boolean, nullable=False, server_default="0"),
        Column("completed_message_id", Integer, nullable=True),
        Column("completed_status", completed_status, nullable=True),
        Column("reply_work_id", Integer, nullable=True),
        Column("reply_work_sequence_no", Integer, nullable=True),
        Column("reply_event_sequence_no", Integer, nullable=False, server_default="0"),
        Column("reply_phase", String(40), nullable=True),
        Column("reply_revision_at", DateTime(timezone=True), nullable=True),
        Column("revision", BigInteger, nullable=False, server_default="0"),
        Column("calculated_revision", BigInteger, nullable=False, server_default="0"),
        Column("time_revision", BigInteger, nullable=False, server_default="0"),
        ForeignKeyConstraint(
            ["session_id", "uid"],
            [f"{_CHAT_SESSION_TABLE}.session_id", f"{_CHAT_SESSION_TABLE}.uid"],
            name="fk_session_activity_summary_session_owner",
            ondelete="CASCADE",
        ),
    )


def _validate_owner_table(connection: Connection, expected: Table) -> None:
    """校验集合归属表的固定字段、主键和 SET NULL 外键。"""
    _validate_columns(connection, _OWNER_TABLE, expected)
    primary_key = inspect(connection).get_pk_constraint(_OWNER_TABLE)
    if tuple(primary_key.get("constrained_columns") or ()) != ("collection_name",):
        _raise_structure_error(_OWNER_TABLE, "primary key differs")
    expected_foreign_key = (("knowledge_base_id",), _KNOWLEDGE_BASE_TABLE, ("id",), "SET NULL")
    actual_foreign_keys: set[tuple[tuple[str, ...], str, tuple[str, ...], str | None]] = set()
    for record in inspect(connection).get_foreign_keys(_OWNER_TABLE):
        actual_foreign_keys.add(_foreign_key_signature(record))
    if actual_foreign_keys != {expected_foreign_key}:
        _raise_structure_error(_OWNER_TABLE, "foreign keys differ")


def _validate_summary_table(connection: Connection, expected: Table) -> None:
    """校验活动摘要表的冻结字段、主键和复合 CASCADE 外键。"""
    _validate_columns(connection, _SUMMARY_TABLE, expected)
    primary_key = inspect(connection).get_pk_constraint(_SUMMARY_TABLE)
    if tuple(primary_key.get("constrained_columns") or ()) != ("session_id",):
        _raise_structure_error(_SUMMARY_TABLE, "primary key differs")
    expected_foreign_key = (("session_id", "uid"), _CHAT_SESSION_TABLE, ("session_id", "uid"), "CASCADE")
    actual_foreign_keys: set[tuple[tuple[str, ...], str, tuple[str, ...], str | None]] = set()
    for record in inspect(connection).get_foreign_keys(_SUMMARY_TABLE):
        actual_foreign_keys.add(_foreign_key_signature(record))
    if actual_foreign_keys != {expected_foreign_key}:
        _raise_structure_error(_SUMMARY_TABLE, "foreign keys differ")


def _ensure_owner_indexes(connection: Connection, expected: Table) -> None:
    """按现有模型名称补齐集合归属表的知识库索引。"""
    actual_indexes = inspect(connection).get_indexes(_OWNER_TABLE)
    for target in expected.indexes:
        expected_columns = tuple(column.name for column in target.columns)
        expected_unique = bool(target.unique)
        same_name: Mapping[str, Any] | None = None
        for item in actual_indexes:
            if item.get("name") == target.name:
                same_name = item
                break
        if same_name is not None:
            actual_signature = (
                tuple(str(column) for column in same_name.get("column_names") or ()),
                bool(same_name.get("unique")),
            )
            if actual_signature != (expected_columns, expected_unique):
                _raise_structure_error(_OWNER_TABLE, f"index differs for {target.name}")
            continue
        connection.execute(text(str(CreateIndex(target).compile(dialect=connection.dialect))))
        actual_indexes = inspect(connection).get_indexes(_OWNER_TABLE)


def _ensure_cleanup_revision(connection: Connection) -> None:
    """为历史集合归属表补齐清理修订列并保持默认值为零。"""
    if not _table_exists(connection, _OWNER_TABLE):
        return
    columns = _table_columns(connection, _OWNER_TABLE)
    if "cleanup_revision" in columns:
        return
    connection.execute(text(f"ALTER TABLE {_quote(connection, _OWNER_TABLE)} ADD COLUMN {_quote(connection, 'cleanup_revision')} INTEGER NOT NULL DEFAULT 0"))


def _ensure_owner_table(connection: Connection) -> None:
    """创建或反射校验集合归属表及其索引。"""
    _ensure_cleanup_revision(connection)
    expected = _owner_definition(connection)
    if not _table_exists(connection, _OWNER_TABLE):
        expected.create(connection, checkfirst=False)
    _validate_owner_table(connection, expected)
    _ensure_owner_indexes(connection, expected)


def _ensure_summary_table(connection: Connection) -> None:
    """创建或反射校验活动摘要表及其复合外键。"""
    _require_table_columns(connection, _CHAT_SESSION_TABLE, ("session_id", "uid"))
    expected = _summary_definition(connection)
    if not _table_exists(connection, _SUMMARY_TABLE):
        expected.create(connection, checkfirst=False)
    _validate_summary_table(connection, expected)


def _validate_knowledge_base_table(connection: Connection) -> None:
    """确认知识库父表具备四个集合字段和单列 id 主键。"""
    required_columns = ("id", *_COLLECTION_FIELDS)
    _require_table_columns(connection, _KNOWLEDGE_BASE_TABLE, required_columns)
    primary_key = inspect(connection).get_pk_constraint(_KNOWLEDGE_BASE_TABLE)
    if tuple(primary_key.get("constrained_columns") or ()) != ("id",):
        _raise_invalid_data(f"{_KNOWLEDGE_BASE_TABLE}.id")


def _nonempty(expression: str) -> str:
    """生成集合字段的非空判断。"""
    return f"{expression} IS NOT NULL AND TRIM({expression}) <> ''"


def _reference_union(connection: Connection) -> str:
    """生成四个集合字段的知识库引用并集查询。"""
    table = _quote(connection, _KNOWLEDGE_BASE_TABLE)
    alias = _quote(connection, "kb_ref")
    statements: list[str] = []
    for field in _COLLECTION_FIELDS:
        field_expression = _qualified(connection, "kb_ref", field)
        statements.append(f"SELECT {_qualified(connection, 'kb_ref', 'id')} AS {_quote(connection, 'knowledge_base_id')}, {field_expression} AS {_quote(connection, 'collection_name')} FROM {table} AS {alias} WHERE {_nonempty(field_expression)}")
    return " UNION ALL ".join(statements)


def _count(connection: Connection, statement: str, parameters: Mapping[str, Any] | None = None) -> int:
    """执行计数查询并返回整数结果。"""
    return int(connection.execute(text(statement), parameters or {}).scalar_one() or 0)


def _fetch_references(connection: Connection, references: str) -> dict[str, set[int]]:
    """读取当前所有集合引用并按集合名称聚合父知识库编号。"""
    result: dict[str, set[int]] = {}
    rows = connection.execute(text(f"SELECT {_qualified(connection, 'refs', 'knowledge_base_id')}, {_qualified(connection, 'refs', 'collection_name')} FROM ({references}) AS {_quote(connection, 'refs')}")).mappings()
    for row in rows:
        collection_name = row["collection_name"]
        knowledge_base_id = row["knowledge_base_id"]
        if collection_name is None or knowledge_base_id is None:
            continue
        result.setdefault(str(collection_name), set()).add(int(knowledge_base_id))
    return result


def _validate_reference_conflicts(connection: Connection, references: str) -> dict[str, set[int]]:
    """拒绝同名集合跨知识库归属并返回无冲突引用。"""
    conflicting = _count(
        connection,
        f"SELECT COUNT(*) FROM ("
        f"SELECT {_qualified(connection, 'refs', 'collection_name')} "
        f"FROM ({references}) AS {_quote(connection, 'refs')} "
        f"GROUP BY {_qualified(connection, 'refs', 'collection_name')} "
        f"HAVING COUNT(DISTINCT {_qualified(connection, 'refs', 'knowledge_base_id')}) > 1"
        f") AS {_quote(connection, 'conflicting_collections')} ",
    )
    if conflicting:
        _raise_invalid_data(f"{_KNOWLEDGE_BASE_TABLE}.collection_owner", conflicting)
    return _fetch_references(connection, references)


def _validate_owner_data(connection: Connection, references: str) -> None:
    """校验既有归属、清理记录和父知识库引用的一致性。"""
    owner = _quote(connection, _OWNER_TABLE)
    owner_alias = _quote(connection, "owner_row")
    knowledge_base = _quote(connection, _KNOWLEDGE_BASE_TABLE)

    invalid_name = _count(
        connection,
        f"SELECT COUNT(*) FROM {owner} AS {owner_alias} WHERE {_qualified(connection, 'owner_row', 'collection_name')} IS NULL OR TRIM({_qualified(connection, 'owner_row', 'collection_name')}) = ''",
    )
    if invalid_name:
        _raise_invalid_data(f"{_OWNER_TABLE}.collection_name", invalid_name)

    invalid_attempts = _count(
        connection,
        f"SELECT COUNT(*) FROM {owner} AS {owner_alias} WHERE {_qualified(connection, 'owner_row', 'cleanup_attempt_count')} IS NULL OR {_qualified(connection, 'owner_row', 'cleanup_attempt_count')} < 0",
    )
    if invalid_attempts:
        _raise_invalid_data(f"{_OWNER_TABLE}.cleanup_attempt_count", invalid_attempts)

    invalid_parent = _count(
        connection,
        f"SELECT COUNT(*) FROM {owner} AS {owner_alias} "
        f"WHERE {_qualified(connection, 'owner_row', 'knowledge_base_id')} IS NOT NULL "
        f"AND NOT EXISTS (SELECT 1 FROM {knowledge_base} AS {_quote(connection, 'kb_parent')} "
        f"WHERE {_qualified(connection, 'kb_parent', 'id')} = "
        f"{_qualified(connection, 'owner_row', 'knowledge_base_id')})",
    )
    if invalid_parent:
        _raise_invalid_data(f"{_OWNER_TABLE}.knowledge_base_id", invalid_parent)

    null_reused = _count(
        connection,
        f"SELECT COUNT(*) FROM {owner} AS {owner_alias} "
        f"WHERE {_qualified(connection, 'owner_row', 'knowledge_base_id')} IS NULL "
        f"AND EXISTS (SELECT 1 FROM ({references}) AS {_quote(connection, 'refs')} "
        f"WHERE {_qualified(connection, 'refs', 'collection_name')} = "
        f"{_qualified(connection, 'owner_row', 'collection_name')})",
    )
    if null_reused:
        _raise_invalid_data(f"{_OWNER_TABLE}.collection_name", null_reused)

    reassigned = _count(
        connection,
        f"SELECT COUNT(*) FROM {owner} AS {owner_alias} "
        f"JOIN ({references}) AS {_quote(connection, 'refs')} ON "
        f"{_qualified(connection, 'refs', 'collection_name')} = "
        f"{_qualified(connection, 'owner_row', 'collection_name')} "
        f"WHERE {_qualified(connection, 'owner_row', 'knowledge_base_id')} IS NOT NULL "
        f"AND {_qualified(connection, 'refs', 'knowledge_base_id')} <> "
        f"{_qualified(connection, 'owner_row', 'knowledge_base_id')}",
    )
    if reassigned:
        _raise_invalid_data(f"{_OWNER_TABLE}.collection_name", reassigned)


def _clear_stale_owners(connection: Connection) -> None:
    """解绑失去当前引用的归属并推进清理修订、清空失败状态。"""
    owner = _quote(connection, _OWNER_TABLE)
    knowledge_base = _quote(connection, _KNOWLEDGE_BASE_TABLE)
    reference_conditions: list[str] = []
    for field in _COLLECTION_FIELDS:
        field_expression = _qualified(connection, "kb_parent", field)
        reference_conditions.append(f"({_nonempty(field_expression)} AND {field_expression} = {_qualified(connection, _OWNER_TABLE, 'collection_name')})")
    connection.execute(
        text(
            f"UPDATE {owner} SET "
            f"{_quote(connection, 'knowledge_base_id')} = NULL, "
            f"{_quote(connection, 'cleanup_revision')} = {_quote(connection, 'cleanup_revision')} + 1, "
            f"{_quote(connection, 'cleanup_attempt_count')} = 0, "
            f"{_quote(connection, 'cleanup_error')} = NULL, "
            f"{_quote(connection, 'updated_at')} = CURRENT_TIMESTAMP "
            f"WHERE {_qualified(connection, _OWNER_TABLE, 'knowledge_base_id')} IS NOT NULL "
            f"AND NOT EXISTS (SELECT 1 FROM {knowledge_base} AS {_quote(connection, 'kb_parent')} "
            f"WHERE {_qualified(connection, 'kb_parent', 'id')} = "
            f"{_qualified(connection, _OWNER_TABLE, 'knowledge_base_id')} "
            f"AND ({' OR '.join(reference_conditions)}))"
        )
    )


def _backfill_owners(connection: Connection, references: dict[str, set[int]]) -> None:
    """为首次出现的集合登记唯一当前父知识库归属。"""
    owner = _quote(connection, _OWNER_TABLE)
    columns = ", ".join(
        _quote(connection, column)
        for column in (
            "collection_name",
            "knowledge_base_id",
            "cleanup_revision",
            "cleanup_attempt_count",
            "cleanup_error",
            "created_at",
            "updated_at",
        )
    )
    statement = text(f"INSERT INTO {owner} ({columns}) SELECT :collection_name, :knowledge_base_id, 0, 0, NULL, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP WHERE NOT EXISTS (SELECT 1 FROM {owner} WHERE {_quote(connection, 'collection_name')} = :collection_name)")
    for collection_name in sorted(references):
        knowledge_base_ids = references[collection_name]
        if len(knowledge_base_ids) != 1:
            _raise_invalid_data(f"{_KNOWLEDGE_BASE_TABLE}.collection_owner", len(knowledge_base_ids))
        connection.execute(
            statement,
            {
                "collection_name": collection_name,
                "knowledge_base_id": next(iter(knowledge_base_ids)),
            },
        )


def _maintain_owners(connection: Connection) -> None:
    """按当前知识库引用校验、补齐并维护集合归属记录。"""
    _validate_knowledge_base_table(connection)
    _ensure_owner_table(connection)
    references_sql = _reference_union(connection)
    references = _validate_reference_conflicts(connection, references_sql)
    _validate_owner_data(connection, references_sql)
    _clear_stale_owners(connection)
    _backfill_owners(connection, references)


def _validate_summary_data(connection: Connection) -> None:
    """确认现有活动摘要均对应有效的会话复合键。"""
    summary = _quote(connection, _SUMMARY_TABLE)
    chat_session = _quote(connection, _CHAT_SESSION_TABLE)
    orphaned = _count(
        connection,
        f"SELECT COUNT(*) FROM {summary} AS {_quote(connection, 'summary_row')} "
        f"WHERE NOT EXISTS (SELECT 1 FROM {chat_session} AS {_quote(connection, 'chat_row')} "
        f"WHERE {_qualified(connection, 'chat_row', 'session_id')} = "
        f"{_qualified(connection, 'summary_row', 'session_id')} "
        f"AND {_qualified(connection, 'chat_row', 'uid')} = "
        f"{_qualified(connection, 'summary_row', 'uid')})",
    )
    if orphaned:
        _raise_invalid_data(f"{_SUMMARY_TABLE}.{_CHAT_SESSION_TABLE}", orphaned)


def _increment_summary_revisions(connection: Connection) -> None:
    """推进已有摘要修订以触发一次读取侧完整重算。"""
    summary = _quote(connection, _SUMMARY_TABLE)
    revision = _quote(connection, "revision")
    connection.execute(text(f"UPDATE {summary} SET {revision} = {revision} + 1"))


def _backfill_summaries(connection: Connection) -> None:
    """为缺失摘要的现有会话写入空状态和首次待计算版本。"""
    summary = _quote(connection, _SUMMARY_TABLE)
    chat_session = _quote(connection, _CHAT_SESSION_TABLE)
    summary_alias = "summary_row"
    chat_alias = "chat_row"
    columns = (
        "session_id",
        "uid",
        "is_loading",
        "is_reply_running",
        "is_context_summarizing",
        "is_running",
        "reply_event_sequence_no",
        "revision",
        "calculated_revision",
        "time_revision",
    )
    column_sql = ", ".join(_quote(connection, column) for column in columns)
    select_sql = (
        f"SELECT {_qualified(connection, chat_alias, 'session_id')}, {_qualified(connection, chat_alias, 'uid')}, "
        f"0, 0, 0, 0, 0, 1, 0, 0 "
        f"FROM {chat_session} AS {_quote(connection, chat_alias)} "
        f"LEFT JOIN {summary} AS {_quote(connection, summary_alias)} ON "
        f"{_qualified(connection, summary_alias, 'session_id')} = {_qualified(connection, chat_alias, 'session_id')} "
        f"AND {_qualified(connection, summary_alias, 'uid')} = {_qualified(connection, chat_alias, 'uid')} "
        f"WHERE {_qualified(connection, summary_alias, 'session_id')} IS NULL"
    )
    connection.execute(text(f"INSERT INTO {summary} ({column_sql}) {select_sql}"))


def _prepare_summaries(connection: Connection) -> None:
    """创建摘要表、登记既有摘要过期并补齐缺失摘要。"""
    _ensure_summary_table(connection)
    _validate_summary_data(connection)
    _increment_summary_revisions(connection)
    _backfill_summaries(connection)


def _drop_project_triggers(connection: Connection) -> None:
    """逐名删除本项目历史触发器并保留其他触发器。"""
    for trigger_name in _TRIGGER_NAMES:
        connection.execute(text(f"DROP TRIGGER IF EXISTS {_quote(connection, trigger_name)}"))


def _ensure_supported(connection: Connection) -> None:
    """确认迁移使用的数据库方言属于项目支持范围。"""
    database_type = connection.dialect.name
    if database_type not in {"sqlite", "mysql"}:
        raise RuntimeError(t(ERR_DATABASE_TYPE_UNSUPPORTED, database_type=database_type))


def _migrate_sync(connection: Connection) -> None:
    """完成表数据维护、登记摘要重算并清理历史触发器。"""
    _maintain_owners(connection)
    _prepare_summaries(connection)
    _drop_project_triggers(connection)


async def migrate(session: AsyncSession) -> None:
    """执行本脚本迁移并将事务提交交给数据库启动引导流程。"""
    connection = await session.connection()
    _ensure_supported(connection)
    await connection.run_sync(_migrate_sync)
