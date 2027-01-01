"""
定义会话活动派生摘要表及其版本登记触发器。
摘要保存回复活动快照，源表写入仅推进版本，读取流程负责按版本刷新摘要。
"""

from datetime import datetime

from sqlalchemy import DDL, BigInteger, Boolean, ForeignKeyConstraint, Integer, event, inspect, text
from sqlmodel import Column, DateTime, Field, SQLModel

from app.core.constants import SESSION_REPLY_ACTIVITY_EVENTS

from .background_task import BackgroundTask
from .profile import Profile
from .session import ChatSession
from .session_reply_stream_event import SessionReplyStreamEvent
from .session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from .subagent import Subagent, SubagentWork

_SUMMARY_COLUMNS = ("session_id", "uid", "is_loading", "is_reply_running", "is_context_summarizing", "is_running", "completed_message_id", "completed_status", "reply_work_id", "reply_work_sequence_no", "reply_event_sequence_no", "reply_phase", "reply_revision_at")
_SUMMARY_VERSION_COLUMNS = ("revision", "calculated_revision", "time_revision")
_WORK_SUMMARY_CHANGE_COLUMNS = ("uid", "session_id", "work_type", "subagent_id", "sequence_no", "status", "result_message_id", "execution_state")
_TRIGGER_NAMES = (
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


class SessionActivitySummary(SQLModel, table=True):
    """保存会话活动、完成结果、回复阶段和上下文总结状态的派生摘要。"""

    __tablename__ = "session_activity_summary"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "uid"],
            ["chat_session.session_id", "chat_session.uid"],
            name="fk_session_activity_summary_session_owner",
            ondelete="CASCADE",
        ),
    )

    session_id: str = Field(primary_key=True, max_length=100)
    uid: str = Field(max_length=100)
    is_loading: bool = Field(default=False, sa_column=Column(Boolean, nullable=False, server_default="0"))
    is_reply_running: bool = Field(default=False, sa_column=Column(Boolean, nullable=False, server_default="0"))
    is_context_summarizing: bool = Field(default=False, sa_column=Column(Boolean, nullable=False, server_default="0"))
    is_running: bool = Field(default=False, sa_column=Column(Boolean, nullable=False, server_default="0"))
    completed_message_id: int | None = Field(default=None)
    completed_status: SessionReplyWorkStatus | None = Field(default=None, max_length=30)
    reply_work_id: int | None = Field(default=None)
    reply_work_sequence_no: int | None = Field(default=None)
    reply_event_sequence_no: int = Field(default=0, sa_column=Column(Integer, nullable=False, server_default="0"))
    reply_phase: str | None = Field(default=None, max_length=40)
    reply_revision_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True)))
    revision: int = Field(default=0, sa_column=Column(BigInteger, nullable=False, server_default="0"))
    calculated_revision: int = Field(default=0, sa_column=Column(BigInteger, nullable=False, server_default="0"))
    time_revision: int = Field(default=0, sa_column=Column(BigInteger, nullable=False, server_default="0"))


for _source_table in (
    ChatSession,
    SessionReplyWorkItem,
    SessionReplyStreamEvent,
    BackgroundTask,
    SubagentWork,
    Subagent,
    Profile,
):
    SessionActivitySummary.__table__.add_is_dependent_on(_source_table.__table__)


_REQUIRED_COLUMNS = {
    ChatSession.__table__.name: ("session_id", "uid"),
    SessionReplyWorkItem.__table__.name: (
        "id",
        "uid",
        "session_id",
        "subagent_id",
        "sequence_no",
        "work_type",
        "status",
        "result_message_id",
        "execution_state",
        "updated_at",
    ),
    SessionReplyStreamEvent.__table__.name: ("id", "work_id", "sequence_no", "event"),
    BackgroundTask.__table__.name: ("uid", "session_id", "status", "auto_reply", "reply_status"),
    SubagentWork.__table__.name: ("child_work_id", "subagent_id", "waiting_confirmation"),
    Subagent.__table__.name: ("session_id", "uid"),
    Profile.__table__.name: ("uid",),
    SessionActivitySummary.__table__.name: _SUMMARY_COLUMNS + _SUMMARY_VERSION_COLUMNS,
}


def _quote(connection, identifier: str) -> str:
    """按数据库方言引用表名、列名和别名。"""
    return connection.dialect.identifier_preparer.quote(identifier)


def _table(connection, model) -> str:
    """读取模型表名并按数据库方言引用。"""
    return _quote(connection, model.__table__.name)


def _column(connection, alias: str, column: str) -> str:
    """组装普通表别名或触发器伪行的列引用。"""
    if alias in {"NEW", "OLD"}:
        return _row_column(connection, alias, column)
    return f"{_quote(connection, alias)}.{_quote(connection, column)}"


def _row_column(connection, prefix: str, column: str) -> str:
    """生成 OLD/NEW 伪行的列引用。"""
    return f"{prefix}.{_quote(connection, column)}"


def _literal(value: str) -> str:
    """生成固定 SQL 字符串字面量。"""
    return "'" + value.replace("'", "''") + "'"


def _values(values: tuple[str, ...]) -> str:
    """生成固定字符串集合的 SQL IN 参数。"""
    return ", ".join(_literal(value) for value in values)


def _json_text(connection, expression: str, path: str) -> str:
    """生成按 SQLite 或 MySQL 读取 JSON 文本的表达式。"""
    path_sql = _literal(path)
    if connection.dialect.name == "sqlite":
        return f"json_extract({expression}, {path_sql})"
    if connection.dialect.name == "mysql":
        json_value = f"JSON_EXTRACT({expression}, {path_sql})"
        return f"CASE WHEN JSON_TYPE({json_value}) = 'NULL' THEN NULL ELSE JSON_UNQUOTE({json_value}) END"
    raise ValueError(f"unsupported database dialect: {connection.dialect.name}")


def _null_safe_operator(connection) -> str:
    """返回当前数据库的 NULL 安全相等运算符。"""
    if connection.dialect.name == "sqlite":
        return "IS"
    if connection.dialect.name == "mysql":
        return "<=>"
    raise ValueError(f"unsupported database dialect: {connection.dialect.name}")


def _same_condition(connection, columns: tuple[str, ...]) -> str:
    """生成按数据库方言进行 NULL 安全相等比较的条件。"""
    operator = _null_safe_operator(connection)
    comparisons = []
    for column in columns:
        comparisons.append(f"{_row_column(connection, 'OLD', column)} {operator} {_row_column(connection, 'NEW', column)}")
    return " AND ".join(comparisons)


def _changed_condition(connection, columns: tuple[str, ...]) -> str:
    """生成按数据库方言进行 NULL 安全真实变化比较的条件。"""
    return f"NOT ({_same_condition(connection, columns)})"


def _row_scope(connection, prefix: str) -> str:
    """生成触发器行直接携带的会话范围条件。"""
    return f"{_quote(connection, 'session_id')} = {_row_column(connection, prefix, 'session_id')} AND {_quote(connection, 'uid')} = {_row_column(connection, prefix, 'uid')}"


def _work_reference_scope(connection, prefix: str) -> str:
    """通过工作主键标量子查询生成活动事件的会话范围。"""
    work_table = _table(connection, SessionReplyWorkItem)
    work_id = _quote(connection, "id")
    session_id = _quote(connection, "session_id")
    uid = _quote(connection, "uid")
    work_id_value = _row_column(connection, prefix, "work_id")
    return f"{session_id} = (SELECT {session_id} FROM {work_table} WHERE {work_id} = {work_id_value}) AND {uid} = (SELECT {uid} FROM {work_table} WHERE {work_id} = {work_id_value})"


def _child_work_reference_scope(connection, prefix: str) -> str:
    """通过子工作主键标量子查询生成所属会话范围。"""
    work_table = _table(connection, SessionReplyWorkItem)
    work_id = _quote(connection, "id")
    session_id = _quote(connection, "session_id")
    uid = _quote(connection, "uid")
    child_work_id = _row_column(connection, prefix, "child_work_id")
    return f"{session_id} = (SELECT {session_id} FROM {work_table} WHERE {work_id} = {child_work_id}) AND {uid} = (SELECT {uid} FROM {work_table} WHERE {work_id} = {child_work_id})"


def _combined_scope(*scopes: str) -> str:
    """组合多个触发器旧值和新值会话范围并保持单次版本推进。"""
    return " OR ".join(f"({scope})" for scope in scopes)


def _register_revision(connection, scope: str) -> str:
    """生成只推进已有摘要版本的轻量更新语句。"""
    revision = _quote(connection, "revision")
    return f"UPDATE {_table(connection, SessionActivitySummary)} SET {revision} = {revision} + 1 WHERE {scope}"


def _activity_event_condition(connection, prefix: str) -> str:
    """生成回复活动事件类型筛选条件。"""
    event_expression = _row_column(connection, prefix, "event")
    event_type = _json_text(connection, event_expression, "$.type")
    return f"COALESCE({event_type}, '') IN ({_values(SESSION_REPLY_ACTIVITY_EVENTS)})"


def _foreground_work_condition(connection, prefix: str) -> str:
    """生成前台交互工作项的类型、归属和 JSON 分类条件。"""
    work_type = _row_column(connection, prefix, "work_type")
    state = _row_column(connection, prefix, "execution_state")
    category = _json_text(connection, state, "$.work_category")
    return f"{_row_column(connection, prefix, 'subagent_id')} IS NULL AND {work_type} IN ({_values((SessionReplyWorkType.FOREGROUND_REPLY.name, SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION.name))}) AND COALESCE({category}, {_literal('foreground')}) = {_literal('foreground')}"


def _time_revision_update(connection) -> str:
    """生成前台工作时间变化的版本和最大时间维护语句。"""
    operator = _null_safe_operator(connection)
    summary_table = _table(connection, SessionActivitySummary)
    revision = _quote(connection, "revision")
    time_revision = _quote(connection, "time_revision")
    reply_revision_at = _quote(connection, "reply_revision_at")
    old_updated_at = _row_column(connection, "OLD", "updated_at")
    new_updated_at = _row_column(connection, "NEW", "updated_at")
    return (
        f"UPDATE {summary_table} SET "
        f"{revision} = {revision} + CASE WHEN {old_updated_at} {operator} {reply_revision_at} AND {new_updated_at} < {reply_revision_at} THEN 1 ELSE 0 END, "
        f"{time_revision} = {time_revision} + 1, "
        f"{reply_revision_at} = CASE WHEN {reply_revision_at} IS NULL OR {new_updated_at} > {reply_revision_at} THEN {new_updated_at} ELSE {reply_revision_at} END "
        f"WHERE {_quote(connection, 'session_id')} = {_row_column(connection, 'NEW', 'session_id')} "
        f"AND {_quote(connection, 'uid')} = {_row_column(connection, 'NEW', 'uid')}"
    )


def _trigger(connection, name: str, timing: str, operation: str, table: str, body: str, condition: str | None = None) -> str:
    """生成一条按数据库方言表达的行级触发器定义。"""
    condition_sql = ""
    body_sql = f"{body};"
    if condition is not None:
        condition_sql = f" WHEN ({condition})"
        body_sql = f"IF ({condition}) THEN {body}; END IF;"
    if connection.dialect.name == "sqlite":
        return f"CREATE TRIGGER {_quote(connection, name)} AFTER {operation} ON {table} FOR EACH ROW{condition_sql} BEGIN {body}; END"
    if connection.dialect.name == "mysql":
        return f"CREATE TRIGGER {_quote(connection, name)} {timing} {operation} ON {table} FOR EACH ROW BEGIN {body_sql} END"
    raise ValueError(f"unsupported database dialect: {connection.dialect.name}")


def _trigger_statements(connection) -> list[str]:
    """生成会话、工作、事件、后台任务、子工作和父级删除触发器。"""
    chat_table = _table(connection, ChatSession)
    work_table = _table(connection, SessionReplyWorkItem)
    event_table = _table(connection, SessionReplyStreamEvent)
    background_table = _table(connection, BackgroundTask)
    subagent_work_table = _table(connection, SubagentWork)
    subagent_table = _table(connection, Subagent)
    profile_table = _table(connection, Profile)
    summary_table = _table(connection, SessionActivitySummary)
    summary_columns = ", ".join(_quote(connection, column) for column in _SUMMARY_COLUMNS + _SUMMARY_VERSION_COLUMNS)
    empty_values = ", ".join(
        (
            _row_column(connection, "NEW", "session_id"),
            _row_column(connection, "NEW", "uid"),
            "0",
            "0",
            "0",
            "0",
            "NULL",
            "NULL",
            "NULL",
            "NULL",
            "0",
            "NULL",
            "NULL",
            "0",
            "0",
            "0",
        )
    )
    chat_insert = f"INSERT INTO {summary_table} ({summary_columns}) VALUES ({empty_values})"
    chat_delete = f"DELETE FROM {summary_table} WHERE {_row_scope(connection, 'OLD')}"
    work_scope = _combined_scope(_row_scope(connection, "OLD"), _row_scope(connection, "NEW"))
    event_scope = _combined_scope(_work_reference_scope(connection, "OLD"), _work_reference_scope(connection, "NEW"))
    background_scope = work_scope
    child_scope = _combined_scope(_child_work_reference_scope(connection, "OLD"), _child_work_reference_scope(connection, "NEW"))
    work_time_condition = f"({_same_condition(connection, _WORK_SUMMARY_CHANGE_COLUMNS)}) AND ({_changed_condition(connection, ('updated_at',))}) AND ({_foreground_work_condition(connection, 'NEW')})"
    trigger_specs = (
        (_TRIGGER_NAMES[0], "INSERT", chat_table, chat_insert, None),
        (_TRIGGER_NAMES[1], "DELETE", chat_table, chat_delete, None),
        (_TRIGGER_NAMES[2], "INSERT", work_table, _register_revision(connection, _row_scope(connection, "NEW")), None),
        (_TRIGGER_NAMES[3], "UPDATE", work_table, _register_revision(connection, work_scope), _changed_condition(connection, _WORK_SUMMARY_CHANGE_COLUMNS)),
        (_TRIGGER_NAMES[4], "DELETE", work_table, _register_revision(connection, _row_scope(connection, "OLD")), None),
        (_TRIGGER_NAMES[5], "INSERT", event_table, _register_revision(connection, _work_reference_scope(connection, "NEW")), _activity_event_condition(connection, "NEW")),
        (_TRIGGER_NAMES[6], "UPDATE", event_table, _register_revision(connection, event_scope), _combined_scope(_activity_event_condition(connection, "OLD"), _activity_event_condition(connection, "NEW"))),
        (_TRIGGER_NAMES[7], "DELETE", event_table, _register_revision(connection, _work_reference_scope(connection, "OLD")), _activity_event_condition(connection, "OLD")),
        (_TRIGGER_NAMES[8], "INSERT", background_table, _register_revision(connection, _row_scope(connection, "NEW")), None),
        (_TRIGGER_NAMES[9], "UPDATE", background_table, _register_revision(connection, background_scope), _changed_condition(connection, ("uid", "session_id", "status", "auto_reply", "reply_status"))),
        (_TRIGGER_NAMES[10], "DELETE", background_table, _register_revision(connection, _row_scope(connection, "OLD")), None),
        (_TRIGGER_NAMES[11], "INSERT", subagent_work_table, _register_revision(connection, _child_work_reference_scope(connection, "NEW")), None),
        (_TRIGGER_NAMES[12], "UPDATE", subagent_work_table, _register_revision(connection, child_scope), _changed_condition(connection, ("child_work_id", "subagent_id", "waiting_confirmation"))),
        (_TRIGGER_NAMES[13], "DELETE", subagent_work_table, _register_revision(connection, _child_work_reference_scope(connection, "OLD")), None),
        (_TRIGGER_NAMES[14], "UPDATE", work_table, _time_revision_update(connection), work_time_condition),
        (_TRIGGER_NAMES[15], "DELETE", subagent_table, _register_revision(connection, _row_scope(connection, "OLD")), None),
        (_TRIGGER_NAMES[16], "DELETE", profile_table, _register_revision(connection, f"{_quote(connection, 'uid')} = {_row_column(connection, 'OLD', 'uid')}"), None),
    )
    return [_trigger(connection, name, "AFTER", operation, table, body, condition) for name, operation, table, body, condition in trigger_specs]


def _schema_ready(connection) -> bool:
    """检查摘要和所有触发器依赖表的必需列是否已经存在。"""
    inspector = inspect(connection)
    table_names = set(inspector.get_table_names())
    for table_name, columns in _REQUIRED_COLUMNS.items():
        if table_name not in table_names:
            return False
        available_columns = {column["name"] for column in inspector.get_columns(table_name)}
        if not set(columns).issubset(available_columns):
            return False
    return True


def _refresh_statement(connection) -> str:
    """生成只为缺失摘要行登记待计算版本的初始化语句。"""
    summary_table = _table(connection, SessionActivitySummary)
    chat_table = _table(connection, ChatSession)
    chat_alias = "chat_session_row"
    summary_alias = "summary_row"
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
        f"SELECT {_column(connection, chat_alias, 'session_id')}, {_column(connection, chat_alias, 'uid')}, "
        f"0, 0, 0, 0, 0, 1, 0, 0 FROM {chat_table} AS {_quote(connection, chat_alias)} "
        f"LEFT JOIN {summary_table} AS {_quote(connection, summary_alias)} "
        f"ON {_column(connection, summary_alias, 'session_id')} = {_column(connection, chat_alias, 'session_id')} "
        f"AND {_column(connection, summary_alias, 'uid')} = {_column(connection, chat_alias, 'uid')} "
        f"WHERE {_column(connection, summary_alias, 'session_id')} IS NULL"
    )
    statement = f"INSERT INTO {summary_table} ({column_sql}) {select_sql}"
    if connection.dialect.name == "sqlite":
        return f"{statement} ON CONFLICT ({_quote(connection, 'session_id')}) DO NOTHING"
    if connection.dialect.name == "mysql":
        session_id = _quote(connection, "session_id")
        return f"{statement} ON DUPLICATE KEY UPDATE {session_id} = VALUES({session_id})"
    raise ValueError(f"unsupported database dialect: {connection.dialect.name}")


@event.listens_for(SessionActivitySummary.__table__, "after_create")
def _install_session_activity_triggers(target, connection, **kwargs) -> None:
    """在摘要表创建完成后按完整源表结构安装版本登记触发器。"""
    install_session_activity_triggers(connection)


def install_session_activity_triggers(connection) -> None:
    """在 SQLite 或 MySQL 中重建会话活动版本登记触发器。"""
    if connection.dialect.name not in {"sqlite", "mysql"}:
        return
    if not _schema_ready(connection):
        return
    for trigger_name in _TRIGGER_NAMES:
        connection.execute(DDL(f"DROP TRIGGER IF EXISTS {_quote(connection, trigger_name)}"))
    for statement in _trigger_statements(connection):
        connection.execute(DDL(statement))


def refresh_session_activity_summaries(connection) -> None:
    """在当前事务中为现有会话补齐空摘要并登记首次计算版本。"""
    if connection.dialect.name not in {"sqlite", "mysql"}:
        return
    if not _schema_ready(connection):
        return
    connection.execute(text(_refresh_statement(connection)))
