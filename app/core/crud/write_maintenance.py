"""
统一接入受管 SQLAlchemy Session 写入，维护知识库集合归属和会话活动摘要。

本模块只负责同步 ORM 事件、行快照及当前事务缓冲，具体派生数据维护由现有
collection_updates 和 activity_updates 模块在同一数据库事务中完成。
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import event, inspect, select
from sqlalchemy.engine import Connection
from sqlalchemy.orm import ORMExecuteState, Session, SessionTransaction
from sqlalchemy.sql.dml import Delete, Insert, Update

from app.core.crud.knowledge.collection_updates import maintain_knowledge_collection_owners
from app.core.crud.session.activity_updates import maintain_session_activity
from app.models.background_task import BackgroundTask
from app.models.knowledge_base import KnowledgeBase
from app.models.profile import Profile
from app.models.session import ChatSession
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import SessionReplyWorkItem
from app.models.subagent import Subagent, SubagentWork

__all__ = ("register_write_maintenance",)

_INSERT = "insert"
_UPDATE = "update"
_DELETE = "delete"

_FLUSH_SNAPSHOTS_KEY = "_write_maintenance_flush_snapshots"
_ACTIVITY_BUFFERS_KEY = "_write_maintenance_activity_buffers"

type _Row = dict[str, Any]
type _Change = dict[str, Any]
type _ActivityBuffers = dict[SessionTransaction, list[_Change]]


@dataclass(frozen=True)
class _TableConfig:
    """保存受管模型的静态字段、主键和允许操作。"""

    model: type[Any]
    table: Any
    fields: tuple[str, ...]
    primary_key_fields: tuple[str, ...]
    operations: tuple[str, ...]


@dataclass(frozen=True)
class _FlushSnapshot:
    """保存一次 ORM flush 前的实例、操作和数据库旧行。"""

    instance: Any
    config: _TableConfig
    operation: str
    before: _Row | None


@dataclass(frozen=True)
class _BulkRow:
    """保存 bulk DML 预读行及其主键定位。"""

    identity: tuple[Any, ...]
    before: _Row


_KNOWLEDGE_BASE_CONFIG = _TableConfig(
    model=KnowledgeBase,
    table=KnowledgeBase.__table__,
    fields=("id", "collection_name", "active_collection_name", "target_collection_name", "old_collection_name"),
    primary_key_fields=("id",),
    operations=(_INSERT, _UPDATE),
)
_CHAT_SESSION_CONFIG = _TableConfig(
    model=ChatSession,
    table=ChatSession.__table__,
    fields=("session_id", "uid"),
    primary_key_fields=("session_id",),
    operations=(_INSERT, _DELETE),
)
_WORK_ITEM_CONFIG = _TableConfig(
    model=SessionReplyWorkItem,
    table=SessionReplyWorkItem.__table__,
    fields=(
        "id",
        "uid",
        "session_id",
        "work_type",
        "subagent_id",
        "sequence_no",
        "status",
        "result_message_id",
        "execution_state",
        "updated_at",
    ),
    primary_key_fields=("id",),
    operations=(_INSERT, _UPDATE, _DELETE),
)
_STREAM_EVENT_CONFIG = _TableConfig(
    model=SessionReplyStreamEvent,
    table=SessionReplyStreamEvent.__table__,
    fields=("id", "work_id", "sequence_no", "event"),
    primary_key_fields=("id",),
    operations=(_INSERT, _UPDATE, _DELETE),
)
_BACKGROUND_TASK_CONFIG = _TableConfig(
    model=BackgroundTask,
    table=BackgroundTask.__table__,
    fields=("id", "uid", "session_id", "status", "auto_reply", "reply_status"),
    primary_key_fields=("id",),
    operations=(_INSERT, _UPDATE, _DELETE),
)
_SUBAGENT_WORK_CONFIG = _TableConfig(
    model=SubagentWork,
    table=SubagentWork.__table__,
    fields=("child_work_id", "subagent_id", "waiting_confirmation"),
    primary_key_fields=("child_work_id",),
    operations=(_INSERT, _UPDATE, _DELETE),
)
_SUBAGENT_CONFIG = _TableConfig(
    model=Subagent,
    table=Subagent.__table__,
    fields=("id", "uid", "session_id"),
    primary_key_fields=("id",),
    operations=(_DELETE,),
)
_PROFILE_CONFIG = _TableConfig(
    model=Profile,
    table=Profile.__table__,
    fields=("id", "uid"),
    primary_key_fields=("id",),
    operations=(_DELETE,),
)

_TABLE_CONFIGS = (
    _KNOWLEDGE_BASE_CONFIG,
    _CHAT_SESSION_CONFIG,
    _WORK_ITEM_CONFIG,
    _STREAM_EVENT_CONFIG,
    _BACKGROUND_TASK_CONFIG,
    _SUBAGENT_WORK_CONFIG,
    _SUBAGENT_CONFIG,
    _PROFILE_CONFIG,
)
_ACTIVITY_TABLE_NAMES = (
    _CHAT_SESSION_CONFIG.table.name,
    _WORK_ITEM_CONFIG.table.name,
    _STREAM_EVENT_CONFIG.table.name,
    _BACKGROUND_TASK_CONFIG.table.name,
    _SUBAGENT_WORK_CONFIG.table.name,
    _SUBAGENT_CONFIG.table.name,
    _PROFILE_CONFIG.table.name,
)


def _config_for_table(table: Any) -> _TableConfig | None:
    """按表对象查找受管写入的静态配置。"""
    table_name = getattr(table, "name", None)
    for config in _TABLE_CONFIGS:
        if table_name == config.table.name:
            return config
    return None


def _config_for_instance(instance: Any) -> _TableConfig | None:
    """按 ORM 实例类型查找受管写入的静态配置。"""
    for config in _TABLE_CONFIGS:
        if isinstance(instance, config.model):
            return config
    return None


def _statement_operation(statement: Any) -> str | None:
    """识别 ORM 执行状态中的 SQLAlchemy DML 操作。"""
    if isinstance(statement, Insert):
        return _INSERT
    if isinstance(statement, Update):
        return _UPDATE
    if isinstance(statement, Delete):
        return _DELETE
    return None


def _statement_config(statement: Any) -> _TableConfig | None:
    """按 DML 目标表查找受管写入配置。"""
    table = getattr(statement, "table", None)
    if table is None:
        return None
    return _config_for_table(table)


def _copy_value(value: Any) -> Any:
    """复制行字段值，隔离 JSON 等可变对象的后续原地修改。"""
    return copy.deepcopy(value)


def _snapshot_mapping(mapping: Mapping[str, Any], config: _TableConfig) -> _Row:
    """从数据库行或公开参数中提取受管字段快照。"""
    row: _Row = {}
    for field in config.fields:
        if field not in mapping:
            continue
        row[field] = _copy_value(mapping[field])
    return row


def _snapshot_instance(instance: Any, config: _TableConfig) -> _Row:
    """从 flush 后 ORM 实例读取受管字段快照。"""
    row: _Row = {}
    for field in config.fields:
        row[field] = _copy_value(getattr(instance, field))
    return row


def _identity_from_mapping(mapping: Mapping[str, Any], config: _TableConfig) -> tuple[Any, ...] | None:
    """从映射中提取完整主键值。"""
    identity: list[Any] = []
    for field in config.primary_key_fields:
        if field not in mapping:
            return None
        value = mapping[field]
        if value is None:
            return None
        identity.append(value)
    return tuple(identity)


def _identity_from_instance(instance: Any, config: _TableConfig) -> tuple[Any, ...] | None:
    """从 ORM 实例提取完整主键值。"""
    identity: list[Any] = []
    for field in config.primary_key_fields:
        value = getattr(instance, field)
        if value is None:
            return None
        identity.append(value)
    return tuple(identity)


def _identity_conditions(config: _TableConfig, identity: tuple[Any, ...]) -> list[Any]:
    """构造按主键读取受管行的 SQL 条件。"""
    conditions: list[Any] = []
    for index, field in enumerate(config.primary_key_fields):
        conditions.append(config.table.c[field] == identity[index])
    return conditions


def _prepare_sqlite_write_transaction(connection: Connection) -> None:
    """在 SQLite 预读旧行前建立必要的立即写事务。"""
    if connection.dialect.name != "sqlite":
        return
    driver_connection = getattr(connection.connection, "driver_connection", None)
    if driver_connection is None or getattr(driver_connection, "in_transaction", False):
        return
    connection.exec_driver_sql("BEGIN IMMEDIATE")


def _read_row_by_identity(
    connection: Connection,
    config: _TableConfig,
    identity: tuple[Any, ...],
    *,
    lock: bool,
) -> _Row | None:
    """在当前同步连接按主键读取受管字段，并按数据库方言加锁。"""
    columns = []
    for field in config.fields:
        columns.append(config.table.c[field])
    statement = select(*columns).where(*_identity_conditions(config, identity))
    if lock and connection.dialect.name == "mysql":
        statement = statement.with_for_update()
    row = connection.execute(statement).mappings().first()
    if row is None:
        return None
    return _snapshot_mapping(row, config)


def _load_instance_before(session: Session, instance: Any, config: _TableConfig, operation: str) -> _Row | None:
    """在 ORM flush 前按实例主键读取旧数据库行。"""
    if operation == _INSERT:
        return None
    identity = _identity_from_instance(instance, config)
    if identity is None:
        return None
    connection = session.connection()
    _prepare_sqlite_write_transaction(connection)
    return _read_row_by_identity(connection, config, identity, lock=True)


def _has_relevant_history(instance: Any, config: _TableConfig) -> bool:
    """判断 ORM dirty 实例是否改动受管字段。"""
    state = inspect(instance)
    for field in config.fields:
        if state.attrs[field].history.has_changes():
            return True
    return False


def _collect_flush_entries(
    session: Session,
    objects: Any,
    operation: str,
    seen: set[int],
    snapshots: list[_FlushSnapshot],
) -> None:
    """收集一组 ORM flush 对象及其 flush 前数据库快照。"""
    for instance in objects:
        marker = id(instance)
        if marker in seen:
            continue
        seen.add(marker)
        config = _config_for_instance(instance)
        if config is None:
            continue
        if operation not in config.operations:
            continue
        if operation == _UPDATE and not _has_relevant_history(instance, config):
            continue
        before = _load_instance_before(session, instance, config, operation)
        if operation != _INSERT and before is None:
            continue
        snapshots.append(_FlushSnapshot(instance, config, operation, before))


def _before_flush(session: Session, flush_context: Any, instances: Any) -> None:
    """在 ORM flush 前保存受管实例的旧行和操作，供 flush 后生成协议变更。"""
    del flush_context, instances
    seen: set[int] = set()
    snapshots: list[_FlushSnapshot] = []
    _collect_flush_entries(session, session.deleted, _DELETE, seen, snapshots)
    _collect_flush_entries(session, session.new, _INSERT, seen, snapshots)
    _collect_flush_entries(session, session.dirty, _UPDATE, seen, snapshots)
    if not snapshots:
        return
    stored_snapshots = cast(list[_FlushSnapshot], session.info.setdefault(_FLUSH_SNAPSHOTS_KEY, []))
    stored_snapshots.extend(snapshots)


def _after_value(snapshot: _FlushSnapshot) -> _Row | None:
    """根据 flush 操作读取实例当前的受管字段。"""
    if snapshot.operation == _DELETE:
        return None
    return _snapshot_instance(snapshot.instance, snapshot.config)


def _flush_changes(snapshots: list[_FlushSnapshot]) -> list[_Change]:
    """将 ORM flush 快照转换为统一三字段变更协议。"""
    changes: list[_Change] = []
    for snapshot in snapshots:
        changes.append(
            {
                "table": snapshot.config.table.name,
                "before": snapshot.before,
                "after": _after_value(snapshot),
            }
        )
    return changes


def _current_transaction(session: Session) -> SessionTransaction | None:
    """获取当前最内层 SessionTransaction。"""
    nested_transaction = session.get_nested_transaction()
    if nested_transaction is not None:
        return nested_transaction
    return session.get_transaction()


def _buffer_activity_changes(session: Session, changes: list[_Change]) -> None:
    """把活动变更追加到当前 SessionTransaction 的会话缓冲。"""
    if not changes:
        return
    transaction = _current_transaction(session)
    if transaction is None:
        transaction = session.begin()
    buffers = cast(_ActivityBuffers, session.info.setdefault(_ACTIVITY_BUFFERS_KEY, {}))
    pending = buffers.get(transaction)
    if pending is None:
        pending = []
        buffers[transaction] = pending
    pending.extend(changes)


def _dispatch_flush_changes(session: Session, changes: list[_Change]) -> None:
    """立即维护知识库变更并缓存活动变更。"""
    knowledge_changes: list[_Change] = []
    activity_changes: list[_Change] = []
    for change in changes:
        table_name = change["table"]
        if table_name == _KNOWLEDGE_BASE_CONFIG.table.name:
            knowledge_changes.append(change)
        if table_name in _ACTIVITY_TABLE_NAMES:
            activity_changes.append(change)
    if knowledge_changes:
        maintain_knowledge_collection_owners(session.connection(), knowledge_changes)
    if activity_changes:
        _buffer_activity_changes(session, activity_changes)


def _after_flush_postexec(session: Session, flush_context: Any) -> None:
    """按 flush 后实例值生成变更，立即维护知识库并缓存活动摘要变更。"""
    del flush_context
    snapshots = cast(list[_FlushSnapshot] | None, session.info.pop(_FLUSH_SNAPSHOTS_KEY, None))
    if not snapshots:
        return
    _dispatch_flush_changes(session, _flush_changes(snapshots))


def _parameter_groups(parameters: Any) -> list[dict[str, Any]]:
    """将 SQLAlchemy 执行参数规范化为逐组公开映射。"""
    if parameters is None:
        return [{}]
    if isinstance(parameters, Mapping):
        return [dict(parameters)]
    if not isinstance(parameters, (list, tuple)):
        return [{}]
    groups: list[dict[str, Any]] = []
    for parameters_group in parameters:
        if isinstance(parameters_group, Mapping):
            groups.append(dict(parameters_group))
            continue
        groups.append({})
    return groups


def _merged_parameters(compiled: Mapping[str, Any], parameters: Mapping[str, Any]) -> dict[str, Any]:
    """合并编译参数和当前 executemany 参数组。"""
    merged = dict(compiled)
    for key, value in parameters.items():
        merged[key] = value
    return merged


def _insert_changes(statement: Insert, config: _TableConfig, parameters: Any) -> list[_Change]:
    """从 INSERT 编译参数和执行参数构造插入变更快照。"""
    compiled: Mapping[str, Any] = {}
    if parameters is None:
        compiled = statement.compile().params
    changes: list[_Change] = []
    for parameters_group in _parameter_groups(parameters):
        after: _Row = {}
        for field in config.fields:
            if field in compiled:
                after[field] = _copy_value(compiled[field])
            if field in parameters_group:
                after[field] = _copy_value(parameters_group[field])
        changes.append({"table": config.table.name, "before": None, "after": after})
    return changes


def _bulk_read_statement(
    statement: Update | Delete,
    config: _TableConfig,
    parameters: Mapping[str, Any],
) -> Any:
    """构造 UPDATE 或 DELETE 执行前的受管字段预读语句。"""
    columns = []
    for field in config.fields:
        columns.append(config.table.c[field])
    read_statement = select(*columns)
    conditions: list[Any] = []
    if statement.whereclause is not None:
        conditions.append(statement.whereclause)
    identity = _identity_from_mapping(parameters, config)
    if identity is not None:
        conditions.extend(_identity_conditions(config, identity))
    if conditions:
        read_statement = read_statement.where(*conditions)
    return read_statement


def _lock_bulk_read_statement(connection: Connection, statement: Any) -> Any:
    """按 MySQL 事务规则为 bulk 预读语句追加行锁。"""
    if connection.dialect.name == "mysql":
        return statement.with_for_update()
    return statement


def _read_bulk_before_rows(session: Session, statement: Update | Delete, config: _TableConfig, parameters: Any) -> list[_BulkRow]:
    """按每组实际参数预读 UPDATE 或 DELETE 将命中的旧行。"""
    connection = session.connection()
    _prepare_sqlite_write_transaction(connection)
    compiled: Mapping[str, Any] = {}
    whereclause = statement.whereclause
    if whereclause is not None:
        compiled = whereclause.compile().params
    before_rows: list[_BulkRow] = []
    seen: set[tuple[Any, ...]] = set()
    for parameters_group in _parameter_groups(parameters):
        merged = _merged_parameters(compiled, parameters_group)
        read_statement = _bulk_read_statement(statement, config, merged)
        read_statement = _lock_bulk_read_statement(connection, read_statement)
        result = connection.execute(read_statement, merged)
        for row in result.mappings():
            before = _snapshot_mapping(row, config)
            identity = _identity_from_mapping(before, config)
            if identity is None:
                continue
            if identity in seen:
                continue
            seen.add(identity)
            before_rows.append(_BulkRow(identity, before))
    return before_rows


def _read_bulk_after_rows(connection: Connection, config: _TableConfig, before_rows: list[_BulkRow]) -> dict[tuple[Any, ...], _Row]:
    """在 UPDATE 执行后按预读主键读取实际新行。"""
    after_rows: dict[tuple[Any, ...], _Row] = {}
    for before_row in before_rows:
        if before_row.identity in after_rows:
            continue
        after = _read_row_by_identity(connection, config, before_row.identity, lock=False)
        if after is None:
            continue
        after_rows[before_row.identity] = after
    return after_rows


def _update_changes(
    connection: Connection,
    config: _TableConfig,
    before_rows: list[_BulkRow],
) -> list[_Change]:
    """组合 UPDATE 执行前旧行和执行后实际新行。"""
    after_rows = _read_bulk_after_rows(connection, config, before_rows)
    changes: list[_Change] = []
    for before_row in before_rows:
        after = after_rows.get(before_row.identity)
        if after is None:
            continue
        changes.append({"table": config.table.name, "before": before_row.before, "after": after})
    return changes


def _delete_changes(config: _TableConfig, before_rows: list[_BulkRow]) -> list[_Change]:
    """将 DELETE 执行前旧行转换为删除变更。"""
    changes: list[_Change] = []
    for before_row in before_rows:
        changes.append({"table": config.table.name, "before": before_row.before, "after": None})
    return changes


def _execute_knowledge_insert(execute_state: ORMExecuteState, config: _TableConfig) -> Any:
    """在连接 savepoint 中执行知识库 INSERT 并立即维护集合归属。"""
    connection = execute_state.session.connection()
    changes = _insert_changes(execute_state.statement, config, execute_state.parameters)
    with connection.begin_nested():
        result = execute_state.invoke_statement()
        maintain_knowledge_collection_owners(connection, changes)
    return result


def _execute_knowledge_update(
    execute_state: ORMExecuteState,
    config: _TableConfig,
) -> Any:
    """在连接 savepoint 中执行知识库 UPDATE 并按实际新行维护集合归属。"""
    before_rows = _read_bulk_before_rows(execute_state.session, execute_state.statement, config, execute_state.parameters)
    connection = execute_state.session.connection()
    with connection.begin_nested():
        result = execute_state.invoke_statement()
        changes = _update_changes(connection, config, before_rows)
        maintain_knowledge_collection_owners(connection, changes)
    return result


def _execute_activity_insert(execute_state: ORMExecuteState, config: _TableConfig) -> Any:
    """执行受管活动 INSERT 并把插入变更放入当前事务缓冲。"""
    changes = _insert_changes(execute_state.statement, config, execute_state.parameters)
    result = execute_state.invoke_statement()
    _buffer_activity_changes(execute_state.session, changes)
    return result


def _execute_activity_update(execute_state: ORMExecuteState, config: _TableConfig) -> Any:
    """预读并执行受管活动 UPDATE，再缓存实际更新行。"""
    before_rows = _read_bulk_before_rows(execute_state.session, execute_state.statement, config, execute_state.parameters)
    result = execute_state.invoke_statement()
    connection = execute_state.session.connection()
    _buffer_activity_changes(execute_state.session, _update_changes(connection, config, before_rows))
    return result


def _execute_activity_delete(execute_state: ORMExecuteState, config: _TableConfig) -> Any:
    """预读并执行受管活动 DELETE，再缓存删除行。"""
    before_rows = _read_bulk_before_rows(execute_state.session, execute_state.statement, config, execute_state.parameters)
    result = execute_state.invoke_statement()
    _buffer_activity_changes(execute_state.session, _delete_changes(config, before_rows))
    return result


def _execute_insert(execute_state: ORMExecuteState, config: _TableConfig) -> Any:
    """分派受管 INSERT，知识库立即维护且活动变更按事务缓存。"""
    if config is _KNOWLEDGE_BASE_CONFIG:
        return _execute_knowledge_insert(execute_state, config)
    return _execute_activity_insert(execute_state, config)


def _execute_update(execute_state: ORMExecuteState, config: _TableConfig) -> Any:
    """分派受管 UPDATE，知识库使用 savepoint 且活动变更按事务缓存。"""
    if config is _KNOWLEDGE_BASE_CONFIG:
        return _execute_knowledge_update(execute_state, config)
    return _execute_activity_update(execute_state, config)


def _execute_delete(execute_state: ORMExecuteState, config: _TableConfig) -> Any:
    """执行受管 DELETE 并按当前事务缓存删除变更。"""
    return _execute_activity_delete(execute_state, config)


def _flush_for_orm_execute(session: Session) -> None:
    """按 Session autoflush 配置刷新待保存 ORM 对象。"""
    if not session.autoflush:
        return
    if getattr(session, "_flushing", False):
        return
    session.flush()


def _do_orm_execute(execute_state: ORMExecuteState) -> Any:
    """拦截受管 SQLAlchemy DML，预读行并在执行后登记统一变更协议。"""
    statement = execute_state.statement
    operation = _statement_operation(statement)
    if operation is None:
        return execute_state.invoke_statement()
    config = _statement_config(statement)
    if config is None:
        return execute_state.invoke_statement()
    if operation not in config.operations:
        return execute_state.invoke_statement()
    _flush_for_orm_execute(execute_state.session)
    if operation == _INSERT:
        return _execute_insert(execute_state, config)
    if operation == _UPDATE:
        return _execute_update(execute_state, config)
    return _execute_delete(execute_state, config)


def _before_commit(session: Session) -> None:
    """提交前刷新 ORM 写入，并在当前事务中应用活动摘要维护。"""
    session.flush()
    transaction = _current_transaction(session)
    if transaction is None:
        return
    buffers = cast(_ActivityBuffers | None, session.info.get(_ACTIVITY_BUFFERS_KEY))
    if buffers is None:
        return
    changes = buffers.get(transaction)
    if not changes:
        return
    maintain_session_activity(session.connection(), changes)


def _remove_empty_activity_buffers(session: Session, buffers: _ActivityBuffers) -> None:
    """在活动事务缓冲耗尽后释放会话级缓冲容器。"""
    if buffers:
        return
    session.info.pop(_ACTIVITY_BUFFERS_KEY, None)


def _discard_activity_transaction(session: Session, transaction: SessionTransaction) -> None:
    """清理指定回滚或结束事务的活动变更缓冲。"""
    buffers = cast(_ActivityBuffers | None, session.info.get(_ACTIVITY_BUFFERS_KEY))
    if buffers is None:
        return
    if transaction.parent is None:
        buffers.clear()
        session.info.pop(_ACTIVITY_BUFFERS_KEY, None)
        return
    buffers.pop(transaction, None)
    _remove_empty_activity_buffers(session, buffers)


def _after_commit(session: Session) -> None:
    """提交成功后清理当前 SessionTransaction 的活动变更缓冲。"""
    transaction = _current_transaction(session)
    if transaction is None:
        return
    buffers = cast(_ActivityBuffers | None, session.info.get(_ACTIVITY_BUFFERS_KEY))
    if buffers is None:
        return
    buffers.pop(transaction, None)
    _remove_empty_activity_buffers(session, buffers)


def _after_transaction_end(session: Session, transaction: SessionTransaction) -> None:
    """事务结束时清理自身缓冲，并在外层事务结束时清空全部缓冲。"""
    _discard_activity_transaction(session, transaction)
    if transaction.parent is None:
        session.info.pop(_FLUSH_SNAPSHOTS_KEY, None)


def _after_soft_rollback(session: Session, previous_transaction: SessionTransaction) -> None:
    """软回滚后清除 flush 临时快照并清理对应活动缓冲。"""
    session.info.pop(_FLUSH_SNAPSHOTS_KEY, None)
    _discard_activity_transaction(session, previous_transaction)


def register_write_maintenance() -> None:
    """为 SQLAlchemy Session 注册统一写入、提交和回滚维护监听器。"""
    if not event.contains(Session, "before_flush", _before_flush):
        event.listen(Session, "before_flush", _before_flush)
    if not event.contains(Session, "after_flush_postexec", _after_flush_postexec):
        event.listen(Session, "after_flush_postexec", _after_flush_postexec)
    if not event.contains(Session, "do_orm_execute", _do_orm_execute):
        event.listen(Session, "do_orm_execute", _do_orm_execute, retval=True)
    if not event.contains(Session, "before_commit", _before_commit):
        event.listen(Session, "before_commit", _before_commit)
    if not event.contains(Session, "after_commit", _after_commit):
        event.listen(Session, "after_commit", _after_commit)
    if not event.contains(Session, "after_transaction_end", _after_transaction_end):
        event.listen(Session, "after_transaction_end", _after_transaction_end)
    if not event.contains(Session, "after_soft_rollback", _after_soft_rollback):
        event.listen(Session, "after_soft_rollback", _after_soft_rollback)
