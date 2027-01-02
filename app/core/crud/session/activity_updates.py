"""
在源表写入的同一 Core 事务内维护会话活动摘要版本。
接收已经读取好的行变更，创建或清理摘要，并按会话范围登记完整重算与时间修订。
"""

from enum import Enum
from typing import Any

from sqlalchemy import and_, case, delete, or_, select, update
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection

from app.core.constants import SESSION_REPLY_ACTIVITY_EVENTS
from app.models.background_task import BackgroundTask
from app.models.profile import Profile
from app.models.session import ChatSession
from app.models.session_activity import SessionActivitySummary
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkType
from app.models.subagent import Subagent, SubagentWork

_WORK_ACTIVITY_COLUMNS = (
    "uid",
    "session_id",
    "work_type",
    "subagent_id",
    "sequence_no",
    "status",
    "result_message_id",
    "execution_state",
)
_BACKGROUND_ACTIVITY_COLUMNS = ("uid", "session_id", "status", "auto_reply", "reply_status")
_FOREGROUND_WORK_TYPES = (
    SessionReplyWorkType.FOREGROUND_REPLY.name,
    SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION.name,
)
Scope = tuple[Any, Any]


def _change_operation(before: dict[str, Any] | None, after: dict[str, Any] | None) -> str | None:
    """判定变更行对应的插入、更新或删除操作。"""
    if before is None and after is not None:
        return "insert"
    if before is not None and after is None:
        return "delete"
    if before is not None and after is not None:
        return "update"
    return None


def _row_value(row: dict[str, Any] | None, column: str) -> Any:
    """读取变更行中的列值并保留数据库返回类型。"""
    if row is None:
        return None
    return row.get(column)


def _database_value(value: Any) -> Any:
    """将 SQLAlchemy 枚举结果转换为其数据库存储名称。"""
    if isinstance(value, Enum):
        return value.name
    return value


def _same_columns(before: dict[str, Any], after: dict[str, Any], columns: tuple[str, ...]) -> bool:
    """比较变更行中指定字段的数据库值。"""
    for column in columns:
        if _database_value(before.get(column)) != _database_value(after.get(column)):
            return False
    return True


def _scope(row: dict[str, Any] | None) -> Scope | None:
    """从源表行提取会话范围键。"""
    if row is None:
        return None
    session_id = row.get("session_id")
    uid = row.get("uid")
    if session_id is None or uid is None:
        return None
    return session_id, uid


def _ordered_scopes(scopes: set[Scope]) -> list[Scope]:
    """按会话编号和用户编号生成稳定的范围处理顺序。"""
    return sorted(scopes, key=lambda item: (str(item[0]), str(item[1])))


def _ordered_values(values: set[Any]) -> list[Any]:
    """按稳定顺序生成批量查询参数。"""
    return sorted(values, key=str)


def _add_scope(scopes: set[Scope], row: dict[str, Any] | None) -> None:
    """将源表行的会话范围加入去重集合。"""
    scope = _scope(row)
    if scope is None:
        return
    scopes.add(scope)


def _add_work_id(work_ids: set[Any], row: dict[str, Any] | None, column: str = "work_id") -> None:
    """将关联工作编号加入批量查询集合。"""
    work_id = _row_value(row, column)
    if work_id is None:
        return
    work_ids.add(work_id)


def _remember_work_scope(work_scopes: dict[Any, Scope], row: dict[str, Any] | None) -> None:
    """保存变更中已经携带的工作范围，覆盖已删除工作无法回查的场景。"""
    work_id = _row_value(row, "id")
    if work_id is None:
        return
    scope = _scope(row)
    if scope is None:
        return
    work_scopes[work_id] = scope


def _is_activity_event(row: dict[str, Any] | None) -> bool:
    """判定事件行是否属于会话回复活动事件。"""
    event = _row_value(row, "event")
    if not isinstance(event, dict):
        return False
    return event.get("type") in SESSION_REPLY_ACTIVITY_EVENTS


def _is_foreground_work(row: dict[str, Any] | None) -> bool:
    """判定工作行是否属于前台主回复工作。"""
    if row is None:
        return False
    if row.get("subagent_id") is not None:
        return False
    work_type = _database_value(row.get("work_type"))
    if work_type not in _FOREGROUND_WORK_TYPES:
        return False
    execution_state = row.get("execution_state")
    category = None
    if isinstance(execution_state, dict):
        category = execution_state.get("work_category")
    if category is None:
        return True
    return category == "foreground"


def _append_time_change(
    time_changes: dict[Scope, list[tuple[Any, Any]]],
    row: dict[str, Any],
    old_updated_at: Any,
    new_updated_at: Any,
) -> None:
    """记录前台工作时间变化并按会话范围合并。"""
    scope = _scope(row)
    if scope is None:
        return
    time_changes.setdefault(scope, []).append((old_updated_at, new_updated_at))


def _collect_work_change(
    operation: str,
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    revision_scopes: set[Scope],
    time_changes: dict[Scope, list[tuple[Any, Any]]],
    work_scopes: dict[Any, Scope],
) -> None:
    """收集工作插删、语义更新和前台时间修订范围。"""
    _remember_work_scope(work_scopes, before)
    _remember_work_scope(work_scopes, after)
    if operation == "insert":
        _add_scope(revision_scopes, after)
        return
    if operation == "delete":
        _add_scope(revision_scopes, before)
        return
    if operation != "update":
        return
    if not _same_columns(before, after, _WORK_ACTIVITY_COLUMNS):
        _add_scope(revision_scopes, before)
        _add_scope(revision_scopes, after)
        return
    old_updated_at = before.get("updated_at")
    new_updated_at = after.get("updated_at")
    if _database_value(old_updated_at) == _database_value(new_updated_at):
        return
    if not _is_foreground_work(after):
        return
    _append_time_change(time_changes, after, old_updated_at, new_updated_at)


def _collect_chat_session_change(
    operation: str,
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    summary_insert_scopes: set[Scope],
    summary_delete_scopes: set[Scope],
) -> None:
    """收集会话摘要的创建和清理范围。"""
    if operation == "insert":
        _add_scope(summary_insert_scopes, after)
        return
    if operation == "delete":
        _add_scope(summary_delete_scopes, before)


def _collect_event_row(work_ids: set[Any], row: dict[str, Any] | None) -> None:
    """收集活动事件行引用的工作编号。"""
    if not _is_activity_event(row):
        return
    _add_work_id(work_ids, row)


def _collect_event_change(
    operation: str,
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    work_ids: set[Any],
) -> None:
    """收集活动事件插删改两侧的工作关联。"""
    if operation == "insert":
        _collect_event_row(work_ids, after)
        return
    if operation == "delete":
        _collect_event_row(work_ids, before)
        return
    if operation != "update":
        return
    _collect_event_row(work_ids, before)
    _collect_event_row(work_ids, after)


def _collect_background_change(
    operation: str,
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    revision_scopes: set[Scope],
) -> None:
    """收集后台任务插删和活动字段更新范围。"""
    if operation == "insert":
        _add_scope(revision_scopes, after)
        return
    if operation == "delete":
        _add_scope(revision_scopes, before)
        return
    if operation != "update":
        return
    if _same_columns(before, after, _BACKGROUND_ACTIVITY_COLUMNS):
        return
    _add_scope(revision_scopes, before)
    _add_scope(revision_scopes, after)


def _collect_subagent_work_change(
    operation: str,
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    revision_work_ids: set[Any],
) -> None:
    """收集子代理工作插删和关键字段更新引用。"""
    if operation == "insert":
        _add_work_id(revision_work_ids, after, "child_work_id")
        return
    if operation == "delete":
        _add_work_id(revision_work_ids, before, "child_work_id")
        return
    if operation != "update":
        return
    if _same_columns(before, after, ("child_work_id", "subagent_id", "waiting_confirmation")):
        return
    _add_work_id(revision_work_ids, before, "child_work_id")
    _add_work_id(revision_work_ids, after, "child_work_id")


def _collect_profile_delete(operation: str, before: dict[str, Any] | None, profile_uids: set[Any]) -> None:
    """收集被删除 Profile 所属用户的摘要查询范围。"""
    if operation != "delete":
        return
    uid = _row_value(before, "uid")
    if uid is None:
        return
    profile_uids.add(uid)


def _collect_subagent_delete(operation: str, before: dict[str, Any] | None, revision_scopes: set[Scope]) -> None:
    """收集被删除子代理所属会话的摘要范围。"""
    if operation != "delete":
        return
    _add_scope(revision_scopes, before)


def _summary_insert_values(scope: Scope) -> dict[str, Any]:
    """构造首次会话摘要的空状态和待计算版本。"""
    session_id, uid = scope
    return {
        "session_id": session_id,
        "uid": uid,
        "is_loading": False,
        "is_reply_running": False,
        "is_context_summarizing": False,
        "is_running": False,
        "completed_message_id": None,
        "completed_status": None,
        "reply_work_id": None,
        "reply_work_sequence_no": None,
        "reply_event_sequence_no": 0,
        "reply_phase": None,
        "reply_revision_at": None,
        "revision": 1,
        "calculated_revision": 0,
        "time_revision": 0,
    }


def _upsert_initial_summaries(connection: Connection, scopes: set[Scope]) -> None:
    """在当前事务中创建缺失摘要并保留已有记录。"""
    if not scopes:
        return
    summary_table = SessionActivitySummary.__table__
    values = []
    for scope in _ordered_scopes(scopes):
        values.append(_summary_insert_values(scope))
    dialect_name = connection.dialect.name
    if dialect_name == "sqlite":
        statement = sqlite_insert(summary_table).values(values).on_conflict_do_nothing(index_elements=[summary_table.c.session_id])
    if dialect_name == "mysql":
        statement = mysql_insert(summary_table).values(values)
        statement = statement.on_duplicate_key_update(session_id=statement.inserted.session_id)
    if dialect_name not in {"sqlite", "mysql"}:
        raise ValueError(f"unsupported database dialect: {dialect_name}")
    connection.execute(statement)


def _delete_summaries(connection: Connection, scopes: set[Scope]) -> None:
    """在当前事务中清理已删除会话的活动摘要。"""
    if not scopes:
        return
    summary_table = SessionActivitySummary.__table__
    for session_id, uid in _ordered_scopes(scopes):
        connection.execute(
            delete(summary_table).where(
                summary_table.c.session_id == session_id,
                summary_table.c.uid == uid,
            )
        )


def _load_work_scopes(
    connection: Connection,
    work_ids: set[Any],
    work_scopes: dict[Any, Scope],
) -> None:
    """一次批量读取事件和子代理工作对应的会话范围。"""
    if not work_ids:
        return
    work_table = SessionReplyWorkItem.__table__
    result = connection.execute(select(work_table.c.id, work_table.c.uid, work_table.c.session_id).where(work_table.c.id.in_(_ordered_values(work_ids))))
    for row in result.mappings():
        scope = _scope(row)
        if scope is None:
            continue
        work_scopes[row["id"]] = scope


def _add_work_revision_scopes(
    revision_scopes: set[Scope],
    work_ids: set[Any],
    work_scopes: dict[Any, Scope],
) -> None:
    """将已解析的关联工作范围登记为完整重算范围。"""
    for work_id in _ordered_values(work_ids):
        scope = work_scopes.get(work_id)
        if scope is None:
            continue
        revision_scopes.add(scope)


def _load_profile_scopes(connection: Connection, profile_uids: set[Any]) -> set[Scope]:
    """读取被删除 Profile 所属用户当前存在的摘要范围。"""
    scopes: set[Scope] = set()
    if not profile_uids:
        return scopes
    summary_table = SessionActivitySummary.__table__
    result = connection.execute(select(summary_table.c.session_id, summary_table.c.uid).where(summary_table.c.uid.in_(_ordered_values(profile_uids))))
    for row in result.mappings():
        scope = _scope(row)
        if scope is None:
            continue
        scopes.add(scope)
    return scopes


def _update_revision(connection: Connection, scope: Scope) -> None:
    """为一个会话范围推进一次完整活动摘要版本。"""
    summary_table = SessionActivitySummary.__table__
    session_id, uid = scope
    connection.execute(
        update(summary_table)
        .where(
            summary_table.c.session_id == session_id,
            summary_table.c.uid == uid,
        )
        .values(revision=summary_table.c.revision + 1)
    )


def _update_time_revision(
    connection: Connection,
    scope: Scope,
    changes: list[tuple[Any, Any]],
) -> None:
    """按原时间触发器语义逐条原子维护最大回复时间和版本。"""
    summary_table = SessionActivitySummary.__table__
    session_id, uid = scope
    for old_updated_at, new_updated_at in changes:
        reply_revision_at = summary_table.c.reply_revision_at
        old_matches = or_(
            and_(reply_revision_at.is_(None), old_updated_at is None),
            and_(reply_revision_at.is_not(None), reply_revision_at == old_updated_at),
        )
        new_is_earlier = False
        if new_updated_at is not None:
            new_is_earlier = reply_revision_at > new_updated_at
        new_is_later = reply_revision_at.is_(None)
        if new_updated_at is not None:
            new_is_later = or_(new_is_later, reply_revision_at < new_updated_at)
        connection.execute(
            update(summary_table)
            .where(
                summary_table.c.session_id == session_id,
                summary_table.c.uid == uid,
            )
            .values(
                revision=summary_table.c.revision
                + case(
                    (and_(old_matches, new_is_earlier), 1),
                    else_=0,
                ),
                time_revision=summary_table.c.time_revision + 1,
                reply_revision_at=case(
                    (new_is_later, new_updated_at),
                    else_=reply_revision_at,
                ),
            )
        )


def maintain_session_activity(connection: Connection, changes: list[dict[str, Any]]) -> None:
    """在调用方事务中维护会话活动摘要的创建、删除、版本和时间缓存。"""
    if not changes:
        return

    revision_scopes: set[Scope] = set()
    summary_insert_scopes: set[Scope] = set()
    summary_delete_scopes: set[Scope] = set()
    time_changes: dict[Scope, list[tuple[Any, Any]]] = {}
    work_ids: set[Any] = set()
    work_scopes: dict[Any, Scope] = {}
    profile_uids: set[Any] = set()

    for change in changes:
        table_name = change.get("table")
        before = change.get("before")
        after = change.get("after")
        operation = _change_operation(before, after)
        if operation is None:
            continue
        if table_name == ChatSession.__table__.name:
            _collect_chat_session_change(operation, before, after, summary_insert_scopes, summary_delete_scopes)
            continue
        if table_name == SessionReplyWorkItem.__table__.name:
            _collect_work_change(operation, before, after, revision_scopes, time_changes, work_scopes)
            continue
        if table_name == SessionReplyStreamEvent.__table__.name:
            _collect_event_change(operation, before, after, work_ids)
            continue
        if table_name == BackgroundTask.__table__.name:
            _collect_background_change(operation, before, after, revision_scopes)
            continue
        if table_name == SubagentWork.__table__.name:
            _collect_subagent_work_change(operation, before, after, work_ids)
            continue
        if table_name == Subagent.__table__.name:
            _collect_subagent_delete(operation, before, revision_scopes)
            continue
        if table_name == Profile.__table__.name:
            _collect_profile_delete(operation, before, profile_uids)

    for scope in summary_delete_scopes:
        summary_insert_scopes.discard(scope)
    revision_scopes.difference_update(summary_delete_scopes)
    for scope in list(time_changes):
        if scope in revision_scopes or scope in summary_delete_scopes:
            del time_changes[scope]

    _upsert_initial_summaries(connection, summary_insert_scopes)
    _delete_summaries(connection, summary_delete_scopes)

    _load_work_scopes(connection, work_ids, work_scopes)
    _add_work_revision_scopes(revision_scopes, work_ids, work_scopes)
    revision_scopes.update(_load_profile_scopes(connection, profile_uids))
    revision_scopes.difference_update(summary_delete_scopes)
    for scope in list(time_changes):
        if scope in revision_scopes or scope in summary_delete_scopes:
            del time_changes[scope]

    update_scopes = set(revision_scopes)
    update_scopes.update(time_changes)
    for scope in _ordered_scopes(update_scopes):
        if scope in revision_scopes:
            _update_revision(connection, scope)
            continue
        _update_time_revision(connection, scope, time_changes[scope])
