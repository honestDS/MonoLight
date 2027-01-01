"""
会话活动响应读取与派生摘要刷新。
在独立短事务中读取完整会话活动响应，按版本重算过期摘要，并以版本条件保存结果。
"""

from types import SimpleNamespace
from typing import Any

from sqlalchemy import bindparam, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.session.activity_query import query_session_activity_summaries
from app.models.session_activity import SessionActivitySummary
from app.providers.database.client import CancellationSafeAsyncSession, ensure_sqlite_outer_transaction

_ACTIVITY_FIELDS = (
    "is_loading",
    "is_reply_running",
    "is_context_summarizing",
    "is_running",
    "completed_message_id",
    "completed_status",
    "reply_work_id",
    "reply_work_sequence_no",
    "reply_event_sequence_no",
    "reply_phase",
    "reply_revision_at",
)


async def _save_activity_summaries(bind: Any, update_statement: Any, updates: list[dict[str, Any]]) -> None:
    """按数据库方言提交过期会话活动摘要，SQLite 批量提交，MySQL 逐条提交。"""
    async with CancellationSafeAsyncSession(bind=bind, expire_on_commit=False) as write_db:
        if bind.dialect.name == "mysql":
            for update_values in updates:
                await write_db.execute(update_statement, update_values)
                await write_db.commit()
            return
        await ensure_sqlite_outer_transaction(write_db, immediate=True)
        await write_db.execute(update_statement, updates)
        await write_db.commit()


async def read_session_activity(db: AsyncSession, statement: Any) -> list[SimpleNamespace]:
    """在独立读取快照中读取会话活动并按版本刷新过期摘要。"""
    bind = db.bind
    rows: list[dict[str, Any]] = []
    stale_rows: list[dict[str, Any]] = []

    async with CancellationSafeAsyncSession(bind=bind, expire_on_commit=False) as read_db:
        dialect_name = bind.dialect.name
        if dialect_name == "sqlite":
            await ensure_sqlite_outer_transaction(read_db)
        if dialect_name == "mysql":
            await read_db.connection(execution_options={"isolation_level": "REPEATABLE READ"})

        result = await read_db.execute(statement)
        rows = [dict(row) for row in result.mappings().all()]
        for row in rows:
            if row["revision"] == row["calculated_revision"]:
                continue
            stale_rows.append(row)

        activity_by_session: dict[str, dict[str, Any]] = {}
        if stale_rows:
            session_ids = []
            for row in stale_rows:
                session_ids.append(row["session_id"])
            activity_by_session = await query_session_activity_summaries(read_db, session_ids=session_ids)
            for row in stale_rows:
                activity = activity_by_session[row["session_id"]]
                for field in _ACTIVITY_FIELDS:
                    row[field] = activity[field]

    for row in rows:
        row["has_unread_result"] = bool(row["completed_message_id"] is not None and row["completed_message_id"] > (row["last_read_message_id"] or 0))

    updates: list[dict[str, Any]] = []
    for row in stale_rows:
        updates.append(
            {
                "_session_id": row["session_id"],
                "_uid": row["uid"],
                "_revision": row["revision"],
                "_time_revision": row["time_revision"],
                "_is_loading": row["is_loading"],
                "_is_reply_running": row["is_reply_running"],
                "_is_context_summarizing": row["is_context_summarizing"],
                "_is_running": row["is_running"],
                "_completed_message_id": row["completed_message_id"],
                "_completed_status": row["completed_status"],
                "_reply_work_id": row["reply_work_id"],
                "_reply_work_sequence_no": row["reply_work_sequence_no"],
                "_reply_event_sequence_no": row["reply_event_sequence_no"],
                "_reply_phase": row["reply_phase"],
                "_reply_revision_at": row["reply_revision_at"],
                "_calculated_revision": row["revision"],
            }
        )
    updates.sort(key=lambda row: row["_session_id"])

    if updates:
        summary_table = SessionActivitySummary.__table__
        update_statement = (
            update(summary_table)
            .where(
                summary_table.c.session_id == bindparam("_session_id"),
                summary_table.c.uid == bindparam("_uid"),
                summary_table.c.revision == bindparam("_revision"),
                summary_table.c.time_revision == bindparam("_time_revision"),
                summary_table.c.calculated_revision != summary_table.c.revision,
            )
            .values(
                is_loading=bindparam("_is_loading"),
                is_reply_running=bindparam("_is_reply_running"),
                is_context_summarizing=bindparam("_is_context_summarizing"),
                is_running=bindparam("_is_running"),
                completed_message_id=bindparam("_completed_message_id"),
                completed_status=bindparam("_completed_status"),
                reply_work_id=bindparam("_reply_work_id"),
                reply_work_sequence_no=bindparam("_reply_work_sequence_no"),
                reply_event_sequence_no=bindparam("_reply_event_sequence_no"),
                reply_phase=bindparam("_reply_phase"),
                reply_revision_at=bindparam("_reply_revision_at"),
                calculated_revision=bindparam("_calculated_revision"),
            )
        )
        await _save_activity_summaries(bind, update_statement, updates)

    return [SimpleNamespace(**row) for row in rows]
