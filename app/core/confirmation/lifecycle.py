"""
协调确认有效期、请求结束及交互停止，联动回复工作、后台任务、工具回执和终端收尾。
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_AUDIT_CONFIRMATION_EXPIRED,
    MSG_AUDIT_CONFIRMATION_SUPERSEDED,
    MSG_AUDIT_STATUS_CANCELLED,
)
from app.core.crud.audit.audit import audit_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.task.background import background_task_crud
from app.core.crud.terminal.session import terminal_session_crud
from app.core.i18n import t
from app.core.retrieval.chat_cache import refresh_chat_history_cache
from app.core.session.tool_cancellation import complete_cancelled_tool_results
from app.core.terminal.audit_lifecycle import stop_terminal_sessions
from app.models.audit import AuditRecordStatus

from .events import _broadcast_confirmation_status_update
from .projection import (
    _sync_confirmation_message_status_projection,
    update_confirmation_message_status,
)
from .results import (
    _update_confirmation_tool_results,
    cancel_persisted_pending_confirmation_bundle,
)

__all__ = [
    "sync_expired_confirmation_messages",
    "expire_confirmation_by_session",
    "cancel_confirmation_by_session",
    "stop_interactive_reply",
]


async def sync_expired_confirmation_messages(
    db: AsyncSession,
    *,
    audit_record_id: int,
    locale: str | None,
) -> None:
    # 将确认有效期处理结果保存到工具回执，并同步确认消息。
    await _update_confirmation_tool_results(
        db,
        audit_record_id=audit_record_id,
        before_message_id=None,
        status=AuditRecordStatus.EXPIRED,
        confirmation_status=AuditRecordStatus.EXPIRED.value,
        feedback=t(ERR_AUDIT_CONFIRMATION_EXPIRED, locale=locale),
    )
    await db.commit()
    await update_confirmation_message_status(db, audit_record_id=audit_record_id)
    await db.commit()


async def stop_interactive_reply(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    locale: str | None = None,
) -> int:
    # 停止会话回复及关联任务，补齐回执、刷新检索缓存并收尾终端，保存后同步状态，返回处理的回复工作数。
    cancellation_reason = t(MSG_AUDIT_STATUS_CANCELLED, locale=locale)
    terminal_sessions = []
    status_updates = []
    try:
        terminal_sessions = await terminal_session_crud.list_by_chat_session(
            db,
            session_id=session_id,
            uid=uid,
        )
        count = await session_reply_work_item_crud.cancel_session(
            db,
            uid=uid,
            session_id=session_id,
            commit=False,
        )
        background_audit_record_ids = await background_task_crud.cancel_by_session(
            db,
            uid=uid,
            session_id=session_id,
            commit=False,
        )
        audit_record_ids = await audit_crud.cancel_unexecuted_by_session(
            db,
            uid=uid,
            session_id=session_id,
            error_reason=cancellation_reason,
            commit=False,
        )
        for audit_record_id in audit_record_ids:
            await _update_confirmation_tool_results(
                db,
                audit_record_id=audit_record_id,
                before_message_id=None,
                status=AuditRecordStatus.CANCELLED,
                confirmation_status=AuditRecordStatus.CANCELLED.value,
                feedback=cancellation_reason,
                expected_statuses=(AuditRecordStatus.PENDING, AuditRecordStatus.EXECUTING),
            )
        for audit_record_id in dict.fromkeys([*audit_record_ids, *background_audit_record_ids]):
            projection = await _sync_confirmation_message_status_projection(
                db,
                audit_record_id=audit_record_id,
                commit=False,
            )
            if projection is not None and projection.status_update is not None:
                status_updates.append(projection.status_update)
        await complete_cancelled_tool_results(db, uid=uid, session_id=session_id)
        await refresh_chat_history_cache(db, uid=uid)
        await db.commit()
    except Exception:
        await db.rollback()
        raise

    for status_update in status_updates:
        await _broadcast_confirmation_status_update(db, status_update=status_update)

    terminal_status_updates = []
    try:
        terminal_audit_record_ids = await stop_terminal_sessions(
            db,
            uid=uid,
            session_id=session_id,
            terminal_sessions=terminal_sessions,
            failure_reason=cancellation_reason,
        )
        for audit_record_id in terminal_audit_record_ids:
            projection = await _sync_confirmation_message_status_projection(
                db,
                audit_record_id=audit_record_id,
                commit=False,
            )
            if projection is not None and projection.status_update is not None:
                terminal_status_updates.append(projection.status_update)
        await db.commit()
    except Exception:
        await db.rollback()
        raise

    for status_update in terminal_status_updates:
        await _broadcast_confirmation_status_update(db, status_update=status_update)
    return count


async def expire_confirmation_by_session(db: AsyncSession, *, uid: str, session_id: str) -> int:
    # 按会话处理确认有效期并同步结果消息，返回处理数量。
    record = await audit_crud.get_confirmation_claim(db, uid=uid, session_id=session_id)
    expired_count = await audit_crud.expire_confirmation_by_session(db, uid=uid, session_id=session_id)
    if expired_count and record is not None and record.id is not None:
        await sync_expired_confirmation_messages(
            db,
            audit_record_id=record.id,
            locale=record.language,
        )
    return expired_count


async def cancel_confirmation_by_session(db: AsyncSession, *, uid: str, session_id: str, locale: str | None = None) -> int:
    # 按会话结束当前待确认请求并返回处理数量。
    record = await audit_crud.get_confirmation_claim(db, uid=uid, session_id=session_id)
    if record is None or record.id is None:
        return 0
    await cancel_persisted_pending_confirmation_bundle(
        db,
        audit_record_id=record.id,
        uid=uid,
        session_id=session_id,
        feedback=t(MSG_AUDIT_CONFIRMATION_SUPERSEDED, locale=locale),
        confirmation_status="superseded",
    )
    return 1
