"""
协调终端结束后的审计记录、进程资源与观察任务清理，并支持按所属聊天会话批量收尾。
"""

import asyncio

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_TERMINAL_COMMAND_FAILED,
    ERR_TERMINAL_SESSION_DELETED,
)
from app.core.crud.audit.audit import audit_crud
from app.core.crud.task.background import background_task_crud
from app.core.crud.terminal.session import (
    terminal_session_crud,
)
from app.core.exceptions import ServerException
from app.core.i18n import t
from app.core.terminal.recovery import cleanup_terminal_process_identity
from app.core.terminal.schemas import (
    TERMINAL_SESSION_FINAL_STATUSES,
    TerminalSessionStatus,
)
from app.core.utils.background_task_result import serialize_execution_summary
from app.models.audit import AuditExecutionStatus, AuditRecordStatus
from app.models.terminal_session import TerminalSession

from .manager_common import (
    logger,
)

__all__ = [
    "finalize_terminal_session_audit",
    "cleanup_terminal_session",
    "cleanup_terminal_sessions_by_chat_session",
    "stop_terminal_sessions",
]


async def _update_terminal_confirmation_status(db: AsyncSession, *, audit_record_id: int) -> None:
    """同步终端关联确认消息的展示状态。"""

    from app.core.confirmation import update_confirmation_message_status

    await update_confirmation_message_status(db, audit_record_id=audit_record_id)


async def _cleanup_terminal_session_process(
    terminal_session: TerminalSession,
    *,
    session_id: str,
    uid: str,
    skip_unidentified_starting: bool = False,
) -> None:
    """依据保存的进程身份清理终端相关进程。"""

    skip_process_cleanup = terminal_session.process_identity is None and (terminal_session.status in TERMINAL_SESSION_FINAL_STATUSES or (terminal_session.status is TerminalSessionStatus.STARTING and (skip_unidentified_starting or terminal_session.locked_by is None)))
    if skip_process_cleanup:
        return

    try:
        cleanup_result = await cleanup_terminal_process_identity(terminal_session.process_identity)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.exception(
            "Terminal session process cleanup failed",
            extra={
                "terminal_session_id": terminal_session.terminal_session_id,
                "session_id": session_id,
                "uid": uid,
                "error": str(exc),
            },
        )
        raise ServerException(message=ERR_TERMINAL_COMMAND_FAILED, error=str(exc)) from exc
    cleanup_errors = cleanup_result.errors
    if cleanup_errors:
        logger.error(
            "Terminal session process cleanup reported errors",
            extra={
                "terminal_session_id": terminal_session.terminal_session_id,
                "session_id": session_id,
                "uid": uid,
                "errors": cleanup_errors,
            },
        )
        raise ServerException(
            message=ERR_TERMINAL_COMMAND_FAILED,
            error="; ".join(cleanup_errors),
        )


async def finalize_terminal_session_audit(
    db: AsyncSession,
    terminal_session: TerminalSession,
    *,
    status: TerminalSessionStatus,
    exit_code: int | None,
    failure_reason: str | None,
) -> int | None:
    """依据终端结束结果更新匹配的审计执行与轮次，返回可同步确认状态的审计记录标识。"""

    audit_record_id = terminal_session.audit_record_id
    audit_execution_record_id = terminal_session.audit_execution_record_id
    if (audit_record_id is None) != (audit_execution_record_id is None):
        logger.error(
            "Terminal session has a partial audit binding",
            extra={
                "terminal_session_id": terminal_session.terminal_session_id,
                "audit_record_id": audit_record_id,
                "audit_execution_record_id": audit_execution_record_id,
                "terminal_status": status.value,
            },
        )
        return None
    if audit_record_id is None or audit_execution_record_id is None:
        return None

    execution_record_id = audit_execution_record_id
    execution = await audit_crud.get_execution_record(db, execution_record_id)
    if execution is None:
        logger.warning(
            "Terminal session audit execution record not found",
            extra={
                "terminal_session_id": terminal_session.terminal_session_id,
                "audit_record_id": audit_record_id,
                "audit_execution_record_id": execution_record_id,
                "terminal_status": status.value,
            },
        )
        return None
    if execution.audit_record_id != audit_record_id:
        logger.error(
            "Terminal session audit execution binding mismatch",
            extra={
                "terminal_session_id": terminal_session.terminal_session_id,
                "audit_record_id": audit_record_id,
                "audit_execution_record_id": execution_record_id,
                "execution_audit_record_id": execution.audit_record_id,
            },
        )
        return None
    if execution.status != AuditExecutionStatus.RUNNING:
        logger.warning(
            "Terminal session audit execution is already finalized",
            extra={
                "terminal_session_id": terminal_session.terminal_session_id,
                "audit_record_id": audit_record_id,
                "audit_execution_record_id": execution_record_id,
                "execution_status": execution.status.value,
            },
        )
        return None

    audit_record = await audit_crud.get_record(db, audit_record_id)
    if audit_record is None:
        logger.warning(
            "Terminal session audit record not found",
            extra={
                "terminal_session_id": terminal_session.terminal_session_id,
                "audit_record_id": audit_record_id,
                "audit_execution_record_id": execution_record_id,
            },
        )
        return None
    if audit_record.status != AuditRecordStatus.EXECUTING or audit_record.execution_claim_token != execution.claim_token:
        logger.warning(
            "Terminal session audit round is already finalized",
            extra={
                "terminal_session_id": terminal_session.terminal_session_id,
                "audit_record_id": audit_record_id,
                "audit_execution_record_id": execution_record_id,
                "audit_status": audit_record.status.value,
            },
        )
        return None

    if status is TerminalSessionStatus.EXITED:
        execution_status = AuditExecutionStatus.SUCCEEDED if exit_code == 0 else AuditExecutionStatus.FAILED
    elif status is TerminalSessionStatus.FAILED:
        execution_status = AuditExecutionStatus.FAILED
    else:
        execution_status = AuditExecutionStatus.EXECUTION_UNKNOWN
    result_summary = serialize_execution_summary(
        {
            "terminal_session_id": terminal_session.terminal_session_id,
            "status": status.value,
            "exit_code": exit_code,
            "failure_reason": failure_reason,
        },
        max_chars=1000,
    )
    execution_finished = await audit_crud.finish_execution_attempt(
        db,
        execution_record_id=execution_record_id,
        status=execution_status,
        result_summary=result_summary,
        error=None if execution_status is AuditExecutionStatus.SUCCEEDED else result_summary,
        commit=False,
    )
    if not execution_finished:
        logger.warning(
            "Terminal session audit execution was not finalized",
            extra={
                "terminal_session_id": terminal_session.terminal_session_id,
                "audit_record_id": audit_record_id,
                "audit_execution_record_id": execution_record_id,
                "terminal_status": status.value,
            },
        )
        return None

    round_status = await audit_crud.finish_execution_round_if_complete(
        db,
        audit_record_id=audit_record_id,
        claim_token=execution.claim_token,
        commit=False,
    )
    return audit_record_id if round_status is not None else None


async def cleanup_terminal_session(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    failure_reason: str,
    worker_id: str | None = None,
    process_closed: bool = False,
    cancel_watch: bool = True,
) -> int | None:
    """协调进程、观察任务和审计收尾，并在当前事务中删除终端记录。"""

    uid = terminal_session.uid
    session_id = terminal_session.session_id
    terminal_session_id = terminal_session.terminal_session_id
    terminal_session = await terminal_session_crud.lock_session(
        db,
        terminal_session_id,
        worker_id=worker_id,
    )
    if terminal_session is None:
        return None
    if terminal_session.uid != uid or terminal_session.session_id != session_id:
        error = f"terminal session owner mismatch: {terminal_session_id}"
        logger.error(
            "Terminal session owner mismatch",
            extra={
                "terminal_session_id": terminal_session_id,
                "session_id": session_id,
                "uid": uid,
                "current_session_id": terminal_session.session_id,
                "current_uid": terminal_session.uid,
            },
        )
        raise ServerException(message=ERR_TERMINAL_COMMAND_FAILED, error=error)

    if not process_closed:
        await _cleanup_terminal_session_process(
            terminal_session,
            session_id=session_id,
            uid=uid,
            skip_unidentified_starting=True,
        )
    if cancel_watch:
        await background_task_crud.cancel_terminal_watches(
            db,
            uid=uid,
            session_id=session_id,
            terminal_session_id=terminal_session_id,
        )

    audit_record_id = None
    if terminal_session.status not in TERMINAL_SESSION_FINAL_STATUSES:
        audit_record_id = await finalize_terminal_session_audit(
            db,
            terminal_session,
            status=TerminalSessionStatus.LOST,
            exit_code=None,
            failure_reason=failure_reason,
        )

    await terminal_session_crud.delete_session(
        db,
        terminal_session_id,
        worker_id=worker_id,
        commit=False,
    )
    return audit_record_id


async def cleanup_terminal_sessions_by_chat_session(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
) -> int:
    """清理指定用户在聊天会话内的全部终端，并返回处理数量。"""

    terminal_sessions = await terminal_session_crud.list_by_chat_session(
        db,
        session_id=session_id,
        uid=uid,
    )
    failure_reason = t(ERR_TERMINAL_SESSION_DELETED)
    for terminal_session in terminal_sessions:
        await cleanup_terminal_session(
            db,
            terminal_session=terminal_session,
            failure_reason=failure_reason,
        )

    return len(terminal_sessions)


async def stop_terminal_sessions(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    terminal_sessions: list[TerminalSession],
    failure_reason: str,
) -> list[int]:
    """核对归属后停止指定终端并清理关联数据，返回待同步的审计记录标识。"""

    if not terminal_sessions:
        return []

    for terminal_session in terminal_sessions:
        if terminal_session.uid != uid or terminal_session.session_id != session_id:
            error = f"terminal session snapshot is outside requested scope: {terminal_session.terminal_session_id}"
            logger.error(
                "Terminal session snapshot scope mismatch",
                extra={
                    "terminal_session_id": terminal_session.terminal_session_id,
                    "session_id": session_id,
                    "uid": uid,
                    "snapshot_session_id": terminal_session.session_id,
                    "snapshot_uid": terminal_session.uid,
                },
            )
            raise ServerException(message=ERR_TERMINAL_COMMAND_FAILED, error=error)

    cleaned_terminal_sessions: list[TerminalSession] = []
    for terminal_session in terminal_sessions:
        latest_terminal_session = await terminal_session_crud.get(
            db,
            terminal_session.terminal_session_id,
        )
        if latest_terminal_session is not None and latest_terminal_session.status is TerminalSessionStatus.STARTING and latest_terminal_session.locked_by is not None:
            latest_terminal_session = await terminal_session_crud.lock_session(
                db,
                latest_terminal_session.terminal_session_id,
                worker_id=latest_terminal_session.locked_by,
            )
        await db.commit()
        if latest_terminal_session is None:
            continue

        await _cleanup_terminal_session_process(
            latest_terminal_session,
            session_id=session_id,
            uid=uid,
            skip_unidentified_starting=True,
        )
        cleaned_terminal_sessions.append(latest_terminal_session)

    audit_record_ids: list[int] = []
    for terminal_session in cleaned_terminal_sessions:
        audit_record_id = await cleanup_terminal_session(
            db,
            terminal_session=terminal_session,
            failure_reason=failure_reason,
            process_closed=True,
        )
        if audit_record_id is not None:
            audit_record_ids.append(audit_record_id)

    return audit_record_ids
