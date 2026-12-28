"""
协调会话删除中的终端资源、回复工作、确认记录、任务和消息清理，并按需更新聊天检索缓存。
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import ERR_SESSION_DELETE_FAILED
from app.core.crud.audit.audit import audit_crud
from app.core.crud.message_platform.outbox import message_platform_outbox_crud
from app.core.crud.session.event import session_event_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.session import session_crud
from app.core.crud.session.todo import session_todo_crud
from app.core.crud.task.background import background_task_crud
from app.core.crud.task.scheduled import scheduled_task_crud
from app.core.crud.terminal.session import terminal_session_crud
from app.core.exceptions import ServerException
from app.core.message_platforms.notifier import send_session_completion_once
from app.core.retrieval.chat_cache import refresh_chat_history_cache
from app.core.terminal.manager import cleanup_terminal_sessions_by_chat_session


async def delete_session_data(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str | None,
    is_admin: bool,
    refresh_search_cache: bool = True,
) -> bool:
    """核对会话访问范围，清理关联资源和数据、尝试发送回复结束提示，并返回删除结果。"""
    session = await session_crud.get_by_session_id(db, session_id)
    if session is None or (not is_admin and session.uid != uid):
        return False

    if await terminal_session_crud.lock_chat_session(db, uid=session.uid, session_id=session_id) is None:
        return False

    for attempt in range(2):
        try:
            async with db.begin_nested():
                await cleanup_terminal_sessions_by_chat_session(
                    db,
                    session_id=session_id,
                    uid=session.uid,
                )
            break
        except Exception as exc:
            if attempt == 1:
                await db.rollback()
                raise ServerException(message=ERR_SESSION_DELETE_FAILED) from exc

    await session_reply_work_item_crud.cancel_session(
        db,
        session_id=session_id,
        uid=session.uid,
        commit=False,
    )
    await background_task_crud.cleanup_by_session(
        db,
        session_id=session_id,
        is_admin=True,
        commit=False,
    )
    await audit_crud.cancel_confirmation_by_session(
        db,
        uid=session.uid,
        session_id=session_id,
        error_reason="会话已删除，待确认审计已取消",
        commit=False,
    )
    await send_session_completion_once(session.uid, session_id, session.source, db=db)
    await session_reply_work_item_crud.delete_by_session(
        db,
        session_id=session_id,
        is_admin=True,
        commit=False,
    )
    await session_event_crud.delete_by_session(
        db,
        session_id=session_id,
        is_admin=True,
        commit=False,
    )
    await message_platform_outbox_crud.delete_by_session(
        db,
        session_id=session_id,
        is_admin=True,
        commit=False,
    )
    await scheduled_task_crud.delete_by_session(
        db,
        session_id=session_id,
        is_admin=True,
        commit=False,
    )
    await session_todo_crud.delete_by_session(
        db,
        session_id=session_id,
        is_admin=True,
        commit=False,
    )
    await message_crud.remove_session(
        db,
        session_id=session_id,
        is_admin=True,
        commit=False,
    )
    await session_crud.delete_by_session(
        db,
        session_id=session_id,
        is_admin=True,
        commit=False,
    )
    if refresh_search_cache:
        await refresh_chat_history_cache(db, uid=session.uid)
    return True
