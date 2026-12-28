"""
协调聊天消息创建、保存和独立工作消息归入主会话，按消息类型同步检索缓存并按调用设置提交事务。
"""

from functools import partial
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.retrieval import run_search_cache_operation, search_token_crud
from app.core.crud.session.message import message_crud
from app.core.retrieval.chat_cache import refresh_chat_history_cache
from app.models.message import Message, MessageCreate, MessageRole, MessageType


async def _refresh_message_cache(db: AsyncSession, message: Message) -> None:
    """按主会话消息类型刷新聊天语料或清理对应分词缓存。"""
    if message.work_id is not None or message.role not in (MessageRole.USER, MessageRole.ASSISTANT):
        return
    if message.type == MessageType.TEXT:
        await refresh_chat_history_cache(db, uid=message.uid)
        return
    if message.type == MessageType.AUDIT_DECISION and message.id is not None:
        await run_search_cache_operation(
            db,
            partial(search_token_crud.delete_chat_tokens, db, uid=message.uid, message_ids=[message.id]),
            fallback=None,
        )


async def _create_chat_message_record(
    db: AsyncSession,
    *,
    obj_in: MessageCreate | dict[str, Any],
    dedupe_key: str | None,
) -> Message:
    """按重复保存识别键创建或复用消息记录，由上层协调提交。"""
    if dedupe_key is None:
        return await message_crud.create(db, obj_in=obj_in, commit=False)
    return await message_crud.create_idempotent(db, obj_in=obj_in, dedupe_key=dedupe_key, commit=False)


async def persist_chat_message(
    db: AsyncSession,
    *,
    message: Message,
    commit: bool = True,
    update_session_activity: bool = True,
    refresh_cache: bool = True,
) -> Message:
    """保存消息变更，按设置同步会话活动和缓存并提交。"""
    await message_crud.persist(db, message=message, commit=False, update_session_activity=update_session_activity)
    if refresh_cache:
        await _refresh_message_cache(db, message)
    if commit:
        await db.commit()
        await db.refresh(message)
    return message


async def create_chat_message(
    db: AsyncSession,
    *,
    obj_in: MessageCreate | dict[str, Any],
    dedupe_key: str | None = None,
    commit: bool = True,
) -> Message:
    """创建或复用消息、维护检索缓存并按设置提交。"""
    message = await _create_chat_message_record(db, obj_in=obj_in, dedupe_key=dedupe_key)
    await _refresh_message_cache(db, message)
    if commit:
        await db.commit()
        await db.refresh(message)
    return message


async def promote_chat_message(
    db: AsyncSession,
    *,
    message_id: int,
    work_id: int,
    commit: bool = True,
) -> bool:
    """将指定工作消息归入主会话，更新检索缓存并返回处理结果。"""
    promoted = await message_crud.promote_work_message_to_session(db, message_id=message_id, work_id=work_id, commit=False)
    if not promoted:
        return False
    message = await message_crud.get(db, id=message_id)
    if message is not None:
        await _refresh_message_cache(db, message)
    if commit:
        await db.commit()
    return True
