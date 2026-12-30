"""
将主会话可召回消息整理为检索片段，维护分词缓存和工作检索窗口，并按当前配置及保留窗口更新聊天语料。
"""

import asyncio
from functools import partial

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.retrieval import run_search_cache_operation, search_token_crud
from app.core.crud.session.message import message_crud
from app.core.retrieval.schemas import RetrievalChunk
from app.core.retrieval.token_cache import build_token_payloads
from app.core.utils.context_messages import message_token_text
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.models.message import Message, MessageRole, MessageType
from app.models.profile import ProfileConfig


def build_chat_history_chunks(raw_messages: list[Message]) -> list[RetrievalChunk]:
    """筛选主会话用户与助手的正文、引用及附件路径，提取可检索内容并按消息标识倒序生成片段。"""
    recallable_messages = []
    raw_messages_by_id = {}
    for message in raw_messages:
        if message.id is None or message.work_id is not None or message.type != MessageType.TEXT or message.role not in (MessageRole.USER, MessageRole.ASSISTANT):
            continue
        recallable_messages.append(message)
        raw_messages_by_id[message.id] = message

    chunks = []
    for internal_message in parse_db_messages_to_internal(recallable_messages):
        if internal_message.id is None:
            continue
        try:
            content_parts = [message_token_text(internal_message)]
            content_parts.extend(internal_message.attachments or [])
            content = "\n".join(content_parts).strip()
        except Exception:
            continue
        if not content:
            continue
        raw_message = raw_messages_by_id.get(internal_message.id)
        if raw_message is None:
            continue
        role = internal_message.role.value if hasattr(internal_message.role, "value") else str(internal_message.role)
        chunks.append(
            RetrievalChunk(
                id=str(internal_message.id),
                content=content,
                metadata={
                    "message_id": internal_message.id,
                    "role": role,
                    "created_at": raw_message.created_at,
                    "session_id": raw_message.session_id,
                },
            )
        )

    chunks.sort(key=lambda chunk: int(chunk.id), reverse=True)
    return chunks


async def load_chat_token_corpus(
    db: AsyncSession,
    *,
    uid: str,
    raw_messages: list[Message],
    chunks: list[RetrievalChunk],
    retry_on_busy: bool = False,
) -> list[list[str]]:
    """加载聊天 Token 语料，按策略将写冲突交给独立事务调用方。"""
    corpus = await run_search_cache_operation(
        db,
        partial(_load_chat_token_corpus, db, uid=uid, raw_messages=raw_messages, chunks=chunks),
        fallback=None,
        retry_on_busy=retry_on_busy,
    )
    if corpus is None:
        corpus, _ = await asyncio.to_thread(build_token_payloads, chunks, {})
    return corpus


async def _load_chat_token_corpus(
    db: AsyncSession,
    *,
    uid: str,
    raw_messages: list[Message],
    chunks: list[RetrievalChunk],
) -> list[list[str]]:
    """按内容快照复用或生成分词语料，并将更新项写入聊天缓存。"""
    message_snapshots = {}
    for message in raw_messages:
        if message.id is None:
            continue
        message_snapshots[str(message.id)] = message.model_copy(deep=True)

    message_ids = [int(chunk.id) for chunk in chunks]
    cached_tokens = await search_token_crud.get_chat_tokens(db, uid=uid, message_ids=message_ids)
    cached_by_message_id = {str(message_id): token for message_id, token in cached_tokens.items()}
    corpus, entries = await asyncio.to_thread(build_token_payloads, chunks, cached_by_message_id)

    for entry in entries:
        message = message_snapshots.get(entry["item_id"])
        if message is None:
            continue
        await search_token_crud.put_chat_token(
            db,
            message=message,
            content_hash=entry["content_hash"],
            tokenizer_version=entry["tokenizer_version"],
            tokens=entry["tokens"],
        )

    return corpus


async def refresh_chat_history_cache(
    db: AsyncSession,
    *,
    uid: str,
    extra_window: tuple[int | None, int] | None = None,
    strict: bool = False,
    retry_on_busy: bool = False,
) -> bool:
    """刷新聊天历史缓存，按策略将写冲突交给独立事务调用方。"""
    return await run_search_cache_operation(
        db,
        partial(_refresh_chat_history_cache, db, uid=uid, extra_window=extra_window),
        fallback=False,
        strict=strict,
        retry_on_busy=retry_on_busy,
    )


async def _refresh_chat_history_cache(
    db: AsyncSession,
    *,
    uid: str,
    extra_window: tuple[int | None, int] | None = None,
) -> bool:
    """根据记忆配置和活动检索窗口刷新语料，清理窗口外缓存。"""
    profiles = await search_token_crud.list_chat_profiles(db, uid=uid)
    max_candidate_k = 0
    for profile_configs in profiles:
        profile_config = ProfileConfig.model_validate(profile_configs or {})
        if profile_config.memory.enabled and profile_config.memory.chat_history.candidate_k > max_candidate_k:
            max_candidate_k = profile_config.memory.chat_history.candidate_k

    windows = await search_token_crud.get_chat_windows(db, uid=uid)
    window_specs: list[tuple[int | None, int]] = []
    seen_window_specs: set[tuple[int | None, int]] = set()
    if max_candidate_k > 0:
        base_window = (None, max_candidate_k)
        window_specs.append(base_window)
        seen_window_specs.add(base_window)
    for window in windows:
        window_spec = (window.before_message_id, window.candidate_k)
        if window_spec not in seen_window_specs:
            window_specs.append(window_spec)
            seen_window_specs.add(window_spec)
    if extra_window is not None and extra_window not in seen_window_specs:
        window_specs.append(extra_window)
        seen_window_specs.add(extra_window)

    raw_messages_by_id = {}
    candidate_message_ids: set[int] = set()
    for before_message_id, candidate_k in window_specs:
        page = await message_crud.list_recallable_chat_page(
            db,
            uid=uid,
            before_message_id=before_message_id,
            limit=candidate_k,
        )
        for message in page:
            if message.id is None:
                continue
            candidate_message_ids.add(message.id)
            raw_messages_by_id[message.id] = message

    raw_messages = list(raw_messages_by_id.values())
    chunks = build_chat_history_chunks(raw_messages)
    valid_message_ids = {int(chunk.id) for chunk in chunks}
    invalid_message_ids = candidate_message_ids - valid_message_ids

    await _load_chat_token_corpus(db, uid=uid, raw_messages=raw_messages, chunks=chunks)
    await search_token_crud.delete_chat_tokens(db, uid=uid, message_ids=list(invalid_message_ids))
    await search_token_crud.prune_chat_tokens(db, uid=uid, keep_ids=candidate_message_ids)
    return True


async def register_chat_search_window(
    db: AsyncSession,
    *,
    uid: str,
    work_id: int | None,
    before_message_id: int | None,
    candidate_k: int,
    retry_on_busy: bool = False,
) -> None:
    """登记聊天检索窗口，按策略将写冲突交给独立事务调用方。"""
    if isinstance(work_id, int) and not isinstance(work_id, bool) and work_id > 0:
        await run_search_cache_operation(
            db,
            partial(
                search_token_crud.put_chat_window,
                db,
                uid=uid,
                work_id=work_id,
                before_message_id=before_message_id,
                candidate_k=candidate_k,
            ),
            fallback=None,
            retry_on_busy=retry_on_busy,
        )


async def merge_chat_search_windows(
    db: AsyncSession,
    *,
    uid: str,
    work_id: int,
    source_work_ids: list[int],
    before_message_id: int,
) -> None:
    """通过缓存事务协调合并来源工作检索窗口。"""
    await run_search_cache_operation(
        db,
        partial(
            _merge_chat_search_windows,
            db,
            uid=uid,
            work_id=work_id,
            source_work_ids=source_work_ids,
            before_message_id=before_message_id,
        ),
        fallback=None,
    )


async def _merge_chat_search_windows(
    db: AsyncSession,
    *,
    uid: str,
    work_id: int,
    source_work_ids: list[int],
    before_message_id: int,
) -> None:
    """合并工作窗口后刷新对应用户的聊天语料缓存。"""
    await search_token_crud.merge_chat_windows(
        db,
        uid=uid,
        work_id=work_id,
        source_work_ids=source_work_ids,
        before_message_id=before_message_id,
    )
    await _refresh_chat_history_cache(db, uid=uid)
