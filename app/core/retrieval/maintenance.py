"""
分批维护用户聊天和向量集合的检索分词缓存，按数据版本推进扫描，并协调数据库繁忙重试与停止信号。
"""

import asyncio
import sqlite3

from sqlalchemy.exc import SQLAlchemyError

from app.core.constants import (
    SPARSE_SEARCH_CACHE_ACCOUNT_RETRY_ATTEMPTS,
    SPARSE_SEARCH_CACHE_ACCOUNT_RETRY_DELAY_SECONDS,
    SPARSE_SEARCH_CACHE_BATCH_SIZE,
    SPARSE_SEARCH_CACHE_RETRY_DELAY_SECONDS,
)
from app.core.crud.retrieval import search_token_crud
from app.core.log import get_logger
from app.core.retrieval.chat_cache import refresh_chat_history_cache
from app.core.retrieval.collection_index import collection_cache_generation, load_collection_token_corpus
from app.core.retrieval.hybrid import parse_chroma_collection_items
from app.providers import vector as vector_backend
from app.providers.database.client import AsyncSessionLocal

logger = get_logger(__name__)


async def _rebuild_account(uid: str, *, session_factory) -> None:
    """在独立会话刷新指定用户聊天分词缓存并提交。"""
    async with session_factory() as db:
        await refresh_chat_history_cache(db, uid=uid, strict=True)
        await db.commit()


async def _rebuild_account_with_retry(uid: str, stop_event: asyncio.Event, *, session_factory) -> None:
    """根据数据库繁忙状态和停止信号协调用户缓存重建尝试。"""
    retry_count = 0
    while True:
        try:
            await _rebuild_account(uid, session_factory=session_factory)
            return
        except SQLAlchemyError as exc:
            database_error = getattr(exc, "orig", exc)
            sqlite_errorcode = getattr(database_error, "sqlite_errorcode", None)
            if not isinstance(sqlite_errorcode, int) or (sqlite_errorcode & 0xFF) != sqlite3.SQLITE_BUSY:
                raise
            if retry_count >= SPARSE_SEARCH_CACHE_ACCOUNT_RETRY_ATTEMPTS:
                raise
            retry_count += 1
            try:
                await asyncio.wait_for(
                    stop_event.wait(),
                    timeout=SPARSE_SEARCH_CACHE_ACCOUNT_RETRY_DELAY_SECONDS,
                )
            except TimeoutError:
                pass
            if stop_event.is_set():
                return


async def _rebuild_collection(
    collection_name: str,
    stop_event: asyncio.Event,
    *,
    session_factory,
) -> bool:
    """分页补齐集合分词缓存，按集合版本变化重扫并返回本轮处理结果。"""
    offset = 0
    scan_generation: int | None = None
    while True:
        if stop_event.is_set():
            return True
        try:
            async with session_factory() as db:
                generation = await collection_cache_generation(collection_name, db=db)
                await db.commit()

            if generation is None:
                return True
            if generation != scan_generation:
                offset = 0
                scan_generation = generation

            page = await vector_backend.async_get_collection_items(
                collection_name,
                offset=offset,
                limit=SPARSE_SEARCH_CACHE_BATCH_SIZE,
                include=["documents", "metadatas"],
            )
            if stop_event.is_set():
                return True

            item_ids = page.get("ids") or []
            chunks = parse_chroma_collection_items(page)
            async with session_factory() as db:
                await load_collection_token_corpus(collection_name, chunks, generation=generation, db=db)
                if stop_event.is_set():
                    return True
                await db.commit()

            async with session_factory() as db:
                after_generation = await collection_cache_generation(collection_name, db=db)
                await db.commit()
        except Exception as exc:
            if vector_backend.is_collection_not_found_error(exc):
                return True
            logger.bind(collection_name=collection_name, exception_type=type(exc).__name__).warning("Failed to rebuild collection search token cache")
            return False

        if after_generation is None:
            return True
        if after_generation != generation:
            offset = 0
            scan_generation = after_generation
            continue

        item_count = len(item_ids)
        offset += item_count
        if item_count < SPARSE_SEARCH_CACHE_BATCH_SIZE:
            return True


async def _rebuild_search_token_cache_pass(
    stop_event: asyncio.Event,
    *,
    session_factory=AsyncSessionLocal,
) -> bool:
    """分批遍历用户与来源集合，完成一次检索缓存维护并汇总处理结果。"""
    pass_succeeded = True
    after_uid = None
    while True:
        if stop_event.is_set():
            return True
        try:
            async with session_factory() as db:
                account_uids = await search_token_crud.list_account_uids(
                    db,
                    after_uid=after_uid,
                    limit=SPARSE_SEARCH_CACHE_BATCH_SIZE,
                )
        except Exception as exc:
            logger.bind(exception_type=type(exc).__name__).warning("Failed to list accounts for search token cache rebuild")
            pass_succeeded = False
            break
        if not account_uids:
            break

        for uid in account_uids:
            if stop_event.is_set():
                return True
            try:
                await _rebuild_account_with_retry(uid, stop_event, session_factory=session_factory)
            except Exception as exc:
                database_error = getattr(exc, "orig", exc)
                logger.bind(
                    uid=uid,
                    exception_type=type(exc).__name__,
                    database_error_message=str(database_error),
                    sqlite_errorcode=getattr(database_error, "sqlite_errorcode", None),
                    sqlite_errorname=getattr(database_error, "sqlite_errorname", None),
                ).warning("Failed to rebuild account chat history search token cache")
                pass_succeeded = False
            if stop_event.is_set():
                return True
        after_uid = account_uids[-1]

    after_collection = None
    while True:
        if stop_event.is_set():
            return True
        try:
            async with session_factory() as db:
                collection_names = await search_token_crud.list_source_collections(
                    db,
                    after_collection=after_collection,
                    limit=SPARSE_SEARCH_CACHE_BATCH_SIZE,
                )
        except Exception as exc:
            logger.bind(exception_type=type(exc).__name__).warning("Failed to list collections for search token cache rebuild")
            return False
        if not collection_names:
            return pass_succeeded

        for collection_name in collection_names:
            if stop_event.is_set():
                return True
            collection_succeeded = await _rebuild_collection(collection_name, stop_event, session_factory=session_factory)
            if not collection_succeeded:
                pass_succeeded = False
        after_collection = collection_names[-1]


async def rebuild_search_token_cache(
    stop_event: asyncio.Event,
    *,
    session_factory=AsyncSessionLocal,
) -> None:
    """执行缓存维护轮次，按处理结果和停止信号安排后续尝试。"""
    while True:
        if stop_event.is_set():
            return
        pass_succeeded = await _rebuild_search_token_cache_pass(stop_event, session_factory=session_factory)
        if pass_succeeded or stop_event.is_set():
            return
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=SPARSE_SEARCH_CACHE_RETRY_DELAY_SECONDS)
        except TimeoutError:
            continue
        return
