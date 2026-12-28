"""
协调向量集合变更与检索分词缓存，维护集合版本、缓存写入和删除收尾，并复用调用方事务或独立数据库会话。
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from functools import partial
from typing import Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import ERR_VALUE_MUST_BE_POSITIVE, ERR_VECTOR_ITEM_LENGTH_MISMATCH
from app.core.crud.retrieval import run_search_cache_operation, search_token_crud
from app.core.i18n import t
from app.core.log import get_logger
from app.core.retrieval.schemas import RetrievalChunk
from app.core.retrieval.token_cache import build_token_payloads
from app.models.retrieval import CollectionSearchToken
from app.providers import vector as vector_backend
from app.providers.database.client import AsyncSessionLocal

logger = get_logger(__name__)


@asynccontextmanager
async def _cache_session(db: AsyncSession | None) -> AsyncIterator[AsyncSession]:
    """提供调用方数据库会话或自动提交的独立缓存会话。"""
    if db is not None:
        yield db
        return

    async with AsyncSessionLocal.begin() as session:
        yield session


async def _run_collection_cache_operation[T](
    operation: Callable[[AsyncSession], Awaitable[T]],
    *,
    collection_name: str,
    stage: str,
    db: AsyncSession | None,
    fallback: T,
) -> T:
    """按会话归属执行集合缓存操作并返回业务结果或约定替代值。"""
    if db is not None:
        return await run_search_cache_operation(db, partial(operation, db), fallback=fallback)

    try:
        async with _cache_session(None) as session:
            return await operation(session)
    except SQLAlchemyError as exc:
        logger.bind(collection_name=collection_name, stage=stage, exception_type=type(exc).__name__).warning("Collection search token cache database operation failed")
        return fallback


async def _advance_collection_cache(session: AsyncSession, collection_name: str, *, deleted: bool | None = None) -> int:
    """读取当前删除状态并推进集合缓存版本。"""
    if deleted is None:
        state = await search_token_crud.get_collection_state(session, collection_name=collection_name)
        deleted = state.deleted
    return await search_token_crud.advance_collection(session, collection_name=collection_name, deleted=deleted)


def _validate_item_lengths(
    item_ids: Sequence[str],
    documents: Sequence[str],
    embeddings: Sequence[Sequence[float]],
    metadatas: Sequence[dict[str, Any]],
) -> int:
    """校验条目标识、正文、嵌入及元数据数量一致并返回条目数。"""
    lengths = {len(item_ids), len(documents), len(embeddings), len(metadatas)}
    if len(lengths) != 1:
        raise ValueError(t(ERR_VECTOR_ITEM_LENGTH_MISMATCH))
    return len(item_ids)


def _validate_batch_size(batch_size: int) -> None:
    """校验集合变更批次数量为正值。"""
    if batch_size <= 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="batch_size"))


async def collection_cache_generation(collection_name: str, *, db: AsyncSession | None = None) -> int | None:
    """返回当前有效集合缓存版本或集合已删除标记。"""
    async with _cache_session(db) as session:
        state = await search_token_crud.get_collection_state(session, collection_name=collection_name)
        if state.deleted:
            return None
        return state.generation


async def load_collection_token_corpus(
    collection_name: str,
    chunks: list[RetrievalChunk],
    *,
    generation: int | None,
    db: AsyncSession | None = None,
) -> list[list[str]]:
    """复用或生成集合分词语料，并在版本匹配时保存更新项。"""
    async with _cache_session(db) as session:
        cached = await search_token_crud.get_collection_tokens(
            session,
            collection_name=collection_name,
            item_ids=[chunk.id for chunk in chunks],
        )
        corpus, entries = await asyncio.to_thread(build_token_payloads, chunks, cached)
        locked = False
        if entries and generation is not None:
            locked = await search_token_crud.lock_collection_generation(
                session,
                collection_name=collection_name,
                generation=generation,
            )
        if locked:
            await search_token_crud.put_collection_tokens(session, collection_name=collection_name, entries=entries)
        return corpus


async def reconcile_collection_token_cache(db: AsyncSession, *, collection_name: str, chunks: list[RetrievalChunk], deleted: bool = False) -> None:
    """Reconcile against the complete verified source chunks in the caller's transaction."""
    await search_token_crud.advance_collection(db, collection_name=collection_name, deleted=deleted)
    if deleted:
        await search_token_crud.delete_collection_tokens(db, collection_name=collection_name)
        return

    cached = await search_token_crud.get_collection_tokens(db, collection_name=collection_name, item_ids=[chunk.id for chunk in chunks])
    _, entries = await asyncio.to_thread(build_token_payloads, chunks, cached)
    if entries:
        await search_token_crud.put_collection_tokens(db, collection_name=collection_name, entries=entries)
    await search_token_crud.delete_collection_tokens(db, collection_name=collection_name, keep_ids={chunk.id for chunk in chunks})


async def async_upsert_collection_items(
    collection_name: str,
    item_ids: Sequence[str],
    documents: Sequence[str],
    embeddings: Sequence[Sequence[float]],
    metadatas: Sequence[dict[str, Any]],
    batch_size: int = 100,
    *,
    db: AsyncSession | None = None,
) -> int:
    """批量写入向量条目并同步分词缓存版本和更新数据。"""
    item_count = _validate_item_lengths(item_ids, documents, embeddings, metadatas)
    _validate_batch_size(batch_size)
    if not item_count:
        return 0

    item_id_list = list(item_ids)
    chunks = [RetrievalChunk(id=item_id, content=document) for item_id, document in zip(item_id_list, documents)]

    async def _prepare(session: AsyncSession) -> tuple[dict[str, CollectionSearchToken], int]:
        """读取现有分词缓存并推进集合写入版本。"""
        cached = await search_token_crud.get_collection_tokens(
            session,
            collection_name=collection_name,
            item_ids=item_id_list,
        )
        generation = await search_token_crud.advance_collection(session, collection_name=collection_name, deleted=False)
        return cached, generation

    cached, generation = await _run_collection_cache_operation(
        _prepare,
        collection_name=collection_name,
        stage="prepare_upsert",
        db=db,
        fallback=({}, None),
    )
    succeeded = False
    entries = []
    try:
        _, entries = await asyncio.to_thread(build_token_payloads, chunks, cached)
        item_count = await vector_backend.async_upsert_collection_items(
            collection_name,
            item_ids,
            documents,
            embeddings,
            metadatas,
            batch_size,
        )
        succeeded = True
        return item_count
    finally:

        async def _finish(session: AsyncSession) -> None:
            """核对写入版本和完成状态后保存或清理对应分词缓存。"""
            if generation is None:
                await _advance_collection_cache(session, collection_name)
                await search_token_crud.delete_collection_tokens(session, collection_name=collection_name, ids=item_id_list)
                return

            finished = await search_token_crud.finish_collection_change(
                session,
                collection_name=collection_name,
                expected_generation=generation,
            )
            if succeeded and finished and entries:
                await search_token_crud.put_collection_tokens(session, collection_name=collection_name, entries=entries)

        await _run_collection_cache_operation(
            _finish,
            collection_name=collection_name,
            stage="finish_upsert",
            db=db,
            fallback=None,
        )


async def _prepare_collection_deletion(
    collection_name: str,
    db: AsyncSession | None,
    *,
    deleted: bool | None = None,
    ids: list[str] | None = None,
    keep_ids: set[str] | None = None,
) -> int | None:
    """推进删除准备版本并清理目标范围的分词缓存。"""

    async def _prepare(session: AsyncSession) -> int:
        """在缓存事务中推进集合版本并清理待删除条目缓存。"""
        generation = await _advance_collection_cache(session, collection_name, deleted=deleted)
        await search_token_crud.delete_collection_tokens(session, collection_name=collection_name, ids=ids, keep_ids=keep_ids)
        return generation

    return await _run_collection_cache_operation(
        _prepare,
        collection_name=collection_name,
        stage="prepare_delete",
        db=db,
        fallback=None,
    )


async def _finish_collection_change(
    collection_name: str,
    generation: int | None,
    db: AsyncSession | None,
    *,
    deleted: bool | None = None,
    ids: list[str] | None = None,
    keep_ids: set[str] | None = None,
) -> None:
    """完成集合变更版本核对并清理目标范围缓存。"""

    async def _finish(session: AsyncSession) -> None:
        """在缓存事务中结束集合变更并应用缓存清理范围。"""
        if generation is None:
            await _advance_collection_cache(session, collection_name, deleted=deleted)
        if generation is not None:
            await search_token_crud.finish_collection_change(
                session,
                collection_name=collection_name,
                expected_generation=generation,
            )
        await search_token_crud.delete_collection_tokens(
            session,
            collection_name=collection_name,
            ids=ids,
            keep_ids=keep_ids,
        )

    await _run_collection_cache_operation(
        _finish,
        collection_name=collection_name,
        stage="finish_delete",
        db=db,
        fallback=None,
    )


async def async_delete_collection(collection_name: str, *, db: AsyncSession | None = None) -> None:
    """删除向量集合并协调缓存删除状态与收尾。"""
    generation = await _prepare_collection_deletion(collection_name, db, deleted=True)
    try:
        await vector_backend.async_delete_collection(collection_name)
    finally:
        await _finish_collection_change(collection_name, generation, db, deleted=True)


async def async_delete_collection_if_exists(collection_name: str, *, db: AsyncSession | None = None) -> bool:
    """按集合存在状态执行删除、完成缓存收尾并返回处理结果。"""
    generation = await _prepare_collection_deletion(collection_name, db, deleted=True)
    try:
        return await vector_backend.async_delete_collection_if_exists(collection_name)
    finally:
        await _finish_collection_change(collection_name, generation, db, deleted=True)


async def async_delete_collection_items(
    collection_name: str,
    ids: Sequence[str],
    batch_size: int = 100,
    *,
    db: AsyncSession | None = None,
) -> int:
    """按标识分批删除向量条目并同步清理缓存。"""
    _validate_batch_size(batch_size)
    item_ids = list(ids)
    if not item_ids:
        return 0

    generation = await _prepare_collection_deletion(collection_name, db, ids=item_ids)
    try:
        return await vector_backend.async_delete_collection_items(collection_name, item_ids, batch_size)
    finally:
        await _finish_collection_change(collection_name, generation, db, ids=item_ids)


async def async_delete_orphan_items(
    collection_name: str,
    valid_item_ids: set[str],
    batch_size: int = 100,
    *,
    db: AsyncSession | None = None,
) -> int:
    """保留有效条目标识对应数据并清理其余向量及分词缓存。"""
    _validate_batch_size(batch_size)

    generation = await _prepare_collection_deletion(collection_name, db, keep_ids=valid_item_ids)
    try:
        return await vector_backend.async_delete_orphan_items(collection_name, valid_item_ids, batch_size)
    finally:
        await _finish_collection_change(collection_name, generation, db, keep_ids=valid_item_ids)
