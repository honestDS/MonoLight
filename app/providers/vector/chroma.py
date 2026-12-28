"""
本文件封装 Chroma 持久化客户端，提供同步/异步集合访问、批量读写及校验清理。
异步接口在线程中执行同步操作，并在取消时等待线程收尾；向量生成与有效数据范围由上层领域决定。
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Any

from app.core.constants import (
    ERR_VALUE_MUST_BE_NON_NEGATIVE,
    ERR_VALUE_MUST_BE_POSITIVE,
    ERR_VECTOR_ITEM_LENGTH_MISMATCH,
)
from app.core.i18n import t
from app.core.paths import CHROMA_DB_PATH

chroma_client = None
ChromaNotFoundError = None
_chroma_client_lock = Lock()


async def _to_thread_and_wait(func, /, *args, **kwargs):
    # 在线程执行同步操作，取消时等待线程结束后再传回取消。
    thread_task = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
    try:
        return await asyncio.shield(thread_task)
    except asyncio.CancelledError:
        while True:
            try:
                await asyncio.shield(thread_task)
            except asyncio.CancelledError:
                continue
            except BaseException:
                break
            else:
                break
        raise


@dataclass(frozen=True, slots=True)
class CollectionValidationResult:
    exists: bool
    valid: bool
    count: int | None = None
    metadata: dict[str, Any] | None = None
    sample_dimension: int | None = None
    errors: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        # 转换集合校验结果为字典，并将错误转为列表。
        return {
            "exists": self.exists,
            "valid": self.valid,
            "count": self.count,
            "metadata": self.metadata,
            "sample_dimension": self.sample_dimension,
            "errors": list(self.errors),
        }


def get_chroma_client():
    # 在锁保护下按需创建并复用本地持久化客户端。
    global chroma_client
    if chroma_client is not None:
        return chroma_client
    with _chroma_client_lock:
        if chroma_client is None:
            import chromadb
            from chromadb.config import Settings

            from app.core.paths import ensure_data_dirs

            ensure_data_dirs()
            chroma_client = chromadb.PersistentClient(
                path=str(CHROMA_DB_PATH),
                settings=Settings(anonymized_telemetry=False),
            )
        return chroma_client


def is_collection_not_found_error(exc: BaseException) -> bool:
    # 判断异常是否表示集合不存在。
    error_type = ChromaNotFoundError
    if error_type is None:
        from chromadb.errors import NotFoundError

        error_type = NotFoundError
    return isinstance(exc, error_type)


def _collection_metadata(metadata: dict[str, Any] | None = None, distance: str | None = None) -> dict[str, Any] | None:
    # 复制集合元数据，并按需设置距离度量。
    if metadata is None and distance is None:
        return None
    normalized = dict(metadata or {})
    if distance is not None:
        normalized["hnsw:space"] = distance
    return normalized


def create_collection(collection_name: str, metadata: dict[str, Any] | None = None, distance: str | None = None):
    # 创建指定元数据与距离的集合。
    collection_metadata = _collection_metadata(metadata, distance)
    client = get_chroma_client()
    if collection_metadata is None:
        return client.create_collection(name=collection_name)
    return client.create_collection(name=collection_name, metadata=collection_metadata)


def get_or_create_collection(collection_name: str, metadata: dict[str, Any] | None = None, distance: str | None = None):
    # 获取已有集合或按指定配置创建集合。
    collection_metadata = _collection_metadata(metadata, distance)
    client = get_chroma_client()
    if collection_metadata is None:
        return client.get_or_create_collection(name=collection_name)
    return client.get_or_create_collection(name=collection_name, metadata=collection_metadata)


def get_collection(collection_name: str):
    # 按名称取得集合。
    return get_chroma_client().get_collection(name=collection_name)


def delete_collection(collection_name: str):
    # 删除指定集合。
    get_chroma_client().delete_collection(name=collection_name)


def delete_collection_items(collection_name: str, ids: list[str]):
    # 删除指定条目，空列表直接返回。
    if not ids:
        return
    collection = get_collection(collection_name)
    collection.delete(ids=ids)


def get_collection_items(collection_name: str, include: list[str] | None = None):
    # 读取集合条目及指定附加字段。
    collection = get_collection(collection_name)
    return collection.get(include=include or ["documents", "metadatas"])


def _validate_item_lengths(item_ids: Sequence[str], documents: Sequence[str], embeddings: Sequence[Sequence[float]], metadatas: Sequence[dict[str, Any]]) -> int:
    # 校验标识、文档、向量与元数据数量一致，并返回条目数。
    lengths = {len(item_ids), len(documents), len(embeddings), len(metadatas)}
    if len(lengths) != 1:
        raise ValueError(t(ERR_VECTOR_ITEM_LENGTH_MISMATCH))
    return len(item_ids)


def _upsert_collection_items_sync(
    collection_name: str,
    item_ids: Sequence[str],
    documents: Sequence[str],
    embeddings: Sequence[Sequence[float]],
    metadatas: Sequence[dict[str, Any]],
    batch_size: int,
) -> int:
    # 校验批量参数并分批写入或更新向量条目。
    item_count = _validate_item_lengths(item_ids, documents, embeddings, metadatas)
    if not item_count:
        return 0
    if batch_size <= 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="batch_size"))

    collection = get_collection(collection_name)
    for start in range(0, item_count, batch_size):
        end = start + batch_size
        collection.upsert(
            ids=list(item_ids[start:end]),
            documents=list(documents[start:end]),
            embeddings=[list(embedding) for embedding in embeddings[start:end]],
            metadatas=list(metadatas[start:end]),
        )
    return item_count


async def async_create_collection(collection_name: str, metadata: dict[str, Any] | None = None, distance: str | None = None):
    # 在线程创建集合。
    return await _to_thread_and_wait(create_collection, collection_name, metadata, distance)


async def async_get_or_create_collection(collection_name: str, metadata: dict[str, Any] | None = None, distance: str | None = None):
    # 在线程获取或创建集合。
    return await _to_thread_and_wait(get_or_create_collection, collection_name, metadata, distance)


async def async_get_collection(collection_name: str):
    # 在线程读取集合。
    return await _to_thread_and_wait(get_collection, collection_name)


async def async_delete_collection(collection_name: str) -> None:
    # 在线程删除集合。
    await _to_thread_and_wait(delete_collection, collection_name)


async def async_delete_collection_if_exists(collection_name: str) -> bool:
    # 尝试删除集合，并以布尔结果区分原本不存在。
    try:
        await _to_thread_and_wait(delete_collection, collection_name)
    except Exception as exc:
        if is_collection_not_found_error(exc):
            return False
        raise
    return True


async def async_upsert_collection_items(
    collection_name: str,
    item_ids: Sequence[str],
    documents: Sequence[str],
    embeddings: Sequence[Sequence[float]],
    metadatas: Sequence[dict[str, Any]],
    batch_size: int = 100,
) -> int:
    # 校验参数并在线程分批写入更新条目，返回数量。
    _validate_item_lengths(item_ids, documents, embeddings, metadatas)
    if batch_size <= 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="batch_size"))
    return await _to_thread_and_wait(
        _upsert_collection_items_sync,
        collection_name,
        item_ids,
        documents,
        embeddings,
        metadatas,
        batch_size,
    )


def _get_collection_items_page_sync(collection_name: str, offset: int, limit: int | None, include: list[str] | None):
    # 校验分页边界并读取指定字段。
    if offset < 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_NON_NEGATIVE, field="offset"))
    if limit is not None and limit <= 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="limit"))
    collection = get_collection(collection_name)
    kwargs: dict[str, Any] = {"offset": offset, "include": include or ["documents", "metadatas"]}
    if limit is not None:
        kwargs["limit"] = limit
    return collection.get(**kwargs)


async def async_get_collection_items(
    collection_name: str,
    offset: int = 0,
    limit: int | None = None,
    include: list[str] | None = None,
):
    # 在线程分页读取条目。
    return await _to_thread_and_wait(_get_collection_items_page_sync, collection_name, offset, limit, include)


def _get_collection_items_by_ids_sync(collection_name: str, ids: Sequence[str], include: list[str] | None):
    # 按标识读取条目和附加字段。
    collection = get_collection(collection_name)
    return collection.get(ids=list(ids), include=include or ["documents", "metadatas"])


async def async_get_collection_items_by_ids(
    collection_name: str,
    ids: Sequence[str],
    include: list[str] | None = None,
):
    # 在线程按标识读取，空标识列表返回空结果。
    if not ids:
        return {"ids": []}
    return await _to_thread_and_wait(_get_collection_items_by_ids_sync, collection_name, ids, include)


def _query_collection_sync(
    collection_name: str,
    query_embedding: Sequence[float],
    n_results: int,
    include: list[str] | None,
):
    # 校验结果数并执行向量近邻查询。
    if n_results <= 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="n_results"))
    collection = get_collection(collection_name)
    return collection.query(
        query_embeddings=[list(query_embedding)],
        n_results=n_results,
        include=include or ["documents", "metadatas", "distances"],
    )


async def async_query_collection(
    collection_name: str,
    query_embedding: Sequence[float],
    n_results: int = 1,
    include: list[str] | None = None,
):
    # 在线程执行近邻查询。
    return await _to_thread_and_wait(
        _query_collection_sync,
        collection_name,
        query_embedding,
        n_results,
        include,
    )


async def async_delete_collection_items(collection_name: str, ids: Sequence[str], batch_size: int = 100) -> int:
    # 校验批量参数并在线程分批删除指定条目，返回数量。
    if batch_size <= 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="batch_size"))
    item_ids = list(ids)
    if not item_ids:
        return 0

    def delete_items() -> int:
        # 按待删除的标识列表分批删除条目，并返回数量。
        collection = get_collection(collection_name)
        for start in range(0, len(item_ids), batch_size):
            collection.delete(ids=item_ids[start : start + batch_size])
        return len(item_ids)

    return await _to_thread_and_wait(delete_items)


def _validate_collection_sync(
    collection_name: str,
    expected_count: int | None,
    expected_metadata: dict[str, Any] | None,
    expected_dimension: int | None,
    sample_size: int,
) -> CollectionValidationResult:
    # 检查集合存在性、条目数和元数据，并抽样检查向量维度，汇总校验结果。
    if sample_size <= 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="sample_size"))
    try:
        collection = get_collection(collection_name)
    except Exception as exc:
        if is_collection_not_found_error(exc):
            return CollectionValidationResult(exists=False, valid=False, errors=("collection_not_found",))
        raise

    count = collection.count()
    metadata = dict(collection.metadata or {})
    errors: list[str] = []
    if expected_count is not None and count != expected_count:
        errors.append("count_mismatch")
    if expected_metadata:
        for key, value in expected_metadata.items():
            if metadata.get(key) != value:
                errors.append(f"metadata_mismatch:{key}")

    sample_dimension = None
    if count:
        sample = collection.get(limit=min(sample_size, count), include=["embeddings"])
        raw_embeddings = sample.get("embeddings")
        vectors = [] if raw_embeddings is None else raw_embeddings
        dimensions: set[int] = set()
        for vector in vectors:
            if vector is None:
                continue
            try:
                dimensions.add(len(vector))
            except TypeError:
                errors.append("sample_dimension_invalid")
        if len(dimensions) > 1:
            errors.append("sample_dimension_inconsistent")
        if dimensions:
            sample_dimension = next(iter(dimensions))
            if expected_dimension is not None and sample_dimension != expected_dimension:
                errors.append("dimension_mismatch")
        elif expected_dimension is not None:
            errors.append("sample_dimension_missing")
    elif expected_dimension is not None:
        errors.append("sample_dimension_missing")

    return CollectionValidationResult(
        exists=True,
        valid=not errors,
        count=count,
        metadata=metadata,
        sample_dimension=sample_dimension,
        errors=tuple(errors),
    )


async def async_validate_collection(
    collection_name: str,
    expected_count: int | None = None,
    expected_metadata: dict[str, Any] | None = None,
    expected_dimension: int | None = None,
    sample_size: int = 1,
) -> CollectionValidationResult:
    # 在线程执行集合校验。
    return await _to_thread_and_wait(
        _validate_collection_sync,
        collection_name,
        expected_count,
        expected_metadata,
        expected_dimension,
        sample_size,
    )


def _delete_orphan_items_sync(collection_name: str, valid_item_ids: set[str], batch_size: int) -> int:
    # 分页找出不在有效标识集合中的条目并分批删除，返回数量。
    if batch_size <= 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="batch_size"))
    collection = get_collection(collection_name)
    total = collection.count()
    orphan_ids: list[str] = []
    for offset in range(0, total, batch_size):
        page = collection.get(offset=offset, limit=batch_size, include=["documents"])
        orphan_ids.extend(item_id for item_id in page.get("ids", []) if item_id not in valid_item_ids)

    for start in range(0, len(orphan_ids), batch_size):
        collection.delete(ids=orphan_ids[start : start + batch_size])
    return len(orphan_ids)


async def async_delete_orphan_items(collection_name: str, valid_item_ids: set[str], batch_size: int = 100) -> int:
    # 复制调用方有效标识集合，并在线程清理孤立向量。
    return await _to_thread_and_wait(_delete_orphan_items_sync, collection_name, set(valid_item_ids), batch_size)


create_collection_async = async_create_collection
get_or_create_collection_async = async_get_or_create_collection
get_collection_async = async_get_collection
delete_collection_async = async_delete_collection
upsert_collection_items_async = async_upsert_collection_items
get_collection_items_async = async_get_collection_items
query_collection_async = async_query_collection
delete_collection_items_async = async_delete_collection_items
validate_collection_async = async_validate_collection
delete_orphan_items_async = async_delete_orphan_items
