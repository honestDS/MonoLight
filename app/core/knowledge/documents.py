"""
负责用户知识库文档解码、分块嵌入、向量与主记录保存，
并协调提交确认和写入补偿。
"""

import asyncio
import uuid

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_KB_CHUNK_OVERLAP_ERROR,
    ERR_KB_DOC_SAVE_FAILED,
    ERR_KB_EMBEDDING_CONFIG_CHANGED,
    ERR_KB_FILE_EMPTY,
    ERR_KB_FILE_ENCODING_ERROR,
    ERR_KB_MANAGED_DOCUMENT_IMPORT_FORBIDDEN,
    ERR_KB_NOT_FOUND,
    ERR_KB_VECTOR_WRITE_FAILED,
    KNOWLEDGE_DOCUMENT_MAX_CHUNKS,
    KNOWLEDGE_DOCUMENT_MAX_TOTAL_CHARS,
)
from app.core.crud.knowledge.base import knowledge_base_crud, knowledge_base_document_crud
from app.core.embedding.knowledge_base import embed_chunks_with_knowledge_base_config
from app.core.embedding.knowledge_base_runtime import resolve_active_knowledge_base_embedding
from app.core.exceptions import ParameterException, ResourceNotFoundException, ServerException
from app.core.knowledge.input_limits import validate_knowledge_content
from app.core.knowledge.migration import record_knowledge_base_migration_change
from app.core.log import get_logger
from app.core.retrieval.collection_index import async_delete_collection_items, async_upsert_collection_items
from app.core.utils.text_splitter import TextSplitter
from app.models.knowledge_base import (
    KnowledgeBase,
    KnowledgeBaseDocument,
    KnowledgeBaseMigrationDeltaAction,
    KnowledgeBaseMigrationSourceType,
    KnowledgeBaseType,
)
from app.providers.vector import (
    async_get_or_create_collection,
)

logger = get_logger(__name__)


async def _wait_for_commit_task(task: asyncio.Task[None] | None) -> bool:
    """等待已有提交任务结束并返回提交完成标志，在等待期间保持提交任务执行。"""

    if task is None:
        return False

    gathered = asyncio.gather(task, return_exceptions=True)
    while True:
        try:
            result = await asyncio.shield(gathered)
        except asyncio.CancelledError:
            continue
        return not isinstance(result[0], BaseException)


async def _recover_or_compensate_document_write(
    db: AsyncSession,
    *,
    knowledge_base_uid: str,
    knowledge_base_id: int,
    document_uuid: str,
    collection_name: str,
    chunk_ids: list[str],
    document_id: int | None = None,
) -> KnowledgeBaseDocument | None:
    """结束当前事务后通过独立会话核对文档提交结果，按文档标识决定保留向量或清理本次向量。"""

    await db.rollback()

    document = None
    if document_id is not None:
        try:
            async with AsyncSession(bind=db.bind, expire_on_commit=False) as recovery_db:
                await knowledge_base_crud.lock_owned_by_id(recovery_db, uid=knowledge_base_uid, knowledge_base_id=knowledge_base_id)
                document = await knowledge_base_document_crud.get_by_knowledge_base(
                    recovery_db,
                    knowledge_base_id=knowledge_base_id,
                    document_id=document_id,
                )
        except SQLAlchemyError as exc:
            logger.bind(
                knowledge_base_id=knowledge_base_id,
                document_id=document_id,
                collection_name=collection_name,
                exception_type=type(exc).__name__,
            ).warning("Failed to verify knowledge document; keeping vectors")
            return None

    if document is not None and (document.metadata_ or {}).get("document_uuid") == document_uuid:
        return document

    try:
        await async_delete_collection_items(collection_name, chunk_ids)
    except Exception as exc:
        logger.bind(
            knowledge_base_id=knowledge_base_id,
            document_id=document_id,
            collection_name=collection_name,
            exception_type=type(exc).__name__,
        ).warning("Failed to compensate knowledge document vectors")
    return None


def decode_knowledge_document(raw_content: bytes) -> str:
    """按 UTF-8 或 GBK 解码上传文档并校验正文容量与有效内容。"""

    try:
        content = raw_content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            content = raw_content.decode("gbk")
        except UnicodeDecodeError as exc:
            raise ParameterException(ERR_KB_FILE_ENCODING_ERROR) from exc

    validate_knowledge_content(content)
    if not content.strip():
        raise ParameterException(ERR_KB_FILE_EMPTY)
    return content


async def embed_document_with_stable_knowledge_base_config(
    db: AsyncSession,
    *,
    knowledge_base: KnowledgeBase,
    chunks: list[str],
    batch_size: int,
) -> tuple[KnowledgeBase, list[list[float]]]:
    """按当前生效配置生成分块向量并加锁复核配置，返回知识库与匹配向量。"""

    knowledge_base_uid = knowledge_base.uid
    knowledge_base_id = knowledge_base.id
    if knowledge_base_id is None:
        raise ResourceNotFoundException(ERR_KB_NOT_FOUND)

    candidate = knowledge_base
    for _attempt in range(2):
        if candidate.knowledge_base_type != KnowledgeBaseType.USER:
            raise ParameterException(ERR_KB_MANAGED_DOCUMENT_IMPORT_FORBIDDEN, code=409)
        expected_embedding = resolve_active_knowledge_base_embedding(candidate)
        embeddings = await embed_chunks_with_knowledge_base_config(
            db,
            candidate,
            chunks,
            batch_size,
            release_connection=True,
        )
        locked = await knowledge_base_crud.lock_owned_by_id(
            db,
            uid=knowledge_base_uid,
            knowledge_base_id=knowledge_base_id,
        )
        if locked is None:
            raise ResourceNotFoundException(ERR_KB_NOT_FOUND)
        if locked.knowledge_base_type != KnowledgeBaseType.USER:
            raise ParameterException(ERR_KB_MANAGED_DOCUMENT_IMPORT_FORBIDDEN, code=409)
        if resolve_active_knowledge_base_embedding(locked) == expected_embedding:
            return locked, embeddings

        await db.rollback()
        candidate = await knowledge_base_crud.get(db, knowledge_base_id)
        if candidate is None or candidate.uid != knowledge_base_uid:
            raise ResourceNotFoundException(ERR_KB_NOT_FOUND)

    raise ParameterException(ERR_KB_EMBEDDING_CONFIG_CHANGED, code=409)


async def create_user_knowledge_document(
    db: AsyncSession,
    *,
    knowledge_base: KnowledgeBase,
    filename: str,
    content: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
    batch_size: int = 16,
    metadata: dict | None = None,
) -> KnowledgeBaseDocument:
    """校验并分块用户文档、写入向量与文档记录、登记迁移增量并提交，协调提交确认与向量清理。"""

    knowledge_base_id = knowledge_base.id
    if knowledge_base_id is None:
        raise ResourceNotFoundException(ERR_KB_NOT_FOUND)
    if knowledge_base.knowledge_base_type != KnowledgeBaseType.USER:
        raise ParameterException(ERR_KB_MANAGED_DOCUMENT_IMPORT_FORBIDDEN, code=409)
    if chunk_overlap >= chunk_size:
        raise ParameterException(ERR_KB_CHUNK_OVERLAP_ERROR)

    validate_knowledge_content(content)
    chunks = TextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap).split(
        content,
        max_chunks=KNOWLEDGE_DOCUMENT_MAX_CHUNKS,
        max_total_chars=KNOWLEDGE_DOCUMENT_MAX_TOTAL_CHARS,
    )
    if not chunks:
        raise ParameterException(ERR_KB_FILE_EMPTY)

    locked_kb, embeddings = await embed_document_with_stable_knowledge_base_config(
        db,
        knowledge_base=knowledge_base,
        chunks=chunks,
        batch_size=batch_size,
    )
    knowledge_base_uid = locked_kb.uid
    active_embedding = resolve_active_knowledge_base_embedding(locked_kb)
    collection_name = active_embedding.collection_name
    document_uuid = uuid.uuid4().hex
    chunk_ids = [f"kb_{knowledge_base_id}_doc_{document_uuid}_chunk_{index}" for index in range(len(chunks))]
    metadatas = [
        {
            "knowledge_base_id": knowledge_base_id,
            "document_uuid": document_uuid,
            "filename": filename,
            "chunk_index": chunk_index,
        }
        for chunk_index in range(len(chunks))
    ]

    try:
        await async_get_or_create_collection(collection_name)
        await async_upsert_collection_items(
            collection_name,
            chunk_ids,
            chunks,
            embeddings,
            metadatas,
            batch_size=batch_size,
            db=db,
        )
    except BaseException as exc:
        await _recover_or_compensate_document_write(
            db,
            knowledge_base_uid=knowledge_base_uid,
            knowledge_base_id=knowledge_base_id,
            document_uuid=document_uuid,
            collection_name=collection_name,
            chunk_ids=chunk_ids,
        )
        if not isinstance(exc, Exception):
            raise
        raise ServerException(ERR_KB_VECTOR_WRITE_FAILED, params={"message": str(exc)}) from exc

    document_metadata = dict(metadata or {})
    document_metadata["document_uuid"] = document_uuid
    document_id: int | None = None
    commit_task: asyncio.Task[None] | None = None
    try:
        db_document = await knowledge_base_document_crud.create(
            db,
            values={
                "knowledge_base_id": knowledge_base_id,
                "filename": filename,
                "content": content,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "batch_size": batch_size,
                "chunk_count": len(chunks),
                "chunk_ids": chunk_ids,
                "metadata_": document_metadata,
            },
            commit=False,
        )
        document_id = db_document.id
        await record_knowledge_base_migration_change(
            db,
            knowledge_base=locked_kb,
            source_type=KnowledgeBaseMigrationSourceType.USER_DOCUMENT,
            source_id=document_id,
            action=KnowledgeBaseMigrationDeltaAction.UPSERT,
        )
        commit_task = asyncio.create_task(db.commit())
        await asyncio.shield(commit_task)
    except BaseException as exc:
        commit_succeeded = await _wait_for_commit_task(commit_task)
        recovered_document = None
        recovery_document_id = None
        if commit_task is not None:
            recovery_document_id = document_id
        if not commit_succeeded:
            recovered_document = await _recover_or_compensate_document_write(
                db,
                knowledge_base_uid=knowledge_base_uid,
                knowledge_base_id=knowledge_base_id,
                document_uuid=document_uuid,
                collection_name=collection_name,
                chunk_ids=chunk_ids,
                document_id=recovery_document_id,
            )
        if not isinstance(exc, Exception):
            raise
        if recovered_document is not None:
            return recovered_document
        raise ServerException(ERR_KB_DOC_SAVE_FAILED, params={"message": str(exc)}) from exc

    return db_document
