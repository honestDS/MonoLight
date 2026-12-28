"""
提供聊天和集合分词缓存、工作检索窗口及集合版本的数据访问。
以保存点管理缓存操作，外层事务由调用方提交。
"""

import sqlite3
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy import delete, exists, literal, select, union_all, update
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import JSON, SQLModel

from app.core.constants import SPARSE_SEARCH_CACHE_BATCH_SIZE
from app.core.log import get_logger
from app.models.knowledge_base.base import KnowledgeBase
from app.models.memory.store import LongTermMemoryStore
from app.models.message import Message, MessageRole, MessageType
from app.models.profile import Profile
from app.models.retrieval import (
    ChatHistorySearchToken,
    ChatHistorySearchWindow,
    CollectionSearchToken,
    SparseSearchCollection,
)
from app.models.session_reply_work_item import SESSION_REPLY_ACTIVE_STATUSES, SessionReplyWorkItem
from app.models.user import User
from app.providers.database.client import ensure_sqlite_outer_transaction

logger = get_logger(__name__)
_SQLITE_PRIMARY_ERROR_CODE_MASK = 0xFF


def is_search_cache_busy_error(error: SQLAlchemyError) -> bool:
    """判断 SQLAlchemy 错误是否为 SQLite BUSY 或其扩展冲突错误。"""
    error_code = getattr(getattr(error, "orig", None), "sqlite_errorcode", None)
    if not isinstance(error_code, int):
        return False
    # SQLite 扩展错误码的低 8 位保存主错误码。
    primary_error_code = error_code & _SQLITE_PRIMARY_ERROR_CODE_MASK
    return primary_error_code == sqlite3.SQLITE_BUSY


async def run_search_cache_operation[ResultT](
    db: AsyncSession,
    operation: Callable[[], Awaitable[ResultT]],
    *,
    fallback: ResultT,
    strict: bool = False,
    retry_on_busy: bool = False,
) -> ResultT:
    """在保存点内执行搜索缓存操作，并按错误策略抛出错误或返回回退值。"""
    await db.flush()
    await ensure_sqlite_outer_transaction(db)
    savepoint = await db.begin_nested()

    try:
        result = await operation()
        await savepoint.commit()
    except SQLAlchemyError as exc:
        await savepoint.rollback()
        if strict or (retry_on_busy and is_search_cache_busy_error(exc)):
            raise
        logger.bind(exception_type=type(exc).__name__).warning("Search token cache database operation failed")
        return fallback
    except BaseException:
        await savepoint.rollback()
        raise

    return result


def _insert(db: AsyncSession, model: type[SQLModel]) -> Any:
    # 按数据库类型选择插入语句。
    dialect_name = db.get_bind().dialect.name
    if dialect_name == "sqlite":
        return sqlite_insert(model)
    if dialect_name == "mysql":
        return mysql_insert(model)
    raise ValueError(f"Unsupported database dialect: {dialect_name}")


def _upsert(
    db: AsyncSession,
    statement: Any,
    *,
    index_elements: list[object],
    update_columns: tuple[str, ...],
) -> Any:
    # 按数据库类型生成重复键更新语句。
    dialect_name = db.get_bind().dialect.name
    if dialect_name == "sqlite":
        set_values = {}
        for column in update_columns:
            set_values[column] = statement.excluded[column]
        return statement.on_conflict_do_update(index_elements=index_elements, set_=set_values)
    if dialect_name == "mysql":
        set_values = {}
        for column in update_columns:
            set_values[column] = statement.inserted[column]
        return statement.on_duplicate_key_update(**set_values)
    raise ValueError(f"Unsupported database dialect: {dialect_name}")


class CRUDSearchToken:
    async def get_chat_tokens(
        self,
        db: AsyncSession,
        *,
        uid: str,
        message_ids: list[int],
    ) -> dict[int, ChatHistorySearchToken]:
        # 分批读取用户消息分词。
        tokens_by_message_id = {}
        for offset in range(0, len(message_ids), SPARSE_SEARCH_CACHE_BATCH_SIZE):
            message_id_batch = message_ids[offset : offset + SPARSE_SEARCH_CACHE_BATCH_SIZE]
            result = await db.execute(
                select(ChatHistorySearchToken)
                .where(
                    ChatHistorySearchToken.uid == uid,
                    ChatHistorySearchToken.message_id.in_(message_id_batch),
                )
                .execution_options(populate_existing=True)
            )
            for token in result.scalars().all():
                tokens_by_message_id[token.message_id] = token
        return tokens_by_message_id

    async def put_chat_token(
        self,
        db: AsyncSession,
        *,
        message: Message,
        content_hash: str,
        tokenizer_version: int,
        tokens: list[str],
    ) -> None:
        # 仅源消息仍匹配且属于主会话普通文本时保存分词。
        if message.id is None:
            return

        source = select(
            Message.id,
            Message.uid,
            literal(content_hash, type_=ChatHistorySearchToken.__table__.c.content_hash.type),
            literal(tokenizer_version, type_=ChatHistorySearchToken.__table__.c.tokenizer_version.type),
            literal(tokens, type_=JSON),
        ).where(
            Message.id == message.id,
            Message.uid == message.uid,
            Message.content == message.content,
            Message.content_format == message.content_format,
            Message.work_id.is_(None),
            Message.type == MessageType.TEXT,
            Message.role.in_((MessageRole.USER, MessageRole.ASSISTANT)),
        )
        statement = _insert(db, ChatHistorySearchToken).from_select(
            ["message_id", "uid", "content_hash", "tokenizer_version", "tokens"],
            source,
        )
        statement = _upsert(
            db,
            statement,
            index_elements=[ChatHistorySearchToken.message_id],
            update_columns=("uid", "content_hash", "tokenizer_version", "tokens"),
        )
        await db.execute(statement)

    async def prune_chat_tokens(self, db: AsyncSession, *, uid: str, keep_ids: set[int]) -> None:
        # 按保留范围清理用户聊天分词缓存。
        after_message_id = None
        while True:
            statement = select(ChatHistorySearchToken.message_id).where(ChatHistorySearchToken.uid == uid).order_by(ChatHistorySearchToken.message_id).limit(SPARSE_SEARCH_CACHE_BATCH_SIZE)
            if after_message_id is not None:
                statement = statement.where(ChatHistorySearchToken.message_id > after_message_id)
            result = await db.execute(statement)
            message_ids = list(result.scalars().all())
            if not message_ids:
                break

            stale_ids = []
            for message_id in message_ids:
                if message_id not in keep_ids:
                    stale_ids.append(message_id)
            if stale_ids:
                await db.execute(
                    delete(ChatHistorySearchToken).where(
                        ChatHistorySearchToken.uid == uid,
                        ChatHistorySearchToken.message_id.in_(stale_ids),
                    )
                )
            after_message_id = message_ids[-1]

    async def delete_chat_tokens(self, db: AsyncSession, *, uid: str, message_ids: list[int]) -> None:
        # 分批删除指定用户消息分词。
        for offset in range(0, len(message_ids), SPARSE_SEARCH_CACHE_BATCH_SIZE):
            message_id_batch = message_ids[offset : offset + SPARSE_SEARCH_CACHE_BATCH_SIZE]
            await db.execute(
                delete(ChatHistorySearchToken).where(
                    ChatHistorySearchToken.uid == uid,
                    ChatHistorySearchToken.message_id.in_(message_id_batch),
                )
            )

    async def list_chat_profiles(self, db: AsyncSession, *, uid: str) -> list[dict[str, Any]]:
        # 读取用户配置供检索范围计算。
        result = await db.execute(select(Profile.configs).where(Profile.uid == uid))
        return list(result.scalars().all())

    async def get_chat_windows(self, db: AsyncSession, *, uid: str) -> list[ChatHistorySearchWindow]:
        # 维护检索窗口与活动工作的对应关系，返回当前活动窗口。
        active_work = exists(
            select(1)
            .select_from(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.id == ChatHistorySearchWindow.work_id,
                SessionReplyWorkItem.uid == ChatHistorySearchWindow.uid,
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
            )
            .correlate(ChatHistorySearchWindow)
        )
        await db.execute(
            delete(ChatHistorySearchWindow).where(
                ChatHistorySearchWindow.uid == uid,
                ~active_work,
            )
        )
        result = await db.execute(
            select(ChatHistorySearchWindow)
            .join(SessionReplyWorkItem, SessionReplyWorkItem.id == ChatHistorySearchWindow.work_id)
            .where(
                ChatHistorySearchWindow.uid == uid,
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
            )
            .order_by(ChatHistorySearchWindow.work_id)
        )
        return list(result.scalars().all())

    async def put_chat_window(
        self,
        db: AsyncSession,
        *,
        uid: str,
        work_id: int,
        before_message_id: int | None,
        candidate_k: int,
    ) -> None:
        # 仅为仍活动且归属用户的工作保存窗口。
        source = select(
            SessionReplyWorkItem.id,
            SessionReplyWorkItem.uid,
            literal(before_message_id, type_=ChatHistorySearchWindow.__table__.c.before_message_id.type),
            literal(candidate_k, type_=ChatHistorySearchWindow.__table__.c.candidate_k.type),
        ).where(
            SessionReplyWorkItem.id == work_id,
            SessionReplyWorkItem.uid == uid,
            SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
        )
        statement = _insert(db, ChatHistorySearchWindow).from_select(
            ["work_id", "uid", "before_message_id", "candidate_k"],
            source,
        )
        statement = _upsert(
            db,
            statement,
            index_elements=[ChatHistorySearchWindow.work_id],
            update_columns=("before_message_id", "candidate_k"),
        )
        await db.execute(statement)

    async def merge_chat_windows(
        self,
        db: AsyncSession,
        *,
        uid: str,
        work_id: int,
        source_work_ids: list[int],
        before_message_id: int,
    ) -> None:
        # 合并候选范围到目标窗口并删除已合并来源。
        source_work_id_set = set(source_work_ids)
        work_ids = list(source_work_id_set)
        if work_id not in source_work_id_set:
            work_ids.append(work_id)

        windows = []
        for offset in range(0, len(work_ids), SPARSE_SEARCH_CACHE_BATCH_SIZE):
            work_id_batch = work_ids[offset : offset + SPARSE_SEARCH_CACHE_BATCH_SIZE]
            result = await db.execute(
                select(ChatHistorySearchWindow).where(
                    ChatHistorySearchWindow.uid == uid,
                    ChatHistorySearchWindow.work_id.in_(work_id_batch),
                )
            )
            windows.extend(result.scalars().all())
        if not windows:
            return

        candidate_k = max(window.candidate_k for window in windows)
        await self.put_chat_window(
            db,
            uid=uid,
            work_id=work_id,
            before_message_id=before_message_id,
            candidate_k=candidate_k,
        )

        source_work_id_set.discard(work_id)
        source_work_ids_to_delete = list(source_work_id_set)
        for offset in range(0, len(source_work_ids_to_delete), SPARSE_SEARCH_CACHE_BATCH_SIZE):
            work_id_batch = source_work_ids_to_delete[offset : offset + SPARSE_SEARCH_CACHE_BATCH_SIZE]
            await db.execute(
                delete(ChatHistorySearchWindow).where(
                    ChatHistorySearchWindow.uid == uid,
                    ChatHistorySearchWindow.work_id.in_(work_id_batch),
                )
            )

    async def list_account_uids(self, db: AsyncSession, *, after_uid: str | None = None, limit: int = 100) -> list[str]:
        # 按用户标识翻页读取账号。
        statement = select(User.uid).order_by(User.uid).limit(limit)
        if after_uid is not None:
            statement = statement.where(User.uid > after_uid)
        result = await db.execute(statement)
        return list(result.scalars().all())

    async def list_source_collections(
        self,
        db: AsyncSession,
        *,
        after_collection: str | None = None,
        limit: int = SPARSE_SEARCH_CACHE_BATCH_SIZE,
    ) -> list[str]:
        # 分页读取记忆与知识库引用的集合名称。
        columns = (
            LongTermMemoryStore.active_collection_name,
            LongTermMemoryStore.target_collection_name,
            LongTermMemoryStore.old_collection_name,
            KnowledgeBase.collection_name,
            KnowledgeBase.active_collection_name,
            KnowledgeBase.target_collection_name,
            KnowledgeBase.old_collection_name,
        )
        collections = union_all(*(select(column.label("collection_name")).where(column.is_not(None), column != "") for column in columns)).subquery()
        collection_name = collections.c.collection_name
        statement = select(collection_name).distinct().order_by(collection_name).limit(limit)
        if after_collection is not None:
            statement = statement.where(collection_name > after_collection)
        result = await db.execute(statement)
        return list(result.scalars().all())

    async def get_collection_state(self, db: AsyncSession, *, collection_name: str) -> SparseSearchCollection:
        # 读取或初始化集合版本状态。
        state_select = select(SparseSearchCollection).where(SparseSearchCollection.collection_name == collection_name).execution_options(populate_existing=True)
        result = await db.execute(state_select)
        state = result.scalar_one_or_none()
        if state is not None:
            return state

        statement = _insert(db, SparseSearchCollection).values(
            collection_name=collection_name,
            generation=0,
            deleted=False,
        )
        dialect_name = db.get_bind().dialect.name
        if dialect_name == "sqlite":
            statement = statement.on_conflict_do_nothing(index_elements=[SparseSearchCollection.collection_name])
        if dialect_name == "mysql":
            statement = statement.on_duplicate_key_update(collection_name=SparseSearchCollection.collection_name)
        await db.execute(statement)
        result = await db.execute(state_select.with_for_update())
        return result.scalar_one()

    async def advance_collection(self, db: AsyncSession, *, collection_name: str, deleted: bool) -> int:
        # 推进集合版本并设置删除标记。
        await self.get_collection_state(db, collection_name=collection_name)
        await db.execute(
            update(SparseSearchCollection)
            .where(SparseSearchCollection.collection_name == collection_name)
            .values(
                generation=SparseSearchCollection.generation + 1,
                deleted=deleted,
            )
            .execution_options(synchronize_session=False)
        )
        result = await db.execute(select(SparseSearchCollection.generation).where(SparseSearchCollection.collection_name == collection_name))
        return result.scalar_one()

    async def lock_collection_generation(self, db: AsyncSession, *, collection_name: str, generation: int) -> bool:
        # 仅指定版本仍有效时取得写入资格。
        result = await db.execute(
            update(SparseSearchCollection)
            .where(
                SparseSearchCollection.collection_name == collection_name,
                SparseSearchCollection.generation == generation,
                SparseSearchCollection.deleted.is_(False),
            )
            .values(generation=SparseSearchCollection.generation)
            .execution_options(synchronize_session=False)
        )
        return bool(result.rowcount)

    async def finish_collection_change(
        self,
        db: AsyncSession,
        *,
        collection_name: str,
        expected_generation: int,
    ) -> bool:
        # 推进变更完成版本并核对预期版本衔接。
        result = await db.execute(update(SparseSearchCollection).where(SparseSearchCollection.collection_name == collection_name).values(generation=SparseSearchCollection.generation + 1).execution_options(synchronize_session=False))
        if not result.rowcount:
            return False

        result = await db.execute(select(SparseSearchCollection.generation).where(SparseSearchCollection.collection_name == collection_name))
        return result.scalar_one() == expected_generation + 1

    async def get_collection_tokens(
        self,
        db: AsyncSession,
        *,
        collection_name: str,
        item_ids: list[str],
    ) -> dict[str, CollectionSearchToken]:
        # 分批读取指定条目分词。
        tokens_by_item_id = {}
        for offset in range(0, len(item_ids), SPARSE_SEARCH_CACHE_BATCH_SIZE):
            item_id_batch = item_ids[offset : offset + SPARSE_SEARCH_CACHE_BATCH_SIZE]
            result = await db.execute(
                select(CollectionSearchToken)
                .where(
                    CollectionSearchToken.collection_name == collection_name,
                    CollectionSearchToken.item_id.in_(item_id_batch),
                )
                .execution_options(populate_existing=True)
            )
            for token in result.scalars().all():
                tokens_by_item_id[token.item_id] = token
        return tokens_by_item_id

    async def put_collection_tokens(self, db: AsyncSession, *, collection_name: str, entries: list[dict]) -> None:
        # 分批写入或更新条目分词。
        for offset in range(0, len(entries), SPARSE_SEARCH_CACHE_BATCH_SIZE):
            entry_batch = entries[offset : offset + SPARSE_SEARCH_CACHE_BATCH_SIZE]
            values = []
            for entry in entry_batch:
                values.append(
                    {
                        "collection_name": collection_name,
                        "item_id": entry["item_id"],
                        "content_hash": entry["content_hash"],
                        "tokenizer_version": entry["tokenizer_version"],
                        "tokens": entry["tokens"],
                    }
                )
            statement = _insert(db, CollectionSearchToken).values(values)
            statement = _upsert(
                db,
                statement,
                index_elements=[CollectionSearchToken.collection_name, CollectionSearchToken.item_id],
                update_columns=("content_hash", "tokenizer_version", "tokens"),
            )
            await db.execute(statement)

    async def delete_collection_tokens(
        self,
        db: AsyncSession,
        *,
        collection_name: str,
        ids: list[str] | None = None,
        keep_ids: set[str] | None = None,
    ) -> None:
        # 按条目集合、保留范围或整集合范围清理分词缓存。
        if ids is not None:
            for offset in range(0, len(ids), SPARSE_SEARCH_CACHE_BATCH_SIZE):
                item_id_batch = ids[offset : offset + SPARSE_SEARCH_CACHE_BATCH_SIZE]
                await db.execute(
                    delete(CollectionSearchToken).where(
                        CollectionSearchToken.collection_name == collection_name,
                        CollectionSearchToken.item_id.in_(item_id_batch),
                    )
                )
            return

        if keep_ids is None:
            await db.execute(delete(CollectionSearchToken).where(CollectionSearchToken.collection_name == collection_name))
            return

        after_item_id = None
        while True:
            statement = select(CollectionSearchToken.item_id).where(CollectionSearchToken.collection_name == collection_name).order_by(CollectionSearchToken.item_id).limit(SPARSE_SEARCH_CACHE_BATCH_SIZE)
            if after_item_id is not None:
                statement = statement.where(CollectionSearchToken.item_id > after_item_id)
            result = await db.execute(statement)
            item_ids = list(result.scalars().all())
            if not item_ids:
                break

            stale_ids = []
            for item_id in item_ids:
                if item_id not in keep_ids:
                    stale_ids.append(item_id)
            if stale_ids:
                await db.execute(
                    delete(CollectionSearchToken).where(
                        CollectionSearchToken.collection_name == collection_name,
                        CollectionSearchToken.item_id.in_(stale_ids),
                    )
                )
            after_item_id = item_ids[-1]


search_token_crud = CRUDSearchToken()
