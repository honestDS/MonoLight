"""
按用户读取聊天历史，维护检索窗口与分词缓存，
使用稀疏检索返回带来源的历史片段。
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_MEMORY_FIELD_REQUIRED,
    ERR_VALUE_MUST_BE_BETWEEN,
    ERR_VALUE_MUST_BE_POSITIVE,
    MEMORY_CHAT_HISTORY_RECALL_CANDIDATE_LIMIT,
)
from app.core.crud.session.message import message_crud
from app.core.i18n import t
from app.core.retrieval.chat_cache import (
    build_chat_history_chunks,
    load_chat_token_corpus,
    refresh_chat_history_cache,
    register_chat_search_window,
)
from app.core.retrieval.schemas import RetrievalHit
from app.core.retrieval.sparse import bm25_search


@dataclass(frozen=True, slots=True)
class ChatHistoryRecallItem:
    role: str
    content: str
    truncated: bool = False
    message_id: int | None = field(default=None, repr=False, compare=False)
    created_at: datetime | None = field(default=None, repr=False, compare=False)
    session_id: str | None = field(default=None, repr=False, compare=False)
    sparse_score: float | None = field(default=None, repr=False, compare=False)
    sparse_rank: int | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ChatHistoryRecallResult:
    items: tuple[ChatHistoryRecallItem, ...] = ()


class ChatHistoryRecallService:
    async def recall(
        self,
        db: AsyncSession,
        uid: str,
        query: str,
        top_k: int = 5,
        candidate_k: int | None = None,
        before_message_id: int | None = None,
        work_id: int | None = None,
        *,
        retry_on_busy: bool = False,
    ) -> ChatHistoryRecallResult:
        """校验召回参数并协调聊天历史数据与缓存操作，返回稀疏检索结果。"""
        normalized_uid = uid.strip() if isinstance(uid, str) else ""
        if not normalized_uid:
            raise ValueError(t(ERR_MEMORY_FIELD_REQUIRED, field="uid"))
        normalized_query = query.strip() if isinstance(query, str) else ""
        if not normalized_query:
            raise ValueError(t(ERR_MEMORY_FIELD_REQUIRED, field="query"))
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 50:
            raise ValueError(t(ERR_VALUE_MUST_BE_BETWEEN, field="top_k", minimum=1, maximum=50))
        effective_candidate_k = MEMORY_CHAT_HISTORY_RECALL_CANDIDATE_LIMIT if candidate_k is None else candidate_k
        if isinstance(effective_candidate_k, bool) or not isinstance(effective_candidate_k, int) or not 1 <= effective_candidate_k <= MEMORY_CHAT_HISTORY_RECALL_CANDIDATE_LIMIT:
            raise ValueError(
                t(
                    ERR_VALUE_MUST_BE_BETWEEN,
                    field="candidate_k",
                    minimum=1,
                    maximum=MEMORY_CHAT_HISTORY_RECALL_CANDIDATE_LIMIT,
                )
            )
        if before_message_id is not None and (isinstance(before_message_id, bool) or not isinstance(before_message_id, int) or before_message_id <= 0):
            raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="before_message_id"))

        raw_messages = await message_crud.list_recallable_chat_page(
            db,
            uid=normalized_uid,
            before_message_id=before_message_id,
            limit=effective_candidate_k,
        )

        chunks = build_chat_history_chunks(raw_messages)
        await register_chat_search_window(
            db,
            uid=normalized_uid,
            work_id=work_id,
            before_message_id=before_message_id,
            candidate_k=effective_candidate_k,
            retry_on_busy=retry_on_busy,
        )
        corpus = await load_chat_token_corpus(
            db,
            uid=normalized_uid,
            raw_messages=raw_messages,
            chunks=chunks,
            retry_on_busy=retry_on_busy,
        )
        await refresh_chat_history_cache(
            db,
            uid=normalized_uid,
            extra_window=(before_message_id, effective_candidate_k),
            retry_on_busy=retry_on_busy,
        )
        hits = await asyncio.to_thread(
            bm25_search,
            normalized_query,
            chunks,
            top_k,
            tokenized_corpus=corpus,
        )
        return ChatHistoryRecallResult(items=self._build_items(hits))

    @staticmethod
    def _build_items(hits: list[RetrievalHit]) -> tuple[ChatHistoryRecallItem, ...]:
        """将检索命中转换为带消息来源与稀疏得分的聊天历史结果。"""
        items: list[ChatHistoryRecallItem] = []
        for hit in hits:
            metadata = hit.metadata or {}
            message_id = metadata.get("message_id")
            role = metadata.get("role", "")
            created_at = metadata.get("created_at")
            session_id = metadata.get("session_id")
            items.append(
                ChatHistoryRecallItem(
                    role=role,
                    content=hit.content,
                    message_id=message_id,
                    created_at=created_at,
                    session_id=session_id,
                    sparse_score=hit.sparse_score,
                    sparse_rank=hit.sparse_rank,
                )
            )
        return tuple(items)


chat_history_recall_service = ChatHistoryRecallService()


__all__ = [
    "ChatHistoryRecallItem",
    "ChatHistoryRecallResult",
    "ChatHistoryRecallService",
    "chat_history_recall_service",
]
