"""
按正文内容和分词版本复用检索语料，统一生成聊天与集合缓存所需的更新数据。
"""

import hashlib
from collections.abc import Mapping
from typing import Any

from app.core.constants import SPARSE_SEARCH_TOKENIZER_VERSION
from app.core.retrieval.schemas import RetrievalChunk
from app.core.retrieval.tokenizer import tokenize_for_sparse_search
from app.models.retrieval import ChatHistorySearchToken, CollectionSearchToken


def build_token_payloads(
    chunks: list[RetrievalChunk],
    cached: Mapping[str, ChatHistorySearchToken | CollectionSearchToken],
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    """逐片段复用有效分词或重新分词，返回有序语料及待保存缓存项。"""
    corpus: list[list[str]] = []
    entries: list[dict[str, Any]] = []

    for chunk in chunks:
        content_hash = hashlib.sha256(chunk.content.encode("utf-8", errors="surrogatepass")).hexdigest()
        cached_token = cached.get(chunk.id)
        tokens: list[str] | None = None

        if cached_token is not None and cached_token.content_hash == content_hash and cached_token.tokenizer_version == SPARSE_SEARCH_TOKENIZER_VERSION:
            tokens = cached_token.tokens

        if tokens is None:
            tokens = tokenize_for_sparse_search(chunk.content)
            entries.append(
                {
                    "item_id": chunk.id,
                    "content_hash": content_hash,
                    "tokenizer_version": SPARSE_SEARCH_TOKENIZER_VERSION,
                    "tokens": tokens,
                }
            )

        corpus.append(tokens)

    return corpus, entries
