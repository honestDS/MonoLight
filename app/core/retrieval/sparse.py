"""
按查询关键词与片段分词语料执行 BM25 排序，生成携带相关度和排名的检索候选。
"""

from app.core.retrieval.schemas import RetrievalChunk, RetrievalHit
from app.core.retrieval.tokenizer import tokenize_for_sparse_search


def bm25_search(
    query: str,
    chunks: list[RetrievalChunk],
    top_k: int,
    *,
    tokenized_corpus: list[list[str]] | None = None,
) -> list[RetrievalHit]:
    """复用或生成片段分词，按相关度及关键词重合度排序并返回指定数量候选。"""
    if tokenized_corpus is not None and len(tokenized_corpus) != len(chunks):
        raise ValueError("tokenized_corpus length must match chunks")

    if not query or not chunks or top_k <= 0:
        return []

    if tokenized_corpus is None:
        tokenized_corpus = [tokenize_for_sparse_search(chunk.content) for chunk in chunks]

    if not any(tokenized_corpus):
        return []

    query_tokens = tokenize_for_sparse_search(query)
    if not query_tokens:
        return []

    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query_tokens)
    query_token_set = set(query_tokens)
    ranked_indexes = sorted(
        range(len(chunks)),
        key=lambda index: (scores[index], len(query_token_set.intersection(tokenized_corpus[index]))),
        reverse=True,
    )

    hits: list[RetrievalHit] = []
    for rank, index in enumerate(ranked_indexes[:top_k], start=1):
        score = float(scores[index])
        if score <= 0 and not query_token_set.intersection(tokenized_corpus[index]):
            continue
        chunk = chunks[index]
        hits.append(
            RetrievalHit(
                id=chunk.id,
                content=chunk.content,
                metadata=chunk.metadata,
                sparse_score=score,
                sparse_rank=rank,
            )
        )

    return hits
