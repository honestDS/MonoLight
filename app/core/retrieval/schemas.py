"""
定义检索片段和候选结果的数据结构，承载正文、来源元数据及向量、关键词、融合和重排依据。
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalChunk:
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalHit:
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    dense_distance: float | None = None
    dense_rank: int | None = None
    sparse_score: float | None = None
    sparse_rank: int | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
