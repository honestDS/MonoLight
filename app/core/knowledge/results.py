"""
定义托管知识变更状态与操作结果，以及统一知识召回的来源、条目和结果结构，
供领域服务与上层响应共用。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from app.models.knowledge_base import ManagedKnowledgeItem


class ManagedKnowledgeMutationStatus(StrEnum):
    CREATED = "created"
    UPDATED = "updated"
    DELETED = "deleted"
    RETRY_SUBMITTED = "retry_submitted"
    UNCHANGED = "unchanged"
    EXISTING_KEY = "existing_key"
    EXISTING_CONTENT = "existing_content"


@dataclass(frozen=True, slots=True)
class ManagedKnowledgeMutationResult:
    status: ManagedKnowledgeMutationStatus
    item: ManagedKnowledgeItem | None = None


class KnowledgeRecallSourceType(StrEnum):
    MANAGED_KNOWLEDGE = "managed_knowledge"
    USER_KNOWLEDGE = "user_knowledge"


@dataclass(frozen=True, slots=True)
class KnowledgeRecallItem:
    knowledge_base_id: int
    knowledge_base_name: str
    source_type: KnowledgeRecallSourceType
    source: str
    content: str
    truncated: bool = False
    llm_maintainable: bool = False
    document_id: int | None = None
    knowledge_id: int | None = None
    knowledge_key: str | None = None
    knowledge_expected_version: int | None = None


@dataclass(frozen=True, slots=True)
class KnowledgeRecallResult:
    items: tuple[KnowledgeRecallItem, ...] = ()


__all__ = [
    "KnowledgeRecallItem",
    "KnowledgeRecallResult",
    "KnowledgeRecallSourceType",
    "ManagedKnowledgeMutationResult",
    "ManagedKnowledgeMutationStatus",
]
