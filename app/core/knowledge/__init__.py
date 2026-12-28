"""
集中导出托管知识变更服务、知识库容器获取入口与操作结果类型，供上层业务使用。
"""

from app.core.knowledge.managed import managed_knowledge_service as managed_knowledge_service
from app.core.knowledge.managed_container import ManagedKnowledgeContainerResult as ManagedKnowledgeContainerResult
from app.core.knowledge.managed_container import get_or_create_managed_knowledge_base as get_or_create_managed_knowledge_base
from app.core.knowledge.results import ManagedKnowledgeMutationResult as ManagedKnowledgeMutationResult
from app.core.knowledge.results import ManagedKnowledgeMutationStatus as ManagedKnowledgeMutationStatus

__all__ = [
    "ManagedKnowledgeMutationResult",
    "ManagedKnowledgeMutationStatus",
    "ManagedKnowledgeContainerResult",
    "get_or_create_managed_knowledge_base",
    "managed_knowledge_service",
]
