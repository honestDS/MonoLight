"""
统一导出嵌入模型客户端，供知识库与长期记忆等领域复用。
具体请求、协议选择和用量记录由客户端模块实现。
"""

from .client import EmbeddingClient

__all__ = ["EmbeddingClient"]
