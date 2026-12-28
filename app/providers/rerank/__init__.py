"""
统一导出重排模型客户端，供检索领域调用候选文档重排能力。
协议选择、请求用量和结果转换由客户端模块实现。
"""

from app.providers.rerank.client import RerankClient

__all__ = ["RerankClient"]
