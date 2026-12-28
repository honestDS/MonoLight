"""
统一导出图像生成客户端，为工具和其他业务入口提供模型调用能力。
协议选择、请求执行与用量记录由客户端模块实现。
"""

from .client import ImageGenerationClient

__all__ = ["ImageGenerationClient"]
