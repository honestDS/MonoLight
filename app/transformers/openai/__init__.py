"""
统一导出 OpenAI 风格协议的共用基类、对话、Responses、嵌入和图像生成转换器。
具体请求构建与消息转换由对应协议子模块实现。
"""

from .base import BaseOpenAITransformer
from .chat_completions import OpenAIChatCompletionsTransformer
from .embedding import OpenAIEmbeddingTransformer
from .image_generation import OpenAIImageGenerationTransformer
from .responses import OpenAIResponsesTransformer

__all__ = [
    "BaseOpenAITransformer",
    "OpenAIChatCompletionsTransformer",
    "OpenAIResponsesTransformer",
    "OpenAIEmbeddingTransformer",
    "OpenAIImageGenerationTransformer",
]
