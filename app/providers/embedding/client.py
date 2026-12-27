"""统一嵌入模型调用，按协议选择转换器并接入请求用量记录。

具体请求格式、批次处理与响应解析由协议转换器负责。
"""

from functools import partial
from typing import Any

from app.core.constants import ERR_LLM_UNSUPPORTED_PROTOCOL
from app.core.exceptions import LLMException
from app.core.provider_usage import ProviderUsageSource, record_provider_usage
from app.models.provider_usage import ProviderUsageType
from app.transformers.openai import OpenAIEmbeddingTransformer


class EmbeddingClient:
    _transformers = {
        "openai_embedding": OpenAIEmbeddingTransformer(),
    }

    @classmethod
    def get_transformer(cls, protocol: str) -> OpenAIEmbeddingTransformer:
        # 按不区分大小写的协议名选择嵌入转换器，未知协议报错。
        transformer = cls._transformers.get(protocol.lower())
        if not transformer:
            raise LLMException(ERR_LLM_UNSUPPORTED_PROTOCOL, protocol=protocol)
        return transformer

    @staticmethod
    async def _record_usage(
        response_model_id: str | None,
        input_tokens: int | None,
        *,
        model_id: str,
        protocol: str,
        usage_source: ProviderUsageSource | None,
    ) -> None:
        # 记录嵌入请求返回的模型标识和输入 Token 用量，缺少来源时使用请求模型信息。
        await record_provider_usage(
            usage_type=ProviderUsageType.EMBEDDING,
            source=usage_source if usage_source is not None else ProviderUsageSource(model_id=model_id, protocol=protocol),
            response_model_id=response_model_id,
            input_tokens=input_tokens,
        )

    @classmethod
    async def get_embeddings(
        cls,
        api_key: str,
        base_url: str,
        model_id: str,
        protocol: str,
        input_texts: str | list[str],
        http_proxy: str | None = None,
        custom_headers: dict[str, str] | None = None,
        usage_source: ProviderUsageSource | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # 调用指定协议嵌入接口，提取并记录用量后返回原始响应。
        transformer = cls.get_transformer(protocol)
        record_usage = partial(
            cls._record_usage,
            model_id=model_id,
            protocol=protocol,
            usage_source=usage_source,
        )
        response = await transformer.get_embeddings(
            api_key=api_key,
            base_url=base_url,
            model_id=model_id,
            input_texts=input_texts,
            http_proxy=http_proxy,
            custom_headers=custom_headers,
            **kwargs,
        )
        await record_usage(*transformer.extract_usage(response))
        return response

    @classmethod
    async def embed_texts(
        cls,
        api_key: str,
        base_url: str,
        model_id: str,
        protocol: str,
        input_texts: list[str],
        batch_size: int = 16,
        dimensions: int | None = None,
        timeout: float = 30.0,
        http_proxy: str | None = None,
        custom_headers: dict[str, str] | None = None,
        usage_source: ProviderUsageSource | None = None,
    ) -> list[list[float]]:
        # 委托转换器按批次生成文本向量并接入用量回调。
        transformer = cls.get_transformer(protocol)
        record_usage = partial(
            cls._record_usage,
            model_id=model_id,
            protocol=protocol,
            usage_source=usage_source,
        )
        return await transformer.embed_texts(
            api_key=api_key,
            base_url=base_url,
            model_id=model_id,
            input_texts=input_texts,
            batch_size=batch_size,
            dimensions=dimensions,
            timeout=timeout,
            http_proxy=http_proxy,
            custom_headers=custom_headers,
            on_usage=record_usage,
        )
