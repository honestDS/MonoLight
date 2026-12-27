"""统一处理重排请求、协议选择、候选文档长度控制、用量记录和结果模型转换。
具体远程协议由转换器处理。
"""

from functools import partial

from app.core.constants import ERR_LLM_UNSUPPORTED_PROTOCOL
from app.core.exceptions import LLMException
from app.core.i18n import t
from app.core.log import get_logger
from app.core.provider_usage import ProviderUsageSource, record_provider_usage
from app.core.rerank.schemas import RerankResult
from app.models.provider_usage import ProviderUsageType
from app.transformers.cohere_rerank import CohereRerankTransformer

# 单个 chunk 发送给远程 reranker 前的最大字符截断长度，防止 Payload Too Large 及过大网络开销
RERANK_MAX_DOCUMENT_CHARS = 3000

logger = get_logger(__name__)


class RerankClient:
    _transformers = {
        "cohere_rerank": CohereRerankTransformer(),
    }

    @classmethod
    def get_transformer(cls, protocol: str) -> CohereRerankTransformer:
        # 按协议选择重排转换器，未知协议报错
        transformer = cls._transformers.get(protocol.lower())
        if not transformer:
            raise LLMException(ERR_LLM_UNSUPPORTED_PROTOCOL, protocol=protocol)
        return transformer

    @staticmethod
    def _truncate_documents(documents: list[str]) -> list[str]:
        # 强制截断单个 chunk 内容长度，保护远程接口
        return [(doc or "")[:RERANK_MAX_DOCUMENT_CHARS] for doc in documents]

    @staticmethod
    async def _record_usage(
        response_model_id: str | None,
        rerank_search_units: int | None,
        *,
        model_id: str,
        protocol: str,
        usage_source: ProviderUsageSource | None,
    ) -> None:
        # 记录响应模型及重排检索用量，缺省来源以请求信息补齐
        await record_provider_usage(
            usage_type=ProviderUsageType.RERANK,
            source=usage_source if usage_source is not None else ProviderUsageSource(model_id=model_id, protocol=protocol),
            response_model_id=response_model_id,
            rerank_search_units=rerank_search_units,
        )

    @classmethod
    async def rerank_texts(
        cls,
        api_key: str,
        base_url: str,
        model_id: str,
        protocol: str,
        query: str,
        documents: list[str],
        top_n: int | None = None,
        timeout: float = 15.0,
        http_proxy: str | None = None,
        custom_headers: dict[str, str] | None = None,
        usage_source: ProviderUsageSource | None = None,
    ) -> list[RerankResult]:
        # 按协议重排候选文档，记录请求用量并返回统一相关度结果。
        # 空文档短路，避免无意义的远程调用
        if not documents:
            return []

        transformer = cls.get_transformer(protocol)
        truncated_documents = cls._truncate_documents(documents)
        record_usage = partial(
            cls._record_usage,
            model_id=model_id,
            protocol=protocol,
            usage_source=usage_source,
        )

        raw_results = await transformer.rerank_texts(
            api_key=api_key,
            base_url=base_url,
            model_id=model_id,
            query=query,
            documents=truncated_documents,
            top_n=top_n,
            timeout=timeout,
            http_proxy=http_proxy,
            custom_headers=custom_headers,
            on_usage=record_usage,
        )

        results = [RerankResult(index=item["index"], relevance_score=item["relevance_score"]) for item in raw_results]

        logger.bind(
            model_id=model_id,
            result_count=len(results),
            rerank_stage="response",
        ).info(t("LOG_RERANK_RESPONSE_FINISHED", count=len(results)))

        return results
