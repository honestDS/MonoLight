"""
本文件负责 OpenAI 风格嵌入请求与用量解析、分批向量生成及可选维度参数回退，
供通用嵌入客户端复用。
"""

import json
from collections.abc import Awaitable, Callable
from typing import Any

import aiohttp

from app.core.constants import (
    ERR_EMBEDDING_COUNT_MISMATCH,
    ERR_EMBEDDING_DIMENSION_MISMATCH,
    ERR_LLM_API_RESPONSE_ERROR_WITH_STATUS,
    ERR_PROFILE_EMBEDDING_CALL_FAILED,
)
from app.core.exceptions import EmbeddingException
from app.core.i18n import t
from app.core.log import get_logger
from app.core.utils.http_proxy import build_aiohttp_proxy_kwargs
from app.core.utils.model_request_headers import build_model_request_headers

from ..base import BaseEmbeddingTransformer, log_upstream_usage

logger = get_logger(__name__)


class OpenAIEmbeddingTransformer(BaseEmbeddingTransformer):
    @staticmethod
    def extract_usage(response: dict[str, Any]) -> tuple[str | None, int | None]:
        # 说明：提取响应模型与输入 Token，prompt_tokens 字段缺失时才尝试 total_tokens
        model = response.get("model")
        model = model if isinstance(model, str) else None
        usage = response.get("usage")
        if not isinstance(usage, dict):
            return model, None

        prompt_tokens = usage.get("prompt_tokens")
        if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) and prompt_tokens >= 0:
            return model, prompt_tokens

        if "prompt_tokens" not in usage:
            total_tokens = usage.get("total_tokens")
            if isinstance(total_tokens, int) and not isinstance(total_tokens, bool) and total_tokens >= 0:
                return model, total_tokens

        return model, None

    async def get_embeddings(
        self,
        api_key: str,
        base_url: str,
        model_id: str,
        input_texts: str | list[str],
        suppress_error_log: bool = False,
        timeout: float = 30.0,
        http_proxy: str | None = None,
        custom_headers: dict[str, str] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        # 说明：组装并发送嵌入请求、记录上游用量并返回原始响应
        headers = build_model_request_headers(api_key, custom_headers)

        payload = {
            "model": model_id,
            "input": input_texts,
        }
        if "dimensions" in kwargs:
            payload["dimensions"] = kwargs["dimensions"]
        if "encoding_format" in kwargs:
            payload["encoding_format"] = kwargs["encoding_format"]
        if "user" in kwargs:
            payload["user"] = kwargs["user"]

        url = f"{self._normalize_embedding_base_url(base_url)}/embeddings"
        client_timeout = aiohttp.ClientTimeout(total=timeout)
        try:
            proxy_kwargs = build_aiohttp_proxy_kwargs(http_proxy)
            async with aiohttp.ClientSession(
                timeout=client_timeout,
                connector=aiohttp.TCPConnector(ssl=False),
            ) as session:
                async with session.post(url, headers=headers, json=payload, **proxy_kwargs) as resp:
                    txt = await resp.text()
                    if resp.status != 200:
                        raise EmbeddingException(ERR_LLM_API_RESPONSE_ERROR_WITH_STATUS, status=resp.status, detail=txt)
                    response = json.loads(txt)
                    if isinstance(response, dict):
                        data = response.get("data")
                        log_upstream_usage(
                            model_id=model_id,
                            protocol="openai_embedding",
                            blocks={"usage": response.get("usage")},
                            result_count=len(data) if isinstance(data, list) else None,
                        )
                    return response
        except EmbeddingException:
            raise
        except Exception as e:
            if suppress_error_log:
                logger.bind(model_id=model_id, base_url=base_url, fallback_candidate=True).warning(t("LOG_OPENAI_EMBEDDING_OPTIONAL_PARAMS_FAILED", error=str(e)))
            else:
                logger.bind(model_id=model_id, base_url=base_url).error(t("LOG_OPENAI_EMBEDDING_FAILED", error=str(e)))
            raise EmbeddingException(ERR_PROFILE_EMBEDDING_CALL_FAILED, message=str(e))

    async def embed_texts(
        self,
        api_key: str,
        base_url: str,
        model_id: str,
        input_texts: list[str],
        batch_size: int = 16,
        dimensions: int | None = None,
        timeout: float = 30.0,
        http_proxy: str | None = None,
        custom_headers: dict[str, str] | None = None,
        on_usage: Callable[[str | None, int | None], Awaitable[None]] | None = None,
    ) -> list[list[float]]:
        # 说明：分批生成向量、回调用量并核对数量及已确认支持的指定维度
        if not input_texts:
            return []

        normalized_base_url = self._normalize_embedding_base_url(base_url)
        embeddings: list[list[float]] = []
        dimensions_supported: bool | None = None

        for start in range(0, len(input_texts), batch_size):
            batch_texts = input_texts[start : start + batch_size]
            result = await self._get_embedding_batch_with_dimension_fallback(
                api_key=api_key,
                base_url=normalized_base_url,
                model_id=model_id,
                input_texts=batch_texts,
                dimensions=dimensions,
                dimensions_supported=dimensions_supported,
                timeout=timeout,
                http_proxy=http_proxy,
                custom_headers=custom_headers,
            )

            dimensions_supported = result["dimensions_supported"]
            response = result["response"]
            if on_usage is not None:
                await on_usage(*self.extract_usage(response))
            batch_embeddings = [item["embedding"] for item in response.get("data", [])]

            if len(batch_embeddings) != len(batch_texts):
                raise EmbeddingException(ERR_EMBEDDING_COUNT_MISMATCH)
            if dimensions and dimensions_supported is True and batch_embeddings and len(batch_embeddings[0]) != dimensions:
                raise EmbeddingException(ERR_EMBEDDING_DIMENSION_MISMATCH, actual=len(batch_embeddings[0]), expected=dimensions)

            embeddings.extend(batch_embeddings)

        return embeddings

    async def _get_embedding_batch_with_dimension_fallback(
        self,
        api_key: str,
        base_url: str,
        model_id: str,
        input_texts: list[str],
        dimensions: int | None,
        dimensions_supported: bool | None,
        timeout: float = 30.0,
        http_proxy: str | None = None,
        custom_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        # 尝试指定维度；支持情况未知且请求失败时回退无维度请求，返回响应及支持标记。
        if dimensions and dimensions_supported is not False:
            try:
                response = await self.get_embeddings(
                    api_key=api_key,
                    base_url=base_url,
                    model_id=model_id,
                    input_texts=input_texts,
                    suppress_error_log=dimensions_supported is None,
                    dimensions=dimensions,
                    timeout=timeout,
                    http_proxy=http_proxy,
                    custom_headers=custom_headers,
                )
                return {"response": response, "dimensions_supported": True}
            except EmbeddingException:
                if dimensions_supported is True:
                    raise

        response = await self.get_embeddings(
            api_key=api_key,
            base_url=base_url,
            model_id=model_id,
            input_texts=input_texts,
            timeout=timeout,
            http_proxy=http_proxy,
            custom_headers=custom_headers,
        )
        return {"response": response, "dimensions_supported": False if dimensions else dimensions_supported}

    @staticmethod
    def _normalize_embedding_base_url(base_url: str) -> str:
        # 说明：去除末尾斜杠及 embeddings 端点后缀，得到基础地址
        return base_url.rstrip("/").removesuffix("/embeddings")
