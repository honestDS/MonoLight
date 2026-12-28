"""
封装微信 OpenClaw 接口与 CDN 的异步 HTTP 通信。
管理客户端连接、协议请求头与超时设置，转换接口和媒体传输错误。
"""

from __future__ import annotations

import base64
import json
import random
from typing import Any
from urllib.parse import quote

import aiohttp

from app.adapters.weixin_openclaw.config import WeixinOpenClawConfig
from app.core.constants import (
    ERR_MESSAGE_PLATFORM_TOKEN_REQUIRED,
    ERR_WEIXIN_OPENCLAW_CDN_DOWNLOAD_FAILED,
    ERR_WEIXIN_OPENCLAW_CDN_UPLOAD_FAILED,
    ERR_WEIXIN_OPENCLAW_CDN_UPLOAD_PARAM_MISSING,
    ERR_WEIXIN_OPENCLAW_REQUEST_FAILED,
    ERR_WEIXIN_OPENCLAW_SESSION_UNINITIALIZED,
)
from app.core.exceptions import BaseBusinessException
from app.core.i18n import t
from app.core.log import get_logger

logger = get_logger(__name__)


class WeixinOpenClawClient:
    def __init__(self, config: WeixinOpenClawConfig) -> None:
        # 保存接口地址、访问凭证与客户端配置，准备按需建立连接。
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self.cdn_base_url = config.cdn_base_url.rstrip("/")
        self.token = config.token.strip()
        self.session: aiohttp.ClientSession | None = None

    async def close(self) -> None:
        # 关闭并清空当前 HTTP 会话。
        if self.session is not None:
            await self.session.close()
            self.session = None

    async def ensure_session(self) -> None:
        # 按需创建带平台请求超时配置的 HTTP 会话。
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.api_timeout_ms / 1000)
            self.session = aiohttp.ClientSession(timeout=timeout)

    def build_headers(self, *, token_required: bool) -> dict[str, str]:
        # 构建协议请求头，并在需要认证时附加机器人访问凭证。
        headers = {
            "Content-Type": "application/json",
            "AuthorizationType": "ilink_bot_token",
            "X-WECHAT-UIN": base64.b64encode(str(random.getrandbits(32)).encode("utf-8")).decode("utf-8"),
        }
        if token_required:
            if not self.token:
                raise BaseBusinessException(message=ERR_MESSAGE_PLATFORM_TOKEN_REQUIRED)
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    async def request_json(
        self,
        method: str,
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        token_required: bool = True,
        timeout_ms: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        # 按接口类型设置超时并发送 JSON 请求，解析响应并报告 HTTP 或协议错误。
        await self.ensure_session()
        if self.session is None:
            raise RuntimeError(t(ERR_WEIXIN_OPENCLAW_SESSION_UNINITIALIZED))
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        request_timeout_seconds = (timeout_ms or self.config.api_timeout_ms) / 1000
        if endpoint.lstrip("/") == "ilink/bot/getupdates":
            connect_timeout_seconds = self.config.api_timeout_ms / 1000
            # 长轮询无响应属于读超时，连接阶段超时则单独识别。
            timeout = aiohttp.ClientTimeout(
                total=connect_timeout_seconds + request_timeout_seconds,
                connect=connect_timeout_seconds,
                sock_read=request_timeout_seconds,
            )
        else:
            timeout = aiohttp.ClientTimeout(total=request_timeout_seconds)
        request_headers = self.build_headers(token_required=token_required)
        if headers:
            request_headers.update(headers)
        async with self.session.request(method, url, params=params, json=payload, headers=request_headers, timeout=timeout) as response:
            text = await response.text()
            if response.status >= 400:
                raise RuntimeError(
                    t(
                        ERR_WEIXIN_OPENCLAW_REQUEST_FAILED,
                        method=method,
                        endpoint=endpoint,
                        status=response.status,
                        detail=text,
                    )
                )
            if not text:
                return {}
            result = json.loads(text)
            if isinstance(result, dict) and any(result.get(key) not in (None, "", 0, "0") for key in ("ret", "errcode")):
                logger.bind(method=method, endpoint=endpoint, status=response.status).error(text)
                raise RuntimeError(
                    t(
                        ERR_WEIXIN_OPENCLAW_REQUEST_FAILED,
                        method=method,
                        endpoint=endpoint,
                        status=response.status,
                        detail=text,
                    )
                )
            return result

    async def download_cdn_bytes(self, encrypted_query_param: str) -> bytes:
        # 从 CDN 下载媒体字节并检查 HTTP 响应状态。
        await self.ensure_session()
        if self.session is None:
            raise RuntimeError(t(ERR_WEIXIN_OPENCLAW_SESSION_UNINITIALIZED))
        timeout = aiohttp.ClientTimeout(total=self.config.api_timeout_ms / 1000)
        async with self.session.get(self.build_cdn_download_url(encrypted_query_param), timeout=timeout) as response:
            if response.status >= 400:
                detail = await response.text()
                raise RuntimeError(
                    t(
                        ERR_WEIXIN_OPENCLAW_CDN_DOWNLOAD_FAILED,
                        status=response.status,
                        detail=detail,
                    )
                )
            return await response.read()

    async def upload_cdn_bytes(self, upload_url: str, encrypted: bytes) -> str:
        # 上传加密媒体并返回响应头中的下载参数。
        await self.ensure_session()
        if self.session is None:
            raise RuntimeError(t(ERR_WEIXIN_OPENCLAW_SESSION_UNINITIALIZED))

        timeout = aiohttp.ClientTimeout(total=self.config.api_timeout_ms / 1000)
        async with self.session.post(
            upload_url,
            data=encrypted,
            headers={"Content-Type": "application/octet-stream"},
            timeout=timeout,
        ) as response:
            detail = await response.text()
            if response.status != 200:
                raise RuntimeError(
                    t(
                        ERR_WEIXIN_OPENCLAW_CDN_UPLOAD_FAILED,
                        status=response.status,
                        detail=detail,
                    )
                )
            download_param = response.headers.get("x-encrypted-param")
            if not download_param:
                raise RuntimeError(t(ERR_WEIXIN_OPENCLAW_CDN_UPLOAD_PARAM_MISSING))
            return download_param

    def build_cdn_upload_url(self, upload_param: str, file_key: str) -> str:
        # 对上传参数和文件标识编码后构造 CDN 上传地址。
        return f"{self.cdn_base_url}/upload?encrypted_query_param={quote(upload_param)}&filekey={quote(file_key)}"

    def build_cdn_download_url(self, encrypted_query_param: str) -> str:
        # 对下载参数编码后构造 CDN 下载地址。
        return f"{self.cdn_base_url}/download?encrypted_query_param={quote(encrypted_query_param)}"

    def resolve_cdn_upload_url(self, payload: dict[str, Any], file_key: str) -> str:
        # 从平台响应或其嵌套数据中解析可用上传地址。
        upload_full_url = str(payload.get("upload_full_url") or payload.get("uploadFullUrl") or "").strip()
        if upload_full_url:
            return upload_full_url

        upload_param = str(payload.get("upload_param") or payload.get("uploadParam") or "").strip()
        if upload_param:
            return self.build_cdn_upload_url(upload_param, file_key)

        nested = payload.get("data")
        if isinstance(nested, dict):
            return self.resolve_cdn_upload_url(nested, file_key)
        return ""
