"""
提供用户名、密码、渠道基础地址和聊天模型协议的公共输入校验。
数据写入及远程模型调用由业务服务负责。
"""

import re

from pydantic_core import PydanticCustomError

from app.core.constants import (
    ERR_CHANNEL_BASE_URL_REQUIRED_FOR_MODELS,
    ERR_CHANNEL_BASE_URL_SCHEME,
    ERR_CHANNEL_CHAT_TEST_NO_MODEL_ID,
    ERR_CHANNEL_MODEL_PROTOCOL_REQUIRED,
    ERR_CHANNEL_MODEL_PROTOCOL_USAGE_INVALID,
    ERR_PASSWORD_TOO_LONG_BYTES,
    ERR_USERNAME_FORMAT,
    ERR_VALIDATION_FAILED,
)
from app.core.i18n import t
from app.models.channel import MODEL_PROTOCOLS_BY_USAGE, ModelProtocol, ModelUsage

_USERNAME_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


def validate_password(password: str, *, require_non_empty: bool = True, minimum_length: int = 8) -> str:
    # 按必填选项校验密码字符串、最小字符长度和 UTF-8 字节上限。
    if not isinstance(password, str):
        raise ValueError(t(ERR_VALIDATION_FAILED))
    if not password:
        if require_non_empty:
            raise ValueError(t("missing"))
        return password
    if len(password) < minimum_length:
        raise ValueError(t("string_too_short", min_length=minimum_length))
    if len(password.encode("utf-8")) > 72:
        raise PydanticCustomError(ERR_PASSWORD_TOO_LONG_BYTES, t(ERR_PASSWORD_TOO_LONG_BYTES))
    return password


def validate_username(username: str) -> str:
    # 校验用户名长度及允许的字母、数字、下划线和连字符。
    if not isinstance(username, str) or not username:
        raise ValueError(t("missing"))
    if len(username) < 3:
        raise ValueError(t("string_too_short", min_length=3))
    if len(username) > 50:
        raise ValueError(t("string_too_long", max_length=50))
    if _USERNAME_PATTERN.fullmatch(username) is None:
        raise ValueError(t(ERR_USERNAME_FORMAT))
    return username


def validate_base_url(base_url: str | None, *, model_ids: list[dict] | None = None) -> str | None:
    # 按模型配置检查基础地址必填，并校验 HTTP/HTTPS 前缀。
    if not isinstance(base_url, (str, type(None))):
        raise ValueError(t(ERR_VALIDATION_FAILED))
    if model_ids and not base_url:
        raise ValueError(t(ERR_CHANNEL_BASE_URL_REQUIRED_FOR_MODELS))
    if base_url and not base_url.startswith(("http://", "https://")):
        raise ValueError(t(ERR_CHANNEL_BASE_URL_SCHEME))
    return base_url


def validate_chat_model(model_id: str, protocol: ModelProtocol | str) -> tuple[str, ModelProtocol]:
    # 清理模型标识并校验协议属于聊天用途，返回规范化模型与协议。
    normalized_model_id = model_id.strip() if isinstance(model_id, str) else ""
    if not normalized_model_id:
        raise ValueError(t(ERR_CHANNEL_CHAT_TEST_NO_MODEL_ID))
    if not protocol:
        raise ValueError(t(ERR_CHANNEL_MODEL_PROTOCOL_REQUIRED))

    try:
        protocol_enum = protocol if isinstance(protocol, ModelProtocol) else ModelProtocol(protocol)
    except (TypeError, ValueError) as exc:
        raise ValueError(t(ERR_CHANNEL_MODEL_PROTOCOL_USAGE_INVALID)) from exc

    if protocol_enum not in MODEL_PROTOCOLS_BY_USAGE[ModelUsage.CHAT]:
        raise ValueError(t(ERR_CHANNEL_MODEL_PROTOCOL_USAGE_INVALID))
    return normalized_model_id, protocol_enum
