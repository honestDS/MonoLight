"""
提供微信 OpenClaw 适配器、配置及消息结果类型的统一导入入口。
通过显式公开导出供消息平台服务复用，具体协议与媒体处理保留在各实现模块。
"""

from app.adapters.weixin_openclaw.adapter import WeixinOpenClawAdapter
from app.adapters.weixin_openclaw.config import WeixinOpenClawConfig, default_weixin_openclaw_config, normalize_weixin_openclaw_config
from app.adapters.weixin_openclaw.constants import (
    DEFAULT_BASE_URL,
    DEFAULT_BOT_TYPE,
    DEFAULT_CDN_BASE_URL,
    DEFAULT_CHANNEL_VERSION,
)
from app.adapters.weixin_openclaw.schemas import WeixinOpenClawChatResult, WeixinOpenClawMessage

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_BOT_TYPE",
    "DEFAULT_CDN_BASE_URL",
    "DEFAULT_CHANNEL_VERSION",
    "WeixinOpenClawAdapter",
    "WeixinOpenClawChatResult",
    "WeixinOpenClawConfig",
    "WeixinOpenClawMessage",
    "default_weixin_openclaw_config",
    "normalize_weixin_openclaw_config",
]
