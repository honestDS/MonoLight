"""
集中导出语言上下文、受支持语言查询与业务文案翻译入口。
"""

from app.core.i18n.context import get_current_locale, set_current_locale
from app.core.i18n.locale import DEFAULT_LOCALE, SUPPORTED_LOCALES, get_available_locales, normalize_locale
from app.core.i18n.translator import message_platform_t, t

__all__ = ["get_current_locale", "set_current_locale", "normalize_locale", "get_available_locales", "t", "message_platform_t", "SUPPORTED_LOCALES", "DEFAULT_LOCALE"]
