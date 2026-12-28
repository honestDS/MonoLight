"""
维护当前执行上下文的业务提示语言和日志语言，提供设置、读取及按令牌恢复入口。
"""

from contextvars import ContextVar, Token

from app.core.i18n.locale import DEFAULT_LOCALE

_current_locale: ContextVar[str] = ContextVar("current_locale", default=DEFAULT_LOCALE)
_current_log_locale: ContextVar[str | None] = ContextVar("current_log_locale", default=None)


def set_current_locale(locale: str) -> Token[str]:
    """设置当前业务提示语言并返回恢复令牌。"""
    return _current_locale.set(locale)


def reset_current_locale(token: Token[str]) -> None:
    """按令牌恢复此前的业务提示语言。"""
    _current_locale.reset(token)


def get_current_locale() -> str:
    """读取当前业务提示语言。"""
    return _current_locale.get()


def set_current_log_locale(locale: str | None) -> Token[str | None]:
    """设置当前日志语言并返回恢复令牌。"""
    return _current_log_locale.set(locale)


def reset_current_log_locale(token: Token[str | None]) -> None:
    """按令牌恢复此前的日志语言。"""
    _current_log_locale.reset(token)


def get_current_log_locale() -> str | None:
    """读取当前上下文指定的日志语言。"""
    return _current_log_locale.get()
