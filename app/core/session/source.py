"""
识别 Web 会话来源，并依据来源与流式请求确定工具调用的默认展示设置。
"""

WEB_SESSION_SOURCES = frozenset({"http", "ws"})


def is_web_session_source(source: str | None) -> bool:
    """按默认 HTTP 来源判断会话是否属于 Web 入口。"""
    return (source or "http") in WEB_SESSION_SOURCES


def default_show_tool_calls_for_source(source: str | None, *, stream_requested: bool | None = None) -> bool:
    """根据 Web 来源或流式请求决定默认工具展示开关。"""
    return is_web_session_source(source) or bool(stream_requested)
