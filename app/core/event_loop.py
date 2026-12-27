"""提供 Uvicorn 事件循环选择配置及 Windows Selector 事件循环工厂。

Windows 使用 Selector 事件循环工厂，其他平台交由 Uvicorn 自动选择事件循环。
"""

import asyncio
import sys

WINDOWS_SELECTOR_EVENT_LOOP_FACTORY = "app.core.event_loop:create_windows_selector_event_loop"


def get_uvicorn_loop() -> str:
    # 为 Windows 返回指定循环工厂，其余平台交由 Uvicorn 自动选择。
    if sys.platform == "win32":
        return WINDOWS_SELECTOR_EVENT_LOOP_FACTORY
    return "auto"


def create_windows_selector_event_loop() -> asyncio.SelectorEventLoop:
    # Avoids the Windows Proactor shutdown race where a remote reset can make socket.shutdown()
    # raise WinError 10054 during cleanup; this does not suppress business exceptions.
    return asyncio.SelectorEventLoop()
