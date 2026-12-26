"""
为后台进程接入统一停止信号。

将系统退出信号转为异步停止事件，并兼顾事件循环与平台提供的信号接口。
"""

import asyncio
import signal


def install_shutdown_signal_handlers(stop_event: asyncio.Event) -> None:
    # 为当前事件循环注册可用的退出信号，并统一触发停止事件。
    loop = asyncio.get_running_loop()

    def request_shutdown(_signum=None, _frame=None) -> None:
        # 通过线程安全调度将系统信号转交给异步停止事件。
        loop.call_soon_threadsafe(stop_event.set)

    for signal_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        shutdown_signal = getattr(signal, signal_name, None)
        if shutdown_signal is None:
            continue
        try:
            loop.add_signal_handler(shutdown_signal, stop_event.set)
            continue
        except (NotImplementedError, RuntimeError):
            pass
        try:
            signal.signal(shutdown_signal, request_shutdown)
        except (OSError, RuntimeError, ValueError):
            continue
