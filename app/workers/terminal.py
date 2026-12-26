"""
承载交互终端会话与命令的独立后台进程。
通过通知订阅和角色租约托管终端协调器，并在退出时释放其运行资源。
"""

import asyncio
import os

import app.warning_filters  # noqa: F401
from app.core.log import LogManager, get_logger
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.runtime import create_notification_runtime
from app.core.paths import DEFAULT_LOG_FILE_PATH
from app.core.terminal.manager import terminal_worker_coordinator
from app.providers.database import engine
from app.providers.database.bootstrap import create_database_tables
from app.workers.lease import run_with_worker_lease
from app.workers.signals import install_shutdown_signal_handlers

logger = get_logger(__name__)

TERMINAL_WORKER_NAME = "terminal"


async def run_terminal_worker() -> None:
    # 建立终端通知订阅，通过运行租约托管终端协调器。
    stop_event = asyncio.Event()
    install_shutdown_signal_handlers(stop_event)
    await create_database_tables()
    notifications = await create_notification_runtime(TERMINAL_WORKER_NAME, bind=engine.sync_engine)
    inbox = notifications.subscribe((NotificationTopic.TERMINAL_SESSION, NotificationTopic.TERMINAL_COMMAND))

    async def _run_owned_worker(owned_stop_event: asyncio.Event) -> None:
        # 在已持有租约期间运行终端协调器，并在停止时完成收尾。
        terminal_worker_coordinator.start(inbox=inbox)
        logger.info("Terminal worker started")
        try:
            await owned_stop_event.wait()
        finally:
            await terminal_worker_coordinator.stop()
            logger.info("Terminal worker stopped")

    async with notifications:
        await run_with_worker_lease(
            TERMINAL_WORKER_NAME,
            stop_event,
            _run_owned_worker,
        )


def main() -> None:
    # 配置日志并运行终端托管进程。
    LogManager.setup(
        log_path=os.getenv("LOG_FILE_PATH", str(DEFAULT_LOG_FILE_PATH)),
        level=os.getenv("LOG_LEVEL", "INFO"),
    )
    asyncio.run(run_terminal_worker())


if __name__ == "__main__":
    main()
