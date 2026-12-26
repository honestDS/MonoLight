"""
承载通用后台任务角色及其独立调试启动入口。

在角色租约内恢复历史任务，运行任务管理器及公共清理协程；默认由 general 合并进程复用。
"""

import asyncio
import os

import app.warning_filters  # noqa: F401
from app.core.background_tasks.manager import BackgroundTaskManager
from app.core.background_tasks.recovery import clear_background_tasks_on_startup
from app.core.log import LogManager, get_logger
from app.core.notifications.inbox import NotificationInbox
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.runtime import create_notification_runtime
from app.core.paths import DEFAULT_LOG_FILE_PATH
from app.core.utils.context_summary.cleanup import (
    background_context_summary_cleaner,
)
from app.providers.database import engine
from app.providers.database.bootstrap import create_database_tables
from app.tasks import (
    background_audit_cleaner,
    background_file_download_token_cleaner,
    background_log_cleaner,
    background_log_file_cleaner,
    background_temp_cleaner,
)
from app.workers.lease import run_startup_cleanup, run_with_worker_lease
from app.workers.signals import install_shutdown_signal_handlers

logger = get_logger(__name__)

BACKGROUND_TASK_WORKER_NAME = "background_task"


async def run_owned_background_task_worker(
    owned_stop_event: asyncio.Event,
    *,
    inbox: NotificationInbox,
    startup_ready: asyncio.Event | None = None,
) -> None:
    # 在已持有租约期间完成任务恢复，运行任务管理与清理协程并在退出时收尾。
    await run_startup_cleanup(
        owned_stop_event,
        worker_name="background_task",
        other_worker_name="session_reply",
        cleanup=clear_background_tasks_on_startup,
    )
    if startup_ready is not None:
        startup_ready.set()

    manager = BackgroundTaskManager()
    manager.start(inbox=inbox)
    cleaner_tasks = [
        asyncio.create_task(background_log_cleaner()),
        asyncio.create_task(background_log_file_cleaner()),
        asyncio.create_task(background_temp_cleaner()),
        asyncio.create_task(background_audit_cleaner()),
        asyncio.create_task(background_file_download_token_cleaner()),
        asyncio.create_task(background_context_summary_cleaner()),
    ]
    logger.info("Background task worker started")
    try:
        await owned_stop_event.wait()
    finally:
        await manager.stop()
        for task in cleaner_tasks:
            task.cancel()
        await asyncio.gather(*cleaner_tasks, return_exceptions=True)
        logger.info("Background task worker stopped")


async def run_background_task_worker() -> None:
    # 为独立后台任务进程建立通知订阅并通过租约选举运行角色。
    stop_event = asyncio.Event()
    install_shutdown_signal_handlers(stop_event)

    await create_database_tables()

    notifications = await create_notification_runtime(
        BACKGROUND_TASK_WORKER_NAME,
        bind=engine.sync_engine,
    )
    inbox = notifications.subscribe(
        (
            NotificationTopic.BACKGROUND_TASK,
            NotificationTopic.PROFILE_CONFIG,
            NotificationTopic.SYSTEM_SETTINGS,
        )
    )

    async with notifications:

        async def _run_owned(owned_stop_event: asyncio.Event) -> None:
            # 将独立进程的通知收件箱传给已获租约的后台任务角色。
            await run_owned_background_task_worker(
                owned_stop_event,
                inbox=inbox,
            )

        await run_with_worker_lease(
            BACKGROUND_TASK_WORKER_NAME,
            stop_event,
            _run_owned,
        )


def main() -> None:
    # 配置日志并运行独立后台任务进程入口。
    LogManager.setup(
        log_path=os.getenv("LOG_FILE_PATH", str(DEFAULT_LOG_FILE_PATH)),
        level=os.getenv("LOG_LEVEL", "INFO"),
    )
    asyncio.run(run_background_task_worker())


if __name__ == "__main__":
    main()
