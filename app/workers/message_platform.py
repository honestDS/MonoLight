"""
承载消息平台轮询、发件箱交付与定时任务调度角色。
角色在租约内运行，默认由 general 合并进程复用，也保留独立调试入口。
"""

import asyncio
import os

import app.warning_filters  # noqa: F401
from app.core.background_tasks.scheduler import ScheduledTaskScheduler
from app.core.log import LogManager, get_logger
from app.core.message_platforms.manager import MessagePlatformPollingManager
from app.core.notifications.inbox import NotificationInbox
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.runtime import create_notification_runtime
from app.core.paths import DEFAULT_LOG_FILE_PATH
from app.providers.database import engine
from app.providers.database.bootstrap import create_database_tables
from app.workers.lease import run_with_worker_lease
from app.workers.signals import install_shutdown_signal_handlers

logger = get_logger(__name__)

MESSAGE_PLATFORM_WORKER_NAME = "message_platform"


async def run_owned_message_platform_worker(
    owned_stop_event: asyncio.Event,
    *,
    config_inbox: NotificationInbox,
    outbox_inbox: NotificationInbox,
    scheduled_inbox: NotificationInbox,
) -> None:
    # 在已持有角色租约时运行平台管理器与定时调度器，并在退出时停止二者。
    manager = MessagePlatformPollingManager()
    scheduler = ScheduledTaskScheduler()
    manager.start(config_inbox=config_inbox, outbox_inbox=outbox_inbox)
    scheduler.start(inbox=scheduled_inbox)
    logger.info("Background worker started")
    try:
        await owned_stop_event.wait()
    finally:
        await scheduler.stop()
        await manager.stop()
        logger.info("Background worker stopped")


async def run_message_platform_worker() -> None:
    # 为独立消息平台进程接入通知并通过租约运行角色。
    stop_event = asyncio.Event()
    install_shutdown_signal_handlers(stop_event)

    await create_database_tables()

    notifications = await create_notification_runtime(
        MESSAGE_PLATFORM_WORKER_NAME,
        bind=engine.sync_engine,
    )
    config_inbox = notifications.subscribe((NotificationTopic.MESSAGE_PLATFORM,))
    outbox_inbox = notifications.subscribe((NotificationTopic.OUTBOX, NotificationTopic.SESSION_REPLY))
    scheduled_inbox = notifications.subscribe((NotificationTopic.SCHEDULED_TASK,))

    async with notifications:

        async def _run_owned(owned_stop_event: asyncio.Event) -> None:
            # 将配置、发件箱及定时任务通知交给已获租约的平台角色。
            await run_owned_message_platform_worker(
                owned_stop_event,
                config_inbox=config_inbox,
                outbox_inbox=outbox_inbox,
                scheduled_inbox=scheduled_inbox,
            )

        await run_with_worker_lease(
            MESSAGE_PLATFORM_WORKER_NAME,
            stop_event,
            _run_owned,
        )


def main() -> None:
    # 配置日志并运行消息平台独立进程入口。
    LogManager.setup(
        log_path=os.getenv("LOG_FILE_PATH", str(DEFAULT_LOG_FILE_PATH)),
        level=os.getenv("LOG_LEVEL", "INFO"),
    )
    asyncio.run(run_message_platform_worker())


if __name__ == "__main__":
    main()
