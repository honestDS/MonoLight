"""
在一个进程中合并运行后台任务、消息平台与会话回复三个角色。
复用通知连接，各角色独立取得租约，并在启动清理完成后协同运行和退出。
"""

import asyncio
import os

import app.warning_filters  # noqa: F401
from app.core.log import LogManager
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.runtime import create_notification_runtime
from app.core.paths import DEFAULT_LOG_FILE_PATH
from app.providers.database import engine
from app.providers.database.bootstrap import create_database_tables
from app.workers.background_task import (
    BACKGROUND_TASK_WORKER_NAME,
    run_owned_background_task_worker,
)
from app.workers.lease import run_with_worker_lease
from app.workers.message_platform import (
    MESSAGE_PLATFORM_WORKER_NAME,
    run_owned_message_platform_worker,
)
from app.workers.session_reply import (
    SESSION_REPLY_WORKER_NAME,
    run_owned_session_reply_worker,
)
from app.workers.signals import install_shutdown_signal_handlers


async def run_general_worker() -> None:
    # 建立共享通知订阅，在启动清理完成后并行托管三个独立租约角色。
    shared_stop_event = asyncio.Event()
    startup_ready = asyncio.Event()
    install_shutdown_signal_handlers(shared_stop_event)

    await create_database_tables()
    notifications = await create_notification_runtime("general", bind=engine.sync_engine)
    background_inbox = notifications.subscribe(
        (
            NotificationTopic.BACKGROUND_TASK,
            NotificationTopic.PROFILE_CONFIG,
            NotificationTopic.SYSTEM_SETTINGS,
        )
    )
    reply_inbox = notifications.subscribe(
        (
            NotificationTopic.SESSION_REPLY,
            NotificationTopic.PROFILE_CONFIG,
            NotificationTopic.SYSTEM_SETTINGS,
        )
    )
    platform_inbox = notifications.subscribe((NotificationTopic.MESSAGE_PLATFORM,))
    outbox_inbox = notifications.subscribe(
        (
            NotificationTopic.OUTBOX,
            NotificationTopic.SESSION_REPLY,
        )
    )
    scheduled_inbox = notifications.subscribe((NotificationTopic.SCHEDULED_TASK,))

    async def _run_role(name, callback) -> None:
        # 在共享停止信号下运行一个角色，并在其退出时通知其他角色停止。
        try:
            await run_with_worker_lease(name, shared_stop_event, callback)
        finally:
            shared_stop_event.set()

    async def _run_background_task_role() -> None:
        # 取得后台任务租约并协调启动清理就绪与整体退出。
        async def _run_owned_background_task(owned_stop_event: asyncio.Event) -> None:
            # 将后台通知和启动就绪信号传给已获租约的任务角色。
            await run_owned_background_task_worker(
                owned_stop_event,
                inbox=background_inbox,
                startup_ready=startup_ready,
            )

        try:
            await run_with_worker_lease(
                BACKGROUND_TASK_WORKER_NAME,
                shared_stop_event,
                _run_owned_background_task,
            )
        finally:
            startup_ready.set()
            shared_stop_event.set()

    async def _run_session_reply_role(owned_stop_event: asyncio.Event) -> None:
        # 使用回复通知和流发布能力运行已完成启动清理的会话回复角色。
        await run_owned_session_reply_worker(
            owned_stop_event,
            inbox=reply_inbox,
            stream_publisher=notifications.publish_stream,
            startup_cleaned=True,
        )

    async def _run_message_platform_role(owned_stop_event: asyncio.Event) -> None:
        # 将平台配置、发件箱和定时任务通知交给消息平台角色。
        await run_owned_message_platform_worker(
            owned_stop_event,
            config_inbox=platform_inbox,
            outbox_inbox=outbox_inbox,
            scheduled_inbox=scheduled_inbox,
        )

    async with notifications:
        async with asyncio.TaskGroup() as task_group:
            task_group.create_task(_run_background_task_role())
            await startup_ready.wait()
            task_group.create_task(
                _run_role(
                    MESSAGE_PLATFORM_WORKER_NAME,
                    _run_message_platform_role,
                )
            )
            task_group.create_task(
                _run_role(
                    SESSION_REPLY_WORKER_NAME,
                    _run_session_reply_role,
                )
            )


def main() -> None:
    # 配置日志并运行合并后台进程。
    LogManager.setup(
        log_path=os.getenv("LOG_FILE_PATH", str(DEFAULT_LOG_FILE_PATH)),
        level=os.getenv("LOG_LEVEL", "INFO"),
    )
    asyncio.run(run_general_worker())


if __name__ == "__main__":
    main()
