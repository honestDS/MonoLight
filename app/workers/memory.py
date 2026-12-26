"""
承载长期记忆与知识作业的通知接入和消费进程。
同时维护检索分词缓存，并在停止时等待缓存维护及两个作业消费者退出。
"""

import asyncio
import os

import app.warning_filters  # noqa: F401
from app.core.knowledge_jobs import create_knowledge_job_consumer
from app.core.log import LogManager, get_logger
from app.core.memory_jobs import create_memory_job_consumer
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.runtime import create_notification_runtime
from app.core.paths import DEFAULT_LOG_FILE_PATH
from app.core.retrieval.maintenance import rebuild_search_token_cache
from app.providers.database import engine
from app.providers.database.bootstrap import create_database_tables
from app.workers.signals import install_shutdown_signal_handlers

logger = get_logger(__name__)

MEMORY_WORKER_NAME = "memory"


async def _rebuild_search_cache(stop_event: asyncio.Event) -> None:
    # 补齐检索分词缓存并记录维护异常。
    try:
        await rebuild_search_token_cache(stop_event)
    except Exception:
        logger.exception("Failed to rebuild search token cache")


async def run_memory_worker() -> None:
    # 建立作业通知订阅，运行记忆、知识消费者和分词缓存维护并统一收尾。
    stop_event = asyncio.Event()
    install_shutdown_signal_handlers(stop_event)
    await create_database_tables()

    notifications = await create_notification_runtime(
        MEMORY_WORKER_NAME,
        bind=engine.sync_engine,
    )
    memory_inbox = notifications.subscribe((NotificationTopic.MEMORY_JOB,))
    knowledge_inbox = notifications.subscribe((NotificationTopic.KNOWLEDGE_JOB,))
    async with notifications:
        memory_consumer = create_memory_job_consumer()
        knowledge_consumer = create_knowledge_job_consumer()
        memory_consumer.start(inbox=memory_inbox)
        knowledge_consumer.start(inbox=knowledge_inbox)
        search_cache_task = asyncio.create_task(_rebuild_search_cache(stop_event))
        logger.info(f"{MEMORY_WORKER_NAME.capitalize()} worker started")
        try:
            await stop_event.wait()
        finally:
            stop_event.set()
            await search_cache_task
            await knowledge_consumer.stop()
            await memory_consumer.stop()
            logger.info(f"{MEMORY_WORKER_NAME.capitalize()} worker stopped")


def main() -> None:
    # 配置日志并运行记忆与知识作业进程。
    LogManager.setup(
        log_path=os.getenv("LOG_FILE_PATH", str(DEFAULT_LOG_FILE_PATH)),
        level=os.getenv("LOG_LEVEL", "INFO"),
    )
    asyncio.run(run_memory_worker())


if __name__ == "__main__":
    main()
