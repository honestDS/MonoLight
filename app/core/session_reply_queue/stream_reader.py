"""
协同读取已保存回复历史和实时通知，按执行身份与事件位置合并交付，并在保存提示或顺序变化时唤醒历史核对。
"""

import asyncio
from collections.abc import AsyncIterator

from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.stream import NotificationStreamInbox
from app.core.session_reply_queue.stream_order import StreamEventOrder


async def merge_session_reply_stream(
    *,
    persisted_stream: AsyncIterator[dict],
    inbox: NotificationStreamInbox,
    work_id: int,
    after_sequence_no: int,
    wakeup: asyncio.Event,
) -> AsyncIterator[dict]:
    """并发接收历史与实时事件，经顺序整理后交付，并协调恢复唤醒及读取任务收尾。"""
    order = StreamEventOrder(after_sequence_no)
    db_task = asyncio.create_task(anext(persisted_stream))
    live_task = asyncio.create_task(inbox.wait(None))

    try:
        while True:
            done, _ = await asyncio.wait(
                (db_task, live_task),
                return_when=asyncio.FIRST_COMPLETED,
            )

            if db_task in done:
                try:
                    event = db_task.result()
                except StopAsyncIteration:
                    return
                for ready_event in order.add(event, from_database=True):
                    yield ready_event
                db_task = asyncio.create_task(anext(persisted_stream))

            if live_task not in done:
                continue

            live_task.result()
            batch = inbox.take()
            if batch.full_scan:
                wakeup.set()

            for notification in batch.notifications:
                if notification.topic != NotificationTopic.SESSION_REPLY_STREAM:
                    wakeup.set()
                    continue

                resource = notification.resource
                if notification.event == "persisted" and resource is not None and resource.type == "session_reply_work" and resource.id == str(work_id):
                    wakeup.set()
                    continue

                data = notification.data
                if not isinstance(data, dict):
                    continue
                event = data.get("event")
                if not isinstance(event, dict):
                    continue
                if event.get("work_id") != work_id:
                    continue

                event_type = event.get("type")
                persisted_sequence_no = event.get("persisted_sequence_no")
                checkpoint_has_gap = event_type == "stream_checkpoint" and isinstance(persisted_sequence_no, int) and persisted_sequence_no > order.cursor
                if checkpoint_has_gap:
                    wakeup.set()
                if event_type == "stream_checkpoint":
                    continue
                if event_type in {"done", "error", "cancelled", "work_suspended"}:
                    continue

                for ready_event in order.add(event):
                    yield ready_event
                if order.needs_recovery:
                    wakeup.set()

            live_task = asyncio.create_task(inbox.wait(None))
    finally:
        tasks = (db_task, live_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await persisted_stream.aclose()
