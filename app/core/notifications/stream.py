"""Ordered publication and bounded inbox handling for streamed notifications."""

import asyncio
import base64
import json
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from uuid import uuid4

from app.core.constants import (
    NOTIFICATION_INBOX_MAX_ITEMS,
    NOTIFICATION_IO_TIMEOUT_SECONDS,
    NOTIFICATION_STREAM_CHUNK_BYTES,
    NOTIFICATION_STREAM_MAX_MESSAGE_BYTES,
    NOTIFICATION_STREAM_QUEUE_BYTES,
)
from app.core.log import get_logger
from app.core.notifications.client import NotificationClient
from app.core.notifications.inbox import NotificationBatch
from app.core.notifications.protocol import (
    Notification,
    NotificationProtocolError,
    PublishedFrame,
    PublishFrame,
    encode_frame,
)

_logger = get_logger(__name__)


@dataclass(slots=True)
class _StreamAssembly:
    header: Notification
    count: int
    chunks: list[bytes] = field(default_factory=list)
    size: int = 0


class OrderedNotificationPublisher:
    """Publish notifications in order through one reconnectable sender task."""

    def __init__(self, client: NotificationClient) -> None:
        """绑定通知客户端并初始化有序发送队列及字节统计。"""
        self._client = client
        self._queue: asyncio.Queue[tuple[Notification, bytes]] = asyncio.Queue()
        self._sender_task: asyncio.Task[None] | None = None
        self._pending_bytes = 0

    def start(self) -> None:
        """创建实时流发送任务。"""
        if self._sender_task is not None and not self._sender_task.done():
            return
        self._sender_task = asyncio.create_task(
            self._send_loop(),
            name="notification-stream-sender",
        )

    def enqueue(self, notification: Notification) -> bool:
        """序列化通知数据并按单条和队列字节预算接收待发布项。"""
        try:
            data_bytes = json.dumps(
                notification.data,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError, UnicodeError, RecursionError, OverflowError) as error:
            _logger.warning(
                "Notification stream enqueue rejected: serialization_error={}",
                type(error).__name__,
            )
            return False

        if len(data_bytes) > NOTIFICATION_STREAM_MAX_MESSAGE_BYTES:
            _logger.warning(
                "Notification stream enqueue rejected: data_bytes={}",
                len(data_bytes),
            )
            return False
        if self._pending_bytes + len(data_bytes) > NOTIFICATION_STREAM_QUEUE_BYTES:
            _logger.warning(
                "Notification stream enqueue rejected: pending_data_bytes={}",
                self._pending_bytes + len(data_bytes),
            )
            return False

        self._queue.put_nowait((notification, data_bytes))
        self._pending_bytes += len(data_bytes)
        return True

    async def flush(self) -> None:
        """等待当前发送队列全部处理完成。"""
        await self._queue.join()

    async def stop(self) -> None:
        """在收尾时限内处理发送队列并结束任务、释放积累项。"""
        task = self._sender_task
        if task is None:
            self._discard_queued_items()
            return

        try:
            await asyncio.wait_for(
                self._queue.join(),
                timeout=NOTIFICATION_IO_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            pass

        if not task.done():
            task.cancel()

        try:
            await task
        except asyncio.CancelledError:
            pass
        finally:
            self._sender_task = None
            self._discard_queued_items()

    async def _send_loop(self) -> None:
        """依次取得队列项并交给连接发送流程。"""
        while True:
            item = await self._queue.get()
            await self._send_connection(item)

    async def _send_connection(self, item: tuple[Notification, bytes]) -> None:
        """通过当前发布连接顺序处理通知并完成队列项记账。"""
        current_item: tuple[Notification, bytes] | None = item
        try:
            async with self._client.publisher() as publish:
                while True:
                    try:
                        await self._publish_notification(
                            publish,
                            current_item[0],
                            current_item[1],
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:
                        _logger.warning(
                            "Notification stream publish failed: error_type={}",
                            type(error).__name__,
                        )
                        self._finish_item(current_item)
                        current_item = None
                        break

                    self._finish_item(current_item)
                    current_item = None
                    current_item = await self._queue.get()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            _logger.warning(
                "Notification stream connection failed: error_type={}",
                type(error).__name__,
            )
        finally:
            if current_item is not None:
                self._finish_item(current_item)

    async def _publish_notification(
        self,
        publish: Callable[[Notification], Awaitable[PublishedFrame]],
        notification: Notification,
        data_bytes: bytes,
    ) -> None:
        """按帧大小选择整条通知发送或分包发送。"""
        try:
            encode_frame(PublishFrame(notification=notification))
        except NotificationProtocolError as error:
            if error.code != "frame_too_large":
                raise
            await self._publish_chunks(publish, notification, data_bytes)
            return

        await publish(notification)

    async def _publish_chunks(
        self,
        publish: Callable[[Notification], Awaitable[PublishedFrame]],
        notification: Notification,
        data_bytes: bytes,
    ) -> None:
        """按字节切分通知数据并以共同关联标识顺序发送分包。"""
        correlation_id = str(uuid4())
        chunk_count = (len(data_bytes) + NOTIFICATION_STREAM_CHUNK_BYTES - 1) // NOTIFICATION_STREAM_CHUNK_BYTES

        for index in range(chunk_count):
            start = index * NOTIFICATION_STREAM_CHUNK_BYTES
            end = start + NOTIFICATION_STREAM_CHUNK_BYTES
            encoded_chunk = base64.b64encode(data_bytes[start:end]).decode("ascii")
            chunk_notification = notification.model_copy(
                update={
                    "notification_id": str(uuid4()),
                    "correlation_id": correlation_id,
                    "data": {
                        "stream_chunk": encoded_chunk,
                        "index": index,
                        "count": chunk_count,
                    },
                }
            )
            await publish(chunk_notification)

    def _finish_item(self, item: tuple[Notification, bytes]) -> None:
        """扣减待发送字节并完成队列项计数。"""
        self._pending_bytes -= len(item[1])
        self._queue.task_done()

    def _discard_queued_items(self) -> None:
        """释放积累队列项并同步发送计数。"""
        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            self._finish_item(item)


class NotificationStreamInbox:
    """Keep ordered notification deliveries and reassemble bounded stream chunks."""

    def __init__(self) -> None:
        """初始化顺序通知、分包组装缓存与字节预算状态。"""
        self._event = asyncio.Event()
        self._notifications: list[tuple[Notification, int]] = []
        self._stream_chunks: dict[tuple[str, str], _StreamAssembly] = {}
        self._buffered_bytes = 0
        self._full_scan = True
        self._event.set()

    def wake(self, notification: Notification | None = None) -> None:
        """接收普通通知或分包，或重置缓存并触发全量核对。"""
        if notification is None:
            self._notifications.clear()
            self._stream_chunks.clear()
            self._buffered_bytes = 0
            self._full_scan = True
            self._event.set()
            return

        if "stream_chunk" in notification.data:
            self._wake_chunk(notification)
            return

        self._wake_notification(notification)

    def take(self) -> NotificationBatch:
        """返回已组装通知批次并释放对应接收字节额度。"""
        full_scan = self._full_scan
        notifications = tuple(item[0] for item in self._notifications)
        for _, data_size in self._notifications:
            self._buffered_bytes -= data_size
        self._notifications.clear()
        self._full_scan = False
        self._event.clear()
        return NotificationBatch(full_scan=full_scan, notifications=notifications)

    async def wait(self, timeout: float | None) -> bool:
        """等待通知到达并返回唤醒结果。"""
        if timeout is None:
            await self._event.wait()
            return True

        try:
            await asyncio.wait_for(self._event.wait(), max(0, timeout))
        except TimeoutError:
            return False
        return True

    def _wake_notification(self, notification: Notification) -> None:
        """校验普通通知大小和接收额度后按序入箱。"""
        try:
            data_bytes = json.dumps(
                notification.data,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError, UnicodeError, RecursionError, OverflowError):
            self._overflow()
            return

        if len(self._notifications) >= NOTIFICATION_INBOX_MAX_ITEMS:
            self._overflow()
            return
        if len(data_bytes) > NOTIFICATION_STREAM_MAX_MESSAGE_BYTES:
            self._overflow()
            return
        if self._buffered_bytes + len(data_bytes) > NOTIFICATION_STREAM_QUEUE_BYTES:
            self._overflow()
            return

        self._notifications.append((notification, len(data_bytes)))
        self._buffered_bytes += len(data_bytes)
        self._event.set()

    def _wake_chunk(self, notification: Notification) -> None:
        """校验分包字段、顺序和预算，集齐后还原通知数据并唤醒消费者。"""
        chunk_data = notification.data
        if set(chunk_data) != {"stream_chunk", "index", "count"}:
            self._overflow()
            return

        encoded_chunk = chunk_data["stream_chunk"]
        index = chunk_data["index"]
        count = chunk_data["count"]
        if type(encoded_chunk) is not str or type(index) is not int or type(count) is not int:
            self._overflow()
            return
        if notification.correlation_id is None or count < 1 or index < 0 or index >= count:
            self._overflow()
            return

        maximum_count = (NOTIFICATION_STREAM_MAX_MESSAGE_BYTES + NOTIFICATION_STREAM_CHUNK_BYTES - 1) // NOTIFICATION_STREAM_CHUNK_BYTES
        if count > maximum_count:
            self._overflow()
            return

        maximum_encoded_bytes = 4 * ((NOTIFICATION_STREAM_CHUNK_BYTES + 2) // 3)
        if len(encoded_chunk) > maximum_encoded_bytes:
            self._overflow()
            return

        try:
            decoded_chunk = base64.b64decode(encoded_chunk, validate=True)
        except (ValueError, UnicodeError, TypeError):
            self._overflow()
            return

        if len(decoded_chunk) < 1 or len(decoded_chunk) > NOTIFICATION_STREAM_CHUNK_BYTES:
            self._overflow()
            return
        if index < count - 1 and len(decoded_chunk) != NOTIFICATION_STREAM_CHUNK_BYTES:
            self._overflow()
            return

        key = (notification.source, notification.correlation_id)
        assembly = self._stream_chunks.get(key)
        if assembly is None and index != 0:
            self._overflow()
            return
        if assembly is not None and assembly.count != count:
            self._overflow()
            return
        if assembly is not None and not self._same_header(assembly.header, notification):
            self._overflow()
            return
        if assembly is not None and index != len(assembly.chunks):
            self._overflow()
            return
        if self._buffered_bytes + len(decoded_chunk) > NOTIFICATION_STREAM_QUEUE_BYTES:
            self._overflow()
            return

        if assembly is None:
            assembly = _StreamAssembly(header=notification, count=count)
            self._stream_chunks[key] = assembly
        assembly.chunks.append(decoded_chunk)
        assembly.size += len(decoded_chunk)
        self._buffered_bytes += len(decoded_chunk)

        if len(assembly.chunks) != assembly.count:
            return
        if len(self._notifications) >= NOTIFICATION_INBOX_MAX_ITEMS:
            self._overflow()
            return

        self._stream_chunks.pop(key)
        raw_data = b"".join(assembly.chunks)
        if len(raw_data) > NOTIFICATION_STREAM_MAX_MESSAGE_BYTES:
            self._overflow()
            return

        try:
            data = json.loads(
                raw_data.decode("utf-8"),
                parse_float=self._parse_finite_json_float,
                parse_constant=self._reject_json_constant,
            )
        except (ValueError, TypeError, UnicodeError, RecursionError):
            self._overflow()
            return
        if type(data) is not dict:
            self._overflow()
            return

        restored_notification = assembly.header.model_copy(update={"data": data})
        self._notifications.append((restored_notification, assembly.size))
        self._event.set()

    @staticmethod
    def _same_header(first: Notification, next_notification: Notification) -> bool:
        """核对分包的主题、事件、来源、时间与资源范围一致。"""
        return (
            first.topic,
            first.event,
            first.source,
            first.occurred_at,
            first.available_at,
            first.scope,
            first.resource,
        ) == (
            next_notification.topic,
            next_notification.event,
            next_notification.source,
            next_notification.occurred_at,
            next_notification.available_at,
            next_notification.scope,
            next_notification.resource,
        )

    @staticmethod
    def _parse_finite_json_float(value: str) -> float:
        """解析分包正文中的 JSON 浮点数并校验有限数值。"""
        parsed_value = float(value)
        if not math.isfinite(parsed_value):
            raise ValueError("non-finite JSON number")
        return parsed_value

    @staticmethod
    def _reject_json_constant(value: str) -> None:
        """检查分包正文中的 JSON 数字常量并给出标准格式校验提示。"""
        raise ValueError(f"non-standard JSON number: {value}")

    def _overflow(self) -> None:
        """重置接收与组装缓存并唤醒消费者进行全量核对。"""
        self._notifications.clear()
        self._stream_chunks.clear()
        self._buffered_bytes = 0
        self._full_scan = True
        self._event.set()


__all__ = ["NotificationStreamInbox", "OrderedNotificationPublisher"]
