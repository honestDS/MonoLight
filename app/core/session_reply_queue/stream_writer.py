"""
为单次回复执行分配流事件身份，实时发布正文与推理片段并分批保存，协调控制事件、保存确认、片段撤回及恢复写入。
"""

import asyncio
import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from sqlalchemy.exc import SQLAlchemyError

from app.core.constants import (
    ERR_SESSION_REPLY_LEASE_LOST,
    SESSION_REPLY_STREAM_BATCH_INTERVAL_SECONDS,
    SESSION_REPLY_STREAM_BATCH_MAX_BYTES,
)
from app.core.crud.session.reply_stream_event import session_reply_stream_event_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.session import session_crud
from app.core.i18n import t
from app.core.log import get_logger
from app.core.notifications.protocol import Notification, NotificationResource, NotificationScope, NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.core.session_reply_queue.executor_common import _metadata_with_work_order
from app.core.utils.reply_activity import build_reply_activity, resolve_reply_event_phase
from app.core.utils.time import get_local_time

_logger = get_logger(__name__)


class SessionReplyStreamWriter:
    def __init__(
        self,
        *,
        work_id: int,
        uid: str,
        session_id: str,
        work_sequence_no: int,
        worker_id: str,
        next_sequence: int,
        session_factory: Callable[[], Any],
        publisher: Callable[[Notification], bool] | None,
        update_session_context: bool = True,
        session_token_totals: dict[str, Any] | None = None,
    ) -> None:
        """绑定工作身份、保存会话工厂和发布回调，初始化批次及片段跟踪。"""
        self._work_id = work_id
        self._uid = uid
        self._session_id = session_id
        self._work_sequence_no = work_sequence_no
        self._worker_id = worker_id
        self._next_sequence = next_sequence
        self._session_factory = session_factory
        self._publisher = publisher
        self._update_session_context = update_session_context
        self._session_token_totals = session_token_totals if session_token_totals is not None else {}
        self._execution_id = str(uuid4())
        self._pending: list[dict[str, Any]] = []
        self._pending_bytes = 0
        self._pending_event = asyncio.Event()
        self._timer_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._response_fragment_ids: dict[str, set[str]] = {}
        self._unsaved_fragment_ids: dict[str, set[str]] = {}
        self._error: BaseException | None = None
        self._closed = False

    @property
    def next_sequence(self) -> int:
        """返回下一条流事件使用的顺序号。"""
        return self._next_sequence

    def start(self) -> None:
        """启动积累片段的定时保存任务。"""
        if self._closed:
            return
        if self._error is not None:
            return
        if self._timer_task is not None and not self._timer_task.done():
            return
        self._timer_task = asyncio.create_task(
            self._timer_loop(),
            name=f"session-reply-stream-{self._work_id}",
        )

    async def publish(self, event: dict[str, Any]) -> dict[str, Any]:
        """在访问锁内按片段或控制类型处理流事件并返回准备结果。"""
        self.start()
        async with self._lock:
            self._raise_error()
            if self._closed:
                raise RuntimeError("session_reply_stream_writer_closed")

            if event.get("type") in {"content", "reasoning"}:
                return await self._append_fragment(event)
            return await self._publish_control(event)

    async def _append_fragment(self, event: dict[str, Any]) -> dict[str, Any]:
        """分配片段身份并实时发布，加入按字节阈值触发保存的批次。"""
        prepared_event = self._prepare_event(event)
        event_size = self._event_size(prepared_event)
        self._publish_event(prepared_event)
        self._track_fragment(prepared_event, unsaved=True)
        was_empty = not self._pending
        self._pending.append(prepared_event)
        self._pending_bytes += event_size
        if was_empty:
            self._pending_event.set()
        if self._pending_bytes >= SESSION_REPLY_STREAM_BATCH_MAX_BYTES:
            await self._flush_locked()
        return prepared_event

    async def _publish_control(self, event: dict[str, Any]) -> dict[str, Any]:
        """先保存积累片段，再保存并发布控制事件及回复保存确认。"""
        await self._flush_locked()
        prepared_event = None
        if event.get("type") == "response_retracted" and event.get("reason") in {
            "persistence_failed",
            "generation_discarded",
        }:
            prepared_event = self._prepare_fragment_retraction(event)
        if prepared_event is None:
            prepared_event = self._prepare_event(event)

        batch = [prepared_event]
        saved_event = self._response_saved_event(prepared_event)
        if saved_event is not None:
            batch.append(saved_event)

        try:
            live_events, persisted_events = await self._persist_with_recovery(batch, already_published=False)
        except BaseException as error:
            self._error = error
            raise
        self._publish_committed_events(live_events)
        self._publish_checkpoint(persisted_events)
        return self._returned_event(prepared_event, live_events)

    async def flush(self) -> None:
        """在访问锁内保存当前积累事件。"""
        async with self._lock:
            self._raise_error()
            if self._closed:
                return
            await self._flush_locked()

    async def close(self, abort: bool = False) -> None:
        """按关闭方式处理积累保存与待保存片段撤回，并回收定时任务。"""
        if abort:
            await self._cancel_timer()
            async with self._lock:
                await self._flush_on_abort()
                for response_id, fragment_ids in self._unsaved_fragment_ids.items():
                    self._publish_event(
                        self._unsequenced_retraction(
                            response_id=response_id,
                            fragment_ids=fragment_ids,
                        )
                    )
                self._discard_pending()
                self._response_fragment_ids.clear()
                self._unsaved_fragment_ids.clear()
                self._closed = True
            return

        failure: BaseException | None = None
        async with self._lock:
            try:
                self._raise_error()
                if not self._closed:
                    await self._flush_locked()
            except BaseException as error:
                failure = error
            finally:
                self._closed = True
        await self._cancel_timer()
        if failure is not None:
            raise failure

    async def _flush_on_abort(self) -> None:
        """在写入收尾期间尝试保存当前积累事件。"""
        if self._error is not None:
            return
        try:
            await self._flush_locked()
        except BaseException:
            pass

    async def _timer_loop(self) -> None:
        """运行定时保存流程并登记后续调用需处理的执行提示。"""
        try:
            await self._run_timer_loop()
        except asyncio.CancelledError as error:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise
            self._error = error
        except BaseException as error:
            self._error = error

    async def _run_timer_loop(self) -> None:
        """收到积累事件信号后按批次间隔触发保存。"""
        while True:
            await self._pending_event.wait()
            await asyncio.sleep(SESSION_REPLY_STREAM_BATCH_INTERVAL_SECONDS)
            await self.flush()

    async def _flush_locked(self) -> None:
        """取出当前批次并完成保存、已提交事件发布及保存位置通知。"""
        if not self._pending:
            return
        batch = list(self._pending)
        self._discard_pending()
        try:
            live_events, persisted_events = await self._persist_with_recovery(batch, already_published=True)
        except BaseException as error:
            self._error = error
            raise
        self._publish_committed_events(live_events)
        self._publish_checkpoint(persisted_events)

    async def _persist_with_recovery(
        self,
        events: list[dict[str, Any]],
        *,
        already_published: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """保存事件批次，并按数据库写入情况重建撤回与替代片段后完成恢复保存。"""
        try:
            await self._write_batch(events)
            if already_published:
                return [], events
            return events, events
        except SQLAlchemyError as error:
            _logger.warning(
                "Session reply stream batch persistence failed: error_type={}",
                type(error).__name__,
            )

        recovery_events, live_events, replacement_events, retractions = self._build_recovery_batch(
            events,
            already_published=already_published,
        )
        for retraction in retractions:
            self._publish_event(retraction)
        try:
            await self._write_batch(recovery_events)
        except SQLAlchemyError as recovery_error:
            _logger.warning(
                "Session reply stream recovery persistence failed: error_type={}",
                type(recovery_error).__name__,
            )
            raise
        self._remove_retracted_fragments(retractions)
        for replacement_event in replacement_events:
            self._track_fragment(replacement_event)
        return live_events, recovery_events

    async def _write_batch(self, events: list[dict[str, Any]]) -> None:
        """在执行占用有效时保存事件与会话用量信息，提交后登记片段已保存状态。"""
        async with self._session_factory() as db:
            try:
                claimed = await session_reply_work_item_crud.update_claimed(
                    db,
                    work_id=self._work_id,
                    worker_id=self._worker_id,
                    values={},
                    commit=False,
                )
                if not claimed:
                    raise asyncio.CancelledError(t(ERR_SESSION_REPLY_LEASE_LOST))

                for event in events:
                    if event.get("type") != "llm_request_metadata" or not self._update_session_context:
                        continue
                    await session_crud.update_llm_request_metadata(
                        db,
                        session_id=self._session_id,
                        uid=self._uid,
                        metadata=event,
                        commit=False,
                    )

                await session_reply_stream_event_crud.publish_batch(
                    db,
                    work_id=self._work_id,
                    events=events,
                    commit=False,
                )
                notify_after_commit(
                    db,
                    NotificationTopic.SESSION_REPLY_STREAM,
                    event="persisted",
                    resource_type="session_reply_work",
                    resource_id=self._work_id,
                    uid=self._uid,
                    session_id=self._session_id,
                )
                await db.commit()
                self._mark_fragments_saved(events)
            except BaseException:
                try:
                    await db.rollback()
                except Exception:
                    pass
                raise

    def _build_recovery_batch(
        self,
        events: list[dict[str, Any]],
        *,
        already_published: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """按响应重建片段撤回与替代事件，返回恢复保存批次及实时发布内容。"""
        fragments_by_response: dict[str, list[dict[str, Any]]] = {}
        for event in events:
            if event.get("type") not in {"content", "reasoning"}:
                continue
            response_id = event.get("response_id")
            if not isinstance(response_id, str) or not response_id.strip():
                continue
            fragments_by_response.setdefault(response_id, []).append(event)

        retractions: list[dict[str, Any]] = []
        for response_id, fragments in fragments_by_response.items():
            retractions.append(
                self._prepare_event(
                    {
                        "type": "fragments_retracted",
                        "response_id": response_id,
                        "fragment_ids": [fragment["fragment_id"] for fragment in fragments],
                        "reason": "persistence_failed",
                    }
                )
            )

        replacements: list[dict[str, Any]] = []
        for fragments in fragments_by_response.values():
            for fragment in fragments:
                replacements.append(self._prepare_event(fragment))

        additions = [*retractions, *replacements]
        recovery_events = [*events, *additions]
        live_events: list[dict[str, Any]] = []
        if not already_published:
            for event in events:
                if event.get("type") in {"content", "reasoning"}:
                    continue
                live_events.append(event)
        live_events.extend(replacements)
        return recovery_events, live_events, replacements, retractions

    def _prepare_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """分配工作、执行与事件身份，补充用量和回复活动信息。"""
        sequence_no = self._next_sequence
        self._next_sequence += 1
        prepared_event = dict(event)
        prepared_event.update(
            {
                "session_id": self._session_id,
                "work_id": self._work_id,
                "work_sequence_no": self._work_sequence_no,
                "event_sequence_no": sequence_no,
                "execution_id": self._execution_id,
                "event_id": f"{self._work_id}:{self._execution_id}:{sequence_no}",
            }
        )

        if prepared_event.get("type") in {"content", "reasoning"}:
            prepared_event["fragment_id"] = f"{self._execution_id}:{sequence_no}"

        if prepared_event.get("type") == "llm_request_metadata":
            metadata = {**prepared_event, **self._session_token_totals}
            prepared_event = _metadata_with_work_order(
                SimpleNamespace(id=self._work_id, sequence_no=self._work_sequence_no),
                metadata,
                event_sequence_no=sequence_no,
                update_session_context=self._update_session_context,
            )
            prepared_event["type"] = "llm_request_metadata"
            prepared_event["session_id"] = self._session_id
            prepared_event["execution_id"] = self._execution_id
            prepared_event["event_id"] = f"{self._work_id}:{self._execution_id}:{sequence_no}"

        activity_phase = resolve_reply_event_phase(prepared_event.get("type"), prepared_event.get("phase"))
        if activity_phase is not None:
            prepared_event["reply_activity"] = build_reply_activity(
                phase=activity_phase,
                work_id=self._work_id,
                work_sequence_no=self._work_sequence_no,
                event_sequence_no=sequence_no,
                updated_at=get_local_time(),
            )
        return prepared_event

    def _prepare_fragment_retraction(self, event: dict[str, Any]) -> dict[str, Any]:
        """将整条回复撤回请求转换为已跟踪片段的撤回事件。"""
        response_id = event.get("response_id")
        fragment_ids: set[str] = set()
        if isinstance(response_id, str):
            fragment_ids = self._response_fragment_ids.get(response_id, set())
        retraction_event = {
            "type": "fragments_retracted",
            "response_id": response_id,
            "fragment_ids": sorted(fragment_ids),
            "reason": event.get("reason"),
        }
        return self._prepare_event(retraction_event)

    def _response_saved_event(self, turn_end: dict[str, Any]) -> dict[str, Any] | None:
        """为已保存助手消息的轮次结束事件生成回复保存确认。"""
        if turn_end.get("type") != "turn_end":
            return None
        message_id = turn_end.get("message_id")
        if not isinstance(message_id, int) or isinstance(message_id, bool) or message_id <= 0:
            return None
        return self._prepare_event(
            {
                "type": "response_saved",
                "response_id": turn_end.get("response_id"),
                "message_id": message_id,
                "through_event_sequence_no": turn_end["event_sequence_no"],
            }
        )

    def _unsequenced_retraction(self, *, response_id: str, fragment_ids: set[str]) -> dict[str, Any]:
        """构建带独立事件身份的收尾片段撤回通知。"""
        return {
            "type": "fragments_retracted",
            "session_id": self._session_id,
            "work_id": self._work_id,
            "work_sequence_no": self._work_sequence_no,
            "execution_id": self._execution_id,
            "event_id": f"{self._work_id}:{self._execution_id}:abort:{uuid4().hex}",
            "response_id": response_id,
            "fragment_ids": sorted(fragment_ids),
            "reason": "aborted",
        }

    def _publish_committed_events(self, events: list[dict[str, Any]]) -> None:
        """发布已保存事件并按撤回或回复保存确认更新片段跟踪。"""
        for event in events:
            self._publish_event({**event, "persisted": True})
            if event.get("type") == "fragments_retracted":
                self._remove_retracted_fragments([event])
                continue
            if event.get("type") != "response_saved":
                continue
            response_id = event.get("response_id")
            if isinstance(response_id, str):
                self._response_fragment_ids.pop(response_id, None)
                self._unsaved_fragment_ids.pop(response_id, None)

    def _track_fragment(self, event: dict[str, Any], *, unsaved: bool = False) -> None:
        """按响应登记片段身份，并按保存阶段跟踪待保存范围。"""
        response_id = event.get("response_id")
        if not isinstance(response_id, str) or not response_id.strip():
            return
        fragment_id = event.get("fragment_id")
        if not isinstance(fragment_id, str) or not fragment_id:
            return
        self._response_fragment_ids.setdefault(response_id, set()).add(fragment_id)
        if not unsaved:
            return
        self._unsaved_fragment_ids.setdefault(response_id, set()).add(fragment_id)

    def _mark_fragments_saved(self, events: list[dict[str, Any]]) -> None:
        """从待保存范围中释放当前批次已保存的响应片段。"""
        for event in events:
            if event.get("type") not in {"content", "reasoning"}:
                continue
            response_id = event.get("response_id")
            if not isinstance(response_id, str):
                continue
            fragment_id = event.get("fragment_id")
            if not isinstance(fragment_id, str):
                continue
            self._remove_fragment_ids(self._unsaved_fragment_ids, response_id, [fragment_id])

    def _remove_retracted_fragments(self, events: list[dict[str, Any]]) -> None:
        """从响应与待保存跟踪中移除已撤回片段。"""
        for event in events:
            response_id = event.get("response_id")
            if not isinstance(response_id, str):
                continue
            retracted_ids = event.get("fragment_ids")
            if not isinstance(retracted_ids, list):
                continue
            self._remove_fragment_ids(self._response_fragment_ids, response_id, retracted_ids)
            self._remove_fragment_ids(self._unsaved_fragment_ids, response_id, retracted_ids)

    def _remove_fragment_ids(self, tracked_fragments: dict[str, set[str]], response_id: str, removed_ids: list[Any]) -> None:
        """从指定响应跟踪中移除给定片段，并释放空集合。"""
        fragment_ids = tracked_fragments.get(response_id)
        if fragment_ids is None:
            return
        fragment_ids.difference_update(item for item in removed_ids if isinstance(item, str))
        if fragment_ids:
            return
        tracked_fragments.pop(response_id, None)

    def _publish_checkpoint(self, events: list[dict[str, Any]]) -> None:
        """发布当前批次最高已保存事件位置，供读取侧核对历史。"""
        if not events:
            return
        persisted_sequence_no = max(event["event_sequence_no"] for event in events)
        self._publish_event(
            {
                "type": "stream_checkpoint",
                "session_id": self._session_id,
                "work_id": self._work_id,
                "work_sequence_no": self._work_sequence_no,
                "execution_id": self._execution_id,
                "event_id": f"{self._work_id}:{self._execution_id}:checkpoint:{persisted_sequence_no}",
                "persisted_sequence_no": persisted_sequence_no,
            }
        )

    def _publish_event(self, event: dict[str, Any]) -> None:
        """将事件包装为工作范围的实时通知并交给发布回调。"""
        if self._publisher is None:
            return
        try:
            notification = Notification(
                topic=NotificationTopic.SESSION_REPLY_STREAM,
                event="event",
                source=self._worker_id,
                scope=NotificationScope(uid=self._uid, session_id=self._session_id),
                resource=NotificationResource(type="session_reply_work", id=str(self._work_id)),
                data={"event": event},
            )
            enqueued = self._publisher(notification)
        except Exception as error:
            _logger.warning(
                "Session reply stream notification enqueue failed: error_type={}",
                type(error).__name__,
            )
            return
        if not enqueued:
            _logger.warning("Session reply stream notification enqueue rejected")

    def _returned_event(self, prepared_event: dict[str, Any], live_events: list[dict[str, Any]]) -> dict[str, Any]:
        """按实际发布结果或准备内容返回本次对应事件。"""
        event_type = prepared_event.get("type")
        response_id = prepared_event.get("response_id")
        for event in reversed(live_events):
            if event.get("type") != event_type or event.get("response_id") != response_id:
                continue
            return event
        return prepared_event

    def _event_size(self, event: dict[str, Any]) -> int:
        """计算事件 UTF-8 JSON 编码大小，供批次预算使用。"""
        return len(
            json.dumps(
                event,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        )

    def _discard_pending(self) -> None:
        """清空积累事件和字节统计并重置保存唤醒。"""
        self._pending.clear()
        self._pending_bytes = 0
        self._pending_event.clear()

    def _raise_error(self) -> None:
        """将已记录的写入处理原因交给调用方。"""
        if self._error is not None:
            raise self._error

    async def _cancel_timer(self) -> None:
        """结束并回收定时保存任务。"""
        task = self._timer_task
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        self._timer_task = None


__all__ = ["SessionReplyStreamWriter"]
