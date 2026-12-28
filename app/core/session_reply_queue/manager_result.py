"""
提供回复工作状态、完成结果和会话流的查询与等待，协同持久化历史及实时通知按工作顺序恢复交付。
"""

import asyncio
from contextlib import AsyncExitStack
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_SESSION_REPLY_WORK_ENDED,
    ERR_SESSION_REPLY_WORK_NOT_FOUND,
    NOTIFICATION_RECONCILE_INTERVAL_SECONDS,
)
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_stream_event import session_reply_stream_event_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.session import session_crud
from app.core.exceptions import ResourceNotFoundException
from app.core.i18n import t
from app.core.notifications.stream import NotificationStreamInbox
from app.core.utils.time import to_timestamp
from app.models.message import Message, MessageRole, MessageType
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
)

from .manager_common import (
    WORK_RESULT_POLL_INTERVAL_SECONDS,
    _get_work_failure_content,
    _raise_work_failure,
    build_identified_work_response,
    build_session_reply_work_event_id,
    get_work_request_ids,
)
from .stream_hub import SessionReplyStreamHub
from .stream_reader import merge_session_reply_stream

__all__ = [
    "SessionReplyResult",
]


class SessionReplyResult:
    async def _get_turn_message_types(
        self,
        db: AsyncSession,
        events: list[SessionReplyStreamEvent],
        work: SessionReplyWorkItem,
    ) -> dict[int, MessageType]:
        """汇总轮次结束事件引用的助手消息类型，供流恢复展示。"""
        message_ids: set[int] = set()
        for item in events:
            message_id = item.event.get("message_id")
            if item.event.get("type") == "turn_end" and type(message_id) is int:
                message_ids.add(message_id)
        return await message_crud.get_session_assistant_message_types(
            db,
            uid=work.uid,
            session_id=work.session_id,
            message_ids=message_ids,
        )

    async def get_work_status(
        self,
        db: AsyncSession,
        work_id: int,
        *,
        uid: str,
        is_admin: bool = False,
    ) -> dict:
        """核对访问范围并读取合并目标的状态、结果及可展示工具回执。"""
        original_work = await session_reply_work_item_crud.get(db, work_id)
        if original_work is None or (not is_admin and original_work.uid != uid):
            raise ResourceNotFoundException(ERR_SESSION_REPLY_WORK_NOT_FOUND)

        work = await session_reply_work_item_crud.resolve_merged_target(db, work_id)
        if work is None or work.uid != original_work.uid or work.session_id != original_work.session_id:
            raise ResourceNotFoundException(ERR_SESSION_REPLY_WORK_NOT_FOUND)
        message_work_id = await session_reply_work_item_crud.get_message_work_id(db, work)

        response = None
        if work.status == SessionReplyWorkStatus.SUCCEEDED:
            execution_response = (work.execution_state or {}).get("response")
            if isinstance(execution_response, dict):
                if message_work_id is not None:
                    execution_response = {**execution_response, "history": []}
                response = build_identified_work_response(work, execution_response)

        error = None
        if work.status == SessionReplyWorkStatus.FAILED:
            error = await _get_work_failure_content(db, work)
        elif work.status == SessionReplyWorkStatus.CANCELLED:
            error = work.error or t(ERR_SESSION_REPLY_WORK_ENDED, status=work.status)

        session_events: list[dict[str, Any]] = []
        if message_work_id is None:
            session = await session_crud.get_by_session_id(db, work.session_id)
        if message_work_id is None and session is not None and session.uid == work.uid and session.show_tool_calls is True:
            execution_state = work.execution_state if isinstance(work.execution_state, dict) else {}
            raw_message_ids = execution_state.get("external_tool_result_message_ids")
            message_ids: list[int] = []
            seen_message_ids: set[int] = set()
            if isinstance(raw_message_ids, list):
                for message_id in raw_message_ids:
                    if isinstance(message_id, int) and not isinstance(message_id, bool) and message_id > 0 and message_id not in seen_message_ids:
                        seen_message_ids.add(message_id)
                        message_ids.append(message_id)

            rows: list[dict[str, Any]] = []
            for message_id in message_ids:
                message = await message_crud.get(db, message_id)
                if message is None or message.uid != work.uid or message.session_id != work.session_id or message.profile_id != work.profile_id:
                    continue
                if message.type == MessageType.BACKGROUND_TASK_RESULT:
                    rows.append(
                        {
                            "id": message.id,
                            "db_id": message.id,
                            "role": "assistant",
                            "type": MessageType.BACKGROUND_TASK_RESULT.value,
                            "content": message.content,
                            "created_at": to_timestamp(message.created_at) if message.created_at is not None else None,
                        }
                    )
                    continue
                if message.role != MessageRole.TOOL or message.type != MessageType.TOOL_RESULT:
                    continue
                rows.append(
                    {
                        "id": message.id,
                        "db_id": message.id,
                        "role": "tool",
                        "type": "tool_result",
                        "content": message.content,
                        "created_at": to_timestamp(message.created_at) if message.created_at is not None else None,
                    }
                )
            if rows:
                session_events = [
                    {
                        "type": "tool_results_update",
                        "session_id": work.session_id,
                        "work_id": work.id,
                        "messages": rows,
                    }
                ]

        return {
            "work_id": work_id,
            "resolved_work_id": work.id,
            "work_sequence_no": work.sequence_no,
            "session_id": work.session_id,
            "status": work.status.value,
            "request_ids": get_work_request_ids(work),
            "result_message_id": work.result_message_id,
            "response": response,
            "error": error,
            **({"session_events": session_events} if session_events else {}),
        }

    async def wait_for_session_stream(
        self,
        *,
        uid: str,
        session_id: str,
        history_message_id: int = 0,
        after_work_sequence_no: int = 0,
        interactive_only: bool = False,
        delivered_event_sequence_by_work_id: dict[int, int] | None = None,
        stream_hub: SessionReplyStreamHub | None = None,
        stream_inbox: NotificationStreamInbox | None = None,
    ):
        """为会话建立可选实时订阅并持续返回续读事件。"""
        async with AsyncExitStack() as stack:
            if stream_inbox is None and stream_hub is not None:
                stream_inbox = await stack.enter_async_context(stream_hub.subscribe(uid, session_id))
            async for event in self._wait_for_session_stream(
                uid=uid,
                session_id=session_id,
                history_message_id=history_message_id,
                after_work_sequence_no=after_work_sequence_no,
                interactive_only=interactive_only,
                delivered_event_sequence_by_work_id=delivered_event_sequence_by_work_id,
                stream_inbox=stream_inbox,
            ):
                yield event

    async def _wait_for_session_stream(
        self,
        *,
        uid: str,
        session_id: str,
        history_message_id: int,
        after_work_sequence_no: int,
        interactive_only: bool,
        delivered_event_sequence_by_work_id: dict[int, int] | None,
        stream_inbox: NotificationStreamInbox | None,
    ):
        """按工作先后顺序续读会话回复并维护已交付事件位置。"""
        from app.providers.database import AsyncSessionLocal

        if delivered_event_sequence_by_work_id is None:
            delivered_event_sequence_by_work_id = {}
        while True:
            async with AsyncSessionLocal() as db:
                work = await session_reply_work_item_crud.get_next_for_session_resume(
                    db,
                    uid=uid,
                    session_id=session_id,
                    history_message_id=history_message_id,
                    after_sequence_no=after_work_sequence_no,
                    interactive_only=interactive_only,
                )
                resume_after_sequence_no = (
                    await session_reply_stream_event_crud.get_latest_resume_boundary_sequence(
                        db,
                        work_id=work.id,
                        history_message_id=history_message_id,
                    )
                    if work is not None and work.id is not None
                    else 0
                )
            if work is None or work.id is None:
                return

            resume_after_sequence_no = max(
                resume_after_sequence_no,
                delivered_event_sequence_by_work_id.get(work.id, 0),
            )
            after_work_sequence_no = work.sequence_no
            wait_for_stream_kwargs: dict[str, Any] = {
                "after_sequence_no": resume_after_sequence_no,
                "resume_mode": True,
                "history_message_id": history_message_id,
                "through_work_sequence_no": work.sequence_no,
                "include_turn_message_types": True,
            }
            if stream_inbox is not None:
                wait_for_stream_kwargs["stream_inbox"] = stream_inbox
            async for event in self.wait_for_stream(
                work.id,
                **wait_for_stream_kwargs,
            ):
                response_event = dict(event)
                is_persisted_event = response_event.get("persisted") is True
                if stream_inbox is None and "persisted" not in response_event:
                    is_persisted_event = True
                event_sequence_no = response_event.get("event_sequence_no")
                if is_persisted_event and type(event_sequence_no) is int:
                    event_work_id = response_event.get("work_id", work.id)
                    if type(event_work_id) is not int:
                        event_work_id = work.id
                    delivered_sequence_no = delivered_event_sequence_by_work_id.get(event_work_id, 0)
                    if event_sequence_no <= delivered_sequence_no:
                        continue
                    delivered_event_sequence_by_work_id[event_work_id] = event_sequence_no
                response_event.setdefault("work_sequence_no", work.sequence_no)
                if "request_ids" not in response_event:
                    response_event["request_ids"] = get_work_request_ids(work)
                yield response_event

    async def wait_for_result(self, work_id: int) -> dict[str, Any]:
        """等待合并后的工作目标结束并返回带身份的结果或对应业务提示。"""
        from app.providers.database import AsyncSessionLocal

        while True:
            async with AsyncSessionLocal() as db:
                work = await session_reply_work_item_crud.resolve_merged_target(db, work_id)
                if work is None:
                    raise RuntimeError(t(ERR_SESSION_REPLY_WORK_NOT_FOUND))
                if work.status == SessionReplyWorkStatus.SUCCEEDED:
                    response = (work.execution_state or {}).get("response")
                    if isinstance(response, dict):
                        return build_identified_work_response(work, response)
                    if work.result_message_id:
                        message = await db.get(Message, work.result_message_id)
                        return build_identified_work_response(work, {"content": message.content if message else ""})
                    return build_identified_work_response(work, {"content": ""})
                if work.status == SessionReplyWorkStatus.FAILED:
                    await _raise_work_failure(db, work)
                if work.status == SessionReplyWorkStatus.CANCELLED:
                    raise RuntimeError(work.error or t(ERR_SESSION_REPLY_WORK_ENDED, status=work.status))
            await asyncio.sleep(WORK_RESULT_POLL_INTERVAL_SECONDS)

    async def wait_for_stream(
        self,
        work_id: int,
        *,
        after_sequence_no: int = 0,
        resume_mode: bool = False,
        history_message_id: int = 0,
        through_work_sequence_no: int | None = None,
        include_turn_message_types: bool = False,
        stream_inbox: NotificationStreamInbox | None = None,
    ):
        """按接入方式提供持久化事件流或与实时通知合并的回复流。"""
        if stream_inbox is None:
            async for event in self._wait_for_persisted_stream(
                work_id,
                after_sequence_no=after_sequence_no,
                resume_mode=resume_mode,
                history_message_id=history_message_id,
                through_work_sequence_no=through_work_sequence_no,
                include_turn_message_types=include_turn_message_types,
            ):
                yield event
            return

        wakeup = asyncio.Event()
        persisted_stream = self._wait_for_persisted_stream(
            work_id,
            after_sequence_no=after_sequence_no,
            resume_mode=resume_mode,
            history_message_id=history_message_id,
            through_work_sequence_no=through_work_sequence_no,
            include_turn_message_types=include_turn_message_types,
            wakeup=wakeup,
        )
        try:
            merged_stream = merge_session_reply_stream(
                persisted_stream=persisted_stream,
                inbox=stream_inbox,
                work_id=work_id,
                after_sequence_no=after_sequence_no,
                wakeup=wakeup,
            )
            try:
                async for event in merged_stream:
                    yield event
            finally:
                await merged_stream.aclose()
        finally:
            await persisted_stream.aclose()

    async def _wait_for_persisted_stream(
        self,
        work_id: int,
        *,
        after_sequence_no: int = 0,
        resume_mode: bool = False,
        history_message_id: int = 0,
        through_work_sequence_no: int | None = None,
        include_turn_message_types: bool = False,
        wakeup: asyncio.Event | None = None,
    ):
        """按事件位置读取工作历史，结合当前工作状态返回挂起、完成或结束通知。"""
        from app.providers.database import AsyncSessionLocal

        target_work_id = work_id
        while True:
            if wakeup is not None:
                wakeup.clear()
            async with AsyncSessionLocal() as db:
                work = await session_reply_work_item_crud.resolve_merged_target(db, target_work_id)
                if work is None:
                    raise RuntimeError(t(ERR_SESSION_REPLY_WORK_NOT_FOUND))
                if work.id != target_work_id:
                    target_work_id = work.id
                    after_sequence_no = (
                        await session_reply_stream_event_crud.get_latest_resume_boundary_sequence(
                            db,
                            work_id=target_work_id,
                            history_message_id=history_message_id,
                        )
                        if resume_mode
                        else 0
                    )

                if (
                    resume_mode
                    and work.status == SessionReplyWorkStatus.CANCELLED
                    and not await session_reply_stream_event_crud.has_unseen_persisted_turn(
                        db,
                        work_id=target_work_id,
                        history_message_id=history_message_id,
                    )
                ):
                    # Cancellation already covers this output; do not resume its stale tail.
                    events = []
                else:
                    events = await session_reply_stream_event_crud.list_after_sequence(
                        db,
                        work_id=target_work_id,
                        after_sequence_no=after_sequence_no,
                    )
                turn_message_types: dict[int, MessageType] = {}
                if include_turn_message_types and events:
                    turn_message_types = await self._get_turn_message_types(db, events, work)
                for item in events:
                    event = item.event
                    event_work_sequence_no = event.get("work_sequence_no")
                    if through_work_sequence_no is not None and type(event_work_sequence_no) is int and event_work_sequence_no > through_work_sequence_no:
                        return
                    after_sequence_no = item.sequence_no
                    message_id = event.get("message_id")
                    if event.get("type") == "turn_end" and type(message_id) is int and message_id in turn_message_types:
                        event = {**event, "message_type": str(turn_message_types[message_id])}
                    yield event

                if events:
                    continue

                # 先读完旧轮事件，再让位给新工作。
                if through_work_sequence_no is not None and work.sequence_no > through_work_sequence_no:
                    return

                if work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK:
                    yield {
                        "type": "work_suspended",
                        "work_id": target_work_id,
                        "session_id": work.session_id,
                        "work_sequence_no": work.sequence_no,
                        "request_ids": get_work_request_ids(work),
                    }
                    return

                if work.status == SessionReplyWorkStatus.SUCCEEDED:
                    response = (work.execution_state or {}).get("response")
                    if not isinstance(response, dict):
                        response = await self.wait_for_result(target_work_id)
                    identified_response = build_identified_work_response(work, response)
                    response_id = identified_response.get("response_id")
                    if not isinstance(response_id, str) or not response_id:
                        response_id = f"session-reply-work:{target_work_id}"
                    done_event = {
                        "type": "done",
                        "session_id": work.session_id,
                        "work_id": target_work_id,
                        "work_sequence_no": work.sequence_no,
                        "response_id": response_id,
                        "history": identified_response.get("history", []),
                        "files": identified_response.get("files"),
                        "response": identified_response,
                        "request_ids": get_work_request_ids(work),
                    }
                    if identified_response.get("message_id") is not None:
                        done_event["message_id"] = identified_response["message_id"]
                    yield done_event
                    return
                if work.status == SessionReplyWorkStatus.FAILED:
                    error_content = await _get_work_failure_content(db, work)
                    yield build_identified_work_response(
                        work,
                        {
                            "event_id": build_session_reply_work_event_id(work, error=True),
                            "type": "error",
                            "message": error_content,
                            "session_id": work.session_id,
                            "work_id": target_work_id,
                            "request_ids": get_work_request_ids(work),
                        },
                    )
                    return
                if work.status == SessionReplyWorkStatus.CANCELLED:
                    yield {
                        "type": "cancelled",
                        "session_id": work.session_id,
                        "work_id": target_work_id,
                        "work_sequence_no": work.sequence_no,
                        "request_ids": get_work_request_ids(work),
                    }
                    return
            if wakeup is None:
                await asyncio.sleep(WORK_RESULT_POLL_INTERVAL_SECONDS)
                continue
            try:
                await asyncio.wait_for(
                    wakeup.wait(),
                    timeout=NOTIFICATION_RECONCILE_INTERVAL_SECONDS,
                )
            except TimeoutError:
                continue
