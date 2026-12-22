import asyncio
import copy
import json
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlmodel import select

import app.core.terminal.watcher as watcher_module
from app.core.background_tasks import reply_trigger as reply_trigger_module
from app.core.background_tasks.external_work import cancel_origin_work_background_tasks
from app.core.background_tasks.terminal_watch_coordinator import complete_terminal_watch_round
from app.core.background_tasks.terminal_watch_reply import (
    prepare_terminal_auto_watch_resume,
    route_terminal_auto_watch_reply,
)
from app.core.constants import (
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    TERMINAL_TOOL_NAME,
    TERMINAL_WATCH_TOOL_NAME,
)
from app.core.crud.session.external_work import external_work_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.task.background import background_task_crud
from app.core.terminal import BoundedPtyOutputBuffer, TerminalOutputReadStatus, TerminalReadResult
from app.core.terminal.schemas import TerminalSessionStatus
from app.core.terminal.watch_schema import TerminalWatchRequest
from app.core.tools.terminal_watch import ensure_terminal_auto_watch
from app.core.utils.dispatcher.external_work import build_terminal_wait_response
from app.core.utils.dispatcher.save_message import save_message
from app.core.utils.dispatcher.save_tool_response import save_tool_response
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.message import InternalMessage, InternalToolCall, Message, MessageRole, MessageType
from app.models.session_event import SessionEvent
from app.models.session_reply_work_item import SessionReplySequence, SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from app.models.terminal_session import TerminalSession
from tests.integration.terminal.terminal_auto_watch_support import (
    AFTER_OFFSET,
    PROFILE_ID,
    SECOND_TERMINAL_SESSION_ID,
    SESSION_ID,
    TERMINAL_SESSION_ID,
    UID,
    _complete_auto_watch,
    _create_claimed_auto_watch,
    _create_claimed_reply_work,
    _empty_terminal_read_receipt,
    _submit_terminal_watch_subscription,
    _terminal_watch_tasks,
    terminal_auto_watch_database,
)

__all__ = ("terminal_auto_watch_database",)


@pytest.mark.asyncio
async def test_terminal_auto_watch_two_timeout_routes_keep_one_work_and_only_latest_marker(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
) -> None:
    worker_id = "terminal-auto-watch-two-timeout-worker"
    first_timeout = {"event": "timeout", "eof": False, "next_offset": 0}
    second_timeout = {"event": "timeout", "eof": False, "next_offset": 0}

    async with terminal_auto_watch_database() as db:
        work, first_task = await _create_claimed_auto_watch(db, worker_id=worker_id)
        await _complete_auto_watch(
            db,
            task=first_task,
            worker_id=worker_id,
            content=first_timeout,
        )
        first_result = copy.deepcopy(first_task.result)
        assert await route_terminal_auto_watch_reply(db, first_task)
        persisted_work = await db.get(SessionReplyWorkItem, work.id)
        assert persisted_work is not None
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING

        second_task_id = first_task.extra.get("next_auto_watch_task_id")
        assert isinstance(second_task_id, int)
        second_task = await db.get(BackgroundTask, second_task_id)
        assert second_task is not None
        await _complete_auto_watch(
            db,
            task=second_task,
            worker_id=worker_id,
            content=second_timeout,
        )
        assert await route_terminal_auto_watch_reply(db, second_task)

        await db.refresh(first_task)
        await db.refresh(second_task)
        await db.refresh(persisted_work)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert first_task.result == first_result
        assert first_task.reply_status == BackgroundTaskReplyStatus.SUCCEEDED
        assert second_task.reply_status == BackgroundTaskReplyStatus.PENDING
        pending_timeout_replies = [
            candidate
            for candidate in await _terminal_watch_tasks(db)
            if candidate.status == BackgroundTaskStatus.SUCCEEDED and candidate.reply_status == BackgroundTaskReplyStatus.PENDING and isinstance(candidate.result, dict) and isinstance(candidate.result.get("content"), dict) and candidate.result["content"].get("event") == "timeout"
        ]
        assert [candidate.id for candidate in pending_timeout_replies] == [second_task_id]
        assert len(list((await db.execute(select(SessionReplyWorkItem))).scalars().all())) == 1
        assert (
            list(
                (
                    await db.execute(
                        select(Message).where(
                            Message.session_id == SESSION_ID,
                            Message.type == MessageType.BACKGROUND_TASK_RESULT,
                        )
                    )
                )
                .scalars()
                .all()
            )
            == []
        )

        sync_tool_call = InternalToolCall(
            id="terminal-auto-watch-two-timeout-sync-call",
            name=TERMINAL_TOOL_NAME,
            arguments={
                "operation": "read",
                "terminal_session_id": TERMINAL_SESSION_ID,
                "offset": 0,
                "read_output": True,
            },
        )
        sync_tool_result = await save_tool_response(
            db,
            SESSION_ID,
            UID,
            PROFILE_ID,
            InternalMessage(
                role=MessageRole.TOOL,
                tool_call_id=sync_tool_call.id,
                content=json.dumps(_empty_terminal_read_receipt(), ensure_ascii=False),
            ),
            [],
            [],
        )
        wait_response = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=[sync_tool_call],
            tool_results=[sync_tool_result],
            response_id="terminal-auto-watch-two-timeout-sync-response",
        )
        assert wait_response is not None
        assert len(wait_response["pending_tools"]) == 1
        assert wait_response["pending_tools"][0]["task_id"] != second_task_id
        assert await external_work_crud.suspend_claimed(
            db,
            work=persisted_work,
            worker_id=worker_id,
            pending_tools=wait_response["pending_tools"],
        )
        assert await route_terminal_auto_watch_reply(db, second_task)

        persisted_work = await db.get(SessionReplyWorkItem, work.id)
        assert persisted_work is not None
        await db.refresh(persisted_work)
        assert persisted_work.status == SessionReplyWorkStatus.READY_FOR_LLM
        resume_worker_id = "terminal-auto-watch-two-timeout-resume-worker"
        claimed_work = await session_reply_work_item_crud.claim_next(
            db,
            worker_id=resume_worker_id,
            lease_seconds=300,
        )
        assert claimed_work is not None
        assert claimed_work.id == work.id
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work.id, resume_worker_id)
        assert await prepare_terminal_auto_watch_resume(db, claimed_work, resume_worker_id)

        assert await route_terminal_auto_watch_reply(db, second_task)
        assert await prepare_terminal_auto_watch_resume(db, claimed_work, resume_worker_id)

        result_markers = list(
            (
                await db.execute(
                    select(Message).where(
                        Message.session_id == SESSION_ID,
                        Message.type == MessageType.BACKGROUND_TASK_RESULT,
                    )
                )
            )
            .scalars()
            .all()
        )
        assert len(result_markers) == 1
        marker = result_markers[0]
        assert marker.role == MessageRole.USER
        marker_payload = json.loads(marker.content or "{}")
        assert marker_payload["task_id"] == second_task_id
        assert marker_payload["task"] == second_timeout
        assert first_task.result == first_result
        assert (
            list(
                (
                    await db.execute(
                        select(SessionReplyWorkItem).where(
                            SessionReplyWorkItem.session_id == SESSION_ID,
                            SessionReplyWorkItem.work_type == SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY,
                        )
                    )
                )
                .scalars()
                .all()
            )
            == []
        )
        assert len(list((await db.execute(select(SessionReplyWorkItem))).scalars().all())) == 1


@pytest.mark.parametrize("old_wait_kind", ["automatic", "subscription"])
@pytest.mark.asyncio
async def test_terminal_auto_watch_timeout_delivery_stays_independent_per_waiting_work(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    old_wait_kind: str,
) -> None:
    old_worker_id = f"terminal-auto-watch-shared-old-{old_wait_kind}"
    new_worker_id = f"terminal-auto-watch-shared-new-{old_wait_kind}"
    observer_worker_id = f"terminal-auto-watch-shared-observer-{old_wait_kind}"
    first_timeout = {"event": "timeout", "eof": False, "next_offset": 0, "observed_at": "2026-10-27T00:00:01"}
    second_timeout = {"event": "timeout", "eof": False, "next_offset": 0, "observed_at": "2026-10-27T00:00:02"}

    async with terminal_auto_watch_database() as db:
        subscriptions = []
        if old_wait_kind == "automatic":
            old_work, old_wait_task = await _create_claimed_auto_watch(db, worker_id=old_worker_id)
            old_tool_call = InternalToolCall(
                id="terminal-auto-watch-shared-old-sync-call",
                name=TERMINAL_TOOL_NAME,
                arguments={
                    "operation": "read",
                    "terminal_session_id": TERMINAL_SESSION_ID,
                    "offset": 0,
                    "read_output": True,
                },
            )
            old_body = json.dumps(_empty_terminal_read_receipt(), ensure_ascii=False)
            old_tool_result = await save_tool_response(
                db,
                SESSION_ID,
                UID,
                PROFILE_ID,
                InternalMessage(role=MessageRole.TOOL, tool_call_id=old_tool_call.id, content=old_body),
                [],
                [],
            )
            assert old_tool_result.id is not None
        else:
            old_work = await _create_claimed_reply_work(db, worker_id=old_worker_id)
            old_wait_task, old_tool_call, old_tool_result, old_body = await _submit_terminal_watch_subscription(
                db,
                tool_call_id="terminal-auto-watch-shared-old-subscription",
            )
            subscriptions.append(old_wait_task)

        old_wait_response = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=[old_tool_call],
            tool_results=[old_tool_result],
            response_id=f"terminal-auto-watch-shared-old-{old_wait_kind}-response",
        )
        assert old_wait_response is not None
        assert old_wait_response["status"] == "waiting_external_work"
        assert len(old_wait_response["pending_tools"]) == 1
        old_pending_tool = old_wait_response["pending_tools"][0]
        assert old_pending_tool["task_id"] == old_wait_task.id
        assert old_pending_tool["terminal_watch"] is True
        assert await external_work_crud.suspend_claimed(
            db,
            work=old_work,
            worker_id=old_worker_id,
            pending_tools=old_wait_response["pending_tools"],
        )

        new_work = await _create_claimed_reply_work(db, worker_id=new_worker_id)
        new_subscription, new_tool_call, new_tool_result, new_body = await _submit_terminal_watch_subscription(
            db,
            tool_call_id="terminal-auto-watch-shared-new-subscription",
        )
        subscriptions.append(new_subscription)
        new_wait_response = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=[new_tool_call],
            tool_results=[new_tool_result],
            response_id="terminal-auto-watch-shared-new-subscription-response",
        )
        assert new_wait_response is not None
        assert len(new_wait_response["pending_tools"]) == 1
        assert new_wait_response["pending_tools"][0]["task_id"] == new_subscription.id
        assert await external_work_crud.suspend_claimed(
            db,
            work=new_work,
            worker_id=new_worker_id,
            pending_tools=new_wait_response["pending_tools"],
        )

        assert old_work.id is not None and new_work.id is not None
        works = {old_work.id: old_work, new_work.id: new_work}
        await db.refresh(old_work)
        await db.refresh(new_work)
        assert all(work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK for work in works.values())
        assert all(work.merged_into_id is None for work in works.values())

        active_auto = await background_task_crud.get_active_terminal_watch(
            db,
            UID,
            SESSION_ID,
            TERMINAL_SESSION_ID,
            automatic_only=True,
        )
        assert active_auto is not None and active_auto.id is not None

        await _complete_auto_watch(db, task=active_auto, worker_id=observer_worker_id, content=first_timeout)
        first_task = active_auto
        first_result = copy.deepcopy(first_task.result)
        second_task_id = first_task.extra.get("next_auto_watch_task_id")
        assert isinstance(second_task_id, int)
        second_task = await db.get(BackgroundTask, second_task_id)
        assert second_task is not None and second_task.status == BackgroundTaskStatus.PENDING
        await _complete_auto_watch(db, task=second_task, worker_id=observer_worker_id, content=second_timeout)
        await db.refresh(first_task)
        await db.refresh(second_task)
        assert first_task.status == BackgroundTaskStatus.SUCCEEDED
        assert first_task.reply_status == BackgroundTaskReplyStatus.SUCCEEDED
        assert first_task.result == first_result
        assert second_task.status == BackgroundTaskStatus.SUCCEEDED
        assert second_task.reply_status == BackgroundTaskReplyStatus.PENDING
        assert second_task.result["content"] == second_timeout
        deliveries = second_task.extra.get("terminal_watch_deliveries")
        assert isinstance(deliveries, dict)
        assert set(deliveries) == {str(work_id) for work_id in works}
        assert all(not item["consumed"] and not item["routed"] for item in deliveries.values())

        async def result_markers() -> list[Message]:
            result = await db.execute(select(Message).where(Message.session_id == SESSION_ID, Message.type == MessageType.BACKGROUND_TASK_RESULT))
            return list(result.scalars().all())

        async def ready_work_ids() -> list[int]:
            result = await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))
            events = result.scalars().all()
            return [event.event["work_id"] for event in events if event.event.get("type") == "work_ready"]

        assert await route_terminal_auto_watch_reply(db, second_task)
        for work in works.values():
            await db.refresh(work)
        assert all(work.status == SessionReplyWorkStatus.READY_FOR_LLM for work in works.values())
        assert second_task.reply_status == BackgroundTaskReplyStatus.PENDING
        ready_ids = await ready_work_ids()
        assert sorted(ready_ids) == sorted(works)
        assert len(ready_ids) == 2
        summary_result = await db.execute(
            select(SessionReplyWorkItem.id).where(
                SessionReplyWorkItem.session_id == SESSION_ID,
                SessionReplyWorkItem.work_type == SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY,
            )
        )
        summary_ids = list(summary_result.scalars().all())
        assert summary_ids == []
        for work in works.values():
            pending = await background_task_crud.list_pending_terminal_watch_results(
                db,
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                origin_work_id=work.id,
                origin_work_identity=work.dedupe_key,
            )
            assert [task.id for task in pending] == [second_task_id]
        assert await route_terminal_auto_watch_reply(db, second_task)

        claim_order: list[int] = []
        marker_ids_by_work: dict[int, int] = {}
        has_output_waiters = bool(second_task.extra.get("output_waiters"))
        assert has_output_waiters is (old_wait_kind == "automatic")
        last_claimed_work = None
        last_claim_worker_id = ""
        for claim_index in range(2):
            claim_worker_id = f"terminal-auto-watch-shared-resume-{old_wait_kind}-{claim_index}"
            claimed_work = await session_reply_work_item_crud.claim_next(
                db,
                worker_id=claim_worker_id,
                lease_seconds=300,
            )
            assert claimed_work is not None and claimed_work.id in works
            assert claimed_work.id not in claim_order
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed_work.id, claim_worker_id)
            assert await prepare_terminal_auto_watch_resume(db, claimed_work, claim_worker_id)
            claim_order.append(claimed_work.id)
            last_claimed_work = claimed_work
            last_claim_worker_id = claim_worker_id
            markers = await result_markers()
            checkpoint = dict(await session_reply_work_item_crud.get_checkpoint(db, claimed_work.id) or {})
            pending_marker_ids = checkpoint["pending_resume_message_ids"]
            assert len(pending_marker_ids) == 1
            marker_id = pending_marker_ids[0]
            marker = next(marker for marker in markers if marker.id == marker_id)
            assert marker.id is not None
            marker_ids_by_work[claimed_work.id] = marker.id
            marker_key = f"background-task:{second_task_id}:result"
            if has_output_waiters:
                marker_key += f":{claimed_work.id}"
            assert marker.dedupe_key == marker_key
            assert len(markers) == (len(marker_ids_by_work) if has_output_waiters else 1)
            marker_payload = json.loads(marker.content or "{}")
            assert marker_payload["task_id"] == second_task_id
            assert marker_payload["task"] == second_timeout
            marker_ids_before_repeat = {item.id for item in markers}
            assert await prepare_terminal_auto_watch_resume(db, claimed_work, claim_worker_id)
            assert {item.id for item in await result_markers()} == marker_ids_before_repeat
            await db.refresh(claimed_work)
            repeated_checkpoint = dict(await session_reply_work_item_crud.get_checkpoint(db, claimed_work.id) or {})
            assert repeated_checkpoint["pending_resume_message_ids"] == [marker_id]
            await db.refresh(second_task)
            deliveries = second_task.extra["terminal_watch_deliveries"]
            assert deliveries[str(claimed_work.id)]["consumed"] is True
            if claim_index == 0:
                other_work_id = next(work_id for work_id in works if work_id != claimed_work.id)
                assert deliveries[str(other_work_id)]["consumed"] is False
                assert second_task.reply_status == BackgroundTaskReplyStatus.PENDING
                pending_other = await background_task_crud.list_pending_terminal_watch_results(
                    db,
                    uid=UID,
                    session_id=SESSION_ID,
                    profile_id=PROFILE_ID,
                    origin_work_id=other_work_id,
                    origin_work_identity=works[other_work_id].dedupe_key,
                )
                assert [task.id for task in pending_other] == [second_task_id]
                assert await session_reply_work_item_crud.mark_terminal(
                    db,
                    work_id=claimed_work.id,
                    worker_id=claim_worker_id,
                    status=SessionReplyWorkStatus.SUCCEEDED,
                )
            else:
                assert second_task.reply_status == BackgroundTaskReplyStatus.SUCCEEDED
                assert all(item["consumed"] for item in deliveries.values())

        assert len(claim_order) == 2
        assert set(claim_order) == set(works)
        assert len(set(marker_ids_by_work.values())) == (2 if has_output_waiters else 1)
        assert last_claimed_work is not None
        assert await route_terminal_auto_watch_reply(db, second_task)
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (last_claimed_work.id, last_claim_worker_id)
        assert await prepare_terminal_auto_watch_resume(db, last_claimed_work, last_claim_worker_id)
        markers = await result_markers()
        assert {marker.id for marker in markers} == set(marker_ids_by_work.values())
        final_ready_ids = await ready_work_ids()
        assert sorted(final_ready_ids) == sorted(works)
        assert len(final_ready_ids) == 2
        first_work = works[claim_order[0]]
        second_work = works[claim_order[1]]
        await db.refresh(first_work)
        await db.refresh(second_work)
        assert first_work.status == SessionReplyWorkStatus.SUCCEEDED
        assert second_work.status == SessionReplyWorkStatus.RUNNING
        await db.refresh(second_task)
        assert second_task.reply_status == BackgroundTaskReplyStatus.SUCCEEDED

        for subscription in subscriptions:
            await db.refresh(subscription)
            assert subscription.status == BackgroundTaskStatus.PENDING
        for tool_result, body in ((old_tool_result, old_body), (new_tool_result, new_body)):
            stored_result = await db.get(Message, tool_result.id)
            assert stored_result is not None
            assert InternalMessage.model_validate_json(stored_result.content or "{}").content == body

        active_auto = await background_task_crud.get_active_terminal_watch(
            db,
            UID,
            SESSION_ID,
            TERMINAL_SESSION_ID,
            automatic_only=True,
        )
        assert active_auto is not None and active_auto.status == BackgroundTaskStatus.PENDING
        active_auto_tasks = [task for task in await _terminal_watch_tasks(db) if isinstance(task.extra, dict) and task.extra.get("auto_terminal_watch") is True and task.status in {BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING}]
        assert [task.id for task in active_auto_tasks] == [active_auto.id]


@pytest.mark.asyncio
async def test_terminal_auto_watch_output_delivery_skips_unmatched_subscription_until_process_exit(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
) -> None:
    auto_worker_id = "terminal-auto-watch-output-shared-auto"
    subscription_worker_id = "terminal-auto-watch-output-shared-subscription"

    async with terminal_auto_watch_database() as db:

        async def _ready_event_ids(work_id: int) -> list[int | None]:
            events = list((await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all())
            return [event.id for event in events if isinstance(event.event, dict) and event.event.get("type") == "work_ready" and event.event.get("work_id") == work_id]

        async def _summary_work_items() -> list[SessionReplyWorkItem]:
            return list(
                (
                    await db.execute(
                        select(SessionReplyWorkItem).where(
                            SessionReplyWorkItem.session_id == SESSION_ID,
                            SessionReplyWorkItem.work_type == SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY,
                        )
                    )
                )
                .scalars()
                .all()
            )

        work_a = await _create_claimed_reply_work(db, worker_id=auto_worker_id)
        assert work_a.id is not None
        read_call = InternalToolCall(
            id="terminal-auto-watch-output-shared-read",
            name=TERMINAL_TOOL_NAME,
            arguments={
                "operation": "read",
                "terminal_session_id": TERMINAL_SESSION_ID,
                "offset": 0,
                "read_output": True,
            },
        )
        read_result = await save_tool_response(
            db,
            SESSION_ID,
            UID,
            PROFILE_ID,
            InternalMessage(
                role=MessageRole.TOOL,
                tool_call_id=read_call.id,
                content=json.dumps(_empty_terminal_read_receipt(), ensure_ascii=False),
            ),
            [],
            [],
        )
        wait_response_a = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=[read_call],
            tool_results=[read_result],
            response_id="terminal-auto-watch-output-shared-read-response",
        )
        assert wait_response_a is not None
        assert wait_response_a["status"] == "waiting_external_work"
        assert len(wait_response_a["pending_tools"]) == 1
        pending_auto = wait_response_a["pending_tools"][0]
        assert pending_auto["terminal_auto_watch"] is True
        auto_task = await db.get(BackgroundTask, pending_auto["task_id"])
        assert auto_task is not None and auto_task.id is not None
        assert auto_task.arguments["condition"] == "output"
        assert auto_task.extra["origin_work_id"] == work_a.id
        assert auto_task.extra["origin_work_identity"] == work_a.dedupe_key
        assert await external_work_crud.suspend_claimed(
            db,
            work=work_a,
            worker_id=auto_worker_id,
            pending_tools=wait_response_a["pending_tools"],
        )

        work_b = await _create_claimed_reply_work(db, worker_id=subscription_worker_id)
        assert work_b.id is not None
        subscription, subscription_call, queued_result, queued_body = await _submit_terminal_watch_subscription(
            db,
            tool_call_id="terminal-auto-watch-output-shared-subscription-call",
        )
        assert subscription.id is not None
        assert subscription.extra["origin_work_id"] == work_b.id
        assert subscription.extra["origin_work_identity"] == work_b.dedupe_key
        await db.refresh(auto_task)
        assert auto_task.extra["origin_work_id"] == work_b.id
        assert auto_task.extra["origin_work_identity"] == work_b.dedupe_key
        wait_response_b = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=[subscription_call],
            tool_results=[queued_result],
            response_id="terminal-auto-watch-output-shared-subscription-response",
        )
        assert wait_response_b is not None
        assert wait_response_b["status"] == "waiting_external_work"
        assert wait_response_b["pending_tools"][0]["task_id"] == subscription.id
        assert await external_work_crud.suspend_claimed(
            db,
            work=work_b,
            worker_id=subscription_worker_id,
            pending_tools=wait_response_b["pending_tools"],
        )

        await db.refresh(work_a)
        await db.refresh(work_b)
        assert work_a.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        assert work_b.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        assert subscription.status == BackgroundTaskStatus.PENDING

        output_content = {
            "event": "output",
            "condition": "output",
            "matched": True,
            "terminal_session_id": TERMINAL_SESSION_ID,
            "session_status": TerminalSessionStatus.RUNNING.value,
            "after_offset": 0,
            "start_offset": 0,
            "next_offset": 3,
            "latest_offset": 3,
            "output": "abc",
            "output_truncated": False,
            "eof": False,
            "matched_watch_task_ids": [],
            "watch_results": {},
        }
        await _complete_auto_watch(
            db,
            task=auto_task,
            worker_id="terminal-auto-watch-output-observer",
            content=output_content,
        )
        await db.refresh(auto_task)
        assert auto_task.status == BackgroundTaskStatus.SUCCEEDED
        assert auto_task.result is not None
        assert auto_task.result["content"] == output_content
        assert auto_task.arguments["condition"] == "output"
        assert auto_task.extra["origin_work_id"] == work_b.id
        assert auto_task.extra["origin_work_identity"] == work_b.dedupe_key
        assert set(auto_task.extra["terminal_watch_deliveries"]) == {str(work_a.id)}

        next_task_id = auto_task.extra.get("next_auto_watch_task_id")
        assert isinstance(next_task_id, int)
        process_exit_task = await db.get(BackgroundTask, next_task_id)
        assert process_exit_task is not None
        assert process_exit_task.arguments["condition"] == "process_exit"
        assert process_exit_task.extra["origin_work_id"] == work_b.id
        assert process_exit_task.extra["origin_work_identity"] == work_b.dedupe_key
        assert await route_terminal_auto_watch_reply(db, auto_task)

        await db.refresh(work_a)
        await db.refresh(work_b)
        await db.refresh(subscription)
        assert work_a.status == SessionReplyWorkStatus.READY_FOR_LLM
        assert work_b.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        assert subscription.status in {BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING}
        a_ready_event_ids = await _ready_event_ids(work_a.id)
        assert len(a_ready_event_ids) == 1
        assert await _ready_event_ids(work_b.id) == []
        assert await _summary_work_items() == []

        terminal_session = await db.get(TerminalSession, TERMINAL_SESSION_ID)
        assert terminal_session is not None
        terminal_session.status = TerminalSessionStatus.EXITED
        terminal_session.exit_code = 0
        db.add(terminal_session)
        await db.commit()
        process_exit_content = {
            "event": "process_exit",
            "eof": True,
            "next_offset": 3,
            "terminal_session_id": TERMINAL_SESSION_ID,
            "exit_code": 0,
            "session_status": TerminalSessionStatus.EXITED.value,
        }
        await _complete_auto_watch(
            db,
            task=process_exit_task,
            worker_id="terminal-auto-watch-output-exit-observer",
            content=process_exit_content,
        )
        assert process_exit_task.result is not None
        assert process_exit_task.result["content"]["completed_watch_task_ids"] == [subscription.id]
        await db.refresh(subscription)
        assert subscription.status == BackgroundTaskStatus.SUCCEEDED
        assert subscription.result is not None
        assert subscription.result["content"]["event"] == "process_exit"
        assert subscription.result["content"]["condition"] == "output_contains"
        assert subscription.result["content"]["matched"] is False

        assert await route_terminal_auto_watch_reply(db, process_exit_task)
        await db.refresh(work_a)
        await db.refresh(work_b)
        await db.refresh(process_exit_task)
        assert work_a.status == SessionReplyWorkStatus.READY_FOR_LLM
        assert work_b.status == SessionReplyWorkStatus.READY_FOR_LLM
        assert set(process_exit_task.extra["terminal_watch_deliveries"]) == {str(work_b.id)}
        b_delivery = process_exit_task.extra["terminal_watch_deliveries"][str(work_b.id)]
        assert b_delivery == {"identity": work_b.dedupe_key, "consumed": False, "routed": True}
        b_ready_event_ids = await _ready_event_ids(work_b.id)
        assert len(b_ready_event_ids) == 1
        assert await route_terminal_auto_watch_reply(db, process_exit_task)
        assert await _ready_event_ids(work_b.id) == b_ready_event_ids
        assert await _summary_work_items() == []

        stored_queued_result = await db.get(Message, queued_result.id)
        assert stored_queued_result is not None
        assert InternalMessage.model_validate_json(stored_queued_result.content or "{}").content == queued_body


@pytest.mark.asyncio
async def test_terminal_auto_watch_child_match_preserves_main_output_settle_time(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_output_time = datetime(2030, 1, 1)
    clock = {"now": first_output_time}
    buffer = BoundedPtyOutputBuffer(64)
    monkeypatch.setattr(watcher_module, "AsyncSessionLocal", terminal_auto_watch_database)
    monkeypatch.setattr(watcher_module, "get_local_time", lambda: clock["now"])

    async def _read(*, terminal_session_id: str, offset: int, max_bytes: int, **_kwargs) -> TerminalReadResult:
        read = buffer.read(offset, max_bytes)
        status = TerminalOutputReadStatus.EMPTY
        if read.data:
            status = TerminalOutputReadStatus.TRUNCATED if read.truncated else TerminalOutputReadStatus.OK
        return TerminalReadResult(
            terminal_session_id=terminal_session_id,
            read_status=status,
            requested_offset=read.requested_offset,
            start_offset=read.start_offset,
            next_offset=read.next_offset,
            oldest_available_offset=read.oldest_available_offset,
            latest_offset=read.latest_offset,
            sequence=read.sequence,
            output=read.data.decode("utf-8"),
            eof=read.eof,
        )

    monkeypatch.setattr(watcher_module, "_read", _read)

    async with terminal_auto_watch_database() as db:
        worker_a = "terminal-watch-settle-auto"
        worker_b = "terminal-watch-settle-subscription"
        work_a = await _create_claimed_reply_work(db, worker_id=worker_a)
        assert work_a.id is not None
        read_call = InternalToolCall(
            id="terminal-watch-settle-read",
            name=TERMINAL_TOOL_NAME,
            arguments={"operation": "read", "terminal_session_id": TERMINAL_SESSION_ID, "offset": 0, "read_output": True},
        )
        read_result = await save_tool_response(
            db,
            SESSION_ID,
            UID,
            PROFILE_ID,
            InternalMessage(role=MessageRole.TOOL, tool_call_id=read_call.id, content=json.dumps(_empty_terminal_read_receipt(), ensure_ascii=False)),
            [],
            [],
        )
        wait_a = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=[read_call],
            tool_results=[read_result],
            response_id="terminal-watch-settle-read-response",
        )
        assert wait_a is not None and len(wait_a["pending_tools"]) == 1
        pending_auto = wait_a["pending_tools"][0]
        assert pending_auto["terminal_auto_watch"] is True
        auto_task = await db.get(BackgroundTask, pending_auto["task_id"])
        assert auto_task is not None and auto_task.id is not None
        assert auto_task.arguments["condition"] == "output"
        assert auto_task.extra["origin_work_id"] == work_a.id
        assert await external_work_crud.suspend_claimed(db, work=work_a, worker_id=worker_a, pending_tools=wait_a["pending_tools"])

        work_b = await _create_claimed_reply_work(db, worker_id=worker_b)
        assert work_b.id is not None
        subscription, subscription_call, queued_result, _queued_body = await _submit_terminal_watch_subscription(
            db,
            tool_call_id="terminal-watch-settle-subscription",
        )
        assert subscription.id is not None
        assert subscription.arguments["condition"] == "output_contains"
        assert subscription.arguments["text"] == "never-seen"
        wait_b = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=[subscription_call],
            tool_results=[queued_result],
            response_id="terminal-watch-settle-subscription-response",
        )
        assert wait_b is not None and wait_b["pending_tools"][0]["task_id"] == subscription.id
        assert await external_work_crud.suspend_claimed(db, work=work_b, worker_id=worker_b, pending_tools=wait_b["pending_tools"])

        buffer.append(b"never-seen")
        bounds = buffer.state()
        terminal_session = await db.get(TerminalSession, TERMINAL_SESSION_ID)
        assert terminal_session is not None
        terminal_session.output_capacity_bytes = bounds.capacity_bytes
        terminal_session.oldest_output_offset = bounds.oldest_offset
        terminal_session.next_output_offset = bounds.next_offset
        terminal_session.oldest_output_sequence = bounds.oldest_sequence
        terminal_session.next_output_sequence = bounds.next_sequence
        db.add(terminal_session)
        await db.commit()

        observer = "terminal-watch-settle-observer"
        assert await background_task_crud.try_claim(db, task_id=auto_task.id, worker_id=observer, lease_seconds=300) is not None
        first = await asyncio.wait_for(
            watcher_module.watch_terminal(
                task_id=auto_task.id,
                uid=UID,
                session_id=SESSION_ID,
                request=TerminalWatchRequest.model_validate(auto_task.arguments),
                deadline=clock["now"] + timedelta(seconds=30),
                read_on_timeout=True,
                idle_timeout=30,
                subscription_profile_id=PROFILE_ID,
                subscription_states=auto_task.extra.get("watch_states"),
            ),
            timeout=10,
        )
        assert first["event"] == "output_contains"
        assert first["condition"] == "output"
        assert first["matched"] is False
        assert first["output"] == "" and first["next_offset"] == 0
        assert first["latest_offset"] == 10
        assert first["matched_watch_task_ids"] == [subscription.id]
        assert first["watch_results"][str(subscription.id)]["matched"] is True
        assert first["watch_results"][str(subscription.id)]["output"] == "never-seen"
        assert first["watch_states"]["main"]["first_output_time"] == first_output_time.isoformat()

        assert await complete_terminal_watch_round(db, task=auto_task, worker_id=observer, content=first)
        await db.refresh(auto_task)
        assert set(auto_task.extra["terminal_watch_deliveries"]) == {str(work_b.id)}
        assert await route_terminal_auto_watch_reply(db, auto_task)
        await db.refresh(work_a)
        await db.refresh(work_b)
        await db.refresh(subscription)
        assert work_a.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        assert work_b.status == SessionReplyWorkStatus.READY_FOR_LLM
        assert subscription.status == BackgroundTaskStatus.SUCCEEDED

        next_task_id = auto_task.extra.get("next_auto_watch_task_id")
        assert isinstance(next_task_id, int)
        next_task = await db.get(BackgroundTask, next_task_id)
        assert next_task is not None
        assert next_task.arguments["condition"] == "output"
        assert next_task.arguments["after_offset"] == 0
        assert next_task.extra["watch_states"]["main"]["first_output_time"] == first_output_time.isoformat()

        clock["now"] = first_output_time + timedelta(seconds=2)
        assert await background_task_crud.try_claim(db, task_id=next_task_id, worker_id=observer, lease_seconds=300) is not None
        second = await asyncio.wait_for(
            watcher_module.watch_terminal(
                task_id=next_task_id,
                uid=UID,
                session_id=SESSION_ID,
                request=TerminalWatchRequest.model_validate(next_task.arguments),
                deadline=clock["now"] + timedelta(seconds=30),
                read_on_timeout=True,
                idle_timeout=30,
                subscription_profile_id=PROFILE_ID,
                subscription_states=next_task.extra["watch_states"],
            ),
            timeout=10,
        )
        assert second["event"] == "output" and second["matched"] is True
        assert second["output"] == "never-seen" and second["next_offset"] == 10
        assert second["matched_watch_task_ids"] == [] and second["watch_results"] == {}
        assert await complete_terminal_watch_round(db, task=next_task, worker_id=observer, content=second)
        await db.refresh(next_task)
        assert str(work_a.id) in next_task.extra["terminal_watch_deliveries"]
        assert await route_terminal_auto_watch_reply(db, next_task)
        await db.refresh(work_a)
        await db.refresh(work_b)
        assert work_a.status == SessionReplyWorkStatus.READY_FOR_LLM
        assert work_b.status == SessionReplyWorkStatus.READY_FOR_LLM

        events = list((await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all())
        a_ready_events = [event.id for event in events if event.event.get("type") == "work_ready" and event.event.get("work_id") == work_a.id]
        assert len(a_ready_events) == 1
        assert await route_terminal_auto_watch_reply(db, next_task)
        repeated_events = list((await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all())
        assert [event.id for event in repeated_events if event.event.get("type") == "work_ready" and event.event.get("work_id") == work_a.id] == a_ready_events
        summary_ids = list(
            (
                await db.execute(
                    select(SessionReplyWorkItem.id).where(
                        SessionReplyWorkItem.session_id == SESSION_ID,
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY,
                    )
                )
            )
            .scalars()
            .all()
        )
        assert summary_ids == []


@pytest.mark.parametrize("b_after_offset", [0, 6], ids=["same-offset", "different-offsets"])
@pytest.mark.asyncio
async def test_terminal_auto_watch_shared_output_is_scoped_to_each_work(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    b_after_offset: int,
) -> None:
    clock = {"now": datetime(2030, 1, 1)}
    buffer = BoundedPtyOutputBuffer(64)
    snapshot_count = 0
    get_snapshot = watcher_module.terminal_session_manager.get_snapshot
    monkeypatch.setattr(watcher_module, "AsyncSessionLocal", terminal_auto_watch_database)
    monkeypatch.setattr(watcher_module, "get_local_time", lambda: clock["now"])
    monkeypatch.setattr(watcher_module, "TERMINAL_WATCH_POLL_INTERVAL_SECONDS", 0)

    async def _snapshot(*args, **kwargs):
        nonlocal snapshot_count
        snapshot = await get_snapshot(*args, **kwargs)
        snapshot_count += 1
        if snapshot_count == 2:
            clock["now"] += timedelta(seconds=2)
        return snapshot

    def _read_receipt(offset: int, max_bytes: int) -> TerminalReadResult:
        read = buffer.read(offset, max_bytes)
        status = TerminalOutputReadStatus.EMPTY
        if read.data:
            status = TerminalOutputReadStatus.TRUNCATED if read.truncated else TerminalOutputReadStatus.OK
        return TerminalReadResult(
            terminal_session_id=TERMINAL_SESSION_ID,
            read_status=status,
            requested_offset=read.requested_offset,
            start_offset=read.start_offset,
            next_offset=read.next_offset,
            oldest_available_offset=read.oldest_available_offset,
            latest_offset=read.latest_offset,
            sequence=read.sequence,
            output=read.data.decode("utf-8"),
            eof=read.eof,
        )

    async def _read(*, terminal_session_id: str, offset: int, max_bytes: int, **_kwargs) -> TerminalReadResult:
        assert terminal_session_id == TERMINAL_SESSION_ID
        return _read_receipt(offset, max_bytes)

    monkeypatch.setattr(watcher_module.terminal_session_manager, "get_snapshot", _snapshot)
    monkeypatch.setattr(watcher_module, "_read", _read)

    async with terminal_auto_watch_database() as db:

        async def _sync_buffer() -> None:
            bounds = buffer.state()
            terminal = await db.get(TerminalSession, TERMINAL_SESSION_ID)
            assert terminal is not None
            terminal.output_capacity_bytes = bounds.capacity_bytes
            terminal.oldest_output_offset = bounds.oldest_offset
            terminal.next_output_offset = bounds.next_offset
            terminal.oldest_output_sequence = bounds.oldest_sequence
            terminal.next_output_sequence = bounds.next_sequence
            db.add(terminal)
            await db.commit()

        async def _read_and_wait(call_id: str, offset: int) -> dict | None:
            call = InternalToolCall(
                id=call_id,
                name=TERMINAL_TOOL_NAME,
                arguments={"operation": "read", "terminal_session_id": TERMINAL_SESSION_ID, "offset": offset, "read_output": True},
            )
            receipt = {**_read_receipt(offset, 64).model_dump(mode="json"), "status": TerminalSessionStatus.RUNNING.value}
            result = await save_tool_response(
                db,
                SESSION_ID,
                UID,
                PROFILE_ID,
                InternalMessage(role=MessageRole.TOOL, tool_call_id=call.id, content=json.dumps(receipt, ensure_ascii=False)),
                [],
                [],
            )
            return await build_terminal_wait_response(
                db,
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                tool_calls=[call],
                tool_results=[result],
                response_id=f"{call_id}-response",
            )

        async def _observe(task: BackgroundTask) -> dict:
            nonlocal snapshot_count
            assert task.id is not None
            snapshot_count = 0
            assert await background_task_crud.try_claim(db, task_id=task.id, worker_id="shared-output-observer", lease_seconds=300) is not None
            return await asyncio.wait_for(
                watcher_module.watch_terminal(
                    task_id=task.id,
                    uid=UID,
                    session_id=SESSION_ID,
                    request=TerminalWatchRequest.model_validate(task.arguments),
                    deadline=clock["now"] + timedelta(seconds=30),
                    read_on_timeout=True,
                    idle_timeout=30,
                    subscription_profile_id=PROFILE_ID,
                    subscription_states=task.extra.get("watch_states"),
                ),
                timeout=10,
            )

        async def _markers() -> list[Message]:
            return list((await db.execute(select(Message).where(Message.session_id == SESSION_ID, Message.type == MessageType.BACKGROUND_TASK_RESULT))).scalars().all())

        request_a = await save_message(db, SESSION_ID, UID, MessageRole.USER, MessageType.TEXT, InternalMessage.from_user_input(content="user A secret"), PROFILE_ID)
        assert request_a.id is not None
        work_a = await _create_claimed_reply_work(db, worker_id="shared-output-a")
        assert work_a.id is not None
        work_a.input_message_ids = [request_a.id]
        db.add(work_a)
        await db.flush()
        wait_a = await _read_and_wait("shared-output-read-a", 0)
        assert wait_a is not None and len(wait_a["pending_tools"]) == 1
        task_id = wait_a["pending_tools"][0]["task_id"]

        if b_after_offset == 6:
            buffer.append(b"abcdef")
            await _sync_buffer()
        request_b = await save_message(db, SESSION_ID, UID, MessageRole.USER, MessageType.TEXT, InternalMessage.from_user_input(content="user B private"), PROFILE_ID)
        assert request_b.id is not None
        work_b = await _create_claimed_reply_work(db, worker_id="shared-output-b")
        assert work_b.id is not None
        work_b.input_message_ids = [request_b.id]
        db.add(work_b)
        await db.flush()
        if b_after_offset == 6:
            assert await _read_and_wait("shared-output-read-b-previous", 0) is None
        wait_b = await _read_and_wait("shared-output-read-b", b_after_offset)
        assert wait_b is not None and wait_b["pending_tools"][0]["task_id"] == task_id
        root_task = await db.get(BackgroundTask, task_id)
        assert root_task is not None
        await db.refresh(root_task)
        assert root_task.arguments["after_offset"] == 0
        assert root_task.extra["output_waiters"] == {
            str(work_a.id): {"identity": work_a.dedupe_key, "after_offset": 0},
            str(work_b.id): {"identity": work_b.dedupe_key, "after_offset": b_after_offset},
        }
        await db.refresh(work_a)
        assert work_a.status == SessionReplyWorkStatus.RUNNING
        assert await external_work_crud.suspend_claimed(db, work=work_b, worker_id="shared-output-b", pending_tools=wait_b["pending_tools"])
        assert await external_work_crud.suspend_claimed(db, work=work_a, worker_id="shared-output-a", pending_tools=wait_a["pending_tools"])
        if b_after_offset == 0:
            buffer.append(b"abcdef")
            await _sync_buffer()

        first_output_time = clock["now"]
        first = await _observe(root_task)
        assert clock["now"] == first_output_time + timedelta(seconds=2)
        assert first["event"] == "output" and first["matched"] is True
        assert first["start_offset"] == 0 and first["next_offset"] == 6 and first["output"] == "abcdef"
        assert await complete_terminal_watch_round(db, task=root_task, worker_id="shared-output-observer", content=first)
        await db.refresh(root_task)
        first_work_ids = {work_a.id} if b_after_offset == 6 else {work_a.id, work_b.id}
        assert set(root_task.extra["terminal_watch_deliveries"]) == {str(work_id) for work_id in first_work_ids}
        assert await route_terminal_auto_watch_reply(db, root_task)
        await db.refresh(work_a)
        await db.refresh(work_b)
        assert work_a.status == SessionReplyWorkStatus.READY_FOR_LLM
        assert work_b.status == (SessionReplyWorkStatus.WAITING_EXTERNAL_WORK if b_after_offset == 6 else SessionReplyWorkStatus.READY_FOR_LLM)

        marker_ids_by_work: dict[int, int] = {}

        async def _resume(expected: dict[int, tuple[int, int, int, str, str, str]]) -> None:
            for index in range(len(expected)):
                worker_id = f"shared-output-resume-{len(marker_ids_by_work)}-{index}"
                work = await session_reply_work_item_crud.claim_next(db, worker_id=worker_id, lease_seconds=300)
                assert work is not None and work.id in expected
                task_id, message_id, offset, output, private_text, other_text = expected.pop(work.id)
                db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work.id, worker_id)
                assert await prepare_terminal_auto_watch_resume(db, work, worker_id)
                checkpoint = dict(await session_reply_work_item_crud.get_checkpoint(db, work.id) or {})
                marker_ids = checkpoint["pending_resume_message_ids"]
                assert len(marker_ids) == 1
                marker = await db.get(Message, marker_ids[0])
                assert marker is not None and marker.id is not None
                assert marker.dedupe_key == f"background-task:{task_id}:result:{work.id}"
                payload = json.loads(marker.content or "{}")
                assert payload["task_id"] == task_id
                assert payload["task"]["start_offset"] == offset
                assert payload["task"]["output"] == output
                assert payload["request_context"] == [{"id": message_id, "role": MessageRole.USER.value, "content": private_text}]
                assert other_text not in json.dumps(payload, ensure_ascii=False)
                assert marker.id not in marker_ids_by_work.values()
                marker_ids_by_work[work.id] = marker.id
                before = {item.id for item in await _markers()}
                assert await prepare_terminal_auto_watch_resume(db, work, worker_id)
                assert {item.id for item in await _markers()} == before
                repeated = dict(await session_reply_work_item_crud.get_checkpoint(db, work.id) or {})
                assert repeated["pending_resume_message_ids"] == marker_ids
                assert await session_reply_work_item_crud.mark_terminal(db, work_id=work.id, worker_id=worker_id, status=SessionReplyWorkStatus.SUCCEEDED)

        expected_first = {work_a.id: (root_task.id, request_a.id, 0, "abcdef", "user A secret", "user B private")}
        if b_after_offset == 0:
            expected_first[work_b.id] = (root_task.id, request_b.id, 0, "abcdef", "user B private", "user A secret")
        await _resume(expected_first)
        assert expected_first == {}

        if b_after_offset == 6:
            next_task_id = root_task.extra.get("next_auto_watch_task_id")
            assert isinstance(next_task_id, int)
            next_task = await db.get(BackgroundTask, next_task_id)
            assert next_task is not None
            assert next_task.arguments["condition"] == "output" and next_task.arguments["after_offset"] == 6
            assert next_task.extra["output_waiters"] == {str(work_b.id): {"identity": work_b.dedupe_key, "after_offset": 6}}
            buffer.append(b"XYZ")
            await _sync_buffer()
            second_output_time = clock["now"]
            second = await _observe(next_task)
            assert clock["now"] == second_output_time + timedelta(seconds=2)
            assert second["event"] == "output" and second["matched"] is True
            assert second["start_offset"] == 6 and second["next_offset"] == 9 and second["output"] == "XYZ"
            assert await complete_terminal_watch_round(db, task=next_task, worker_id="shared-output-observer", content=second)
            await db.refresh(next_task)
            assert set(next_task.extra["terminal_watch_deliveries"]) == {str(work_b.id)}
            assert await route_terminal_auto_watch_reply(db, next_task)
            await db.refresh(work_a)
            await db.refresh(work_b)
            assert work_a.status == SessionReplyWorkStatus.SUCCEEDED
            assert work_b.status == SessionReplyWorkStatus.READY_FOR_LLM
            expected_second = {work_b.id: (next_task_id, request_b.id, 6, "XYZ", "user B private", "user A secret")}
            await _resume(expected_second)
            assert expected_second == {}

        assert set(marker_ids_by_work) == {work_a.id, work_b.id}
        assert len({marker.id for marker in await _markers()}) == 2
        await db.refresh(work_a)
        await db.refresh(work_b)
        assert work_a.status == work_b.status == SessionReplyWorkStatus.SUCCEEDED
        summary_ids = list(
            (
                await db.execute(
                    select(SessionReplyWorkItem.id).where(
                        SessionReplyWorkItem.session_id == SESSION_ID,
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY,
                    )
                )
            )
            .scalars()
            .all()
        )
        assert summary_ids == []


@pytest.mark.parametrize("event", ["process_exit", "observation_error"])
@pytest.mark.parametrize("tz_offset", [0, -5])
@pytest.mark.asyncio
async def test_terminal_auto_watch_shared_subscriptions_deliver_independent_results(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    event: str,
    tz_offset: int,
) -> None:
    monkeypatch.setenv("LOG_TZ_OFFSET", str(tz_offset))
    observer_worker_id = f"terminal-auto-watch-shared-{event}-observer"
    content = {
        "event": event,
        "eof": event == "process_exit",
        "next_offset": 0,
        "terminal_session_id": TERMINAL_SESSION_ID,
    }
    if event == "process_exit":
        content.update(
            {
                "exit_code": 0,
                "session_status": TerminalSessionStatus.EXITED.value,
            }
        )
    else:
        content.update(
            {
                "error": "terminal output read failed",
                "matched_watch_task_ids": [],
            }
        )

    waits: list[tuple[SessionReplyWorkItem, BackgroundTask, Message, str]] = []

    async with terminal_auto_watch_database() as db:

        async def result_markers() -> list[Message]:
            return list((await db.execute(select(Message).where(Message.session_id == SESSION_ID, Message.type == MessageType.BACKGROUND_TASK_RESULT))).scalars().all())

        async def session_event_ids() -> list[int | None]:
            return [event_row.id for event_row in (await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all()]

        async def summary_items() -> list[SessionReplyWorkItem]:
            return list((await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.session_id == SESSION_ID, SessionReplyWorkItem.work_type == SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY))).scalars().all())

        async def active_auto_watch() -> BackgroundTask | None:
            return await background_task_crud.get_active_terminal_watch(db, UID, SESSION_ID, TERMINAL_SESSION_ID, automatic_only=True)

        for index in range(2):
            worker_id = f"terminal-auto-watch-shared-{event}-work-{index}"
            work = await _create_claimed_reply_work(db, worker_id=worker_id)
            assert work.id is not None
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work.id, worker_id)
            subscription, tool_call, queued_result, queued_body = await _submit_terminal_watch_subscription(
                db,
                tool_call_id=f"terminal-auto-watch-shared-{event}-subscription-{index}",
            )
            assert subscription.id is not None

            wait_response = await build_terminal_wait_response(
                db,
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                tool_calls=[tool_call],
                tool_results=[queued_result],
                response_id=f"terminal-auto-watch-shared-{event}-response-{index}",
            )
            assert wait_response is not None
            pending_tool = wait_response["pending_tools"][0]
            assert pending_tool["task_id"] == subscription.id
            assert pending_tool["terminal_watch"] is True
            assert await external_work_crud.suspend_claimed(
                db,
                work=work,
                worker_id=worker_id,
                pending_tools=wait_response["pending_tools"],
            )

            await db.refresh(work)
            assert work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
            waits.append((work, subscription, queued_result, queued_body))

        active_auto_tasks = [task for task in await _terminal_watch_tasks(db) if isinstance(task.extra, dict) and task.extra.get("auto_terminal_watch") is True and task.status in {BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING}]
        assert len(active_auto_tasks) == 1
        auto_task = active_auto_tasks[0]
        assert auto_task.id is not None

        terminal_session = await db.get(TerminalSession, TERMINAL_SESSION_ID)
        assert terminal_session is not None
        if event == "process_exit":
            terminal_session.status = TerminalSessionStatus.EXITED
            terminal_session.exit_code = 0
            db.add(terminal_session)
            await db.commit()
            assert terminal_session.status == TerminalSessionStatus.EXITED and terminal_session.exit_code == 0
        else:
            assert terminal_session.status == TerminalSessionStatus.RUNNING

        await _complete_auto_watch(
            db,
            task=auto_task,
            worker_id=observer_worker_id,
            content=content,
        )
        await db.refresh(auto_task)
        assert auto_task.status == BackgroundTaskStatus.SUCCEEDED
        assert auto_task.result is not None
        assert set(auto_task.result["content"]["completed_watch_task_ids"]) == {subscription.id for _work, subscription, _queued, _body in waits}
        assert "next_auto_watch_task_id" not in auto_task.extra

        assert await route_terminal_auto_watch_reply(db, auto_task)
        for work, _subscription, _queued_result, _queued_body in waits:
            await db.refresh(work)
            assert work.status == SessionReplyWorkStatus.READY_FOR_LLM
        assert auto_task.reply_status == BackgroundTaskReplyStatus.PENDING
        assert await summary_items() == []

        wait_by_work_id = {work.id: (work, subscription, queued_result, queued_body) for work, subscription, queued_result, queued_body in waits}

        claimed_ids: list[int] = []
        last_work: SessionReplyWorkItem | None = None
        last_work_id: int | None = None
        last_worker_id = ""
        for index in range(2):
            worker_id = f"terminal-auto-watch-shared-{event}-resume-{index}"
            claimed_work = await session_reply_work_item_crud.claim_next(
                db,
                worker_id=worker_id,
                lease_seconds=300,
            )
            assert claimed_work is not None
            assert claimed_work.id in wait_by_work_id
            assert claimed_work.id not in claimed_ids
            assert claimed_work.id is not None
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed_work.id, worker_id)
            assert await prepare_terminal_auto_watch_resume(db, claimed_work, worker_id)

            _work, claimed_subscription, claimed_queued_result, _claimed_queued_body = wait_by_work_id[claimed_work.id]
            checkpoint = dict(await session_reply_work_item_crud.get_checkpoint(db, claimed_work.id) or {})
            pending_resume_ids = checkpoint.get("pending_resume_message_ids")
            assert isinstance(pending_resume_ids, list)
            assert len(pending_resume_ids) == 1
            marker = await db.get(Message, pending_resume_ids[0])
            assert marker is not None
            assert marker.type == MessageType.BACKGROUND_TASK_RESULT
            marker_payload = json.loads(marker.content or "{}")
            assert marker_payload["task_id"] == claimed_subscription.id
            assert marker_payload["original_tool_result_message_id"] == claimed_queued_result.id
            assert marker_payload["task"]["event"] == event
            assert marker_payload["task"]["condition"] == "output_contains"
            assert marker_payload["task"]["matched"] is False
            assert marker.id is not None
            await db.refresh(marker)
            assert marker.created_at.tzinfo is None
            expected_created_at = marker.created_at.replace(tzinfo=timezone(timedelta(hours=tz_offset))).timestamp()
            event_rows = (await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all()
            event_markers = [message for event_row in event_rows if event_row.event.get("type") == "tool_results_update" for message in event_row.event["messages"] if message["id"] == marker.id]
            assert event_markers
            assert all(message["created_at"] == expected_created_at for message in event_markers)
            assert parse_db_messages_to_internal([marker])[0].created_at == expected_created_at
            claimed_ids.append(claimed_work.id)
            last_work = claimed_work
            last_work_id = claimed_work.id
            last_worker_id = worker_id

            await db.refresh(auto_task)
            deliveries = auto_task.extra["terminal_watch_deliveries"]
            assert deliveries[str(claimed_work.id)]["consumed"] is True
            if index == 0:
                other_work_id = next(work_id for work_id in wait_by_work_id if work_id != claimed_work.id)
                assert deliveries[str(other_work_id)]["consumed"] is False
                assert auto_task.reply_status == BackgroundTaskReplyStatus.PENDING
                other_pending = await background_task_crud.list_pending_terminal_watch_results(
                    db,
                    uid=UID,
                    session_id=SESSION_ID,
                    profile_id=PROFILE_ID,
                    origin_work_id=other_work_id,
                    origin_work_identity=wait_by_work_id[other_work_id][0].dedupe_key,
                )
                assert [task.id for task in other_pending] == [auto_task.id]
                assert await session_reply_work_item_crud.mark_terminal(
                    db,
                    work_id=claimed_work.id,
                    worker_id=worker_id,
                    status=SessionReplyWorkStatus.SUCCEEDED,
                )
            else:
                assert auto_task.reply_status == BackgroundTaskReplyStatus.SUCCEEDED
                assert all(delivery["consumed"] for delivery in deliveries.values())

        assert set(claimed_ids) == set(wait_by_work_id)
        events_before_repeat = await session_event_ids()
        markers_before_repeat = await result_markers()
        assert len(markers_before_repeat) == 2
        assert len({marker.id for marker in markers_before_repeat}) == 2
        assert {json.loads(marker.content or "{}")["task_id"] for marker in markers_before_repeat} == {subscription.id for _work, subscription, _queued, _body in waits}

        assert last_work is not None
        assert last_work_id is not None
        await db.refresh(auto_task)
        assert await route_terminal_auto_watch_reply(db, auto_task)
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (last_work_id, last_worker_id)
        assert await prepare_terminal_auto_watch_resume(db, last_work, last_worker_id)

        markers_after_repeat = await result_markers()
        events_after_repeat = await session_event_ids()
        assert {marker.id for marker in markers_after_repeat} == {marker.id for marker in markers_before_repeat}
        assert set(events_after_repeat) == set(events_before_repeat)
        assert await summary_items() == []

        await db.refresh(auto_task)
        assert auto_task.reply_status == BackgroundTaskReplyStatus.SUCCEEDED
        assert all(item["consumed"] and item["routed"] for item in auto_task.extra["terminal_watch_deliveries"].values())
        for _work, subscription, queued_result, queued_body in waits:
            await db.refresh(subscription)
            assert subscription.status == BackgroundTaskStatus.SUCCEEDED
            stored_queued_result = await db.get(Message, queued_result.id)
            assert stored_queued_result is not None
            assert InternalMessage.model_validate_json(stored_queued_result.content or "{}").content == queued_body
        assert await active_auto_watch() is None


@pytest.mark.asyncio
async def test_terminal_auto_watch_replies_group_by_origin_work_across_terminals(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reply_trigger_module, "AsyncSessionLocal", terminal_auto_watch_database)
    worker_id = "terminal-auto-watch-group-worker"

    async with terminal_auto_watch_database() as db:
        db.add(SessionReplySequence(session_id=SESSION_ID, next_sequence_no=3))
        await db.commit()
        work = await _create_claimed_reply_work(db, worker_id=worker_id)

        for terminal_session_id in (TERMINAL_SESSION_ID, SECOND_TERMINAL_SESSION_ID):
            await ensure_terminal_auto_watch(
                db,
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                terminal_session_id=terminal_session_id,
                after_offset=AFTER_OFFSET,
                session_status=TerminalSessionStatus.RUNNING,
            )

        auto_tasks = sorted(await _terminal_watch_tasks(db), key=lambda task: task.id or 0)
        assert len(auto_tasks) == 2
        assert {task.extra["terminal_session_id"] for task in auto_tasks} == {
            TERMINAL_SESSION_ID,
            SECOND_TERMINAL_SESSION_ID,
        }
        assert all(task.extra["origin_work_id"] == work.id for task in auto_tasks)
        assert all(task.extra["origin_work_identity"] == work.dedupe_key for task in auto_tasks)

        task_ids = [task.id for task in auto_tasks]
        assert all(task_id is not None for task_id in task_ids)
        for task in auto_tasks:
            assert task.id is not None
            claimed = await background_task_crud.try_claim(
                db,
                task_id=task.id,
                worker_id="terminal-auto-watch-task-worker",
                lease_seconds=300,
            )
            assert claimed is not None
            assert await background_task_crud.mark_succeeded(
                db,
                task_id=task.id,
                worker_id="terminal-auto-watch-task-worker",
                result={
                    "status": "succeeded",
                    "tool_name": TERMINAL_WATCH_TOOL_NAME,
                    "content": {
                        "event": "process_exit",
                        "eof": True,
                        "next_offset": AFTER_OFFSET,
                        "terminal_session_id": task.extra["terminal_session_id"],
                    },
                },
                auto_reply=True,
            )

        first_task_id, second_task_id = task_ids
        assert first_task_id is not None
        assert second_task_id is not None
        await reply_trigger_module.trigger_background_task_reply(first_task_id)
        await reply_trigger_module.trigger_background_task_reply(second_task_id)
        assert await prepare_terminal_auto_watch_resume(db, work, worker_id)

    async with terminal_auto_watch_database() as db:
        persisted_tasks = list((await db.execute(select(BackgroundTask).where(BackgroundTask.id.in_(task_ids)).order_by(BackgroundTask.id))).scalars().all())
        summary_work_items = list(
            (
                await db.execute(
                    select(SessionReplyWorkItem).where(
                        SessionReplyWorkItem.session_id == SESSION_ID,
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY,
                    )
                )
            )
            .scalars()
            .all()
        )
        result_messages = list(
            (
                await db.execute(
                    select(Message).where(
                        Message.session_id == SESSION_ID,
                        Message.type == MessageType.BACKGROUND_TASK_RESULT,
                    )
                )
            )
            .scalars()
            .all()
        )
        persisted_work = await db.get(SessionReplyWorkItem, work.id)
        checkpoint = dict(await session_reply_work_item_crud.get_checkpoint(db, work.id) or {})

    assert len(persisted_tasks) == 2
    assert all(task.reply_status == BackgroundTaskReplyStatus.SUCCEEDED for task in persisted_tasks)
    assert all(task.extra["terminal_auto_watch_routed"] is True for task in persisted_tasks)
    assert summary_work_items == []
    assert len(result_messages) == 2
    result_payloads = [json.loads(message.content) for message in result_messages]
    assert all(payload["type"] == "background_tool_result" for payload in result_payloads)
    assert all(payload["ui_only"] is True for payload in result_payloads)
    assert {payload["task_id"] for payload in result_payloads} == set(task_ids)

    assert persisted_work is not None
    assert persisted_work.status == SessionReplyWorkStatus.RUNNING
    assert checkpoint["reload_history"] is True
    assert "external_resume_messages" not in checkpoint
    assert checkpoint["pending_resume_message_ids"] == [message.id for message in result_messages]
    resume_messages = parse_db_messages_to_internal(result_messages)
    assert len(resume_messages) == 2
    assert all(message.role == MessageRole.USER for message in resume_messages)
    assert [message.id for message in resume_messages] == [message.id for message in result_messages]
    resume_payloads = [json.loads(message.content) for message in resume_messages]
    assert all(payload["type"] == "external_work_resume" for payload in resume_payloads)
    assert {task["task_id"] for payload in resume_payloads for task in payload["tasks"]} == set(task_ids)
    assert [payload["tasks"] for payload in resume_payloads] == [[json.loads(message.content)] for message in result_messages]


@pytest.mark.parametrize("phase", [BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING, BackgroundTaskStatus.SUCCEEDED])
@pytest.mark.parametrize("cancel_last", [False, True], ids=["deliver-remaining", "cancel-last"])
@pytest.mark.parametrize("rollback_first", [False, True])
@pytest.mark.asyncio
async def test_terminal_auto_watch_cancel_shared_output_waiter(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    phase: BackgroundTaskStatus,
    cancel_last: bool,
    rollback_first: bool,
) -> None:
    async with terminal_auto_watch_database() as db:

        async def _start_wait(worker_id: str, terminal_id: str, offset: int = 0) -> tuple[SessionReplyWorkItem, BackgroundTask]:
            work = await _create_claimed_reply_work(db, worker_id=worker_id)
            assert work.id is not None
            call = InternalToolCall(
                id=f"{worker_id}-read",
                name=TERMINAL_TOOL_NAME,
                arguments={"operation": "read", "terminal_session_id": terminal_id, "offset": offset, "read_output": True},
            )
            result = await save_tool_response(
                db,
                SESSION_ID,
                UID,
                PROFILE_ID,
                InternalMessage(
                    role=MessageRole.TOOL,
                    tool_call_id=call.id,
                    content=json.dumps(_empty_terminal_read_receipt(terminal_id, offset), ensure_ascii=False),
                ),
                [],
                [],
            )
            response = await build_terminal_wait_response(
                db,
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                tool_calls=[call],
                tool_results=[result],
                response_id=f"{worker_id}-response",
            )
            assert response is not None and len(response["pending_tools"]) == 1
            assert response["pending_tools"][0]["terminal_auto_watch"] is True
            task = await db.get(BackgroundTask, response["pending_tools"][0]["task_id"])
            assert task is not None and task.id is not None
            assert await external_work_crud.suspend_claimed(db, work=work, worker_id=worker_id, pending_tools=response["pending_tools"])
            return work, task

        other_work, other_task = await _start_wait("cancel-shared-other", SECOND_TERMINAL_SESSION_ID)
        work_a, task = await _start_wait("cancel-shared-a", TERMINAL_SESSION_ID)
        terminal = await db.get(TerminalSession, TERMINAL_SESSION_ID)
        assert terminal is not None
        terminal.next_output_offset = 1
        db.add(terminal)
        await db.commit()
        work_b, shared_task = await _start_wait("cancel-shared-b", TERMINAL_SESSION_ID, 1)
        assert task.id == shared_task.id and task.id is not None
        assert work_a.id is not None and work_b.id is not None and other_work.id is not None
        assert other_task.id != task.id
        await db.refresh(task)
        assert task.arguments["condition"] == "output"
        assert task.extra["origin_work_id"] == work_b.id
        assert task.extra["output_waiters"] == {
            str(work_a.id): {"identity": work_a.dedupe_key, "after_offset": 0},
            str(work_b.id): {"identity": work_b.dedupe_key, "after_offset": 1},
        }
        other_extra = copy.deepcopy(other_task.extra)
        output = {
            "event": "output",
            "condition": "output",
            "matched": True,
            "terminal_session_id": TERMINAL_SESSION_ID,
            "session_status": TerminalSessionStatus.RUNNING.value,
            "after_offset": 0,
            "start_offset": 0,
            "next_offset": 3,
            "latest_offset": 3,
            "output": b"a\xffc".decode("utf-8", errors="replace"),
            "output_truncated": False,
            "eof": False,
            "matched_watch_task_ids": [],
            "watch_results": {},
        }
        if phase == BackgroundTaskStatus.RUNNING:
            assert await background_task_crud.try_claim(db, task_id=task.id, worker_id="cancel-shared-observer", lease_seconds=300) is not None
        if phase == BackgroundTaskStatus.SUCCEEDED:
            # A non-UTF-8 read requires a separate result for the interior offset.
            completed_output = {
                **output,
                "_output_waiter_results": {
                    str(work_b.id): {
                        "identity": work_b.dedupe_key,
                        "after_offset": 1,
                        "output": b"\xffc".decode("utf-8", errors="replace"),
                        "start_offset": 1,
                        "next_offset": 3,
                        "latest_offset": 3,
                        "oldest_available_offset": 0,
                        "output_truncated": False,
                    },
                },
            }
            await _complete_auto_watch(db, task=task, worker_id="cancel-shared-observer", content=completed_output)
            assert set(task.extra["terminal_watch_deliveries"]) == {str(work_a.id), str(work_b.id)}
            assert set(task.extra["output_waiter_results"]) == {str(work_b.id)}
        original_result = copy.deepcopy(task.result)

        if rollback_first:
            await db.commit()
            await db.refresh(task)
            await db.refresh(other_task)
            original_extra = copy.deepcopy(task.extra)
            original_status = task.status
            original_reply_status = task.reply_status
            original_auto_reply = task.auto_reply
            original_locks = (task.locked_by, task.lock_until, task.reply_locked_by, task.reply_lock_until)
            original_other_task = copy.deepcopy(other_task.model_dump())

            await cancel_origin_work_background_tasks(db, uid=UID, session_id=SESSION_ID, profile_id=PROFILE_ID, work_ids=[work_b.id], commit=False)
            await db.refresh(task)
            assert task.extra["output_waiters"] == {str(work_a.id): {"identity": work_a.dedupe_key, "after_offset": 0}}
            assert task.extra["origin_work_id"] == work_a.id
            assert task.extra["origin_work_identity"] == work_a.dedupe_key
            assert str(work_b.id) not in task.extra.get("output_waiter_results", {})
            assert str(work_b.id) not in task.extra.get("terminal_watch_deliveries", {})
            if phase == BackgroundTaskStatus.SUCCEEDED:
                assert set(task.extra["terminal_watch_deliveries"]) == {str(work_a.id)}

            await db.rollback()
            await db.refresh(task)
            await db.refresh(other_task)
            await db.refresh(work_a)
            await db.refresh(work_b)
            assert task.extra == original_extra
            assert task.result == original_result
            assert task.status == original_status
            assert task.reply_status == original_reply_status
            assert task.auto_reply == original_auto_reply
            assert (task.locked_by, task.lock_until, task.reply_locked_by, task.reply_lock_until) == original_locks
            assert other_task.model_dump() == original_other_task

        await cancel_origin_work_background_tasks(db, uid=UID, session_id=SESSION_ID, profile_id=PROFILE_ID, work_ids=[work_b.id])
        await db.refresh(task)
        await db.refresh(other_task)
        await db.refresh(terminal)
        assert task.status == phase and task.auto_reply is True
        assert task.result == original_result
        assert task.extra["origin_work_id"] == work_a.id
        assert task.extra["origin_work_identity"] == work_a.dedupe_key
        assert task.extra["output_waiters"] == {str(work_a.id): {"identity": work_a.dedupe_key, "after_offset": 0}}
        assert str(work_b.id) not in task.extra.get("output_waiter_results", {})
        assert str(work_b.id) not in task.extra.get("terminal_watch_deliveries", {})
        assert other_task.status == BackgroundTaskStatus.PENDING and other_task.extra == other_extra
        assert terminal.status == TerminalSessionStatus.RUNNING
        other_terminal = await db.get(TerminalSession, SECOND_TERMINAL_SESSION_ID)
        assert other_terminal is not None and other_terminal.status == TerminalSessionStatus.RUNNING

        if cancel_last:
            await cancel_origin_work_background_tasks(db, uid=UID, session_id=SESSION_ID, profile_id=PROFILE_ID, work_ids=[work_a.id])
            await db.refresh(task)
            assert task.extra["output_waiters"] == {}
            assert task.extra.get("terminal_watch_deliveries", {}) == {}
            assert (
                task.status
                == {
                    BackgroundTaskStatus.PENDING: BackgroundTaskStatus.CANCELLED,
                    BackgroundTaskStatus.RUNNING: BackgroundTaskStatus.CANCELLED,
                    BackgroundTaskStatus.SUCCEEDED: BackgroundTaskStatus.SUCCEEDED,
                }[phase]
            )
            assert (
                task.reply_status
                == {
                    BackgroundTaskStatus.PENDING: BackgroundTaskReplyStatus.NONE,
                    BackgroundTaskStatus.RUNNING: BackgroundTaskReplyStatus.NONE,
                    BackgroundTaskStatus.SUCCEEDED: BackgroundTaskReplyStatus.SUCCEEDED,
                }[phase]
            )
            assert task.auto_reply is (phase == BackgroundTaskStatus.SUCCEEDED)
            assert task.result == original_result
            await db.refresh(other_task)
            assert other_task.status == BackgroundTaskStatus.PENDING and other_task.extra == other_extra
            for work in (work_a, work_b, other_work):
                await db.refresh(work)
                assert work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
            events = list((await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all())
            assert not any(event.event.get("type") == "work_ready" for event in events)
            return

        if phase == BackgroundTaskStatus.PENDING:
            await _complete_auto_watch(db, task=task, worker_id="cancel-shared-observer", content=output)
        if phase == BackgroundTaskStatus.RUNNING:
            assert await complete_terminal_watch_round(db, task=task, worker_id="cancel-shared-observer", content=output)
            await db.refresh(task)
        assert set(task.extra["terminal_watch_deliveries"]) == {str(work_a.id)}
        assert await route_terminal_auto_watch_reply(db, task)
        await db.refresh(work_a)
        await db.refresh(work_b)
        await db.refresh(other_work)
        assert work_a.status == SessionReplyWorkStatus.READY_FOR_LLM
        assert work_b.status == other_work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        events = list((await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all())
        ready_ids = [event.event.get("work_id") for event in events if event.event.get("type") == "work_ready"]
        assert ready_ids == [work_a.id]

        claimed = await session_reply_work_item_crud.claim_next(db, worker_id="cancel-shared-resume", lease_seconds=300)
        assert claimed is not None and claimed.id == work_a.id
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed.id, "cancel-shared-resume")
        assert await prepare_terminal_auto_watch_resume(db, claimed, "cancel-shared-resume")
        checkpoint = dict(await session_reply_work_item_crud.get_checkpoint(db, work_a.id) or {})
        marker_ids = checkpoint["pending_resume_message_ids"]
        assert len(marker_ids) == 1
        assert await route_terminal_auto_watch_reply(db, task)
        assert await prepare_terminal_auto_watch_resume(db, claimed, "cancel-shared-resume")
        markers = list((await db.execute(select(Message).where(Message.session_id == SESSION_ID, Message.type == MessageType.BACKGROUND_TASK_RESULT))).scalars().all())
        assert [marker.id for marker in markers] == marker_ids
        assert markers[0].dedupe_key == f"background-task:{task.id}:result:{work_a.id}"
        payload = json.loads(markers[0].content or "{}")
        assert payload["task_id"] == task.id and payload["task"]["output"] == output["output"]
        await db.refresh(task)
        assert task.extra["terminal_watch_deliveries"][str(work_a.id)]["consumed"] is True
        assert str(work_b.id) not in task.extra["terminal_watch_deliveries"]
        assert task.reply_status == BackgroundTaskReplyStatus.SUCCEEDED
        events = list((await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all())
        assert [event.event.get("work_id") for event in events if event.event.get("type") == "work_ready"] == [work_a.id]


@pytest.mark.parametrize(
    ("a_offset", "b_offset", "capacity", "data", "b_output", "b_start", "b_truncated", "deferred"),
    [
        (10, 0, 64, b"0123456789abcdefghij", "0123456789abcdefghij", 0, False, True),
        (10, 0, 10, b"0123456789abcdefghij", "abcdefghij", 10, True, False),
        (0, 5, 64, b"\xffABCDNEW", "NEW", 5, False, True),
    ],
    ids=["retained-earlier", "evicted-earlier", "invalid-utf8-prefix"],
)
@pytest.mark.asyncio
async def test_terminal_auto_watch_waiter_registered_after_observation(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    a_offset: int,
    b_offset: int,
    capacity: int,
    data: bytes,
    b_output: str,
    b_start: int,
    b_truncated: bool,
    deferred: bool,
) -> None:
    buffer = BoundedPtyOutputBuffer(capacity)

    def _receipt(offset: int) -> dict:
        read = buffer.read(offset, len(data))
        status = TerminalOutputReadStatus.EMPTY
        if read.data:
            status = TerminalOutputReadStatus.TRUNCATED if read.truncated else TerminalOutputReadStatus.OK
        result = TerminalReadResult(
            terminal_session_id=TERMINAL_SESSION_ID,
            read_status=status,
            requested_offset=read.requested_offset,
            start_offset=read.start_offset,
            next_offset=read.next_offset,
            oldest_available_offset=read.oldest_available_offset,
            latest_offset=read.latest_offset,
            sequence=read.sequence,
            output=read.data.decode("utf-8", errors="replace"),
            eof=read.eof,
        )
        return {**result.model_dump(mode="json"), "status": TerminalSessionStatus.RUNNING.value}

    def _observation(offset: int) -> dict:
        receipt = _receipt(offset)
        return {
            "event": "output",
            "condition": "output",
            "matched": True,
            "terminal_session_id": TERMINAL_SESSION_ID,
            "session_status": TerminalSessionStatus.RUNNING.value,
            "after_offset": offset,
            "start_offset": receipt["start_offset"],
            "next_offset": receipt["next_offset"],
            "latest_offset": receipt["latest_offset"],
            "oldest_available_offset": receipt["oldest_available_offset"],
            "output": receipt["output"],
            "output_truncated": receipt["read_status"] == TerminalOutputReadStatus.TRUNCATED.value,
            "eof": receipt["eof"],
            "matched_watch_task_ids": [],
            "watch_results": {},
        }

    async with terminal_auto_watch_database() as db:

        async def _save_read(label: str, offset: int, receipt: dict) -> tuple[InternalToolCall, InternalMessage]:
            call = InternalToolCall(
                id=f"late-waiter-{label}",
                name=TERMINAL_TOOL_NAME,
                arguments={"operation": "read", "terminal_session_id": TERMINAL_SESSION_ID, "offset": offset, "read_output": True},
            )
            result = await save_tool_response(
                db,
                SESSION_ID,
                UID,
                PROFILE_ID,
                InternalMessage(role=MessageRole.TOOL, tool_call_id=call.id, content=json.dumps(receipt, ensure_ascii=False)),
                [],
                [],
            )
            return call, result

        async def _wait(work: SessionReplyWorkItem, worker: str, read: tuple[InternalToolCall, InternalMessage]) -> dict:
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work.id, worker)
            response = await build_terminal_wait_response(
                db,
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                tool_calls=[read[0]],
                tool_results=[read[1]],
                response_id=f"{worker}-response",
            )
            assert response is not None and len(response["pending_tools"]) == 1
            assert response["pending_tools"][0]["terminal_auto_watch"] is True
            assert await external_work_crud.suspend_claimed(db, work=work, worker_id=worker, pending_tools=response["pending_tools"])
            return response["pending_tools"][0]

        work_b = await _create_claimed_reply_work(db, worker_id="late-waiter-b")
        receipts = {}
        cursor = 0
        for offset in sorted({a_offset, b_offset}):
            buffer.append(data[cursor:offset])
            receipts[offset] = _receipt(offset)
            if offset == b_offset:
                read_b = await _save_read("b", offset, receipts[offset])
            cursor = offset
        buffer.append(data[cursor:])
        bounds = buffer.state()
        terminal = await db.get(TerminalSession, TERMINAL_SESSION_ID)
        assert terminal is not None
        terminal.output_capacity_bytes = bounds.capacity_bytes
        terminal.oldest_output_offset = bounds.oldest_offset
        terminal.next_output_offset = bounds.next_offset
        terminal.oldest_output_sequence = bounds.oldest_sequence
        terminal.next_output_sequence = bounds.next_sequence
        db.add(terminal)
        await db.commit()

        work_a = await _create_claimed_reply_work(db, worker_id="late-waiter-a")
        read_a = await _save_read("a", a_offset, receipts[a_offset])
        pending_a = await _wait(work_a, "late-waiter-a", read_a)
        task = await db.get(BackgroundTask, pending_a["task_id"])
        assert task is not None and task.id is not None
        assert await background_task_crud.try_claim(db, task_id=task.id, worker_id="late-waiter-observer", lease_seconds=300) is not None
        first = _observation(a_offset)
        assert first["oldest_available_offset"] == max(0, len(data) - capacity)
        assert first["start_offset"] == a_offset
        assert first["next_offset"] == first["latest_offset"] == len(data)
        assert first["output"] == data[a_offset:].decode("utf-8", errors="replace")

        pending_b = await _wait(work_b, "late-waiter-b", read_b)
        assert pending_b["task_id"] == task.id
        assert await complete_terminal_watch_round(db, task=task, worker_id="late-waiter-observer", content=first)
        await db.refresh(task)
        expected_ids = {str(work_a.id)}
        if not deferred:
            expected_ids.add(str(work_b.id))
        assert set(task.extra["terminal_watch_deliveries"]) == expected_ids
        assert await route_terminal_auto_watch_reply(db, task)
        await db.refresh(work_b)
        assert work_b.status == (SessionReplyWorkStatus.WAITING_EXTERNAL_WORK if deferred else SessionReplyWorkStatus.READY_FOR_LLM)

        async def _resume(expected: dict[int, tuple[int, int, str, int, bool]]) -> None:
            for index in range(len(expected)):
                worker = f"late-waiter-resume-{index}"
                work = await session_reply_work_item_crud.claim_next(db, worker_id=worker, lease_seconds=300)
                assert work is not None and work.id in expected
                task_id, after, output, start, truncated = expected.pop(work.id)
                db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work.id, worker)
                assert await prepare_terminal_auto_watch_resume(db, work, worker)
                checkpoint = dict(await session_reply_work_item_crud.get_checkpoint(db, work.id) or {})
                marker_ids = checkpoint["pending_resume_message_ids"]
                assert len(marker_ids) == 1
                marker = await db.get(Message, marker_ids[0])
                assert marker is not None
                payload = json.loads(marker.content or "{}")
                assert payload["task_id"] == task_id
                result = payload["task"]
                assert (result["after_offset"], result["start_offset"], result["next_offset"], result["latest_offset"]) == (after, start, len(data), len(data))
                assert (result["output"], result["output_truncated"]) == (output, truncated)
                assert await session_reply_work_item_crud.mark_terminal(db, work_id=work.id, worker_id=worker, status=SessionReplyWorkStatus.SUCCEEDED)

        expected = {work_a.id: (task.id, a_offset, first["output"], a_offset, False)}
        if not deferred:
            expected[work_b.id] = (task.id, b_offset, b_output, b_start, b_truncated)
        await _resume(expected)

        if deferred:
            next_task_id = task.extra["next_auto_watch_task_id"]
            next_task = await db.get(BackgroundTask, next_task_id)
            assert next_task is not None
            assert next_task.arguments["condition"] == "output" and next_task.arguments["after_offset"] == b_offset
            assert next_task.extra["output_waiters"] == {str(work_b.id): {"identity": work_b.dedupe_key, "after_offset": b_offset}}
            second = _observation(b_offset)
            assert await background_task_crud.try_claim(db, task_id=next_task_id, worker_id="late-waiter-observer", lease_seconds=300) is not None
            assert await complete_terminal_watch_round(db, task=next_task, worker_id="late-waiter-observer", content=second)
            await db.refresh(next_task)
            assert set(next_task.extra["terminal_watch_deliveries"]) == {str(work_b.id)}
            assert await route_terminal_auto_watch_reply(db, next_task)
            await _resume({work_b.id: (next_task_id, b_offset, b_output, b_start, b_truncated)})

        events = list((await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all())
        ready_ids = [event.event.get("work_id") for event in events if event.event.get("type") == "work_ready"]
        assert sorted(ready_ids) == sorted([work_a.id, work_b.id])


@pytest.mark.asyncio
async def test_terminal_auto_watch_retries_failed_independent_utf8_read(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
) -> None:
    buffer = BoundedPtyOutputBuffer(64)

    def _helper_observation(offset: int) -> dict:
        read = buffer.read(offset, 64)
        return {
            "event": "output",
            "condition": "output",
            "matched": True,
            "terminal_session_id": TERMINAL_SESSION_ID,
            "session_status": TerminalSessionStatus.RUNNING.value,
            "after_offset": offset,
            "start_offset": read.start_offset,
            "next_offset": read.next_offset,
            "latest_offset": read.latest_offset,
            "oldest_available_offset": read.oldest_available_offset,
            "output": read.data.decode("utf-8", errors="replace"),
            "output_truncated": read.truncated or read.next_offset < read.latest_offset,
            "eof": read.eof,
            "matched_watch_task_ids": [],
            "watch_results": {},
        }

    async with terminal_auto_watch_database() as db:

        async def _helper_sync_buffer() -> None:
            bounds = buffer.state()
            terminal = await db.get(TerminalSession, TERMINAL_SESSION_ID)
            assert terminal is not None
            terminal.output_capacity_bytes = bounds.capacity_bytes
            terminal.oldest_output_offset = bounds.oldest_offset
            terminal.next_output_offset = bounds.next_offset
            terminal.oldest_output_sequence = bounds.oldest_sequence
            terminal.next_output_sequence = bounds.next_sequence
            db.add(terminal)
            await db.commit()

        async def _helper_start_wait(worker: str, offset: int) -> tuple[SessionReplyWorkItem, int]:
            work = await _create_claimed_reply_work(db, worker_id=worker)
            work.input_message_ids = []
            await db.flush()
            call = InternalToolCall(
                id=f"{worker}-read",
                name=TERMINAL_TOOL_NAME,
                arguments={"operation": "read", "terminal_session_id": TERMINAL_SESSION_ID, "offset": offset, "read_output": True},
            )
            result = await save_tool_response(
                db,
                SESSION_ID,
                UID,
                PROFILE_ID,
                InternalMessage(
                    role=MessageRole.TOOL,
                    tool_call_id=call.id,
                    content=json.dumps(_empty_terminal_read_receipt(offset=offset), ensure_ascii=False),
                ),
                [],
                [],
            )
            response = await build_terminal_wait_response(
                db,
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                tool_calls=[call],
                tool_results=[result],
                response_id=f"{worker}-response",
            )
            assert response is not None and response["status"] == "waiting_external_work"
            assert len(response["pending_tools"]) == 1
            pending = response["pending_tools"][0]
            assert pending["terminal_auto_watch"] is True
            assert await external_work_crud.suspend_claimed(db, work=work, worker_id=worker, pending_tools=response["pending_tools"])
            return work, pending["task_id"]

        async def _helper_ready_ids() -> list[int]:
            events = (await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all()
            return [event.event["work_id"] for event in events if event.event.get("type") == "work_ready"]

        async def _helper_resume(work: SessionReplyWorkItem, task_id: int, worker: str) -> dict:
            claimed = await session_reply_work_item_crud.claim_next(db, worker_id=worker, lease_seconds=300)
            assert claimed is not None and claimed.id == work.id
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed.id, worker)
            assert await prepare_terminal_auto_watch_resume(db, claimed, worker)
            checkpoint = dict(await session_reply_work_item_crud.get_checkpoint(db, claimed.id) or {})
            marker_ids = checkpoint["pending_resume_message_ids"]
            assert len(marker_ids) == 1
            marker = await db.get(Message, marker_ids[0])
            assert marker is not None
            payload = json.loads(marker.content or "{}")
            assert payload["task_id"] == task_id
            assert await session_reply_work_item_crud.mark_terminal(db, work_id=claimed.id, worker_id=worker, status=SessionReplyWorkStatus.SUCCEEDED)
            return payload

        work_a, task_id = await _helper_start_wait("utf8-retry-a", 0)
        assert work_a.id is not None
        buffer.append(b"\xffABCD")
        await _helper_sync_buffer()
        work_b, shared_task_id = await _helper_start_wait("utf8-retry-b", 5)
        assert work_b.id is not None and shared_task_id == task_id
        task = await db.get(BackgroundTask, task_id)
        assert task is not None
        await db.refresh(task)
        assert task.extra["output_waiters"] == {
            str(work_a.id): {"identity": work_a.dedupe_key, "after_offset": 0},
            str(work_b.id): {"identity": work_b.dedupe_key, "after_offset": 5},
        }

        buffer.append(b"NEW")
        await _helper_sync_buffer()
        first = _helper_observation(0)
        assert (first["start_offset"], first["next_offset"], first["latest_offset"]) == (0, 8, 8)
        assert first["output"] == b"\xffABCDNEW".decode("utf-8", errors="replace")
        failed_read = {
            "identity": work_b.dedupe_key,
            "after_offset": 5,
            "output": "",
            "start_offset": 5,
            "next_offset": 5,
            "latest_offset": first["latest_offset"],
            "oldest_available_offset": first["oldest_available_offset"],
            "output_read_error": True,
            "output_truncated": True,
            "error": "read timed out",
        }
        first["_output_waiter_results"] = {str(work_b.id): failed_read}
        await _complete_auto_watch(db, task=task, worker_id="utf8-retry-observer", content=first)
        assert task.extra["output_waiter_results"] == {str(work_b.id): failed_read}
        assert "_output_waiter_results" not in task.result["content"]
        assert set(task.extra["terminal_watch_deliveries"]) == {str(work_a.id)}
        assert await route_terminal_auto_watch_reply(db, task)
        await db.refresh(work_a)
        await db.refresh(work_b)
        assert work_a.status == SessionReplyWorkStatus.READY_FOR_LLM
        assert work_b.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        assert await _helper_ready_ids() == [work_a.id]

        next_task_id = task.extra["next_auto_watch_task_id"]
        next_task = await db.get(BackgroundTask, next_task_id)
        assert next_task is not None
        assert next_task.arguments["condition"] == "output" and next_task.arguments["after_offset"] == 5
        assert next_task.extra["output_waiters"] == {str(work_b.id): {"identity": work_b.dedupe_key, "after_offset": 5}}
        assert "output_waiter_results" not in next_task.extra
        first_payload = await _helper_resume(work_a, task_id, "utf8-retry-resume-a")
        assert first_payload["task"]["output"] == first["output"]

        second = _helper_observation(5)
        assert (second["start_offset"], second["next_offset"], second["latest_offset"]) == (5, 8, 8)
        assert second["output"] == "NEW"
        await _complete_auto_watch(db, task=next_task, worker_id="utf8-retry-observer", content=second)
        assert set(next_task.extra["terminal_watch_deliveries"]) == {str(work_b.id)}
        assert await route_terminal_auto_watch_reply(db, next_task)
        await db.refresh(work_b)
        assert work_b.status == SessionReplyWorkStatus.READY_FOR_LLM
        payload = await _helper_resume(work_b, next_task_id, "utf8-retry-resume-b")
        result = payload["task"]
        assert (result["after_offset"], result["start_offset"], result["next_offset"], result["latest_offset"]) == (5, 5, 8, 8)
        assert result["output"] == "NEW" and result["output_truncated"] is False
        assert "error" not in result and "output_read_error" not in result
        assert "_output_waiter_results" not in result
        assert "read timed out" not in json.dumps(payload, ensure_ascii=False)
        await db.refresh(work_b)
        progress = work_b.execution_state["terminal_read_progress"]["terminals"][TERMINAL_SESSION_ID]
        assert progress["ranges"] == [[5, 8]]
        assert await route_terminal_auto_watch_reply(db, next_task)
        assert sorted(await _helper_ready_ids()) == sorted([work_a.id, work_b.id])


@pytest.mark.parametrize(
    ("a_automatic", "after_output", "match_subscription"),
    [
        (True, False, False),
        (True, True, False),
        (False, False, False),
        (False, True, False),
        (False, True, True),
    ],
    ids=["a-automatic-pending", "a-automatic-after-output", "a-subscription-pending", "a-subscription-after-output", "a-subscription-matched-before-cancel"],
)
@pytest.mark.asyncio
async def test_terminal_auto_watch_cancel_mixed_consumers_preserves_remaining_delivery(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    a_automatic: bool,
    after_output: bool,
    match_subscription: bool,
) -> None:
    async with terminal_auto_watch_database() as db:

        async def _helper_start_wait(worker_id: str, automatic: bool) -> tuple[SessionReplyWorkItem, BackgroundTask | None, int, int]:
            work = await _create_claimed_reply_work(db, worker_id=worker_id)
            assert work.id is not None
            subscription = None
            if automatic:
                call = InternalToolCall(
                    id=f"{worker_id}-read",
                    name=TERMINAL_TOOL_NAME,
                    arguments={"operation": "read", "terminal_session_id": TERMINAL_SESSION_ID, "offset": 0, "read_output": True},
                )
                result = await save_tool_response(
                    db,
                    SESSION_ID,
                    UID,
                    PROFILE_ID,
                    InternalMessage(role=MessageRole.TOOL, tool_call_id=call.id, content=json.dumps(_empty_terminal_read_receipt())),
                    [],
                    [],
                )
            if not automatic:
                subscription, call, result, _body = await _submit_terminal_watch_subscription(db, tool_call_id=f"{worker_id}-subscription")
                assert subscription.arguments["condition"] == "output_contains"
                assert subscription.arguments["text"] == "never-seen"
            response = await build_terminal_wait_response(
                db,
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                tool_calls=[call],
                tool_results=[result],
                response_id=f"{worker_id}-response",
            )
            assert response is not None and len(response["pending_tools"]) == 1
            pending = response["pending_tools"][0]
            assert pending.get("terminal_auto_watch", False) is automatic
            assert pending["terminal_watch"] is True
            if subscription is not None:
                assert pending["task_id"] == subscription.id
            assert result.id is not None
            assert await external_work_crud.suspend_claimed(db, work=work, worker_id=worker_id, pending_tools=response["pending_tools"])
            return work, subscription, pending["task_id"], result.id

        output_text = "abc"
        if match_subscription:
            output_text = "never-seen"
        output = {
            "event": "output",
            "condition": "output",
            "matched": True,
            "terminal_session_id": TERMINAL_SESSION_ID,
            "session_status": TerminalSessionStatus.RUNNING.value,
            "after_offset": 0,
            "start_offset": 0,
            "next_offset": len(output_text.encode("utf-8")),
            "latest_offset": len(output_text.encode("utf-8")),
            "oldest_available_offset": 0,
            "output": output_text,
            "output_truncated": False,
            "eof": False,
            "matched_watch_task_ids": [],
            "watch_results": {},
        }

        async def _helper_complete_output(task: BackgroundTask) -> None:
            terminal = await db.get(TerminalSession, TERMINAL_SESSION_ID)
            assert terminal is not None
            terminal.next_output_offset = len(output_text.encode("utf-8"))
            db.add(terminal)
            await db.commit()
            await _complete_auto_watch(db, task=task, worker_id="mixed-cancel-observer", content=output)

        work_a, subscription_a, pending_a, result_a_id = await _helper_start_wait("mixed-cancel-a", a_automatic)
        work_b, subscription_b, pending_b, _result_b_id = await _helper_start_wait("mixed-cancel-b", not a_automatic)
        assert work_a.id is not None and work_b.id is not None
        root = await background_task_crud.get_active_terminal_watch(db, UID, SESSION_ID, TERMINAL_SESSION_ID, automatic_only=True)
        assert root is not None and root.id is not None
        automatic_work = work_b
        automatic_pending = pending_b
        if a_automatic:
            automatic_work = work_a
            automatic_pending = pending_a
        assert root.id == automatic_pending
        assert root.extra["origin_work_id"] == work_b.id
        assert root.extra["origin_work_identity"] == work_b.dedupe_key
        assert root.extra["output_waiters"] == {str(automatic_work.id): {"identity": automatic_work.dedupe_key, "after_offset": 0}}
        if match_subscription:
            assert subscription_a is not None and subscription_a.id is not None
            output["matched_watch_task_ids"] = [subscription_a.id]
            output["watch_results"] = {
                str(subscription_a.id): {
                    "event": "output_contains",
                    "condition": "output_contains",
                    "matched": True,
                    "terminal_session_id": TERMINAL_SESSION_ID,
                    "session_status": TerminalSessionStatus.RUNNING.value,
                    "after_offset": 0,
                    "start_offset": 0,
                    "next_offset": len(output_text.encode("utf-8")),
                    "latest_offset": len(output_text.encode("utf-8")),
                    "oldest_available_offset": 0,
                    "output": output_text,
                    "output_truncated": False,
                    "eof": False,
                    "matched_text": "never-seen",
                    "match_context": "",
                }
            }

        exit_task = root
        expected_output_content = output
        expected_deliveries = {str(automatic_work.id)}
        if match_subscription:
            expected_deliveries.add(str(work_a.id))
            assert subscription_a is not None
            expected_output_content = {**output, "completed_watch_task_ids": [subscription_a.id]}
        if after_output:
            await _helper_complete_output(root)
            assert root.result["content"] == expected_output_content
            assert set(root.extra["terminal_watch_deliveries"]) == expected_deliveries
            assert all(delivery["consumed"] is False and delivery["routed"] is False for delivery in root.extra["terminal_watch_deliveries"].values())
            exit_task_id = root.extra["next_auto_watch_task_id"]
            exit_task = await db.get(BackgroundTask, exit_task_id)
            assert exit_task is not None
            assert exit_task.arguments["condition"] == "process_exit"
            assert exit_task.extra["output_waiters"] == {}
        if match_subscription:
            assert subscription_a is not None
            await db.refresh(subscription_a)
            assert subscription_a.status == BackgroundTaskStatus.SUCCEEDED
            assert subscription_a.result["content"]["condition"] == "output_contains"
            assert subscription_a.result["content"]["matched"] is True
            active_subscriptions = await background_task_crud.list_terminal_watch_subscriptions(
                db,
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                terminal_session_id=TERMINAL_SESSION_ID,
            )
            assert active_subscriptions == []

        original_result = copy.deepcopy(root.result)
        await cancel_origin_work_background_tasks(db, uid=UID, session_id=SESSION_ID, profile_id=PROFILE_ID, work_ids=[work_b.id])
        await db.refresh(root)
        await db.refresh(work_a)
        await db.refresh(work_b)
        terminal = await db.get(TerminalSession, TERMINAL_SESSION_ID, populate_existing=True)
        assert terminal is not None and terminal.status == TerminalSessionStatus.RUNNING
        assert root.result == original_result
        expected_waiters = {}
        if a_automatic:
            expected_waiters[str(work_a.id)] = {"identity": work_a.dedupe_key, "after_offset": 0}
        assert root.extra["origin_work_id"] == work_a.id
        assert root.extra["origin_work_identity"] == work_a.dedupe_key
        assert root.extra["output_waiters"] == expected_waiters
        if after_output and not a_automatic and not match_subscription:
            assert root.status == BackgroundTaskStatus.SUCCEEDED
            assert root.reply_status == BackgroundTaskReplyStatus.SUCCEEDED
            assert root.extra["terminal_watch_deliveries"] == {}
        if match_subscription:
            assert root.status == BackgroundTaskStatus.SUCCEEDED
            assert root.reply_status == BackgroundTaskReplyStatus.PENDING
            assert root.extra["terminal_watch_deliveries"] == {str(work_a.id): {"identity": work_a.dedupe_key, "consumed": False, "routed": False}}
        assert work_a.status == work_b.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        if not after_output:
            assert root.status == BackgroundTaskStatus.PENDING and root.auto_reply is True
        if subscription_b is not None:
            await db.refresh(subscription_b)
            assert subscription_b.status == BackgroundTaskStatus.CANCELLED and subscription_b.result is None
        expected_subscription_status = BackgroundTaskStatus.PENDING
        if match_subscription:
            expected_subscription_status = BackgroundTaskStatus.SUCCEEDED
        if subscription_a is not None:
            await db.refresh(subscription_a)
            assert subscription_a.status == expected_subscription_status
        if after_output:
            await db.refresh(exit_task)
            assert exit_task.extra["output_waiters"] == {}
        if after_output and not a_automatic and not match_subscription:
            assert exit_task.status == BackgroundTaskStatus.PENDING
            assert exit_task.extra["origin_work_id"] == work_a.id
            assert exit_task.extra["origin_work_identity"] == work_a.dedupe_key
            assert root.extra["terminal_watch_deliveries"] == {}
        if match_subscription:
            assert exit_task.status == BackgroundTaskStatus.CANCELLED
        if after_output and a_automatic:
            assert root.status == BackgroundTaskStatus.SUCCEEDED
            assert set(root.extra["terminal_watch_deliveries"]) == {str(work_a.id)}
            assert exit_task.status == BackgroundTaskStatus.CANCELLED

        if a_automatic and not after_output:
            await _helper_complete_output(root)
        if a_automatic:
            successor = await db.get(BackgroundTask, root.extra["next_auto_watch_task_id"])
            assert successor is not None and successor.extra["output_waiters"] == {}

        delivery_task = root
        expected_task_id = root.id
        if not a_automatic and not match_subscription:
            terminal.status = TerminalSessionStatus.EXITED
            terminal.exit_code = 0
            db.add(terminal)
            await db.commit()
            await _complete_auto_watch(
                db,
                task=exit_task,
                worker_id="mixed-cancel-exit-observer",
                content={
                    "event": "process_exit",
                    "eof": True,
                    "next_offset": terminal.next_output_offset,
                    "terminal_session_id": TERMINAL_SESSION_ID,
                    "exit_code": 0,
                    "session_status": TerminalSessionStatus.EXITED.value,
                    "matched_watch_task_ids": [],
                    "watch_results": {},
                },
            )
            assert subscription_a is not None
            await db.refresh(subscription_a)
            assert subscription_a.status == BackgroundTaskStatus.SUCCEEDED
            delivery_task = exit_task
            expected_task_id = subscription_a.id
        if match_subscription:
            assert subscription_a is not None
            expected_task_id = subscription_a.id

        assert set(delivery_task.extra["terminal_watch_deliveries"]) == {str(work_a.id)}
        assert await route_terminal_auto_watch_reply(db, delivery_task)
        await db.refresh(work_a)
        await db.refresh(work_b)
        assert work_a.status == SessionReplyWorkStatus.READY_FOR_LLM
        assert work_b.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        claimed = await session_reply_work_item_crud.claim_next(db, worker_id="mixed-cancel-resume", lease_seconds=300)
        assert claimed is not None and claimed.id == work_a.id
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed.id, "mixed-cancel-resume")
        assert await prepare_terminal_auto_watch_resume(db, claimed, "mixed-cancel-resume")
        checkpoint = dict(await session_reply_work_item_crud.get_checkpoint(db, claimed.id) or {})
        marker_ids = checkpoint["pending_resume_message_ids"]
        assert len(marker_ids) == 1
        marker = await db.get(Message, marker_ids[0])
        assert marker is not None
        payload = json.loads(marker.content or "{}")
        assert payload["task_id"] == expected_task_id
        if a_automatic:
            assert payload["task"]["event"] == "output" and payload["task"]["output"] == "abc"
        if not a_automatic and not match_subscription:
            assert payload["original_tool_result_message_id"] == result_a_id
            assert payload["task"]["event"] == "process_exit"
            assert payload["task"]["condition"] == "output_contains" and payload["task"]["matched"] is False
        if match_subscription:
            assert payload["original_tool_result_message_id"] == result_a_id
            assert payload["task"]["event"] == "output_contains"
            assert payload["task"]["condition"] == "output_contains" and payload["task"]["matched"] is True
            assert payload["task"]["matched_text"] == "never-seen"
            assert payload["task"]["output"] == "never-seen"

        assert await route_terminal_auto_watch_reply(db, delivery_task)
        assert await prepare_terminal_auto_watch_resume(db, claimed, "mixed-cancel-resume")
        markers = list((await db.execute(select(Message).where(Message.session_id == SESSION_ID, Message.type == MessageType.BACKGROUND_TASK_RESULT))).scalars().all())
        assert [item.id for item in markers] == marker_ids
        await db.refresh(delivery_task)
        assert delivery_task.reply_status == BackgroundTaskReplyStatus.SUCCEEDED
        assert delivery_task.extra["terminal_watch_deliveries"][str(work_a.id)]["consumed"] is True
        assert await session_reply_work_item_crud.mark_terminal(db, work_id=claimed.id, worker_id="mixed-cancel-resume", status=SessionReplyWorkStatus.SUCCEEDED)
        await db.refresh(work_a)
        await db.refresh(work_b)
        assert work_a.status == SessionReplyWorkStatus.SUCCEEDED
        assert work_b.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        if match_subscription:
            assert subscription_a is not None
            await db.refresh(subscription_a)
            assert subscription_a.status == BackgroundTaskStatus.SUCCEEDED
            assert subscription_a.result["content"]["matched_text"] == "never-seen"
        if subscription_b is not None:
            await db.refresh(subscription_b)
            assert subscription_b.status == BackgroundTaskStatus.CANCELLED and subscription_b.result is None
        events = list((await db.execute(select(SessionEvent).where(SessionEvent.session_id == SESSION_ID))).scalars().all())
        assert [event.event["work_id"] for event in events if event.event.get("type") == "work_ready"] == [work_a.id]
