import json
from hashlib import shake_256
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlmodel import select

import app.providers.database as database_provider
from app.core.background_tasks.terminal_watch_coordinator import persist_terminal_completion
from app.core.background_tasks.terminal_watch_reply import prepare_terminal_auto_watch_resume, route_terminal_auto_watch_reply
from app.core.constants import (
    AGENT_WORK_TOOL_NAME,
    MANAGE_TODO_TOOL_NAME,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    SHELL_TOOL_NAME,
    TERMINAL_TOOL_NAME,
)
from app.core.crud.session.external_work import external_work_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.task.background import background_task_crud
from app.core.dispatchers.dispatcher import ChatDispatcher
from app.core.session_reply_queue import consumer as consumer_module
from app.core.session_reply_queue import executor_interactive as executor_interactive_module
from app.core.session_reply_queue import executor_lifecycle as executor_lifecycle_module
from app.core.session_reply_queue.child_checkpoint import recover_child_work_wait
from app.core.session_reply_queue.manager import SessionReplyQueueManager
from app.core.terminal.manager import terminal_session_manager
from app.core.terminal.schemas import (
    ALL_TERMINAL_ACTIONS,
    ShellInteractiveHandoffResult,
    TerminalOutputBufferState,
    TerminalOutputReadStatus,
    TerminalPermissionScope,
    TerminalReadResult,
    TerminalSessionSnapshot,
    TerminalSessionStatus,
    TerminalWriteResult,
)
from app.core.tools.terminal_watch import ensure_terminal_auto_watch
from app.core.utils.dispatcher.external_work import build_terminal_wait_response
from app.core.utils.dispatcher.save_assistant_message import save_assistant_message
from app.core.utils.dispatcher.save_message import save_message
from app.core.utils.dispatcher.save_tool_response import save_tool_response
from app.core.utils.dispatcher.truncate_tool_result import truncate_tool_messages_for_budget
from app.models.agent_work import AgentWorkReportTarget, AgentWorkSpec
from app.models.background_task import BackgroundTask, BackgroundTaskStatus
from app.models.message import InternalMessage, InternalToolCall, Message, MessageRole, MessageType
from app.models.profile import Profile
from app.models.session_reply_work_item import SessionReplySourceType, SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from app.models.subagent import Subagent, SubagentToolCall, SubagentWork
from app.models.terminal_session import TerminalSession
from tests.integration.terminal.terminal_auto_watch_support import (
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
from tests.unit.response_test_support import llm_response_payload

__all__ = ("terminal_auto_watch_database",)


def _terminal_snapshot_receipt(latest_offset: int) -> dict:
    return TerminalSessionSnapshot(
        terminal_session_id=TERMINAL_SESSION_ID,
        status=TerminalSessionStatus.RUNNING,
        permission_scope=TerminalPermissionScope(
            owner_uid=UID,
            owner_session_id=SESSION_ID,
            original_tool_call_id="initial-terminal-watch-call",
        ),
        output_buffer=TerminalOutputBufferState(
            capacity_bytes=max(1, latest_offset),
            oldest_offset=0,
            next_offset=latest_offset,
            oldest_sequence=1,
            next_sequence=2 if latest_offset else 1,
        ),
    ).model_dump(mode="json")


def _terminal_read_receipt(start_offset: int, next_offset: int, latest_offset: int, output: str) -> dict:
    receipt = _terminal_snapshot_receipt(latest_offset)
    receipt.update(
        TerminalReadResult(
            terminal_session_id=TERMINAL_SESSION_ID,
            read_status=TerminalOutputReadStatus.OK,
            requested_offset=start_offset,
            start_offset=start_offset,
            next_offset=next_offset,
            oldest_available_offset=0,
            latest_offset=latest_offset,
            sequence=1,
            output=output,
            eof=False,
        ).model_dump(mode="json")
    )
    return receipt


def _read_call(tool_call_id: str, offset: int, *, read_output: bool = True) -> InternalToolCall:
    return InternalToolCall(
        id=tool_call_id,
        name=TERMINAL_TOOL_NAME,
        arguments={
            "operation": "read",
            "terminal_session_id": TERMINAL_SESSION_ID,
            "offset": offset,
            "read_output": read_output,
        },
    )


async def _save_receipt_and_build_wait(
    db: AsyncSession,
    tool_call: InternalToolCall,
    receipt: dict,
) -> tuple[InternalMessage, dict | None]:
    receipt_body = json.dumps(receipt, ensure_ascii=False)
    tool_result = await save_tool_response(
        db,
        SESSION_ID,
        UID,
        PROFILE_ID,
        InternalMessage(role=MessageRole.TOOL, tool_call_id=tool_call.id, content=receipt_body),
        [],
        [],
    )
    assert tool_result.id is not None
    wait_response = await build_terminal_wait_response(
        db,
        uid=UID,
        session_id=SESSION_ID,
        profile_id=PROFILE_ID,
        tool_calls=[tool_call],
        tool_results=[tool_result],
        response_id=f"{tool_call.id}-response",
    )
    persisted_result = await db.get(Message, tool_result.id)
    assert persisted_result is not None
    persisted_internal_result = InternalMessage.model_validate_json(persisted_result.content or "{}")
    assert persisted_internal_result.tool_call_id == tool_call.id
    assert persisted_internal_result.content == receipt_body
    return tool_result, wait_response


async def _persisted_work_and_progress(db: AsyncSession, work_id: int) -> tuple[SessionReplyWorkItem, dict]:
    work = await db.get(SessionReplyWorkItem, work_id)
    assert work is not None
    await db.refresh(work)
    state = work.execution_state if isinstance(work.execution_state, dict) else {}
    saved = state.get("terminal_read_progress")
    assert isinstance(saved, dict)
    assert saved.get("input_message_ids") == list(work.input_message_ids or [])
    terminals = saved.get("terminals")
    assert isinstance(terminals, dict)
    progress = terminals.get(TERMINAL_SESSION_ID)
    assert isinstance(progress, dict)
    return work, progress


async def _set_terminal_output_boundary(db: AsyncSession, next_offset: int) -> None:
    terminal_session = await db.get(TerminalSession, TERMINAL_SESSION_ID)
    assert terminal_session is not None
    terminal_session.next_output_offset = next_offset
    terminal_session.next_output_sequence = 2 if next_offset else 1
    db.add(terminal_session)
    await db.commit()


@pytest.mark.asyncio
async def test_terminal_spilled_read_does_not_mark_unseen_output_as_read(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    worker_id = "terminal-read-progress-spilled-worker"
    output = shake_256(b"terminal-read-budget-spill").hexdigest(8192)
    receipt = _terminal_read_receipt(0, len(output), len(output), output)
    original_content = json.dumps(receipt, ensure_ascii=False)
    read_call = _read_call("terminal-read-progress-spilled", 0)
    message = InternalMessage(role=MessageRole.TOOL, tool_call_id=read_call.id, content=original_content)
    stats = truncate_tool_messages_for_budget(
        [message],
        context_window_k=32,
        budget_tokens=1500,
        uid=UID,
        session_id=SESSION_ID,
        spill_dir=tmp_path,
    )
    assert stats.truncated_count == 1
    spilled_receipt = json.loads(message.content or "{}")
    assert spilled_receipt.get("full_result_saved") is True
    assert spilled_receipt.get("full_result_path")
    assert spilled_receipt["terminal_session_id"] == TERMINAL_SESSION_ID
    assert spilled_receipt["status"] == TerminalSessionStatus.RUNNING.value
    assert spilled_receipt["start_offset"] == 0
    assert spilled_receipt["next_offset"] == len(output)
    assert 0 < len(spilled_receipt["output"]) < len(output)
    full_result_path = Path(spilled_receipt["full_result_path"])
    assert full_result_path.is_relative_to(tmp_path)
    full_content = full_result_path.read_text(encoding="utf-8")
    assert full_content == original_content
    assert json.loads(full_content)["output"] == output

    async with terminal_auto_watch_database() as db:
        await _set_terminal_output_boundary(db, len(output))
        work = await _create_claimed_reply_work(db, worker_id=worker_id)
        work.input_message_ids = []
        await db.commit()

        result = await save_tool_response(db, SESSION_ID, UID, PROFILE_ID, message, [], [])
        assert result.id is not None
        wait_response = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=[read_call],
            tool_results=[result],
            response_id="terminal-read-progress-spilled-response",
        )
        assert wait_response is None
        assert await _terminal_watch_tasks(db) == []
        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress.get("ranges", []) == []


@pytest.mark.parametrize(
    ("pages", "expected_ranges", "expected_after_offset"),
    [
        pytest.param(
            [
                ("same", 0, 4, [[0, 4]]),
                ("same", 4, 8, [[0, 8]]),
                ("meij", 6, 10, [[0, 10]]),
                ("mn", 12, 14, [[0, 10], [12, 14]]),
            ],
            [[0, 10], [12, 14]],
            14,
            id="unread-gap-does-not-change-observation-start",
        ),
        pytest.param(
            [
                ("same", 0, 4, [[0, 4]]),
                ("same", 4, 8, [[0, 8]]),
                ("meij", 6, 10, [[0, 10]]),
                ("mn", 12, 14, [[0, 10], [12, 14]]),
                ("kl", 10, 12, [[0, 14]]),
            ],
            [[0, 14]],
            14,
            id="fully-read-boundary",
        ),
    ],
)
@pytest.mark.asyncio
async def test_terminal_read_pages_persist_offsets_and_replay_only_the_original_watch(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    pages: list[tuple[str, int, int, list[list[int]]]],
    expected_ranges: list[list[int]],
    expected_after_offset: int,
) -> None:
    worker_id = f"terminal-read-progress-pages-{expected_after_offset}"

    async with terminal_auto_watch_database() as db:
        await _set_terminal_output_boundary(db, 14)
        work = await _create_claimed_reply_work(db, worker_id=worker_id)
        work.input_message_ids = []
        await db.commit()

        for page_index, (output, start_offset, next_offset, page_ranges) in enumerate(pages):
            receipt = _terminal_read_receipt(start_offset, next_offset, 14, output)
            assert receipt["next_offset"] == next_offset
            assert receipt["latest_offset"] == 14
            call = _read_call(f"terminal-read-progress-page-{expected_after_offset}-{page_index}", start_offset)
            _tool_result, wait_response = await _save_receipt_and_build_wait(db, call, receipt)
            assert wait_response is None
            persisted_work, progress = await _persisted_work_and_progress(db, work.id)
            assert persisted_work.status == SessionReplyWorkStatus.RUNNING
            assert progress["ranges"] == page_ranges

    async with terminal_auto_watch_database() as db:
        persisted_work = await db.get(SessionReplyWorkItem, work.id)
        assert persisted_work is not None
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (persisted_work.id, worker_id)
        duplicate_output, duplicate_start, duplicate_end, _page_ranges = pages[-1]
        repeated_call = _read_call(f"terminal-read-progress-reopen-{expected_after_offset}", duplicate_start)
        repeated_receipt = _terminal_read_receipt(duplicate_start, duplicate_end, 14, duplicate_output)
        repeated_result, wait_response = await _save_receipt_and_build_wait(db, repeated_call, repeated_receipt)
        assert wait_response is not None
        assert wait_response["status"] == "waiting_external_work"
        assert len(wait_response["pending_tools"]) == 1
        pending_tool = wait_response["pending_tools"][0]
        assert pending_tool["tool_call_id"] == repeated_call.id
        assert pending_tool["terminal_auto_watch"] is True
        watch_task = await db.get(BackgroundTask, pending_tool["task_id"])
        assert watch_task is not None
        assert watch_task.arguments["condition"] == "output"
        assert watch_task.arguments["after_offset"] == expected_after_offset
        assert len(await _terminal_watch_tasks(db)) == 1

        persisted_work, progress = await _persisted_work_and_progress(db, persisted_work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress["ranges"] == expected_ranges
        assert progress["last_wait_offset"] == expected_after_offset

        replay_response = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=[repeated_call],
            tool_results=[repeated_result],
            response_id="terminal-read-progress-same-call-replay",
        )
        assert replay_response is not None
        assert replay_response["pending_tools"][0]["task_id"] == watch_task.id
        assert len(await _terminal_watch_tasks(db)) == 1

        cancelled_watch = await background_task_crud.cancel_user_task(db, task_id=watch_task.id, uid=UID)
        assert cancelled_watch is not None
        assert cancelled_watch.status == BackgroundTaskStatus.CANCELLED
        cancelled_replay = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=[repeated_call],
            tool_results=[repeated_result],
            response_id="terminal-read-progress-cancelled-replay",
        )
        assert cancelled_replay is None
        assert len(await _terminal_watch_tasks(db)) == 1
        persisted_work, progress = await _persisted_work_and_progress(db, persisted_work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress["ranges"] == expected_ranges


@pytest.mark.asyncio
async def test_terminal_status_read_waits_only_after_unchanged_status_and_write_resets_it(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
) -> None:
    worker_id = "terminal-read-progress-status-worker"
    snapshot = _terminal_snapshot_receipt(6)

    async with terminal_auto_watch_database() as db:
        await _set_terminal_output_boundary(db, 6)
        work = await _create_claimed_reply_work(db, worker_id=worker_id)
        work.input_message_ids = []
        await db.commit()

        first_call = _read_call("terminal-read-progress-status-first", 0, read_output=False)
        _first_result, first_wait = await _save_receipt_and_build_wait(db, first_call, snapshot)
        assert first_wait is None
        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress["status"]["output_buffer_next_offset"] == 6
        assert progress.get("ranges", []) == []

        repeated_call = _read_call("terminal-read-progress-status-repeat", 0, read_output=False)
        repeated_result, repeated_wait = await _save_receipt_and_build_wait(db, repeated_call, snapshot)
        assert repeated_wait is not None
        assert repeated_wait["status"] == "waiting_external_work"
        assert repeated_wait["pending_tools"][0]["terminal_auto_watch"] is True
        status_watch = await db.get(BackgroundTask, repeated_wait["pending_tools"][0]["task_id"])
        assert status_watch is not None
        assert status_watch.arguments["after_offset"] == 6
        assert len(await _terminal_watch_tasks(db)) == 1
        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress["last_wait_offset"] == 6

        write_call = InternalToolCall(
            id="terminal-read-progress-status-write",
            name=TERMINAL_TOOL_NAME,
            arguments={
                "operation": "write",
                "terminal_session_id": TERMINAL_SESSION_ID,
                "data": "input\n",
            },
        )
        write_receipt = TerminalWriteResult(
            terminal_session_id=TERMINAL_SESSION_ID,
            request_id="terminal-read-progress-status-write-request",
            duplicate=False,
            session_status=TerminalSessionStatus.RUNNING,
            bytes_written=6,
            read_offset=6,
        ).model_dump(mode="json")
        _write_result, write_wait = await _save_receipt_and_build_wait(db, write_call, write_receipt)
        assert write_wait is None
        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert "status" not in progress
        assert progress.get("ranges", []) == []

        post_write_call = _read_call("terminal-read-progress-status-after-write", 0, read_output=False)
        _post_write_result, post_write_wait = await _save_receipt_and_build_wait(db, post_write_call, snapshot)
        assert post_write_wait is None
        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress["status"]["output_buffer_next_offset"] == 6
        assert progress.get("ranges", []) == []

        unchanged_call = _read_call("terminal-read-progress-status-after-write-repeat", 0, read_output=False)
        _unchanged_result, unchanged_wait = await _save_receipt_and_build_wait(db, unchanged_call, snapshot)
        assert unchanged_wait is not None
        assert unchanged_wait["status"] == "waiting_external_work"
        assert unchanged_wait["pending_tools"][0]["task_id"] == status_watch.id
        assert len(await _terminal_watch_tasks(db)) == 1
        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress.get("ranges", []) == []
        assert progress["last_wait_offset"] == 6


@pytest.mark.parametrize(
    ("pages", "expected_ranges", "expected_after_offset"),
    [
        pytest.param([(0, 3), (0, 3)], [[0, 3]], 6, id="same-page"),
        pytest.param([(0, 3), (0, 6)], [[0, 6]], 6, id="same-start-longer"),
        pytest.param([(0, 6), (0, 3)], [[0, 6]], 6, id="same-start-shorter"),
        pytest.param([(0, 4), (2, 6)], [[0, 6]], 6, id="overlap-forward"),
        pytest.param([(2, 6), (0, 4)], [[0, 6]], 6, id="overlap-reversed"),
        pytest.param([(6, 6), (0, 6)], [[0, 6]], 6, id="empty-then-new"),
        pytest.param([(0, 6), (6, 6)], [[0, 6]], 6, id="new-then-empty"),
    ],
)
@pytest.mark.asyncio
async def test_terminal_same_round_reads_wait_only_when_all_pages_were_seen(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    pages: list[tuple[int, int]],
    expected_ranges: list[list[int]],
    expected_after_offset: int,
) -> None:
    worker_id = "terminal-read-progress-double-read-worker"
    output = "abcdef"

    async with terminal_auto_watch_database() as db:
        await _set_terminal_output_boundary(db, len(output))
        work = await _create_claimed_reply_work(db, worker_id=worker_id)
        work.input_message_ids = []
        await db.commit()

        async def _build_read_batch(round_id: str) -> tuple[list[InternalToolCall], list[InternalMessage], dict | None]:
            calls: list[InternalToolCall] = []
            results: list[InternalMessage] = []
            for index, (start, end) in enumerate(pages):
                call = _read_call(f"terminal-double-read-{round_id}-{index}", start)
                receipt = _terminal_snapshot_receipt(len(output))
                if start == end:
                    receipt.update(_empty_terminal_read_receipt(offset=start))
                if start < end:
                    receipt = _terminal_read_receipt(start, end, len(output), output[start:end])
                result = await save_tool_response(
                    db,
                    SESSION_ID,
                    UID,
                    PROFILE_ID,
                    InternalMessage(role=MessageRole.TOOL, tool_call_id=call.id, content=json.dumps(receipt)),
                    [],
                    [],
                )
                assert result.id is not None
                calls.append(call)
                results.append(result)
            wait = await build_terminal_wait_response(
                db,
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                tool_calls=calls,
                tool_results=results,
                response_id=f"terminal-double-read-{round_id}-response",
            )
            return calls, results, wait

        first_calls, first_results, first_wait = await _build_read_batch("first")
        assert first_wait is None
        assert await _terminal_watch_tasks(db) == []
        first_replay = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=first_calls,
            tool_results=first_results,
            response_id="terminal-double-read-first-replay-response",
        )
        assert first_replay is None
        assert await _terminal_watch_tasks(db) == []
        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress["ranges"] == expected_ranges

        repeated_calls, repeated_results, repeated_wait = await _build_read_batch("repeat")
        assert repeated_wait is not None
        assert repeated_wait["status"] == "waiting_external_work"
        assert len(repeated_wait["pending_tools"]) == 1
        pending_tool = repeated_wait["pending_tools"][0]
        assert pending_tool["tool_call_id"] == repeated_calls[-1].id
        assert pending_tool["terminal_auto_watch"] is True
        watch_task = await db.get(BackgroundTask, pending_tool["task_id"])
        assert watch_task is not None
        assert watch_task.arguments["condition"] == "output"
        assert watch_task.arguments["after_offset"] == expected_after_offset
        assert len(await _terminal_watch_tasks(db)) == 1
        repeated_replay = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=repeated_calls,
            tool_results=repeated_results,
            response_id="terminal-double-read-repeated-replay-response",
        )
        assert repeated_replay is not None
        assert repeated_replay["pending_tools"][0]["task_id"] == watch_task.id
        assert len(await _terminal_watch_tasks(db)) == 1
        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress["ranges"] == expected_ranges
        assert progress["last_wait_offset"] == expected_after_offset

        cancelled_watch = await background_task_crud.cancel_user_task(db, task_id=watch_task.id, uid=UID)
        assert cancelled_watch is not None
        assert cancelled_watch.status == BackgroundTaskStatus.CANCELLED
        cancelled_replay = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=repeated_calls,
            tool_results=repeated_results,
            response_id="terminal-double-read-cancelled-replay-response",
        )
        assert cancelled_replay is None
        assert len(await _terminal_watch_tasks(db)) == 1


@pytest.mark.parametrize("tool_order", ["primary-then-secondary", "secondary-then-primary"])
@pytest.mark.asyncio
async def test_terminal_same_round_new_primary_output_suppresses_secondary_empty_read_watch(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    tool_order: str,
) -> None:
    worker_id = f"terminal-read-progress-cross-terminal-{tool_order}"

    async with terminal_auto_watch_database() as db:
        await _set_terminal_output_boundary(db, 6)
        work = await _create_claimed_reply_work(db, worker_id=worker_id)
        work.input_message_ids = []
        await db.commit()

        primary_call = _read_call(f"{worker_id}-primary", 0)
        secondary_call = InternalToolCall(
            id=f"{worker_id}-secondary",
            name=TERMINAL_TOOL_NAME,
            arguments={
                "operation": "read",
                "terminal_session_id": SECOND_TERMINAL_SESSION_ID,
                "offset": 0,
                "read_output": True,
            },
        )
        primary_receipt = _terminal_read_receipt(0, 6, 6, "abcdef")
        secondary_receipt = _empty_terminal_read_receipt(
            terminal_session_id=SECOND_TERMINAL_SESSION_ID,
        )
        primary_result = await save_tool_response(
            db,
            SESSION_ID,
            UID,
            PROFILE_ID,
            InternalMessage(
                role=MessageRole.TOOL,
                tool_call_id=primary_call.id,
                content=json.dumps(primary_receipt, ensure_ascii=False),
            ),
            [],
            [],
        )
        secondary_result = await save_tool_response(
            db,
            SESSION_ID,
            UID,
            PROFILE_ID,
            InternalMessage(
                role=MessageRole.TOOL,
                tool_call_id=secondary_call.id,
                content=json.dumps(secondary_receipt, ensure_ascii=False),
            ),
            [],
            [],
        )
        assert primary_result.id is not None
        assert secondary_result.id is not None

        tool_calls = [primary_call, secondary_call]
        tool_results = [primary_result, secondary_result]
        if tool_order == "secondary-then-primary":
            tool_calls.reverse()
            tool_results.reverse()
        wait_response = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=tool_calls,
            tool_results=tool_results,
            response_id=f"{worker_id}-response",
        )

        assert wait_response is None
        assert await _terminal_watch_tasks(db) == []
        replay_response = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=tool_calls,
            tool_results=tool_results,
            response_id=f"{worker_id}-replay-response",
        )
        assert replay_response is None
        assert await _terminal_watch_tasks(db) == []
        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress["ranges"] == [[0, 6]]


@pytest.mark.asyncio
async def test_terminal_latest_empty_read_waits_from_latest_offset_without_prior_empty_read(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
) -> None:
    worker_id = "terminal-read-progress-latest-empty-worker"
    latest_offset = 100

    async with terminal_auto_watch_database() as db:
        await _set_terminal_output_boundary(db, latest_offset)
        work = await _create_claimed_reply_work(db, worker_id=worker_id)
        work.input_message_ids = []
        await db.commit()

        read_call = _read_call(f"{worker_id}-read", latest_offset)
        read_receipt = _empty_terminal_read_receipt(offset=latest_offset)
        _tool_result, wait_response = await _save_receipt_and_build_wait(db, read_call, read_receipt)

        assert read_receipt["read_status"] == TerminalOutputReadStatus.EMPTY.value
        assert read_receipt["requested_offset"] == latest_offset
        assert read_receipt["latest_offset"] == latest_offset
        assert wait_response is not None
        assert wait_response["status"] == "waiting_external_work"
        assert len(wait_response["pending_tools"]) == 1
        pending_tool = wait_response["pending_tools"][0]
        assert pending_tool["tool_call_id"] == read_call.id
        assert pending_tool["terminal_auto_watch"] is True
        watch_task = await db.get(BackgroundTask, pending_tool["task_id"])
        assert watch_task is not None
        assert watch_task.arguments["condition"] == "output"
        assert watch_task.arguments["after_offset"] == latest_offset
        assert len(await _terminal_watch_tasks(db)) == 1

        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress.get("ranges", []) == []
        assert progress["last_tool_call_id"] == read_call.id
        assert progress["last_wait_offset"] == latest_offset


@pytest.mark.parametrize(
    ("write_receipt", "write_execution_status", "should_wait"),
    [
        pytest.param(
            TerminalWriteResult(
                terminal_session_id=TERMINAL_SESSION_ID,
                request_id="terminal-read-progress-round-write-request",
                duplicate=False,
                session_status=TerminalSessionStatus.RUNNING,
                bytes_written=6,
                read_offset=0,
            ).model_dump(mode="json"),
            "succeeded",
            False,
            id="write-succeeded",
        ),
        pytest.param(
            TerminalWriteResult(
                terminal_session_id=TERMINAL_SESSION_ID,
                request_id="terminal-read-progress-round-write-request",
                duplicate=True,
                session_status=TerminalSessionStatus.RUNNING,
                bytes_written=6,
                read_offset=0,
            ).model_dump(mode="json"),
            "succeeded",
            True,
            id="write-duplicate",
        ),
        pytest.param(
            {
                "status": "execution_unknown",
                "tool_name": TERMINAL_TOOL_NAME,
                "terminal_session_id": TERMINAL_SESSION_ID,
                "request_id": "terminal-read-progress-round-write-request",
                "error": "terminal write outcome unknown",
            },
            "execution_unknown",
            True,
            id="write-execution-unknown",
        ),
        pytest.param(
            {
                "status": "failed",
                "tool_name": TERMINAL_TOOL_NAME,
                "terminal_session_id": TERMINAL_SESSION_ID,
                "request_id": "terminal-read-progress-round-write-request",
                "error": "terminal write failed",
            },
            "failed",
            True,
            id="write-failed",
        ),
    ],
)
@pytest.mark.parametrize("tool_order", ["read-write", "write-read"], ids=["read-first", "write-first"])
@pytest.mark.asyncio
async def test_terminal_same_round_empty_read_waits_only_without_a_successful_write(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    write_receipt: dict,
    write_execution_status: str,
    should_wait: bool,
    tool_order: str,
) -> None:
    worker_id = f"terminal-read-progress-same-round-{write_execution_status}-{tool_order}"

    async with terminal_auto_watch_database() as db:
        work = await _create_claimed_reply_work(db, worker_id=worker_id)
        work.input_message_ids = []
        await db.commit()

        read_call = _read_call(f"{worker_id}-read", 0)
        write_call = InternalToolCall(
            id=f"{worker_id}-write",
            name=TERMINAL_TOOL_NAME,
            arguments={
                "operation": "write",
                "terminal_session_id": TERMINAL_SESSION_ID,
                "request_id": "terminal-read-progress-round-write-request",
                "data": "input\n",
            },
        )
        read_receipt = _empty_terminal_read_receipt()
        read_body = json.dumps(read_receipt, ensure_ascii=False)
        read_result = await save_tool_response(
            db,
            SESSION_ID,
            UID,
            PROFILE_ID,
            InternalMessage(
                role=MessageRole.TOOL,
                tool_call_id=read_call.id,
                content=read_body,
                tool_execution_status="succeeded",
            ),
            [],
            [],
        )
        write_body = json.dumps(write_receipt, ensure_ascii=False)
        write_result = await save_tool_response(
            db,
            SESSION_ID,
            UID,
            PROFILE_ID,
            InternalMessage(
                role=MessageRole.TOOL,
                tool_call_id=write_call.id,
                content=write_body,
                tool_execution_status=write_execution_status,
            ),
            [],
            [],
        )
        assert read_result.id is not None
        assert write_result.id is not None

        tool_calls = [read_call, write_call]
        tool_results = [read_result, write_result]
        if tool_order == "write-read":
            tool_calls.reverse()
            tool_results.reverse()
        watch_count_before_build = len(await _terminal_watch_tasks(db))
        wait_response = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=tool_calls,
            tool_results=tool_results,
            response_id=f"{worker_id}-response",
        )

        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert len(await _terminal_watch_tasks(db)) == watch_count_before_build + int(should_wait)
        assert (wait_response is not None) is should_wait
        if should_wait:
            assert wait_response["status"] == "waiting_external_work"
            assert len(wait_response["pending_tools"]) == 1
            pending_tool = wait_response["pending_tools"][0]
            assert pending_tool["tool_call_id"] == read_call.id
            assert pending_tool["terminal_auto_watch"] is True
            watch_task = await db.get(BackgroundTask, pending_tool["task_id"])
            assert watch_task is not None
            assert watch_task.arguments["condition"] == "output"
            assert watch_task.arguments["after_offset"] == 0
            assert progress["last_tool_call_id"] == read_call.id
            assert progress["last_wait_offset"] == 0
        if not should_wait:
            assert wait_response is None
            assert progress["last_tool_call_id"] == read_call.id


@pytest.mark.parametrize(
    ("execution_mode", "shell_execution_status", "should_wait"),
    [
        pytest.param("interactive", "succeeded", False, id="interactive-handoff"),
        pytest.param("interactive", "failed", True, id="interactive-failed"),
        pytest.param("interactive", "execution_unknown", True, id="interactive-unknown"),
        pytest.param("non_interactive", "succeeded", True, id="non-interactive"),
    ],
)
@pytest.mark.parametrize("tool_order", ["read-shell", "shell-read"])
@pytest.mark.asyncio
async def test_terminal_same_round_empty_read_waits_only_without_an_interactive_handoff(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    execution_mode: str,
    shell_execution_status: str,
    should_wait: bool,
    tool_order: str,
) -> None:
    worker_id = f"terminal-read-progress-shell-{execution_mode}-{shell_execution_status}-{tool_order}"

    async with terminal_auto_watch_database() as db:
        work = await _create_claimed_reply_work(db, worker_id=worker_id)
        work.input_message_ids = []
        await db.commit()

        read_call = _read_call(f"{worker_id}-read", 0)
        shell_call = InternalToolCall(
            id=f"{worker_id}-shell",
            name=SHELL_TOOL_NAME,
            arguments={"command": "test-command", "execution_mode": execution_mode},
        )
        shell_receipt = {
            "status": shell_execution_status,
            "tool_name": SHELL_TOOL_NAME,
            "error": "interactive shell creation outcome is unknown",
        }
        if shell_execution_status == "failed":
            shell_receipt["error"] = "interactive shell creation failed"
        if execution_mode == "non_interactive":
            shell_receipt = {"stdout": "done", "stderr": "", "exit_code": 0, "system_info": "test system"}
        if execution_mode == "interactive" and shell_execution_status == "succeeded":
            shell_receipt = ShellInteractiveHandoffResult(
                terminal_session_id=SECOND_TERMINAL_SESSION_ID,
                status=TerminalSessionStatus.RUNNING,
                output_buffer=TerminalOutputBufferState(
                    capacity_bytes=1_048_576,
                    oldest_offset=0,
                    next_offset=0,
                    oldest_sequence=1,
                    next_sequence=1,
                ),
            ).model_dump(mode="json")

        batch = [
            (read_call, _empty_terminal_read_receipt(), "succeeded"),
            (shell_call, shell_receipt, shell_execution_status),
        ]
        if tool_order == "shell-read":
            batch.reverse()

        results: list[InternalMessage] = []
        for call, receipt, status in batch:
            result = await save_tool_response(
                db,
                SESSION_ID,
                UID,
                PROFILE_ID,
                InternalMessage(
                    role=MessageRole.TOOL,
                    tool_call_id=call.id,
                    content=json.dumps(receipt, ensure_ascii=False),
                    tool_execution_status=status,
                ),
                [],
                [],
            )
            assert result.id is not None
            results.append(result)

        wait_response = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=[call for call, _receipt, _status in batch],
            tool_results=results,
            response_id=f"{worker_id}-response",
        )

        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress.get("ranges", []) == []
        assert progress["last_tool_call_id"] == read_call.id
        assert progress["last_wait_offset"] == 0
        watches = await _terminal_watch_tasks(db)
        if not should_wait:
            assert wait_response is None
            assert watches == []
            return
        assert wait_response is not None
        assert wait_response["status"] == "waiting_external_work"
        assert len(wait_response["pending_tools"]) == 1
        pending_tool = wait_response["pending_tools"][0]
        assert pending_tool["tool_call_id"] == read_call.id
        assert pending_tool["terminal_auto_watch"] is True
        assert pending_tool["terminal_session_id"] == TERMINAL_SESSION_ID
        assert len(watches) == 1
        assert watches[0].id == pending_tool["task_id"]
        assert watches[0].arguments["condition"] == "output"
        assert watches[0].arguments["after_offset"] == 0


@pytest.mark.asyncio
async def test_terminal_auto_watch_output_is_persisted_as_seen_before_the_next_read(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
) -> None:
    worker_id = "terminal-read-progress-auto-resume-worker"
    output = {
        "event": "output",
        "condition": "output",
        "matched": True,
        "terminal_session_id": TERMINAL_SESSION_ID,
        "session_status": TerminalSessionStatus.RUNNING.value,
        "after_offset": 0,
        "start_offset": 0,
        "next_offset": 6,
        "latest_offset": 6,
        "output": "abcdef",
        "output_truncated": False,
        "eof": False,
    }

    async with terminal_auto_watch_database() as db:
        work = await _create_claimed_reply_work(db, worker_id=worker_id)
        work.input_message_ids = []
        await db.commit()
        await _set_terminal_output_boundary(db, 6)
        auto_task = await ensure_terminal_auto_watch(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            terminal_session_id=TERMINAL_SESSION_ID,
            after_offset=0,
            session_status=TerminalSessionStatus.RUNNING,
            condition="output",
        )
        assert auto_task is not None
        assert auto_task.id is not None
        await _complete_auto_watch(db, task=auto_task, worker_id=worker_id, content=output)
        assert auto_task.status == BackgroundTaskStatus.SUCCEEDED
        assert (auto_task.result or {}).get("content") == output
        assert await route_terminal_auto_watch_reply(db, auto_task)
        assert await prepare_terminal_auto_watch_resume(db, work, worker_id)

        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress["ranges"] == [[0, 6]]
        markers = list(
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
        assert len(markers) == 1
        assert json.loads(markers[0].content or "{}")["task"] == output

        assert await prepare_terminal_auto_watch_resume(db, work, worker_id)
        repeated_markers = list(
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
        assert [marker.id for marker in repeated_markers] == [marker.id for marker in markers]

        same_output_call = _read_call("terminal-read-progress-auto-output-already-seen", 0)
        same_output_receipt = _terminal_read_receipt(0, 6, 6, "abcdef")
        _read_result, wait_response = await _save_receipt_and_build_wait(db, same_output_call, same_output_receipt)
        assert wait_response is not None
        assert wait_response["status"] == "waiting_external_work"
        assert wait_response["pending_tools"][0]["terminal_auto_watch"] is True
        next_watch = await db.get(BackgroundTask, wait_response["pending_tools"][0]["task_id"])
        assert next_watch is not None
        assert next_watch.arguments["condition"] == "output"
        assert next_watch.arguments["after_offset"] == 6
        assert len(await _terminal_watch_tasks(db)) == 2

        persisted_work, progress = await _persisted_work_and_progress(db, work.id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert progress["ranges"] == [[0, 6]]
        assert progress["last_wait_offset"] == 6
        final_markers = list(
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
        assert [marker.id for marker in final_markers] == [marker.id for marker in markers]


@pytest.mark.parametrize("watch_mode", ["automatic", "manual"], ids=["automatic", "manual"])
@pytest.mark.asyncio
async def test_new_foreground_message_does_not_inherit_waiting_terminal_read_progress(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    watch_mode: str,
    monkeypatch,
) -> None:
    worker_id = f"terminal-read-progress-new-message-{watch_mode}"
    old_work: SessionReplyWorkItem | None = None
    pending_tools: list[dict] = []
    user_message_text = f"new foreground instruction after {watch_mode} terminal wait"

    async with terminal_auto_watch_database() as db:
        if watch_mode == "automatic":
            old_work, _auto_task = await _create_claimed_auto_watch(db, worker_id=worker_id)
            old_work.input_message_ids = []
            await db.commit()
            empty_read = _read_call(f"terminal-read-progress-empty-{watch_mode}", 0)
            _empty_result, empty_wait = await _save_receipt_and_build_wait(
                db,
                empty_read,
                _empty_terminal_read_receipt(),
            )
            assert empty_wait is not None
            assert empty_wait["status"] == "waiting_external_work"
            pending_tools = empty_wait["pending_tools"]

        if watch_mode == "manual":
            old_work = await _create_claimed_reply_work(db, worker_id=worker_id)
            old_work.input_message_ids = []
            await db.commit()
            subscription, _watch_call, _queued_result, _queued_body = await _submit_terminal_watch_subscription(
                db,
                tool_call_id=f"terminal-read-progress-manual-subscription-{watch_mode}",
            )
            manual_wait = await build_terminal_wait_response(
                db,
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                tool_calls=[_watch_call],
                tool_results=[_queued_result],
                response_id=f"terminal-read-progress-manual-response-{watch_mode}",
            )
            assert manual_wait is not None
            assert manual_wait["status"] == "waiting_external_work"
            assert manual_wait["pending_tools"][0]["task_id"] == subscription.id
            pending_tools = manual_wait["pending_tools"]

        assert old_work is not None
        assert await external_work_crud.suspend_claimed(
            db,
            work=old_work,
            worker_id=worker_id,
            pending_tools=pending_tools,
        )
        await db.refresh(old_work)
        assert old_work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK

        profile = await db.get(Profile, PROFILE_ID)
        assert profile is not None
        queue_manager = SessionReplyQueueManager()
        watches_before_message = await _terminal_watch_tasks(db)
        watch_count_before_message = len(watches_before_message)
        watch_ids_before_message = {task.id for task in watches_before_message}
        new_message, new_work, submission_status, _events = await queue_manager.submit_user_message(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile=profile,
            message=user_message_text,
            attachments=None,
            source="http",
            stream_requested=False,
        )
        assert submission_status == "accepted"
        assert new_message.id is not None
        assert new_work.id is not None
        assert new_work.id != old_work.id
        assert "terminal_read_progress" not in (new_work.execution_state or {})

        new_worker_id = f"{worker_id}-new-work"
        claimed_new_work = await session_reply_work_item_crud.claim_next(
            db,
            worker_id=new_worker_id,
            lease_seconds=300,
        )
        assert claimed_new_work is not None
        assert claimed_new_work.id == new_work.id
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed_new_work.id, new_worker_id)
        frozen_input = await queue_manager.freeze_foreground_input(
            db,
            work=claimed_new_work,
            worker_id=new_worker_id,
        )
        assert frozen_input == (user_message_text, [], [new_message.id])
        await db.refresh(old_work)
        assert old_work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        await db.refresh(claimed_new_work)
        assert claimed_new_work.status == SessionReplyWorkStatus.RUNNING
        assert claimed_new_work.input_message_ids == [new_message.id]
        assert "terminal_read_progress" not in (claimed_new_work.execution_state or {})

        old_output_read = _read_call(f"terminal-read-progress-new-output-{watch_mode}", 0)
        await _set_terminal_output_boundary(db, 6)
        old_output_receipt = _terminal_read_receipt(0, 6, 6, "abcdef")
        _read_result, first_read_wait = await _save_receipt_and_build_wait(db, old_output_read, old_output_receipt)
        assert first_read_wait is None
        persisted_new_work, progress = await _persisted_work_and_progress(db, claimed_new_work.id)
        assert persisted_new_work.status == SessionReplyWorkStatus.RUNNING
        assert persisted_new_work.input_message_ids == [new_message.id]
        assert progress["ranges"] == [[0, 6]]
        assert progress["last_tool_call_id"] == old_output_read.id
        await db.refresh(old_work)
        assert old_work.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        assert len(await _terminal_watch_tasks(db)) == watch_count_before_message

        assert claimed_new_work.id is not None
        new_work_id = claimed_new_work.id
        old_work_id = old_work.id
        attempt_count = claimed_new_work.attempt_count
        max_attempts = claimed_new_work.max_attempts

    monkeypatch.setattr(database_provider, "AsyncSessionLocal", terminal_auto_watch_database)
    monkeypatch.setattr(consumer_module, "AsyncSessionLocal", terminal_auto_watch_database)
    monkeypatch.setattr(executor_interactive_module, "AsyncSessionLocal", terminal_auto_watch_database)
    monkeypatch.setattr(executor_lifecycle_module, "AsyncSessionLocal", terminal_auto_watch_database)
    dispatched_messages: list[str] = []

    async def _controlled_dispatch(**kwargs):
        message = kwargs["message"]
        assert isinstance(message, str)
        assert user_message_text in message
        dispatched_messages.append(message)
        await save_message(
            kwargs["db"],
            kwargs["session_id"],
            kwargs["uid"],
            MessageRole.ASSISTANT,
            MessageType.TEXT,
            InternalMessage(role=MessageRole.ASSISTANT, content="new input answered"),
            kwargs["persisted_profile_id"],
            dedupe_key=kwargs["final_message_dedupe_key"],
        )
        return llm_response_payload("new input answered", history=[])

    async def _capture_session_event(_uid: str, _session_id: str, _event: dict) -> None:
        return None

    monkeypatch.setattr(ChatDispatcher, "dispatch", _controlled_dispatch)
    monkeypatch.setattr(executor_lifecycle_module, "send_session_event", _capture_session_event)
    consumer = consumer_module.SessionReplyConsumer()
    await consumer._run_claimed(new_work_id, f"{worker_id}-new-work", attempt_count, max_attempts)
    assert len(dispatched_messages) == 1

    async with terminal_auto_watch_database() as db:
        completed_work = await session_reply_work_item_crud.get(db, new_work_id)
        assert completed_work is not None
        assert completed_work.status == SessionReplyWorkStatus.SUCCEEDED
        assert completed_work.result_message_id is not None
        result_message = await db.get(Message, completed_work.result_message_id)
        assert result_message is not None
        assert result_message.role == MessageRole.ASSISTANT
        assert result_message.type == MessageType.TEXT
        assert result_message.content == "new input answered"

        persisted_old_work = await session_reply_work_item_crud.get(db, old_work_id)
        assert persisted_old_work is not None
        assert persisted_old_work.status in {
            SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
            SessionReplyWorkStatus.MERGED,
        }
        if persisted_old_work.status == SessionReplyWorkStatus.MERGED:
            assert persisted_old_work.merged_into_id == completed_work.id

        persisted_watches = await _terminal_watch_tasks(db)
        assert len(persisted_watches) == watch_count_before_message
        assert {task.id for task in persisted_watches} == watch_ids_before_message
        assert persisted_watches
        assert all(task.status in {BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING} for task in persisted_watches)


@pytest.mark.parametrize("private_work", [False, True], ids=["foreground", "private-agent-work"])
@pytest.mark.asyncio
async def test_terminal_short_command_without_observation_resumes_creator_not_later_message(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
    private_work: bool,
) -> None:
    worker_id = "terminal-short-no-observation-worker"
    terminal_id = "terminal-short-no-observation-0123456789abcdef"
    original_text = "Run the short command and report its output."
    later_text = "A later, unrelated request."
    original_purpose = "Run the short command and summarize its output."
    later_purpose = "Put the unrelated request on the task list."
    private_instruction = "Run the private short command and report its output."
    shared_tool_call_id = "terminal-short-no-observation-call"
    output = "short output\n"
    output_size = len(output.encode("utf-8"))

    async with terminal_auto_watch_database() as db:
        original_message = await save_message(
            db,
            SESSION_ID,
            UID,
            MessageRole.USER,
            MessageType.TEXT,
            InternalMessage(role=MessageRole.USER, content=original_text),
            PROFILE_ID,
        )
        assert original_message.id is not None
        work = await _create_claimed_reply_work(db, worker_id=worker_id)
        assert work.id is not None
        expected_context = [(original_message.id, MessageRole.USER.value, original_text)]
        if private_work:
            work.work_type = SessionReplyWorkType.AGENT_WORK
            work.source_type = SessionReplySourceType.SCHEDULED_TASK_RUN
            work.source_id = "terminal-short-private-run"
            work.input_message_ids = []
            private_message = await save_message(
                db,
                SESSION_ID,
                UID,
                MessageRole.USER,
                MessageType.TEXT,
                InternalMessage(role=MessageRole.USER, content=private_instruction),
                PROFILE_ID,
                work_id=work.id,
            )
            assert private_message.id is not None
            spec = AgentWorkSpec(instruction=private_instruction, report_target=AgentWorkReportTarget.SESSION, instruction_message_id=private_message.id)
            work.execution_state = {"agent_work": spec.model_dump(mode="json"), "execution_scope": spec.execution_scope, "frozen_context_message_ids": []}
            expected_context = []
        if not private_work:
            work.source_id = str(original_message.id)
            work.input_message_ids = [original_message.id]
        db.add(work)
        await db.commit()
        assert db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] == (work.id, worker_id)

        original_tool_call = await save_assistant_message(
            db,
            SESSION_ID,
            UID,
            PROFILE_ID,
            InternalMessage(
                role=MessageRole.ASSISTANT,
                content=original_purpose,
                tool_calls=[
                    InternalToolCall(
                        id=shared_tool_call_id,
                        name=SHELL_TOOL_NAME,
                        arguments={"command": "short command", "execution_mode": "interactive"},
                    )
                ],
            ),
        )
        assert original_tool_call.id is not None
        saved_tool_message = await db.get(Message, original_tool_call.id)
        assert saved_tool_message is not None
        assert saved_tool_message.work_id == (work.id if private_work else None)

        terminal = await terminal_session_manager.create_session(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            original_tool_call_id=shared_tool_call_id,
            audit_record_id=None,
            audit_execution_record_id=None,
            command="short command",
            working_directory=".",
            allowed_actions=ALL_TERMINAL_ACTIONS,
            terminal_session_id=terminal_id,
        )
        assert terminal.creator_work_id == work.id
        assert terminal.creator_work_identity == work.dedupe_key
        assert await _terminal_watch_tasks(db) == []

        assert await session_reply_work_item_crud.mark_terminal(
            db,
            work_id=work.id,
            worker_id=worker_id,
            status=SessionReplyWorkStatus.SUCCEEDED,
        )
        await db.refresh(work)
        assert work.status == SessionReplyWorkStatus.SUCCEEDED
        db.info.pop(SESSION_REPLY_WORK_CLAIM_INFO_KEY)
        later_message = await save_message(
            db,
            SESSION_ID,
            UID,
            MessageRole.USER,
            MessageType.TEXT,
            InternalMessage(role=MessageRole.USER, content=later_text),
            PROFILE_ID,
        )
        assert later_message.id is not None
        assert later_message.id != original_message.id

        later_worker_id = f"{worker_id}-later-work"
        later_work = await _create_claimed_reply_work(db, worker_id=later_worker_id)
        assert later_work.id is not None
        later_work.source_id = str(later_message.id)
        later_work.input_message_ids = [later_message.id]
        db.add(later_work)
        await db.commit()
        later_tool_call = await save_assistant_message(
            db,
            SESSION_ID,
            UID,
            PROFILE_ID,
            InternalMessage(
                role=MessageRole.ASSISTANT,
                content=later_purpose,
                tool_calls=[
                    InternalToolCall(
                        id=shared_tool_call_id,
                        name=MANAGE_TODO_TOOL_NAME,
                        arguments={"operation": "write", "expected_revision": 0, "todos": [{"content": later_text, "status": "pending"}]},
                    )
                ],
            ),
        )
        assert later_tool_call.id is not None
        assert later_tool_call.id != original_tool_call.id
        assert await session_reply_work_item_crud.mark_terminal(
            db,
            work_id=later_work.id,
            worker_id=later_worker_id,
            status=SessionReplyWorkStatus.SUCCEEDED,
        )
        db.info.pop(SESSION_REPLY_WORK_CLAIM_INFO_KEY)
        work_ids = (await db.execute(select(SessionReplyWorkItem.id).where(SessionReplyWorkItem.session_id == SESSION_ID))).scalars().all()
        assert set(work_ids) == {work.id, later_work.id}
        assert await _terminal_watch_tasks(db) == []
        await db.commit()

        async with terminal_auto_watch_database() as cleanup_db:
            cleanup_result = await session_reply_work_item_crud.cleanup_terminal_items(cleanup_db, retention_limit=0)
            assert cleanup_result.work_items == 1
            retained_work_ids = (await cleanup_db.execute(select(SessionReplyWorkItem.id).where(SessionReplyWorkItem.session_id == SESSION_ID))).scalars().all()
            assert set(retained_work_ids) == {work.id}

        terminal.status = TerminalSessionStatus.EXITED
        terminal.exit_code = 0
        terminal.oldest_output_offset = 0
        terminal.next_output_offset = output_size
        terminal.oldest_output_sequence = 1
        terminal.next_output_sequence = 2
        db.add(terminal)

        await db.commit()

        async with terminal_auto_watch_database() as cleanup_db:
            cleanup_result = await session_reply_work_item_crud.cleanup_terminal_items(cleanup_db, retention_limit=0)
            assert cleanup_result.work_items == 0
            retained_work_ids = (await cleanup_db.execute(select(SessionReplyWorkItem.id).where(SessionReplyWorkItem.session_id == SESSION_ID))).scalars().all()
            assert set(retained_work_ids) == {work.id}

        final_task = await persist_terminal_completion(
            db,
            terminal_session=terminal,
            content={
                "terminal_session_id": terminal_id,
                "event": "process_exit",
                "after_offset": 0,
                "next_offset": output_size,
                "latest_offset": output_size,
                "session_status": TerminalSessionStatus.EXITED.value,
                "exit_code": 0,
                "failure_reason": None,
                "output": output,
                "start_offset": 0,
                "output_truncated": False,
                "eof": True,
                "condition": "process_exit",
                "matched": True,
            },
            command_results={},
        )
        assert final_task is not None and final_task.id is not None
        final_task_id = final_task.id
        work_id = work.id
        work_identity = work.dedupe_key
        await db.commit()

    async with terminal_auto_watch_database() as db:
        final_task = await db.get(BackgroundTask, final_task_id)
        assert final_task is not None
        assert final_task.status == BackgroundTaskStatus.SUCCEEDED
        assert final_task.extra["origin_work_id"] == work_id
        assert final_task.extra["origin_work_identity"] == work_identity
        assert final_task.extra["purpose"] == original_purpose
        assert [(item["id"], item["role"], item["content"]) for item in final_task.extra["request_context"]] == expected_context
        frozen_messages = final_task.extra.get("frozen_context_messages", [])
        if private_work:
            assert frozen_messages == []
        if not private_work:
            assert any(message.get("content") == original_text for message in frozen_messages)
        frozen_context = json.dumps(frozen_messages, ensure_ascii=False)
        if private_work:
            assert original_text not in frozen_context
        assert later_text not in frozen_context
        assert later_purpose not in frozen_context
        assert [task.id for task in await _terminal_watch_tasks(db)] == [final_task_id]

        assert await route_terminal_auto_watch_reply(db, final_task)
        reopened_work = await db.get(SessionReplyWorkItem, work_id)
        assert reopened_work is not None
        await db.refresh(reopened_work)
        assert reopened_work.status == SessionReplyWorkStatus.READY_FOR_LLM
        resume_worker_id = "terminal-short-no-observation-resume-worker"
        claimed_work = await session_reply_work_item_crud.claim_next(db, worker_id=resume_worker_id, lease_seconds=300)
        assert claimed_work is not None and claimed_work.id == work_id
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed_work.id, resume_worker_id)
        assert await prepare_terminal_auto_watch_resume(db, claimed_work, resume_worker_id)

        marker_query = select(Message).where(
            Message.session_id == SESSION_ID,
            Message.type == MessageType.BACKGROUND_TASK_RESULT,
        )
        markers = (await db.execute(marker_query)).scalars().all()
        assert len(markers) == 1
        payload = json.loads(markers[0].content or "{}")
        assert payload["task"]["output"] == output
        assert payload["purpose"] == original_purpose
        assert [(item["id"], item["role"], item["content"]) for item in payload["request_context"]] == expected_context
        assert markers[0].work_id == (work_id if private_work else None)
        if private_work:
            assert original_text not in (markers[0].content or "")
        assert later_text not in (markers[0].content or "")
        assert later_purpose not in (markers[0].content or "")
        marker_id = markers[0].id

        await db.refresh(final_task)
        assert await route_terminal_auto_watch_reply(db, final_task)
        assert await prepare_terminal_auto_watch_resume(db, claimed_work, resume_worker_id)
        repeated_markers = (await db.execute(marker_query)).scalars().all()
        assert [marker.id for marker in repeated_markers] == [marker_id]


@pytest.mark.asyncio
async def test_terminal_mixed_child_wait_recovery_replays_without_creating_watch(
    terminal_auto_watch_database: async_sessionmaker[AsyncSession],
) -> None:
    worker_id = "terminal-read-progress-mixed-recovery-worker"
    create_call = InternalToolCall(
        id="terminal-read-progress-mixed-create",
        name=AGENT_WORK_TOOL_NAME,
        arguments={"operation": "create", "name": "mixed recovery child", "message": "Complete the child task and report its result."},
    )
    read_output_call = _read_call("terminal-read-progress-mixed-read-output", 0)
    read_empty_call = _read_call("terminal-read-progress-mixed-read-empty", 6)
    tool_calls = [create_call, read_output_call, read_empty_call]

    async with terminal_auto_watch_database() as db:
        await _set_terminal_output_boundary(db, 6)
        parent = await _create_claimed_reply_work(db, worker_id=worker_id)
        assert parent.id is not None

        subagent = Subagent(uid=UID, session_id=SESSION_ID, profile_id=PROFILE_ID, name="mixed recovery child")
        db.add(subagent)
        await db.flush()

        child = SessionReplyWorkItem(
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            subagent_id=subagent.id,
            sequence_no=await session_reply_work_item_crud.allocate_sequence_no(db, SESSION_ID),
            work_type=SessionReplyWorkType.AGENT_WORK,
            source_type=SessionReplySourceType.PARENT_WORK,
            source_id=str(parent.id),
            dedupe_key=f"terminal-read-progress-mixed-child:{parent.id}",
            status=SessionReplyWorkStatus.READY_FOR_LLM,
        )
        db.add(child)
        await db.flush()
        assert child.id is not None
        subagent.active_child_work_id = child.id
        subagent.latest_child_work_id = child.id
        db.add(subagent)
        db.add(SubagentWork(child_work_id=child.id, subagent_id=subagent.id, current_work_id=child.id))
        await db.flush()

        receipt_payloads = [
            {"status": "queued", "work_id": child.id, "subagent_id": subagent.id},
            _terminal_read_receipt(0, 6, 6, "abcdef"),
            _empty_terminal_read_receipt(offset=6),
        ]
        receipt_contents = [json.dumps(payload, ensure_ascii=False) for payload in receipt_payloads]
        assistant_message = InternalMessage(role=MessageRole.ASSISTANT, tool_calls=tool_calls)
        await save_assistant_message(db, SESSION_ID, UID, PROFILE_ID, assistant_message)
        messages = [assistant_message]
        turn_messages = [assistant_message]
        tool_results = []
        for call, content in zip(tool_calls, receipt_contents):
            tool_results.append(
                await save_tool_response(
                    db,
                    SESSION_ID,
                    UID,
                    PROFILE_ID,
                    InternalMessage(role=MessageRole.TOOL, tool_call_id=call.id, content=content),
                    messages,
                    turn_messages,
                )
            )

        db.add(
            SubagentToolCall(
                subagent_id=subagent.id,
                child_work_id=child.id,
                parent_work_id=parent.id,
                tool_call_id=create_call.id,
                arguments=create_call.arguments,
                tool_result_message_id=tool_results[0].id,
                delivered=False,
            )
        )
        await db.flush()

        initial_wait = await build_terminal_wait_response(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile_id=PROFILE_ID,
            tool_calls=tool_calls,
            tool_results=tool_results,
        )
        assert initial_wait is not None
        assert initial_wait["status"] == "waiting_external_work"
        assert len(initial_wait["pending_tools"]) == 1
        child_slot = initial_wait["pending_tools"][0]
        assert child_slot == {
            "child_work_id": child.id,
            "subagent_id": subagent.id,
            "tool_call_id": create_call.id,
            "tool_name": AGENT_WORK_TOOL_NAME,
            "tool_result_message_id": tool_results[0].id,
            "response_id": None,
        }
        assert await _terminal_watch_tasks(db) == []
        terminal_wait_round = parent.execution_state.get("terminal_wait_round")
        assert isinstance(terminal_wait_round, dict)

        parent.execution_state = {**parent.execution_state, "has_child_work": True}
        db.add(parent)
        checkpoint = {
            "messages": [message.model_dump(mode="json", exclude_none=True) for message in messages],
            "turn_messages": [message.model_dump(mode="json", exclude_none=True) for message in turn_messages],
        }
        await session_reply_work_item_crud.save_checkpoint(db, parent.id, checkpoint)
        await db.commit()
        parent_work_id = parent.id
        child_work_id = child.id
        subagent_id = subagent.id
        receipt_ids = [result.id for result in tool_results]
        assert all(message_id is not None for message_id in receipt_ids)

    async with terminal_auto_watch_database() as db:
        parent = await db.get(SessionReplyWorkItem, parent_work_id)
        assert parent is not None
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (parent_work_id, worker_id)

        recovered_wait = await recover_child_work_wait(db, work=parent, worker_id=worker_id)
        assert recovered_wait is not None
        assert recovered_wait["status"] == "waiting_external_work"
        assert recovered_wait["pending_tools"] == [child_slot]
        assert parent.execution_state["terminal_wait_round"] == terminal_wait_round
        assert await _terminal_watch_tasks(db) == []

        replayed_wait = await recover_child_work_wait(db, work=parent, worker_id=worker_id)
        assert replayed_wait == recovered_wait
        assert replayed_wait["pending_tools"] == [child_slot]
        assert await _terminal_watch_tasks(db) == []

        calls = list((await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().all())
        assert len(calls) == 1
        assert (calls[0].subagent_id, calls[0].child_work_id, calls[0].tool_call_id, calls[0].delivered) == (
            subagent_id,
            child_work_id,
            create_call.id,
            False,
        )
        assert calls[0].arguments == create_call.arguments
        assert calls[0].tool_result_message_id == receipt_ids[0]
        children = list(
            (
                await db.execute(
                    select(SessionReplyWorkItem).where(
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.AGENT_WORK,
                        SessionReplyWorkItem.source_type == SessionReplySourceType.PARENT_WORK,
                        SessionReplyWorkItem.source_id == str(parent_work_id),
                    )
                )
            )
            .scalars()
            .all()
        )
        assert [item.id for item in children] == [child_work_id]
        assert children[0].status == SessionReplyWorkStatus.READY_FOR_LLM

        persisted_receipts = list((await db.execute(select(Message).where(Message.id.in_(receipt_ids)).order_by(Message.id))).scalars().all())
        assert [InternalMessage.model_validate_json(row.content or "{}").content for row in persisted_receipts] == receipt_contents

        assert await external_work_crud.suspend_claimed(
            db,
            work=parent,
            worker_id=worker_id,
            pending_tools=replayed_wait["pending_tools"],
        )
        await db.refresh(parent)
        assert parent.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
        assert parent.execution_state["has_child_work"] is True
        assert parent.execution_state["terminal_watch_waits"] == []
        assert parent.execution_state["child_work_waits"] == [child_slot]
