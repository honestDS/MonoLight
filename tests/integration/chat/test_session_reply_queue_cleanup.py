import time
from collections.abc import AsyncGenerator
from copy import deepcopy
from datetime import timedelta

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlmodel import select

import app.models  # noqa: F401
from app.core.crud.session.reply_work_item import CRUDSessionReplyWorkItem, SessionReplyCleanupResult
from app.core.session_reply_queue import consumer as consumer_module
from app.core.utils.time import get_local_time
from app.models.audit import AuditRecord, AuditRecordStatus
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.message import InternalMessage, InternalToolCall, Message, MessageRole, MessageType
from app.models.profile import Profile
from app.models.session import ChatSession
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SessionReplyCheckpointMessage,
    SessionReplyCheckpointMessageReference,
    SessionReplySequence,
    SessionReplySourceType,
    SessionReplyWorkCategory,
    SessionReplyWorkCheckpoint,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.models.user import User
from tests.integration.session_reply_queue_test_support import enqueue


@pytest_asyncio.fixture
async def db_session(database_factory) -> AsyncGenerator[AsyncSession]:
    async with database_factory(
        foreign_keys=False,
        name="session-reply-queue-cleanup.sqlite3",
    ) as session_factory:
        async with session_factory() as session:
            session.add_all(
                [
                    Profile(id=1, uid="user-1", name="queue-cleanup", configs={}),
                    ChatSession(session_id="session-1", uid="user-1", profile_id=1),
                ]
            )
            await session.commit()
            yield session


@pytest_asyncio.fixture
async def subagent_database(database_factory) -> AsyncGenerator[async_sessionmaker[AsyncSession]]:
    async with database_factory(
        foreign_keys=True,
        wal=True,
        name="subagent-cleanup.sqlite3",
    ) as factory:
        async with factory() as db:
            db.add(User(uid="user-1", username="cleanup-user"))
            await db.flush()
            db.add(Profile(id=1, uid="user-1", name="cleanup", configs={}))
            await db.flush()
            db.add(ChatSession(session_id="session-1", uid="user-1", profile_id=1))
            await db.commit()
        yield factory


@pytest.mark.asyncio
async def test_cleanup_terminal_items_respects_retention_capacity_and_cleans_orphans(db_session: AsyncSession):
    crud = CRUDSessionReplyWorkItem()
    old_time = get_local_time() - timedelta(hours=25)

    old_terminal = []
    for index, status in enumerate(
        [
            SessionReplyWorkStatus.MERGED,
            SessionReplyWorkStatus.SUCCEEDED,
            SessionReplyWorkStatus.FAILED,
            SessionReplyWorkStatus.CANCELLED,
        ],
        start=1,
    ):
        work = await enqueue(
            crud,
            db_session,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_id=index,
            dedupe_key=f"foreground-message:{index}",
        )
        work.status = status
        work.updated_at = old_time
        old_terminal.append(work)

    recent_terminal = await enqueue(
        crud,
        db_session,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        source_id=10,
        dedupe_key="foreground-message:10",
    )
    recent_terminal.status = SessionReplyWorkStatus.SUCCEEDED

    old_ready = await enqueue(
        crud,
        db_session,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        source_id=11,
        dedupe_key="foreground-message:11",
    )
    old_ready.updated_at = old_time

    old_running = await enqueue(
        crud,
        db_session,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        source_id=12,
        dedupe_key="foreground-message:12",
    )
    old_running.status = SessionReplyWorkStatus.RUNNING
    old_running.updated_at = old_time

    valid_work = [*old_terminal, recent_terminal, old_ready, old_running]
    for work in valid_work:
        db_session.add(
            SessionReplyStreamEvent(
                work_id=work.id,
                sequence_no=1,
                event={"type": "content", "content": str(work.id)},
            )
        )
    db_session.add(
        SessionReplyStreamEvent(
            work_id=999999,
            sequence_no=1,
            event={"type": "content", "content": "orphan"},
        )
    )
    db_session.add(
        SessionReplySequence(
            session_id="orphan-session",
            next_sequence_no=2,
        )
    )
    db_session.add(
        ChatSession(
            session_id="active-empty-session",
            uid="user-1",
        )
    )
    db_session.add(
        SessionReplySequence(
            session_id="active-empty-session",
            next_sequence_no=2,
        )
    )
    await db_session.commit()

    first_result = await crud.cleanup_terminal_items(db_session, retention_limit=5)

    remaining_work = list((await db_session.execute(select(SessionReplyWorkItem))).scalars().all())
    remaining_events = list((await db_session.execute(select(SessionReplyStreamEvent))).scalars().all())
    remaining_sequences = list((await db_session.execute(select(SessionReplySequence))).scalars().all())

    assert first_result == SessionReplyCleanupResult(
        work_items=0,
        stream_events=1,
        sequences=1,
    )
    assert first_result.total == 2
    assert {work.id for work in remaining_work} == {work.id for work in valid_work}
    assert {event.work_id for event in remaining_events} == {work.id for work in valid_work}
    assert {sequence.session_id for sequence in remaining_sequences} == {
        "session-1",
        "active-empty-session",
    }

    second_result = await crud.cleanup_terminal_items(db_session, retention_limit=1)

    remaining_work = list((await db_session.execute(select(SessionReplyWorkItem))).scalars().all())
    remaining_events = list((await db_session.execute(select(SessionReplyStreamEvent))).scalars().all())
    remaining_sequences = list((await db_session.execute(select(SessionReplySequence))).scalars().all())

    assert second_result == SessionReplyCleanupResult(
        work_items=4,
        stream_events=4,
        sequences=0,
    )
    assert second_result.total == 8
    assert {work.id for work in remaining_work} == {
        recent_terminal.id,
        old_ready.id,
        old_running.id,
    }
    assert {event.work_id for event in remaining_events} == {
        recent_terminal.id,
        old_ready.id,
        old_running.id,
    }
    assert {sequence.session_id for sequence in remaining_sequences} == {
        "session-1",
        "active-empty-session",
    }


@pytest.mark.parametrize("release_only", [False, True])
@pytest.mark.parametrize(
    ("scenario", "retain_candidate"),
    [
        pytest.param("audit_pending", True, id="audit-pending"),
        pytest.param("audit_executing", True, id="audit-executing"),
        pytest.param("audit_passed", True, id="audit-passed"),
        pytest.param("audit_finished", False, id="audit-finished"),
        pytest.param("background_running", True, id="background-running"),
        pytest.param("background_result", True, id="background-result"),
        pytest.param("terminal_shared_pending", True, id="terminal-shared-pending"),
        pytest.param("terminal_consumed", False, id="terminal-consumed"),
        pytest.param("foreign_task", False, id="foreign-task"),
    ],
)
@pytest.mark.asyncio
async def test_cleanup_terminal_items_preserves_recoverable_completed_replies(
    subagent_database,
    scenario,
    retain_candidate,
    release_only,
):
    crud = CRUDSessionReplyWorkItem()
    audit_record_id = None
    source_message_id = None
    background_task_id = None

    async with subagent_database() as db:
        candidate, candidate_created = await crud.enqueue(
            db,
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id=f"cleanup-protected-candidate:{scenario}",
            dedupe_key=f"cleanup-protected-candidate:{scenario}",
            work_category=SessionReplyWorkCategory.FOREGROUND,
            commit=False,
        )
        assert candidate_created is True and candidate.id is not None
        candidate_id = candidate.id
        candidate.status = SessionReplyWorkStatus.SUCCEEDED
        candidate.locked_by = None
        candidate.lock_until = None

        control = None
        if scenario != "terminal_consumed":
            control, control_created = await crud.enqueue(
                db,
                uid="user-1",
                session_id="session-1",
                profile_id=1,
                work_type=SessionReplyWorkType.FOREGROUND_REPLY,
                source_type=SessionReplySourceType.USER_MESSAGE,
                source_id=f"cleanup-unreferenced-control:{scenario}",
                dedupe_key=f"cleanup-unreferenced-control:{scenario}",
                work_category=SessionReplyWorkCategory.FOREGROUND,
                commit=False,
            )
            assert control_created is True and control.id is not None
            control.status = SessionReplyWorkStatus.FAILED if scenario == "terminal_shared_pending" else SessionReplyWorkStatus.SUCCEEDED
            control.locked_by = None
            control.lock_until = None

        checkpoint_payloads = {
            candidate_id: {"messages": [{"role": "user", "content": f"candidate checkpoint {scenario}"}]},
        }
        if control is not None:
            assert control.id is not None
            checkpoint_payloads[control.id] = {"messages": [{"role": "user", "content": f"control checkpoint {scenario}"}]}
        for work_id, checkpoint in checkpoint_payloads.items():
            await crud.save_checkpoint(db, work_id, checkpoint)
            db.add(
                SessionReplyStreamEvent(
                    work_id=work_id,
                    sequence_no=1,
                    event={"type": "content", "content": str(work_id)},
                )
            )
        await db.flush()
        checkpoint_message_ids = {
            work_id: (
                await db.execute(
                    select(SessionReplyCheckpointMessageReference.message_id).where(
                        SessionReplyCheckpointMessageReference.work_id == work_id,
                        SessionReplyCheckpointMessageReference.kind == "checkpoint",
                    )
                )
            ).scalar_one()
            for work_id in checkpoint_payloads
        }

        if scenario.startswith("audit_"):
            tool_call_id = f"cleanup-audit-call:{scenario}"
            source_message = Message(
                uid="user-1",
                session_id="session-1",
                profile_id=1,
                work_id=candidate_id,
                role=MessageRole.ASSISTANT,
                type=MessageType.TOOL_CALL,
                content=InternalMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=[
                        InternalToolCall(
                            id=tool_call_id,
                            name="execute_shell",
                            arguments={"command": "echo cleanup"},
                        )
                    ],
                ).model_dump_json(exclude_none=True),
                is_processed=True,
            )
            db.add(source_message)
            await db.flush()
            assert source_message.id is not None
            source_message_id = source_message.id
            now = get_local_time()
            audit_status = {
                "audit_pending": AuditRecordStatus.PENDING,
                "audit_executing": AuditRecordStatus.EXECUTING,
                "audit_passed": AuditRecordStatus.PASSED,
                "audit_finished": AuditRecordStatus.SUCCEEDED,
            }[scenario]
            audit_record = AuditRecord(
                uid="user-1",
                operator_username="cleanup-user",
                session_id="session-1",
                source="http",
                language="zh",
                execution_scope="task",
                source_work_id=candidate_id,
                status=audit_status,
                source_assistant_message_id=source_message.id,
                working_directory=".",
                round_arguments_hash="a" * 64,
                tool_count=1,
                pending_at=now if scenario in {"audit_pending", "audit_executing"} else None,
                execution_started_at=now if scenario == "audit_executing" else None,
                audited_at=now if scenario == "audit_passed" else None,
                completed_at=now if scenario == "audit_finished" else None,
            )
            db.add(audit_record)
            await db.flush()
            assert audit_record.id is not None
            audit_record_id = audit_record.id
        else:
            task_kwargs = {
                "uid": "user-1",
                "session_id": "session-1",
                "profile_id": 1,
                "tool_call_id": f"cleanup-background-call:{scenario}",
                "tool_name": "terminal_watch" if scenario.startswith("terminal_") else "external_tool",
                "status": BackgroundTaskStatus.RUNNING,
                "arguments": {},
                "auto_reply": False,
                "reply_status": BackgroundTaskReplyStatus.NONE,
                "extra": {"origin_work_id": candidate_id, "origin_work_identity": candidate.dedupe_key},
            }
            if scenario == "background_result":
                task_kwargs.update(
                    status=BackgroundTaskStatus.SUCCEEDED,
                    result={"status": "succeeded", "content": "completed"},
                )
            elif scenario == "terminal_shared_pending":
                assert control is not None and control.id is not None
                task_kwargs.update(
                    status=BackgroundTaskStatus.FAILED,
                    result={"status": "failed", "content": "terminal failed"},
                    error="terminal failed",
                    auto_reply=True,
                    reply_status=BackgroundTaskReplyStatus.PENDING,
                    extra={
                        "auto_terminal_watch": True,
                        "origin_work_id": control.id,
                        "origin_work_identity": control.dedupe_key,
                        "terminal_watch_deliveries": {
                            str(candidate_id): {
                                "identity": candidate.dedupe_key,
                                "consumed": False,
                            }
                        },
                    },
                )
            elif scenario == "terminal_consumed":
                task_kwargs.update(
                    status=BackgroundTaskStatus.SUCCEEDED,
                    result={"status": "succeeded", "content": "terminal completed"},
                    auto_reply=True,
                    reply_status=BackgroundTaskReplyStatus.SUCCEEDED,
                    extra={
                        "auto_terminal_watch": True,
                        "origin_work_id": candidate_id,
                        "origin_work_identity": candidate.dedupe_key,
                        "terminal_watch_deliveries": {
                            str(candidate_id): {
                                "identity": candidate.dedupe_key,
                                "consumed": True,
                            }
                        },
                    },
                )
            elif scenario == "foreign_task":
                task_kwargs.update(
                    uid="foreign-user",
                    extra={"origin_work_id": candidate_id, "origin_work_identity": candidate.dedupe_key},
                )

            task = BackgroundTask(**task_kwargs)
            db.add(task)
            await db.flush()
            assert task.id is not None
            background_task_id = task.id
            if scenario == "background_result":
                candidate.execution_state = {
                    **candidate.execution_state,
                    "pending_tools": [
                        {
                            "task_id": task.id,
                            "tool_call_id": task.tool_call_id,
                            "tool_name": task.tool_name,
                        }
                    ],
                }
                db.add(candidate)

        await db.commit()

        expected_work_ids = set()
        if retain_candidate:
            expected_work_ids.add(candidate_id)

        if release_only:

            async def _row_dumps(model):
                rows = await db.execute(select(model).order_by(model.id).execution_options(populate_existing=True))
                return [row.model_dump() for row in rows.scalars().all()]

            preserved_rows = {
                model: await _row_dumps(model)
                for model in (
                    SessionReplyWorkItem,
                    Message,
                    SessionReplyStreamEvent,
                    AuditRecord,
                    BackgroundTask,
                    SessionReplyCheckpointMessage,
                )
            }
            released_count = await crud.release_completed_checkpoints(db)
            await db.commit()

            assert released_count == len(checkpoint_payloads) - len(expected_work_ids)
            assert {row.work_id for row in (await db.execute(select(SessionReplyWorkCheckpoint))).scalars().all()} == expected_work_ids
            assert {(row.work_id, row.message_id) for row in (await db.execute(select(SessionReplyCheckpointMessageReference))).scalars().all()} == {(work_id, checkpoint_message_ids[work_id]) for work_id in expected_work_ids}
            assert {model: await _row_dumps(model) for model in preserved_rows} == preserved_rows
            assert {row.id for row in (await db.execute(select(SessionReplyCheckpointMessage))).scalars().all()} == set(checkpoint_message_ids.values())
            expected_checkpoints = {work_id: checkpoint_payloads[work_id] for work_id in expected_work_ids}
            for work_id in checkpoint_payloads:
                assert await crud.get_checkpoint(db, work_id) == expected_checkpoints.get(work_id)
            return

        result = await crud.cleanup_terminal_items(db, retention_limit=0)
        if control is not None:
            assert control.id is not None
        deleted_count = len(checkpoint_payloads) - len(expected_work_ids)
        assert result == SessionReplyCleanupResult(
            work_items=deleted_count,
            stream_events=deleted_count,
            private_messages=1 if scenario == "audit_finished" else 0,
            checkpoint_messages=deleted_count,
        )

        remaining_work_ids = set((await db.execute(select(SessionReplyWorkItem.id))).scalars().all())
        assert remaining_work_ids == expected_work_ids
        assert {event.work_id for event in (await db.execute(select(SessionReplyStreamEvent))).scalars().all()} == expected_work_ids
        assert {checkpoint.work_id for checkpoint in (await db.execute(select(SessionReplyWorkCheckpoint))).scalars().all()} == expected_work_ids
        assert {reference.work_id for reference in (await db.execute(select(SessionReplyCheckpointMessageReference))).scalars().all()} == expected_work_ids
        assert {row.id for row in (await db.execute(select(SessionReplyCheckpointMessage).where(SessionReplyCheckpointMessage.id.in_(list(checkpoint_message_ids.values()))))).scalars().all()} == {checkpoint_message_ids[work_id] for work_id in expected_work_ids}
        for work_id, checkpoint in checkpoint_payloads.items():
            assert await crud.get_checkpoint(db, work_id) == (checkpoint if work_id in expected_work_ids else None)

        if audit_record_id is not None:
            audit_row = (await db.execute(select(AuditRecord).where(AuditRecord.id == audit_record_id))).scalars().one()
            assert (audit_row.source_work_id, audit_row.source_assistant_message_id, audit_row.status) == (
                candidate_id,
                source_message_id,
                {
                    "audit_pending": AuditRecordStatus.PENDING,
                    "audit_executing": AuditRecordStatus.EXECUTING,
                    "audit_passed": AuditRecordStatus.PASSED,
                    "audit_finished": AuditRecordStatus.SUCCEEDED,
                }[scenario],
            )
            source_message_rows = (await db.execute(select(Message).where(Message.id == source_message_id))).scalars().all()
            if retain_candidate:
                source_message_row = source_message_rows[0]
                assert (source_message_row.uid, source_message_row.session_id, source_message_row.profile_id, source_message_row.type) == (
                    "user-1",
                    "session-1",
                    1,
                    MessageType.TOOL_CALL,
                )
            else:
                assert source_message_rows == []
        if background_task_id is not None:
            task_row = (await db.execute(select(BackgroundTask).where(BackgroundTask.id == background_task_id))).scalars().one()
            assert task_row.id == background_task_id


@pytest.mark.asyncio
async def test_cleanup_scheduled_private_messages_is_bounded_and_waits_for_confirmed_reply(subagent_database):
    crud = CRUDSessionReplyWorkItem()
    worker_id = "scheduled-confirmation-worker"
    now = get_local_time()
    root_time = now - timedelta(hours=2)
    followup_time = now - timedelta(hours=1)
    checkpoint = {"messages": [{"role": "user", "content": "scheduled checkpoint"}]}
    tool_call_id = "scheduled-cleanup-tool-call"

    async with subagent_database() as db:
        trigger = Message(
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            role=MessageRole.USER,
            type=MessageType.SCHEDULED_TASK_TRIGGER,
            content=InternalMessage(
                role=MessageRole.USER,
                type=MessageType.SCHEDULED_TASK_TRIGGER,
                content="scheduled cleanup",
            ).model_dump_json(exclude_none=True),
            is_processed=True,
            created_at=root_time,
        )
        db.add(trigger)
        await db.flush()
        assert trigger.id is not None

        root, root_created = await crud.enqueue(
            db,
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            work_type=SessionReplyWorkType.AGENT_WORK,
            source_type=SessionReplySourceType.SCHEDULED_TASK_RUN,
            source_id=trigger.id,
            dedupe_key="scheduled-cleanup-root",
            work_category=SessionReplyWorkCategory.SCHEDULED_TASK,
            commit=False,
        )
        assert root_created is True and root.id is not None
        trigger.work_id = root.id
        root.status = SessionReplyWorkStatus.SUCCEEDED
        root.created_at = root_time
        root.updated_at = root_time

        private_message_base = {
            "uid": "user-1",
            "session_id": "session-1",
            "profile_id": 1,
            "work_id": root.id,
            "is_processed": True,
        }
        tool_call = Message(
            **private_message_base,
            role=MessageRole.ASSISTANT,
            type=MessageType.TOOL_CALL,
            content=InternalMessage(
                role=MessageRole.ASSISTANT,
                type=MessageType.TOOL_CALL,
                tool_calls=[
                    InternalToolCall(
                        id=tool_call_id,
                        name="execute_shell",
                        arguments={"command": "echo cleanup"},
                    )
                ],
            ).model_dump_json(exclude_none=True),
            created_at=root_time + timedelta(seconds=1),
        )
        tool_result = Message(
            **private_message_base,
            role=MessageRole.TOOL,
            type=MessageType.TOOL_RESULT,
            content=InternalMessage(
                role=MessageRole.TOOL,
                type=MessageType.TOOL_RESULT,
                content="cleanup complete",
                tool_call_id=tool_call_id,
                tool_execution_status="succeeded",
            ).model_dump_json(exclude_none=True),
            created_at=root_time + timedelta(seconds=2),
        )
        public_result = Message(
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            role=MessageRole.ASSISTANT,
            type=MessageType.TEXT,
            content="public scheduled result",
            is_processed=True,
            created_at=followup_time,
        )
        db.add_all(
            [
                tool_call,
                tool_result,
                public_result,
                SessionReplyStreamEvent(
                    work_id=root.id,
                    sequence_no=1,
                    event={"type": "content", "content": "scheduled event 1"},
                ),
                SessionReplyStreamEvent(
                    work_id=root.id,
                    sequence_no=2,
                    event={"type": "content", "content": "scheduled event 2"},
                ),
            ]
        )
        await db.flush()
        assert tool_call.id is not None and tool_result.id is not None and public_result.id is not None

        audit_record = AuditRecord(
            uid="user-1",
            operator_username="cleanup-user",
            session_id="session-1",
            source="http",
            language="zh",
            execution_scope="task",
            source_work_id=root.id,
            status=AuditRecordStatus.SUCCEEDED,
            source_assistant_message_id=tool_call.id,
            working_directory=".",
            round_arguments_hash="c" * 64,
            tool_count=1,
            created_at=root_time,
            updated_at=root_time,
            completed_at=root_time,
        )
        db.add(audit_record)
        await db.flush()
        assert audit_record.id is not None

        confirmed, confirmed_created = await crud.enqueue(
            db,
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            work_type=SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
            source_type=SessionReplySourceType.AUDIT_RECORD,
            source_id=audit_record.id,
            dedupe_key="scheduled-cleanup-confirmed",
            work_category=SessionReplyWorkCategory.SCHEDULED_TASK,
            commit=False,
        )
        assert confirmed_created is True and confirmed.id is not None
        confirmed.status = SessionReplyWorkStatus.RUNNING
        confirmed.locked_by = worker_id
        confirmed.lock_until = int(time.time()) + 300
        confirmed.created_at = followup_time
        confirmed.updated_at = followup_time

        await crud.save_checkpoint(db, root.id, checkpoint)
        checkpoint_message_id = (
            await db.execute(
                select(SessionReplyCheckpointMessageReference.message_id).where(
                    SessionReplyCheckpointMessageReference.work_id == root.id,
                    SessionReplyCheckpointMessageReference.kind == "checkpoint",
                )
            )
        ).scalar_one()
        await db.commit()

        private_messages = [trigger, tool_call, tool_result]
        private_message_ids = [message.id for message in private_messages]
        root_id = root.id
        confirmed_id = confirmed.id
        audit_record_id = audit_record.id
        public_result_id = public_result.id
        assert all(value is not None for value in [*private_message_ids, root_id, confirmed_id, audit_record_id, public_result_id])

        first_result = await crud.cleanup_terminal_items(db, retention_limit=1, batch_size=2)
        assert first_result == SessionReplyCleanupResult()
        assert first_result.total <= 2
        assert await crud.get_message_work_id(db, confirmed) == confirmed.id
        assert (await db.execute(select(SessionReplyWorkItem.id).where(SessionReplyWorkItem.id == root_id))).scalar_one() == root_id
        assert set((await db.execute(select(Message.id).where(Message.work_id == root_id))).scalars().all()) == set(private_message_ids)
        assert {event.sequence_no for event in (await db.execute(select(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id == root_id))).scalars().all()} == {1, 2}
        assert await crud.get_checkpoint(db, root_id) == checkpoint

        assert await crud.mark_terminal(
            db,
            work_id=confirmed_id,
            worker_id=worker_id,
            status=SessionReplyWorkStatus.SUCCEEDED,
        )

        expected_results = [
            SessionReplyCleanupResult(stream_events=2),
            SessionReplyCleanupResult(private_messages=2),
            SessionReplyCleanupResult(work_items=1, private_messages=1),
            SessionReplyCleanupResult(checkpoint_messages=1),
        ]
        for expected_result in expected_results:
            result = await crud.cleanup_terminal_items(db, retention_limit=1, batch_size=2)
            assert result == expected_result
            assert result.total <= 2

        assert (await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.id == root_id))).scalars().one_or_none() is None
        assert not (await db.execute(select(Message).where(Message.id.in_(private_message_ids)))).scalars().all()
        assert (await db.execute(select(Message).where(Message.id == public_result_id))).scalars().one().work_id is None
        audit_row = (await db.execute(select(AuditRecord).where(AuditRecord.id == audit_record_id))).scalars().one()
        assert (audit_row.source_work_id, audit_row.source_assistant_message_id, audit_row.status) == (
            root_id,
            tool_call.id,
            AuditRecordStatus.SUCCEEDED,
        )
        confirmed_row = (await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.id == confirmed_id))).scalars().one()
        assert (confirmed_row.status, confirmed_row.source_id, confirmed_row.locked_by) == (
            SessionReplyWorkStatus.SUCCEEDED,
            str(audit_record_id),
            None,
        )
        assert (await db.execute(select(SessionReplyCheckpointMessage).where(SessionReplyCheckpointMessage.id == checkpoint_message_id))).scalars().one_or_none() is None


@pytest.mark.asyncio
async def test_cleanup_terminal_items_deletes_stream_events_before_work_in_batches(db_session: AsyncSession):
    crud = CRUDSessionReplyWorkItem()
    same_updated_at = get_local_time() - timedelta(hours=25)
    works = []
    for index in range(3):
        work = await enqueue(
            crud,
            db_session,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_id=index + 1,
            dedupe_key=f"foreground-message:{index + 1}",
        )
        work.status = SessionReplyWorkStatus.SUCCEEDED
        work.updated_at = same_updated_at
        works.append(work)
        for sequence_no in range(2):
            db_session.add(
                SessionReplyStreamEvent(
                    work_id=work.id,
                    sequence_no=sequence_no + 1,
                    event={"type": "content", "content": str(work.id)},
                )
            )
    await db_session.commit()

    oldest, middle, newest = works

    first_result = await crud.cleanup_terminal_items(
        db_session,
        retention_limit=1,
        batch_size=2,
    )

    remaining_work = list((await db_session.execute(select(SessionReplyWorkItem))).scalars().all())
    remaining_events = list((await db_session.execute(select(SessionReplyStreamEvent))).scalars().all())
    assert first_result == SessionReplyCleanupResult(
        work_items=0,
        stream_events=2,
        sequences=0,
    )
    assert first_result.total == 2
    assert {work.id for work in remaining_work} == {oldest.id, middle.id, newest.id}
    assert {(event.work_id, event.sequence_no) for event in remaining_events} == {
        (middle.id, 1),
        (middle.id, 2),
        (newest.id, 1),
        (newest.id, 2),
    }

    second_result = await crud.cleanup_terminal_items(
        db_session,
        retention_limit=1,
        batch_size=2,
    )

    remaining_work = list((await db_session.execute(select(SessionReplyWorkItem))).scalars().all())
    remaining_events = list((await db_session.execute(select(SessionReplyStreamEvent))).scalars().all())
    assert second_result == SessionReplyCleanupResult(
        work_items=0,
        stream_events=2,
        sequences=0,
    )
    assert second_result.total == 2
    assert {work.id for work in remaining_work} == {oldest.id, middle.id, newest.id}
    assert {(event.work_id, event.sequence_no) for event in remaining_events} == {
        (newest.id, 1),
        (newest.id, 2),
    }

    third_result = await crud.cleanup_terminal_items(
        db_session,
        retention_limit=1,
        batch_size=2,
    )

    remaining_work = list((await db_session.execute(select(SessionReplyWorkItem))).scalars().all())
    remaining_events = list((await db_session.execute(select(SessionReplyStreamEvent))).scalars().all())
    assert third_result == SessionReplyCleanupResult(
        work_items=2,
        stream_events=0,
        sequences=0,
    )
    assert third_result.total == 2
    assert {work.id for work in remaining_work} == {newest.id}
    assert {(event.work_id, event.sequence_no) for event in remaining_events} == {
        (newest.id, 1),
        (newest.id, 2),
    }


@pytest.mark.asyncio
async def test_cleanup_terminal_items_retains_completed_work_per_uid_across_scopes(subagent_database):
    crud = CRUDSessionReplyWorkItem()
    same_updated_at = get_local_time() - timedelta(hours=25)

    async with subagent_database() as db:
        db.add(User(uid="user-2", username="cleanup-user-2"))
        await db.flush()
        db.add(Profile(id=2, uid="user-2", name="cleanup-user-2", configs={}))
        await db.flush()
        db.add(ChatSession(session_id="session-2", uid="user-2", profile_id=2))
        await db.flush()
        db.add(Profile(id=3, uid="user-1", name="cleanup-user-1-second", configs={}))
        await db.flush()
        db.add(ChatSession(session_id="session-3", uid="user-1", profile_id=3))
        await db.flush()

        completed_specs = [
            ("user-2", "session-2", 2, "user-2-old", same_updated_at - timedelta(hours=1)),
            ("user-1", "session-1", 1, "user-1-oldest", same_updated_at),
            ("user-1", "session-3", 3, "user-1-middle", same_updated_at),
            ("user-1", "session-1", 1, "user-1-newest", same_updated_at),
        ]
        completed_work = {}
        for uid, session_id, profile_id, key, updated_at in completed_specs:
            work, created = await crud.enqueue(
                db,
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                work_type=SessionReplyWorkType.FOREGROUND_REPLY,
                source_type=SessionReplySourceType.USER_MESSAGE,
                source_id=f"cleanup-uid:{key}",
                dedupe_key=f"cleanup-uid:{key}",
                work_category=SessionReplyWorkCategory.FOREGROUND,
                commit=False,
            )
            assert created is True and work.id is not None
            work.status = SessionReplyWorkStatus.SUCCEEDED
            work.updated_at = updated_at
            completed_work[key] = work

        old_ready, old_ready_created = await crud.enqueue(
            db,
            uid="user-1",
            session_id="session-3",
            profile_id=3,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="cleanup-uid:user-1-ready",
            dedupe_key="cleanup-uid:user-1-ready",
            work_category=SessionReplyWorkCategory.FOREGROUND,
            commit=False,
        )
        assert old_ready_created is True and old_ready.id is not None
        old_ready.updated_at = same_updated_at - timedelta(hours=2)

        private_messages = []
        for work in completed_work.values():
            db.add(
                SessionReplyStreamEvent(
                    work_id=work.id,
                    sequence_no=1,
                    event={"type": "content", "content": f"stream:{work.id}"},
                )
            )
            private_message = Message(
                uid=work.uid,
                session_id=work.session_id,
                profile_id=work.profile_id,
                work_id=work.id,
                role=MessageRole.ASSISTANT,
                type=MessageType.TEXT,
                content=f"private:{work.id}",
                is_processed=True,
            )
            db.add(private_message)
            private_messages.append(private_message)

        public_message = Message(
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            role=MessageRole.USER,
            type=MessageType.TEXT,
            content="public chat message",
            is_processed=True,
        )
        db.add(public_message)
        await db.commit()

        user1_oldest = completed_work["user-1-oldest"]
        user1_middle = completed_work["user-1-middle"]
        user1_newest = completed_work["user-1-newest"]
        user2_old = completed_work["user-2-old"]
        assert user1_oldest.id < user1_middle.id < user1_newest.id
        assert all(message.id is not None for message in private_messages)
        assert public_message.id is not None

        first_result = await crud.cleanup_terminal_items(db, retention_limit=1, batch_size=1)
        assert first_result == SessionReplyCleanupResult(stream_events=1)
        assert first_result.total <= 1
        assert (await db.execute(select(SessionReplyWorkItem.id).where(SessionReplyWorkItem.id == user1_oldest.id))).scalar_one() == user1_oldest.id
        assert {event.work_id for event in (await db.execute(select(SessionReplyStreamEvent))).scalars().all()} == {user1_middle.id, user1_newest.id, user2_old.id}

        expected_results = [
            SessionReplyCleanupResult(private_messages=1),
            SessionReplyCleanupResult(work_items=1),
            SessionReplyCleanupResult(stream_events=1),
            SessionReplyCleanupResult(private_messages=1),
            SessionReplyCleanupResult(work_items=1),
        ]
        for expected_result in expected_results:
            result = await crud.cleanup_terminal_items(db, retention_limit=1, batch_size=1)
            assert result == expected_result
            assert result.total <= 1

        final_result = await crud.cleanup_terminal_items(db, retention_limit=1, batch_size=1)
        assert final_result == SessionReplyCleanupResult()
        assert final_result.total <= 1

        remaining_work = (await db.execute(select(SessionReplyWorkItem))).scalars().all()
        assert {work.id for work in remaining_work} == {user1_newest.id, user2_old.id, old_ready.id}
        assert {(work.uid, work.session_id, work.profile_id, work.status) for work in remaining_work} == {
            ("user-1", "session-1", 1, SessionReplyWorkStatus.SUCCEEDED),
            ("user-1", "session-3", 3, SessionReplyWorkStatus.READY_FOR_LLM),
            ("user-2", "session-2", 2, SessionReplyWorkStatus.SUCCEEDED),
        }
        assert not (await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.id.in_([user1_oldest.id, user1_middle.id])))).scalars().all()
        assert not (await db.execute(select(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id.in_([user1_oldest.id, user1_middle.id])))).scalars().all()
        assert not (await db.execute(select(Message).where(Message.work_id.in_([user1_oldest.id, user1_middle.id])))).scalars().all()
        assert {event.work_id for event in (await db.execute(select(SessionReplyStreamEvent))).scalars().all()} == {user1_newest.id, user2_old.id}
        assert {message.work_id for message in (await db.execute(select(Message).where(Message.work_id.is_not(None)))).scalars().all()} == {user1_newest.id, user2_old.id}
        assert (await db.execute(select(Message).where(Message.id == public_message.id))).scalars().one().work_id is None


@pytest.mark.asyncio
async def test_consumer_cleanup_processes_multiple_batches_and_yields(monkeypatch):
    consumer = consumer_module.SessionReplyConsumer()
    cleanup_calls = []
    sleep_calls = []
    results = iter(
        [
            SessionReplyCleanupResult(work_items=100, stream_events=400),
            SessionReplyCleanupResult(work_items=50, stream_events=25, sequences=5),
        ]
    )

    class FakeSession:
        pass

    class SessionContext:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def cleanup_terminal_items(db, *, batch_size):
        cleanup_calls.append((db, batch_size))
        return next(results)

    async def sleep(delay):
        sleep_calls.append(delay)

    monkeypatch.setattr(consumer_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(
        consumer_module.session_reply_work_item_crud,
        "cleanup_terminal_items",
        cleanup_terminal_items,
    )
    monkeypatch.setattr(consumer_module.asyncio, "sleep", sleep)

    await consumer._cleanup_terminal_items()

    assert [batch_size for _db, batch_size in cleanup_calls] == [500, 500]
    assert sleep_calls == [0]


@pytest.mark.asyncio
async def test_consumer_cleanup_stops_at_per_run_limit(monkeypatch):
    consumer = consumer_module.SessionReplyConsumer()
    cleanup_batch_sizes = []
    sleep_calls = []

    class FakeSession:
        pass

    class SessionContext:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def cleanup_terminal_items(db, *, batch_size):
        cleanup_batch_sizes.append(batch_size)
        return SessionReplyCleanupResult(stream_events=batch_size)

    async def sleep(delay):
        sleep_calls.append(delay)

    monkeypatch.setattr(consumer_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(
        consumer_module.session_reply_work_item_crud,
        "cleanup_terminal_items",
        cleanup_terminal_items,
    )
    monkeypatch.setattr(consumer_module.asyncio, "sleep", sleep)

    await consumer._cleanup_terminal_items()

    assert sum(cleanup_batch_sizes) == consumer_module.SESSION_REPLY_CLEANUP_MAX_ITEMS_PER_RUN
    assert cleanup_batch_sizes == [consumer_module.SESSION_REPLY_CLEANUP_BATCH_SIZE] * 10
    assert sleep_calls == [0] * 9


@pytest.mark.parametrize("release_only", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        {"id": "origin-ledger-missing", "retain_candidate": True, "ledger": "missing"},
        {"id": "origin-ledger-json-null", "retain_candidate": True, "ledger": "null"},
        {"id": "ledger-empty-object-no-origin-fallback", "retain_candidate": False, "ledger": "empty"},
        {"id": "ledger-candidate-unconsumed", "retain_candidate": True, "ledger": "candidate"},
        {"id": "ledger-candidate-consumed", "retain_candidate": False, "ledger": "candidate-consumed"},
        {"id": "ledger-candidate-identity-mismatch", "retain_candidate": False, "ledger": "candidate-wrong-identity"},
        {"id": "ledger-other-work", "retain_candidate": False, "ledger": "control"},
        {
            "id": "ledger-candidate-origin-identity-mismatch",
            "retain_candidate": True,
            "ledger": "candidate",
            "origin_identity": "mismatch",
        },
        {
            "id": "ledger-candidate-task-uid-mismatch",
            "retain_candidate": False,
            "ledger": "candidate",
            "task_scope": {"uid": "user-2", "session_id": "session-foreign", "profile_id": 3},
        },
        {
            "id": "ledger-candidate-task-session-mismatch",
            "retain_candidate": False,
            "ledger": "candidate",
            "task_scope": {"session_id": "session-2"},
        },
        {
            "id": "ledger-candidate-task-profile-mismatch",
            "retain_candidate": False,
            "ledger": "candidate",
            "task_scope": {"profile_id": 2},
        },
        {"id": "origin-auto-reply-disabled", "retain_candidate": False, "ledger": "missing", "auto_reply": False},
        {"id": "ledger-candidate-auto-reply-disabled", "retain_candidate": False, "ledger": "candidate", "auto_reply": False},
        {
            "id": "origin-reply-succeeded",
            "retain_candidate": False,
            "ledger": "missing",
            "reply_status": BackgroundTaskReplyStatus.SUCCEEDED,
        },
        {
            "id": "ledger-candidate-reply-succeeded",
            "retain_candidate": False,
            "ledger": "candidate",
            "reply_status": BackgroundTaskReplyStatus.SUCCEEDED,
        },
        {
            "id": "origin-task-cancelled",
            "retain_candidate": False,
            "ledger": "missing",
            "task_status": BackgroundTaskStatus.CANCELLED,
        },
        {
            "id": "ledger-candidate-task-cancelled",
            "retain_candidate": False,
            "ledger": "candidate",
            "task_status": BackgroundTaskStatus.CANCELLED,
        },
        {
            "id": "candidate-merged",
            "retain_candidate": True,
            "ledger": "candidate",
            "candidate_status": SessionReplyWorkStatus.MERGED,
        },
        {
            "id": "candidate-failed",
            "retain_candidate": False,
            "ledger": "candidate",
            "candidate_status": SessionReplyWorkStatus.FAILED,
        },
        {
            "id": "candidate-cancelled",
            "retain_candidate": False,
            "ledger": "candidate",
            "candidate_status": SessionReplyWorkStatus.CANCELLED,
        },
    ],
    ids=lambda case: case["id"],
)
@pytest.mark.asyncio
async def test_cleanup_external_background_task_delivery_retention_boundaries(subagent_database, case, release_only):
    crud = CRUDSessionReplyWorkItem()
    scenario = deepcopy(case)
    candidate_status = scenario.get("candidate_status", SessionReplyWorkStatus.SUCCEEDED)
    task_status = scenario.get("task_status", BackgroundTaskStatus.SUCCEEDED)
    auto_reply = scenario.get("auto_reply", True)
    reply_status = scenario.get("reply_status", BackgroundTaskReplyStatus.PENDING)
    origin_identity = scenario.get("origin_identity", "candidate")
    task_scope = {
        "uid": "user-1",
        "session_id": "session-1",
        "profile_id": 1,
    }
    task_scope.update(scenario.get("task_scope", {}))

    async with subagent_database() as db:
        db.add(User(uid="user-2", username="cleanup-user-2"))
        await db.flush()
        db.add_all(
            [
                Profile(id=2, uid="user-1", name="cleanup-profile-2", configs={}),
                Profile(id=3, uid="user-2", name="cleanup-profile-3", configs={}),
            ]
        )
        await db.flush()
        db.add_all(
            [
                ChatSession(session_id="session-2", uid="user-1", profile_id=1),
                ChatSession(session_id="session-foreign", uid="user-2", profile_id=3),
            ]
        )
        await db.commit()

        candidate, candidate_created = await crud.enqueue(
            db,
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id=f"external-delivery-candidate:{scenario['id']}",
            dedupe_key=f"external-delivery-candidate:{scenario['id']}",
            work_category=SessionReplyWorkCategory.FOREGROUND,
            commit=False,
        )
        assert candidate_created is True and candidate.id is not None
        candidate.status = candidate_status
        candidate_id = candidate.id

        control, control_created = await crud.enqueue(
            db,
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id=f"external-delivery-control:{scenario['id']}",
            dedupe_key=f"external-delivery-control:{scenario['id']}",
            work_category=SessionReplyWorkCategory.FOREGROUND,
            commit=False,
        )
        assert control_created is True and control.id is not None
        control.status = SessionReplyWorkStatus.FAILED
        control_id = control.id

        ledger_entries = {
            "candidate": {
                str(candidate_id): {
                    "identity": candidate.dedupe_key,
                    "consumed": False,
                }
            },
            "candidate-consumed": {
                str(candidate_id): {
                    "identity": candidate.dedupe_key,
                    "consumed": True,
                }
            },
            "candidate-wrong-identity": {
                str(candidate_id): {
                    "identity": control.dedupe_key,
                    "consumed": False,
                }
            },
            "control": {
                str(control_id): {
                    "identity": control.dedupe_key,
                    "consumed": False,
                }
            },
        }
        ledger_updates = {
            "missing": {},
            "null": {"terminal_watch_deliveries": None},
            "empty": {"terminal_watch_deliveries": {}},
            "candidate": {"terminal_watch_deliveries": ledger_entries["candidate"]},
            "candidate-consumed": {"terminal_watch_deliveries": ledger_entries["candidate-consumed"]},
            "candidate-wrong-identity": {"terminal_watch_deliveries": ledger_entries["candidate-wrong-identity"]},
            "control": {"terminal_watch_deliveries": ledger_entries["control"]},
        }
        extra = {
            "auto_terminal_watch": True,
            "origin_work_id": candidate_id,
            "origin_work_identity": {
                "candidate": candidate.dedupe_key,
                "mismatch": control.dedupe_key,
            }[origin_identity],
        }
        extra.update(ledger_updates[scenario["ledger"]])
        task = BackgroundTask(
            **task_scope,
            tool_call_id=f"external-delivery-task:{scenario['id']}",
            tool_name="terminal_watch",
            status=task_status,
            arguments={},
            result={"status": "succeeded", "content": "external delivery"},
            auto_reply=auto_reply,
            reply_status=reply_status,
            extra=extra,
        )
        db.add(task)
        await db.flush()
        assert task.id is not None
        task_id = task.id

        checkpoint = {"messages": [{"role": "user", "content": f"shared checkpoint {scenario['id']}"}]}
        await crud.save_checkpoint(db, candidate_id, checkpoint)
        await crud.save_checkpoint(db, control_id, checkpoint)
        checkpoint_message_id = (
            await db.execute(
                select(SessionReplyCheckpointMessageReference.message_id).where(
                    SessionReplyCheckpointMessageReference.work_id == candidate_id,
                    SessionReplyCheckpointMessageReference.kind == "checkpoint",
                )
            )
        ).scalar_one()
        assert (
            await db.execute(
                select(SessionReplyCheckpointMessageReference.message_id).where(
                    SessionReplyCheckpointMessageReference.work_id == control_id,
                    SessionReplyCheckpointMessageReference.kind == "checkpoint",
                )
            )
        ).scalar_one() == checkpoint_message_id
        await db.commit()

        expected_candidate_ids = set()
        expected_checkpoint_message_ids = set()
        expected_checkpoint = None
        deleted_count = 2
        deleted_message_count = 1
        if scenario["retain_candidate"]:
            expected_candidate_ids = {candidate_id}
            expected_checkpoint_message_ids = {checkpoint_message_id}
            expected_checkpoint = checkpoint
            deleted_count = 1
            deleted_message_count = 0

        if release_only:
            released_count = await crud.release_completed_checkpoints(db)
            await db.commit()
            assert released_count == deleted_count
            remaining_work = (await db.execute(select(SessionReplyWorkItem))).scalars().all()
            assert {work.id for work in remaining_work} == {candidate_id, control_id}
            assert {work.id: work.status for work in remaining_work} == {
                candidate_id: candidate_status,
                control_id: SessionReplyWorkStatus.FAILED,
            }
            assert {row.work_id for row in (await db.execute(select(SessionReplyWorkCheckpoint))).scalars().all()} == expected_candidate_ids
            assert {(row.work_id, row.message_id) for row in (await db.execute(select(SessionReplyCheckpointMessageReference))).scalars().all()} == {(work_id, checkpoint_message_id) for work_id in expected_candidate_ids}
            checkpoint_messages = (await db.execute(select(SessionReplyCheckpointMessage))).scalars().all()
            assert {row.id for row in checkpoint_messages} == {checkpoint_message_id}
            assert checkpoint_messages[0].payload == checkpoint["messages"][0]
            assert await crud.get_checkpoint(db, candidate_id) == expected_checkpoint
            assert await crud.get_checkpoint(db, control_id) is None
            assert set((await db.execute(select(BackgroundTask.id))).scalars().all()) == {task_id}
            return

        result = await crud.cleanup_terminal_items(db, retention_limit=0)
        assert result == SessionReplyCleanupResult(
            work_items=deleted_count,
            checkpoint_messages=deleted_message_count,
        )
        assert set((await db.execute(select(SessionReplyWorkItem.id))).scalars().all()) == expected_candidate_ids
        assert {row.work_id for row in (await db.execute(select(SessionReplyWorkCheckpoint))).scalars().all()} == expected_candidate_ids
        assert {(row.work_id, row.message_id) for row in (await db.execute(select(SessionReplyCheckpointMessageReference))).scalars().all()} == {(work_id, checkpoint_message_id) for work_id in expected_candidate_ids}
        assert {row.id for row in (await db.execute(select(SessionReplyCheckpointMessage))).scalars().all()} == expected_checkpoint_message_ids
        assert await crud.get_checkpoint(db, candidate_id) == expected_checkpoint
        assert await crud.get_checkpoint(db, control_id) is None
        assert set((await db.execute(select(BackgroundTask.id))).scalars().all()) == {task_id}


@pytest.mark.parametrize("release_only", [False, True])
@pytest.mark.parametrize(
    "scenario",
    [
        {"id": "pending-origin", "task_status": BackgroundTaskStatus.PENDING, "retain_candidate": True},
        {"id": "running-origin", "task_status": BackgroundTaskStatus.RUNNING, "retain_candidate": True},
        {"id": "succeeded-pending-tools", "wait_field": "pending_tools", "retain_candidate": True},
        {
            "id": "failed-terminal-watch-waits",
            "task_status": BackgroundTaskStatus.FAILED,
            "tool_name": "terminal_watch",
            "wait_field": "terminal_watch_waits",
            "retain_candidate": True,
        },
        {
            "id": "cancelled-pending-tools",
            "task_status": BackgroundTaskStatus.CANCELLED,
            "wait_field": "pending_tools",
            "retain_candidate": True,
        },
        {"id": "succeeded-without-wait", "retain_candidate": False},
        {
            "id": "different-task-in-wait-slot",
            "wait_field": "pending_tools",
            "waiting_task": "other",
            "retain_candidate": False,
        },
        {
            "id": "handled-owner",
            "wait_field": "pending_tools",
            "task_extra": {"reply_owner": {"status": "handled"}},
            "retain_candidate": False,
        },
        {
            "id": "routed-owner",
            "wait_field": "pending_tools",
            "task_extra": {"reply_owner": {"status": "routed"}},
            "retain_candidate": True,
        },
        {
            "id": "cancelled-terminal-subscription",
            "task_status": BackgroundTaskStatus.CANCELLED,
            "wait_field": "pending_tools",
            "task_extra": {"terminal_watch_subscription": True},
            "retain_candidate": False,
        },
        {
            "id": "failed-terminal-subscription",
            "task_status": BackgroundTaskStatus.FAILED,
            "wait_field": "pending_tools",
            "task_extra": {"terminal_watch_subscription": True},
            "retain_candidate": True,
        },
        {
            "id": "running-auto-terminal-watch",
            "task_status": BackgroundTaskStatus.RUNNING,
            "task_extra": {"auto_terminal_watch": True},
            "retain_candidate": False,
        },
        {
            "id": "succeeded-auto-terminal-watch-wait",
            "wait_field": "pending_tools",
            "task_extra": {"auto_terminal_watch": True},
            "retain_candidate": False,
        },
        {
            "id": "origin-identity-mismatch",
            "wait_field": "pending_tools",
            "origin_work_identity": "source-recovery-foreign-identity",
            "retain_candidate": False,
        },
    ],
    ids=lambda scenario: scenario["id"],
)
@pytest.mark.asyncio
async def test_cleanup_background_source_task_recovery_protection(subagent_database, scenario, release_only):
    crud = CRUDSessionReplyWorkItem()
    scenario = deepcopy(scenario)
    task_status = scenario.get("task_status", BackgroundTaskStatus.SUCCEEDED)
    task_tool_name = scenario.get("tool_name", "external_tool")
    wait_field = scenario.get("wait_field")
    retain_candidate = scenario.get("retain_candidate", False)

    async with subagent_database() as db:
        candidate, candidate_created = await crud.enqueue(
            db,
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id=f"source-recovery-candidate:{scenario['id']}",
            dedupe_key=f"source-recovery-candidate:{scenario['id']}",
            work_category=SessionReplyWorkCategory.FOREGROUND,
            commit=False,
        )
        assert candidate_created is True and candidate.id is not None
        candidate.status = SessionReplyWorkStatus.SUCCEEDED
        candidate_id = candidate.id

        control, control_created = await crud.enqueue(
            db,
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id=f"source-recovery-control:{scenario['id']}",
            dedupe_key=f"source-recovery-control:{scenario['id']}",
            work_category=SessionReplyWorkCategory.FOREGROUND,
            commit=False,
        )
        assert control_created is True and control.id is not None
        control.status = SessionReplyWorkStatus.FAILED
        control_id = control.id

        task_extra = {
            "origin_work_id": candidate_id,
            "origin_work_identity": scenario.get("origin_work_identity", candidate.dedupe_key),
        }
        task_extra.update(scenario.get("task_extra", {}))
        task = BackgroundTask(
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            tool_call_id=f"source-recovery-task:{scenario['id']}",
            tool_name=task_tool_name,
            status=task_status,
            arguments={},
            auto_reply=False,
            reply_status=BackgroundTaskReplyStatus.NONE,
            extra=task_extra,
        )
        db.add(task)
        await db.flush()
        assert task.id is not None
        waiting_task_id = task.id
        expected_task_ids = {task.id}

        if scenario.get("waiting_task", "source") == "other":
            other_task = BackgroundTask(
                uid="user-1",
                session_id="session-1",
                profile_id=1,
                tool_call_id=f"source-recovery-other-task:{scenario['id']}",
                tool_name="external_tool",
                status=BackgroundTaskStatus.SUCCEEDED,
                arguments={},
                auto_reply=False,
                reply_status=BackgroundTaskReplyStatus.NONE,
                extra={},
            )
            db.add(other_task)
            await db.flush()
            assert other_task.id is not None
            waiting_task_id = other_task.id
            expected_task_ids.add(other_task.id)

        candidate_state = {**candidate.execution_state}
        if wait_field is not None:
            candidate_state[wait_field] = [
                {
                    "task_id": waiting_task_id,
                    "tool_call_id": task.tool_call_id,
                    "tool_name": task.tool_name,
                }
            ]
        candidate.execution_state = candidate_state
        db.add(candidate)
        await db.flush()
        assert candidate.execution_state["work_category"] == SessionReplyWorkCategory.FOREGROUND.value

        candidate_checkpoint = {"messages": [{"role": "user", "content": f"candidate checkpoint {scenario['id']}"}]}
        control_checkpoint = {"messages": [{"role": "user", "content": f"control checkpoint {scenario['id']}"}]}
        await crud.save_checkpoint(db, candidate_id, candidate_checkpoint)
        await crud.save_checkpoint(db, control_id, control_checkpoint)
        candidate_checkpoint_message_id = (
            await db.execute(
                select(SessionReplyCheckpointMessageReference.message_id).where(
                    SessionReplyCheckpointMessageReference.work_id == candidate_id,
                    SessionReplyCheckpointMessageReference.kind == "checkpoint",
                )
            )
        ).scalar_one()
        control_checkpoint_message_id = (
            await db.execute(
                select(SessionReplyCheckpointMessageReference.message_id).where(
                    SessionReplyCheckpointMessageReference.work_id == control_id,
                    SessionReplyCheckpointMessageReference.kind == "checkpoint",
                )
            )
        ).scalar_one()
        await db.commit()

        expected_candidate_ids = set()
        expected_reference_ids = set()
        expected_candidate_checkpoint = None
        if retain_candidate:
            expected_candidate_ids.add(candidate_id)
            expected_reference_ids.add((candidate_id, candidate_checkpoint_message_id))
            expected_candidate_checkpoint = candidate_checkpoint

        expected_work_ids = set(expected_candidate_ids)
        expected_work_statuses = {}
        expected_checkpoint_message_ids = {candidate_checkpoint_message_id, control_checkpoint_message_id}

        if release_only:
            released_count = await crud.release_completed_checkpoints(db)
            await db.commit()
            expected_work_ids.update({candidate_id, control_id})
            expected_work_statuses = {
                candidate_id: SessionReplyWorkStatus.SUCCEEDED,
                control_id: SessionReplyWorkStatus.FAILED,
            }
            assert released_count == 2 - len(expected_candidate_ids)

        if not release_only:
            result = await crud.cleanup_terminal_items(db, retention_limit=0)
            expected_checkpoint_message_ids = set()
            assert result == SessionReplyCleanupResult(
                work_items=2 - len(expected_candidate_ids),
                checkpoint_messages=2 - len(expected_candidate_ids),
            )

        if not release_only and retain_candidate:
            expected_work_statuses[candidate_id] = SessionReplyWorkStatus.SUCCEEDED
            expected_checkpoint_message_ids.add(candidate_checkpoint_message_id)

        remaining_work = (await db.execute(select(SessionReplyWorkItem))).scalars().all()
        assert {work.id for work in remaining_work} == expected_work_ids
        assert {work.id: work.status for work in remaining_work} == expected_work_statuses
        assert {row.work_id for row in (await db.execute(select(SessionReplyWorkCheckpoint))).scalars().all()} == expected_candidate_ids
        assert {(row.work_id, row.message_id) for row in (await db.execute(select(SessionReplyCheckpointMessageReference))).scalars().all()} == expected_reference_ids
        assert {row.id for row in (await db.execute(select(SessionReplyCheckpointMessage))).scalars().all()} == expected_checkpoint_message_ids
        assert await crud.get_checkpoint(db, candidate_id) == expected_candidate_checkpoint
        assert await crud.get_checkpoint(db, control_id) is None
        assert set((await db.execute(select(BackgroundTask.id))).scalars().all()) == expected_task_ids


@pytest.mark.parametrize("targeted", [False, True])
@pytest.mark.asyncio
async def test_release_completed_checkpoints_uses_reference_candidates_and_batch_boundaries(subagent_database, targeted):
    crud = CRUDSessionReplyWorkItem()
    shared_payload = [{"role": "user", "content": "shared checkpoint payload"}]
    shared_checkpoint = {"messages": shared_payload, "stage": "shared"}
    checkpoint_only = {"messages": [], "stage": "checkpoint-only"}
    work_specs = [
        (SessionReplyWorkStatus.SUCCEEDED, {"work_category": SessionReplyWorkCategory.FOREGROUND.value, "marker": "no-data"}, None, None),
        (SessionReplyWorkStatus.SUCCEEDED, {"work_category": SessionReplyWorkCategory.FOREGROUND.value, "marker": "protected"}, None, None),
        (SessionReplyWorkStatus.RUNNING, {"work_category": SessionReplyWorkCategory.FOREGROUND.value, "marker": "running"}, "cleanup-worker-3", int(time.time()) + 300),
        (SessionReplyWorkStatus.SUCCEEDED, {"work_category": SessionReplyWorkCategory.FOREGROUND.value, "marker": "checkpoint-only"}, None, None),
        (SessionReplyWorkStatus.SUCCEEDED, {"work_category": SessionReplyWorkCategory.FOREGROUND.value, "marker": "frozen-only"}, None, None),
        (SessionReplyWorkStatus.SUCCEEDED, {"work_category": SessionReplyWorkCategory.FOREGROUND.value, "marker": "checkpoint-and-frozen"}, None, None),
    ]

    async with subagent_database() as db:
        works = []
        for position, (status, execution_state, locked_by, lock_until) in enumerate(work_specs, start=1):
            work, created = await crud.enqueue(
                db,
                uid="user-1",
                session_id="session-1",
                profile_id=1,
                work_type=SessionReplyWorkType.FOREGROUND_REPLY,
                source_type=SessionReplySourceType.USER_MESSAGE,
                source_id=f"checkpoint-release-work:{position}",
                dedupe_key=f"checkpoint-release-work:{position}",
                work_category=SessionReplyWorkCategory.FOREGROUND,
                commit=False,
            )
            assert created is True and work.id is not None
            work.status = status
            work.locked_by = locked_by
            work.lock_until = lock_until
            work.execution_state = execution_state
            db.add(work)
            works.append(work)

        work1, work2, work3, work4, work5, work6 = works
        assert all(work.id is not None for work in works)

        protected_task = BackgroundTask(
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            tool_call_id="checkpoint-release-background-task",
            tool_name="external_tool",
            status=BackgroundTaskStatus.RUNNING,
            arguments={},
            auto_reply=False,
            reply_status=BackgroundTaskReplyStatus.NONE,
            extra={
                "origin_work_id": work2.id,
                "origin_work_identity": work2.dedupe_key,
            },
        )
        db.add(protected_task)
        await db.flush()
        assert protected_task.id is not None

        await crud.save_checkpoint(db, work2.id, shared_checkpoint)
        await crud.save_checkpoint(db, work3.id, shared_checkpoint)
        await crud.save_checkpoint(db, work4.id, checkpoint_only)
        await crud.save_checkpoint(db, work6.id, shared_checkpoint)
        frozen_message_ids = {
            5: await crud.save_frozen_context(db, work5.id, shared_payload),
            6: await crud.save_frozen_context(db, work6.id, shared_payload),
        }
        for position, message_ids in frozen_message_ids.items():
            work = works[position - 1]
            work.execution_state = {
                **work.execution_state,
                "frozen_context_message_ids": message_ids,
            }
            db.add(work)
        await db.flush()

        shared_message_id = (
            await db.execute(
                select(SessionReplyCheckpointMessageReference.message_id).where(
                    SessionReplyCheckpointMessageReference.work_id == work2.id,
                    SessionReplyCheckpointMessageReference.kind == "checkpoint",
                )
            )
        ).scalar_one()
        await db.commit()

        expected_work_ids = {work.id for work in works}
        expected_work_statuses = {work.id: work.status for work in works}
        expected_states = {work.id: deepcopy(work.execution_state) for work in works}
        expected_checkpoint_work_ids = {work2.id, work3.id, work4.id, work6.id}
        expected_references = {
            (work2.id, "checkpoint", shared_message_id),
            (work3.id, "checkpoint", shared_message_id),
            (work5.id, "frozen", shared_message_id),
            (work6.id, "checkpoint", shared_message_id),
            (work6.id, "frozen", shared_message_id),
        }
        expected_checkpoints = {
            work1.id: None,
            work2.id: shared_checkpoint,
            work3.id: shared_checkpoint,
            work4.id: checkpoint_only,
            work5.id: None,
            work6.id: shared_checkpoint,
        }
        expected_frozen = {work5.id: shared_payload, work6.id: shared_payload}
        selected_work_ids = None
        if targeted:
            selected_work_ids = [work4.id, work5.id, work6.id]

        async def _assert_persisted_state():
            persisted_work = list((await db.execute(select(SessionReplyWorkItem).order_by(SessionReplyWorkItem.id).execution_options(populate_existing=True))).scalars().all())
            assert {work.id for work in persisted_work} == expected_work_ids
            assert {work.id: work.status for work in persisted_work} == expected_work_statuses
            assert {work.id: work.execution_state for work in persisted_work} == expected_states

            checkpoint_rows = (await db.execute(select(SessionReplyWorkCheckpoint))).scalars().all()
            assert {row.work_id for row in checkpoint_rows} == expected_checkpoint_work_ids

            reference_result = await db.execute(
                select(
                    SessionReplyCheckpointMessageReference.work_id,
                    SessionReplyCheckpointMessageReference.kind,
                    SessionReplyCheckpointMessageReference.message_id,
                )
            )
            assert set(reference_result.tuples().all()) == expected_references

            message_rows = list((await db.execute(select(SessionReplyCheckpointMessage).order_by(SessionReplyCheckpointMessage.id).execution_options(populate_existing=True))).scalars().all())
            assert [(row.id, row.uid, row.session_id, row.payload) for row in message_rows] == [(shared_message_id, "user-1", "session-1", shared_payload[0])]

            for work_id, expected_checkpoint in expected_checkpoints.items():
                assert await crud.get_checkpoint(db, work_id) == expected_checkpoint

            persisted_work_by_id = {work.id: work for work in persisted_work}
            for work_id, expected_frozen_context in expected_frozen.items():
                assert await crud.get_frozen_context(db, persisted_work_by_id[work_id]) == expected_frozen_context

            assert (await db.execute(select(BackgroundTask.id).where(BackgroundTask.id == protected_task.id))).scalar_one() == protected_task.id

        assert await crud.release_completed_checkpoints(db, work_ids=selected_work_ids, batch_size=0) == 0
        assert await crud.release_completed_checkpoints(db, work_ids=[], batch_size=1) == 0
        await db.commit()
        await _assert_persisted_state()

        for released_work_id in [work4.id, work5.id, work6.id]:
            assert await crud.release_completed_checkpoints(db, work_ids=selected_work_ids, batch_size=1) == 1
            expected_checkpoint_work_ids.discard(released_work_id)
            remaining_references = set()
            for reference in expected_references:
                if reference[0] != released_work_id:
                    remaining_references.add(reference)
            expected_references = remaining_references
            expected_states[released_work_id].pop("frozen_context_message_ids", None)
            expected_checkpoints[released_work_id] = None
            if released_work_id in expected_frozen:
                expected_frozen[released_work_id] = None
            await db.commit()
            await _assert_persisted_state()

        assert await crud.release_completed_checkpoints(db, work_ids=selected_work_ids, batch_size=1) == 0
        await db.commit()
        await _assert_persisted_state()


@pytest.mark.asyncio
async def test_cleanup_terminal_items_excludes_protected_work_from_retention_limit(subagent_database):
    crud = CRUDSessionReplyWorkItem()
    now = get_local_time()
    old_time = now - timedelta(days=1)
    protected_checkpoint = {"messages": [{"role": "user", "content": "protected retention checkpoint"}]}
    oldest_checkpoint = {"messages": [{"role": "user", "content": "oldest retention checkpoint"}]}

    async with subagent_database() as db:
        works = []
        for index in range(301):
            work, created = await crud.enqueue(
                db,
                uid="user-1",
                session_id="session-1",
                profile_id=1,
                work_type=SessionReplyWorkType.FOREGROUND_REPLY,
                source_type=SessionReplySourceType.USER_MESSAGE,
                source_id=f"retention-count:{index}",
                dedupe_key=f"retention-count:{index}",
                work_category=SessionReplyWorkCategory.FOREGROUND,
                commit=False,
            )
            assert created is True and work.id is not None
            work.status = SessionReplyWorkStatus.SUCCEEDED
            work.updated_at = old_time + timedelta(seconds=index)
            works.append(work)

        protected_work = works[0]
        oldest_ordinary_work = works[1]
        protected_task = BackgroundTask(
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            tool_call_id="retention-protected-task",
            tool_name="external_tool",
            status=BackgroundTaskStatus.RUNNING,
            arguments={},
            auto_reply=False,
            reply_status=BackgroundTaskReplyStatus.NONE,
            extra={
                "origin_work_id": protected_work.id,
                "origin_work_identity": protected_work.dedupe_key,
            },
        )
        db.add(protected_task)
        db.add(
            SessionReplyStreamEvent(
                work_id=oldest_ordinary_work.id,
                sequence_no=1,
                event={"type": "content", "content": "oldest ordinary history"},
            )
        )
        await db.flush()
        assert protected_task.id is not None
        await crud.save_checkpoint(db, protected_work.id, protected_checkpoint)
        await crud.save_checkpoint(db, oldest_ordinary_work.id, oldest_checkpoint)
        await db.commit()

        first_result = await crud.cleanup_terminal_items(db)
        initial_work_ids = {work.id for work in works}
        assert first_result.work_items == 0
        assert first_result.stream_events == 0
        assert len((await db.execute(select(SessionReplyWorkItem))).scalars().all()) == 301
        assert {work.id for work in (await db.execute(select(SessionReplyWorkItem))).scalars().all()} == initial_work_ids
        assert {event.work_id for event in (await db.execute(select(SessionReplyStreamEvent))).scalars().all()} == {oldest_ordinary_work.id}
        assert await crud.get_checkpoint(db, protected_work.id) == protected_checkpoint
        assert await crud.get_checkpoint(db, oldest_ordinary_work.id) is None

        latest_work, latest_created = await crud.enqueue(
            db,
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id="retention-count:latest",
            dedupe_key="retention-count:latest",
            work_category=SessionReplyWorkCategory.FOREGROUND,
            commit=False,
        )
        assert latest_created is True and latest_work.id is not None
        latest_work.status = SessionReplyWorkStatus.SUCCEEDED
        latest_work.updated_at = now
        assert latest_work.sequence_no == works[-1].sequence_no + 1
        await db.commit()

        second_result = await crud.cleanup_terminal_items(db)
        retained_work_ids = {protected_work.id} | {work.id for work in works[2:]} | {latest_work.id}
        assert second_result.work_items == 1
        assert second_result.stream_events == 1
        assert len((await db.execute(select(SessionReplyWorkItem))).scalars().all()) == 301
        assert {work.id for work in (await db.execute(select(SessionReplyWorkItem))).scalars().all()} == retained_work_ids
        assert (await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.id == oldest_ordinary_work.id))).scalars().one_or_none() is None
        assert not (await db.execute(select(SessionReplyStreamEvent))).scalars().all()
        assert await crud.get_checkpoint(db, protected_work.id) == protected_checkpoint
        assert await crud.get_checkpoint(db, oldest_ordinary_work.id) is None
        assert (await db.execute(select(BackgroundTask.id).where(BackgroundTask.id == protected_task.id))).scalar_one() == protected_task.id

        third_result = await crud.cleanup_terminal_items(db)
        assert third_result.work_items == 0
        assert third_result.stream_events == 0
        assert {work.id for work in (await db.execute(select(SessionReplyWorkItem))).scalars().all()} == retained_work_ids
        assert not (await db.execute(select(SessionReplyStreamEvent))).scalars().all()
        assert await crud.get_checkpoint(db, protected_work.id) == protected_checkpoint
        assert (await db.execute(select(BackgroundTask.id).where(BackgroundTask.id == protected_task.id))).scalar_one() == protected_task.id
