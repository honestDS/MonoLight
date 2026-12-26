import pytest
from sqlalchemy import event
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlmodel import select

from app.core.crud.session.reply_stream_event import session_reply_stream_event_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.notifications.protocol import Notification, NotificationTopic
from app.core.session_reply_queue import stream_writer as stream_writer_module
from app.core.session_reply_queue.stream_writer import SessionReplyStreamWriter
from app.models.message import Message, MessageRole, MessageType
from app.models.session import ChatSession
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from tests.integration.session_reply_queue_fixture import concurrent_session_factory as _concurrent_session_factory
from tests.integration.session_reply_queue_test_support import enqueue

concurrent_session_factory = _concurrent_session_factory

UID = "user-1"
SESSION_ID = "session-1"
PROFILE_ID = 1
WORKER_ID = "worker-1"
RESPONSE_ID = "response-1"


async def _seed_claimed_work(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    dedupe_key: str,
) -> tuple[int, int]:
    async with session_factory() as db:
        db.add(ChatSession(session_id=SESSION_ID, uid=UID, profile_id=PROFILE_ID))
        await db.flush()
        work = await enqueue(
            session_reply_work_item_crud,
            db,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_id=1,
            dedupe_key=dedupe_key,
        )
        await db.commit()
        assert work.id is not None
        work_id = work.id

    async with session_factory() as db:
        claimed = await session_reply_work_item_crud.claim_next(
            db,
            worker_id=WORKER_ID,
            lease_seconds=3600,
        )

    assert claimed is not None
    assert claimed.id == work_id
    assert claimed.status == SessionReplyWorkStatus.RUNNING
    assert claimed.locked_by == WORKER_ID
    return work_id, claimed.sequence_no


def _create_writer(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    *,
    work_id: int,
    work_sequence_no: int,
    notifications: list[Notification],
) -> SessionReplyStreamWriter:
    monkeypatch.setattr(stream_writer_module, "SESSION_REPLY_STREAM_BATCH_INTERVAL_SECONDS", 3600)

    def _capture(notification: Notification) -> bool:
        notifications.append(notification)
        return True

    return SessionReplyStreamWriter(
        work_id=work_id,
        uid=UID,
        session_id=SESSION_ID,
        work_sequence_no=work_sequence_no,
        worker_id=WORKER_ID,
        next_sequence=1,
        session_factory=session_factory,
        publisher=_capture,
    )


async def _load_stream_rows(
    session_factory: async_sessionmaker[AsyncSession],
    work_id: int,
) -> list[SessionReplyStreamEvent]:
    async with session_factory() as db:
        result = await db.execute(select(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id == work_id).order_by(SessionReplyStreamEvent.sequence_no))
        return list(result.scalars().all())


async def _load_work(
    session_factory: async_sessionmaker[AsyncSession],
    work_id: int,
) -> SessionReplyWorkItem:
    async with session_factory() as db:
        work = await db.get(SessionReplyWorkItem, work_id)
        assert work is not None
        return work


def _notification_events(notifications: list[Notification]) -> list[dict]:
    events = []
    for notification in notifications:
        stream_event = notification.data.get("event")
        assert isinstance(stream_event, dict)
        events.append(stream_event)
    return events


def _visible_content(events: list[dict]) -> str:
    visible_fragments: list[tuple[str, str]] = []
    for stream_event in events:
        if stream_event.get("type") == "content":
            fragment_id = stream_event.get("fragment_id")
            content = stream_event.get("content")
            assert isinstance(fragment_id, str)
            assert isinstance(content, str)
            visible_fragments.append((fragment_id, content))
            continue
        if stream_event.get("type") != "fragments_retracted":
            continue
        retracted_ids = stream_event.get("fragment_ids")
        assert isinstance(retracted_ids, list)
        visible_fragments = [fragment for fragment in visible_fragments if fragment[0] not in retracted_ids]
    return "".join(content for _, content in visible_fragments)


@pytest.mark.asyncio
async def test_realtime_fragments_use_one_sqlite_batch_before_saved_marker(
    concurrent_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_id, work_sequence_no = await _seed_claimed_work(
        concurrent_session_factory,
        dedupe_key="realtime-single-batch",
    )
    notifications: list[Notification] = []
    writer = _create_writer(
        concurrent_session_factory,
        monkeypatch,
        work_id=work_id,
        work_sequence_no=work_sequence_no,
        notifications=notifications,
    )
    fragment_inputs = [
        {"type": "content", "response_id": RESPONSE_ID, "content": "000"},
        {"type": "reasoning", "response_id": RESPONSE_ID, "content": "reasoning"},
        *[{"type": "content", "response_id": RESPONSE_ID, "content": f"{index:03d}"} for index in range(2, 100)],
    ]

    try:
        prepared_fragments = []
        for index, fragment_input in enumerate(fragment_inputs):
            prepared = await writer.publish(fragment_input)
            prepared_fragments.append(prepared)
            assert _notification_events(notifications)[-1] == prepared
            if index < 2:
                assert await _load_stream_rows(concurrent_session_factory, work_id) == []

        assert len(prepared_fragments) == 100
        assert await _load_stream_rows(concurrent_session_factory, work_id) == []
        assert all(notification.topic == NotificationTopic.SESSION_REPLY_STREAM for notification in notifications)
        assert all(notification.scope.uid == UID and notification.scope.session_id == SESSION_ID for notification in notifications)
        assert all(notification.resource is not None and notification.resource.id == str(work_id) for notification in notifications)

        sync_engine = concurrent_session_factory.kw["bind"].sync_engine
        work_update_count = 0
        commit_count = 0

        def _count_work_update(_connection, _cursor, statement, _parameters, _context, _executemany) -> None:
            nonlocal work_update_count
            normalized = " ".join(statement.upper().split())
            if normalized.startswith("UPDATE SESSION_REPLY_WORK_ITEM "):
                work_update_count += 1

        def _count_commit(_connection) -> None:
            nonlocal commit_count
            commit_count += 1

        event.listen(sync_engine, "before_cursor_execute", _count_work_update)
        event.listen(sync_engine, "commit", _count_commit)
        try:
            await writer.flush()
        finally:
            event.remove(sync_engine, "before_cursor_execute", _count_work_update)
            event.remove(sync_engine, "commit", _count_commit)

        assert work_update_count == 1
        assert commit_count == 1

        fragment_rows = await _load_stream_rows(concurrent_session_factory, work_id)
        assert len(fragment_rows) == 100
        assert [row.sequence_no for row in fragment_rows] == list(range(1, 101))
        assert [row.event["event_sequence_no"] for row in fragment_rows] == list(range(1, 101))
        assert [row.event["type"] for row in fragment_rows] == [item["type"] for item in fragment_inputs]
        assert [row.event["fragment_id"] for row in fragment_rows] == [item["fragment_id"] for item in prepared_fragments]

        expected_body = "".join(item["content"] for item in fragment_inputs if item["type"] == "content")
        assert _visible_content([row.event for row in fragment_rows]) == expected_body
        live_events = _notification_events(notifications)
        assert [item["fragment_id"] for item in live_events[:100]] == [item["fragment_id"] for item in prepared_fragments]
        assert live_events[-1]["type"] == "stream_checkpoint"
        assert live_events[-1]["persisted_sequence_no"] == 100
        assert not any(item.get("type") == "response_saved" for item in live_events)

        async with concurrent_session_factory() as db:
            message = Message(
                uid=UID,
                session_id=SESSION_ID,
                profile_id=PROFILE_ID,
                role=MessageRole.ASSISTANT,
                type=MessageType.TEXT,
                content=expected_body,
                is_processed=True,
            )
            db.add(message)
            await db.commit()
            assert message.id is not None
            message_id = message.id

        async with concurrent_session_factory() as db:
            persisted_message = await db.get(Message, message_id)
            assert persisted_message is not None
            assert persisted_message.content == expected_body
        assert not any(row.event.get("type") in {"turn_end", "response_saved"} for row in await _load_stream_rows(concurrent_session_factory, work_id))

        turn_end = await writer.publish(
            {
                "type": "turn_end",
                "response_id": RESPONSE_ID,
                "message_id": message_id,
                "content": expected_body,
                "finish_reason": "stop",
            }
        )
        persisted_rows = await _load_stream_rows(concurrent_session_factory, work_id)
        assert [row.event["type"] for row in persisted_rows[-2:]] == ["turn_end", "response_saved"]
        assert persisted_rows[-2].event == turn_end
        assert persisted_rows[-1].sequence_no > persisted_rows[-2].sequence_no
        assert persisted_rows[-1].event["event_sequence_no"] > turn_end["event_sequence_no"]
        assert persisted_rows[-1].event["message_id"] == message_id
        assert persisted_rows[-1].event["through_event_sequence_no"] == turn_end["event_sequence_no"]

        published_events = _notification_events(notifications)
        published_turn_end_index = next(index for index, item in enumerate(published_events) if item.get("event_id") == turn_end["event_id"])
        published_saved_index = next(index for index, item in enumerate(published_events) if item.get("type") == "response_saved")
        assert published_turn_end_index < published_saved_index
        assert published_events[published_turn_end_index]["persisted"] is True
        assert published_events[published_saved_index]["persisted"] is True
    finally:
        await writer.close(abort=True)


@pytest.mark.asyncio
async def test_failed_batch_rolls_back_then_retracts_and_replays_with_new_fragment_ids(
    concurrent_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_id, work_sequence_no = await _seed_claimed_work(
        concurrent_session_factory,
        dedupe_key="realtime-recovery",
    )
    notifications: list[Notification] = []
    writer = _create_writer(
        concurrent_session_factory,
        monkeypatch,
        work_id=work_id,
        work_sequence_no=work_sequence_no,
        notifications=notifications,
    )

    try:
        committed_fragment = await writer.publish({"type": "content", "response_id": RESPONSE_ID, "content": "saved:"})
        await writer.flush()

        failed_fragments = [
            await writer.publish({"type": "content", "response_id": RESPONSE_ID, "content": "first"}),
            await writer.publish({"type": "content", "response_id": RESPONSE_ID, "content": "+second"}),
        ]
        failed_fragment_ids = [item["fragment_id"] for item in failed_fragments]
        original_publish_batch = session_reply_stream_event_crud.publish_batch
        publish_batch_calls = 0

        async def _fail_after_first_insert(db, *, work_id, events, commit=True) -> None:
            nonlocal publish_batch_calls
            publish_batch_calls += 1
            await original_publish_batch(db, work_id=work_id, events=events, commit=commit)
            if publish_batch_calls == 1:
                raise SQLAlchemyError("injected first batch failure")

        monkeypatch.setattr(session_reply_stream_event_crud, "publish_batch", _fail_after_first_insert)
        await writer.flush()

        assert publish_batch_calls == 2
        rows = await _load_stream_rows(concurrent_session_factory, work_id)
        persisted_events = [row.event for row in rows]
        assert [row.sequence_no for row in rows] == list(range(1, 7))
        assert [item["type"] for item in persisted_events] == [
            "content",
            "content",
            "content",
            "fragments_retracted",
            "content",
            "content",
        ]
        assert [item["fragment_id"] for item in persisted_events[1:3]] == failed_fragment_ids
        persisted_retraction = persisted_events[3]
        assert persisted_retraction["reason"] == "persistence_failed"
        assert persisted_retraction["fragment_ids"] == failed_fragment_ids
        assert committed_fragment["fragment_id"] not in persisted_retraction["fragment_ids"]

        replacement_events = persisted_events[4:]
        replacement_ids = [item["fragment_id"] for item in replacement_events]
        assert [item["content"] for item in replacement_events] == ["first", "+second"]
        assert set(replacement_ids).isdisjoint(failed_fragment_ids)
        assert committed_fragment["fragment_id"] not in replacement_ids
        assert _visible_content(persisted_events) == "saved:first+second"

        published_events = _notification_events(notifications)
        published_retractions = [item for item in published_events if item.get("type") == "fragments_retracted"]
        assert len(published_retractions) == 1
        assert published_retractions[0]["fragment_ids"] == failed_fragment_ids
        assert committed_fragment["fragment_id"] not in published_retractions[0]["fragment_ids"]
        published_replacements = [item for item in published_events if item.get("type") == "content" and item.get("persisted") is True]
        assert [item["content"] for item in published_replacements] == ["first", "+second"]
        assert [item["fragment_id"] for item in published_replacements] == replacement_ids
        assert not any(item.get("type") == "error" for item in [*persisted_events, *published_events])
    finally:
        await writer.close(abort=True)


@pytest.mark.asyncio
async def test_second_batch_failure_aborts_only_unsaved_fragments_without_masking_error(
    concurrent_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_id, work_sequence_no = await _seed_claimed_work(
        concurrent_session_factory,
        dedupe_key="realtime-double-failure",
    )
    notifications: list[Notification] = []
    writer = _create_writer(
        concurrent_session_factory,
        monkeypatch,
        work_id=work_id,
        work_sequence_no=work_sequence_no,
        notifications=notifications,
    )

    try:
        committed_fragment = await writer.publish({"type": "content", "response_id": RESPONSE_ID, "content": "committed"})
        await writer.flush()
        unsaved_fragments = [
            await writer.publish({"type": "content", "response_id": RESPONSE_ID, "content": "+unsaved-1"}),
            await writer.publish({"type": "content", "response_id": RESPONSE_ID, "content": "+unsaved-2"}),
        ]
        unsaved_fragment_ids = [item["fragment_id"] for item in unsaved_fragments]
        original_publish_batch = session_reply_stream_event_crud.publish_batch
        failures = [
            SQLAlchemyError("injected batch failure"),
            SQLAlchemyError("injected recovery failure"),
        ]
        publish_batch_calls = 0

        async def _fail_both_inserts(db, *, work_id, events, commit=True) -> None:
            nonlocal publish_batch_calls
            failure = failures[publish_batch_calls]
            publish_batch_calls += 1
            await original_publish_batch(db, work_id=work_id, events=events, commit=commit)
            raise failure

        monkeypatch.setattr(session_reply_stream_event_crud, "publish_batch", _fail_both_inserts)
        with pytest.raises(SQLAlchemyError) as raised:
            try:
                await writer.flush()
            except BaseException:
                await writer.close(abort=True)
                raise

        assert raised.value is failures[1]
        assert publish_batch_calls == 2
        rows = await _load_stream_rows(concurrent_session_factory, work_id)
        assert len(rows) == 1
        assert rows[0].event["fragment_id"] == committed_fragment["fragment_id"]
        assert rows[0].event["content"] == "committed"

        published_events = _notification_events(notifications)
        retractions = [item for item in published_events if item.get("type") == "fragments_retracted"]
        assert [item["reason"] for item in retractions] == ["persistence_failed", "aborted"]
        assert all(item["fragment_ids"] == unsaved_fragment_ids for item in retractions)
        assert all(committed_fragment["fragment_id"] not in item["fragment_ids"] for item in retractions)
        assert _visible_content(published_events) == "committed"
        assert not any(item.get("type") in {"response_saved", "error"} for item in published_events)
        assert not any(row.event.get("type") == "response_saved" for row in rows)
    finally:
        await writer.close(abort=True)


@pytest.mark.asyncio
async def test_upstream_error_abort_flushes_pending_fragment_while_worker_owns_lease(
    concurrent_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_id, work_sequence_no = await _seed_claimed_work(
        concurrent_session_factory,
        dedupe_key="realtime-upstream-error-owned",
    )
    notifications: list[Notification] = []
    writer = _create_writer(
        concurrent_session_factory,
        monkeypatch,
        work_id=work_id,
        work_sequence_no=work_sequence_no,
        notifications=notifications,
    )
    upstream_error = RuntimeError("ordinary upstream failure")

    try:
        with pytest.raises(RuntimeError) as raised:
            try:
                pending_fragment = await writer.publish({"type": "content", "response_id": RESPONSE_ID, "content": "pending content"})
                raise upstream_error
            except BaseException:
                await writer.close(abort=True)
                raise

        assert raised.value is upstream_error
        rows = await _load_stream_rows(concurrent_session_factory, work_id)
        assert len(rows) == 1
        assert rows[0].event["fragment_id"] == pending_fragment["fragment_id"]
        assert rows[0].event["content"] == "pending content"
        persisted_work = await _load_work(concurrent_session_factory, work_id)
        assert persisted_work.status == SessionReplyWorkStatus.RUNNING
        assert persisted_work.locked_by == WORKER_ID

        published_events = _notification_events(notifications)
        assert _visible_content(published_events) == "pending content"
        assert not any(item.get("type") in {"fragments_retracted", "response_saved", "error"} for item in published_events)
    finally:
        await writer.close(abort=True)


@pytest.mark.asyncio
async def test_upstream_error_abort_retracts_late_pending_fragment_after_stop_cancels_lease(
    concurrent_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_id, work_sequence_no = await _seed_claimed_work(
        concurrent_session_factory,
        dedupe_key="realtime-upstream-error-cancelled",
    )
    notifications: list[Notification] = []
    writer = _create_writer(
        concurrent_session_factory,
        monkeypatch,
        work_id=work_id,
        work_sequence_no=work_sequence_no,
        notifications=notifications,
    )
    upstream_error = RuntimeError("ordinary upstream failure after stop")

    try:
        with pytest.raises(RuntimeError) as raised:
            try:
                pending_fragment = await writer.publish({"type": "content", "response_id": RESPONSE_ID, "content": "late pending content"})
                async with concurrent_session_factory() as db:
                    cancelled_count = await session_reply_work_item_crud.cancel_session(
                        db,
                        session_id=SESSION_ID,
                        uid=UID,
                        interactive_only=True,
                    )
                assert cancelled_count == 1
                raise upstream_error
            except BaseException:
                await writer.close(abort=True)
                raise

        assert raised.value is upstream_error
        assert await _load_stream_rows(concurrent_session_factory, work_id) == []
        persisted_work = await _load_work(concurrent_session_factory, work_id)
        assert persisted_work.status == SessionReplyWorkStatus.CANCELLED
        assert persisted_work.locked_by is None
        assert persisted_work.lock_until is None

        published_events = _notification_events(notifications)
        retractions = [item for item in published_events if item.get("type") == "fragments_retracted"]
        assert len(retractions) == 1
        assert retractions[0]["reason"] == "aborted"
        assert retractions[0]["fragment_ids"] == [pending_fragment["fragment_id"]]
        assert _visible_content(published_events) == ""
        assert not any(item.get("type") in {"response_saved", "error"} for item in published_events)
    finally:
        await writer.close(abort=True)


@pytest.mark.parametrize("flush_before_retraction", [False, True])
@pytest.mark.asyncio
async def test_generation_discarded_retracts_only_current_response_fragments(
    concurrent_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    flush_before_retraction: bool,
) -> None:
    work_id, work_sequence_no = await _seed_claimed_work(
        concurrent_session_factory,
        dedupe_key=f"realtime-generation-discarded-{flush_before_retraction}",
    )
    notifications: list[Notification] = []
    writer = _create_writer(
        concurrent_session_factory,
        monkeypatch,
        work_id=work_id,
        work_sequence_no=work_sequence_no,
        notifications=notifications,
    )
    other_response_id = "response-2"

    try:
        original_fragments = [
            await writer.publish({"type": "content", "response_id": RESPONSE_ID, "content": "discarded content"}),
            await writer.publish({"type": "reasoning", "response_id": RESPONSE_ID, "content": "discarded reasoning"}),
        ]
        other_fragment = await writer.publish({"type": "content", "response_id": other_response_id, "content": "retained content"})
        original_fragment_ids = {fragment["fragment_id"] for fragment in original_fragments}

        if flush_before_retraction:
            await writer.flush()

        first_retraction = await writer.publish(
            {
                "type": "response_retracted",
                "response_id": RESPONSE_ID,
                "reason": "generation_discarded",
            }
        )
        events_after_first_retraction = _notification_events(notifications)
        assert _visible_content(events_after_first_retraction) == "retained content"

        replacement_fragments = [
            await writer.publish({"type": "content", "response_id": RESPONSE_ID, "content": "replacement content"}),
            await writer.publish({"type": "reasoning", "response_id": RESPONSE_ID, "content": "replacement reasoning"}),
        ]
        replacement_fragment_ids = {fragment["fragment_id"] for fragment in replacement_fragments}
        assert replacement_fragment_ids.isdisjoint(original_fragment_ids)
        events_before_second_retraction = _notification_events(notifications)
        assert _visible_content(events_before_second_retraction) == "retained contentreplacement content"
        assert any(event.get("type") == "reasoning" and event.get("fragment_id") == replacement_fragments[1]["fragment_id"] for event in events_before_second_retraction)

        second_retraction = await writer.publish(
            {
                "type": "response_retracted",
                "response_id": RESPONSE_ID,
                "reason": "generation_discarded",
            }
        )

        live_events = _notification_events(notifications)
        live_retractions = [event for event in live_events if event.get("type") == "fragments_retracted"]
        assert len(live_retractions) == 2
        assert live_retractions[0]["response_id"] == RESPONSE_ID
        assert set(live_retractions[0]["fragment_ids"]) == original_fragment_ids
        assert other_fragment["fragment_id"] not in live_retractions[0]["fragment_ids"]
        assert live_retractions[1]["response_id"] == RESPONSE_ID
        assert set(live_retractions[1]["fragment_ids"]) == replacement_fragment_ids
        assert original_fragment_ids.isdisjoint(live_retractions[1]["fragment_ids"])
        assert other_fragment["fragment_id"] not in live_retractions[1]["fragment_ids"]
        assert first_retraction["fragment_ids"] == live_retractions[0]["fragment_ids"]
        assert second_retraction["fragment_ids"] == live_retractions[1]["fragment_ids"]
        assert _visible_content(live_events) == "retained content"

        persisted_events = [row.event for row in await _load_stream_rows(concurrent_session_factory, work_id)]
        persisted_retractions = [event for event in persisted_events if event.get("type") == "fragments_retracted"]
        assert len(persisted_retractions) == 2
        assert persisted_retractions[0]["response_id"] == RESPONSE_ID
        assert set(persisted_retractions[0]["fragment_ids"]) == original_fragment_ids
        assert other_fragment["fragment_id"] not in persisted_retractions[0]["fragment_ids"]
        assert persisted_retractions[1]["response_id"] == RESPONSE_ID
        assert set(persisted_retractions[1]["fragment_ids"]) == replacement_fragment_ids
        assert original_fragment_ids.isdisjoint(persisted_retractions[1]["fragment_ids"])
        assert other_fragment["fragment_id"] not in persisted_retractions[1]["fragment_ids"]
        assert _visible_content(persisted_events) == "retained content"
        assert any(event.get("fragment_id") == other_fragment["fragment_id"] and event.get("response_id") == other_response_id for event in persisted_events)
    finally:
        await writer.close(abort=True)
