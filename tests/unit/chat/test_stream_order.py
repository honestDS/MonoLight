from app.core.session_reply_queue import stream_order as stream_order_module
from app.core.session_reply_queue.stream_order import StreamEventOrder


def _event(
    event_type: str,
    sequence_no: int | None,
    execution_id: str,
    *,
    event_id: str | None = None,
    **payload: object,
) -> dict[str, object]:
    event: dict[str, object] = {
        "type": event_type,
        "execution_id": execution_id,
    }
    if sequence_no is not None:
        event["event_sequence_no"] = sequence_no
    if event_id is not None:
        event["event_id"] = event_id
    event.update(payload)
    return event


def test_add_delivers_sequential_events_once_across_live_and_database_replays():
    order = StreamEventOrder()
    events = [
        _event("stream_start", 1, "execution-a", event_id="a-1"),
        _event("content", 2, "execution-a", event_id="a-2", content="first"),
        _event("content", 3, "execution-a", event_id="a-3", content="second"),
    ]

    delivered = []
    for event in events:
        delivered.extend(order.add(event))

    assert delivered == events
    assert order.add(dict(events[0])) == []
    assert order.add(dict(events[1])) == []
    assert order.add(dict(events[2]), from_database=True) == []
    assert order.cursor == 3
    assert order.pending == {}
    assert order.needs_recovery is False


def test_add_releases_a_live_gap_in_sequence_order_when_database_fills_it():
    order = StreamEventOrder()
    start = _event("stream_start", 1, "execution-a", event_id="a-1")
    live_event = _event("content", 3, "execution-a", event_id="a-3", content="third")
    database_event = _event("content", 2, "execution-a", event_id="a-2", content="second")

    assert order.add(start) == [start]
    assert order.add(live_event) == []
    assert order.needs_recovery is True

    assert order.add(database_event, from_database=True) == [
        {**database_event, "persisted": True},
        live_event,
    ]
    assert order.cursor == 3
    assert order.pending == {}
    assert order.needs_recovery is False


def test_add_rejects_late_fragments_and_abort_controls_from_closed_execution():
    order = StreamEventOrder()
    execution_a_start = _event("stream_start", 1, "execution-a", event_id="a-1")
    execution_a_content = _event("content", 2, "execution-a", event_id="a-2", content="old")
    execution_b_start = _event("stream_start", 3, "execution-b", event_id="b-3")
    late_fragment = _event("content", 4, "execution-a", event_id="a-4", content="late")
    abort_control = _event(
        "fragments_retracted",
        None,
        "execution-a",
        event_id="a-abort",
        response_id="response-a",
        fragment_ids=["a-2"],
        reason="aborted",
    )
    execution_b_content = _event("content", 4, "execution-b", event_id="b-4", content="current")

    assert order.add(execution_a_start) == [execution_a_start]
    assert order.add(execution_a_content) == [execution_a_content]
    assert order.add(execution_b_start) == [execution_b_start]
    assert order.active_execution_id == "execution-b"
    assert order.add(late_fragment) == []
    assert order.add(abort_control) == []
    assert order.add(execution_b_content) == [execution_b_content]
    assert order.cursor == 4


def test_add_does_not_switch_to_stale_database_or_live_stream_start():
    order = StreamEventOrder(after_sequence_no=9)
    execution_b_start = _event("stream_start", 10, "execution-b", event_id="b-10")
    stale_database_start = _event("stream_start", 1, "execution-a", event_id="a-db-1")
    stale_live_start = _event("stream_start", 1, "execution-a", event_id="a-live-1")
    execution_b_content = _event("content", 11, "execution-b", event_id="b-11", content="current")

    assert order.add(execution_b_start) == [execution_b_start]
    assert order.active_execution_id == "execution-b"
    assert order.add(stale_database_start, from_database=True) == []
    assert order.active_execution_id == "execution-b"
    assert order.add(stale_live_start) == []
    assert order.active_execution_id == "execution-b"
    assert order.add(execution_b_content) == [execution_b_content]
    assert order.cursor == 11


def test_add_switches_execution_when_new_start_reuses_an_already_delivered_sequence():
    order = StreamEventOrder()
    execution_a_start = _event("stream_start", 1, "execution-a", event_id="a-1")
    execution_a_content = [_event("content", sequence_no, "execution-a", event_id=f"a-{sequence_no}", content=str(sequence_no)) for sequence_no in range(2, 6)]
    execution_b_start = _event("stream_start", 3, "execution-b", event_id="b-3")
    execution_b_content = _event("content", 4, "execution-b", event_id="b-4", content="new")

    assert order.add(execution_a_start) == [execution_a_start]
    for event in execution_a_content:
        assert order.add(event) == [event]
    assert order.cursor == 5

    assert order.add(execution_b_start) == [execution_b_start]
    assert order.active_execution_id == "execution-b"
    assert order.cursor == 3
    assert order.add(execution_b_content) == [execution_b_content]
    assert order.cursor == 4


def test_add_overflow_marks_recovery_bounds_live_pending_and_keeps_database_event(monkeypatch):
    monkeypatch.setattr(stream_order_module, "NOTIFICATION_STREAM_QUEUE_BYTES", 128)
    order = StreamEventOrder()

    for sequence_no in range(3, 103):
        assert (
            order.add(
                _event(
                    "content",
                    sequence_no,
                    "execution-a",
                    event_id=f"a-{sequence_no}",
                    content="x" * 512,
                )
            )
            == []
        )
        assert len(order.pending) <= 1

    assert order.needs_recovery is True

    database_event = _event(
        "content",
        1,
        "execution-a",
        event_id="a-db-1",
        content="from database",
    )
    assert order.add(database_event, from_database=True) == [{**database_event, "persisted": True}]
    assert order.cursor == 1
    assert len(order.pending) <= 1
    assert order.needs_recovery is True
