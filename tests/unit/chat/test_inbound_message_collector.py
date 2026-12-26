import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from app.core.message_platforms import inbound_collector as inbound_collector_module
from app.core.message_platforms.inbound_collector import InboundMessageCollector

_TEST_WAIT_TIMEOUT = 30.0


class _ControlledClock:
    def __init__(self) -> None:
        self._now = 0.0
        self._sleep_started: asyncio.Queue[None] = asyncio.Queue()
        self._sleepers: list[tuple[float, asyncio.Future[None]]] = []

    def _monotonic(self) -> float:
        return self._now

    async def _sleep(self, delay: float) -> None:
        if delay <= 0:
            await asyncio.sleep(0)
            return

        future = asyncio.get_running_loop().create_future()
        sleeper = (self._now + delay, future)
        self._sleepers.append(sleeper)
        await self._sleep_started.put(None)
        try:
            await future
        finally:
            self._sleepers.remove(sleeper)

    async def _wait_for_sleep(self) -> None:
        await self._sleep_started.get()

    def _advance(self, seconds: float) -> None:
        self._now += seconds
        for deadline, future in tuple(self._sleepers):
            if deadline <= self._now and not future.done():
                future.set_result(None)


async def _wait_for_timer(clock: _ControlledClock) -> None:
    await asyncio.wait_for(clock._wait_for_sleep(), timeout=_TEST_WAIT_TIMEOUT)


@pytest.fixture
def _controlled_clock(monkeypatch: pytest.MonkeyPatch) -> _ControlledClock:
    clock = _ControlledClock()
    collector_asyncio = SimpleNamespace(**vars(asyncio))
    collector_asyncio.sleep = clock._sleep
    monkeypatch.setattr(inbound_collector_module, "asyncio", collector_asyncio)
    monkeypatch.setattr(
        inbound_collector_module,
        "time",
        SimpleNamespace(monotonic=clock._monotonic),
    )
    return clock


@dataclass
class CollectedMessage:
    session_id: str
    texts: list[str] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)


def merge_message(left: CollectedMessage, right: CollectedMessage) -> CollectedMessage:
    return CollectedMessage(
        session_id=left.session_id,
        texts=[*left.texts, *right.texts],
        attachments=[*left.attachments, *right.attachments],
    )


@pytest.mark.asyncio
async def test_collector_merges_messages_arriving_within_quiet_period(
    _controlled_clock: _ControlledClock,
):
    dispatched: list[CollectedMessage] = []
    event = asyncio.Event()

    async def dispatch(message: CollectedMessage) -> None:
        dispatched.append(message)
        event.set()

    collector = InboundMessageCollector(
        quiet_period_seconds=5,
        max_wait_seconds=60,
        merge=merge_message,
        dispatch=dispatch,
    )

    try:
        await collector.add("session-1", CollectedMessage(session_id="session-1", texts=["text"]))
        await _wait_for_timer(_controlled_clock)
        _controlled_clock._advance(2)
        await collector.add("session-1", CollectedMessage(session_id="session-1", attachments=["image.jpg"]))
        await _wait_for_timer(_controlled_clock)
        _controlled_clock._advance(5)
        await asyncio.wait_for(event.wait(), timeout=_TEST_WAIT_TIMEOUT)
    finally:
        await collector.close()

    assert dispatched == [
        CollectedMessage(
            session_id="session-1",
            texts=["text"],
            attachments=["image.jpg"],
        )
    ]


@pytest.mark.asyncio
async def test_collector_dispatches_at_max_wait_during_continuous_input(
    _controlled_clock: _ControlledClock,
):
    dispatched: list[CollectedMessage] = []
    event = asyncio.Event()

    async def dispatch(message: CollectedMessage) -> None:
        dispatched.append(message)
        event.set()

    collector = InboundMessageCollector(
        quiet_period_seconds=5,
        max_wait_seconds=12,
        merge=merge_message,
        dispatch=dispatch,
    )

    try:
        await collector.add("session-1", CollectedMessage(session_id="session-1", texts=["one"]))
        await _wait_for_timer(_controlled_clock)
        _controlled_clock._advance(4)
        await collector.add("session-1", CollectedMessage(session_id="session-1", texts=["two"]))
        await _wait_for_timer(_controlled_clock)
        _controlled_clock._advance(4)
        await collector.add("session-1", CollectedMessage(session_id="session-1", texts=["three"]))
        await _wait_for_timer(_controlled_clock)
        _controlled_clock._advance(3)
        await collector.add("session-1", CollectedMessage(session_id="session-1", texts=["four"]))
        await _wait_for_timer(_controlled_clock)
        _controlled_clock._advance(1)
        await asyncio.wait_for(event.wait(), timeout=_TEST_WAIT_TIMEOUT)
        assert dispatched == [
            CollectedMessage(
                session_id="session-1",
                texts=["one", "two", "three", "four"],
            )
        ]
        event.clear()
        _controlled_clock._advance(1)
        await collector.add("session-1", CollectedMessage(session_id="session-1", texts=["late"]))
        await _wait_for_timer(_controlled_clock)
        _controlled_clock._advance(5)
        await asyncio.wait_for(event.wait(), timeout=_TEST_WAIT_TIMEOUT)
    finally:
        await collector.close()

    assert dispatched == [
        CollectedMessage(
            session_id="session-1",
            texts=["one", "two", "three", "four"],
        ),
        CollectedMessage(session_id="session-1", texts=["late"]),
    ]


@pytest.mark.asyncio
async def test_collector_keeps_sessions_isolated():
    dispatched: list[CollectedMessage] = []

    async def dispatch(message: CollectedMessage) -> None:
        dispatched.append(message)

    collector = InboundMessageCollector(
        quiet_period_seconds=1,
        max_wait_seconds=2,
        merge=merge_message,
        dispatch=dispatch,
    )

    try:
        await collector.add("session-1", CollectedMessage(session_id="session-1", texts=["one"]))
        await collector.add("session-2", CollectedMessage(session_id="session-2", texts=["two"]))
    finally:
        await collector.close()

    assert sorted(dispatched, key=lambda item: item.session_id) == [
        CollectedMessage(session_id="session-1", texts=["one"]),
        CollectedMessage(session_id="session-2", texts=["two"]),
    ]


@pytest.mark.asyncio
async def test_collector_dispatches_unmerged_messages_in_session_order():
    dispatch_order: list[str] = []
    a1_started = asyncio.Event()
    a2_started = asyncio.Event()
    b_completed = asyncio.Event()
    release_a1 = asyncio.Event()

    async def dispatch(message: CollectedMessage) -> None:
        text = message.texts[0]
        dispatch_order.append(text)
        if text == "A1":
            a1_started.set()
            await release_a1.wait()
        elif text == "A2":
            a2_started.set()
        elif text == "B":
            b_completed.set()

    collector = InboundMessageCollector(
        quiet_period_seconds=0,
        max_wait_seconds=2,
        merge=merge_message,
        dispatch=dispatch,
    )

    try:
        await collector.add("session-a", CollectedMessage(session_id="session-a", texts=["A1"]))
        await asyncio.wait_for(a1_started.wait(), timeout=_TEST_WAIT_TIMEOUT)
        await collector.add("session-a", CollectedMessage(session_id="session-a", texts=["A2"]))
        await collector.add("session-b", CollectedMessage(session_id="session-b", texts=["B"]))

        await asyncio.wait_for(b_completed.wait(), timeout=_TEST_WAIT_TIMEOUT)
        assert not a2_started.is_set()
    finally:
        release_a1.set()
        await collector.close()

    assert dispatch_order.count("A1") == 1
    assert dispatch_order.count("A2") == 1
    assert dispatch_order.index("A1") < dispatch_order.index("A2")


@pytest.mark.asyncio
async def test_collector_close_flushes_pending_messages():
    dispatched: list[CollectedMessage] = []

    async def dispatch(message: CollectedMessage) -> None:
        dispatched.append(message)

    collector = InboundMessageCollector(
        quiet_period_seconds=10,
        max_wait_seconds=20,
        merge=merge_message,
        dispatch=dispatch,
    )

    try:
        await collector.add("session-1", CollectedMessage(session_id="session-1", texts=["pending"]))
    finally:
        await collector.close()

    assert dispatched == [CollectedMessage(session_id="session-1", texts=["pending"])]
