from __future__ import annotations

import asyncio
from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio

import app.adapters.weixin_openclaw.adapter as adapter_module
from app.adapters.weixin_openclaw.adapter import WeixinOpenClawAdapter
from app.adapters.weixin_openclaw.config import WeixinOpenClawConfig
from app.core.utils.reply_activity import ReplyPhase


@pytest_asyncio.fixture
async def typing_adapter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapter_module, "_TYPING_REFRESH_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr(adapter_module, "_TYPING_REFRESH_TIMEOUT_SECONDS", 0.5)

    state = SimpleNamespace(
        getconfig_requests=[],
        sendtyping_attempts=[],
        sent_payloads=[],
        queues=defaultdict(asyncio.Queue),
        after_stop_queues=defaultdict(asyncio.Queue),
        tracked_users=set(),
        tracked_queues=defaultdict(asyncio.Queue),
        stop_seen=set(),
        block_next_getconfig=False,
        getconfig_blocked=asyncio.Event(),
        getconfig_gate=asyncio.Event(),
        failure_status=None,
        failure_mode=None,
        failure_remaining=0,
        failure_gate=asyncio.Event(),
    )
    adapter = WeixinOpenClawAdapter(WeixinOpenClawConfig(token="test-token", account_id="test-bot"))

    async def _getconfig(payload: dict[str, Any] | None) -> dict[str, Any]:
        state.getconfig_requests.append(dict(payload or {}))
        if state.block_next_getconfig:
            state.block_next_getconfig = False
            state.getconfig_blocked.set()
            await state.getconfig_gate.wait()
        return {"typing_ticket": "typing-ticket"}

    async def _fail_request() -> None:
        state.failure_remaining -= 1
        if state.failure_mode == "exception":
            raise RuntimeError("typing request failed")
        await state.failure_gate.wait()

    async def request_json(
        method: str,
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        token_required: bool = True,
        timeout_ms: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        del method, params, token_required, timeout_ms, headers
        if endpoint == "ilink/bot/getconfig":
            return await _getconfig(payload)
        if endpoint != "ilink/bot/sendtyping":
            raise AssertionError(f"unexpected endpoint: {endpoint}")

        item = dict(payload or {})
        state.sendtyping_attempts.append(item)
        should_fail = state.failure_remaining > 0 and item.get("status") == state.failure_status
        if should_fail:
            await _fail_request()

        user_id = item["ilink_user_id"]
        status = item["status"]
        if status == 2:
            state.stop_seen.add(user_id)
        state.sent_payloads.append(item)
        await state.queues[user_id].put(item)
        if status == 1 and user_id in state.stop_seen:
            await state.after_stop_queues[user_id].put(item)
        if status == 1 and user_id in state.tracked_users:
            await state.tracked_queues[user_id].put(item)
        return {}

    monkeypatch.setattr(adapter, "request_json", request_json)
    try:
        yield adapter, state
    finally:
        await adapter.close()


async def _reply_activity(adapter: WeixinOpenClawAdapter, user_id: str, phase: ReplyPhase) -> bool:
    return await adapter.send_session_event(
        "uid",
        f"weixin-openclaw:{user_id}",
        {"type": "reply_activity", "phase": phase.value},
        message_platform_user_id=user_id,
    )


async def _next_status(queue: asyncio.Queue, status: int, timeout: float = 10) -> dict[str, Any]:
    while True:
        payload = await asyncio.wait_for(queue.get(), timeout)
        if payload["status"] == status:
            return payload


def _drain(queue: asyncio.Queue) -> None:
    while not queue.empty():
        queue.get_nowait()


def _statuses(state: SimpleNamespace, user_id: str) -> list[int]:
    return [payload["status"] for payload in state.sent_payloads if payload["ilink_user_id"] == user_id]


@pytest.mark.asyncio
async def test_thinking_starts_and_renews_once_then_completed_stops(typing_adapter):
    adapter, state = typing_adapter
    user_id = "user-a"
    adapter.context_tokens[user_id] = "context-a"
    queue = state.queues[user_id]

    await _reply_activity(adapter, user_id, ReplyPhase.THINKING)
    first = await _next_status(queue, 1)
    assert first == {
        "ilink_user_id": user_id,
        "typing_ticket": "typing-ticket",
        "status": 1,
        "base_info": {"channel_version": adapter.config.channel_version},
    }
    assert state.getconfig_requests[0] == {
        "ilink_user_id": user_id,
        "context_token": "context-a",
        "base_info": {"channel_version": adapter.config.channel_version},
    }

    task = adapter._typing_tasks[user_id]
    await _next_status(queue, 1)
    await _next_status(queue, 1)
    await _reply_activity(adapter, user_id, ReplyPhase.THINKING)
    assert adapter._typing_tasks[user_id] is task
    await _next_status(queue, 1)

    await _reply_activity(adapter, user_id, ReplyPhase.COMPLETED)
    stop = await _next_status(queue, 2)
    assert stop["status"] == 2
    assert state.sent_payloads[-1] == stop
    assert _statuses(state, user_id).count(2) == 1
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(state.after_stop_queues[user_id].get(), 0.3)


@pytest.mark.asyncio
async def test_users_renew_independently_and_close_clears_without_stop(typing_adapter):
    adapter, state = typing_adapter
    user_a = "user-a"
    user_b = "user-b"
    adapter.context_tokens[user_a] = "context-a"
    adapter.context_tokens[user_b] = "context-b"

    await _reply_activity(adapter, user_a, ReplyPhase.THINKING)
    await _reply_activity(adapter, user_b, ReplyPhase.THINKING)
    await _next_status(state.queues[user_a], 1)
    await _next_status(state.queues[user_b], 1)

    await _reply_activity(adapter, user_a, ReplyPhase.COMPLETED)
    await _next_status(state.queues[user_a], 2)
    state.tracked_users.add(user_b)
    await asyncio.wait_for(state.tracked_queues[user_b].get(), 10)
    assert not any(payload["status"] == 2 and payload["ilink_user_id"] == user_b for payload in state.sent_payloads)

    await adapter.close()
    assert adapter._typing_tasks == {}
    assert adapter._typing_locks == {}
    assert _statuses(state, user_a).count(2) == 1
    assert _statuses(state, user_b).count(2) == 0


@pytest.mark.asyncio
async def test_cancel_typing_only_clears_the_user_renewal(typing_adapter):
    adapter, state = typing_adapter
    user_id = "user-a"
    adapter.context_tokens[user_id] = "context-a"
    queue = state.queues[user_id]

    await _reply_activity(adapter, user_id, ReplyPhase.THINKING)
    await _next_status(queue, 1)
    await adapter.cancel_typing(user_id)
    _drain(queue)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(queue.get(), 0.3)
    assert _statuses(state, user_id).count(2) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure_mode", "expected_exception"),
    [("exception", RuntimeError), ("timeout", asyncio.TimeoutError)],
)
async def test_initial_typing_failure_allows_a_later_renewal_cycle(
    typing_adapter,
    failure_mode: str,
    expected_exception: type[BaseException],
):
    adapter, state = typing_adapter
    user_id = "user-a"
    adapter.context_tokens[user_id] = "context-a"
    state.failure_mode = failure_mode
    state.failure_status = 1
    state.failure_remaining = 1

    with pytest.raises(expected_exception):
        await _reply_activity(adapter, user_id, ReplyPhase.THINKING)

    payload = await _next_status(state.queues[user_id], 1)
    assert payload["status"] == 1
    assert len(state.sendtyping_attempts) >= 2
    assert _statuses(state, user_id) == [1]
    await adapter.cancel_typing(user_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_mode",
    ["exception", "timeout"],
)
async def test_periodic_typing_failure_does_not_block_the_next_cycle(typing_adapter, failure_mode: str):
    adapter, state = typing_adapter
    user_id = "user-a"
    adapter.context_tokens[user_id] = "context-a"
    queue = state.queues[user_id]

    await _reply_activity(adapter, user_id, ReplyPhase.THINKING)
    await _next_status(queue, 1)
    state.failure_mode = failure_mode
    state.failure_status = 1
    state.failure_remaining = 1

    payload = await _next_status(queue, 1)
    assert payload["status"] == 1
    assert len(state.sendtyping_attempts) >= 3
    assert _statuses(state, user_id)[-1] == 1
    await adapter.cancel_typing(user_id)


@pytest.mark.asyncio
async def test_completed_cancels_a_renewal_blocked_in_getconfig(typing_adapter):
    adapter, state = typing_adapter
    user_id = "user-a"
    adapter.context_tokens[user_id] = "context-a"
    queue = state.queues[user_id]

    await _reply_activity(adapter, user_id, ReplyPhase.THINKING)
    await _next_status(queue, 1)
    state.block_next_getconfig = True
    await asyncio.wait_for(state.getconfig_blocked.wait(), 10)

    await _reply_activity(adapter, user_id, ReplyPhase.COMPLETED)
    await _next_status(queue, 2)
    assert _statuses(state, user_id) == [1, 2]

    state.getconfig_gate.set()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(state.after_stop_queues[user_id].get(), 0.3)


@pytest.mark.asyncio
async def test_stop_failure_cancels_renewal_and_close_does_not_send_stop(typing_adapter):
    adapter, state = typing_adapter
    user_id = "user-a"
    adapter.context_tokens[user_id] = "context-a"
    queue = state.queues[user_id]

    await _reply_activity(adapter, user_id, ReplyPhase.THINKING)
    await _next_status(queue, 1)
    state.failure_mode = "exception"
    state.failure_status = 2
    state.failure_remaining = 1

    with pytest.raises(RuntimeError):
        await _reply_activity(adapter, user_id, ReplyPhase.COMPLETED)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(queue.get(), 0.3)

    attempt_count = len(state.sendtyping_attempts)
    await adapter.close()
    assert len(state.sendtyping_attempts) == attempt_count
    assert [payload["status"] for payload in state.sendtyping_attempts] == [1, 2]
    assert _statuses(state, user_id) == [1]


@pytest.mark.asyncio
async def test_thinking_without_context_token_does_not_create_network_or_task(typing_adapter):
    adapter, state = typing_adapter
    user_id = "user-without-context"

    await _reply_activity(adapter, user_id, ReplyPhase.THINKING)

    assert state.getconfig_requests == []
    assert state.sendtyping_attempts == []
    assert state.sent_payloads == []
    assert user_id not in adapter._typing_tasks
    assert user_id not in adapter._typing_locks
