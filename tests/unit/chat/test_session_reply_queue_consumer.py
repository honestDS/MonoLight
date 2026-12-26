import asyncio
from types import SimpleNamespace

import pytest

from app.core.constants import SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY
from app.core.exceptions import LLMRequestRejectedException
from app.core.session_reply_queue import consumer as consumer_module
from app.core.session_reply_queue import executor_audit as executor_audit_module
from app.core.utils.llm_request_policy import build_upstream_rejection, serialize_llm_json_request
from app.models.session_reply_work_item import SessionReplyWorkType


@pytest.mark.asyncio
async def test_consumer_recovery_runs_full_failure_flow_for_exhausted_claims(monkeypatch):
    consumer = consumer_module.SessionReplyConsumer()
    failure_calls = []

    class FakeSession:
        pass

    class SessionContext:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def recover_expired(db):
        return 1, [
            (
                7,
                "lost-worker",
                "Maximum retry attempts reached after worker interruption",
            )
        ]

    async def reconcile_children(db):
        return 0

    async def fail_work(work_id: int, worker_id: str, error: str) -> None:
        failure_calls.append((work_id, worker_id, error))

    async def mark_unknown(work_id: int, worker_id: str, error: str) -> None:
        return None

    monkeypatch.setattr(consumer_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "recover_expired", recover_expired)
    monkeypatch.setattr(consumer_module, "reconcile_child_work", reconcile_children)
    monkeypatch.setattr(consumer_module, "mark_work_audit_execution_unknown", mark_unknown)
    monkeypatch.setattr(consumer_module, "fail_session_reply_work", fail_work)

    await consumer._recover_expired()

    assert failure_calls == [
        (
            7,
            "lost-worker",
            "Maximum retry attempts reached after worker interruption",
        )
    ]


@pytest.mark.asyncio
async def test_consumer_marks_confirmed_execution_unknown_and_does_not_retry(monkeypatch):
    consumer = consumer_module.SessionReplyConsumer()
    unknown_calls = []
    failure_calls = []
    retry_calls = []

    class FakeSession:
        pass

    class SessionContext:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def execute_work(work_id: int, worker_id: str) -> None:
        raise RuntimeError("tool execution interrupted")

    async def get_work(db, work_id: int):
        return SimpleNamespace(
            work_type=SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
            subagent_id=None,
            uid="user-1",
            session_id="session-1",
            profile_id=1,
            execution_state={},
        )

    async def has_events(db, *, work_id: int) -> bool:
        return False

    async def mark_unknown(work_id: int, worker_id: str, error: str) -> None:
        unknown_calls.append((work_id, worker_id, error))

    async def fail_work(work_id: int, worker_id: str, error: str, *, user_error: str | None = None) -> None:
        assert user_error is None
        failure_calls.append((work_id, worker_id, error))

    async def release_for_retry(*args, **kwargs) -> None:
        retry_calls.append((args, kwargs))

    monkeypatch.setattr(consumer_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(consumer_module, "execute_session_reply_work", execute_work)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "get", get_work)
    monkeypatch.setattr(consumer_module.session_reply_stream_event_crud, "has_events", has_events)
    monkeypatch.setattr(consumer_module, "mark_work_audit_execution_unknown", mark_unknown)
    monkeypatch.setattr(consumer_module, "fail_session_reply_work", fail_work)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "release_for_retry", release_for_retry)

    await consumer._run_claimed(work_id=7, worker_id="worker-1", attempt_count=1, max_attempts=3)

    assert len(unknown_calls) == 1
    assert unknown_calls[0][:2] == (7, "worker-1")
    assert len(failure_calls) == 1
    assert retry_calls == []


@pytest.mark.asyncio
async def test_consumer_marks_confirmed_execution_unknown_when_cancelled(monkeypatch):
    consumer = consumer_module.SessionReplyConsumer()
    unknown_calls = []
    work = SimpleNamespace(
        work_type=SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
        subagent_id=None,
        uid="user-1",
        session_id="session-1",
        profile_id=1,
        execution_state={},
    )

    class FakeSession:
        pass

    class SessionContext:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def execute_work(work_id: int, worker_id: str) -> None:
        raise asyncio.CancelledError

    async def get_work(db, work_id: int):
        return work

    async def mark_unknown(work_id: int, worker_id: str, error: str) -> None:
        unknown_calls.append((work_id, worker_id, error))

    monkeypatch.setattr(consumer_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "get", get_work)
    monkeypatch.setattr(consumer_module, "execute_session_reply_work", execute_work)
    monkeypatch.setattr(consumer_module, "mark_work_audit_execution_unknown", mark_unknown)

    with pytest.raises(asyncio.CancelledError):
        await consumer._run_claimed(work_id=7, worker_id="worker-1", attempt_count=1, max_attempts=3)

    assert len(unknown_calls) == 1
    assert unknown_calls[0][:2] == (7, "worker-1")


@pytest.mark.asyncio
async def test_consumer_marks_foreground_audit_execution_unknown_and_does_not_retry(monkeypatch):
    consumer = consumer_module.SessionReplyConsumer()
    unknown_calls = []
    failure_calls = []
    retry_calls = []
    work = SimpleNamespace(
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        subagent_id=None,
        uid="user-1",
        session_id="session-1",
        profile_id=1,
        execution_state={
            "active_audit_execution": {
                "audit_record_id": 42,
                "claim_token": "claim-token",
            }
        },
    )

    async def execute_work(work_id: int, worker_id: str) -> None:
        raise RuntimeError("foreground tool execution interrupted")

    async def get_work(db, work_id: int):
        return work

    async def has_events(db, *, work_id: int) -> bool:
        return False

    async def mark_unknown(work_id: int, worker_id: str, error: str) -> None:
        unknown_calls.append((work_id, worker_id, error))

    async def fail_work(work_id: int, worker_id: str, error: str, *, user_error: str | None = None) -> None:
        assert user_error is None
        failure_calls.append((work_id, worker_id, error))

    async def release_for_retry(*args, **kwargs) -> None:
        retry_calls.append((args, kwargs))

    monkeypatch.setattr(consumer_module, "execute_session_reply_work", execute_work)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "get", get_work)
    monkeypatch.setattr(consumer_module.session_reply_stream_event_crud, "has_events", has_events)
    monkeypatch.setattr(consumer_module, "mark_work_audit_execution_unknown", mark_unknown)
    monkeypatch.setattr(consumer_module, "fail_session_reply_work", fail_work)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "release_for_retry", release_for_retry)

    await consumer._run_claimed(work_id=7, worker_id="worker-1", attempt_count=1, max_attempts=5)

    assert unknown_calls[0][:2] == (7, "worker-1")
    assert len(failure_calls) == 1
    assert retry_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "work_type",
    [SessionReplyWorkType.BACKGROUND_TASK_RESUME, SessionReplyWorkType.AGENT_WORK],
)
async def test_consumer_does_not_retry_background_or_scheduled_audit_exception(monkeypatch, work_type):
    """后台和定时回复的活动审计异常不得释放为自动重试。"""
    consumer = consumer_module.SessionReplyConsumer()
    unknown_calls = []
    failure_calls = []
    retry_calls = []
    work = SimpleNamespace(
        work_type=work_type,
        subagent_id=None,
        uid="user-1",
        session_id="session-1",
        profile_id=1,
        execution_state={
            SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY: {
                "audit_record_id": 42,
                "claim_token": "claim-token",
            }
        },
    )

    class FakeSession:
        pass

    class SessionContext:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def execute_work(work_id: int, worker_id: str) -> None:
        raise RuntimeError("audited tool interrupted")

    async def get_work(db, work_id: int):
        return work

    async def has_events(db, *, work_id: int) -> bool:
        return False

    async def mark_unknown(work_id: int, worker_id: str, error: str) -> None:
        unknown_calls.append((work_id, worker_id, error))

    async def fail_work(work_id: int, worker_id: str, error: str, *, user_error: str | None = None) -> None:
        assert user_error is None
        failure_calls.append((work_id, worker_id, error))

    async def release_for_retry(*args, **kwargs) -> None:
        retry_calls.append((args, kwargs))

    monkeypatch.setattr(consumer_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(consumer_module, "execute_session_reply_work", execute_work)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "get", get_work)
    monkeypatch.setattr(consumer_module.session_reply_stream_event_crud, "has_events", has_events)
    monkeypatch.setattr(consumer_module, "mark_work_audit_execution_unknown", mark_unknown)
    monkeypatch.setattr(consumer_module, "fail_session_reply_work", fail_work)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "release_for_retry", release_for_retry)

    await consumer._run_claimed(work_id=7, worker_id="worker-1", attempt_count=1, max_attempts=5)

    assert unknown_calls[0][:2] == (7, "worker-1")
    assert len(failure_calls) == 1
    assert retry_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "work_type",
    [SessionReplyWorkType.BACKGROUND_TASK_RESUME, SessionReplyWorkType.AGENT_WORK],
)
async def test_consumer_marks_background_or_scheduled_audit_unknown_when_cancelled(monkeypatch, work_type):
    """后台和定时回复取消时必须标记活动审计结果未知。"""
    consumer = consumer_module.SessionReplyConsumer()
    unknown_calls = []
    work = SimpleNamespace(
        work_type=work_type,
        subagent_id=None,
        uid="user-1",
        session_id="session-1",
        profile_id=1,
        execution_state={
            SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY: {
                "audit_record_id": 42,
                "claim_token": "claim-token",
            }
        },
    )

    class FakeSession:
        async def commit(self) -> None:
            return None

    class SessionContext:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def execute_work(work_id: int, worker_id: str) -> None:
        raise asyncio.CancelledError

    async def get_work(db, work_id: int):
        return work

    async def list_background_tasks(db, audit_record_id: int):
        return []

    async def list_active_audit_execution_record_ids(*args, **kwargs):
        return set()

    async def mark_execution_unknown(db, *, commit: bool, **kwargs) -> bool:
        assert commit is True
        unknown_calls.append(kwargs)
        return True

    async def finish_execution_round_if_complete(db, *, commit: bool, **kwargs) -> None:
        assert commit is True
        return None

    async def update_confirmation_tool_results(db, **kwargs) -> int:
        return 0

    async def update_confirmation(db, *, audit_record_id: int, commit: bool) -> None:
        assert commit is True
        unknown_calls.append({"confirmation_audit_record_id": audit_record_id})

    monkeypatch.setattr(consumer_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(executor_audit_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(consumer_module, "execute_session_reply_work", execute_work)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "get", get_work)
    monkeypatch.setattr(executor_audit_module.background_task_crud, "list_by_audit_record", list_background_tasks)
    monkeypatch.setattr(
        executor_audit_module.terminal_session_crud,
        "list_active_audit_execution_record_ids",
        list_active_audit_execution_record_ids,
    )
    monkeypatch.setattr(executor_audit_module.audit_crud, "finish_execution_round_if_complete", finish_execution_round_if_complete)
    monkeypatch.setattr(executor_audit_module.audit_crud, "mark_execution_unknown", mark_execution_unknown)
    monkeypatch.setattr(executor_audit_module, "_update_confirmation_tool_results", update_confirmation_tool_results)
    monkeypatch.setattr(executor_audit_module, "update_confirmation_message_status", update_confirmation)

    with pytest.raises(asyncio.CancelledError):
        await consumer._run_claimed(work_id=7, worker_id="worker-1", attempt_count=1, max_attempts=3)

    assert unknown_calls[0]["audit_record_id"] == 42
    assert unknown_calls[0]["claim_token"] == "claim-token"


@pytest.mark.asyncio
async def test_consumer_marks_foreground_audit_execution_unknown_when_cancelled(monkeypatch):
    consumer = consumer_module.SessionReplyConsumer()
    unknown_calls = []
    work = SimpleNamespace(
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        subagent_id=None,
        uid="user-1",
        session_id="session-1",
        profile_id=1,
        execution_state={
            "active_audit_execution": {
                "audit_record_id": 42,
                "claim_token": "claim-token",
            }
        },
    )

    class FakeSession:
        async def commit(self) -> None:
            return None

    class SessionContext:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    async def execute_work(work_id: int, worker_id: str) -> None:
        raise asyncio.CancelledError

    async def get_work(db, work_id: int):
        return work

    async def list_background_tasks(db, audit_record_id: int):
        return []

    async def list_active_audit_execution_record_ids(*args, **kwargs):
        return set()

    async def mark_execution_unknown(db, *, commit: bool, **kwargs) -> bool:
        assert commit is True
        unknown_calls.append(kwargs)
        return True

    async def finish_execution_round_if_complete(db, *, commit: bool, **kwargs) -> None:
        assert commit is True
        return None

    async def update_confirmation_tool_results(db, **kwargs) -> int:
        return 0

    async def update_confirmation(db, *, audit_record_id: int, commit: bool) -> None:
        assert commit is True
        unknown_calls.append({"confirmation_audit_record_id": audit_record_id})

    monkeypatch.setattr(consumer_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(executor_audit_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(consumer_module, "execute_session_reply_work", execute_work)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "get", get_work)
    monkeypatch.setattr(executor_audit_module.background_task_crud, "list_by_audit_record", list_background_tasks)
    monkeypatch.setattr(
        executor_audit_module.terminal_session_crud,
        "list_active_audit_execution_record_ids",
        list_active_audit_execution_record_ids,
    )
    monkeypatch.setattr(executor_audit_module.audit_crud, "finish_execution_round_if_complete", finish_execution_round_if_complete)
    monkeypatch.setattr(executor_audit_module.audit_crud, "mark_execution_unknown", mark_execution_unknown)
    monkeypatch.setattr(executor_audit_module, "_update_confirmation_tool_results", update_confirmation_tool_results)
    monkeypatch.setattr(executor_audit_module, "update_confirmation_message_status", update_confirmation)

    with pytest.raises(asyncio.CancelledError):
        await consumer._run_claimed(work_id=7, worker_id="worker-1", attempt_count=1, max_attempts=3)

    assert unknown_calls[0]["audit_record_id"] == 42
    assert unknown_calls[0]["claim_token"] == "claim-token"


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["local", "upstream"])
@pytest.mark.parametrize(
    "work_type",
    [
        SessionReplyWorkType.FOREGROUND_REPLY,
        SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
        SessionReplyWorkType.BACKGROUND_TASK_RESUME,
        SessionReplyWorkType.AGENT_WORK,
    ],
)
async def test_consumer_delivers_request_rejection_for_active_audit_work(monkeypatch, source, work_type):
    consumer = consumer_module.SessionReplyConsumer()
    unknown_calls = []
    failure_calls = []
    retry_calls = []
    raw_html = "<html><body>private upstream rejection body</body></html>"
    work = SimpleNamespace(
        work_type=work_type,
        subagent_id=None,
        uid="user-1",
        session_id="session-1",
        profile_id=1,
        execution_state={
            SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY: {
                "audit_record_id": 42,
                "claim_token": "claim-token",
            }
        },
    )

    class FakeSession:
        pass

    class SessionContext:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    if source == "local":
        with pytest.raises(LLMRequestRejectedException) as exc_info:
            serialize_llm_json_request({"content": "request body"}, max_size_bytes=0)
        rejection = exc_info.value
    else:
        rejection = build_upstream_rejection(status=413, detail=raw_html)
        assert rejection is not None

    async def execute_work(work_id: int, worker_id: str) -> None:
        raise rejection

    async def get_work(db, work_id: int):
        return work

    async def has_events(db, *, work_id: int) -> bool:
        return False

    async def mark_unknown(work_id: int, worker_id: str, error: str) -> None:
        unknown_calls.append((work_id, worker_id, error))

    async def fail_work(work_id: int, worker_id: str, error: str, *, user_error: str | None = None) -> None:
        failure_calls.append(
            {
                "work_id": work_id,
                "worker_id": worker_id,
                "error": error,
                "user_error": user_error,
            }
        )

    async def release_for_retry(*args, **kwargs) -> None:
        retry_calls.append((args, kwargs))

    monkeypatch.setattr(consumer_module, "AsyncSessionLocal", SessionContext)
    monkeypatch.setattr(consumer_module, "execute_session_reply_work", execute_work)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "get", get_work)
    monkeypatch.setattr(consumer_module.session_reply_stream_event_crud, "has_events", has_events)
    monkeypatch.setattr(consumer_module, "mark_work_audit_execution_unknown", mark_unknown)
    monkeypatch.setattr(consumer_module, "fail_session_reply_work", fail_work)
    monkeypatch.setattr(consumer_module.session_reply_work_item_crud, "release_for_retry", release_for_retry)

    await consumer._run_claimed(work_id=7, worker_id="worker-1", attempt_count=1, max_attempts=5)

    assert len(unknown_calls) == 1
    assert unknown_calls[0][:2] == (7, "worker-1")
    assert len(failure_calls) == 1
    user_error = failure_calls[0]["user_error"]
    assert user_error == rejection.render_message()
    assert raw_html not in user_error
    if source == "local":
        assert "本地拦截" in user_error
        assert "本次调用未发送" in user_error
    else:
        assert "413" in user_error
        assert "全局请求大小上限" in user_error
    assert retry_calls == []
