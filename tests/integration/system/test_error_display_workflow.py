import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, HTTPException, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlmodel import select
from starlette.responses import JSONResponse, Response

import app.core.message_platforms.manager as message_platform_manager_module
import app.core.tools.send_file_to_user as send_file_module
import app.handler as handler_module
import app.providers.database as database_provider
from app.adapters.weixin_openclaw.adapter import WeixinOpenClawAdapter
from app.adapters.weixin_openclaw.config import WeixinOpenClawConfig
from app.api.v1 import chat as chat_api
from app.api.v1 import files as files_api
from app.api.v1 import memories as memories_api
from app.api.v1 import system as system_api
from app.core.constants import ERR_FILE_NOT_FOUND, ERR_INTERNAL_SERVER_ERROR
from app.core.exceptions import BaseBusinessException, LLMException
from app.core.i18n import t
from app.core.message_platforms.manager import MessagePlatformPollingManager
from app.core.message_platforms.weixin_openclaw import WeixinOpenClawPlatformHandler
from app.core.security import get_current_user
from app.handler import register_handlers, register_middlewares
from app.models.memory.job import (
    LongTermMemoryMutationJob,
    LongTermMemoryMutationOperation,
    LongTermMemoryMutationStatus,
)
from app.models.memory.store import LongTermMemoryStore
from app.models.message import Message, MessageRole
from app.models.profile import Profile
from app.models.session import ChatSession
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.models.subagent import Subagent, SubagentWork
from app.models.system_log import SystemLog
from app.models.user import User
from app.providers.database import get_db
from app.schemas.message_platform import MessagePlatformSendReceiptHandler

SESSION_ID = "error-display-session"
RAW_ERROR = "provider-private-error"
RAW_REASONING = "private reasoning"
ASSISTANT_TEXT = "ordinary assistant response"
CUSTOM_ERROR = "Request failed.\nPlease retry later."
UPDATED_CUSTOM_ERROR = "The provider is unavailable.\nTry again shortly."
DOWNLOAD_JSON_CONTENT = b'{\n  "code": 500,\n  "message": "provider-private-error",\n  "data": {\n    "error": "provider-private-error"\n  }\n}\n'
SETTINGS_PATH = "/api/v1/system/settings"
HISTORY_PATH = "/api/v1/chat/sessions/history"
WORK_STATUS_PATH = "/api/v1/chat/reply-works/1"
LOGS_PATH = "/api/v1/system/logs"
MEMORY_SETTINGS_PATH = "/api/v1/memories/settings"
_DISCONNECT = object()


class _Socket:
    query_params = {"lang": "en"}

    def __init__(self, app: FastAPI) -> None:
        self.app = app
        self.sent: list[dict[str, Any]] = []
        self.accepted = asyncio.Event()
        self._incoming: asyncio.Queue[Any] = asyncio.Queue()
        self._waiters: list[tuple[Callable[[dict[str, Any]], bool], asyncio.Future[dict[str, Any]]]] = []

    async def accept(self) -> None:
        self.accepted.set()

    async def receive_json(self) -> dict[str, Any]:
        value = await self._incoming.get()
        if value is _DISCONNECT:
            raise WebSocketDisconnect(code=1000)
        return value

    async def send_json(self, event: dict[str, Any]) -> None:
        self.sent.append(dict(event))
        for predicate, future in list(self._waiters):
            if not future.done() and predicate(event):
                future.set_result(event)
                self._waiters.remove((predicate, future))

    async def feed(self, value: Any) -> None:
        await self._incoming.put(value)

    async def disconnect(self) -> None:
        await self.feed(_DISCONNECT)

    async def wait_for(self, predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        for event in self.sent:
            if predicate(event):
                return event
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        waiter = (predicate, future)
        self._waiters.append(waiter)
        try:
            return await asyncio.wait_for(future, timeout=5)
        finally:
            if waiter in self._waiters:
                self._waiters.remove(waiter)


@pytest_asyncio.fixture
async def error_display_runtime(database_factory, monkeypatch: pytest.MonkeyPatch):
    async with database_factory(foreign_keys=True, wal=True, name="error-display-workflow.sqlite3") as factory:
        user = User(uid="owner", username="owner", is_superuser=True)
        async with factory() as db:
            db.add(user)
            await db.commit()

        async with factory() as db:
            db.add(Profile(id=1, uid="owner", name="owner-profile", configs={}))
            await db.commit()

        async with factory() as db:
            db.add(
                ChatSession(
                    session_id=SESSION_ID,
                    uid="owner",
                    profile_id=1,
                    profile_override_id=1,
                    source="ws",
                )
            )
            await db.commit()

        async with factory() as db:
            db.add_all(
                [
                    Message(
                        id=1,
                        session_id=SESSION_ID,
                        uid="owner",
                        profile_id=1,
                        role=MessageRole.ERR,
                        content=RAW_ERROR,
                        reasoning_content=RAW_REASONING,
                        is_processed=True,
                    ),
                    Message(
                        id=2,
                        session_id=SESSION_ID,
                        uid="owner",
                        profile_id=1,
                        role=MessageRole.ASSISTANT,
                        content=ASSISTANT_TEXT,
                        is_processed=True,
                    ),
                ]
            )
            await db.commit()

        async with factory() as db:
            db.add(
                SessionReplyWorkItem(
                    id=1,
                    uid="owner",
                    session_id=SESSION_ID,
                    profile_id=1,
                    sequence_no=1,
                    work_type=SessionReplyWorkType.FOREGROUND_REPLY,
                    source_type=SessionReplySourceType.USER_MESSAGE,
                    source_id="1",
                    dedupe_key="error-display-workflow-work",
                    status=SessionReplyWorkStatus.FAILED,
                    result_message_id=1,
                    error=RAW_ERROR,
                    execution_state={"request_ids": ["request-1"]},
                )
            )
            await db.commit()

        async with factory() as db:
            db.add(
                SessionReplyStreamEvent(
                    work_id=1,
                    sequence_no=1,
                    event={
                        "type": "error",
                        "message": RAW_ERROR,
                        "session_id": SESSION_ID,
                        "work_id": 1,
                        "request_ids": ["request-1"],
                        "event_id": "error-event-1",
                        "event_sequence_no": 1,
                    },
                )
            )
            db.add(SystemLog(level="ERROR", module="test", message=RAW_ERROR))
            await db.commit()

        async with factory() as db:
            db.add_all(
                [
                    LongTermMemoryStore(
                        uid="owner",
                        organization_error=RAW_ERROR,
                        migration_error=RAW_ERROR,
                        old_collection_cleanup_error=RAW_ERROR,
                        auto_organize_enabled=True,
                    ),
                    LongTermMemoryMutationJob(
                        id=1,
                        uid="owner",
                        operation=LongTermMemoryMutationOperation.ORGANIZE,
                        status=LongTermMemoryMutationStatus.FAILED,
                        dedupe_key="error-display-memory-organize-job",
                        payload={},
                        error=RAW_ERROR,
                    ),
                ]
            )
            await db.commit()

        monkeypatch.setattr(handler_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(chat_api, "AsyncSessionLocal", factory)
        monkeypatch.setattr(database_provider, "AsyncSessionLocal", factory)
        monkeypatch.setattr(message_platform_manager_module, "AsyncSessionLocal", factory)

        app = FastAPI()
        register_middlewares(app)
        register_handlers(app)
        app.include_router(system_api.router, prefix="/api/v1")
        app.include_router(chat_api.router, prefix="/api/v1")
        app.include_router(files_api.router, prefix="/api/v1")
        app.include_router(memories_api.router, prefix="/api/v1")

        async def override_current_user() -> User:
            return user

        async def override_get_db() -> AsyncIterator[AsyncSession]:
            async with factory() as db:
                yield db

        app.dependency_overrides[get_current_user] = override_current_user
        app.dependency_overrides[get_db] = override_get_db

        @app.get("/test-probes/business-error")
        async def business_error_probe():
            raise BaseBusinessException(
                message=RAW_ERROR,
                code=409,
                data={"provider": "private"},
            )

        @app.get("/test-probes/llm-error")
        async def llm_error_probe():
            raise LLMException(message=RAW_ERROR, default_message=RAW_ERROR)

        @app.get("/test-probes/runtime-error")
        async def runtime_error_probe():
            raise RuntimeError(RAW_ERROR)

        @app.get("/test-probes/http-error/{status_code}")
        async def http_error_probe(status_code: int):
            raise HTTPException(status_code=status_code, detail=RAW_ERROR)

        @app.get("/test-probes/json-error-with-cookies")
        async def json_error_with_cookies_probe():
            response = JSONResponse(
                status_code=422,
                content={"code": 422, "message": RAW_ERROR, "data": {"provider": "private"}},
            )
            response.set_cookie("first", "one", path="/")
            response.set_cookie("second", "two", path="/")
            return response

        @app.get("/test-probes/download")
        async def download_probe():
            return Response(
                content=b"provider-private-download",
                media_type="application/octet-stream",
                headers={"Content-Disposition": 'attachment; filename="private.bin"'},
            )

        @app.get("/test-probes/download-json")
        async def download_json_probe():
            return Response(
                content=DOWNLOAD_JSON_CONTENT,
                media_type="application/json",
                headers={"Content-Disposition": 'attachment; filename="diagnostics.json"'},
            )

        yield SimpleNamespace(factory=factory, app=app)


async def _save_error_settings(
    client: httpx.AsyncClient,
    *,
    show_error_details: bool,
    custom_error_message: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"show_error_details": show_error_details}
    if custom_error_message is not None:
        payload["custom_error_message"] = custom_error_message
    response = await client.post(SETTINGS_PATH, json=payload)
    assert response.status_code == 200
    assert response.json()["code"] == 200
    return response.json()["data"]


async def _assert_persisted_error_rows(factory: async_sessionmaker[AsyncSession]) -> None:
    async with factory() as db:
        error_message = await db.get(Message, 1)
        assistant_message = await db.get(Message, 2)
        work = await db.get(SessionReplyWorkItem, 1)
        event_result = await db.execute(
            select(SessionReplyStreamEvent).where(
                SessionReplyStreamEvent.work_id == 1,
                SessionReplyStreamEvent.sequence_no == 1,
            )
        )
        stream_event = event_result.scalar_one()
        log_result = await db.execute(select(SystemLog).where(SystemLog.module == "test", SystemLog.message == RAW_ERROR))
        log = log_result.scalar_one()

    assert error_message is not None
    assert error_message.content == RAW_ERROR
    assert error_message.reasoning_content == RAW_REASONING
    assert assistant_message is not None
    assert assistant_message.content == ASSISTANT_TEXT
    assert work is not None
    assert work.status == SessionReplyWorkStatus.FAILED
    assert work.error == RAW_ERROR
    assert work.result_message_id == 1
    assert work.execution_state == {"request_ids": ["request-1"]}
    assert stream_event.event == {
        "type": "error",
        "message": RAW_ERROR,
        "session_id": SESSION_ID,
        "work_id": 1,
        "request_ids": ["request-1"],
        "event_id": "error-event-1",
        "event_sequence_no": 1,
    }
    assert log.message == RAW_ERROR


async def _assert_persisted_memory_errors(factory: async_sessionmaker[AsyncSession]) -> None:
    async with factory() as db:
        store_result = await db.execute(select(LongTermMemoryStore).where(LongTermMemoryStore.uid == "owner"))
        store = store_result.scalar_one()
        job = await db.get(LongTermMemoryMutationJob, 1)

    assert store.organization_error == RAW_ERROR
    assert store.migration_error == RAW_ERROR
    assert store.old_collection_cleanup_error == RAW_ERROR
    assert job is not None
    assert job.error == RAW_ERROR


@pytest.mark.asyncio
async def test_error_display_settings_cover_http_websocket_storage_and_weixin(
    error_display_runtime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = error_display_runtime
    transport = httpx.ASGITransport(app=runtime.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        settings = await client.get(SETTINGS_PATH)
        assert settings.status_code == 200
        assert settings.json()["data"]["show_error_details"] is True

        history = await client.get(HISTORY_PATH, params={"session_id": SESSION_ID})
        assert history.status_code == 200
        history_by_id = {item["id"]: item for item in history.json()["data"]}
        assert history_by_id[1]["content"] == RAW_ERROR
        assert history_by_id[1]["reasoning_content"] == RAW_REASONING
        assert history_by_id[2]["content"] == ASSISTANT_TEXT

        work_status = await client.get(WORK_STATUS_PATH)
        assert work_status.status_code == 200
        assert work_status.json()["data"]["status"] == "failed"
        assert work_status.json()["data"]["error"] == RAW_ERROR

        settings = await _save_error_settings(
            client,
            show_error_details=False,
            custom_error_message=CUSTOM_ERROR,
        )
        assert settings["show_error_details"] is False
        assert settings["custom_error_message"] == CUSTOM_ERROR

        hidden_history = await client.get(HISTORY_PATH, params={"session_id": SESSION_ID})
        hidden_by_id = {item["id"]: item for item in hidden_history.json()["data"]}
        assert hidden_by_id[1]["content"] == CUSTOM_ERROR
        assert hidden_by_id[1]["reasoning_content"] is None
        assert hidden_by_id[2]["content"] == ASSISTANT_TEXT

        hidden_work_status = await client.get(WORK_STATUS_PATH)
        assert hidden_work_status.json()["data"]["error"] == CUSTOM_ERROR
        assert hidden_work_status.json()["data"]["work_id"] == 1
        assert hidden_work_status.json()["data"]["request_ids"] == ["request-1"]

        logs = await client.get(LOGS_PATH, params={"level": "ERROR", "size": 100})
        assert logs.status_code == 200
        assert any(item["module"] == "test" and item["message"] == RAW_ERROR for item in logs.json()["data"]["items"])

        business_error = await client.get("/test-probes/business-error")
        assert business_error.status_code == 409
        assert business_error.json()["code"] == 409
        assert business_error.json()["message"] == RAW_ERROR
        assert business_error.json()["data"] == {"provider": "private"}

        llm_error = await client.get("/test-probes/llm-error")
        assert llm_error.status_code == 200
        llm_message = llm_error.json()["choices"][0]["message"]
        assert llm_message["role"] == "err"
        assert llm_message["content"] == RAW_ERROR

        runtime_error = await client.get("/test-probes/runtime-error")
        assert runtime_error.status_code == 500
        assert runtime_error.json()["code"] == 500
        assert runtime_error.json()["message"] == t(ERR_INTERNAL_SERVER_ERROR)
        assert RAW_ERROR not in runtime_error.text

        cookie_error = await client.get("/test-probes/json-error-with-cookies")
        assert cookie_error.status_code == 422
        assert cookie_error.json() == {"code": 422, "message": RAW_ERROR, "data": {"provider": "private"}}
        assert cookie_error.headers.get_list("set-cookie") == [
            "first=one; Path=/; SameSite=lax",
            "second=two; Path=/; SameSite=lax",
        ]
        assert int(cookie_error.headers["content-length"]) == len(cookie_error.content)

        download = await client.get("/test-probes/download")
        assert download.status_code == 200
        assert download.content == b"provider-private-download"
        assert download.headers["content-disposition"] == 'attachment; filename="private.bin"'

        json_download = await client.get("/test-probes/download-json")
        assert json_download.status_code == 200
        assert json_download.content == DOWNLOAD_JSON_CONTENT
        assert int(json_download.headers["content-length"]) == len(DOWNLOAD_JSON_CONTENT)
        assert json_download.headers["content-disposition"] == 'attachment; filename="diagnostics.json"'

        socket = _Socket(runtime.app)
        socket_task = asyncio.create_task(chat_api.chat_websocket(socket, SimpleNamespace(uid="owner", is_superuser=True)))
        try:
            await asyncio.wait_for(socket.accepted.wait(), timeout=5)

            await socket.feed({"type": "resume", "session_id": SESSION_ID, "history_message_id": 0})
            hidden_event = await socket.wait_for(lambda event: event.get("event_id") == "error-event-1")
            assert hidden_event["type"] == "error"
            assert hidden_event["message"] == CUSTOM_ERROR
            assert hidden_event["session_id"] == SESSION_ID
            assert hidden_event["work_id"] == 1
            assert hidden_event["request_ids"] == ["request-1"]
            assert hidden_event["event_sequence_no"] == 1
            assert hidden_event["work_sequence_no"] == 1
            await socket.wait_for(lambda event: event.get("type") == "resume_complete")

            socket.sent.clear()
            await _save_error_settings(
                client,
                show_error_details=False,
                custom_error_message=UPDATED_CUSTOM_ERROR,
            )
            await socket.feed({"type": "resume", "session_id": SESSION_ID, "history_message_id": 0})
            updated_event = await socket.wait_for(lambda event: event.get("event_id") == "error-event-1")
            assert updated_event["message"] == UPDATED_CUSTOM_ERROR
            assert updated_event["work_id"] == 1
            assert updated_event["request_ids"] == ["request-1"]
            assert updated_event["event_sequence_no"] == 1
            await socket.wait_for(lambda event: event.get("type") == "resume_complete")

            socket.sent.clear()
            await _save_error_settings(client, show_error_details=True)
            await socket.feed({"type": "resume", "session_id": SESSION_ID, "history_message_id": 0})
            original_event = await socket.wait_for(lambda event: event.get("event_id") == "error-event-1")
            assert original_event["message"] == RAW_ERROR
            assert original_event["work_id"] == 1
            assert original_event["request_ids"] == ["request-1"]
            assert original_event["event_sequence_no"] == 1
            await socket.wait_for(lambda event: event.get("type") == "resume_complete")
        finally:
            await socket.disconnect()
            await asyncio.wait_for(socket_task, timeout=5)

        await _save_error_settings(
            client,
            show_error_details=False,
            custom_error_message=CUSTOM_ERROR,
        )
        adapter = WeixinOpenClawAdapter(WeixinOpenClawConfig())
        handler = WeixinOpenClawPlatformHandler()
        manager = MessagePlatformPollingManager((handler,))
        sent_text: list[str] = []

        async def capture_reply_text(_user_id: str, text: str, *, context_token: str = "", on_send_receipt: MessagePlatformSendReceiptHandler | None = None) -> bool:
            sent_text.append(text)
            return True

        monkeypatch.setattr(adapter, "reply_text", capture_reply_text)

        @asynccontextmanager
        async def build_session_adapter(uid: str, session_id: str, source: str):
            yield adapter, "external-user", 1

        monkeypatch.setattr(handler, "_build_session_adapter", build_session_adapter)
        weixin_event = {
            "type": "proactive_reply_error",
            "message": RAW_ERROR,
            "content": RAW_ERROR,
            "error": RAW_ERROR,
            "session_id": SESSION_ID,
            "work_id": 1,
            "request_ids": ["request-1"],
            "event_id": "error-event-1",
        }
        original_weixin_event = deepcopy(weixin_event)
        assert (
            await manager.send_session_event(
                "owner",
                "weixin-openclaw:external-user",
                "weixin-openclaw",
                weixin_event,
            )
            is True
        )
        assert sent_text == [CUSTOM_ERROR]
        assert weixin_event == original_weixin_event

        await _save_error_settings(client, show_error_details=True)
        assert (
            await manager.send_session_event(
                "owner",
                "weixin-openclaw:external-user",
                "weixin-openclaw",
                weixin_event,
            )
            is True
        )
        assert sent_text == [CUSTOM_ERROR, RAW_ERROR]
        assert weixin_event == original_weixin_event

        await _assert_persisted_error_rows(runtime.factory)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path", "status_code", "code"),
    [
        ("GET", "/test-probes/http-error/401", 401, 401),
        ("GET", "/test-probes/http-error/403", 403, 403),
        ("GET", "/unregistered-route", 404, 404),
        ("GET", "/api/v1/chat/reply-works/not-an-integer", 422, 422),
        ("GET", "/api/v1/chat/reply-works/9999", 404, 404),
        ("GET", "/api/v1/chat/sessions/todo?session_id=missing", 200, 404),
        ("POST", SETTINGS_PATH, 422, 422),
    ],
)
async def test_api_errors_are_unaffected_by_chat_error_display_setting(
    error_display_runtime,
    method: str,
    path: str,
    status_code: int,
    code: int,
) -> None:
    transport = httpx.ASGITransport(app=error_display_runtime.app, raise_app_exceptions=False)
    request_options: dict[str, Any] = {}
    if method == "POST":
        request_options["json"] = {"show_error_details": False, "custom_error_message": ""}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        settings = await client.get(SETTINGS_PATH)
        assert settings.status_code == 200
        assert settings.json()["data"]["show_error_details"] is True
        original_response = await client.request(method, path, **request_options)
        assert original_response.status_code == status_code
        original = original_response.json()
        assert original["code"] == code

        await _save_error_settings(client, show_error_details=False, custom_error_message=CUSTOM_ERROR)
        hidden_response = await client.request(method, path, **request_options)
        assert hidden_response.status_code == original_response.status_code
        hidden = hidden_response.json()
        assert hidden["code"] == original["code"]
        assert hidden["message"] == original["message"]
        assert hidden.get("data") == original.get("data")
        assert hidden["message"] != CUSTOM_ERROR


@pytest.mark.asyncio
async def test_memory_settings_nested_errors_are_unaffected_by_chat_error_display_setting(
    error_display_runtime,
) -> None:
    runtime = error_display_runtime
    transport = httpx.ASGITransport(app=runtime.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        original_response = await client.get(MEMORY_SETTINGS_PATH)
        assert original_response.status_code == 200
        original = original_response.json()["data"]

        original_organization = original["organization"]
        assert original["configured"] is False
        assert original_organization["error"] == RAW_ERROR
        assert original_organization["recent_job"]["id"] == 1
        assert original_organization["recent_job"]["status"] == "failed"
        assert original_organization["recent_job"]["error"] == RAW_ERROR
        assert original_organization["validation_error"]
        assert original["migration"]["error"] == RAW_ERROR
        assert original["old_collection_cleanup"]["error"] == RAW_ERROR
        assert original["store"]["organization_error"] == RAW_ERROR
        assert original["store"]["migration_error"] == RAW_ERROR
        assert original["store"]["old_collection_cleanup_error"] == RAW_ERROR

        await _save_error_settings(
            client,
            show_error_details=False,
            custom_error_message=CUSTOM_ERROR,
        )
        hidden_response = await client.get(MEMORY_SETTINGS_PATH)
        assert hidden_response.status_code == 200
        hidden = hidden_response.json()["data"]
        hidden_organization = hidden["organization"]
        assert hidden_organization["error"] == RAW_ERROR
        assert hidden_organization["recent_job"]["error"] == RAW_ERROR
        assert hidden_organization["validation_error"] == original_organization["validation_error"]
        assert hidden["migration"]["error"] == RAW_ERROR
        assert hidden["old_collection_cleanup"]["error"] == RAW_ERROR
        assert hidden["store"]["organization_error"] == RAW_ERROR
        assert hidden["store"]["migration_error"] == RAW_ERROR
        assert hidden["store"]["old_collection_cleanup_error"] == RAW_ERROR
        assert hidden["configured"] is original["configured"]
        assert hidden_organization["recent_job"]["id"] == original_organization["recent_job"]["id"]
        assert hidden_organization["recent_job"]["status"] == original_organization["recent_job"]["status"]
        assert hidden["blocking"] == original["blocking"]

        await _save_error_settings(client, show_error_details=True)
        restored_response = await client.get(MEMORY_SETTINGS_PATH)
        assert restored_response.status_code == 200
        restored = restored_response.json()["data"]
        restored_organization = restored["organization"]
        assert restored_organization["error"] == RAW_ERROR
        assert restored_organization["recent_job"]["error"] == RAW_ERROR
        assert restored_organization["validation_error"] == original_organization["validation_error"]
        assert restored["migration"]["error"] == RAW_ERROR
        assert restored["old_collection_cleanup"]["error"] == RAW_ERROR
        assert restored["store"]["organization_error"] == RAW_ERROR
        assert restored["store"]["migration_error"] == RAW_ERROR
        assert restored["store"]["old_collection_cleanup_error"] == RAW_ERROR

    await _assert_persisted_memory_errors(runtime.factory)


@pytest.mark.asyncio
async def test_subagent_detail_reason_follows_global_error_display_setting(
    error_display_runtime,
) -> None:
    runtime = error_display_runtime
    subagent_id = "a" * 32
    async with runtime.factory() as db:
        db.add(
            Subagent(
                id=subagent_id,
                uid="owner",
                session_id=SESSION_ID,
                profile_id=1,
                name="error-child",
                latest_child_work_id=2,
            )
        )
        await db.commit()

    async with runtime.factory() as db:
        db.add(
            SessionReplyWorkItem(
                id=2,
                uid="owner",
                session_id=SESSION_ID,
                profile_id=1,
                subagent_id=subagent_id,
                sequence_no=2,
                work_type=SessionReplyWorkType.AGENT_WORK,
                source_type=SessionReplySourceType.PARENT_WORK,
                source_id="1",
                dedupe_key="error-display-subagent-child-work",
                status=SessionReplyWorkStatus.FAILED,
                error=RAW_ERROR,
                execution_state={},
            )
        )
        await db.commit()

    async with runtime.factory() as db:
        db.add(SubagentWork(child_work_id=2, current_work_id=2, subagent_id=subagent_id, result=None))
        await db.commit()

    transport = httpx.ASGITransport(app=runtime.app, raise_app_exceptions=False)
    detail_path = f"/api/v1/chat/sessions/subagents/{subagent_id}"
    params = {"session_id": SESSION_ID}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        original_response = await client.get(detail_path, params=params)
        assert original_response.status_code == 200
        original = original_response.json()["data"]
        assert original["reason"] == RAW_ERROR
        assert original["reason_truncated"] is False

        await _save_error_settings(
            client,
            show_error_details=False,
            custom_error_message=CUSTOM_ERROR,
        )
        hidden_response = await client.get(detail_path, params=params)
        assert hidden_response.status_code == 200
        hidden = hidden_response.json()["data"]
        assert hidden["reason"] == CUSTOM_ERROR
        assert hidden["reason_truncated"] is False
        assert hidden["status"] == original["status"] == "failed"
        assert hidden["work_id"] == original["work_id"] == 2
        assert hidden["subagent_id"] == original["subagent_id"] == subagent_id

        await _save_error_settings(client, show_error_details=True)
        restored_response = await client.get(detail_path, params=params)
        assert restored_response.status_code == 200
        restored = restored_response.json()["data"]
        assert restored["reason"] == RAW_ERROR
        assert restored["reason_truncated"] is False

    async with runtime.factory() as db:
        work = await db.get(SessionReplyWorkItem, 2)
        round_row = await db.get(SubagentWork, 2)
    assert work is not None
    assert work.error == RAW_ERROR
    assert round_row is not None
    assert round_row.result is None


@pytest.mark.asyncio
async def test_missing_download_preserves_machine_reason_when_error_details_are_hidden(
    error_display_runtime,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = error_display_runtime
    monkeypatch.setattr(send_file_module, "FILE_TOKEN_DIR", tmp_path / "file_tokens")
    source = tmp_path / "gone.txt"
    source.write_bytes(b"private downloadable content")
    token = send_file_module._encode_token({"path": str(source), "uid": "owner", "id": "error-display-file"})
    source.unlink()

    transport = httpx.ASGITransport(app=runtime.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _save_error_settings(
            client,
            show_error_details=False,
            custom_error_message=CUSTOM_ERROR,
        )
        hidden_response = await client.get("/api/v1/download-sent", params={"token": token})
        assert hidden_response.status_code == 404
        assert hidden_response.json() == {
            "code": 404,
            "message": t(ERR_FILE_NOT_FOUND),
            "data": {"reason": "file_unavailable"},
        }
        assert str(source) not in hidden_response.text
        assert token not in hidden_response.text

        await _save_error_settings(client, show_error_details=True)
        restored_response = await client.get("/api/v1/download-sent", params={"token": token})
        assert restored_response.status_code == 404
        assert restored_response.json() == {
            "code": 404,
            "message": t(ERR_FILE_NOT_FOUND),
            "data": {"reason": "file_unavailable"},
        }
