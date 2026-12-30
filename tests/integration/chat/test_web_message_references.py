"""验证网页消息引用从 HTTP 和适配器进入持久化、队列及模型协议的最小集成链路。"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlmodel import select

import app.core.utils.file_access as file_access
from app.adapters.chat_web import web_chat_adapter
from app.api.v1.chat import router
from app.core.constants import (
    ERR_CHAT_MESSAGE_OR_ATTACHMENTS_REQUIRED,
    ERR_CHAT_REQUEST_ID_CONFLICT,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
)
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.i18n import t
from app.core.security import get_current_user
from app.core.session_reply_queue import executor_replies
from app.core.session_reply_queue.manager import session_reply_queue_manager
from app.core.utils.message_reference_inputs import prepare_message_reference_inputs
from app.core.utils.message_references import load_message_references, serialize_message_references
from app.handler import register_handlers
from app.models.message import (
    FilePart,
    InternalMessage,
    InternalMessageReference,
    InternalQuotedMessage,
    Message,
    MessageRole,
)
from app.models.profile import ToolConfig
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplyWorkItem
from app.providers.database import get_db
from tests.integration.chat.test_message_references_workflow import (
    SESSION_ID,
    UID,
    WORKER_ID,
    _patch_database,
    _patch_model_http,
    _seed_context,
)


def _raw_references(prefix: str) -> list[dict[str, Any]]:
    """构造含多组角色、标题、空正文和缺失正文的原始 HTTP 引用。"""
    return [
        {
            "user_message": f"{prefix}第一来源",
            "quoted_messages": [
                {"role": "user", "content": "", "title": f"{prefix}空正文"},
                {"role": "assistant", "title": f"{prefix}缺失正文"},
                {"role": "tool", "content": f"{prefix}工具正文", "title": f"{prefix}工具标题"},
            ],
        },
        {
            "user_message": f"{prefix}第二来源",
            "quoted_messages": [{"role": "assistant", "content": f"{prefix}第二正文", "title": f"{prefix}第二标题"}],
        },
    ]


def _build_app(factory) -> FastAPI:
    """构造使用隔离会话工厂和固定合成用户的真实聊天 HTTP 应用。"""
    app = FastAPI()
    register_handlers(app)
    app.include_router(router, prefix="/api/v1")

    async def override_get_db():
        async with factory() as db:
            yield db

    def override_get_current_user():
        return SimpleNamespace(uid=UID, username="message_reference_user", is_superuser=False)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_get_current_user
    return app


async def _session_rows(factory) -> tuple[list[Message], list[SessionReplyWorkItem]]:
    """从独立会话读取目标会话的消息和回复工作。"""
    async with factory() as db:
        message_result = await db.execute(select(Message).where(Message.session_id == SESSION_ID).order_by(Message.id))
        messages = list(message_result.scalars().all())
        work_result = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.session_id == SESSION_ID).order_by(SessionReplyWorkItem.id))
        works = list(work_result.scalars().all())
    return messages, works


@pytest.mark.asyncio
async def test_http_references_round_trip_history_and_normal_message(database_factory) -> None:
    """验证 HTTP 原始引用、正常正文和普通消息在历史中保持独立字段。"""
    async with database_factory(foreign_keys=True, wal=True) as factory:
        await _seed_context(factory, with_channel=True)
        app = _build_app(factory)
        raw_references = _raw_references("HTTP")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            referenced_message = await client.post(
                "/api/v1/chat/completions",
                json={
                    "message": "HTTP正文",
                    "session_id": SESSION_ID,
                    "request_id": "http-reference-message",
                    "message_references": raw_references,
                },
            )
            ordinary_message = await client.post(
                "/api/v1/chat/completions",
                json={
                    "message": "普通无引用消息",
                    "session_id": SESSION_ID,
                    "request_id": "http-reference-ordinary",
                },
            )
            history = await client.get(
                "/api/v1/chat/sessions/history",
                params={"session_id": SESSION_ID, "size": 10},
            )

        assert referenced_message.status_code == 200
        assert ordinary_message.status_code == 200
        assert history.status_code == 200
        history_rows = history.json()["data"]
        expected_references = [InternalMessageReference.model_validate(item).model_dump(mode="json") for item in raw_references]
        assert [item["content"] for item in history_rows] == ["HTTP正文", "普通无引用消息"]
        referenced_history = history_rows[0]["message_references"]
        assert referenced_history == expected_references
        assert [item["user_message"] for item in referenced_history] == ["HTTP第一来源", "HTTP第二来源"]
        first_quotes = referenced_history[0]["quoted_messages"]
        assert [item["role"] for item in first_quotes] == ["user", "assistant", "tool"]
        assert [item["content"] for item in first_quotes] == ["", None, "HTTP工具正文"]
        assert [item["title"] for item in first_quotes] == ["HTTP空正文", "HTTP缺失正文", "HTTP工具标题"]
        second_quote = referenced_history[1]["quoted_messages"][0]
        assert (second_quote["role"], second_quote["content"], second_quote["title"]) == ("assistant", "HTTP第二正文", "HTTP第二标题")
        assert history_rows[1]["message_references"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "session_id"),
    [
        pytest.param("", SESSION_ID, id="existing-empty-string"),
        pytest.param("", None, id="new-empty-string"),
        pytest.param("  \n ", SESSION_ID, id="existing-whitespace-string"),
        pytest.param("  \n ", None, id="new-whitespace-string"),
        pytest.param([], SESSION_ID, id="existing-empty-parts"),
        pytest.param([], None, id="new-empty-parts"),
        pytest.param([{"type": "text", "text": "  "}], SESSION_ID, id="existing-whitespace-text-part"),
        pytest.param([{"type": "text", "text": "  "}], None, id="new-whitespace-text-part"),
    ],
)
async def test_http_rejects_reference_only_input_before_session_creation(
    database_factory,
    tmp_path: Path,
    message: str | list[dict[str, Any]],
    session_id: str | None,
) -> None:
    """验证引用正文和附件不构成本次输入，且拒绝发生在创建新会话之前。"""
    reference_path = tmp_path / "quoted-reference.txt"
    reference_path.write_text("引用附件", encoding="utf-8")
    references = [
        {
            "user_message": "引用文字不属于本次输入",
            "quoted_messages": [
                {
                    "role": "assistant",
                    "content": "引用正文",
                    "title": "引用标题",
                    "attachments": [{"type": "file", "path": str(reference_path)}],
                }
            ],
        }
    ]

    async with database_factory(foreign_keys=True, wal=True) as factory:
        await _seed_context(factory, with_channel=True)
        async with factory() as db:
            before_sessions = len((await db.execute(select(ChatSession))).scalars().all())
            before_messages = len((await db.execute(select(Message))).scalars().all())
            before_works = len((await db.execute(select(SessionReplyWorkItem))).scalars().all())

        app = _build_app(factory)
        request: dict[str, Any] = {
            "message": message,
            "request_id": f"reference-only-input-{session_id or 'new'}-{type(message).__name__}",
            "message_references": references,
        }
        if session_id is not None:
            request["session_id"] = session_id
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/chat/completions", json=request)

        assert response.status_code == 400
        assert response.json()["message"] == t(ERR_CHAT_MESSAGE_OR_ATTACHMENTS_REQUIRED)
        async with factory() as db:
            after_sessions = len((await db.execute(select(ChatSession))).scalars().all())
            after_messages = len((await db.execute(select(Message))).scalars().all())
            after_works = len((await db.execute(select(SessionReplyWorkItem))).scalars().all())

        assert (after_sessions, after_messages, after_works) == (before_sessions, before_messages, before_works)


@pytest.mark.asyncio
async def test_http_rejects_malformed_references_without_message_or_work(database_factory) -> None:
    """验证引用结构校验失败时接口不创建消息或回复工作。"""
    invalid_references = [
        {"user_message": "整体不是列表"},
        [{"user_message": "引用消息不是列表", "quoted_messages": {}}],
        [{"user_message": "非法角色", "quoted_messages": [{"role": "invalid", "content": "正文"}]}],
        [
            {
                "user_message": "非法附件类型",
                "quoted_messages": [{"attachments": [{"type": "audio", "path": "attachment.txt"}]}],
            }
        ],
    ]

    async with database_factory(foreign_keys=True, wal=True) as factory:
        await _seed_context(factory, with_channel=True)
        app = _build_app(factory)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for index, references in enumerate(invalid_references):
                response = await client.post(
                    "/api/v1/chat/completions",
                    json={
                        "message": "不会保存",
                        "session_id": SESSION_ID,
                        "request_id": f"invalid-reference-{index}",
                        "message_references": references,
                    },
                )
                assert response.status_code == 422
                assert response.json()["code"] == 422

        messages, works = await _session_rows(factory)
        assert messages == []
        assert works == []


@pytest.mark.asyncio
async def test_http_request_id_reuses_work_and_keeps_original_references_on_conflict(database_factory) -> None:
    """验证相同请求复用工作，引用变化返回冲突且数据库仍保留原记录。"""
    async with database_factory(foreign_keys=True, wal=True) as factory:
        await _seed_context(factory, with_channel=True)
        app = _build_app(factory)
        raw_references = _raw_references("幂等")
        request = {
            "message": "幂等正文",
            "session_id": SESSION_ID,
            "request_id": "same-http-request",
            "message_references": raw_references,
        }

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            first = await client.post("/api/v1/chat/completions", json=request)
            repeated = await client.post("/api/v1/chat/completions", json=request)
            changed = json.loads(json.dumps(request))
            changed["message_references"][0]["quoted_messages"][0]["content"] = "引用已变化"
            conflict = await client.post("/api/v1/chat/completions", json=changed)

        assert first.status_code == 200
        assert repeated.status_code == 200
        assert repeated.json()["data"]["work_id"] == first.json()["data"]["work_id"]
        assert conflict.status_code == 400
        assert conflict.json()["code"] == 400
        assert conflict.json()["message"] == t(ERR_CHAT_REQUEST_ID_CONFLICT)

        messages, works = await _session_rows(factory)
        assert len(messages) == 1
        assert len(works) == 1
        assert messages[0].content == "幂等正文"
        expected_references = [InternalMessageReference.model_validate(item) for item in raw_references]
        assert messages[0].message_references == serialize_message_references(expected_references)


@pytest.mark.asyncio
async def test_http_submission_reaches_openai_boundary_with_separate_reference_projection(database_factory, monkeypatch) -> None:
    """验证 HTTP 提交经过真实领取冻结和前台执行后将正文与引用分别投影给 OpenAI。"""
    async with database_factory(foreign_keys=True, wal=True) as factory:
        await _seed_context(factory, with_channel=True)
        _patch_database(monkeypatch, factory)
        payloads = _patch_model_http(monkeypatch)
        app = _build_app(factory)
        raw_references = _raw_references("模型")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            submitted = await client.post(
                "/api/v1/chat/completions",
                json={
                    "message": "模型正文",
                    "session_id": SESSION_ID,
                    "request_id": "openai-boundary-request",
                    "message_references": raw_references,
                },
            )

        assert submitted.status_code == 200
        submitted_work_id = submitted.json()["data"]["work_id"]
        async with factory() as db:
            message_result = await db.execute(select(Message).where(Message.session_id == SESSION_ID).order_by(Message.id))
            message = message_result.scalars().one()
            claimed = await session_reply_work_item_crud.claim_next(db, worker_id=WORKER_ID, lease_seconds=300)
            assert claimed is not None
            assert claimed.id == submitted_work_id
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed.id, WORKER_ID)
            response = await executor_replies._execute_foreground(db, claimed, WORKER_ID)

        assert message.id is not None
        assert claimed.input_message_ids == [message.id]
        assert response["choices"][0]["message"]["content"] == "模型回答"
        assert len(payloads) == 1
        user_messages = [item for item in payloads[0]["messages"] if item["role"] == MessageRole.USER.value]
        assert len(user_messages) == 1
        projected = json.loads(user_messages[0]["content"])
        assert {"user_message", "message_references"} <= set(projected)
        assert projected["user_message"] == "模型正文"
        assert [item["user_message"] for item in projected["message_references"]] == [
            "模型第一来源",
            "模型第二来源",
        ]
        assert projected["message_references"][0]["quoted_messages"][0]["content"] == ""
        assert projected["message_references"][0]["quoted_messages"][1]["content"] is None
        assert projected["message_references"][0]["quoted_messages"][2]["title"] == "模型工具标题"


@pytest.mark.asyncio
async def test_current_and_reference_attachments_are_saved_and_prepared_by_owner_scope(database_factory, monkeypatch, tmp_path: Path) -> None:
    """验证 HTTP 的新附件允许空正文，并按用户目录准备独立引用附件。"""
    temp_root = tmp_path / "temp"
    owner_root = temp_root / f"temp_{UID}"
    other_root = temp_root / "temp_other-user"
    owner_root.mkdir(parents=True)
    other_root.mkdir(parents=True)
    current_path = owner_root / "current.txt"
    reference_path = owner_root / "reference.txt"
    other_path = other_root / "other.txt"
    missing_path = owner_root / "deleted.txt"
    current_path.write_text("当前附件", encoding="utf-8")
    reference_path.write_text("引用附件", encoding="utf-8")
    other_path.write_text("其他用户附件", encoding="utf-8")
    missing_path.write_text("即将清理", encoding="utf-8")
    missing_path.unlink()
    monkeypatch.setattr(file_access, "TEMP_DIR", temp_root)

    reference_payload = [
        {
            "user_message": "附件引用来源",
            "quoted_messages": [
                {
                    "role": "user",
                    "content": "当前用户可用引用",
                    "attachments": [{"type": "file", "path": str(reference_path)}],
                },
                {
                    "role": "assistant",
                    "content": "越权引用",
                    "attachments": [{"type": "file", "path": str(other_path)}],
                },
                {
                    "role": "assistant",
                    "content": "已清理引用",
                    "attachments": [{"type": "file", "path": str(missing_path)}],
                },
            ],
        }
    ]
    references = [InternalMessageReference.model_validate(item) for item in reference_payload]

    async with database_factory(foreign_keys=True, wal=True) as factory:
        await _seed_context(factory, with_channel=True)
        app = _build_app(factory)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            submitted = await client.post(
                "/api/v1/chat/completions",
                json={
                    "message": "",
                    "session_id": SESSION_ID,
                    "request_id": "http-reference-attachment",
                    "attachments": [str(current_path)],
                    "message_references": reference_payload,
                },
            )
        assert submitted.status_code == 200
        work_id = submitted.json()["data"]["work_id"]

        async with factory() as db:
            work = await db.get(SessionReplyWorkItem, work_id)
            assert work is not None
            assert work.source_id is not None
            stored_row = await db.get(Message, int(work.source_id))

        assert stored_row is not None
        assert work.source_id == str(stored_row.id)
        assert stored_row.attachments == [str(current_path)]
        assert stored_row.message_references == serialize_message_references(references)
        stored_message = InternalMessage.from_user_input(
            id=stored_row.id,
            content=stored_row.content,
            attachments=stored_row.attachments,
            message_references=load_message_references(stored_row.message_references),
        )
        await prepare_message_reference_inputs(
            [stored_message],
            uid=UID,
            image_understanding=True,
            tool_config=ToolConfig(image_compression_enabled=False, image_compression_threshold_kb=1),
        )

    assert stored_message.reference_attachment_inputs is not None
    assert [(item.attachment.path, item.status) for item in stored_message.reference_attachment_inputs] == [
        (str(reference_path), "attached"),
        (str(other_path), "unavailable"),
        (str(missing_path), "missing"),
    ]
    assert isinstance(stored_message.reference_attachment_inputs[0].part, FilePart)
    assert stored_message.reference_attachment_inputs[0].part.path == str(reference_path)
    assert all(item.part is None for item in stored_message.reference_attachment_inputs[1:])
    assert str(current_path) not in {item.attachment.path for item in stored_message.reference_attachment_inputs}


@pytest.mark.asyncio
async def test_web_chat_adapter_chat_persists_references_through_real_queue(database_factory, monkeypatch) -> None:
    """验证 WebChatAdapter.chat 使用真实队列保存引用并在等待边界返回回复。"""

    async def fake_wait_for_result(_work_id: int) -> dict[str, Any]:
        """替换等待回复的外部边界，保留真实消息提交流程。"""
        return {
            "choices": [{"message": {"role": "assistant", "content": "适配器回复"}}],
            "history": [],
        }

    monkeypatch.setattr(session_reply_queue_manager, "wait_for_result", fake_wait_for_result)
    references = [
        InternalMessageReference(
            user_message="适配器引用来源",
            quoted_messages=[
                InternalQuotedMessage(role=MessageRole.USER, content="适配器引用正文", title="适配器标题"),
            ],
        )
    ]

    async with database_factory(foreign_keys=True, wal=True) as factory:
        await _seed_context(factory, with_channel=True)
        async with factory() as db:
            response = await web_chat_adapter.chat(
                db=db,
                message="适配器正文",
                uid=UID,
                session_id=SESSION_ID,
                request_id="adapter-reference-request",
                message_references=references,
            )

        messages, works = await _session_rows(factory)

    assert response["choices"][0]["message"]["content"] == "适配器回复"
    assert len(messages) == 1
    assert len(works) == 1
    assert messages[0].content == "适配器正文"
    assert messages[0].message_references == serialize_message_references(references)
