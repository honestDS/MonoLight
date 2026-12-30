"""验证 WebSocket 消息引用在协议、队列和媒体访问边界中的行为。"""

from typing import Any

import pytest
from sqlmodel import select

from app.adapters.chat_ws import ws_chat_adapter
from app.core.constants import ERR_CHAT_MESSAGE_OR_ATTACHMENTS_REQUIRED
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.i18n import t
from app.core.session_reply_queue.manager import session_reply_queue_manager
from app.core.utils.message_reference_inputs import prepare_message_reference_inputs
from app.core.utils.message_references import load_message_references, serialize_message_references
from app.models.message import InternalMessage, InternalMessageReference, Message
from app.models.profile import ToolConfig
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplyWorkItem
from tests.integration.chat.test_chat_websocket_permissions import (
    _close_socket,
    _hold_stream,
    _open_socket,
    _permission_error,
    _Runtime,
    _seed_sessions,
    _snapshot_session,
)
from tests.integration.chat.test_chat_websocket_permissions import (
    websocket_runtime as _websocket_runtime,
)

websocket_runtime = _websocket_runtime


def _reference_payload(user_message: str, title: str, attachment: str | None = None) -> list[dict[str, Any]]:
    """构造 WebSocket 接收的原始引用 JSON。"""
    quoted_message: dict[str, Any] = {
        "role": "user",
        "content": f"{title} content",
        "title": title,
    }
    if attachment is not None:
        quoted_message["attachments"] = [{"type": "file", "path": attachment}]
    return [{"user_message": user_message, "quoted_messages": [quoted_message]}]


def _reference_models(payload: list[dict[str, Any]]) -> list[InternalMessageReference]:
    """将测试用原始引用转换为队列和媒体准备使用的通用结构。"""
    references = load_message_references(payload)
    assert references is not None
    return references


async def _load_session_rows(
    runtime: _Runtime,
    session_id: str,
) -> tuple[list[Message], list[SessionReplyWorkItem]]:
    """从独立数据库会话读取消息和回复工作。"""
    async with runtime.factory() as db:
        messages = list((await db.execute(select(Message).where(Message.session_id == session_id).order_by(Message.id))).scalars().all())
        works = list((await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.session_id == session_id).order_by(SessionReplyWorkItem.sequence_no))).scalars().all())
    return messages, works


@pytest.mark.asyncio
async def test_websocket_persists_raw_references_and_freezes_queued_messages(
    websocket_runtime: _Runtime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = websocket_runtime
    session_id = "ws-message-reference-merge"
    queued_file = runtime.temp_root / "temp_owner" / "queued.txt"
    queued_file.write_text("queued attachment", encoding="utf-8")
    await _seed_sessions(runtime, [(session_id, "owner", "ws")])
    _hold_stream(monkeypatch)

    first_payload = _reference_payload("initial source", "initial quote")
    second_payload = _reference_payload("queued source one", "queued quote one") + _reference_payload("queued source two", "queued quote two")
    first_references = _reference_models(first_payload)
    second_references = _reference_models(second_payload)
    socket, task = await _open_socket(uid="owner", is_superuser=False)
    try:
        await socket.feed(
            {
                "message": "initial content",
                "attachments": [str(runtime.owner_file)],
                "message_references": first_payload,
                "session_id": session_id,
                "request_id": "reference-initial-request",
            }
        )
        first_accepted = await socket.wait_for_request("reference-initial-request")
        assert first_accepted["type"] == "input_accepted"
        assert first_accepted["submission_status"] == "accepted"

        await socket.feed(
            {
                "message": "queued content",
                "attachments": [str(queued_file)],
                "message_references": second_payload,
                "session_id": session_id,
                "request_id": "reference-queued-request",
            }
        )
        second_accepted = await socket.wait_for_request("reference-queued-request")
        assert second_accepted["type"] == "input_accepted"
        assert second_accepted["submission_status"] == "queued"
        second_queued = await socket.wait_for(lambda event: event.get("type") == "input_queued" and event.get("request_id") == "reference-queued-request")
        assert second_queued["work_id"] == second_accepted["work_id"]

        await socket.feed(
            {
                "message": "queued ordinary content",
                "session_id": session_id,
                "request_id": "reference-ordinary-request",
            }
        )
        ordinary_accepted = await socket.wait_for_request("reference-ordinary-request")
        assert ordinary_accepted["type"] == "input_accepted"
        assert ordinary_accepted["submission_status"] == "queued"
        ordinary_queued = await socket.wait_for(lambda event: event.get("type") == "input_queued" and event.get("request_id") == "reference-ordinary-request")
        assert ordinary_queued["work_id"] == ordinary_accepted["work_id"]

        messages, works = await _load_session_rows(runtime, session_id)
        assert len(messages) == len(works) == 3
        assert [message.content for message in messages] == ["initial content", "queued content", "queued ordinary content"]
        assert [message.attachments for message in messages] == [[str(runtime.owner_file)], [str(queued_file)], None]
        assert messages[0].message_references == serialize_message_references(first_references)
        assert messages[1].message_references == serialize_message_references(second_references)
        assert messages[2].message_references is None
        assert [work.id for work in works] == [first_accepted["work_id"], second_accepted["work_id"], ordinary_accepted["work_id"]]
        assert [work.source_id for work in works] == [str(message.id) for message in messages]
        assert all(work.uid == "owner" and work.profile_id == runtime.owner_profile_id for work in works)

        async with runtime.factory() as db:
            claimed = await session_reply_work_item_crud.claim_next(db, worker_id="reference-freeze-worker", lease_seconds=300)
            assert claimed is not None
            assert claimed.id == first_accepted["work_id"]
            merged_content, merged_attachments, message_ids = await session_reply_queue_manager.freeze_foreground_input(
                db,
                work=claimed,
                worker_id="reference-freeze-worker",
            )
            frozen_references = load_message_references(claimed.execution_state["message_references"])

        assert merged_content == "initial content\nqueued content\nqueued ordinary content"
        assert merged_attachments == [str(runtime.owner_file), str(queued_file)]
        assert message_ids == [message.id for message in messages]
        assert claimed.input_message_ids == message_ids
        assert frozen_references == first_references + second_references
        assert [reference.user_message for reference in frozen_references or []] == [
            "initial source",
            "queued source one",
            "queued source two",
        ]
    finally:
        await _close_socket(socket, task)

    assert runtime.notifier._queues == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        pytest.param("", id="empty-string"),
        pytest.param("  ", id="blank-string"),
        pytest.param([], id="empty-parts"),
        pytest.param([{"type": "text", "text": "  "}], id="blank-text-part"),
    ],
)
@pytest.mark.parametrize("with_existing_session", [True, False], ids=["existing-session", "new-session"])
async def test_websocket_rejects_reference_only_empty_message(
    websocket_runtime: _Runtime,
    monkeypatch: pytest.MonkeyPatch,
    message: str | list[dict[str, str]],
    with_existing_session: bool,
) -> None:
    runtime = websocket_runtime
    session_id = "ws-message-reference-empty-input"
    if with_existing_session:
        await _seed_sessions(runtime, [(session_id, "owner", "ws")])
    _hold_stream(monkeypatch)
    invalid_payload = _reference_payload("quoted source", "quoted quote", str(runtime.owner_file))
    valid_payload = _reference_payload("valid quoted source", "valid quoted quote", str(runtime.owner_file))
    valid_references = _reference_models(valid_payload)
    socket, task = await _open_socket(uid="owner", is_superuser=False)
    try:
        async with runtime.factory() as db:
            before_sessions = list((await db.execute(select(ChatSession).order_by(ChatSession.session_id))).scalars().all())
            before_messages = list((await db.execute(select(Message).order_by(Message.id))).scalars().all())
            before_works = list((await db.execute(select(SessionReplyWorkItem).order_by(SessionReplyWorkItem.id))).scalars().all())

        request_id = "reference-only-invalid-request"
        invalid_request = {
            "message": message,
            "message_references": invalid_payload,
            "request_id": request_id,
        }
        if with_existing_session:
            invalid_request["session_id"] = session_id
        await socket.feed(invalid_request)
        error = await socket.wait_for(lambda event: event.get("type") == "error" and event.get("request_id") == request_id)
        assert error["type"] == "error"
        assert error["request_id"] == request_id
        assert error["message"] == t(ERR_CHAT_MESSAGE_OR_ATTACHMENTS_REQUIRED)

        async with runtime.factory() as db:
            after_error_sessions = list((await db.execute(select(ChatSession).order_by(ChatSession.session_id))).scalars().all())
            after_error_messages = list((await db.execute(select(Message).order_by(Message.id))).scalars().all())
            after_error_works = list((await db.execute(select(SessionReplyWorkItem).order_by(SessionReplyWorkItem.id))).scalars().all())
        assert [item.session_id for item in after_error_sessions] == [item.session_id for item in before_sessions]
        assert [item.id for item in after_error_messages] == [item.id for item in before_messages]
        assert [item.id for item in after_error_works] == [item.id for item in before_works]

        valid_request_id = "reference-only-valid-request"
        valid_request: dict[str, Any] = {
            "message": "",
            "attachments": [str(runtime.owner_file)],
            "message_references": valid_payload,
            "request_id": valid_request_id,
        }
        if with_existing_session:
            valid_request["session_id"] = session_id
        await socket.feed(valid_request)
        created_session_id = None
        if not with_existing_session:
            created = await socket.wait_for(lambda event: event.get("type") == "session_id" and event.get("request_id") == valid_request_id)
            created_session_id = created["session_id"]
        accepted = await socket.wait_for(lambda event: event.get("type") == "input_accepted" and event.get("request_id") == valid_request_id)
        assert accepted["type"] == "input_accepted"
        assert accepted["submission_status"] == "accepted"
        valid_session_id = session_id if with_existing_session else created_session_id
        assert valid_session_id is not None
        assert accepted["session_id"] == valid_session_id
    finally:
        await _close_socket(socket, task)

    async with runtime.factory() as db:
        sessions = list((await db.execute(select(ChatSession).order_by(ChatSession.session_id))).scalars().all())
        messages = list((await db.execute(select(Message).order_by(Message.id))).scalars().all())
        works = list((await db.execute(select(SessionReplyWorkItem).order_by(SessionReplyWorkItem.id))).scalars().all())
    if with_existing_session:
        assert [item.session_id for item in sessions] == [item.session_id for item in before_sessions]
    if not with_existing_session:
        assert len(sessions) == len(before_sessions) + 1
        assert valid_session_id in [item.session_id for item in sessions]
    assert len(messages) == len(before_messages) + 1
    assert len(works) == len(before_works) + 1
    saved_message = messages[-1]
    saved_work = works[-1]
    assert saved_message.session_id == valid_session_id
    assert saved_message.content == ""
    assert saved_message.attachments == [str(runtime.owner_file)]
    assert saved_message.message_references == serialize_message_references(valid_references)
    assert saved_work.session_id == valid_session_id
    assert saved_work.uid == "owner"
    assert saved_work.profile_id == runtime.owner_profile_id
    assert saved_work.source_id == str(saved_message.id)
    assert runtime.notifier._queues == {}


@pytest.mark.asyncio
async def test_websocket_rejects_malformed_references_without_breaking_subscription(
    websocket_runtime: _Runtime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = websocket_runtime
    session_id = "ws-message-reference-malformed"
    await _seed_sessions(runtime, [(session_id, "owner", "ws")])
    _hold_stream(monkeypatch)
    malformed_payloads = [
        {
            "message": "invalid overall",
            "message_references": {"user_message": "invalid", "quoted_messages": []},
        },
        {
            "message": "invalid quoted messages",
            "message_references": [{"user_message": "invalid", "quoted_messages": {}}],
        },
        {
            "message": "invalid role",
            "message_references": [{"user_message": "invalid", "quoted_messages": [{"role": "moderator"}]}],
        },
        {
            "message": "invalid attachment type",
            "message_references": [
                {
                    "user_message": "invalid",
                    "quoted_messages": [{"attachments": [{"type": "video", "path": str(runtime.owner_file)}]}],
                }
            ],
        },
        {
            "message": "invalid attachment path",
            "message_references": [
                {
                    "user_message": "invalid",
                    "quoted_messages": [{"attachments": [{"type": "file", "path": None}]}],
                }
            ],
        },
    ]
    socket, task = await _open_socket(uid="owner", is_superuser=False)
    try:
        await socket.feed(
            {
                "message": "subscription setup",
                "session_id": session_id,
                "request_id": "reference-malformed-setup",
            }
        )
        setup_accepted = await socket.wait_for_request("reference-malformed-setup")
        assert setup_accepted["type"] == "input_accepted"
        before = await _snapshot_session(runtime, session_id)

        for index, payload in enumerate(malformed_payloads):
            request_id = f"reference-malformed-{index}"
            await socket.feed({**payload, "session_id": session_id, "request_id": request_id})
            error = await socket.wait_for_request(request_id)
            assert error["type"] == "error"
            assert error["request_id"] == request_id
            assert error["session_id"] == session_id
            assert await _snapshot_session(runtime, session_id) == before

        marker = {
            "type": "reference-subscription-marker",
            "session_id": session_id,
            "marker_id": "reference-subscription-marker",
        }
        await runtime.notifier._notify_local("owner", session_id, marker, event_sequence_no=1)
        assert await socket.wait_for(lambda event: event.get("marker_id") == marker["marker_id"]) == {**marker, "event_sequence_no": 1}

        await socket.feed(
            {
                "message": "after malformed references",
                "session_id": session_id,
                "request_id": "reference-after-malformed",
            }
        )
        accepted = await socket.wait_for_request("reference-after-malformed")
        assert accepted["type"] == "input_accepted"
        assert accepted["submission_status"] == "queued"
        queued = await socket.wait_for(lambda event: event.get("type") == "input_queued" and event.get("request_id") == "reference-after-malformed")
        assert queued["work_id"] == accepted["work_id"]
    finally:
        await _close_socket(socket, task)

    after = await _snapshot_session(runtime, session_id)
    assert len(after[0]) == len(before[0]) + 1
    assert len(after[1]) == len(before[1]) + 1
    assert runtime.notifier._queues == {}


@pytest.mark.asyncio
async def test_websocket_reference_media_uses_session_owner_for_admin_submission(
    websocket_runtime: _Runtime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = websocket_runtime
    session_id = "ws-message-reference-owner-media"
    await _seed_sessions(runtime, [(session_id, "owner", "ws")])
    _hold_stream(monkeypatch)
    payload = _reference_payload("owner media source", "owner media quote", str(runtime.owner_file))
    references = _reference_models(payload)
    before = await _snapshot_session(runtime, session_id)

    other_socket, other_task = await _open_socket(uid="other", is_superuser=False)
    try:
        await other_socket.feed(
            {
                "message": "other user input",
                "attachments": [str(runtime.owner_file)],
                "message_references": payload,
                "session_id": session_id,
                "request_id": "reference-other-user-request",
            }
        )
        other_error = await other_socket.wait_for_request("reference-other-user-request")
        _permission_error(other_error, session_id=session_id, request_id="reference-other-user-request")
    finally:
        await _close_socket(other_socket, other_task)
    assert await _snapshot_session(runtime, session_id) == before

    admin_socket, admin_task = await _open_socket(uid="admin", is_superuser=True)
    try:
        await admin_socket.feed(
            {
                "message": "admin owner-bound input",
                "attachments": [str(runtime.owner_file)],
                "message_references": payload,
                "session_id": session_id,
                "request_id": "reference-admin-request",
            }
        )
        accepted = await admin_socket.wait_for_request("reference-admin-request")
        assert accepted["type"] == "input_accepted"
        assert accepted["submission_status"] == "accepted"
    finally:
        await _close_socket(admin_socket, admin_task)

    async with runtime.factory() as db:
        session = await db.get(ChatSession, session_id)
        messages = list((await db.execute(select(Message).where(Message.session_id == session_id).order_by(Message.id))).scalars().all())
        works = list((await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.session_id == session_id).order_by(SessionReplyWorkItem.sequence_no))).scalars().all())
    assert session is not None
    assert session.uid == "owner"
    assert len(messages) == len(works) == 1
    saved_message = messages[0]
    assert saved_message.uid == "owner"
    assert saved_message.profile_id == runtime.owner_profile_id
    assert saved_message.content == "admin owner-bound input"
    assert saved_message.attachments == [str(runtime.owner_file)]
    assert saved_message.message_references == serialize_message_references(references)
    assert works[0].uid == "owner"
    assert works[0].profile_id == runtime.owner_profile_id
    assert works[0].source_id == str(saved_message.id)

    persisted_message = InternalMessage.from_user_input(
        id=saved_message.id,
        content=saved_message.content,
        attachments=saved_message.attachments,
        message_references=load_message_references(saved_message.message_references),
        type=saved_message.type,
    )
    tool_config = ToolConfig()
    await prepare_message_reference_inputs(
        [persisted_message],
        uid="owner",
        image_understanding=False,
        tool_config=tool_config,
    )
    assert persisted_message.reference_attachment_inputs is not None
    assert len(persisted_message.reference_attachment_inputs) == 1
    owner_input = persisted_message.reference_attachment_inputs[0]
    assert owner_input.status == "attached"
    assert owner_input.part is not None
    assert getattr(owner_input.part, "path", None) == str(runtime.owner_file)

    for uid in ("admin", "other"):
        unavailable_message = persisted_message.model_copy(deep=True)
        await prepare_message_reference_inputs(
            [unavailable_message],
            uid=uid,
            image_understanding=False,
            tool_config=tool_config,
        )
        assert unavailable_message.reference_attachment_inputs is not None
        assert len(unavailable_message.reference_attachment_inputs) == 1
        unavailable_input = unavailable_message.reference_attachment_inputs[0]
        assert unavailable_input.status == "unavailable"
        assert unavailable_input.part is None

    assert runtime.notifier._queues == {}


@pytest.mark.asyncio
async def test_websocket_chat_adapter_persists_message_references_with_real_queue(
    websocket_runtime: _Runtime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = websocket_runtime
    session_id = "ws-message-reference-adapter"
    await _seed_sessions(runtime, [(session_id, "owner", "ws")])
    payload = _reference_payload("adapter source", "adapter quote")
    references = _reference_models(payload)

    async def completed_stream(work_id: int, *_args: Any, **_kwargs: Any):
        yield {
            "type": "done",
            "session_id": session_id,
            "work_id": work_id,
            "response": {"work_id": work_id},
        }

    monkeypatch.setattr(session_reply_queue_manager, "wait_for_stream", completed_stream)

    async with runtime.factory() as db:
        events = [
            event
            async for event in ws_chat_adapter.chat(
                db,
                "adapter content",
                uid="owner",
                session_id=session_id,
                attachments=[str(runtime.owner_file)],
                request_id="reference-adapter-request",
                message_references=references,
            )
        ]
    assert events[0]["type"] == "input_accepted"
    assert events[0]["request_id"] == "reference-adapter-request"
    assert events[-1]["type"] == "done"
    assert events[-1]["request_id"] == "reference-adapter-request"

    messages, works = await _load_session_rows(runtime, session_id)
    assert len(messages) == len(works) == 1
    assert messages[0].uid == "owner"
    assert messages[0].content == "adapter content"
    assert messages[0].attachments == [str(runtime.owner_file)]
    assert messages[0].message_references == serialize_message_references(references)
    assert works[0].uid == "owner"
    assert works[0].profile_id == runtime.owner_profile_id
    assert works[0].source_id == str(messages[0].id)
