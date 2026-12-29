"""验证微信消息转换结果与消息平台快照保存、引用还原的实际衔接。"""

import json
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlmodel import select

import app.adapters.weixin_openclaw.adapter as weixin_adapter_module
import app.core.message_platforms.notifier as message_platform_notifier
import app.core.message_platforms.outbound_text as outbound_text_module
from app.adapters.weixin_openclaw.constants import TEXT_ITEM_TYPE
from app.adapters.weixin_openclaw.message import (
    build_session_id,
    convert_inbound_message,
    merge_message_pair,
)
from app.adapters.weixin_openclaw.response import convert_send_receipt
from app.core.constants import SESSION_REPLY_WORK_CLAIM_INFO_KEY
from app.core.crud.message_platform.message import message_platform_message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.message_platforms.manager import MessagePlatformPollingManager
from app.core.message_platforms.message_reference import resolve_message_references
from app.core.message_platforms.weixin_openclaw import WeixinOpenClawPlatformHandler
from app.core.session_reply_queue import executor_replies
from app.core.utils.message_references import load_message_references
from app.models.message import InternalMessage, Message, MessageRole, MessageType
from app.models.message_platform import MessagePlatform, MessagePlatformType
from app.models.message_platform_message import MessagePlatformMessage as StoredPlatformMessage
from app.models.message_platform_message import MessagePlatformMessageDirection
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplyWorkItem
from app.models.user import User
from app.schemas.message_platform import MessagePlatformMessage as PlatformMessagePayload
from tests.integration.chat.test_message_references_workflow import _patch_database, _patch_model_http
from tests.integration.message_platforms.test_message_platform_session_settings import EXTERNAL_USER as _PLATFORM_EXTERNAL_USER
from tests.integration.message_platforms.test_message_platform_session_settings import SESSION_ID as _PLATFORM_SESSION_ID
from tests.integration.message_platforms.test_message_platform_session_settings import UID as _PLATFORM_UID
from tests.integration.message_platforms.test_message_platform_session_settings import _patch_runtime_database, _seed_platform_data

_DATABASE_TABLES = (
    User.__table__,
    MessagePlatform.__table__,
    ChatSession.__table__,
    Message.__table__,
    StoredPlatformMessage.__table__,
)
_UID = "weixin-reference-owner"
_PLATFORM_ID = 1
_PEER_A = "weixin-peer-a"
_PEER_B = "weixin-peer-b"
_HISTORY_EXTERNAL_MESSAGE_ID = "weixin-history-user"
_HISTORY_TEXT = "此前用户历史原文"
_CURRENT_PREFIX = "当前普通前导消息"
_CONTEXT_TOKEN = "weixin-current-context-token"


async def _seed_database(factory: async_sessionmaker[AsyncSession]) -> None:
    """创建消息快照测试所需的用户、微信平台和两个已绑定会话。"""
    async with factory() as db:
        db.add_all(
            [
                User(uid=_UID, username="weixin_reference_owner"),
                MessagePlatform(
                    id=_PLATFORM_ID,
                    name="weixin-reference-platform",
                    platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                    uid=_UID,
                ),
                ChatSession(
                    session_id=build_session_id(_PEER_A),
                    uid=_UID,
                    source="weixin-openclaw",
                    message_platform_id=_PLATFORM_ID,
                    message_platform_user_id=_PEER_A,
                ),
                ChatSession(
                    session_id=build_session_id(_PEER_B),
                    uid=_UID,
                    source="weixin-openclaw",
                    message_platform_id=_PLATFORM_ID,
                    message_platform_user_id=_PEER_B,
                ),
            ]
        )
        await db.commit()


def _build_reference_item(
    external_message_id: str | None,
    *,
    content: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """构造微信引用项，并按参数决定是否携带引用原文和标题。"""
    message_item: dict[str, Any] = {}
    if external_message_id is not None:
        message_item["msg_id"] = external_message_id
    if content is not None:
        message_item["text_item"] = {"text": content}
    ref_msg: dict[str, Any] = {"message_item": message_item}
    if external_message_id is not None:
        ref_msg["svr_id"] = external_message_id
    if title is not None:
        ref_msg["title"] = title
    return {"type": TEXT_ITEM_TYPE, "ref_msg": ref_msg}


def _build_inbound_payload(
    peer_id: str,
    *,
    message_id: str | None = None,
    text: str | None = None,
    context_token: str | None = None,
    references: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    """构造仅包含文本和引用的微信入站协议消息。"""
    item_list: list[dict[str, Any]] = []
    if text is not None:
        item_list.append({"type": TEXT_ITEM_TYPE, "text_item": {"text": text}})
    item_list.extend(references)
    payload: dict[str, Any] = {"from_user_id": peer_id, "item_list": item_list}
    if message_id is not None:
        payload["message_id"] = message_id
    if context_token is not None:
        payload["context_token"] = context_token
    return payload


async def _save_converted_message(
    db: AsyncSession,
    *,
    payload: PlatformMessagePayload,
    session_id: str,
    direction: MessagePlatformMessageDirection = MessagePlatformMessageDirection.INBOUND,
) -> StoredPlatformMessage:
    """通过真实 CRUD 保存转换快照，并关联到对应会话和内部消息。"""
    stored = await message_platform_message_crud.save(
        db,
        uid=_UID,
        platform_id=_PLATFORM_ID,
        direction=direction,
        message=payload,
    )
    assert stored is not None
    assert stored.id is not None

    content = payload.message.content if isinstance(payload.message.content, str) else None
    internal_message = Message(
        session_id=session_id,
        uid=_UID,
        role=payload.message.role,
        type=payload.message.type or MessageType.TEXT,
        content=content,
        profile_id=1,
    )
    db.add(internal_message)
    await db.flush()
    assert internal_message.id is not None
    assert (
        await message_platform_message_crud.link_internal_message(
            db,
            uid=_UID,
            platform_id=_PLATFORM_ID,
            record_id=stored.id,
            session_id=session_id,
            internal_message_id=internal_message.id,
        )
        is True
    )
    return stored


async def _save_historical_platform_message(
    factory: async_sessionmaker[AsyncSession],
    *,
    uid: str,
    platform_id: int,
    session_id: str,
    profile_id: int,
    payload: PlatformMessagePayload,
) -> StoredPlatformMessage:
    """通过真实快照 CRUD 保存一条仅含用户正文的历史平台消息。"""
    async with factory() as db:
        stored = await message_platform_message_crud.save(
            db,
            uid=uid,
            platform_id=platform_id,
            direction=MessagePlatformMessageDirection.INBOUND,
            message=payload,
        )
        assert stored is not None
        assert stored.id is not None
        content = payload.message.content if isinstance(payload.message.content, str) else None
        internal_message = Message(
            session_id=session_id,
            uid=uid,
            role=payload.message.role,
            type=payload.message.type or MessageType.TEXT,
            content=content,
            profile_id=profile_id,
            is_processed=True,
        )
        db.add(internal_message)
        await db.flush()
        assert internal_message.id is not None
        assert await message_platform_message_crud.link_internal_message(
            db,
            uid=uid,
            platform_id=platform_id,
            record_id=stored.id,
            session_id=session_id,
            internal_message_id=internal_message.id,
        )
        await db.commit()
        await db.refresh(stored)
        return stored


@pytest.mark.asyncio
async def test_converted_inbound_and_send_receipt_snapshots_resolve_id_only_references(database_factory) -> None:
    """验证微信入站和实际发送片段落库后可还原用户、助手引用的全部归属字段。"""
    user_text = "user original text"
    full_model_reply = "full model reply with unrelated context"
    sent_fragment = "actual sent fragment"

    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        await _seed_database(factory)
        inbound = await convert_inbound_message(
            None,
            _build_inbound_payload(
                _PEER_A,
                message_id="weixin-user-message",
                text=user_text,
            ),
        )
        assert inbound is not None

        receipt = convert_send_receipt(
            {"ret": 0, "message_id": "weixin-assistant-message"},
            user_id=_PEER_A,
            message=InternalMessage(role=MessageRole.ASSISTANT, content=sent_fragment),
            account_id="weixin-bot-account",
        )
        assert receipt.success is True
        assert len(receipt.messages) == 1
        assert receipt.messages[0].message.content == sent_fragment

        async with factory() as db:
            user_record = await _save_converted_message(
                db,
                payload=inbound.platform_messages[0],
                session_id=inbound.session_id,
            )
            assistant_record = await _save_converted_message(
                db,
                payload=receipt.messages[0],
                session_id=inbound.session_id,
                direction=MessagePlatformMessageDirection.OUTBOUND,
            )
            assert assistant_record.internal_message_id is not None
            assistant_message = await db.get(Message, assistant_record.internal_message_id)
            assert assistant_message is not None
            assistant_message.content = full_model_reply
            db.add(assistant_message)
            await db.commit()
            assert user_record.id is not None
            assert assistant_record.id is not None

        reference_message = await convert_inbound_message(
            None,
            _build_inbound_payload(
                _PEER_A,
                references=(
                    _build_reference_item("weixin-user-message"),
                    _build_reference_item("weixin-assistant-message"),
                ),
            ),
        )
        assert reference_message is not None
        references = reference_message.platform_messages[0].references
        assert [reference.content for reference in references] == [None, None]
        assert [reference.role for reference in references] == [None, None]

        async with factory() as db:
            resolved = await resolve_message_references(
                db,
                uid=_UID,
                platform_id=_PLATFORM_ID,
                external_conversation_id=_PEER_A,
                references=references,
            )

    assert [
        (
            reference.content,
            reference.role,
            reference.external_sender_id,
            reference.external_conversation_id,
        )
        for reference in resolved
    ] == [
        (user_text, MessageRole.USER, _PEER_A, _PEER_A),
        (sent_fragment, MessageRole.ASSISTANT, "weixin-bot-account", _PEER_A),
    ]


@pytest.mark.asyncio
async def test_converted_inline_reference_content_preserves_text_and_empty_text(database_factory) -> None:
    """验证微信随包原文优先于查询，空正文、未知角色和独立标题均保持原值。"""
    converted = await convert_inbound_message(
        None,
        _build_inbound_payload(
            _PEER_A,
            references=(
                _build_reference_item(
                    "inline-message",
                    content="inline original text",
                    title="inline title",
                ),
                _build_reference_item(
                    "inline-empty-message",
                    content="",
                    title="empty title",
                ),
            ),
        ),
    )
    assert converted is not None
    references = converted.platform_messages[0].references

    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True) as factory:
        async with factory() as db:
            resolved = await resolve_message_references(
                db,
                uid="unbound-owner",
                platform_id=999,
                external_conversation_id=_PEER_A,
                references=references,
            )

    assert [
        (
            reference.external_message_id,
            reference.content,
            reference.role,
            reference.external_sender_id,
            reference.external_conversation_id,
            reference.title,
        )
        for reference in resolved
    ] == [
        (
            "inline-message",
            "inline original text",
            None,
            None,
            _PEER_A,
            "inline title",
        ),
        (
            "inline-empty-message",
            "",
            None,
            None,
            _PEER_A,
            "empty title",
        ),
    ]


@pytest.mark.asyncio
async def test_merged_converted_messages_save_each_platform_snapshot_in_order(database_factory) -> None:
    """验证合并消息仍按平台快照逐条保存，并保留每条消息自己的正文和引用顺序。"""
    first_text = "first converted message"
    second_text = "second converted message"
    first = await convert_inbound_message(
        None,
        _build_inbound_payload(
            _PEER_A,
            message_id="merged-message-one",
            text=first_text,
            references=(
                _build_reference_item("first-reference-one"),
                _build_reference_item("first-reference-two"),
            ),
        ),
    )
    second = await convert_inbound_message(
        None,
        _build_inbound_payload(
            _PEER_A,
            message_id="merged-message-two",
            text=second_text,
            references=(
                _build_reference_item("second-reference-one"),
                _build_reference_item("second-reference-two"),
            ),
        ),
    )
    assert first is not None
    assert second is not None

    merged = merge_message_pair(first, second)
    assert [message.external_message_id for message in merged.platform_messages] == [
        "merged-message-one",
        "merged-message-two",
    ]

    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        await _seed_database(factory)
        async with factory() as db:
            for platform_message in merged.platform_messages:
                await _save_converted_message(
                    db,
                    payload=platform_message,
                    session_id=merged.session_id,
                )
            await db.commit()

        async with factory() as db:
            first_record = await message_platform_message_crud.get_by_external_id(
                db,
                uid=_UID,
                platform_id=_PLATFORM_ID,
                external_conversation_id=_PEER_A,
                external_message_id="merged-message-one",
            )
            second_record = await message_platform_message_crud.get_by_external_id(
                db,
                uid=_UID,
                platform_id=_PLATFORM_ID,
                external_conversation_id=_PEER_A,
                external_message_id="merged-message-two",
            )

    assert first_record is not None
    assert second_record is not None
    assert first_record.message["content"] == first_text
    assert second_record.message["content"] == second_text
    assert [item["external_message_id"] for item in first_record.references] == [
        "first-reference-one",
        "first-reference-two",
    ]
    assert [item["external_message_id"] for item in second_record.references] == [
        "second-reference-one",
        "second-reference-two",
    ]


@pytest.mark.asyncio
async def test_same_weixin_message_id_isolated_by_peer_conversation(database_factory) -> None:
    """验证同一微信消息标识在不同 peer 对话中独立保存并按对话还原。"""
    shared_message_id = "same-weixin-message-id"
    peer_texts = ((_PEER_A, "peer a original"), (_PEER_B, "peer b original"))

    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        await _seed_database(factory)
        async with factory() as db:
            for peer_id, text in peer_texts:
                converted = await convert_inbound_message(
                    None,
                    _build_inbound_payload(
                        peer_id,
                        message_id=shared_message_id,
                        text=text,
                    ),
                )
                assert converted is not None
                await _save_converted_message(
                    db,
                    payload=converted.platform_messages[0],
                    session_id=converted.session_id,
                )
            await db.commit()

        reference_messages = {}
        for peer_id, _text in peer_texts:
            reference_message = await convert_inbound_message(
                None,
                _build_inbound_payload(
                    peer_id,
                    references=(_build_reference_item(shared_message_id),),
                ),
            )
            assert reference_message is not None
            reference_messages[peer_id] = reference_message.platform_messages[0].references

        async with factory() as db:
            peer_a_record = await message_platform_message_crud.get_by_external_id(
                db,
                uid=_UID,
                platform_id=_PLATFORM_ID,
                external_conversation_id=_PEER_A,
                external_message_id=shared_message_id,
            )
            peer_b_record = await message_platform_message_crud.get_by_external_id(
                db,
                uid=_UID,
                platform_id=_PLATFORM_ID,
                external_conversation_id=_PEER_B,
                external_message_id=shared_message_id,
            )
            peer_a_resolved = await resolve_message_references(
                db,
                uid=_UID,
                platform_id=_PLATFORM_ID,
                external_conversation_id=_PEER_A,
                references=reference_messages[_PEER_A],
            )
            peer_b_resolved = await resolve_message_references(
                db,
                uid=_UID,
                platform_id=_PLATFORM_ID,
                external_conversation_id=_PEER_B,
                references=reference_messages[_PEER_B],
            )

    assert peer_a_record is not None
    assert peer_b_record is not None
    assert peer_a_record.id != peer_b_record.id
    assert peer_a_record.message["content"] == "peer a original"
    assert peer_b_record.message["content"] == "peer b original"
    assert (
        peer_a_resolved[0].content,
        peer_a_resolved[0].role,
        peer_a_resolved[0].external_sender_id,
        peer_a_resolved[0].external_conversation_id,
    ) == ("peer a original", MessageRole.USER, _PEER_A, _PEER_A)
    assert (
        peer_b_resolved[0].content,
        peer_b_resolved[0].role,
        peer_b_resolved[0].external_sender_id,
        peer_b_resolved[0].external_conversation_id,
    ) == ("peer b original", MessageRole.USER, _PEER_B, _PEER_B)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            {
                "reference": None,
                "current_message_id": "ordinary-current-message",
                "current_text": "ordinary current text",
                "expected_content": "ordinary current text",
            },
            id="ordinary-without-reference",
        ),
        pytest.param(
            {
                "reference": {
                    "external_message_id": _HISTORY_EXTERNAL_MESSAGE_ID,
                    "content": None,
                    "title": None,
                },
                "current_message_id": "id-reference-current-message",
                "current_text": "当前引用正文",
                "expected_content": f"{_CURRENT_PREFIX}\n当前引用正文",
                "expected_quote_content": _HISTORY_TEXT,
                "expected_quote_role": MessageRole.USER.value,
                "expected_quote_title": None,
                "expected_content_available": True,
            },
            id="id-only-user-history",
        ),
        pytest.param(
            {
                "reference": {
                    "external_message_id": None,
                    "content": "inline quoted text",
                    "title": "inline title",
                },
                "current_message_id": "inline-reference-current-message",
                "current_text": "当前随包引用正文",
                "expected_content": f"{_CURRENT_PREFIX}\n当前随包引用正文",
                "expected_quote_content": "inline quoted text",
                "expected_quote_role": None,
                "expected_quote_title": "inline title",
                "expected_content_available": True,
            },
            id="inline-without-id",
        ),
        pytest.param(
            {
                "reference": {
                    "external_message_id": None,
                    "content": "",
                    "title": "empty inline title",
                },
                "current_message_id": "inline-empty-reference-current-message",
                "current_text": "当前空引用正文",
                "expected_content": f"{_CURRENT_PREFIX}\n当前空引用正文",
                "expected_quote_content": "",
                "expected_quote_role": None,
                "expected_quote_title": "empty inline title",
                "expected_content_available": True,
            },
            id="inline-empty-content",
        ),
        pytest.param(
            {
                "reference": {
                    "external_message_id": "missing-reference-message",
                    "content": None,
                    "title": "missing reference title",
                },
                "current_message_id": "missing-reference-current-message",
                "current_text": "未知引用当前正文",
                "expected_content": f"{_CURRENT_PREFIX}\n未知引用当前正文",
                "expected_quote_content": None,
                "expected_quote_role": None,
                "expected_quote_title": "missing reference title",
                "expected_content_available": False,
            },
            id="id-not-found-with-title",
        ),
        pytest.param(
            {
                "reference": {
                    "external_message_id": None,
                    "content": "引用正文而当前正文为空",
                    "title": "empty-current title",
                },
                "current_message_id": "empty-current-reference-message",
                "current_text": "",
                "expected_content": _CURRENT_PREFIX,
                "expected_quote_content": "引用正文而当前正文为空",
                "expected_quote_role": None,
                "expected_quote_title": "empty-current title",
                "expected_content_available": True,
            },
            id="empty-current-text-with-reference",
        ),
    ],
)
async def test_real_weixin_poll_merge_handler_queue_and_openai_reference_payload(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    case: dict[str, Any],
) -> None:
    """验证微信轮询、合并、平台处理、真实队列到 OpenAI 载荷的用户引用完整链路。"""
    reference = case["reference"]
    current_message_id = case["current_message_id"]
    current_text = case["current_text"]
    expected_platform_texts = [current_text]
    expected_external_message_ids = [current_message_id]
    raw_messages = [
        _build_inbound_payload(
            _PLATFORM_EXTERNAL_USER,
            message_id=current_message_id,
            text=current_text,
            context_token=_CONTEXT_TOKEN,
            references=(() if reference is None else (_build_reference_item(**reference),)),
        )
    ]
    if reference is not None:
        raw_messages.insert(
            0,
            _build_inbound_payload(
                _PLATFORM_EXTERNAL_USER,
                message_id=f"{current_message_id}-prefix",
                text=_CURRENT_PREFIX,
                context_token=_CONTEXT_TOKEN,
            ),
        )
        expected_platform_texts = [_CURRENT_PREFIX, current_text]
        expected_external_message_ids = [f"{current_message_id}-prefix", current_message_id]

    async with database_factory(wal=True, foreign_keys=True) as factory:
        _patch_runtime_database(monkeypatch, factory)
        data = await _seed_platform_data(
            factory,
            stream_llm_request=False,
            session_settings={"enable_markdown": False},
        )
        _patch_database(monkeypatch, factory)
        payloads = _patch_model_http(monkeypatch)

        async with factory() as db:
            db.add(
                ChatSession(
                    session_id=_PLATFORM_SESSION_ID,
                    uid=_PLATFORM_UID,
                    profile_id=data["primary_profile_id"],
                    source="weixin-openclaw",
                    message_platform_id=data["platform_id"],
                    message_platform_user_id=_PLATFORM_EXTERNAL_USER,
                    stream_llm_request=False,
                    goal_mode=False,
                    max_turns=4,
                    enable_markdown=False,
                )
            )
            await db.commit()

        history = await convert_inbound_message(
            None,
            _build_inbound_payload(
                _PLATFORM_EXTERNAL_USER,
                message_id=_HISTORY_EXTERNAL_MESSAGE_ID,
                text=_HISTORY_TEXT,
            ),
        )
        assert history is not None
        assert len(history.platform_messages) == 1
        history_record = await _save_historical_platform_message(
            factory,
            uid=_PLATFORM_UID,
            platform_id=data["platform_id"],
            session_id=_PLATFORM_SESSION_ID,
            profile_id=data["primary_profile_id"],
            payload=history.platform_messages[0],
        )
        assert history_record.internal_message_id is not None

        handler = WeixinOpenClawPlatformHandler()
        async with factory() as db:
            platform = await db.get(MessagePlatform, data["platform_id"])
            assert platform is not None
            adapter = handler._build_adapter(platform)
            adapter_signature = handler._adapter_signature(platform)

        weixin_calls: list[tuple[str, str]] = []

        async def fake_request_json(method: str, endpoint: str, **_kwargs: Any) -> dict[str, Any]:
            """隔离微信 HTTP 边界并返回本案例的 getupdates 消息。"""
            weixin_calls.append((method, endpoint))
            return {"ret": 0, "get_updates_buf": "next-sync-buffer", "msgs": raw_messages}

        async def skip_session_title(*_args: Any, **_kwargs: Any) -> None:
            """隔离会话标题生成边界，保留消息分发本身。"""
            return None

        monkeypatch.setattr(adapter, "request_json", fake_request_json)
        monkeypatch.setattr(weixin_adapter_module, "generate_session_title_for_selected_profile", skip_session_title)

        polled_messages = await adapter.poll_messages_once()
        assert len(polled_messages) == (1 if reference is None else 2)
        message = polled_messages[0]
        if reference is not None:
            message = merge_message_pair(polled_messages[0], polled_messages[1])
        assert message.context_token == _CONTEXT_TOKEN
        assert [item.message.content for item in message.platform_messages] == expected_platform_texts
        assert message.text == case["expected_content"]

        await handler._handle_message(
            adapter,
            message,
            uid=_PLATFORM_UID,
            platform_id=data["platform_id"],
            adapter_signature=adapter_signature,
            use_stream_dispatch=False,
        )
        assert weixin_calls == [("POST", "ilink/bot/getupdates")]

        worker_id = "weixin-reference-worker"
        async with factory() as db:
            pending_messages = list(
                (
                    await db.execute(
                        select(Message)
                        .where(
                            Message.uid == _PLATFORM_UID,
                            Message.session_id == _PLATFORM_SESSION_ID,
                            Message.role == MessageRole.USER,
                            Message.is_processed.is_(False),
                        )
                        .order_by(Message.id)
                    )
                )
                .scalars()
                .all()
            )
            assert len(pending_messages) == 1
            current_message = pending_messages[0]
            assert current_message.id is not None
            assert current_message.content == case["expected_content"]

            history_message = await db.get(Message, history_record.internal_message_id)
            assert history_message is not None
            assert history_message.role == MessageRole.USER
            assert history_message.content == _HISTORY_TEXT

            works = list(
                (
                    await db.execute(
                        select(SessionReplyWorkItem).where(
                            SessionReplyWorkItem.uid == _PLATFORM_UID,
                            SessionReplyWorkItem.session_id == _PLATFORM_SESSION_ID,
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(works) == 1
            work = works[0]
            assert work.id is not None

            stored_platform_messages = []
            for external_message_id in expected_external_message_ids:
                stored = await message_platform_message_crud.get_by_external_id(
                    db,
                    uid=_PLATFORM_UID,
                    platform_id=data["platform_id"],
                    external_conversation_id=_PLATFORM_EXTERNAL_USER,
                    external_message_id=external_message_id,
                )
                assert stored is not None
                stored_platform_messages.append(stored)
            assert [stored.message["content"] for stored in stored_platform_messages] == expected_platform_texts
            assert all(stored.session_id == _PLATFORM_SESSION_ID and stored.internal_message_id == current_message.id for stored in stored_platform_messages)
            assert stored_platform_messages[0].references == []

            stored_references = load_message_references(current_message.message_references)
            if reference is None:
                assert stored_references is None
            else:
                assert stored_references is not None
                assert [item.user_message for item in stored_references] == [current_text]
                assert len(stored_references[0].quoted_messages) == 1
                assert stored_references[0].quoted_messages[0].content == case["expected_quote_content"]

            claimed = await session_reply_work_item_crud.claim_next(
                db,
                worker_id=worker_id,
                lease_seconds=300,
            )
            assert claimed is not None
            assert claimed.id == work.id
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed.id, worker_id)
            response = await executor_replies._execute_foreground(db, claimed, worker_id)
            assert response["choices"][0]["message"]["content"] == "模型回答"
            assert claimed.input_message_ids == [current_message.id]

            frozen_references = load_message_references((claimed.execution_state or {}).get("message_references"))
            if reference is None:
                assert frozen_references is None
            else:
                assert frozen_references is not None
                assert [item.user_message for item in frozen_references] == [current_text]

    assert len(payloads) == 1
    model_messages = payloads[0]["messages"]
    user_messages = [message for message in model_messages if message["role"] == MessageRole.USER.value]
    assert len(user_messages) == 2
    assert not any(message["role"] == MessageRole.ASSISTANT.value for message in model_messages)
    assert json.loads(user_messages[0]["content"])["user_message"] == _HISTORY_TEXT
    projected = json.loads(user_messages[-1]["content"])
    assert projected["user_message"] == case["expected_content"]

    if reference is None:
        assert "message_references" not in projected
    else:
        reference_group = projected["message_references"][0]
        assert set(reference_group) == {"user_message", "quoted_messages"}
        assert reference_group["user_message"] == current_text
        quoted_messages = reference_group["quoted_messages"]
        assert len(quoted_messages) == 1
        quoted_message = quoted_messages[0]
        assert quoted_message["role"] == case["expected_quote_role"]
        assert quoted_message["content"] == case["expected_quote_content"]
        assert quoted_message["title"] == case["expected_quote_title"]
        assert quoted_message["content_available"] is case["expected_content_available"]
        assert set(quoted_message) == {"role", "content", "title", "content_available"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            {
                "event_id": "short",
                "original_text": "短文本",
                "sent_parts": ("短文本",),
                "quote_index": 0,
                "fail_on_send": None,
                "refinement": False,
            },
            id="short-success",
        ),
        pytest.param(
            {
                "event_id": "newline-split",
                "original_text": "a" * 1800 + "\n" + "b" * 1800,
                "sent_parts": ("a" * 1800, "b" * 1800),
                "quote_index": 1,
                "fail_on_send": None,
                "refinement": False,
            },
            id="newline-split-second",
        ),
        pytest.param(
            {
                "event_id": "refined",
                "original_text": "c" * 3600,
                "sent_parts": ("模型回答",),
                "quote_index": 0,
                "fail_on_send": None,
                "refinement": True,
            },
            id="refined-no-newline",
        ),
        pytest.param(
            {
                "event_id": "second-fails",
                "original_text": "d" * 1800 + "\n" + "e" * 1800,
                "sent_parts": ("d" * 1800, "e" * 1800),
                "quote_index": 0,
                "fail_on_send": 2,
                "refinement": False,
            },
            id="second-send-fails",
        ),
    ],
)
async def test_weixin_actual_outbound_fragments_are_persisted_and_referenced(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    case: dict[str, Any],
) -> None:
    """验证实际微信出站片段持久化后可由新实例引用并传入模型。"""
    current_text = f"当前用户正文-{case['event_id']}"

    async with database_factory(wal=True, foreign_keys=True) as factory:
        _patch_runtime_database(monkeypatch, factory)
        data = await _seed_platform_data(
            factory,
            stream_llm_request=False,
            session_settings={"enable_markdown": False},
        )
        _patch_database(monkeypatch, factory)
        monkeypatch.setattr(outbound_text_module, "AsyncSessionLocal", factory)
        payloads = _patch_model_http(monkeypatch)

        async with factory() as db:
            db.add(
                ChatSession(
                    session_id=_PLATFORM_SESSION_ID,
                    uid=_PLATFORM_UID,
                    profile_id=data["primary_profile_id"],
                    source="weixin-openclaw",
                    message_platform_id=data["platform_id"],
                    message_platform_user_id=_PLATFORM_EXTERNAL_USER,
                    stream_llm_request=False,
                    goal_mode=False,
                    max_turns=4,
                    enable_markdown=False,
                )
            )
            await db.flush()
            original_message = Message(
                session_id=_PLATFORM_SESSION_ID,
                uid=_PLATFORM_UID,
                role=MessageRole.ASSISTANT,
                type=MessageType.TEXT,
                content=case["original_text"],
                profile_id=data["primary_profile_id"],
                is_processed=True,
            )
            db.add(original_message)
            await db.commit()
            assert original_message.id is not None
            original_message_id = original_message.id

        send_requests: list[dict[str, Any]] = []
        send_count = 0

        async def fake_request_json(_self: Any, method: str, endpoint: str, **kwargs: Any) -> dict[str, Any]:
            """隔离微信发送 HTTP 并为成功片段返回服务端消息标识。"""
            nonlocal send_count
            assert method == "POST"
            assert endpoint == "ilink/bot/sendmessage"
            send_count += 1
            payload = kwargs["payload"]
            assert isinstance(payload, dict)
            send_requests.append(payload)
            if case["fail_on_send"] == send_count:
                raise RuntimeError("simulated second fragment network failure")
            return {"ret": 0, "message_id": f"weixin-fragment-{send_count}"}

        async def skip_session_title(*_args: Any, **_kwargs: Any) -> None:
            """隔离会话标题生成边界并保留入站分发链路。"""
            return None

        monkeypatch.setattr(weixin_adapter_module.WeixinOpenClawAdapter, "request_json", fake_request_json)
        monkeypatch.setattr(weixin_adapter_module, "generate_session_title_for_selected_profile", skip_session_title)

        await message_platform_notifier.send_session_event(
            _PLATFORM_UID,
            _PLATFORM_SESSION_ID,
            {
                "event_id": f"weixin-outbound-reference-{case['event_id']}",
                "type": "proactive_reply",
                "content": case["original_text"],
                "message_id": original_message_id,
            },
        )

        handler = WeixinOpenClawPlatformHandler()
        manager = MessagePlatformPollingManager((handler,))
        assert await manager.process_outbox_batch() == 1

        attempted_parts = case["sent_parts"]
        if case["fail_on_send"] is not None:
            attempted_parts = case["sent_parts"][: case["fail_on_send"]]
        expected_sent_parts = case["sent_parts"]
        if case["fail_on_send"] is not None:
            expected_sent_parts = case["sent_parts"][: case["fail_on_send"] - 1]

        assert len(send_requests) == len(attempted_parts)
        assert [request["msg"]["item_list"] for request in send_requests] == [[{"type": TEXT_ITEM_TYPE, "text_item": {"text": text}}] for text in attempted_parts]

        async with factory() as db:
            snapshots = await message_platform_message_crud.list_by_internal_message(
                db,
                uid=_PLATFORM_UID,
                platform_id=data["platform_id"],
                internal_message_id=original_message_id,
            )
            assert [
                (
                    snapshot.external_message_id,
                    snapshot.external_conversation_id,
                    snapshot.message["content"],
                    snapshot.direction,
                    snapshot.session_id,
                    snapshot.internal_message_id,
                    snapshot.references,
                )
                for snapshot in snapshots
            ] == [
                (
                    f"weixin-fragment-{index}",
                    _PLATFORM_EXTERNAL_USER,
                    text,
                    MessagePlatformMessageDirection.OUTBOUND,
                    _PLATFORM_SESSION_ID,
                    original_message_id,
                    [],
                )
                for index, text in enumerate(expected_sent_parts, start=1)
            ]
            stored_original = await db.get(Message, original_message_id)
            assert stored_original is not None
            assert stored_original.content == case["original_text"]

        reference_id = f"weixin-fragment-{case['quote_index'] + 1}"
        input_message_id = f"weixin-reference-input-{case['event_id']}"
        async with factory() as db:
            platform = await db.get(MessagePlatform, data["platform_id"])
            assert platform is not None
            adapter = handler._build_adapter(platform)
            adapter_signature = handler._adapter_signature(platform)

        reference_message = await adapter.convert_message(
            _build_inbound_payload(
                _PLATFORM_EXTERNAL_USER,
                message_id=input_message_id,
                text=current_text,
                context_token="context-token",
                references=(
                    {
                        "type": TEXT_ITEM_TYPE,
                        "ref_msg": {"svr_id": reference_id},
                    },
                ),
            )
        )
        assert reference_message is not None
        assert len(reference_message.platform_messages) == 1
        assert len(reference_message.platform_messages[0].references) == 1
        assert reference_message.platform_messages[0].references[0].content is None
        assert reference_message.platform_messages[0].references[0].external_message_id == reference_id

        await handler._handle_message(
            adapter,
            reference_message,
            uid=_PLATFORM_UID,
            platform_id=data["platform_id"],
            adapter_signature=adapter_signature,
            use_stream_dispatch=False,
        )
        await adapter.close()

        worker_id = f"weixin-reference-worker-{case['event_id']}"
        async with factory() as db:
            pending_messages = list(
                (
                    await db.execute(
                        select(Message).where(
                            Message.uid == _PLATFORM_UID,
                            Message.session_id == _PLATFORM_SESSION_ID,
                            Message.role == MessageRole.USER,
                            Message.type == MessageType.TEXT,
                            Message.is_processed.is_(False),
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(pending_messages) == 1
            current_message = pending_messages[0]
            assert current_message.id is not None
            assert current_message.content == current_text

            works = list(
                (
                    await db.execute(
                        select(SessionReplyWorkItem).where(
                            SessionReplyWorkItem.uid == _PLATFORM_UID,
                            SessionReplyWorkItem.session_id == _PLATFORM_SESSION_ID,
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(works) == 1
            work = works[0]
            assert work.id is not None

            inbound_snapshot = await message_platform_message_crud.get_by_external_id(
                db,
                uid=_PLATFORM_UID,
                platform_id=data["platform_id"],
                external_conversation_id=_PLATFORM_EXTERNAL_USER,
                external_message_id=input_message_id,
            )
            assert inbound_snapshot is not None
            assert inbound_snapshot.internal_message_id == current_message.id
            assert inbound_snapshot.references[0]["external_message_id"] == reference_id

            claimed = await session_reply_work_item_crud.claim_next(
                db,
                worker_id=worker_id,
                lease_seconds=300,
            )
            assert claimed is not None
            assert claimed.id == work.id
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed.id, worker_id)
            response = await executor_replies._execute_foreground(db, claimed, worker_id)
            assert response["choices"][0]["message"]["content"] == "模型回答"

        assert len(payloads) == (2 if case["refinement"] else 1)
        model_messages = payloads[-1]["messages"]
        user_messages = [message for message in model_messages if message["role"] == MessageRole.USER.value]
        assert user_messages
        projected = json.loads(user_messages[-1]["content"])
        assert projected["user_message"] == current_text
        assert projected["message_references"][0]["user_message"] == current_text
        quoted_messages = projected["message_references"][0]["quoted_messages"]
        assert quoted_messages == [
            {
                "role": MessageRole.ASSISTANT.value,
                "content": expected_sent_parts[case["quote_index"]],
                "title": None,
                "content_available": True,
            }
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mixed_new_message",
    [
        pytest.param(False, id="replay-only"),
        pytest.param(True, id="replay-with-new-message"),
    ],
)
async def test_replayed_weixin_external_message_is_idempotent_in_real_inbound_flow(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    mixed_new_message: bool,
) -> None:
    """验证微信外部消息重放不重复创建内部消息或工作，并保留新引用消息的归属。"""
    first_external_message_id = "weixin-idempotent-first"
    first_text = "首条普通文本"
    new_external_message_id = "weixin-idempotent-new"
    new_text = "新的引用消息"
    context_token = "weixin-idempotent-context-token"
    first_payload = _build_inbound_payload(
        _PLATFORM_EXTERNAL_USER,
        message_id=first_external_message_id,
        text=first_text,
        context_token=context_token,
    )

    async def fail_request_json(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        """禁止纯入站场景触发微信协议出站请求。"""
        pytest.fail("纯入站重放不应调用微信 request_json")

    async def skip_session_title(*_args: Any, **_kwargs: Any) -> None:
        """隔离会话标题生成边界，保留消息分发本身。"""
        return None

    async with database_factory(wal=True, foreign_keys=True) as factory:
        _patch_runtime_database(monkeypatch, factory)
        data = await _seed_platform_data(
            factory,
            stream_llm_request=False,
            session_settings={"enable_markdown": False},
        )
        _patch_database(monkeypatch, factory)

        async with factory() as db:
            db.add(
                ChatSession(
                    session_id=_PLATFORM_SESSION_ID,
                    uid=_PLATFORM_UID,
                    profile_id=data["primary_profile_id"],
                    source="weixin-openclaw",
                    message_platform_id=data["platform_id"],
                    message_platform_user_id=_PLATFORM_EXTERNAL_USER,
                    stream_llm_request=False,
                    goal_mode=False,
                    max_turns=4,
                    enable_markdown=False,
                )
            )
            await db.commit()

        handler = WeixinOpenClawPlatformHandler()
        async with factory() as db:
            platform = await db.get(MessagePlatform, data["platform_id"])
            assert platform is not None
            adapter = handler._build_adapter(platform)
            adapter_signature = handler._adapter_signature(platform)

        monkeypatch.setattr(adapter, "request_json", fail_request_json)
        monkeypatch.setattr(weixin_adapter_module, "generate_session_title_for_selected_profile", skip_session_title)

        first_message = await adapter.convert_message(first_payload)
        assert first_message is not None
        await handler._handle_message(
            adapter,
            first_message,
            uid=_PLATFORM_UID,
            platform_id=data["platform_id"],
            adapter_signature=adapter_signature,
            use_stream_dispatch=False,
        )

        async with factory() as db:
            first_rows = list(
                (
                    await db.execute(
                        select(Message)
                        .where(
                            Message.uid == _PLATFORM_UID,
                            Message.session_id == _PLATFORM_SESSION_ID,
                            Message.role == MessageRole.USER,
                        )
                        .order_by(Message.id)
                    )
                )
                .scalars()
                .all()
            )
            assert len(first_rows) == 1
            assert first_rows[0].id is not None

            first_works = list(
                (
                    await db.execute(
                        select(SessionReplyWorkItem)
                        .where(
                            SessionReplyWorkItem.uid == _PLATFORM_UID,
                            SessionReplyWorkItem.session_id == _PLATFORM_SESSION_ID,
                        )
                        .order_by(SessionReplyWorkItem.id)
                    )
                )
                .scalars()
                .all()
            )
            assert len(first_works) == 1
            assert first_works[0].id is not None
            first_work_id = first_works[0].id

        replayed_message = await adapter.convert_message(first_payload)
        assert replayed_message is not None
        second_message = replayed_message
        if mixed_new_message:
            new_message = await adapter.convert_message(
                _build_inbound_payload(
                    _PLATFORM_EXTERNAL_USER,
                    message_id=new_external_message_id,
                    text=new_text,
                    context_token=context_token,
                    references=(_build_reference_item(first_external_message_id),),
                )
            )
            assert new_message is not None
            second_message = merge_message_pair(replayed_message, new_message)

        await handler._handle_message(
            adapter,
            second_message,
            uid=_PLATFORM_UID,
            platform_id=data["platform_id"],
            adapter_signature=adapter_signature,
            use_stream_dispatch=False,
        )
        await adapter.close()

        expected_external_message_ids = [first_external_message_id]
        expected_contents = [first_text]
        if mixed_new_message:
            expected_external_message_ids.append(new_external_message_id)
            expected_contents.append(new_text)

        async with factory() as db:
            messages = list(
                (
                    await db.execute(
                        select(Message)
                        .where(
                            Message.uid == _PLATFORM_UID,
                            Message.session_id == _PLATFORM_SESSION_ID,
                        )
                        .order_by(Message.id)
                    )
                )
                .scalars()
                .all()
            )
            assert len(messages) == len(expected_contents)
            assert all(message.role == MessageRole.USER for message in messages)
            assert [message.content for message in messages] == expected_contents

            works = list(
                (
                    await db.execute(
                        select(SessionReplyWorkItem)
                        .where(
                            SessionReplyWorkItem.uid == _PLATFORM_UID,
                            SessionReplyWorkItem.session_id == _PLATFORM_SESSION_ID,
                        )
                        .order_by(SessionReplyWorkItem.id)
                    )
                )
                .scalars()
                .all()
            )
            assert len(works) == len(expected_contents)
            assert works[0].id == first_work_id
            assert [work.source_id for work in works] == [str(message.id) for message in messages]

            snapshots = list(
                (
                    await db.execute(
                        select(StoredPlatformMessage)
                        .where(
                            StoredPlatformMessage.uid == _PLATFORM_UID,
                            StoredPlatformMessage.platform_id == data["platform_id"],
                        )
                        .order_by(StoredPlatformMessage.id)
                    )
                )
                .scalars()
                .all()
            )
            assert len(snapshots) == len(expected_external_message_ids)
            assert [snapshot.external_message_id for snapshot in snapshots] == expected_external_message_ids
            assert [snapshot.message["content"] for snapshot in snapshots] == expected_contents
            assert [snapshot.internal_message_id for snapshot in snapshots] == [message.id for message in messages]
            assert all(snapshot.session_id == _PLATFORM_SESSION_ID for snapshot in snapshots)
            assert all(snapshot.direction == MessagePlatformMessageDirection.INBOUND for snapshot in snapshots)

            for external_message_id, message in zip(expected_external_message_ids, messages, strict=True):
                stored = await message_platform_message_crud.get_by_external_id(
                    db,
                    uid=_PLATFORM_UID,
                    platform_id=data["platform_id"],
                    external_conversation_id=_PLATFORM_EXTERNAL_USER,
                    external_message_id=external_message_id,
                )
                assert stored is not None
                assert stored.internal_message_id == message.id

            if not mixed_new_message:
                assert snapshots[0].references == []
                assert messages[0].message_references is None
            else:
                assert snapshots[0].references == []
                assert snapshots[1].references[0]["external_message_id"] == first_external_message_id
                stored_references = load_message_references(messages[1].message_references)
                assert stored_references is not None
                assert [item.user_message for item in stored_references] == [new_text]
                assert len(stored_references[0].quoted_messages) == 1
                quoted_message = stored_references[0].quoted_messages[0]
                assert quoted_message.role == MessageRole.USER
                assert quoted_message.content == first_text
