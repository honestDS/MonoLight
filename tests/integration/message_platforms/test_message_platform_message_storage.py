"""验证消息平台消息快照的真实持久化、去重、归属与内部消息关联行为。"""

import asyncio
from typing import Any

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlmodel import select

from app.core.crud.message_platform.message import message_platform_message_crud
from app.models.message import (
    ImagePart,
    InternalMessage,
    Message,
    MessageRole,
    MessageType,
    TextPart,
    VoiceTextPart,
)
from app.models.message_platform import MessagePlatform, MessagePlatformType
from app.models.message_platform_message import MessagePlatformMessage as StoredPlatformMessage
from app.models.message_platform_message import MessagePlatformMessageDirection
from app.models.session import ChatSession
from app.models.user import User
from app.schemas.message_platform import MessagePlatformMessage as PlatformMessagePayload
from app.schemas.message_platform import MessagePlatformMessageReference

_DATABASE_TABLES = (
    User.__table__,
    MessagePlatform.__table__,
    ChatSession.__table__,
    Message.__table__,
    StoredPlatformMessage.__table__,
)


async def _seed_database(factory: async_sessionmaker[AsyncSession]) -> dict[str, Any]:
    """创建跨用户、跨平台的会话与内部消息种子数据。"""
    owner_uid = "owner"
    other_uid = "other"
    owner_primary_platform_id = 1
    owner_secondary_platform_id = 2
    other_platform_id = 3
    owner_primary_session_id = "owner-session-primary"
    owner_secondary_session_id = "owner-session-secondary"
    other_session_id = "other-session"
    owner_primary_message_id = 1
    owner_secondary_message_id = 2
    other_message_id = 3
    owner_second_primary_message_id = 4

    async with factory() as db:
        db.add_all(
            [
                User(uid=owner_uid, username="owner-user"),
                User(uid=other_uid, username="other-user"),
                MessagePlatform(
                    id=owner_primary_platform_id,
                    name="owner-primary-platform",
                    platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                    uid=owner_uid,
                ),
                MessagePlatform(
                    id=owner_secondary_platform_id,
                    name="owner-secondary-platform",
                    platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                    uid=owner_uid,
                ),
                MessagePlatform(
                    id=other_platform_id,
                    name="other-platform",
                    platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                    uid=other_uid,
                ),
            ]
        )
        await db.flush()
        db.add_all(
            [
                ChatSession(
                    session_id=owner_primary_session_id,
                    uid=owner_uid,
                    profile_id=1,
                    source="weixin-openclaw",
                    message_platform_id=owner_primary_platform_id,
                ),
                ChatSession(
                    session_id=owner_secondary_session_id,
                    uid=owner_uid,
                    profile_id=1,
                    source="weixin-openclaw",
                    message_platform_id=owner_secondary_platform_id,
                ),
                ChatSession(
                    session_id=other_session_id,
                    uid=other_uid,
                    profile_id=1,
                    source="weixin-openclaw",
                    message_platform_id=other_platform_id,
                ),
            ]
        )
        await db.flush()
        db.add_all(
            [
                Message(
                    id=owner_primary_message_id,
                    session_id=owner_primary_session_id,
                    uid=owner_uid,
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content="owner primary original",
                    profile_id=1,
                ),
                Message(
                    id=owner_secondary_message_id,
                    session_id=owner_secondary_session_id,
                    uid=owner_uid,
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content="owner secondary original",
                    profile_id=1,
                ),
                Message(
                    id=other_message_id,
                    session_id=other_session_id,
                    uid=other_uid,
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content="other original",
                    profile_id=1,
                ),
                Message(
                    id=owner_second_primary_message_id,
                    session_id=owner_primary_session_id,
                    uid=owner_uid,
                    role=MessageRole.ASSISTANT,
                    type=MessageType.TEXT,
                    content="owner second primary message",
                    profile_id=1,
                ),
            ]
        )
        await db.commit()

    return {
        "owner_uid": owner_uid,
        "other_uid": other_uid,
        "owner_primary_platform_id": owner_primary_platform_id,
        "owner_secondary_platform_id": owner_secondary_platform_id,
        "other_platform_id": other_platform_id,
        "owner_primary_session_id": owner_primary_session_id,
        "owner_secondary_session_id": owner_secondary_session_id,
        "other_session_id": other_session_id,
        "owner_primary_message_id": owner_primary_message_id,
        "owner_secondary_message_id": owner_secondary_message_id,
        "other_message_id": other_message_id,
        "owner_second_primary_message_id": owner_second_primary_message_id,
    }


def _build_platform_message(
    *,
    content: Any,
    external_message_id: str | None = None,
    external_conversation_id: str | None = None,
    external_sender_id: str | None = None,
    references: list[MessagePlatformMessageReference] | None = None,
    attachments: list[str] | None = None,
    role: MessageRole = MessageRole.USER,
    message_type: MessageType = MessageType.TEXT,
) -> PlatformMessagePayload:
    """构建包含标准正文、附件、引用和平台标识的消息载荷。"""
    return PlatformMessagePayload(
        message=InternalMessage(
            role=role,
            type=message_type,
            content=content,
            attachments=attachments,
        ),
        external_message_id=external_message_id,
        external_conversation_id=external_conversation_id,
        external_sender_id=external_sender_id,
        references=list(references or []),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "external_message_id",
        "external_conversation_id",
        "external_sender_id",
        "reference_data",
        "expected_external_key",
    ),
    [
        pytest.param(None, None, None, (), False, id="default-empty-references"),
        pytest.param(
            "top-message-original",
            "top-conversation",
            None,
            ({"content": "quoted original", "title": "quote title"},),
            True,
            id="reference-original-without-id",
        ),
        pytest.param(
            "top-message-id",
            "top-conversation-id",
            "top-sender-id",
            (
                {
                    "external_message_id": "reference-message-id",
                    "external_conversation_id": "reference-conversation-id",
                    "external_sender_id": "reference-sender-id",
                    "role": MessageRole.USER,
                },
            ),
            True,
            id="reference-id-without-original",
        ),
        pytest.param(
            "top-message-both",
            "top-conversation-both",
            "top-sender-both",
            (
                {
                    "external_message_id": "reference-message-both",
                    "external_conversation_id": "reference-conversation-both",
                    "external_sender_id": "reference-sender-both",
                    "role": None,
                    "content": "",
                    "title": "independent title",
                },
            ),
            True,
            id="reference-id-and-original",
        ),
    ],
)
async def test_save_round_trips_external_ids_and_reference_shapes(
    database_factory,
    external_message_id: str | None,
    external_conversation_id: str | None,
    external_sender_id: str | None,
    reference_data: tuple[dict[str, Any], ...],
    expected_external_key: bool,
) -> None:
    """验证外部标识、引用形态和标准消息可跨会话重建。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        seed = await _seed_database(factory)
        references = [MessagePlatformMessageReference.model_validate(item) for item in reference_data]
        payload = PlatformMessagePayload(
            message=InternalMessage(
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content="stored body",
            ),
            external_message_id=external_message_id,
            external_conversation_id=external_conversation_id,
            external_sender_id=external_sender_id,
            references=references,
        )

        async with factory() as db:
            stored = await message_platform_message_crud.save(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                direction=MessagePlatformMessageDirection.INBOUND,
                message=payload,
            )
            assert stored is not None
            assert stored.id is not None
            await db.commit()
            record_id = stored.id

        async with factory() as db:
            reloaded = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=record_id,
            )
            assert reloaded is not None
            assert reloaded.external_message_id == external_message_id
            assert reloaded.external_conversation_id == external_conversation_id
            assert reloaded.external_sender_id == external_sender_id
            assert (reloaded.external_key is not None) is expected_external_key
            assert reloaded.message["content"] == "stored body"
            assert reloaded.references == [reference.model_dump(mode="json") for reference in references]
            assert [MessagePlatformMessageReference.model_validate(item) for item in reloaded.references] == references
            rebuilt = InternalMessage.model_validate(reloaded.message)
            assert rebuilt.role == MessageRole.USER
            assert rebuilt.type == MessageType.TEXT
            assert rebuilt.content == "stored body"


@pytest.mark.asyncio
async def test_save_round_trips_multimodal_snapshot_boundary(database_factory) -> None:
    """验证多模态正文、附件和引用持久化并隔离内部扩展状态。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        seed = await _seed_database(factory)
        reference = MessagePlatformMessageReference(
            external_message_id="reference-id",
            content="quoted content",
            title="reference title",
        )
        original = InternalMessage(
            id=999,
            role=MessageRole.ASSISTANT,
            type=MessageType.OUTBOUND_TEXT_REFINEMENT,
            content=[
                VoiceTextPart(text="voice text", input_source="voice"),
                TextPart(text="plain text"),
                ImagePart(image_url={"url": "https://example.invalid/image.png"}),
            ],
            attachments=["attachment.bin"],
            reasoning_content="private reasoning",
            provider_metadata={"provider": "private-provider"},
            environment_prompt="private environment",
            guidance_prompt="private guidance",
            execution_guidance="private execution guidance",
            tool_call_id="private tool call",
            created_at=12345.625,
        )
        payload = PlatformMessagePayload(
            message=original,
            external_message_id="multimodal-message",
            external_conversation_id="multimodal-conversation",
            external_sender_id="multimodal-sender",
            references=[reference],
        )

        async with factory() as db:
            stored = await message_platform_message_crud.save(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                direction=MessagePlatformMessageDirection.OUTBOUND,
                message=payload,
            )
            assert stored is not None
            assert stored.id is not None
            await db.commit()
            record_id = stored.id

        async with factory() as db:
            reloaded = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=record_id,
            )
            assert reloaded is not None
            assert set(reloaded.message) == {"role", "type", "content", "attachments", "created_at"}
            assert reloaded.message == original.model_dump(
                mode="json",
                include={"role", "type", "content", "attachments", "created_at"},
            )
            assert reloaded.references == [reference.model_dump(mode="json")]
            rebuilt = InternalMessage.model_validate(reloaded.message)
            assert rebuilt.id is None
            assert rebuilt.role == original.role
            assert rebuilt.type == original.type
            assert rebuilt.attachments == original.attachments
            assert isinstance(rebuilt.content, list)
            assert isinstance(rebuilt.content[0], VoiceTextPart)
            assert isinstance(rebuilt.content[1], TextPart)
            assert isinstance(rebuilt.content[2], ImagePart)
            assert rebuilt.content[0].text == "voice text"
            assert rebuilt.content[1].text == "plain text"
            assert rebuilt.content[2].image_url == {"url": "https://example.invalid/image.png"}
            assert rebuilt.reasoning_content is None
            assert rebuilt.provider_metadata is None
            assert rebuilt.environment_prompt is None
            assert rebuilt.guidance_prompt is None
            assert rebuilt.execution_guidance is None
            assert rebuilt.tool_call_id is None
            assert original.reasoning_content == "private reasoning"
            assert original.provider_metadata == {"provider": "private-provider"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "duplicate_external_message_id",
        "rollback_external_message_id",
        "duplicate_returns_first",
        "expected_duplicate_content",
        "expected_record_count",
        "expected_external_key",
        "marker_session_id",
    ),
    [
        pytest.param(
            "duplicate-external-id",
            "rollback-external-id",
            True,
            "first body",
            1,
            True,
            "caller-marker-with-id",
            id="external-id-present",
        ),
        pytest.param(
            None,
            None,
            False,
            "second body",
            2,
            False,
            "caller-marker-without-id",
            id="external-id-absent",
        ),
    ],
)
async def test_duplicate_save_and_outer_rollback_preserve_transaction_semantics(
    database_factory,
    duplicate_external_message_id: str | None,
    rollback_external_message_id: str | None,
    duplicate_returns_first: bool,
    expected_duplicate_content: str,
    expected_record_count: int,
    expected_external_key: bool,
    marker_session_id: str,
) -> None:
    """验证保存点幂等处理、调用方变更保留和整体事务回滚。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        seed = await _seed_database(factory)
        first_payload = _build_platform_message(
            content="first body",
            external_message_id=duplicate_external_message_id,
            external_conversation_id="duplicate-conversation",
            external_sender_id="duplicate-sender",
        )
        second_payload = _build_platform_message(
            content="second body",
            external_message_id=duplicate_external_message_id,
            external_conversation_id="duplicate-conversation",
            external_sender_id="duplicate-sender",
        )

        async with factory() as db:
            first = await message_platform_message_crud.save(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                direction=MessagePlatformMessageDirection.INBOUND,
                message=first_payload,
            )
            assert first is not None
            assert first.id is not None
            await db.commit()
            first_id = first.id

        async with factory() as db:
            db.add(
                ChatSession(
                    session_id=marker_session_id,
                    uid=seed["owner_uid"],
                    profile_id=1,
                )
            )
            duplicate = await message_platform_message_crud.save(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                direction=MessagePlatformMessageDirection.INBOUND,
                message=second_payload,
            )
            assert duplicate is not None
            assert duplicate.id is not None
            assert (duplicate.id == first_id) is duplicate_returns_first
            assert duplicate.message["content"] == expected_duplicate_content
            assert (duplicate.external_key is not None) is expected_external_key
            await db.commit()

        async with factory() as db:
            records = list(
                (
                    await db.execute(
                        select(StoredPlatformMessage)
                        .where(
                            StoredPlatformMessage.uid == seed["owner_uid"],
                            StoredPlatformMessage.platform_id == seed["owner_primary_platform_id"],
                        )
                        .order_by(StoredPlatformMessage.id.asc())
                    )
                ).scalars()
            )
            assert len(records) == expected_record_count
            assert records[0].message["content"] == "first body"
            assert await db.get(ChatSession, marker_session_id) is not None

        rollback_marker_session_id = f"{marker_session_id}-rollback"
        rollback_payload = _build_platform_message(
            content="rollback body",
            external_message_id=rollback_external_message_id,
            external_conversation_id="rollback-conversation",
            external_sender_id="rollback-sender",
        )
        async with factory() as db:
            rollback_record = await message_platform_message_crud.save(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                direction=MessagePlatformMessageDirection.OUTBOUND,
                message=rollback_payload,
            )
            assert rollback_record is not None
            assert rollback_record.id is not None
            rollback_record_id = rollback_record.id
            db.add(
                ChatSession(
                    session_id=rollback_marker_session_id,
                    uid=seed["owner_uid"],
                    profile_id=1,
                )
            )
            await db.flush()
            await db.rollback()

        async with factory() as db:
            assert await db.get(StoredPlatformMessage, rollback_record_id) is None
            assert await db.get(ChatSession, rollback_marker_session_id) is None


@pytest.mark.asyncio
async def test_scope_identity_and_query_filters(database_factory) -> None:
    """验证用户、平台、对话和外部标识的精确隔离及归属过滤。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        seed = await _seed_database(factory)
        shared_external_message_id = "shared-external-message"
        async with factory() as db:
            shared_records = []
            for uid, platform_id, content in (
                (seed["owner_uid"], seed["owner_primary_platform_id"], "owner primary shared"),
                (seed["owner_uid"], seed["owner_secondary_platform_id"], "owner secondary shared"),
                (seed["other_uid"], seed["other_platform_id"], "other shared"),
            ):
                record = await message_platform_message_crud.save(
                    db,
                    uid=uid,
                    platform_id=platform_id,
                    direction=MessagePlatformMessageDirection.INBOUND,
                    message=_build_platform_message(
                        content=content,
                        external_message_id=shared_external_message_id,
                        external_conversation_id="shared-conversation",
                        external_sender_id=f"{uid}-sender",
                    ),
                )
                assert record is not None
                assert record.id is not None
                shared_records.append(record)

            owner_primary_shared, owner_secondary_shared, other_shared = shared_records
            none_conversation = await message_platform_message_crud.save(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                direction=MessagePlatformMessageDirection.INBOUND,
                message=_build_platform_message(
                    content="none conversation",
                    external_message_id="conversation-shape-message",
                    external_conversation_id=None,
                ),
            )
            empty_conversation = await message_platform_message_crud.save(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                direction=MessagePlatformMessageDirection.INBOUND,
                message=_build_platform_message(
                    content="empty conversation",
                    external_message_id="conversation-shape-message",
                    external_conversation_id="",
                ),
            )
            assert none_conversation is not None
            assert empty_conversation is not None
            assert none_conversation.id != empty_conversation.id

            large_external_id = "000184467440737095516160001"
            exact_inputs = (
                ("exact-scope", "CaseSensitive"),
                ("exact-scope", "CaseSensitive "),
                ("exact-scope", "casesensitive"),
                ("exact-scope", "case-sensitive "),
                ("exact-scope ", "leading-zero-id"),
                ("exact-scope", "same-message-id"),
                ("EXACT-SCOPE", "same-message-id"),
                ("exact-scope ", "same-message-id"),
                ("exact-scope", large_external_id),
            )
            exact_records = []
            for conversation_id, message_id in exact_inputs:
                record = await message_platform_message_crud.save(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    direction=MessagePlatformMessageDirection.INBOUND,
                    message=_build_platform_message(
                        content=f"exact {message_id}",
                        external_message_id=message_id,
                        external_conversation_id=conversation_id,
                    ),
                )
                assert record is not None
                exact_records.append(record)

            assert (
                await message_platform_message_crud.save(
                    db,
                    uid="missing-user",
                    platform_id=seed["owner_primary_platform_id"],
                    direction=MessagePlatformMessageDirection.INBOUND,
                    message=_build_platform_message(content="missing uid", external_message_id="missing-uid"),
                )
                is None
            )
            assert (
                await message_platform_message_crud.save(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["other_platform_id"],
                    direction=MessagePlatformMessageDirection.INBOUND,
                    message=_build_platform_message(content="other platform", external_message_id="other-platform"),
                )
                is None
            )
            assert (
                await message_platform_message_crud.save(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=999,
                    direction=MessagePlatformMessageDirection.INBOUND,
                    message=_build_platform_message(content="missing platform", external_message_id="missing-platform"),
                )
                is None
            )

            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=owner_primary_shared.id,
                    session_id=seed["owner_primary_session_id"],
                    internal_message_id=seed["owner_primary_message_id"],
                )
                is True
            )
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_secondary_platform_id"],
                    record_id=owner_secondary_shared.id,
                    session_id=seed["owner_secondary_session_id"],
                    internal_message_id=seed["owner_secondary_message_id"],
                )
                is True
            )
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["other_uid"],
                    platform_id=seed["other_platform_id"],
                    record_id=other_shared.id,
                    session_id=seed["other_session_id"],
                    internal_message_id=seed["other_message_id"],
                )
                is True
            )
            await db.commit()

        async with factory() as db:
            loaded_shared = [
                await message_platform_message_crud.get_by_external_id(
                    db,
                    uid=uid,
                    platform_id=platform_id,
                    external_conversation_id="shared-conversation",
                    external_message_id=shared_external_message_id,
                )
                for uid, platform_id in (
                    (seed["owner_uid"], seed["owner_primary_platform_id"]),
                    (seed["owner_uid"], seed["owner_secondary_platform_id"]),
                    (seed["other_uid"], seed["other_platform_id"]),
                )
            ]
            assert all(record is not None for record in loaded_shared)
            assert len({record.id for record in loaded_shared}) == 3
            assert len({record.external_key for record in loaded_shared}) == 3
            assert [record.message["content"] for record in loaded_shared] == [
                "owner primary shared",
                "owner secondary shared",
                "other shared",
            ]
            assert (
                await message_platform_message_crud.get_by_external_id(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    external_conversation_id="shared-conversation",
                    external_message_id=None,
                )
                is None
            )
            loaded_none = await message_platform_message_crud.get_by_external_id(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                external_conversation_id=None,
                external_message_id="conversation-shape-message",
            )
            loaded_empty = await message_platform_message_crud.get_by_external_id(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                external_conversation_id="",
                external_message_id="conversation-shape-message",
            )
            assert loaded_none is not None
            assert loaded_empty is not None
            assert loaded_none.external_conversation_id is None
            assert loaded_empty.external_conversation_id == ""
            assert loaded_none.id != loaded_empty.id

            for record, (conversation_id, message_id) in zip(exact_records, exact_inputs, strict=True):
                loaded = await message_platform_message_crud.get_by_external_id(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    external_conversation_id=conversation_id,
                    external_message_id=message_id,
                )
                assert loaded is not None
                assert loaded.id == record.id
                assert loaded.external_conversation_id == conversation_id
                assert loaded.external_message_id == message_id

            assert (
                await message_platform_message_crud.get(
                    db,
                    uid=seed["other_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=owner_primary_shared.id,
                )
                is None
            )
            assert (
                await message_platform_message_crud.get(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["other_platform_id"],
                    record_id=other_shared.id,
                )
                is None
            )
            assert (
                await message_platform_message_crud.remove(
                    db,
                    uid=seed["other_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=owner_primary_shared.id,
                )
                == 0
            )
            assert (
                await message_platform_message_crud.remove(
                    db,
                    uid="missing-user",
                    platform_id=seed["other_platform_id"],
                    record_id=other_shared.id,
                )
                == 0
            )
            assert (
                await message_platform_message_crud.get(
                    db,
                    uid=seed["other_uid"],
                    platform_id=seed["other_platform_id"],
                    record_id=other_shared.id,
                )
                is not None
            )

            owner_primary_list = await message_platform_message_crud.list_by_internal_message(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                internal_message_id=seed["owner_primary_message_id"],
            )
            owner_secondary_list = await message_platform_message_crud.list_by_internal_message(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_secondary_platform_id"],
                internal_message_id=seed["owner_secondary_message_id"],
            )
            other_list = await message_platform_message_crud.list_by_internal_message(
                db,
                uid=seed["other_uid"],
                platform_id=seed["other_platform_id"],
                internal_message_id=seed["other_message_id"],
            )
            assert [record.id for record in owner_primary_list] == [owner_primary_shared.id]
            assert [record.id for record in owner_secondary_list] == [owner_secondary_shared.id]
            assert [record.id for record in other_list] == [other_shared.id]
            assert (
                await message_platform_message_crud.list_by_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    internal_message_id=seed["other_message_id"],
                )
                == []
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("direction", "role", "internal_message_key", "internal_message_content", "fragment_contents", "external_message_ids"),
    [
        pytest.param(
            MessagePlatformMessageDirection.INBOUND,
            MessageRole.USER,
            "owner_primary_message_id",
            "owner primary original",
            ("inbound fragment one", "inbound fragment two"),
            ("inbound-1", None),
            id="inbound-user-fragments",
        ),
        pytest.param(
            MessagePlatformMessageDirection.OUTBOUND,
            MessageRole.ASSISTANT,
            "owner_second_primary_message_id",
            "owner second primary message",
            ("outbound compact one", "outbound compact two"),
            ("outbound-1", None),
            id="outbound-assistant-fragments",
        ),
    ],
)
async def test_linked_fragments_round_trip_and_paginate(
    database_factory,
    direction: MessagePlatformMessageDirection,
    role: MessageRole,
    internal_message_key: str,
    internal_message_content: str,
    fragment_contents: tuple[str, str],
    external_message_ids: tuple[str | None, str | None],
) -> None:
    """验证入站合并和助手出站分段分别关联真实内部消息并分页读取。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        seed = await _seed_database(factory)
        internal_message_id = seed[internal_message_key]
        fragment_specs = tuple(zip(external_message_ids, fragment_contents, strict=True))
        async with factory() as db:
            records = []
            for external_message_id, content in fragment_specs:
                record = await message_platform_message_crud.save(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    direction=direction,
                    message=_build_platform_message(
                        content=content,
                        external_message_id=external_message_id,
                        external_conversation_id="fragment-conversation",
                        role=role,
                    ),
                )
                assert record is not None
                assert record.id is not None
                records.append(record)
            await db.commit()

        async with factory() as db:
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records[0].id,
                    session_id=seed["owner_primary_session_id"],
                    internal_message_id=None,
                )
                is True
            )
            session_linked_record = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=records[0].id,
            )
            assert session_linked_record is not None
            assert session_linked_record.session_id == seed["owner_primary_session_id"]
            assert session_linked_record.internal_message_id is None

            for record in records:
                assert (
                    await message_platform_message_crud.link_internal_message(
                        db,
                        uid=seed["owner_uid"],
                        platform_id=seed["owner_primary_platform_id"],
                        record_id=record.id,
                        session_id=seed["owner_primary_session_id"],
                        internal_message_id=internal_message_id,
                    )
                    is True
                )
            for record in records:
                assert (
                    await message_platform_message_crud.link_internal_message(
                        db,
                        uid=seed["owner_uid"],
                        platform_id=seed["owner_primary_platform_id"],
                        record_id=record.id,
                        session_id=seed["owner_primary_session_id"],
                        internal_message_id=internal_message_id,
                    )
                    is True
                )
            await db.commit()
            first_page = await message_platform_message_crud.list_by_internal_message(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                internal_message_id=internal_message_id,
                limit=1,
            )
            second_page = await message_platform_message_crud.list_by_internal_message(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                internal_message_id=internal_message_id,
                after_id=first_page[-1].id,
                limit=1,
            )
            assert [record.id for record in first_page] == [records[0].id]
            assert [record.id for record in second_page] == [records[1].id]
            assert first_page[0].direction == direction
            assert second_page[0].direction == direction
            assert first_page[0].message["content"] == fragment_contents[0]
            assert second_page[0].message["content"] == fragment_contents[1]
            assert [record.internal_message_id for record in first_page + second_page] == [
                internal_message_id,
                internal_message_id,
            ]
            original = await db.get(Message, internal_message_id)
            assert original is not None
            assert original.content == internal_message_content
            assert original.role == role


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ("http", "weixin-openclaw"), ids=("http-session", "weixin-session"))
async def test_unbound_session_keeps_external_snapshot_unassociated(database_factory, source: str) -> None:
    """验证普通会话和待绑定平台会话保留未关联的外部消息快照。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        seed = await _seed_database(factory)
        session_id = f"unbound-session-{source}"
        reference = MessagePlatformMessageReference(content="direct quoted original", title="direct quote")
        payload = _build_platform_message(
            content="unbound snapshot body",
            external_message_id=None,
            external_conversation_id="unbound-conversation",
            references=[reference],
        )

        async with factory() as db:
            db.add(
                ChatSession(
                    session_id=session_id,
                    uid=seed["owner_uid"],
                    profile_id=1,
                    source=source,
                    message_platform_id=None,
                )
            )
            await db.flush()
            stored = await message_platform_message_crud.save(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                direction=MessagePlatformMessageDirection.INBOUND,
                message=payload,
            )
            assert stored is not None
            assert stored.id is not None
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=stored.id,
                    session_id=session_id,
                    internal_message_id=None,
                )
                is False
            )
            await db.commit()
            record_id = stored.id

        async with factory() as db:
            reloaded = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=record_id,
            )
            assert reloaded is not None
            assert reloaded.external_message_id is None
            assert reloaded.external_key is None
            assert reloaded.session_id is None
            assert reloaded.internal_message_id is None
            assert reloaded.message["content"] == "unbound snapshot body"
            assert reloaded.references == [reference.model_dump(mode="json")]


@pytest.mark.asyncio
async def test_link_internal_message_validates_current_ownership(database_factory) -> None:
    """验证关联归属校验、稳定关联和数据库当前平台绑定。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        seed = await _seed_database(factory)
        async with factory() as db:
            records: dict[str, int] = {}
            for external_message_id, uid, platform_id in (
                ("stable", seed["owner_uid"], seed["owner_primary_platform_id"]),
                ("bound-other-platform", seed["owner_uid"], seed["owner_primary_platform_id"]),
                ("other-session-message", seed["owner_uid"], seed["owner_primary_platform_id"]),
                ("other-user-message", seed["owner_uid"], seed["owner_primary_platform_id"]),
                ("current-binding", seed["owner_uid"], seed["owner_primary_platform_id"]),
                ("other-record", seed["other_uid"], seed["other_platform_id"]),
            ):
                record = await message_platform_message_crud.save(
                    db,
                    uid=uid,
                    platform_id=platform_id,
                    direction=MessagePlatformMessageDirection.INBOUND,
                    message=_build_platform_message(
                        content=f"record {external_message_id}",
                        external_message_id=external_message_id,
                        external_conversation_id="association-conversation",
                    ),
                )
                assert record is not None
                assert record.id is not None
                records[external_message_id] = record.id
            await db.commit()

        async with factory() as db:
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records["stable"],
                    session_id=seed["owner_primary_session_id"],
                    internal_message_id=seed["owner_primary_message_id"],
                )
                is True
            )
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records["stable"],
                    session_id=seed["owner_primary_session_id"],
                    internal_message_id=None,
                )
                is True
            )
            stable = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=records["stable"],
            )
            assert stable is not None
            assert stable.internal_message_id == seed["owner_primary_message_id"]
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records["stable"],
                    session_id=seed["owner_primary_session_id"],
                    internal_message_id=seed["owner_second_primary_message_id"],
                )
                is False
            )
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records["stable"],
                    session_id=seed["owner_secondary_session_id"],
                    internal_message_id=seed["owner_secondary_message_id"],
                )
                is False
            )
            await db.commit()

        async with factory() as db:
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records["bound-other-platform"],
                    session_id=seed["owner_secondary_session_id"],
                    internal_message_id=seed["owner_secondary_message_id"],
                )
                is False
            )
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records["other-session-message"],
                    session_id=seed["owner_primary_session_id"],
                    internal_message_id=seed["owner_secondary_message_id"],
                )
                is False
            )
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records["other-session-message"],
                    session_id=seed["owner_primary_session_id"],
                    internal_message_id=999999,
                )
                is False
            )
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records["other-user-message"],
                    session_id=seed["owner_primary_session_id"],
                    internal_message_id=seed["other_message_id"],
                )
                is False
            )
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records["other-user-message"],
                    session_id=seed["other_session_id"],
                    internal_message_id=seed["other_message_id"],
                )
                is False
            )
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=999999,
                    session_id=seed["owner_primary_session_id"],
                    internal_message_id=seed["owner_primary_message_id"],
                )
                is False
            )
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records["other-record"],
                    session_id=seed["owner_primary_session_id"],
                    internal_message_id=seed["owner_primary_message_id"],
                )
                is False
            )
            loaded_session = await db.get(ChatSession, seed["owner_primary_session_id"])
            assert loaded_session is not None
            assert loaded_session.message_platform_id == seed["owner_primary_platform_id"]
            await db.execute(
                update(ChatSession)
                .where(
                    ChatSession.session_id == seed["owner_primary_session_id"],
                    ChatSession.uid == seed["owner_uid"],
                )
                .values(message_platform_id=seed["owner_secondary_platform_id"])
                .execution_options(synchronize_session=False)
            )
            await db.flush()
            assert loaded_session.message_platform_id == seed["owner_primary_platform_id"]
            assert (
                await message_platform_message_crud.link_internal_message(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records["current-binding"],
                    session_id=seed["owner_primary_session_id"],
                    internal_message_id=seed["owner_primary_message_id"],
                )
                is False
            )
            await db.rollback()

        async with factory() as db:
            stable = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=records["stable"],
            )
            assert stable is not None
            assert stable.session_id == seed["owner_primary_session_id"]
            assert stable.internal_message_id == seed["owner_primary_message_id"]
            for external_message_id in (
                "bound-other-platform",
                "other-session-message",
                "other-user-message",
                "current-binding",
            ):
                record = await message_platform_message_crud.get(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=records[external_message_id],
                )
                assert record is not None
                assert record.session_id is None
                assert record.internal_message_id is None


@pytest.mark.asyncio
async def test_concurrent_save_returns_one_record(database_factory) -> None:
    """验证独立数据库会话并发保存同一外部消息的幂等结果。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        seed = await _seed_database(factory)
        ready_events = [asyncio.Event(), asyncio.Event()]
        release = asyncio.Event()

        async def save_in_session(index: int) -> int:
            """在独立数据库会话中等待统一放行并保存消息。"""
            async with factory() as db:
                ready_events[index].set()
                await release.wait()
                record = await message_platform_message_crud.save(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    direction=MessagePlatformMessageDirection.INBOUND,
                    message=_build_platform_message(
                        content=f"concurrent body {index}",
                        external_message_id="concurrent-external-id",
                        external_conversation_id="concurrent-conversation",
                        external_sender_id="concurrent-sender",
                    ),
                )
                assert record is not None
                assert record.id is not None
                await db.commit()
                return record.id

        tasks = [asyncio.create_task(save_in_session(index)) for index in range(2)]
        await asyncio.gather(*(event.wait() for event in ready_events))
        release.set()
        record_ids = await asyncio.gather(*tasks)
        assert record_ids[0] == record_ids[1]

        async with factory() as db:
            records = list(
                (
                    await db.execute(
                        select(StoredPlatformMessage).where(
                            StoredPlatformMessage.uid == seed["owner_uid"],
                            StoredPlatformMessage.platform_id == seed["owner_primary_platform_id"],
                            StoredPlatformMessage.external_message_id == "concurrent-external-id",
                        )
                    )
                ).scalars()
            )
            assert len(records) == 1
            assert records[0].id == record_ids[0]


@pytest.mark.asyncio
async def test_remove_deletes_and_rollback_restores_snapshot(database_factory) -> None:
    """验证真实删除、调用方回滚恢复和未删除记录保持原样。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True, wal=True) as factory:
        seed = await _seed_database(factory)
        async with factory() as db:
            removable = await message_platform_message_crud.save(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                direction=MessagePlatformMessageDirection.INBOUND,
                message=_build_platform_message(
                    content="removable body",
                    external_message_id="removable-id",
                    external_conversation_id="remove-conversation",
                ),
            )
            retained = await message_platform_message_crud.save(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                direction=MessagePlatformMessageDirection.OUTBOUND,
                message=_build_platform_message(
                    content="retained body",
                    external_message_id="retained-id",
                    external_conversation_id="remove-conversation",
                ),
            )
            assert removable is not None
            assert retained is not None
            assert removable.id is not None
            assert retained.id is not None
            await db.commit()
            removable_id = removable.id
            retained_id = retained.id

        async with factory() as db:
            assert (
                await message_platform_message_crud.remove(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=removable_id,
                )
                == 1
            )
            assert (
                await message_platform_message_crud.get(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=removable_id,
                )
                is None
            )
            retained_in_transaction = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=retained_id,
            )
            assert retained_in_transaction is not None
            assert retained_in_transaction.message["content"] == "retained body"
            await db.rollback()

        async with factory() as db:
            restored = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=removable_id,
            )
            retained_after_rollback = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=retained_id,
            )
            assert restored is not None
            assert restored.message["content"] == "removable body"
            assert retained_after_rollback is not None
            assert retained_after_rollback.message["content"] == "retained body"
            assert (
                await message_platform_message_crud.remove(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=removable_id,
                )
                == 1
            )
            await db.commit()

        async with factory() as db:
            assert (
                await message_platform_message_crud.get(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=removable_id,
                )
                is None
            )
            retained_after_delete = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=retained_id,
            )
            assert retained_after_delete is not None
            assert retained_after_delete.message["content"] == "retained body"
