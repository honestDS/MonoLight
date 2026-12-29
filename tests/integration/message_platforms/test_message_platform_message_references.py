"""
负责验证消息平台引用还原服务的外部行为、快照边界与数据库事务语义。
"""

import json
from typing import Any

import pytest
from sqlalchemy.exc import UnboundExecutionError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.crud.message_platform.message import message_platform_message_crud
from app.core.message_platforms.message_flow import submit_message_platform_input
from app.core.message_platforms.message_reference import resolve_message_references
from app.core.utils.dispatcher.markdown_instruction import materialize_user_environment_prompts
from app.models.message import (
    FilePart,
    ImagePart,
    InternalConversationSummary,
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
from app.models.profile import Profile, ProfileConfig
from app.models.session import ChatSession
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkCategory,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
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
    """创建两个用户及其三个消息平台，提供引用范围测试的固定边界。"""
    async with factory() as db:
        db.add_all(
            [
                User(uid="owner", username="reference-owner"),
                User(uid="other", username="reference-other"),
                MessagePlatform(
                    id=1,
                    name="reference-owner-primary",
                    platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                    uid="owner",
                ),
                MessagePlatform(
                    id=2,
                    name="reference-owner-secondary",
                    platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                    uid="owner",
                ),
                MessagePlatform(
                    id=3,
                    name="reference-other",
                    platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                    uid="other",
                ),
            ]
        )
        await db.commit()

    return {
        "owner_uid": "owner",
        "other_uid": "other",
        "owner_primary_platform_id": 1,
        "owner_secondary_platform_id": 2,
        "other_platform_id": 3,
    }


def _build_payload(
    message: InternalMessage,
    *,
    external_message_id: str | None = None,
    external_conversation_id: str | None = None,
    external_sender_id: str | None = None,
    references: tuple[MessagePlatformMessageReference, ...] = (),
) -> PlatformMessagePayload:
    """组装供真实 CRUD 保存的消息平台快照。"""
    return PlatformMessagePayload(
        message=message,
        external_message_id=external_message_id,
        external_conversation_id=external_conversation_id,
        external_sender_id=external_sender_id,
        references=list(references),
    )


async def _save_snapshot(
    db: AsyncSession,
    *,
    uid: str,
    platform_id: int,
    payload: PlatformMessagePayload,
    direction: MessagePlatformMessageDirection = MessagePlatformMessageDirection.INBOUND,
) -> StoredPlatformMessage:
    """通过真实消息平台 CRUD 保存并返回一条快照记录。"""
    stored = await message_platform_message_crud.save(
        db,
        uid=uid,
        platform_id=platform_id,
        direction=direction,
        message=payload,
    )
    assert stored is not None
    assert stored.id is not None
    return stored


@pytest.mark.asyncio
async def test_unmatched_reference_ids_preserve_bundled_content_and_empty_string(database_factory) -> None:
    """验证未命中引用 ID 时仍保留随包原文与空字符串。"""
    references = [
        MessagePlatformMessageReference(content="正文", title="无外部标识"),
        MessagePlatformMessageReference(
            external_message_id="already-original",
            content="原始引用正文",
            role=None,
            title="已有正文",
        ),
        MessagePlatformMessageReference(
            external_message_id="already-empty",
            content="",
            role=None,
            title="空正文",
        ),
        MessagePlatformMessageReference(title="仅标题"),
        MessagePlatformMessageReference(),
    ]

    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True) as factory:
        async with factory() as db:
            assert (
                await resolve_message_references(
                    db,
                    uid="unbound-owner",
                    platform_id=1,
                    external_conversation_id="unbound-conversation",
                    references=[],
                )
                == []
            )
            resolved = await resolve_message_references(
                db,
                uid="unbound-owner",
                platform_id=1,
                external_conversation_id="unbound-conversation",
                references=references,
            )

    assert resolved == references
    assert resolved[1].role is None
    assert resolved[2].content == ""
    assert resolved[3].content is None
    assert resolved[3].title == "仅标题"
    assert resolved[4].content is None
    assert resolved[4].title is None


@pytest.mark.asyncio
async def test_resolves_committed_snapshots_with_independent_copies(database_factory) -> None:
    """验证更换数据库会话后按范围还原角色、正文、发送者与对话，并隔离副本。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True) as factory:
        seed = await _seed_database(factory)
        nested_reference = MessagePlatformMessageReference(
            external_message_id="nested-reference",
            content="nested body",
            title="nested title",
        )
        async with factory() as db:
            user_record = await _save_snapshot(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                payload=_build_payload(
                    InternalMessage(role=MessageRole.USER, type=MessageType.TEXT, content="user body"),
                    external_message_id="message-user",
                    external_conversation_id="shared-conversation",
                    external_sender_id="user-sender",
                    references=(nested_reference,),
                ),
            )
            await _save_snapshot(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                payload=_build_payload(
                    InternalMessage(role=MessageRole.ASSISTANT, type=MessageType.TEXT, content="assistant body"),
                    external_message_id="message-assistant",
                    external_conversation_id="shared-conversation",
                    external_sender_id="assistant-sender",
                ),
                direction=MessagePlatformMessageDirection.OUTBOUND,
            )
            await db.commit()

        assistant_reference = MessagePlatformMessageReference(
            external_message_id="message-assistant",
            title="assistant title",
        )
        user_reference = MessagePlatformMessageReference(
            external_message_id="message-user",
            title="user title",
        )
        references = [assistant_reference, user_reference, assistant_reference]

        async with factory() as db:
            resolved = await resolve_message_references(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                external_conversation_id="shared-conversation",
                references=references,
            )
            stored_user_record = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=user_record.id,
            )

    assert [
        (
            reference.content,
            reference.role,
            reference.external_sender_id,
            reference.external_conversation_id,
            reference.title,
        )
        for reference in resolved
    ] == [
        ("assistant body", MessageRole.ASSISTANT, "assistant-sender", "shared-conversation", "assistant title"),
        ("user body", MessageRole.USER, "user-sender", "shared-conversation", "user title"),
        ("assistant body", MessageRole.ASSISTANT, "assistant-sender", "shared-conversation", "assistant title"),
    ]
    assert resolved[0] is not resolved[2]
    resolved[0].content = "changed body"
    resolved[0].title = "changed title"
    assert resolved[2].content == "assistant body"
    assert resolved[2].title == "assistant title"
    assert assistant_reference.content is None
    assert assistant_reference.title == "assistant title"
    assert user_reference.content is None
    assert stored_user_record is not None
    assert stored_user_record.references == [nested_reference.model_dump(mode="json")]


@pytest.mark.asyncio
async def test_extracts_only_text_from_committed_snapshots(database_factory) -> None:
    """验证字符串与文本片段的正文边界，以及无文本多模态内容的空结果。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True) as factory:
        seed = await _seed_database(factory)
        messages = (
            InternalMessage(role=MessageRole.USER, type=MessageType.TEXT, content=""),
            InternalMessage(role=MessageRole.USER, type=MessageType.TEXT, content="  \n "),
            InternalMessage(role=MessageRole.USER, type=MessageType.TEXT, content="line one\nline two"),
            InternalMessage(
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content=[
                    TextPart(text="first"),
                    ImagePart(image_url={"url": "https://example.invalid/image.png"}),
                    VoiceTextPart(text="voice", input_source="voice"),
                    FilePart(path="/private/file.txt"),
                    TextPart(text="last"),
                ],
            ),
            InternalMessage(
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content=[TextPart(text=""), VoiceTextPart(text="", input_source="voice")],
            ),
            InternalMessage(
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content=[ImagePart(image_url={"url": "https://example.invalid/only.png"})],
            ),
            InternalMessage(
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content=[FilePart(path="/private/only.txt")],
            ),
            InternalMessage(role=MessageRole.USER, type=MessageType.TEXT, content=[]),
            InternalMessage(role=MessageRole.USER, type=MessageType.TEXT, content=None),
            InternalMessage(
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content=None,
                conversation_summary=InternalConversationSummary(
                    through_message_id=1,
                    content="summary must not become quoted text",
                ),
                attachments=["/private/attachment.bin"],
                reasoning_content="private reasoning",
                provider_metadata={"provider": "private-provider"},
            ),
        )
        external_ids = (
            "content-empty",
            "content-whitespace",
            "content-newline",
            "content-parts",
            "content-empty-text-parts",
            "content-image-only",
            "content-file-only",
            "content-empty-list",
            "content-none",
            "content-summary-only",
        )
        expected_content = (
            "",
            "  \n ",
            "line one\nline two",
            "first\nvoice\nlast",
            "\n",
            None,
            None,
            None,
            None,
            None,
        )

        async with factory() as db:
            records = []
            for external_id, message in zip(external_ids, messages, strict=True):
                records.append(
                    await _save_snapshot(
                        db,
                        uid=seed["owner_uid"],
                        platform_id=seed["owner_primary_platform_id"],
                        payload=_build_payload(
                            message,
                            external_message_id=external_id,
                            external_conversation_id="content-conversation",
                        ),
                    )
                )
            await db.commit()

        async with factory() as db:
            resolved = await resolve_message_references(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                external_conversation_id="content-conversation",
                references=[MessagePlatformMessageReference(external_message_id=external_id) for external_id in external_ids],
            )
            summary_record = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=records[-1].id,
            )

    assert [reference.content for reference in resolved] == list(expected_content)
    assert summary_record is not None
    assert summary_record.message["content"] is None
    assert resolved[-1].content is None


@pytest.mark.asyncio
async def test_scope_identity_and_exact_external_values(database_factory) -> None:
    """验证用户、平台、对话及外部标识按原样精确隔离，且显式目标对话优先。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True) as factory:
        seed = await _seed_database(factory)
        scope_specs = (
            (seed["owner_uid"], seed["owner_primary_platform_id"], "scope-conversation", "same-id", "owner primary"),
            (seed["owner_uid"], seed["owner_secondary_platform_id"], "scope-conversation", "same-id", "owner secondary"),
            (seed["other_uid"], seed["other_platform_id"], "scope-conversation", "same-id", "other user"),
            (seed["owner_uid"], seed["owner_primary_platform_id"], "other-conversation", "same-id", "other conversation"),
            (seed["owner_uid"], seed["owner_primary_platform_id"], None, "conversation-shape", "none conversation"),
            (seed["owner_uid"], seed["owner_primary_platform_id"], "", "conversation-shape", "empty conversation"),
            (seed["owner_uid"], seed["owner_primary_platform_id"], "scope-conversation", "", "empty external id"),
            (seed["owner_uid"], seed["owner_primary_platform_id"], "scope-conversation", "0007", "leading zero id"),
            (seed["owner_uid"], seed["owner_primary_platform_id"], "scope-conversation", "Case-ID", "case-sensitive id"),
            (seed["owner_uid"], seed["owner_primary_platform_id"], "scope-conversation", "Case-ID ", "space-preserved id"),
        )

        async with factory() as db:
            for uid, platform_id, conversation_id, external_id, content in scope_specs:
                await _save_snapshot(
                    db,
                    uid=uid,
                    platform_id=platform_id,
                    payload=_build_payload(
                        InternalMessage(role=MessageRole.USER, type=MessageType.TEXT, content=content),
                        external_message_id=external_id,
                        external_conversation_id=conversation_id,
                        external_sender_id=f"sender-{uid}-{platform_id}",
                    ),
                )
            await db.commit()

        async with factory() as db:
            primary = await resolve_message_references(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                external_conversation_id="scope-conversation",
                references=[
                    MessagePlatformMessageReference(external_message_id="same-id"),
                    MessagePlatformMessageReference(external_message_id="same-id", external_conversation_id="other-conversation"),
                    MessagePlatformMessageReference(external_message_id="same-id", external_conversation_id="unknown-conversation"),
                    MessagePlatformMessageReference(external_message_id=""),
                    MessagePlatformMessageReference(external_message_id="0007"),
                    MessagePlatformMessageReference(external_message_id="Case-ID"),
                    MessagePlatformMessageReference(external_message_id="Case-ID "),
                    MessagePlatformMessageReference(external_message_id="missing-id", title="missing title"),
                ],
            )
            secondary = await resolve_message_references(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_secondary_platform_id"],
                external_conversation_id="scope-conversation",
                references=[MessagePlatformMessageReference(external_message_id="same-id")],
            )
            other = await resolve_message_references(
                db,
                uid=seed["other_uid"],
                platform_id=seed["other_platform_id"],
                external_conversation_id="scope-conversation",
                references=[MessagePlatformMessageReference(external_message_id="same-id")],
            )
            conversation_shapes = await resolve_message_references(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                external_conversation_id=None,
                references=[
                    MessagePlatformMessageReference(external_message_id="conversation-shape"),
                    MessagePlatformMessageReference(
                        external_message_id="conversation-shape",
                        external_conversation_id="",
                    ),
                ],
            )
            mismatched_scope_reference = MessagePlatformMessageReference(
                external_message_id="same-id",
                external_conversation_id="scope-conversation",
                external_sender_id="known-sender",
                role=MessageRole.ASSISTANT,
                title="known title",
            )
            mismatched_scope_results = []
            for uid, platform_id in (
                (seed["other_uid"], seed["owner_primary_platform_id"]),
                (seed["owner_uid"], seed["other_platform_id"]),
                ("missing-user", seed["owner_primary_platform_id"]),
                (seed["owner_uid"], 999),
            ):
                mismatched_scope_results.append(
                    await resolve_message_references(
                        db,
                        uid=uid,
                        platform_id=platform_id,
                        external_conversation_id="scope-conversation",
                        references=[mismatched_scope_reference],
                    )
                )

    assert [(reference.content, reference.external_conversation_id) for reference in primary] == [
        ("owner primary", "scope-conversation"),
        ("other conversation", "other-conversation"),
        (None, "unknown-conversation"),
        ("empty external id", "scope-conversation"),
        ("leading zero id", "scope-conversation"),
        ("case-sensitive id", "scope-conversation"),
        ("space-preserved id", "scope-conversation"),
        (None, None),
    ]
    assert primary[-1].title == "missing title"
    assert [(reference.content, reference.external_conversation_id) for reference in secondary] == [
        ("owner secondary", "scope-conversation"),
    ]
    assert [(reference.content, reference.external_conversation_id) for reference in other] == [
        ("other user", "scope-conversation"),
    ]
    assert [(reference.content, reference.external_conversation_id) for reference in conversation_shapes] == [
        ("none conversation", None),
        ("empty conversation", ""),
    ]
    assert [result[0].model_dump(mode="json") for result in mismatched_scope_results] == [mismatched_scope_reference.model_dump(mode="json")] * 4


@pytest.mark.asyncio
async def test_fills_only_missing_reference_fields_and_keeps_misses(database_factory) -> None:
    """验证命中时只补齐缺失字段，未命中引用保持空正文且不影响其他引用。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True) as factory:
        seed = await _seed_database(factory)
        async with factory() as db:
            await _save_snapshot(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                payload=_build_payload(
                    InternalMessage(role=MessageRole.USER, type=MessageType.TEXT, content="filled body"),
                    external_message_id="field-message",
                    external_conversation_id="fill-conversation",
                    external_sender_id="stored-sender",
                ),
            )
            await _save_snapshot(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                payload=_build_payload(
                    InternalMessage(role=MessageRole.ASSISTANT, type=MessageType.TEXT, content="provided body"),
                    external_message_id="field-message",
                    external_conversation_id="provided-conversation",
                    external_sender_id="stored-provided-sender",
                ),
                direction=MessagePlatformMessageDirection.OUTBOUND,
            )
            await db.commit()

        filled_reference = MessagePlatformMessageReference(
            external_message_id="field-message",
            title="filled title",
        )
        provided_reference = MessagePlatformMessageReference(
            external_message_id="field-message",
            external_conversation_id="provided-conversation",
            external_sender_id="",
            role=MessageRole.USER,
            title="provided title",
        )
        missing_reference = MessagePlatformMessageReference(
            external_message_id="not-found",
            title="missing title",
        )
        title_only_reference = MessagePlatformMessageReference(title="title only")

        async with factory() as db:
            resolved = await resolve_message_references(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                external_conversation_id="fill-conversation",
                references=[filled_reference, provided_reference, missing_reference, title_only_reference],
            )

    assert (
        resolved[0].content,
        resolved[0].role,
        resolved[0].external_sender_id,
        resolved[0].external_conversation_id,
        resolved[0].title,
    ) == ("filled body", MessageRole.USER, "stored-sender", "fill-conversation", "filled title")
    assert (
        resolved[1].content,
        resolved[1].role,
        resolved[1].external_sender_id,
        resolved[1].external_conversation_id,
        resolved[1].title,
    ) == ("provided body", MessageRole.USER, "", "provided-conversation", "provided title")
    assert (
        resolved[2].content,
        resolved[2].role,
        resolved[2].external_sender_id,
        resolved[2].external_conversation_id,
        resolved[2].title,
    ) == (None, None, None, None, "missing title")
    assert resolved[3].content is None
    assert resolved[3].title == "title only"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("direction", "role"),
    [
        pytest.param(MessagePlatformMessageDirection.INBOUND, MessageRole.USER, id="user-fragments"),
        pytest.param(MessagePlatformMessageDirection.OUTBOUND, MessageRole.ASSISTANT, id="assistant-fragments"),
    ],
)
async def test_linked_fragments_resolve_fragment_snapshot_only(
    database_factory,
    direction: MessagePlatformMessageDirection,
    role: MessageRole,
) -> None:
    """验证两条真实平台片段关联同一内部消息后仍按片段快照还原正文。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True) as factory:
        seed = await _seed_database(factory)
        session_id = f"fragment-session-{role.value}"
        async with factory() as db:
            db.add(
                ChatSession(
                    session_id=session_id,
                    uid=seed["owner_uid"],
                    profile_id=1,
                    source="weixin-openclaw",
                    message_platform_id=seed["owner_primary_platform_id"],
                )
            )
            await db.flush()
            internal_message = Message(
                session_id=session_id,
                uid=seed["owner_uid"],
                role=role,
                type=MessageType.TEXT,
                content="entire internal message",
                profile_id=1,
            )
            db.add(internal_message)
            await db.flush()
            assert internal_message.id is not None

            records = []
            for external_id, content in (("fragment-one", "fragment one"), ("fragment-two", "fragment two")):
                records.append(
                    await _save_snapshot(
                        db,
                        uid=seed["owner_uid"],
                        platform_id=seed["owner_primary_platform_id"],
                        direction=direction,
                        payload=_build_payload(
                            InternalMessage(role=role, type=MessageType.TEXT, content=content),
                            external_message_id=external_id,
                            external_conversation_id="fragment-conversation",
                            external_sender_id=f"{role.value}-sender",
                        ),
                    )
                )
            for record in records:
                assert (
                    await message_platform_message_crud.link_internal_message(
                        db,
                        uid=seed["owner_uid"],
                        platform_id=seed["owner_primary_platform_id"],
                        record_id=record.id,
                        session_id=session_id,
                        internal_message_id=internal_message.id,
                    )
                    is True
                )
            await db.commit()
            record_ids = [record.id for record in records]
            internal_message_id = internal_message.id

        async with factory() as db:
            linked_records = [
                await message_platform_message_crud.get(
                    db,
                    uid=seed["owner_uid"],
                    platform_id=seed["owner_primary_platform_id"],
                    record_id=record_id,
                )
                for record_id in record_ids
            ]
            resolved = await resolve_message_references(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                external_conversation_id="fragment-conversation",
                references=[MessagePlatformMessageReference(external_message_id="fragment-two")],
            )

    assert [(record.session_id, record.internal_message_id) for record in linked_records] == [
        (session_id, internal_message_id),
        (session_id, internal_message_id),
    ]
    assert resolved[0].content == "fragment two"
    assert resolved[0].role == role


@pytest.mark.asyncio
async def test_resolution_does_not_commit_or_modify_snapshot(database_factory) -> None:
    """验证服务不提交调用方事务，且返回修改不会写回引用或持久化快照。"""
    async with database_factory(tables=_DATABASE_TABLES, foreign_keys=True) as factory:
        seed = await _seed_database(factory)
        nested_reference = MessagePlatformMessageReference(
            external_message_id="nested-persisted-reference",
            content="nested persisted body",
            title="nested persisted title",
        )
        async with factory() as db:
            stored = await _save_snapshot(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                payload=_build_payload(
                    InternalMessage(role=MessageRole.USER, type=MessageType.TEXT, content="persistent body"),
                    external_message_id="persistent-message",
                    external_conversation_id="persistent-conversation",
                    references=(nested_reference,),
                ),
            )
            await db.commit()
            stored_id = stored.id

        pending_session_id = "rollback-marker-session"
        input_reference = MessagePlatformMessageReference(
            external_message_id="persistent-message",
            title="original title",
        )
        async with factory() as db:
            db.add(ChatSession(session_id=pending_session_id, uid=seed["owner_uid"], profile_id=1))
            resolved = await resolve_message_references(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                external_conversation_id="persistent-conversation",
                references=[input_reference],
            )
            resolved[0].title = "changed title"
            resolved[0].content = "changed body"
            record_in_transaction = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=stored_id,
            )
            assert record_in_transaction is not None
            assert record_in_transaction.references == [nested_reference.model_dump(mode="json")]
            assert input_reference.title == "original title"
            await db.rollback()

        async with factory() as db:
            assert await db.get(ChatSession, pending_session_id) is None
            persisted_record = await message_platform_message_crud.get(
                db,
                uid=seed["owner_uid"],
                platform_id=seed["owner_primary_platform_id"],
                record_id=stored_id,
            )

    assert persisted_record is not None
    assert persisted_record.message["content"] == "persistent body"
    assert persisted_record.references == [nested_reference.model_dump(mode="json")]
    assert input_reference.content is None


@pytest.mark.asyncio
async def test_id_lookup_on_unbound_session_raises() -> None:
    """验证确实需要查询时，未绑定会话的数据库异常继续交给调用方。"""
    async with AsyncSession() as db:
        with pytest.raises(UnboundExecutionError):
            await resolve_message_references(
                db,
                uid="unbound-owner",
                platform_id=1,
                external_conversation_id="unbound-conversation",
                references=[MessagePlatformMessageReference(external_message_id="needs-database")],
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reference", "expected_content", "expected_title", "expected_content_available"),
    [
        pytest.param(None, None, None, None, id="plain"),
        pytest.param(MessagePlatformMessageReference(content="随包原文", role=None), "随包原文", None, True, id="inline"),
        pytest.param(MessagePlatformMessageReference(content="", role=None), "", None, True, id="empty"),
        pytest.param(MessagePlatformMessageReference(title="仅标题"), None, "仅标题", False, id="title-only"),
    ],
)
async def test_submit_message_platform_input_accepts_future_platform_reference_shapes(
    database_factory,
    reference: MessagePlatformMessageReference | None,
    expected_content: str | None,
    expected_title: str | None,
    expected_content_available: bool | None,
) -> None:
    """验证未来来源平台以宽松引用契约提交正文并完成真实持久化与模型投影。"""
    uid = "future-platform-owner"
    profile_id = 1
    platform_id = 1
    session_id = "future-platform-session"
    profile_config = ProfileConfig.model_validate(
        {
            "channel": {},
            "security": {},
            "tool": {},
            "other": {},
            "memory": {"enabled": False},
        }
    )
    expected_persisted_references: list[dict[str, Any]] | None = None
    expected_model_references: list[dict[str, Any]] | None = None
    if reference is not None:
        expected_persisted_references = [
            {
                "user_message": "当前正文",
                "quoted_messages": [
                    {
                        "role": None,
                        "content": expected_content,
                        "title": expected_title,
                    }
                ],
            }
        ]
        expected_model_references = [
            {
                "user_message": "当前正文",
                "quoted_messages": [
                    {
                        "role": None,
                        "content": expected_content,
                        "title": expected_title,
                        "content_available": expected_content_available,
                    }
                ],
            }
        ]

    async with database_factory(foreign_keys=True) as factory:
        async with factory() as db:
            db.add_all(
                [
                    User(uid=uid, username="future-platform-user"),
                    Profile(
                        id=profile_id,
                        uid=uid,
                        name="future platform profile",
                        configs=profile_config.model_dump(mode="json"),
                    ),
                ]
            )
            await db.flush()
            db.add(
                MessagePlatform(
                    id=platform_id,
                    name="future-platform-instance",
                    platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                    uid=uid,
                    profile_id=profile_id,
                )
            )
            await db.flush()
            db.add(
                ChatSession(
                    session_id=session_id,
                    uid=uid,
                    profile_id=profile_id,
                    source="future-platform",
                    message_platform_id=platform_id,
                )
            )
            await db.commit()

        async with factory() as db:
            profile = await db.get(Profile, profile_id)
            assert profile is not None
            platform_message = PlatformMessagePayload(
                message=InternalMessage.from_user_input(content="当前正文"),
                external_message_id=None,
                external_conversation_id=None,
                external_sender_id=None,
                references=[] if reference is None else [reference],
            )
            initial_message, work, submission_status, confirmation_events = await submit_message_platform_input(
                db,
                uid=uid,
                session_id=session_id,
                profile=profile,
                message=platform_message.message.content,
                attachments=None,
                source="future-platform",
                platform_id=platform_id,
                platform_messages=[platform_message],
            )

            assert submission_status == "accepted"
            assert confirmation_events == []
            assert initial_message.role == MessageRole.USER
            assert initial_message.content == "当前正文"
            if expected_persisted_references is None:
                assert initial_message.message_references is None
            if expected_persisted_references is not None:
                assert initial_message.message_references is not None
                assert [item.model_dump(mode="json") for item in initial_message.message_references] == expected_persisted_references
            assert work.work_category == SessionReplyWorkCategory.FOREGROUND
            assert work.work_type == SessionReplyWorkType.FOREGROUND_REPLY
            assert work.source_type == SessionReplySourceType.USER_MESSAGE
            assert work.status == SessionReplyWorkStatus.READY_FOR_LLM
            assert work.id is not None
            assert initial_message.id is not None

            materialized_message = materialize_user_environment_prompts([initial_message])[0]
            assert isinstance(materialized_message.content, str)
            model_payload = json.loads(materialized_message.content)
            assert model_payload["user_message"] == "当前正文"
            if expected_model_references is None:
                assert "message_references" not in model_payload
            if expected_model_references is not None:
                assert model_payload["message_references"] == expected_model_references
                quoted_message = model_payload["message_references"][0]["quoted_messages"][0]
                assert expected_content_available is not None
                assert quoted_message["content_available"] is expected_content_available
                assert quoted_message["content"] == expected_content

            persisted_message = await db.get(Message, initial_message.id)
            assert persisted_message is not None
            assert persisted_message.uid == uid
            assert persisted_message.session_id == session_id
            assert persisted_message.content == "当前正文"
            assert persisted_message.message_references == expected_persisted_references

            stored_messages = await message_platform_message_crud.list_by_internal_message(
                db,
                uid=uid,
                platform_id=platform_id,
                internal_message_id=initial_message.id,
            )
            assert len(stored_messages) == 1
            stored_message = stored_messages[0]
            assert stored_message.uid == uid
            assert stored_message.platform_id == platform_id
            assert stored_message.session_id == session_id
            assert stored_message.internal_message_id == initial_message.id
            assert stored_message.direction == MessagePlatformMessageDirection.INBOUND
            assert stored_message.external_message_id is None
            assert stored_message.external_conversation_id is None
            assert stored_message.external_sender_id is None
            assert stored_message.external_key is None
            assert stored_message.message["content"] == "当前正文"
            assert stored_message.references == ([] if reference is None else [reference.model_dump(mode="json")])

            stored_session = await db.get(ChatSession, session_id)
            assert stored_session is not None
            assert stored_session.source == "future-platform"
            assert stored_session.message_platform_id == platform_id
            assert stored_session.message_platform_user_id is None
            stored_work = await db.get(SessionReplyWorkItem, work.id)
            assert stored_work is not None
            assert stored_work.source_id == str(initial_message.id)
