"""
提供消息平台入站提交与发送回执保存服务，完成消息快照、引用还原、消息关联和会话回复队列衔接。
"""

from collections.abc import Sequence
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import ERR_SESSION_NO_PERMISSION
from app.core.crud.message_platform.message import message_platform_message_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.session import session_crud
from app.core.exceptions import ParameterException
from app.core.message_platforms.message_reference import resolve_message_references
from app.core.session_reply_queue import session_reply_queue_manager
from app.core.utils.context_messages import merge_user_message_contents
from app.models.message import (
    InternalMessage,
    InternalMessageReference,
    InternalQuotedMessage,
    TextPart,
)
from app.models.message_platform_message import MessagePlatformMessage as StoredMessagePlatformMessage
from app.models.message_platform_message import MessagePlatformMessageDirection
from app.models.profile import Profile
from app.models.session_reply_work_item import SessionReplyWorkItem
from app.schemas.message_platform import MessagePlatformMessage, MessagePlatformSendReceipt

__all__ = ["save_message_platform_send_receipt", "submit_message_platform_input"]


def _extract_plain_text(content: str | Sequence[object] | None) -> str | None:
    """从平台消息正文中提取按顺序排列的纯文本内容。"""
    if isinstance(content, str):
        return content
    if content is None:
        return None
    text_parts: list[str] = []
    for part in content:
        if isinstance(part, TextPart):
            text_parts.append(part.text)
    if not text_parts:
        return None
    return "\n".join(text_parts)


async def _resolve_internal_message_id(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    internal_message_id: int | None,
) -> int | None:
    """校验内部消息编号并返回属于指定用户和会话的有效编号。"""
    if not isinstance(internal_message_id, int) or isinstance(internal_message_id, bool) or internal_message_id <= 0:
        return None

    internal_message = await message_crud.get(db, internal_message_id)
    if internal_message is None or internal_message.uid != uid or internal_message.session_id != session_id:
        return None
    return internal_message_id


async def save_message_platform_send_receipt(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    source: str,
    receipt: MessagePlatformSendReceipt,
    internal_message_id: int | None = None,
) -> None:
    """依据发送回执逐条保存已完成的出站平台消息快照，并关联当前会话与有效内部消息。"""
    if not receipt.messages:
        return

    session = await session_crud.get_by_session_id(db, session_id)
    if session is None or session.uid != uid or session.source != source or session.message_platform_id is None:
        return

    platform_id = session.message_platform_id
    valid_internal_message_id = await _resolve_internal_message_id(
        db,
        uid=uid,
        session_id=session_id,
        internal_message_id=internal_message_id,
    )

    for platform_message in receipt.messages:
        stored_message = await message_platform_message_crud.save(
            db,
            uid=uid,
            platform_id=platform_id,
            direction=MessagePlatformMessageDirection.OUTBOUND,
            message=platform_message,
        )
        if stored_message is None:
            return

        association_succeeded = await message_platform_message_crud.link_internal_message(
            db,
            uid=uid,
            platform_id=platform_id,
            record_id=stored_message.id,
            session_id=session_id,
            internal_message_id=valid_internal_message_id,
        )
        if not association_succeeded:
            return


async def _save_and_associate_inbound_platform_messages(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    platform_id: int | None,
    platform_messages: Sequence[MessagePlatformMessage],
) -> tuple[list[MessagePlatformMessage], list[StoredMessagePlatformMessage]]:
    """保存入站平台快照，筛选可提交消息并先关联到目标会话。"""
    accepted_platform_messages: list[MessagePlatformMessage] = []
    stored_messages: list[StoredMessagePlatformMessage] = []
    accepted_record_ids: set[int] = set()
    if platform_id is None:
        return list(platform_messages), stored_messages

    for platform_message in platform_messages:
        stored_message = await message_platform_message_crud.save(
            db,
            uid=uid,
            platform_id=platform_id,
            direction=MessagePlatformMessageDirection.INBOUND,
            message=platform_message,
        )
        if stored_message is None:
            raise ParameterException(ERR_SESSION_NO_PERMISSION)
        if stored_message.internal_message_id is not None:
            continue
        if stored_message.id in accepted_record_ids:
            continue
        accepted_record_ids.add(stored_message.id)
        accepted_platform_messages.append(platform_message)
        stored_messages.append(stored_message)

    for stored_message in stored_messages:
        association_succeeded = await message_platform_message_crud.link_internal_message(
            db,
            uid=uid,
            platform_id=platform_id,
            record_id=stored_message.id,
            session_id=session_id,
            internal_message_id=None,
        )
        if not association_succeeded:
            raise ParameterException(ERR_SESSION_NO_PERMISSION)
    return accepted_platform_messages, stored_messages


async def _build_internal_message_references(
    db: AsyncSession,
    *,
    uid: str,
    platform_id: int | None,
    platform_messages: Sequence[MessagePlatformMessage],
) -> list[InternalMessageReference] | None:
    """按平台消息顺序还原引用并转换为模型可见的内部引用结构。"""
    message_references: list[InternalMessageReference] = []
    for platform_message in platform_messages:
        if not platform_message.references:
            continue

        resolved_references = []
        for reference in platform_message.references:
            resolved_references.append(reference.model_copy(deep=True))
        if platform_id is not None:
            resolved_references = await resolve_message_references(
                db,
                uid=uid,
                platform_id=platform_id,
                external_conversation_id=platform_message.external_conversation_id,
                references=resolved_references,
            )

        for original_reference, resolved_reference in zip(platform_message.references, resolved_references):
            copied_attachments = []
            for attachment in resolved_reference.attachments:
                copied_attachments.append(attachment.model_copy(deep=True))
            original_reference.attachments = copied_attachments
        quoted_messages: list[InternalQuotedMessage] = []
        for reference in resolved_references:
            quoted_attachments = []
            for attachment in reference.attachments:
                quoted_attachments.append(attachment.model_copy(deep=True))
            quoted_messages.append(
                InternalQuotedMessage(
                    role=reference.role,
                    content=reference.content,
                    title=reference.title,
                    attachments=quoted_attachments,
                )
            )
        message_references.append(
            InternalMessageReference(
                user_message=_extract_plain_text(platform_message.message.content),
                quoted_messages=quoted_messages,
            )
        )

    if not message_references:
        return None
    return message_references


async def _link_inbound_platform_messages(
    db: AsyncSession,
    *,
    uid: str,
    platform_id: int,
    session_id: str,
    internal_message_id: int | None,
    stored_messages: Sequence[StoredMessagePlatformMessage],
) -> None:
    """将入站平台快照补充关联到已提交的内部消息。"""
    for stored_message in stored_messages:
        association_succeeded = await message_platform_message_crud.link_internal_message(
            db,
            uid=uid,
            platform_id=platform_id,
            record_id=stored_message.id,
            session_id=session_id,
            internal_message_id=internal_message_id,
        )
        if not association_succeeded:
            raise ParameterException(ERR_SESSION_NO_PERMISSION)


def _merge_platform_inputs(
    platform_messages: Sequence[MessagePlatformMessage],
) -> tuple[str | list[Any], list[str], bool]:
    """合并平台消息正文、附件与引用标记，保留各正文片段的原始内容。"""
    contents = []
    attachments: list[str] = []
    has_quote = False
    for platform_message in platform_messages:
        contents.append(platform_message.message.content)
        attachments.extend(platform_message.message.attachments or [])
        if platform_message.references:
            has_quote = True

    message = merge_user_message_contents(contents)
    if isinstance(message, str):
        message = message.strip()
    return message, attachments, has_quote


async def submit_message_platform_input(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile: Profile,
    message: str | list[dict[str, Any]],
    attachments: list[str] | None,
    source: str,
    platform_id: int | None,
    platform_messages: Sequence[MessagePlatformMessage] | None = None,
    has_quote: bool = False,
    additional_system_prompt: str | None = None,
    stream_requested: bool = False,
) -> tuple[InternalMessage, SessionReplyWorkItem, str, list[dict[str, Any]]] | None:
    """提交消息平台入站内容，保存并关联快照、转换引用后返回会话回复工作结果，重放已提交消息时完成事务提交并返回空结果。"""
    normalized_platform_messages: list[MessagePlatformMessage] = []
    if platform_messages is not None:
        normalized_platform_messages = list(platform_messages)

    accepted_platform_messages, stored_messages = await _save_and_associate_inbound_platform_messages(
        db,
        uid=uid,
        session_id=session_id,
        platform_id=platform_id,
        platform_messages=normalized_platform_messages,
    )
    if platform_id is not None and normalized_platform_messages and not accepted_platform_messages:
        await db.commit()
        return None

    if len(accepted_platform_messages) < len(normalized_platform_messages):
        message, attachments, has_quote = _merge_platform_inputs(accepted_platform_messages)

    message_references = await _build_internal_message_references(
        db,
        uid=uid,
        platform_id=platform_id,
        platform_messages=accepted_platform_messages,
    )
    for stored_message, platform_message in zip(stored_messages, accepted_platform_messages):
        references = []
        for reference in platform_message.references:
            references.append(reference.model_dump(mode="json"))
        if stored_message.references == references:
            continue
        stored_message.references = references
        db.add(stored_message)
    initial_message, work, submission_status, confirmation_update_events = await session_reply_queue_manager.submit_user_message(
        db,
        uid=uid,
        session_id=session_id,
        profile=profile,
        message=message,
        attachments=attachments,
        source=source,
        stream_requested=stream_requested,
        has_quote=has_quote,
        additional_system_prompt=additional_system_prompt,
        message_references=message_references,
    )
    if stored_messages:
        await _link_inbound_platform_messages(
            db,
            uid=uid,
            platform_id=platform_id,
            session_id=session_id,
            internal_message_id=initial_message.id,
            stored_messages=stored_messages,
        )
        await db.commit()
    return initial_message, work, submission_status, confirmation_update_events
