"""
负责按持久化消息快照还原消息引用的文本正文、附件及缺失归属字段。
"""

from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.message_platform.message import message_platform_message_crud
from app.core.utils.message_references import reference_attachments_from_message
from app.models.message import InternalMessage, TextPart
from app.schemas.message_platform import MessagePlatformMessageReference


def _extract_snapshot_text(content: str | Sequence[object] | None) -> str | None:
    """从内部消息正文中按顺序提取文本片段。"""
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


async def _resolve_message_reference(
    db: AsyncSession,
    *,
    uid: str,
    platform_id: int,
    external_conversation_id: str | None,
    reference: MessagePlatformMessageReference,
) -> MessagePlatformMessageReference:
    """还原单条消息引用，按外部消息快照补充正文、附件与归属字段并保留已有字段。"""
    resolved_reference = reference.model_copy(deep=True)
    if resolved_reference.external_message_id is None:
        return resolved_reference

    query_conversation_id = resolved_reference.external_conversation_id
    if query_conversation_id is None:
        query_conversation_id = external_conversation_id

    record = await message_platform_message_crud.get_by_external_id(
        db,
        uid=uid,
        platform_id=platform_id,
        external_conversation_id=query_conversation_id,
        external_message_id=resolved_reference.external_message_id,
    )
    if record is None:
        return resolved_reference

    snapshot = InternalMessage.model_validate(record.message)
    if resolved_reference.content is None:
        resolved_reference.content = _extract_snapshot_text(snapshot.content)
    if resolved_reference.role is None:
        resolved_reference.role = snapshot.role
    if resolved_reference.external_sender_id is None:
        resolved_reference.external_sender_id = record.external_sender_id
    if resolved_reference.external_conversation_id is None:
        resolved_reference.external_conversation_id = query_conversation_id
    snapshot_attachments = reference_attachments_from_message(snapshot)
    for snapshot_attachment in snapshot_attachments:
        duplicate = False
        for existing_attachment in resolved_reference.attachments:
            if existing_attachment.type != snapshot_attachment.type:
                continue
            if existing_attachment.path != snapshot_attachment.path:
                continue
            duplicate = True
            break
        if duplicate:
            continue
        resolved_reference.attachments.append(snapshot_attachment.model_copy(deep=True))
    return resolved_reference


async def resolve_message_references(
    db: AsyncSession,
    *,
    uid: str,
    platform_id: int,
    external_conversation_id: str | None,
    references: Sequence[MessagePlatformMessageReference],
) -> list[MessagePlatformMessageReference]:
    """按输入顺序返回引用的独立副本；带有 ID 时，通过调用上下文中的用户、平台及目标对话精确查询快照并补充缺失正文、归属字段及附件；已有正文值（包括空字符串）保持不变，title 独立保留为摘要；事务由调用方管理。"""
    resolved_references: list[MessagePlatformMessageReference] = []
    for reference in references:
        resolved_reference = await _resolve_message_reference(
            db,
            uid=uid,
            platform_id=platform_id,
            external_conversation_id=external_conversation_id,
            reference=reference,
        )
        resolved_references.append(resolved_reference)
    return resolved_references
