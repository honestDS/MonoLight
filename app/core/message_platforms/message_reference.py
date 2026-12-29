"""
负责按持久化消息快照还原消息引用的文本正文及缺失归属字段。
"""

from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.message_platform.message import message_platform_message_crud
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
    """还原单条缺少正文的消息引用，并保留其已有字段。"""
    resolved_reference = reference.model_copy(deep=True)
    if resolved_reference.content is not None:
        return resolved_reference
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
    resolved_reference.content = _extract_snapshot_text(snapshot.content)
    if resolved_reference.role is None:
        resolved_reference.role = snapshot.role
    if resolved_reference.external_sender_id is None:
        resolved_reference.external_sender_id = record.external_sender_id
    if resolved_reference.external_conversation_id is None:
        resolved_reference.external_conversation_id = query_conversation_id
    return resolved_reference


async def resolve_message_references(
    db: AsyncSession,
    *,
    uid: str,
    platform_id: int,
    external_conversation_id: str | None,
    references: Sequence[MessagePlatformMessageReference],
) -> list[MessagePlatformMessageReference]:
    """按输入顺序返回引用的独立副本；已有 content（包括空字符串）直接采用；正文待获取且带有 ID 时，通过调用上下文中的用户、平台及目标对话精确查询；content=None 表示文本原文待获取，title 独立保留为摘要；事务由调用方管理。"""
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
