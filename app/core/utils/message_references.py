"""
提供消息引用分组的序列化、还原、合并、模型投影及日志展示能力。
"""

import json
from collections.abc import Sequence
from typing import Any

from app.models.message import (
    FilePart,
    InternalMessage,
    InternalMessageReference,
    Message,
    MessageReferenceAttachment,
    MessageReferenceAttachmentInput,
)


def reference_attachments_from_message(message: InternalMessage) -> list[MessageReferenceAttachment]:
    """从平台消息快照的路径附件和文件内容中生成去重的引用附件。"""
    attachments: list[MessageReferenceAttachment] = []
    seen: set[tuple[str, str]] = set()

    for path in message.attachments or []:
        if not path:
            continue
        attachment_type = message.attachment_types.get(path, "file")
        key = (attachment_type, path)
        if key in seen:
            continue
        seen.add(key)
        attachments.append(MessageReferenceAttachment(type=attachment_type, path=path))

    if not isinstance(message.content, list):
        return attachments
    for part in message.content:
        if not isinstance(part, FilePart):
            continue
        path = part.path
        if not path:
            continue
        key = ("file", path)
        if key in seen:
            continue
        seen.add(key)
        attachments.append(MessageReferenceAttachment(type="file", path=path))
    return attachments


def serialize_message_references(
    references: Sequence[InternalMessageReference] | None,
) -> list[dict[str, Any]] | None:
    """按引用分组顺序生成可持久化的 JSON 数据，普通消息返回 None。"""
    if not references:
        return None

    serialized: list[dict[str, Any]] = []
    for reference in references:
        serialized.append(reference.model_dump(mode="json"))
    return serialized


def format_message_for_log(message: InternalMessage) -> Any:
    """将消息格式化为日志内容，普通消息保留原始正文。"""
    if not message.message_references:
        return message.content

    return json.dumps(
        {
            "user_message": message.model_dump(mode="json", include={"content"})["content"],
            "message_references": serialize_message_references(message.message_references),
        },
        ensure_ascii=False,
    )


def load_message_references(
    references: Sequence[dict[str, Any] | InternalMessageReference] | None,
) -> list[InternalMessageReference] | None:
    """校验引用分组并生成与输入对象相互独立的内部消息引用副本。"""
    if not references:
        return None

    loaded: list[InternalMessageReference] = []
    for reference in references:
        loaded.append(InternalMessageReference.model_validate(reference).model_copy(deep=True))
    return loaded


def merge_message_references(messages: Sequence[Message]) -> list[InternalMessageReference] | None:
    """按消息顺序加载并展开各消息携带的引用分组，空结果返回 None。"""
    merged: list[InternalMessageReference] = []
    for message in messages:
        message_references = load_message_references(message.message_references)
        if message_references is None:
            continue
        merged.extend(message_references)

    if not merged:
        return None
    return merged


def _find_reference_attachment_input(
    attachment: MessageReferenceAttachment,
    attachment_inputs: Sequence[MessageReferenceAttachmentInput] | None,
) -> MessageReferenceAttachmentInput | None:
    """按引用附件的类型和路径查找已准备的附件输入结果。"""
    if attachment_inputs is None:
        return None
    for candidate in attachment_inputs:
        if candidate.attachment.type != attachment.type:
            continue
        if candidate.attachment.path != attachment.path:
            continue
        return candidate
    return None


def _find_or_append_media_part(part: Any, media_parts: list[Any] | None) -> int | None:
    """按媒体部分相等关系复用或追加独立副本并返回其索引。"""
    if media_parts is None:
        return None
    for index, media_part in enumerate(media_parts):
        if media_part != part:
            continue
        return index
    media_parts.append(part.model_copy(deep=True))
    return len(media_parts) - 1


def message_references_for_model(
    references: Sequence[InternalMessageReference],
    *,
    attachment_inputs: Sequence[MessageReferenceAttachmentInput] | None = None,
    media_parts: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """将引用分组投影为模型可见结构并标记每条正文的可用性。"""
    projected: list[dict[str, Any]] = []
    for reference in references:
        quoted_messages: list[dict[str, Any]] = []
        for quote in reference.quoted_messages:
            quoted_message = quote.model_dump(mode="json")
            if not quote.attachments:
                quoted_message["content_available"] = quote.content is not None
                quoted_messages.append(quoted_message)
                continue

            projected_attachments: list[dict[str, Any]] = []
            actual_attachment_available = False
            for attachment in quote.attachments:
                projected_attachment: dict[str, Any] = {
                    "type": attachment.type,
                    "path": attachment.path,
                    "content_available": False,
                    "status": "not_attached",
                }
                attachment_input = _find_reference_attachment_input(attachment, attachment_inputs)
                if attachment_input is None:
                    projected_attachments.append(projected_attachment)
                    continue

                projected_attachment["status"] = attachment_input.status
                if attachment_input.part is None:
                    projected_attachments.append(projected_attachment)
                    continue

                attachment_index = _find_or_append_media_part(attachment_input.part, media_parts)
                if attachment_index is None:
                    projected_attachments.append(projected_attachment)
                    continue
                projected_attachment["attachment_index"] = attachment_index
                projected_attachment["content_available"] = True
                actual_attachment_available = True
                projected_attachments.append(projected_attachment)

            quoted_message["attachments"] = projected_attachments
            quoted_message["content_available"] = quote.content is not None
            if quote.content == "":
                quoted_message["content_available"] = False
            if actual_attachment_available:
                quoted_message["content_available"] = True
            quoted_messages.append(quoted_message)
        projected.append(
            {
                "user_message": reference.user_message,
                "quoted_messages": quoted_messages,
            }
        )
    return projected
