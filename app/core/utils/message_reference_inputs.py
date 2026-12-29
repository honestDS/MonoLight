"""
准备当前模型请求所需的消息引用附件输入，筛选有效的用户轮次，并将文件访问与图片处理结果保存在消息临时字段中。
"""

import asyncio

from PIL import Image

from app.core.exceptions import ForbiddenException, ParameterException, ResourceNotFoundException
from app.core.utils.file_access import resolve_user_temp_file
from app.core.utils.message_assembler import MessageAssembler
from app.models.message import (
    FilePart,
    ImagePart,
    InternalMessage,
    MessageReferenceAttachment,
    MessageReferenceAttachmentInput,
    MessageRole,
    MessageType,
)
from app.models.profile import ToolConfig


async def _prepare_message_reference_attachment_input(
    attachment: MessageReferenceAttachment,
    *,
    uid: str,
    image_understanding: bool,
    tool_config: ToolConfig,
) -> MessageReferenceAttachmentInput:
    """校验单个引用附件并生成当前请求使用的文件或图片输入结果。"""
    try:
        resolved_path = await resolve_user_temp_file(attachment.path, uid=uid)
    except ResourceNotFoundException:
        return MessageReferenceAttachmentInput(attachment=attachment, status="missing")
    except (ForbiddenException, ParameterException, OSError, ValueError):
        return MessageReferenceAttachmentInput(attachment=attachment, status="unavailable")

    if attachment.type == "file":
        return MessageReferenceAttachmentInput(
            attachment=attachment,
            part=FilePart(path=str(resolved_path)),
            status="attached",
        )

    if not image_understanding:
        return MessageReferenceAttachmentInput(attachment=attachment, status="unsupported")

    try:
        image_data_url = await asyncio.to_thread(
            MessageAssembler._image_to_data_url,
            str(resolved_path),
            tool_config,
        )
    except (OSError, ValueError, Image.DecompressionBombError):
        return MessageReferenceAttachmentInput(attachment=attachment, status="unavailable")

    return MessageReferenceAttachmentInput(
        attachment=attachment,
        part=ImagePart(image_url={"url": image_data_url}),
        status="attached",
    )


async def prepare_message_reference_inputs(
    messages: list[InternalMessage],
    *,
    uid: str,
    image_understanding: bool,
    tool_config: ToolConfig,
) -> None:
    """清空临时结果，定位最近有效用户轮次并写入去重后的引用附件准备结果。"""
    for message in messages:
        message.reference_attachment_inputs = None

    selected_message: InternalMessage | None = None
    for message in reversed(messages):
        if message.role != MessageRole.USER:
            continue
        if message.type not in {None, MessageType.TEXT}:
            continue
        if message.type is None and message.id is None and not message.message_references:
            continue
        selected_message = message
        break

    if selected_message is None:
        return
    if not selected_message.message_references:
        return

    prepared_inputs: list[MessageReferenceAttachmentInput] = []
    seen: set[tuple[str, str]] = set()
    for reference in selected_message.message_references:
        for quoted_message in reference.quoted_messages:
            for attachment in quoted_message.attachments:
                key = (attachment.type, attachment.path)
                if key in seen:
                    continue
                seen.add(key)
                prepared_inputs.append(
                    await _prepare_message_reference_attachment_input(
                        attachment,
                        uid=uid,
                        image_understanding=image_understanding,
                        tool_config=tool_config,
                    )
                )

    selected_message.reference_attachment_inputs = prepared_inputs
