"""
验证消息平台通用数据契约在包装、往返和发送回执中的可观察行为。
"""

import pytest
from pydantic import ValidationError

from app.models.message import (
    ImagePart,
    InternalMessage,
    MessageRole,
    TextPart,
    VoiceTextPart,
)
from app.schemas.message_platform import (
    MessagePlatformMessage,
    MessagePlatformMessageReference,
    MessagePlatformSendReceipt,
)


def test_ordinary_message_wrapper_preserves_internal_fields():
    """普通消息包装后保留内部消息内容并提供独立的外层默认字段。"""
    internal_message = InternalMessage(
        role=MessageRole.USER,
        content="普通消息正文",
        attachments=["photo.png"],
    )
    original_message = internal_message.model_dump()
    platform_message = MessagePlatformMessage(message=internal_message)

    assert platform_message.external_message_id is None
    assert platform_message.external_conversation_id is None
    assert platform_message.external_sender_id is None
    assert platform_message.references == []
    assert platform_message.message.model_dump() == original_message

    serialized_message = platform_message.model_dump(mode="json")["message"]
    assert serialized_message["content"] == "普通消息正文"
    assert serialized_message["role"] == MessageRole.USER.value
    assert serialized_message["attachments"] == ["photo.png"]


@pytest.mark.parametrize(
    ("role", "reference_content", "reference_title"),
    [
        (MessageRole.USER, "用户自己的引用正文", "用户摘要"),
        (MessageRole.ASSISTANT, "助手的引用正文", "助手摘要"),
        (None, "待还原作者的引用正文", "待还原作者摘要"),
    ],
    ids=["用户引用自己", "用户引用助手", "作者角色待还原"],
)
def test_reference_json_round_trip_preserves_independent_fields(
    role: MessageRole | None,
    reference_content: str,
    reference_title: str,
):
    """引用往返后保持当前正文、引用正文、摘要和外部上下文的独立对应关系。"""
    incoming_message_id = "incoming-message-1"
    reference_message_id = "000184467440737095516160001"
    internal_message = InternalMessage(role=MessageRole.USER, content="当前消息正文")
    internal_message_snapshot = internal_message.model_dump()
    platform_message = MessagePlatformMessage(
        message=internal_message,
        external_message_id=incoming_message_id,
        external_conversation_id="conversation-current",
        external_sender_id="sender-current",
        references=[
            MessagePlatformMessageReference(
                external_message_id=reference_message_id,
                external_conversation_id="conversation-reference",
                external_sender_id="sender-reference",
                role=role,
                content=reference_content,
                title=reference_title,
            )
        ],
    )
    assert platform_message.message.model_dump() == internal_message_snapshot

    restored = MessagePlatformMessage.model_validate_json(platform_message.model_dump_json())
    reference = restored.references[0]

    assert restored.message.model_dump() == internal_message_snapshot
    assert restored.external_message_id == incoming_message_id
    assert restored.external_conversation_id == "conversation-current"
    assert restored.external_sender_id == "sender-current"
    assert reference.role == role
    assert reference.content == reference_content
    assert reference.title == reference_title
    assert reference.external_message_id == reference_message_id
    assert reference.external_conversation_id == "conversation-reference"
    assert reference.external_sender_id == "sender-reference"


def test_reference_snapshots_round_trip_preserve_content_states_and_order():
    """引用快照 JSON 往返后保留各种最小输入形态、内容状态和原始顺序。"""
    platform_message = MessagePlatformMessage(
        message=InternalMessage(role=MessageRole.USER, content="当前正文"),
        references=[
            MessagePlatformMessageReference(external_message_id="id-only"),
            MessagePlatformMessageReference(content="content-only"),
            MessagePlatformMessageReference(title="title-only"),
            MessagePlatformMessageReference(content=""),
            MessagePlatformMessageReference(content="原始正文", title="独立摘要"),
        ],
    )

    restored = MessagePlatformMessage.model_validate_json(platform_message.model_dump_json())

    assert [reference.external_message_id for reference in restored.references] == ["id-only", None, None, None, None]
    assert [reference.content for reference in restored.references] == [None, "content-only", None, "", "原始正文"]
    assert [reference.title for reference in restored.references] == [None, None, "title-only", None, "独立摘要"]


@pytest.mark.parametrize(
    "model_type",
    [MessagePlatformMessage, MessagePlatformMessageReference],
    ids=["平台消息", "引用快照"],
)
@pytest.mark.parametrize(
    "field_name",
    ["external_message_id", "external_conversation_id", "external_sender_id"],
)
def test_external_identifier_fields_reject_numeric_values(model_type, field_name):
    """平台消息和引用的三个外部标识字段均按字符串契约拒绝数字值。"""
    values = {field_name: 123}
    if model_type is MessagePlatformMessage:
        values["message"] = InternalMessage(role=MessageRole.USER, content="正文")

    with pytest.raises(ValidationError):
        model_type(**values)


@pytest.mark.parametrize("success", [True, False], ids=["发送成功", "发送失败"])
def test_send_receipt_preserves_sent_segments_in_order(success: bool):
    """发送回执在成功或部分完成失败时保留已发送分段的顺序和标识。"""
    receipt = MessagePlatformSendReceipt(
        success=success,
        messages=[
            MessagePlatformMessage(
                message=InternalMessage(
                    id=42,
                    role=MessageRole.ASSISTANT,
                    content="第一段正文",
                ),
                external_message_id="sent-segment-1",
            ),
            MessagePlatformMessage(
                message=InternalMessage(
                    id=42,
                    role=MessageRole.ASSISTANT,
                    content="第二段正文",
                ),
                external_message_id=None,
            ),
        ],
    )
    restored = MessagePlatformSendReceipt.model_validate_json(receipt.model_dump_json())

    assert restored.success is success
    assert [message.message.id for message in restored.messages] == [42, 42]
    assert [message.message.content for message in restored.messages] == ["第一段正文", "第二段正文"]
    assert [message.external_message_id for message in restored.messages] == ["sent-segment-1", None]


@pytest.mark.parametrize("success", [True, False], ids=["成功且无消息", "失败且无消息"])
def test_send_receipt_allows_empty_messages(success: bool):
    """发送回执在两种结果状态下都允许没有已发送消息。"""
    receipt = MessagePlatformSendReceipt(success=success)
    restored = MessagePlatformSendReceipt.model_validate_json(receipt.model_dump_json())

    assert restored.success is success
    assert restored.messages == []


def test_default_message_lists_are_independent_between_instances():
    """消息引用列表和发送消息列表在不同实例间保持独立。"""
    internal_message = InternalMessage(role=MessageRole.USER, content="正文")
    first_message = MessagePlatformMessage(message=internal_message)
    second_message = MessagePlatformMessage(message=internal_message)

    first_message.references.append(MessagePlatformMessageReference(content="引用"))

    first_receipt = MessagePlatformSendReceipt(success=True)
    second_receipt = MessagePlatformSendReceipt(success=True)
    first_receipt.messages.append(first_message)

    assert second_message.references == []
    assert second_receipt.messages == []


def test_multimodal_message_round_trip_preserves_types_and_attachments():
    """通用消息 JSON 往返后保留文本、语音文本、图片正文类型及附件。"""
    content = [
        TextPart(text="文本片段"),
        VoiceTextPart(text="语音转写", input_source="voice"),
        ImagePart(image_url={"url": "https://example.test/image.png"}),
    ]
    platform_message = MessagePlatformMessage(
        message=InternalMessage(
            role=MessageRole.USER,
            content=content,
            attachments=["document.pdf"],
        )
    )

    restored = MessagePlatformMessage.model_validate_json(platform_message.model_dump_json())
    restored_content = restored.message.content

    assert isinstance(restored_content, list)
    assert type(restored_content[0]) is TextPart
    assert type(restored_content[1]) is VoiceTextPart
    assert type(restored_content[2]) is ImagePart
    assert [part.model_dump(mode="json") for part in restored_content] == [part.model_dump(mode="json") for part in content]
    assert restored.message.attachments == ["document.pdf"]
