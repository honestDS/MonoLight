"""
验证微信 OpenClaw 文本和媒体发送响应转换后的通用发送回执行为。
"""

import copy

import pytest

from app.adapters.weixin_openclaw.response import convert_send_receipt
from app.models.message import InternalMessage, MessageRole


def _assert_success_receipt(
    receipt,
    *,
    text: str,
    peer: str,
    expected_message_id: str | None,
    expected_sender_id: str | None,
) -> None:
    """断言一条成功文本回执的对外字段。"""
    assert receipt.success is True
    assert len(receipt.messages) == 1

    sent_message = receipt.messages[0]
    assert sent_message.message.role == MessageRole.ASSISTANT
    assert sent_message.message.content == text
    assert sent_message.external_conversation_id == peer
    assert sent_message.external_sender_id == expected_sender_id
    assert sent_message.external_message_id == expected_message_id


@pytest.mark.parametrize(
    ("text", "account_id", "expected_sender_id"),
    [
        pytest.param("", "account-1", "account-1", id="empty-text-with-sender"),
        pytest.param(" \n\t", "", None, id="whitespace-text-without-sender"),
        pytest.param("第一行\n第二行\n", "account-2", "account-2", id="multiline-text-with-sender"),
    ],
)
def test_convert_send_receipt_preserves_text_and_context(text, account_id, expected_sender_id):
    """成功回执保留实际发送文本、peer、助手角色及账号发送者。"""
    receipt = convert_send_receipt(
        {"message_id": "server-message-id"},
        user_id="peer",
        message=InternalMessage(role=MessageRole.ASSISTANT, content=text),
        account_id=account_id,
    )

    _assert_success_receipt(
        receipt,
        text=text,
        peer="peer",
        expected_message_id="server-message-id",
        expected_sender_id=expected_sender_id,
    )


@pytest.mark.parametrize(
    ("response", "expected_message_id"),
    [
        pytest.param(
            {"message_id": "184467440737095516160001"},
            "184467440737095516160001",
            id="large-id-string",
        ),
        pytest.param(
            {"message_id": 184467440737095516160001},
            "184467440737095516160001",
            id="large-python-int",
        ),
        pytest.param(
            {"message_id": "000184467440737095516160001"},
            "000184467440737095516160001",
            id="leading-zero-id-string",
        ),
    ],
)
def test_convert_send_receipt_uses_top_level_server_message_id(response, expected_message_id):
    """成功回执只保留顶层服务端消息 ID，并按字符串契约输出。"""
    receipt = convert_send_receipt(
        response,
        user_id="peer",
        message=InternalMessage(role=MessageRole.ASSISTANT, content="实际发送文本"),
    )

    _assert_success_receipt(
        receipt,
        text="实际发送文本",
        peer="peer",
        expected_message_id=expected_message_id,
        expected_sender_id=None,
    )


@pytest.mark.parametrize(
    "response",
    [
        pytest.param({"client_id": "client-id", "seq": 7}, id="client-and-seq"),
        pytest.param({"data": {"message_id": "nested-message-id"}}, id="nested-message-id"),
        pytest.param({"request_id": "request-id"}, id="request-id"),
    ],
)
def test_convert_send_receipt_does_not_use_non_server_ids(response):
    """客户端、序号、嵌套字段和请求 ID 均不替代顶层服务端消息 ID。"""
    receipt = convert_send_receipt(
        response,
        user_id="peer",
        message=InternalMessage(role=MessageRole.ASSISTANT, content="实际发送文本"),
    )

    _assert_success_receipt(
        receipt,
        text="实际发送文本",
        peer="peer",
        expected_message_id=None,
        expected_sender_id=None,
    )


@pytest.mark.parametrize(
    "response",
    [
        pytest.param({}, id="missing-message-id"),
        pytest.param({"message_id": " \n\t "}, id="blank-message-id"),
        pytest.param({"message_id": True}, id="bool-message-id"),
        pytest.param({"message_id": 1.5}, id="float-message-id"),
        pytest.param({"message_id": {"value": "message-id"}}, id="dict-message-id"),
    ],
)
def test_convert_send_receipt_keeps_text_when_message_id_is_unusable(response):
    """缺失或不可用的消息 ID 不影响成功状态和实际发送文本。"""
    receipt = convert_send_receipt(
        response,
        user_id="peer",
        message=InternalMessage(role=MessageRole.ASSISTANT, content="保留的实际文本"),
    )

    _assert_success_receipt(
        receipt,
        text="保留的实际文本",
        peer="peer",
        expected_message_id=None,
        expected_sender_id=None,
    )


@pytest.mark.parametrize("status_field", ["ret", "errcode"], ids=["ret", "errcode"])
@pytest.mark.parametrize(
    "success_code",
    [None, "", 0, "0"],
    ids=["none", "empty-string", "zero-int", "zero-string"],
)
def test_convert_send_receipt_accepts_each_success_code(status_field, success_code):
    """ret 或 errcode 为任一成功码时都生成成功文本回执。"""
    response = {status_field: success_code, "message_id": "server-message-id"}
    receipt = convert_send_receipt(
        response,
        user_id="peer",
        message=InternalMessage(role=MessageRole.ASSISTANT, content="成功文本"),
    )

    _assert_success_receipt(
        receipt,
        text="成功文本",
        peer="peer",
        expected_message_id="server-message-id",
        expected_sender_id=None,
    )


@pytest.mark.parametrize(
    ("status_field", "failure_code"),
    [
        pytest.param("ret", 1, id="nonzero-ret"),
        pytest.param("errcode", 1, id="nonzero-errcode"),
        pytest.param("ret", "1", id="nonzero-string-ret"),
        pytest.param("errcode", "failed", id="nonzero-string-errcode"),
    ],
)
def test_convert_send_receipt_rejects_any_non_success_code(status_field, failure_code):
    """任一非成功 ret 或 errcode 都返回失败且不保留消息。"""
    response = {status_field: failure_code, "message_id": "server-message-id"}

    receipt = convert_send_receipt(
        response,
        user_id="peer",
        message=InternalMessage(role=MessageRole.ASSISTANT, content="不应发送的文本"),
    )

    assert receipt.success is False
    assert receipt.messages == []


def test_convert_send_receipt_converts_segments_independently():
    """两次单响应转换分别保留分段文本与对应服务端消息 ID。"""
    first_receipt = convert_send_receipt(
        {"message_id": "segment-message-id-1"},
        user_id="peer",
        message=InternalMessage(role=MessageRole.ASSISTANT, content="第一段实际文本"),
    )
    second_receipt = convert_send_receipt(
        {"message_id": "segment-message-id-2"},
        user_id="peer",
        message=InternalMessage(role=MessageRole.ASSISTANT, content="第二段实际文本"),
    )

    _assert_success_receipt(
        first_receipt,
        text="第一段实际文本",
        peer="peer",
        expected_message_id="segment-message-id-1",
        expected_sender_id=None,
    )
    _assert_success_receipt(
        second_receipt,
        text="第二段实际文本",
        peer="peer",
        expected_message_id="segment-message-id-2",
        expected_sender_id=None,
    )


def test_convert_send_receipt_keeps_response_and_return_object_independent():
    """转换不修改输入响应，输入后续变化也不影响已返回的回执。"""
    response = {"ret": 0, "message_id": "server-message-id", "nested": {"value": "original"}}
    response_snapshot = copy.deepcopy(response)

    receipt = convert_send_receipt(
        response,
        user_id="peer",
        message=InternalMessage(role=MessageRole.ASSISTANT, content="独立文本"),
    )

    assert response == response_snapshot
    response["message_id"] = "changed-message-id"
    response["nested"]["value"] = "changed"
    assert receipt.messages[0].external_message_id == "server-message-id"
    assert receipt.messages[0].message.content == "独立文本"


@pytest.mark.parametrize(
    ("attachment_type", "response", "expected_message_id"),
    [
        pytest.param(
            "image",
            {"message_id": 184467440737095516160001},
            "184467440737095516160001",
            id="image-large-id-int",
        ),
        pytest.param(
            "image",
            {"message_id": "184467440737095516160001"},
            "184467440737095516160001",
            id="image-large-id-string",
        ),
        pytest.param(
            "image",
            {"client_id": "client-id"},
            None,
            id="image-missing-id",
        ),
        pytest.param(
            "file",
            {"message_id": 184467440737095516160001},
            "184467440737095516160001",
            id="file-large-id-int",
        ),
        pytest.param(
            "file",
            {"message_id": "184467440737095516160001"},
            "184467440737095516160001",
            id="file-large-id-string",
        ),
        pytest.param(
            "file",
            {"client_id": "client-id"},
            None,
            id="file-missing-id",
        ),
    ],
)
def test_convert_send_receipt_preserves_media_and_message_independence(attachment_type, response, expected_message_id):
    """纯图片或文件回执保留附件字段，并与输入消息及响应独立。"""
    attachment_path = "temp/temp_owner/reference.bin"
    message = InternalMessage(
        role=MessageRole.ASSISTANT,
        attachments=[attachment_path],
        attachment_types={attachment_path: attachment_type},
    )
    response_snapshot = copy.deepcopy(response)
    message_snapshot = message.model_copy(deep=True)

    receipt = convert_send_receipt(
        response,
        user_id="peer",
        message=message,
        account_id="account",
    )

    assert response == response_snapshot
    assert message == message_snapshot
    assert receipt.success is True
    assert len(receipt.messages) == 1

    sent_message = receipt.messages[0]
    assert sent_message.external_message_id == expected_message_id
    assert sent_message.external_conversation_id == "peer"
    assert sent_message.external_sender_id == "account"
    assert sent_message.message.role == MessageRole.ASSISTANT
    assert sent_message.message.content is None
    assert sent_message.message.attachments == [attachment_path]
    assert sent_message.message.attachment_types == {attachment_path: attachment_type}

    changed_attachment_path = "temp/temp_owner/changed.bin"
    message.attachments[:] = [changed_attachment_path]
    message.attachment_types.clear()
    message.attachment_types[changed_attachment_path] = "file"

    assert sent_message.message.attachments == [attachment_path]
    assert sent_message.message.attachment_types == {attachment_path: attachment_type}
