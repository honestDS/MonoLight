"""
从模型回复与会话事件中提取微信可发送的文本和文件。
识别公共审计确认的可读文本，复用助手文件解析与合并规则。
转换单次实际发送文本与服务端消息 ID 为通用发送回执。
"""

from __future__ import annotations

import json
from typing import Any

from app.core.utils.assistant_files import merge_assistant_files, parse_assistant_files_content
from app.models.message import InternalMessage, MessageRole
from app.schemas.message_platform import MessagePlatformMessage, MessagePlatformSendReceipt


def _parse_audit_confirmation_text(content: object) -> str | None:
    # 识别审计确认内容并提取其中的可读说明
    try:
        payload = json.loads(content) if isinstance(content, str) else content
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("type") != "audit_confirmation":
        return None
    plain_text = payload.get("plain_text")
    return plain_text if isinstance(plain_text, str) and plain_text else None


def extract_reply_text(llm_response: dict[str, Any]) -> str:
    # 从首个模型回复选择项提取文本，优先采用审计确认说明
    choices = llm_response.get("choices") if isinstance(llm_response, dict) else None
    if not choices:
        return ""
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else ""
    audit_text = _parse_audit_confirmation_text(content)
    if audit_text is not None:
        return audit_text
    return parse_assistant_files_content(content)


def extract_reply_files(llm_response: dict[str, Any]) -> list[dict[str, Any]]:
    # 合并回复顶层和首个消息中的文件信息
    choices = llm_response.get("choices") if isinstance(llm_response, dict) else None
    message = choices[0].get("message") if choices and isinstance(choices[0], dict) else None
    return merge_assistant_files(
        llm_response.get("files") if isinstance(llm_response, dict) else None,
        message.get("files") if isinstance(message, dict) else None,
    )


def extract_event_reply(event: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    # 将主动回复或错误事件转换为待发送文本与文件列表
    if event.get("type") == "proactive_reply_error":
        content = event.get("content")
        text = content if isinstance(content, str) else ""
        return text, merge_assistant_files(event.get("files"))
    audit_text = _parse_audit_confirmation_text(event.get("content"))
    text = parse_assistant_files_content(event.get("content"))
    if audit_text is not None:
        text = audit_text
    files = merge_assistant_files(event.get("files"))
    return text, files


def convert_text_send_receipt(response: dict[str, Any], *, user_id: str, text: str, account_id: str = "") -> MessagePlatformSendReceipt:
    """将单次微信文本发送响应转换为通用发送回执。"""
    if any(response.get(key) not in (None, "", 0, "0") for key in ("ret", "errcode")):
        return MessagePlatformSendReceipt(success=False, messages=[])

    message_id = response.get("message_id")
    if isinstance(message_id, bool) or not isinstance(message_id, (str, int)):
        message_id = None
    if isinstance(message_id, str):
        message_id = message_id.strip() or None
    if isinstance(message_id, int):
        message_id = str(message_id)

    return MessagePlatformSendReceipt(
        success=True,
        messages=[
            MessagePlatformMessage(
                message=InternalMessage(role=MessageRole.ASSISTANT, content=text),
                external_message_id=message_id,
                external_conversation_id=user_id,
                external_sender_id=account_id or None,
            )
        ],
    )
