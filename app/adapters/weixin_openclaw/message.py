"""
解析微信协议消息、会话标识、同步游标与多媒体正文。
提取独立文本引用并转换逐条通用消息快照，
按用户会话合并分段输入，并借助媒体适配器还原图片和文件附件。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from app.adapters.weixin_openclaw.constants import (
    FILE_ITEM_TYPE,
    IMAGE_ITEM_TYPE,
    SKIPPED_MEDIA_PLACEHOLDERS,
    TEXT_ITEM_TYPE,
    VIDEO_ITEM_TYPE,
    VOICE_ITEM_TYPE,
)
from app.adapters.weixin_openclaw.schemas import WeixinOpenClawMessage
from app.core.i18n import t
from app.core.log import get_logger
from app.core.utils.context_messages import merge_user_message_contents
from app.models.message import InternalMessage, TextPart, VoiceTextPart
from app.schemas.message_platform import MessagePlatformMessage, MessagePlatformMessageReference

logger = get_logger(__name__)


WEIXIN_OPENCLAW_SESSION_PREFIX = "weixin-openclaw:"


def build_session_id(user_id: str) -> str:
    # 按微信会话前缀和用户标识生成会话编号
    return f"{WEIXIN_OPENCLAW_SESSION_PREFIX}{user_id}"


def parse_session_user_id(session_id: str) -> str:
    # 从符合微信会话前缀的编号中提取用户标识
    if not session_id.startswith(WEIXIN_OPENCLAW_SESSION_PREFIX):
        return ""
    return session_id[len(WEIXIN_OPENCLAW_SESSION_PREFIX) :].strip()


def text_item(text: str) -> dict[str, Any]:
    # 将文本包装成微信协议的文本消息项
    return {"type": TEXT_ITEM_TYPE, "text_item": {"text": text}}


def extract_text(item_list: list[dict[str, Any]] | None) -> str:
    # 按顺序合并消息项中的非空文本正文
    if not item_list:
        return ""
    texts: list[str] = []
    for item in item_list:
        item_type = int(item.get("type") or 0)
        if item_type == TEXT_ITEM_TYPE:
            text = str(item.get("text_item", {}).get("text", "")).strip()
            if text:
                texts.append(text)
    return "\n".join(texts).strip()


def extract_context_token(message: dict[str, Any]) -> str:
    # 从平台消息支持的字段中提取回复上下文凭证
    return str(message.get("context_token") or message.get("contextToken") or message.get("context") or "").strip()


def extract_sender_id(message: dict[str, Any]) -> str:
    # 从平台消息支持的发送者字段中提取用户标识
    return str(message.get("from_user_id") or message.get("sender_user_id") or message.get("user_id") or message.get("peer_user_id") or message.get("talker") or "").strip()


def _normalize_server_message_id(value: object) -> str | None:
    # 将微信服务端消息标识规范为保留精度的非空字符串
    if isinstance(value, bool):
        return None
    if not isinstance(value, (str, int)):
        return None
    normalized = str(value).strip()
    if not normalized:
        return None
    return normalized


def extract_message_id(message: dict[str, Any]) -> str | None:
    # 按协议优先提取当前入站消息的服务端标识
    message_id = _normalize_server_message_id(message.get("message_id"))
    if message_id is not None:
        return message_id
    item_list = message.get("item_list")
    if not isinstance(item_list, list):
        return None
    for item in item_list:
        if not isinstance(item, dict):
            continue
        message_id = _normalize_server_message_id(item.get("msg_id"))
        if message_id is not None:
            return message_id
    return None


def extract_message_references(message: dict[str, Any]) -> list[MessagePlatformMessageReference]:
    # 按微信入站顺序提取直接引用的通用消息快照
    references: list[MessagePlatformMessageReference] = []
    item_list = message.get("item_list")
    if not isinstance(item_list, list):
        return references
    external_conversation_id = extract_sender_id(message) or None
    for item in item_list:
        if not isinstance(item, dict):
            continue
        ref_msg = item.get("ref_msg")
        if not isinstance(ref_msg, dict):
            continue
        message_item = ref_msg.get("message_item")
        if not isinstance(message_item, dict):
            message_item = {}
        external_message_id = _normalize_server_message_id(ref_msg.get("svr_id"))
        if external_message_id is None:
            external_message_id = _normalize_server_message_id(message_item.get("msg_id"))
        text_item = message_item.get("text_item")
        content: str | None = None
        if isinstance(text_item, dict):
            content = text_item.get("text")
        if not isinstance(content, str):
            content = None
        title = ref_msg.get("title")
        if not isinstance(title, str):
            title = None
        references.append(
            MessagePlatformMessageReference(
                external_message_id=external_message_id,
                external_conversation_id=external_conversation_id,
                external_sender_id=None,
                role=None,
                content=content,
                title=title,
            )
        )
    return references


def extract_message_timestamp(message: dict[str, Any]) -> float:
    # 读取消息时间并将毫秒时间戳转换为秒
    value = message.get("create_time_ms") or message.get("createTimeMs") or message.get("create_time") or message.get("createTime") or message.get("timestamp")
    if isinstance(value, (int, float)):
        return float(value) / 1000 if value > 1_000_000_000_000 else float(value)
    if isinstance(value, str):
        try:
            parsed = float(value)
        except ValueError:
            return 0.0
        return parsed / 1000 if parsed > 1_000_000_000_000 else parsed
    return 0.0


def extract_messages(data: dict[str, Any]) -> list[dict[str, Any]]:
    # 从平台响应或其嵌套数据中提取消息对象列表
    for key in ("msgs", "message_list", "msg_list", "messages", "list"):
        value = data.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    nested = data.get("data")
    if isinstance(nested, dict):
        return extract_messages(nested)
    return []


def update_sync_buf(data: dict[str, Any]) -> str:
    # 从平台响应或嵌套数据中提取下一轮同步游标
    for key in ("get_updates_buf", "sync_buf", "syncBuf", "next_sync_buf", "nextSyncBuf"):
        value = str(data.get(key) or "").strip()
        if value:
            return value
    nested = data.get("data")
    if isinstance(nested, dict):
        return update_sync_buf(nested)
    return ""


def merge_single_poll_messages(messages: list[WeixinOpenClawMessage]) -> list[WeixinOpenClawMessage]:
    # 按用户和会话分组，在保留首次出现顺序的同时合并同轮消息
    grouped: dict[tuple[str, str], WeixinOpenClawMessage] = {}
    ordered_keys: list[tuple[str, str]] = []
    for message in messages:
        key = (message.user_id, message.session_id)
        if key not in grouped:
            grouped[key] = message
            ordered_keys.append(key)
            continue
        grouped[key] = merge_message_pair(grouped[key], message)
    return [grouped[key] for key in ordered_keys]


def merge_message_pair(left: WeixinOpenClawMessage, right: WeixinOpenClawMessage) -> WeixinOpenClawMessage:
    # 合并两条消息的正文、附件和原文，保留可用上下文及最早有效时间
    merged_text = merge_user_message_contents([left.text, right.text])
    text = merged_text.strip() if isinstance(merged_text, str) else merged_text
    platform_messages: list[MessagePlatformMessage] = []
    for platform_message in left.platform_messages:
        platform_messages.append(platform_message.model_copy(deep=True))
    for platform_message in right.platform_messages:
        platform_messages.append(platform_message.model_copy(deep=True))
    raw_messages: list[dict[str, Any]] = []
    if isinstance(left.raw, dict) and isinstance(left.raw.get("messages"), list):
        raw_messages.extend(item for item in left.raw["messages"] if isinstance(item, dict))
    elif left.raw:
        raw_messages.append(left.raw)
    if right.raw:
        raw_messages.append(right.raw)

    return WeixinOpenClawMessage(
        user_id=left.user_id,
        text=text,
        session_id=left.session_id,
        context_token=right.context_token or left.context_token,
        attachments=[*left.attachments, *right.attachments],
        raw={"type": "merged_split_messages", "messages": raw_messages},
        created_at=min(value for value in (left.created_at, right.created_at) if value > 0) if left.created_at > 0 or right.created_at > 0 else 0.0,
        platform_messages=platform_messages,
    )


def build_attachment_fallback_text(attachments: list[str]) -> str:
    # 将附件路径列表转换为带文件名的备用正文
    if not attachments:
        return ""
    return "\n".join(f"[文件:{Path(item).name}]" for item in attachments)


async def _extract_current_message_item(
    adapter: Any,
    item: dict[str, Any],
) -> tuple[TextPart | None, str | None, bool]:
    """解析当前消息项的正文或媒体，返回消息片段、附件路径及支持状态。"""
    item_type = int(item.get("type") or 0)
    text = ""
    if item_type == TEXT_ITEM_TYPE:
        text = str(item.get("text_item", {}).get("text", "")).strip()
    if item_type == TEXT_ITEM_TYPE and text:
        return TextPart(text=text), None, True
    if item_type == TEXT_ITEM_TYPE:
        return None, None, True

    media_path: Any = None
    if item_type == IMAGE_ITEM_TYPE:
        media_path = await adapter.resolve_inbound_image(item)
    if item_type == FILE_ITEM_TYPE:
        media_path = await adapter.resolve_inbound_file(item)
    file_part: TextPart | None = None
    if item_type == FILE_ITEM_TYPE and media_path:
        file_part = TextPart(text=f"[文件:{media_path.name}]")
    if item_type in (IMAGE_ITEM_TYPE, FILE_ITEM_TYPE) and media_path:
        return file_part, str(media_path), True
    if item_type in (IMAGE_ITEM_TYPE, FILE_ITEM_TYPE):
        return None, None, True

    voice_item = item.get("voice_item")
    voice_text: Any = None
    if item_type == VOICE_ITEM_TYPE and isinstance(voice_item, dict):
        voice_text = voice_item.get("text")
    if item_type == VOICE_ITEM_TYPE and isinstance(voice_text, str) and voice_text.strip():
        return VoiceTextPart(text=voice_text.strip(), input_source="voice"), None, True
    if item_type == VOICE_ITEM_TYPE:
        return TextPart(text=SKIPPED_MEDIA_PLACEHOLDERS[VOICE_ITEM_TYPE]), None, True
    if item_type == VIDEO_ITEM_TYPE:
        return TextPart(text=SKIPPED_MEDIA_PLACEHOLDERS[VIDEO_ITEM_TYPE]), None, True
    return None, None, False


def _get_attachment_type(item_type: int) -> Literal["image", "file"] | None:
    """按微信消息项类型取得通用附件类型。"""
    if item_type == IMAGE_ITEM_TYPE:
        return "image"
    if item_type == FILE_ITEM_TYPE:
        return "file"
    return None


def _collect_attachment_type(
    attachment_types: dict[str, Literal["image", "file"]] | None,
    media_path: str,
    item_type: int,
) -> None:
    """记录已保存媒体路径的协议附件类型。"""
    if attachment_types is None:
        return
    attachment_type = _get_attachment_type(item_type)
    if attachment_type is None:
        return
    attachment_types[media_path] = attachment_type


async def extract_text_and_attachments(
    adapter: Any,
    item_list: list[dict[str, Any]] | None,
    *,
    attachment_types: dict[str, Literal["image", "file"]] | None = None,
) -> tuple[str | list[TextPart], list[str]]:
    # 逐项解析当前消息正文、语音转写和媒体附件
    if not item_list:
        return "", []

    texts: list[TextPart] = []
    attachments: list[str] = []
    for item in item_list:
        item_type = int(item.get("type") or 0)
        part, media_path, supported = await _extract_current_message_item(adapter, item)
        if part is not None:
            texts.append(part)
        if media_path:
            attachments.append(media_path)
            _collect_attachment_type(attachment_types, media_path, item_type)
        if not supported:
            logger.bind(item_type=item_type, item_keys=list(item.keys())).warning(t("LOG_WEIXIN_OPENCLAW_UNSUPPORTED_ITEM_IGNORED"))

    if any(isinstance(part, VoiceTextPart) for part in texts):
        return texts, attachments
    return "\n".join(part.text for part in texts).strip(), attachments


async def convert_inbound_message(adapter: Any, message: dict[str, Any]) -> WeixinOpenClawMessage | None:
    # 将微信入站协议消息转换为带通用消息快照的适配器消息
    user_id = extract_sender_id(message)
    if not user_id:
        return None
    message_type = message.get("message_type")
    if message_type is not None and message_type != 1:
        return None
    item_list = message.get("item_list")
    if not isinstance(item_list, list):
        item_list = None
    attachment_types: dict[str, Literal["image", "file"]] = {}
    text, attachments = await extract_text_and_attachments(adapter, item_list, attachment_types=attachment_types)
    references = extract_message_references(message)
    if not text and not attachments and not references:
        return None
    created_at = extract_message_timestamp(message)
    platform_message = MessagePlatformMessage(
        message=InternalMessage.from_user_input(
            content=text,
            attachments=attachments or None,
            attachment_types=attachment_types,
            created_at=created_at,
        ).model_copy(deep=True),
        external_message_id=extract_message_id(message),
        external_conversation_id=user_id,
        external_sender_id=user_id,
        references=references,
    )
    context_token = extract_context_token(message)
    return WeixinOpenClawMessage(
        user_id=user_id,
        text=text,
        session_id=build_session_id(user_id),
        context_token=context_token,
        attachments=attachments,
        raw=message,
        created_at=created_at,
        platform_messages=[platform_message],
    )
