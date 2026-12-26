"""
解析微信协议消息、会话标识、同步游标与多媒体正文。
按用户会话合并分段输入，并借助媒体适配器还原图片和文件附件。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
from app.models.message import TextPart, VoiceTextPart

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
    )


def build_attachment_fallback_text(attachments: list[str]) -> str:
    # 将附件路径列表转换为带文件名的备用正文
    if not attachments:
        return ""
    return "\n".join(f"[文件:{Path(item).name}]" for item in attachments)


async def extract_text_and_attachments(adapter: Any, item_list: list[dict[str, Any]] | None) -> tuple[str | list[TextPart], list[str]]:
    # 逐项解析正文、语音转写和引用消息，并通过媒体适配器下载图片与文件附件
    if not item_list:
        return "", []

    texts: list[TextPart] = []
    attachments: list[str] = []
    for item in item_list:
        item_type = int(item.get("type") or 0)
        supported = True
        if item_type == TEXT_ITEM_TYPE:
            text = str(item.get("text_item", {}).get("text", "")).strip()
            if text:
                texts.append(TextPart(text=text))
        elif item_type == IMAGE_ITEM_TYPE:
            media_path = await adapter.resolve_inbound_image(item)
            if media_path:
                attachments.append(str(media_path))
        elif item_type == FILE_ITEM_TYPE:
            media_path = await adapter.resolve_inbound_file(item)
            if media_path:
                texts.append(TextPart(text=f"[文件:{media_path.name}]"))
                attachments.append(str(media_path))
        elif item_type == VOICE_ITEM_TYPE:
            voice_item = item.get("voice_item")
            voice_text = voice_item.get("text") if isinstance(voice_item, dict) else None
            if isinstance(voice_text, str) and voice_text.strip():
                texts.append(VoiceTextPart(text=voice_text.strip(), input_source="voice"))
            else:
                texts.append(TextPart(text=SKIPPED_MEDIA_PLACEHOLDERS[VOICE_ITEM_TYPE]))
        elif item_type == VIDEO_ITEM_TYPE:
            texts.append(TextPart(text=SKIPPED_MEDIA_PLACEHOLDERS[VIDEO_ITEM_TYPE]))
        else:
            supported = False

        ref = item.get("ref_msg")
        ref_item = ref.get("message_item") if isinstance(ref, dict) else None
        if isinstance(ref_item, dict):
            ref_text, ref_attachments = await extract_text_and_attachments(adapter, [ref_item])
            if isinstance(ref_text, str) and ref_text:
                texts.append(TextPart(text=f"[引用:{ref_text}]"))
            elif isinstance(ref_text, list) and ref_text:
                ref_parts = [part.model_copy(deep=True) for part in ref_text]
                ref_parts[0].text = f"[引用:{ref_parts[0].text}"
                ref_parts[-1].text = f"{ref_parts[-1].text}]"
                texts.extend(ref_parts)
            attachments.extend(ref_attachments)
        elif not supported:
            logger.bind(item_type=item_type, item_keys=list(item.keys())).warning(t("LOG_WEIXIN_OPENCLAW_UNSUPPORTED_ITEM_IGNORED"))

    if any(isinstance(part, VoiceTextPart) for part in texts):
        return texts, attachments
    return "\n".join(part.text for part in texts).strip(), attachments
