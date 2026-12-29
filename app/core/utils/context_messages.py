"""
为上下文组装提供消息内容合并、摘要识别与可序列化转换，并生成 Token 估算使用的文本。
"""

import json

from app.core.utils.message_references import message_references_for_model
from app.models.message import (
    InternalMessage,
    MessagePart,
    MessageRole,
    TextPart,
)


def to_jsonable(value):
    """递归将消息模型及容器转换为可序列化的数据。"""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    return value


def is_context_summary_message(message: InternalMessage) -> bool:
    """判断消息是否携带会话摘要。"""
    return message.conversation_summary is not None


def merge_user_message_contents(
    contents: list[str | list[MessagePart] | None],
) -> str | list[MessagePart]:
    """按顺序合并用户文本或多模态消息片段。"""
    if not any(isinstance(content, list) for content in contents):
        return "\n".join(content or "" for content in contents)

    merged: list[MessagePart] = []
    for content in contents:
        if isinstance(content, list):
            merged.extend(content)
            continue
        if not content:
            continue
        merged.append(TextPart(text=content))

    return merged


def message_token_text(msg: InternalMessage) -> str:
    """将消息正文、工具调用与结构化上下文转换为 Token 估算文本。"""
    if msg.tool_calls:
        return msg.model_dump_json(exclude_none=True)
    if msg.conversation_summary is not None or msg.current_session_todo is not None or msg.current_terminal_watch is not None or msg.message_references:
        payload: dict[str, object] = {}
        if msg.role == MessageRole.TOOL:
            tool_result = msg.content
            if isinstance(tool_result, str):
                try:
                    tool_result = json.loads(tool_result)
                except json.JSONDecodeError:
                    pass
            payload["tool_result"] = tool_result
        else:
            payload["user_message"] = to_jsonable(msg.content)
        if msg.message_references:
            payload["message_references"] = message_references_for_model(msg.message_references)
        if msg.conversation_summary is not None:
            payload["conversation_summary"] = msg.conversation_summary.content
        if msg.current_session_todo is not None:
            payload["current_session_todo"] = msg.current_session_todo
        if msg.current_terminal_watch is not None:
            payload["current_terminal_watch"] = msg.current_terminal_watch
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if isinstance(msg.content, str):
        return msg.content
    if msg.content is None:
        return ""
    if isinstance(msg.content, list):
        text_parts: list[str] = []
        for part in msg.content:
            part_type = getattr(part, "type", "")
            if part_type == "text":
                text_parts.append(str(getattr(part, "text", "") or ""))
            elif part_type == "image_url":
                text_parts.append("[图片]")
            elif part_type == "audio":
                text_parts.append("[音频]")
            elif part_type == "file":
                text_parts.append(f"[文件:{getattr(part, 'path', '') or ''}]")
            else:
                text_parts.append(json.dumps(to_jsonable(part), ensure_ascii=False))
        return "\n".join(item for item in text_parts if item)
    return json.dumps(to_jsonable(msg.content), ensure_ascii=False)
