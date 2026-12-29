"""
提供消息引用分组的序列化、还原、合并、模型投影及日志展示能力。
"""

import json
from collections.abc import Sequence
from typing import Any

from app.models.message import InternalMessage, InternalMessageReference, Message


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


def message_references_for_model(
    references: Sequence[InternalMessageReference],
) -> list[dict[str, Any]]:
    """将引用分组投影为模型可见结构并标记每条正文的可用性。"""
    projected: list[dict[str, Any]] = []
    for reference in references:
        quoted_messages: list[dict[str, Any]] = []
        for quote in reference.quoted_messages:
            quoted_message = quote.model_dump(mode="json")
            quoted_message["content_available"] = quote.content is not None
            quoted_messages.append(quoted_message)
        projected.append(
            {
                "user_message": reference.user_message,
                "quoted_messages": quoted_messages,
            }
        )
    return projected
