"""仅供一次性迁移读取历史用户原文包装。"""

import base64
import re
from dataclasses import dataclass

USER_MESSAGE_BLOCK_PATTERN = re.compile(
    r"(?:\n\n)?<covered_user_message message_id=\"(?P<message_id>[1-9]\d*)\" encoding=\"base64-utf8\">\n"
    r"(?P<payload>[A-Za-z0-9+/]*={0,2})\n"
    r"</covered_user_message>\s*\Z"
)


@dataclass(frozen=True)
class CoveredUserMessage:
    message_id: int
    content: str


def split_covered_user_message(summary: str | None) -> tuple[str | None, CoveredUserMessage | None]:
    """解析历史摘要末尾的用户原文包装，返回摘要正文与用户消息编号及原文。"""
    if not summary:
        return summary, None
    match = USER_MESSAGE_BLOCK_PATTERN.search(summary)
    if match is None:
        return summary, None

    try:
        decoded = base64.b64decode(match.group("payload"), validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return summary, None

    model_summary = summary[: match.start()].rstrip()
    return (
        model_summary or None,
        CoveredUserMessage(
            message_id=int(match.group("message_id")),
            content=decoded,
        ),
    )
