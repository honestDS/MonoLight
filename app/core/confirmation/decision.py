"""
依据消息结构、附件信息和确认规则识别用户决定。
"""

from .common import (
    _APPROVE_WORDS,
    _CONFIRMATION_CANDIDATE_WORDS,
    _IGNORE_WORDS,
    _REJECT_WORDS,
    ConfirmationDecision,
)

__all__ = [
    "is_confirmation_candidate",
    "parse_confirmation_decision",
    "message_has_quote",
]


def _normalize_confirmation_message(
    message: object,
    *,
    attachments: list[str] | None = None,
    has_quote: bool = False,
) -> str | None:
    # 提取可直接参与确认的有效文本并统一比较形式。
    if not isinstance(message, str) or attachments or has_quote:
        return None
    normalized = message.strip()
    if not normalized:
        return None
    return normalized.lower()


def is_confirmation_candidate(
    message: object,
    *,
    attachments: list[str] | None = None,
    has_quote: bool = False,
) -> bool:
    # 判断消息是否为确认关键词。
    lowered = _normalize_confirmation_message(
        message,
        attachments=attachments,
        has_quote=has_quote,
    )
    return lowered in _CONFIRMATION_CANDIDATE_WORDS if lowered is not None else False


def parse_confirmation_decision(
    message: object,
    *,
    attachments: list[str] | None = None,
    has_quote: bool = False,
    requires_high_risk_override: bool = False,
) -> ConfirmationDecision | None:
    # 按普通确认或高风险确认规则解析用户决定。
    lowered = _normalize_confirmation_message(
        message,
        attachments=attachments,
        has_quote=has_quote,
    )
    if lowered is None:
        return None
    if lowered in _REJECT_WORDS:
        return ConfirmationDecision.REJECT
    if requires_high_risk_override:
        if lowered in _IGNORE_WORDS:
            return ConfirmationDecision.IGNORE
    elif lowered in _APPROVE_WORDS:
        return ConfirmationDecision.APPROVE
    return None


def message_has_quote(raw_message: object) -> bool:
    # 从顶层字段和消息条目识别引用。
    if not isinstance(raw_message, dict):
        return False
    quote_keys = {
        "quote",
        "quoted_message",
        "reference",
        "refer_message",
        "ref_message",
        "reply_to",
    }
    if any(raw_message.get(key) for key in quote_keys):
        return True
    item_list = raw_message.get("item_list")
    if not isinstance(item_list, list):
        return False
    return any(isinstance(item, dict) and (str(item.get("type") or "").lower() in {"quote", "reference", "reply"} or any(item.get(key) for key in quote_keys)) for item in item_list)
