"""错误展示核心职责。

根据系统错误展示设置控制是否向用户展示错误详情；隐藏详情时仅在展示副本中替换约定的错误字段，并保留流程所需业务标记，不修改持久化的原始错误。
"""

from typing import Any

from app.models.system_setting import ErrorDisplaySettings


def format_user_error(message: str, settings: ErrorDisplaySettings) -> str:
    # 按展示设置选择原始错误文本或自定义提示。
    if settings.show_error_details:
        return message
    return settings.custom_error_message


def present_error_payload(payload: Any, settings: ErrorDisplaySettings) -> Any:
    # 按设置返回原始载荷或隐藏详情的展示副本。
    if settings.show_error_details:
        return payload
    return _present_payload(payload, settings.custom_error_message)


def _replace_present_fields(payload: dict[str, Any], fields: tuple[str, ...], value: Any) -> None:
    # 仅替换字典中已存在的指定字段。
    for field in fields:
        if field in payload:
            payload[field] = value


def _apply_business_failure(payload: dict[str, Any], hint: str) -> None:
    # 替换业务失败提示并清除详情，保留文件不可用标记。
    if not (isinstance(payload.get("code"), int) and payload["code"] >= 400 and "message" in payload):
        return
    data = payload.get("data")
    payload["message"] = hint
    _replace_present_fields(payload, ("data",), None)
    _replace_present_fields(payload, ("detail", "error"), hint)
    if isinstance(data, dict) and data.get("reason") == "file_unavailable":
        payload["data"] = {"reason": "file_unavailable"}


def _present_payload(payload: Any, hint: str) -> Any:
    # 复制展示数据并按约定消息类型和嵌套字段替换错误详情。
    if isinstance(payload, list):
        return [_present_payload(item, hint) for item in payload]
    if not isinstance(payload, dict):
        return payload

    result = dict(payload)
    reason = result.get("reason")
    if "subagent_id" in result and "reason_truncated" in result and isinstance(reason, str) and reason:
        result["reason"] = hint
        result["reason_truncated"] = False
    _apply_business_failure(result, hint)

    if result.get("role") == "err":
        result["content"] = hint
        _replace_present_fields(result, ("reasoning_content",), None)
    if result.get("type") in ("error", "proactive_reply_error"):
        result["message"] = hint
        _replace_present_fields(result, ("content", "error", "detail"), hint)

    for field in (
        "error",
        "last_error",
        "migration_error",
        "organization_error",
        "validation_error",
        "old_collection_cleanup_error",
        "publication_job_error",
        "rerank_error",
    ):
        value = result.get(field)
        if isinstance(value, str) and value:
            result[field] = hint

    for field in (
        "data",
        "organization",
        "store",
        "migration",
        "old_collection_cleanup",
        "migration_job",
        "current_job",
        "recent_job",
        "pending_job",
        "job",
        "choices",
        "message",
        "history",
        "messages",
        "session_events",
        "response",
        "items",
    ):
        if field in result:
            result[field] = _present_payload(result[field], hint)

    return result
