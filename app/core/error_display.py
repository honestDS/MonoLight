from typing import Any

from app.models.system_setting import ErrorDisplaySettings


def format_user_error(message: str, settings: ErrorDisplaySettings) -> str:
    if settings.show_error_details:
        return message
    return settings.custom_error_message


def present_error_payload(payload: Any, settings: ErrorDisplaySettings) -> Any:
    if settings.show_error_details:
        return payload
    return _present_payload(payload, settings.custom_error_message)


def _replace_present_fields(payload: dict[str, Any], fields: tuple[str, ...], value: Any) -> None:
    for field in fields:
        if field in payload:
            payload[field] = value


def _apply_business_failure(payload: dict[str, Any], hint: str) -> None:
    if not (isinstance(payload.get("code"), int) and payload["code"] >= 400 and "message" in payload):
        return
    data = payload.get("data")
    payload["message"] = hint
    _replace_present_fields(payload, ("data",), None)
    _replace_present_fields(payload, ("detail", "error"), hint)
    if isinstance(data, dict) and data.get("reason") == "file_unavailable":
        payload["data"] = {"reason": "file_unavailable"}


def _present_payload(payload: Any, hint: str) -> Any:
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
