import json
from typing import Any

from fastapi import WebSocket
from starlette.responses import Response, StreamingResponse

from app.core.crud.system.setting import system_setting_crud
from app.core.error_display import present_error_payload
from app.models.system_setting import ErrorDisplaySettings
from app.providers import database


async def present_http_response(
    response: StreamingResponse,
    settings: ErrorDisplaySettings,
    *,
    path: str,
) -> Response:
    content_type = response.headers.get("content-type", "")
    media_type = content_type.partition(";")[0].strip().lower()
    preserve_success_response = response.status_code == 200 and path in (
        "/api/v1/system/logs",
        "/api/v1/chat/sessions/history",
        "/api/v1/chat/sessions/activity",
        "/api/v1/chat/sessions/list",
    )
    if settings.show_error_details or response.headers.get("content-disposition") or media_type != "application/json" or preserve_success_response:
        return response

    chunks = []
    async for chunk in response.body_iterator:
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        chunks.append(chunk)
    body = b"".join(chunks)
    payload = json.loads(body)
    presented_payload = present_error_payload(payload, settings)
    encoded_body = json.dumps(
        presented_payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")

    presented_response = Response(
        content=encoded_body,
        status_code=response.status_code,
        background=response.background,
    )
    raw_headers = []
    found_content_length = False
    for name, value in response.raw_headers:
        if name.lower() == b"content-length":
            value = str(len(encoded_body)).encode("latin-1")
            found_content_length = True
        raw_headers.append((name, value))
    if not found_content_length:
        raw_headers.append((b"content-length", str(len(encoded_body)).encode("latin-1")))
    presented_response.raw_headers = raw_headers
    return presented_response


def _is_error_event(payload: dict[str, Any]) -> bool:
    if payload.get("type") in ("error", "proactive_reply_error"):
        return True
    for choice in payload.get("choices", []) or []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        if message.get("role") == "err":
            return True
    return False


async def send_chat_json(websocket: WebSocket, payload: dict) -> None:
    if not _is_error_event(payload):
        await websocket.send_json(payload)
        return

    async with database.AsyncSessionLocal() as db:
        settings = await system_setting_crud.get_error_display_settings(db)
    await websocket.send_json(present_error_payload(payload, settings))
