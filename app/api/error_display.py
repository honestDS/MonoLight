from typing import Any

from fastapi import WebSocket
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.system.setting import system_setting_crud
from app.core.error_display import present_error_payload
from app.providers import database


async def present_chat_payload(db: AsyncSession, payload: Any) -> Any:
    settings = await system_setting_crud.get_error_display_settings(db)
    return present_error_payload(payload, settings)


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
        presented_payload = await present_chat_payload(db, payload)
    await websocket.send_json(presented_payload)
