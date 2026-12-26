"""
为 HTTP 和 WebSocket 对话输出衔接统一错误展示规则。
读取当前系统错误详情设置，仅在发送错误事件时应用对应展示策略。
"""

from typing import Any

from fastapi import WebSocket
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.system.setting import system_setting_crud
from app.core.error_display import present_error_payload
from app.providers import database


async def present_chat_payload(db: AsyncSession, payload: Any) -> Any:
    # 读取系统错误展示配置，对对话负载中的错误信息进行统一呈现。
    settings = await system_setting_crud.get_error_display_settings(db)
    return present_error_payload(payload, settings)


def _is_error_event(payload: dict[str, Any]) -> bool:
    # 识别标准错误事件或回复选择项中的错误角色消息。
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
    # 发送对话事件，仅对错误负载读取配置并应用统一错误展示规则。
    if not _is_error_event(payload):
        await websocket.send_json(payload)
        return

    async with database.AsyncSessionLocal() as db:
        presented_payload = await present_chat_payload(db, payload)
    await websocket.send_json(presented_payload)
