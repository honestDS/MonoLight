import hashlib
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import LLMException, LLMOutputLimitException, LLMResponseIncompleteException, LLMResponseRefusedException
from app.core.utils.dispatcher.save_assistant_message import save_assistant_message
from app.models.message import InternalMessage, InternalResponse, MessageRole


def _is_refused_response(response: InternalResponse) -> bool:
    if response.finish_reason in ("content_filter", "refusal"):
        return True
    return isinstance(response.message.refusal, str) and bool(response.message.refusal.strip())


def build_response_error(response: InternalResponse, *, max_output_tokens: int, model_id: str) -> LLMException | None:
    data = {
        "finish_reason": response.finish_reason,
        "finish_details": response.finish_details,
        "max_output_tokens": max_output_tokens,
        "model_id": model_id,
    }
    if _is_refused_response(response):
        return LLMResponseRefusedException(data=data)
    if response.finish_reason == "length":
        return LLMOutputLimitException(data=data)
    if response.finish_reason == "incomplete":
        return LLMResponseIncompleteException(data=data)
    return None


async def save_unfinished_response(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    profile_id: int,
    response: InternalResponse,
    final_message_dedupe_key: str | None = None,
    turn: int = 0,
    response_id: str | None = None,
    created_at: datetime | None = None,
    stream_event_callback: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    retract_content: bool = False,
) -> InternalMessage | None:
    refused = _is_refused_response(response)
    content = None
    if refused:
        content = response.message.refusal or ""
    if not refused:
        content = response.message.content_without_tool_call_placeholder()
    has_content = bool(content)
    if isinstance(content, str):
        has_content = bool(content.strip())
    if not refused and not has_content and response.message.refusal:
        content = response.message.refusal
        has_content = bool(content.strip())
    reasoning_content = response.message.reasoning_content
    has_reasoning = bool(reasoning_content and reasoning_content.strip())

    dedupe_key = None
    if final_message_dedupe_key is not None:
        dedupe_key = hashlib.sha256(f"{final_message_dedupe_key}:unfinished:{turn}".encode()).hexdigest()

    saved = None
    if has_content or has_reasoning:
        partial_message = InternalMessage(role=MessageRole.ASSISTANT, content=content, reasoning_content=reasoning_content)
        saved = await save_assistant_message(
            db,
            session_id,
            uid,
            profile_id,
            partial_message,
            dedupe_key=dedupe_key,
            created_at=created_at,
        )

    if stream_event_callback is None:
        return saved

    event = {
        "type": "turn_end",
        "turn": turn,
        "response_id": response_id,
        "content": "",
        "reasoning_content": None,
        "finish_reason": response.finish_reason,
        "finish_details": response.finish_details,
    }
    if saved is not None:
        event.update(message_id=saved.id, content=saved.content, reasoning_content=saved.reasoning_content)
    if refused and retract_content:
        await stream_event_callback({**event, "type": "response_retracted", "content": event["content"] or ""})
    if saved is not None:
        await stream_event_callback(event)
    return saved
