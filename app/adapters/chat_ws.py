"""
将 WebSocket 对话输入接入回复队列并逐项交付回复事件。
衔接输入回执、确认更新与实时回复流，连接通信由接口层负责。
"""

import time
from collections.abc import AsyncGenerator
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.base import BaseChatAdapter
from app.core.constants import ERR_LLM_UNEXPECTED_ERROR, ERR_SESSION_ID_REQUIRED
from app.core.dispatchers.dispatcher import ChatDispatcher
from app.core.exceptions import BaseBusinessException
from app.core.i18n import t
from app.core.log import get_logger
from app.core.profile.selection import resolve_profile_for_session
from app.core.session.notifier import session_notifier
from app.core.session_reply_queue.manager import (
    build_input_accepted_event,
    build_input_queued_event,
    is_submission_queued,
    session_reply_queue_manager,
)
from app.models.message import InternalMessageReference, MessageRole
from app.schemas.response import (
    FinishReason,
    LLMChoice,
    LLMChoiceMessage,
    LLMResponse,
)

logger = get_logger(__name__)


class WebSocketChatAdapter(BaseChatAdapter):
    async def send_session_event(self, uid: str, session_id: str, event: dict[str, Any]) -> None:
        # 通过会话通知服务向指定用户会话分发业务事件。
        await session_notifier.notify(uid, session_id, event)

    async def chat(
        self,
        db: AsyncSession,
        message: str | list[dict[str, Any]],
        uid: str,
        session_id: str,
        attachments: list[str] | None = None,
        request_id: str | None = None,
        actor_uid: str | None = None,
        actor_username: str | None = None,
        message_references: list[InternalMessageReference] | None = None,
    ) -> AsyncGenerator[dict[str, Any]]:
        # 校验消息并提交回复工作，依次交付输入回执、确认事件和回复流，转换错误响应。
        if not session_id:
            raise BaseBusinessException(message=ERR_SESSION_ID_REQUIRED)
        try:
            profile = await resolve_profile_for_session(db, uid=uid, session_id=session_id)
            await ChatDispatcher.validate_initial_message_before_save(db, message, uid, session_id, profile, attachments)
            _initial_message, work, submission_status, confirmation_update_events = await session_reply_queue_manager.submit_user_message(
                db,
                uid=uid,
                session_id=session_id,
                profile=profile,
                message=message,
                attachments=attachments,
                message_references=message_references,
                source="ws",
                request_id=request_id,
                actor_uid=actor_uid,
                actor_username=actor_username,
            )
            if request_id:
                yield build_input_accepted_event(
                    session_id,
                    request_id,
                    work.id,
                    submission_status,
                )
            for event in confirmation_update_events:
                if request_id and isinstance(event, dict) and "request_id" not in event:
                    event = {**event, "request_id": request_id}
                yield event
            if request_id and is_submission_queued(submission_status):
                yield build_input_queued_event(session_id, request_id, work.id, submission_status)
            async for chunk in session_reply_queue_manager.wait_for_stream(work.id):
                if request_id and isinstance(chunk, dict):
                    chunk.setdefault("request_id", request_id)
                yield chunk
        except BaseBusinessException as e:
            yield LLMResponse(
                choices=[
                    LLMChoice(
                        message=LLMChoiceMessage(role=MessageRole.ERR, content=t(e.message, default=e.message, **e.kwargs)),
                        finish_reason=FinishReason.ERROR,
                        created_at=time.time(),
                    )
                ],
                history=[],
            ).model_dump()
        except Exception as e:
            logger.bind(uid=uid, session_id=session_id).exception(t("LOG_ADAPTER_WS_UNEXPECTED_ERROR", error=str(e)))
            yield LLMResponse(
                choices=[
                    LLMChoice(
                        message=LLMChoiceMessage(role=MessageRole.ERR, content=t(ERR_LLM_UNEXPECTED_ERROR)),
                        finish_reason=FinishReason.ERROR,
                        created_at=time.time(),
                    )
                ],
                history=[],
            ).model_dump()


ws_chat_adapter = WebSocketChatAdapter()
