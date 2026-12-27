"""完整回复调度职责。

负责将完整回复请求的消息、身份、历史范围、恢复检查点及事件回调交给公共交互流程，
返回完整执行结果。
"""

import asyncio
from collections.abc import Awaitable, Callable, MutableSet
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dispatchers.interactive import dispatch_interactive
from app.core.utils.context_summary.common import ContextSummaryWorkValidityChecker
from app.core.utils.dispatcher.user_input_batch import UserInputBatch
from app.core.utils.reply_activity import ReplyActivityCallback
from app.models.message import InternalMessage, MessageType

__all__ = [
    "NonStreamDispatcherMixin",
]


class NonStreamDispatcherMixin:
    @classmethod
    async def dispatch(
        cls,
        db: AsyncSession,
        message: str | list[dict[str, Any]],
        uid: str,
        session_id: str = "default",
        attachments: list[str] | None = None,
        active_tasks: MutableSet[asyncio.Task] | None = None,
        session_source: str = "http",
        persisted_initial_message: InternalMessage | None = None,
        history_before_id: int | None = None,
        frozen_user_message_ids: list[int] | None = None,
        final_message_dedupe_key: str | None = None,
        persisted_profile_id: int | None = None,
        stream_event_callback: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        reply_activity_callback: ReplyActivityCallback | None = None,
        context_summary_lifecycle_callback: Callable[[dict[str, object]], Awaitable[None]] | None = None,
        additional_user_messages_fetcher: Callable[[], Awaitable[UserInputBatch | list[InternalMessage] | None]] | None = None,
        execution_resume_state: dict[str, Any] | None = None,
        execution_checkpoint_callback: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        execution_yield_checker: Callable[[], Awaitable[bool]] | None = None,
        context_summary_work_validity_checker: ContextSummaryWorkValidityChecker | None = None,
        expose_tool_call_content: bool = True,
        show_tool_calls: bool = True,
        additional_system_prompt: str | None = None,
        request_metadata_callback: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        actor_uid: str | None = None,
        actor_username: str | None = None,
        initial_message_type: MessageType = MessageType.TEXT,
        execution_scope: str | None = None,
        tool_workflow: str | None = None,
        frozen_context_messages: list[InternalMessage] | None = None,
        call_context: str | None = None,
        cache_key: str | None = None,
    ):
        # 将完整回复请求及恢复、阶段通知和输入追加回调交给公共交互流程，返回执行结果。
        return await dispatch_interactive(
            db=db,
            message=message,
            uid=uid,
            session_id=session_id,
            attachments=attachments,
            active_tasks=active_tasks,
            session_source=session_source,
            persisted_initial_message=persisted_initial_message,
            history_before_id=history_before_id,
            frozen_user_message_ids=frozen_user_message_ids,
            final_message_dedupe_key=final_message_dedupe_key,
            persisted_profile_id=persisted_profile_id,
            stream_event_callback=stream_event_callback,
            reply_activity_callback=reply_activity_callback,
            context_summary_lifecycle_callback=context_summary_lifecycle_callback,
            additional_user_messages_fetcher=additional_user_messages_fetcher,
            execution_resume_state=execution_resume_state,
            execution_checkpoint_callback=execution_checkpoint_callback,
            execution_yield_checker=execution_yield_checker,
            context_summary_work_validity_checker=context_summary_work_validity_checker,
            expose_tool_call_content=expose_tool_call_content,
            show_tool_calls=show_tool_calls,
            additional_system_prompt=additional_system_prompt,
            request_metadata_callback=request_metadata_callback,
            actor_uid=actor_uid,
            actor_username=actor_username,
            initial_message_type=initial_message_type,
            execution_scope=execution_scope,
            tool_workflow=tool_workflow,
            frozen_context_messages=frozen_context_messages,
            call_context=call_context,
            cache_key=cache_key,
            dispatcher_mode="non_stream",
            validate_initial_message_before_save=cls.validate_initial_message_before_save,
        )
