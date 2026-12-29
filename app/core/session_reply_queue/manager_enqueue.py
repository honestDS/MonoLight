"""
创建前台回复、后台总结和独立工作队列记录，关联输入消息、可信身份及展示设置，并保留工作检索窗口。
"""

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.confirmation import (
    build_confirmation_update_events,
)
from app.core.constants import (
    ERR_PERSISTED_USER_MESSAGE_MISMATCH,
    ERR_PROFILE_NOT_FOUND,
    ERR_SUBAGENT_CONTEXT_INVALID,
)
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.session import session_crud
from app.core.exceptions import ParameterException, ResourceNotFoundException
from app.core.i18n import get_current_locale, t
from app.core.retrieval.chat_cache import refresh_chat_history_cache, register_chat_search_window
from app.core.session.message_store import persist_chat_message
from app.core.utils.message_references import load_message_references, serialize_message_references
from app.core.utils.time import to_timestamp
from app.models.agent_work import AgentWorkReportTarget, AgentWorkSpec
from app.models.message import (
    InternalMessage,
    InternalMessageReference,
    Message,
    MessageContentFormat,
    MessageRole,
    MessageType,
    decode_message_content,
)
from app.models.profile import Profile, ProfileConfig
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkCategory,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)

from .manager_common import (
    _serialize_message_content,
    build_foreground_message_dedupe_key,
    get_tool_call_visibility,
    merge_work_request_ids,
)

__all__ = [
    "SessionReplyEnqueue",
]


async def _retain_chat_search_window(
    db: AsyncSession,
    *,
    uid: str,
    profile: Profile,
    work: SessionReplyWorkItem,
    message_id: int | None,
) -> None:
    """按记忆设置保留当前工作聊天检索窗口，并刷新用户分词缓存。"""
    memory = ProfileConfig.model_validate(profile.configs or {}).memory
    if memory.enabled:
        await register_chat_search_window(
            db,
            uid=uid,
            work_id=work.id,
            before_message_id=message_id,
            candidate_k=memory.chat_history.candidate_k,
        )
    await refresh_chat_history_cache(db, uid=uid)


class SessionReplyEnqueue:
    async def _build_direct_confirmation_update_events(
        self,
        db: AsyncSession,
        *,
        source: str,
        audit_record_id: int | None,
        work: SessionReplyWorkItem,
    ) -> list[dict[str, Any]]:
        """为 Web 提交按工具展示设置构建确认更新事件。"""
        if source not in {"http", "ws"} or audit_record_id is None:
            return []
        execution_state = work.execution_state if isinstance(work.execution_state, dict) else {}
        return await build_confirmation_update_events(
            db,
            audit_record_id=audit_record_id,
            include_tool_results=bool(execution_state.get("show_tool_calls", True)),
        )

    async def _resolve_submission_status(
        self,
        db: AsyncSession,
        work: SessionReplyWorkItem,
        *,
        immediate_status: str,
    ) -> str:
        """依据前序工作完成情况确定立即处理或排队状态。"""
        if not await session_reply_work_item_crud.has_nonterminal_predecessor(db, work):
            return immediate_status
        if immediate_status == "accepted":
            return "queued"
        return f"{immediate_status}_and_queued"

    async def enqueue_foreground_message(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile: Profile,
        message: str | list[dict[str, Any]],
        attachments: list[str] | None,
        source: str,
        stream_requested: bool | None = None,
        context_summary_events_requested: bool | None = None,
        has_quote: bool = False,
        request_id: str | None = None,
        additional_system_prompt: str | None = None,
        actor_uid: str | None = None,
        actor_username: str | None = None,
        message_references: list[InternalMessageReference] | None = None,
    ) -> tuple[InternalMessage, SessionReplyWorkItem]:
        """提交前台输入并返回内部消息与对应回复工作。"""
        if not hasattr(db, "execute"):
            return await self._enqueue_foreground_message(
                db,
                uid=uid,
                session_id=session_id,
                profile=profile,
                message=message,
                attachments=attachments,
                source=source,
                stream_requested=stream_requested,
                context_summary_events_requested=context_summary_events_requested,
                request_id=request_id,
                additional_system_prompt=additional_system_prompt,
                actor_uid=actor_uid,
                actor_username=actor_username,
                message_references=message_references,
            )
        initial_message, work, _status, _confirmation_update_events = await self.submit_user_message(
            db,
            uid=uid,
            session_id=session_id,
            profile=profile,
            message=message,
            attachments=attachments,
            source=source,
            stream_requested=stream_requested,
            context_summary_events_requested=context_summary_events_requested,
            has_quote=has_quote,
            request_id=request_id,
            additional_system_prompt=additional_system_prompt,
            actor_uid=actor_uid,
            actor_username=actor_username,
            message_references=message_references,
        )
        return initial_message, work

    async def _enqueue_foreground_message(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile: Profile,
        message: str | list[dict[str, Any]],
        attachments: list[str] | None,
        source: str,
        stream_requested: bool | None = None,
        context_summary_events_requested: bool | None = None,
        persisted_message_row: Message | None = None,
        audit_decision_response: bool = False,
        request_id: str | None = None,
        commit: bool = True,
        additional_system_prompt: str | None = None,
        actor_uid: str | None = None,
        actor_username: str | None = None,
        message_references: list[InternalMessageReference] | None = None,
    ) -> tuple[InternalMessage, SessionReplyWorkItem]:
        """保存或复用前台消息，创建工作并关联请求、身份、运行指引和检索范围。"""
        profile_id = profile.id if profile and profile.id else -1
        session = None
        if profile_id > 0:
            session = await session_crud.upsert_profile(
                db,
                session_id=session_id,
                uid=uid,
                profile_id=profile_id,
                source=source,
                stream_requested=stream_requested,
            )
            if session is None:
                raise ResourceNotFoundException(ERR_PROFILE_NOT_FOUND)
        else:
            session = await session_crud.get_by_session_id(db, session_id)
        show_tool_calls, expose_tool_call_content = get_tool_call_visibility(session, source)

        message_row = persisted_message_row
        if message_row is None:
            message_row = Message(
                session_id=session_id,
                uid=uid,
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content_format=MessageContentFormat.PARTS if isinstance(message, list) else MessageContentFormat.TEXT,
                content=_serialize_message_content(message),
                attachments=attachments,
                message_references=serialize_message_references(message_references),
                profile_id=profile_id,
                is_processed=False,
            )
            await persist_chat_message(db, message=message_row, commit=False, refresh_cache=False)
        elif message_row.uid != uid or message_row.session_id != session_id or message_row.profile_id != profile_id:
            raise ValueError(t(ERR_PERSISTED_USER_MESSAGE_MISMATCH))

        guidance_prompt = None
        if source not in {"http", "ws"}:
            guidance_prompt = await message_crud.activate_and_get_guidance_prompt(
                db,
                session_id=session_id,
                uid=uid,
            )
            message_row.guidance_prompt = guidance_prompt
            db.add(message_row)

        work, created = await session_reply_work_item_crud.enqueue(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            work_type=SessionReplyWorkType.FOREGROUND_REPLY,
            source_type=SessionReplySourceType.USER_MESSAGE,
            source_id=message_row.id,
            dedupe_key=build_foreground_message_dedupe_key(session_id, message_row.id),
            commit=False,
        )
        if created:
            work.execution_state = {
                **(work.execution_state or {}),
                "stream_requested": source == "ws" if stream_requested is None else stream_requested,
                "context_summary_events_requested": source == "ws" if context_summary_events_requested is None else context_summary_events_requested,
                "show_tool_calls": show_tool_calls,
                "expose_tool_call_content": expose_tool_call_content,
                "language": get_current_locale(),
                "message_source": source,
                "audit_decision_response": audit_decision_response,
                "actor_uid": uid if actor_uid is None else actor_uid,
                "actor_username": actor_username,
            }
        state = dict(work.execution_state) if isinstance(work.execution_state, dict) else {}
        state["request_ids"] = merge_work_request_ids(work, request_id=request_id)
        state["guidance_prompt"] = message_row.guidance_prompt
        cleaned_additional_system_prompt = additional_system_prompt.strip() if isinstance(additional_system_prompt, str) else ""
        if cleaned_additional_system_prompt:
            state["additional_system_prompt"] = cleaned_additional_system_prompt
        work.execution_state = state
        db.add(work)
        if profile_id > 0 and message_row.type == MessageType.TEXT:
            await _retain_chat_search_window(db, uid=uid, profile=profile, work=work, message_id=message_row.id)
        if commit:
            await db.commit()
            await db.refresh(message_row)
            await db.refresh(work)
        else:
            await db.flush()
        return (
            InternalMessage.from_user_input(
                id=message_row.id,
                type=message_row.type,
                content=decode_message_content(message_row.content, message_row.content_format),
                message_references=load_message_references(message_row.message_references),
                attachments=message_row.attachments,
                guidance_prompt=message_row.guidance_prompt,
                created_at=to_timestamp(message_row.created_at),
            ),
            work,
        )

    async def enqueue_background_summary(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        background_task_id: int,
        commit: bool = True,
    ) -> tuple[SessionReplyWorkItem, bool]:
        """为后台工具结果创建或复用总结工作并保存当前语言。"""
        work, created = await session_reply_work_item_crud.enqueue(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            work_type=SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY,
            source_type=SessionReplySourceType.BACKGROUND_TASK,
            source_id=background_task_id,
            dedupe_key=f"background-task-summary:{background_task_id}",
            commit=False,
        )
        if created:
            work.execution_state = {
                **(work.execution_state or {}),
                "language": get_current_locale(),
            }
            db.add(work)
        if commit:
            await db.commit()
            await db.refresh(work)
        else:
            await db.flush()
        return work, created

    async def enqueue_background_task_resume(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        background_task_id: int,
        commit: bool = True,
    ) -> tuple[SessionReplyWorkItem, bool]:
        """为后台结果创建或复用对话续接工作并保存当前语言。"""
        work, created = await session_reply_work_item_crud.enqueue(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            work_type=SessionReplyWorkType.BACKGROUND_TASK_RESUME,
            source_type=SessionReplySourceType.BACKGROUND_TASK,
            source_id=background_task_id,
            dedupe_key=f"background-task-resume:{background_task_id}",
            commit=False,
        )
        if created:
            work.execution_state = {
                **(work.execution_state or {}),
                "language": get_current_locale(),
            }
            db.add(work)
        if commit:
            await db.commit()
            await db.refresh(work)
        else:
            await db.flush()
        return work, created

    async def enqueue_agent_work(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        source_type: SessionReplySourceType,
        source_id: str | int,
        dedupe_key: str,
        spec: AgentWorkSpec,
        commit: bool = True,
    ) -> tuple[SessionReplyWorkItem, bool]:
        """核对任务说明和父工作关联，创建或复用具有专属上下文的独立工作。"""
        if spec.report_target == AgentWorkReportTarget.PARENT_WORK:
            if source_type != SessionReplySourceType.PARENT_WORK or str(source_id) != str(spec.parent_work_id):
                raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)
            parent_work = await session_reply_work_item_crud.get(db, spec.parent_work_id)
            if parent_work is None or parent_work.uid != uid or parent_work.session_id != session_id or parent_work.profile_id != profile_id or parent_work.work_category != SessionReplyWorkCategory.FOREGROUND or parent_work.status != SessionReplyWorkStatus.RUNNING:
                raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)
        elif source_type == SessionReplySourceType.PARENT_WORK:
            raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)

        agent_work_state = spec.model_dump(mode="json")
        work, created = await session_reply_work_item_crud.enqueue(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            work_type=SessionReplyWorkType.AGENT_WORK,
            source_type=source_type,
            source_id=source_id,
            dedupe_key=dedupe_key,
            commit=False,
        )
        if created:
            work.subagent_id = spec.subagent_id
            work.execution_state = {
                **(work.execution_state or {}),
                "language": get_current_locale(),
                "execution_scope": spec.execution_scope,
                "frozen_context_message_ids": [],
                "agent_work": agent_work_state,
            }
            db.add(work)
        else:
            state = work.execution_state if isinstance(work.execution_state, dict) else {}
            if work.uid != uid or work.session_id != session_id or work.profile_id != profile_id or state.get("agent_work") != agent_work_state:
                raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)
        if commit:
            await db.commit()
            await db.refresh(work)
        else:
            await db.flush()
        return work, created
