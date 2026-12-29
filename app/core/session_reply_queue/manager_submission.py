"""
统一接收用户消息与确认决定，协调重复请求复用、系统操作权限、确认状态更新和回复工作提交，并继承原工作上下文。
"""

import hashlib
import json
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.action_control.contracts import PreparedAction
from app.core.action_control.service import is_action_available
from app.core.confirmation.common import ConfirmationDecision
from app.core.confirmation.decision import parse_confirmation_decision
from app.core.confirmation.events import _broadcast_confirmation_status_update, broadcast_pending_confirmation_cancellation
from app.core.confirmation.lifecycle import expire_confirmation_by_session
from app.core.confirmation.projection import (
    _sync_confirmation_message_status_projection,
    update_confirmation_message_status,
)
from app.core.confirmation.results import (
    cancel_persisted_pending_confirmation_bundle,
    update_confirmation_tool_results_for_decision,
)
from app.core.constants import (
    ERR_AUDIT_CONFIRMATION_INVALID_INPUT,
    ERR_AUDIT_HIGH_RISK_CONFIRMATION_INVALID_INPUT,
    ERR_CHAT_REQUEST_ID_CONFLICT,
    ERR_CHAT_REQUEST_WORK_UNAVAILABLE,
    ERR_ONLY_ADMIN_ALLOWED,
)
from app.core.crud.account.user import user_crud
from app.core.crud.audit.audit import audit_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.session import session_crud
from app.core.crud.session.subagent import subagent_crud
from app.core.crud.session.subagent_revision import bump_subagent_board_revisions
from app.core.exceptions import ForbiddenException, ParameterException
from app.core.i18n import get_current_locale, t
from app.core.session.message_store import persist_chat_message
from app.core.utils.dispatcher.frozen_context import serialize_frozen_context_messages
from app.core.utils.message_references import load_message_references, serialize_message_references
from app.core.utils.time import to_timestamp
from app.models.audit import AuditRecordStatus
from app.models.message import (
    InternalMessage,
    InternalMessageReference,
    Message,
    MessageContentFormat,
    MessageRole,
    MessageType,
    decode_message_content,
)
from app.models.profile import Profile
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkCategory,
    SessionReplyWorkItem,
    SessionReplyWorkType,
)
from app.providers.database import ensure_sqlite_outer_transaction

from .manager_common import (
    _serialize_message_content,
    get_tool_call_visibility,
    merge_work_request_ids,
)

__all__ = [
    "SessionReplySubmission",
]


async def _validate_system_confirmation_actor(
    db: AsyncSession,
    *,
    audit_record_id: int,
    actor_uid: str,
) -> None:
    """核对当前确认者对记录中系统操作的执行权限。"""
    details = await audit_crud.list_tool_details(db, audit_record_id)
    system_details = [detail for detail in details if detail.decision_source == "system_rule"]
    if not system_details:
        return

    actor = await user_crud.get_by_uid(db, actor_uid)
    for detail in system_details:
        try:
            action = PreparedAction.from_dict(detail.action_request)
        except ValueError as exc:
            raise ForbiddenException(ERR_ONLY_ADMIN_ALLOWED) from exc
        if not is_action_available(action.action_id, actor):
            raise ForbiddenException(ERR_ONLY_ADMIN_ALLOWED)


class SessionReplySubmission:
    async def submit_user_message(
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
        idempotent_http_request: bool = False,
        actor_uid: str | None = None,
        actor_username: str | None = None,
        message_references: list[InternalMessageReference] | None = None,
    ) -> tuple[InternalMessage, SessionReplyWorkItem, str, list[dict[str, Any]]]:
        """按当前确认状态处理用户输入，保存或复用消息并返回工作、提交状态和确认更新事件。"""
        actor_uid = uid if actor_uid is None else actor_uid
        profile_id = profile.id if profile and profile.id else -1
        content_format = MessageContentFormat.PARTS if isinstance(message, list) else MessageContentFormat.TEXT
        serialized_message = _serialize_message_content(message)
        serialized_references = serialize_message_references(message_references)
        request_digest = hashlib.sha256(json.dumps([uid, session_id, request_id], separators=(",", ":")).encode("utf-8")).hexdigest()
        idempotent_dedupe_key = f"http:{request_digest[:58]}"

        def validate_idempotent_message(message_row: Message) -> None:
            """核对重复请求对应消息的用户、会话、正文格式及附件一致。"""
            if message_row.uid != uid or message_row.session_id != session_id or message_row.content_format != content_format or message_row.content != serialized_message or (message_row.attachments or []) != (attachments or []) or (message_row.message_references or []) != (serialized_references or []):
                raise ParameterException(ERR_CHAT_REQUEST_ID_CONFLICT)

        async def existing_idempotent_submission(
            message_row: Message,
        ) -> tuple[InternalMessage, SessionReplyWorkItem, str, list[dict[str, Any]]]:
            """读取已有输入对应工作并还原本次提交回执。"""
            validate_idempotent_message(message_row)
            if message_row.id is None:
                raise ParameterException(ERR_CHAT_REQUEST_WORK_UNAVAILABLE)
            existing_work = await session_reply_work_item_crud.get_by_input_message(
                db,
                uid=uid,
                session_id=session_id,
                message_id=message_row.id,
            )
            if existing_work is None:
                raise ParameterException(ERR_CHAT_REQUEST_WORK_UNAVAILABLE)
            return (
                InternalMessage.from_user_input(
                    id=message_row.id,
                    content=decode_message_content(message_row.content, message_row.content_format),
                    attachments=message_row.attachments,
                    message_references=load_message_references(message_row.message_references),
                    type=message_row.type,
                    guidance_prompt=message_row.guidance_prompt,
                    created_at=to_timestamp(message_row.created_at),
                ),
                existing_work,
                await self._resolve_submission_status(
                    db,
                    existing_work,
                    immediate_status="accepted",
                ),
                [],
            )

        async def persist_idempotent_message() -> tuple[Message, bool]:
            """按请求识别键保存或复用输入消息，并返回已有记录标记。"""
            existing_message_row = await message_crud.get_by_dedupe_key(db, idempotent_dedupe_key)
            if existing_message_row is not None:
                message_row = existing_message_row
                message_was_existing = True
            else:
                # 通过创建标记区分本次写入与唯一键竞争后复用的消息。
                message_row = Message(
                    session_id=session_id,
                    uid=uid,
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content_format=content_format,
                    content=serialized_message,
                    attachments=attachments,
                    message_references=serialized_references,
                    profile_id=profile_id,
                    is_processed=False,
                    dedupe_key=idempotent_dedupe_key,
                )
                await ensure_sqlite_outer_transaction(db)
                try:
                    async with db.begin_nested():
                        await persist_chat_message(db, message=message_row, commit=False, refresh_cache=False)
                except IntegrityError:
                    message_row = await message_crud.get_by_dedupe_key(db, idempotent_dedupe_key)
                    if message_row is None:
                        raise
                    message_was_existing = True
                else:
                    await db.refresh(message_row)
                    message_was_existing = False
            validate_idempotent_message(message_row)
            return message_row, message_was_existing

        idempotent_message_row: Message | None = None
        idempotent_message_was_existing = False
        if idempotent_http_request:
            existing_message_row = await message_crud.get_by_dedupe_key(db, idempotent_dedupe_key)
            if existing_message_row is not None:
                return await existing_idempotent_submission(existing_message_row)

        await expire_confirmation_by_session(db, uid=uid, session_id=session_id)

        if idempotent_http_request:
            idempotent_message_row, idempotent_message_was_existing = await persist_idempotent_message()
            if idempotent_message_was_existing:
                return await existing_idempotent_submission(idempotent_message_row)

        cleaned_additional_system_prompt = additional_system_prompt.strip() if isinstance(additional_system_prompt, str) else ""
        current_confirmation = await audit_crud.get_current_confirmation(db, uid=uid, session_id=session_id)
        if current_confirmation is None:
            initial_message, work = await self._enqueue_foreground_message(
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
                additional_system_prompt=cleaned_additional_system_prompt or None,
                actor_uid=actor_uid,
                actor_username=actor_username,
                message_references=message_references,
                **({"persisted_message_row": idempotent_message_row} if idempotent_message_row is not None else {}),
            )
            submission_status = await self._resolve_submission_status(
                db,
                work,
                immediate_status="accepted",
            )
            return initial_message, work, submission_status, []

        current_confirmation_id = current_confirmation.id
        requires_high_risk_override = await audit_crud.requires_high_risk_override(
            db,
            current_confirmation_id,
        )
        decision = parse_confirmation_decision(
            message,
            attachments=attachments,
            has_quote=has_quote or bool(message_references),
            requires_high_risk_override=requires_high_risk_override,
        )
        if decision in {ConfirmationDecision.APPROVE, ConfirmationDecision.IGNORE}:
            await _validate_system_confirmation_actor(
                db,
                audit_record_id=current_confirmation_id,
                actor_uid=actor_uid,
            )
        if decision is not None and not actor_username:
            actor = await user_crud.get_by_uid(db, actor_uid)
            actor_username = actor.username if actor is not None else "Unknown"
        if decision == ConfirmationDecision.REJECT:
            profile_id = profile.id if profile and profile.id else -1
            decision_raw_message = message if isinstance(message, str) else _serialize_message_content(message)
            message_row = idempotent_message_row
            if message_row is None:
                message_row = Message(
                    session_id=session_id,
                    uid=uid,
                    role=MessageRole.USER,
                    type=MessageType.AUDIT_DECISION,
                    content_format=content_format,
                    content=decision_raw_message,
                    attachments=None,
                    message_references=serialized_references,
                    profile_id=profile_id,
                    is_processed=False,
                )
            else:
                message_row.type = MessageType.AUDIT_DECISION
                message_row.content_format = content_format
                message_row.content = decision_raw_message
                message_row.attachments = None
                message_row.profile_id = profile_id
                message_row.is_processed = False
            await persist_chat_message(db, message=message_row, commit=False)
            await audit_crud.close_pending(
                db,
                audit_record_id=current_confirmation_id,
                uid=uid,
                session_id=session_id,
                status=AuditRecordStatus.REJECTED,
                decision_message_id=message_row.id,
                decision_raw_message=decision_raw_message,
                decided_by=actor_username,
                **({"commit": False} if idempotent_http_request else {}),
            )
            await update_confirmation_tool_results_for_decision(
                db,
                audit_record_id=current_confirmation_id,
                before_message_id=message_row.id,
                decision=decision,
                raw_message=decision_raw_message,
            )
            await update_confirmation_message_status(
                db,
                audit_record_id=current_confirmation_id,
                **({"commit": False} if idempotent_http_request else {}),
            )
            initial_message, work = await self._enqueue_foreground_message(
                db,
                uid=uid,
                session_id=session_id,
                profile=profile,
                message=message,
                attachments=None,
                source=source,
                stream_requested=stream_requested,
                context_summary_events_requested=context_summary_events_requested,
                persisted_message_row=message_row,
                audit_decision_response=True,
                request_id=request_id,
                additional_system_prompt=cleaned_additional_system_prompt or None,
                actor_uid=actor_uid,
                actor_username=actor_username,
                message_references=message_references,
            )
            submission_status = await self._resolve_submission_status(
                db,
                work,
                immediate_status="rejected",
            )
            confirmation_update_events = await self._build_direct_confirmation_update_events(
                db,
                source=source,
                audit_record_id=current_confirmation_id,
                work=work,
            )
            return initial_message, work, submission_status, confirmation_update_events

        if decision is None:
            profile_id = profile.id if profile and profile.id else -1
            message_row = idempotent_message_row
            if message_row is None:
                message_row = Message(
                    session_id=session_id,
                    uid=uid,
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content_format=content_format,
                    content=_serialize_message_content(message),
                    attachments=attachments,
                    message_references=serialized_references,
                    profile_id=profile_id,
                    is_processed=False,
                )
            else:
                message_row.type = MessageType.TEXT
                message_row.content_format = content_format
                message_row.content = _serialize_message_content(message)
                message_row.attachments = attachments
                message_row.profile_id = profile_id
                message_row.is_processed = False
            try:
                await persist_chat_message(db, message=message_row, commit=False, refresh_cache=False)
                invalid_input_feedback = t(
                    ERR_AUDIT_HIGH_RISK_CONFIRMATION_INVALID_INPUT if requires_high_risk_override else ERR_AUDIT_CONFIRMATION_INVALID_INPUT,
                    locale=current_confirmation.language,
                )
                cancellation = await cancel_persisted_pending_confirmation_bundle(
                    db,
                    audit_record_id=current_confirmation_id,
                    uid=uid,
                    session_id=session_id,
                    feedback=invalid_input_feedback,
                    confirmation_status="invalid_input",
                    commit=False,
                )
                initial_message, work = await self._enqueue_foreground_message(
                    db,
                    uid=uid,
                    session_id=session_id,
                    profile=profile,
                    message=message,
                    attachments=attachments,
                    source=source,
                    stream_requested=stream_requested,
                    context_summary_events_requested=context_summary_events_requested,
                    persisted_message_row=message_row,
                    request_id=request_id,
                    commit=False,
                    additional_system_prompt=cleaned_additional_system_prompt or None,
                    actor_uid=actor_uid,
                    actor_username=actor_username,
                    message_references=message_references,
                )
                await db.commit()
            except Exception:
                await db.rollback()
                raise
            await db.refresh(message_row)
            await db.refresh(work)
            await broadcast_pending_confirmation_cancellation(db, cancellation=cancellation)
            submission_status = await self._resolve_submission_status(
                db,
                work,
                immediate_status="cancelled",
            )
            confirmation_update_events = await self._build_direct_confirmation_update_events(
                db,
                source=source,
                audit_record_id=current_confirmation_id,
                work=work,
            )
            return initial_message, work, submission_status, confirmation_update_events

        profile_id = profile.id if profile and profile.id else -1
        decision_raw_message = message if isinstance(message, str) else _serialize_message_content(message)
        message_row = idempotent_message_row
        if message_row is None:
            message_row = Message(
                session_id=session_id,
                uid=uid,
                role=MessageRole.USER,
                type=MessageType.AUDIT_DECISION,
                content_format=content_format,
                content=decision_raw_message,
                attachments=None,
                message_references=serialized_references,
                profile_id=profile_id,
                is_processed=True,
            )
        else:
            message_row.type = MessageType.AUDIT_DECISION
            message_row.content_format = content_format
            message_row.content = decision_raw_message
            message_row.attachments = None
            message_row.profile_id = profile_id
            message_row.is_processed = True
        await persist_chat_message(db, message=message_row, commit=False)
        claimed_record, claim_token = await audit_crud.claim_pending_for_execution(
            db,
            audit_record_id=current_confirmation_id,
            uid=uid,
            session_id=session_id,
            decision_message_id=message_row.id,
            decision_raw_message=decision_raw_message,
            decided_by=actor_username,
            commit=False,
        )
        if claimed_record is None or claim_token is None:
            # 竞争事务已处理此确认并回滚本次确认消息，原始输入按普通前台工作入队，不再解析确认。
            if idempotent_http_request:
                message_row = idempotent_message_row
                message_was_existing = idempotent_message_was_existing
                if message_row is None:
                    message_row, message_was_existing = await persist_idempotent_message()
                if message_row.id is not None:
                    existing_work = await session_reply_work_item_crud.get_by_input_message(
                        db,
                        uid=uid,
                        session_id=session_id,
                        message_id=message_row.id,
                    )
                    if existing_work is not None:
                        return (
                            InternalMessage.from_user_input(
                                id=message_row.id,
                                content=decode_message_content(message_row.content, message_row.content_format),
                                attachments=message_row.attachments,
                                message_references=load_message_references(message_row.message_references),
                                type=message_row.type,
                                guidance_prompt=message_row.guidance_prompt,
                                created_at=to_timestamp(message_row.created_at),
                            ),
                            existing_work,
                            await self._resolve_submission_status(
                                db,
                                existing_work,
                                immediate_status="accepted",
                            ),
                            [],
                        )
                    if message_was_existing:
                        raise ParameterException(ERR_CHAT_REQUEST_WORK_UNAVAILABLE)
                message_row.type = MessageType.TEXT
                message_row.content_format = content_format
                message_row.content = _serialize_message_content(message)
                message_row.attachments = attachments
                message_row.profile_id = profile_id
                message_row.is_processed = False
                await persist_chat_message(db, message=message_row, commit=False, refresh_cache=False)
            else:
                message_row = None
            initial_message, work = await self._enqueue_foreground_message(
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
                additional_system_prompt=cleaned_additional_system_prompt or None,
                actor_uid=actor_uid,
                actor_username=actor_username,
                message_references=message_references,
                **({"persisted_message_row": message_row} if message_row is not None else {}),
            )
            submission_status = await self._resolve_submission_status(
                db,
                work,
                immediate_status="accepted",
            )
            confirmation_update_events = await self._build_direct_confirmation_update_events(
                db,
                source=source,
                audit_record_id=current_confirmation_id,
                work=work,
            )
            return initial_message, work, submission_status, confirmation_update_events
        await update_confirmation_tool_results_for_decision(
            db,
            audit_record_id=claimed_record.id,
            before_message_id=message_row.id,
            decision=decision,
            raw_message=decision_raw_message,
        )
        confirmation_projection = await _sync_confirmation_message_status_projection(
            db,
            audit_record_id=claimed_record.id,
            commit=False,
        )
        guidance_prompt = None
        if source not in {"http", "ws"}:
            guidance_prompt = await message_crud.activate_and_get_guidance_prompt(
                db,
                session_id=session_id,
                uid=uid,
            )
            message_row.guidance_prompt = guidance_prompt
            db.add(message_row)
        session = await session_crud.get_by_session_id(db, session_id)
        show_tool_calls, expose_tool_call_content = get_tool_call_visibility(session, source)
        frozen_context_messages = None
        source_dispatcher_checkpoint = None
        source_work_category = SessionReplyWorkCategory.FOREGROUND
        source_subagent = None
        source_child_round = None
        source_work_id = claimed_record.source_work_id
        if isinstance(source_work_id, int) and not isinstance(source_work_id, bool) and source_work_id > 0:
            source_work = await session_reply_work_item_crud.get(db, source_work_id)
            if source_work is None or source_work.uid != uid or source_work.session_id != session_id or source_work.profile_id != profile_id:
                await db.rollback()
                raise ParameterException(ERR_CHAT_REQUEST_WORK_UNAVAILABLE)
            source_work_category = source_work.work_category
            if source_work.subagent_id is not None:
                source_subagent = await subagent_crud.get_scoped(
                    db,
                    subagent_id=source_work.subagent_id,
                    uid=uid,
                    session_id=session_id,
                    profile_id=profile_id,
                    lock=True,
                    touch=False,
                )
                source_child_round = await subagent_crud.get_round_for_work(db, source_work)
                if source_subagent is None or source_child_round is None or source_child_round.result is not None or source_subagent.active_child_work_id != source_child_round.child_work_id or source_child_round.waiting_confirmation is not True:
                    await db.rollback()
                    raise ParameterException(ERR_CHAT_REQUEST_WORK_UNAVAILABLE)
            source_frozen_context = await session_reply_work_item_crud.get_frozen_context(db, source_work)
            if isinstance(source_frozen_context, list):
                source_checkpoint = await session_reply_work_item_crud.get_checkpoint(db, source_work.id)
                checkpoint_messages = source_checkpoint.get("messages") if isinstance(source_checkpoint, dict) else None
                if isinstance(source_checkpoint, dict) and isinstance(checkpoint_messages, list) and checkpoint_messages:
                    source_dispatcher_checkpoint = dict(source_checkpoint)
                    frozen_context_messages = serialize_frozen_context_messages(checkpoint_messages)
                else:
                    frozen_context_messages = serialize_frozen_context_messages(source_frozen_context)
        work, _created = await session_reply_work_item_crud.enqueue(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            work_type=SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
            source_type=SessionReplySourceType.AUDIT_RECORD,
            source_id=claimed_record.id,
            dedupe_key=f"confirmed-audit:{claimed_record.id}",
            work_category=source_work_category,
            commit=False,
        )
        work.execution_state = {
            **(work.execution_state or {}),
            "audit_claim_token": claim_token,
            "decision_message_id": message_row.id,
            "actor_uid": actor_uid,
            "actor_username": actor_username,
            "stream_requested": source == "ws" if stream_requested is None else stream_requested,
            "context_summary_events_requested": source == "ws" if context_summary_events_requested is None else context_summary_events_requested,
            "show_tool_calls": show_tool_calls,
            "expose_tool_call_content": expose_tool_call_content,
            "language": get_current_locale(),
            "message_source": source,
            "execution_scope": claimed_record.execution_scope,
            "request_ids": merge_work_request_ids(work, request_id=request_id),
            "guidance_prompt": guidance_prompt,
        }
        if source_child_round is not None:
            work.subagent_id = source_subagent.id
            work.execution_state = {
                **(work.execution_state or {}),
                "child_work_id": source_child_round.child_work_id,
            }
            source_child_round.current_work_id = work.id
            source_child_round.waiting_confirmation = False
            db.add(source_child_round)
            for pending_message in await subagent_crud.list_pending_messages(db, work=source_work):
                pending_message.work_id = work.id
                db.add(pending_message)
        if cleaned_additional_system_prompt:
            work.execution_state["additional_system_prompt"] = cleaned_additional_system_prompt
        if frozen_context_messages is not None:
            await db.flush()
            frozen_context_message_ids = await session_reply_work_item_crud.save_frozen_context(
                db,
                work.id,
                frozen_context_messages,
            )
            work.execution_state = {
                **(work.execution_state or {}),
                "frozen_context_message_ids": frozen_context_message_ids,
            }
        db.add(work)
        if source_dispatcher_checkpoint is not None:
            await db.flush()
            await session_reply_work_item_crud.save_checkpoint(db, work.id, source_dispatcher_checkpoint)
        if source_child_round is not None:
            await db.flush()
            await bump_subagent_board_revisions(db, [session_id])
        await db.commit()
        if confirmation_projection is not None and confirmation_projection.status_update is not None:
            await _broadcast_confirmation_status_update(
                db,
                status_update=confirmation_projection.status_update,
            )
        await db.refresh(message_row)
        await db.refresh(work)
        confirmation_update_events = await self._build_direct_confirmation_update_events(
            db,
            source=source,
            audit_record_id=claimed_record.id,
            work=work,
        )
        return (
            InternalMessage.from_user_input(
                id=message_row.id,
                content=decode_message_content(message_row.content, message_row.content_format),
                message_references=load_message_references(message_row.message_references),
                type=message_row.type,
                guidance_prompt=message_row.guidance_prompt,
                created_at=to_timestamp(message_row.created_at),
            ),
            work,
            await self._resolve_submission_status(
                db,
                work,
                immediate_status="approved",
            ),
            confirmation_update_events,
        )
