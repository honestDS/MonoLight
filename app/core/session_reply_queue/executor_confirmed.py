"""
承接用户已确认的工具执行，复核调用来源、系统操作与文件快照，维护审计回执、外部等待和后续对话上下文。
"""

import asyncio
import json
import socket
import uuid
from dataclasses import dataclass
from typing import Any

from app.core.action_control.contracts import PreparedAction
from app.core.action_control.service import validate_prepared_action
from app.core.action_control.tools import get_tool_action_request
from app.core.audit.integrity import verify_persisted_tool_round
from app.core.audit.service import is_audit_configured
from app.core.confirmation import (
    get_pending_tool_results,
    notify_confirmation_tool_results,
    persist_pending_confirmation_bundle,
    replace_pending_tool_result,
    update_confirmation_message_status,
)
from app.core.confirmation.results import _update_confirmation_tool_results
from app.core.confirmation.service import prepare_tool_round
from app.core.constants import (
    CONTEXT_WINDOW_TOKENS_PER_K,
    END_SESSION_SCOPE_FOREGROUND,
    ERR_AUDIT_EXECUTION_CLAIM_FAILED,
    ERR_AUDIT_SOURCE_MESSAGE_VERIFICATION_FAILED,
    ERR_SYSTEM_ACTION_CONFIRMATION_REQUIRED,
    ERR_TOOL_ROUND_PRECHECK_FAILED,
    MSG_AUDIT_STATUS_CANCELLED,
    SHELL_TOOL_NAME,
    TOOL_WORKFLOW_BACKGROUND_PROACTIVE,
)
from app.core.crud.audit.audit import audit_crud
from app.core.crud.profile.profile import profile_crud
from app.core.crud.session.reply_work_item import ensure_session_reply_work_claim, session_reply_work_item_crud
from app.core.crud.session.session import session_crud
from app.core.exceptions import BaseBusinessException
from app.core.i18n import get_current_locale, t
from app.core.prompts import AUDIT_SOURCE_MESSAGE_INVALID_PROMPT
from app.core.session_reply_queue.executor_audit import (
    _confirmed_file_snapshots_changed,
    _persist_confirmed_work_audit_execution_binding,
)
from app.core.session_reply_queue.executor_common import _response_content, _result_message_dedupe_key
from app.core.session_reply_queue.executor_interactive import (
    _dispatch_interactive_work,
    _save_interactive_work_execution_checkpoint,
)
from app.core.session_reply_queue.executor_metadata import _generate_auxiliary_reply_with_request_metadata
from app.core.session_reply_queue.manager_common import resolve_work_tool_workflow
from app.core.tools import get_tools_for_profile
from app.core.utils.assistant_files import parse_assistant_files_content
from app.core.utils.background_task_result import serialize_execution_summary
from app.core.utils.dispatcher.external_work import build_terminal_wait_response
from app.core.utils.dispatcher.frozen_context import load_frozen_context_messages, serialize_frozen_context_messages
from app.core.utils.dispatcher.helpers import dump_background_proactive_history
from app.core.utils.dispatcher.process_single_tool import (
    get_handed_off_terminal_session_id,
    get_queued_background_task_id,
    get_tool_execution_status,
    prevalidate_tool_round,
    prevalidate_tool_round_protocol,
    process_single_tool,
)
from app.core.utils.dispatcher.session_todo_snapshot import persist_session_todo_snapshot_on_tool_results
from app.core.utils.dispatcher.validate_profile_and_cfg import validate_profile_and_cfg
from app.models.audit import AuditExecutionStatus, AuditRecordStatus
from app.models.message import InternalMessage, InternalToolCall, Message, MessageRole, MessageType
from app.models.provider_usage import ProviderUsageType
from app.models.session_reply_work_item import SessionReplyWorkItem

__all__ = []


def _resolve_confirmed_tool_context_window_k(session) -> int:
    """从会话请求信息确定已确认工具的上下文容量。"""
    metadata = getattr(session, "llm_request_metadata", None)
    context_window_tokens = metadata.get("context_window_tokens") if isinstance(metadata, dict) else None
    if isinstance(context_window_tokens, int) and not isinstance(context_window_tokens, bool) and context_window_tokens > 0:
        return max(1, context_window_tokens // CONTEXT_WINDOW_TOKENS_PER_K)
    return 4


def _resolve_confirmed_tool_model_scope(session) -> tuple[str | None, str | None]:
    """读取已确认工具所需的模型与协议范围。"""
    metadata = getattr(session, "llm_request_metadata", None)
    if not isinstance(metadata, dict):
        return None, None
    model_id = metadata.get("model_id")
    protocol = metadata.get("protocol")
    return (
        model_id if isinstance(model_id, str) and model_id else None,
        protocol if isinstance(protocol, str) and protocol else None,
    )


def _build_system_action_error(tool_name: str, error: str) -> str:
    """生成系统操作执行校验的结构化提示。"""
    return json.dumps(
        {
            "status": "failed",
            "tool_name": tool_name,
            "error": error,
        },
        ensure_ascii=False,
    )


async def _prevalidate_system_actions(
    db,
    *,
    details,
    source_tool_calls: list[InternalToolCall],
    confirmed_calls: list[InternalToolCall],
    uid: str,
    actor_uid: str | None,
) -> dict[str, str]:
    """逐项核对系统操作参数、确认快照与当前执行权限并返回校验提示。"""
    detail_by_original_id = {detail.original_tool_call_id: detail for detail in details}
    errors: dict[str, str] = {}
    for original_call, confirmed_call in zip(source_tool_calls, confirmed_calls, strict=True):
        detail = detail_by_original_id.get(original_call.id)
        action_request = get_tool_action_request(original_call.name, dict(original_call.arguments or {}))
        if action_request is None and detail is not None and detail.decision_source != "system_rule":
            continue
        if action_request is not None and (detail is None or detail.decision_source != "system_rule"):
            errors[confirmed_call.id] = _build_system_action_error(
                confirmed_call.name,
                t(ERR_SYSTEM_ACTION_CONFIRMATION_REQUIRED),
            )
            continue
        if detail is None:
            continue

        try:
            prepared = PreparedAction.from_dict(detail.action_request)
            if action_request is None or prepared.action_id != action_request[0] or prepared.parameters != action_request[1]:
                raise ValueError
            await validate_prepared_action(
                db,
                prepared=prepared,
                uid=uid,
                actor_uid=actor_uid,
            )
        except Exception as exc:
            if isinstance(exc, BaseBusinessException):
                error = exc.render_message()
            else:
                error = t(ERR_SYSTEM_ACTION_CONFIRMATION_REQUIRED)
            errors[confirmed_call.id] = _build_system_action_error(confirmed_call.name, error)
    return errors


async def _source_invalid_confirmed_tool_response(
    db,
    *,
    work: SessionReplyWorkItem,
    audit_record_id: int,
    record,
    claim_token: str,
    profile,
) -> dict[str, Any]:
    """按来源校验结果更新确认记录，并生成辅助回复和用量信息。"""
    if record is not None and claim_token:
        await audit_crud.mark_source_message_invalid(
            db,
            audit_record_id=audit_record_id,
            claim_token=claim_token,
            error_reason="原工具调用记录校验失败",
        )
        await update_confirmation_message_status(db, audit_record_id=audit_record_id)
    if profile is None:
        raise RuntimeError(t(ERR_AUDIT_SOURCE_MESSAGE_VERIFICATION_FAILED))
    ai_msg, turn_messages, files, llm_request_metadata = await _generate_auxiliary_reply_with_request_metadata(
        db,
        work=work,
        request_purpose=ProviderUsageType.CONFIRMED_AUXILIARY,
        uid=work.uid,
        session_id=work.session_id,
        profile=profile,
        call_context="confirmed_tool_source_invalid",
        allow_tools=False,
        extra_messages=[InternalMessage(role=MessageRole.USER, content=AUDIT_SOURCE_MESSAGE_INVALID_PROMPT)],
        reply_source="confirmed_tool_execution",
        final_message_dedupe_key=_result_message_dedupe_key(work),
    )
    content = parse_assistant_files_content(ai_msg.content)
    response = {"content": content, "history": dump_background_proactive_history(turn_messages), "files": files}
    if llm_request_metadata is not None:
        response["llm_request_metadata"] = llm_request_metadata
    return response


@dataclass
class _ConfirmedToolResultReplacementState:
    db: Any
    work: SessionReplyWorkItem
    pending_tool_results: Any
    audit_record_id: int
    messages: list[InternalMessage]
    turn_messages: list[InternalMessage]
    replaced_tool_results: bool = False


async def _append_confirmed_tool_result(
    replacement_state: _ConfirmedToolResultReplacementState,
    original_tool_call_id: str,
    tool_result: InternalMessage,
) -> InternalMessage:
    """替换待确认工具回执，登记后台结果关联并同步当前轮次消息。"""
    queued_background_task_id = get_queued_background_task_id(tool_result.content)
    if queued_background_task_id is not None:
        await ensure_session_reply_work_claim(replacement_state.db)
        await replacement_state.db.refresh(replacement_state.work)
    pending_message = replacement_state.pending_tool_results[original_tool_call_id]
    sanitized_content = await replace_pending_tool_result(
        replacement_state.db,
        pending_message=pending_message,
        original_tool_call_id=original_tool_call_id,
        content=tool_result.content,
        tool_execution_status=tool_result.tool_execution_status,
        audit_record_id=replacement_state.audit_record_id,
    )
    if queued_background_task_id is not None and isinstance(pending_message.id, int) and not isinstance(pending_message.id, bool) and pending_message.id > 0:
        execution_state = dict(replacement_state.work.execution_state) if isinstance(replacement_state.work.execution_state, dict) else {}
        existing_message_ids = execution_state.get("external_tool_result_message_ids")
        message_ids = list(existing_message_ids) if isinstance(existing_message_ids, list) else []
        if pending_message.id not in message_ids:
            message_ids.append(pending_message.id)
        execution_state["external_tool_result_message_ids"] = message_ids
        replacement_state.work.execution_state = execution_state
    stored_tool_result = tool_result.model_copy(deep=True)
    stored_tool_result.content = sanitized_content
    stored_tool_result.id = replacement_state.pending_tool_results[original_tool_call_id].id
    stored_tool_result.type = MessageType.TOOL_RESULT
    replacement_state.messages.append(stored_tool_result)
    replacement_state.turn_messages.append(stored_tool_result)
    replacement_state.replaced_tool_results = True
    return stored_tool_result


def _refresh_confirmed_frozen_tool_results(
    messages: list[InternalMessage] | None,
    pending_tool_results: dict[str, Message],
) -> list[InternalMessage] | None:
    """按消息标识更新冻结上下文中的确认工具回执。"""
    if messages is None:
        return None
    refreshed_by_id: dict[int, InternalMessage] = {}
    for pending_message in pending_tool_results.values():
        if pending_message.id is None:
            continue
        try:
            refreshed = InternalMessage.model_validate_json(pending_message.content or "{}")
        except (TypeError, ValueError):
            continue
        refreshed.id = pending_message.id
        refreshed.type = pending_message.type
        refreshed_by_id[pending_message.id] = refreshed
    if not refreshed_by_id:
        return messages
    return [refreshed_by_id.get(message.id, message).model_copy(deep=True) if isinstance(message.id, int) and not isinstance(message.id, bool) else message.model_copy(deep=True) for message in messages]


def _build_confirmed_wait_checkpoint(
    checkpoint: dict[str, Any] | None,
    *,
    pending_tool_results: dict[str, Message],
    decision_message_id: int,
    decision_raw_message: str,
) -> dict[str, Any]:
    """更新等待检查点中的工具回执并加入本次确认原文。"""
    checkpoint = dict(checkpoint or {})
    checkpoint_messages = [InternalMessage.model_validate(item) for item in checkpoint.get("messages", [])]
    checkpoint_messages = (
        _refresh_confirmed_frozen_tool_results(
            checkpoint_messages,
            pending_tool_results,
        )
        or []
    )
    if not any(message.id == decision_message_id for message in checkpoint_messages):
        checkpoint_messages.append(
            InternalMessage(
                id=decision_message_id,
                role=MessageRole.USER,
                content=decision_raw_message,
                type=MessageType.AUDIT_DECISION,
            )
        )
    checkpoint["messages"] = [message.model_dump(mode="json", exclude_none=True) for message in checkpoint_messages]
    checkpoint["turn_messages"] = []
    return checkpoint


async def _execute_confirmed_tools(db, work: SessionReplyWorkItem, worker_id: str = "") -> dict[str, Any]:
    """校验并执行已确认工具，同时完整关闭审计执行整轮。"""
    audit_record_id = int(work.source_id)
    claim_token = str((work.execution_state or {}).get("audit_claim_token") or "")
    record = await audit_crud.get_record(db, audit_record_id)
    details = await audit_crud.list_tool_details(db, audit_record_id)
    execution_state = work.execution_state or {}
    decision_message_id = execution_state.get("decision_message_id")
    decision_raw_message = getattr(record, "decision_raw_message", None)
    source_message = await db.get(Message, record.source_assistant_message_id) if record is not None else None
    source_tool_calls: list[InternalToolCall] = []
    source_valid = bool(
        record
        and claim_token
        and record.status == AuditRecordStatus.EXECUTING
        and record.execution_claim_token == claim_token
        and source_message
        and source_message.uid == work.uid
        and source_message.session_id == work.session_id
        and source_message.role == MessageRole.ASSISTANT
        and source_message.type == MessageType.TOOL_CALL
        and isinstance(decision_message_id, int)
        and not isinstance(decision_message_id, bool)
        and decision_message_id > 0
        and getattr(record, "decision_message_id", None) == decision_message_id
        and isinstance(decision_raw_message, str)
        and decision_raw_message.strip()
    )
    if source_valid:
        try:
            source_internal = InternalMessage.model_validate(json.loads(source_message.content or "{}"))
            complete_source_tool_calls = list(source_internal.tool_calls or [])
            source_call_ids = [tool_call.id for tool_call in complete_source_tool_calls]
            detail_call_ids = [detail.original_tool_call_id for detail in details]
            if len(source_call_ids) != len(set(source_call_ids)) or len(detail_call_ids) != len(set(detail_call_ids)) or not all(detail_call_id in source_call_ids for detail_call_id in detail_call_ids):
                source_valid = False
            else:
                source_tool_calls_by_id = {tool_call.id: tool_call for tool_call in complete_source_tool_calls}
                source_tool_calls = [source_tool_calls_by_id[detail_call_id] for detail_call_id in detail_call_ids]
                source_internal = source_internal.model_copy(
                    deep=True,
                    update={"tool_calls": source_tool_calls, "type": source_message.type},
                )
                source_valid = verify_persisted_tool_round(
                    expected_round_sha256=record.round_arguments_hash,
                    expected_tool_calls=[
                        {
                            "original_tool_call_id": detail.original_tool_call_id,
                            "turn_index": detail.turn_index,
                            "tool_name": detail.tool_name,
                            "arguments_hash": detail.arguments_hash,
                        }
                        for detail in details
                    ],
                    tool_calls=[{"id": item.id, "name": item.name, "arguments": item.arguments} for item in source_tool_calls],
                    uid=work.uid,
                    session_id=work.session_id,
                    working_directory=record.working_directory,
                )
        except Exception:
            source_valid = False

    profile = await profile_crud.get_with_relations(db, work.profile_id)
    if profile is None or profile.uid != work.uid:
        source_valid = False

    if not source_valid:
        return await _source_invalid_confirmed_tool_response(
            db,
            work=work,
            audit_record_id=audit_record_id,
            record=record,
            claim_token=claim_token,
            profile=profile,
        )

    actor_username = execution_state.get("actor_username") or getattr(record, "decided_by", None) or record.operator_username
    frozen_context_messages = load_frozen_context_messages(await session_reply_work_item_crud.get_frozen_context(db, work))
    cfg = await validate_profile_and_cfg(db, profile)
    tool_workflow = await resolve_work_tool_workflow(db, work)
    allow_background_submission = tool_workflow != TOOL_WORKFLOW_BACKGROUND_PROACTIVE
    session = await session_crud.get_by_session_id(db, work.session_id)
    confirmed_tool_context_window_k = _resolve_confirmed_tool_context_window_k(session)
    confirmed_tool_model_id, confirmed_tool_protocol = _resolve_confirmed_tool_model_scope(session)
    files_changed = _confirmed_file_snapshots_changed(details, working_directory=record.working_directory)
    pending_tool_results = await get_pending_tool_results(
        db,
        uid=work.uid,
        session_id=work.session_id,
        source_assistant_message_id=source_message.id,
        before_message_id=decision_message_id,
        tool_call_ids=[tool_call.id for tool_call in source_tool_calls],
        audit_record_id=audit_record_id,
    )
    if pending_tool_results is None:
        return await _source_invalid_confirmed_tool_response(
            db,
            work=work,
            audit_record_id=audit_record_id,
            record=record,
            claim_token=claim_token,
            profile=profile,
        )

    async def _commit_and_notify_confirmation_tool_results(notify_audit_record_id: int) -> None:
        """提交工具回执变更后发布确认结果更新。"""
        await db.commit()
        await notify_confirmation_tool_results(db, audit_record_id=notify_audit_record_id)

    reaudit_round = None
    if files_changed and is_audit_configured(cfg):
        prepared_action_requests: dict[str, Any] = {}
        for detail in details:
            if detail.decision_source == "system_rule":
                prepared_action_requests[detail.original_tool_call_id] = detail.action_request
        reaudit_round = await prepare_tool_round(
            db,
            cfg=cfg,
            tool_calls=source_tool_calls,
            source_assistant_message_id=source_message.id,
            uid=work.uid,
            operator_username=record.operator_username,
            actor_uid=execution_state.get("actor_uid"),
            prepared_action_requests=prepared_action_requests,
            session_id=work.session_id,
            source=record.source,
            language=get_current_locale(),
            execution_scope=record.execution_scope,
            working_directory=record.working_directory,
        )
    if reaudit_round is not None:
        await audit_crud.cancel_execution_for_file_reaudit(
            db,
            audit_record_id=audit_record_id,
            claim_token=claim_token,
            error_reason="命令直接引用的文件已变化，原确认失效",
        )
        await update_confirmation_message_status(db, audit_record_id=audit_record_id)
        if not reaudit_round.may_execute:
            messages = [source_internal]
            turn_messages = [source_internal]
            reaudit_results_by_call_id: dict[str, InternalMessage] = {}
            for tool_result in reaudit_round.tool_results:
                tool_call_id = tool_result.tool_call_id
                if tool_result.role != MessageRole.TOOL or not isinstance(tool_call_id, str) or tool_call_id in reaudit_results_by_call_id:
                    raise RuntimeError(t(ERR_AUDIT_EXECUTION_CLAIM_FAILED))
                reaudit_results_by_call_id[tool_call_id] = tool_result
            if set(reaudit_results_by_call_id) != {tool_call.id for tool_call in source_tool_calls}:
                raise RuntimeError(t(ERR_AUDIT_EXECUTION_CLAIM_FAILED))
            for original_call in source_tool_calls:
                tool_result = reaudit_results_by_call_id[original_call.id]
                sanitized_content = await replace_pending_tool_result(
                    db,
                    pending_message=pending_tool_results[original_call.id],
                    original_tool_call_id=original_call.id,
                    content=tool_result.content,
                    audit_record_id=reaudit_round.audit_record_id,
                )
                stored_tool_result = tool_result.model_copy(deep=True)
                stored_tool_result.content = sanitized_content
                stored_tool_result.id = pending_tool_results[original_call.id].id
                stored_tool_result.type = MessageType.TOOL_RESULT
                messages.append(stored_tool_result)
                turn_messages.append(stored_tool_result)
            await persist_session_todo_snapshot_on_tool_results(
                db,
                uid=work.uid,
                session_id=work.session_id,
                tool_results=[message for message in turn_messages if message.role == MessageRole.TOOL],
            )
            if frozen_context_messages is not None:
                frozen_context_messages = _refresh_confirmed_frozen_tool_results(
                    frozen_context_messages,
                    pending_tool_results,
                )
                await ensure_session_reply_work_claim(db)
                frozen_context_message_ids = await session_reply_work_item_crud.save_frozen_context(
                    db,
                    work.id,
                    serialize_frozen_context_messages(frozen_context_messages),
                )
                refreshed_state = {
                    **(work.execution_state or {}),
                    "frozen_context_message_ids": frozen_context_message_ids,
                }
                work.execution_state = refreshed_state
                db.add(work)
                await db.flush()
                checkpoint = await session_reply_work_item_crud.get_checkpoint(db, work.id)
                if isinstance(checkpoint, dict) and isinstance(checkpoint.get("messages"), list):
                    checkpoint_messages = [InternalMessage.model_validate(item) for item in checkpoint["messages"]]
                    checkpoint_messages = (
                        _refresh_confirmed_frozen_tool_results(
                            checkpoint_messages,
                            pending_tool_results,
                        )
                        or checkpoint_messages
                    )
                    new_checkpoint = {
                        **checkpoint,
                        "messages": [message.model_dump(mode="json", exclude_none=True) for message in checkpoint_messages],
                    }
                    await session_reply_work_item_crud.save_checkpoint(db, work.id, new_checkpoint)
            if reaudit_round.confirmation_payload is not None:
                confirmation_content = json.dumps(reaudit_round.confirmation_payload, ensure_ascii=False)
                await persist_pending_confirmation_bundle(
                    db,
                    audit_record_id=reaudit_round.audit_record_id,
                    uid=work.uid,
                    session_id=work.session_id,
                    profile_id=profile.id,
                    tool_results=[],
                    confirmation_payload=reaudit_round.confirmation_payload,
                    dedupe_key=_result_message_dedupe_key(work),
                )
                status_updated = await update_confirmation_message_status(db, audit_record_id=reaudit_round.audit_record_id)
                if status_updated is False:
                    await _commit_and_notify_confirmation_tool_results(reaudit_round.audit_record_id)
                turn_messages.append(InternalMessage(role=MessageRole.ASSISTANT, content=confirmation_content))
                return {
                    "content": confirmation_content,
                    "history": dump_background_proactive_history(turn_messages),
                    "files": [],
                }
            ai_msg, final_messages, files, llm_request_metadata = await _generate_auxiliary_reply_with_request_metadata(
                db,
                work=work,
                request_purpose=ProviderUsageType.CONFIRMED_AUXILIARY,
                uid=work.uid,
                session_id=work.session_id,
                profile=profile,
                call_context="confirmed_tool_file_reaudit_blocked",
                allow_tools=False,
                reply_source="confirmed_tool_execution",
                final_message_dedupe_key=_result_message_dedupe_key(work),
            )
            content = parse_assistant_files_content(ai_msg.content)
            response = {
                "content": content,
                "history": dump_background_proactive_history([*turn_messages, *final_messages]),
                "files": files,
            }
            if llm_request_metadata is not None:
                response["llm_request_metadata"] = llm_request_metadata
            return response
        record, claim_token = await audit_crud.claim_passed_for_execution(
            db,
            audit_record_id=reaudit_round.audit_record_id,
        )
        if record is None or claim_token is None:
            raise RuntimeError(t(ERR_AUDIT_EXECUTION_CLAIM_FAILED))
        audit_record_id = reaudit_round.audit_record_id
        await _persist_confirmed_work_audit_execution_binding(
            db,
            work=work,
            worker_id=worker_id,
            audit_record_id=audit_record_id,
            claim_token=claim_token,
        )
        details = await audit_crud.list_tool_details(db, audit_record_id)

    _tools, allowed_knowledge_base_ids = await get_tools_for_profile(
        db,
        profile,
        allow_background=allow_background_submission,
        tool_workflow=tool_workflow,
        actor_uid=execution_state.get("actor_uid"),
    )
    detail_by_original_id = {detail.original_tool_call_id: detail for detail in details}
    confirmed_calls = [InternalToolCall(id=f"call_{uuid.uuid4().hex}", name=item.name, arguments=dict(item.arguments or {})) for item in source_tool_calls]
    confirmed_message = InternalMessage(role=MessageRole.ASSISTANT, tool_calls=confirmed_calls)
    messages = [confirmed_message]
    turn_messages = [confirmed_message]
    replacement_state = _ConfirmedToolResultReplacementState(
        db=db,
        work=work,
        pending_tool_results=pending_tool_results,
        audit_record_id=audit_record_id,
        messages=messages,
        turn_messages=turn_messages,
    )

    executions_by_original_call_id = {}
    for original_call, confirmed_call in zip(source_tool_calls, confirmed_calls, strict=True):
        detail = detail_by_original_id[original_call.id]
        execution = await audit_crud.create_execution_attempt(
            db,
            audit_record_id=audit_record_id,
            audit_tool_detail_id=detail.id,
            claim_token=claim_token,
            execution_node=socket.gethostname(),
            new_tool_call_id=confirmed_call.id,
        )
        if execution is None:
            break
        executions_by_original_call_id[original_call.id] = execution

    precheck_errors = prevalidate_tool_round_protocol(confirmed_calls, cfg)
    if not precheck_errors:
        precheck_errors = prevalidate_tool_round(
            confirmed_calls,
            cfg,
            allow_background_submission=allow_background_submission,
            tool_schemas=_tools,
            execution_scope=record.execution_scope,
            tool_workflow=tool_workflow,
        )
    if not precheck_errors:
        precheck_errors = await _prevalidate_system_actions(
            db,
            details=details,
            source_tool_calls=source_tool_calls,
            confirmed_calls=confirmed_calls,
            uid=work.uid,
            actor_uid=execution_state.get("actor_uid"),
        )
    all_attempts_created = len(executions_by_original_call_id) == len(source_tool_calls)
    all_succeeded = all_attempts_created and not precheck_errors
    execution_round_status = None
    if not all_succeeded:
        cancellation_error = t(ERR_TOOL_ROUND_PRECHECK_FAILED) if precheck_errors else t(ERR_AUDIT_EXECUTION_CLAIM_FAILED)
        for execution in executions_by_original_call_id.values():
            await audit_crud.finish_execution_attempt(
                db,
                execution_record_id=execution.id,
                status=AuditExecutionStatus.CANCELLED,
                error=cancellation_error,
            )
        for original_call, confirmed_call in zip(source_tool_calls, confirmed_calls, strict=True):
            error_content = precheck_errors.get(confirmed_call.id)
            if error_content is None:
                error_content = json.dumps(
                    {
                        "status": "failed",
                        "tool_name": confirmed_call.name,
                        "error": t(ERR_TOOL_ROUND_PRECHECK_FAILED) if precheck_errors else t(ERR_AUDIT_EXECUTION_CLAIM_FAILED),
                    },
                    ensure_ascii=False,
                )
            await _append_confirmed_tool_result(
                replacement_state,
                original_call.id,
                InternalMessage(
                    role=MessageRole.TOOL,
                    tool_call_id=confirmed_call.id,
                    content=error_content,
                ),
            )
        if precheck_errors or not all_attempts_created:
            round_closed = await audit_crud.finish_execution_round(
                db,
                audit_record_id=audit_record_id,
                claim_token=claim_token,
                status=AuditRecordStatus.FAILED,
                error_reason=cancellation_error,
            )
            if not round_closed:
                raise RuntimeError(t(ERR_AUDIT_EXECUTION_CLAIM_FAILED))
            execution_round_status = AuditRecordStatus.FAILED
    else:
        execution_ids_by_original_call_id = {original_call_id: execution.id for original_call_id, execution in executions_by_original_call_id.items()}
        started_call_ids: set[str] = set()
        try:
            for original_call, confirmed_call in zip(source_tool_calls, confirmed_calls, strict=True):
                detail = detail_by_original_id[original_call.id]
                execution = executions_by_original_call_id[original_call.id]
                await ensure_session_reply_work_claim(db, commit=True)
                started_call_ids.add(original_call.id)
                tool_result = await process_single_tool(
                    confirmed_call,
                    db,
                    profile,
                    cfg,
                    messages,
                    actor_username,
                    work.session_id,
                    detail.turn_index,
                    work.uid,
                    allowed_knowledge_base_ids=allowed_knowledge_base_ids,
                    context_window_k=confirmed_tool_context_window_k,
                    allow_background_submission=allow_background_submission,
                    model_id=confirmed_tool_model_id,
                    protocol=confirmed_tool_protocol,
                    execution_scope=record.execution_scope,
                    tool_schemas=_tools,
                    tool_workflow=tool_workflow,
                    actor_uid=execution_state.get("actor_uid"),
                )
                await _append_confirmed_tool_result(replacement_state, original_call.id, tool_result)
                terminal_session_id = get_handed_off_terminal_session_id(tool_result.content) if confirmed_call.name == SHELL_TOOL_NAME else None
                if get_queued_background_task_id(tool_result.content) is None and terminal_session_id is None:
                    execution_status = AuditExecutionStatus(get_tool_execution_status(tool_result))
                    succeeded = execution_status == AuditExecutionStatus.SUCCEEDED
                    all_succeeded = all_succeeded and succeeded
                    result_summary = serialize_execution_summary(
                        tool_result.content,
                        max_chars=1000,
                    )
                    await audit_crud.finish_execution_attempt(
                        db,
                        execution_record_id=execution.id,
                        status=execution_status,
                        result_summary=result_summary,
                        error=None if succeeded else result_summary,
                    )
        except asyncio.CancelledError:
            await db.rollback()
            cancelled_call_ids = set(execution_ids_by_original_call_id) - started_call_ids
            cancellation_reason = t(MSG_AUDIT_STATUS_CANCELLED)
            for original_call_id in cancelled_call_ids:
                await audit_crud.cancel_execution_attempt(
                    db,
                    audit_record_id=audit_record_id,
                    execution_record_id=execution_ids_by_original_call_id[original_call_id],
                    claim_token=claim_token,
                    error_reason=cancellation_reason,
                    commit=False,
                )
            if cancelled_call_ids:
                await _update_confirmation_tool_results(
                    db,
                    audit_record_id=audit_record_id,
                    before_message_id=None,
                    status=AuditRecordStatus.CANCELLED,
                    confirmation_status=AuditRecordStatus.CANCELLED.value,
                    feedback=cancellation_reason,
                    expected_statuses=(AuditRecordStatus.PENDING, AuditRecordStatus.EXECUTING),
                    selected_tool_call_ids=cancelled_call_ids,
                )
            await db.commit()
            raise

    if execution_round_status is None:
        execution_round_status = await audit_crud.finish_execution_round_if_complete(
            db,
            audit_record_id=audit_record_id,
            claim_token=claim_token,
        )
    if execution_round_status is not None:
        status_updated = await update_confirmation_message_status(db, audit_record_id=audit_record_id)
        if replacement_state.replaced_tool_results and status_updated is False:
            await _commit_and_notify_confirmation_tool_results(audit_record_id)
    elif replacement_state.replaced_tool_results:
        await _commit_and_notify_confirmation_tool_results(audit_record_id)

    await persist_session_todo_snapshot_on_tool_results(
        db,
        uid=work.uid,
        session_id=work.session_id,
        tool_results=[message for message in replacement_state.turn_messages if message.role == MessageRole.TOOL],
    )
    wait_response = await build_terminal_wait_response(
        db,
        uid=work.uid,
        session_id=work.session_id,
        profile_id=work.profile_id,
        tool_calls=confirmed_calls,
        tool_results=[message for message in replacement_state.turn_messages if message.role == MessageRole.TOOL],
    )
    if wait_response is not None:
        checkpoint = await session_reply_work_item_crud.get_checkpoint(db, work.id)
        checkpoint = _build_confirmed_wait_checkpoint(
            checkpoint,
            pending_tool_results=pending_tool_results,
            decision_message_id=decision_message_id,
            decision_raw_message=decision_raw_message,
        )
        await _save_interactive_work_execution_checkpoint(
            db,
            checkpoint,
            work=work,
            worker_id=worker_id,
        )
        return wait_response

    guidance_prompt = (work.execution_state or {}).get("guidance_prompt")
    frozen_context_messages = _refresh_confirmed_frozen_tool_results(
        frozen_context_messages,
        pending_tool_results,
    )
    initial_message = InternalMessage(
        id=decision_message_id,
        role=MessageRole.USER,
        content=decision_raw_message,
        type=MessageType.AUDIT_DECISION,
        guidance_prompt=guidance_prompt if isinstance(guidance_prompt, str) else None,
    )
    interactive_response = await _dispatch_interactive_work(
        db,
        work=work,
        worker_id=worker_id,
        message=decision_raw_message,
        initial_message=initial_message,
        history_before_id=decision_message_id,
        frozen_user_message_ids=[decision_message_id],
        attachments=None,
        allow_additional_user_messages=record.execution_scope == END_SESSION_SCOPE_FOREGROUND and frozen_context_messages is None,
        execution_resume_state=None,
        execution_scope=record.execution_scope,
        frozen_context_messages=frozen_context_messages,
    )
    if interactive_response.get("status") == "waiting_external_work" or interactive_response.get("skip_reply") is True:
        return interactive_response
    content = parse_assistant_files_content(_response_content(interactive_response))
    history = interactive_response.get("history", [])
    files = interactive_response.get("files") or []
    response = {
        "content": content,
        "history": history if isinstance(history, list) else [],
        "files": files if isinstance(files, list) else [],
    }
    if interactive_response.get("llm_request_metadata") is not None:
        response["llm_request_metadata"] = interactive_response["llm_request_metadata"]
    response_id = interactive_response.get("response_id")
    if isinstance(response_id, str) and response_id:
        response["response_id"] = response_id
    return response
