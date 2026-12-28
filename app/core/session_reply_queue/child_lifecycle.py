"""
协调子代理轮次结束、待确认与晚到输入，清理本轮交互终端资源，并保存结果快照和看板阶段记录。
"""

import hashlib
import json
from copy import deepcopy

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.confirmation import build_confirmation_update_events, update_confirmation_message_status
from app.core.constants import (
    ERR_SUBAGENT_CONTEXT_INVALID,
    ERR_TERMINAL_PTY_CLOSED,
    GOAL_EXECUTION_PHASE_RUNNING,
    SHELL_TOOL_NAME,
    SUBAGENT_BOARD_TEXT_MAX_BYTES,
)
from app.core.crud.session.event import session_event_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud as reply_work_crud
from app.core.crud.session.subagent import subagent_crud
from app.core.crud.session.subagent_revision import bump_subagent_board_revisions
from app.core.crud.session.terminal_watch import terminal_watch_reply_crud
from app.core.crud.task.background import background_task_crud
from app.core.crud.terminal.session import terminal_session_crud
from app.core.exceptions import ParameterException
from app.core.i18n import t
from app.core.session_reply_queue.child_result import build_subagent_work_result, get_child_snapshot
from app.core.terminal.audit_lifecycle import cleanup_terminal_session
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.models.message import Message, MessageRole, MessageType
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus

__all__ = ["cleanup_child_terminals", "finish_child_work", "prepare_child_completion"]


async def _list_interactive_tool_call_ids(
    db: AsyncSession,
    *,
    works: list[SessionReplyWorkItem],
) -> list[str]:
    """分页读取轮次工作消息并汇总交互式终端调用标识。"""
    tool_call_ids: list[str] = []
    seen_tool_call_ids: set[str] = set()
    for work in works:
        page_after_id: int | None = None
        while True:
            page = await message_crud.get_history_forward_by_id(
                db,
                session_id=work.session_id,
                uid=work.uid,
                work_id=work.id,
                page_after_id=page_after_id,
                limit=200,
            )
            if not page:
                break

            scoped_messages = []
            for message in page:
                if message.uid != work.uid or message.session_id != work.session_id or message.profile_id != work.profile_id or message.work_id != work.id:
                    continue
                scoped_messages.append(message)

            for message in parse_db_messages_to_internal(scoped_messages):
                for tool_call in message.tool_calls or []:
                    if tool_call.name != SHELL_TOOL_NAME or tool_call.arguments.get("execution_mode") != "interactive":
                        continue
                    if tool_call.id in seen_tool_call_ids:
                        continue
                    seen_tool_call_ids.add(tool_call.id)
                    tool_call_ids.append(tool_call.id)

            last_id = page[-1].id
            if len(page) < 200 or last_id is None:
                break
            page_after_id = last_id

    return tool_call_ids


async def cleanup_child_terminals(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
    round_works: list[SessionReplyWorkItem],
    failure_reason: str,
) -> list[int]:
    """清理本轮工作创建的交互终端和观察结果，返回关联审计标识。"""
    interactive_tool_call_ids = await _list_interactive_tool_call_ids(db, works=round_works)
    if not interactive_tool_call_ids:
        return []

    origins = []
    for round_work in round_works:
        origins.append((round_work.id, round_work.dedupe_key))

    terminal_sessions = await terminal_session_crud.list_by_creator_works(
        db,
        uid=work.uid,
        session_id=work.session_id,
        profile_id=work.profile_id,
        origins=origins,
    )

    audit_record_ids: list[int] = []
    for terminal_session in terminal_sessions:
        if terminal_session.original_tool_call_id not in interactive_tool_call_ids:
            continue
        audit_record_id = await cleanup_terminal_session(
            db,
            terminal_session=terminal_session,
            failure_reason=failure_reason,
        )
        if audit_record_id is not None:
            audit_record_ids.append(audit_record_id)

    for round_work in round_works:
        pending_results = await background_task_crud.list_pending_terminal_watch_results(
            db,
            uid=work.uid,
            session_id=work.session_id,
            profile_id=work.profile_id,
            origin_work_id=round_work.id,
            origin_work_identity=round_work.dedupe_key,
        )
        for task in pending_results:
            await terminal_watch_reply_crud.consume_result(
                db,
                task,
                work_id=round_work.id,
                identity=round_work.dedupe_key,
            )
    return audit_record_ids


async def prepare_child_completion(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
    worker_id: str,
    result_message_id: int | None,
    skip_reply: bool,
) -> bool:
    """在轮次结束前核对晚到消息，并按需保存当前结果后重新排队。"""
    if work.subagent_id is None:
        return False

    subagent = await subagent_crud.get_scoped(
        db,
        subagent_id=work.subagent_id,
        uid=work.uid,
        session_id=work.session_id,
        profile_id=work.profile_id,
        lock=True,
        touch=False,
    )
    if subagent is None:
        raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)

    actual_work = await reply_work_crud.get(db, work.id)
    if actual_work is None:
        raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)
    await db.refresh(actual_work)
    if actual_work.uid != work.uid or actual_work.session_id != work.session_id or actual_work.profile_id != work.profile_id or actual_work.subagent_id != subagent.id:
        raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)
    if actual_work.status != SessionReplyWorkStatus.RUNNING or actual_work.locked_by != worker_id:
        return False

    execution_state = actual_work.execution_state if isinstance(actual_work.execution_state, dict) else {}
    round_row = await subagent_crud.get_round_for_work(db, actual_work)
    if round_row is None or round_row.subagent_id != subagent.id or round_row.current_work_id != actual_work.id or round_row.child_work_id != execution_state.get("child_work_id", actual_work.id) or subagent.active_child_work_id != round_row.child_work_id or round_row.result is not None:
        raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)

    result_message: Message | None = None
    if result_message_id is not None:
        result_message = await db.get(Message, result_message_id)
        if result_message is None:
            raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)
        if result_message.type == MessageType.AUDIT_CONFIRMATION:
            return False
        if result_message.uid != actual_work.uid or result_message.session_id != actual_work.session_id or result_message.profile_id != actual_work.profile_id or result_message.work_id != actual_work.id:
            raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)

    pending_messages = await subagent_crud.list_pending_messages(db, work=actual_work)
    if not pending_messages:
        return False

    checkpoint = await reply_work_crud.get_checkpoint(db, actual_work.id)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("messages"), list):
        raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)
    checkpoint = deepcopy(checkpoint)

    checkpoint_messages = checkpoint["messages"]
    if result_message is not None and result_message.role == MessageRole.ASSISTANT and result_message.type == MessageType.TEXT and not any(isinstance(message, dict) and message.get("id") == result_message.id for message in checkpoint_messages):
        parsed_messages = parse_db_messages_to_internal([result_message])
        if not parsed_messages:
            raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)
        checkpoint_messages.extend(message.model_dump(mode="json", exclude_none=True) for message in parsed_messages)

    checkpoint["current_turn"] = 0
    checkpoint["execution_phase"] = GOAL_EXECUTION_PHASE_RUNNING
    checkpoint["turn_messages"] = []
    checkpoint.pop("reply_skipped", None)
    checkpoint.pop("deferred_external_results", None)

    state = deepcopy(execution_state)
    state.pop("response", None)
    return await subagent_crud.requeue_for_messages(
        db,
        work=actual_work,
        worker_id=worker_id,
        execution_state=state,
        checkpoint=checkpoint,
        message_id=result_message_id,
    )


async def finish_child_work(db: AsyncSession, *, work: SessionReplyWorkItem) -> bool:
    """核对轮次完成状态，协调待确认标记、终端收尾与结果看板持久化。"""
    if work.subagent_id is None:
        return False

    subagent = await subagent_crud.get_scoped(
        db,
        subagent_id=work.subagent_id,
        uid=work.uid,
        session_id=work.session_id,
        profile_id=work.profile_id,
        lock=True,
        touch=False,
    )
    if subagent is None:
        raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)

    actual_work = await reply_work_crud.get(db, work.id)
    if actual_work is None:
        raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)
    await db.refresh(actual_work)
    if actual_work.uid != work.uid or actual_work.session_id != work.session_id or actual_work.profile_id != work.profile_id or actual_work.subagent_id != subagent.id:
        raise ParameterException(ERR_SUBAGENT_CONTEXT_INVALID)

    round_row = await subagent_crud.get_round_for_work(db, actual_work)
    execution_state = actual_work.execution_state if isinstance(actual_work.execution_state, dict) else {}
    if round_row is None or round_row.subagent_id != subagent.id or round_row.current_work_id != actual_work.id or round_row.child_work_id != execution_state.get("child_work_id", actual_work.id) or round_row.result is not None:
        return False

    snapshot = await get_child_snapshot(db, subagent=subagent, round_row=round_row)
    if snapshot.get("status") == "waiting_confirmation" and not round_row.waiting_confirmation:
        round_row.waiting_confirmation = True
        db.add(round_row)
        await db.flush()
        await bump_subagent_board_revisions(db, [actual_work.session_id])
        return False
    if snapshot.get("completed") is not True:
        return False

    round_works = await subagent_crud.list_round_work_items(
        db,
        subagent_id=subagent.id,
        child_work_id=round_row.child_work_id,
        uid=actual_work.uid,
        session_id=actual_work.session_id,
        profile_id=actual_work.profile_id,
    )
    terminal_audit_ids = await cleanup_child_terminals(
        db,
        work=actual_work,
        round_works=round_works,
        failure_reason=snapshot.get("error") or t(ERR_TERMINAL_PTY_CLOSED),
    )
    for audit_record_id in dict.fromkeys(terminal_audit_ids):
        await update_confirmation_message_status(db, audit_record_id=audit_record_id, commit=False)
        events = await build_confirmation_update_events(db, audit_record_id=audit_record_id)
        for event in events:
            await session_event_crud.publish(
                db,
                dedupe_key=hashlib.sha256(event["event_id"].encode("utf-8")).hexdigest(),
                uid=actual_work.uid,
                session_id=actual_work.session_id,
                event=event,
                commit=False,
            )

    round_row.result = deepcopy(snapshot)
    child_result = build_subagent_work_result(subagent.id, snapshot)
    board_content = child_result.get("content") or child_result.get("reason") or ""
    needs_attachment_hint = not board_content and bool(child_result.get("files"))
    if needs_attachment_hint or not isinstance(board_content, str) or len(board_content.encode("utf-8")) > SUBAGENT_BOARD_TEXT_MAX_BYTES:
        board_content = json.dumps({"full_result_operation": "query_result"}, ensure_ascii=False)
    await subagent_crud.create_board_post(
        db,
        uid=actual_work.uid,
        session_id=actual_work.session_id,
        profile_id=actual_work.profile_id,
        subagent_id=subagent.id,
        child_work_id=round_row.child_work_id,
        stage=child_result["status"],
        content=board_content,
    )
    round_row.waiting_confirmation = False
    if subagent.active_child_work_id == round_row.child_work_id:
        subagent.active_child_work_id = None
    db.add(round_row)
    db.add(subagent)
    await db.flush()
    return True
