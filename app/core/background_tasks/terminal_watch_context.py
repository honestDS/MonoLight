"""
负责终端观察任务的来源上下文恢复、创建目的提取和冻结上下文继承。
"""

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import SHELL_TOOL_NAME
from app.core.crud.audit.audit import audit_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.utils.dispatcher.frozen_context import capture_frozen_context_messages, serialize_frozen_context_messages
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.models.background_task import BackgroundTask, BackgroundTaskReplyMode
from app.models.message import InternalMessage, MessageRole, MessageType
from app.models.session_reply_work_item import SessionReplyWorkItem
from app.models.terminal_session import TerminalSession


def _serialize_terminal_request_message(message: InternalMessage) -> dict[str, Any]:
    # 提取用户请求的身份、角色、正文和附件，生成快照。
    serialized = message.model_dump(mode="json", exclude_none=True)
    return {key: serialized[key] for key in ("id", "role", "content", "attachments") if key in serialized}


async def _find_terminal_creator_shell_tool_call(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    uid: str,
    session_id: str,
    profile_id: int,
    candidate_message_ids: list[Any],
) -> InternalMessage | None:
    # 从候选消息中核对并定位创建终端的 Shell 调用消息。
    for message_id in candidate_message_ids:
        if not isinstance(message_id, int) or isinstance(message_id, bool) or message_id <= 0:
            continue
        message = await message_crud.get(db, message_id)
        if message is None or message.uid != uid or message.session_id != session_id or message.profile_id != profile_id or message.role != MessageRole.ASSISTANT or message.type != MessageType.TOOL_CALL:
            continue
        parsed_messages = parse_db_messages_to_internal([message])
        if not parsed_messages:
            continue
        parsed_message = parsed_messages[0]
        if not isinstance(parsed_message.id, int) or isinstance(parsed_message.id, bool) or parsed_message.id <= 0 or parsed_message.role != MessageRole.ASSISTANT or parsed_message.type != MessageType.TOOL_CALL:
            continue
        for tool_call in parsed_message.tool_calls or []:
            if tool_call.id == terminal_session.original_tool_call_id and tool_call.name == SHELL_TOOL_NAME:
                return parsed_message
    return None


async def _find_audited_terminal_creator_shell_tool_call(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    uid: str,
    session_id: str,
    profile_id: int,
) -> InternalMessage | None:
    # 沿终端关联的审计记录定位创建终端的 Shell 调用消息。
    audit_record_id = terminal_session.audit_record_id
    if not isinstance(audit_record_id, int) or isinstance(audit_record_id, bool) or audit_record_id <= 0:
        return None
    audit_record = await audit_crud.get_record(db, audit_record_id)
    if audit_record is None or audit_record.uid != uid or audit_record.session_id != session_id:
        return None
    return await _find_terminal_creator_shell_tool_call(
        db,
        terminal_session=terminal_session,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        candidate_message_ids=[audit_record.source_assistant_message_id],
    )


async def _find_terminal_request_context_before(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    before_message_id: int,
) -> dict[str, Any] | None:
    # 从指定消息之前的同范围历史中读取用户请求快照。
    history = await message_crud.get_history_backward_by_id(
        db,
        session_id=session_id,
        uid=uid,
        before_id=before_message_id,
        limit=200,
    )
    for message in history:
        if not isinstance(message.id, int) or isinstance(message.id, bool) or message.id >= before_message_id:
            continue
        if message.uid != uid or message.session_id != session_id or message.profile_id != profile_id:
            continue
        if message.role != MessageRole.USER or message.type != MessageType.TEXT:
            continue
        parsed_messages = parse_db_messages_to_internal([message])
        if not parsed_messages or parsed_messages[0].role != MessageRole.USER:
            return None
        return _serialize_terminal_request_message(parsed_messages[0])
    return None


async def _build_terminal_creator_background(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    uid: str,
    session_id: str,
    profile_id: int,
    origin_work: SessionReplyWorkItem | None,
    origin_state: dict[str, Any],
    request_context: list[dict[str, Any]],
    frozen_context_messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], Any, list[dict[str, Any]]]:
    # 仅按终端创建工作的来源还原用户请求、创建目的和冻结上下文。
    if origin_work is None:
        return [], None, []
    is_independent_work = (await session_reply_work_item_crud.get_message_work_id(db, origin_work)) is not None
    audit_record_id = terminal_session.audit_record_id
    has_audit_source = isinstance(audit_record_id, int) and not isinstance(audit_record_id, bool) and audit_record_id > 0
    tool_call_message = None
    if has_audit_source:
        tool_call_message = await _find_audited_terminal_creator_shell_tool_call(
            db,
            terminal_session=terminal_session,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
        )
    if not has_audit_source:
        tool_call_message_ids = origin_state.get("tool_call_message_ids")
        tool_call_message_ids = tool_call_message_ids if isinstance(tool_call_message_ids, list) else []
        tool_call_message = await _find_terminal_creator_shell_tool_call(
            db,
            terminal_session=terminal_session,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            candidate_message_ids=tool_call_message_ids,
        )
    purpose = tool_call_message.content if tool_call_message is not None else None
    if is_independent_work:
        return request_context, purpose, frozen_context_messages
    source_message_id = tool_call_message.id if tool_call_message is not None else None
    if not request_context and isinstance(source_message_id, int) and not isinstance(source_message_id, bool) and source_message_id > 0:
        preceding_request = await _find_terminal_request_context_before(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            before_message_id=source_message_id,
        )
        request_context.extend([preceding_request] if preceding_request is not None else [])
    input_message_ids = [message.get("id") for message in request_context if isinstance(message, dict) and isinstance(message.get("id"), int) and not isinstance(message.get("id"), bool) and message.get("id") > 0]
    context_upper_message_id = source_message_id if isinstance(source_message_id, int) and not isinstance(source_message_id, bool) and source_message_id > 0 else max(input_message_ids, default=None)
    if not frozen_context_messages and context_upper_message_id is not None:
        frozen_context_messages = await capture_frozen_context_messages(
            db,
            session_id=session_id,
            uid=uid,
            before_id=context_upper_message_id + 1,
        )
    return request_context, purpose, frozen_context_messages


async def _load_terminal_watch_origin_context(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    origin_work_id: int | None,
    origin_work_identity: str | None,
) -> tuple[SessionReplyWorkItem | None, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    # 校验原工作身份与范围，并读取来源状态、用户请求和冻结上下文。
    if not isinstance(origin_work_id, int) or isinstance(origin_work_id, bool) or origin_work_id <= 0:
        return None, {}, [], []
    if not isinstance(origin_work_identity, str) or not origin_work_identity.strip():
        return None, {}, [], []
    candidate_work = await session_reply_work_item_crud.get(db, origin_work_id)
    if candidate_work is None:
        return None, {}, [], []
    if candidate_work.uid != uid or candidate_work.session_id != session_id or candidate_work.profile_id != profile_id or candidate_work.dedupe_key != origin_work_identity:
        return None, {}, [], []

    origin_state = candidate_work.execution_state if isinstance(candidate_work.execution_state, dict) else {}
    origin_checkpoint = await session_reply_work_item_crud.get_checkpoint(db, candidate_work.id)
    has_checkpoint_messages = isinstance(origin_checkpoint, dict) and isinstance(origin_checkpoint.get("messages"), list) and bool(origin_checkpoint["messages"])
    frozen_context_messages: list[dict[str, Any]] = []
    if has_checkpoint_messages:
        frozen_context_messages = serialize_frozen_context_messages(origin_checkpoint["messages"])
    if not has_checkpoint_messages and isinstance(origin_state.get("frozen_context_message_ids"), list):
        frozen_context_messages = serialize_frozen_context_messages(await session_reply_work_item_crud.get_frozen_context(db, candidate_work))

    request_context: list[dict[str, Any]] = []
    for message_id in candidate_work.input_message_ids or []:
        if not isinstance(message_id, int) or isinstance(message_id, bool) or message_id <= 0:
            continue
        message = await message_crud.get(db, message_id)
        if message is None or message.uid != uid or message.session_id != session_id or message.profile_id != profile_id or message.role != MessageRole.USER or message.type != MessageType.TEXT:
            continue
        parsed_messages = parse_db_messages_to_internal([message])
        if parsed_messages and parsed_messages[0].role == MessageRole.USER:
            request_context.append(_serialize_terminal_request_message(parsed_messages[0]))
    return candidate_work, origin_state, request_context, frozen_context_messages


async def _build_terminal_watch_background(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    uid: str,
    session_id: str,
    profile_id: int,
    origin_work_id: int | None,
    origin_work_identity: str | None,
    creator_only: bool = False,
) -> tuple[list[dict[str, Any]], Any, list[dict[str, Any]]]:
    # 组合原工作与终端创建历史，构建观察任务的请求、目的及冻结上下文。
    origin_work, origin_state, request_context, frozen_context_messages = await _load_terminal_watch_origin_context(
        db,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        origin_work_id=origin_work_id,
        origin_work_identity=origin_work_identity,
    )

    if creator_only:
        return await _build_terminal_creator_background(
            db,
            terminal_session=terminal_session,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            origin_work=origin_work,
            origin_state=origin_state,
            request_context=request_context,
            frozen_context_messages=frozen_context_messages,
        )

    history = await message_crud.get_history_backward_by_id(
        db,
        session_id=session_id,
        uid=uid,
        limit=200,
    )
    parsed_history = parse_db_messages_to_internal(history)
    tool_call_message = next(
        (message for message in parsed_history if message.role == MessageRole.ASSISTANT and message.tool_calls and any(tool_call.id == terminal_session.original_tool_call_id for tool_call in message.tool_calls)),
        None,
    )
    purpose = tool_call_message.content if tool_call_message is not None else None
    if not request_context and tool_call_message is not None and isinstance(tool_call_message.id, int) and not isinstance(tool_call_message.id, bool):
        preceding_user = max(
            (
                message
                for message in history
                if isinstance(message.id, int) and not isinstance(message.id, bool) and message.id < tool_call_message.id and message.uid == uid and message.session_id == session_id and message.profile_id == profile_id and message.role == MessageRole.USER and message.type == MessageType.TEXT
            ),
            key=lambda message: message.id,
            default=None,
        )
        if preceding_user is not None:
            parsed_messages = parse_db_messages_to_internal([preceding_user])
            if parsed_messages and parsed_messages[0].role == MessageRole.USER:
                request_context.append(_serialize_terminal_request_message(parsed_messages[0]))
    if not frozen_context_messages:
        related_ids = [message.id for message in parsed_history if isinstance(message.id, int) and not isinstance(message.id, bool) and (message is tool_call_message or (message.role == MessageRole.TOOL and message.tool_call_id == terminal_session.original_tool_call_id))]
        if not related_ids:
            related_ids = [message.get("id") for message in request_context if isinstance(message, dict) and isinstance(message.get("id"), int) and not isinstance(message.get("id"), bool)]
        if related_ids:
            frozen_context_messages = await capture_frozen_context_messages(
                db,
                session_id=session_id,
                uid=uid,
                before_id=max(related_ids) + 1,
            )
    return request_context, purpose, frozen_context_messages


def _inherit_terminal_watch_background(extra: Any) -> tuple[list[dict[str, Any]], Any, list[dict[str, Any]]]:
    # 从前一观察任务继承用户请求、目的和冻结上下文副本。
    source = extra if isinstance(extra, dict) else {}
    request_context = source.get("request_context")
    frozen_context_messages = source.get("frozen_context_messages")
    return (
        list(request_context) if isinstance(request_context, list) else [],
        source.get("purpose"),
        serialize_frozen_context_messages(frozen_context_messages),
    )


async def _build_terminal_completion_extra(
    db: AsyncSession,
    *,
    terminal_session: TerminalSession,
    history: list[BackgroundTask],
) -> dict[str, Any]:
    # 为终端结束结果继承历史观察上下文，缺少历史时从创建工作还原来源。
    terminal_session_id = terminal_session.terminal_session_id
    inherited_request_context, inherited_purpose, inherited_frozen_context = _inherit_terminal_watch_background(history[-1].extra if history else None)
    extra: dict[str, Any] = {
        "source": "terminal_auto_watch",
        "auto_terminal_watch": True,
        "reply_mode": BackgroundTaskReplyMode.RESUME_AGENT.value,
        "terminal_session_id": terminal_session_id,
    }
    creator_work_id = terminal_session.creator_work_id
    creator_work_identity = terminal_session.creator_work_identity
    if not history and isinstance(creator_work_id, int) and not isinstance(creator_work_id, bool) and creator_work_id > 0 and isinstance(creator_work_identity, str) and creator_work_identity.strip():
        extra["origin_work_id"] = creator_work_id
        extra["origin_work_identity"] = creator_work_identity
        inherited_request_context, inherited_purpose, inherited_frozen_context = await _build_terminal_watch_background(
            db,
            terminal_session=terminal_session,
            uid=terminal_session.uid,
            session_id=terminal_session.session_id,
            profile_id=terminal_session.profile_id,
            origin_work_id=creator_work_id,
            origin_work_identity=creator_work_identity,
            creator_only=True,
        )
    extra["request_context"] = inherited_request_context
    extra["purpose"] = inherited_purpose
    if inherited_frozen_context:
        extra["frozen_context_messages"] = inherited_frozen_context
    return extra
