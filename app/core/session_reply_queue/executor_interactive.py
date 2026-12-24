import asyncio
import json
from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace
from typing import Any

from app.core.constants import (
    AGENT_WORK_TOOL_NAME,
    ERR_LLM_UNEXPECTED_ERROR,
    ERR_SESSION_REPLY_LEASE_LOST,
    ERR_SESSION_REPLY_LEASE_LOST_SAVING_CHECKPOINT,
    GOAL_EXECUTION_PHASE_RUNNING,
    SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY,
    SESSION_REPLY_STREAM_PUBLISHER_INFO_KEY,
)
from app.core.crud.profile.profile import profile_crud
from app.core.crud.session.external_work import external_work_crud
from app.core.crud.session.reply_stream_event import session_reply_stream_event_crud
from app.core.crud.session.reply_work_item import (
    ensure_session_reply_work_claim,
    session_reply_work_item_crud,
)
from app.core.crud.session.session import session_crud
from app.core.crud.session.subagent import subagent_crud
from app.core.dispatchers.dispatcher import ChatDispatcher
from app.core.dispatchers.interactive_helpers import collect_current_resume_message_ids
from app.core.i18n import t
from app.core.message_platforms.notifier import send_session_stream_event
from app.core.prompts import SUBAGENT_BOARD_REVIEW_INSTRUCTION_PROMPT, SUBAGENT_EXECUTION_GUIDANCE_PROMPT
from app.core.session_reply_queue.child_delivery import acknowledge_observed_child_results
from app.core.session_reply_queue.executor_common import (
    _metadata_with_work_order,
    _result_message_dedupe_key,
)
from app.core.session_reply_queue.executor_metadata import _persist_interactive_work_request_metadata
from app.core.session_reply_queue.manager import get_work_request_ids, session_reply_queue_manager
from app.core.session_reply_queue.manager_common import is_scheduled_task_work, resolve_work_tool_workflow
from app.core.session_reply_queue.stream_writer import SessionReplyStreamWriter
from app.core.utils.dispatcher.user_input_batch import UserInputBatch
from app.core.utils.llm_request_params import build_session_cache_key
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.core.utils.reply_activity import build_reply_activity, resolve_reply_event_phase
from app.core.utils.request_token_baseline import build_session_cache_metrics
from app.models.message import InternalMessage, MessageRole, MessageType
from app.models.provider_usage import ProviderUsageType
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkType
from app.providers.database import AsyncSessionLocal

__all__ = []


@dataclass
class _InteractiveWorkStreamEventState:
    work: SessionReplyWorkItem
    worker_id: str
    next_sequence: int
    dequeued_request_ids: set[str]
    turn_end_content_by_response_id: dict[str, str]
    tool_names_by_response_id: dict[str, list[str]]
    work_id: int | None = None
    uid: str | None = None
    session_id: str | None = None
    work_sequence_no: int | None = None
    update_session_context: bool = True
    session_token_totals: dict[str, Any] = field(default_factory=dict)
    is_scheduled_task_work: bool = False
    writer: SessionReplyStreamWriter | None = None

    def __post_init__(self) -> None:
        if self.work_id is not None and self.uid is not None and self.session_id is not None and self.work_sequence_no is not None:
            return
        work_id = self.work.id
        uid = self.work.uid
        session_id = self.work.session_id
        work_sequence_no = self.work.sequence_no
        if self.work_id is None:
            self.work_id = work_id
        if self.uid is None:
            self.uid = uid
        if self.session_id is None:
            self.session_id = session_id
        if self.work_sequence_no is None:
            self.work_sequence_no = work_sequence_no


async def _persist_interactive_work_stream_event_metadata(
    event_db,
    *,
    stream_state: _InteractiveWorkStreamEventState,
    persisted_event: dict[str, Any],
) -> dict[str, Any]:
    if persisted_event["type"] != "llm_request_metadata":
        return persisted_event
    persisted_event = _metadata_with_work_order(
        SimpleNamespace(
            id=stream_state.work_id,
            sequence_no=stream_state.work_sequence_no,
        ),
        {
            **persisted_event,
            **stream_state.session_token_totals,
        },
        event_sequence_no=stream_state.next_sequence,
        update_session_context=stream_state.update_session_context,
    )
    if not stream_state.update_session_context:
        persisted_event["type"] = "llm_request_metadata"
        persisted_event["session_id"] = stream_state.session_id
        return persisted_event
    await session_crud.update_llm_request_metadata(
        event_db,
        session_id=stream_state.session_id,
        uid=stream_state.uid,
        metadata=persisted_event,
        commit=False,
    )
    return persisted_event


async def _persist_interactive_work_stream_event(
    stream_state: _InteractiveWorkStreamEventState,
    event: dict[str, Any],
) -> dict[str, Any]:
    if stream_state.writer is not None:
        persisted_event = await stream_state.writer.publish(event)
        stream_state.next_sequence = stream_state.writer.next_sequence
        return persisted_event

    work_id = stream_state.work_id
    persisted_event = {
        **event,
        "session_id": stream_state.session_id,
        "work_id": work_id,
        "work_sequence_no": stream_state.work_sequence_no,
        "event_sequence_no": stream_state.next_sequence,
    }
    async with AsyncSessionLocal() as event_db:
        updated = await session_reply_work_item_crud.update_claimed(
            event_db,
            work_id=work_id,
            worker_id=stream_state.worker_id,
            values={},
            commit=False,
        )
        if not updated:
            await event_db.rollback()
            raise asyncio.CancelledError(t(ERR_SESSION_REPLY_LEASE_LOST))
        activity_phase = resolve_reply_event_phase(event.get("type"), event.get("phase"))
        if activity_phase is not None:
            activity_work = await session_reply_work_item_crud.get(event_db, work_id)
            persisted_event["reply_activity"] = build_reply_activity(
                phase=activity_phase,
                work_id=activity_work.id,
                work_sequence_no=activity_work.sequence_no,
                event_sequence_no=stream_state.next_sequence,
                updated_at=activity_work.updated_at,
            )
        persisted_event = await _persist_interactive_work_stream_event_metadata(
            event_db,
            stream_state=stream_state,
            persisted_event=persisted_event,
        )
        await session_reply_stream_event_crud.publish(
            event_db,
            work_id=work_id,
            sequence_no=stream_state.next_sequence,
            event=persisted_event,
            commit=False,
        )
        await event_db.commit()
    stream_state.next_sequence += 1
    return persisted_event


async def _publish_newly_dequeued_request_ids(
    stream_state: _InteractiveWorkStreamEventState,
) -> None:
    work_id = stream_state.work_id
    async with AsyncSessionLocal() as request_db:
        work_snapshot = await session_reply_work_item_crud.get(request_db, work_id)
        if work_snapshot is None:
            raise asyncio.CancelledError(t(ERR_SESSION_REPLY_LEASE_LOST))
        request_ids = [request_id for request_id in get_work_request_ids(work_snapshot) if request_id not in stream_state.dequeued_request_ids]
    if not request_ids:
        return
    await _persist_interactive_work_stream_event(
        stream_state,
        {
            "type": "input_dequeued",
            "session_id": stream_state.session_id,
            "work_id": work_id,
            "request_ids": request_ids,
        },
    )
    stream_state.dequeued_request_ids.update(request_ids)


async def _publish_interactive_work_stream_event(
    stream_state: _InteractiveWorkStreamEventState,
    event: dict[str, Any],
) -> None:
    if event.get("type") == "llm_request_metadata" and stream_state.is_scheduled_task_work:
        return
    if event.get("type") == "agent_loop_start":
        await _publish_newly_dequeued_request_ids(stream_state)
    persisted_event = await _persist_interactive_work_stream_event(stream_state, event)

    response_id = event.get("response_id")
    if event.get("type") == "response_retracted":
        stream_state.turn_end_content_by_response_id.pop(response_id, None)
        if event.get("reason") == "persistence_failed":
            return
        await send_session_stream_event(stream_state.uid, stream_state.session_id, persisted_event)
        return

    content = event.get("content")
    if event.get("type") == "turn_end" and isinstance(response_id, str) and response_id.strip() and isinstance(content, str) and content.strip():
        stream_state.turn_end_content_by_response_id[response_id] = content.strip()
    if event.get("type") == "turn_end":
        return

    if event.get("type") != "tool_start" or not isinstance(response_id, str) or not response_id.strip():
        return

    name = event.get("name")
    tool_names = stream_state.tool_names_by_response_id.setdefault(response_id, [])
    tool_names.append(name if isinstance(name, str) else "")
    tool_call_count = event.get("tool_call_count")
    if not isinstance(tool_call_count, int) or isinstance(tool_call_count, bool) or tool_call_count <= 0:
        tool_call_count = 1
    if len(tool_names) < tool_call_count:
        return

    stream_event = {
        **persisted_event,
        "tool_names": stream_state.tool_names_by_response_id.pop(response_id),
    }
    content = stream_state.turn_end_content_by_response_id.pop(response_id, None)
    if content is not None:
        stream_event["content"] = content
    await send_session_stream_event(stream_state.uid, stream_state.session_id, stream_event)


async def _fetch_additional_foreground_user_messages(
    db,
    *,
    work: SessionReplyWorkItem,
    worker_id: str,
    stream_state: _InteractiveWorkStreamEventState,
) -> UserInputBatch | None:
    batch = await session_reply_queue_manager.absorb_contiguous_foreground_messages(
        db,
        work_id=stream_state.work_id,
        worker_id=worker_id,
    )
    if batch is not None:
        await _publish_newly_dequeued_request_ids(stream_state)
    return batch


async def _fetch_additional_subagent_messages(
    db,
    *,
    work: SessionReplyWorkItem,
    worker_id: str,
) -> UserInputBatch | None:
    await ensure_session_reply_work_claim(db)
    pending_messages = await subagent_crud.list_pending_messages(db, work=work)
    parsed_messages = tuple(message for message in parse_db_messages_to_internal(pending_messages) if isinstance(message.id, int) and not isinstance(message.id, bool) and message.id > 0)
    if not parsed_messages:
        return None
    return UserInputBatch(
        messages=parsed_messages,
        source_message_ids=tuple(message.id for message in parsed_messages),
    )


async def _has_pending_foreground_user_input(*, uid: str, session_id: str) -> bool:
    async with AsyncSessionLocal() as db:
        return await session_reply_work_item_crud.has_pending_user_input(
            db,
            uid=uid,
            session_id=session_id,
        )


async def _check_interactive_work_validity(
    *,
    work_id: int,
    session_id: str,
    uid: str,
    profile_id: int,
    worker_id: str,
    independent_context: bool,
) -> bool:
    async with AsyncSessionLocal() as validity_db:
        active_claims = await session_reply_work_item_crud.get_active_claims(
            validity_db,
            {work_id: worker_id},
        )
        session = await session_crud.get_by_session_id(
            validity_db,
            session_id,
        )
        profile = None
        if independent_context:
            profile = await profile_crud.get_with_relations(validity_db, profile_id)
    if (work_id, worker_id) not in active_claims or session is None or session.uid != uid:
        return False
    if independent_context:
        return profile is not None and profile.uid == uid
    return session.profile_id == profile_id


async def _acknowledge_subagent_checkpoint_messages(
    db,
    *,
    work: SessionReplyWorkItem,
    checkpoint: dict[str, Any],
) -> None:
    checkpoint_message_ids: list[int] = []
    seen_message_ids: set[int] = set()
    for message in checkpoint.get("messages", []):
        if not isinstance(message, dict) or message.get("role") != MessageRole.USER:
            continue
        message_id = message.get("id")
        if not isinstance(message_id, int) or isinstance(message_id, bool) or message_id <= 0 or message_id in seen_message_ids:
            continue
        seen_message_ids.add(message_id)
        checkpoint_message_ids.append(message_id)
    if not checkpoint_message_ids:
        return
    await subagent_crud.acknowledge_messages(
        db,
        work=work,
        message_ids=checkpoint_message_ids,
    )


async def _register_observed_child_work_slots(
    db,
    *,
    work: SessionReplyWorkItem,
    checkpoint: dict[str, Any],
    state: dict[str, Any],
) -> None:
    tool_calls_by_id: dict[str, dict[str, Any]] = {}
    for message in checkpoint.get("messages", []):
        if not isinstance(message, dict) or message.get("role") != MessageRole.ASSISTANT:
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict) or tool_call.get("name") != AGENT_WORK_TOOL_NAME:
                continue
            tool_call_id = tool_call.get("id")
            if not isinstance(tool_call_id, str) or not tool_call_id.strip():
                continue
            tool_calls_by_id[tool_call_id] = tool_call

    child_tool_slots: list[dict[str, Any]] = []
    registered_child_tool_keys: set[tuple[Any, Any, Any, Any]] = set()
    registered_response_ids: dict[tuple[Any, Any, Any], Any] = {}
    for slot_list_name in ("child_work_waits", "child_work_receipts"):
        previous_child_work_slots = state.get(slot_list_name)
        if not isinstance(previous_child_work_slots, list):
            continue
        for slot in previous_child_work_slots:
            if not isinstance(slot, dict):
                continue
            child_tool_key = (slot.get("child_work_id"), slot.get("subagent_id"), slot.get("tool_call_id"))
            registered_child_tool_keys.add((*child_tool_key, slot.get("tool_result_message_id")))
            response_id = slot.get("response_id")
            if response_id is None:
                continue
            registered_response_ids[child_tool_key] = response_id

    for message in checkpoint.get("messages", []):
        if not isinstance(message, dict) or message.get("role") != MessageRole.TOOL:
            continue
        tool_call_id = message.get("tool_call_id")
        if not isinstance(tool_call_id, str) or not tool_call_id.strip():
            continue
        tool_call = tool_calls_by_id.get(tool_call_id)
        if tool_call is None:
            continue
        arguments = tool_call.get("arguments")
        operation = None
        if isinstance(arguments, dict):
            operation = arguments.get("operation")
        if not isinstance(operation, str) or operation not in {"create", "send_message"}:
            continue
        tool_result_message_id = message.get("id")
        if not isinstance(tool_result_message_id, int) or isinstance(tool_result_message_id, bool) or tool_result_message_id <= 0:
            continue
        content = message.get("content")
        try:
            payload = json.loads(content or "")
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict) or payload.get("status") != "queued":
            continue
        child_work_id = payload.get("work_id")
        subagent_id = payload.get("subagent_id")
        if not isinstance(child_work_id, int) or isinstance(child_work_id, bool) or child_work_id <= 0 or not isinstance(subagent_id, str) or not subagent_id.strip():
            continue

        call = await subagent_crud.get_call(
            db,
            parent_work_id=work.id,
            tool_call_id=tool_call_id,
        )
        if call is None or call.delivered is True:
            continue
        child_tool_key = (child_work_id, subagent_id, tool_call_id)
        child_tool_slot_key = (*child_tool_key, tool_result_message_id)
        if child_tool_slot_key in registered_child_tool_keys:
            continue
        child_tool_slots.append(
            {
                "child_work_id": child_work_id,
                "subagent_id": subagent_id,
                "tool_call_id": tool_call_id,
                "tool_name": AGENT_WORK_TOOL_NAME,
                "tool_result_message_id": tool_result_message_id,
                "response_id": registered_response_ids.get(child_tool_key),
            }
        )
        registered_child_tool_keys.add(child_tool_slot_key)
    if child_tool_slots:
        await external_work_crud.register_child_tools(
            db,
            work=work,
            execution_state=state,
            slots=child_tool_slots,
        )
    await acknowledge_observed_child_results(
        db,
        parent=work,
        checkpoint=checkpoint,
        execution_state=state,
    )


async def _save_interactive_work_execution_checkpoint(
    db,
    checkpoint: dict[str, Any],
    *,
    work: SessionReplyWorkItem,
    worker_id: str,
) -> None:
    try:
        active_audit_execution_present = SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY in checkpoint
        active_audit_execution = checkpoint.pop(SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY, None)
        work_id = work.id
        if not isinstance(work_id, int) or isinstance(work_id, bool) or work_id <= 0:
            raise RuntimeError(t(ERR_SESSION_REPLY_LEASE_LOST_SAVING_CHECKPOINT))

        claimed = await session_reply_work_item_crud.update_claimed(
            db,
            work_id=work_id,
            worker_id=worker_id,
            values={},
            commit=False,
        )
        if not claimed:
            raise asyncio.CancelledError(t(ERR_SESSION_REPLY_LEASE_LOST))

        await db.refresh(work)
        state = dict(work.execution_state or {})
        if active_audit_execution_present and active_audit_execution is None:
            state.pop(SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY, None)
        if active_audit_execution_present and active_audit_execution is not None:
            state[SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY] = active_audit_execution
        is_subagent_work = work.subagent_id is not None
        if is_subagent_work:
            await _acknowledge_subagent_checkpoint_messages(
                db,
                work=work,
                checkpoint=checkpoint,
            )
        if not is_subagent_work:
            await _register_observed_child_work_slots(
                db,
                work=work,
                checkpoint=checkpoint,
                state=state,
            )

        updated = await session_reply_work_item_crud.update_claimed(
            db,
            work_id=work_id,
            worker_id=worker_id,
            values={"execution_state": state},
            checkpoint=checkpoint,
            commit=False,
        )
        if not updated:
            raise RuntimeError(t(ERR_SESSION_REPLY_LEASE_LOST_SAVING_CHECKPOINT))
        await db.commit()
    except BaseException:
        await db.rollback()
        raise

    work.id = work_id
    work.execution_state = state


def _build_interactive_additional_system_prompt(
    existing_prompt: Any,
    *,
    is_subagent_work: bool,
    is_subagent_board_review: bool,
) -> str | None:
    normalized_prompt = None
    if isinstance(existing_prompt, str) and existing_prompt.strip():
        normalized_prompt = existing_prompt.strip()

    guidance = None
    if is_subagent_work:
        guidance = SUBAGENT_EXECUTION_GUIDANCE_PROMPT
    if not is_subagent_work and is_subagent_board_review:
        guidance = SUBAGENT_BOARD_REVIEW_INSTRUCTION_PROMPT

    if normalized_prompt is not None and guidance is not None:
        return f"{normalized_prompt}\n\n{guidance}"
    if guidance is not None:
        return guidance
    if normalized_prompt is not None:
        return normalized_prompt
    return None


async def _finalize_interactive_work_response_metadata(
    response: dict[str, Any],
    *,
    db,
    metadata_work: SimpleNamespace,
    session_id: str,
    uid: str,
    session_token_totals: dict[str, Any],
    scheduled_task_work: bool,
    update_session_context: bool,
    persist_session_context: bool,
) -> dict[str, Any]:
    if scheduled_task_work:
        response.pop("llm_request_metadata", None)
        return response
    metadata = response.get("llm_request_metadata")
    if not isinstance(metadata, dict):
        return response
    response["llm_request_metadata"] = _metadata_with_work_order(
        metadata_work,
        {
            **metadata,
            **session_token_totals,
        },
        update_session_context=update_session_context,
    )
    if not persist_session_context or not update_session_context:
        return response
    await session_crud.update_llm_request_metadata(
        db,
        session_id=session_id,
        uid=uid,
        metadata=response["llm_request_metadata"],
        commit=False,
    )
    return response


def _prepare_subagent_board_review_resume_state(
    checkpoint: dict[str, Any],
) -> dict[str, Any]:
    if checkpoint.get("pending_generation") is not None and checkpoint.get("yield_to_user_pending") is not True:
        return checkpoint

    prepared_checkpoint = dict(checkpoint)
    prepared_checkpoint["reload_history"] = True
    if prepared_checkpoint.get("yield_to_user_pending") is not True:
        return prepared_checkpoint

    messages = [InternalMessage.model_validate(item) for item in checkpoint.get("messages", [])]
    turn_messages = [InternalMessage.model_validate(item) for item in checkpoint.get("turn_messages", [])]
    current_resume_message_ids = collect_current_resume_message_ids(messages, turn_messages)

    pending_resume_message_ids: list[int] = []
    seen_message_ids: set[int] = set()
    for message_id in checkpoint.get("pending_resume_message_ids", []):
        if not isinstance(message_id, int) or isinstance(message_id, bool) or message_id <= 0 or message_id in seen_message_ids:
            continue
        seen_message_ids.add(message_id)
        pending_resume_message_ids.append(message_id)
    for message_id in current_resume_message_ids:
        if message_id in seen_message_ids:
            continue
        seen_message_ids.add(message_id)
        pending_resume_message_ids.append(message_id)

    prepared_checkpoint["pending_resume_message_ids"] = pending_resume_message_ids
    prepared_checkpoint.pop("pending_generation", None)
    prepared_checkpoint["current_turn"] = 0
    prepared_checkpoint["execution_phase"] = GOAL_EXECUTION_PHASE_RUNNING
    return prepared_checkpoint


async def _dispatch_interactive_work(
    db,
    *,
    work: SessionReplyWorkItem,
    worker_id: str,
    message: str,
    initial_message: InternalMessage,
    history_before_id: int | None,
    frozen_user_message_ids: list[int],
    attachments: list[str] | None,
    allow_additional_user_messages: bool,
    execution_resume_state: dict[str, Any] | None,
    execution_scope: str | None = None,
    frozen_context_messages: list[InternalMessage] | None = None,
) -> dict[str, Any]:
    work_id = work.id
    uid = work.uid
    session_id = work.session_id
    work_sequence_no = work.sequence_no
    if not isinstance(work_id, int) or isinstance(work_id, bool) or work_id <= 0 or not isinstance(uid, str) or not uid or not isinstance(session_id, str) or not session_id or not isinstance(work_sequence_no, int) or isinstance(work_sequence_no, bool) or work_sequence_no <= 0:
        raise RuntimeError(t(ERR_LLM_UNEXPECTED_ERROR))
    await ensure_session_reply_work_claim(db, commit=True)
    execution_state = work.execution_state or {}
    is_subagent_board_review = execution_state.get("subagent_board_review_pending") is True
    scheduled_task_work = await is_scheduled_task_work(db, work)
    request_purpose = ProviderUsageType.MAIN_DIALOGUE
    if scheduled_task_work:
        request_purpose = ProviderUsageType.SCHEDULED_TASK
    is_independent_work = (await session_reply_work_item_crud.get_message_work_id(db, work)) is not None
    if is_subagent_board_review and work.subagent_id is None and not is_independent_work and execution_resume_state is not None:
        execution_resume_state = _prepare_subagent_board_review_resume_state(execution_resume_state)
    update_session_context = not scheduled_task_work and not is_independent_work and frozen_context_messages is None
    stream_requested = False if is_independent_work else bool((work.execution_state or {}).get("stream_requested"))
    context_summary_events_requested = False if is_independent_work else bool((work.execution_state or {}).get("context_summary_events_requested"))
    async with AsyncSessionLocal() as event_db:
        next_stream_sequence = await session_reply_stream_event_crud.get_latest_sequence(event_db, work_id=work_id) + 1
    stream_state = _InteractiveWorkStreamEventState(
        work=work,
        work_id=work_id,
        uid=uid,
        session_id=session_id,
        work_sequence_no=work_sequence_no,
        worker_id=worker_id,
        next_sequence=next_stream_sequence,
        dequeued_request_ids=set(),
        turn_end_content_by_response_id={},
        tool_names_by_response_id={},
        update_session_context=update_session_context,
        is_scheduled_task_work=scheduled_task_work,
    )
    metadata_work = SimpleNamespace(
        id=work_id,
        uid=uid,
        session_id=session_id,
        sequence_no=work_sequence_no,
    )

    async def _persist_request_metadata(metadata: dict[str, Any]) -> None:
        result = await _persist_interactive_work_request_metadata(
            metadata,
            work=work,
            request_purpose=request_purpose,
            update_session_context=update_session_context,
        )
        if result is None:
            return
        stream_state.session_token_totals.update(
            build_session_cache_metrics(
                result.total_input_tokens,
                result.total_cached_tokens,
            )
        )
        stream_state.session_token_totals["total_output_tokens"] = result.total_output_tokens

    expose_tool_call_content = False if is_independent_work else bool(execution_state.get("expose_tool_call_content", True))
    show_tool_calls = False if is_independent_work else bool(execution_state.get("show_tool_calls", True))

    additional_user_messages_fetcher = None
    if work.subagent_id is not None:
        additional_user_messages_fetcher = partial(
            _fetch_additional_subagent_messages,
            db,
            work=work,
            worker_id=worker_id,
        )
    if work.subagent_id is None and allow_additional_user_messages and not is_subagent_board_review:
        additional_user_messages_fetcher = partial(
            _fetch_additional_foreground_user_messages,
            db,
            work=work,
            worker_id=worker_id,
            stream_state=stream_state,
        )

    dispatch_kwargs = {
        "db": db,
        "message": message,
        "uid": uid,
        "cache_key": build_session_cache_key(uid=uid, session_id=session_id, subagent_id=work.subagent_id),
        "actor_uid": execution_state.get("actor_uid"),
        "actor_username": execution_state.get("actor_username"),
        "session_id": session_id,
        "attachments": attachments or None,
        "session_source": str(execution_state.get("message_source") or "queue"),
        "persisted_initial_message": initial_message,
        "initial_message_type": {
            SessionReplyWorkType.BACKGROUND_TASK_RESUME: MessageType.BACKGROUND_TASK_RESULT,
            SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION: MessageType.AUDIT_DECISION,
        }.get(work.work_type, MessageType.TEXT),
        "execution_scope": execution_scope,
        "frozen_context_messages": frozen_context_messages,
        "history_before_id": history_before_id,
        "frozen_user_message_ids": frozen_user_message_ids,
        "final_message_dedupe_key": _result_message_dedupe_key(work),
        "persisted_profile_id": work.profile_id,
        "additional_user_messages_fetcher": additional_user_messages_fetcher,
        "execution_resume_state": execution_resume_state,
        "execution_checkpoint_callback": partial(
            _save_interactive_work_execution_checkpoint,
            db,
            work=work,
            worker_id=worker_id,
        ),
        "request_metadata_callback": _persist_request_metadata,
        "context_summary_work_validity_checker": partial(
            _check_interactive_work_validity,
            work_id=work_id,
            session_id=session_id,
            uid=uid,
            profile_id=work.profile_id,
            worker_id=worker_id,
            independent_context=is_independent_work,
        ),
        "expose_tool_call_content": expose_tool_call_content,
        "show_tool_calls": show_tool_calls,
        "tool_workflow": await resolve_work_tool_workflow(db, work),
    }
    if is_subagent_board_review and work.subagent_id is None and not is_independent_work:
        dispatch_kwargs["execution_yield_checker"] = partial(
            _has_pending_foreground_user_input,
            uid=uid,
            session_id=session_id,
        )
    additional_system_prompt = _build_interactive_additional_system_prompt(
        execution_state.get("additional_system_prompt"),
        is_subagent_work=work.subagent_id is not None,
        is_subagent_board_review=is_subagent_board_review,
    )
    if additional_system_prompt is not None:
        dispatch_kwargs["additional_system_prompt"] = additional_system_prompt
    publish_session_event = None
    if not stream_requested and update_session_context:
        publish_session_event = partial(
            _publish_interactive_work_stream_event,
            stream_state,
        )

    if not stream_requested:
        response = await ChatDispatcher.dispatch(
            **dispatch_kwargs,
            reply_activity_callback=publish_session_event,
            context_summary_lifecycle_callback=publish_session_event,
        )
        return await _finalize_interactive_work_response_metadata(
            response,
            db=db,
            metadata_work=metadata_work,
            session_id=session_id,
            uid=uid,
            session_token_totals=stream_state.session_token_totals,
            scheduled_task_work=scheduled_task_work,
            update_session_context=update_session_context,
            persist_session_context=True,
        )

    stream_state.writer = SessionReplyStreamWriter(
        work_id=work_id,
        uid=uid,
        session_id=session_id,
        work_sequence_no=work_sequence_no,
        worker_id=worker_id,
        next_sequence=stream_state.next_sequence,
        session_factory=AsyncSessionLocal,
        publisher=db.info.get(SESSION_REPLY_STREAM_PUBLISHER_INFO_KEY),
        update_session_context=update_session_context,
        session_token_totals=stream_state.session_token_totals,
    )
    try:
        stream_state.writer.start()
        await stream_state.writer.publish({"type": "stream_start"})

        response = None
        buffered_generation_events: list[dict[str, Any]] = []
        async for event in ChatDispatcher.dispatch_stream(
            **dispatch_kwargs,
            context_summary_events_requested=context_summary_events_requested,
            raise_errors=True,
        ):
            event_type = event.get("type")
            if is_subagent_board_review and event_type in {"content", "reasoning", "agent_loop_output"}:
                buffered_generation_events.append(event)
                continue
            if event_type == "error":
                error_message = str(event.get("message") or t(ERR_LLM_UNEXPECTED_ERROR))
                raise RuntimeError(error_message)
            if event_type == "turn_end":
                for buffered_event in buffered_generation_events:
                    await _publish_interactive_work_stream_event(stream_state, buffered_event)
                buffered_generation_events.clear()
            response_id = event.get("response_id")
            if event_type == "response_retracted" and isinstance(response_id, str) and response_id.strip():
                buffered_generation_events[:] = [buffered_event for buffered_event in buffered_generation_events if not (buffered_event.get("type") == "content" and buffered_event.get("response_id") == response_id)]
            if event_type in {"done", "external_wait", "execution_yield"}:
                response = event.get("response")
                buffered_generation_events.clear()
            if event_type == "done" and isinstance(response, dict) and isinstance(response_id, str) and response_id:
                response = {**response, "response_id": response_id}
            if event_type in {"done", "external_wait", "execution_yield"}:
                continue
            await _publish_interactive_work_stream_event(stream_state, event)
        if not isinstance(response, dict):
            raise RuntimeError(t(ERR_LLM_UNEXPECTED_ERROR))
        response = await _finalize_interactive_work_response_metadata(
            response,
            db=db,
            metadata_work=metadata_work,
            session_id=session_id,
            uid=uid,
            session_token_totals=stream_state.session_token_totals,
            scheduled_task_work=scheduled_task_work,
            update_session_context=update_session_context,
            persist_session_context=False,
        )
        await stream_state.writer.close()
        return response
    except BaseException:
        await stream_state.writer.close(abort=True)
        raise
