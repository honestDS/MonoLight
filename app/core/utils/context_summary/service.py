"""
协调会话上下文总结的触发、覆盖范围、生成精炼与版本校验保存，并发布生命周期事件及回收阶段记录。
"""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS,
    ERR_CONTEXT_SUMMARY_COMPRESSION_FAILED,
    ERR_CONTEXT_SUMMARY_TRIGGER_PAIR_REQUIRED,
    ERR_CONTEXT_SUMMARY_WORK_INVALID_DURING,
)
from app.core.crud.session.message import message_crud
from app.core.crud.session.session import session_crud
from app.core.exceptions import LLMException, LLMRequestRejectedException, find_llm_request_rejection
from app.core.i18n import t
from app.core.log import get_logger
from app.core.utils.context_budget import (
    calculate_context_summary_trigger_tokens,
    measure_context_request_usage,
)
from app.core.utils.context_messages import message_token_text
from app.core.utils.context_summary.boundary import (
    ContextSummaryTriggerMode,
    resolve_context_summary_boundary,
)
from app.core.utils.context_summary.cleanup import (
    cleanup_context_summary_work_safely,
)
from app.core.utils.context_summary.common import (
    ContextSummaryOutputBudgetError,
    ContextSummaryState,
    ContextSummaryWorkInvalidError,
    ContextSummaryWorkValidityChecker,
    build_context_summary_compress_prompt,
    calc_token_usage,
    contains_context_summary_work_invalid,
    ensure_context_summary_work_valid,
    estimate_summary_tokens,
    find_context_summary_output_budget_error,
)
from app.core.utils.context_summary.engine import refine_context_summary_to_fit
from app.core.utils.context_summary.history import (
    measure_complete_replacement_input,
    measure_snapshot_history,
)
from app.core.utils.context_summary.model_call import estimate_context_summary_prompt_tokens
from app.core.utils.context_summary.selection import select_context_summary_model
from app.core.utils.context_summary.snapshot import (
    build_context_summary_snapshot,
    build_frozen_context_summary_snapshot,
)
from app.core.utils.context_summary.stage import (
    build_summary_work_identity,
    call_fixed_summary_model,
    generate_snapshot_summary_result,
    release_db_session,
)
from app.core.utils.dispatcher.helpers import format_exception_message
from app.core.utils.dispatcher.markdown_instruction import inherit_user_request_context, materialize_user_environment_prompts
from app.core.utils.dispatcher.session_todo_snapshot import (
    load_current_session_todo_snapshot,
    measure_session_todo_snapshot_tokens,
)
from app.core.utils.dispatcher.terminal_watch_snapshot import (
    load_current_terminal_watch_snapshot,
    measure_terminal_watch_snapshot_tokens,
)
from app.core.utils.message_references import load_message_references
from app.core.utils.tokenizer import estimate_tokens
from app.models.message import InternalMessage, MessageRole, MessageType, StoredConversationSummary
from app.models.profile import Profile, ProfileConfig
from app.providers.database import AsyncSessionLocal
from app.providers.llm.client import estimate_request_context_tokens

logger = get_logger(__name__)


ContextSummaryLifecycleCallback = Callable[[dict[str, object]], Awaitable[None]]


@dataclass
class ContextSummaryLifecycle:
    work_dedupe_key: str | None = None
    event_callback: ContextSummaryLifecycleCallback | None = None
    event_started: bool = False


async def emit_context_summary_lifecycle_event(
    lifecycle: ContextSummaryLifecycle,
    *,
    event_type: str,
    state: ContextSummaryState | None = None,
) -> bool:
    """通过调用方回调发布总结开始或结束事件并反馈发送结果。"""
    if lifecycle.event_callback is None:
        return False
    try:
        event: dict[str, object] = {"type": event_type}
        if state is not None:
            event.update(
                context_summary_revision=state.revision,
                context_content_revision=state.content_revision,
            )
        await lifecycle.event_callback(event)
        return True
    except Exception:
        logger.warning(
            "Failed to publish context summary lifecycle event: {event_type}",
            event_type=event_type,
            exc_info=True,
        )
        return False


async def persist_context_summary(
    *,
    session_id: str,
    uid: str,
    expected_message_id: int | None,
    expected_revision: int,
    expected_content_revision: int,
    summary: str,
    message_id: int,
) -> bool:
    """使用独立短会话写入总结，写完立即提交。"""
    async with AsyncSessionLocal() as summary_db:
        updated = await session_crud.update_context_summary(
            summary_db,
            session_id=session_id,
            uid=uid,
            expected_message_id=expected_message_id,
            expected_revision=expected_revision,
            expected_content_revision=expected_content_revision,
            summary=summary,
            message_id=message_id,
        )
        if updated:
            await summary_db.commit()
        else:
            await summary_db.rollback()
        return updated


async def _load_covered_user_request(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    message_id: int,
) -> InternalMessage | None:
    """按用户和会话读取摘要所保留用户请求的环境与指导信息。"""
    page = await message_crud.get_history_forward_by_id(
        db,
        session_id=session_id,
        uid=uid,
        after_id=message_id - 1,
        before_id=message_id + 1,
        limit=1,
    )
    if not page or page[0].id != message_id:
        return None
    message = page[0]
    if message.role != MessageRole.USER or message.type != MessageType.TEXT:
        return None
    return InternalMessage(
        role=MessageRole.USER,
        environment_prompt=message.environment_prompt,
        guidance_prompt=message.guidance_prompt,
        message_references=load_message_references(message.message_references),
    )


def _find_live_covered_user_request(
    messages: Sequence[InternalMessage],
    *,
    message_id: int,
    previous_request: InternalMessage | None,
) -> InternalMessage | None:
    """从当前消息还原指定用户请求并继承其执行上下文。"""
    inherited_messages = [previous_request] if previous_request is not None else []
    for message in messages:
        if message.role != MessageRole.USER or message.type not in (MessageType.TEXT, None) or message.id is None:
            continue
        if message.id < message_id:
            inherited_messages.append(message)
            continue
        if message.id != message_id or not isinstance(message.content, str):
            continue
        live_request = InternalMessage(role=MessageRole.USER, content=message.content)
        inherit_user_request_context(live_request, [*inherited_messages, message])
        return live_request
    return None


async def get_context_summary_state(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
) -> ContextSummaryState:
    """读取会话摘要、版本和已覆盖用户请求的上下文。"""
    session = await session_crud.get_by_session_id(db, session_id)
    if session is None or session.uid != uid:
        return ContextSummaryState(content=None, message_id=None)
    covered_user_request = None
    stored_message_references = None
    summary_message_id = session.context_summary_message_id
    if session.context_summary and summary_message_id is not None:
        stored_summary = StoredConversationSummary.model_validate_json(session.context_summary)
        stored_message_references = load_message_references(stored_summary.message_references)
        covered_user_message_id = stored_summary.covered_user_message_id
        if covered_user_message_id is not None and covered_user_message_id <= summary_message_id:
            covered_user_request = await _load_covered_user_request(
                db,
                session_id=session_id,
                uid=uid,
                message_id=covered_user_message_id,
            )
    if covered_user_request is not None:
        covered_user_request.message_references = stored_message_references
    return ContextSummaryState(
        content=session.context_summary,
        message_id=session.context_summary_message_id,
        revision=session.context_summary_revision,
        content_revision=session.context_content_revision,
        covered_user_request=covered_user_request,
    )


async def generate_summary_text(
    db: AsyncSession,
    *,
    profile: Profile,
    cfg: ProfileConfig,
    prompt: str,
    safety_margin_tokens: int,
    uid: str,
    session_id: str,
    work_validity_checker: ContextSummaryWorkValidityChecker | None = None,
) -> str | None:
    """按总结渠道优先级选择模型生成文本并处理渠道切换。"""
    excluded_priorities: set[int] = set()
    call_context = "context_summary"
    last_model_error: LLMRequestRejectedException | ContextSummaryOutputBudgetError | None = None

    while True:
        await ensure_context_summary_work_valid(work_validity_checker)
        model = await select_context_summary_model(
            db,
            profile_id=profile.id,
            channel_config=cfg.channel.context_summary_channel,
            safety_margin_tokens=safety_margin_tokens,
            excluded_priorities=set(excluded_priorities),
            call_context=call_context,
        )
        if model is None:
            await release_db_session(db)
            if last_model_error is not None:
                raise last_model_error
            return None

        prompt_tokens = estimate_context_summary_prompt_tokens(model, prompt)
        if not model.accepts_prompt_tokens(prompt_tokens):
            excluded_priorities.add(model.priority)
            call_context = "context_summary_retry"
            continue

        await release_db_session(db)
        await ensure_context_summary_work_valid(work_validity_checker)
        try:
            generated = await call_fixed_summary_model(
                model=model,
                prompt=prompt,
                input_tokens=prompt_tokens,
            )
            await ensure_context_summary_work_valid(work_validity_checker)
            return generated
        except Exception as exc:
            if contains_context_summary_work_invalid(exc):
                raise ContextSummaryWorkInvalidError(t(ERR_CONTEXT_SUMMARY_WORK_INVALID_DURING, stage="model execution")) from exc
            rejection = find_llm_request_rejection(exc)
            if rejection is not None:
                if not rejection.allow_channel_fallback:
                    raise rejection
                last_model_error = rejection
            else:
                budget_error = find_context_summary_output_budget_error(exc)
                if budget_error is not None:
                    last_model_error = budget_error
            excluded_priorities.add(model.priority)
            call_context = "context_summary_retry"
            logger.bind(
                uid=uid,
                session_id=session_id,
                channel_id=model.channel_id,
                channel_name=model.channel_name,
                model_id=model.model_id,
                model_name=model.model_id,
            ).warning(
                t(
                    "LOG_CONTEXT_SUMMARY_CHANNEL_FAILED",
                    default="Context summary channel failed: {error}",
                    error=format_exception_message(exc),
                )
            )


async def _ensure_context_summary(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    profile: Profile,
    cfg: ProfileConfig,
    before_id: int | None,
    current_message: str,
    context_window_k: int,
    max_tokens: int,
    reserved_tokens: int,
    tools: list[dict] | None = None,
    safety_margin_tokens: int = CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS,
    frozen_user_message_ids: list[int] | None = None,
    trigger_mode: ContextSummaryTriggerMode | None = None,
    fixed_upper_message_id: int | None = None,
    fixed_request_messages: list[InternalMessage] | None = None,
    summary_source_messages: Sequence[InternalMessage] = (),
    confirmed_input_tokens: int | None = None,
    model_id: str | None = None,
    protocol: str | None = None,
    channel_id: int | None = None,
    work_validity_checker: ContextSummaryWorkValidityChecker | None = None,
    lifecycle: ContextSummaryLifecycle,
    force: bool = False,
) -> ContextSummaryState:
    """按触发用量确定总结范围、生成并精炼摘要，再按版本条件保存。"""
    await ensure_context_summary_work_valid(work_validity_checker)
    state = await get_context_summary_state(db, session_id=session_id, uid=uid)
    summary_message = state.as_message()
    if summary_message is not None:
        live_summary = None
        for message in reversed(summary_source_messages):
            if message.id is not None:
                continue
            if message.role != MessageRole.USER:
                continue
            if message.content != summary_message.content:
                continue
            if message.conversation_summary != summary_message.conversation_summary:
                continue
            live_summary = message
            break
        if live_summary is not None:
            state = replace(state, covered_user_request=live_summary)
    can_refine_existing_summary = force and summary_message is not None and summary_message.conversation_summary is not None and bool(summary_message.conversation_summary.content)

    async def combined_work_validity_checker() -> bool:
        """联合复核上层任务资格和当前会话内容、摘要版本。"""
        if work_validity_checker is not None and not await work_validity_checker():
            return False
        if not isinstance(db, AsyncSession):
            return True
        async with AsyncSessionLocal() as validity_db:
            current_session = await session_crud.get_by_session_id(validity_db, session_id)
        return current_session is not None and current_session.uid == uid and current_session.context_content_revision == state.content_revision and current_session.context_summary_revision == state.revision and current_session.context_summary_message_id == state.message_id

    if (trigger_mode is None) != (fixed_upper_message_id is None):
        raise ValueError(t(ERR_CONTEXT_SUMMARY_TRIGGER_PAIR_REQUIRED))

    threshold_percent = cfg.other.context_summary_threshold_percent
    summary_trigger_tokens = calculate_context_summary_trigger_tokens(
        context_window_k=context_window_k,
        threshold_percent=threshold_percent,
        safety_margin_tokens=safety_margin_tokens,
    )
    normalized_confirmed_input_tokens = confirmed_input_tokens if isinstance(confirmed_input_tokens, int) and not isinstance(confirmed_input_tokens, bool) and confirmed_input_tokens > 0 else None
    threshold_reached = force or (normalized_confirmed_input_tokens is not None and normalized_confirmed_input_tokens >= summary_trigger_tokens)
    if not threshold_reached:
        logger.bind(
            uid=uid,
            session_id=session_id,
            check_result="skipped",
            trigger_input_tokens=normalized_confirmed_input_tokens,
            trigger_input_tokens_source="provider" if normalized_confirmed_input_tokens is not None else "unavailable",
            summary_trigger_tokens=summary_trigger_tokens,
            threshold_percent=threshold_percent,
        ).debug(
            "Context summary check: result={check_result}, provider_input={trigger_input_tokens}, trigger={summary_trigger_tokens}, threshold={threshold_percent}%",
            check_result="skipped",
            trigger_input_tokens=normalized_confirmed_input_tokens,
            summary_trigger_tokens=summary_trigger_tokens,
            threshold_percent=threshold_percent,
        )
        await release_db_session(db)
        return state

    if fixed_upper_message_id is not None and state.message_id is not None and fixed_upper_message_id <= state.message_id and not can_refine_existing_summary:
        await release_db_session(db)
        return state

    boundary = None
    if trigger_mode is not None and fixed_upper_message_id is not None:
        boundary = await resolve_context_summary_boundary(
            db,
            session_id=session_id,
            uid=uid,
            expected_summary_message_id=state.message_id,
            trigger_mode=trigger_mode,
            fixed_upper_message_id=fixed_upper_message_id,
            allow_existing_summary=can_refine_existing_summary,
        )

    if boundary is not None and boundary.target_message_id is None:
        await release_db_session(db)
        return state

    if state.content:
        stored_summary = StoredConversationSummary.model_validate_json(state.content)
    else:
        stored_summary = StoredConversationSummary(conversation_summary="")
    if stored_summary.conversation_summary:
        existing_model_summary = stored_summary.conversation_summary
    else:
        existing_model_summary = None
    covered_user_message_id = stored_summary.covered_user_message_id
    covered_user_message_content = stored_summary.user_message
    covered_user_request = state.covered_user_request
    if boundary is not None and boundary.covered_user_message_id is not None:
        covered_user_message_id = boundary.covered_user_message_id
        covered_user_message_content = boundary.covered_user_message_content
        covered_user_request = _find_live_covered_user_request(
            summary_source_messages,
            message_id=covered_user_message_id,
            previous_request=state.as_message(),
        )
    if covered_user_request is not None and isinstance(covered_user_request.content, str):
        covered_user_message_content = covered_user_request.content
    if covered_user_request is None and covered_user_message_id is not None:
        covered_user_request = await _load_covered_user_request(
            db,
            session_id=session_id,
            uid=uid,
            message_id=covered_user_message_id,
        )
    covered_message_references = load_message_references(stored_summary.message_references)
    if covered_user_request is not None:
        covered_message_references = load_message_references(covered_user_request.message_references)
    todo_snapshot = None
    watch_snapshot = None
    if isinstance(db, AsyncSession) and isinstance(profile.id, int) and not isinstance(profile.id, bool) and profile.id > 0:
        todo_snapshot = await load_current_session_todo_snapshot(
            db,
            uid=uid,
            session_id=session_id,
        )
        watch_snapshot = await load_current_terminal_watch_snapshot(
            db,
            uid=uid,
            session_id=session_id,
            profile_id=profile.id,
        )
    reserved_tokens_before_snapshots = reserved_tokens
    reserved_tokens += measure_session_todo_snapshot_tokens(todo_snapshot)
    reserved_tokens += measure_terminal_watch_snapshot_tokens(watch_snapshot)
    model_excluded_message_ids = [boundary.covered_user_message_id] if boundary is not None and boundary.trigger_mode == ContextSummaryTriggerMode.TOOL_RESULT and boundary.covered_user_message_id is not None else None
    snapshot = await build_context_summary_snapshot(
        db,
        session_id=session_id,
        uid=uid,
        expected_summary_message_id=state.message_id,
        before_id=before_id,
        frozen_user_message_ids=frozen_user_message_ids,
        target_message_id=boundary.target_message_id if boundary is not None else None,
        model_excluded_message_ids=model_excluded_message_ids,
        content_revision=state.content_revision,
        late_cancelled_tool_results=boundary.late_cancelled_tool_results if boundary is not None else (),
    )
    late_cancelled_result_ids = frozenset(result.id for _source_message_id, result in snapshot.late_cancelled_tool_results if result.id is not None)
    fixed_request_messages_for_budget = fixed_request_messages
    if fixed_request_messages_for_budget is not None and late_cancelled_result_ids:
        fixed_request_messages_for_budget = [message for message in fixed_request_messages_for_budget if message.id not in late_cancelled_result_ids]
    history_tokens, history_message_count = await measure_snapshot_history(
        db,
        session_id=session_id,
        uid=uid,
        snapshot=snapshot,
        use_request_token_text=fixed_request_messages is not None,
        model_id=model_id,
        protocol=protocol,
    )
    await ensure_context_summary_work_valid(combined_work_validity_checker)
    compression_goal_tokens = summary_trigger_tokens
    if force:
        compression_goal_tokens = calculate_context_summary_trigger_tokens(
            context_window_k=context_window_k,
            max_tokens=max_tokens,
            threshold_percent=threshold_percent,
            safety_margin_tokens=safety_margin_tokens,
        )
    request_usage = None
    if fixed_request_messages_for_budget is not None:
        materialized_fixed_request_messages = materialize_user_environment_prompts(fixed_request_messages_for_budget)
        summary_message = state.as_message()
        summary_tokens = (
            estimate_tokens(
                message_token_text(summary_message),
                model_id=model_id,
                protocol=protocol,
            )
            if summary_message is not None
            else 0
        )
        request_usage = measure_context_request_usage(
            messages=materialized_fixed_request_messages,
            context_window_k=context_window_k,
            max_tokens=max_tokens,
            tools=tools,
            safety_margin_tokens=safety_margin_tokens,
            threshold_percent=threshold_percent,
            additional_non_system_tokens=history_tokens + summary_tokens + max(reserved_tokens, 0),
            model_id=model_id,
            protocol=protocol,
        )
        usage = {
            "summary_tokens": summary_tokens,
            "history_tokens": history_tokens,
            "tools_tokens": request_usage.budget.tools_tokens,
            "context_window_tokens": request_usage.budget.context_window_tokens,
            "output_tokens": request_usage.budget.output_tokens,
            "safety_tokens": request_usage.budget.safety_margin_tokens,
            "input_budget": request_usage.budget.context_window_tokens - request_usage.budget.output_tokens - request_usage.budget.safety_margin_tokens,
            "current_message_tokens": request_usage.non_system_tokens,
            "required_tokens": request_usage.required_input_tokens,
            "reserved_tokens": request_usage.system_tokens,
            "history_message_count": history_message_count,
        }
    else:
        usage = calc_token_usage(
            messages=[],
            summary_content=state.content,
            current_message=current_message,
            reserved_tokens=reserved_tokens,
            tools=tools,
            context_window_k=context_window_k,
            max_tokens=max_tokens,
            safety_margin_tokens=safety_margin_tokens,
            history_tokens_override=history_tokens,
            history_message_count_override=history_message_count,
            model_id=model_id,
            protocol=protocol,
        )
    check_result = "forced" if force else "triggered"
    logger.bind(
        uid=uid,
        session_id=session_id,
        check_result=check_result,
        expected_summary_message_id=snapshot.expected_summary_message_id,
        snapshot_before_id=snapshot.snapshot_before_id,
        snapshot_max_message_id=snapshot.snapshot_max_message_id,
        persistent_summary_target_id=snapshot.persistent_summary_target_id,
        recent_round_start_ids=snapshot.recent_round_start_ids,
        frozen_user_message_ids=snapshot.frozen_user_message_ids,
        context_window_tokens=usage["context_window_tokens"],
        output_tokens=usage["output_tokens"],
        safety_margin_tokens=usage["safety_tokens"],
        input_budget=usage["input_budget"],
        threshold_percent=threshold_percent,
        summary_trigger_tokens=summary_trigger_tokens,
        compression_goal_tokens=compression_goal_tokens,
        required_tokens=usage["required_tokens"],
        trigger_input_tokens=normalized_confirmed_input_tokens,
        trigger_input_tokens_source="provider" if normalized_confirmed_input_tokens is not None else "unavailable",
        reserved_tokens=reserved_tokens,
        summary_tokens=usage["summary_tokens"],
        history_tokens=usage["history_tokens"],
        current_message_tokens=usage["current_message_tokens"],
        tools_tokens=usage["tools_tokens"],
        history_message_count=usage["history_message_count"],
    ).debug(
        "Context summary check: result={check_result}, provider_input={trigger_input_tokens}, estimated_required={required_tokens}, trigger={summary_trigger_tokens}, "
        "goal={compression_goal_tokens}, threshold={threshold_percent}%, input_budget={input_budget}, "
        "output={output_tokens}, safety={safety_tokens}, reserved={reserved_tokens}, summary={summary_tokens}, "
        "history={history_tokens}, current={current_message_tokens}, tools={tools_tokens}, "
        "history_messages={history_message_count}",
        check_result=check_result,
        required_tokens=usage["required_tokens"],
        trigger_input_tokens=normalized_confirmed_input_tokens,
        summary_trigger_tokens=summary_trigger_tokens,
        compression_goal_tokens=compression_goal_tokens,
        threshold_percent=threshold_percent,
        input_budget=usage["input_budget"],
        output_tokens=usage["output_tokens"],
        safety_tokens=usage["safety_tokens"],
        reserved_tokens=reserved_tokens,
        summary_tokens=usage["summary_tokens"],
        history_tokens=usage["history_tokens"],
        current_message_tokens=usage["current_message_tokens"],
        tools_tokens=usage["tools_tokens"],
        history_message_count=usage["history_message_count"],
    )
    if not snapshot.has_persistent_history and (not state.content or state.message_id is None):
        await release_db_session(db)
        return state

    lifecycle.event_started = await emit_context_summary_lifecycle_event(
        lifecycle,
        event_type="context_summary_start",
    )

    candidate_summary = existing_model_summary
    summarized_message_count = 0
    completed_stage = None
    generation_snapshot = snapshot
    generation_existing_summary = existing_model_summary
    if can_refine_existing_summary and not snapshot.has_persistent_history:
        generation_message = InternalMessage(
            role=MessageRole.USER,
            conversation_summary=summary_message.conversation_summary,
        )
        generation_snapshot = replace(
            build_frozen_context_summary_snapshot(
                [generation_message],
                work_id=state.message_id,
            ),
            content_revision=state.content_revision,
        )
        generation_existing_summary = None
    if generation_snapshot.has_persistent_history:
        _, lifecycle.work_dedupe_key, _ = build_summary_work_identity(
            session_id=session_id,
            uid=uid,
            snapshot=generation_snapshot,
            revision=state.revision,
        )
        generated = await generate_snapshot_summary_result(
            db,
            session_id=session_id,
            uid=uid,
            profile=profile,
            cfg=cfg,
            snapshot=generation_snapshot,
            existing_summary=generation_existing_summary,
            existing_summary_revision=state.revision,
            safety_margin_tokens=safety_margin_tokens,
            work_validity_checker=combined_work_validity_checker,
        )
        candidate_summary = generated.content
        if snapshot.has_persistent_history:
            summarized_message_count = generated.message_count
        completed_stage = generated.completed_stage
        if not candidate_summary or completed_stage is None:
            await release_db_session(db)
            raise LLMException(message=ERR_CONTEXT_SUMMARY_COMPRESSION_FAILED)
    elif not candidate_summary or state.message_id is None:
        await release_db_session(db)
        return state

    recent_messages = list(snapshot.recent_messages)

    def build_summary_content(candidate: str) -> str:
        """组装摘要、原始用户请求和当前任务快照的持久化内容。"""
        return StoredConversationSummary(
            conversation_summary=candidate,
            user_message=covered_user_message_content,
            message_references=covered_message_references,
            covered_user_message_id=covered_user_message_id,
            current_session_todo=todo_snapshot,
            current_terminal_watch=watch_snapshot,
        ).model_dump_json(exclude_none=True)

    def measure_final_request_tokens(candidate: str) -> int:
        """估算候选摘要替换后完整模型请求的输入用量。"""
        summary_content = build_summary_content(candidate)
        if fixed_request_messages_for_budget is not None:
            candidate_message_id = snapshot.persistent_summary_target_id or state.message_id
            candidate_summary_message = ContextSummaryState(
                content=summary_content,
                message_id=candidate_message_id,
                covered_user_request=covered_user_request,
            ).as_message()
            fixed_system_messages = [message for message in fixed_request_messages_for_budget if message.role == MessageRole.SYSTEM]
            fixed_non_system_messages = [message for message in fixed_request_messages_for_budget if message.role != MessageRole.SYSTEM]
            candidate_request_messages = [
                *fixed_system_messages,
                *([candidate_summary_message] if candidate_summary_message is not None else []),
                *recent_messages,
                *fixed_non_system_messages,
            ]
            materialized_candidate_request_messages = materialize_user_environment_prompts(candidate_request_messages)
            return estimate_request_context_tokens(
                materialized_candidate_request_messages,
                tools,
                model_id=model_id,
                protocol=protocol,
                channel_id=channel_id,
            ) + max(reserved_tokens_before_snapshots, 0)
        return calc_token_usage(
            messages=recent_messages,
            summary_content=summary_content,
            current_message=current_message,
            reserved_tokens=reserved_tokens_before_snapshots,
            tools=tools,
            context_window_k=context_window_k,
            max_tokens=max_tokens,
            safety_margin_tokens=safety_margin_tokens,
            model_id=model_id,
            protocol=protocol,
        )["required_tokens"]

    async def refine_candidate(candidate: str, refinement_index: int) -> str:
        """通过已完成阶段或总结渠道再次压缩候选摘要。"""
        nonlocal completed_stage
        await ensure_context_summary_work_valid(combined_work_validity_checker)
        if completed_stage is not None:
            from app.core.utils.context_summary.reduction import (
                refine_completed_summary_stage,
            )

            try:
                refined = await refine_completed_summary_stage(
                    db,
                    profile=profile,
                    cfg=cfg,
                    lower_stage=completed_stage,
                    safety_margin_tokens=safety_margin_tokens,
                    refinement_index=refinement_index,
                    work_validity_checker=combined_work_validity_checker,
                )
            except Exception as exc:
                if contains_context_summary_work_invalid(exc):
                    raise ContextSummaryWorkInvalidError(t(ERR_CONTEXT_SUMMARY_WORK_INVALID_DURING, stage="refinement")) from exc
                rejection = find_llm_request_rejection(exc)
                if rejection is not None:
                    await release_db_session(db)
                    raise rejection
                budget_error = find_context_summary_output_budget_error(exc)
                if budget_error is not None:
                    await release_db_session(db)
                    raise budget_error
                logger.bind(
                    uid=uid,
                    session_id=session_id,
                    refinement_attempts=refinement_index,
                ).warning(
                    "Context summary refinement stage failed: {error}",
                    error=format_exception_message(exc),
                )
                await release_db_session(db)
                raise LLMException(message=ERR_CONTEXT_SUMMARY_COMPRESSION_FAILED) from exc
            compressed = refined.content
            completed_stage = refined.stage
            return compressed
        compressed = await generate_summary_text(
            db,
            profile=profile,
            cfg=cfg,
            prompt=build_context_summary_compress_prompt(candidate),
            safety_margin_tokens=safety_margin_tokens,
            uid=uid,
            session_id=session_id,
            work_validity_checker=combined_work_validity_checker,
        )
        if not compressed:
            await release_db_session(db)
            raise LLMException(message=ERR_CONTEXT_SUMMARY_COMPRESSION_FAILED)
        return compressed

    candidate_summary = await refine_context_summary_to_fit(
        candidate_summary,
        input_budget_tokens=compression_goal_tokens,
        measure_request_tokens=measure_final_request_tokens,
        refine_summary=refine_candidate,
        model_id=model_id,
        protocol=protocol,
    )

    target_message_id = snapshot.persistent_summary_target_id if snapshot.has_persistent_history else state.message_id
    if target_message_id is None:
        await release_db_session(db)
        return state
    if boundary is not None and target_message_id != boundary.target_message_id:
        await release_db_session(db)
        return state

    replacement_input_tokens = None
    if boundary is not None:
        replacement_input_tokens = await measure_complete_replacement_input(
            db,
            session_id=session_id,
            uid=uid,
            snapshot=snapshot,
            existing_summary=state.content,
            model_id=model_id,
            protocol=protocol,
        )
    candidate_summary = build_summary_content(candidate_summary)
    if not candidate_summary:
        await release_db_session(db)
        return state
    candidate_tokens = estimate_summary_tokens(
        candidate_summary,
        model_id=model_id,
        protocol=protocol,
    )
    if replacement_input_tokens is not None and candidate_tokens >= replacement_input_tokens:
        logger.bind(
            uid=uid,
            session_id=session_id,
            replacement_input_tokens=replacement_input_tokens,
            candidate_tokens=candidate_tokens,
        ).warning("Context summary candidate did not reduce its complete replacement input")
        await release_db_session(db)
        raise LLMException(message=ERR_CONTEXT_SUMMARY_COMPRESSION_FAILED)

    logger.bind(
        uid=uid,
        session_id=session_id,
        summarized_through_message_id=target_message_id,
        summarized_message_count=summarized_message_count,
        summary_tokens=candidate_tokens,
    ).debug("Context summary generated:\n{summary}", summary=candidate_summary)

    await ensure_context_summary_work_valid(combined_work_validity_checker)
    updated = await persist_context_summary(
        session_id=session_id,
        uid=uid,
        expected_message_id=state.message_id,
        expected_revision=state.revision,
        expected_content_revision=state.content_revision,
        summary=candidate_summary,
        message_id=target_message_id,
    )
    if not updated:
        latest_state = await get_context_summary_state(db, session_id=session_id, uid=uid)
        result_ids = set(latest_state.late_cancelled_result_ids)
        if latest_state.content_revision == state.content_revision:
            for source_id, result in snapshot.late_cancelled_tool_results:
                if source_id <= (latest_state.message_id or 0) and result.id is not None:
                    result_ids.add(result.id)
        return replace(latest_state, late_cancelled_result_ids=frozenset(result_ids))
    return ContextSummaryState(
        content=candidate_summary,
        message_id=target_message_id,
        revision=state.revision + 1,
        content_revision=state.content_revision,
        covered_user_request=covered_user_request,
        late_cancelled_result_ids=late_cancelled_result_ids,
    )


async def ensure_context_summary(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    profile: Profile,
    cfg: ProfileConfig,
    before_id: int | None,
    current_message: str,
    context_window_k: int,
    max_tokens: int,
    reserved_tokens: int,
    tools: list[dict] | None = None,
    safety_margin_tokens: int = CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS,
    frozen_user_message_ids: list[int] | None = None,
    trigger_mode: ContextSummaryTriggerMode | None = None,
    fixed_upper_message_id: int | None = None,
    fixed_request_messages: list[InternalMessage] | None = None,
    summary_source_messages: Sequence[InternalMessage] = (),
    confirmed_input_tokens: int | None = None,
    model_id: str | None = None,
    protocol: str | None = None,
    channel_id: int | None = None,
    work_validity_checker: ContextSummaryWorkValidityChecker | None = None,
    lifecycle_event_callback: ContextSummaryLifecycleCallback | None = None,
    force: bool = False,
) -> ContextSummaryState:
    """对外协调总结执行、生命周期通知和任务阶段记录回收。"""
    lifecycle = ContextSummaryLifecycle(event_callback=lifecycle_event_callback)
    result_state: ContextSummaryState | None = None
    try:
        result_state = await _ensure_context_summary(
            db,
            session_id=session_id,
            uid=uid,
            profile=profile,
            cfg=cfg,
            before_id=before_id,
            current_message=current_message,
            context_window_k=context_window_k,
            max_tokens=max_tokens,
            reserved_tokens=reserved_tokens,
            tools=tools,
            safety_margin_tokens=safety_margin_tokens,
            frozen_user_message_ids=frozen_user_message_ids,
            trigger_mode=trigger_mode,
            fixed_upper_message_id=fixed_upper_message_id,
            fixed_request_messages=fixed_request_messages,
            summary_source_messages=summary_source_messages,
            confirmed_input_tokens=confirmed_input_tokens,
            model_id=model_id,
            protocol=protocol,
            channel_id=channel_id,
            work_validity_checker=work_validity_checker,
            lifecycle=lifecycle,
            force=force,
        )
        return result_state
    finally:
        if lifecycle.event_started:
            await emit_context_summary_lifecycle_event(
                lifecycle,
                event_type="context_summary_end",
                state=result_state,
            )
        if lifecycle.work_dedupe_key is not None:
            await cleanup_context_summary_work_safely(
                lifecycle.work_dedupe_key,
            )
