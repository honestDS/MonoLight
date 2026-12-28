"""
读取总结快照覆盖的持久化历史，统计替换输入用量，并按预算生成可续接的摘要分片。
"""

import json
from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_CONTEXT_SUMMARY_FRAGMENT_COUNT_MISMATCH,
    ERR_CONTEXT_SUMMARY_MESSAGE_ID_REQUIRED,
    ERR_VALUE_MUST_BE_NON_NEGATIVE,
)
from app.core.crud.session.message import message_crud
from app.core.i18n import t
from app.core.utils.context_messages import message_token_text
from app.core.utils.context_summary import common
from app.core.utils.context_summary.common import join_messages, serialize_message
from app.core.utils.context_summary.pipeline import SummaryFragmentInput, SummaryFragmentPlan, build_balanced_fragment_plan
from app.core.utils.context_summary.snapshot import CONTEXT_SUMMARY_SCAN_PAGE_SIZE, ContextSummarySnapshot, iter_persistent_summary_rounds
from app.core.utils.context_summary.split import SummarySourceUnit, iter_round_source_units
from app.core.utils.dispatcher.markdown_instruction import materialize_user_environment_prompts
from app.core.utils.dispatcher.session_todo_snapshot import strip_session_todo_snapshots
from app.core.utils.message_parser import is_tool_result_covered_by_summary, parse_db_messages_to_internal
from app.core.utils.tokenizer import estimate_tokens
from app.models.message import InternalMessage, MessageRole


def _request_message_token_text(message: InternalMessage) -> str:
    """按模型请求格式提取消息计量正文。"""
    if message.role == MessageRole.TOOL:
        message = materialize_user_environment_prompts([message])[0]
    return message_token_text(message)


async def measure_snapshot_history(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    snapshot: ContextSummarySnapshot,
    use_request_token_text: bool = False,
    model_id: str | None = None,
    protocol: str | None = None,
) -> tuple[int, int]:
    """汇总待总结历史和保留近期消息的 Token 用量及消息数。"""
    token_text = _request_message_token_text if use_request_token_text else serialize_message
    history_tokens = sum(
        estimate_tokens(
            token_text(message),
            model_id=model_id,
            protocol=protocol,
        )
        for message in snapshot.recent_messages
    )
    history_message_count = len(snapshot.recent_messages)
    async for round_messages in iter_persistent_summary_rounds(
        db,
        session_id=session_id,
        uid=uid,
        snapshot=snapshot,
    ):
        history_tokens += sum(
            estimate_tokens(
                token_text(message),
                model_id=model_id,
                protocol=protocol,
            )
            for message in round_messages
        )
        history_message_count += len(round_messages)
    return history_tokens, history_message_count


async def measure_complete_replacement_input(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    snapshot: ContextSummarySnapshot,
    existing_summary: str | None,
    page_size: int = CONTEXT_SUMMARY_SCAN_PAGE_SIZE,
    model_id: str | None = None,
    protocol: str | None = None,
) -> int:
    """统计已有摘要与本次覆盖历史的完整替换输入用量。"""
    total_tokens = common.estimate_summary_tokens(
        existing_summary,
        model_id=model_id,
        protocol=protocol,
    )
    target_id = snapshot.persistent_summary_target_id
    if target_id is None:
        return total_tokens

    if snapshot.late_cancelled_tool_results:
        total_tokens += sum(
            estimate_tokens(
                message_token_text(result),
                model_id=model_id,
                protocol=protocol,
            )
            for _source_id, result in snapshot.late_cancelled_tool_results
        )

    page_after_id = snapshot.expected_summary_message_id
    fixed_before_id = target_id + 1
    while True:
        page = await message_crud.get_history_forward_by_id(
            db,
            session_id=session_id,
            uid=uid,
            after_id=snapshot.expected_summary_message_id,
            before_id=fixed_before_id,
            page_after_id=page_after_id,
            limit=page_size,
        )
        if not page:
            break

        filtered_page = []
        for row in page:
            if is_tool_result_covered_by_summary(row, snapshot.expected_summary_message_id):
                continue
            filtered_page.append(row)
        parsed_page = strip_session_todo_snapshots(parse_db_messages_to_internal(filtered_page))
        total_tokens += sum(
            estimate_tokens(
                _request_message_token_text(message),
                model_id=model_id,
                protocol=protocol,
            )
            for message in parsed_page
        )
        if len(page) < page_size:
            break
        last_id = page[-1].id
        if last_id is None:
            break
        page_after_id = last_id

    return total_tokens


async def measure_persistent_history(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    snapshot: ContextSummarySnapshot,
    model_id: str | None = None,
    protocol: str | None = None,
) -> tuple[int, int]:
    """统计待总结持久化轮次的用量及消息数。"""
    total_tokens = 0
    message_count = 0
    async for round_messages in iter_persistent_summary_rounds(
        db,
        session_id=session_id,
        uid=uid,
        snapshot=snapshot,
    ):
        total_tokens += sum(
            estimate_tokens(
                serialize_message(message),
                model_id=model_id,
                protocol=protocol,
            )
            for message in round_messages
        )
        message_count += len(round_messages)
    return total_tokens, message_count


async def iter_persistent_summary_source_units(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    snapshot: ContextSummarySnapshot,
    max_unit_tokens: int,
    model_id: str | None = None,
    protocol: str | None = None,
) -> AsyncIterator[SummarySourceUnit]:
    """按轮次和预算产出原始片段并衔接覆盖范围。"""
    expected_id = snapshot.expected_summary_message_id or 0
    target_id = snapshot.persistent_summary_target_id or 0
    excluded_ids = tuple(sorted(message_id for message_id in snapshot.model_excluded_message_ids if expected_id < message_id <= target_id))
    covered_through_id = expected_id
    extended_source_range: tuple[int, int, int] | None = None

    async for round_messages in iter_persistent_summary_rounds(
        db,
        session_id=session_id,
        uid=uid,
        snapshot=snapshot,
    ):
        round_content = join_messages(round_messages)
        serialized_token_floor = sum(
            max(
                1,
                estimate_tokens(
                    serialize_message(message),
                    model_id=model_id,
                    protocol=protocol,
                ),
            )
            for message in round_messages
        )
        round_tokens = max(
            serialized_token_floor,
            max(
                1,
                estimate_tokens(
                    round_content,
                    model_id=model_id,
                    protocol=protocol,
                ),
            ),
        )
        if round_tokens <= max_unit_tokens:
            start_id = round_messages[0].id
            end_id = round_messages[-1].id
            if start_id is None or end_id is None:
                raise RuntimeError(t(ERR_CONTEXT_SUMMARY_MESSAGE_ID_REQUIRED))
            source_units = (
                SummarySourceUnit(
                    message_start_id=start_id,
                    message_end_id=end_id,
                    token_count=round_tokens,
                    content=round_content,
                ),
            )
        else:
            source_units = iter_round_source_units(
                round_messages,
                max_unit_tokens=max_unit_tokens,
                model_id=model_id,
                protocol=protocol,
            )

        for unit in source_units:
            original_range = (unit.message_start_id, unit.message_end_id)
            if extended_source_range is not None and original_range == extended_source_range[:2]:
                coverage_start_id = extended_source_range[2]
            else:
                excluded_before_unit = tuple(message_id for message_id in excluded_ids if covered_through_id < message_id < unit.message_start_id)
                coverage_start_id = min(excluded_before_unit, default=unit.message_start_id)
                extended_source_range = (
                    unit.message_start_id,
                    unit.message_end_id,
                    coverage_start_id,
                )
            yield SummarySourceUnit(
                message_start_id=coverage_start_id,
                message_end_id=unit.message_end_id,
                token_count=unit.token_count,
                content=unit.content,
            )
            covered_through_id = max(covered_through_id, unit.message_end_id)


async def iter_grouped_summary_source_units(
    units: AsyncIterator[SummarySourceUnit],
    *,
    plan: SummaryFragmentPlan,
    first_fragment_index: int = 0,
    existing_summary: str | None = None,
) -> AsyncIterator[SummaryFragmentInput]:
    """依分片计划分组原始片段并从指定位置产出。"""
    if first_fragment_index < 0:
        raise ValueError(t(ERR_VALUE_MUST_BE_NON_NEGATIVE, field="first_fragment_index"))
    if first_fragment_index > plan.fragment_count:
        raise ValueError(t(ERR_VALUE_MUST_BE_NON_NEGATIVE, field="first_fragment_index"))

    fragment_index = 0
    pending_units: list[SummarySourceUnit] = []
    pending_tokens = 0
    planned_unit_count = plan.unit_counts[0] if plan.unit_counts else 0

    def build_fragment() -> SummaryFragmentInput:
        """合并当前组消息并在首片附带已有摘要。"""
        chunks = []
        for unit in pending_units:
            chunks.extend(json.loads(unit.content)["message_chunks"])
        return SummaryFragmentInput(
            fragment_index=fragment_index,
            message_start_id=pending_units[0].message_start_id,
            message_end_id=pending_units[-1].message_end_id,
            token_count=pending_tokens,
            content=json.dumps(
                {"message_chunks": chunks},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            existing_summary=existing_summary if fragment_index == 0 else None,
        )

    async for unit in units:
        if fragment_index >= plan.fragment_count:
            raise RuntimeError(t(ERR_CONTEXT_SUMMARY_FRAGMENT_COUNT_MISMATCH))
        pending_units.append(unit)
        pending_tokens += unit.token_count
        if len(pending_units) == planned_unit_count:
            if pending_tokens != plan.token_counts[fragment_index]:
                raise RuntimeError(t(ERR_CONTEXT_SUMMARY_FRAGMENT_COUNT_MISMATCH))
            if fragment_index >= first_fragment_index:
                yield build_fragment()
            fragment_index += 1
            pending_units = []
            pending_tokens = 0
            if fragment_index < plan.fragment_count:
                planned_unit_count = plan.unit_counts[fragment_index]

    if pending_units or fragment_index != plan.fragment_count:
        raise RuntimeError(t(ERR_CONTEXT_SUMMARY_FRAGMENT_COUNT_MISMATCH))


async def build_summary_fragment_plan(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    snapshot: ContextSummarySnapshot,
    max_fragment_tokens: int,
    model_id: str | None = None,
    protocol: str | None = None,
) -> SummaryFragmentPlan:
    """测量来源片段并构建均衡分片计划。"""
    units = iter_persistent_summary_source_units(
        db,
        session_id=session_id,
        uid=uid,
        snapshot=snapshot,
        max_unit_tokens=max_fragment_tokens,
        model_id=model_id,
        protocol=protocol,
    )
    unit_token_counts = [unit.token_count async for unit in units]
    return build_balanced_fragment_plan(
        unit_token_counts,
        max_fragment_tokens=max_fragment_tokens,
    )


async def iter_summary_fragments(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    snapshot: ContextSummarySnapshot,
    existing_summary: str | None,
    plan: SummaryFragmentPlan,
    max_fragment_tokens: int,
    first_fragment_index: int = 0,
    model_id: str | None = None,
    protocol: str | None = None,
) -> AsyncIterator[SummaryFragmentInput]:
    """按快照与计划读取并产出可续接的总结输入片段。"""
    units = iter_persistent_summary_source_units(
        db,
        session_id=session_id,
        uid=uid,
        snapshot=snapshot,
        max_unit_tokens=max_fragment_tokens,
        model_id=model_id,
        protocol=protocol,
    )
    async for fragment in iter_grouped_summary_source_units(
        units,
        plan=plan,
        first_fragment_index=first_fragment_index,
        existing_summary=existing_summary,
    ):
        yield fragment
