"""
协调已完成摘要阶段的分组合并、逐层归约和再次精炼，
管理阶段记录并校验实际压缩效果。
"""

import hashlib
import json
from dataclasses import dataclass

from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import (
    CONTEXT_WINDOW_TOKENS_PER_K,
    ERR_CONTEXT_SUMMARY_FINAL_RESULT_EMPTY,
    ERR_CONTEXT_SUMMARY_FINAL_STAGE_EMPTY,
    ERR_CONTEXT_SUMMARY_FINAL_STAGE_MULTIPLE,
    ERR_CONTEXT_SUMMARY_MODEL_NO_INPUT_BUDGET,
    ERR_CONTEXT_SUMMARY_MODELS_EXHAUSTED,
    ERR_CONTEXT_SUMMARY_REDUCTION_NO_INPUT_GROUPS,
    ERR_CONTEXT_SUMMARY_REDUCTION_STAGE_CONFLICT,
    ERR_CONTEXT_SUMMARY_REFINEMENT_LOWER_INVALID,
    ERR_CONTEXT_SUMMARY_STAGE_COMPLETION_FAILED,
    ERR_CONTEXT_SUMMARY_STAGE_INPUT_OVER_WINDOW,
    ERR_CONTEXT_SUMMARY_STAGE_NOT_REDUCED,
    ERR_CONTEXT_SUMMARY_WORK_INVALID_DURING,
)
from app.core.crud.context_summary.stage import context_summary_stage_crud
from app.core.exceptions import LLMRequestRejectedException, find_llm_request_rejection
from app.core.i18n import t
from app.core.utils.context_summary.common import (
    ContextSummaryOutputBudgetError,
    ContextSummaryWorkInvalidError,
    ContextSummaryWorkValidityChecker,
    build_context_summary_compress_prompt,
    build_context_summary_prompt,
    contains_context_summary_work_invalid,
    ensure_context_summary_work_valid,
    find_context_summary_output_budget_error,
)
from app.core.utils.context_summary.merge import (
    iter_completed_lower_stage_fragments,
    iter_lower_stage_merge_groups,
)
from app.core.utils.context_summary.model_call import (
    estimate_context_summary_prompt_tokens,
    estimate_context_summary_text_tokens,
)
from app.core.utils.context_summary.pipeline import (
    CONTEXT_SUMMARY_REORDER_WINDOW,
    SummaryFragmentInput,
    SummaryFragmentResult,
    run_bounded_fragment_pipeline,
)
from app.core.utils.context_summary.selection import (
    ContextSummaryModelSnapshot,
    select_context_summary_model,
)
from app.core.utils.dispatcher.helpers import format_exception_message
from app.models.context_summary_stage import (
    ContextSummaryFragment,
    ContextSummaryStage,
    ContextSummaryStageStatus,
)
from app.models.profile import Profile, ProfileConfig
from app.providers.database import AsyncSessionLocal


@dataclass(frozen=True)
class CompletedSummaryResult:
    content: str
    stage: ContextSummaryStage


def merge_fragment_prompt(fragment: SummaryFragmentInput) -> str:
    """组装已完成摘要片段的合并请求。"""
    return build_context_summary_prompt(
        summary_fragments=json.loads(fragment.content)["summary_fragments"],
    )


def build_reduction_stage_identity(
    *,
    lower_stage: ContextSummaryStage,
    model: ContextSummaryModelSnapshot,
    expected_fragment_count: int,
    refinement_index: int,
    max_group_tokens: int | None = None,
) -> tuple[str, str]:
    """根据下层阶段、模型和分组参数生成归约阶段标识。"""
    model_payload = json.dumps(
        {
            "channel_id": model.channel_id,
            "model_id": model.model_id,
            "priority": model.priority,
            "context_window_tokens": model.context_window_tokens,
            "max_output_tokens": model.max_output_tokens,
            "temperature": model.temperature,
            "top_p": model.top_p,
            "reasoning_effort": model.reasoning_effort,
            "safety_margin_tokens": model.safety_margin_tokens,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    model_key = hashlib.sha256(model_payload.encode("utf-8")).hexdigest()
    stage_payload_data = {
        "snapshot_key": lower_stage.snapshot_key,
        "lower_stage_key": lower_stage.stage_key,
        "model_key": model_key,
        "expected_fragment_count": expected_fragment_count,
        "refinement_index": refinement_index,
    }
    if max_group_tokens is not None:
        stage_payload_data["max_group_tokens"] = max_group_tokens
    stage_payload = json.dumps(
        stage_payload_data,
        sort_keys=True,
        separators=(",", ":"),
    )
    stage_key = hashlib.sha256(stage_payload.encode("utf-8")).hexdigest()
    return stage_key, model_key


async def measure_completed_stage_tokens(
    stage: ContextSummaryStage,
    *,
    model: ContextSummaryModelSnapshot,
) -> int:
    """按所选模型统计已完成阶段的摘要正文用量。"""
    total_tokens = 0
    async for fragment in iter_completed_lower_stage_fragments(
        work_dedupe_key=stage.work_dedupe_key,
        lower_stage_key=stage.stage_key,
    ):
        total_tokens += max(
            1,
            estimate_context_summary_text_tokens(model, fragment.content),
        )
    return total_tokens


async def measure_running_stage_tokens(stage: ContextSummaryStage) -> int:
    """汇总当前阶段已保存片段的用量。"""
    async with AsyncSessionLocal() as fragment_db:
        result = await fragment_db.execute(
            select(func.coalesce(func.sum(ContextSummaryFragment.token_count), 0)).where(
                ContextSummaryFragment.work_dedupe_key == stage.work_dedupe_key,
                ContextSummaryFragment.stage_key == stage.stage_key,
                ContextSummaryFragment.model_key == stage.model_key,
            )
        )
        return int(result.scalar_one())


async def read_single_completed_summary(stage: ContextSummaryStage) -> str:
    """校验最终阶段由单个完整片段组成并读取其正文。"""
    fragments = iter_completed_lower_stage_fragments(
        work_dedupe_key=stage.work_dedupe_key,
        lower_stage_key=stage.stage_key,
    )
    fragment = await anext(fragments, None)
    if fragment is None:
        raise RuntimeError(t(ERR_CONTEXT_SUMMARY_FINAL_STAGE_EMPTY))
    if await anext(fragments, None) is not None:
        raise RuntimeError(t(ERR_CONTEXT_SUMMARY_FINAL_STAGE_MULTIPLE))
    if not fragment.content:
        raise RuntimeError(t(ERR_CONTEXT_SUMMARY_FINAL_RESULT_EMPTY))
    return fragment.content


async def create_reduction_stage(
    *,
    lower_stage: ContextSummaryStage,
    model: ContextSummaryModelSnapshot,
    expected_fragment_count: int,
    refinement_index: int,
    max_group_tokens: int | None = None,
) -> ContextSummaryStage:
    """创建或复用关联下层摘要的归约阶段并复核阶段配置。"""
    stage_key, model_key = build_reduction_stage_identity(
        lower_stage=lower_stage,
        model=model,
        expected_fragment_count=expected_fragment_count,
        refinement_index=refinement_index,
        max_group_tokens=max_group_tokens,
    )
    stage = ContextSummaryStage(
        uid=lower_stage.uid,
        session_id=lower_stage.session_id,
        work_id=lower_stage.work_id,
        work_dedupe_key=lower_stage.work_dedupe_key,
        snapshot_key=lower_stage.snapshot_key,
        stage_key=stage_key,
        lower_stage_key=lower_stage.stage_key,
        model_key=model_key,
        channel_id=model.channel_id,
        model_id=model.model_id,
        context_window_k=max(1, model.context_window_tokens // CONTEXT_WINDOW_TOKENS_PER_K),
        max_output_tokens=model.max_output_tokens,
        safety_margin_tokens=model.safety_margin_tokens,
        expected_summary_message_id=lower_stage.expected_summary_message_id,
        expected_summary_revision=lower_stage.expected_summary_revision,
        expected_content_revision=lower_stage.expected_content_revision,
        snapshot_max_message_id=lower_stage.snapshot_max_message_id,
        persistent_summary_target_id=lower_stage.persistent_summary_target_id,
        expected_fragment_count=expected_fragment_count,
    )
    async with AsyncSessionLocal() as stage_db:
        persisted, _created = await context_summary_stage_crud.create_stage(
            stage_db,
            stage=stage,
        )
    if (
        persisted.lower_stage_key != lower_stage.stage_key
        or persisted.model_key != model_key
        or persisted.expected_fragment_count != expected_fragment_count
        or persisted.status
        not in {
            ContextSummaryStageStatus.RUNNING,
            ContextSummaryStageStatus.COMPLETED,
        }
        or persisted.succeeded_fragment_count > expected_fragment_count
        or (persisted.status == ContextSummaryStageStatus.COMPLETED and persisted.succeeded_fragment_count != expected_fragment_count)
    ):
        raise RuntimeError(t(ERR_CONTEXT_SUMMARY_REDUCTION_STAGE_CONFLICT))
    return persisted


async def execute_reduction_stage(
    *,
    lower_stage: ContextSummaryStage,
    model: ContextSummaryModelSnapshot,
    refinement_index: int,
    concurrency: int,
    work_validity_checker: ContextSummaryWorkValidityChecker | None = None,
) -> ContextSummaryStage:
    """按模型容量分组合并下层摘要、保存结果并校验缩减后标记阶段完成。"""
    from app.core.utils.context_summary.stage import (
        call_fixed_summary_model,
        invalidate_summary_stage,
        mark_summary_stage_completed,
        mark_summary_stage_failed,
        write_summary_fragment,
    )

    await ensure_context_summary_work_valid(work_validity_checker)
    empty_prompt = merge_fragment_prompt(
        SummaryFragmentInput(
            fragment_index=0,
            message_start_id=lower_stage.expected_summary_message_id or 1,
            message_end_id=lower_stage.persistent_summary_target_id,
            token_count=1,
            content=json.dumps(
                {"summary_fragments": []},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        )
    )
    max_group_tokens = model.input_budget_tokens - estimate_context_summary_prompt_tokens(model, empty_prompt) - 32
    if max_group_tokens <= 0:
        raise RuntimeError(t(ERR_CONTEXT_SUMMARY_MODEL_NO_INPUT_BUDGET, stage="reduction"))

    while True:
        next_max_group_tokens = max_group_tokens
        fragment_count = 0
        has_over_budget_group = False
        groups = iter_lower_stage_merge_groups(
            work_dedupe_key=lower_stage.work_dedupe_key,
            lower_stage_key=lower_stage.stage_key,
            max_group_tokens=max_group_tokens,
            first_group_index=0,
            token_counter=lambda text: estimate_context_summary_text_tokens(model, text),
        )
        async for group in groups:
            fragment_count += 1
            prompt_tokens = estimate_context_summary_prompt_tokens(
                model,
                merge_fragment_prompt(group),
            )
            if prompt_tokens > model.input_budget_tokens:
                has_over_budget_group = True
                next_max_group_tokens = min(
                    next_max_group_tokens,
                    group.token_count - (prompt_tokens - model.input_budget_tokens),
                )
        if fragment_count <= 0:
            raise RuntimeError(t(ERR_CONTEXT_SUMMARY_REDUCTION_NO_INPUT_GROUPS))
        if not has_over_budget_group:
            expected_fragment_count = fragment_count
            break
        await ensure_context_summary_work_valid(work_validity_checker)
        if next_max_group_tokens <= 0:
            raise RuntimeError(t(ERR_CONTEXT_SUMMARY_MODEL_NO_INPUT_BUDGET, stage="reduction"))
        max_group_tokens = next_max_group_tokens

    await ensure_context_summary_work_valid(work_validity_checker)
    stage = await create_reduction_stage(
        lower_stage=lower_stage,
        model=model,
        expected_fragment_count=expected_fragment_count,
        refinement_index=refinement_index,
        max_group_tokens=max_group_tokens,
    )
    first_fragment_index = stage.succeeded_fragment_count
    if stage.status == ContextSummaryStageStatus.COMPLETED:
        return stage

    groups = iter_lower_stage_merge_groups(
        work_dedupe_key=lower_stage.work_dedupe_key,
        lower_stage_key=lower_stage.stage_key,
        max_group_tokens=max_group_tokens,
        first_group_index=first_fragment_index,
        token_counter=lambda text: estimate_context_summary_text_tokens(model, text),
    )

    async def process_group(group: SummaryFragmentInput) -> SummaryFragmentResult:
        """复核任务资格和输入预算并生成单组摘要。"""
        await ensure_context_summary_work_valid(work_validity_checker)
        prompt = merge_fragment_prompt(group)
        if not model.accepts_prompt_tokens(estimate_context_summary_prompt_tokens(model, prompt)):
            raise RuntimeError(t(ERR_CONTEXT_SUMMARY_STAGE_INPUT_OVER_WINDOW, stage="reduction group"))
        generated = await call_fixed_summary_model(
            model=model,
            prompt=prompt,
            input_tokens=group.token_count,
        )
        return SummaryFragmentResult(
            fragment_index=group.fragment_index,
            message_start_id=group.message_start_id,
            message_end_id=group.message_end_id,
            content=generated,
            token_count=estimate_context_summary_text_tokens(model, generated),
        )

    try:
        if first_fragment_index < expected_fragment_count:
            await run_bounded_fragment_pipeline(
                fragments=groups,
                expected_fragment_count=expected_fragment_count,
                process_fragment=process_group,
                first_fragment_index=first_fragment_index,
                concurrency=concurrency,
                reorder_window=max(CONTEXT_SUMMARY_REORDER_WINDOW, concurrency - 1),
                persist_fragment=lambda result: write_summary_fragment(
                    stage=stage,
                    result=result,
                ),
            )
        await ensure_context_summary_work_valid(work_validity_checker)
        lower_tokens = await measure_completed_stage_tokens(
            lower_stage,
            model=model,
        )
        output_tokens = await measure_running_stage_tokens(stage)
        if output_tokens >= lower_tokens:
            raise RuntimeError(t(ERR_CONTEXT_SUMMARY_STAGE_NOT_REDUCED, stage="reduction"))
        if not await mark_summary_stage_completed(stage=stage):
            raise RuntimeError(t(ERR_CONTEXT_SUMMARY_STAGE_COMPLETION_FAILED, stage="reduction"))
    except Exception as exc:
        budget_error = find_context_summary_output_budget_error(exc)
        await mark_summary_stage_failed(
            stage=stage,
            error=format_exception_message(budget_error or exc),
        )
        await invalidate_summary_stage(stage=stage)
        if contains_context_summary_work_invalid(exc):
            raise ContextSummaryWorkInvalidError(t(ERR_CONTEXT_SUMMARY_WORK_INVALID_DURING, stage="reduction")) from exc
        rejection = find_llm_request_rejection(exc)
        if rejection is not None:
            raise rejection
        if budget_error is not None:
            raise budget_error
        raise

    return stage


async def reduce_completed_summary_stage_result(
    db: AsyncSession,
    *,
    profile: Profile,
    cfg: ProfileConfig,
    initial_stage: ContextSummaryStage,
    safety_margin_tokens: int,
    work_validity_checker: ContextSummaryWorkValidityChecker | None = None,
) -> CompletedSummaryResult:
    """逐层选择渠道合并摘要直至形成单片结果并返回阶段。"""
    lower_stage = initial_stage
    refinement_index = 0

    while True:
        await ensure_context_summary_work_valid(work_validity_checker)
        if lower_stage.expected_fragment_count == 1:
            return CompletedSummaryResult(
                content=await read_single_completed_summary(lower_stage),
                stage=lower_stage,
            )

        excluded_priorities: set[int] = set()
        last_model_error: LLMRequestRejectedException | ContextSummaryOutputBudgetError | None = None
        while True:
            await ensure_context_summary_work_valid(work_validity_checker)
            model = await select_context_summary_model(
                db,
                profile_id=profile.id,
                channel_config=cfg.channel.context_summary_channel,
                safety_margin_tokens=safety_margin_tokens,
                excluded_priorities=set(excluded_priorities),
                call_context=("context_summary" if not excluded_priorities else "context_summary_retry"),
            )
            if model is None or model.priority in excluded_priorities:
                if last_model_error is not None:
                    raise last_model_error
                raise RuntimeError(t(ERR_CONTEXT_SUMMARY_MODELS_EXHAUSTED, stage="reduction"))
            try:
                next_stage = await execute_reduction_stage(
                    lower_stage=lower_stage,
                    model=model,
                    refinement_index=refinement_index,
                    concurrency=cfg.other.context_summary_max_concurrency,
                    work_validity_checker=work_validity_checker,
                )
                break
            except ContextSummaryWorkInvalidError:
                raise
            except Exception as exc:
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

        lower_stage = next_stage
        refinement_index += 1


async def execute_refinement_stage(
    *,
    lower_stage: ContextSummaryStage,
    model: ContextSummaryModelSnapshot,
    refinement_index: int,
    work_validity_checker: ContextSummaryWorkValidityChecker | None = None,
) -> ContextSummaryStage:
    """对单片摘要执行再次精炼并保存通过缩减检查的阶段。"""
    from app.core.utils.context_summary.stage import (
        call_fixed_summary_model,
        invalidate_summary_stage,
        mark_summary_stage_completed,
        mark_summary_stage_failed,
        write_summary_fragment,
    )

    await ensure_context_summary_work_valid(work_validity_checker)
    lower_fragments = iter_completed_lower_stage_fragments(
        work_dedupe_key=lower_stage.work_dedupe_key,
        lower_stage_key=lower_stage.stage_key,
    )
    lower_fragment = await anext(lower_fragments, None)
    if lower_fragment is None or await anext(lower_fragments, None) is not None:
        raise RuntimeError(t(ERR_CONTEXT_SUMMARY_REFINEMENT_LOWER_INVALID))

    prompt = build_context_summary_compress_prompt(lower_fragment.content)
    prompt_tokens = estimate_context_summary_prompt_tokens(model, prompt)
    if not model.accepts_prompt_tokens(prompt_tokens):
        raise RuntimeError(t(ERR_CONTEXT_SUMMARY_STAGE_INPUT_OVER_WINDOW, stage="refinement"))

    await ensure_context_summary_work_valid(work_validity_checker)
    stage = await create_reduction_stage(
        lower_stage=lower_stage,
        model=model,
        expected_fragment_count=1,
        refinement_index=refinement_index,
    )
    if stage.status == ContextSummaryStageStatus.COMPLETED:
        return stage

    try:
        if stage.succeeded_fragment_count == 0:
            await ensure_context_summary_work_valid(work_validity_checker)
            generated = await call_fixed_summary_model(
                model=model,
                prompt=prompt,
                input_tokens=max(
                    1,
                    estimate_context_summary_text_tokens(model, lower_fragment.content),
                ),
            )
            await write_summary_fragment(
                stage=stage,
                result=SummaryFragmentResult(
                    fragment_index=0,
                    message_start_id=lower_fragment.message_start_id,
                    message_end_id=lower_fragment.message_end_id,
                    content=generated,
                    token_count=max(
                        1,
                        estimate_context_summary_text_tokens(model, generated),
                    ),
                ),
            )
        await ensure_context_summary_work_valid(work_validity_checker)
        output_tokens = await measure_running_stage_tokens(stage)
        lower_tokens = max(
            1,
            estimate_context_summary_text_tokens(model, lower_fragment.content),
        )
        if output_tokens >= lower_tokens:
            raise RuntimeError(t(ERR_CONTEXT_SUMMARY_STAGE_NOT_REDUCED, stage="refinement"))
        if not await mark_summary_stage_completed(stage=stage):
            raise RuntimeError(t(ERR_CONTEXT_SUMMARY_STAGE_COMPLETION_FAILED, stage="refinement"))
    except Exception as exc:
        await mark_summary_stage_failed(
            stage=stage,
            error=format_exception_message(exc),
        )
        await invalidate_summary_stage(stage=stage)
        if contains_context_summary_work_invalid(exc):
            raise ContextSummaryWorkInvalidError(t(ERR_CONTEXT_SUMMARY_WORK_INVALID_DURING, stage="refinement")) from exc
        raise

    return stage


async def refine_completed_summary_stage(
    db: AsyncSession,
    *,
    profile: Profile,
    cfg: ProfileConfig,
    lower_stage: ContextSummaryStage,
    safety_margin_tokens: int,
    refinement_index: int,
    work_validity_checker: ContextSummaryWorkValidityChecker | None = None,
) -> CompletedSummaryResult:
    """按渠道优先级精炼已完成阶段并返回摘要及阶段信息。"""
    excluded_priorities: set[int] = set()
    last_model_error: LLMRequestRejectedException | ContextSummaryOutputBudgetError | None = None
    while True:
        await ensure_context_summary_work_valid(work_validity_checker)
        model = await select_context_summary_model(
            db,
            profile_id=profile.id,
            channel_config=cfg.channel.context_summary_channel,
            safety_margin_tokens=safety_margin_tokens,
            excluded_priorities=set(excluded_priorities),
            call_context=("context_summary" if not excluded_priorities else "context_summary_retry"),
        )
        if model is None or model.priority in excluded_priorities:
            if last_model_error is not None:
                raise last_model_error
            raise RuntimeError(t(ERR_CONTEXT_SUMMARY_MODELS_EXHAUSTED, stage="refinement"))
        try:
            stage = await execute_refinement_stage(
                lower_stage=lower_stage,
                model=model,
                refinement_index=refinement_index,
                work_validity_checker=work_validity_checker,
            )
            return CompletedSummaryResult(
                content=await read_single_completed_summary(stage),
                stage=stage,
            )
        except ContextSummaryWorkInvalidError:
            raise
        except Exception as exc:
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


async def reduce_completed_summary_stage(
    db: AsyncSession,
    *,
    profile: Profile,
    cfg: ProfileConfig,
    initial_stage: ContextSummaryStage,
    safety_margin_tokens: int,
    work_validity_checker: ContextSummaryWorkValidityChecker | None = None,
) -> str:
    """通过逐层归约入口取得最终摘要正文。"""
    result = await reduce_completed_summary_stage_result(
        db,
        profile=profile,
        cfg=cfg,
        initial_stage=initial_stage,
        safety_margin_tokens=safety_margin_tokens,
        work_validity_checker=work_validity_checker,
    )
    return result.content
