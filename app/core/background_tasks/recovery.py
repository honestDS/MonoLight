"""
负责启动清理与过期后台任务、结果回传占用的恢复。同步审计、取消回执与检索缓存，具体记录更新由数据访问层执行。
"""

from app.core.confirmation import update_confirmation_message_status
from app.core.constants import ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN, ERR_BACKGROUND_TASK_LEASE_MAX_ATTEMPTS_EXCEEDED
from app.core.crud.profile.profile import profile_crud
from app.core.crud.session.external_work import external_work_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.task.background import background_task_crud
from app.core.i18n import t
from app.core.retrieval.chat_cache import refresh_chat_history_cache
from app.core.session.tool_cancellation import complete_cancelled_tool_results
from app.core.session_reply_queue.executor_audit import (
    _mark_audit_execution_unknown_reliably,
    get_bound_audit_execution,
)
from app.core.utils.time import get_local_time
from app.providers.database import AsyncSessionLocal


async def clear_background_tasks_on_startup() -> int:
    # 清理启动前遗留任务与挂起工作，同步审计、取消回执和缓存并返回处理总数。
    startup_at = get_local_time()
    error = t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN)
    async with AsyncSessionLocal() as db:
        startup_audit_record_ids = await background_task_crud.list_startup_audit_record_ids(db, before=startup_at)
        startup_work_items = await session_reply_work_item_crud.list_startup_cancellation_work_items(db, before=startup_at)
        background_task_count = await background_task_crud.clear_all_for_startup(db, before=startup_at, commit=False)
        reliably_handled_audit_record_ids: set[int] = set()

        for work in startup_work_items:
            binding = get_bound_audit_execution(work)
            if binding is None:
                continue
            audit_record_id, claim_token = binding
            marked = await _mark_audit_execution_unknown_reliably(
                db,
                audit_record_id=audit_record_id,
                claim_token=claim_token,
                error_reason=error,
                commit=False,
            )
            if marked:
                reliably_handled_audit_record_ids.add(audit_record_id)

        for audit_record_id in startup_audit_record_ids - reliably_handled_audit_record_ids:
            await update_confirmation_message_status(db, audit_record_id=audit_record_id, commit=False)

        summary_count = await session_reply_work_item_crud.cancel_background_tool_summaries(db, error=error, before=startup_at, commit=False)
        external_work_count = await external_work_crud.cancel_all_waiting(db, error=error, before=startup_at, commit=False)
        if summary_count or external_work_count:
            completion_scopes = sorted({(work.uid, work.session_id) for work in startup_work_items})
            for uid, session_id in completion_scopes:
                await complete_cancelled_tool_results(db, uid=uid, session_id=session_id)
        for uid in sorted({work.uid for work in startup_work_items}):
            await refresh_chat_history_cache(db, uid=uid)
        await db.commit()
    return background_task_count + summary_count + external_work_count


async def recover_pending_background_task_replies() -> int:
    # 将占用过期的结果回传恢复为待处理，返回恢复数量。
    async with AsyncSessionLocal() as db:
        return await background_task_crud.recover_expired_replies(db)


async def recover_pending_background_tasks() -> list[int]:
    # 按配置分页恢复过期任务占用，返回需要回传结果的任务编号。
    offset = 0
    limit = 100
    reply_task_ids: list[int] = []
    max_attempts_error = t(ERR_BACKGROUND_TASK_LEASE_MAX_ATTEMPTS_EXCEEDED)
    while True:
        async with AsyncSessionLocal() as db:
            profiles = await profile_crud.get_multi_all(db, skip=offset, limit=limit)
            for profile in profiles:
                reply_task_ids.extend(
                    await background_task_crud.requeue_expired_running(
                        db,
                        profile_id=profile.id,
                        max_attempts_error=max_attempts_error,
                    )
                )

        if len(profiles) < limit:
            return reply_task_ids
        offset += limit
