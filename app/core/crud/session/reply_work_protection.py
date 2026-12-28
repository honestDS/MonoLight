"""
会话回复工作的保留保护与清理条件构造，表达工作依赖及外部任务关联范围。
"""

from typing import Any

from sqlalchemy import JSON, String, and_, case, cast, exists, false, func, literal, or_, true, type_coerce
from sqlalchemy.orm import aliased
from sqlmodel import select

from app.core.constants import TERMINAL_WATCH_TOOL_NAME
from app.core.terminal.schemas import TERMINAL_SESSION_FINAL_STATUSES
from app.models.audit import AUDIT_TERMINAL_STATUSES, AuditRecord
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.session_reply_work_item import (
    SESSION_REPLY_ACTIVE_STATUSES,
    SESSION_REPLY_TERMINAL_STATUSES,
    SessionReplySourceType,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.models.subagent import SubagentToolCall, SubagentWork
from app.models.terminal_session import TerminalSession

_TERMINAL_STATUS_VALUES = [status.value for status in SESSION_REPLY_TERMINAL_STATUSES]


def _sqlite_background_task_cte() -> Any:
    # 构造 SQLite 外部任务关联数据集，供历史清理保留条件读取任务范围、状态与交付信息。
    background_task = BackgroundTask.__table__
    return (
        select(
            background_task.c.id.label("task_id"),
            background_task.c.uid.label("task_uid"),
            background_task.c.session_id.label("task_session_id"),
            background_task.c.profile_id.label("task_profile_id"),
            background_task.c.status.label("task_status"),
            background_task.c.auto_reply.label("task_auto_reply"),
            background_task.c.reply_status.label("task_reply_status"),
            background_task.c.extra["auto_terminal_watch"].as_boolean().label("auto_terminal_watch"),
            background_task.c.extra["origin_work_id"].as_integer().label("origin_work_id"),
            background_task.c.extra["origin_work_identity"].as_string().label("origin_work_identity"),
            background_task.c.extra["terminal_watch_deliveries"].as_string().label("terminal_watch_deliveries"),
            background_task.c.extra["reply_owner"]["status"].as_string().label("reply_owner_status"),
            background_task.c.extra["terminal_watch_subscription"].as_boolean().label("terminal_watch_subscription"),
        )
        .cte("cleanup_background_tasks", nesting=True)
        .prefix_with("MATERIALIZED", dialect="sqlite")
    )


def _sqlite_protected_work_ids() -> Any:
    # 表达 SQLite 外部任务待交付与可恢复关联的工作保留条件。
    work = SessionReplyWorkItem.__table__
    task = _sqlite_background_task_cte()
    task_scope = and_(
        task.c.task_uid == work.c.uid,
        task.c.task_session_id == work.c.session_id,
        task.c.task_profile_id == work.c.profile_id,
    )
    origin_match = and_(
        task.c.origin_work_id == work.c.id,
        task.c.origin_work_identity == work.c.dedupe_key,
    )

    def _waiting_slot_contains_task_id(field: str) -> Any:
        # 检查指定等待槽中的任务标识，形成外部任务关联条件。
        path = f"$.{field}"
        slot = func.json_each(work.c.execution_state, literal(path)).table_valued("value").alias()
        return exists(select(1).select_from(slot).where(func.json_extract(slot.c.value, literal("$.task_id")) == task.c.task_id).correlate(work, task))

    waiting_slot = or_(*(_waiting_slot_contains_task_id(field) for field in ("pending_tools", "terminal_watch_waits")))
    source_task_protection = or_(
        and_(
            task.c.task_status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
            task.c.auto_terminal_watch.is_not(True),
        ),
        and_(
            task.c.task_status.in_(
                [
                    BackgroundTaskStatus.PENDING,
                    BackgroundTaskStatus.RUNNING,
                    BackgroundTaskStatus.SUCCEEDED,
                    BackgroundTaskStatus.FAILED,
                ]
            ),
            task.c.task_auto_reply.is_(True),
            task.c.task_reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
            task.c.terminal_watch_deliveries.is_(None),
        ),
        and_(
            task.c.task_status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED, BackgroundTaskStatus.CANCELLED]),
            task.c.auto_terminal_watch.is_not(True),
            waiting_slot,
            or_(
                task.c.reply_owner_status.is_(None),
                task.c.reply_owner_status != "handled",
            ),
            or_(
                task.c.terminal_watch_subscription.is_not(True),
                task.c.task_status != BackgroundTaskStatus.CANCELLED,
            ),
        ),
    )
    source_work_ids = (
        select(work.c.id.label("work_id"))
        .select_from(work.join(task, and_(task_scope, origin_match)))
        .where(
            work.c.status.in_([SessionReplyWorkStatus.SUCCEEDED, SessionReplyWorkStatus.MERGED]),
            source_task_protection,
        )
        .correlate(None)
    )

    ledger = func.json_each(task.c.terminal_watch_deliveries).table_valued("key", "value").alias()
    ledger_delivery = type_coerce(ledger.c.value, JSON)
    ledger_work_ids = (
        select(work.c.id.label("work_id"))
        .select_from(work.join(task, task_scope).join(ledger, true()))
        .where(
            work.c.status.in_([SessionReplyWorkStatus.SUCCEEDED, SessionReplyWorkStatus.MERGED]),
            ledger.c.key == cast(work.c.id, String),
            ledger_delivery["identity"].as_string() == work.c.dedupe_key,
            ledger_delivery["consumed"].as_boolean().is_(False),
            task.c.task_status.in_(
                [
                    BackgroundTaskStatus.PENDING,
                    BackgroundTaskStatus.RUNNING,
                    BackgroundTaskStatus.SUCCEEDED,
                    BackgroundTaskStatus.FAILED,
                ]
            ),
            task.c.task_auto_reply.is_(True),
            task.c.task_reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
        )
        .correlate(None)
    )
    protected_work_ids = source_work_ids.union(ledger_work_ids).cte("cleanup_external_work_ids", nesting=True).prefix_with("MATERIALIZED", dialect="sqlite")
    return select(protected_work_ids.c.work_id).correlate(None)


def _mysql_external_task_protection(work: Any) -> Any:
    # 表达 MySQL 外部任务待交付与可恢复关联的工作保留条件。
    terminal_delivery_ledger = BackgroundTask.extra["terminal_watch_deliveries"]
    terminal_delivery_path = literal('$.terminal_watch_deliveries."') + cast(work.id, String) + literal('"')
    terminal_delivery = type_coerce(
        func.json_extract(
            BackgroundTask.extra,
            terminal_delivery_path,
        ),
        JSON,
    )
    terminal_delivery_identity = terminal_delivery["identity"].as_string()
    terminal_delivery_consumed = terminal_delivery["consumed"].as_boolean()
    origin_match = and_(
        BackgroundTask.extra["origin_work_id"].as_integer() == work.id,
        BackgroundTask.extra["origin_work_identity"].as_string() == work.dedupe_key,
    )
    pending_terminal_delivery = or_(
        and_(
            terminal_delivery_identity == work.dedupe_key,
            terminal_delivery_consumed.is_(False),
        ),
        and_(terminal_delivery_ledger.as_string().is_(None), origin_match),
    )
    task_scope = (
        BackgroundTask.uid == work.uid,
        BackgroundTask.session_id == work.session_id,
        BackgroundTask.profile_id == work.profile_id,
    )

    def _waiting_slot_contains_task_id(field: str) -> Any:
        # 检查指定等待槽中的任务标识，形成外部任务关联条件。
        path = f"$.{field}"
        return func.json_contains(work.execution_state, func.json_object("task_id", BackgroundTask.id), literal(path)) == 1

    waiting_slot = or_(*(_waiting_slot_contains_task_id(field) for field in ("pending_tools", "terminal_watch_waits")))
    active_origin_task = and_(
        BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
        BackgroundTask.extra["auto_terminal_watch"].as_boolean().is_not(True),
        origin_match,
    )
    replyable_external_task = and_(
        BackgroundTask.status.in_(
            [
                BackgroundTaskStatus.PENDING,
                BackgroundTaskStatus.RUNNING,
                BackgroundTaskStatus.SUCCEEDED,
                BackgroundTaskStatus.FAILED,
            ]
        ),
        BackgroundTask.auto_reply.is_(True),
        BackgroundTask.reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
        pending_terminal_delivery,
    )
    resumable_origin_task = and_(
        BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED, BackgroundTaskStatus.CANCELLED]),
        BackgroundTask.extra["auto_terminal_watch"].as_boolean().is_not(True),
        origin_match,
        waiting_slot,
        or_(
            BackgroundTask.extra["reply_owner"]["status"].as_string().is_(None),
            BackgroundTask.extra["reply_owner"]["status"].as_string() != "handled",
        ),
        or_(
            BackgroundTask.extra["terminal_watch_subscription"].as_boolean().is_not(True),
            BackgroundTask.status != BackgroundTaskStatus.CANCELLED,
        ),
    )
    external_task = (
        select(1)
        .select_from(BackgroundTask)
        .where(
            *task_scope,
            work.status.in_([SessionReplyWorkStatus.SUCCEEDED, SessionReplyWorkStatus.MERGED]),
            or_(active_origin_task, replyable_external_task, resumable_origin_task),
        )
        .correlate(work)
    )
    return exists(external_task)


def _external_task_protection(work: Any, *, dialect_name: str) -> Any:
    # 按数据库方言选择外部任务关联的工作保留条件。
    if dialect_name == "sqlite":
        return and_(
            work.status.in_([SessionReplyWorkStatus.SUCCEEDED, SessionReplyWorkStatus.MERGED]),
            work.id.in_(_sqlite_protected_work_ids()),
        )
    return _mysql_external_task_protection(work)


def reply_work_is_protected(work: Any, *, dialect_name: str) -> Any:
    # 汇总工作状态与占用、审计与确认执行、子代理、终端及外部任务依赖的保留条件。
    audit_record = (
        select(1)
        .select_from(AuditRecord)
        .where(
            AuditRecord.uid == work.uid,
            AuditRecord.session_id == work.session_id,
            AuditRecord.source_work_id == work.id,
            AuditRecord.status.not_in(AUDIT_TERMINAL_STATUSES),
        )
        .correlate(work)
    )
    active_audit_execution_work = aliased(SessionReplyWorkItem, name="active_audit_execution_work")
    audit_execution_work = (
        select(1)
        .select_from(active_audit_execution_work)
        .join(
            AuditRecord,
            and_(
                AuditRecord.source_work_id == work.id,
                AuditRecord.uid == work.uid,
                AuditRecord.session_id == work.session_id,
                active_audit_execution_work.source_id == cast(AuditRecord.id, String),
            ),
        )
        .where(
            active_audit_execution_work.uid == work.uid,
            active_audit_execution_work.session_id == work.session_id,
            active_audit_execution_work.profile_id == work.profile_id,
            active_audit_execution_work.status.in_([status.value for status in SESSION_REPLY_ACTIVE_STATUSES]),
            active_audit_execution_work.source_type == SessionReplySourceType.AUDIT_RECORD,
            active_audit_execution_work.work_type == SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
        )
        .correlate(work)
    )
    subagent_work = (
        select(1)
        .select_from(SubagentToolCall)
        .join(
            SubagentWork,
            and_(
                SubagentWork.child_work_id == SubagentToolCall.child_work_id,
                SubagentWork.subagent_id == SubagentToolCall.subagent_id,
            ),
        )
        .where(
            SubagentToolCall.parent_work_id == work.id,
            or_(
                SubagentToolCall.delivered.is_(False),
                SubagentWork.waiting_confirmation.is_(True),
                SubagentWork.result.is_(None),
            ),
        )
        .correlate(work)
    )
    active_creator_terminal_session = (
        select(1)
        .select_from(TerminalSession)
        .where(
            TerminalSession.creator_work_id == work.id,
            TerminalSession.creator_work_identity == work.dedupe_key,
            TerminalSession.uid == work.uid,
            TerminalSession.session_id == work.session_id,
            TerminalSession.profile_id == work.profile_id,
            or_(
                TerminalSession.status.not_in(TERMINAL_SESSION_FINAL_STATUSES),
                ~exists(
                    select(1)
                    .select_from(BackgroundTask)
                    .where(
                        BackgroundTask.uid == TerminalSession.uid,
                        BackgroundTask.session_id == TerminalSession.session_id,
                        BackgroundTask.profile_id == TerminalSession.profile_id,
                        BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                        BackgroundTask.extra["auto_terminal_watch"].as_boolean().is_(True),
                        BackgroundTask.extra["terminal_session_id"].as_string() == TerminalSession.terminal_session_id,
                    )
                    .correlate(TerminalSession)
                ),
            ),
        )
        .correlate(work)
    )
    # SQLite evaluates this uncorrelated IN once and CASE skips per-work terminal lookups on misses.
    creator_terminal_work_ids = select(TerminalSession.creator_work_id).where(TerminalSession.creator_work_id.is_not(None))
    creator_terminal_session_protection = case(
        (
            work.id.in_(creator_terminal_work_ids),
            exists(active_creator_terminal_session),
        ),
        else_=false(),
    )

    return or_(
        work.status.not_in(_TERMINAL_STATUS_VALUES),
        work.locked_by.is_not(None),
        work.lock_until.is_not(None),
        exists(audit_record),
        exists(audit_execution_work),
        exists(subagent_work),
        creator_terminal_session_protection,
        _external_task_protection(work, dialect_name=dialect_name),
    )


def _terminal_non_subagent_conditions() -> list[Any]:
    # 组合已结束普通工作的基础筛选条件。
    return [
        SessionReplyWorkItem.status.in_(_TERMINAL_STATUS_VALUES),
        SessionReplyWorkItem.subagent_id.is_(None),
    ]


def _completed_work_cleanup_conditions(*, dialect_name: str) -> list[Any]:
    # 组合已结束普通工作且关联已释放的清理条件。
    target_work = SessionReplyWorkItem.__table__.alias("cleanup_target_work")
    merged_into_active = (
        select(1)
        .select_from(target_work)
        .where(
            target_work.c.id == SessionReplyWorkItem.merged_into_id,
            SessionReplyWorkItem.status == SessionReplyWorkStatus.MERGED.value,
            target_work.c.uid == SessionReplyWorkItem.uid,
            target_work.c.session_id == SessionReplyWorkItem.session_id,
            target_work.c.status.in_([status.value for status in SESSION_REPLY_ACTIVE_STATUSES]),
        )
        .correlate(SessionReplyWorkItem)
    )
    return [
        *_terminal_non_subagent_conditions(),
        ~reply_work_is_protected(SessionReplyWorkItem, dialect_name=dialect_name),
        ~exists(merged_into_active),
    ]
