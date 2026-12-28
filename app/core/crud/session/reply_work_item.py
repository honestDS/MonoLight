"""
会话回复与独立工作的入队、领取、队列序号、并发筛选、租约、检查点及恢复/历史清理数据访问；执行与交付由上层承接。
"""

import asyncio
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import JSON, String, and_, case, cast, delete, exists, false, func, literal, or_, true, type_coerce, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased
from sqlmodel import select

from app.core.constants import (
    ERR_SESSION_REPLY_AUDIT_EXECUTION_UNKNOWN,
    ERR_SESSION_REPLY_CHECKPOINT_INVALID,
    ERR_SESSION_REPLY_DEDUPLICATION_FAILED,
    ERR_SESSION_REPLY_LEASE_LOST,
    SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY,
    SESSION_REPLY_CLEANUP_BATCH_SIZE,
    SESSION_REPLY_NON_OUTPUT_EVENTS,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    SESSION_REPLY_WORK_RETENTION_LIMIT,
    TERMINAL_WATCH_TOOL_NAME,
)
from app.core.crud.session.reply_checkpoint_message import session_reply_checkpoint_message_crud
from app.core.crud.session.subagent_revision import bump_subagent_board_revisions
from app.core.i18n import t
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.core.terminal.schemas import TERMINAL_SESSION_FINAL_STATUSES
from app.core.utils.time import get_local_time
from app.models.audit import AUDIT_TERMINAL_STATUSES, AuditRecord
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.message import Message, MessageRole, MessageType
from app.models.session import ChatSession
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SESSION_REPLY_ACTIVE_STATUSES,
    SESSION_REPLY_TERMINAL_STATUSES,
    SessionReplyCheckpointMessageReference,
    SessionReplySequence,
    SessionReplySourceType,
    SessionReplyWorkCategory,
    SessionReplyWorkCheckpoint,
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


def _work_category_expression(table: Any) -> Any:
    # 表达工作分类的数据库筛选条件。
    return case(
        (
            table.c.work_type == SessionReplyWorkType.AGENT_WORK,
            case(
                (
                    table.c.source_type == SessionReplySourceType.PARENT_WORK,
                    SessionReplyWorkCategory.SUBAGENT.value,
                ),
                else_=SessionReplyWorkCategory.SCHEDULED_TASK.value,
            ),
        ),
        else_=func.coalesce(
            table.c.execution_state["work_category"].as_string(),
            SessionReplyWorkCategory.FOREGROUND.value,
        ),
    )


def _dispatch_scope_conditions(
    *,
    session_ids: set[str] | None,
    profile_ids: set[int] | None,
) -> list[Any]:
    # 表达指定调度范围的数据库筛选条件。
    if session_ids is None and profile_ids is None:
        return []
    conditions: list[Any] = []
    if session_ids:
        conditions.append(SessionReplyWorkItem.session_id.in_(session_ids))
    if profile_ids:
        conditions.append(SessionReplyWorkItem.profile_id.in_(profile_ids))
    if not conditions:
        return [false()]
    return [or_(*conditions)]


def _is_subagent_board_review() -> Any:
    # 读取子代理看板复核标记的数据库筛选条件。
    return SessionReplyWorkItem.execution_state["subagent_board_review_pending"].as_boolean().is_(True)


async def _bump_subagent_board_revision_for_work(db: AsyncSession, work_id: int) -> None:
    # 更新指定工作的子代理看板版本。
    result = await db.execute(
        select(SessionReplyWorkItem.session_id).where(
            SessionReplyWorkItem.id == work_id,
            SessionReplyWorkItem.subagent_id.is_not(None),
        )
    )
    session_id = result.scalar_one_or_none()
    if session_id is None:
        return
    await bump_subagent_board_revisions(db, [session_id])


async def _notify_work_change(
    db: AsyncSession,
    *,
    work_id: int | None = None,
    uid: str | None = None,
    session_id: str | None = None,
    profile_id: int | None = None,
    event: str = "capacity",
) -> None:
    # 登记工作变更通知，交由事务提交后发送。
    resource_type: str | None = None
    resource_id: int | None = None
    work_scope = None
    if work_id is not None:
        resource_type = "session_reply_work"
        resource_id = work_id
    if work_id is not None and (uid is None or session_id is None):
        result = await db.execute(select(SessionReplyWorkItem.uid, SessionReplyWorkItem.session_id).where(SessionReplyWorkItem.id == work_id))
        work_scope = result.first()
    if work_scope is not None:
        uid, session_id = work_scope
    notify_after_commit(
        db,
        NotificationTopic.SESSION_REPLY,
        event=event,
        resource_type=resource_type,
        resource_id=resource_id,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
    )


@dataclass(frozen=True)
class SessionReplyCleanupResult:
    work_items: int = 0
    stream_events: int = 0
    private_messages: int = 0
    sequences: int = 0
    checkpoint_messages: int = 0
    checkpoints: int = 0

    @property
    def total(self) -> int:
        # 汇总本次清理涉及的各类数据数量。
        return self.work_items + self.stream_events + self.private_messages + self.sequences + self.checkpoint_messages + self.checkpoints


class CRUDSessionReplyWorkItem:
    async def get(self, db: AsyncSession, work_id: int) -> SessionReplyWorkItem | None:
        # 按工作编号读取会话回复工作记录。
        result = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.id == work_id))
        return result.scalars().first()

    async def _get_checkpoint_payload(self, db: AsyncSession, work_id: int) -> dict[str, Any] | None:
        # 按工作编号读取检查点存储正文与消息引用。
        result = await db.execute(select(SessionReplyWorkCheckpoint.checkpoint).where(SessionReplyWorkCheckpoint.work_id == work_id))
        return result.scalar_one_or_none()

    async def _save_checkpoint_payload(self, db: AsyncSession, work_id: int, checkpoint: dict[str, Any]) -> None:
        # 按工作编号保存检查点正文与消息引用。
        existing_checkpoint = await self._get_checkpoint_payload(db, work_id)
        if existing_checkpoint is None:
            db.add(SessionReplyWorkCheckpoint(work_id=work_id, checkpoint=checkpoint))
            await db.flush()
            return
        if existing_checkpoint == checkpoint:
            return
        await db.execute(update(SessionReplyWorkCheckpoint).where(SessionReplyWorkCheckpoint.work_id == work_id).values(checkpoint=checkpoint))

    async def get_checkpoint(self, db: AsyncSession, work_id: int) -> dict[str, Any] | None:
        # 读取检查点并恢复其中的消息正文。
        checkpoint = await self._get_checkpoint_payload(db, work_id)
        if checkpoint is None:
            return None
        restored_checkpoint = deepcopy(checkpoint)
        message_keys: list[str] = []
        message_group_lengths: list[int] = []
        message_ids: list[int] = []
        for key in ("messages", "turn_messages"):
            if key not in restored_checkpoint:
                continue
            group_ids = restored_checkpoint[key]
            message_keys.append(key)
            message_group_lengths.append(len(group_ids))
            for message_id in group_ids:
                message_ids.append(message_id)
        if message_keys:
            loaded_messages = await session_reply_checkpoint_message_crud.load_messages(db, work_id, message_ids)
            offset = 0
            for index, key in enumerate(message_keys):
                group_length = message_group_lengths[index]
                restored_checkpoint[key] = loaded_messages[offset : offset + group_length]
                offset += group_length
        return restored_checkpoint

    async def get_checkpoint_metadata(self, db: AsyncSession, work_id: int) -> dict[str, Any] | None:
        # 读取检查点状态元数据，消息正文由完整检查点读取接口承接。
        checkpoint = await self._get_checkpoint_payload(db, work_id)
        if checkpoint is None:
            return None
        metadata: dict[str, Any] = {}
        for key, value in deepcopy(checkpoint).items():
            if key not in ("messages", "turn_messages"):
                metadata[key] = value
        return metadata

    async def save_checkpoint(self, db: AsyncSession, work_id: int, checkpoint: dict[str, Any]) -> None:
        # 保存检查点正文，复用消息表存储其中的消息内容。
        # 调用方须在同一事务内先完成工作行条件写入或持有行锁，以串行化多执行者更新。
        lightweight_checkpoint: dict[str, Any] = {}
        message_keys: list[str] = []
        message_groups: list[list[dict[str, Any]]] = []
        for key, value in checkpoint.items():
            if key == "messages" or key == "turn_messages":
                if not isinstance(value, list):
                    raise ValueError(t(ERR_SESSION_REPLY_CHECKPOINT_INVALID))
                message_keys.append(key)
                message_groups.append(value)
            else:
                lightweight_checkpoint[key] = deepcopy(value)

        message_id_groups = await session_reply_checkpoint_message_crud.save_groups(
            db,
            work_id,
            "checkpoint",
            message_groups,
        )
        for index, key in enumerate(message_keys):
            lightweight_checkpoint[key] = message_id_groups[index]
        await self._save_checkpoint_payload(db, work_id, lightweight_checkpoint)

    async def save_checkpoint_metadata(self, db: AsyncSession, work_id: int, metadata: dict[str, Any]) -> None:
        # 保存检查点元数据并保留既有正文引用。
        if "messages" in metadata or "turn_messages" in metadata:
            raise ValueError(t(ERR_SESSION_REPLY_CHECKPOINT_INVALID))

        existing_checkpoint = await self._get_checkpoint_payload(db, work_id)
        lightweight_checkpoint: dict[str, Any] = {}
        if existing_checkpoint is not None:
            for key in ("messages", "turn_messages"):
                if key in existing_checkpoint:
                    lightweight_checkpoint[key] = deepcopy(existing_checkpoint[key])
        for key, value in metadata.items():
            lightweight_checkpoint[key] = deepcopy(value)
        await self._save_checkpoint_payload(db, work_id, lightweight_checkpoint)

    async def save_frozen_context(self, db: AsyncSession, work_id: int, messages: list[dict[str, Any]]) -> list[int]:
        # 保存冻结上下文消息并返回消息编号。
        message_id_groups = await session_reply_checkpoint_message_crud.save_groups(db, work_id, "frozen", [messages])
        return message_id_groups[0]

    async def get_frozen_context(self, db: AsyncSession, work: SessionReplyWorkItem) -> list[dict[str, Any]] | None:
        # 读取工作记录关联的冻结消息正文。
        execution_state = work.execution_state if isinstance(work.execution_state, dict) else {}
        if "frozen_context_message_ids" not in execution_state:
            return None
        return await session_reply_checkpoint_message_crud.load_messages(
            db,
            work.id,
            execution_state["frozen_context_message_ids"],
        )

    async def delete_checkpoint(self, db: AsyncSession, work_id: int) -> None:
        # 删除工作检查点正文及消息引用。
        # 调用方须在同一事务内先完成工作行条件写入或持有行锁，以串行化多执行者更新。
        await db.execute(delete(SessionReplyWorkCheckpoint).where(SessionReplyWorkCheckpoint.work_id == work_id))
        await session_reply_checkpoint_message_crud.delete_references(db, work_id, "checkpoint")

    async def get_audit_source_work(
        self,
        db: AsyncSession,
        *,
        audit_record_id: int,
        uid: str,
        session_id: str,
        profile_id: int,
    ) -> SessionReplyWorkItem | None:
        # 按审计记录、用户会话与配置范围读取来源工作。
        result = await db.execute(
            select(SessionReplyWorkItem)
            .join(AuditRecord, AuditRecord.source_work_id == SessionReplyWorkItem.id)
            .where(
                AuditRecord.id == audit_record_id,
                AuditRecord.uid == uid,
                AuditRecord.session_id == session_id,
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.profile_id == profile_id,
            )
        )
        return result.scalars().first()

    async def get_message_work_id(self, db: AsyncSession, work: SessionReplyWorkItem) -> int | None:
        # 返回本次工作存储消息的归属范围。
        if work.work_type == SessionReplyWorkType.AGENT_WORK:
            return work.id
        if work.work_type != SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION or work.source_type != SessionReplySourceType.AUDIT_RECORD:
            return None
        try:
            audit_record_id = int(work.source_id)
        except (TypeError, ValueError):
            return None

        result = await db.execute(
            select(Message.work_id)
            .join(AuditRecord, AuditRecord.source_assistant_message_id == Message.id)
            .where(
                AuditRecord.id == audit_record_id,
                AuditRecord.uid == work.uid,
                AuditRecord.session_id == work.session_id,
                Message.uid == work.uid,
                Message.session_id == work.session_id,
                Message.role == MessageRole.ASSISTANT,
                Message.type == MessageType.TOOL_CALL,
                Message.profile_id == work.profile_id,
                Message.work_id.is_not(None),
            )
        )
        return work.id if result.scalar() is not None else None

    async def get_by_dedupe_key(self, db: AsyncSession, dedupe_key: str) -> SessionReplyWorkItem | None:
        # 按去重键读取会话回复工作记录。
        result = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.dedupe_key == dedupe_key))
        return result.scalars().first()

    async def get_by_ids(self, db: AsyncSession, work_ids: set[int]) -> list[SessionReplyWorkItem]:
        # 按工作编号集合读取会话回复工作记录。
        if not work_ids:
            return []
        result = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.id.in_(work_ids)))
        return list(result.scalars().all())

    async def get_by_input_message(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        message_id: int,
    ) -> SessionReplyWorkItem | None:
        # 按用户会话与输入消息读取对应工作记录。
        result = await db.execute(
            select(SessionReplyWorkItem).where(
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                or_(
                    and_(
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.FOREGROUND_REPLY,
                        SessionReplyWorkItem.source_type == SessionReplySourceType.USER_MESSAGE,
                        SessionReplyWorkItem.source_id == str(message_id),
                    ),
                    and_(
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                        SessionReplyWorkItem.execution_state["decision_message_id"].as_integer() == message_id,
                    ),
                ),
            )
        )
        return result.scalars().first()

    async def has_active_interactive_work(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
    ) -> bool:
        # 查询用户会话中处于活动状态的前台回复与已确认工具工作。
        result = await db.execute(
            select(SessionReplyWorkItem.id)
            .where(
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.work_type.in_(
                    [
                        SessionReplyWorkType.FOREGROUND_REPLY,
                        SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                    ]
                ),
                SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
            )
            .limit(1)
        )
        return result.scalar() is not None

    async def list_active_interactive_scopes(self, db: AsyncSession) -> list[tuple[str, str]]:
        # 按工作分类与运行状态读取活跃交互工作的用户会话范围。
        result = await db.execute(
            select(SessionReplyWorkItem.uid, SessionReplyWorkItem.session_id)
            .where(
                SessionReplyWorkItem.subagent_id.is_(None),
                SessionReplyWorkItem.work_type.in_(
                    [
                        SessionReplyWorkType.FOREGROUND_REPLY,
                        SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                    ]
                ),
                SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
                _work_category_expression(SessionReplyWorkItem.__table__) == SessionReplyWorkCategory.FOREGROUND.value,
            )
            .distinct()
        )
        return [(uid, session_id) for uid, session_id in result.all()]

    async def list_recent_http_for_sessions(
        self,
        db: AsyncSession,
        *,
        uid: str,
        is_admin: bool = False,
        session_ids: list[str],
        limit_per_session: int = 30,
    ) -> list[SessionReplyWorkItem]:
        # 按 HTTP 消息来源、用户会话、工作状态与队列序号读取近期交互工作。
        if not session_ids:
            return []

        common_conditions = [
            SessionReplyWorkItem.session_id.in_(session_ids),
            SessionReplyWorkItem.work_type.in_(
                [
                    SessionReplyWorkType.FOREGROUND_REPLY,
                    SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                ]
            ),
            SessionReplyWorkItem.execution_state["message_source"].as_string() == "http",
        ]
        if not is_admin:
            common_conditions.append(SessionReplyWorkItem.uid == uid)
        terminal_ranked = (
            select(
                SessionReplyWorkItem.id.label("work_id"),
                func.row_number()
                .over(
                    partition_by=SessionReplyWorkItem.session_id,
                    order_by=SessionReplyWorkItem.sequence_no.desc(),
                )
                .label("terminal_row_number"),
            )
            .where(
                *common_conditions,
                SessionReplyWorkItem.status.in_(SESSION_REPLY_TERMINAL_STATUSES),
                SessionReplyWorkItem.updated_at >= get_local_time() - timedelta(hours=24),
            )
            .subquery()
        )
        result = await db.execute(
            select(SessionReplyWorkItem)
            .where(
                *common_conditions,
                or_(
                    SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
                    SessionReplyWorkItem.id.in_(select(terminal_ranked.c.work_id).where(terminal_ranked.c.terminal_row_number <= limit_per_session)),
                ),
            )
            .order_by(SessionReplyWorkItem.session_id.desc(), SessionReplyWorkItem.sequence_no.desc())
        )
        return list(result.scalars().all())

    async def get_next_for_session_resume(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        history_message_id: int,
        after_sequence_no: int,
        interactive_only: bool = False,
    ) -> SessionReplyWorkItem | None:
        # 按用户会话、历史消息、工作状态与队列序号读取可恢复工作。
        unseen_turn = exists(
            select(SessionReplyStreamEvent.id).where(
                SessionReplyStreamEvent.work_id == SessionReplyWorkItem.id,
                SessionReplyStreamEvent.event["type"].as_string() == "turn_end",
                SessionReplyStreamEvent.event["message_id"].as_integer() > history_message_id,
            )
        )
        conditions = [
            SessionReplyWorkItem.uid == uid,
            SessionReplyWorkItem.session_id == session_id,
            SessionReplyWorkItem.sequence_no > after_sequence_no,
            SessionReplyWorkItem.status != SessionReplyWorkStatus.MERGED,
        ]
        visibility_conditions = [
            SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
            SessionReplyWorkItem.result_message_id > history_message_id,
            unseen_turn,
        ]
        if interactive_only:
            conditions.append(
                SessionReplyWorkItem.work_type.in_(
                    [
                        SessionReplyWorkType.FOREGROUND_REPLY,
                        SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                    ]
                )
            )
            visibility_conditions.append(
                and_(
                    SessionReplyWorkItem.status == SessionReplyWorkStatus.CANCELLED,
                    SessionReplyWorkItem.result_message_id.is_(None),
                )
            )
        result = await db.execute(select(SessionReplyWorkItem).where(*conditions, or_(*visibility_conditions)).order_by(SessionReplyWorkItem.sequence_no, SessionReplyWorkItem.id).limit(1))
        return result.scalars().first()

    async def allocate_sequence_no(self, db: AsyncSession, session_id: str) -> int:
        # 原子分配会话队列序号。
        now = get_local_time()
        statement = (
            sqlite_insert(SessionReplySequence)
            .values(session_id=session_id, next_sequence_no=2, updated_at=now)
            .on_conflict_do_update(
                index_elements=[SessionReplySequence.session_id],
                set_={
                    "next_sequence_no": SessionReplySequence.next_sequence_no + 1,
                    "updated_at": now,
                },
            )
            .returning(SessionReplySequence.next_sequence_no)
        )
        result = await db.execute(statement)
        return int(result.scalar_one()) - 1

    async def has_pending_user_input(self, db: AsyncSession, *, uid: str, session_id: str) -> bool:
        # 按用户会话与前台分类读取待处理用户输入。
        result = await db.execute(
            select(SessionReplyWorkItem.id)
            .where(
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.work_type == SessionReplyWorkType.FOREGROUND_REPLY,
                SessionReplyWorkItem.source_type == SessionReplySourceType.USER_MESSAGE,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.READY_FOR_LLM,
                SessionReplyWorkItem.input_message_ids.is_(None),
                _work_category_expression(SessionReplyWorkItem.__table__) == SessionReplyWorkCategory.FOREGROUND.value,
            )
            .limit(1)
        )
        return result.scalar() is not None

    async def defer_ready_board_reviews(self, db: AsyncSession, *, uid: str, session_id: str) -> None:
        # 将复核工作排到用户输入之后，更新其队列序号。
        pending_user_input = SessionReplyWorkItem.__table__.alias("pending_user_input")
        pending_user_input_category = _work_category_expression(pending_user_input)
        max_pending_user_input_sequence = (
            select(func.max(pending_user_input.c.sequence_no))
            .where(
                pending_user_input.c.uid == uid,
                pending_user_input.c.session_id == session_id,
                pending_user_input.c.work_type == SessionReplyWorkType.FOREGROUND_REPLY,
                pending_user_input.c.source_type == SessionReplySourceType.USER_MESSAGE,
                pending_user_input.c.status == SessionReplyWorkStatus.READY_FOR_LLM,
                pending_user_input.c.input_message_ids.is_(None),
                pending_user_input_category == SessionReplyWorkCategory.FOREGROUND.value,
            )
            .scalar_subquery()
        )
        result = await db.execute(
            select(SessionReplyWorkItem.id)
            .where(
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.READY_FOR_LLM,
                _work_category_expression(SessionReplyWorkItem.__table__) == SessionReplyWorkCategory.FOREGROUND.value,
                _is_subagent_board_review(),
                SessionReplyWorkItem.sequence_no < max_pending_user_input_sequence,
            )
            .order_by(SessionReplyWorkItem.sequence_no)
        )
        for work_id in result.scalars().all():
            sequence_no = await self.allocate_sequence_no(db, session_id)
            await db.execute(
                update(SessionReplyWorkItem)
                .where(
                    SessionReplyWorkItem.id == work_id,
                    SessionReplyWorkItem.status == SessionReplyWorkStatus.READY_FOR_LLM,
                )
                .values(sequence_no=sequence_no, updated_at=get_local_time())
            )

    async def yield_board_review(
        self,
        db: AsyncSession,
        *,
        work_id: int,
        worker_id: str,
        expired_at: int | None = None,
        commit: bool = True,
    ) -> bool:
        # 在当前租约占用下让出复核工作队列，恢复就绪并重新分配序号。
        conditions = [
            SessionReplyWorkItem.id == work_id,
            SessionReplyWorkItem.status == SessionReplyWorkStatus.RUNNING,
            SessionReplyWorkItem.locked_by == worker_id,
            _is_subagent_board_review(),
            _work_category_expression(SessionReplyWorkItem.__table__) == SessionReplyWorkCategory.FOREGROUND.value,
        ]
        if expired_at is not None:
            conditions.append(or_(SessionReplyWorkItem.lock_until.is_(None), SessionReplyWorkItem.lock_until <= expired_at))
        result = await db.execute(
            update(SessionReplyWorkItem)
            .where(*conditions)
            .values(
                status=SessionReplyWorkStatus.READY_FOR_LLM,
                locked_by=None,
                lock_until=None,
                available_at=int(time.time()),
                attempt_count=SessionReplyWorkItem.attempt_count - 1,
                updated_at=get_local_time(),
            )
            .returning(SessionReplyWorkItem.uid, SessionReplyWorkItem.session_id)
        )
        yielded = result.first()
        if yielded is None:
            if commit:
                await db.rollback()
            return False

        uid, session_id = yielded
        sequence_no = await self.allocate_sequence_no(db, session_id)
        await db.execute(update(SessionReplyWorkItem).where(SessionReplyWorkItem.id == work_id).values(sequence_no=sequence_no, updated_at=get_local_time()))
        await _notify_work_change(db, work_id=work_id, uid=uid, session_id=session_id, event="capacity")
        if commit:
            await db.commit()
        return True

    async def enqueue(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        work_type: SessionReplyWorkType,
        source_type: SessionReplySourceType,
        source_id: str | int,
        dedupe_key: str,
        work_category: SessionReplyWorkCategory | None = None,
        commit: bool = True,
    ) -> tuple[SessionReplyWorkItem, bool]:
        # 按去重键保存工作分类与队列序号，返回工作及新增标记，登记就绪通知并按参数提交。
        resolved_work_category = work_category
        if resolved_work_category is None:
            if work_type == SessionReplyWorkType.AGENT_WORK:
                if source_type == SessionReplySourceType.PARENT_WORK:
                    resolved_work_category = SessionReplyWorkCategory.SUBAGENT
                else:
                    resolved_work_category = SessionReplyWorkCategory.SCHEDULED_TASK
            else:
                resolved_work_category = SessionReplyWorkCategory.FOREGROUND

        async with db.begin_nested() as savepoint:
            sequence_no = await self.allocate_sequence_no(db, session_id)
            now = get_local_time()
            statement = (
                sqlite_insert(SessionReplyWorkItem)
                .values(
                    uid=uid,
                    session_id=session_id,
                    profile_id=profile_id,
                    sequence_no=sequence_no,
                    work_type=work_type,
                    source_type=source_type,
                    source_id=str(source_id),
                    dedupe_key=dedupe_key,
                    status=SessionReplyWorkStatus.READY_FOR_LLM,
                    execution_state={"work_category": resolved_work_category.value},
                    event_sent=False,
                    attempt_count=0,
                    max_attempts=2,
                    available_at=int(time.time()),
                    created_at=now,
                    updated_at=now,
                )
                .on_conflict_do_nothing(index_elements=[SessionReplyWorkItem.dedupe_key])
                .returning(SessionReplyWorkItem)
            )
            result = await db.execute(statement)
            work = result.scalars().first()
            if work is not None and work_type == SessionReplyWorkType.FOREGROUND_REPLY and source_type == SessionReplySourceType.USER_MESSAGE:
                await self.defer_ready_board_reviews(db, uid=uid, session_id=session_id)
            if work is None:
                await savepoint.rollback()
        if work is None:
            work = await self.get_by_dedupe_key(db, dedupe_key)
            if work is None:
                raise RuntimeError(t(ERR_SESSION_REPLY_DEDUPLICATION_FAILED))
            if commit:
                await db.commit()
            return work, False
        await _notify_work_change(
            db,
            work_id=work.id,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            event="ready",
        )
        if commit:
            await db.commit()
        return work, True

    async def has_nonterminal_predecessor(
        self,
        db: AsyncSession,
        work: SessionReplyWorkItem,
    ) -> bool:
        # 查询当前工作之前仍需先执行的前台工作。
        if work.id is None or work.sequence_no is None or work.work_category != SessionReplyWorkCategory.FOREGROUND:
            return False
        work_category = _work_category_expression(SessionReplyWorkItem.__table__)
        result = await db.execute(
            select(SessionReplyWorkItem.id)
            .where(
                SessionReplyWorkItem.uid == work.uid,
                SessionReplyWorkItem.session_id == work.session_id,
                SessionReplyWorkItem.sequence_no < work.sequence_no,
                work_category == SessionReplyWorkCategory.FOREGROUND.value,
                SessionReplyWorkItem.status.not_in(_TERMINAL_STATUS_VALUES),
                SessionReplyWorkItem.status != SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
            )
            .limit(1)
        )
        return result.scalar() is not None

    async def claim_next(
        self,
        db: AsyncSession,
        *,
        worker_id: str,
        lease_seconds: int,
        scheduled_profile_limits: dict[int, int] | None = None,
        independent_only: bool | None = None,
        agent_work_max_concurrency: int = 4,
        subagent_profile_limits: dict[int, int] | None = None,
        exclude_work_ids: set[int] | None = None,
        session_ids: set[str] | None = None,
        profile_ids: set[int] | None = None,
    ) -> SessionReplyWorkItem | None:
        # 按前台顺序、独立任务总并发、配置内定时与子代理并发及指定调度范围领取工作并提交租约。
        now = int(time.time())
        earlier_work = SessionReplyWorkItem.__table__.alias("earlier_session_reply_work")
        active_running = SessionReplyWorkItem.__table__.alias("active_running_session_reply_work")
        work_category = _work_category_expression(SessionReplyWorkItem.__table__)
        earlier_category = _work_category_expression(earlier_work)
        running_category = _work_category_expression(active_running)
        scheduled_limits = scheduled_profile_limits
        if scheduled_limits is None:
            scheduled_limits = {}
        subagent_limits = subagent_profile_limits
        if subagent_limits is None:
            subagent_limits = {}

        scheduled_limit_cases: list[tuple[Any, int]] = []
        for profile_id, limit in scheduled_limits.items():
            scheduled_limit_cases.append((SessionReplyWorkItem.profile_id == profile_id, limit))
        subagent_limit_cases: list[tuple[Any, int]] = []
        for profile_id, limit in subagent_limits.items():
            subagent_limit_cases.append((SessionReplyWorkItem.profile_id == profile_id, limit))
        scheduled_profile_limit: Any = 4
        if scheduled_limit_cases:
            scheduled_profile_limit = case(*scheduled_limit_cases, else_=4)
        subagent_profile_limit: Any = 4
        if subagent_limit_cases:
            subagent_profile_limit = case(*subagent_limit_cases, else_=4)

        independent_running_count = (
            select(func.count(active_running.c.id))
            .where(
                running_category != SessionReplyWorkCategory.FOREGROUND.value,
                active_running.c.status == SessionReplyWorkStatus.RUNNING.value,
                active_running.c.lock_until > now,
            )
            .scalar_subquery()
        )
        scheduled_running_count = (
            select(func.count(active_running.c.id))
            .where(
                active_running.c.profile_id == SessionReplyWorkItem.profile_id,
                running_category == SessionReplyWorkCategory.SCHEDULED_TASK.value,
                active_running.c.status == SessionReplyWorkStatus.RUNNING.value,
                active_running.c.lock_until > now,
            )
            .scalar_subquery()
        )
        subagent_running_count = (
            select(func.count(active_running.c.id))
            .where(
                active_running.c.profile_id == SessionReplyWorkItem.profile_id,
                running_category == SessionReplyWorkCategory.SUBAGENT.value,
                active_running.c.status == SessionReplyWorkStatus.RUNNING.value,
                active_running.c.lock_until > now,
            )
            .scalar_subquery()
        )
        scheduled_profile_capacity_available = or_(
            work_category != SessionReplyWorkCategory.SCHEDULED_TASK.value,
            scheduled_running_count < scheduled_profile_limit,
        )
        subagent_profile_capacity_available = or_(
            work_category != SessionReplyWorkCategory.SUBAGENT.value,
            subagent_running_count < subagent_profile_limit,
        )

        candidate_conditions = [
            SessionReplyWorkItem.status == SessionReplyWorkStatus.READY_FOR_LLM,
            SessionReplyWorkItem.available_at <= now,
            or_(
                work_category == SessionReplyWorkCategory.FOREGROUND.value,
                independent_running_count < agent_work_max_concurrency,
            ),
            scheduled_profile_capacity_available,
            subagent_profile_capacity_available,
        ]
        candidate_conditions.extend(_dispatch_scope_conditions(session_ids=session_ids, profile_ids=profile_ids))
        if independent_only is False:
            candidate_conditions.append(work_category == SessionReplyWorkCategory.FOREGROUND.value)
        elif independent_only is True:
            candidate_conditions.append(work_category != SessionReplyWorkCategory.FOREGROUND.value)
        if exclude_work_ids:
            candidate_conditions.append(SessionReplyWorkItem.id.not_in(exclude_work_ids))
        candidate_conditions.extend(
            [
                or_(
                    work_category != SessionReplyWorkCategory.FOREGROUND.value,
                    ~exists(
                        select(1).where(
                            earlier_work.c.session_id == SessionReplyWorkItem.session_id,
                            earlier_work.c.sequence_no < SessionReplyWorkItem.sequence_no,
                            earlier_category == SessionReplyWorkCategory.FOREGROUND.value,
                            earlier_work.c.status.not_in(_TERMINAL_STATUS_VALUES),
                            earlier_work.c.status != SessionReplyWorkStatus.WAITING_EXTERNAL_WORK.value,
                        )
                    ),
                ),
                or_(
                    work_category != SessionReplyWorkCategory.FOREGROUND.value,
                    ~exists(
                        select(1).where(
                            active_running.c.session_id == SessionReplyWorkItem.session_id,
                            running_category == SessionReplyWorkCategory.FOREGROUND.value,
                            active_running.c.status == SessionReplyWorkStatus.RUNNING.value,
                            active_running.c.lock_until > now,
                        )
                    ),
                ),
            ]
        )
        candidate = select(SessionReplyWorkItem.id).where(*candidate_conditions).order_by(SessionReplyWorkItem.created_at, SessionReplyWorkItem.id).limit(1).scalar_subquery()
        statement = (
            update(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.id == candidate,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.READY_FOR_LLM,
            )
            .values(
                status=SessionReplyWorkStatus.RUNNING,
                locked_by=worker_id,
                lock_until=now + lease_seconds,
                attempt_count=SessionReplyWorkItem.attempt_count + 1,
                updated_at=get_local_time(),
            )
            .returning(SessionReplyWorkItem)
        )
        result = await db.execute(statement)
        claimed = result.scalars().first()
        if claimed is not None and claimed.subagent_id is not None:
            await bump_subagent_board_revisions(db, [claimed.session_id])
        await db.commit()
        return claimed

    async def get_active_claims(
        self,
        db: AsyncSession,
        claims: dict[int, str],
    ) -> set[tuple[int, str]]:
        # 按运行状态与执行者匹配读取有效工作占用。
        if not claims:
            return set()
        claim_conditions = [
            and_(
                SessionReplyWorkItem.id == work_id,
                SessionReplyWorkItem.locked_by == worker_id,
            )
            for work_id, worker_id in claims.items()
        ]
        result = await db.execute(
            select(SessionReplyWorkItem.id, SessionReplyWorkItem.locked_by).where(
                SessionReplyWorkItem.status == SessionReplyWorkStatus.RUNNING,
                or_(*claim_conditions),
            )
        )
        return {(work_id, worker_id) for work_id, worker_id in result.all() if worker_id is not None}

    async def renew_active_claims(
        self,
        db: AsyncSession,
        *,
        claims: dict[int, str],
        lease_seconds: int,
    ) -> set[tuple[int, str]]:
        # 续期匹配工作租约，提交更新并刷新相关看板。
        active_claims = await self.get_active_claims(db, claims)
        if not active_claims:
            return active_claims

        claim_condition = or_(
            *[
                and_(
                    SessionReplyWorkItem.id == work_id,
                    SessionReplyWorkItem.locked_by == worker_id,
                )
                for work_id, worker_id in active_claims
            ]
        )
        running_condition = SessionReplyWorkItem.status == SessionReplyWorkStatus.RUNNING
        now = int(time.time())
        expired_subagent_sessions_result = await db.execute(
            select(SessionReplyWorkItem.session_id)
            .where(
                claim_condition,
                running_condition,
                SessionReplyWorkItem.subagent_id.is_not(None),
                or_(SessionReplyWorkItem.lock_until.is_(None), SessionReplyWorkItem.lock_until <= now),
            )
            .distinct()
        )
        expired_subagent_session_ids = set(expired_subagent_sessions_result.scalars().all())
        await db.execute(
            update(SessionReplyWorkItem)
            .where(claim_condition, running_condition)
            .values(
                lock_until=now + lease_seconds,
                updated_at=get_local_time(),
            )
        )
        if expired_subagent_session_ids:
            await bump_subagent_board_revisions(db, list(expired_subagent_session_ids))
        await db.commit()
        return active_claims

    async def list_ready_agent_profile_ids(
        self,
        db: AsyncSession,
        *,
        session_ids: set[str] | None = None,
        profile_ids: set[int] | None = None,
    ) -> set[int]:
        # 按工作分类与指定调度范围读取就绪独立工作的配置编号。
        result = await db.execute(
            select(SessionReplyWorkItem.profile_id)
            .where(
                SessionReplyWorkItem.status == SessionReplyWorkStatus.READY_FOR_LLM,
                _work_category_expression(SessionReplyWorkItem.__table__) != SessionReplyWorkCategory.FOREGROUND.value,
                *_dispatch_scope_conditions(session_ids=session_ids, profile_ids=profile_ids),
            )
            .distinct()
        )
        return set(result.scalars().all())

    async def get_next_available_at(
        self,
        db: AsyncSession,
        *,
        session_ids: set[str] | None = None,
        profile_ids: set[int] | None = None,
    ) -> int | None:
        # 按指定调度范围读取就绪工作的下一可用时间。
        result = await db.execute(
            select(func.min(SessionReplyWorkItem.available_at)).where(
                SessionReplyWorkItem.status == SessionReplyWorkStatus.READY_FOR_LLM,
                SessionReplyWorkItem.available_at > int(time.time()),
                *_dispatch_scope_conditions(session_ids=session_ids, profile_ids=profile_ids),
            )
        )
        return result.scalar_one_or_none()

    async def renew_lease(
        self,
        db: AsyncSession,
        *,
        work_id: int,
        worker_id: str,
        lease_seconds: int,
    ) -> bool:
        # 按工作与执行者匹配条件续期租约并提交更新。
        result = await db.execute(
            update(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.id == work_id,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.RUNNING,
                SessionReplyWorkItem.locked_by == worker_id,
            )
            .values(lock_until=int(time.time()) + lease_seconds, updated_at=get_local_time())
        )
        await db.commit()
        return (result.rowcount or 0) == 1

    async def release_for_retry(
        self,
        db: AsyncSession,
        *,
        work_id: int,
        worker_id: str,
        error: str,
        delay_seconds: int,
    ) -> bool:
        # 恢复工作就绪状态，安排再次执行，登记容量通知并提交。
        result = await db.execute(
            update(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.id == work_id,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.RUNNING,
                SessionReplyWorkItem.locked_by == worker_id,
            )
            .values(
                status=SessionReplyWorkStatus.READY_FOR_LLM,
                locked_by=None,
                lock_until=None,
                available_at=int(time.time()) + delay_seconds,
                error=error,
                updated_at=get_local_time(),
            )
        )
        released = (result.rowcount or 0) == 1
        if released:
            await _bump_subagent_board_revision_for_work(db, work_id)
            await _notify_work_change(db, work_id=work_id, event="capacity")
        await db.commit()
        return released

    async def delete_by_session(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str | None = None,
        is_admin: bool = False,
        commit: bool = True,
    ) -> int:
        # 清理指定会话范围的工作、事件与会话序号，按参数提交并登记容量通知。
        work_conditions = [SessionReplyWorkItem.session_id == session_id]
        if not is_admin:
            work_conditions.append(SessionReplyWorkItem.uid == uid)

        work_ids = select(SessionReplyWorkItem.id).where(*work_conditions)
        await db.execute(delete(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id.in_(work_ids)).execution_options(synchronize_session=False))
        result = await db.execute(delete(SessionReplyWorkItem).where(*work_conditions).execution_options(synchronize_session=False))
        await db.execute(delete(SessionReplySequence).where(SessionReplySequence.session_id == session_id).execution_options(synchronize_session=False))
        deleted_count = result.rowcount or 0
        notification_uid = uid
        if is_admin:
            notification_uid = None
        if deleted_count > 0:
            await _notify_work_change(db, uid=notification_uid, session_id=session_id, event="capacity")
        if commit:
            await db.commit()
        return deleted_count

    async def release_completed_checkpoints(
        self,
        db: AsyncSession,
        *,
        work_ids: list[int] | None = None,
        batch_size: int = SESSION_REPLY_CLEANUP_BATCH_SIZE,
    ) -> int:
        # 批量释放符合保留条件的已结束普通工作检查点、正文引用与冻结消息编号，由调用方提交。
        if batch_size <= 0 or work_ids == []:
            return 0

        checkpoint_work_ids = select(SessionReplyWorkCheckpoint.work_id)
        message_reference_work_ids = select(SessionReplyCheckpointMessageReference.work_id)
        if work_ids is not None:
            checkpoint_work_ids = checkpoint_work_ids.where(SessionReplyWorkCheckpoint.work_id.in_(work_ids))
            message_reference_work_ids = message_reference_work_ids.where(SessionReplyCheckpointMessageReference.work_id.in_(work_ids))
        has_checkpoint = SessionReplyWorkItem.id.in_(checkpoint_work_ids.union(message_reference_work_ids))
        precheck = select(SessionReplyWorkItem.id).where(*_terminal_non_subagent_conditions(), has_checkpoint).limit(1)
        if work_ids is None and await db.scalar(precheck) is None:
            return 0

        dialect_name = db.get_bind().dialect.name
        conditions = _completed_work_cleanup_conditions(dialect_name=dialect_name)
        conditions.append(has_checkpoint)
        if work_ids is not None:
            conditions.append(SessionReplyWorkItem.id.in_(work_ids))

        result = await db.execute(select(SessionReplyWorkItem.id, SessionReplyWorkItem.execution_state).where(*conditions).order_by(SessionReplyWorkItem.id).limit(batch_size).with_for_update())
        candidates = result.all()
        candidate_ids = [row.id for row in candidates]
        if not candidate_ids:
            return 0

        locked_ids = candidate_ids
        if dialect_name == "sqlite":
            locked_result = await db.execute(update(SessionReplyWorkItem).where(SessionReplyWorkItem.id.in_(candidate_ids), *conditions).values(updated_at=SessionReplyWorkItem.updated_at).returning(SessionReplyWorkItem.id, SessionReplyWorkItem.execution_state).execution_options(synchronize_session=False))
            candidates = locked_result.all()
            locked_ids = [row.id for row in candidates]
        if not locked_ids:
            return 0

        await db.execute(delete(SessionReplyWorkCheckpoint).where(SessionReplyWorkCheckpoint.work_id.in_(locked_ids)).execution_options(synchronize_session=False))
        await db.execute(delete(SessionReplyCheckpointMessageReference).where(SessionReplyCheckpointMessageReference.work_id.in_(locked_ids)).execution_options(synchronize_session=False))
        for work_id, execution_state in candidates:
            state = dict(execution_state or {})
            if "frozen_context_message_ids" in state:
                state.pop("frozen_context_message_ids")
                await db.execute(update(SessionReplyWorkItem).where(SessionReplyWorkItem.id == work_id).values(execution_state=state))
        return len(locked_ids)

    async def _cleanup_excess_work(
        self,
        db: AsyncSession,
        *,
        retention_limit: int,
        batch_size: int,
    ) -> tuple[int, int, int]:
        # 按每用户保留数与批量预算依次清理事件、工作专属消息与工作，返回三个数量。
        if batch_size <= 0:
            return 0, 0, 0

        precheck_result = await db.execute(
            select(SessionReplyWorkItem.uid)
            .where(
                *_terminal_non_subagent_conditions(),
            )
            .group_by(SessionReplyWorkItem.uid)
            .having(func.count(SessionReplyWorkItem.id) > max(retention_limit, 0))
            .limit(1)
        )
        if precheck_result.scalar_one_or_none() is None:
            return 0, 0, 0

        dialect_name = db.get_bind().dialect.name
        candidate_conditions = _completed_work_cleanup_conditions(dialect_name=dialect_name)

        ranked_candidates = (
            select(
                SessionReplyWorkItem.id,
                func.row_number()
                .over(
                    partition_by=SessionReplyWorkItem.uid,
                    order_by=(
                        SessionReplyWorkItem.updated_at.desc(),
                        SessionReplyWorkItem.id.desc(),
                    ),
                )
                .label("retention_rank"),
            )
            .where(*candidate_conditions)
            .subquery()
        )

        candidate_result = await db.execute(
            select(SessionReplyWorkItem.id)
            .where(
                SessionReplyWorkItem.id.in_(select(ranked_candidates.c.id).where(ranked_candidates.c.retention_rank > max(retention_limit, 0))),
                *candidate_conditions,
            )
            .order_by(SessionReplyWorkItem.updated_at.asc(), SessionReplyWorkItem.id.asc())
            .limit(batch_size)
            .with_for_update()
        )
        candidate_ids = [work_id for work_id in candidate_result.scalars().all() if work_id is not None]
        if not candidate_ids:
            return 0, 0, 0

        if dialect_name == "sqlite":
            locked_result = await db.execute(update(SessionReplyWorkItem).where(SessionReplyWorkItem.id.in_(candidate_ids), *candidate_conditions).values(updated_at=SessionReplyWorkItem.updated_at).returning(SessionReplyWorkItem.id).execution_options(synchronize_session=False))
            locked_id_set = {work_id for work_id in locked_result.scalars().all() if work_id is not None}
            locked_ids = [work_id for work_id in candidate_ids if work_id in locked_id_set]
        else:
            locked_ids = candidate_ids
        if not locked_ids:
            return 0, 0, 0

        event_result = await db.execute(
            select(SessionReplyStreamEvent.id)
            .join(SessionReplyWorkItem, SessionReplyWorkItem.id == SessionReplyStreamEvent.work_id)
            .where(SessionReplyStreamEvent.work_id.in_(locked_ids))
            .order_by(
                SessionReplyWorkItem.updated_at.asc(),
                SessionReplyWorkItem.id.asc(),
                SessionReplyStreamEvent.id.asc(),
            )
            .limit(batch_size)
            .with_for_update()
        )
        event_ids = [event_id for event_id in event_result.scalars().all() if event_id is not None]
        stream_event_count = 0
        if event_ids:
            deleted_event_result = await db.execute(delete(SessionReplyStreamEvent).where(SessionReplyStreamEvent.id.in_(event_ids)).execution_options(synchronize_session=False))
            stream_event_count = deleted_event_result.rowcount or 0

        remaining = batch_size - stream_event_count
        if remaining <= 0:
            return 0, stream_event_count, 0

        private_message_result = await db.execute(
            select(Message.id)
            .join(
                SessionReplyWorkItem,
                and_(
                    SessionReplyWorkItem.id == Message.work_id,
                    SessionReplyWorkItem.uid == Message.uid,
                    SessionReplyWorkItem.session_id == Message.session_id,
                    SessionReplyWorkItem.profile_id == Message.profile_id,
                ),
            )
            .where(
                SessionReplyWorkItem.id.in_(locked_ids),
                Message.work_id.is_not(None),
            )
            .order_by(
                SessionReplyWorkItem.updated_at.asc(),
                SessionReplyWorkItem.id.asc(),
                Message.id.asc(),
            )
            .limit(remaining)
            .with_for_update()
        )
        private_message_ids = [message_id for message_id in private_message_result.scalars().all() if message_id is not None]
        private_message_count = 0
        if private_message_ids:
            deleted_message_result = await db.execute(
                delete(Message)
                .where(
                    Message.id.in_(private_message_ids),
                    Message.work_id.is_not(None),
                )
                .execution_options(synchronize_session=False)
            )
            private_message_count = deleted_message_result.rowcount or 0

        remaining -= private_message_count
        if remaining <= 0:
            return 0, stream_event_count, private_message_count

        work_result = await db.execute(
            select(SessionReplyWorkItem.id)
            .where(
                SessionReplyWorkItem.id.in_(locked_ids),
                ~exists(select(1).select_from(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id == SessionReplyWorkItem.id)),
                ~exists(
                    select(1)
                    .select_from(Message)
                    .where(
                        Message.work_id == SessionReplyWorkItem.id,
                        Message.uid == SessionReplyWorkItem.uid,
                        Message.session_id == SessionReplyWorkItem.session_id,
                        Message.profile_id == SessionReplyWorkItem.profile_id,
                    )
                ),
            )
            .order_by(SessionReplyWorkItem.updated_at.asc(), SessionReplyWorkItem.id.asc())
            .limit(remaining)
            .with_for_update()
        )
        work_ids = [work_id for work_id in work_result.scalars().all() if work_id is not None]
        if not work_ids:
            return 0, stream_event_count, private_message_count

        deleted_work_result = await db.execute(delete(SessionReplyWorkItem).where(SessionReplyWorkItem.id.in_(work_ids)).execution_options(synchronize_session=False))
        return deleted_work_result.rowcount or 0, stream_event_count, private_message_count

    async def _cleanup_orphan_rows(
        self,
        db: AsyncSession,
        *,
        model: Any,
        primary_key: Any,
        conditions: list[Any],
        limit: int,
    ) -> int:
        # 按条件限量删除关联已释放的数据行。
        orphan_result = await db.execute(select(primary_key).where(*conditions).order_by(primary_key).limit(limit).with_for_update())
        orphan_ids = [value for value in orphan_result.scalars().all() if value is not None]
        if not orphan_ids:
            return 0

        deleted_result = await db.execute(delete(model).where(primary_key.in_(orphan_ids), *conditions).execution_options(synchronize_session=False))
        return deleted_result.rowcount or 0

    async def cleanup_terminal_items(
        self,
        db: AsyncSession,
        *,
        retention_limit: int = SESSION_REPLY_WORK_RETENTION_LIMIT,
        batch_size: int = SESSION_REPLY_CLEANUP_BATCH_SIZE,
    ) -> SessionReplyCleanupResult:
        # 按总批量预算清理已结束历史及关联已释放的数据，提交更新并返回各类数量。
        if batch_size <= 0:
            return SessionReplyCleanupResult()

        try:
            work_item_count, stream_event_count, private_message_count = await self._cleanup_excess_work(
                db,
                retention_limit=retention_limit,
                batch_size=batch_size,
            )
            remaining = max(0, batch_size - work_item_count - stream_event_count - private_message_count)
            sequence_count = 0
            checkpoint_message_count = 0
            checkpoint_count = 0

            if remaining > 0:
                deleted = await self._cleanup_orphan_rows(
                    db,
                    model=SessionReplyStreamEvent,
                    primary_key=SessionReplyStreamEvent.id,
                    conditions=[~exists(select(1).select_from(SessionReplyWorkItem).where(SessionReplyWorkItem.id == SessionReplyStreamEvent.work_id))],
                    limit=remaining,
                )
                stream_event_count += deleted
                remaining -= deleted

            if remaining > 0:
                deleted = await self._cleanup_orphan_rows(
                    db,
                    model=SessionReplySequence,
                    primary_key=SessionReplySequence.session_id,
                    conditions=[
                        ~exists(select(1).select_from(ChatSession).where(ChatSession.session_id == SessionReplySequence.session_id)),
                        ~exists(select(1).select_from(SessionReplyWorkItem).where(SessionReplyWorkItem.session_id == SessionReplySequence.session_id)),
                    ],
                    limit=remaining,
                )
                sequence_count += deleted
                remaining -= deleted

            if remaining > 0:
                checkpoint_count = await self.release_completed_checkpoints(db, batch_size=remaining)
                remaining -= checkpoint_count

            if remaining > 0:
                checkpoint_message_count = await session_reply_checkpoint_message_crud.cleanup_unreferenced(db, limit=remaining)
                remaining -= checkpoint_message_count

            await db.commit()
        except BaseException:
            await db.rollback()
            raise

        return SessionReplyCleanupResult(
            work_items=work_item_count,
            stream_events=stream_event_count,
            private_messages=private_message_count,
            sequences=sequence_count,
            checkpoint_messages=checkpoint_message_count,
            checkpoints=checkpoint_count,
        )

    async def list_cancelled_with_tool_calls(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
    ) -> list[SessionReplyWorkItem]:
        # 按用户会话与已结束状态读取带工具调用的工作。
        result = await db.execute(
            select(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.CANCELLED,
                or_(
                    SessionReplyWorkItem.execution_state["tool_call_message_ids"].as_string().is_not(None),
                    and_(
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                        SessionReplyWorkItem.source_type == SessionReplySourceType.AUDIT_RECORD,
                    ),
                ),
            )
            .order_by(SessionReplyWorkItem.id.asc())
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def cancel_session(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str | None = None,
        is_admin: bool = False,
        commit: bool = True,
        interactive_only: bool = False,
    ) -> int:
        # 结束指定会话范围工作并释放占用，登记容量通知并按参数提交。
        scope_conditions = [SessionReplyWorkItem.session_id == session_id]
        if not is_admin:
            scope_conditions.append(SessionReplyWorkItem.uid == uid)
        if interactive_only:
            scope_conditions.append(
                SessionReplyWorkItem.work_type.in_(
                    [
                        SessionReplyWorkType.FOREGROUND_REPLY,
                        SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                    ]
                )
            )
        conditions = [
            *scope_conditions,
            SessionReplyWorkItem.status.not_in(_TERMINAL_STATUS_VALUES),
        ]
        statement = (
            update(SessionReplyWorkItem)
            .where(*conditions)
            .values(
                status=SessionReplyWorkStatus.CANCELLED,
                locked_by=None,
                lock_until=None,
                updated_at=get_local_time(),
            )
        )
        non_subagent_result = await db.execute(statement.where(SessionReplyWorkItem.subagent_id.is_(None)))
        subagent_result = await db.execute(statement.where(SessionReplyWorkItem.subagent_id.is_not(None)))
        cancelled_count = (non_subagent_result.rowcount or 0) + (subagent_result.rowcount or 0)
        if (subagent_result.rowcount or 0) > 0:
            await bump_subagent_board_revisions(db, [session_id])
        notification_uid = uid
        if is_admin:
            notification_uid = None
        if cancelled_count > 0:
            await _notify_work_change(db, uid=notification_uid, session_id=session_id, event="capacity")
        if commit:
            await db.commit()
        return cancelled_count

    async def cancel_agent_work_by_profile(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
        commit: bool = False,
    ) -> int:
        # 结束指定配置范围工作并释放占用，登记容量通知并按参数提交。
        result = await db.execute(
            update(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.profile_id == profile_id,
                SessionReplyWorkItem.work_type == SessionReplyWorkType.AGENT_WORK,
                SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
            )
            .values(
                status=SessionReplyWorkStatus.CANCELLED,
                locked_by=None,
                lock_until=None,
                updated_at=get_local_time(),
            )
        )
        cancelled_count = result.rowcount or 0
        if cancelled_count > 0:
            await _notify_work_change(db, uid=uid, profile_id=profile_id, event="capacity")
        if commit:
            await db.commit()
        else:
            await db.flush()
        return cancelled_count

    async def cancel_background_tool_summaries(
        self,
        db: AsyncSession,
        *,
        error: str,
        before: datetime | None = None,
        commit: bool = True,
    ) -> int:
        # 结束后台摘要与恢复工作并释放占用，保存处理说明、登记容量通知并按参数提交。
        snapshot_conditions = [
            SessionReplyWorkItem.work_type.in_([SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY, SessionReplyWorkType.BACKGROUND_TASK_RESUME]),
            SessionReplyWorkItem.status.not_in(_TERMINAL_STATUS_VALUES),
        ]
        if before is not None:
            snapshot_conditions.append(SessionReplyWorkItem.created_at <= before)
        snapshot_result = await db.execute(select(SessionReplyWorkItem.id).where(*snapshot_conditions).order_by(SessionReplyWorkItem.id.asc()))
        snapshot_ids = [work_id for work_id in snapshot_result.scalars().all() if work_id is not None]
        cancelled_count = 0
        if snapshot_ids:
            result = await db.execute(
                update(SessionReplyWorkItem)
                .where(
                    SessionReplyWorkItem.id.in_(snapshot_ids),
                    SessionReplyWorkItem.work_type.in_([SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY, SessionReplyWorkType.BACKGROUND_TASK_RESUME]),
                    SessionReplyWorkItem.status.not_in(_TERMINAL_STATUS_VALUES),
                )
                .values(
                    status=SessionReplyWorkStatus.CANCELLED,
                    locked_by=None,
                    lock_until=None,
                    error=error,
                    updated_at=get_local_time(),
                )
            )
            cancelled_count = result.rowcount or 0
        if cancelled_count > 0:
            await _notify_work_change(db, event="capacity")
        if commit:
            await db.commit()
        return cancelled_count

    async def list_startup_cancellation_work_items(
        self,
        db: AsyncSession,
        *,
        before: datetime | None = None,
    ) -> list[SessionReplyWorkItem]:
        # 按创建时间范围读取启动清理涉及的后台摘要、恢复及外部等待工作。
        snapshot_conditions = [
            or_(
                and_(
                    SessionReplyWorkItem.work_type.in_([SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY, SessionReplyWorkType.BACKGROUND_TASK_RESUME]),
                    SessionReplyWorkItem.status.not_in(_TERMINAL_STATUS_VALUES),
                ),
                SessionReplyWorkItem.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
            )
        ]
        if before is not None:
            snapshot_conditions.append(SessionReplyWorkItem.created_at <= before)
        result = await db.execute(select(SessionReplyWorkItem).where(*snapshot_conditions).order_by(SessionReplyWorkItem.id.asc()).execution_options(populate_existing=True))
        return list(result.scalars().all())

    async def recover_expired(self, db: AsyncSession) -> tuple[int, list[tuple[int, str, str]]]:
        # 按租约到期工作及输出、审计、确认与尝试次数判断恢复就绪或交上层结束，返回处理数量与待结束占用列表。
        now = int(time.time())
        expired_conditions = [
            SessionReplyWorkItem.status == SessionReplyWorkStatus.RUNNING,
            or_(SessionReplyWorkItem.lock_until.is_(None), SessionReplyWorkItem.lock_until <= now),
        ]
        expired_result = await db.execute(
            select(SessionReplyWorkItem).where(
                *expired_conditions,
                SessionReplyWorkItem.locked_by.is_not(None),
            )
        )
        expired_work = list(expired_result.scalars().all())
        expired_work_ids = [work.id for work in expired_work if work.id is not None]
        streamed_work_ids: set[int] = set()
        if expired_work_ids:
            stream_result = await db.execute(
                select(SessionReplyStreamEvent.work_id).where(
                    SessionReplyStreamEvent.work_id.in_(expired_work_ids),
                    func.coalesce(SessionReplyStreamEvent.event["type"].as_string(), "").not_in(SESSION_REPLY_NON_OUTPUT_EVENTS),
                )
            )
            streamed_work_ids = {work_id for work_id in stream_result.scalars().all() if work_id is not None}

        terminal_claims: list[tuple[int, str, str]] = []
        recovered_count = 0
        recovered_subagent_session_ids: set[str] = set()
        for work in expired_work:
            if work.id is None or work.locked_by is None:
                continue
            state = work.execution_state if isinstance(work.execution_state, dict) else {}
            active_audit_execution = SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY in state
            stream_started = work.id in streamed_work_ids
            terminal_error = None
            if active_audit_execution:
                terminal_error = t(ERR_SESSION_REPLY_AUDIT_EXECUTION_UNKNOWN)
            elif work.work_type == SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION:
                terminal_error = "Confirmed tool execution was interrupted; result unknown and automatic retry is forbidden"
            else:
                if state.get("subagent_board_review_pending") is True and work.work_category == SessionReplyWorkCategory.FOREGROUND:
                    checkpoint = await self._get_checkpoint_payload(db, work.id)
                    if isinstance(checkpoint, dict) and checkpoint.get("yield_to_user_pending") is True:
                        yielded = await self.yield_board_review(
                            db,
                            work_id=work.id,
                            worker_id=work.locked_by,
                            expired_at=now,
                            commit=False,
                        )
                        if yielded:
                            recovered_count += 1
                        continue
                if stream_started:
                    terminal_error = "Stream interrupted after partial response"
                elif work.attempt_count >= work.max_attempts:
                    terminal_error = "Maximum retry attempts reached after worker interruption"

            if terminal_error is not None:
                terminal_claims.append((work.id, work.locked_by, terminal_error))
                continue

            retry_result = await db.execute(
                update(SessionReplyWorkItem)
                .where(
                    SessionReplyWorkItem.id == work.id,
                    SessionReplyWorkItem.status == SessionReplyWorkStatus.RUNNING,
                    SessionReplyWorkItem.locked_by == work.locked_by,
                    or_(SessionReplyWorkItem.lock_until.is_(None), SessionReplyWorkItem.lock_until <= now),
                    SessionReplyWorkItem.attempt_count < SessionReplyWorkItem.max_attempts,
                )
                .values(
                    status=SessionReplyWorkStatus.READY_FOR_LLM,
                    locked_by=None,
                    lock_until=None,
                    available_at=now,
                    updated_at=get_local_time(),
                )
            )
            retry_count = retry_result.rowcount or 0
            recovered_count += retry_count
            if retry_count > 0 and work.subagent_id is not None:
                recovered_subagent_session_ids.add(work.session_id)
        await bump_subagent_board_revisions(db, recovered_subagent_session_ids)
        await db.commit()
        return recovered_count + len(terminal_claims), terminal_claims

    async def _notify_claimed_status_change(self, db: AsyncSession, *, work_id: int, status: SessionReplyWorkStatus) -> None:
        # 按工作状态登记容量或空闲通知，交由事务提交后发送。
        scope_result = await db.execute(select(SessionReplyWorkItem.uid, SessionReplyWorkItem.session_id).where(SessionReplyWorkItem.id == work_id))
        uid, session_id = scope_result.one()
        event = "capacity"
        if status in SESSION_REPLY_TERMINAL_STATUSES and not await self.has_active_interactive_work(db, uid=uid, session_id=session_id):
            event = "idle"
        await _notify_work_change(db, work_id=work_id, uid=uid, session_id=session_id, event=event)

    async def update_claimed(
        self,
        db: AsyncSession,
        *,
        work_id: int,
        worker_id: str,
        values: dict[str, Any],
        checkpoint: dict[str, Any] | None = None,
        commit: bool = True,
    ) -> bool:
        # 以当前执行者条件保存工作与检查点，更新看板和通知，已结束时释放可释放检查点。
        result = await db.execute(
            update(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.id == work_id,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.RUNNING,
                SessionReplyWorkItem.locked_by == worker_id,
            )
            .values(**values, updated_at=get_local_time())
        )
        claimed = (result.rowcount or 0) == 1
        if claimed and checkpoint is not None:
            # 工作行条件更新与快照写入须在同一事务内完成，以串行化多执行者更新。
            await self.save_checkpoint(db, work_id, checkpoint)
        status = values.get("status")
        if claimed and status is not None and status != SessionReplyWorkStatus.RUNNING:
            await _bump_subagent_board_revision_for_work(db, work_id)
            await self._notify_claimed_status_change(db, work_id=work_id, status=status)
        if claimed and status in SESSION_REPLY_TERMINAL_STATUSES:
            await self.release_completed_checkpoints(db, work_ids=[work_id])
        if commit:
            await db.commit()
        return claimed

    async def merge_ready_foreground(
        self,
        db: AsyncSession,
        *,
        work_ids: list[int],
        merged_into_id: int,
    ) -> list[int]:
        # 合并就绪前台工作并登记容量通知。
        if not work_ids:
            return []
        result = await db.execute(
            update(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.id.in_(work_ids),
                SessionReplyWorkItem.work_type == SessionReplyWorkType.FOREGROUND_REPLY,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.READY_FOR_LLM,
            )
            .values(
                status=SessionReplyWorkStatus.MERGED,
                merged_into_id=merged_into_id,
                locked_by=None,
                lock_until=None,
                updated_at=get_local_time(),
            )
            .returning(SessionReplyWorkItem.id)
        )
        merged_ids = [work_id for work_id in result.scalars().all() if work_id is not None]
        for work_id in merged_ids:
            await _notify_work_change(db, work_id=work_id, event="capacity")
        return merged_ids

    async def mark_terminal(
        self,
        db: AsyncSession,
        *,
        work_id: int,
        worker_id: str,
        status: SessionReplyWorkStatus,
        result_message_id: int | None = None,
        error: str | None = None,
        event_sent: bool | None = None,
        commit: bool = True,
    ) -> bool:
        # 保存执行结束状态与结果并释放工作占用。
        values: dict[str, Any] = {
            "status": status,
            "result_message_id": result_message_id,
            "error": error,
            "locked_by": None,
            "lock_until": None,
        }
        if event_sent is not None:
            values["event_sent"] = event_sent
        return await self.update_claimed(
            db,
            work_id=work_id,
            worker_id=worker_id,
            values=values,
            commit=commit,
        )

    async def resolve_merged_target(self, db: AsyncSession, work_id: int) -> SessionReplyWorkItem | None:
        # 沿合并链定位实际工作。
        current = await self.get(db, work_id)
        visited: set[int] = set()
        while current and current.status == SessionReplyWorkStatus.MERGED and current.merged_into_id:
            if current.id is None or current.id in visited:
                return None
            visited.add(current.id)
            current = await self.get(db, current.merged_into_id)
        return current

    async def list_contiguous_foreground(
        self,
        db: AsyncSession,
        *,
        work: SessionReplyWorkItem,
    ) -> list[SessionReplyWorkItem]:
        # 按同会话、配置与队列边界读取连续可合并前台工作。
        work_category = _work_category_expression(SessionReplyWorkItem.__table__)
        blocking_sequence_result = await db.execute(
            select(SessionReplyWorkItem.sequence_no)
            .where(
                SessionReplyWorkItem.session_id == work.session_id,
                SessionReplyWorkItem.sequence_no > work.sequence_no,
                SessionReplyWorkItem.status.not_in(_TERMINAL_STATUS_VALUES),
                SessionReplyWorkItem.status != SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
                work_category == SessionReplyWorkCategory.FOREGROUND.value,
                or_(
                    SessionReplyWorkItem.work_type != SessionReplyWorkType.FOREGROUND_REPLY,
                    SessionReplyWorkItem.profile_id != work.profile_id,
                    _is_subagent_board_review(),
                ),
            )
            .order_by(SessionReplyWorkItem.sequence_no)
            .limit(1)
        )
        blocking_sequence = blocking_sequence_result.scalar()
        conditions = [
            SessionReplyWorkItem.session_id == work.session_id,
            SessionReplyWorkItem.sequence_no >= work.sequence_no,
            SessionReplyWorkItem.work_type == SessionReplyWorkType.FOREGROUND_REPLY,
            SessionReplyWorkItem.profile_id == work.profile_id,
            SessionReplyWorkItem.status.in_(
                [
                    SessionReplyWorkStatus.READY_FOR_LLM,
                    SessionReplyWorkStatus.RUNNING,
                ]
            ),
        ]
        if blocking_sequence is not None:
            conditions.append(SessionReplyWorkItem.sequence_no < blocking_sequence)
        result = await db.execute(select(SessionReplyWorkItem).where(and_(*conditions)).order_by(SessionReplyWorkItem.sequence_no))
        contiguous: list[SessionReplyWorkItem] = []
        for item in result.scalars().all():
            if item.id != work.id and item.input_message_ids:
                break
            contiguous.append(item)
        return contiguous


session_reply_work_item_crud = CRUDSessionReplyWorkItem()


# 校验队列回复事务仍持有工作项租约。
async def ensure_session_reply_work_claim(db: AsyncSession, *, commit: bool = False) -> None:
    # 按事务中的工作项租约校验并刷新占用，按参数提交事务。
    claim = getattr(db, "info", {}).get(SESSION_REPLY_WORK_CLAIM_INFO_KEY)
    if not claim:
        return

    work_id, worker_id = claim
    claimed = await session_reply_work_item_crud.update_claimed(
        db,
        work_id=work_id,
        worker_id=worker_id,
        values={},
        commit=False,
    )
    if not claimed:
        await db.rollback()
        raise asyncio.CancelledError(t(ERR_SESSION_REPLY_LEASE_LOST))
    if commit:
        await db.commit()
