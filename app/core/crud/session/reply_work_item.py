"""
会话回复工作入队、调度、租约、状态变更与恢复写入；查询与检查点数据访问由查询组合层承接。
"""

import asyncio
import time
from datetime import datetime
from typing import Any

from sqlalchemy import and_, case, exists, func, or_, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import (
    ERR_SESSION_REPLY_AUDIT_EXECUTION_UNKNOWN,
    ERR_SESSION_REPLY_DEDUPLICATION_FAILED,
    ERR_SESSION_REPLY_LEASE_LOST,
    SESSION_REPLY_ACTIVE_AUDIT_EXECUTION_KEY,
    SESSION_REPLY_NON_OUTPUT_EVENTS,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
)
from app.core.crud.session.reply_work_cleanup import CRUDSessionReplyWorkCleanup
from app.core.crud.session.reply_work_cleanup import SessionReplyCleanupResult as SessionReplyCleanupResult
from app.core.crud.session.reply_work_common import (
    _bump_subagent_board_revision_for_work,
    _dispatch_scope_conditions,
    _is_subagent_board_review,
    _notify_work_change,
    _work_category_expression,
)
from app.core.crud.session.reply_work_protection import (
    _TERMINAL_STATUS_VALUES,
)
from app.core.crud.session.reply_work_protection import reply_work_is_protected as reply_work_is_protected
from app.core.crud.session.reply_work_query import CRUDSessionReplyWorkQuery
from app.core.crud.session.subagent_revision import bump_subagent_board_revisions
from app.core.i18n import t
from app.core.utils.time import get_local_time
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SESSION_REPLY_ACTIVE_STATUSES,
    SESSION_REPLY_TERMINAL_STATUSES,
    SessionReplySequence,
    SessionReplySourceType,
    SessionReplyWorkCategory,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)


class CRUDSessionReplyWorkItem(CRUDSessionReplyWorkQuery, CRUDSessionReplyWorkCleanup):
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
