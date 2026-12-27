"""
后台工具任务数据访问职责：负责后台工具任务创建、查询与领取，任务与回复租约管理，
终端观察订阅与结果关联，以及执行结果和审计协同状态的数据访问。
任务执行和结果交付由业务层承接。
"""

from datetime import datetime
from typing import Any

from sqlalchemy import String, and_, case, cast, delete, not_, or_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import ERR_BACKGROUND_TASK_CANCELLED_BEFORE_EXECUTION, ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN, TERMINAL_WATCH_TOOL_NAME
from app.core.crud.audit.audit import audit_crud
from app.core.crud.base import CRUDBase
from app.core.crud.session.terminal_watch import terminal_watch_pending_delivery_condition
from app.core.i18n import t
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.core.utils.background_task_result import build_background_task_failure_result
from app.core.utils.time import get_local_time
from app.models.audit import AUDIT_TERMINAL_STATUSES, AuditRecord, AuditRecordStatus
from app.models.background_task import (
    BackgroundTask,
    BackgroundTaskCreate,
    BackgroundTaskReplyStatus,
    BackgroundTaskStatus,
)
from app.models.terminal_session import TerminalSession
from app.providers.database.client import ensure_sqlite_outer_transaction
from app.providers.database.time import get_database_time, get_database_timestamp


def _notify_background_task(
    db: AsyncSession,
    *,
    task_id: int,
    uid: str | None = None,
    session_id: str | None = None,
    profile_id: int | None = None,
) -> None:
    # 登记后台任务通知，事务提交后发送。
    notify_after_commit(
        db,
        NotificationTopic.BACKGROUND_TASK,
        resource_type="background_task",
        resource_id=task_id,
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
    )


class CRUDBackgroundTask(CRUDBase[BackgroundTask, BackgroundTaskCreate, BackgroundTaskCreate]):
    @staticmethod
    def _has_origin_work(task: BackgroundTask) -> bool:
        # 识别任务中的有效来源工作 ID。
        extra = task.extra if isinstance(task.extra, dict) else {}
        origin_work_id = extra.get("origin_work_id")
        return isinstance(origin_work_id, int) and not isinstance(origin_work_id, bool) and origin_work_id > 0

    @staticmethod
    def _not_unknown_audit_condition():
        # 构造任务领取时的审计执行状态筛选条件。
        unknown_audit = select(AuditRecord.id).where(
            AuditRecord.id == BackgroundTask.audit_record_id,
            AuditRecord.status == AuditRecordStatus.EXECUTION_UNKNOWN,
        )
        return not_(unknown_audit.exists())

    async def create_task(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        auto_reply: bool = True,
        extra: dict[str, Any] | None = None,
        audit_record_id: int | None = None,
        audit_execution_record_id: int | None = None,
        commit: bool = True,
    ) -> BackgroundTask:
        # 创建后台工具任务及审计关联，按审计执行记录复用已有任务并按参数提交。
        task = BackgroundTask(
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            arguments=arguments,
            auto_reply=auto_reply,
            reply_status=BackgroundTaskReplyStatus.PENDING if auto_reply else BackgroundTaskReplyStatus.NONE,
            extra=extra or {},
            audit_record_id=audit_record_id,
            audit_execution_record_id=audit_execution_record_id,
        )
        try:
            db.add(task)
            await db.flush()
            _notify_background_task(
                db,
                task_id=task.id,
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
            )
            if commit:
                await db.commit()
        except IntegrityError:
            await db.rollback()
            if audit_execution_record_id is None:
                raise
            existing = await self.get_by_audit_execution_record_id(db, audit_execution_record_id)
            if existing is None:
                raise
            return existing
        await db.refresh(task)
        return task

    async def get_by_audit_execution_record_id(self, db: AsyncSession, audit_execution_record_id: int) -> BackgroundTask | None:
        # 按审计执行记录查询关联后台任务。
        result = await db.execute(select(BackgroundTask).where(BackgroundTask.audit_execution_record_id == audit_execution_record_id).execution_options(populate_existing=True))
        return result.scalars().first()

    async def get_active_terminal_watch(
        self,
        db: AsyncSession,
        uid: str,
        session_id: str,
        terminal_session_id: str,
        *,
        automatic_only: bool = False,
        manual_only: bool = False,
    ) -> BackgroundTask | None:
        # 按用户会话与终端标识读取活动观察任务，支持自动和手动方式筛选。
        if automatic_only and manual_only:
            return None
        active_statuses = [BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]
        status_condition = BackgroundTask.status.in_(active_statuses)
        result = await db.execute(
            select(BackgroundTask)
            .where(
                BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                status_condition,
                BackgroundTask.uid == uid,
                BackgroundTask.session_id == session_id,
            )
            .order_by(BackgroundTask.created_at.desc(), BackgroundTask.id.desc())
        )
        for task in result.scalars():
            extra = task.extra
            if automatic_only:
                if not isinstance(extra, dict) or extra.get("auto_terminal_watch") is not True:
                    continue
                if extra.get("terminal_session_id") == terminal_session_id:
                    return task
                continue
            if manual_only:
                if isinstance(extra, dict) and extra.get("auto_terminal_watch") is True:
                    continue
                arguments = task.arguments
                if isinstance(arguments, dict) and arguments.get("terminal_session_id") == terminal_session_id:
                    return task
                continue
            if extra is not None and isinstance(extra, dict) and extra.get("auto_terminal_watch") is True and extra.get("terminal_session_id") == terminal_session_id:
                return task
            arguments = task.arguments
            if isinstance(arguments, dict) and arguments.get("terminal_session_id") == terminal_session_id:
                return task
        return None

    async def list_terminal_watches(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        terminal_session_id: str,
    ) -> list[BackgroundTask]:
        # 按用户会话和终端会话列出终端观察任务。
        result = await db.execute(
            select(BackgroundTask)
            .where(
                BackgroundTask.uid == uid,
                BackgroundTask.session_id == session_id,
                BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                BackgroundTask.arguments["terminal_session_id"].as_string() == terminal_session_id,
            )
            .order_by(BackgroundTask.id.asc())
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def get_terminal_command_result(
        self,
        db: AsyncSession,
        *,
        terminal_session_id: str,
        command_id: int,
    ) -> dict[str, Any] | None:
        # 按终端会话与命令编号读取最近观察中保存的命令结果。
        result = await db.execute(
            select(BackgroundTask)
            .where(
                BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                BackgroundTask.status == BackgroundTaskStatus.SUCCEEDED,
                BackgroundTask.extra["auto_terminal_watch"].as_boolean().is_(True),
                BackgroundTask.arguments["terminal_session_id"].as_string() == terminal_session_id,
            )
            .order_by(BackgroundTask.id.desc())
            .execution_options(populate_existing=True)
        )
        command_key = str(command_id)
        for task in result.scalars():
            extra = task.extra if isinstance(task.extra, dict) else {}
            command_results = extra.get("terminal_command_results")
            if not isinstance(command_results, dict):
                continue
            command_result = command_results.get(command_key)
            if isinstance(command_result, dict) and command_result:
                return command_result
        return None

    async def cancel_terminal_watches(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        terminal_session_id: str,
    ) -> None:
        # 按用户会话和终端会话结束终端观察任务及自动回复，登记通知。
        terminal_conditions = (
            BackgroundTask.uid == uid,
            BackgroundTask.session_id == session_id,
            BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
            BackgroundTask.arguments["terminal_session_id"].as_string() == terminal_session_id,
        )
        cancelled_result = await db.execute(
            update(BackgroundTask)
            .where(
                *terminal_conditions,
                BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
            )
            .values(
                status=BackgroundTaskStatus.CANCELLED,
                auto_reply=False,
                reply_status=BackgroundTaskReplyStatus.NONE,
                finished_at=get_local_time(),
                locked_by=None,
                lock_until=None,
                reply_locked_by=None,
                reply_lock_until=None,
            )
            .execution_options(synchronize_session=False)
        )
        reply_result = await db.execute(
            update(BackgroundTask)
            .where(
                *terminal_conditions,
                BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED]),
                BackgroundTask.auto_reply.is_(True),
                BackgroundTask.reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
            )
            .values(
                auto_reply=False,
                reply_status=BackgroundTaskReplyStatus.NONE,
                reply_locked_by=None,
                reply_lock_until=None,
            )
            .execution_options(synchronize_session=False)
        )
        if (cancelled_result.rowcount or 0) > 0 or (reply_result.rowcount or 0) > 0:
            notify_after_commit(db, NotificationTopic.BACKGROUND_TASK, uid=uid, session_id=session_id)
        await db.flush()

    async def lock_terminal_watch(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        terminal_session_id: str,
    ) -> bool:
        # 按用户会话配置锁定终端观察会话。
        result = await db.execute(
            update(TerminalSession)
            .where(
                TerminalSession.terminal_session_id == terminal_session_id,
                TerminalSession.uid == uid,
                TerminalSession.session_id == session_id,
                TerminalSession.profile_id == profile_id,
            )
            .values(next_output_offset=TerminalSession.next_output_offset)
            .execution_options(synchronize_session=False)
        )
        return result.rowcount == 1

    async def get_terminal_watch_session(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        terminal_session_id: str,
    ) -> TerminalSession | None:
        # 按用户会话配置查询终端观察会话。
        result = await db.execute(
            select(TerminalSession)
            .where(
                TerminalSession.terminal_session_id == terminal_session_id,
                TerminalSession.uid == uid,
                TerminalSession.session_id == session_id,
                TerminalSession.profile_id == profile_id,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def get_terminal_watch_by_call_id(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        tool_call_id: str,
    ) -> BackgroundTask | None:
        # 按用户会话配置和调用编号查询终端观察任务。
        result = await db.execute(
            select(BackgroundTask)
            .where(
                BackgroundTask.uid == uid,
                BackgroundTask.session_id == session_id,
                BackgroundTask.profile_id == profile_id,
                BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                BackgroundTask.tool_call_id == tool_call_id,
            )
            .order_by(BackgroundTask.id.asc())
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def get_latest_terminal_watch_final_result(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        terminal_session_id: str,
    ) -> BackgroundTask | None:
        # 按用户会话配置查询最新终端观察结束结果。
        result = await db.execute(
            select(BackgroundTask)
            .where(
                BackgroundTask.uid == uid,
                BackgroundTask.session_id == session_id,
                BackgroundTask.profile_id == profile_id,
                BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                BackgroundTask.extra["auto_terminal_watch"].as_boolean().is_(True),
                BackgroundTask.arguments["terminal_session_id"].as_string() == terminal_session_id,
                BackgroundTask.status == BackgroundTaskStatus.SUCCEEDED,
                BackgroundTask.result["content"]["event"].as_string().in_(["process_exit", "terminal_error"]),
                BackgroundTask.result["content"]["eof"].as_boolean().is_(True),
            )
            .order_by(BackgroundTask.id.desc())
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def list_pending_terminal_watch_results(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        origin_work_id: int,
        origin_work_identity: str,
    ) -> list[BackgroundTask]:
        # 按用户会话配置、来源工作 ID 与来源身份列出待回传终端观察结果。
        result = await db.execute(
            select(BackgroundTask)
            .where(
                BackgroundTask.uid == uid,
                BackgroundTask.session_id == session_id,
                BackgroundTask.profile_id == profile_id,
                BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                BackgroundTask.extra["auto_terminal_watch"].as_boolean().is_(True),
                BackgroundTask.auto_reply.is_(True),
                BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED]),
                BackgroundTask.reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
                terminal_watch_pending_delivery_condition(origin_work_id, origin_work_identity),
            )
            .order_by(BackgroundTask.id.asc())
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def list_terminal_watch_subscriptions(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        terminal_session_id: str,
    ) -> list[BackgroundTask]:
        # 按用户会话配置和终端会话列出活动终端观察订阅。
        result = await db.execute(
            select(BackgroundTask)
            .where(
                BackgroundTask.uid == uid,
                BackgroundTask.session_id == session_id,
                BackgroundTask.profile_id == profile_id,
                BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
                BackgroundTask.extra["terminal_watch_subscription"].as_boolean().is_(True),
                BackgroundTask.arguments["terminal_session_id"].as_string() == terminal_session_id,
            )
            .order_by(BackgroundTask.id.asc())
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    @staticmethod
    def _terminal_output_waiter_conditions(uid: str, session_id: str, profile_id: int):
        # 构造输出等待观察的筛选条件。
        return [
            BackgroundTask.uid == uid,
            BackgroundTask.session_id == session_id,
            BackgroundTask.profile_id == profile_id,
            BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
            BackgroundTask.extra["auto_terminal_watch"].as_boolean().is_(True),
            BackgroundTask.extra["output_waiters"].as_string().is_not(None),
            or_(
                BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
                and_(
                    BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED]),
                    BackgroundTask.auto_reply.is_(True),
                    BackgroundTask.reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
                ),
            ),
        ]

    async def list_terminal_output_waiter_watches(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
    ) -> list[BackgroundTask]:
        # 按输出等待观察条件加锁并列出相关终端观察任务。
        result = await db.execute(select(BackgroundTask).where(*self._terminal_output_waiter_conditions(uid, session_id, profile_id)).order_by(BackgroundTask.id).with_for_update().execution_options(populate_existing=True))
        return list(result.scalars().all())

    async def lock_terminal_output_waiter_watch(
        self,
        db: AsyncSession,
        *,
        task_id: int,
        uid: str,
        session_id: str,
        profile_id: int,
    ) -> BackgroundTask | None:
        # 按归属占用输出等待观察任务并执行写入锁定。
        # A write lock is needed on SQLite, where FOR UPDATE is ignored.
        result = await db.execute(update(BackgroundTask).where(*self._terminal_output_waiter_conditions(uid, session_id, profile_id), BackgroundTask.id == task_id).values(id=BackgroundTask.id).returning(BackgroundTask).execution_options(synchronize_session=False, populate_existing=True))
        return result.scalars().first()

    async def save_terminal_output_waiter_watch(self, db: AsyncSession, task: BackgroundTask) -> None:
        # 保存输出等待观察任务并登记提交后通知。
        db.add(task)
        await db.flush()
        _notify_background_task(
            db,
            task_id=task.id,
            uid=task.uid,
            session_id=task.session_id,
            profile_id=task.profile_id,
        )

    async def finish_terminal_watch_subscription(
        self,
        db: AsyncSession,
        *,
        task_id: int,
        result: dict[str, Any],
    ) -> BackgroundTask | None:
        # 保存订阅完成结果，释放任务占用并刷新返回记录。
        finished_at = await get_database_time(db)
        update_result = await db.execute(
            update(BackgroundTask)
            .where(
                BackgroundTask.id == task_id,
                BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
                BackgroundTask.extra["terminal_watch_subscription"].as_boolean().is_(True),
            )
            .values(
                status=BackgroundTaskStatus.SUCCEEDED,
                result=result,
                error=None,
                auto_reply=False,
                reply_status=BackgroundTaskReplyStatus.NONE,
                finished_at=finished_at,
                locked_by=None,
                lock_until=None,
                reply_locked_by=None,
                reply_lock_until=None,
            )
            .execution_options(synchronize_session=False)
        )
        if (update_result.rowcount or 0) != 1:
            return None
        _notify_background_task(db, task_id=task_id)
        await db.flush()
        refreshed_result = await db.execute(select(BackgroundTask).where(BackgroundTask.id == task_id).execution_options(populate_existing=True))
        return refreshed_result.scalars().first()

    async def list_by_audit_record(self, db: AsyncSession, audit_record_id: int) -> list[BackgroundTask]:
        # 按审计记录列出关联后台任务。
        result = await db.execute(select(BackgroundTask).where(BackgroundTask.audit_record_id == audit_record_id).order_by(BackgroundTask.id).execution_options(populate_existing=True))
        return list(result.scalars().all())

    async def get_by_ids(self, db: AsyncSession, task_ids: set[int]) -> list[BackgroundTask]:
        # 按任务编号集合查询后台任务。
        if not task_ids:
            return []
        result = await db.execute(select(BackgroundTask).where(BackgroundTask.id.in_(task_ids)).order_by(BackgroundTask.id))
        return list(result.scalars().all())

    async def list_pending(self, db: AsyncSession, *, profile_id: int | None = None, limit: int = 100, observer: bool | None = None) -> list[BackgroundTask]:
        # 按配置和观察类型列出待执行后台任务。
        stmt = select(BackgroundTask).where(BackgroundTask.status == BackgroundTaskStatus.PENDING, self._not_unknown_audit_condition()).order_by(BackgroundTask.created_at.asc()).limit(limit)
        if profile_id is not None:
            stmt = stmt.where(BackgroundTask.profile_id == profile_id)
        if observer is not None:
            if observer:
                subscription_flag = BackgroundTask.extra["terminal_watch_subscription"].as_boolean()
                stmt = stmt.where(
                    BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                    or_(BackgroundTask.extra.is_(None), subscription_flag.is_not(True)),
                )
            else:
                stmt = stmt.where(BackgroundTask.tool_name != TERMINAL_WATCH_TOOL_NAME)
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def list_user_tasks(self, db: AsyncSession, *, uid: str, is_admin: bool = False, session_id: str | None = None, skip: int = 0, limit: int = 100) -> list[BackgroundTask]:
        # 按归属和会话范围列出用户任务，支持管理员视角。
        stmt = select(BackgroundTask).order_by(BackgroundTask.created_at.desc()).offset(skip).limit(limit)
        if not is_admin:
            stmt = stmt.where(BackgroundTask.uid == uid)
        if session_id:
            stmt = stmt.where(BackgroundTask.session_id == session_id)
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def has_pending_user_activity(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
    ) -> bool:
        # 按用户会话查询任务与回复活动。
        result = await db.execute(
            select(BackgroundTask.id)
            .where(
                BackgroundTask.uid == uid,
                BackgroundTask.session_id == session_id,
                or_(
                    BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
                    and_(
                        BackgroundTask.auto_reply.is_(True),
                        BackgroundTask.reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
                    ),
                ),
            )
            .limit(1)
        )
        return result.scalar() is not None

    async def list_pending_replies(
        self,
        db: AsyncSession,
        *,
        limit: int = 100,
        profile_ids: set[int] | None = None,
    ) -> list[BackgroundTask]:
        # 按配置列出已结束待回传任务。
        if profile_ids is not None and not profile_ids:
            return []
        stmt = (
            select(BackgroundTask)
            .where(
                BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED]),
                BackgroundTask.auto_reply.is_(True),
                BackgroundTask.reply_status == BackgroundTaskReplyStatus.PENDING,
                not_(
                    and_(
                        BackgroundTask.extra["auto_terminal_watch"].as_boolean().is_(True),
                        BackgroundTask.extra["terminal_auto_watch_routed"].as_boolean().is_(True),
                    )
                ),
            )
            .order_by(BackgroundTask.finished_at.asc(), BackgroundTask.id.asc())
            .limit(limit)
        )
        if profile_ids is not None:
            stmt = stmt.where(BackgroundTask.profile_id.in_(profile_ids))
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def try_claim_reply(self, db: AsyncSession, *, task_id: int, worker_id: str, lease_seconds: int = 300) -> BackgroundTask | None:
        # 按执行者领取回复租约并提交。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        result = await db.execute(
            update(BackgroundTask)
            .where(
                BackgroundTask.id == task_id,
                BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED]),
                BackgroundTask.auto_reply.is_(True),
                BackgroundTask.reply_status == BackgroundTaskReplyStatus.PENDING,
            )
            .values(
                reply_status=BackgroundTaskReplyStatus.RUNNING,
                reply_locked_by=worker_id,
                reply_lock_until=now + lease_seconds,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        if result.rowcount != 1:
            return None
        return await self.get(db, task_id)

    async def renew_reply_lease(self, db: AsyncSession, *, task_id: int, worker_id: str, lease_seconds: int = 300) -> bool:
        # 按执行者续期回复租约并提交。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        result = await db.execute(
            update(BackgroundTask)
            .where(
                BackgroundTask.id == task_id,
                BackgroundTask.reply_status == BackgroundTaskReplyStatus.RUNNING,
                BackgroundTask.reply_locked_by == worker_id,
                BackgroundTask.reply_lock_until >= now,
            )
            .values(reply_lock_until=now + lease_seconds)
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount == 1

    async def release_reply_claim(self, db: AsyncSession, *, task_id: int, worker_id: str) -> bool:
        # 按执行者释放回复租约，恢复待回传状态并提交。
        result = await db.execute(
            update(BackgroundTask)
            .where(
                BackgroundTask.id == task_id,
                BackgroundTask.reply_status == BackgroundTaskReplyStatus.RUNNING,
                BackgroundTask.reply_locked_by == worker_id,
            )
            .values(
                reply_status=BackgroundTaskReplyStatus.PENDING,
                reply_locked_by=None,
                reply_lock_until=None,
            )
            .execution_options(synchronize_session=False)
        )
        if result.rowcount == 1:
            _notify_background_task(db, task_id=task_id)
        await db.commit()
        return result.rowcount == 1

    async def complete_reply_claim(
        self,
        db: AsyncSession,
        *,
        task_id: int,
        worker_id: str,
        status: BackgroundTaskReplyStatus,
        error: str | None = None,
    ) -> bool:
        # 按执行者和数据库租约时间完成回复状态并提交。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        values: dict[str, Any] = {
            "reply_status": status,
            "reply_locked_by": None,
            "reply_lock_until": None,
        }
        if error is not None:
            values["error"] = error
        result = await db.execute(
            update(BackgroundTask)
            .where(
                BackgroundTask.id == task_id,
                BackgroundTask.reply_status == BackgroundTaskReplyStatus.RUNNING,
                BackgroundTask.reply_locked_by == worker_id,
                BackgroundTask.reply_lock_until >= now,
            )
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount == 1

    async def recover_expired_replies(self, db: AsyncSession) -> int:
        # 将租约到期回复恢复待处理状态并提交。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        result = await db.execute(
            update(BackgroundTask)
            .where(
                BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED]),
                BackgroundTask.auto_reply.is_(True),
                BackgroundTask.reply_status == BackgroundTaskReplyStatus.RUNNING,
                BackgroundTask.reply_lock_until < now,
            )
            .values(
                reply_status=BackgroundTaskReplyStatus.PENDING,
                reply_locked_by=None,
                reply_lock_until=None,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount

    async def cleanup_by_session(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str | None = None,
        is_admin: bool = False,
        commit: bool = True,
    ) -> int:
        """按审计轮次先取消未执行任务，再关闭运行中任务并一次提交。"""
        conditions = [BackgroundTask.session_id == session_id]
        if not is_admin:
            conditions.append(BackgroundTask.uid == uid)

        bound_result = await db.execute(
            select(BackgroundTask).where(
                *conditions,
                BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
                BackgroundTask.audit_record_id.is_not(None),
                BackgroundTask.audit_execution_record_id.is_not(None),
            )
        )
        bound_tasks = list(bound_result.scalars().all())
        pending_tasks = [task for task in bound_tasks if task.status == BackgroundTaskStatus.PENDING]
        running_tasks = [task for task in bound_tasks if task.status == BackgroundTaskStatus.RUNNING]

        unknown_audit_ids: set[int] = set()
        for task in pending_tasks:
            cancelled = await self._cancel_task_conditionally(db, task, deleted_session=True, require_unexpired_lease=False)
            if not cancelled:
                continue
            audit_marked = await self._mark_audit_cancelled(db, task, error_reason=t(ERR_BACKGROUND_TASK_CANCELLED_BEFORE_EXECUTION))
            if audit_marked:
                await db.execute(delete(BackgroundTask).where(BackgroundTask.id == task.id))

        for task in running_tasks:
            cancelled = await self._cancel_task_conditionally(db, task, deleted_session=True, require_unexpired_lease=False)
            if not cancelled or task.audit_record_id in unknown_audit_ids:
                continue
            audit_marked = await self._mark_audit_unknown(db, task, error_reason=t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
            if audit_marked and task.audit_record_id is not None:
                unknown_audit_ids.add(task.audit_record_id)

        unbound_conditions = [
            *conditions,
            BackgroundTask.audit_record_id.is_(None),
            BackgroundTask.audit_execution_record_id.is_(None),
        ]
        cancelled_result = await db.execute(
            update(BackgroundTask)
            .where(
                *unbound_conditions,
                BackgroundTask.status.in_(
                    [
                        BackgroundTaskStatus.PENDING,
                        BackgroundTaskStatus.RUNNING,
                    ]
                ),
            )
            .values(
                status=BackgroundTaskStatus.CANCELLED,
                session_id=case(
                    (
                        BackgroundTask.status == BackgroundTaskStatus.RUNNING,
                        "deleted-session:" + cast(BackgroundTask.id, String),
                    ),
                    else_=BackgroundTask.session_id,
                ),
                auto_reply=False,
                reply_status=BackgroundTaskReplyStatus.NONE,
                finished_at=get_local_time(),
                locked_by=None,
                lock_until=None,
                reply_locked_by=None,
                reply_lock_until=None,
            )
            .returning(BackgroundTask.session_id)
            .execution_options(synchronize_session=False)
        )
        cancelled_session_ids = cancelled_result.scalars().all()
        retained_count = sum(returned_session_id != session_id for returned_session_id in cancelled_session_ids)
        delete_result = await db.execute(delete(BackgroundTask).where(*unbound_conditions).execution_options(synchronize_session=False))
        if bool(cancelled_session_ids) or (delete_result.rowcount or 0) > 0:
            notify_after_commit(db, NotificationTopic.BACKGROUND_TASK, uid=None if is_admin else uid, session_id=session_id)
        if commit:
            await db.commit()
        return retained_count + (delete_result.rowcount or 0)

    async def cancel_by_session(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str,
        commit: bool = True,
    ) -> list[int]:
        # 按用户会话范围结束任务与自动回复，同步审计并按参数提交返回审计编号。
        result = await db.execute(
            select(BackgroundTask)
            .where(
                BackgroundTask.uid == uid,
                BackgroundTask.session_id == session_id,
                BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
            )
            .order_by(BackgroundTask.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        tasks = list(result.scalars().all())
        pending_tasks = [task for task in tasks if task.status == BackgroundTaskStatus.PENDING]
        running_tasks = [task for task in tasks if task.status == BackgroundTaskStatus.RUNNING]
        audit_ids: list[int] = []
        audit_id_set: set[int] = set()

        for task in pending_tasks:
            cancelled = await self._cancel_task_conditionally(db, task, require_unexpired_lease=False)
            if not cancelled:
                continue
            audit_marked = await self._mark_audit_cancelled(db, task, error_reason=t(ERR_BACKGROUND_TASK_CANCELLED_BEFORE_EXECUTION))
            if audit_marked and task.audit_record_id is not None and task.audit_record_id not in audit_id_set:
                audit_id_set.add(task.audit_record_id)
                audit_ids.append(task.audit_record_id)

        marked_running_audit_ids: set[int] = set()
        for task in running_tasks:
            cancelled = await self._cancel_task_conditionally(db, task, require_unexpired_lease=False)
            if not cancelled:
                continue
            if task.audit_record_id is None or task.audit_record_id in marked_running_audit_ids:
                continue
            audit_marked = await self._mark_audit_unknown(db, task, error_reason=t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
            if audit_marked:
                marked_running_audit_ids.add(task.audit_record_id)
                if task.audit_record_id not in audit_id_set:
                    audit_id_set.add(task.audit_record_id)
                    audit_ids.append(task.audit_record_id)

        reply_result = await db.execute(
            update(BackgroundTask)
            .where(
                BackgroundTask.uid == uid,
                BackgroundTask.session_id == session_id,
                BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED]),
                BackgroundTask.auto_reply.is_(True),
                BackgroundTask.reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
            )
            .values(
                auto_reply=False,
                reply_status=BackgroundTaskReplyStatus.NONE,
                reply_locked_by=None,
                reply_lock_until=None,
            )
            .execution_options(synchronize_session=False)
        )
        if (reply_result.rowcount or 0) > 0:
            notify_after_commit(db, NotificationTopic.BACKGROUND_TASK, uid=uid, session_id=session_id)

        if commit:
            await db.commit()
        else:
            await db.flush()
        return audit_ids

    async def cancel_by_origin_work(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        work_ids: list[int],
        commit: bool = True,
    ) -> list[int]:
        # 按来源工作范围结束任务与自动回复，同步审计并按参数提交返回审计编号。
        if not work_ids:
            return []

        conditions = [
            BackgroundTask.uid == uid,
            BackgroundTask.session_id == session_id,
            BackgroundTask.profile_id == profile_id,
            BackgroundTask.extra["origin_work_id"].as_integer().in_(work_ids),
        ]
        result = await db.execute(
            select(BackgroundTask)
            .where(
                *conditions,
                BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
            )
            .order_by(BackgroundTask.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        tasks = list(result.scalars().all())
        pending_tasks = [task for task in tasks if task.status == BackgroundTaskStatus.PENDING]
        running_tasks = [task for task in tasks if task.status == BackgroundTaskStatus.RUNNING]
        audit_ids: list[int] = []
        audit_id_set: set[int] = set()

        for task in pending_tasks:
            cancelled = await self._cancel_task_conditionally(db, task, require_unexpired_lease=False)
            if not cancelled:
                continue
            audit_marked = await self._mark_audit_cancelled(db, task, error_reason=t(ERR_BACKGROUND_TASK_CANCELLED_BEFORE_EXECUTION))
            if audit_marked and task.audit_record_id is not None and task.audit_record_id not in audit_id_set:
                audit_id_set.add(task.audit_record_id)
                audit_ids.append(task.audit_record_id)

        marked_running_audit_ids: set[int] = set()
        for task in running_tasks:
            cancelled = await self._cancel_task_conditionally(db, task, require_unexpired_lease=False)
            if not cancelled:
                continue
            if task.audit_record_id is None or task.audit_record_id in marked_running_audit_ids:
                continue
            audit_marked = await self._mark_audit_unknown(db, task, error_reason=t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
            if audit_marked:
                marked_running_audit_ids.add(task.audit_record_id)
                if task.audit_record_id not in audit_id_set:
                    audit_id_set.add(task.audit_record_id)
                    audit_ids.append(task.audit_record_id)

        reply_result = await db.execute(
            update(BackgroundTask)
            .where(
                *conditions,
                BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED]),
                BackgroundTask.auto_reply.is_(True),
                BackgroundTask.reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
            )
            .values(
                auto_reply=False,
                reply_status=BackgroundTaskReplyStatus.NONE,
                reply_locked_by=None,
                reply_lock_until=None,
            )
            .execution_options(synchronize_session=False)
        )
        if (reply_result.rowcount or 0) > 0:
            notify_after_commit(db, NotificationTopic.BACKGROUND_TASK, uid=uid, session_id=session_id)

        if commit:
            await db.commit()
        else:
            await db.flush()
        return audit_ids

    async def list_cancelled_for_origin_work(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        origin_work_id: int,
        origin_work_identity: str,
    ) -> list[BackgroundTask]:
        # 按来源工作 ID 与来源身份列出结束任务记录。
        result = await db.execute(
            select(BackgroundTask)
            .where(
                BackgroundTask.uid == uid,
                BackgroundTask.session_id == session_id,
                BackgroundTask.profile_id == profile_id,
                BackgroundTask.status == BackgroundTaskStatus.CANCELLED,
                BackgroundTask.extra["origin_work_id"].as_integer() == origin_work_id,
                BackgroundTask.extra["origin_work_identity"].as_string() == origin_work_identity,
            )
            .order_by(BackgroundTask.id.asc())
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def list_startup_audit_record_ids(self, db: AsyncSession, *, before: datetime | None = None) -> set[int]:
        # 读取启动恢复涉及的审计编号。
        conditions = [
            BackgroundTask.audit_record_id.is_not(None),
            or_(
                BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
                and_(
                    BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED]),
                    BackgroundTask.auto_reply.is_(True),
                    BackgroundTask.reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
                ),
            ),
        ]
        if before is not None:
            conditions.append(BackgroundTask.created_at <= before)
        result = await db.execute(select(BackgroundTask.audit_record_id).where(*conditions).distinct())
        return {audit_record_id for audit_record_id in result.scalars().all() if audit_record_id is not None}

    async def clear_all_for_startup(self, db: AsyncSession, *, before: datetime | None = None, commit: bool = True) -> int:
        # 按创建时间范围结束任务与待交付回复，同步审计并按参数提交返回数量。
        conditions = [
            or_(
                BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
                and_(
                    BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED]),
                    BackgroundTask.auto_reply.is_(True),
                    BackgroundTask.reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
                ),
            )
        ]
        if before is not None:
            conditions.append(BackgroundTask.created_at <= before)
        result = await db.execute(select(BackgroundTask).where(*conditions).order_by(BackgroundTask.id).with_for_update().execution_options(populate_existing=True))
        tasks = list(result.scalars().all())
        snapshot_ids = [task.id for task in tasks if task.id is not None and task.status in [BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED] and task.auto_reply is True and task.reply_status in [BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]]
        pending_tasks = [task for task in tasks if task.status == BackgroundTaskStatus.PENDING]
        running_tasks = [task for task in tasks if task.status == BackgroundTaskStatus.RUNNING]
        cleared_count = 0
        reply_update_count = 0

        for task in pending_tasks:
            cancelled = await self._cancel_task_conditionally(db, task, require_unexpired_lease=False)
            if not cancelled:
                continue
            cleared_count += 1
            if task.audit_execution_record_id is not None:
                await self._mark_audit_cancelled(db, task, error_reason=t(ERR_BACKGROUND_TASK_CANCELLED_BEFORE_EXECUTION))

        marked_running_audit_ids: set[int] = set()
        for task in running_tasks:
            cancelled = await self._cancel_task_conditionally(db, task, require_unexpired_lease=False)
            if not cancelled:
                continue
            cleared_count += 1
            if task.audit_record_id is None or task.audit_record_id in marked_running_audit_ids:
                continue
            audit_marked = await self._mark_audit_unknown(db, task, error_reason=t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
            if audit_marked:
                marked_running_audit_ids.add(task.audit_record_id)

        if snapshot_ids:
            reply_result = await db.execute(
                update(BackgroundTask)
                .where(
                    BackgroundTask.id.in_(snapshot_ids),
                    BackgroundTask.status.in_([BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED]),
                    BackgroundTask.auto_reply.is_(True),
                    BackgroundTask.reply_status.in_([BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING]),
                )
                .values(
                    auto_reply=False,
                    reply_status=BackgroundTaskReplyStatus.NONE,
                    reply_locked_by=None,
                    reply_lock_until=None,
                )
                .execution_options(synchronize_session=False)
            )
            cleared_count += reply_result.rowcount or 0
            reply_update_count = reply_result.rowcount or 0

        if reply_update_count > 0:
            notify_after_commit(db, NotificationTopic.BACKGROUND_TASK)

        if commit:
            await db.commit()
        else:
            await db.flush()
        return cleared_count

    async def list_active_user_tasks(self, db: AsyncSession, *, uid: str, session_id: str | None = None, skip: int = 0, limit: int = 100) -> list[BackgroundTask]:
        # 按用户归属和会话范围列出活动任务。
        stmt = select(BackgroundTask).where(BackgroundTask.uid == uid).where(BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING])).order_by(BackgroundTask.created_at.desc()).offset(skip).limit(limit)
        if session_id:
            stmt = stmt.where(BackgroundTask.session_id == session_id)
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def list_running_by_session(self, db: AsyncSession, *, session_id: str) -> list[BackgroundTask]:
        # 按会话列出执行中的任务。
        stmt = select(BackgroundTask).where(BackgroundTask.session_id == session_id).where(BackgroundTask.status == BackgroundTaskStatus.RUNNING).order_by(BackgroundTask.created_at.asc())
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def get_user_task(self, db: AsyncSession, *, task_id: int, uid: str) -> BackgroundTask | None:
        # 按任务编号和用户归属查询任务。
        stmt = select(BackgroundTask).where(BackgroundTask.id == task_id).where(BackgroundTask.uid == uid)
        result = await db.execute(stmt)
        return result.scalars().first()

    async def try_claim(self, db: AsyncSession, *, task_id: int, worker_id: str, lease_seconds: int = 300) -> BackgroundTask | None:
        # 按执行者领取任务租约并提交。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        started_at = await get_database_time(db)
        stmt = (
            update(BackgroundTask)
            .where(BackgroundTask.id == task_id)
            .where(BackgroundTask.status == BackgroundTaskStatus.PENDING)
            .where(self._not_unknown_audit_condition())
            .values(
                status=BackgroundTaskStatus.RUNNING,
                locked_by=worker_id,
                lock_until=now + lease_seconds,
                attempt_count=BackgroundTask.attempt_count + 1,
                started_at=started_at,
            )
        )
        result = await db.execute(stmt)
        await db.commit()
        if result.rowcount != 1:
            return None
        return await self.get(db, task_id)

    async def renew_lease(self, db: AsyncSession, *, task_id: int, worker_id: str, lease_seconds: int = 300) -> bool:
        # 按执行者续期任务租约并提交。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        result = await db.execute(
            update(BackgroundTask)
            .where(
                BackgroundTask.id == task_id,
                BackgroundTask.status == BackgroundTaskStatus.RUNNING,
                BackgroundTask.locked_by == worker_id,
                BackgroundTask.lock_until >= now,
            )
            .values(lock_until=now + lease_seconds)
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount == 1

    async def mark_execution_started(self, db: AsyncSession, *, task_id: int, worker_id: str, extra: dict[str, Any]) -> bool:
        # 按执行者和数据库租约时间保存执行开始数据并提交。
        now = await get_database_timestamp(db)
        result = await db.execute(
            update(BackgroundTask)
            .where(
                BackgroundTask.id == task_id,
                BackgroundTask.status == BackgroundTaskStatus.RUNNING,
                BackgroundTask.locked_by == worker_id,
                BackgroundTask.lock_until >= now,
            )
            .values(extra=extra)
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount == 1

    async def release_claim(self, db: AsyncSession, *, task_id: int, worker_id: str, expected_lock_until: int | None = None) -> bool:
        # 按来源工作或审计关联保存执行情况结果，其余任务释放占用并恢复待执行状态后提交。
        task = await self.get(db, task_id)
        if task is None:
            return False
        has_origin_work = self._has_origin_work(task)
        if task.audit_execution_record_id is not None or has_origin_work:
            if task.status != BackgroundTaskStatus.RUNNING or task.locked_by != worker_id or task.lock_until is None or (expected_lock_until is not None and task.lock_until != expected_lock_until):
                return False
            unknown_error = t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN)
            return await self.mark_execution_unknown(
                db,
                task_id=task_id,
                worker_id=worker_id,
                error=unknown_error,
                result=({"status": "execution_unknown", "tool_name": task.tool_name, "error": unknown_error} if has_origin_work else build_background_task_failure_result(task.tool_name, unknown_error)),
                auto_reply=task.auto_reply,
                expected_lock_until=expected_lock_until if expected_lock_until is not None else task.lock_until,
            )
        result = await db.execute(
            update(BackgroundTask)
            .where(
                BackgroundTask.id == task_id,
                BackgroundTask.status == BackgroundTaskStatus.RUNNING,
                BackgroundTask.locked_by == worker_id,
                BackgroundTask.lock_until == (expected_lock_until if expected_lock_until is not None else task.lock_until),
            )
            .values(
                status=BackgroundTaskStatus.PENDING,
                locked_by=None,
                lock_until=None,
            )
            .execution_options(synchronize_session=False)
        )
        if result.rowcount == 1:
            _notify_background_task(
                db,
                task_id=task_id,
                uid=task.uid,
                session_id=task.session_id,
                profile_id=task.profile_id,
            )
        await db.commit()
        return result.rowcount == 1

    async def mark_succeeded(
        self,
        db: AsyncSession,
        *,
        task_id: int,
        worker_id: str,
        result: dict[str, Any],
        auto_reply: bool,
        commit: bool = True,
    ) -> bool:
        # 保存完成结果及回复状态，按参数提交。
        now = await get_database_timestamp(db)
        finished_at = await get_database_time(db)
        update_result = await db.execute(
            update(BackgroundTask)
            .where(
                BackgroundTask.id == task_id,
                BackgroundTask.status == BackgroundTaskStatus.RUNNING,
                BackgroundTask.locked_by == worker_id,
                BackgroundTask.lock_until >= now,
            )
            .values(
                status=BackgroundTaskStatus.SUCCEEDED,
                result=result,
                error=None,
                finished_at=finished_at,
                lock_until=None,
                locked_by=None,
                reply_status=BackgroundTaskReplyStatus.PENDING if auto_reply else BackgroundTaskReplyStatus.NONE,
                reply_locked_by=None,
                reply_lock_until=None,
            )
            .execution_options(synchronize_session=False)
        )
        if update_result.rowcount == 1:
            _notify_background_task(db, task_id=task_id)
        if commit:
            await db.commit()
        return update_result.rowcount == 1

    async def mark_failed(
        self,
        db: AsyncSession,
        *,
        task_id: int,
        worker_id: str,
        error: str,
        result: dict[str, Any],
        auto_reply: bool,
        extra: dict[str, Any] | None = None,
        commit: bool = True,
        require_unexpired_lease: bool = True,
        expected_lock_until: int | None = None,
    ) -> bool:
        # 按执行者和可选租约条件保存处理结果说明与扩展数据，释放占用并安排回复状态。
        now = await get_database_timestamp(db)
        finished_at = await get_database_time(db)
        values: dict[str, Any] = {
            "status": BackgroundTaskStatus.FAILED,
            "result": result,
            "error": error,
            "finished_at": finished_at,
            "lock_until": None,
            "locked_by": None,
            "reply_status": BackgroundTaskReplyStatus.PENDING if auto_reply else BackgroundTaskReplyStatus.NONE,
            "reply_locked_by": None,
            "reply_lock_until": None,
        }
        if extra is not None:
            values["extra"] = extra
        conditions = [
            BackgroundTask.id == task_id,
            BackgroundTask.status == BackgroundTaskStatus.RUNNING,
            BackgroundTask.locked_by == worker_id,
        ]
        if expected_lock_until is not None:
            conditions.append(BackgroundTask.lock_until == expected_lock_until)
        if require_unexpired_lease:
            conditions.append(BackgroundTask.lock_until >= now)
        update_result = await db.execute(update(BackgroundTask).where(*conditions).values(**values).execution_options(synchronize_session=False))
        if update_result.rowcount == 1:
            _notify_background_task(db, task_id=task_id)
        if commit:
            await db.commit()
        return update_result.rowcount == 1

    async def _mark_audit_unknown(self, db: AsyncSession, task: BackgroundTask, *, error_reason: str) -> bool:
        # 使用执行凭证同步审计执行情况。
        if task.audit_record_id is None or task.audit_execution_record_id is None:
            return False
        execution = await audit_crud.get_execution_record(db, task.audit_execution_record_id)
        if execution is None:
            return False
        return await audit_crud.mark_execution_unknown(
            db,
            audit_record_id=task.audit_record_id,
            claim_token=execution.claim_token,
            execution_record_id=task.audit_execution_record_id,
            error_reason=error_reason,
            commit=False,
        )

    async def _mark_audit_cancelled(self, db: AsyncSession, task: BackgroundTask, *, error_reason: str) -> bool:
        # 按执行凭证结束执行尝试并汇总执行轮次。
        if task.audit_record_id is None or task.audit_execution_record_id is None:
            return False
        execution = await audit_crud.get_execution_record(db, task.audit_execution_record_id)
        if execution is None:
            return False
        cancelled = await audit_crud.cancel_execution_attempt(
            db,
            audit_record_id=task.audit_record_id,
            execution_record_id=task.audit_execution_record_id,
            claim_token=execution.claim_token,
            error_reason=error_reason,
            commit=False,
        )
        if not cancelled:
            return False
        await audit_crud.finish_execution_round_if_complete(
            db,
            audit_record_id=task.audit_record_id,
            claim_token=execution.claim_token,
            commit=False,
        )
        return True

    async def mark_execution_unknown(
        self,
        db: AsyncSession,
        *,
        task_id: int,
        worker_id: str,
        error: str,
        result: dict[str, Any],
        auto_reply: bool,
        require_unexpired_lease: bool = False,
        expected_lock_until: int | None = None,
    ) -> bool:
        # 保存任务执行情况、结果说明及审计关联状态后提交。
        task = await self.get(db, task_id)
        if task is None:
            return False
        has_origin_work = self._has_origin_work(task)
        extra = {
            **(task.extra if isinstance(task.extra, dict) else {}),
        }
        if task.audit_execution_record_id is None or has_origin_work:
            extra["execution_unknown"] = True
        if task.audit_execution_record_id is not None:
            extra["audit_execution_unknown"] = True
        marked = await self.mark_failed(
            db,
            task_id=task_id,
            worker_id=worker_id,
            error=error,
            result=result,
            auto_reply=auto_reply,
            extra=extra,
            commit=False,
            require_unexpired_lease=require_unexpired_lease,
            expected_lock_until=expected_lock_until,
        )
        if not marked:
            await db.rollback()
            return False
        if task.audit_execution_record_id is None:
            await db.commit()
            return True
        audit_marked = await self._mark_audit_unknown(db, task, error_reason=error)
        if not audit_marked:
            execution = await audit_crud.get_execution_record(db, task.audit_execution_record_id)
            record = await audit_crud.get_record(db, task.audit_record_id) if task.audit_record_id is not None else None
            audit_marked = execution is not None and execution.status == "execution_unknown" and record is not None and record.status == "execution_unknown"
        if not audit_marked:
            await db.rollback()
            return False
        await db.commit()
        return True

    async def _cancel_task_conditionally(self, db: AsyncSession, task: BackgroundTask, *, deleted_session: bool = False, require_unexpired_lease: bool = True) -> bool:
        # 按快照状态、执行者和租约条件结束任务并释放占用，按会话清理需要调整任务归属并登记通知。
        conditions = [
            BackgroundTask.id == task.id,
            BackgroundTask.status == task.status,
        ]
        values: dict[str, Any] = {
            "status": BackgroundTaskStatus.CANCELLED,
            "auto_reply": False,
            "reply_status": BackgroundTaskReplyStatus.NONE,
            "finished_at": get_local_time(),
            "locked_by": None,
            "lock_until": None,
            "reply_locked_by": None,
            "reply_lock_until": None,
        }
        if task.status == BackgroundTaskStatus.RUNNING:
            conditions.extend([BackgroundTask.locked_by == task.locked_by, BackgroundTask.lock_until == task.lock_until])
            if require_unexpired_lease:
                conditions.append(BackgroundTask.lock_until >= await get_database_timestamp(db))
            if deleted_session and task.id is not None:
                values["session_id"] = f"deleted-session:{task.id}"
        result = await db.execute(update(BackgroundTask).where(*conditions).values(**values).execution_options(synchronize_session=False))
        if (result.rowcount or 0) == 1:
            _notify_background_task(
                db,
                task_id=task.id,
                uid=task.uid,
                session_id=task.session_id,
                profile_id=task.profile_id,
            )
        return (result.rowcount or 0) == 1

    async def cancel_user_task(self, db: AsyncSession, *, task_id: int, uid: str) -> BackgroundTask | None:
        # 结束归属任务并同步审计，提交后返回当前任务。
        task = await self.get_user_task(db, task_id=task_id, uid=uid)
        if not task or task.status in {BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED, BackgroundTaskStatus.CANCELLED}:
            return task
        was_running = task.status == BackgroundTaskStatus.RUNNING
        cancelled = await self._cancel_task_conditionally(db, task)
        if not cancelled:
            await db.rollback()
            return await self.get_user_task(db, task_id=task_id, uid=uid)
        if task.audit_execution_record_id is not None:
            audit_marked = await self._mark_audit_unknown(db, task, error_reason=t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN)) if was_running else await self._mark_audit_cancelled(db, task, error_reason=t(ERR_BACKGROUND_TASK_CANCELLED_BEFORE_EXECUTION))
            if not audit_marked:
                await db.rollback()
                return await self.get_user_task(db, task_id=task_id, uid=uid)
        await db.commit()
        await db.refresh(task)
        return task

    async def fail_tasks_for_terminal_audits(self, db: AsyncSession, *, error: str) -> int:
        # 按已结束审计轮次结束关联活动任务并提交。
        terminal_audit_ids = select(AuditRecord.id).where(AuditRecord.status.in_(AUDIT_TERMINAL_STATUSES))
        result = await db.execute(
            select(BackgroundTask).where(
                BackgroundTask.audit_record_id.in_(terminal_audit_ids),
                BackgroundTask.audit_execution_record_id.is_not(None),
                BackgroundTask.status.in_([BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING]),
            )
        )
        tasks = list(result.scalars().all())
        failed_count = 0
        for task in tasks:
            conditions = [
                BackgroundTask.id == task.id,
                BackgroundTask.status == task.status,
            ]
            if task.status == BackgroundTaskStatus.RUNNING:
                conditions.extend([BackgroundTask.locked_by == task.locked_by, BackgroundTask.lock_until == task.lock_until])
            update_result = await db.execute(
                update(BackgroundTask)
                .where(*conditions)
                .values(
                    status=BackgroundTaskStatus.FAILED,
                    error=error,
                    result=build_background_task_failure_result(task.tool_name, error),
                    finished_at=get_local_time(),
                    locked_by=None,
                    lock_until=None,
                    reply_status=BackgroundTaskReplyStatus.PENDING if task.auto_reply else BackgroundTaskReplyStatus.NONE,
                    reply_locked_by=None,
                    reply_lock_until=None,
                )
                .execution_options(synchronize_session=False)
            )
            if update_result.rowcount == 1:
                _notify_background_task(
                    db,
                    task_id=task.id,
                    uid=task.uid,
                    session_id=task.session_id,
                    profile_id=task.profile_id,
                )
            failed_count += update_result.rowcount or 0
        await db.commit()
        return failed_count

    async def requeue_expired_running(self, db: AsyncSession, *, profile_id: int, max_attempts_error: str, max_attempts: int = 3) -> list[int]:
        # 按配置读取租约到期任务，依据审计或来源关联和尝试次数安排再次执行或保存结束结果，返回待回传任务编号。
        now = await get_database_timestamp(db)
        finished_at = await get_database_time(db)
        result = await db.execute(
            select(BackgroundTask).where(
                BackgroundTask.profile_id == profile_id,
                BackgroundTask.status == BackgroundTaskStatus.RUNNING,
                BackgroundTask.lock_until < now,
            )
        )
        expired_tasks = list(result.scalars().all())
        reply_task_ids: list[int] = []
        for task in expired_tasks:
            if task.id is None:
                continue
            conditions = (
                BackgroundTask.id == task.id,
                BackgroundTask.status == BackgroundTaskStatus.RUNNING,
                BackgroundTask.locked_by == task.locked_by,
                BackgroundTask.lock_until == task.lock_until,
                BackgroundTask.lock_until < now,
            )
            has_origin_work = self._has_origin_work(task)
            if task.audit_execution_record_id is not None or has_origin_work:
                unknown_error = t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN)
                marked = await self.mark_execution_unknown(
                    db,
                    task_id=task.id,
                    worker_id=task.locked_by,
                    error=unknown_error,
                    result=({"status": "execution_unknown", "tool_name": task.tool_name, "error": unknown_error} if has_origin_work else build_background_task_failure_result(task.tool_name, unknown_error)),
                    auto_reply=task.auto_reply,
                    require_unexpired_lease=False,
                    expected_lock_until=task.lock_until,
                )
                if marked and task.auto_reply:
                    reply_task_ids.append(task.id)
            elif task.attempt_count >= max_attempts:
                update_result = await db.execute(
                    update(BackgroundTask)
                    .where(*conditions)
                    .values(
                        status=BackgroundTaskStatus.FAILED,
                        error=max_attempts_error,
                        result=build_background_task_failure_result(task.tool_name, max_attempts_error),
                        finished_at=finished_at,
                        locked_by=None,
                        lock_until=None,
                        reply_status=BackgroundTaskReplyStatus.PENDING if task.auto_reply else BackgroundTaskReplyStatus.NONE,
                        reply_locked_by=None,
                        reply_lock_until=None,
                    )
                    .execution_options(synchronize_session=False)
                )
                if update_result.rowcount == 1 and task.auto_reply:
                    reply_task_ids.append(task.id)
            else:
                await db.execute(
                    update(BackgroundTask)
                    .where(*conditions)
                    .values(
                        status=BackgroundTaskStatus.PENDING,
                        locked_by=None,
                        lock_until=None,
                    )
                    .execution_options(synchronize_session=False)
                )
        if expired_tasks:
            await db.commit()
        return reply_task_ids


background_task_crud = CRUDBackgroundTask(BackgroundTask)
