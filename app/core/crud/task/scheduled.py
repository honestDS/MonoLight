"""
用户会话定时任务数据职责：
负责用户会话定时任务创建、调度状态、下次执行时间、派发结果持久化与范围查询。
调度执行由上层承接。
"""

from datetime import datetime

from sqlalchemy import delete, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.crud.base import CRUDBase
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.core.utils.scheduled_time import get_next_run_times, validate_schedule
from app.core.utils.time import get_local_time
from app.models.scheduled_task import ScheduledTask, ScheduledTaskCreate, ScheduledTaskStatus


def _notify_scheduled_task(db: AsyncSession, task: ScheduledTask) -> None:
    # 登记事务提交后的定时任务通知。
    notify_after_commit(
        db,
        NotificationTopic.SCHEDULED_TASK,
        resource_type="scheduled_task",
        resource_id=task.id,
        uid=task.uid,
        session_id=task.session_id,
    )


class CRUDScheduledTask(CRUDBase[ScheduledTask, ScheduledTaskCreate, ScheduledTaskCreate]):
    async def list_by_sessions(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_ids: list[str],
    ) -> list[ScheduledTask]:
        # 按用户会话集合读取定时任务。
        if not session_ids:
            return []
        result = await db.execute(select(ScheduledTask).where(ScheduledTask.uid == uid, ScheduledTask.session_id.in_(session_ids)).order_by(ScheduledTask.id.asc()))
        return list(result.scalars().all())

    async def create_scheduled_task(
        self,
        db: AsyncSession,
        *,
        name: str,
        uid: str,
        session_id: str,
        message: str,
        interval_seconds: int | None = None,
        cron_expression: str | None = None,
        timezone: str | None = None,
        run_once: bool = False,
    ) -> ScheduledTask:
        # 校验调度规则、计算首次执行时间并创建任务，登记提交通知。
        now = get_local_time()
        cron_expression = validate_schedule(
            interval_seconds=interval_seconds,
            cron_expression=cron_expression,
            timezone=timezone,
            run_once=run_once,
        )
        scheduled_task = ScheduledTask(
            name=name,
            uid=uid,
            session_id=session_id,
            message=message,
            interval_seconds=interval_seconds,
            cron_expression=cron_expression,
            timezone=timezone,
            run_once=run_once,
            next_run_at=get_next_run_times(
                interval_seconds=interval_seconds,
                cron_expression=cron_expression,
                timezone=timezone,
                run_once=run_once,
                after=now,
                count=1,
            )[0],
        )
        db.add(scheduled_task)
        await db.flush()
        _notify_scheduled_task(db, scheduled_task)
        await db.commit()
        await db.refresh(scheduled_task)
        return scheduled_task

    async def list_tasks(
        self,
        db: AsyncSession,
        *,
        uid: str,
        is_admin: bool = False,
        skip: int = 0,
        limit: int = 100,
        status: ScheduledTaskStatus | None = None,
        session_id: str | None = None,
    ) -> list[ScheduledTask]:
        # 按用户或管理员范围筛选并分页读取定时任务。
        stmt = select(ScheduledTask).order_by(ScheduledTask.created_at.desc(), ScheduledTask.id.desc()).offset(skip).limit(limit)
        if not is_admin:
            stmt = stmt.where(ScheduledTask.uid == uid)
        if status is not None:
            stmt = stmt.where(ScheduledTask.status == status)
        if session_id is not None:
            stmt = stmt.where(ScheduledTask.session_id == session_id)
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def count_tasks(
        self,
        db: AsyncSession,
        *,
        uid: str,
        is_admin: bool = False,
        status: ScheduledTaskStatus | None = None,
        session_id: str | None = None,
    ) -> int:
        # 按用户或管理员范围筛选并统计定时任务。
        stmt = select(func.count()).select_from(ScheduledTask)
        if not is_admin:
            stmt = stmt.where(ScheduledTask.uid == uid)
        if status is not None:
            stmt = stmt.where(ScheduledTask.status == status)
        if session_id is not None:
            stmt = stmt.where(ScheduledTask.session_id == session_id)
        result = await db.execute(stmt)
        return result.scalar() or 0

    async def list_due(
        self,
        db: AsyncSession,
        *,
        limit: int = 100,
        task_ids: set[int] | None = None,
        exclude_ids: set[int] | None = None,
    ) -> list[ScheduledTask]:
        # 读取启用且到达执行时间的定时任务。
        if task_ids is not None and not task_ids:
            return []
        now = get_local_time()
        stmt = select(ScheduledTask).where(ScheduledTask.status == ScheduledTaskStatus.ENABLED).where(ScheduledTask.next_run_at <= now)
        if task_ids is not None:
            stmt = stmt.where(ScheduledTask.id.in_(task_ids))
        if exclude_ids:
            stmt = stmt.where(ScheduledTask.id.not_in(exclude_ids))
        stmt = stmt.order_by(ScheduledTask.next_run_at.asc()).limit(limit)
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def get_next_run_at(
        self,
        db: AsyncSession,
        *,
        exclude_ids: set[int] | None = None,
    ) -> datetime | None:
        # 读取启用任务的最早计划时间。
        stmt = select(func.min(ScheduledTask.next_run_at)).where(ScheduledTask.status == ScheduledTaskStatus.ENABLED)
        if exclude_ids:
            stmt = stmt.where(ScheduledTask.id.not_in(exclude_ids))
        result = await db.execute(stmt)
        return result.scalar_one_or_none()

    async def update_scheduled_task(self, db: AsyncSession, *, scheduled_task: ScheduledTask, obj_in: dict) -> ScheduledTask:
        # 保存输入字段与更新时间，登记提交通知并重载任务。
        for field, value in obj_in.items():
            setattr(scheduled_task, field, value)
        scheduled_task.updated_at = get_local_time()
        db.add(scheduled_task)
        _notify_scheduled_task(db, scheduled_task)
        await db.commit()
        await db.refresh(scheduled_task)
        return scheduled_task

    async def mark_dispatched(self, db: AsyncSession, *, scheduled_task: ScheduledTask, message_id: int) -> ScheduledTask:
        # 保存执行时间、触发消息与累计次数，推进任务安排并登记提交通知。
        now = get_local_time()
        scheduled_task.last_run_at = now
        scheduled_task.last_message_id = message_id
        scheduled_task.run_count += 1
        if scheduled_task.run_once:
            scheduled_task.status = ScheduledTaskStatus.DISABLED
        else:
            scheduled_task.next_run_at = get_next_run_times(
                interval_seconds=scheduled_task.interval_seconds,
                cron_expression=scheduled_task.cron_expression,
                timezone=scheduled_task.timezone,
                after=now,
                count=1,
            )[0]
        scheduled_task.updated_at = now
        db.add(scheduled_task)
        _notify_scheduled_task(db, scheduled_task)
        await db.commit()
        await db.refresh(scheduled_task)
        return scheduled_task

    async def mark_skipped(self, db: AsyncSession, *, scheduled_task: ScheduledTask) -> ScheduledTask:
        # 按计划结束当前安排或推进下次时间，保留当前执行次数并登记提交通知。
        now = get_local_time()
        if scheduled_task.run_once:
            scheduled_task.status = ScheduledTaskStatus.DISABLED
        else:
            scheduled_task.next_run_at = get_next_run_times(
                interval_seconds=scheduled_task.interval_seconds,
                cron_expression=scheduled_task.cron_expression,
                timezone=scheduled_task.timezone,
                after=now,
                count=1,
            )[0]
        scheduled_task.updated_at = now
        db.add(scheduled_task)
        _notify_scheduled_task(db, scheduled_task)
        await db.commit()
        await db.refresh(scheduled_task)
        return scheduled_task

    async def disable_task(self, db: AsyncSession, *, scheduled_task: ScheduledTask) -> ScheduledTask:
        # 保存指定任务的调度暂停状态，登记提交通知。
        scheduled_task.status = ScheduledTaskStatus.DISABLED
        scheduled_task.updated_at = get_local_time()
        db.add(scheduled_task)
        _notify_scheduled_task(db, scheduled_task)
        await db.commit()
        await db.refresh(scheduled_task)
        return scheduled_task

    async def disable_by_session(self, db: AsyncSession, *, uid: str, session_id: str) -> int:
        # 保存用户会话任务的调度暂停状态，登记提交通知并返回数量。
        stmt = select(ScheduledTask).where(ScheduledTask.uid == uid).where(ScheduledTask.session_id == session_id).where(ScheduledTask.status == ScheduledTaskStatus.ENABLED)
        result = await db.execute(stmt)
        scheduled_tasks = list(result.scalars().all())
        now = get_local_time()
        for scheduled_task in scheduled_tasks:
            scheduled_task.status = ScheduledTaskStatus.DISABLED
            scheduled_task.updated_at = now
            db.add(scheduled_task)
            _notify_scheduled_task(db, scheduled_task)
        if scheduled_tasks:
            await db.commit()
        return len(scheduled_tasks)

    async def delete_by_session(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str | None = None,
        is_admin: bool = False,
        commit: bool = True,
    ) -> int:
        # 按用户或管理员会话范围删除任务并按参数提交。
        conditions = [ScheduledTask.session_id == session_id]
        if not is_admin:
            conditions.append(ScheduledTask.uid == uid)
        result = await db.execute(delete(ScheduledTask).where(*conditions).execution_options(synchronize_session=False))
        if result.rowcount:
            notify_after_commit(
                db,
                NotificationTopic.SCHEDULED_TASK,
                uid=uid if not is_admin else None,
                session_id=session_id,
            )
        if commit:
            await db.commit()
        return result.rowcount or 0

    async def delete_task(self, db: AsyncSession, *, scheduled_task: ScheduledTask) -> None:
        # 删除指定任务并登记提交通知。
        _notify_scheduled_task(db, scheduled_task)
        await db.delete(scheduled_task)
        await db.commit()

    async def delete_user_task(self, db: AsyncSession, *, task_id: int, uid: str, session_id: str) -> bool:
        # 按任务、用户与会话条件删除任务，返回生效标记并登记提交通知。
        result = await db.execute(
            delete(ScheduledTask)
            .where(
                ScheduledTask.id == task_id,
                ScheduledTask.uid == uid,
                ScheduledTask.session_id == session_id,
            )
            .execution_options(synchronize_session=False)
        )
        if result.rowcount:
            notify_after_commit(
                db,
                NotificationTopic.SCHEDULED_TASK,
                resource_type="scheduled_task",
                resource_id=task_id,
                uid=uid,
                session_id=session_id,
            )
        await db.commit()
        return result.rowcount == 1


scheduled_task_crud = CRUDScheduledTask(ScheduledTask)
