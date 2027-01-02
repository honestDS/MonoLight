"""
终端控制命令的数据访问、去重入队、租约领取、结果保存和状态通知。
"""

from typing import Any

from sqlalchemy import exists, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import ERR_TERMINAL_COMMAND_RESULT_ERROR_EXCLUSIVE
from app.core.i18n import t
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.core.terminal.schemas import TERMINAL_SESSION_FINAL_STATUSES, TerminalAction
from app.models.terminal_session import TerminalControlCommand, TerminalControlCommandStatus, TerminalSession
from app.providers.database.client import ensure_sqlite_outer_transaction
from app.providers.database.time import get_database_time, get_database_timestamp


class CRUDTerminalControlCommand:
    @staticmethod
    def _session_lease_available(worker_id: str, now: Any):
        # 构造执行者持有有效会话租约的查询条件。
        return exists(
            select(TerminalSession.terminal_session_id).where(
                TerminalSession.terminal_session_id == TerminalControlCommand.terminal_session_id,
                TerminalSession.locked_by == worker_id,
                TerminalSession.lock_until >= now,
            )
        )

    async def get(self, db: AsyncSession, command_id: int) -> TerminalControlCommand | None:
        # 按控制命令编号读取控制命令记录。
        result = await db.execute(select(TerminalControlCommand).where(TerminalControlCommand.id == command_id).execution_options(populate_existing=True))
        return result.scalars().first()

    async def get_by_session_request(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        request_id: str,
    ) -> TerminalControlCommand | None:
        # 按终端会话和请求标识读取控制命令记录。
        result = await db.execute(
            select(TerminalControlCommand)
            .where(
                TerminalControlCommand.terminal_session_id == terminal_session_id,
                TerminalControlCommand.request_id == request_id,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def enqueue(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        request_id: str,
        action: TerminalAction,
        payload: dict[str, Any],
        payload_hash: str,
        *,
        commit: bool = True,
    ) -> tuple[TerminalControlCommand, bool]:
        # 按会话请求标识去重入队，返回命令与新增标记，登记通知并按参数提交或刷新事务。
        existing = await self.get_by_session_request(db, terminal_session_id, request_id)
        if existing is not None:
            return existing, False

        command = TerminalControlCommand(
            terminal_session_id=terminal_session_id,
            request_id=request_id,
            action=action,
            payload=payload,
            payload_hash=payload_hash,
            status=TerminalControlCommandStatus.PENDING,
        )
        db.add(command)
        notify_after_commit(
            db,
            NotificationTopic.TERMINAL_COMMAND,
            event="queued",
            resource_type="terminal_session",
            resource_id=terminal_session_id,
        )
        try:
            if commit:
                await db.commit()
            else:
                await db.flush()
        except IntegrityError:
            await db.rollback()
            existing = await self.get_by_session_request(db, terminal_session_id, request_id)
            if existing is None:
                raise
            return existing, False
        await db.refresh(command)
        return command, True

    async def list_by_session(
        self,
        db: AsyncSession,
        terminal_session_id: str,
    ) -> list[TerminalControlCommand]:
        # 按终端会话标识按编号顺序读取控制命令集合。
        result = await db.execute(select(TerminalControlCommand).where(TerminalControlCommand.terminal_session_id == terminal_session_id).order_by(TerminalControlCommand.id.asc()))
        return list(result.scalars().all())

    async def list_recent_by_session(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        *,
        limit: int,
    ) -> list[TerminalControlCommand]:
        # 按终端会话标识倒序读取限定数量的近期控制命令。
        result = await db.execute(select(TerminalControlCommand).where(TerminalControlCommand.terminal_session_id == terminal_session_id).order_by(TerminalControlCommand.id.desc()).limit(limit).execution_options(populate_existing=True))
        return list(result.scalars().all())

    async def claim_next(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        worker_id: str,
        lease_seconds: int,
    ) -> TerminalControlCommand | None:
        # 在有效终端会话租约下领取最早待处理命令并提交命令租约。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        updated_at = await get_database_time(db)
        session_result = await db.execute(
            select(TerminalSession.terminal_session_id)
            .where(
                TerminalSession.terminal_session_id == terminal_session_id,
                TerminalSession.locked_by == worker_id,
                TerminalSession.lock_until >= now,
            )
            .with_for_update(skip_locked=True)
        )
        locked_session_id = session_result.scalar_one_or_none()
        if locked_session_id is None:
            await db.commit()
            return None

        session_available = exists(
            select(TerminalSession.terminal_session_id).where(
                TerminalSession.terminal_session_id == TerminalControlCommand.terminal_session_id,
                TerminalSession.locked_by == worker_id,
                TerminalSession.lock_until >= now,
            )
        )
        candidate = (
            select(TerminalControlCommand.id)
            .where(
                TerminalControlCommand.terminal_session_id == terminal_session_id,
                TerminalControlCommand.status == TerminalControlCommandStatus.PENDING,
                session_available,
            )
            .order_by(TerminalControlCommand.id.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        candidate_result = await db.execute(candidate)
        candidate_id = candidate_result.scalar_one_or_none()
        if candidate_id is None:
            await db.commit()
            return None

        result = await db.execute(
            update(TerminalControlCommand)
            .where(
                TerminalControlCommand.id == candidate_id,
                TerminalControlCommand.status == TerminalControlCommandStatus.PENDING,
                session_available,
            )
            .values(
                status=TerminalControlCommandStatus.PROCESSING,
                locked_by=worker_id,
                lock_until=now + lease_seconds,
                updated_at=updated_at,
            )
            .execution_options(synchronize_session=False)
        )
        if result.rowcount != 1:
            await db.commit()
            return None

        claimed = await self.get(db, candidate_id)
        await db.commit()
        return claimed

    async def complete_unowned_pending(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        command_id: int,
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        commit: bool = True,
    ) -> bool:
        # 复核会话已结束且占用已释放后完成待处理命令并保存结果。
        if (result is None) == (error is None):
            raise ValueError(t(ERR_TERMINAL_COMMAND_RESULT_ERROR_EXCLUSIVE))
        finished_at = await get_database_time(db)
        terminal_session_exists = exists(
            select(TerminalSession.terminal_session_id).where(
                TerminalSession.terminal_session_id == terminal_session_id,
                TerminalSession.status.in_(TERMINAL_SESSION_FINAL_STATUSES),
                TerminalSession.locked_by.is_(None),
            )
        )
        values: dict[str, Any]
        if error is None:
            values = {
                "status": TerminalControlCommandStatus.SUCCEEDED,
                "result": result,
                "error": None,
            }
        else:
            values = {
                "status": TerminalControlCommandStatus.FAILED,
                "result": None,
                "error": error,
            }
        values.update(
            {
                "finished_at": finished_at,
                "locked_by": None,
                "lock_until": None,
                "updated_at": finished_at,
            }
        )
        update_result = await db.execute(
            update(TerminalControlCommand)
            .where(
                TerminalControlCommand.id == command_id,
                TerminalControlCommand.terminal_session_id == terminal_session_id,
                TerminalControlCommand.status == TerminalControlCommandStatus.PENDING,
                TerminalControlCommand.locked_by.is_(None),
                terminal_session_exists,
            )
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return update_result.rowcount == 1

    async def mark_succeeded(
        self,
        db: AsyncSession,
        command_id: int,
        worker_id: str,
        result: dict[str, Any],
        *,
        commit: bool = True,
    ) -> bool:
        # 在有效会话与命令租约下保存完成结果，释放命令占用并按参数提交或刷新事务。
        now = await get_database_timestamp(db)
        finished_at = await get_database_time(db)
        session_lease_available = self._session_lease_available(worker_id, now)
        update_result = await db.execute(
            update(TerminalControlCommand)
            .where(
                TerminalControlCommand.id == command_id,
                TerminalControlCommand.status == TerminalControlCommandStatus.PROCESSING,
                TerminalControlCommand.locked_by == worker_id,
                TerminalControlCommand.lock_until >= now,
                session_lease_available,
            )
            .values(
                status=TerminalControlCommandStatus.SUCCEEDED,
                result=result,
                error=None,
                finished_at=finished_at,
                locked_by=None,
                lock_until=None,
                updated_at=finished_at,
            )
            .execution_options(synchronize_session=False)
        )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return update_result.rowcount == 1

    async def mark_failed(
        self,
        db: AsyncSession,
        command_id: int,
        worker_id: str,
        error: str,
    ) -> bool:
        # 在有效会话与命令租约下保存处理说明，释放命令占用并提交。
        now = await get_database_timestamp(db)
        finished_at = await get_database_time(db)
        session_lease_available = self._session_lease_available(worker_id, now)
        update_result = await db.execute(
            update(TerminalControlCommand)
            .where(
                TerminalControlCommand.id == command_id,
                TerminalControlCommand.status == TerminalControlCommandStatus.PROCESSING,
                TerminalControlCommand.locked_by == worker_id,
                TerminalControlCommand.lock_until >= now,
                session_lease_available,
            )
            .values(
                status=TerminalControlCommandStatus.FAILED,
                result=None,
                error=error,
                finished_at=finished_at,
                locked_by=None,
                lock_until=None,
                updated_at=finished_at,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return update_result.rowcount == 1


terminal_control_command_crud = CRUDTerminalControlCommand()


__all__ = [
    "CRUDTerminalControlCommand",
    "terminal_control_command_crud",
]
