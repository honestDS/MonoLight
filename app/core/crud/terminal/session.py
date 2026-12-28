"""
终端会话与控制命令的数据访问、归属及来源关联、租约领取/续期、运行快照和结果保存，进程操作由终端业务层承接。
"""

from collections.abc import Iterable
from datetime import datetime
from typing import Any

from sqlalchemy import and_, delete, exists, func, or_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import ERR_SESSION_NOT_FOUND, ERR_TERMINAL_COMMAND_RESULT_ERROR_EXCLUSIVE, ERR_TERMINAL_PTY_CLOSED, SESSION_REPLY_WORK_CLAIM_INFO_KEY
from app.core.crud.session.reply_work_item import ensure_session_reply_work_claim
from app.core.exceptions import ResourceNotFoundException
from app.core.i18n import t
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.core.terminal.schemas import (
    TERMINAL_SESSION_FINAL_STATUSES,
    TerminalAction,
    TerminalOutputBufferState,
    TerminalSessionStatus,
    generate_terminal_session_id,
    validate_terminal_status_transition,
)
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplyWorkItem
from app.models.terminal_session import (
    TerminalControlCommand,
    TerminalControlCommandStatus,
    TerminalSession,
)
from app.providers.database.client import ensure_sqlite_outer_transaction
from app.providers.database.time import get_database_time, get_database_timestamp


class CRUDTerminalSession:
    async def lock_session(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        *,
        worker_id: str | None = None,
    ) -> TerminalSession | None:
        # 按终端会话标识及可选执行者占用条件锁定并重载终端记录。
        conditions = [TerminalSession.terminal_session_id == terminal_session_id]
        if worker_id is not None:
            conditions.append(TerminalSession.locked_by == worker_id)
        result = await db.execute(update(TerminalSession).where(*conditions).values(next_output_offset=TerminalSession.next_output_offset).execution_options(synchronize_session=False))
        if result.rowcount != 1:
            return None
        result = await db.execute(select(TerminalSession).where(*conditions).with_for_update().execution_options(populate_existing=True))
        return result.scalars().first()

    async def list_inactive_chat_sessions(self, db: AsyncSession, *, before: datetime) -> list[ChatSession]:
        # 按最近消息时间或创建时间列出含终端记录的静置会话。
        last_active = func.coalesce(ChatSession.last_message_at, ChatSession.created_at)
        terminal_session_exists = exists(
            select(TerminalSession.terminal_session_id).where(
                TerminalSession.session_id == ChatSession.session_id,
                TerminalSession.uid == ChatSession.uid,
            )
        )
        result = await db.execute(select(ChatSession).where(terminal_session_exists, last_active < before))
        return list(result.scalars().all())

    async def lock_chat_session(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        inactive_before: datetime | None = None,
    ) -> ChatSession | None:
        # 按用户与会话标识及可选静置时间条件锁定并重载会话记录。
        conditions = [ChatSession.uid == uid, ChatSession.session_id == session_id]
        if inactive_before is not None:
            conditions.append(func.coalesce(ChatSession.last_message_at, ChatSession.created_at) < inactive_before)
        result = await db.execute(update(ChatSession).where(*conditions).values(last_message_at=ChatSession.last_message_at).execution_options(synchronize_session=False))
        if result.rowcount != 1:
            return None
        result = await db.execute(select(ChatSession).where(*conditions).with_for_update().execution_options(populate_existing=True))
        return result.scalars().first()

    async def get(self, db: AsyncSession, terminal_session_id: str) -> TerminalSession | None:
        # 按终端会话标识读取终端记录。
        result = await db.execute(select(TerminalSession).where(TerminalSession.terminal_session_id == terminal_session_id).execution_options(populate_existing=True))
        return result.scalars().first()

    async def list_by_chat_session(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str,
    ) -> list[TerminalSession]:
        # 按用户与会话标识读取终端记录集合。
        result = await db.execute(
            select(TerminalSession)
            .where(
                TerminalSession.session_id == session_id,
                TerminalSession.uid == uid,
            )
            .order_by(TerminalSession.created_at.asc(), TerminalSession.terminal_session_id.asc())
        )
        return list(result.scalars().all())

    async def list_by_tool_calls(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        tool_call_ids: list[str],
    ) -> list[TerminalSession]:
        # 按用户会话、配置和工具调用标识读取终端记录集合。
        if not tool_call_ids:
            return []
        result = await db.execute(
            select(TerminalSession)
            .where(
                TerminalSession.uid == uid,
                TerminalSession.session_id == session_id,
                TerminalSession.profile_id == profile_id,
                TerminalSession.original_tool_call_id.in_(tool_call_ids),
            )
            .order_by(TerminalSession.terminal_session_id.asc())
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def list_by_creator_works(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        origins: list[tuple[int, str]],
    ) -> list[TerminalSession]:
        # 按用户会话、配置及创建者工作身份读取终端记录集合。
        if not origins:
            return []
        origin_conditions = []
        for work_id, identity in origins:
            origin_conditions.append(
                and_(
                    TerminalSession.creator_work_id == work_id,
                    TerminalSession.creator_work_identity == identity,
                )
            )
        result = await db.execute(
            select(TerminalSession)
            .where(
                TerminalSession.uid == uid,
                TerminalSession.session_id == session_id,
                TerminalSession.profile_id == profile_id,
                or_(*origin_conditions),
            )
            .order_by(TerminalSession.terminal_session_id.asc())
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def delete_by_chat_session(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str,
        commit: bool = True,
        terminal_session_ids: list[str] | None = None,
    ) -> int:
        # 按用户会话删除终端及其控制命令，登记提交后通知并按参数提交或刷新事务。
        session_filters = [
            TerminalSession.session_id == session_id,
            TerminalSession.uid == uid,
        ]
        if terminal_session_ids is not None:
            session_filters.append(TerminalSession.terminal_session_id.in_(terminal_session_ids))
        session_ids_result = await db.execute(select(TerminalSession.terminal_session_id).where(*session_filters))
        terminal_session_ids = list(session_ids_result.scalars().all())
        if not terminal_session_ids:
            return 0

        await db.execute(delete(TerminalControlCommand).where(TerminalControlCommand.terminal_session_id.in_(terminal_session_ids)).execution_options(synchronize_session=False))
        result = await db.execute(
            delete(TerminalSession)
            .where(
                TerminalSession.terminal_session_id.in_(terminal_session_ids),
                TerminalSession.session_id == session_id,
                TerminalSession.uid == uid,
            )
            .execution_options(synchronize_session=False)
        )
        if result.rowcount:
            for deleted_terminal_session_id in terminal_session_ids:
                notify_after_commit(
                    db,
                    NotificationTopic.TERMINAL_SESSION,
                    event="deleted",
                    resource_type="terminal_session",
                    resource_id=deleted_terminal_session_id,
                )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return result.rowcount or 0

    async def delete_session(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        *,
        worker_id: str | None = None,
        commit: bool = True,
    ) -> int:
        # 按终端会话及可选执行者占用删除终端和控制命令，登记提交后通知并按参数提交或刷新事务。
        locked_session = await self.lock_session(db, terminal_session_id, worker_id=worker_id)
        if locked_session is None:
            return 0

        await db.execute(delete(TerminalControlCommand).where(TerminalControlCommand.terminal_session_id == locked_session.terminal_session_id).execution_options(synchronize_session=False))
        result = await db.execute(delete(TerminalSession).where(TerminalSession.terminal_session_id == locked_session.terminal_session_id).execution_options(synchronize_session=False))
        if result.rowcount:
            notify_after_commit(
                db,
                NotificationTopic.TERMINAL_SESSION,
                event="deleted",
                resource_type="terminal_session",
                resource_id=locked_session.terminal_session_id,
                uid=locked_session.uid,
                session_id=locked_session.session_id,
                profile_id=locked_session.profile_id,
            )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return result.rowcount or 0

    async def delete_by_uid(self, db: AsyncSession, *, uid: str) -> int:
        # 按用户删除终端及其控制命令并登记提交后通知，由调用方提交事务。
        session_ids_result = await db.execute(select(TerminalSession.terminal_session_id).where(TerminalSession.uid == uid))
        terminal_session_ids = list(session_ids_result.scalars().all())
        if terminal_session_ids:
            await db.execute(delete(TerminalControlCommand).where(TerminalControlCommand.terminal_session_id.in_(terminal_session_ids)).execution_options(synchronize_session=False))
        result = await db.execute(delete(TerminalSession).where(TerminalSession.uid == uid).execution_options(synchronize_session=False))
        if result.rowcount:
            for deleted_terminal_session_id in terminal_session_ids:
                notify_after_commit(
                    db,
                    NotificationTopic.TERMINAL_SESSION,
                    event="deleted",
                    resource_type="terminal_session",
                    resource_id=deleted_terminal_session_id,
                )
        await db.flush()
        return result.rowcount or 0

    async def get_by_audit_execution_record_id(
        self,
        db: AsyncSession,
        audit_execution_record_id: int | None,
    ) -> TerminalSession | None:
        # 按审计执行记录标识读取关联终端记录。
        if audit_execution_record_id is None:
            return None
        result = await db.execute(select(TerminalSession).where(TerminalSession.audit_execution_record_id == audit_execution_record_id).execution_options(populate_existing=True))
        return result.scalars().first()

    async def get_by_unaudited_identity(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        original_tool_call_id: str,
    ) -> TerminalSession | None:
        # 按用户会话和直接工具调用身份读取终端记录。
        result = await db.execute(
            select(TerminalSession)
            .where(
                TerminalSession.uid == uid,
                TerminalSession.session_id == session_id,
                TerminalSession.original_tool_call_id == original_tool_call_id,
                TerminalSession.audit_record_id.is_(None),
                TerminalSession.audit_execution_record_id.is_(None),
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def list_active_audit_execution_record_ids(
        self,
        db: AsyncSession,
        audit_record_id: int,
    ) -> set[int]:
        # 按审计记录标识读取活跃终端关联的审计执行 ID 集合。
        result = await db.execute(
            select(TerminalSession.audit_execution_record_id).where(
                TerminalSession.audit_record_id == audit_record_id,
                TerminalSession.status.not_in(TERMINAL_SESSION_FINAL_STATUSES),
            )
        )
        return {execution_record_id for execution_record_id in result.scalars().all() if isinstance(execution_record_id, int) and not isinstance(execution_record_id, bool) and execution_record_id > 0}

    async def create_session(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        original_tool_call_id: str,
        audit_record_id: int | None,
        audit_execution_record_id: int | None,
        command: str,
        working_directory: str,
        allowed_actions: Iterable[TerminalAction | str],
        output_capacity_bytes: int = 1_048_576,
        terminal_session_id: str | None = None,
        commit: bool = True,
    ) -> TerminalSession:
        # 复核回复占用、会话归属及创建者工作，规范允许操作并写入来源与审计关联，按参数提交或刷新事务。
        await ensure_session_reply_work_claim(db)
        if await self.lock_chat_session(db, uid=uid, session_id=session_id) is None:
            raise ResourceNotFoundException(ERR_SESSION_NOT_FOUND)
        claim = db.info.get(SESSION_REPLY_WORK_CLAIM_INFO_KEY)
        creator_work = None
        if claim is not None:
            creator_work = await db.get(SessionReplyWorkItem, claim[0])
        if claim is not None and (creator_work is None or creator_work.uid != uid or creator_work.session_id != session_id or creator_work.profile_id != profile_id):
            raise ResourceNotFoundException(ERR_SESSION_NOT_FOUND)
        normalized_allowed_actions = sorted({TerminalAction(action).value for action in allowed_actions})
        terminal_session = TerminalSession(
            terminal_session_id=terminal_session_id if terminal_session_id is not None else generate_terminal_session_id(),
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            original_tool_call_id=original_tool_call_id,
            audit_record_id=audit_record_id,
            audit_execution_record_id=audit_execution_record_id,
            command=command,
            working_directory=working_directory,
            allowed_actions=normalized_allowed_actions,
            output_capacity_bytes=output_capacity_bytes,
        )
        if creator_work is not None:
            terminal_session.creator_work_id = creator_work.id
            terminal_session.creator_work_identity = creator_work.dedupe_key
        db.add(terminal_session)
        notify_after_commit(
            db,
            NotificationTopic.TERMINAL_SESSION,
            event="created",
            resource_type="terminal_session",
            resource_id=terminal_session.terminal_session_id,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
        )
        if commit:
            await db.commit()
        else:
            await db.flush()
        await db.refresh(terminal_session)
        return terminal_session

    async def try_claim_starting(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        worker_id: str,
        lease_seconds: int,
    ) -> TerminalSession | None:
        # 领取指定启动会话或延续指定执行者的有效占用并提交租约更新。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        updated_at = await get_database_time(db)
        claimable = or_(
            and_(
                TerminalSession.locked_by.is_(None),
                TerminalSession.lock_until.is_(None),
            ),
            and_(
                TerminalSession.locked_by == worker_id,
                TerminalSession.lock_until >= now,
            ),
        )
        result = await db.execute(
            update(TerminalSession)
            .where(
                TerminalSession.terminal_session_id == terminal_session_id,
                TerminalSession.status == TerminalSessionStatus.STARTING,
                claimable,
            )
            .values(
                locked_by=worker_id,
                lock_until=now + lease_seconds,
                updated_at=updated_at,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        if result.rowcount != 1:
            return None
        return await self.get(db, terminal_session_id)

    async def claim_next_starting(
        self,
        db: AsyncSession,
        worker_id: str,
        lease_seconds: int,
    ) -> TerminalSession | None:
        # 按创建顺序领取新启动会话并提交占用更新。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        updated_at = await get_database_time(db)
        candidate = (
            select(TerminalSession.terminal_session_id)
            .where(
                TerminalSession.status == TerminalSessionStatus.STARTING,
                and_(
                    TerminalSession.locked_by.is_(None),
                    TerminalSession.lock_until.is_(None),
                ),
            )
            .order_by(TerminalSession.created_at.asc(), TerminalSession.terminal_session_id.asc())
            .limit(1)
            .scalar_subquery()
        )
        result = await db.execute(
            update(TerminalSession)
            .where(
                TerminalSession.terminal_session_id == candidate,
                TerminalSession.status == TerminalSessionStatus.STARTING,
                and_(
                    TerminalSession.locked_by.is_(None),
                    TerminalSession.lock_until.is_(None),
                ),
            )
            .values(
                locked_by=worker_id,
                lock_until=now + lease_seconds,
                updated_at=updated_at,
            )
            .returning(TerminalSession)
            .execution_options(synchronize_session=False, populate_existing=True)
        )
        claimed = result.scalars().first()
        await db.commit()
        return claimed

    async def claim_next_recoverable(
        self,
        db: AsyncSession,
        worker_id: str,
        lease_seconds: int,
    ) -> TerminalSession | None:
        # 领取租约到期或符合恢复条件的启动、运行、关闭中会话并提交占用更新。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        updated_at = await get_database_time(db)
        recoverable = or_(
            and_(
                TerminalSession.status.in_((TerminalSessionStatus.RUNNING, TerminalSessionStatus.CLOSING)),
                or_(
                    TerminalSession.locked_by.is_(None),
                    TerminalSession.lock_until.is_(None),
                    TerminalSession.lock_until < now,
                ),
            ),
            and_(
                TerminalSession.status == TerminalSessionStatus.STARTING,
                TerminalSession.locked_by.is_not(None),
                or_(
                    TerminalSession.lock_until.is_(None),
                    TerminalSession.lock_until < now,
                ),
            ),
        )
        candidate = select(TerminalSession.terminal_session_id).where(recoverable).order_by(TerminalSession.created_at.asc(), TerminalSession.terminal_session_id.asc()).limit(1).scalar_subquery()
        result = await db.execute(
            update(TerminalSession)
            .where(
                TerminalSession.terminal_session_id == candidate,
                recoverable,
            )
            .values(
                locked_by=worker_id,
                lock_until=now + lease_seconds,
                updated_at=updated_at,
            )
            .returning(TerminalSession)
            .execution_options(synchronize_session=False, populate_existing=True)
        )
        claimed = result.scalars().first()
        await db.commit()
        return claimed

    async def renew_lease(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        worker_id: str,
        lease_seconds: int,
    ) -> bool:
        # 按执行者的有效租约更新会话租期并提交。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        updated_at = await get_database_time(db)
        result = await db.execute(
            update(TerminalSession)
            .where(
                TerminalSession.terminal_session_id == terminal_session_id,
                TerminalSession.locked_by == worker_id,
                TerminalSession.lock_until >= now,
            )
            .values(
                lock_until=now + lease_seconds,
                updated_at=updated_at,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount == 1

    async def update_runtime_snapshot(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        worker_id: str,
        status: TerminalSessionStatus,
        output_buffer: TerminalOutputBufferState,
        exit_code: int | None = None,
        failure_reason: str | None = None,
        process_identity: dict[str, Any] | None = None,
        *,
        commit: bool = True,
    ) -> bool:
        # 校验状态转换后在有效占用下保存输出位置、状态、进程身份和结束信息，按参数提交或刷新事务。
        terminal_session = await self.get(db, terminal_session_id)
        if terminal_session is None:
            return False

        target_status = validate_terminal_status_transition(terminal_session.status, status)
        now = await get_database_timestamp(db)
        database_time = await get_database_time(db)
        values = {
            "status": target_status,
            "oldest_output_offset": output_buffer.oldest_offset,
            "next_output_offset": output_buffer.next_offset,
            "oldest_output_sequence": output_buffer.oldest_sequence,
            "next_output_sequence": output_buffer.next_sequence,
            "exit_code": exit_code,
            "failure_reason": failure_reason,
            "updated_at": database_time,
        }
        if target_status is TerminalSessionStatus.RUNNING and terminal_session.started_at is None:
            values["started_at"] = database_time
        if target_status in TERMINAL_SESSION_FINAL_STATUSES:
            values["finished_at"] = database_time
        if process_identity is not None:
            values["process_identity"] = process_identity

        result = await db.execute(
            update(TerminalSession)
            .where(
                TerminalSession.terminal_session_id == terminal_session_id,
                TerminalSession.status == terminal_session.status,
                TerminalSession.locked_by == worker_id,
                TerminalSession.lock_until >= now,
            )
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return result.rowcount == 1

    async def release_claim(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        worker_id: str,
        *,
        commit: bool = True,
    ) -> bool:
        # 释放指定执行者持有的终端会话占用并按参数提交或刷新事务。
        updated_at = await get_database_time(db)
        result = await db.execute(
            update(TerminalSession)
            .where(
                TerminalSession.terminal_session_id == terminal_session_id,
                TerminalSession.locked_by == worker_id,
            )
            .values(
                locked_by=None,
                lock_until=None,
                updated_at=updated_at,
            )
            .execution_options(synchronize_session=False)
        )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return result.rowcount == 1

    async def release_starting_claim(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        worker_id: str,
    ) -> bool:
        # 释放指定执行者持有的启动会话占用并提交。
        updated_at = await get_database_time(db)
        result = await db.execute(
            update(TerminalSession)
            .where(
                TerminalSession.terminal_session_id == terminal_session_id,
                TerminalSession.status == TerminalSessionStatus.STARTING,
                TerminalSession.locked_by == worker_id,
            )
            .values(
                locked_by=None,
                lock_until=None,
                updated_at=updated_at,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount == 1

    async def fail_unfinished_commands(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        error: str,
        *,
        worker_id: str | None = None,
        commit: bool = True,
    ) -> bool:
        # 结束指定终端的待处理与处理中控制命令，保存处理说明并按参数提交或刷新事务。
        now = await get_database_timestamp(db)
        finished_at = await get_database_time(db)
        conditions = [
            TerminalControlCommand.terminal_session_id == terminal_session_id,
            TerminalControlCommand.status.in_((TerminalControlCommandStatus.PENDING, TerminalControlCommandStatus.PROCESSING)),
        ]
        if worker_id is not None:
            conditions.append(
                exists(
                    select(TerminalSession.terminal_session_id).where(
                        TerminalSession.terminal_session_id == terminal_session_id,
                        TerminalSession.locked_by == worker_id,
                        TerminalSession.lock_until >= now,
                    )
                )
            )
        result = await db.execute(
            update(TerminalControlCommand)
            .where(*conditions)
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
        if commit:
            await db.commit()
        else:
            await db.flush()
        return result.rowcount > 0

    async def cleanup_expired_final_claims(
        self,
        db: AsyncSession,
        *,
        commit: bool = True,
    ) -> int:
        # 释放已结束终端的到期占用并结束其待处理命令，返回累计处理数量。
        now = await get_database_timestamp(db)
        stale_final_claim = and_(
            TerminalSession.status.in_(TERMINAL_SESSION_FINAL_STATUSES),
            TerminalSession.locked_by.is_not(None),
            or_(
                TerminalSession.lock_until.is_(None),
                TerminalSession.lock_until < now,
            ),
        )
        session_ids_result = await db.execute(select(TerminalSession.terminal_session_id).where(stale_final_claim))
        terminal_session_ids = list(session_ids_result.scalars().all())
        if not terminal_session_ids:
            return 0

        database_time = await get_database_time(db)
        session_result = await db.execute(
            update(TerminalSession)
            .where(
                TerminalSession.terminal_session_id.in_(terminal_session_ids),
                stale_final_claim,
            )
            .values(
                locked_by=None,
                lock_until=None,
                updated_at=database_time,
            )
            .execution_options(synchronize_session=False)
        )
        command_result = await db.execute(
            update(TerminalControlCommand)
            .where(
                TerminalControlCommand.terminal_session_id.in_(terminal_session_ids),
                TerminalControlCommand.status.in_((TerminalControlCommandStatus.PENDING, TerminalControlCommandStatus.PROCESSING)),
            )
            .values(
                status=TerminalControlCommandStatus.FAILED,
                result=None,
                error=t(ERR_TERMINAL_PTY_CLOSED),
                finished_at=database_time,
                locked_by=None,
                lock_until=None,
                updated_at=database_time,
            )
            .execution_options(synchronize_session=False)
        )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return (session_result.rowcount or 0) + (command_result.rowcount or 0)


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
        # 在有效终端租约下领取最早待处理命令并提交命令租约。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        updated_at = await get_database_time(db)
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
            .scalar_subquery()
        )
        result = await db.execute(
            update(TerminalControlCommand)
            .where(
                TerminalControlCommand.id == candidate,
                TerminalControlCommand.status == TerminalControlCommandStatus.PENDING,
                session_available,
            )
            .values(
                status=TerminalControlCommandStatus.PROCESSING,
                locked_by=worker_id,
                lock_until=now + lease_seconds,
                updated_at=updated_at,
            )
            .returning(TerminalControlCommand)
            .execution_options(synchronize_session=False, populate_existing=True)
        )
        claimed = result.scalars().first()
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


terminal_session_crud = CRUDTerminalSession()
terminal_control_command_crud = CRUDTerminalControlCommand()


__all__ = [
    "CRUDTerminalControlCommand",
    "CRUDTerminalSession",
    "terminal_control_command_crud",
    "terminal_session_crud",
]
