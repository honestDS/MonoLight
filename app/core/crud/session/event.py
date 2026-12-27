"""会话事件数据访问层职责：
按去重键持久化会话事件并返回记录与新增标记。
以全表编号游标顺序读取事件。
按会话及用户或管理员范围执行删除。
按小时保留期限清理过期事件。
事件交付由上层承接。
"""

from datetime import timedelta
from typing import Any

from sqlalchemy import delete
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import func, select

from app.core.crud.base import CRUDBase
from app.core.utils.time import get_local_time
from app.models.session_event import SessionEvent
from app.providers.database import ensure_sqlite_outer_transaction

SESSION_EVENT_RETENTION_HOURS = 24


class CRUDSessionEvent(CRUDBase[SessionEvent, SessionEvent, SessionEvent]):
    async def publish(
        self,
        db: AsyncSession,
        *,
        dedupe_key: str,
        uid: str,
        session_id: str,
        event: dict[str, Any],
        commit: bool = True,
    ) -> tuple[SessionEvent, bool]:
        # 按去重键保存事件并返回记录与新增标记，按参数提交或交由调用方提交。
        item = SessionEvent(dedupe_key=dedupe_key, uid=uid, session_id=session_id, event=event)
        if commit:
            db.add(item)
            try:
                await db.commit()
            except IntegrityError:
                await db.rollback()
                existing = await self.get_by_dedupe_key(db, dedupe_key)
                if existing is None:
                    raise
                return existing, False
            await db.refresh(item)
            return item, True

        await ensure_sqlite_outer_transaction(db)
        try:
            async with db.begin_nested():
                db.add(item)
                await db.flush()
        except IntegrityError:
            existing = await self.get_by_dedupe_key(db, dedupe_key)
            if existing is None:
                raise
            return existing, False
        await db.refresh(item)
        return item, True

    async def get_by_dedupe_key(self, db: AsyncSession, dedupe_key: str) -> SessionEvent | None:
        # 按去重键读取对应事件记录。
        result = await db.execute(select(SessionEvent).where(SessionEvent.dedupe_key == dedupe_key))
        return result.scalars().first()

    async def get_latest_id(self, db: AsyncSession) -> int:
        # 返回事件表中的最大编号。
        result = await db.execute(select(func.max(SessionEvent.id)))
        return int(result.scalar() or 0)

    async def list_after_id(self, db: AsyncSession, *, after_id: int, limit: int) -> list[SessionEvent]:
        # 按编号游标升序限量读取后续事件。
        result = await db.execute(select(SessionEvent).where(SessionEvent.id > after_id).order_by(SessionEvent.id).limit(limit))
        return list(result.scalars().all())

    async def delete_by_session(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str | None = None,
        is_admin: bool = False,
        commit: bool = True,
    ) -> int:
        # 按会话及用户或管理员范围删除事件并按参数提交。
        conditions = [SessionEvent.session_id == session_id]
        if not is_admin:
            conditions.append(SessionEvent.uid == uid)
        result = await db.execute(delete(SessionEvent).where(*conditions).execution_options(synchronize_session=False))
        if commit:
            await db.commit()
        return result.rowcount or 0

    async def cleanup_expired(self, db: AsyncSession, *, retention_hours: int = SESSION_EVENT_RETENTION_HOURS) -> int:
        # 按小时保留期限清理过期事件并提交，返回清理数量。
        cutoff = get_local_time() - timedelta(hours=retention_hours)
        result = await db.execute(delete(SessionEvent).where(SessionEvent.created_at < cutoff).execution_options(synchronize_session=False))
        await db.commit()
        return result.rowcount or 0


session_event_crud = CRUDSessionEvent(SessionEvent)
