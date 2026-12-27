"""
保存用户文件清理请求及历史会话目录编号，提供请求合并、读取和完成确认，事务由调用方提交。
"""

from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.models.user import UserFileCleanup


class CRUDUserFileCleanup:
    async def get_by_uid(self, db: AsyncSession, *, uid: str, lock_for_update: bool = False) -> UserFileCleanup | None:
        # 读取用户文件清理请求，并按需为处理过程加锁。
        if lock_for_update:
            await db.execute(update(UserFileCleanup).where(UserFileCleanup.uid == uid).values(legacy_session_ids=UserFileCleanup.legacy_session_ids).execution_options(synchronize_session=False))
        query = select(UserFileCleanup).where(UserFileCleanup.uid == uid).execution_options(populate_existing=True)
        if lock_for_update:
            query = query.with_for_update()
        result = await db.execute(query)
        return result.scalar_one_or_none()

    async def list_pending(self, db: AsyncSession, *, limit: int = 100) -> list[UserFileCleanup]:
        # 按用户标识读取待处理的文件清理请求。
        result = await db.execute(select(UserFileCleanup).order_by(UserFileCleanup.uid).limit(limit))
        return list(result.scalars().all())

    async def enqueue(
        self,
        db: AsyncSession,
        *,
        uid: str,
        legacy_session_ids: list[str],
    ) -> None:
        # 合并用户历史会话目录到清理请求并暂存记录。
        cleanup = await self.get_by_uid(db, uid=uid)
        if cleanup is None:
            cleanup = UserFileCleanup(uid=uid, legacy_session_ids=sorted(set(legacy_session_ids)))
            db.add(cleanup)
        else:
            cleanup.legacy_session_ids = sorted(set(cleanup.legacy_session_ids).union(legacy_session_ids))
        await db.flush()

    async def remove(self, db: AsyncSession, *, uid: str) -> bool:
        # 完成指定用户清理请求的记录回收，返回处理结果。
        result = await db.execute(delete(UserFileCleanup).where(UserFileCleanup.uid == uid))
        await db.flush()
        return (result.rowcount or 0) > 0


user_file_cleanup_crud = CRUDUserFileCleanup()
