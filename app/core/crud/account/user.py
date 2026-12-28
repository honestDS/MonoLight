"""
提供用户身份和管理员记录查询，支持批量匹配及关联写入所需的记录锁定。
"""

from sqlalchemy import func, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.crud.base import CRUDBase
from app.models.user import (
    User,
    UserCreate,
    UserUpdate,
)


class CRUDUser(CRUDBase[User, UserCreate, UserUpdate]):
    async def get_by_username(self, db: AsyncSession, username: str) -> User | None:
        # 按登录名读取用户身份记录。
        result = await db.execute(select(User).where(User.username == username))
        return result.scalars().first()

    async def get_by_uid(
        self,
        db: AsyncSession,
        uid: str,
        *,
        lock_for_reference_write: bool = False,
    ) -> User | None:
        # 按用户标识读取记录，并按需为关联写入锁定当前用户。
        query = select(User).where(User.uid == uid)
        if lock_for_reference_write:
            await db.execute(update(User).where(User.uid == uid).values(uid=User.uid, updated_at=User.updated_at).execution_options(synchronize_session=False))
            query = query.with_for_update().execution_options(populate_existing=True)
        result = await db.execute(query)
        return result.scalars().first()

    async def list_uids(self, db: AsyncSession) -> set[str]:
        # 汇集现有账号的用户标识。
        result = await db.execute(select(User.uid))
        return set(result.scalars().all())

    async def get_superuser(self, db: AsyncSession) -> User | None:
        # 按账号编号顺序读取首个管理员记录。
        result = await db.execute(select(User).where(User.is_superuser.is_(True)).order_by(User.id.asc()))
        return result.scalars().first()

    async def get_multi_by_uids(
        self,
        db: AsyncSession,
        uids: list[str],
        *,
        case_insensitive: bool = False,
        lock_for_update: bool = False,
    ) -> list[User]:
        # 批量匹配用户标识，支持统一大小写比较及更新锁。
        if not uids:
            return []
        if case_insensitive:
            query = select(User).where(func.lower(User.uid).in_({uid.lower() for uid in uids}))
        else:
            query = select(User).where(User.uid.in_(uids))
        if lock_for_update:
            query = query.with_for_update().execution_options(populate_existing=True)
        result = await db.execute(query)
        return list(result.scalars().all())


user_crud = CRUDUser(User)
