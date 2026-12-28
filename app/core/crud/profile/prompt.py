"""
本文件负责提示库的用户归属读取、可见记录分页与计数，以及配置引用写入时的记录占用。
"""

from sqlalchemy import func, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.crud.base import CRUDBase
from app.models.prompt import (
    PromptCreate,
    PromptLibrary,
    PromptUpdate,
)


class CRUDPrompt(CRUDBase[PromptLibrary, PromptCreate, PromptUpdate]):
    async def get(
        self,
        db: AsyncSession,
        id: int,
        *,
        lock_for_reference_write: bool = False,
    ) -> PromptLibrary | None:
        # 按主键读取提示记录，并在 lock_for_reference_write 开启时占用记录后返回最新内容。
        if not lock_for_reference_write:
            return await super().get(db, id)
        await db.execute(update(PromptLibrary).where(PromptLibrary.id == id).values(name=PromptLibrary.name).execution_options(synchronize_session=False))
        result = await db.execute(select(PromptLibrary).where(PromptLibrary.id == id).with_for_update().execution_options(populate_existing=True))
        return result.scalars().first()

    async def get_by_name(self, db: AsyncSession, name: str, uid: str | None = None) -> PromptLibrary | None:
        # 按提示名称和用户归属读取提示记录。
        result = await db.execute(select(PromptLibrary).where(PromptLibrary.name == name).where(PromptLibrary.uid == uid))
        return result.scalars().first()

    async def get_visible(
        self,
        db: AsyncSession,
        prompt_id: int,
        uid: str | None = None,
        *,
        lock_for_reference_write: bool = False,
    ) -> PromptLibrary | None:
        # 按提示编号和用户归属读取可见记录，并按需加锁。
        if lock_for_reference_write:
            prompt = await self.get(db, prompt_id, lock_for_reference_write=True)
            if prompt is None or prompt.uid != uid:
                return None
            return prompt
        result = await db.execute(select(PromptLibrary).where(PromptLibrary.id == prompt_id).where(PromptLibrary.uid == uid))
        return result.scalars().first()

    async def get_multi_visible(self, db: AsyncSession, *, skip: int = 0, limit: int = 100, uid: str | None = None) -> list[PromptLibrary]:
        # 提供用户标识时按归属和编号倒序分页读取可见提示记录。
        if uid is None:
            return []
        stmt = select(PromptLibrary).where(PromptLibrary.uid == uid).order_by(PromptLibrary.id.desc()).offset(skip).limit(limit)
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def count_visible(self, db: AsyncSession, uid: str | None = None) -> int:
        # 提供用户标识时按归属统计可见提示记录数量。
        if uid is None:
            return 0
        result = await db.execute(select(func.count()).select_from(PromptLibrary).where(PromptLibrary.uid == uid))
        return result.scalar() or 0


prompt_crud = CRUDPrompt(PromptLibrary)
