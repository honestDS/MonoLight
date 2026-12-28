"""提供模型通用查询、按用户访问及增删改能力。
事务提交由各方法参数或调用方控制。
"""

from typing import (
    Any,
    TypeVar,
)

from sqlalchemy import delete, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import (
    SQLModel,
    select,
)

ModelType = TypeVar("ModelType", bound=SQLModel)
CreateSchemaType = TypeVar("CreateSchemaType", bound=SQLModel)
UpdateSchemaType = TypeVar("UpdateSchemaType", bound=SQLModel)


class CRUDBase[ModelType: SQLModel, CreateSchemaType: SQLModel, UpdateSchemaType: SQLModel]:
    def __init__(self, model: type[ModelType]):
        # 绑定持久化模型。
        self.model = model

    async def get(self, db: AsyncSession, id: Any) -> ModelType | None:
        # 按主键读取单条记录。
        result = await db.execute(select(self.model).where(self.model.id == id))
        return result.scalars().first()

    async def get_multi(self, db: AsyncSession, *, skip: int = 0, limit: int = 100) -> list[ModelType]:
        # 按编号倒序分页读取。
        result = await db.execute(select(self.model).order_by(self.model.id.desc()).offset(skip).limit(limit))
        return result.scalars().all()

    async def get_all_by_uid(
        self,
        db: AsyncSession,
        *,
        uid: str,
        lock_for_update: bool = False,
    ) -> list[ModelType]:
        # 读取用户全部记录并按需加更新锁。
        statement = select(self.model).where(self.model.uid == uid).order_by(*self.model.__table__.primary_key.columns)
        if lock_for_update:
            statement = statement.with_for_update().execution_options(populate_existing=True)
        result = await db.execute(statement)
        return list(result.scalars().all())

    async def delete_by_uid(self, db: AsyncSession, *, uid: str) -> int:
        # 删除用户记录并刷新会话，事务由调用方提交，返回删除数量。
        result = await db.execute(delete(self.model).where(self.model.uid == uid))
        await db.flush()
        return result.rowcount or 0

    async def count(self, db: AsyncSession) -> int:
        # 统计记录总数。
        result = await db.execute(select(func.count()).select_from(self.model))
        return result.scalar()

    async def create(
        self,
        db: AsyncSession,
        *,
        obj_in: CreateSchemaType | dict[str, Any],
        update_dict: dict[str, Any] = None,
        commit: bool = True,
    ) -> ModelType:
        # 校验输入创建记录，并按参数提交或刷新。
        if isinstance(obj_in, dict):
            obj_in_data = obj_in
        else:
            obj_in_data = obj_in.model_dump()

        if update_dict:
            obj_in_data.update(update_dict)
        db_obj = self.model.model_validate(obj_in_data)
        db.add(db_obj)
        if commit:
            await db.commit()
        else:
            await db.flush()
        await db.refresh(db_obj)
        return db_obj

    async def update(
        self,
        db: AsyncSession,
        *,
        db_obj: ModelType,
        obj_in: UpdateSchemaType | dict[str, Any],
        commit: bool = True,
    ) -> ModelType:
        # 更新已有字段并按参数提交或刷新。
        obj_data = db_obj.model_dump()
        if isinstance(obj_in, dict):
            update_data = obj_in
        else:
            update_data = obj_in.model_dump(exclude_unset=True)
        for field in obj_data:
            if field in update_data:
                setattr(db_obj, field, update_data[field])
        db.add(db_obj)
        if commit:
            await db.commit()
        else:
            await db.flush()
        await db.refresh(db_obj)
        return db_obj

    async def remove(self, db: AsyncSession, *, id: Any) -> ModelType | None:
        # 按主键删除并提交，返回原记录。
        obj = await self.get(db, id)
        if obj:
            await db.delete(obj)
            await db.commit()
        return obj
