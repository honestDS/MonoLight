"""
职责：承担 Profile 配置存取、用户归属筛选、默认标记、提示库引用及记忆嵌入选择的数据访问，关联业务由领域服务承接。
"""

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crud.base import CRUDBase
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.models.profile import (
    Profile,
    ProfileConfig,
    ProfileCreate,
    ProfileUpdate,
)
from app.models.user import User

_PROFILE_NON_PERSISTED_FIELDS = {
    "knowledge_base_ids",
    "confirm_memory_embedding_selection",
    "memory_embedding_selection_signature",
    "memory_organization",
}


class CRUDProfile(CRUDBase[Profile, ProfileCreate, ProfileUpdate]):
    async def count_by_uid(self, db: AsyncSession, *, uid: str | None) -> int:
        # 职责：按用户归属统计 Profile 数量。
        result = await db.execute(select(func.count()).select_from(Profile).where(Profile.uid == uid))
        return int(result.scalar() or 0)

    async def lock_for_runtime_use(
        self,
        db: AsyncSession,
        *,
        profile_id: int,
        uid: str | None,
    ) -> Profile | None:
        # 职责：按配置与用户归属锁定并重载运行时 Profile。
        await db.execute(update(Profile).where(Profile.id == profile_id, Profile.uid == uid).values(name=Profile.name).execution_options(synchronize_session=False))
        await db.flush()
        result = await db.execute(select(Profile).where(Profile.id == profile_id, Profile.uid == uid).with_for_update().execution_options(populate_existing=True))
        return result.scalars().first()

    async def delete_locked(
        self,
        db: AsyncSession,
        *,
        profile: Profile,
        commit: bool = False,
    ) -> None:
        # 职责：删除已锁定 Profile，按参数提交或刷新事务。
        await db.delete(profile)
        if commit:
            await db.commit()
        else:
            await db.flush()

    async def create(
        self,
        db: AsyncSession,
        *,
        obj_in: ProfileCreate | dict,
        update_dict: dict | None = None,
        commit: bool = True,
    ) -> Profile:
        # 职责：从输入选择持久化字段并按 commit 参数控制提交。
        if isinstance(obj_in, dict):
            data = dict(obj_in)
            data = {key: value for key, value in data.items() if key not in _PROFILE_NON_PERSISTED_FIELDS}
        else:
            data = obj_in.model_dump(exclude=_PROFILE_NON_PERSISTED_FIELDS)
        return await super().create(db, obj_in=data, update_dict=update_dict, commit=commit)

    async def update(
        self,
        db: AsyncSession,
        *,
        db_obj: Profile,
        obj_in: ProfileUpdate | dict,
        commit: bool = True,
    ) -> Profile:
        # 职责：从输入选择持久化字段，并在 configs 更新时登记事务提交后通知。
        if isinstance(obj_in, dict):
            data = dict(obj_in)
            data = {key: value for key, value in data.items() if key not in _PROFILE_NON_PERSISTED_FIELDS}
        else:
            data = obj_in.model_dump(exclude=_PROFILE_NON_PERSISTED_FIELDS, exclude_unset=True)
        if "configs" in data:
            notify_after_commit(
                db,
                NotificationTopic.PROFILE_CONFIG,
                resource_type="profile",
                resource_id=db_obj.id,
                uid=db_obj.uid,
                profile_id=db_obj.id,
            )
        return await super().update(db, db_obj=db_obj, obj_in=data, commit=commit)

    async def get_by_uid(self, db: AsyncSession, uid: str | None) -> Profile | None:
        # 职责：按用户归属读取 Profile 配置。
        stmt = select(Profile).where(Profile.uid == uid)
        result = await db.execute(stmt)
        return result.scalars().first()

    async def get_with_relations(self, db: AsyncSession, id: int) -> Profile | None:
        # 职责：按编号读取 Profile 数据。
        stmt = select(Profile).where(Profile.id == id)
        result = await db.execute(stmt)
        return result.scalars().first()

    async def get_snapshot(self, db: AsyncSession, id: int) -> Profile | None:
        # 职责：重新加载数据库当前 Profile 配置。
        result = await db.execute(select(Profile).where(Profile.id == id).execution_options(populate_existing=True))
        return result.scalars().first()

    async def normalize_memory_selection_by_uid(
        self,
        db: AsyncSession,
        *,
        uid: str,
        embedding_channel_id: int | None,
        embedding_model_id: str | None,
        commit: bool = True,
    ) -> list[Profile]:
        # 职责：统一用户配置的记忆嵌入渠道和模型并按参数提交。
        result = await db.execute(select(Profile).where(Profile.uid == uid))
        profiles = list(result.scalars().all())
        for profile in profiles:
            configs = ProfileConfig.model_validate(profile.configs or {}).model_dump()
            configs["memory"]["embedding_channel_id"] = embedding_channel_id
            configs["memory"]["embedding_model_id"] = embedding_model_id
            profile.configs = configs
            db.add(profile)
        if commit:
            await db.commit()
        else:
            await db.flush()
        return profiles

    async def get_by_name(self, db: AsyncSession, name: str, uid: str | None = None) -> Profile | None:
        # 职责：按名称与用户归属读取 Profile 配置。
        stmt = select(Profile).where(Profile.name == name).where(Profile.uid == uid)
        result = await db.execute(stmt)
        return result.scalars().first()

    async def get_multi(self, db: AsyncSession, *, skip: int = 0, limit: int = 100, uid: str | None = None) -> list[Profile]:
        # 职责：按用户归属分页读取 Profile 配置。
        stmt = select(Profile).where(Profile.uid == uid).order_by(Profile.id.asc()).offset(skip).limit(limit)
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def get_multi_all(
        self,
        db: AsyncSession,
        *,
        skip: int = 0,
        limit: int = 100,
        owner_username: str | None = None,
    ) -> list[Profile]:
        # 职责：按可选所属用户名包含条件分页读取 Profile 配置。
        stmt = select(Profile)
        if owner_username:
            stmt = stmt.join(User, Profile.uid == User.uid).where(User.username.icontains(owner_username, autoescape=True))
        stmt = stmt.order_by(Profile.id.asc()).offset(skip).limit(limit)
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def get_by_ids(self, db: AsyncSession, profile_ids: set[int]) -> list[Profile]:
        # 职责：按 Profile 编号集合读取配置。
        if not profile_ids:
            return []
        result = await db.execute(select(Profile).where(Profile.id.in_(profile_ids)))
        return list(result.scalars().all())

    async def count(self, db: AsyncSession, uid: str | None = None) -> int:
        # 职责：按用户归属统计 Profile 数量。
        result = await db.execute(select(func.count()).select_from(Profile).where(Profile.uid == uid))
        return result.scalar()

    async def count_all(self, db: AsyncSession, *, owner_username: str | None = None) -> int:
        # 职责：按可选所属用户名包含条件统计 Profile 数量。
        stmt = select(func.count()).select_from(Profile)
        if owner_username:
            stmt = stmt.join(User, Profile.uid == User.uid).where(User.username.icontains(owner_username, autoescape=True))
        result = await db.execute(stmt)
        return result.scalar()

    async def get_default(self, db: AsyncSession, uid: str | None = None) -> Profile | None:
        # 职责：按用户归属读取默认 Profile 配置。
        stmt = select(Profile).where(Profile.uid == uid).where(Profile.is_default)
        result = await db.execute(stmt)
        return result.scalars().first()

    async def clear_default_by_uid(self, db: AsyncSession, uid: str | None) -> None:
        # 职责：清除用户配置默认标记，交由调用方提交事务。
        await db.execute(update(Profile).where(Profile.uid == uid).values(is_default=False))

    async def get_multi_by_prompt_id(
        self,
        db: AsyncSession,
        prompt_id: int,
        *,
        lock_for_reference_write: bool = False,
    ) -> list[Profile]:
        # 职责：按提示库编号读取引用 Profile，按参数加锁并重载。
        query = select(Profile).where(Profile.prompt_id == prompt_id)
        if lock_for_reference_write:
            query = query.order_by(Profile.id.asc()).with_for_update().execution_options(populate_existing=True)
        result = await db.execute(query)
        return list(result.scalars().all())

    async def unlink_prompt_references(
        self,
        db: AsyncSession,
        *,
        prompt_ids: set[int],
        excluded_uid: str,
    ) -> int:
        # 职责：解除指定用户范围外的提示库引用并刷新变更。
        if not prompt_ids:
            return 0
        result = await db.execute(
            update(Profile)
            .where(
                or_(Profile.uid != excluded_uid, Profile.uid.is_(None)),
                Profile.prompt_id.in_(prompt_ids),
            )
            .values(prompt_id=None)
        )
        await db.flush()
        return result.rowcount or 0

    async def reassign_prompt(self, db: AsyncSession, *, source_prompt_id: int, target_prompt_id: int) -> int:
        # 职责：将来源提示库引用改为目标并返回数量，交由调用方提交事务。
        profiles = await self.get_multi_by_prompt_id(db, source_prompt_id)
        for profile in profiles:
            profile.prompt_id = target_prompt_id
            db.add(profile)
        return len(profiles)


profile_crud = CRUDProfile(Profile)
