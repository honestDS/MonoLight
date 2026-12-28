"""
提供管理员使用的账号创建、分页查询、更新和删除接口。
保护系统管理员账号，并衔接普通用户默认配置及关联数据、文件清理流程。
"""

import uuid

from fastapi import (
    APIRouter,
    Depends,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_ONLY_ADMIN_ALLOWED,
    ERR_USER_NAME_EXISTS,
    ERR_USER_NOT_FOUND,
    ERR_USER_SUPER_DELETE_FORBIDDEN,
    ERR_USER_SUPER_PROTECTED,
    MSG_USER_CREATED,
    MSG_USER_DELETED,
    MSG_USER_LIST_SUCCESS,
    MSG_USER_UPDATED,
)
from app.core.crud.account.user import user_crud
from app.core.exceptions import (
    ForbiddenException,
    ParameterException,
    ResourceNotFoundException,
)
from app.core.security import (
    get_current_user,
    get_password_hash,
)
from app.core.user.deletion import delete_user_data
from app.core.user.file_cleanup import (
    cleanup_user_files,
    queue_user_file_cleanup,
)
from app.models.user import (
    UserCreate,
    UserResponse,
    UserUpdate,
)
from app.providers.database import get_db
from app.providers.database.bootstrap import ensure_default_profile_for_user
from app.schemas.response import (
    PageData,
    StandardResponse,
)


async def check_admin_privilege(current_user=Depends(get_current_user)):
    # 确认当前登录账号具备系统管理员权限
    if not getattr(current_user, "is_superuser", False):
        raise ForbiddenException(ERR_ONLY_ADMIN_ALLOWED)
    return current_user


router = APIRouter(prefix="/user", tags=["User Management"], dependencies=[Depends(check_admin_privilege)])


@router.post("/add")
async def add_new_user(
    user_in: UserCreate,
    db: AsyncSession = Depends(get_db),
):
    # 检查账号重名后创建普通用户，并为其建立默认 Profile
    if await user_crud.get_by_username(db, user_in.username):
        raise ParameterException(ERR_USER_NAME_EXISTS)

    generated_uid = uuid.uuid4().hex
    new_user = await user_crud.create(
        db,
        obj_in=user_in,
        update_dict={
            "uid": generated_uid,
            "hashed_password": get_password_hash(user_in.password) if user_in.password else None,
            "is_superuser": False,
        },
    )
    await ensure_default_profile_for_user(db, new_user.uid)

    return StandardResponse.success(data=UserResponse.model_validate(new_user), message=MSG_USER_CREATED)


@router.get("/list")
async def list_all_users(
    page: int = 1,
    size: int = 10,
    db: AsyncSession = Depends(get_db),
):
    # 分页读取用户账号并返回对外字段与总数
    skip = (page - 1) * size
    users = await user_crud.get_multi(db, skip=skip, limit=size)
    total = await user_crud.count(db)

    page_data = PageData(
        items=[UserResponse.model_validate(u) for u in users],
        total=total,
        page=page,
        size=size,
    )
    return StandardResponse.success(
        data=page_data,
        message=MSG_USER_LIST_SUCCESS,
    )


@router.post("/update")
async def update_user(
    user_in: UserUpdate,
    db: AsyncSession = Depends(get_db),
):
    # 更新允许修改的账号字段，并保护系统管理员的名称与启用状态
    user = await user_crud.get_by_uid(db, user_in.uid)
    if not user:
        raise ResourceNotFoundException(ERR_USER_NOT_FOUND)

    if user.is_superuser:
        is_renaming = user_in.username and user_in.username != user.username
        is_deactivating = user_in.is_active is False
        if is_renaming or is_deactivating:
            raise ParameterException(ERR_USER_SUPER_PROTECTED)

    update_dict = {}
    if user_in.password:
        update_dict["hashed_password"] = get_password_hash(user_in.password)

    if user_in.is_active is not None:
        update_dict["is_active"] = user_in.is_active

    if not user.is_superuser and user_in.username:
        update_dict["username"] = user_in.username

    user = await user_crud.update(db, db_obj=user, obj_in=update_dict)
    return StandardResponse.success(data=UserResponse.model_validate(user), message=MSG_USER_UPDATED)


@router.post("/delete")
async def delete_user(
    uid: str,
    db: AsyncSession = Depends(get_db),
):
    # 校验受保护账号规则后清理用户及关联数据，并执行或补做用户文件清理
    try:
        user = await user_crud.get_by_uid(db, uid, lock_for_reference_write=True)
        if not user:
            if not await cleanup_user_files(db, uid=uid):
                raise ResourceNotFoundException(ERR_USER_NOT_FOUND)
            return StandardResponse.success(data=None, message=MSG_USER_DELETED)

        if user.is_superuser:
            raise ParameterException(ERR_USER_SUPER_DELETE_FORBIDDEN)

        session_ids = await delete_user_data(db, uid=uid)
        await queue_user_file_cleanup(db, uid=uid, session_ids=session_ids)
        await user_crud.remove(db, id=user.id)
        await cleanup_user_files(db, uid=uid)
        return StandardResponse.success(data=None, message=MSG_USER_DELETED)
    except Exception:
        await db.rollback()
        raise
