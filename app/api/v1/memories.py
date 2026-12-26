"""
提供长期记忆的查询、变更、整理、索引维护及作业管理接口。
按账号权限确定用户范围，将请求交给记忆领域服务，并统一组装分页和变更响应。
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, Path, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_MEMORY_JOB_NOT_FOUND,
    ERR_MEMORY_MIGRATION_NOT_FOUND,
    ERR_MEMORY_RECORD_NOT_FOUND,
    ERR_ONLY_ADMIN_ALLOWED,
    ERR_USER_NOT_FOUND,
    MEMORY_CONTENT_MAX_CHARS,
    MSG_MEMORY_CLEANUP_RETRY_SUBMITTED,
    MSG_MEMORY_CREATED,
    MSG_MEMORY_DELETED,
    MSG_MEMORY_DETAIL_SUCCESS,
    MSG_MEMORY_HISTORY_SUCCESS,
    MSG_MEMORY_JOB_CANCELLED,
    MSG_MEMORY_JOB_DETAIL_SUCCESS,
    MSG_MEMORY_JOB_LIST_SUCCESS,
    MSG_MEMORY_JOB_RETRIED,
    MSG_MEMORY_LIST_SUCCESS,
    MSG_MEMORY_MIGRATION_CANCELLED,
    MSG_MEMORY_MIGRATION_DETAIL_SUCCESS,
    MSG_MEMORY_MIGRATION_LIST_SUCCESS,
    MSG_MEMORY_MIGRATION_RETRIED,
    MSG_MEMORY_ORGANIZE_SUBMITTED,
    MSG_MEMORY_PINNED,
    MSG_MEMORY_REINDEX_SUBMITTED,
    MSG_MEMORY_RESUMED,
    MSG_MEMORY_SETTINGS_SUCCESS,
    MSG_MEMORY_SETTINGS_UPDATED,
    MSG_MEMORY_UNPINNED,
    MSG_MEMORY_UPDATED,
)
from app.core.crud.account.user import user_crud
from app.core.crud.memory.job import memory_job_crud
from app.core.crud.memory.store import memory_record_crud, memory_revision_crud, memory_store_crud
from app.core.exceptions import ForbiddenException, ResourceNotFoundException
from app.core.memory import (
    cancel_embedding_migration,
    cancel_job,
    get_embedding_migration,
    get_job,
    get_memory,
    get_memory_settings,
    list_embedding_migrations,
    list_jobs,
    list_memories,
    list_memory_history,
    memory_service,
    pin_memory,
    retry_embedding_migration,
    retry_job,
    submit_memory_cleanup_retry,
    submit_memory_organization,
    submit_memory_reindex,
    unpin_memory,
    update_memory_settings,
)
from app.core.memory.errors import MemoryNotFoundError
from app.core.memory.normalization import _normalize_uid
from app.core.security import get_current_user
from app.models.memory import LongTermMemoryMutationOperation, LongTermMemoryMutationStatus, LongTermMemorySource, LongTermMemoryType
from app.models.user import User
from app.providers.database import get_db
from app.schemas.memory import (
    MemoryCancelResponse,
    MemoryContentTooLongErrorData,
    MemoryCreateRequest,
    MemoryDeleteRequest,
    MemoryJobResponse,
    MemoryMaintenanceRequest,
    MemoryMutationResponse,
    MemoryOrganizeRequest,
    MemoryOrganizeResponse,
    MemoryRecordDetailResponse,
    MemoryRecordResponse,
    MemoryResumeCurrentRequest,
    MemoryRevisionResponse,
    MemorySettingsResponse,
    MemorySettingsUpdateRequest,
    MemorySortField,
    MemorySortOrder,
    MemorySubmissionResponse,
    MemoryUpdateRequest,
)
from app.schemas.response import PageData, StandardResponse

router = APIRouter(
    prefix="/memories",
    tags=["Memories"],
    dependencies=[Depends(get_current_user)],
)


async def _resolve_user_scope(
    db: AsyncSession,
    current_user: User,
    uid: str | None,
    *,
    all_users: bool = False,
) -> str | None:
    # 确定当前请求可访问的用户范围，管理员可选择指定用户或全体用户。
    is_superuser = bool(getattr(current_user, "is_superuser", False))
    if uid is None:
        return None if all_users and is_superuser else current_user.uid

    normalized_uid = _normalize_uid(uid)
    if not is_superuser and normalized_uid != current_user.uid:
        raise ForbiddenException(ERR_ONLY_ADMIN_ALLOWED)
    if is_superuser and normalized_uid != current_user.uid and await user_crud.get_by_uid(db, normalized_uid) is None:
        raise ResourceNotFoundException(ERR_USER_NOT_FOUND)
    return normalized_uid


async def _resolve_memory_owner(
    db: AsyncSession,
    current_user: User,
    memory_id: int,
    *,
    allow_history: bool = False,
) -> str:
    # 为普通账号限定自身范围，并为管理员解析记录或历史所属用户。
    if not bool(getattr(current_user, "is_superuser", False)):
        return current_user.uid

    memory = await memory_record_crud.get_by_id(db, uid=None, memory_id=memory_id)
    if memory is not None:
        return memory.uid
    if allow_history:
        revision = await memory_revision_crud.get_by_memory_id(db, uid=None, memory_id=memory_id)
        if revision is not None:
            return revision.uid
    raise MemoryNotFoundError(ERR_MEMORY_RECORD_NOT_FOUND)


async def _resolve_job_owner(
    db: AsyncSession,
    current_user: User,
    job_id: int,
    *,
    error_key: str = ERR_MEMORY_JOB_NOT_FOUND,
) -> str:
    # 为普通账号限定自身范围，并为管理员解析作业所属用户。
    if not bool(getattr(current_user, "is_superuser", False)):
        return current_user.uid

    job = await memory_job_crud.get_by_id(db, uid=None, job_id=job_id)
    if job is None:
        raise MemoryNotFoundError(error_key)
    return job.uid


def _new_dedupe_key(prefix: str = "memory-api") -> str:
    # 生成本次记忆操作使用的唯一请求标识。
    return f"{prefix}:{uuid4().hex}"


def _json_value(value: Any) -> Any:
    # 递归整理枚举与模型结果，隐藏内部 uid 并为带归属的模型输出 owner_uid。
    if isinstance(value, StrEnum):
        return value.value
    if hasattr(value, "model_dump"):
        result = {key: _json_value(item) for key, item in value.model_dump(exclude={"uid"}).items() if key != "uid"}
        owner_uid = getattr(value, "uid", None)
        if isinstance(owner_uid, str):
            result["owner_uid"] = owner_uid
        return result
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items() if key != "uid"}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _page_data(result: dict[str, Any]) -> PageData:
    # 将领域查询的偏移和条数结果转换为接口分页结构。
    skip = int(result.get("skip", 0))
    limit = int(result.get("limit", 1))
    return PageData(
        items=result.get("items", []),
        total=int(result.get("total", 0)),
        page=skip // limit + 1,
        size=limit,
    )


def _mutation_data(result: Any) -> dict[str, Any]:
    # 组装记忆变更的状态、作业及记录响应。
    return {
        "status": _json_value(result.status),
        "job": _json_value(result.job),
        "record": _json_value(result.record),
    }


def _submission_data(result: Any) -> dict[str, Any]:
    # 组装维护作业提交结果及是否新建的标志。
    return {"job": _json_value(result.job), "created": result.created}


@router.get("/list", response_model=StandardResponse[PageData[MemoryRecordResponse]])
async def list_memories_api(
    page: int = Query(default=1, ge=1),
    size: int = Query(default=20, ge=1, le=100),
    uid: str | None = Query(default=None, min_length=1, max_length=100),
    keyword: str | None = Query(default=None, max_length=MEMORY_CONTENT_MAX_CHARS),
    memory_type: LongTermMemoryType | None = Query(default=None),
    sort_by: MemorySortField = Query(default="updated_at"),
    sort_order: MemorySortOrder = Query(default="desc"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 在账号可见范围内分页查询记忆，补充当前用户及待修复数量信息。
    scoped_uid = await _resolve_user_scope(db, current_user, uid, all_users=True)
    repair_required_count = await memory_store_crud.count_repair_required(db, uid=scoped_uid)
    result = await list_memories(
        db,
        uid=scoped_uid,
        skip=(page - 1) * size,
        limit=size,
        keyword=keyword,
        memory_type=memory_type,
        sort_by=sort_by,
        sort_order=sort_order,
    )
    data = _page_data(result)
    data.meta = {
        "is_superuser": bool(getattr(current_user, "is_superuser", False)),
        "current_uid": current_user.uid,
        "current_username": getattr(current_user, "username", None),
        "repair_required_count": repair_required_count,
    }
    return StandardResponse.success(data=data, message=MSG_MEMORY_LIST_SUCCESS)


@router.get("/get", response_model=StandardResponse[MemoryRecordDetailResponse])
async def get_memory_api(
    memory_id: int = Query(..., ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 在当前账号允许的归属范围内读取记忆详情。
    result = await get_memory(db, uid=await _resolve_memory_owner(db, current_user, memory_id), memory_id=memory_id)
    return StandardResponse.success(data=result, message=MSG_MEMORY_DETAIL_SUCCESS)


@router.post(
    "/create",
    response_model=StandardResponse[MemoryMutationResponse],
    responses={400: {"model": StandardResponse[MemoryContentTooLongErrorData]}},
)
async def create_memory_api(
    request: MemoryCreateRequest,
    uid: str | None = Query(default=None, min_length=1, max_length=100),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 按目标用户范围提交记忆创建请求并返回变更结果。
    result = await memory_service.create(
        db,
        uid=await _resolve_user_scope(db, current_user, uid),
        dedupe_key=request.dedupe_key or _new_dedupe_key(),
        content=request.content,
        memory_key=request.memory_key,
        memory_type=request.memory_type,
        change_evidence=request.change_evidence,
        source=LongTermMemorySource.USER_API,
        max_attempts=request.max_attempts,
    )
    return StandardResponse.success(data=_mutation_data(result), message=MSG_MEMORY_CREATED)


@router.post(
    "/update",
    response_model=StandardResponse[MemoryMutationResponse],
    responses={400: {"model": StandardResponse[MemoryContentTooLongErrorData]}},
)
async def update_memory_api(
    request: MemoryUpdateRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 按目标归属和预期版本提交记忆更新请求。
    result = await memory_service.update(
        db,
        uid=await _resolve_memory_owner(db, current_user, request.memory_id),
        dedupe_key=request.dedupe_key or _new_dedupe_key(),
        memory_id=request.memory_id,
        expected_version=request.expected_version,
        content=request.content,
        memory_key=request.memory_key,
        memory_type=request.memory_type,
        change_evidence=request.change_evidence,
        source=LongTermMemorySource.USER_API,
        suppress_current=request.suppress_current,
        max_attempts=request.max_attempts,
    )
    return StandardResponse.success(data=_mutation_data(result), message=MSG_MEMORY_UPDATED)


@router.post("/delete", response_model=StandardResponse[MemoryMutationResponse])
async def delete_memory_api(
    request: MemoryDeleteRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 按目标归属和预期版本提交记忆删除请求。
    result = await memory_service.delete(
        db,
        uid=await _resolve_memory_owner(db, current_user, request.memory_id),
        dedupe_key=request.dedupe_key or _new_dedupe_key(),
        memory_id=request.memory_id,
        expected_version=request.expected_version,
        source=LongTermMemorySource.USER_API,
        max_attempts=request.max_attempts,
    )
    return StandardResponse.success(data=_mutation_data(result), message=MSG_MEMORY_DELETED)


@router.get("/jobs/{job_id}", response_model=StandardResponse[MemoryJobResponse])
async def get_memory_job_api(
    job_id: int = Path(..., ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 在当前账号允许的范围内查询记忆作业详情。
    result = await get_job(db, uid=await _resolve_job_owner(db, current_user, job_id), job_id=job_id)
    return StandardResponse.success(data=result, message=MSG_MEMORY_JOB_DETAIL_SUCCESS)


@router.get("/jobs", response_model=StandardResponse[PageData[MemoryJobResponse]])
async def list_memory_jobs_api(
    page: int = Query(default=1, ge=1),
    size: int = Query(default=20, ge=1, le=100),
    uid: str | None = Query(default=None, min_length=1, max_length=100),
    status: LongTermMemoryMutationStatus | None = Query(default=None),
    operation: LongTermMemoryMutationOperation | None = Query(default=None),
    memory_id: int | None = Query(default=None, ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 按用户范围、作业状态和操作类型分页查询记忆作业。
    result = await list_jobs(
        db,
        uid=await _resolve_user_scope(db, current_user, uid, all_users=True),
        skip=(page - 1) * size,
        limit=size,
        status=status,
        operation=operation,
        memory_id=memory_id,
    )
    return StandardResponse.success(data=_page_data(result), message=MSG_MEMORY_JOB_LIST_SUCCESS)


@router.post("/jobs/{job_id}/retry", response_model=StandardResponse[dict[str, Any]])
async def retry_memory_job_api(
    job_id: int = Path(..., ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 在允许的用户范围内请求重试记忆作业。
    result = await retry_job(db, uid=await _resolve_job_owner(db, current_user, job_id), job_id=job_id)
    return StandardResponse.success(data=result, message=MSG_MEMORY_JOB_RETRIED)


@router.post("/jobs/{job_id}/cancel", response_model=StandardResponse[MemoryCancelResponse])
async def cancel_memory_job_api(
    job_id: int = Path(..., ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 在允许的用户范围内请求取消记忆作业。
    result = await cancel_job(db, uid=await _resolve_job_owner(db, current_user, job_id), job_id=job_id)
    return StandardResponse.success(data=result, message=MSG_MEMORY_JOB_CANCELLED)


@router.get("/settings", response_model=StandardResponse[MemorySettingsResponse])
async def get_memory_settings_api(
    uid: str | None = Query(default=None, min_length=1, max_length=100),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 读取目标用户的记忆设置与运行信息。
    result = await get_memory_settings(db, uid=await _resolve_user_scope(db, current_user, uid))
    return StandardResponse.success(data=result, message=MSG_MEMORY_SETTINGS_SUCCESS)


@router.post("/settings", response_model=StandardResponse[MemorySettingsResponse])
async def update_memory_settings_api(
    request: MemorySettingsUpdateRequest,
    uid: str | None = Query(default=None, min_length=1, max_length=100),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 更新目标用户的自动整理开关及整理模型设置。
    result = await update_memory_settings(
        db,
        uid=await _resolve_user_scope(db, current_user, uid),
        auto_organize_enabled=request.auto_organize_enabled,
        organization_channel_id=request.organization_channel_id,
        organization_model_id=request.organization_model_id,
    )
    return StandardResponse.success(data=result, message=MSG_MEMORY_SETTINGS_UPDATED)


@router.post("/organize", response_model=StandardResponse[MemoryOrganizeResponse])
async def organize_memories_api(
    request: MemoryOrganizeRequest | None = None,
    uid: str | None = Query(default=None, min_length=1, max_length=100),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 为目标用户提交长期记忆整理请求。
    result = await submit_memory_organization(
        db,
        uid=await _resolve_user_scope(db, current_user, uid),
        dedupe_key=request.dedupe_key if request is not None else None,
    )
    return StandardResponse.success(data=result, message=MSG_MEMORY_ORGANIZE_SUBMITTED)


@router.post("/reindex", response_model=StandardResponse[MemorySubmissionResponse])
async def reindex_memories_api(
    request: MemoryMaintenanceRequest | None = None,
    uid: str | None = Query(default=None, min_length=1, max_length=100),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 为目标用户提交记忆向量索引重建作业。
    request = request or MemoryMaintenanceRequest()
    result = await submit_memory_reindex(
        db,
        uid=await _resolve_user_scope(db, current_user, uid),
        dedupe_key=request.dedupe_key or _new_dedupe_key("memory-reindex"),
        max_attempts=request.max_attempts,
    )
    return StandardResponse.success(data=_submission_data(result), message=MSG_MEMORY_REINDEX_SUBMITTED)


@router.get("/embedding-migrations", response_model=StandardResponse[PageData[dict[str, Any]]])
async def list_memory_embedding_migrations_api(
    page: int = Query(default=1, ge=1),
    size: int = Query(default=20, ge=1, le=100),
    uid: str | None = Query(default=None, min_length=1, max_length=100),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 按账号可见范围分页查询记忆嵌入迁移作业。
    result = await list_embedding_migrations(
        db,
        uid=await _resolve_user_scope(db, current_user, uid, all_users=True),
        skip=(page - 1) * size,
        limit=size,
    )
    return StandardResponse.success(data=_page_data(result), message=MSG_MEMORY_MIGRATION_LIST_SUCCESS)


@router.get("/embedding-migrations/{job_id}", response_model=StandardResponse[dict[str, Any]])
async def get_memory_embedding_migration_api(
    job_id: int = Path(..., ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 查询有权访问的记忆嵌入迁移详情。
    result = await get_embedding_migration(
        db,
        uid=await _resolve_job_owner(db, current_user, job_id, error_key=ERR_MEMORY_MIGRATION_NOT_FOUND),
        migration_id=job_id,
    )
    return StandardResponse.success(data=result, message=MSG_MEMORY_MIGRATION_DETAIL_SUCCESS)


@router.post("/embedding-migrations/{job_id}/retry", response_model=StandardResponse[dict[str, Any]])
async def retry_memory_embedding_migration_api(
    job_id: int = Path(..., ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 请求重试有权访问的记忆嵌入迁移。
    result = await retry_embedding_migration(
        db,
        uid=await _resolve_job_owner(db, current_user, job_id, error_key=ERR_MEMORY_MIGRATION_NOT_FOUND),
        migration_id=job_id,
    )
    return StandardResponse.success(data=result, message=MSG_MEMORY_MIGRATION_RETRIED)


@router.post("/embedding-migrations/{job_id}/cancel", response_model=StandardResponse[MemoryCancelResponse])
async def cancel_memory_embedding_migration_api(
    job_id: int = Path(..., ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 请求取消有权访问的记忆嵌入迁移。
    result = await cancel_embedding_migration(
        db,
        uid=await _resolve_job_owner(db, current_user, job_id, error_key=ERR_MEMORY_MIGRATION_NOT_FOUND),
        migration_id=job_id,
    )
    return StandardResponse.success(data=result, message=MSG_MEMORY_MIGRATION_CANCELLED)


@router.post("/collections/{job_id}/cleanup-retry", response_model=StandardResponse[MemorySubmissionResponse])
async def retry_memory_collection_cleanup_api(
    job_id: int = Path(..., ge=1),
    request: MemoryMaintenanceRequest | None = None,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 为指定作业提交向量集合清理重试请求。
    request = request or MemoryMaintenanceRequest()
    result = await submit_memory_cleanup_retry(
        db,
        uid=await _resolve_job_owner(db, current_user, job_id),
        job_id=job_id,
        dedupe_key=request.dedupe_key or _new_dedupe_key(f"memory-cleanup-retry-{job_id}"),
        max_attempts=request.max_attempts,
    )
    return StandardResponse.success(data=_submission_data(result), message=MSG_MEMORY_CLEANUP_RETRY_SUBMITTED)


@router.get("/{memory_id}/history", response_model=StandardResponse[PageData[MemoryRevisionResponse]])
async def list_memory_history_api(
    memory_id: int = Path(..., ge=1),
    page: int = Query(default=1, ge=1),
    size: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 解析记忆或历史记录的归属后分页查询修订历史。
    result = await list_memory_history(
        db,
        uid=await _resolve_memory_owner(db, current_user, memory_id, allow_history=True),
        memory_id=memory_id,
        skip=(page - 1) * size,
        limit=size,
    )
    data = _page_data(result)
    return StandardResponse.success(data=data, message=MSG_MEMORY_HISTORY_SUCCESS)


@router.post("/{memory_id}/resume-current", response_model=StandardResponse[MemoryMutationResponse])
async def resume_current_memory_api(
    request: MemoryResumeCurrentRequest,
    memory_id: int = Path(..., ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 按目标归属和预期版本提交当前记忆恢复请求。
    result = await memory_service.resume_current(
        db,
        uid=await _resolve_memory_owner(db, current_user, memory_id),
        memory_id=memory_id,
        expected_version=request.expected_version,
    )
    return StandardResponse.success(data=_mutation_data(result), message=MSG_MEMORY_RESUMED)


@router.post("/{memory_id}/pin", response_model=StandardResponse[MemoryRecordResponse])
async def pin_memory_api(
    memory_id: int = Path(..., ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 在允许的用户范围内固定指定记忆。
    result = await pin_memory(db, uid=await _resolve_memory_owner(db, current_user, memory_id), memory_id=memory_id)
    return StandardResponse.success(data=result, message=MSG_MEMORY_PINNED)


@router.post("/{memory_id}/unpin", response_model=StandardResponse[MemoryRecordResponse])
async def unpin_memory_api(
    memory_id: int = Path(..., ge=1),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # 在允许的用户范围内取消记忆固定状态。
    result = await unpin_memory(db, uid=await _resolve_memory_owner(db, current_user, memory_id), memory_id=memory_id)
    return StandardResponse.success(data=result, message=MSG_MEMORY_UNPINNED)


__all__ = ["router"]
