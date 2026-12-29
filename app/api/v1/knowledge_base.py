"""
提供用户知识库、托管知识、文档及整理迁移的管理接口。
按账号归属组织查询和配置，将发布、整理与迁移请求交给领域服务和作业管理器。
"""

import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlmodel.ext.asyncio.session import AsyncSession

from app.api.knowledge_base_helpers import (
    build_knowledge_base_response,
    build_managed_knowledge_item_response,
    build_managed_knowledge_item_summary,
    build_managed_knowledge_mutation_response,
    list_embedding_model_options,
    load_embedding_model,
    load_managed_knowledge_publication_jobs,
    load_owned_knowledge_base,
    load_owned_managed_knowledge_base,
    managed_user_dedupe_key,
)
from app.api.knowledge_input import KnowledgeInputRoute, read_knowledge_file
from app.core.constants import (
    ERR_KB_COLLECTION_CREATE_FAILED,
    ERR_KB_CREATE_FAILED_WITH_ROLLBACK,
    ERR_KB_DELETE_FAILED,
    ERR_KB_DOC_DELETE_FAILED,
    ERR_KB_DOC_NOT_FOUND,
    ERR_KB_EMBEDDING_CONFIG_CHANGED,
    ERR_KB_EMBEDDING_PROBE_FAILED,
    ERR_KB_MANAGED_DOCUMENT_IMPORT_FORBIDDEN,
    ERR_KB_NOT_FOUND,
    ERR_MANAGED_KNOWLEDGE_ITEM_NOT_FOUND,
    ERR_PROFILE_NOT_FOUND,
    ERR_SESSION_NO_PERMISSION,
    ERR_USER_NOT_FOUND,
    MSG_GENERIC_SUCCESS,
    MSG_KB_CREATED,
    MSG_KB_DELETED,
    MSG_KB_DOC_CREATED,
    MSG_KB_DOC_DELETED,
    MSG_KB_EMBEDDING_MIGRATION_SUBMITTED,
    MSG_KB_UNNAMED_DOCUMENT,
    MSG_KB_UPDATED,
)
from app.core.crud.account.user import user_crud
from app.core.crud.knowledge.base import (
    knowledge_base_crud,
    knowledge_base_document_crud,
)
from app.core.crud.knowledge.managed import managed_knowledge_item_crud
from app.core.crud.profile.profile import profile_crud
from app.core.embedding.common import build_embedding_signature, detect_embedding_dimensions
from app.core.embedding.knowledge_base import query_knowledge_base
from app.core.embedding.knowledge_base_runtime import resolve_active_knowledge_base_embedding
from app.core.exceptions import BaseBusinessException
from app.core.i18n import t
from app.core.knowledge.bindings import (
    get_user_knowledge_base_ids_for_profile,
    replace_user_knowledge_base_bindings,
)
from app.core.knowledge.deletion import delete_owned_knowledge_base
from app.core.knowledge.documents import create_user_knowledge_document, decode_knowledge_document
from app.core.knowledge.embedding_migration import (
    submit_knowledge_base_repairs,
    submit_user_knowledge_base_embedding_migration,
)
from app.core.knowledge.errors import ManagedKnowledgeNotFoundError
from app.core.knowledge.managed import managed_knowledge_service
from app.core.knowledge.migration import record_knowledge_base_migration_change
from app.core.knowledge.organization_run import (
    cancel_knowledge_organization,
    get_knowledge_organization_job,
    list_knowledge_organization_jobs,
    retry_knowledge_organization,
    submit_knowledge_organization,
)
from app.core.knowledge_jobs.manager import knowledge_job_manager
from app.core.retrieval.collection_index import async_delete_collection, async_delete_collection_items
from app.core.security import get_current_user
from app.models.knowledge_base import (
    KnowledgeBaseCreate,
    KnowledgeBaseDocumentContentResponse,
    KnowledgeBaseDocumentListResponse,
    KnowledgeBaseDocumentResponse,
    KnowledgeBaseEmbeddingMigrationRequest,
    KnowledgeBaseIndexStatus,
    KnowledgeBaseListResponse,
    KnowledgeBaseMigrationDeltaAction,
    KnowledgeBaseMigrationSourceType,
    KnowledgeBaseProfileBindingUpdate,
    KnowledgeBaseQueryTestRequest,
    KnowledgeBaseQueryTestResponse,
    KnowledgeBaseRepairRequest,
    KnowledgeBaseRepairResponse,
    KnowledgeBaseResponse,
    KnowledgeBaseType,
    KnowledgeBaseUpdate,
    KnowledgeEntryCreateRequest,
    KnowledgeEntryFilePreviewResponse,
    KnowledgeEntryMutationResponse,
    KnowledgeOrganizationRequest,
    ManagedKnowledgeActorType,
    ManagedKnowledgeCreateRequest,
    ManagedKnowledgeDeleteRequest,
    ManagedKnowledgeItemResponse,
    ManagedKnowledgeListResponse,
    ManagedKnowledgeMutationResponse,
    ManagedKnowledgeRetryRequest,
    ManagedKnowledgeRevisionResponse,
    ManagedKnowledgeSourceType,
    ManagedKnowledgeUpdateRequest,
)
from app.providers.database import get_db
from app.providers.vector import async_create_collection
from app.schemas.response import StandardResponse

router = APIRouter(prefix="/knowledge-base", tags=["KnowledgeBase"], dependencies=[Depends(get_current_user)], route_class=KnowledgeInputRoute)


@router.post("/create", response_model=StandardResponse[KnowledgeBaseResponse])
async def create_knowledge_base(
    kb_in: KnowledgeBaseCreate,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    """创建知识库"""

    requested_owner_uid = kb_in.uid if getattr(current_user, "is_superuser", False) else None
    owner_uid = requested_owner_uid or current_user.uid
    if requested_owner_uid is not None:
        owner = await user_crud.get_by_uid(db, requested_owner_uid)
        if owner is None:
            raise HTTPException(status_code=404, detail=ERR_USER_NOT_FOUND)

    embedding_config, embedding_model = await load_embedding_model(db, kb_in.embedding_channel_id, kb_in.embedding_model_id)
    embedding_dimensions = embedding_model.get("embedding_dimensions")
    await db.commit()
    if embedding_dimensions is None:
        try:
            embedding_dimensions = await detect_embedding_dimensions(embedding_config)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=t(ERR_KB_EMBEDDING_PROBE_FAILED)) from exc

    # 生成一个唯一的 collection_name
    collection_name = f"kb_{uuid.uuid4().hex}"

    # 在 ChromaDB 中创建 collection
    try:
        await async_create_collection(collection_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=t(ERR_KB_COLLECTION_CREATE_FAILED, message=str(e)))

    try:
        owner = await user_crud.get_by_uid(
            db,
            owner_uid,
            lock_for_reference_write=True,
        )
        if owner is None:
            raise HTTPException(status_code=404, detail=ERR_USER_NOT_FOUND)
        _channel, embedding_model = await load_embedding_model(
            db,
            kb_in.embedding_channel_id,
            kb_in.embedding_model_id,
            lock_for_reference_write=True,
        )
        locked_dimensions = embedding_model.get("embedding_dimensions")
        if locked_dimensions is not None and locked_dimensions != embedding_dimensions:
            raise HTTPException(status_code=409, detail=t(ERR_KB_EMBEDDING_CONFIG_CHANGED))
        if locked_dimensions is not None:
            embedding_dimensions = locked_dimensions
        active_embedding_signature = (
            build_embedding_signature(
                kb_in.embedding_channel_id,
                kb_in.embedding_model_id,
                embedding_dimensions,
            )
            if isinstance(embedding_dimensions, int) and not isinstance(embedding_dimensions, bool) and embedding_dimensions > 0
            else None
        )

        db_kb = await knowledge_base_crud.create(
            db,
            obj_in={
                "uid": owner_uid,
                "name": kb_in.name,
                "description": kb_in.description,
                "embedding_channel_id": kb_in.embedding_channel_id,
                "embedding_model_id": kb_in.embedding_model_id,
                "embedding_dimensions": embedding_dimensions,
                "collection_name": collection_name,
                "knowledge_base_type": KnowledgeBaseType.USER,
                "managed_profile_id": None,
                "active_embedding_channel_id": kb_in.embedding_channel_id,
                "active_embedding_model_id": kb_in.embedding_model_id,
                "active_embedding_dimensions": embedding_dimensions,
                "active_embedding_signature": active_embedding_signature,
                "active_embedding_revision": 1,
                "active_collection_name": collection_name,
                "index_revision": 1,
                "index_status": KnowledgeBaseIndexStatus.READY,
            },
            commit=False,
        )
        await db.commit()
    except HTTPException:
        await db.rollback()
        try:
            await async_delete_collection(collection_name)
        except Exception:
            pass
        raise
    except Exception as e:
        await db.rollback()
        try:
            await async_delete_collection(collection_name)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=t(ERR_KB_CREATE_FAILED_WITH_ROLLBACK, message=str(e)))

    return StandardResponse.success(data=await build_knowledge_base_response(db, db_kb), message=MSG_KB_CREATED)


@router.get("/list", response_model=StandardResponse[KnowledgeBaseListResponse])
async def list_knowledge_bases(
    page: int = 1,
    size: int = 20,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    """获取知识库列表及可用配置"""
    skip = (page - 1) * size
    scoped_uid = None if getattr(current_user, "is_superuser", False) else current_user.uid
    kbs, total = await knowledge_base_crud.list_page(
        db,
        uid=scoped_uid,
        skip=skip,
        limit=size,
    )
    repair_required_count = await knowledge_base_crud.count_repair_required(db, uid=scoped_uid)
    users = await user_crud.get_multi_by_uids(db, list({knowledge_base.uid for knowledge_base in kbs}))
    usernames_by_uid = {user.uid: user.username for user in users}

    knowledge_base_items = []
    for knowledge_base in kbs:
        knowledge_base_items.append(await build_knowledge_base_response(db, knowledge_base, usernames_by_uid=usernames_by_uid))

    data = KnowledgeBaseListResponse(
        items=knowledge_base_items,
        total=total,
        repair_required_count=repair_required_count,
        embedding_models=await list_embedding_model_options(db),
    )

    return StandardResponse.success(data=data)


@router.post("/repair", response_model=StandardResponse[KnowledgeBaseRepairResponse])
async def repair_knowledge_bases(
    repair_in: KnowledgeBaseRepairRequest,
    kb_id: int | None = Query(default=None, gt=0),
    uid: str | None = Query(default=None, min_length=1, max_length=50, pattern=r"\S"),
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 按指定知识库或用户范围提交修复请求，并返回涉及的知识库信息。
    is_superuser = bool(getattr(current_user, "is_superuser", False))
    if kb_id is not None:
        knowledge_base = await load_owned_knowledge_base(db, kb_id, current_user)
        owner_uid = knowledge_base.uid
        if uid is not None and uid.strip() != owner_uid:
            raise HTTPException(status_code=403, detail=ERR_SESSION_NO_PERMISSION)
    elif uid is None:
        owner_uid = current_user.uid
    else:
        owner_uid = uid.strip()
        if not is_superuser and owner_uid != current_user.uid:
            raise HTTPException(status_code=403, detail=ERR_SESSION_NO_PERMISSION)
        if is_superuser and await user_crud.get_by_uid(db, owner_uid) is None:
            raise HTTPException(status_code=404, detail=ERR_USER_NOT_FOUND)

    repaired = await submit_knowledge_base_repairs(
        db,
        uid=owner_uid,
        dedupe_key=managed_user_dedupe_key("knowledge-repair", repair_in.dedupe_key),
        knowledge_base_id=kb_id,
    )
    items = []
    for knowledge_base in repaired:
        items.append(await build_knowledge_base_response(db, knowledge_base))
    return StandardResponse.success(
        data=KnowledgeBaseRepairResponse(items=items, total=len(items)),
        message=MSG_GENERIC_SUCCESS,
    )


@router.get("/get", response_model=StandardResponse[KnowledgeBaseResponse])
async def get_knowledge_base(
    kb_id: int = Query(..., gt=0),
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 返回当前账号有权访问的知识库详情。
    knowledge_base = await load_owned_knowledge_base(db, kb_id, current_user)
    return StandardResponse.success(
        data=await build_knowledge_base_response(db, knowledge_base),
        message=MSG_GENERIC_SUCCESS,
    )


@router.post("/embedding-migration", response_model=StandardResponse[KnowledgeBaseResponse])
async def submit_knowledge_base_embedding_migration(
    kb_id: int,
    migration_in: KnowledgeBaseEmbeddingMigrationRequest,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 校验知识库归属后提交嵌入模型迁移，并返回更新后的库状态。
    kb = await load_owned_knowledge_base(db, kb_id, current_user)
    await submit_user_knowledge_base_embedding_migration(
        db,
        uid=kb.uid,
        knowledge_base_id=kb_id,
        target_channel_id=migration_in.embedding_channel_id,
        target_model_id=migration_in.embedding_model_id,
    )
    refreshed = await knowledge_base_crud.get(db, kb_id)
    if refreshed is None:
        raise HTTPException(status_code=404, detail=ERR_KB_NOT_FOUND)
    return StandardResponse.success(
        data=await build_knowledge_base_response(db, refreshed),
        message=MSG_KB_EMBEDDING_MIGRATION_SUBMITTED,
    )


@router.post("/organization", response_model=StandardResponse[dict[str, Any]])
async def submit_knowledge_base_organization(
    kb_id: int,
    organization_in: KnowledgeOrganizationRequest | None = None,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 为有权访问的托管知识库提交整理作业。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    job = await submit_knowledge_organization(
        db,
        uid=knowledge_base.uid,
        knowledge_base_id=kb_id,
        dedupe_key=organization_in.dedupe_key if organization_in is not None else None,
    )
    return StandardResponse.success(
        data=await get_knowledge_organization_job(db, uid=knowledge_base.uid, job_id=job.id),
        message=MSG_GENERIC_SUCCESS,
    )


@router.get("/organization/jobs", response_model=StandardResponse[dict[str, Any]])
async def list_knowledge_base_organization_jobs(
    kb_id: int,
    page: int = 1,
    size: int = 20,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 分页查询指定托管知识库的整理作业。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    result = await list_knowledge_organization_jobs(
        db,
        uid=knowledge_base.uid,
        knowledge_base_id=kb_id,
        skip=max(page - 1, 0) * min(max(size, 1), 100),
        limit=min(max(size, 1), 100),
    )
    return StandardResponse.success(data=result, message=MSG_GENERIC_SUCCESS)


@router.get("/organization/{job_id}", response_model=StandardResponse[dict[str, Any]])
async def get_knowledge_base_organization_job(
    kb_id: int,
    job_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 校验知识库访问范围及作业归属后读取整理详情。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    result = await get_knowledge_organization_job(db, uid=knowledge_base.uid, job_id=job_id)
    if result.get("knowledge_base_id") != kb_id:
        raise ManagedKnowledgeNotFoundError(ERR_MANAGED_KNOWLEDGE_ITEM_NOT_FOUND)
    return StandardResponse.success(data=result, message=MSG_GENERIC_SUCCESS)


@router.post("/organization/{job_id}/cancel", response_model=StandardResponse[dict[str, Any]])
async def cancel_knowledge_base_organization_job(
    kb_id: int,
    job_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 复核知识库及整理作业归属后请求取消作业。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    old_job = await get_knowledge_organization_job(db, uid=knowledge_base.uid, job_id=job_id)
    if old_job.get("knowledge_base_id") != knowledge_base.id:
        raise ManagedKnowledgeNotFoundError(ERR_MANAGED_KNOWLEDGE_ITEM_NOT_FOUND)
    result = await cancel_knowledge_organization(db, uid=knowledge_base.uid, job_id=job_id)
    return StandardResponse.success(data=result, message=MSG_GENERIC_SUCCESS)


@router.post("/organization/{job_id}/retry", response_model=StandardResponse[dict[str, Any]])
async def retry_knowledge_base_organization_job(
    kb_id: int,
    job_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 复核知识库及整理作业归属后请求重试作业。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    old_job = await get_knowledge_organization_job(db, uid=knowledge_base.uid, job_id=job_id)
    if old_job.get("knowledge_base_id") != kb_id:
        raise ManagedKnowledgeNotFoundError(ERR_MANAGED_KNOWLEDGE_ITEM_NOT_FOUND)
    result = await retry_knowledge_organization(db, uid=knowledge_base.uid, job_id=job_id)
    return StandardResponse.success(data=result, message=MSG_GENERIC_SUCCESS)


@router.post("/update", response_model=StandardResponse[KnowledgeBaseResponse])
async def update_knowledge_base(
    kb_id: int,
    kb_in: KnowledgeBaseUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    """修改知识库"""
    kb = await load_owned_knowledge_base(db, kb_id, current_user)

    kb = await knowledge_base_crud.update(
        db,
        db_obj=kb,
        obj_in={"name": kb_in.name, "description": kb_in.description},
    )
    return StandardResponse.success(data=await build_knowledge_base_response(db, kb), message=MSG_KB_UPDATED)


@router.get("/managed-items/list", response_model=StandardResponse[ManagedKnowledgeListResponse])
async def list_managed_knowledge_items(
    kb_id: int,
    page: int = 1,
    size: int = 20,
    query: str = "",
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 分页检索托管知识条目，并补充各条目的发布作业状态。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    page_size = min(max(size, 1), 100)
    skip = max(page - 1, 0) * page_size
    items, total = await managed_knowledge_item_crud.list_page(
        db,
        uid=knowledge_base.uid,
        knowledge_base_id=kb_id,
        skip=skip,
        limit=page_size,
        query=query,
    )
    publication_jobs = await load_managed_knowledge_publication_jobs(
        db,
        knowledge_base=knowledge_base,
        items=items,
    )
    return StandardResponse.success(
        data=ManagedKnowledgeListResponse(
            items=[build_managed_knowledge_item_summary(item, publication_jobs.get(item.id)) for item in items],
            total=total,
        )
    )


@router.get("/managed-items/get", response_model=StandardResponse[ManagedKnowledgeItemResponse])
async def get_managed_knowledge_item(
    kb_id: int,
    knowledge_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 读取有效托管知识条目并补充当前版本的发布信息。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    item = await managed_knowledge_item_crud.get_by_id(
        db,
        uid=knowledge_base.uid,
        knowledge_base_id=kb_id,
        knowledge_id=knowledge_id,
    )
    if item is None or item.deleted_at is not None:
        raise ManagedKnowledgeNotFoundError(ERR_MANAGED_KNOWLEDGE_ITEM_NOT_FOUND)
    publication_jobs = await load_managed_knowledge_publication_jobs(
        db,
        knowledge_base=knowledge_base,
        items=[item],
    )
    return StandardResponse.success(data=build_managed_knowledge_item_response(item, publication_jobs.get(item.id)))


@router.post("/managed-items/create", response_model=StandardResponse[ManagedKnowledgeMutationResponse])
async def create_managed_knowledge_item(
    kb_id: int,
    item_in: ManagedKnowledgeCreateRequest,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 以用户接口来源提交托管知识创建作业。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    result = await knowledge_job_manager.submit_create(
        db,
        uid=knowledge_base.uid,
        knowledge_base_id=kb_id,
        knowledge_key=item_in.knowledge_key,
        content=item_in.content,
        source_type=ManagedKnowledgeSourceType.USER_API,
        actor=ManagedKnowledgeActorType.USER,
        dedupe_key=managed_user_dedupe_key("managed-user-create", item_in.dedupe_key),
        llm_maintainable=item_in.llm_maintainable,
        source_profile_id=knowledge_base.managed_profile_id,
    )
    return StandardResponse.success(data=build_managed_knowledge_mutation_response(result))


@router.post("/managed-items/update", response_model=StandardResponse[ManagedKnowledgeMutationResponse])
async def update_managed_knowledge_item(
    kb_id: int,
    knowledge_id: int,
    item_in: ManagedKnowledgeUpdateRequest,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 按预期版本提交托管知识更新作业。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    result = await knowledge_job_manager.submit_update(
        db,
        uid=knowledge_base.uid,
        knowledge_base_id=kb_id,
        knowledge_id=knowledge_id,
        expected_version=item_in.expected_version,
        knowledge_key=item_in.knowledge_key,
        content=item_in.content,
        source_type=ManagedKnowledgeSourceType.USER_API,
        actor=ManagedKnowledgeActorType.USER,
        dedupe_key=managed_user_dedupe_key("managed-user-update", item_in.dedupe_key),
        llm_maintainable=item_in.llm_maintainable,
        source_profile_id=knowledge_base.managed_profile_id,
    )
    return StandardResponse.success(data=build_managed_knowledge_mutation_response(result))


@router.post("/managed-items/delete", response_model=StandardResponse[ManagedKnowledgeMutationResponse])
async def delete_managed_knowledge_item(
    kb_id: int,
    knowledge_id: int,
    item_in: ManagedKnowledgeDeleteRequest,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 按预期版本提交托管知识删除作业。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    result = await knowledge_job_manager.submit_delete(
        db,
        uid=knowledge_base.uid,
        knowledge_base_id=kb_id,
        knowledge_id=knowledge_id,
        expected_version=item_in.expected_version,
        source_type=ManagedKnowledgeSourceType.USER_API,
        actor=ManagedKnowledgeActorType.USER,
        dedupe_key=managed_user_dedupe_key("managed-user-delete", item_in.dedupe_key),
        source_profile_id=knowledge_base.managed_profile_id,
    )
    return StandardResponse.success(data=build_managed_knowledge_mutation_response(result))


@router.post("/managed-items/retry", response_model=StandardResponse[ManagedKnowledgeMutationResponse])
async def retry_managed_knowledge_item(
    kb_id: int,
    knowledge_id: int,
    item_in: ManagedKnowledgeRetryRequest,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 复核失败作业与条目版本后请求重试发布。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    result = await knowledge_job_manager.retry_failed_publication(
        db,
        uid=knowledge_base.uid,
        knowledge_base_id=kb_id,
        knowledge_id=knowledge_id,
        expected_version=item_in.expected_version,
        failed_job_id=item_in.failed_job_id,
        dedupe_key=managed_user_dedupe_key("managed-user-retry", item_in.dedupe_key),
        source_profile_id=knowledge_base.managed_profile_id,
    )
    return StandardResponse.success(data=build_managed_knowledge_mutation_response(result))


@router.get("/managed-items/history", response_model=StandardResponse[list[ManagedKnowledgeRevisionResponse]])
async def get_managed_knowledge_history(
    kb_id: int,
    knowledge_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 查询有权访问的托管知识条目修订历史。
    knowledge_base = await load_owned_managed_knowledge_base(db, kb_id, current_user)
    history = await managed_knowledge_service.list_history(
        db,
        uid=knowledge_base.uid,
        knowledge_base_id=kb_id,
        knowledge_id=knowledge_id,
        limit=100,
    )
    return StandardResponse.success(data=[ManagedKnowledgeRevisionResponse.model_validate(revision) for revision in history])


@router.get("/profile-bindings", response_model=StandardResponse[list[int]])
async def get_profile_knowledge_base_bindings(
    profile_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 校验 Profile 访问范围后读取用户知识库绑定。
    profile = await profile_crud.get(db, profile_id)
    if not profile:
        raise HTTPException(status_code=404, detail=ERR_PROFILE_NOT_FOUND)
    if profile.uid != getattr(current_user, "uid", None) and not getattr(current_user, "is_superuser", False):
        raise HTTPException(status_code=403, detail=ERR_SESSION_NO_PERMISSION)

    return StandardResponse.success(
        data=await get_user_knowledge_base_ids_for_profile(
            db,
            uid=profile.uid,
            profile_id=profile_id,
        )
    )


@router.post("/profile-bindings", response_model=StandardResponse[list[int]])
async def update_profile_knowledge_base_bindings(
    profile_id: int,
    binding_in: KnowledgeBaseProfileBindingUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 锁定并校验 Profile 后替换其用户知识库绑定。
    snapshot = await profile_crud.get(db, profile_id)
    if not snapshot:
        raise HTTPException(status_code=404, detail=ERR_PROFILE_NOT_FOUND)
    profile = await profile_crud.lock_for_runtime_use(
        db,
        profile_id=profile_id,
        uid=snapshot.uid,
    )
    if not profile:
        raise HTTPException(status_code=404, detail=ERR_PROFILE_NOT_FOUND)
    if profile.uid != getattr(current_user, "uid", None) and not getattr(current_user, "is_superuser", False):
        raise HTTPException(status_code=403, detail=ERR_SESSION_NO_PERMISSION)

    normalized_kb_ids = await replace_user_knowledge_base_bindings(
        db,
        uid=profile.uid,
        profile_id=profile_id,
        knowledge_base_ids=binding_in.knowledge_base_ids,
    )
    await db.commit()
    return StandardResponse.success(data=normalized_kb_ids or [])


@router.post("/query-test", response_model=StandardResponse[KnowledgeBaseQueryTestResponse])
async def query_test_knowledge_base(
    kb_id: int,
    query_in: KnowledgeBaseQueryTestRequest,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):

    # 使用知识库所属用户的默认 Profile 测试检索效果。
    kb = await load_owned_knowledge_base(db, kb_id, current_user)
    profile = await profile_crud.get_default(db, uid=kb.uid)
    if not profile:
        raise HTTPException(status_code=404, detail=ERR_PROFILE_NOT_FOUND)

    response_data = await query_knowledge_base(db, profile, kb_id, query_in.query, query_in.top_k, expose_rerank_error=True, require_binding=False)
    return StandardResponse.success(data=response_data)


@router.post("/delete", response_model=StandardResponse[bool])
async def delete_knowledge_base(
    kb_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    """删除知识库"""
    try:
        await delete_owned_knowledge_base(
            db,
            knowledge_base_id=kb_id,
            requester_uid=getattr(current_user, "uid", ""),
            is_superuser=bool(getattr(current_user, "is_superuser", False)),
        )
    except BaseBusinessException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=t(ERR_KB_DELETE_FAILED, message=str(e)))

    return StandardResponse.success(data=True, message=MSG_KB_DELETED)


@router.post("/documents/import", response_model=StandardResponse[KnowledgeBaseDocumentResponse])
async def import_document(
    kb_id: int,
    file: UploadFile = File(...),
    chunk_size: int = Form(1000, ge=100, le=20000),
    chunk_overlap: int = Form(100, ge=0, le=5000),
    batch_size: int = Form(16, ge=1, le=256),
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):

    # 校验用户知识库后读取上传内容，并调用文档服务完成导入。
    kb = await load_owned_knowledge_base(db, kb_id, current_user)
    if kb.knowledge_base_type != KnowledgeBaseType.USER:
        raise HTTPException(status_code=409, detail=t(ERR_KB_MANAGED_DOCUMENT_IMPORT_FORBIDDEN))
    content = decode_knowledge_document(await read_knowledge_file(file))
    db_document = await create_user_knowledge_document(
        db,
        knowledge_base=kb,
        filename=file.filename or t(MSG_KB_UNNAMED_DOCUMENT),
        content=content,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        batch_size=batch_size,
        metadata={"content_type": file.content_type or ""},
    )

    return StandardResponse.success(data=KnowledgeBaseDocumentResponse.model_validate(db_document), message=MSG_KB_DOC_CREATED)


@router.post("/entries/preview-file", response_model=StandardResponse[KnowledgeEntryFilePreviewResponse])
async def preview_knowledge_entry_file(
    kb_id: int,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 校验知识库访问范围并解码上传文件，返回录入正文预览。
    await load_owned_knowledge_base(db, kb_id, current_user)
    content = decode_knowledge_document(await read_knowledge_file(file))
    return StandardResponse.success(
        data=KnowledgeEntryFilePreviewResponse(
            filename=file.filename or t(MSG_KB_UNNAMED_DOCUMENT),
            content=content,
        )
    )


@router.post("/entries/create", response_model=StandardResponse[KnowledgeEntryMutationResponse])
async def create_knowledge_entry(
    kb_id: int,
    item_in: KnowledgeEntryCreateRequest,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):
    # 按知识库类型导入用户文档或提交托管知识创建作业。
    knowledge_base = await load_owned_knowledge_base(db, kb_id, current_user)
    if knowledge_base.knowledge_base_type == KnowledgeBaseType.USER:
        document = await create_user_knowledge_document(
            db,
            knowledge_base=knowledge_base,
            filename=item_in.name,
            content=item_in.content,
            chunk_size=item_in.chunk_size,
            chunk_overlap=item_in.chunk_overlap,
            batch_size=item_in.batch_size,
            metadata={"source_filename": item_in.source_filename} if item_in.source_filename else None,
        )
        return StandardResponse.success(data=KnowledgeEntryMutationResponse(status="ready", item_id=document.id))

    result = await knowledge_job_manager.submit_create(
        db,
        uid=knowledge_base.uid,
        knowledge_base_id=kb_id,
        knowledge_key=item_in.name,
        content=item_in.content,
        source_type=ManagedKnowledgeSourceType.USER_API,
        actor=ManagedKnowledgeActorType.USER,
        dedupe_key=managed_user_dedupe_key("knowledge-entry-create", item_in.dedupe_key),
        source_reference={"filename": item_in.source_filename} if item_in.source_filename else None,
        llm_maintainable=item_in.llm_maintainable,
        source_profile_id=knowledge_base.managed_profile_id,
    )
    return StandardResponse.success(
        data=KnowledgeEntryMutationResponse(
            status=result.status.value,
            item_id=result.item.id if result.item is not None else None,
            job_id=result.job.id if result.job is not None else None,
        )
    )


@router.get("/documents/list", response_model=StandardResponse[KnowledgeBaseDocumentListResponse])
async def list_documents(
    kb_id: int,
    page: int = 1,
    size: int = 20,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):

    # 校验知识库访问范围后分页列出文档。
    await load_owned_knowledge_base(db, kb_id, current_user)

    skip = (page - 1) * size
    documents, total = await knowledge_base_document_crud.list_page(
        db,
        knowledge_base_id=kb_id,
        skip=skip,
        limit=size,
    )

    document_items = []
    for document in documents:
        document_items.append(KnowledgeBaseDocumentResponse.model_validate(document))

    return StandardResponse.success(
        data=KnowledgeBaseDocumentListResponse(
            items=document_items,
            total=total,
        )
    )


@router.get("/documents/get", response_model=StandardResponse[KnowledgeBaseDocumentContentResponse])
async def get_document_content(
    kb_id: int,
    document_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):

    # 在有权访问的知识库内读取指定文档正文。
    await load_owned_knowledge_base(db, kb_id, current_user)
    document = await knowledge_base_document_crud.get_by_knowledge_base(
        db,
        knowledge_base_id=kb_id,
        document_id=document_id,
    )
    if not document:
        raise HTTPException(status_code=404, detail=ERR_KB_DOC_NOT_FOUND)
    return StandardResponse.success(data=KnowledgeBaseDocumentContentResponse.model_validate(document))


@router.post("/documents/delete", response_model=StandardResponse[bool])
async def delete_document(
    kb_id: int,
    document_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
):

    # 锁定知识库后删除文档，登记迁移增量并清理关联向量。
    kb = await load_owned_knowledge_base(db, kb_id, current_user)
    locked_kb = await knowledge_base_crud.lock_owned_by_id(
        db,
        uid=kb.uid,
        knowledge_base_id=kb_id,
    )
    if locked_kb is None:
        raise HTTPException(status_code=404, detail=ERR_KB_NOT_FOUND)
    document = await knowledge_base_document_crud.get_by_knowledge_base(
        db,
        knowledge_base_id=kb_id,
        document_id=document_id,
    )
    if not document:
        raise HTTPException(status_code=404, detail=ERR_KB_DOC_NOT_FOUND)

    active_embedding = resolve_active_knowledge_base_embedding(locked_kb)
    try:
        await knowledge_base_document_crud.delete(
            db,
            document=document,
            commit=False,
        )
        await record_knowledge_base_migration_change(
            db,
            knowledge_base=locked_kb,
            source_type=KnowledgeBaseMigrationSourceType.USER_DOCUMENT,
            source_id=document.id,
            action=KnowledgeBaseMigrationDeltaAction.DELETE,
        )
        await async_delete_collection_items(
            active_embedding.collection_name,
            document.chunk_ids or [],
            db=db,
        )
        await db.commit()
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=t(ERR_KB_DOC_DELETE_FAILED, message=str(e)))
    return StandardResponse.success(data=True, message=MSG_KB_DOC_DELETED)
