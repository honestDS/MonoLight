"""
提供知识库接口共用的权限校验、响应组装与嵌入模型选项辅助能力。
负责维护知识库及托管知识的接口层数据准备，并协调相关 CRUD 与嵌入配置服务。
"""

import uuid
from typing import Any

from fastapi import HTTPException
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.constants import (
    ERR_KB_NOT_FOUND,
    ERR_MANAGED_KNOWLEDGE_BASE_NOT_MANAGED,
    ERR_SESSION_NO_PERMISSION,
)
from app.core.crud.account.user import user_crud
from app.core.crud.channel.channel import channel_crud
from app.core.crud.knowledge.base import knowledge_base_crud, knowledge_base_profile_binding_crud
from app.core.crud.knowledge.job import knowledge_job_crud
from app.core.crud.profile.profile import profile_crud
from app.core.embedding.common import EmbeddingRuntimeConfig, load_embedding_runtime_config
from app.core.knowledge.errors import ManagedKnowledgeConflictError
from app.core.knowledge.managed import build_managed_knowledge_snapshot
from app.models.channel import ModelUsage
from app.models.knowledge_base import (
    KnowledgeBase,
    KnowledgeBaseMigrationStatus,
    KnowledgeBaseResponse,
    KnowledgeBaseType,
    KnowledgeJob,
    KnowledgeJobOperation,
    KnowledgeJobStatus,
    ManagedKnowledgeItem,
    ManagedKnowledgeItemResponse,
    ManagedKnowledgeItemSummaryResponse,
    ManagedKnowledgeMutationResponse,
)


async def load_owned_knowledge_base(db: AsyncSession, kb_id: int, current_user: Any) -> KnowledgeBase:
    # 按账号权限加载知识库并校验可见范围。
    kb = await knowledge_base_crud.get(db, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail=ERR_KB_NOT_FOUND)
    if kb.uid != getattr(current_user, "uid", None) and not getattr(current_user, "is_superuser", False):
        raise HTTPException(status_code=403, detail=ERR_SESSION_NO_PERMISSION)
    return kb


async def load_owned_managed_knowledge_base(db: AsyncSession, kb_id: int, current_user: Any) -> KnowledgeBase:
    # 加载有权访问的知识库，并确认其为托管知识库。
    knowledge_base = await load_owned_knowledge_base(db, kb_id, current_user)
    if knowledge_base.knowledge_base_type != KnowledgeBaseType.LLM_MANAGED:
        raise ManagedKnowledgeConflictError(ERR_MANAGED_KNOWLEDGE_BASE_NOT_MANAGED)
    return knowledge_base


def build_managed_knowledge_item_response(item, publication_job=None) -> ManagedKnowledgeItemResponse:
    # 根据条目快照构建详情响应，补充内容预览与发布作业信息。
    payload = build_managed_knowledge_snapshot(item)
    payload["id"] = payload["knowledge_id"]
    content = payload.get("content") or ""
    payload["content_preview"] = content[:300]
    if publication_job is not None:
        payload["publication_job_id"] = publication_job.id
        payload["publication_job_status"] = getattr(publication_job.status, "value", publication_job.status)
        payload["publication_job_error"] = publication_job.error
    return ManagedKnowledgeItemResponse.model_validate(payload)


def build_managed_knowledge_item_summary(item, publication_job=None) -> ManagedKnowledgeItemSummaryResponse:
    # 将托管知识详情转换为列表使用的摘要结构。
    response = build_managed_knowledge_item_response(item, publication_job)
    return ManagedKnowledgeItemSummaryResponse.model_validate(response.model_dump())


def build_managed_knowledge_mutation_response(result) -> ManagedKnowledgeMutationResponse:
    # 组装托管知识变更的状态、条目和关联作业编号。
    status = getattr(result.status, "value", str(result.status))
    item = build_managed_knowledge_item_response(result.item, result.job) if result.item is not None else None
    job_id = getattr(result.job, "id", None) if result.job is not None else None
    return ManagedKnowledgeMutationResponse(status=status, item=item, job_id=job_id)


def managed_user_dedupe_key(prefix: str, requested: str | None) -> str:
    # 复用请求提供的去重标识，缺省时为本次提交生成唯一标识。
    return requested or f"{prefix}:{uuid.uuid4().hex}"


async def load_managed_knowledge_publication_jobs(
    db: AsyncSession,
    *,
    knowledge_base: KnowledgeBase,
    items: list[ManagedKnowledgeItem],
) -> dict[int, KnowledgeJob]:
    # 按条目版本批量匹配发布作业，补充失败或取消的创建来源信息。
    targets = [(item.id, item.version) for item in items if item.id is not None]
    latest_by_target = await knowledge_job_crud.latest_publication_jobs_for_targets(
        db,
        uid=knowledge_base.uid,
        knowledge_base_id=knowledge_base.id,
        targets=targets,
    )
    unresolved_source_job_ids = [item.source_job_id for item in items if item.id is not None and (item.id, item.version) not in latest_by_target and item.source_job_id is not None]
    source_jobs = await knowledge_job_crud.get_by_ids(
        db,
        uid=knowledge_base.uid,
        job_ids=unresolved_source_job_ids,
    )
    source_jobs_by_id = {job.id: job for job in source_jobs if job.id is not None}
    resolved: dict[int, KnowledgeJob] = {}
    for item in items:
        if item.id is None:
            continue
        publication_job = latest_by_target.get((item.id, item.version))
        if publication_job is None and item.source_job_id is not None:
            candidate = source_jobs_by_id.get(item.source_job_id)
            if candidate is not None and candidate.knowledge_base_id == knowledge_base.id and candidate.operation == KnowledgeJobOperation.MANAGED_CREATE and candidate.knowledge_id is None and candidate.status in {KnowledgeJobStatus.FAILED, KnowledgeJobStatus.CANCELLED}:
                publication_job = candidate
        if publication_job is not None:
            resolved[item.id] = publication_job
    return resolved


async def get_knowledge_base_profile_ids(db: AsyncSession, kb_id: int, uid: str) -> list[int]:
    # 查询指定用户知识库绑定的 Profile 编号。
    return await knowledge_base_profile_binding_crud.list_profile_ids_by_knowledge_base(
        db,
        uid=uid,
        knowledge_base_id=kb_id,
    )


async def build_knowledge_base_response(
    db: AsyncSession,
    kb: KnowledgeBase,
    *,
    usernames_by_uid: dict[str, str] | None = None,
) -> KnowledgeBaseResponse:
    # 组装知识库详情，补全所属用户名、Profile 绑定及迁移目标快照。
    response = KnowledgeBaseResponse.model_validate(kb)
    if usernames_by_uid is None:
        owner = await user_crud.get_by_uid(db, kb.uid)
        response.username = owner.username if owner is not None else None
    else:
        response.username = usernames_by_uid.get(kb.uid)
    if kb.id is not None:
        response.profile_ids = await get_knowledge_base_profile_ids(db, kb.id, kb.uid)
    if kb.knowledge_base_type == KnowledgeBaseType.LLM_MANAGED:
        profile_ids_for_names = [kb.managed_profile_id] if kb.managed_profile_id is not None else []
    elif kb.knowledge_base_type == KnowledgeBaseType.USER:
        profile_ids_for_names = response.profile_ids
    else:
        profile_ids_for_names = []
    if profile_ids_for_names:
        profiles = await profile_crud.get_by_ids(db, set(profile_ids_for_names))
        profile_names_by_id = {profile.id: profile.name for profile in profiles if profile.id is not None and profile.uid == kb.uid}
        response.profile_names = [profile_names_by_id[profile_id] for profile_id in profile_ids_for_names if profile_id in profile_names_by_id]
    if response.migration_status in {KnowledgeBaseMigrationStatus.FAILED, KnowledgeBaseMigrationStatus.CANCELLED} and response.migration_job_id is not None and response.target_embedding_channel_id is None:
        job = await knowledge_job_crud.get_by_id(db, uid=kb.uid, job_id=response.migration_job_id)
        if job is not None and job.operation == KnowledgeJobOperation.EMBEDDING_MIGRATION and isinstance(job.payload, dict):
            target = job.payload.get("target")
            if isinstance(target, dict):
                channel_id = target.get("channel_id")
                model_id = target.get("model_id")
                dimensions = target.get("dimensions")
                signature = target.get("signature")
                revision = target.get("revision")
                if isinstance(channel_id, int) and not isinstance(channel_id, bool) and channel_id > 0:
                    response.target_embedding_channel_id = channel_id
                if isinstance(model_id, str) and model_id:
                    response.target_embedding_model_id = model_id
                if isinstance(dimensions, int) and not isinstance(dimensions, bool) and dimensions > 0:
                    response.target_embedding_dimensions = dimensions
                if isinstance(signature, str) and signature:
                    response.target_embedding_signature = signature
                if isinstance(revision, int) and not isinstance(revision, bool) and revision > 0:
                    response.target_embedding_revision = revision
    return response


async def load_embedding_model(
    db: AsyncSession,
    channel_id: int,
    model_id: str,
    lock_for_reference_write: bool = False,
) -> tuple[EmbeddingRuntimeConfig, dict[str, Any]]:
    # 加载指定渠道模型的嵌入运行配置及已声明维度。
    config = await load_embedding_runtime_config(
        db,
        channel_id,
        model_id,
        channel_not_found_status_code=404,
        model_not_found_status_code=404,
        lock_for_reference_write=lock_for_reference_write,
    )
    return config, {"model_id": config.model_id, "embedding_dimensions": config.declared_dimensions}


async def list_embedding_model_options(db: AsyncSession) -> list[dict[str, Any]]:
    # 列出已启用渠道中可选择的启用嵌入模型。
    options = []
    for channel in await channel_crud.list_active(db):
        if not channel.base_url:
            continue
        for item in channel.model_ids or []:
            if item.get("usage") == ModelUsage.EMBEDDING and item.get("is_enabled", True):
                options.append(
                    {
                        "channel_id": channel.id,
                        "channel_name": channel.name,
                        "model_id": item.get("model_id"),
                        "embedding_dimensions": item.get("embedding_dimensions"),
                    }
                )
    return options
