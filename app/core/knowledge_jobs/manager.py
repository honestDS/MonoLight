"""
协调托管知识变更与异步作业的事务提交，校验请求去重、目标占用及配置归属，维护条目版本与待发布关联。

"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_KNOWLEDGE_JOB_ACTIVE_TARGET_BUSY,
    ERR_KNOWLEDGE_JOB_DEDUPE_CONFLICT,
    ERR_KNOWLEDGE_JOB_FIELD_INVALID,
    ERR_KNOWLEDGE_JOB_FIELD_REQUIRED,
    ERR_KNOWLEDGE_JOB_TARGET_STATE_CONFLICT,
    ERR_MANAGED_KNOWLEDGE_BASE_NOT_FOUND,
    ERR_PROFILE_NOT_FOUND,
)
from app.core.crud.knowledge.base import knowledge_base_crud
from app.core.crud.knowledge.job import knowledge_job_crud
from app.core.crud.knowledge.managed import managed_knowledge_item_crud
from app.core.crud.profile.profile import profile_crud
from app.core.exceptions import BaseBusinessException, ResourceNotFoundException
from app.core.i18n import t
from app.core.knowledge.errors import (
    ManagedKnowledgeContainerConflictError,
    ManagedKnowledgeNotFoundError,
)
from app.core.knowledge.input_limits import validate_knowledge_content
from app.core.knowledge.managed import managed_knowledge_service, normalize_managed_knowledge_key
from app.core.knowledge.managed_container import get_or_create_managed_knowledge_base
from app.core.knowledge.results import ManagedKnowledgeMutationStatus
from app.core.utils.database_integrity import is_unique_constraint_violation
from app.models.knowledge_base import (
    KnowledgeBase,
    KnowledgeJob,
    KnowledgeJobOperation,
    KnowledgeJobStatus,
    ManagedKnowledgeActorType,
    ManagedKnowledgeItem,
    ManagedKnowledgeSourceType,
)
from app.providers.database import ensure_sqlite_outer_transaction
from app.providers.database.time import get_database_time

_ACTIVE_CHANGE_KEY_CONSTRAINT = "uq_knowledge_job_uid_active_change"


def _is_active_change_key_integrity_error(exc: IntegrityError) -> bool:
    """识别知识变更目标占用的唯一约束校验结果。"""
    return is_unique_constraint_violation(
        exc,
        constraint_names=(_ACTIVE_CHANGE_KEY_CONSTRAINT,),
        fallback_marker_groups=(("active_change_key",),),
    )


class KnowledgeJobError(BaseBusinessException):
    def __init__(self, message: str, code: int = 500, **kwargs: Any) -> None:
        """组装知识作业业务反馈与状态码。"""
        super().__init__(message=message, code=code, **kwargs)


class KnowledgeJobValidationError(KnowledgeJobError):
    def __init__(self, message: str, **kwargs: Any) -> None:
        """组装知识作业参数校验反馈。"""
        super().__init__(message=message, code=400, **kwargs)


class KnowledgeJobConflictError(KnowledgeJobError):
    def __init__(self, message: str, **kwargs: Any) -> None:
        """组装知识作业状态核对反馈。"""
        super().__init__(message=message, code=409, **kwargs)


class KnowledgeJobTargetBusyError(KnowledgeJobConflictError):
    pass


@dataclass(frozen=True, slots=True)
class KnowledgeJobSubmissionResult:
    status: ManagedKnowledgeMutationStatus
    item: ManagedKnowledgeItem | None
    job: KnowledgeJob | None
    created: bool


@dataclass(frozen=True, slots=True)
class ProfileKnowledgeJobSubmissionResult:
    knowledge_base: KnowledgeBase
    knowledge_base_created: bool
    status: ManagedKnowledgeMutationStatus
    item: ManagedKnowledgeItem | None
    job: KnowledgeJob | None
    created: bool


def _require_string(value: Any, *, field: str) -> str:
    """校验并规范化必填文本。"""
    if not isinstance(value, str) or not value.strip():
        raise KnowledgeJobValidationError(t(ERR_KNOWLEDGE_JOB_FIELD_REQUIRED, field=field))
    return value.strip()


def _positive_int(value: Any, *, field: str) -> int:
    """校验正整数业务参数。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise KnowledgeJobValidationError(t(ERR_KNOWLEDGE_JOB_FIELD_INVALID, field=field))
    return value


def _request_hash(operation: KnowledgeJobOperation, request: dict[str, Any]) -> str:
    """按操作与规范化请求内容计算去重校验值。"""
    try:
        canonical = json.dumps(
            {"operation": operation.value, **request},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise KnowledgeJobValidationError(t(ERR_KNOWLEDGE_JOB_FIELD_INVALID, field="request")) from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _key_digest(value: str) -> str:
    """计算规范化知识键标识。"""
    return hashlib.sha256(value.strip().encode("utf-8")).hexdigest()


def _active_key(knowledge_base_id: int, *, knowledge_id: int | None = None, knowledge_key: str | None = None) -> str:
    """按知识编号或知识键构造目标变更占用标识。"""
    if knowledge_id is not None:
        return f"managed:{knowledge_base_id}:id:{knowledge_id}"
    if knowledge_key is None:
        raise KnowledgeJobValidationError(t(ERR_KNOWLEDGE_JOB_FIELD_REQUIRED, field="knowledge_key"))
    return f"managed:{knowledge_base_id}:key:{_key_digest(knowledge_key)}"


def _safe_payload(*, content: str | None = None, knowledge_key: str | None = None) -> dict[str, Any]:
    """构造正文长度与内容、知识键校验值的作业摘要载荷。"""
    payload: dict[str, Any] = {}
    if content is not None:
        payload["content_length"] = len(content)
        payload["content_hash"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if knowledge_key is not None:
        payload["knowledge_key_hash"] = _key_digest(knowledge_key)
    return payload


class KnowledgeJobManager:
    async def _lock_sqlite_submission_scope(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
    ) -> None:
        """按 SQLite 事务要求锁定所属知识库提交范围。"""
        if db.get_bind().dialect.name != "sqlite":
            return
        locked_knowledge_base = await knowledge_base_crud.lock_owned_by_id(
            db,
            uid=uid,
            knowledge_base_id=knowledge_base_id,
        )
        if locked_knowledge_base is None:
            raise ManagedKnowledgeNotFoundError(ERR_MANAGED_KNOWLEDGE_BASE_NOT_FOUND)

    async def _get_managed_knowledge_base_for_profile(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
    ) -> KnowledgeBase:
        """锁定用户配置并读取其托管知识库。"""
        profile = await profile_crud.lock_for_runtime_use(
            db,
            profile_id=profile_id,
            uid=uid,
        )
        if profile is None:
            raise ResourceNotFoundException(ERR_PROFILE_NOT_FOUND)
        knowledge_base = await knowledge_base_crud.lock_managed_by_profile(
            db,
            uid=uid,
            profile_id=profile_id,
        )
        if knowledge_base is None or knowledge_base.id is None:
            raise ManagedKnowledgeNotFoundError(ERR_MANAGED_KNOWLEDGE_BASE_NOT_FOUND)
        return knowledge_base

    async def _submit_existing_managed_profile_mutation(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
        commit: bool,
        submitter: Callable[[KnowledgeBase], Awaitable[KnowledgeJobSubmissionResult]],
    ) -> ProfileKnowledgeJobSubmissionResult:
        """协调配置现有知识库的变更提交与结果刷新。"""
        uid = _require_string(uid, field="uid")
        profile_id = _positive_int(profile_id, field="profile_id")
        try:
            knowledge_base = await self._get_managed_knowledge_base_for_profile(
                db,
                uid=uid,
                profile_id=profile_id,
            )
            submission = await submitter(knowledge_base)
            if commit:
                await db.commit()
                await db.refresh(knowledge_base)
                if submission.job is not None:
                    await db.refresh(submission.job)
                if submission.item is not None:
                    await db.refresh(submission.item)
            else:
                await db.flush()
            return ProfileKnowledgeJobSubmissionResult(
                knowledge_base=knowledge_base,
                knowledge_base_created=False,
                status=submission.status,
                item=submission.item,
                job=submission.job,
                created=submission.created,
            )
        except Exception:
            if commit and db.in_transaction():
                await db.rollback()
            raise

    async def submit_create_for_profile(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
        knowledge_key: str,
        content: str,
        source_type: ManagedKnowledgeSourceType | str,
        actor: ManagedKnowledgeActorType | str,
        dedupe_key: str,
        source_reference: dict[str, Any] | None = None,
        llm_maintainable: bool | None = None,
        source_session_id: str | None = None,
        source_message_id: int | None = None,
        max_attempts: int = 3,
        commit: bool = True,
    ) -> ProfileKnowledgeJobSubmissionResult:
        """获取或创建配置托管知识库后提交知识创建，并协调容器并发复核。"""
        uid = _require_string(uid, field="uid")
        profile_id = _positive_int(profile_id, field="profile_id")

        async def submit_once() -> ProfileKnowledgeJobSubmissionResult:
            """在一次提交中复用或建立知识库、登记知识与作业并返回配置级结果。"""
            container = await get_or_create_managed_knowledge_base(
                db,
                uid=uid,
                profile_id=profile_id,
            )
            if container.knowledge_base.id is None:
                raise KnowledgeJobConflictError(t(ERR_KNOWLEDGE_JOB_TARGET_STATE_CONFLICT))
            submission = await self.submit_create(
                db,
                uid=uid,
                knowledge_base_id=container.knowledge_base.id,
                knowledge_key=knowledge_key,
                content=content,
                source_type=source_type,
                actor=actor,
                dedupe_key=dedupe_key,
                source_reference=source_reference,
                llm_maintainable=llm_maintainable,
                source_session_id=source_session_id,
                source_profile_id=profile_id,
                source_message_id=source_message_id,
                max_attempts=max_attempts,
                commit=False,
            )
            if commit:
                await db.commit()
                await db.refresh(container.knowledge_base)
                if submission.job is not None:
                    await db.refresh(submission.job)
                if submission.item is not None:
                    await db.refresh(submission.item)
            else:
                await db.flush()
            return ProfileKnowledgeJobSubmissionResult(
                knowledge_base=container.knowledge_base,
                knowledge_base_created=container.created,
                status=submission.status,
                item=submission.item,
                job=submission.job,
                created=submission.created,
            )

        attempts = 2 if commit else 1
        for attempt in range(attempts):
            try:
                return await submit_once()
            except ManagedKnowledgeContainerConflictError:
                if not commit or attempt + 1 >= attempts:
                    if commit and db.in_transaction():
                        await db.rollback()
                    raise
                if db.in_transaction():
                    await db.rollback()
            except Exception:
                if commit and db.in_transaction():
                    await db.rollback()
                raise
        raise KnowledgeJobConflictError(t(ERR_KNOWLEDGE_JOB_TARGET_STATE_CONFLICT))

    async def _create_job(
        self,
        db: AsyncSession,
        *,
        uid: str,
        operation: KnowledgeJobOperation,
        dedupe_key: str,
        request_hash: str,
        active_change_key: str,
        knowledge_base_id: int,
        knowledge_id: int | None,
        expected_version: int | None,
        payload: dict[str, Any],
        source_session_id: str | None,
        source_profile_id: int | None,
        source_message_id: int | None,
        max_attempts: int,
        parent_job_id: int | None = None,
    ) -> tuple[KnowledgeJob, bool]:
        """创建或复用请求一致的作业并维护目标占用。"""
        await self._lock_sqlite_submission_scope(
            db,
            uid=uid,
            knowledge_base_id=knowledge_base_id,
        )
        await ensure_sqlite_outer_transaction(db)
        available_at = await get_database_time(db)
        try:
            job, created = await knowledge_job_crud.create(
                db,
                uid=uid,
                operation=operation,
                dedupe_key=dedupe_key,
                request_hash=request_hash,
                active_change_key=active_change_key,
                knowledge_base_id=knowledge_base_id,
                knowledge_id=knowledge_id,
                expected_version=expected_version,
                payload=payload,
                source_session_id=source_session_id,
                source_profile_id=source_profile_id,
                source_message_id=source_message_id,
                max_attempts=max_attempts,
                parent_job_id=parent_job_id,
                available_at=available_at,
                commit=False,
            )
        except IntegrityError as exc:
            if _is_active_change_key_integrity_error(exc):
                raise KnowledgeJobTargetBusyError(t(ERR_KNOWLEDGE_JOB_ACTIVE_TARGET_BUSY)) from exc
            raise
        if not created and (job.operation != operation or job.request_hash != request_hash or job.knowledge_base_id != knowledge_base_id):
            raise KnowledgeJobValidationError(t(ERR_KNOWLEDGE_JOB_DEDUPE_CONFLICT))
        return job, created

    async def _existing_submission(
        self,
        db: AsyncSession,
        *,
        job: KnowledgeJob,
    ) -> KnowledgeJobSubmissionResult:
        """读取已有作业目标条目并组装复用提交结果。"""
        item = None
        if job.knowledge_id is not None:
            item = await managed_knowledge_item_crud.get_by_id(
                db,
                uid=job.uid,
                knowledge_base_id=job.knowledge_base_id,
                knowledge_id=job.knowledge_id,
            )
        return KnowledgeJobSubmissionResult(
            status=ManagedKnowledgeMutationStatus.UNCHANGED,
            item=item,
            job=job,
            created=False,
        )

    async def _bind_job(
        self,
        db: AsyncSession,
        *,
        job: KnowledgeJob,
        item: ManagedKnowledgeItem,
        source_job_id: bool,
        organization_lock_token: str | None = None,
    ) -> tuple[KnowledgeJob, ManagedKnowledgeItem]:
        """绑定作业目标版本与条目待发布关系，并按选项保存来源作业。"""
        if job.id is None or item.id is None:
            raise KnowledgeJobConflictError(t(ERR_KNOWLEDGE_JOB_TARGET_STATE_CONFLICT))
        targeted = await knowledge_job_crud.set_target(
            db,
            uid=job.uid,
            job_id=job.id,
            knowledge_id=item.id,
            expected_version=item.version,
            commit=False,
        )
        if targeted is None:
            raise KnowledgeJobConflictError(t(ERR_KNOWLEDGE_JOB_TARGET_STATE_CONFLICT))
        bound = await managed_knowledge_item_crud.bind_pending_job(
            db,
            uid=item.uid,
            knowledge_base_id=item.knowledge_base_id,
            knowledge_id=item.id,
            expected_version=item.version,
            job_id=job.id,
            source_job_id=job.id if source_job_id else None,
            organization_lock_token=organization_lock_token,
            commit=False,
        )
        if bound is None:
            raise KnowledgeJobConflictError(t(ERR_KNOWLEDGE_JOB_TARGET_STATE_CONFLICT))
        return targeted, bound

    @staticmethod
    def _needs_publication(item: ManagedKnowledgeItem | None) -> bool:
        """判断当前条目是否满足再次发布条件。"""
        return bool(item is not None and item.deleted_at is None and item.pending_job_id is None and not item.is_recallable and item.indexed_version < item.version)

    async def retry_failed_publication(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        knowledge_id: int,
        expected_version: int,
        failed_job_id: int,
        dedupe_key: str,
        source_profile_id: int | None = None,
        max_attempts: int = 3,
        commit: bool = True,
    ) -> KnowledgeJobSubmissionResult:
        """复核条目版本与原发布作业结果后创建发布重试并重新绑定。"""
        uid = _require_string(uid, field="uid")
        knowledge_base_id = _positive_int(knowledge_base_id, field="knowledge_base_id")
        knowledge_id = _positive_int(knowledge_id, field="knowledge_id")
        expected_version = _positive_int(expected_version, field="expected_version")
        failed_job_id = _positive_int(failed_job_id, field="failed_job_id")
        dedupe_key = _require_string(dedupe_key, field="dedupe_key")
        _positive_int(max_attempts, field="max_attempts")
        try:
            await self._lock_sqlite_submission_scope(
                db,
                uid=uid,
                knowledge_base_id=knowledge_base_id,
            )
            item = await managed_knowledge_item_crud.get_by_id(
                db,
                uid=uid,
                knowledge_base_id=knowledge_base_id,
                knowledge_id=knowledge_id,
            )
            failed_job = await knowledge_job_crud.get_by_id(db, uid=uid, job_id=failed_job_id)
            failed_job_targets_item = bool(failed_job is not None and failed_job.knowledge_id == knowledge_id and failed_job.expected_version == expected_version)
            legacy_failed_create_targets_item = bool(failed_job is not None and failed_job.operation == KnowledgeJobOperation.MANAGED_CREATE and failed_job.knowledge_id is None and failed_job.expected_version is None and item is not None and item.source_job_id == failed_job_id)
            if (
                item is None
                or item.deleted_at is not None
                or item.version != expected_version
                or item.is_recallable
                or item.indexed_version >= item.version
                or failed_job is None
                or failed_job.status != KnowledgeJobStatus.FAILED
                or failed_job.knowledge_base_id != knowledge_base_id
                or failed_job.operation not in {KnowledgeJobOperation.MANAGED_CREATE, KnowledgeJobOperation.MANAGED_UPDATE}
                or not (failed_job_targets_item or legacy_failed_create_targets_item)
            ):
                raise KnowledgeJobConflictError(t(ERR_KNOWLEDGE_JOB_TARGET_STATE_CONFLICT))

            operation = failed_job.operation
            request_hash = _request_hash(
                operation,
                {
                    "retry_of_job_id": failed_job_id,
                    "knowledge_base_id": knowledge_base_id,
                    "knowledge_id": knowledge_id,
                    "expected_version": expected_version,
                    "content_hash": item.content_hash,
                },
            )
            job, created = await self._create_job(
                db,
                uid=uid,
                operation=operation,
                dedupe_key=dedupe_key,
                request_hash=request_hash,
                active_change_key=_active_key(knowledge_base_id, knowledge_id=knowledge_id),
                knowledge_base_id=knowledge_base_id,
                knowledge_id=knowledge_id,
                expected_version=expected_version,
                payload=_safe_payload(content=item.content, knowledge_key=item.knowledge_key),
                source_session_id=None,
                source_profile_id=source_profile_id,
                source_message_id=None,
                max_attempts=max_attempts,
            )
            if not created:
                if commit:
                    await db.commit()
                current_item = await managed_knowledge_item_crud.get_by_id(
                    db,
                    uid=uid,
                    knowledge_base_id=knowledge_base_id,
                    knowledge_id=knowledge_id,
                )
                return KnowledgeJobSubmissionResult(ManagedKnowledgeMutationStatus.RETRY_SUBMITTED, current_item, job, False)

            rebound = await managed_knowledge_item_crud.bind_pending_job(
                db,
                uid=uid,
                knowledge_base_id=knowledge_base_id,
                knowledge_id=knowledge_id,
                expected_version=expected_version,
                job_id=job.id,
                commit=False,
            )
            if rebound is None:
                raise KnowledgeJobConflictError(t(ERR_KNOWLEDGE_JOB_TARGET_STATE_CONFLICT))
            if commit:
                await db.commit()
                await db.refresh(job)
                await db.refresh(rebound)
            return KnowledgeJobSubmissionResult(ManagedKnowledgeMutationStatus.RETRY_SUBMITTED, rebound, job, True)
        except Exception:
            if commit and db.in_transaction():
                await db.rollback()
            raise

    async def submit_create(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        knowledge_key: str,
        content: str,
        source_type: ManagedKnowledgeSourceType | str,
        actor: ManagedKnowledgeActorType | str,
        dedupe_key: str,
        source_reference: dict[str, Any] | None = None,
        llm_maintainable: bool | None = None,
        source_session_id: str | None = None,
        source_profile_id: int | None = None,
        source_message_id: int | None = None,
        max_attempts: int = 3,
        commit: bool = True,
    ) -> KnowledgeJobSubmissionResult:
        """在事务内创建知识与发布作业，复用已有请求或满足条件的条目并返回提交结果。"""
        uid = _require_string(uid, field="uid")
        knowledge_base_id = _positive_int(knowledge_base_id, field="knowledge_base_id")
        knowledge_key = normalize_managed_knowledge_key(_require_string(knowledge_key, field="knowledge_key"))
        dedupe_key = _require_string(dedupe_key, field="dedupe_key")
        _positive_int(max_attempts, field="max_attempts")
        validate_knowledge_content(content)
        operation = KnowledgeJobOperation.MANAGED_CREATE
        request_hash = _request_hash(
            operation,
            {
                "knowledge_base_id": knowledge_base_id,
                "knowledge_key": knowledge_key,
                "content": content,
                "source_type": str(source_type),
                "actor": str(actor),
                "source_reference": source_reference,
                "llm_maintainable": llm_maintainable,
            },
        )
        try:
            job, created = await self._create_job(
                db,
                uid=uid,
                operation=operation,
                dedupe_key=dedupe_key,
                request_hash=request_hash,
                active_change_key=_active_key(knowledge_base_id, knowledge_key=knowledge_key),
                knowledge_base_id=knowledge_base_id,
                knowledge_id=None,
                expected_version=None,
                payload=_safe_payload(content=content, knowledge_key=knowledge_key),
                source_session_id=source_session_id,
                source_profile_id=source_profile_id,
                source_message_id=source_message_id,
                max_attempts=max_attempts,
            )
            if not created:
                if commit:
                    await db.commit()
                return await self._existing_submission(db, job=job)
            mutation = await managed_knowledge_service.create(
                db,
                uid=uid,
                knowledge_base_id=knowledge_base_id,
                knowledge_key=knowledge_key,
                content=content,
                source_type=source_type,
                actor=actor,
                source_reference=source_reference,
                source_job_id=job.id,
                llm_maintainable=llm_maintainable,
                commit=False,
            )
            result_status = mutation.status
            if mutation.status == ManagedKnowledgeMutationStatus.CREATED and mutation.item is not None:
                job, item = await self._bind_job(db, job=job, item=mutation.item, source_job_id=True)
            elif mutation.status == ManagedKnowledgeMutationStatus.EXISTING_KEY and mutation.item is not None and mutation.item.content == content and self._needs_publication(mutation.item):
                job, item = await self._bind_job(db, job=job, item=mutation.item, source_job_id=False)
                result_status = ManagedKnowledgeMutationStatus.RETRY_SUBMITTED
            else:
                await knowledge_job_crud.delete_unstarted(db, uid=uid, job_id=job.id, commit=False)
                job = None
                item = mutation.item
            if commit:
                await db.commit()
                if job is not None:
                    await db.refresh(job)
                if item is not None:
                    await db.refresh(item)
            return KnowledgeJobSubmissionResult(
                status=result_status,
                item=item,
                job=job,
                created=job is not None,
            )
        except Exception:
            if commit and db.in_transaction():
                await db.rollback()
            raise

    async def submit_update(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        knowledge_id: int,
        expected_version: int,
        knowledge_key: str,
        content: str,
        source_type: ManagedKnowledgeSourceType | str,
        actor: ManagedKnowledgeActorType | str,
        dedupe_key: str,
        source_reference: dict[str, Any] | None = None,
        llm_maintainable: bool | None = None,
        source_session_id: str | None = None,
        source_profile_id: int | None = None,
        source_message_id: int | None = None,
        parent_job_id: int | None = None,
        organization_lock_token: str | None = None,
        max_attempts: int = 3,
        commit: bool = True,
    ) -> KnowledgeJobSubmissionResult:
        """在事务内更新知识版本并登记发布作业，协调已有请求及再次发布。"""
        uid = _require_string(uid, field="uid")
        knowledge_base_id = _positive_int(knowledge_base_id, field="knowledge_base_id")
        knowledge_id = _positive_int(knowledge_id, field="knowledge_id")
        expected_version = _positive_int(expected_version, field="expected_version")
        knowledge_key = normalize_managed_knowledge_key(_require_string(knowledge_key, field="knowledge_key"))
        dedupe_key = _require_string(dedupe_key, field="dedupe_key")
        _positive_int(max_attempts, field="max_attempts")
        validate_knowledge_content(content)
        operation = KnowledgeJobOperation.MANAGED_UPDATE
        request_hash = _request_hash(
            operation,
            {
                "knowledge_base_id": knowledge_base_id,
                "knowledge_id": knowledge_id,
                "expected_version": expected_version,
                "knowledge_key": knowledge_key,
                "content": content,
                "source_type": str(source_type),
                "actor": str(actor),
                "source_reference": source_reference,
                "llm_maintainable": llm_maintainable,
            },
        )
        try:
            job, created = await self._create_job(
                db,
                uid=uid,
                operation=operation,
                dedupe_key=dedupe_key,
                request_hash=request_hash,
                active_change_key=_active_key(knowledge_base_id, knowledge_id=knowledge_id),
                knowledge_base_id=knowledge_base_id,
                knowledge_id=knowledge_id,
                expected_version=expected_version,
                payload=_safe_payload(content=content, knowledge_key=knowledge_key),
                source_session_id=source_session_id,
                source_profile_id=source_profile_id,
                source_message_id=source_message_id,
                max_attempts=max_attempts,
                parent_job_id=parent_job_id,
            )
            if not created:
                if commit:
                    await db.commit()
                return await self._existing_submission(db, job=job)
            mutation = await managed_knowledge_service.update(
                db,
                uid=uid,
                knowledge_base_id=knowledge_base_id,
                knowledge_id=knowledge_id,
                expected_version=expected_version,
                knowledge_key=knowledge_key,
                content=content,
                source_type=source_type,
                actor=actor,
                source_reference=source_reference,
                source_job_id=job.id,
                organization_lock_token=organization_lock_token,
                llm_maintainable=llm_maintainable,
                commit=False,
            )
            result_status = mutation.status
            if mutation.status == ManagedKnowledgeMutationStatus.UPDATED and mutation.item is not None:
                job, item = await self._bind_job(
                    db,
                    job=job,
                    item=mutation.item,
                    source_job_id=True,
                    organization_lock_token=organization_lock_token,
                )
            elif mutation.item is not None and mutation.item.id == knowledge_id and self._needs_publication(mutation.item):
                job, item = await self._bind_job(
                    db,
                    job=job,
                    item=mutation.item,
                    source_job_id=False,
                    organization_lock_token=organization_lock_token,
                )
                result_status = ManagedKnowledgeMutationStatus.RETRY_SUBMITTED
            else:
                await knowledge_job_crud.delete_unstarted(db, uid=uid, job_id=job.id, commit=False)
                job = None
                item = mutation.item
            if commit:
                await db.commit()
                if job is not None:
                    await db.refresh(job)
                if item is not None:
                    await db.refresh(item)
            return KnowledgeJobSubmissionResult(result_status, item, job, job is not None)
        except Exception:
            if commit and db.in_transaction():
                await db.rollback()
            raise

    async def submit_update_for_profile(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
        knowledge_id: int,
        expected_version: int,
        content: str,
        source_type: ManagedKnowledgeSourceType | str,
        actor: ManagedKnowledgeActorType | str,
        dedupe_key: str,
        source_reference: dict[str, Any] | None = None,
        source_session_id: str | None = None,
        source_message_id: int | None = None,
        parent_job_id: int | None = None,
        organization_lock_token: str | None = None,
        max_attempts: int = 3,
        commit: bool = True,
    ) -> ProfileKnowledgeJobSubmissionResult:
        """按配置知识库提交指定条目的正文更新并保留知识键。"""

        async def submitter(knowledge_base: KnowledgeBase) -> KnowledgeJobSubmissionResult:
            """读取当前知识键并提交配置范围的知识更新。"""
            item = await managed_knowledge_item_crud.get_by_id(
                db,
                uid=uid,
                knowledge_base_id=knowledge_base.id,
                knowledge_id=knowledge_id,
            )
            if item is None:
                raise ManagedKnowledgeNotFoundError()
            return await self.submit_update(
                db,
                uid=uid,
                knowledge_base_id=knowledge_base.id,
                knowledge_id=knowledge_id,
                expected_version=expected_version,
                knowledge_key=item.knowledge_key,
                content=content,
                source_type=source_type,
                actor=actor,
                dedupe_key=dedupe_key,
                source_reference=source_reference,
                source_session_id=source_session_id,
                source_profile_id=profile_id,
                source_message_id=source_message_id,
                parent_job_id=parent_job_id,
                organization_lock_token=organization_lock_token,
                max_attempts=max_attempts,
                commit=False,
            )

        return await self._submit_existing_managed_profile_mutation(
            db,
            uid=uid,
            profile_id=profile_id,
            commit=commit,
            submitter=submitter,
        )

    async def submit_delete(
        self,
        db: AsyncSession,
        *,
        uid: str,
        knowledge_base_id: int,
        knowledge_id: int,
        expected_version: int,
        source_type: ManagedKnowledgeSourceType | str,
        actor: ManagedKnowledgeActorType | str,
        dedupe_key: str,
        source_reference: dict[str, Any] | None = None,
        source_session_id: str | None = None,
        source_profile_id: int | None = None,
        source_message_id: int | None = None,
        parent_job_id: int | None = None,
        organization_lock_token: str | None = None,
        max_attempts: int = 3,
        commit: bool = True,
    ) -> KnowledgeJobSubmissionResult:
        """在事务内标记知识删除并登记清理作业，协调已有请求及清理重试。"""
        uid = _require_string(uid, field="uid")
        knowledge_base_id = _positive_int(knowledge_base_id, field="knowledge_base_id")
        knowledge_id = _positive_int(knowledge_id, field="knowledge_id")
        expected_version = _positive_int(expected_version, field="expected_version")
        dedupe_key = _require_string(dedupe_key, field="dedupe_key")
        _positive_int(max_attempts, field="max_attempts")
        operation = KnowledgeJobOperation.MANAGED_DELETE_CLEANUP
        request_hash = _request_hash(
            operation,
            {
                "knowledge_base_id": knowledge_base_id,
                "knowledge_id": knowledge_id,
                "expected_version": expected_version,
                "source_type": str(source_type),
                "actor": str(actor),
                "source_reference": source_reference,
            },
        )
        try:
            job, created = await self._create_job(
                db,
                uid=uid,
                operation=operation,
                dedupe_key=dedupe_key,
                request_hash=request_hash,
                active_change_key=_active_key(knowledge_base_id, knowledge_id=knowledge_id),
                knowledge_base_id=knowledge_base_id,
                knowledge_id=knowledge_id,
                expected_version=expected_version,
                payload={},
                source_session_id=source_session_id,
                source_profile_id=source_profile_id,
                source_message_id=source_message_id,
                max_attempts=max_attempts,
                parent_job_id=parent_job_id,
            )
            if not created:
                if commit:
                    await db.commit()
                return await self._existing_submission(db, job=job)
            mutation = await managed_knowledge_service.delete(
                db,
                uid=uid,
                knowledge_base_id=knowledge_base_id,
                knowledge_id=knowledge_id,
                expected_version=expected_version,
                source_type=source_type,
                actor=actor,
                source_reference=source_reference,
                source_job_id=job.id,
                organization_lock_token=organization_lock_token,
                commit=False,
            )
            result_status = mutation.status
            if mutation.item is not None and (mutation.status == ManagedKnowledgeMutationStatus.DELETED or (mutation.item.deleted_at is not None and mutation.item.pending_job_id is None)):
                job, item = await self._bind_job(
                    db,
                    job=job,
                    item=mutation.item,
                    source_job_id=mutation.status == ManagedKnowledgeMutationStatus.DELETED,
                    organization_lock_token=organization_lock_token,
                )
                if mutation.status != ManagedKnowledgeMutationStatus.DELETED:
                    result_status = ManagedKnowledgeMutationStatus.RETRY_SUBMITTED
            else:
                await knowledge_job_crud.delete_unstarted(db, uid=uid, job_id=job.id, commit=False)
                job = None
                item = mutation.item
            if commit:
                await db.commit()
                if job is not None:
                    await db.refresh(job)
                if item is not None:
                    await db.refresh(item)
            return KnowledgeJobSubmissionResult(result_status, item, job, job is not None)
        except Exception:
            if commit and db.in_transaction():
                await db.rollback()
            raise

    async def submit_delete_for_profile(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
        knowledge_id: int,
        expected_version: int,
        source_type: ManagedKnowledgeSourceType | str,
        actor: ManagedKnowledgeActorType | str,
        dedupe_key: str,
        source_reference: dict[str, Any] | None = None,
        source_session_id: str | None = None,
        source_message_id: int | None = None,
        parent_job_id: int | None = None,
        organization_lock_token: str | None = None,
        max_attempts: int = 3,
        commit: bool = True,
    ) -> ProfileKnowledgeJobSubmissionResult:
        """按配置托管知识库提交指定条目的删除清理。"""

        async def submitter(knowledge_base: KnowledgeBase) -> KnowledgeJobSubmissionResult:
            """提交所属知识库的删除并传递来源与整理持有信息。"""
            return await self.submit_delete(
                db,
                uid=uid,
                knowledge_base_id=knowledge_base.id,
                knowledge_id=knowledge_id,
                expected_version=expected_version,
                source_type=source_type,
                actor=actor,
                dedupe_key=dedupe_key,
                source_reference=source_reference,
                source_session_id=source_session_id,
                source_profile_id=profile_id,
                source_message_id=source_message_id,
                parent_job_id=parent_job_id,
                organization_lock_token=organization_lock_token,
                max_attempts=max_attempts,
                commit=False,
            )

        return await self._submit_existing_managed_profile_mutation(
            db,
            uid=uid,
            profile_id=profile_id,
            commit=commit,
            submitter=submitter,
        )


knowledge_job_manager = KnowledgeJobManager()


__all__ = [
    "KnowledgeJobConflictError",
    "KnowledgeJobError",
    "KnowledgeJobManager",
    "KnowledgeJobSubmissionResult",
    "ProfileKnowledgeJobSubmissionResult",
    "KnowledgeJobTargetBusyError",
    "KnowledgeJobValidationError",
    "knowledge_job_manager",
]
