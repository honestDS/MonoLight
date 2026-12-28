"""
按作业类型调度记忆处理器，复核领取身份与取消状态，并统一执行结果和调用提示契约。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_MEMORY_JOB_CANCELLATION_REQUESTED,
    ERR_MEMORY_JOB_FIELD_INVALID,
    ERR_MEMORY_JOB_FIELD_REQUIRED,
    ERR_MEMORY_JOB_HANDLER_RESULT_INVALID,
    ERR_MEMORY_JOB_HANDLER_UNAVAILABLE,
    ERR_MEMORY_JOB_LEASE_UNAVAILABLE,
    ERR_MEMORY_JOB_OPERATION_INVALID,
)
from app.core.crud.memory.job import memory_job_crud
from app.core.i18n import t
from app.models.memory import (
    LongTermMemoryMutationJob,
    LongTermMemoryMutationOperation,
    LongTermMemoryMutationStatus,
)
from app.providers.database import AsyncSessionLocal

type SessionFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]


class MemoryJobExecutionError(RuntimeError):
    def __init__(self, safe_message: str, result: dict[str, Any] | None = None) -> None:
        """校验并保存可公开执行提示及结构化结果。"""
        if not isinstance(safe_message, str):
            raise TypeError(t(ERR_MEMORY_JOB_FIELD_INVALID, field="safe_message"))
        if result is not None and not isinstance(result, dict):
            raise TypeError(t(ERR_MEMORY_JOB_FIELD_INVALID, field="result"))
        super().__init__(safe_message)
        self.safe_message = safe_message
        self.result = result


class MemoryJobRetryableError(MemoryJobExecutionError):
    pass


class MemoryJobDeterministicError(MemoryJobExecutionError):
    pass


class MemoryJobCancelledError(MemoryJobExecutionError):
    pass


class MemoryJobLeaseLostError(MemoryJobRetryableError):
    pass


class MemoryJobOperationUnavailableError(MemoryJobDeterministicError):
    pass


@dataclass(frozen=True, slots=True)
class MemoryJobExecutionContext:
    job: LongTermMemoryMutationJob
    worker_id: str
    session_factory: SessionFactory = AsyncSessionLocal

    async def checkpoint(self) -> LongTermMemoryMutationJob:
        """按工作身份复核当前有效领取和作业取消请求，返回作业快照。"""
        if self.job.id is None or not self.job.uid or not self.worker_id:
            raise MemoryJobLeaseLostError(t(ERR_MEMORY_JOB_LEASE_UNAVAILABLE))

        async with self.session_factory() as db:
            current_job = await memory_job_crud.get_active_claim(
                db,
                uid=self.job.uid,
                job_id=self.job.id,
                worker_id=self.worker_id,
            )

        if current_job is None:
            raise MemoryJobLeaseLostError(t(ERR_MEMORY_JOB_LEASE_UNAVAILABLE))

        try:
            operation = LongTermMemoryMutationOperation(current_job.operation)
        except (TypeError, ValueError) as exc:
            raise MemoryJobDeterministicError(t(ERR_MEMORY_JOB_OPERATION_INVALID)) from exc
        if current_job.cancel_requested_at is not None and operation != LongTermMemoryMutationOperation.DELETE_CLEANUP:
            raise MemoryJobCancelledError(t(ERR_MEMORY_JOB_CANCELLATION_REQUESTED))
        return current_job


@dataclass(frozen=True, slots=True)
class MemoryJobExecutionResult:
    result: dict[str, Any]
    finalized: bool = False


type Handler = Callable[[MemoryJobExecutionContext], Awaitable[dict[str, Any] | None | MemoryJobExecutionResult]]


class MemoryJobExecutor:
    __slots__ = ("_handlers", "_session_factory")

    def __init__(
        self,
        handlers: Mapping[LongTermMemoryMutationOperation | str, Handler] | None = None,
        session_factory: SessionFactory = AsyncSessionLocal,
    ) -> None:
        """校验并冻结操作处理器映射及数据库会话工厂。"""
        normalized: dict[LongTermMemoryMutationOperation, Handler] = {}
        if handlers is not None:
            for raw_operation, handler in handlers.items():
                try:
                    operation = LongTermMemoryMutationOperation(raw_operation)
                except (TypeError, ValueError) as exc:
                    raise ValueError(t(ERR_MEMORY_JOB_OPERATION_INVALID)) from exc
                if not callable(handler):
                    raise TypeError(t(ERR_MEMORY_JOB_FIELD_INVALID, field="handler"))
                normalized[operation] = handler
        self._handlers = MappingProxyType(normalized)
        self._session_factory = session_factory

    @property
    def handlers(self) -> Mapping[LongTermMemoryMutationOperation, Handler]:
        """返回只读操作处理器映射。"""
        return self._handlers

    @property
    def enabled_operations(self) -> frozenset[LongTermMemoryMutationOperation]:
        """返回当前执行器支持的作业类型。"""
        return frozenset(self._handlers)

    async def execute_claimed(self, job: LongTermMemoryMutationJob, worker_id: str) -> MemoryJobExecutionResult:
        """校验领取身份并调用对应处理器，复核执行资格或已保存完成状态后返回统一结果。"""
        if job.id is None:
            raise MemoryJobDeterministicError(t(ERR_MEMORY_JOB_FIELD_REQUIRED, field="id"))
        if not isinstance(job.uid, str):
            raise MemoryJobDeterministicError(t(ERR_MEMORY_JOB_FIELD_INVALID, field="uid"))
        if not job.uid:
            raise MemoryJobDeterministicError(t(ERR_MEMORY_JOB_FIELD_REQUIRED, field="uid"))
        if not isinstance(worker_id, str):
            raise MemoryJobDeterministicError(t(ERR_MEMORY_JOB_FIELD_INVALID, field="worker_id"))
        if not worker_id:
            raise MemoryJobDeterministicError(t(ERR_MEMORY_JOB_FIELD_REQUIRED, field="worker_id"))
        if job.locked_by != worker_id:
            raise MemoryJobLeaseLostError(t(ERR_MEMORY_JOB_LEASE_UNAVAILABLE))

        try:
            operation = LongTermMemoryMutationOperation(job.operation)
        except (TypeError, ValueError) as exc:
            raise MemoryJobDeterministicError(t(ERR_MEMORY_JOB_OPERATION_INVALID)) from exc

        handler = self._handlers.get(operation)
        if handler is None:
            raise MemoryJobOperationUnavailableError(t(ERR_MEMORY_JOB_HANDLER_UNAVAILABLE))

        context = MemoryJobExecutionContext(
            job=job,
            worker_id=worker_id,
            session_factory=self._session_factory,
        )
        await context.checkpoint()
        result = await handler(context)
        if isinstance(result, MemoryJobExecutionResult):
            if result.finalized:
                if not isinstance(result.result, dict):
                    raise MemoryJobDeterministicError(t(ERR_MEMORY_JOB_HANDLER_RESULT_INVALID))
                async with self._session_factory() as db:
                    finalized_job = await memory_job_crud.get_by_id(
                        db,
                        uid=job.uid,
                        job_id=job.id,
                    )
                if finalized_job is None or finalized_job.status != LongTermMemoryMutationStatus.SUCCEEDED or finalized_job.active_mutation_key is not None or finalized_job.locked_by is not None or finalized_job.lock_until is not None:
                    raise MemoryJobDeterministicError(t(ERR_MEMORY_JOB_HANDLER_RESULT_INVALID))
                return result
            await context.checkpoint()
            if not isinstance(result.result, dict):
                raise MemoryJobDeterministicError(t(ERR_MEMORY_JOB_HANDLER_RESULT_INVALID))
            return result

        await context.checkpoint()
        if result is None:
            return MemoryJobExecutionResult(result={})
        if not isinstance(result, dict):
            raise MemoryJobDeterministicError(t(ERR_MEMORY_JOB_HANDLER_RESULT_INVALID))
        return MemoryJobExecutionResult(result=result)


memory_job_executor = MemoryJobExecutor()


__all__ = [
    "Handler",
    "MemoryJobCancelledError",
    "MemoryJobDeterministicError",
    "MemoryJobExecutionContext",
    "MemoryJobExecutionError",
    "MemoryJobExecutionResult",
    "MemoryJobExecutor",
    "MemoryJobLeaseLostError",
    "MemoryJobOperationUnavailableError",
    "MemoryJobRetryableError",
    "SessionFactory",
    "memory_job_executor",
]
