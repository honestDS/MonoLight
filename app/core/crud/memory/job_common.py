"""
提供记忆作业通知、输入校验和待领取查询的公共规则，并定义恢复统计、结束登记和停止请求的数据结构。
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import (
    ERR_MEMORY_JOB_FIELD_REQUIRED,
    ERR_MEMORY_JOB_OWNER_MISMATCH,
    ERR_VALUE_MUST_BE_NON_NEGATIVE,
    ERR_VALUE_MUST_BE_POSITIVE,
)
from app.core.i18n import t
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.models.memory import (
    LongTermMemoryMutationJob,
    LongTermMemoryMutationOperation,
    LongTermMemoryMutationStatus,
)

__all__ = [
    "MemoryJobRecoveryResult",
    "MemoryJobRecoveryTerminal",
    "MemoryJobCancelResult",
]


def _notify_memory_job(db: AsyncSession, *, uid: str, job_id: int) -> None:
    # 为记忆作业安排事务提交后的通知。
    notify_after_commit(
        db,
        NotificationTopic.MEMORY_JOB,
        resource_type="memory_job",
        resource_id=job_id,
        uid=uid,
    )


def _input_data(obj_in: Any) -> dict[str, Any]:
    # 将输入模型或字典转换为字段更新数据
    if obj_in is None:
        return {}
    if isinstance(obj_in, dict):
        return dict(obj_in)
    return obj_in.model_dump(exclude_unset=True)


def _resolve_owner(owner: str | None, worker_id: str | None) -> str:
    # 统一领取者与工作进程标识并校验两者匹配
    if owner is None:
        owner = worker_id
    elif worker_id is not None and worker_id != owner:
        raise ValueError(t(ERR_MEMORY_JOB_OWNER_MISMATCH))
    if owner is None:
        raise TypeError(t(ERR_MEMORY_JOB_FIELD_REQUIRED, field="owner"))
    if not owner:
        raise ValueError(t(ERR_MEMORY_JOB_FIELD_REQUIRED, field="owner"))
    return owner


def _validate_duration(value: int, *, field: str, minimum: int = 0) -> int:
    # 校验作业等待或执行占用时长的下界
    if value < minimum:
        error = ERR_VALUE_MUST_BE_POSITIVE if minimum >= 1 else ERR_VALUE_MUST_BE_NON_NEGATIVE
        raise ValueError(t(error, field=field))
    return value


def _nullable_equal(column: Any, value: Any) -> Any:
    # 构建可空字段与给定值的相等比较条件
    return column.is_(None) if value is None else column == value


def _claimable_statement(
    *,
    uid: str | None,
    operations: list[LongTermMemoryMutationOperation],
    now: datetime,
    limit: int,
):
    # 按用户操作和可用时间筛选待领取作业，并按时间与编号排序
    conditions: list[Any] = [
        LongTermMemoryMutationJob.status.in_(
            [
                LongTermMemoryMutationStatus.PENDING,
                LongTermMemoryMutationStatus.RETRY,
            ]
        ),
        LongTermMemoryMutationJob.available_at <= now,
        LongTermMemoryMutationJob.cancel_requested_at.is_(None),
        LongTermMemoryMutationJob.operation.in_(operations),
    ]
    if uid is not None:
        conditions.insert(0, LongTermMemoryMutationJob.uid == uid)
    return select(LongTermMemoryMutationJob).where(*conditions).order_by(LongTermMemoryMutationJob.available_at.asc(), LongTermMemoryMutationJob.id.asc()).limit(limit)


@dataclass(frozen=True, slots=True)
class MemoryJobRecoveryResult:
    retried: int = 0
    failed: int = 0
    cancelled: int = 0
    terminal_jobs: tuple["MemoryJobRecoveryTerminal", ...] = ()

    @property
    def recovered(self) -> int:
        # 汇总重新调度与完成收尾的作业数量
        return self.retried + self.failed + self.cancelled


@dataclass(frozen=True, slots=True)
class MemoryJobRecoveryTerminal:
    job: LongTermMemoryMutationJob
    status: LongTermMemoryMutationStatus
    error: str | None = None


@dataclass(frozen=True, slots=True)
class MemoryJobCancelResult:
    job: LongTermMemoryMutationJob | None
    accepted: bool
    changed: bool
    error: str | None = None
