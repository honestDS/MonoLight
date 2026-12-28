"""
汇总用户有效记忆、待创建作业占用以及正文超量记录，为记忆容量判断提供依据。
"""

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import MEMORY_CONTENT_MAX_TOKENS
from app.core.crud.memory.job import memory_job_crud
from app.core.crud.memory.store import memory_record_crud


@dataclass(frozen=True, slots=True)
class MemoryCapacitySnapshot:
    active_count: int
    pending_create_count: int
    oversized_count: int
    max_active_records: int

    @property
    def occupied_count(self) -> int:
        """返回用户有效记忆与待创建作业共同占用的容量数量。"""
        return self.active_count + self.pending_create_count

    @property
    def is_over_limit(self) -> bool:
        """判断用户有效记忆数量或正文大小是否超出容量限制。"""
        return self.active_count > self.max_active_records or self.oversized_count > 0


async def load_memory_capacity_snapshot(
    db: AsyncSession,
    uid: str,
    max_active_records: int,
) -> MemoryCapacitySnapshot:
    """读取用户有效记忆、待创建作业和正文超量记录数量，形成容量快照。"""
    active_count = await memory_record_crud.count_active(db, uid=uid)
    pending_create_count = await memory_job_crud.count_pending_create(db, uid=uid)
    oversized_count = await memory_record_crud.count_active_oversized(
        db,
        uid=uid,
        max_tokens=MEMORY_CONTENT_MAX_TOKENS,
    )
    return MemoryCapacitySnapshot(
        active_count=active_count,
        pending_create_count=pending_create_count,
        oversized_count=oversized_count,
        max_active_records=max_active_records,
    )
