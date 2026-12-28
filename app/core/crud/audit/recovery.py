"""
提供审计确认有效期处理、启动状态恢复及历史记录清理的数据访问，维护关联占用、执行与结果版本记录。
"""

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import and_, delete, exists, or_, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.utils.time import get_local_time
from app.models.audit import (
    AUDIT_TERMINAL_STATUSES,
    AuditConfirmationClaim,
    AuditExecutionRecord,
    AuditExecutionStatus,
    AuditFailureType,
    AuditRecord,
    AuditRecordStatus,
    AuditToolDetail,
    AuditToolResultVersion,
)

__all__ = [
    "AuditHistoryCleanupRecord",
    "CRUDAuditRecovery",
]


@dataclass(frozen=True, slots=True)
class AuditHistoryCleanupRecord:
    id: int
    uid: str
    status: AuditRecordStatus
    context_file_path: str | None
    created_at: datetime
    completed_at: datetime | None


_AUDIT_HISTORY_CLEANUP_COLUMNS = (
    AuditRecord.id,
    AuditRecord.uid,
    AuditRecord.status,
    AuditRecord.context_file_path,
    AuditRecord.created_at,
    AuditRecord.completed_at,
)


class CRUDAuditRecovery:
    async def cancel_unexecuted(
        self,
        db: AsyncSession,
        *,
        audit_record_id: int,
        uid: str,
        session_id: str,
        error_reason: str,
        commit: bool = True,
    ) -> bool:
        # 根据工具执行进度结束指定轮次并回收确认占用。
        now = get_local_time()
        result = await db.execute(
            update(AuditRecord)
            .where(
                AuditRecord.id == audit_record_id,
                AuditRecord.uid == uid,
                AuditRecord.session_id == session_id,
                or_(
                    AuditRecord.status.in_(
                        [
                            AuditRecordStatus.PREPARING,
                            AuditRecordStatus.PASSED,
                            AuditRecordStatus.PENDING,
                        ]
                    ),
                    and_(
                        AuditRecord.status == AuditRecordStatus.EXECUTING,
                        ~exists(
                            select(AuditExecutionRecord.id).where(
                                AuditExecutionRecord.audit_record_id == AuditRecord.id,
                            )
                        ),
                    ),
                ),
            )
            .values(
                status=AuditRecordStatus.CANCELLED,
                execution_claim_token=None,
                completed_at=now,
                updated_at=now,
                error_reason=error_reason,
            )
            .execution_options(synchronize_session=False)
        )
        if (result.rowcount or 0) <= 0:
            return False

        await db.execute(delete(AuditConfirmationClaim).where(AuditConfirmationClaim.audit_record_id == audit_record_id))
        if commit:
            await db.commit()
        return True

    async def cancel_unexecuted_by_session(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        error_reason: str,
        commit: bool = True,
    ) -> list[int]:
        # 逐项核对会话轮次执行进度，结束适用轮次并返回编号。
        result = await db.execute(
            select(AuditRecord.id)
            .where(
                AuditRecord.uid == uid,
                AuditRecord.session_id == session_id,
                AuditRecord.status.in_(
                    [
                        AuditRecordStatus.PREPARING,
                        AuditRecordStatus.PASSED,
                        AuditRecordStatus.PENDING,
                        AuditRecordStatus.EXECUTING,
                    ]
                ),
            )
            .with_for_update()
            .order_by(AuditRecord.id)
        )
        audit_record_ids = list(result.scalars().all())
        cancelled_ids: list[int] = []
        for audit_record_id in audit_record_ids:
            if await self.cancel_unexecuted(
                db,
                audit_record_id=audit_record_id,
                uid=uid,
                session_id=session_id,
                error_reason=error_reason,
                commit=False,
            ):
                cancelled_ids.append(audit_record_id)
        if commit:
            await db.commit()
        return cancelled_ids

    async def mark_running_executions_unknown_except(
        self,
        db: AsyncSession,
        *,
        audit_record_id: int,
        claim_token: str,
        excluded_execution_record_ids: set[int],
        error_reason: str,
    ) -> int:
        # 依据执行凭证和保留编号，为其余活动执行登记结果核实状态并提交。
        conditions = [
            AuditExecutionRecord.audit_record_id == audit_record_id,
            AuditExecutionRecord.claim_token == claim_token,
            AuditExecutionRecord.status == AuditExecutionStatus.RUNNING,
        ]
        if excluded_execution_record_ids:
            conditions.append(AuditExecutionRecord.id.not_in(excluded_execution_record_ids))
        result = await db.execute(
            update(AuditExecutionRecord)
            .where(*conditions)
            .values(
                status=AuditExecutionStatus.EXECUTION_UNKNOWN,
                error=error_reason,
                finished_at=get_local_time(),
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount or 0

    async def expire_pending_confirmations(self, db: AsyncSession) -> int:
        # 完成到达确认截止时间的请求状态登记与占用回收，返回数量。
        now = get_local_time()
        result = await db.execute(
            update(AuditRecord)
            .where(
                AuditRecord.status == AuditRecordStatus.PENDING,
                AuditRecord.expires_at.is_not(None),
                AuditRecord.expires_at <= now,
            )
            .values(
                status=AuditRecordStatus.EXPIRED,
                error_reason="待确认审计已过期",
                completed_at=now,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        expired_record_ids = select(AuditRecord.id).where(AuditRecord.status == AuditRecordStatus.EXPIRED)
        await db.execute(delete(AuditConfirmationClaim).where(AuditConfirmationClaim.audit_record_id.in_(expired_record_ids)))
        await db.commit()
        return result.rowcount or 0

    async def expire_confirmation_by_session(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
    ) -> int:
        # 按用户会话处理确认截止时间和占用回收，返回数量。
        now = get_local_time()
        # 先物化 ID，以规避 MySQL 同表删除限制并保持 SQLite、MySQL 一致逻辑。
        claim_record_ids_result = await db.execute(
            select(AuditConfirmationClaim.audit_record_id).where(
                AuditConfirmationClaim.uid == uid,
                AuditConfirmationClaim.session_id == session_id,
            )
        )
        claim_record_ids = list(claim_record_ids_result.scalars().all())
        if not claim_record_ids:
            return 0
        result = await db.execute(
            update(AuditRecord)
            .where(
                AuditRecord.id.in_(claim_record_ids),
                AuditRecord.status == AuditRecordStatus.PENDING,
                AuditRecord.expires_at.is_not(None),
                AuditRecord.expires_at <= now,
            )
            .values(
                status=AuditRecordStatus.EXPIRED,
                error_reason="待确认审计已过期",
                completed_at=now,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        expired_record_ids_result = await db.execute(
            select(AuditRecord.id).where(
                AuditRecord.id.in_(claim_record_ids),
                AuditRecord.status == AuditRecordStatus.EXPIRED,
            )
        )
        expired_record_ids = list(expired_record_ids_result.scalars().all())
        if expired_record_ids:
            await db.execute(delete(AuditConfirmationClaim).where(AuditConfirmationClaim.audit_record_id.in_(expired_record_ids)))
        await db.commit()
        return result.rowcount or 0

    async def recover_interrupted(self, db: AsyncSession) -> tuple[int, int]:
        # 启动恢复时收尾活动执行与轮次，登记结果核实状态并返回审计和工具记录处理数。
        now = get_local_time()
        execution_result = await db.execute(
            update(AuditExecutionRecord)
            .where(AuditExecutionRecord.status == AuditExecutionStatus.RUNNING)
            .values(
                status=AuditExecutionStatus.EXECUTION_UNKNOWN,
                error="服务在工具执行期间中断，结果未知",
                finished_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        record_result = await db.execute(
            update(AuditRecord)
            .where(AuditRecord.status == AuditRecordStatus.EXECUTING)
            .values(
                status=AuditRecordStatus.EXECUTION_UNKNOWN,
                error_reason="服务在工具执行期间中断，禁止自动重试",
                execution_claim_token=None,
                completed_at=now,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return record_result.rowcount or 0, execution_result.rowcount or 0

    async def recover_preparing(self, db: AsyncSession) -> int:
        # 启动时为审计准备记录补齐保存诊断及完成信息，返回数量。
        now = get_local_time()
        result = await db.execute(
            update(AuditRecord)
            .where(AuditRecord.status == AuditRecordStatus.PREPARING)
            .values(
                status=AuditRecordStatus.AUDIT_FAILED,
                failure_type=AuditFailureType.AUDIT_PERSISTENCE_FAILED,
                error_reason="服务启动时发现未完成的审计保存记录",
                completed_at=now,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount or 0

    async def list_history_cleanup_records(
        self,
        db: AsyncSession,
        *,
        completed_before: datetime,
    ) -> list[AuditHistoryCleanupRecord]:
        # 读取审计文件关联、准备中及达到清理时间的历史记录快照。
        result = await db.execute(
            select(*_AUDIT_HISTORY_CLEANUP_COLUMNS).where(
                or_(
                    AuditRecord.context_file_path.is_not(None),
                    AuditRecord.status == AuditRecordStatus.PREPARING,
                    and_(
                        AuditRecord.context_file_path.is_(None),
                        AuditRecord.status.in_(AUDIT_TERMINAL_STATUSES),
                        AuditRecord.completed_at.is_not(None),
                        AuditRecord.completed_at < completed_before,
                    ),
                )
            )
        )
        return [
            AuditHistoryCleanupRecord(
                id=record_id,
                uid=uid,
                status=status,
                context_file_path=context_file_path,
                created_at=created_at,
                completed_at=completed_at,
            )
            for record_id, uid, status, context_file_path, created_at, completed_at in result.all()
        ]

    async def lock_unchanged_history_records(
        self,
        db: AsyncSession,
        *,
        records: list[AuditHistoryCleanupRecord],
    ) -> set[int]:
        # 为待清理记录加更新锁，核对内容与快照一致并返回适用编号。
        if not records:
            return set()

        result = await db.execute(
            select(*_AUDIT_HISTORY_CLEANUP_COLUMNS)
            .where(
                AuditRecord.id.in_({record.id for record in records}),
                AuditRecord.status.in_(AUDIT_TERMINAL_STATUSES),
            )
            .with_for_update()
        )
        current_records = {
            record_id: AuditHistoryCleanupRecord(
                id=record_id,
                uid=uid,
                status=status,
                context_file_path=context_file_path,
                created_at=created_at,
                completed_at=completed_at,
            )
            for record_id, uid, status, context_file_path, created_at, completed_at in result.all()
        }
        return {record.id for record in records if current_records.get(record.id) == record}

    async def delete_by_uid(self, db: AsyncSession, *, uid: str) -> int:
        # 清理用户审计记录及工具结果版本，暂存处理并返回审计数量。
        await db.execute(delete(AuditToolResultVersion).where(AuditToolResultVersion.uid == uid))
        result = await db.execute(delete(AuditRecord).where(AuditRecord.uid == uid))
        await db.flush()
        return result.rowcount or 0

    async def delete_records(self, db: AsyncSession, *, audit_record_ids: set[int]) -> int:
        # 按编号清理结果版本、确认占用、执行明细和轮次记录，事务由调用方提交。
        if not audit_record_ids:
            return 0
        await db.execute(delete(AuditToolResultVersion).where(AuditToolResultVersion.audit_record_id.in_(audit_record_ids)))
        await db.execute(delete(AuditConfirmationClaim).where(AuditConfirmationClaim.audit_record_id.in_(audit_record_ids)))
        await db.execute(delete(AuditExecutionRecord).where(AuditExecutionRecord.audit_record_id.in_(audit_record_ids)))
        await db.execute(delete(AuditToolDetail).where(AuditToolDetail.audit_record_id.in_(audit_record_ids)))
        result = await db.execute(delete(AuditRecord).where(AuditRecord.id.in_(audit_record_ids)))
        return result.rowcount or 0
