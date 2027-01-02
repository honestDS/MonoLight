"""
负责后台进程角色运行租约的数据访问，通过数据库时间领取、续期与释放。
角色运行由工作进程层承接。
"""

from sqlalchemy import delete, or_, update
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.crud.base import CRUDBase
from app.models.worker_lease import WorkerLease
from app.providers.database.client import ensure_sqlite_outer_transaction
from app.providers.database.time import get_database_timestamp


class CRUDWorkerLease(CRUDBase[WorkerLease, WorkerLease, WorkerLease]):
    async def get_by_name(
        self,
        db: AsyncSession,
        worker_name: str,
    ) -> WorkerLease | None:
        # 按角色名称读取运行租约。
        result = await db.execute(select(WorkerLease).where(WorkerLease.worker_name == worker_name))
        return result.scalars().first()

    async def acquire(
        self,
        db: AsyncSession,
        *,
        worker_name: str,
        owner_id: str,
        lease_seconds: int,
    ) -> bool:
        # 以持有者身份或到期条件更新租约，按数据库方言协调并提交，返回领取结果。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        lease_until = now + lease_seconds
        is_mysql = db.get_bind().dialect.name == "mysql"
        if is_mysql:
            statement = mysql_insert(WorkerLease).values(
                worker_name=worker_name,
                owner_id=owner_id,
                lease_until=lease_until,
                updated_at=now,
            )
            statement = statement.on_duplicate_key_update(worker_name=WorkerLease.worker_name)
            await db.execute(statement)
            now = await get_database_timestamp(db)
            lease_until = now + lease_seconds
        result = await db.execute(
            update(WorkerLease)
            .where(
                WorkerLease.worker_name == worker_name,
                or_(
                    WorkerLease.owner_id == owner_id,
                    WorkerLease.lease_until < now,
                ),
            )
            .values(
                owner_id=owner_id,
                lease_until=lease_until,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        if is_mysql or result.rowcount == 1:
            await db.commit()
            return result.rowcount == 1

        db.add(
            WorkerLease(
                worker_name=worker_name,
                owner_id=owner_id,
                lease_until=lease_until,
                updated_at=now,
            )
        )
        try:
            await db.commit()
            return True
        except IntegrityError:
            await db.rollback()

        result = await db.execute(
            update(WorkerLease)
            .where(
                WorkerLease.worker_name == worker_name,
                WorkerLease.lease_until < now,
            )
            .values(
                owner_id=owner_id,
                lease_until=lease_until,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount == 1

    async def renew(
        self,
        db: AsyncSession,
        *,
        worker_name: str,
        owner_id: str,
        lease_seconds: int,
    ) -> bool:
        # 在当前持有者的有效租约条件下续期并提交，返回更新结果。
        await ensure_sqlite_outer_transaction(db, immediate=True)
        now = await get_database_timestamp(db)
        result = await db.execute(
            update(WorkerLease)
            .where(
                WorkerLease.worker_name == worker_name,
                WorkerLease.owner_id == owner_id,
                WorkerLease.lease_until >= now,
            )
            .values(
                lease_until=now + lease_seconds,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount == 1

    async def release(
        self,
        db: AsyncSession,
        *,
        worker_name: str,
        owner_id: str,
    ) -> bool:
        # 按角色名称与持有者删除租约并提交，返回释放结果。
        result = await db.execute(
            delete(WorkerLease)
            .where(
                WorkerLease.worker_name == worker_name,
                WorkerLease.owner_id == owner_id,
            )
            .execution_options(synchronize_session=False)
        )
        await db.commit()
        return result.rowcount == 1


worker_lease_crud = CRUDWorkerLease(WorkerLease)
