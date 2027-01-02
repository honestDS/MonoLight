"""使用专用 MySQL 连接验证后台进程角色租约的并发领取。"""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

from app.core.crud.worker import lease as worker_lease_module
from app.core.crud.worker.lease import worker_lease_crud
from app.models.worker_lease import WorkerLease
from app.providers.database.client import CancellationSafeAsyncSession
from app.providers.database.time import get_database_timestamp

_MYSQL_TEST_URL_ENV = "MONOLIGH_TEST_MYSQL_URL"
_MYSQL_TEST_ALLOWED_DATABASE_ENV = "MONOLIGH_TEST_MYSQL_ALLOWED_DATABASE"


@pytest_asyncio.fixture
async def mysql_worker_lease_session_factory():
    """创建仅包含运行租约表的专用 MySQL 会话工厂，并清理本测试前缀的数据。"""
    raw_url = os.getenv(_MYSQL_TEST_URL_ENV)
    if not raw_url:
        pytest.skip(f"{_MYSQL_TEST_URL_ENV} is not configured")

    url = make_url(raw_url)
    if url.get_backend_name() != "mysql":
        pytest.fail(f"{_MYSQL_TEST_URL_ENV} must use a MySQL URL")
    if url.get_driver_name() not in {"aiomysql", "asyncmy"}:
        pytest.fail(f"{_MYSQL_TEST_URL_ENV} must use an async MySQL driver")
    allowed_database = os.getenv(_MYSQL_TEST_ALLOWED_DATABASE_ENV, "").strip()
    if not url.database or ("test" not in url.database.lower() and allowed_database != url.database):
        pytest.fail(f"{_MYSQL_TEST_URL_ENV} must point to a database whose name contains 'test', or {_MYSQL_TEST_ALLOWED_DATABASE_ENV} must exactly match the database name")

    engine = create_async_engine(
        raw_url,
        isolation_level="REPEATABLE READ",
        pool_pre_ping=True,
        pool_size=4,
        max_overflow=0,
    )
    session_factory = async_sessionmaker(
        engine,
        class_=CancellationSafeAsyncSession,
        expire_on_commit=False,
    )
    prefix = f"mysql-worker-lease-{uuid.uuid4().hex}-"
    lock_parameters = {"lock_name": "monolight-test-worker-lease-schema"}
    schema_ready = False

    try:
        async with engine.begin() as connection:
            lock_result = await connection.execute(
                text("SELECT GET_LOCK(:lock_name, 30)"),
                lock_parameters,
            )
            assert lock_result.scalar_one() == 1
            try:
                await connection.execute(text("SET SESSION default_storage_engine=InnoDB"))
                await connection.run_sync(
                    lambda sync_connection: SQLModel.metadata.create_all(
                        sync_connection,
                        tables=[WorkerLease.__table__],
                    )
                )
                schema_ready = True
                result = await connection.execute(text("SELECT ENGINE FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'worker_lease'"))
                assert result.scalar_one() == "InnoDB"
            finally:
                await connection.execute(
                    text("SELECT RELEASE_LOCK(:lock_name)"),
                    lock_parameters,
                )

        yield session_factory, prefix
    finally:
        try:
            if schema_ready:
                async with session_factory() as db:
                    await db.execute(delete(WorkerLease).where(WorkerLease.worker_name.startswith(prefix, autoescape=True)))
                    await db.commit()
        finally:
            await engine.dispose()


@pytest.mark.parametrize(
    "scenario",
    ["same-new-role", "different-new-roles", "same-expired-role"],
)
@pytest.mark.asyncio
async def test_worker_lease_mysql_concurrent_acquire(mysql_worker_lease_session_factory, scenario):
    """验证 MySQL 重复读隔离下新建、分角色和过期租约的并发领取结果。"""
    session_factory, prefix = mysql_worker_lease_session_factory
    worker_names = [f"{prefix}role"]
    if scenario == "different-new-roles":
        worker_names = [f"{prefix}role-{index}" for index in range(4)]
    owner_ids = [f"{prefix}owner-{index}" for index in range(4)]
    role_assignments = []
    for index, owner_id in enumerate(owner_ids):
        role_assignments.append((worker_names[index % len(worker_names)], owner_id))

    if scenario == "same-expired-role":
        async with session_factory() as db:
            database_now = await get_database_timestamp(db)
            db.add(
                WorkerLease(
                    worker_name=worker_names[0],
                    owner_id="expired-owner",
                    lease_until=database_now - 1,
                    updated_at=database_now,
                )
            )
            await db.commit()

    barrier = asyncio.Barrier(4)

    async def _acquire_from_independent_connection(worker_name: str, owner_id: str) -> tuple[str, str, bool]:
        """在独立会话中核实隔离级别并等待屏障后领取租约。"""
        async with session_factory() as db:
            isolation_level = await db.scalar(text("SELECT @@session.transaction_isolation"))
            assert isinstance(isolation_level, str)
            assert isolation_level.replace("-", " ").upper() == "REPEATABLE READ"
            await barrier.wait()
            acquired = await worker_lease_crud.acquire(
                db,
                worker_name=worker_name,
                owner_id=owner_id,
                lease_seconds=60,
            )
            return worker_name, owner_id, acquired

    results = await asyncio.wait_for(
        asyncio.gather(*(_acquire_from_independent_connection(worker_name, owner_id) for worker_name, owner_id in role_assignments)),
        timeout=30,
    )

    assert len(results) == 4
    successful_owner_by_role = {}
    for worker_name, owner_id, acquired in results:
        if acquired:
            assert worker_name not in successful_owner_by_role
            successful_owner_by_role[worker_name] = owner_id
    assert set(successful_owner_by_role) == set(worker_names)
    if scenario == "same-new-role" or scenario == "same-expired-role":
        assert sum(acquired for _, _, acquired in results) == 1
    if scenario == "different-new-roles":
        assert all(acquired for _, _, acquired in results)

    async with session_factory() as db:
        result = await db.execute(select(WorkerLease).where(WorkerLease.worker_name.startswith(prefix, autoescape=True)))
        leases = result.scalars().all()

    assert len(leases) == len(set(worker_names))
    lease_by_name = {}
    for lease in leases:
        assert lease.worker_name not in lease_by_name
        lease_by_name[lease.worker_name] = lease
    assert set(lease_by_name) == set(worker_names)

    for worker_name, owner_id, acquired in results:
        if acquired:
            assert lease_by_name[worker_name].owner_id == owner_id
        if not acquired:
            assert lease_by_name[worker_name].owner_id != owner_id

    for worker_name in worker_names:
        lease = lease_by_name[worker_name]
        assert lease.owner_id == successful_owner_by_role[worker_name]
        assert lease.lease_until == lease.updated_at + 60


@pytest.mark.parametrize(
    ("requested_owner", "lease_offset", "expected"),
    [
        ("other-owner", 300, False),
        ("other-owner", 0, False),
        ("other-owner", -1, True),
        ("holder", 300, True),
        ("holder", -1, True),
    ],
)
@pytest.mark.asyncio
async def test_worker_lease_mysql_boundary_acquire(
    mysql_worker_lease_session_factory,
    monkeypatch,
    requested_owner,
    lease_offset,
    expected,
):
    """验证有效、到期边界及相同持有者再次领取租约的结果。"""
    session_factory, prefix = mysql_worker_lease_session_factory
    worker_name = f"{prefix}boundary"

    async with session_factory() as db:
        database_now = await get_database_timestamp(db)
        db.add(
            WorkerLease(
                worker_name=worker_name,
                owner_id="holder",
                lease_until=database_now + lease_offset,
                updated_at=database_now - 10,
            )
        )
        await db.commit()

    async def _fixed_database_timestamp(_db):
        return database_now

    monkeypatch.setattr(worker_lease_module, "get_database_timestamp", _fixed_database_timestamp)

    async with session_factory() as db:
        acquired = await worker_lease_crud.acquire(
            db,
            worker_name=worker_name,
            owner_id=requested_owner,
            lease_seconds=60,
        )

    assert acquired is expected

    async with session_factory() as db:
        lease = await worker_lease_crud.get_by_name(db, worker_name)

    assert lease is not None
    expected_owner = "holder"
    expected_lease_until = database_now + lease_offset
    expected_updated_at = database_now - 10
    if expected:
        expected_owner = requested_owner
        expected_lease_until = database_now + 60
        expected_updated_at = database_now

    assert lease.owner_id == expected_owner
    assert lease.lease_until == expected_lease_until
    assert lease.updated_at == expected_updated_at
