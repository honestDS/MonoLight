"""隔离验证 Worker 租约 MySQL 领取的 SQL 协议和结果归属。"""

from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.dialects import mysql

from app.core.crud.worker.lease import worker_lease_crud


class _ExecutionResult:
    """提供数据库执行结果中的行数与标量时间。"""

    def __init__(self, *, scalar_value: int = 0, rowcount: int = 0) -> None:
        self._scalar_value = scalar_value
        self.rowcount = rowcount

    def scalar_one(self) -> int:
        """返回查询到的数据库时间。"""
        return self._scalar_value


class _MysqlLeaseSession:
    """隔离 MySQL 方言下租约领取的数据库连接边界。"""

    def __init__(self, *, insert_rowcount: int, update_rowcount: int) -> None:
        self.insert_rowcount = insert_rowcount
        self.update_rowcount = update_rowcount
        self.insert_seen = False
        self.committed = False
        self.statements: list[Any] = []
        self._dialect = mysql.dialect()

    def get_bind(self) -> SimpleNamespace:
        """提供带 MySQL 方言的绑定对象。"""
        return SimpleNamespace(dialect=self._dialect)

    async def connection(self) -> SimpleNamespace:
        """提供带 MySQL 方言的连接对象。"""
        return SimpleNamespace(dialect=self._dialect)

    async def execute(self, statement: Any) -> _ExecutionResult:
        """记录实际 SQLAlchemy 语句并返回边界结果。"""
        timestamp = 100
        if self.insert_seen:
            timestamp = 200
        self.statements.append(statement)
        if statement.is_select:
            return _ExecutionResult(scalar_value=timestamp)
        if statement.is_insert:
            self.insert_seen = True
            return _ExecutionResult(rowcount=self.insert_rowcount)
        if statement.is_update:
            return _ExecutionResult(rowcount=self.update_rowcount)
        raise AssertionError(f"unexpected statement: {statement!r}")

    async def commit(self) -> None:
        """标记事务已提交。"""
        self.committed = True


@pytest.mark.parametrize(
    ("insert_rowcount", "update_rowcount"),
    [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)],
)
async def test_mysql_acquire_emits_protocol_and_uses_update_result(insert_rowcount, update_rowcount):
    """验证 MySQL 领取协议使用锁后时间并按更新行数判定归属。"""
    db = _MysqlLeaseSession(insert_rowcount=insert_rowcount, update_rowcount=update_rowcount)

    acquired = await worker_lease_crud.acquire(
        db,
        worker_name="session_reply",
        owner_id="owner-a",
        lease_seconds=60,
    )

    assert acquired is (update_rowcount == 1)
    assert db.committed

    mutation_statements = []
    for statement in db.statements:
        if statement.is_insert or statement.is_update:
            mutation_statements.append(statement)
    assert len(mutation_statements) == 2
    insert_statement, update_statement = mutation_statements
    assert insert_statement.is_insert
    assert update_statement.is_update

    insert_sql = str(insert_statement.compile(dialect=mysql.dialect())).upper()
    assert insert_sql.startswith("INSERT INTO WORKER_LEASE ")
    duplicate_clause = insert_sql.split("ON DUPLICATE KEY UPDATE", 1)[1].strip()
    assert duplicate_clause == "WORKER_NAME = WORKER_LEASE.WORKER_NAME"

    update_compiled = update_statement.compile(dialect=mysql.dialect())
    update_sql = str(update_compiled).upper()
    assert update_sql.startswith("UPDATE WORKER_LEASE SET ")
    assert "WORKER_LEASE.LEASE_UNTIL < %S" in update_sql
    assert update_compiled.params["updated_at"] == 200
    assert update_compiled.params["lease_until"] == 260
    assert update_compiled.params["lease_until_1"] == 200
