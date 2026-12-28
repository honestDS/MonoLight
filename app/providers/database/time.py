"""提供数据库侧时间和 Unix 时间戳查询及 SQLite/MySQL 时间表达式构建。

供租约和任务协调共用，不使用应用主机时间替代数据库时间。
"""

from datetime import datetime

from sqlalchemy import Integer, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import ERR_DATABASE_TIME_TYPE_INVALID, ERR_DATABASE_TYPE_UNSUPPORTED
from app.core.i18n import t


async def get_database_time(db: AsyncSession) -> datetime:
    # 职责：查询数据库当前时间，并校验返回值为 datetime。
    result = await db.execute(select(func.current_timestamp()))
    now = result.scalar_one()
    if not isinstance(now, datetime):
        raise TypeError(t(ERR_DATABASE_TIME_TYPE_INVALID, expected_type="datetime"))
    return now


async def get_database_timestamp(db: AsyncSession) -> int:
    # 职责：按连接方言查询数据库 Unix 秒级时间戳，并校验返回值为整数。
    bind = db.get_bind()
    timestamp_expression = build_database_timestamp_expression(bind.dialect.name)
    result = await db.execute(select(timestamp_expression))
    timestamp = result.scalar_one()
    if not isinstance(timestamp, int):
        raise TypeError(t(ERR_DATABASE_TIME_TYPE_INVALID, expected_type="integer"))
    return timestamp


def build_database_timestamp_expression(dialect_name: str):
    # 职责：为 SQLite 或 MySQL 构建秒级时间戳 SQL 表达式，其他数据库类型报错。
    if dialect_name == "sqlite":
        return cast(func.strftime("%s", "now"), Integer)
    if dialect_name == "mysql":
        return cast(func.unix_timestamp(func.current_timestamp()), Integer)
    raise ValueError(t(ERR_DATABASE_TYPE_UNSUPPORTED, database_type=dialect_name))
