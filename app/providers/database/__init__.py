"""
统一导出数据库模型基类、异步引擎、会话工厂与请求会话依赖。
连接初始化及 SQLite 外层事务支持由数据库客户端模块实现。
"""

from sqlmodel import SQLModel as Base

from .client import DATABASE_URL, AsyncSessionLocal, engine, ensure_sqlite_outer_transaction, get_db

__all__ = [
    "AsyncSessionLocal",
    "Base",
    "DATABASE_URL",
    "engine",
    "ensure_sqlite_outer_transaction",
    "get_db",
]
