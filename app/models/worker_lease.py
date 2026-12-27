"""定义后台进程角色租约的持久化记录。

本模块记录角色名、持有者和到期时间；租约获取、续期及释放由数据访问层负责。
"""

from sqlmodel import Field, SQLModel


class WorkerLease(SQLModel, table=True):
    __tablename__ = "worker_lease"

    worker_name: str = Field(primary_key=True, max_length=100)
    owner_id: str = Field(index=True, max_length=100)
    lease_until: int = Field(index=True)
    updated_at: int
