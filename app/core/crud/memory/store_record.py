"""
组合长期记忆主记录的查询、版本变更与生命周期管理能力，提供统一的数据访问类型。
"""

from .store_record_lifecycle import CRUDLongTermMemoryRecordLifecycle
from .store_record_mutation import CRUDLongTermMemoryRecordMutation
from .store_record_query import CRUDLongTermMemoryRecordQuery

__all__ = [
    "CRUDLongTermMemoryRecord",
]


class CRUDLongTermMemoryRecord(
    CRUDLongTermMemoryRecordQuery,
    CRUDLongTermMemoryRecordMutation,
    CRUDLongTermMemoryRecordLifecycle,
):
    pass
