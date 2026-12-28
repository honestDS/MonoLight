"""
组合审计准备、确认占用、执行记录和恢复清理的数据访问能力，提供统一调用入口。
"""

from .claims import CRUDAuditClaims
from .execution import CRUDAuditExecution
from .preparation import CRUDAuditPreparation
from .recovery import CRUDAuditRecovery

__all__ = [
    "CRUDAudit",
    "audit_crud",
]


class CRUDAudit(
    CRUDAuditPreparation,
    CRUDAuditClaims,
    CRUDAuditExecution,
    CRUDAuditRecovery,
):
    pass


audit_crud = CRUDAudit()
