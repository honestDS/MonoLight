"""
导出交互式对话运行入口及审计状态保存相关类型。
具体运行与状态保存由对应分发组件承接。
"""

from app.core.dispatchers.interactive_runtime import dispatch_interactive
from app.core.dispatchers.interactive_tools import AuditExecutionStatePersistenceError

__all__ = ["dispatch_interactive", "AuditExecutionStatePersistenceError"]
