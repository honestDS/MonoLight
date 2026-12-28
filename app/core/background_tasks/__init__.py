"""
提供后台任务提交入口；具体调度、执行和结果交付能力由各子模块负责。
"""

from app.core.background_tasks.manager import background_task_manager

__all__ = ["background_task_manager"]
