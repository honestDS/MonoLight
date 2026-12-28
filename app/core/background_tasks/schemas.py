"""
为后台任务模块提供统一结果结构的导入入口。
具体字段与序列化规则由 app.schemas.background_task 定义。
"""

from app.schemas.background_task import BackgroundTaskResult

__all__ = ["BackgroundTaskResult"]
