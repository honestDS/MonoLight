"""
定义后台工具任务的统一结果结构，承载执行状态、摘要、正文、产物与错误信息。
结果生成和交付由后台任务及工具执行服务负责。
"""

from typing import Any

from pydantic import BaseModel, Field


class BackgroundTaskResult(BaseModel):
    status: str
    tool_name: str
    summary: str
    content: Any = None
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
