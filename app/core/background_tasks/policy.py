"""
定义工具的后台执行与终端观察分类。
仅根据工具名称和执行参数判断，不负责提交任务或调度执行。
"""

from typing import Any

from app.core.constants import (
    IMAGE_GENERATION_TOOL_NAME,
    SHELL_TOOL_NAME,
    TERMINAL_WATCH_TOOL_NAME,
)


def requires_background_execution(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> bool:
    # 判断图像生成、终端观察或非交互 Shell 调用是否需要后台执行。
    if tool_name in {IMAGE_GENERATION_TOOL_NAME, TERMINAL_WATCH_TOOL_NAME}:
        return True
    return tool_name == SHELL_TOOL_NAME and arguments is not None and arguments.get("execution_mode") == "non_interactive"


def is_terminal_observer(tool_name: str) -> bool:
    # 判断工具是否为终端输出观察工具。
    return tool_name == TERMINAL_WATCH_TOOL_NAME
