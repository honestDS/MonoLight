"""
确定工具执行与占用等待的时限，并将自行控制执行时长的工具交由对应执行器管理。
"""

from app.core.constants import (
    IMAGE_GENERATION_TOOL_NAME,
    SHELL_TOOL_NAME,
    TERMINAL_TOOL_NAME,
    TERMINAL_WATCH_TOOL_NAME,
)
from app.models.profile import ProfileConfig

_SELF_MANAGED_TIMEOUT_TOOL_NAMES = frozenset(
    {
        SHELL_TOOL_NAME,
        TERMINAL_TOOL_NAME,
        TERMINAL_WATCH_TOOL_NAME,
    }
)


def resolve_tool_execution_timeout(tool_name: str, cfg: ProfileConfig) -> float | None:
    """根据工具类别返回执行时限，自行管理时长的工具返回 None。"""
    if tool_name in _SELF_MANAGED_TIMEOUT_TOOL_NAMES:
        return None
    tool_config = cfg.tool
    if tool_name == IMAGE_GENERATION_TOOL_NAME:
        return float(tool_config.image_generation_timeout)
    return float(tool_config.tool_timeout)


def resolve_tool_claim_timeout(cfg: ProfileConfig) -> float:
    """读取工具占用等待使用的通用时限。"""
    return float(cfg.tool.tool_timeout)
