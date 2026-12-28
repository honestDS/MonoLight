"""
校验终端原样输入与按行输入，并统一为交互终端接收的文本。
"""

from collections.abc import Mapping
from typing import Any

from app.core.constants import ERR_TERMINAL_WRITE_INPUT_INVALID, TERMINAL_WRITE_MAX_CHARS
from app.core.exceptions import ParameterException


def normalize_terminal_write_input(arguments: Mapping[str, Any]) -> str:
    """校验输入形式和长度，将逐行输入补上换行后返回写入文本。"""
    has_data = "data" in arguments
    has_lines = "lines" in arguments
    if has_data == has_lines:
        raise ParameterException(ERR_TERMINAL_WRITE_INPUT_INVALID)

    data = arguments.get("data")
    lines = arguments.get("lines")
    if has_lines and (not isinstance(lines, list) or not lines):
        raise ParameterException(ERR_TERMINAL_WRITE_INPUT_INVALID)
    if has_lines and any(not isinstance(line, str) or "\r" in line or "\n" in line for line in lines):
        raise ParameterException(ERR_TERMINAL_WRITE_INPUT_INVALID)

    normalized = data
    if has_lines:
        normalized = "".join(line + "\n" for line in lines)
    if not isinstance(normalized, str) or not 1 <= len(normalized) <= TERMINAL_WRITE_MAX_CHARS:
        raise ParameterException(ERR_TERMINAL_WRITE_INPUT_INVALID)
    return normalized
