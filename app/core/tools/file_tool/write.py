"""
校验整文件写入内容，调用共用 UTF-8 写入能力并返回写入字节数。
"""

from pathlib import Path

from app.core.constants import ERR_FILE_TOOL_CONTENT_REQUIRED
from app.core.i18n import t

from .text import write_text


def write_file(target: Path, *, content: str | None) -> dict:
    """以完整文本创建或覆盖目标文件，并返回写入大小。"""
    if not isinstance(content, str):
        return {"status": "failed", "operation": "write", "error": t(ERR_FILE_TOOL_CONTENT_REQUIRED)}
    write_text(target, content)
    return {
        "status": "success",
        "operation": "write",
        "path": str(target),
        "bytes_written": len(content.encode("utf-8")),
    }
