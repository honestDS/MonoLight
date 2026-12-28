"""
提供文本文件工具共用的 UTF-8 读写、字节顺序标记保留、换行转换与行号定位能力。
"""

from dataclasses import dataclass
from pathlib import Path

from app.core.constants import ERR_FILE_NOT_FOUND, ERR_FILE_TOOL_NOT_REGULAR
from app.core.i18n import t

_UTF8_BOM = b"\xef\xbb\xbf"


@dataclass(frozen=True)
class TextSource:
    text: str
    has_bom: bool
    line_ending: str


def detect_line_ending(text: str) -> str:
    """依据现有文本确定后续写入使用的换行形式。"""
    return "\r\n" if "\r\n" in text else "\n"


def normalize_line_endings(text: str) -> str:
    """将常见换行形式统一为单个换行字符。"""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def convert_line_endings(text: str, line_ending: str) -> str:
    """将文本转换为指定的换行形式。"""
    normalized = normalize_line_endings(text)
    return normalized if line_ending == "\n" else normalized.replace("\n", "\r\n")


def read_text_source(target: Path) -> TextSource:
    """校验常规文件并读取 UTF-8 正文及字节顺序标记和换行信息。"""
    if not target.exists():
        raise FileNotFoundError(t(ERR_FILE_NOT_FOUND))
    if not target.is_file():
        raise ValueError(t(ERR_FILE_TOOL_NOT_REGULAR))
    raw = target.read_bytes()
    has_bom = raw.startswith(_UTF8_BOM)
    payload = raw[len(_UTF8_BOM) :] if has_bom else raw
    text = payload.decode("utf-8")
    return TextSource(text=text, has_bom=has_bom, line_ending=detect_line_ending(text))


def write_text(target: Path, text: str, *, has_bom: bool = False) -> None:
    """准备父目录并按指定字节顺序标记写入完整 UTF-8 文本。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not target.is_file():
        raise ValueError(t(ERR_FILE_TOOL_NOT_REGULAR))
    payload = text.encode("utf-8")
    target.write_bytes((_UTF8_BOM if has_bom else b"") + payload)


def format_numbered_lines(lines: list[str], start_line: int, end_line: int) -> str:
    """将指定行范围组装为带行号的正文。"""
    if not lines or start_line > end_line:
        return ""
    return "\n".join(f"{line_number}: {lines[line_number - 1]}" for line_number in range(start_line, end_line + 1))


def line_number_at(text: str, position: int) -> int:
    """根据字符位置计算正文中的行号。"""
    return text.count("\n", 0, max(0, position)) + 1
