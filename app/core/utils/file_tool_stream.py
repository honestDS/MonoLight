"""
在读取开始时的文件长度范围内分块解码 UTF-8 文本，处理字节顺序标记和跨块换行，供分页读取与检索快照使用。
"""

import codecs
import os
import stat
from collections.abc import Iterator
from pathlib import Path

from app.core.constants import (
    ERR_FILE_NOT_FOUND,
    ERR_FILE_TOOL_NOT_REGULAR,
    FILE_TOOL_READ_CHUNK_BYTES,
)
from app.core.i18n import t


def _normalize_chunk(text: str, pending_cr: bool, *, final: bool = False) -> tuple[str, bool]:
    """结合上个文本块保留的回车字符统一当前块的换行形式。"""
    if pending_cr:
        text = "\r" + text
    pending_cr = not final and text.endswith("\r")
    if pending_cr:
        text = text[:-1]
    return text.replace("\r\n", "\n").replace("\r", "\n"), pending_cr


def iter_normalized_chunks(target: Path) -> Iterator[str]:
    """校验常规文件并按初始字节长度分块交付已统一换行的 UTF-8 文本。"""
    if not target.exists():
        raise FileNotFoundError(t(ERR_FILE_NOT_FOUND))
    if not target.is_file():
        raise ValueError(t(ERR_FILE_TOOL_NOT_REGULAR))

    with target.open("rb") as source:
        file_stat = os.fstat(source.fileno())
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(t(ERR_FILE_TOOL_NOT_REGULAR))

        remaining_bytes = file_stat.st_size
        decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
        pending_cr = False

        while remaining_bytes > 0:
            raw_chunk = source.read(min(FILE_TOOL_READ_CHUNK_BYTES, remaining_bytes))
            if not raw_chunk:
                break
            remaining_bytes -= len(raw_chunk)
            decoded_chunk = decoder.decode(raw_chunk, final=False)
            normalized_chunk, pending_cr = _normalize_chunk(decoded_chunk, pending_cr)
            if normalized_chunk:
                yield normalized_chunk

        final_text = decoder.decode(b"", final=True)
        normalized_chunk, pending_cr = _normalize_chunk(final_text, pending_cr, final=True)
        if normalized_chunk:
            yield normalized_chunk
