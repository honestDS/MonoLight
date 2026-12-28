"""
按需映射检索快照，将匹配字节范围换算为行列与上下文位置，并按 JSON 响应预算提取正文片段。
"""

from __future__ import annotations

import json
import mmap
import os
import re
from pathlib import Path

from app.core.constants import FILE_TOOL_GREP_JSON_CHUNK_CHARS, FILE_TOOL_READ_CHUNK_BYTES

_LINE_BREAK_PATTERN = re.compile(r"[\n\v\f\x1c-\x1e\x85\u2028\u2029]")
_SEPARATOR_PATTERN = re.compile(rb"\n|[\x0b\x0c\x1c-\x1e]|\xc2\x85|\xe2\x80[\xa8\xa9]")


class SearchContent:
    def __init__(self, snapshot: Path):
        """打开快照并初始化只读映射及各类位置游标。"""
        self._file = snapshot.open("rb")
        self._mapping: mmap.mmap | None = None
        self._size = os.fstat(self._file.fileno()).st_size
        if self._size:
            try:
                self._mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            except BaseException:
                self._file.close()
                raise
        self._data: mmap.mmap | bytes = self._mapping if self._mapping is not None else b""
        self._cursors = {
            "match-start": (0, 1, 1),
            "match-end": (0, 1, 1),
            "snippet-start": (0, 1, 1),
            "snippet-end": (0, 1, 1),
        }

    def __enter__(self) -> SearchContent:
        """返回供上下文管理使用的检索正文对象。"""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """在上下文结束时释放映射与文件资源。"""
        self.close()

    def close(self) -> None:
        """释放当前快照的内存映射和文件句柄。"""
        mapping = self._mapping
        self._mapping = None
        try:
            if mapping is not None:
                mapping.close()
        finally:
            self._file.close()

    def describe_match(
        self,
        path: str,
        start: int,
        end: int,
        *,
        context_lines: int,
        before_chars: int | None,
        after_chars: int | None,
    ) -> tuple[dict, int, int, bool]:
        """将匹配范围转换为行列信息，并确定按行或按字符提取的上下文范围。"""
        start_line, start_column = self._location("match-start", start)
        end_position = self._previous_char_boundary(end) if end > start else start
        if end_position < start:
            end_position = start
        end_line, end_column = self._location("match-end", end_position)
        snippet_mode = before_chars is not None or after_chars is not None

        if snippet_mode:
            before = before_chars if before_chars is not None else 0
            after = after_chars if after_chars is not None else 0
            body_start = self._move_chars_backward(start, before)
            body_end = self._move_chars_forward(end, after)
            context_start_line, _ = self._location("snippet-start", body_start)
            snippet_last = self._previous_char_boundary(body_end) if body_end > body_start else body_start
            context_end_line, _ = self._location("snippet-end", snippet_last)
            numbered = False
        else:
            context_start_line = max(1, start_line - context_lines)
            body_start = self._line_context_start(start, context_lines)
            context_end_line, body_end = self._line_context_end(end_position, end_line, context_lines)
            numbered = True

        payload = {
            "path": path,
            "start_line": start_line,
            "end_line": end_line,
            "start_column": start_column,
            "end_column": end_column,
            "context_start_line": context_start_line,
            "context_end_line": context_end_line,
            "content": "",
            "content_omitted": True,
        }
        return payload, body_start, body_end, numbered

    def content(
        self,
        start: int,
        end: int,
        *,
        start_line: int,
        end_line: int,
        numbered: bool,
        budget: int,
    ) -> str | None:
        """在响应预算内提取指定正文，并按需添加行号。"""
        if budget < 0:
            return None
        if numbered and start_line > end_line:
            return ""
        if end < start:
            return None

        byte_span = end - start
        if byte_span > budget:
            return None

        line_count = 0
        prefix_bytes = 0
        if numbered:
            line_count = end_line - start_line + 1
            prefix_bytes = 2 * line_count
        if numbered and line_count * 3 > budget:
            return None
        if numbered:
            for line_number in range(start_line, end_line + 1):
                prefix_bytes += len(str(line_number))
        minimum_bytes = byte_span + prefix_bytes - max(0, line_count - 1)
        if numbered and minimum_bytes > budget:
            return None

        raw = self._data[start:end]
        text = raw.decode("utf-8")
        if numbered:
            lines = text.splitlines()
            while len(lines) < line_count:
                lines.append("")
            text = "\n".join(f"{line_number}: {line}" for line_number, line in zip(range(start_line, end_line + 1), lines))

        escaped_size = self._escaped_json_size(text, budget)
        if escaped_size is None:
            return None
        return text

    def _location(self, name: str, position: int) -> tuple[int, int]:
        """将字节位置换算为行列并更新指定游标。"""
        offset, line, column = self._cursors[name]
        if position < offset:
            offset, line, column = 0, 1, 1

        while offset < position:
            chunk_end = min(position, offset + FILE_TOOL_READ_CHUNK_BYTES)
            while chunk_end < position and self._is_continuation(self._data[chunk_end]):
                chunk_end -= 1
            text = self._data[offset:chunk_end].decode("utf-8")
            separator_count = 0
            last_separator_end = 0
            for match in _LINE_BREAK_PATTERN.finditer(text):
                separator_count += 1
                last_separator_end = match.end()
            if separator_count:
                line += separator_count
                column = len(text) - last_separator_end + 1
            else:
                column += len(text)
            offset = chunk_end

        self._cursors[name] = (offset, line, column)
        return line, column

    def _move_chars_forward(self, position: int, count: int) -> int:
        """按 Unicode 字符数向后推进并返回字节位置。"""
        remaining = max(0, count)
        while remaining and position < self._size:
            chunk_end = min(self._size, position + FILE_TOOL_READ_CHUNK_BYTES)
            while chunk_end < self._size and self._is_continuation(self._data[chunk_end]):
                chunk_end += 1
            text = self._data[position:chunk_end].decode("utf-8")
            if remaining <= len(text):
                return position + len(text[:remaining].encode("utf-8"))
            remaining -= len(text)
            position = chunk_end
        return position

    def _move_chars_backward(self, position: int, count: int) -> int:
        """按 Unicode 字符数向前移动并返回字节位置。"""
        remaining = max(0, count)
        while remaining and position > 0:
            chunk_start = max(0, position - FILE_TOOL_READ_CHUNK_BYTES)
            while chunk_start > 0 and self._is_continuation(self._data[chunk_start]):
                chunk_start -= 1
            text = self._data[chunk_start:position].decode("utf-8")
            if remaining <= len(text):
                return position - len(text[-remaining:].encode("utf-8"))
            remaining -= len(text)
            position = chunk_start
        return position

    def _previous_char_boundary(self, position: int) -> int:
        """返回给定字节位置前一个字符的起始边界。"""
        if position <= 0:
            return 0
        boundary = position - 1
        while boundary > 0 and self._is_continuation(self._data[boundary]):
            boundary -= 1
        return boundary

    def _line_context_start(self, position: int, context_lines: int) -> int:
        """确定匹配前指定上下文行数的起点。"""
        line_start = self._line_start(position)
        for _ in range(context_lines):
            separator = self._previous_separator(line_start)
            if separator is None:
                return 0
            line_start = self._line_start(separator[0])
        return line_start

    def _line_context_end(self, position: int, line: int, context_lines: int) -> tuple[int, int]:
        """确定匹配后指定上下文行数的末行和结束字节位置。"""
        if self._size == 0:
            return 0, 0

        line_start = self._line_start(position)
        if line_start == self._size:
            return self._trailing_line_context_end(line)

        context_end_line = line
        for _ in range(context_lines):
            separator = self._next_separator(line_start)
            if separator is None:
                break
            next_line_start = separator[1]
            if next_line_start >= self._size:
                break
            context_end_line += 1
            line_start = next_line_start

        separator = self._next_separator(line_start)
        if separator is None:
            return context_end_line, self._size
        return context_end_line, separator[0]

    def _trailing_line_context_end(self, line: int) -> tuple[int, int]:
        """为文件末尾空行位置确定可展示的正文结束边界。"""
        separator = self._previous_separator(self._size)
        if separator is None:
            return 0, 0
        return line - 1, separator[0]

    def _line_start(self, position: int) -> int:
        """查找给定位置所在行的起始字节。"""
        separator = self._previous_separator(position)
        if separator is None:
            return 0
        return separator[1]

    def _previous_separator(self, position: int) -> tuple[int, int] | None:
        """向前分块查找最近的行分隔范围。"""
        window_end = position
        while window_end > 0:
            window_start = max(0, window_end - FILE_TOOL_READ_CHUNK_BYTES)
            search_start = max(0, window_start - 2)
            last_match = None
            for match in _SEPARATOR_PATTERN.finditer(self._data, search_start, window_end):
                last_match = match
            if last_match is not None:
                return last_match.start(), last_match.end()
            window_end = window_start
        return None

    def _next_separator(self, position: int) -> tuple[int, int] | None:
        """从指定位置查找下一处行分隔范围。"""
        match = _SEPARATOR_PATTERN.search(self._data, position)
        if match is None:
            return None
        return match.start(), match.end()

    def _escaped_json_size(self, text: str, budget: int) -> int | None:
        """在预算内累计正文经 JSON 转义后的 UTF-8 字节数。"""
        total = 0
        for offset in range(0, len(text), FILE_TOOL_GREP_JSON_CHUNK_CHARS):
            chunk_end = offset + FILE_TOOL_GREP_JSON_CHUNK_CHARS
            escaped = json.dumps(text[offset:chunk_end], ensure_ascii=False)[1:-1]
            total += len(escaped.encode("utf-8"))
            if total > budget:
                return None
        return total

    @staticmethod
    def _is_continuation(value: int) -> bool:
        """判断字节是否为 UTF-8 字符的后续字节。"""
        return value & 0xC0 == 0x80
