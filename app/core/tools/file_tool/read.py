"""
流式读取 UTF-8 文本，按行数、单行预览和整体响应大小分页，并交付后续读取位置及正文省略信息。
"""

import json
import re
import sys
from pathlib import Path

from app.core.constants import (
    ERR_FILE_TOOL_READ_RANGE_INVALID,
    FILE_TOOL_READ_LINE_PREVIEW_BYTES,
    FILE_TOOL_READ_MAX_LINES,
    FILE_TOOL_READ_MAX_OUTPUT_BYTES,
    MSG_FILE_TOOL_READ_CONTENT_OMITTED,
)
from app.core.i18n import t
from app.core.utils.file_tool_stream import iter_normalized_chunks

_LINE_SEPARATOR_PATTERN = re.compile(r"[\n\v\f\x1c-\x1e\x85\u2028\u2029]")


def _iter_line_parts(chunk: str):
    """将文本块拆为行内片段与行分隔标记。"""
    position = 0
    for match in _LINE_SEPARATOR_PATTERN.finditer(chunk):
        fragment = chunk[position : match.start()]
        if fragment:
            yield fragment, False
        yield "", True
        position = match.end()
    fragment = chunk[position:]
    if fragment:
        yield fragment, False


def _make_success_response(
    *,
    path: str,
    start_line: int,
    end_line: int,
    total_lines: int | None,
    truncated: bool,
    next_start_line: int | None,
    content: str,
    omitted_lines: list[int],
) -> dict:
    """组装行范围、分页位置与省略提示对应的读取结果。"""
    response = {
        "status": "success",
        "operation": "read",
        "path": path,
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": total_lines,
        "truncated": truncated,
        "next_start_line": next_start_line,
        "content": content,
    }
    if omitted_lines:
        response["omitted_lines"] = omitted_lines
        response["instruction"] = t(MSG_FILE_TOOL_READ_CONTENT_OMITTED)
    return response


def _json_size_bytes(value: dict) -> int:
    """计算结果按 UTF-8 序列化后的字节大小。"""
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def read_file(target: Path, *, start_line: int | None, end_line: int | None) -> dict:
    """校验读取行范围，按预览和响应预算收集正文并返回分页结果。"""
    start = 1 if start_line is None else start_line
    requested_end = start + FILE_TOOL_READ_MAX_LINES - 1 if end_line is None else end_line
    if isinstance(start, bool) or not isinstance(start, int) or start < 1 or isinstance(requested_end, bool) or not isinstance(requested_end, int) or requested_end < start:
        return {"status": "failed", "operation": "read", "error": t(ERR_FILE_TOOL_READ_RANGE_INVALID)}

    capped_end = min(requested_end, start + FILE_TOOL_READ_MAX_LINES - 1)
    path = str(target)
    line_number = 1
    completed_lines = 0
    current_line_has_chars = False
    current_preview: list[str] = []
    current_preview_bytes = 0
    current_line_omitted = False
    selected_lines: list[str] = []
    selected_content_payload_bytes = 0
    omitted_lines: list[int] = []
    actual_end = 0
    awaiting_next_line = False

    def _include_current_line() -> bool:
        """在响应预算允许时收录当前行预览并更新分页范围。"""
        nonlocal actual_end, omitted_lines, selected_content_payload_bytes

        display_line = f"{line_number}: {''.join(current_preview)}"
        encoded_display_line = json.dumps(display_line, ensure_ascii=False)[1:-1]
        added_payload_bytes = len(encoded_display_line.encode("utf-8"))
        if selected_lines:
            added_payload_bytes += 2

        candidate_omitted_lines = omitted_lines
        if current_line_omitted:
            candidate_omitted_lines = [*omitted_lines, line_number]
        candidate_response = _make_success_response(
            path=path,
            start_line=start,
            end_line=line_number,
            total_lines=sys.maxsize,
            truncated=False,
            next_start_line=max(sys.maxsize, line_number + 1),
            content="",
            omitted_lines=candidate_omitted_lines,
        )
        candidate_size = _json_size_bytes(candidate_response) + selected_content_payload_bytes + added_payload_bytes
        if candidate_size > FILE_TOOL_READ_MAX_OUTPUT_BYTES:
            return False

        selected_lines.append(display_line)
        selected_content_payload_bytes += added_payload_bytes
        omitted_lines = candidate_omitted_lines
        actual_end = line_number
        return True

    for chunk in iter_normalized_chunks(target):
        for fragment, is_separator in _iter_line_parts(chunk):
            if awaiting_next_line:
                return _make_success_response(
                    path=path,
                    start_line=start,
                    end_line=actual_end,
                    total_lines=None,
                    truncated=True,
                    next_start_line=actual_end + 1,
                    content="\n".join(selected_lines),
                    omitted_lines=omitted_lines,
                )

            selected_line = start <= line_number <= capped_end
            if is_separator and selected_line and not _include_current_line():
                return _make_success_response(
                    path=path,
                    start_line=start,
                    end_line=actual_end,
                    total_lines=None,
                    truncated=True,
                    next_start_line=line_number,
                    content="\n".join(selected_lines),
                    omitted_lines=omitted_lines,
                )
            if is_separator:
                completed_lines = line_number
                line_number += 1
                current_line_has_chars = False
                current_preview = []
                current_preview_bytes = 0
                current_line_omitted = False
                awaiting_next_line = actual_end == capped_end
                continue

            if not fragment:
                continue
            current_line_has_chars = True
            if not selected_line or current_line_omitted:
                continue
            fragment_bytes = fragment.encode("utf-8")
            remaining_preview_bytes = FILE_TOOL_READ_LINE_PREVIEW_BYTES - current_preview_bytes
            if len(fragment_bytes) <= remaining_preview_bytes:
                current_preview.append(fragment)
                current_preview_bytes += len(fragment_bytes)
                continue
            preview = fragment_bytes[:remaining_preview_bytes].decode("utf-8", errors="ignore")
            if preview:
                current_preview.append(preview)
                current_preview_bytes += len(preview.encode("utf-8"))
            current_line_omitted = True

    if current_line_has_chars and start <= line_number <= capped_end and not _include_current_line():
        return _make_success_response(
            path=path,
            start_line=start,
            end_line=actual_end,
            total_lines=None,
            truncated=True,
            next_start_line=line_number,
            content="\n".join(selected_lines),
            omitted_lines=omitted_lines,
        )
    if current_line_has_chars:
        completed_lines = line_number

    if completed_lines == 0:
        return _make_success_response(
            path=path,
            start_line=start,
            end_line=0,
            total_lines=0,
            truncated=False,
            next_start_line=None,
            content="",
            omitted_lines=[],
        )
    if start > completed_lines:
        return {"status": "failed", "operation": "read", "error": t(ERR_FILE_TOOL_READ_RANGE_INVALID)}

    truncated = actual_end < completed_lines
    next_start_line = actual_end + 1 if truncated else None
    return _make_success_response(
        path=path,
        start_line=start,
        end_line=actual_end,
        total_lines=completed_lines,
        truncated=truncated,
        next_start_line=next_start_line,
        content="\n".join(selected_lines),
        omitted_lines=omitted_lines,
    )
