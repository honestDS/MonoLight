"""
在隔离子进程中筛选文件、分批建立规范化快照并执行正则检索，按匹配数和响应大小预算返回位置及正文。
"""

import fnmatch
import json
import re
import sys
from collections.abc import Iterator
from contextlib import ExitStack, closing
from pathlib import Path

from app.core.constants import (
    ERR_FILE_NOT_FOUND,
    ERR_FILE_TOOL_REGEX_INVALID,
    ERR_FILE_TOOL_SEARCH_FAILED,
    FILE_TOOL_GREP_JSON_CHUNK_CHARS,
    FILE_TOOL_GREP_MAX_OUTPUT_BYTES,
    FILE_TOOL_SEARCH_BATCH_MAX_BYTES,
    FILE_TOOL_SEARCH_BATCH_MAX_FILES,
    MSG_FILE_TOOL_GREP_CONTENT_OMITTED,
)
from app.core.i18n import set_current_locale, t
from app.core.i18n.context import reset_current_locale
from app.core.utils.file_tool_search_backend import iter_match_spans
from app.core.utils.file_tool_search_content import SearchContent
from app.core.utils.file_tool_stream import iter_normalized_chunks


def _json_size(value: object) -> int:
    """计算数据按 UTF-8 JSON 序列化后的字节数。"""
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def _text_json_bytes(text: str) -> int:
    """分块累计正文经 JSON 转义后的字节数。"""
    total = 0
    for offset in range(0, len(text), FILE_TOOL_GREP_JSON_CHUNK_CHARS):
        chunk_end = offset + FILE_TOOL_GREP_JSON_CHUNK_CHARS
        total += _json_size(text[offset:chunk_end]) - 2
    return total


def _matches_patterns(path: Path, root: Path, patterns: list[str] | None) -> bool:
    """判断相对路径或文件名是否符合给定通配规则。"""
    if not patterns:
        return True
    relative = path.relative_to(root).as_posix() if path != root else path.name
    return any(fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(path.name, pattern) for pattern in patterns)


def _iter_files(
    target: Path,
    *,
    recursive: bool,
    include: list[str] | None,
    exclude: list[str] | None,
    internal_root: Path,
):
    """根据递归、包含和排除规则交付待搜索的常规文件。"""
    if not target.exists():
        raise FileNotFoundError(t(ERR_FILE_NOT_FOUND))
    if target.is_file():
        yield target
        return
    if not target.is_dir():
        return

    iterator = target.rglob("*") if recursive else target.glob("*")
    for candidate in iterator:
        if candidate.is_symlink() or not candidate.is_file():
            continue
        if candidate.is_relative_to(internal_root):
            continue
        if include and not _matches_patterns(candidate, target, include):
            continue
        if exclude and _matches_patterns(candidate, target, exclude):
            continue
        yield candidate


def _write_snapshot(candidate: Path, snapshot: Path) -> int | None:
    """将候选文件的规范化 UTF-8 文本写入快照并返回字节数。"""
    written_bytes = 0
    try:
        with closing(iter_normalized_chunks(candidate)) as chunks, snapshot.open("wb") as destination:
            for chunk in chunks:
                encoded = chunk.encode("utf-8")
                written_bytes += destination.write(encoded)
    except UnicodeError:
        return None
    return written_bytes


def _clear_batch(batch: list[tuple[Path, Path]], snapshot_paths: list[Path]) -> None:
    """删除当前批次快照并清空批次跟踪。"""
    try:
        for snapshot in snapshot_paths:
            snapshot.unlink(missing_ok=True)
    finally:
        snapshot_paths.clear()
        batch.clear()


def _iter_snapshot_batches(candidates: Iterator[Path], workspace: Path) -> Iterator[list[tuple[Path, Path]]]:
    """按文件数量与字节预算分批建立快照，并在批次结束时清理。"""
    batch: list[tuple[Path, Path]] = []
    snapshot_paths: list[Path] = []
    batch_bytes = 0
    serial = 0
    pending_error = None
    try:
        while pending_error is None:
            try:
                candidate = next(candidates)
            except StopIteration:
                break
            except (OSError, ValueError) as exc:
                pending_error = exc
                break

            try:
                estimated_bytes = candidate.stat().st_size
            except (OSError, ValueError) as exc:
                pending_error = exc
                break

            if batch and (len(batch) >= FILE_TOOL_SEARCH_BATCH_MAX_FILES or batch_bytes + estimated_bytes > FILE_TOOL_SEARCH_BATCH_MAX_BYTES):
                try:
                    yield batch
                finally:
                    _clear_batch(batch, snapshot_paths)
                batch = []
                snapshot_paths = []
                batch_bytes = 0

            snapshot = workspace / f"{serial:020d}.txt"
            serial += 1
            snapshot_paths.append(snapshot)
            try:
                snapshot_bytes = _write_snapshot(candidate, snapshot)
            except (OSError, ValueError) as exc:
                pending_error = exc
                break
            if snapshot_bytes is None:
                try:
                    snapshot.unlink(missing_ok=True)
                except (OSError, ValueError) as exc:
                    pending_error = exc
                    break
                snapshot_paths.pop()
                continue
            batch.append((candidate, snapshot))
            batch_bytes += snapshot_bytes

        if batch:
            try:
                yield batch
            finally:
                _clear_batch(batch, snapshot_paths)
        if pending_error is not None:
            raise pending_error
    finally:
        _clear_batch(batch, snapshot_paths)


def _process_batch(
    batch: list[tuple[Path, Path]],
    regex: re.Pattern[str],
    *,
    context_lines: int,
    before_chars: int | None,
    after_chars: int | None,
    remaining_bytes: int,
    max_results: int,
    has_previous_matches: bool,
) -> tuple[list[dict], int, bool, int]:
    """检索一批快照并按剩余结果及正文预算组装匹配信息。"""
    snapshots = [snapshot for _, snapshot in batch]

    matches: list[dict] = []
    truncated = False
    scanned_files = len(batch)
    current_index = None
    content = None
    content_stack = ExitStack()
    try:
        with closing(iter_match_spans(snapshots, regex)) as spans:
            for snapshot_index, match_start, match_end in spans:
                if snapshot_index != current_index:
                    content_stack.close()
                    content_stack = ExitStack()
                    content = content_stack.enter_context(SearchContent(snapshots[snapshot_index]))
                    current_index = snapshot_index

                candidate_path = str(batch[snapshot_index][0])
                payload, body_start, body_end, numbered = content.describe_match(
                    candidate_path,
                    match_start,
                    match_end,
                    context_lines=context_lines,
                    before_chars=before_chars,
                    after_chars=after_chars,
                )
                match_cost = _json_size(payload)
                if matches or has_previous_matches:
                    match_cost += 2
                if match_cost > remaining_bytes:
                    truncated = True
                    scanned_files = snapshot_index + 1
                    break

                matches.append(payload)
                remaining_bytes -= match_cost
                content_budget = remaining_bytes - 1
                match_content = content.content(
                    body_start,
                    body_end,
                    start_line=payload["context_start_line"],
                    end_line=payload["context_end_line"],
                    numbered=numbered,
                    budget=content_budget,
                )
                if match_content is not None:
                    payload["content"] = match_content
                    payload["content_omitted"] = False
                    remaining_bytes -= _text_json_bytes(match_content) + 1

                if len(matches) >= max_results:
                    truncated = True
                    scanned_files = snapshot_index + 1
                    break
    finally:
        content_stack.close()

    return matches, remaining_bytes, truncated, scanned_files


def _failed(error: str) -> dict:
    """组装搜索操作的处理提示。"""
    return {"status": "failed", "operation": "grep", "error": error}


def _search(request: dict) -> dict:
    """解析检索选项并汇总各批次匹配和扫描统计。"""
    target = Path(request["target"])
    pattern = request["pattern"]
    recursive = request.get("recursive", True)
    include = request.get("include")
    exclude = request.get("exclude")
    ignore_case = request.get("ignore_case", False)
    context_lines = request.get("context_lines", 2)
    max_results = request.get("max_results", 100)
    before_chars = request.get("before_chars")
    after_chars = request.get("after_chars")
    workspace = Path(request["workspace"])
    internal_root = Path(request["internal_root"])

    flags = re.MULTILINE
    if ignore_case:
        flags |= re.IGNORECASE
    regex = re.compile(pattern, flags)

    result = {
        "status": "success",
        "operation": "grep",
        "path": str(target),
        "instruction": t(MSG_FILE_TOOL_GREP_CONTENT_OMITTED),
        "files_scanned": sys.maxsize,
        "matched_file_count": max_results,
        "match_count": max_results,
        "truncated": False,
        "matches": [],
    }
    remaining_bytes = FILE_TOOL_GREP_MAX_OUTPUT_BYTES - _json_size(result)
    matches: list[dict] = []
    matched_files: set[str] = set()
    files_scanned = 0
    truncated = False

    candidates = _iter_files(
        target,
        recursive=recursive,
        include=include,
        exclude=exclude,
        internal_root=internal_root,
    )
    batches = _iter_snapshot_batches(candidates, workspace)
    with closing(batches) as batch_iterator:
        for batch in batch_iterator:
            batch_matches, remaining_bytes, batch_truncated, batch_scanned = _process_batch(
                batch,
                regex,
                context_lines=context_lines,
                before_chars=before_chars,
                after_chars=after_chars,
                remaining_bytes=remaining_bytes,
                max_results=max_results - len(matches),
                has_previous_matches=bool(matches),
            )
            files_scanned += batch_scanned
            matches.extend(batch_matches)
            for match in batch_matches:
                matched_files.add(match["path"])
            batch_matches.clear()
            if batch_truncated:
                truncated = True
                break

    result.update(
        {
            "files_scanned": files_scanned,
            "matched_file_count": len(matched_files),
            "match_count": len(matches),
            "truncated": truncated,
            "matches": matches,
        }
    )
    if not any(match["content_omitted"] for match in matches):
        result.pop("instruction")
    if _json_size(result) > FILE_TOOL_GREP_MAX_OUTPUT_BYTES:
        return _failed(t(ERR_FILE_TOOL_SEARCH_FAILED, error="result exceeds 65536-byte JSON limit"))
    return result


def run_search(request: dict) -> dict:
    """在指定语言上下文中执行检索并转换处理提示。"""
    locale_token = set_current_locale(request.get("locale"))
    try:
        return _search(request)
    except re.error as exc:
        return _failed(t(ERR_FILE_TOOL_REGEX_INVALID, error=str(exc)))
    except FileNotFoundError as exc:
        return _failed(str(exc))
    except RuntimeError as exc:
        return _failed(str(exc))
    except (OSError, TypeError, ValueError) as exc:
        return _failed(t(ERR_FILE_TOOL_SEARCH_FAILED, error=str(exc)))
    finally:
        reset_current_locale(locale_token)


def _truncate_error(payload: dict, error: str) -> str:
    """按整体响应预算裁剪搜索提示文本。"""
    truncated_payload = {**payload, "error": "", "error_truncated": True}
    shell_bytes = _json_size(truncated_payload)
    max_error_chars = max(0, (FILE_TOOL_GREP_MAX_OUTPUT_BYTES - shell_bytes) // 6)
    truncated_payload["error"] = error[:max_error_chars]
    return json.dumps(truncated_payload, ensure_ascii=False)


def _dump_failed(payload: dict) -> str:
    """序列化搜索提示并在需要时按响应预算裁剪。"""
    error = str(payload.get("error", ""))
    error_length = len(error)
    serialized = None
    if error_length <= FILE_TOOL_GREP_MAX_OUTPUT_BYTES:
        serialized = json.dumps(payload, ensure_ascii=False)
    if serialized is not None and len(serialized.encode("utf-8")) <= FILE_TOOL_GREP_MAX_OUTPUT_BYTES:
        return serialized
    return _truncate_error(payload, error)


def _dump(payload: dict) -> str:
    """序列化搜索结果并核验整体输出字节数。"""
    if payload.get("status") == "failed" and payload.get("operation") == "grep":
        return _dump_failed(payload)

    serialized = json.dumps(payload, ensure_ascii=False)
    if len(serialized.encode("utf-8")) <= FILE_TOOL_GREP_MAX_OUTPUT_BYTES:
        return serialized
    error_result = _failed(t(ERR_FILE_TOOL_SEARCH_FAILED, error="result exceeds 65536-byte JSON limit"))
    return _dump_failed(error_result)


def _main() -> None:
    """从标准输入读取请求并向标准输出交付搜索结果。"""
    request = json.load(sys.stdin.buffer)
    result = run_search(request)
    sys.stdout.buffer.write(_dump(result).encode("utf-8"))


if __name__ == "__main__":
    _main()
