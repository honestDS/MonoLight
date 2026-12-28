"""
为文件检索选择可等价表达的 ripgrep 模式或 Python 正则执行，流式解析匹配位置，并以 UTF-8 字节范围交付结果。
"""

import errno
import importlib.metadata
import json
import re
import subprocess
from collections.abc import Generator, Iterator
from pathlib import Path

from app.core.constants import (
    ERR_FILE_TOOL_SEARCH_FAILED,
    ERR_FILE_TOOL_SEARCH_UNAVAILABLE,
    FILE_TOOL_READ_CHUNK_BYTES,
)
from app.core.i18n import t

_JSON_STRING_MAX_BYTES = 64
_ARRAY_ITEM = object()
_MATCH_TYPE_PATH = ("type",)
_MATCH_FILE_PATH = ("data", "path", "text")
_MATCH_OFFSET_PATH = ("data", "absolute_offset")
_SUBMATCH_ITEM_PATH = ("data", "submatches", _ARRAY_ITEM)
_SUBMATCH_START_PATH = (*_SUBMATCH_ITEM_PATH, "start")
_SUBMATCH_END_PATH = (*_SUBMATCH_ITEM_PATH, "end")
_JSON_STRING_SPECIALS = re.compile(rb'["\\]')
_JSON_SCALAR_DELIMITER = re.compile(rb"[ \t\r\n{}\[\]:,]")


def _search_failed(error: object) -> RuntimeError:
    """构建文件检索的业务处理提示。"""
    return RuntimeError(t(ERR_FILE_TOOL_SEARCH_FAILED, error=str(error)))


def _find_rg_executable() -> Path:
    """定位项目依赖提供的 ripgrep 可执行文件。"""
    try:
        package = importlib.metadata.distribution("ripgrep-bin")
    except importlib.metadata.PackageNotFoundError:
        raise FileNotFoundError(t(ERR_FILE_TOOL_SEARCH_UNAVAILABLE)) from None

    for entry in package.files or ():
        parts = tuple(part.casefold() for part in entry.as_posix().replace("\\", "/").split("/"))
        if parts[-2:] not in (("scripts", "rg.exe"), ("bin", "rg")):
            continue
        executable = Path(package.locate_file(entry))
        if executable.is_file():
            return executable

    raise FileNotFoundError(t(ERR_FILE_TOOL_SEARCH_UNAVAILABLE))


def _escape_codepoint(codepoint: int) -> str | None:
    """将有效 Unicode 码点转为正则转义表达。"""
    if codepoint < 0 or codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
        return None
    return f"\\x{{{codepoint:X}}}"


def _render_class_item(opcode: object, argument: object, index: int) -> str | None:
    """转换字符类中的字面值、范围与取反标记。"""
    constants = re._constants
    if opcode == constants.NEGATE:
        return "" if index == 0 else None
    if opcode == constants.LITERAL:
        return _escape_codepoint(argument)
    if opcode != constants.RANGE:
        return None

    start, end = argument
    if start <= 0xDFFF and end >= 0xD800:
        return None
    escaped_start = _escape_codepoint(start)
    escaped_end = _escape_codepoint(end)
    if escaped_start is None or escaped_end is None:
        return None
    return f"{escaped_start}-{escaped_end}"


def _render_character_class(items: list[tuple[object, object]]) -> str | None:
    """组装可转换的正则字符类。"""
    constants = re._constants
    negated = bool(items and items[0][0] == constants.NEGATE)
    rendered: list[str] = []

    for index, (opcode, argument) in enumerate(items):
        part = _render_class_item(opcode, argument, index)
        if part is None:
            return None
        if opcode == constants.NEGATE:
            continue
        rendered.append(part)

    prefix = "^" if negated else ""
    return f"[{prefix}{''.join(rendered)}]"


def _render_repeat(opcode: object, argument: tuple[object, object, object], flags: int) -> str | None:
    """将重复节点转换为保留次数及匹配偏好的表达。"""
    minimum, maximum, subpattern = argument
    rendered = _render_subpattern(subpattern, flags)
    if rendered is None:
        return None

    if minimum == 0 and maximum == re._constants.MAXREPEAT:
        quantifier = "*"
    elif minimum == 1 and maximum == re._constants.MAXREPEAT:
        quantifier = "+"
    elif minimum == 0 and maximum == 1:
        quantifier = "?"
    elif maximum == re._constants.MAXREPEAT:
        quantifier = f"{{{minimum},}}"
    else:
        quantifier = f"{{{minimum},{maximum}}}"
    if opcode == re._constants.MIN_REPEAT:
        quantifier += "?"
    return f"(?:{rendered}){quantifier}"


def _render_anchor(anchor: object, flags: int) -> str | None:
    """依据多行标记转换行或文本边界。"""
    constants = re._constants
    multiline = bool(flags & re.MULTILINE)
    if anchor == constants.AT_BEGINNING:
        return "^" if multiline else r"\A"
    if anchor == constants.AT_BEGINNING_LINE:
        return "^"
    if anchor == constants.AT_BEGINNING_STRING:
        return r"\A"
    if anchor == constants.AT_END:
        return "$" if multiline else r"(?=\n?\z)"
    if anchor == constants.AT_END_LINE:
        return "$"
    if anchor == constants.AT_END_STRING:
        return r"\z"
    return None


def _render_subpattern_node(argument: object, flags: int) -> str | None:
    """转换标记保持一致的子模式分组。"""
    _, add_flags, del_flags, subpattern = argument
    if add_flags or del_flags:
        return None
    rendered = _render_subpattern(subpattern, flags)
    if rendered is None:
        return None
    return f"(?:{rendered})"


def _render_branch_node(argument: object, flags: int) -> str | None:
    """逐项转换并组合正则候选分支。"""
    _, branches = argument
    rendered_branches: list[str] = []
    for branch in branches:
        rendered = _render_subpattern(branch, flags)
        if rendered is None:
            return None
        rendered_branches.append(rendered)
    return f"(?:{'|'.join(rendered_branches)})"


def _render_assertion_node(opcode: object, argument: object, flags: int) -> str | None:
    """转换具有固定宽度的前后位置断言。"""
    direction, subpattern = argument
    minimum, maximum = subpattern.getwidth()
    if minimum != maximum:
        return None
    rendered = _render_subpattern(subpattern, flags)
    if rendered is None:
        return None
    if direction < 0:
        marker = "<=" if opcode == re._constants.ASSERT else "<!"
    else:
        marker = "=" if opcode == re._constants.ASSERT else "!"
    return f"(?{marker}{rendered})"


def _render_not_literal(argument: int) -> str | None:
    """将排除指定码点的节点转换为字符类。"""
    escaped = _escape_codepoint(argument)
    if escaped is None:
        return None
    return f"[^{escaped}]"


def _render_node(opcode: object, argument: object, flags: int) -> str | None:
    """按节点类别分派正则转换并返回对应表达。"""
    constants = re._constants
    if opcode == constants.LITERAL:
        return _escape_codepoint(argument)
    if opcode == constants.NOT_LITERAL:
        return _render_not_literal(argument)
    if opcode == constants.ANY:
        return "."
    if opcode == constants.IN:
        return _render_character_class(argument)
    if opcode == constants.SUBPATTERN:
        return _render_subpattern_node(argument, flags)
    if opcode == constants.BRANCH:
        return _render_branch_node(argument, flags)
    if opcode in (constants.MAX_REPEAT, constants.MIN_REPEAT):
        return _render_repeat(opcode, argument, flags)
    if opcode == constants.AT:
        return _render_anchor(argument, flags)
    if opcode in (constants.ASSERT, constants.ASSERT_NOT):
        return _render_assertion_node(opcode, argument, flags)
    return None


def _render_subpattern(subpattern: object, flags: int) -> str | None:
    """顺序转换子模式节点并拼接表达。"""
    rendered: list[str] = []
    for opcode, argument in subpattern:
        part = _render_node(opcode, argument, flags)
        if part is None:
            return None
        rendered.append(part)
    return "".join(rendered)


def _render_rg_pattern(regex: re.Pattern[str]) -> str | None:
    """检查正则标记与最小宽度后生成可用于 ripgrep 的模式。"""
    allowed_flags = re.UNICODE | re.MULTILINE
    if regex.flags & ~allowed_flags:
        return None

    try:
        parsed = re._parser.parse(regex.pattern, regex.flags)
        minimum, _ = parsed.getwidth()
    except (AttributeError, TypeError, ValueError, re.error):
        return None
    if minimum == 0:
        return None

    try:
        return _render_subpattern(parsed, regex.flags)
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _decode_json_string(raw: bytearray, truncated: bool) -> str | None:
    """解码完整保留的 JSON 字符串。"""
    if truncated:
        return None
    try:
        value = json.loads(b'"' + raw + b'"')
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _search_failed("invalid JSON string") from exc
    if not isinstance(value, str):
        raise _search_failed("invalid JSON string")
    return value


def _parse_json_scalar(raw: bytearray, truncated: bool) -> tuple[str, int | None]:
    """解析保留的 JSON 标量并提取整数值。"""
    if truncated:
        return "scalar", None
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _search_failed("invalid JSON scalar") from exc
    if isinstance(value, bool) or value is None:
        return "scalar", None
    if isinstance(value, int):
        return "number", value
    if isinstance(value, float):
        return "number", None
    raise _search_failed("invalid JSON scalar")


def _iter_read_chunks(stream) -> Iterator[bytes]:
    """按固定字节数分块读取子进程输出。"""
    while True:
        chunk = stream.read(FILE_TOOL_READ_CHUNK_BYTES)
        if not chunk:
            return
        yield chunk


def _retain_json_prefix(raw: bytearray, chunk: bytes, start: int, end: int, truncated: bool) -> bool:
    """按字段预算保留 JSON 字节前缀并返回裁剪情况。"""
    retained_end = min(end, start + max(0, _JSON_STRING_MAX_BYTES - len(raw)))
    raw.extend(chunk[start:retained_end])
    return truncated or retained_end < end


def _next_json_chunk(chunks: Iterator[bytes]) -> bytes:
    """取得解析当前 JSON 字段所需的下一块字节。"""
    chunk = next(chunks, None)
    if chunk is None:
        raise _search_failed("unterminated JSON string")
    return chunk


def _read_json_string(chunks: Iterator[bytes], chunk: bytes, index: int) -> tuple[str | None, bytes, int]:
    """跨块读取 JSON 字符串并按字段预算保留内容。"""
    raw = bytearray()
    truncated = False
    escaped = False

    while True:
        if index >= len(chunk):
            chunk = _next_json_chunk(chunks)
            index = 0
        if escaped:
            truncated = _retain_json_prefix(raw, chunk, index, index + 1, truncated)
            escaped = False
            index += 1
            continue

        special = _JSON_STRING_SPECIALS.search(chunk, index)
        if special is None:
            truncated = _retain_json_prefix(raw, chunk, index, len(chunk), truncated)
            index = len(chunk)
            continue

        special_index = special.start()
        truncated = _retain_json_prefix(raw, chunk, index, special_index, truncated)
        special_byte = chunk[special_index]
        index = special_index + 1
        if special_byte == ord("\\"):
            truncated = _retain_json_prefix(raw, chunk, special_index, index, truncated)
            escaped = True
            continue
        return _decode_json_string(raw, truncated), chunk, index


def _read_json_scalar(chunks: Iterator[bytes], chunk: bytes, index: int) -> tuple[str, int | None, bytes, int]:
    """跨块读取 JSON 标量并返回解析值与后续位置。"""
    raw = bytearray()
    truncated = False

    while True:
        delimiter = _JSON_SCALAR_DELIMITER.search(chunk, index)
        if delimiter is not None:
            truncated = _retain_json_prefix(raw, chunk, index, delimiter.start(), truncated)
            token_kind, value = _parse_json_scalar(raw, truncated)
            return token_kind, value, chunk, delimiter.start()

        truncated = _retain_json_prefix(raw, chunk, index, len(chunk), truncated)
        next_chunk = next(chunks, None)
        if next_chunk is None:
            token_kind, value = _parse_json_scalar(raw, truncated)
            return token_kind, value, b"", 0
        chunk = next_chunk
        index = 0


def _iter_json_tokens(stream) -> Iterator[tuple[str, object]]:
    """将子进程输出流分解为 JSON 结构与字段标记。"""
    chunks = iter(_iter_read_chunks(stream))
    chunk = next(chunks, b"")
    punctuation = {
        ord("{"): "object_start",
        ord("}"): "object_end",
        ord("["): "array_start",
        ord("]"): "array_end",
        ord(":"): "colon",
        ord(","): "comma",
    }
    whitespace = {ord(" "), ord("\t"), ord("\r"), ord("\n")}

    while chunk:
        index = 0
        while index < len(chunk):
            byte = chunk[index]
            if byte in whitespace:
                index += 1
                continue
            if byte == ord('"'):
                value, chunk, index = _read_json_string(chunks, chunk, index + 1)
                yield "string", value
                continue
            token_kind = punctuation.get(byte)
            if token_kind is not None:
                yield token_kind, None
                index += 1
                continue
            token_kind, value, chunk, index = _read_json_scalar(chunks, chunk, index)
            yield token_kind, value
        chunk = next(chunks, b"")


def _take_value_path(frames: list[dict]) -> tuple[object, ...]:
    """更新容器解析进度并取得当前值的结构路径。"""
    if not frames:
        return ()
    frame = frames[-1]
    frame["state"] = "comma"
    if frame["kind"] == "object":
        key = frame["key"]
        frame["key"] = None
        return (*frame["path"], key)
    return (*frame["path"], _ARRAY_ITEM)


def _reset_match_event(event: dict[str, object]) -> None:
    """重置当前匹配事件的路径、偏移和子匹配范围。"""
    event.update({"type": None, "file_index": None, "offset": None, "start": None, "end": None})


def _start_json_container(
    token_kind: str,
    path: tuple[object, ...],
    frames: list[dict],
    event: dict[str, object],
) -> None:
    """接入新的 JSON 容器并初始化对应匹配事件字段。"""
    if not frames:
        _reset_match_event(event)
    if token_kind == "object_start" and path == _SUBMATCH_ITEM_PATH:
        event["start"] = None
        event["end"] = None
    frame_kind = "object" if token_kind == "object_start" else "array"
    frame_state = "key" if frame_kind == "object" else "value"
    frames.append({"kind": frame_kind, "path": path, "state": frame_state, "key": None})


def _finish_json_container(frames: list[dict], event: dict[str, object]) -> None:
    """结束当前 JSON 容器并在事件完成后清理匹配状态。"""
    if not frames:
        raise _search_failed("unexpected JSON container end")
    frames.pop()
    if not frames:
        _reset_match_event(event)


def _set_frame_state(frames: list[dict], token_kind: str) -> None:
    """根据字段分隔标记推进当前容器解析位置。"""
    if not frames:
        return
    frame = frames[-1]
    if token_kind == "colon":
        frame["state"] = "value"
        return
    frame["state"] = "key" if frame["kind"] == "object" else "value"


def _iter_rg_match_spans(stream, snapshot_indices: dict[str, int]) -> Iterator[tuple[int, int, int]]:
    """从 ripgrep JSON 输出中提取文件序号与匹配字节范围。"""
    frames: list[dict] = []
    event: dict[str, object] = {}
    _reset_match_event(event)

    for token_kind, token_value in _iter_json_tokens(stream):
        if token_kind in ("object_start", "array_start"):
            path = _take_value_path(frames)
            _start_json_container(token_kind, path, frames, event)
            continue

        if token_kind in ("object_end", "array_end"):
            _finish_json_container(frames, event)
            continue

        if token_kind == "colon":
            _set_frame_state(frames, token_kind)
            continue

        if token_kind == "comma":
            _set_frame_state(frames, token_kind)
            continue

        if token_kind == "string" and frames and frames[-1]["kind"] == "object" and frames[-1]["state"] == "key":
            frames[-1]["key"] = token_value
            frames[-1]["state"] = "colon"
            continue

        path = _take_value_path(frames)
        if path == _MATCH_TYPE_PATH and token_kind == "string":
            event["type"] = token_value
            continue
        if path == _MATCH_FILE_PATH and token_kind == "string":
            try:
                event["file_index"] = snapshot_indices[token_value]
            except KeyError as exc:
                raise _search_failed("unknown ripgrep snapshot path") from exc
            continue
        if path == _MATCH_OFFSET_PATH and token_kind == "number":
            event["offset"] = token_value
            continue
        if path == _SUBMATCH_START_PATH and token_kind == "number":
            event["start"] = token_value
        elif path == _SUBMATCH_END_PATH and token_kind == "number":
            event["end"] = token_value

        if event["type"] != "match" or event["offset"] is None:
            continue
        if event["start"] is None or event["end"] is None:
            continue
        if event["file_index"] is None:
            raise _search_failed("missing ripgrep snapshot path")
        yield event["file_index"], event["offset"] + event["start"], event["offset"] + event["end"]
        event["start"] = None
        event["end"] = None


def _advance_utf8_bytes(text: str, start: int, end: int, byte_offset: int) -> int:
    """将给定字符区间换算为累计 UTF-8 字节位置。"""
    position = start
    while position < end:
        next_position = min(position + FILE_TOOL_READ_CHUNK_BYTES, end)
        byte_offset += len(text[position:next_position].encode("utf-8"))
        position = next_position
    return byte_offset


def _iter_python_match_spans(snapshot: Path, regex: re.Pattern[str]) -> Iterator[tuple[int, int]]:
    """使用 Python 正则匹配快照并将字符位置转换为字节范围。"""
    with snapshot.open("r", encoding="utf-8", newline="") as source:
        text = source.read()

    char_cursor = 0
    byte_cursor = 0
    for match in regex.finditer(text):
        if match.start() > char_cursor:
            byte_cursor = _advance_utf8_bytes(text, char_cursor, match.start(), byte_cursor)
            char_cursor = match.start()
        match_start = byte_cursor
        if match.end() > char_cursor:
            byte_cursor = _advance_utf8_bytes(text, char_cursor, match.end(), byte_cursor)
            char_cursor = match.end()
        yield match_start, byte_cursor


def _iter_python_batch_match_spans(
    snapshots: list[Path],
    regex: re.Pattern[str],
    *,
    skip: int = 0,
) -> Iterator[tuple[int, int, int]]:
    """按快照顺序交付 Python 正则匹配范围并支持跳过已交付数量。"""
    for snapshot_index, snapshot in enumerate(snapshots):
        for start, end in _iter_python_match_spans(snapshot, regex):
            if skip:
                skip -= 1
                continue
            yield snapshot_index, start, end


def _stop_process(process: subprocess.Popen) -> None:
    """结束搜索子进程、等待回收并关闭输出管道。"""
    if process.poll() is None:
        try:
            process.terminate()
        except OSError:
            pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                pass
            process.wait()
    else:
        process.wait()

    if process.stdout is not None:
        process.stdout.close()


def _drain_stdout(stream) -> None:
    """持续读取并消费子进程剩余输出。"""
    while stream.read(FILE_TOOL_READ_CHUNK_BYTES):
        pass


def _is_argument_list_too_long(error: OSError) -> bool:
    """判断进程启动反馈是否表示参数列表超出系统限制。"""
    return error.errno == errno.E2BIG or getattr(error, "winerror", None) == 206


def _iter_ripgrep_match_spans(
    command: list[str],
    cwd: Path,
    snapshot_indices: dict[str, int],
) -> Generator[tuple[int, int, int], None, tuple[int, int] | None]:
    """启动 ripgrep 并流式交付匹配位置，返回退出信息及已交付数量。"""
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            shell=False,
        )
    except OSError as exc:
        if _is_argument_list_too_long(exc):
            return None
        raise

    match_count = 0
    parse_error = None
    try:
        if process.stdout is None:
            parse_error = _search_failed("stdout unavailable")
        else:
            try:
                for span in _iter_rg_match_spans(process.stdout, snapshot_indices):
                    match_count += 1
                    yield span
            except RuntimeError as exc:
                parse_error = exc
                _drain_stdout(process.stdout)

        return_code = process.wait()
        if return_code in (0, 1) and parse_error is not None:
            raise parse_error
        return return_code, match_count
    finally:
        _stop_process(process)


def iter_match_spans(snapshots: list[Path], regex: re.Pattern[str]) -> Iterator[tuple[int, int, int]]:
    """选择适用的正则执行方式并在需要时由 Python 衔接剩余匹配。"""
    if not snapshots:
        return

    rendered = _render_rg_pattern(regex)
    if rendered is None:
        yield from _iter_python_batch_match_spans(snapshots, regex)
        return

    executable = _find_rg_executable()
    command = [
        str(executable),
        "--no-config",
        "--engine",
        "auto",
        "--text",
        "--multiline",
        "--sort",
        "path",
        "--threads",
        "1",
        "--json",
        "--encoding",
        "utf-8",
        "--regexp",
        f"(?m){rendered}",
        "--",
    ]
    for snapshot in snapshots:
        command.append(snapshot.name)

    snapshot_indices = {snapshot.name: index for index, snapshot in enumerate(snapshots)}
    result = yield from _iter_ripgrep_match_spans(command, snapshots[0].parent, snapshot_indices)
    if result is None:
        yield from _iter_python_batch_match_spans(snapshots, regex)
        return

    return_code, match_count = result
    if return_code in (0, 1):
        return
    yield from _iter_python_batch_match_spans(snapshots, regex, skip=match_count)
