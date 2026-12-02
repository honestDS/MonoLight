import json
import tracemalloc
from types import SimpleNamespace

import pytest

from app.core.constants import FILE_TOOL_READ_CHUNK_BYTES
from app.core.tools.file_tool import FileToolExecutor
from app.core.utils.file_tool_stream import iter_normalized_chunks


def _executor(tmp_path):
    executor = FileToolExecutor(project_root=str(tmp_path), uid="file-streaming")
    executor.set_config(SimpleNamespace(tool=SimpleNamespace(allowed_operation_dirs=[str(tmp_path)])))
    return executor


async def _read(executor, target, **kwargs):
    raw_result = await executor.execute(operation="read", path=str(target), **kwargs)
    return json.loads(raw_result)


def _write_repeated_bytes(target, chunk, repetitions):
    with target.open("wb") as source:
        for _ in range(repetitions):
            source.write(chunk)


@pytest.mark.asyncio
async def test_read_stream_snapshot_ignores_appends_until_next_executor_read(tmp_path):
    target = tmp_path / "growing-log.txt"
    payload = "中文日志\U0001f642" * 1024
    initial_lines = [f"initial-{index}: {payload}" for index in range(1, 7)]
    initial_content = "\n".join(initial_lines)
    with target.open("wb") as source:
        source.write(initial_lines[0].encode("utf-8"))
        for line in initial_lines[1:]:
            source.write(b"\n")
            source.write(line.encode("utf-8"))
    assert target.stat().st_size > FILE_TOOL_READ_CHUNK_BYTES

    chunks = iter_normalized_chunks(target)
    try:
        first_chunk = next(chunks)
        assert first_chunk
        with target.open("a", encoding="utf-8", newline="") as source:
            source.write("\nnew log event")
        snapshot_content = first_chunk + "".join(chunks)
    finally:
        chunks.close()

    appended_content = "\nnew log event"
    expected_content = initial_content + appended_content
    assert snapshot_content == initial_content

    executor = _executor(tmp_path)
    start_line = len(initial_lines)
    result = await _read(executor, target, start_line=start_line)
    expected_line_count = len(expected_content.splitlines())

    assert result["status"] == "success"
    assert result["start_line"] == start_line
    assert result["end_line"] == expected_line_count
    assert result["total_lines"] == expected_line_count
    assert result["content"].startswith(f"{start_line}: initial-{start_line}: ")
    assert result["content"].endswith(f"{expected_line_count}: new log event")
    assert target.read_bytes() == expected_content.encode("utf-8")


@pytest.mark.asyncio
async def test_read_streams_eight_megabyte_single_line_with_bounded_preview(tmp_path):
    target = tmp_path / "long-line.txt"
    chunk = b"x" * FILE_TOOL_READ_CHUNK_BYTES
    _write_repeated_bytes(target, chunk, 128)
    original = target.read_bytes()
    executor = _executor(tmp_path)

    result = await _read(executor, target)

    assert result["status"] == "success"
    assert result["end_line"] == 1
    assert result["total_lines"] == 1
    assert result["truncated"] is False
    assert result["next_start_line"] is None
    assert result["omitted_lines"] == [1]
    assert result["content"].startswith("1: ")
    assert len(result["content"][3:].encode("utf-8")) <= 2048
    assert target.read_bytes() == original


@pytest.mark.asyncio
async def test_read_paginates_escaped_content_with_page_local_omission_hints(tmp_path):
    target = tmp_path / "escaped-lines.txt"
    lines = []
    for index in range(1, 111):
        lines.append(f'line-{index} "quoted" and \\\\slashes ' + "\x01" * 300)
    for index in range(111, 131):
        lines.append(f'line-{index} "quoted" and \\\\slashes ' + "\x02" * 3000)
    target.write_bytes("\n".join(lines).encode("utf-8"))
    executor = _executor(tmp_path)
    page_start = 1
    pages = []
    saw_omitted_page = False
    saw_complete_page = False

    while True:
        raw_result = await executor.execute(operation="read", path=str(target), start_line=page_start)
        result = json.loads(raw_result)
        assert len(raw_result.encode("utf-8")) <= 65536
        assert result["status"] == "success"
        assert result["start_line"] == page_start

        displayed_line_numbers = [int(line.partition(":")[0]) for line in result["content"].splitlines()]
        assert displayed_line_numbers == list(range(page_start, result["end_line"] + 1))
        expected_omitted_lines = []
        for line_number in displayed_line_numbers:
            if len(lines[line_number - 1].encode("utf-8")) > 2048:
                expected_omitted_lines.append(line_number)
        assert result.get("omitted_lines", []) == expected_omitted_lines
        assert ("instruction" in result) is bool(expected_omitted_lines)
        if expected_omitted_lines:
            assert result["instruction"]
        saw_omitted_page = saw_omitted_page or bool(expected_omitted_lines)
        saw_complete_page = saw_complete_page or not expected_omitted_lines

        if result["truncated"]:
            assert result["total_lines"] is None
            assert result["next_start_line"] == result["end_line"] + 1
        else:
            assert result["total_lines"] == len(lines)
            assert result["next_start_line"] is None
        pages.append(result)

        if result["next_start_line"] is None:
            break
        page_start = result["next_start_line"]

    assert len(pages) > 2
    assert saw_omitted_page is True
    assert saw_complete_page is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "separator",
    ["\r\n", "\r", "\n", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"],
    ids=["crlf", "cr", "lf", "vertical-tab", "form-feed", "file-separator", "group-separator", "record-separator", "nel", "line-separator", "paragraph-separator"],
)
async def test_read_normalizes_splitlines_separators_at_chunk_boundary(tmp_path, separator):
    target = tmp_path / "separators.txt"
    bom = b"\xef\xbb\xbf"
    separator_bytes = separator.encode("utf-8")
    separator_start = FILE_TOOL_READ_CHUNK_BYTES - max(1, len(separator_bytes) - 1)
    prefix_length = separator_start - len(bom)
    target.write_bytes(bom + b"x" * prefix_length + separator_bytes + "tail中\U0001f642".encode())
    executor = _executor(tmp_path)

    result = await _read(executor, target)

    assert result["status"] == "success"
    assert result["end_line"] == 2
    assert result["total_lines"] == 2
    assert result["truncated"] is False
    assert result["next_start_line"] is None
    assert result["content"] == f"1: {'x' * 2048}\n2: tail中\U0001f642"
    assert result["omitted_lines"] == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("crossing_character", ["中", "\U0001f642"], ids=["chinese", "emoji"])
async def test_read_decodes_utf8_characters_split_across_chunk_boundary(tmp_path, crossing_character):
    target = tmp_path / "utf8-boundary.txt"
    bom = b"\xef\xbb\xbf"
    encoded_character = crossing_character.encode("utf-8")
    character_start = FILE_TOOL_READ_CHUNK_BYTES - len(encoded_character) + 1
    separator_position = character_start - 1
    prefix_length = separator_position - len(bom)
    second_line = crossing_character + "中文\U0001f642"
    target.write_bytes(bom + b"x" * prefix_length + b"\n" + second_line.encode("utf-8") + b"\nend")
    executor = _executor(tmp_path)

    result = await _read(executor, target)

    assert result["status"] == "success"
    assert result["end_line"] == 3
    assert result["total_lines"] == 3
    assert result["truncated"] is False
    assert result["next_start_line"] is None
    assert result["content"] == f"1: {'x' * 2048}\n2: {second_line}\n3: end"
    assert result["omitted_lines"] == [1]


@pytest.mark.asyncio
async def test_read_caps_pages_at_two_thousand_lines_then_discovers_total_at_eof(tmp_path):
    target = tmp_path / "many-lines.txt"
    lines = [f"line-{index}" for index in range(1, 2006)]
    target.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    executor = _executor(tmp_path)

    first_page = await _read(executor, target)
    second_page = await _read(executor, target, start_line=first_page["next_start_line"])

    assert first_page["start_line"] == 1
    assert first_page["end_line"] == 2000
    assert first_page["total_lines"] is None
    assert first_page["truncated"] is True
    assert first_page["next_start_line"] == 2001
    assert [int(line.partition(":")[0]) for line in first_page["content"].splitlines()] == list(range(1, 2001))
    assert second_page["start_line"] == 2001
    assert second_page["end_line"] == 2005
    assert second_page["total_lines"] == 2005
    assert second_page["truncated"] is False
    assert second_page["next_start_line"] is None
    assert [int(line.partition(":")[0]) for line in second_page["content"].splitlines()] == list(range(2001, 2006))


@pytest.mark.asyncio
@pytest.mark.parametrize("contents", [b"", b"\xef\xbb\xbf"], ids=["empty", "bom-only"])
async def test_read_empty_and_bom_only_files_return_zero_lines(tmp_path, contents):
    target = tmp_path / "empty.txt"
    target.write_bytes(contents)
    executor = _executor(tmp_path)

    result = await _read(executor, target)

    assert result["status"] == "success"
    assert result["end_line"] == 0
    assert result["total_lines"] == 0
    assert result["truncated"] is False
    assert result["next_start_line"] is None
    assert result["content"] == ""


@pytest.mark.asyncio
async def test_read_rejects_start_line_past_nonempty_file(tmp_path):
    target = tmp_path / "short.txt"
    target.write_bytes(b"one\ntwo")
    executor = _executor(tmp_path)

    result = await _read(executor, target, start_line=3)

    assert result["status"] == "failed"
    assert result["operation"] == "read"


@pytest.mark.asyncio
async def test_read_explicit_front_range_does_not_scan_later_file_content(tmp_path):
    target = tmp_path / "early-range.txt"
    with target.open("wb") as source:
        source.write(b"first\n")
        source.write(b"x" * (FILE_TOOL_READ_CHUNK_BYTES - len(b"first\n")))
        source.write(b"\xff")
    executor = _executor(tmp_path)

    result = await _read(executor, target, start_line=1, end_line=1)

    assert target.stat().st_size > FILE_TOOL_READ_CHUNK_BYTES
    assert result["status"] == "success"
    assert result["start_line"] == 1
    assert result["end_line"] == 1
    assert result["total_lines"] is None
    assert result["truncated"] is True
    assert result["next_start_line"] == 2
    assert result["content"] == "1: first"


@pytest.mark.asyncio
async def test_read_large_file_peak_memory_stays_below_five_megabytes(tmp_path):
    target = tmp_path / "memory-bound.txt"
    _write_repeated_bytes(target, b"z" * FILE_TOOL_READ_CHUNK_BYTES, 256)
    executor = _executor(tmp_path)

    tracemalloc.start()
    try:
        raw_result = await executor.execute(operation="read", path=str(target))
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    result = json.loads(raw_result)

    assert result["status"] == "success"
    assert result["total_lines"] == 1
    assert result["omitted_lines"] == [1]
    assert peak_bytes < 5 * 1024 * 1024
