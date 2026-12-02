import json
import re
from bisect import bisect_right
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.core.utils.file_tool_search_backend as search_backend
from app.core.tools.file_tool import FileToolExecutor
from app.core.utils.file_tool_search_worker import run_search

_SEPARATORS = [
    ("\n", "lf", {}),
    ("\r\n", "crlf", {"before_chars": 2}),
    ("\r", "cr", {"before_chars": 0}),
    ("\v", "vertical-tab", {"after_chars": 3}),
    ("\f", "form-feed", {"before_chars": 2, "after_chars": 1}),
    ("\x1c", "file-separator", {}),
    ("\x1d", "group-separator", {}),
    ("\x1e", "record-separator", {}),
    ("\x85", "nel", {}),
    ("\u2028", "line-separator", {}),
    ("\u2029", "paragraph-separator", {}),
]


def _executor(tmp_path):
    executor = FileToolExecutor(project_root=str(tmp_path), uid="file-search")
    executor.set_config(SimpleNamespace(tool=SimpleNamespace(allowed_operation_dirs=[str(tmp_path)])))
    return executor


def _search_request(target, workspace, internal_root, pattern, **options):
    request = {
        "target": str(target),
        "pattern": pattern,
        "recursive": True,
        "include": None,
        "exclude": None,
        "ignore_case": False,
        "context_lines": 0,
        "max_results": 100,
        "before_chars": None,
        "after_chars": None,
        "workspace": str(workspace),
        "internal_root": str(internal_root),
        "locale": "en",
    }
    request.update(options)
    return request


def _record_ripgrep_commands(monkeypatch):
    commands = []
    original_popen = search_backend.subprocess.Popen

    def _recording_popen(command, *args, **kwargs):
        commands.append(list(command))
        return original_popen(command, *args, **kwargs)

    monkeypatch.setattr(search_backend.subprocess, "Popen", _recording_popen)
    return commands


def _numbered_content(lines, start_line, end_line):
    if start_line > end_line:
        return ""
    return "\n".join(f"{number}: {lines[number - 1]}" for number in range(start_line, end_line + 1))


def _reference_matches(path, source, pattern, *, ignore_case, context_lines, snippet_options):
    text = source.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    flags = re.MULTILINE
    if ignore_case:
        flags |= re.IGNORECASE
    regex = re.compile(pattern, flags)
    lines = text.splitlines()
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line) + 1)

    matches = []
    snippet_mode = bool(snippet_options)
    for match in regex.finditer(text):
        match_start = match.start()
        match_end = match.end()
        start_line = bisect_right(line_starts, match_start)
        end_position = max(match_start, match_end - 1)
        end_line = bisect_right(line_starts, end_position)
        start_column = match_start - line_starts[start_line - 1] + 1
        end_column = end_position - line_starts[end_line - 1] + 1

        if snippet_mode:
            snippet_start = max(0, match_start - snippet_options.get("before_chars", 0))
            snippet_end = min(len(text), match_end + snippet_options.get("after_chars", 0))
            context_start = bisect_right(line_starts, snippet_start)
            snippet_end_position = max(snippet_start, snippet_end - 1)
            context_end = bisect_right(line_starts, snippet_end_position)
            content = text[snippet_start:snippet_end]
        else:
            context_start = max(1, start_line - context_lines)
            context_end = min(len(lines), end_line + context_lines)
            content = _numbered_content(lines, context_start, context_end)

        matches.append(
            {
                "path": str(path),
                "start_line": start_line,
                "end_line": end_line,
                "start_column": start_column,
                "end_column": end_column,
                "context_start_line": context_start,
                "context_end_line": context_end,
                "content": content,
                "content_omitted": False,
            }
        )
    return matches


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "pattern", "ignore_case", "context_lines", "snippet_options"),
    [
        pytest.param("before needle after\nsecond line", "needle", False, 1, {}, id="english-literal"),
        pytest.param("前\U0001f642\nEnglish needle\n后", "\U0001f642\nEnglish", False, 1, {"before_chars": 1, "after_chars": 2}, id="chinese-emoji-cross-line"),
        pytest.param("\x00left needle right\x00", "needle", False, 0, {}, id="nul-byte"),
        pytest.param("\ufeffBOM needle tail", r"^BOM|needle", False, 0, {}, id="leading-bom"),
        *[pytest.param(f"before{separator}needle{separator}after", "needle", False, 1, snippet_options, id=f"separator-{name}") for separator, name, snippet_options in _SEPARATORS],
        pytest.param("x A7 B42 a9", r"[A-Z]\d+", False, 0, {}, id="character-class"),
        pytest.param("abbbc abb c abbc", r"ab{2,3}c", False, 0, {}, id="quantifier"),
        pytest.param("cat dog bird", r"(?:cat|dog)", False, 0, {}, id="branch"),
        pytest.param("needle\nother\nneedle", r"^needle$", False, 1, {}, id="multiline-anchors"),
        pytest.param("start\nstart", r"\Astart", False, 0, {}, id="absolute-start"),
        pytest.param("start\nend", r"end\Z", False, 0, {}, id="absolute-end"),
        pytest.param("头甲\n乙尾", "甲\n乙", False, 0, {"before_chars": 2, "after_chars": 2}, id="literal-cross-line"),
        pytest.param("abc needle后", r"needle(?=后)", False, 0, {"after_chars": 1}, id="fixed-lookahead"),
        pytest.param("前needle middle", r"(?<=前)needle", False, 0, {"before_chars": 1}, id="fixed-lookbehind"),
        pytest.param("前needle后", r"(?<=前)needle(?=后)", False, 0, {}, id="fixed-lookaround-pair"),
        pytest.param("echo-echo echo-end", r"(?P<word>\w+)-(?P=word)", False, 0, {}, id="capture-reference"),
        pytest.param("ab c a", r"(a)?(?(1)b|c)", False, 0, {}, id="conditional-branch"),
        pytest.param("汉字 café_2", r"\w+", False, 0, {}, id="unicode-word"),
        pytest.param("a\u2003b a\tb", r"a\sb", False, 0, {}, id="unicode-whitespace"),
        pytest.param("x٢３8", r"\d+", False, 0, {}, id="unicode-digits"),
        pytest.param("I i İ ı ſ s K k", r"i|s|k", True, 0, {}, id="unicode-ignore-case-folds"),
        pytest.param("a\nb aXb", r"(?s)a.b", False, 0, {}, id="dotall"),
        pytest.param("AB ab Ab", r"(?i:ab)", False, 0, {}, id="local-ignore-case"),
        pytest.param("a", r"a{1000000}", False, 0, {}, id="large-valid-quantifier-no-match"),
        pytest.param("a", "a" * 40_000, False, 0, {}, id="long-pattern-argv-fallback"),
        pytest.param("中a\n", r".*?", False, 0, {}, id="lazy-zero-and-nonempty-reference-semantics"),
        pytest.param("a\nb\n", r"^", False, 0, {}, id="zero-width-line-start"),
        pytest.param("a\nb\n", r"$", False, 0, {}, id="zero-width-line-end-trailing-newline"),
        pytest.param("tail\n", r"\Z", False, 1, {}, id="zero-width-absolute-end-trailing-newline"),
        pytest.param("a a\na", r"(?=a)", False, 0, {}, id="zero-width-lookahead"),
        pytest.param("", r"^", False, 0, {}, id="empty-file-start"),
        pytest.param("", r"$", False, 0, {}, id="empty-file-end"),
        pytest.param("", r"(?=)", False, 0, {}, id="empty-file-lookahead"),
    ],
)
async def test_file_search_matches_python_multiline_reference_for_small_texts(
    tmp_path,
    source,
    pattern,
    ignore_case,
    context_lines,
    snippet_options,
):
    target = tmp_path / "sample.txt"
    target.write_bytes(source.encode("utf-8"))
    executor = _executor(tmp_path)

    raw_result = await executor.execute(
        operation="grep",
        path=str(target),
        pattern=pattern,
        ignore_case=ignore_case,
        context_lines=context_lines,
        **snippet_options,
    )
    result = json.loads(raw_result)
    expected = _reference_matches(
        target.resolve(),
        source,
        pattern,
        ignore_case=ignore_case,
        context_lines=context_lines,
        snippet_options=snippet_options,
    )

    assert len(raw_result.encode("utf-8")) <= 65536
    assert result["status"] == "success"
    assert result["files_scanned"] == 1
    assert result["matched_file_count"] == int(bool(expected))
    assert result["match_count"] == len(expected)
    assert result["truncated"] is False
    assert result["matches"] == expected
    assert all(match["content_omitted"] is False for match in result["matches"])
    assert "instruction" not in result


@pytest.mark.asyncio
async def test_file_search_preserves_large_unicode_line_positions_and_finite_snippets(tmp_path):
    target = tmp_path / "large-unicode-line.txt"
    prefix = "界" * 350_000
    middle = "\U0001f642abc"
    suffix = "末" * 350_000
    line = prefix + "needle" + middle + "needle" + suffix
    target.write_text(line, encoding="utf-8")
    executor = _executor(tmp_path)

    raw_omitted = await executor.execute(operation="grep", path=str(target), pattern="needle", context_lines=0)
    omitted = json.loads(raw_omitted)
    first_start = len(prefix)
    second_start = first_start + len("needle") + len(middle)

    assert target.stat().st_size > 1_000_000
    assert len(raw_omitted.encode("utf-8")) <= 65536
    assert omitted["status"] == "success"
    assert omitted["match_count"] == 2
    assert omitted["truncated"] is False
    assert [(match["start_line"], match["end_line"], match["start_column"], match["end_column"]) for match in omitted["matches"]] == [(1, 1, first_start + 1, first_start + 6), (1, 1, second_start + 1, second_start + 6)]
    assert all(match["content"] == "" and match["content_omitted"] is True for match in omitted["matches"])

    before_chars = 3
    after_chars = 2
    raw_snippets = await executor.execute(
        operation="grep",
        path=str(target),
        pattern="needle",
        context_lines=0,
        before_chars=before_chars,
        after_chars=after_chars,
    )
    snippets = json.loads(raw_snippets)
    starts = [first_start, second_start]
    ends = [start + len("needle") for start in starts]
    expected_content = [line[start - before_chars : end + after_chars] for start, end in zip(starts, ends)]

    assert len(raw_snippets.encode("utf-8")) <= 65536
    assert snippets["status"] == "success"
    assert [match["content"] for match in snippets["matches"]] == expected_content
    assert all(match["context_start_line"] == 1 and match["context_end_line"] == 1 for match in snippets["matches"])
    assert all(match["content_omitted"] is False for match in snippets["matches"])


@pytest.mark.asyncio
async def test_file_search_scans_long_escaped_ripgrep_json_line_without_false_match_fields(tmp_path):
    target = tmp_path / "long-escaped-line.txt"
    fake_json = '"start":111,"end":999' + "\\" + "\x01"
    prefix = fake_json * 50_000
    tail = '"quoted" ' + "\\" + "\x02" + "needle end"
    source = prefix + tail
    target.write_text(source, encoding="utf-8")
    executor = _executor(tmp_path)
    before_chars = 7
    after_chars = 4

    raw_result = await executor.execute(
        operation="grep",
        path=str(target),
        pattern="needle",
        context_lines=0,
        before_chars=before_chars,
        after_chars=after_chars,
    )
    result = json.loads(raw_result)
    match = result["matches"][0]
    needle_start = source.index("needle")
    needle_end = needle_start + len("needle")

    assert target.stat().st_size > 1_000_000
    assert len(raw_result.encode("utf-8")) <= 65536
    assert result["status"] == "success"
    assert result["match_count"] == 1
    assert result["truncated"] is False
    assert match["path"] == str(target.resolve())
    assert (match["start_line"], match["end_line"]) == (1, 1)
    assert (match["start_column"], match["end_column"]) == (needle_start + 1, needle_end)
    assert (match["context_start_line"], match["context_end_line"]) == (1, 1)
    assert match["content"] == source[needle_start - before_chars : needle_end + after_chars]
    assert match["content_omitted"] is False


@pytest.mark.asyncio
async def test_file_search_omits_entire_megabyte_match_but_keeps_end_column(tmp_path):
    target = tmp_path / "whole-match.txt"
    body = "界\U0001f642abc" * 120_000
    target.write_text(body, encoding="utf-8")
    executor = _executor(tmp_path)

    raw_result = await executor.execute(
        operation="grep",
        path=str(target),
        pattern=r".+",
        before_chars=0,
        after_chars=0,
    )
    result = json.loads(raw_result)

    assert target.stat().st_size > 1_000_000
    assert len(raw_result.encode("utf-8")) <= 65536
    assert result["status"] == "success"
    assert result["match_count"] == 1
    assert result["truncated"] is False
    assert result["matches"][0]["start_line"] == 1
    assert result["matches"][0]["end_line"] == 1
    assert result["matches"][0]["start_column"] == 1
    assert result["matches"][0]["end_column"] == len(body)
    assert result["matches"][0]["content"] == ""
    assert result["matches"][0]["content_omitted"] is True


@pytest.mark.asyncio
async def test_file_search_max_results_truncates_match_entries_on_one_line(tmp_path):
    target = tmp_path / "many-matches.txt"
    source = "needle needle needle"
    target.write_text(source, encoding="utf-8")
    executor = _executor(tmp_path)

    raw_result = await executor.execute(
        operation="grep",
        path=str(target),
        pattern="needle",
        context_lines=0,
        max_results=2,
    )
    result = json.loads(raw_result)
    expected = _reference_matches(
        target.resolve(),
        source,
        "needle",
        ignore_case=False,
        context_lines=0,
        snippet_options={},
    )[:2]

    assert len(raw_result.encode("utf-8")) <= 65536
    assert result["status"] == "success"
    assert result["match_count"] == 2
    assert result["matches"] == expected
    assert result["truncated"] is True


@pytest.mark.asyncio
async def test_file_search_bounds_cumulative_escaped_multifile_output(tmp_path):
    root = tmp_path / "escaped-matches"
    root.mkdir()
    file_count = 100
    for index in range(file_count):
        (root / f"match-{index:03}.txt").write_text("needle" + "\x01" * 2400, encoding="utf-8")
    executor = _executor(tmp_path)

    raw_result = await executor.execute(operation="grep", path=str(root), pattern="needle", context_lines=0)
    result = json.loads(raw_result)

    assert len(raw_result.encode("utf-8")) <= 65536
    assert len(raw_result.encode("utf-8")) > 50 * 1024
    assert result["status"] == "success"
    assert result["truncated"] is True
    assert 1 < result["match_count"] < file_count
    assert result["match_count"] == len(result["matches"])
    assert result["matched_file_count"] == len({match["path"] for match in result["matches"]})
    assert any(not match["content_omitted"] for match in result["matches"])
    assert any(match["content_omitted"] for match in result["matches"])


@pytest.mark.asyncio
async def test_file_search_keeps_hidden_ignore_exclude_and_nonrecursive_file_rules(tmp_path):
    root = tmp_path / "search-tree"
    hidden_dir = root / ".hidden"
    nested_dir = root / "nested"
    hidden_dir.mkdir(parents=True)
    nested_dir.mkdir()
    (root / ".gitignore").write_text("needle\nignored.txt\n", encoding="utf-8")
    (root / ".hidden.txt").write_text("needle\n", encoding="utf-8")
    (root / "ignored.txt").write_text("needle\n", encoding="utf-8")
    (root / "visible.txt").write_text("needle\n", encoding="utf-8")
    (root / "no-match.txt").write_text("nothing\n", encoding="utf-8")
    (root / "invalid-utf8.txt").write_bytes(b"needle\xff\n")
    (hidden_dir / "secret.txt").write_text("needle\n", encoding="utf-8")
    (nested_dir / "child.txt").write_text("needle\n", encoding="utf-8")
    executor = _executor(tmp_path)

    raw_default = await executor.execute(operation="grep", path=str(root), pattern="needle")
    default = json.loads(raw_default)
    raw_excluded = await executor.execute(operation="grep", path=str(root), pattern="needle", exclude=["ignored.txt"])
    excluded = json.loads(raw_excluded)
    raw_nonrecursive = await executor.execute(operation="grep", path=str(root), pattern="needle", recursive=False)
    nonrecursive = json.loads(raw_nonrecursive)
    raw_included = await executor.execute(operation="grep", path=str(root), pattern="needle", include=["*.txt"])
    included = json.loads(raw_included)

    expected_default_paths = {
        str((root / ".gitignore").resolve()),
        str((root / ".hidden.txt").resolve()),
        str((root / "ignored.txt").resolve()),
        str((root / "visible.txt").resolve()),
        str((hidden_dir / "secret.txt").resolve()),
        str((nested_dir / "child.txt").resolve()),
    }
    assert len(raw_default.encode("utf-8")) <= 65536
    assert default["status"] == "success"
    assert default["files_scanned"] == 7
    assert {match["path"] for match in default["matches"]} == expected_default_paths
    assert default["match_count"] == len(expected_default_paths)

    assert len(raw_excluded.encode("utf-8")) <= 65536
    assert excluded["status"] == "success"
    assert excluded["files_scanned"] == 6
    assert {match["path"] for match in excluded["matches"]} == expected_default_paths - {str((root / "ignored.txt").resolve())}

    assert len(raw_nonrecursive.encode("utf-8")) <= 65536
    assert nonrecursive["status"] == "success"
    assert nonrecursive["files_scanned"] == 5
    assert {match["path"] for match in nonrecursive["matches"]} == {
        str((root / ".gitignore").resolve()),
        str((root / ".hidden.txt").resolve()),
        str((root / "ignored.txt").resolve()),
        str((root / "visible.txt").resolve()),
    }

    assert len(raw_included.encode("utf-8")) <= 65536
    assert included["status"] == "success"
    assert included["files_scanned"] == 6
    assert {match["path"] for match in included["matches"]} == expected_default_paths - {str((root / ".gitignore").resolve())}


def test_file_search_batches_many_files_through_real_ripgrep(tmp_path, monkeypatch):
    target = tmp_path / "batch-target"
    workspace = tmp_path / "batch-workspace"
    internal_root = tmp_path / "internal-search-root"
    target.mkdir()
    workspace.mkdir()
    internal_root.mkdir()
    for index in range(129):
        (target / f"file-{index:03}.txt").write_text(f"ordinary content {index}\n", encoding="utf-8")
    commands = _record_ripgrep_commands(monkeypatch)

    result = run_search(_search_request(target, workspace, internal_root, "absent-needle"))

    assert result["status"] == "success"
    assert result["files_scanned"] == 129
    assert result["matched_file_count"] == 0
    assert result["match_count"] == 0
    assert result["matches"] == []
    assert len(commands) == 3
    snapshot_counts = []
    for command in commands:
        assert Path(command[0]).name.casefold() in {"rg", "rg.exe"}
        snapshot_args = command[command.index("--") + 1 :]
        snapshot_counts.append(len(snapshot_args))
        assert all(Path(argument).name == argument and len(argument) <= 32 for argument in snapshot_args)
    assert snapshot_counts == [64, 64, 1]
    assert list(workspace.iterdir()) == []


@pytest.mark.asyncio
async def test_file_search_early_max_results_counts_only_through_match_across_batches(tmp_path):
    target = tmp_path / "early-stop-target"
    target.mkdir()
    for index in range(130):
        (target / f"file-{index:03}.txt").write_text(f"ordinary content {index}\n", encoding="utf-8")
    ordered_files = list(target.rglob("*"))
    assert len(ordered_files) == 130
    expected_path = ordered_files[69]
    expected_path.write_text("needle\n", encoding="utf-8")
    executor = _executor(tmp_path)

    raw_result = await executor.execute(
        operation="grep",
        path=str(target),
        pattern="needle",
        context_lines=0,
        max_results=1,
    )
    result = json.loads(raw_result)

    assert result["status"] == "success"
    assert result["files_scanned"] == 70
    assert result["matched_file_count"] == 1
    assert result["match_count"] == 1
    assert result["truncated"] is True
    assert result["matches"][0]["path"] == str(expected_path.resolve())
    assert result["matches"][0]["content"] == "1: needle"
    assert result["matches"][0]["content_omitted"] is False


def test_file_search_directory_excludes_internal_root_snapshots(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("needle in source\n", encoding="utf-8")
    internal_root = tmp_path / "monolight-file-search"
    workspace = internal_root / "current-hash" / "workspace"
    stale_workspace = internal_root / "other-hash" / "workspace"
    workspace.mkdir(parents=True)
    stale_workspace.mkdir(parents=True)
    stale_snapshot = stale_workspace / "00000000000000000000.txt"
    stale_content = "needle in stale snapshot\n"
    stale_snapshot.write_text(stale_content, encoding="utf-8")

    result = run_search(_search_request(tmp_path, workspace, internal_root, "needle"))

    assert result["status"] == "success"
    assert result["files_scanned"] == 1
    assert result["matched_file_count"] == 1
    assert result["match_count"] == 1
    assert [match["path"] for match in result["matches"]] == [str(source.resolve())]
    assert result["matches"][0]["content"] == "1: needle in source"
    assert stale_snapshot.read_text(encoding="utf-8") == stale_content


@pytest.mark.parametrize("failure_point", ["stat", "open"], ids=["candidate-stat", "candidate-open"])
@pytest.mark.parametrize("max_results", [1, 2], ids=["stop-at-first", "continue-after-first"])
def test_file_search_defers_later_file_errors_until_pending_matches_are_searched(tmp_path, monkeypatch, failure_point, max_results):
    target = tmp_path / "deferred-error-target"
    workspace = tmp_path / "deferred-error-workspace"
    internal_root = tmp_path / "deferred-error-internal-root"
    target.mkdir()
    workspace.mkdir()
    internal_root.mkdir()
    (target / "file-a.txt").write_text("ordinary content\n", encoding="utf-8")
    (target / "file-b.txt").write_text("ordinary content\n", encoding="utf-8")
    ordered_files = list(target.rglob("*"))
    assert len(ordered_files) == 2
    first_file, later_file = ordered_files
    first_file.write_text("needle\n", encoding="utf-8")
    later_file.write_text("ordinary content\n", encoding="utf-8")

    if failure_point == "stat":
        original_stat = Path.stat

        def _failing_stat(path, *args, **kwargs):
            if path == later_file:
                raise PermissionError("later-file-unreadable")
            return original_stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", _failing_stat)
    else:
        original_open = Path.open

        def _failing_open(path, mode="r", *args, **kwargs):
            if path == later_file and mode == "rb":
                raise PermissionError("later-file-unreadable")
            return original_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", _failing_open)

    result = run_search(_search_request(target, workspace, internal_root, "needle", max_results=max_results))

    if max_results == 1:
        assert result["status"] == "success"
        assert result["files_scanned"] == 1
        assert result["matched_file_count"] == 1
        assert result["match_count"] == 1
        assert result["truncated"] is True
        assert result["matches"][0]["path"] == str(first_file.resolve())
        assert result["matches"][0]["content"] == "1: needle"
        assert result["matches"][0]["content_omitted"] is False
    else:
        assert result["status"] == "failed"
        assert "later-file-unreadable" in result["error"]
    assert list(workspace.iterdir()) == []
