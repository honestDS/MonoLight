import asyncio
import json
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

import app.core.tools.file_tool.grep as grep_module
from app.core.constants import FILE_TOOL_READ_CHUNK_BYTES
from app.core.tools.file_tool import FileToolExecutor

_WORKER_MODULE = "app.core.utils.file_tool_search_worker"
_OBSERVATION_TIMEOUT = 10
_CLEANUP_TIMEOUT = 20
_PROCESS_POLL_SECONDS = 0.01


def _executor(tmp_path):
    executor = FileToolExecutor(project_root=str(tmp_path), uid="file-search-lifecycle")
    executor.set_config(SimpleNamespace(tool=SimpleNamespace(allowed_operation_dirs=[str(tmp_path)])))
    return executor


def _write_repeated_bytes(target, chunk, repetitions):
    with target.open("wb") as destination:
        for _ in range(repetitions):
            destination.write(chunk)


def _spy_search_processes(monkeypatch):
    processes = []
    spawned = asyncio.Event()
    original_create_subprocess_exec = grep_module.asyncio.create_subprocess_exec

    async def _create_subprocess_exec(*args, **kwargs):
        process = await original_create_subprocess_exec(*args, **kwargs)
        if len(args) >= 3 and args[1:3] == ("-m", _WORKER_MODULE):
            processes.append(process)
            spawned.set()
        return process

    monkeypatch.setattr(grep_module.asyncio, "create_subprocess_exec", _create_subprocess_exec)
    return processes, spawned


def _record_snapshot_directories(monkeypatch):
    directories = []
    original_temporary_directory = grep_module.tempfile.TemporaryDirectory

    def _temporary_directory(*args, **kwargs):
        directory = original_temporary_directory(*args, **kwargs)
        directories.append(Path(directory.name))
        return directory

    monkeypatch.setattr(grep_module.tempfile, "TemporaryDirectory", _temporary_directory)
    return directories


async def _cancel_and_wait(tasks):
    for task in tasks:
        task.cancel()
    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=_CLEANUP_TIMEOUT)


def _process_tree_pids(pid):
    pids = {pid}
    try:
        descendants = psutil.Process(pid).children(recursive=True)
    except psutil.Error:
        return pids
    for descendant in descendants:
        pids.add(descendant.pid)
    return pids


async def _wait_for_pids_gone(pids):
    while any(psutil.pid_exists(pid) for pid in pids):
        await asyncio.sleep(_PROCESS_POLL_SECONDS)


def _is_ripgrep_process(process):
    try:
        executable_names = [process.name().casefold()]
        executable_names.extend(Path(argument).name.casefold() for argument in process.cmdline())
    except psutil.Error:
        return False
    return any(name in {"rg", "rg.exe"} for name in executable_names)


async def _wait_for_ripgrep(worker_pid):
    while True:
        try:
            descendants = psutil.Process(worker_pid).children(recursive=True)
        except psutil.Error:
            descendants = []
        for descendant in descendants:
            if _is_ripgrep_process(descendant):
                return descendant.pid
        await asyncio.sleep(_PROCESS_POLL_SECONDS)


def _request_process_rss(processes):
    total_rss = 0
    for child_process in processes:
        try:
            root = psutil.Process(child_process.pid)
            process_tree = [root, *root.children(recursive=True)]
        except psutil.Error:
            continue
        for process in process_tree:
            try:
                total_rss += process.memory_info().rss
            except psutil.Error:
                continue
    return total_rss


async def _sample_request_rss(task, processes):
    parent = psutil.Process()
    peak_total_rss = 0
    peak_child_rss = 0
    while not task.done():
        try:
            parent_rss = parent.memory_info().rss
        except psutil.Error:
            parent_rss = 0
        child_rss = _request_process_rss(processes)
        peak_total_rss = max(peak_total_rss, parent_rss + child_rss)
        peak_child_rss = max(peak_child_rss, child_rss)
        await asyncio.sleep(_PROCESS_POLL_SECONDS)
    return peak_total_rss, peak_child_rss


@pytest.mark.asyncio
async def test_search_cancels_queued_request_and_releases_worker_tree_and_lock(tmp_path, monkeypatch):
    first_target = tmp_path / "catastrophic-regex.txt"
    _write_repeated_bytes(first_target, b"a" * 8192, 4)
    with first_target.open("ab") as destination:
        destination.write(b"!")
    normal_target = tmp_path / "normal.txt"
    normal_target.write_text("needle", encoding="utf-8")
    executor = _executor(tmp_path)
    processes, spawned = _spy_search_processes(monkeypatch)
    snapshot_directories = _record_snapshot_directories(monkeypatch)
    original_acquire = grep_module.AsyncFileLock.acquire
    acquire_count = 0
    second_waiting_for_lock = asyncio.Event()

    async def _acquire(lock, *args, **kwargs):
        nonlocal acquire_count
        acquire_count += 1
        if acquire_count == 2:
            second_waiting_for_lock.set()
        return await original_acquire(lock, *args, **kwargs)

    monkeypatch.setattr(grep_module.AsyncFileLock, "acquire", _acquire)
    tasks = []

    try:
        first_task = asyncio.create_task(executor.execute(operation="grep", path=str(first_target), pattern=r"(?s)(a+)+$", context_lines=0))
        tasks.append(first_task)
        await asyncio.wait_for(spawned.wait(), timeout=_OBSERVATION_TIMEOUT)
        assert len(processes) == 1

        second_task = asyncio.create_task(executor.execute(operation="grep", path=str(normal_target), pattern="needle", context_lines=0))
        tasks.append(second_task)
        await asyncio.wait_for(second_waiting_for_lock.wait(), timeout=_OBSERVATION_TIMEOUT)
        assert len(processes) == 1

        second_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(second_task, timeout=_OBSERVATION_TIMEOUT)
        assert len(processes) == 1

        worker_pids = _process_tree_pids(processes[0].pid)
        first_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first_task, timeout=_CLEANUP_TIMEOUT)
        await asyncio.wait_for(_wait_for_pids_gone(worker_pids), timeout=_OBSERVATION_TIMEOUT)
        assert all(not directory.exists() for directory in snapshot_directories)

        final_task = asyncio.create_task(executor.execute(operation="grep", path=str(normal_target), pattern="needle", context_lines=0))
        tasks.append(final_task)
        raw_result = await asyncio.wait_for(final_task, timeout=_CLEANUP_TIMEOUT)
        result = json.loads(raw_result)

        assert result["status"] == "success"
        assert result["match_count"] == 1
        assert len(processes) == 2
        assert all(not directory.exists() for directory in snapshot_directories)
    finally:
        await _cancel_and_wait(tasks)


@pytest.mark.asyncio
async def test_cancelling_ripgrep_search_reaps_rg_descendant_and_snapshot(tmp_path, monkeypatch):
    target = tmp_path / "sixty-four-megabyte-line.txt"
    _write_repeated_bytes(target, b"x" * FILE_TOOL_READ_CHUNK_BYTES, 1024)
    executor = _executor(tmp_path)
    processes, spawned = _spy_search_processes(monkeypatch)
    snapshot_directories = _record_snapshot_directories(monkeypatch)
    tasks = []

    try:
        search_task = asyncio.create_task(executor.execute(operation="grep", path=str(target), pattern="x+", context_lines=0))
        tasks.append(search_task)
        await asyncio.wait_for(spawned.wait(), timeout=_OBSERVATION_TIMEOUT)
        assert len(processes) == 1

        rg_pid = await asyncio.wait_for(_wait_for_ripgrep(processes[0].pid), timeout=_OBSERVATION_TIMEOUT)
        worker_pids = _process_tree_pids(processes[0].pid)
        worker_pids.add(rg_pid)
        search_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(search_task, timeout=_CLEANUP_TIMEOUT)
        await asyncio.wait_for(_wait_for_pids_gone(worker_pids), timeout=_OBSERVATION_TIMEOUT)

        assert len(snapshot_directories) == 1
        assert all(not directory.exists() for directory in snapshot_directories)
    finally:
        await _cancel_and_wait(tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("ignore_case", [False, True], ids=["ripgrep", "python-exact"])
async def test_large_line_search_bounds_parent_memory_and_preserves_snippet(tmp_path, monkeypatch, ignore_case, record_property):
    target = tmp_path / "sixteen-megabyte-line.txt"
    prefix_length = 16 * 1024 * 1024
    _write_repeated_bytes(target, b"x" * FILE_TOOL_READ_CHUNK_BYTES, prefix_length // FILE_TOOL_READ_CHUNK_BYTES)
    with target.open("ab") as destination:
        destination.write(b"needleEND")
    executor = _executor(tmp_path)
    processes, spawned = _spy_search_processes(monkeypatch)
    snapshot_directories = _record_snapshot_directories(monkeypatch)
    tasks = []
    tracemalloc.start()
    tracemalloc.reset_peak()

    try:
        search_task = asyncio.create_task(
            executor.execute(
                operation="grep",
                path=str(target),
                pattern="needle",
                ignore_case=ignore_case,
                context_lines=0,
                before_chars=4,
                after_chars=2,
            )
        )
        tasks.append(search_task)
        await asyncio.wait_for(spawned.wait(), timeout=_OBSERVATION_TIMEOUT)
        sampler_task = asyncio.create_task(_sample_request_rss(search_task, processes))
        tasks.append(sampler_task)
        raw_result = await asyncio.wait_for(search_task, timeout=_CLEANUP_TIMEOUT)
        peak_total_rss, peak_child_rss = await asyncio.wait_for(sampler_task, timeout=_OBSERVATION_TIMEOUT)
        _, peak_traced_bytes = tracemalloc.get_traced_memory()
    finally:
        await _cancel_and_wait(tasks)
        tracemalloc.stop()

    result = json.loads(raw_result)
    match = result["matches"][0]
    match_start = prefix_length + 1
    match_end = prefix_length + len("needle")

    route = "python-exact"
    if not ignore_case:
        route = "ripgrep"
    record_property("search_backend_route", route)
    record_property("search_parent_plus_child_peak_rss_bytes", peak_total_rss)
    record_property("search_request_child_peak_rss_bytes", peak_child_rss)
    record_property("search_parent_tracemalloc_peak_bytes", peak_traced_bytes)

    assert peak_traced_bytes < 8 * 1024 * 1024
    assert len(raw_result.encode("utf-8")) <= 65536
    assert result["status"] == "success"
    assert result["files_scanned"] == 1
    assert result["matched_file_count"] == 1
    assert result["match_count"] == 1
    assert match["path"] == str(target.resolve())
    assert (match["start_line"], match["end_line"]) == (1, 1)
    assert (match["start_column"], match["end_column"]) == (match_start, match_end)
    assert match["content"] == "xxxxneedleEN"
    assert match["content_omitted"] is False
    assert len(processes) == 1
    assert len(snapshot_directories) == 1
    assert all(not directory.exists() for directory in snapshot_directories)
