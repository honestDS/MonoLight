"""
将文件正则检索交给串行隔离的搜索子进程，控制结果大小，并在调用结束时回收进程与临时资源。
"""

import asyncio
import hashlib
import json
import os
import signal
import sys
import tempfile
from pathlib import Path

import psutil
from filelock import AsyncFileLock

from app.core.constants import (
    ERR_FILE_TOOL_GREP_OPTIONS_INVALID,
    ERR_FILE_TOOL_PATTERN_REQUIRED,
    ERR_FILE_TOOL_SEARCH_FAILED,
    FILE_TOOL_GREP_MAX_OUTPUT_BYTES,
    FILE_TOOL_READ_CHUNK_BYTES,
    FILE_TOOL_SEARCH_LOCK_FILENAME,
)
from app.core.i18n import t
from app.core.i18n.context import get_current_locale


def _failed_search(error: str) -> dict:
    """将搜索过程的处理提示组装为工具结果。"""
    return {"status": "failed", "operation": "grep", "error": t(ERR_FILE_TOOL_SEARCH_FAILED, error=error)}


async def _read_stdout(stdout: asyncio.StreamReader) -> bytes:
    """分块收集搜索子进程响应并核验整体字节预算。"""
    output = bytearray()
    while True:
        read_size = min(FILE_TOOL_READ_CHUNK_BYTES, FILE_TOOL_GREP_MAX_OUTPUT_BYTES + 1 - len(output))
        chunk = await stdout.read(read_size)
        if not chunk:
            return bytes(output)
        output.extend(chunk)
        if len(output) > FILE_TOOL_GREP_MAX_OUTPUT_BYTES:
            raise ValueError("result exceeds 65536-byte JSON limit")


def _kill_windows_process_tree(pid: int) -> None:
    """暂停 Windows 搜索进程后结束其后代与自身，并等待进程回收。"""
    try:
        worker = psutil.Process(pid)
        worker.suspend()
    except psutil.NoSuchProcess:
        return

    try:
        descendants = worker.children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []

    processes = [*reversed(descendants), worker]
    for process in processes:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            continue
    psutil.wait_procs(processes)


async def _terminate_process_tree(process: asyncio.subprocess.Process) -> None:
    """按平台结束搜索进程树并等待主进程回收。"""
    try:
        if os.name == "nt":
            await asyncio.to_thread(_kill_windows_process_tree, process.pid)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        await process.wait()


async def _await_cleanup(awaitable) -> None:
    """等待清理任务完成，并在清理后传递取消请求。"""
    cleanup_task = asyncio.ensure_future(awaitable)
    cancellation = None
    while not cleanup_task.done():
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError as exc:
            cancellation = exc
    if cancellation is not None:
        raise cancellation
    cleanup_task.result()


async def grep_files(
    target: Path,
    *,
    pattern: str | None,
    recursive: bool,
    include: list[str] | None,
    exclude: list[str] | None,
    ignore_case: bool,
    context_lines: int,
    max_results: int,
    before_chars: int | None = None,
    after_chars: int | None = None,
) -> dict:
    """校验搜索参数，协调互斥子进程检索、结果接收及调用结束后的资源清理。"""
    if not isinstance(pattern, str) or not pattern:
        return {"status": "failed", "operation": "grep", "error": t(ERR_FILE_TOOL_PATTERN_REQUIRED)}
    if (
        not isinstance(recursive, bool)
        or not isinstance(ignore_case, bool)
        or isinstance(context_lines, bool)
        or not isinstance(context_lines, int)
        or not 0 <= context_lines <= 20
        or isinstance(max_results, bool)
        or not isinstance(max_results, int)
        or not 1 <= max_results <= 1000
        or any(value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0) for value in (before_chars, after_chars))
        or (include is not None and (not isinstance(include, list) or not all(isinstance(item, str) and item for item in include)))
        or (exclude is not None and (not isinstance(exclude, list) or not all(isinstance(item, str) and item for item in exclude)))
    ):
        return {"status": "failed", "operation": "grep", "error": t(ERR_FILE_TOOL_GREP_OPTIONS_INVALID)}

    repository_root = Path(__file__).resolve().parents[4]
    root_hash = hashlib.sha256(str(repository_root).encode("utf-8")).hexdigest()[:16]
    lock_directory = Path(tempfile.gettempdir()) / "monolight-file-search" / root_hash
    try:
        await asyncio.to_thread(lock_directory.mkdir, parents=True, exist_ok=True)
    except OSError as exc:
        return _failed_search(str(exc))

    lock = AsyncFileLock(lock_directory / FILE_TOOL_SEARCH_LOCK_FILENAME, run_in_executor=False)
    try:
        async with lock:
            temporary_directory = await asyncio.to_thread(tempfile.TemporaryDirectory, dir=lock_directory)
            process = None
            try:
                request = {
                    "target": str(target),
                    "pattern": pattern,
                    "recursive": recursive,
                    "include": include,
                    "exclude": exclude,
                    "ignore_case": ignore_case,
                    "context_lines": context_lines,
                    "max_results": max_results,
                    "before_chars": before_chars,
                    "after_chars": after_chars,
                    "workspace": temporary_directory.name,
                    "internal_root": str(lock_directory.parent),
                    "locale": get_current_locale(),
                }
                request_bytes = json.dumps(request, ensure_ascii=False).encode("utf-8")
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "app.core.utils.file_tool_search_worker",
                    cwd=repository_root,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    start_new_session=os.name != "nt",
                )

                if process.stdin is None or process.stdout is None:
                    return _failed_search("search worker pipes are unavailable")

                for offset in range(0, len(request_bytes), FILE_TOOL_READ_CHUNK_BYTES):
                    process.stdin.write(request_bytes[offset : offset + FILE_TOOL_READ_CHUNK_BYTES])
                    await process.stdin.drain()
                process.stdin.close()

                try:
                    output = await _read_stdout(process.stdout)
                except ValueError as exc:
                    return _failed_search(str(exc))

                return_code = await process.wait()
                if return_code != 0:
                    return _failed_search(f"search worker exited with status {return_code}")
                if not output:
                    return _failed_search("search worker returned an empty response")

                try:
                    response = json.loads(output)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    return _failed_search(str(exc))

                if not isinstance(response, dict):
                    return _failed_search("search worker returned an invalid response")

                return response
            finally:
                try:
                    if process is not None and process.returncode is None:
                        await _await_cleanup(_terminate_process_tree(process))
                finally:
                    await _await_cleanup(asyncio.to_thread(temporary_directory.cleanup))
    except OSError as exc:
        return _failed_search(str(exc))
