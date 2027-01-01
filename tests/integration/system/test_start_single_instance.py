import asyncio
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

import start

_TIMEOUT = 30

_CHILD_SCRIPT = """\
import start
import json
import sys
from pathlib import Path

start.DATA_DIR = Path(sys.argv[1])
start.load_start_config = lambda: start.StartConfig(host="127.0.0.1", port=8000, web_workers=1)

def _services(_config):
    print(json.dumps("ready"), flush=True)
    if sys.stdin.readline().strip() == "fail":
        raise RuntimeError("controlled service failure")
    return 17

start._run_services = _services
try:
    result = start.run()
except RuntimeError as error:
    print(json.dumps(("failed", str(error))), flush=True)
else:
    print(json.dumps(("returned", result)), flush=True)
"""

_INITIALIZER_SCRIPT = """\
import start
import asyncio
import json
import sys
from pathlib import Path

start.DATA_DIR = Path(sys.argv[1])
mode = sys.argv[2]

async def _initialize():
    if mode == "hold":
        print(json.dumps("ready"), flush=True)
        await asyncio.to_thread(sys.stdin.readline)
        return
    print(json.dumps("initialize-entered"), flush=True)

start.initialize_system = _initialize
sys.argv = ["start.py", "--initialize-only"]
start.main()
"""


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("return", ["returned", 17]),
        ("fail", ["failed", "controlled service failure"]),
        ("terminate", None),
    ],
)
@pytest.mark.asyncio
async def test_start_excludes_other_processes_and_releases_lock(tmp_path, monkeypatch, mode, expected):
    initializations = []

    def _initialize(_environment):
        initializations.append(True)
        raise RuntimeError("controlled initialization")

    monkeypatch.setattr(start, "DATA_DIR", tmp_path)
    monkeypatch.setattr(start, "load_start_config", lambda: start.StartConfig(host="127.0.0.1", port=8000, web_workers=1))
    monkeypatch.setattr(start, "validate_dashboard_assets", lambda: None)
    monkeypatch.setattr(start, "build_sqlite_environment", lambda _environment: {})
    monkeypatch.setattr(start, "run_system_initialization", _initialize)
    monkeypatch.setattr(start, "subprocess", SimpleNamespace(Popen=lambda *args, **kwargs: pytest.fail("unexpected service start")))

    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _CHILD_SCRIPT,
        str(tmp_path),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        assert process.stdout is not None
        assert process.stdin is not None
        ready = await asyncio.wait_for(process.stdout.readline(), timeout=_TIMEOUT)
        assert json.loads(ready) == "ready"
        with pytest.raises(RuntimeError) as error:
            start.run()
        assert str(error.value) == start.t(start.ERR_APPLICATION_ALREADY_RUNNING)
        assert initializations == []

        if mode == "terminate":
            process.terminate()
        if mode != "terminate":
            process.stdin.write(f"{mode}\n".encode())
            await process.stdin.drain()
            result = await asyncio.wait_for(process.stdout.readline(), timeout=_TIMEOUT)
            assert json.loads(result) == expected

        await asyncio.wait_for(process.wait(), timeout=_TIMEOUT)
        assert (process.returncode != 0) == (mode == "terminate")

        # Some FileLock implementations remove the file on release.
        (tmp_path / start.APPLICATION_LOCK_FILENAME).touch(exist_ok=True)
        with pytest.raises(RuntimeError, match="^controlled initialization$"):
            start.run()
        assert initializations == [True]
    finally:
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=_TIMEOUT)
            except TimeoutError:
                process.kill()
                await process.wait()


@pytest.mark.parametrize("mode", ["return", "terminate"])
@pytest.mark.asyncio
async def test_start_excludes_live_initializer_and_releases_its_lock(tmp_path, monkeypatch, mode):
    results = []

    def _run_process(*args, **kwargs):
        result = subprocess.run(*args, **kwargs, capture_output=True, text=True, timeout=_TIMEOUT)
        results.append(result)
        return result

    def _services(_config):
        start.run_system_initialization(dict(os.environ))
        return 17

    monkeypatch.setattr(start, "DATA_DIR", tmp_path)
    monkeypatch.setattr(start, "load_start_config", lambda: start.StartConfig(host="127.0.0.1", port=8000, web_workers=1))
    monkeypatch.setattr(start, "build_initialize_command", lambda: [sys.executable, "-c", _INITIALIZER_SCRIPT, str(tmp_path), "probe"])
    monkeypatch.setattr(start, "subprocess", SimpleNamespace(run=_run_process))
    monkeypatch.setattr(start, "_run_services", _services)

    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _INITIALIZER_SCRIPT,
        str(tmp_path),
        "hold",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        assert process.stdout is not None
        assert process.stdin is not None
        ready = await asyncio.wait_for(process.stdout.readline(), timeout=_TIMEOUT)
        assert json.loads(ready) == "ready"
        with pytest.raises(RuntimeError, match="System initialization exited"):
            start.run()
        assert len(results) == 1
        assert results[0].returncode != 0
        assert "initialize-entered" not in results[0].stdout

        if mode == "terminate":
            process.terminate()
        if mode != "terminate":
            process.stdin.write(b"\n")
            await asyncio.wait_for(process.stdin.drain(), timeout=_TIMEOUT)
        await asyncio.wait_for(process.wait(), timeout=_TIMEOUT)
        assert (process.returncode != 0) == (mode == "terminate")

        assert start.run() == 17
        assert len(results) == 2
        assert results[1].returncode == 0
        assert json.loads(results[1].stdout) == "initialize-entered"
    finally:
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=_TIMEOUT)
            except TimeoutError:
                process.kill()
                await asyncio.wait_for(process.wait(), timeout=_TIMEOUT)
