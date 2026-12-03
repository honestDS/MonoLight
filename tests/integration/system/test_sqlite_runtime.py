import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from loguru import logger

import app.sqlite_runtime as sqlite_runtime
from app.core.constants import (
    ERR_SQLITE_COMPONENT_INVALID,
    ERR_SQLITE_RUNTIME_MISMATCH,
    LOG_SQLITE_BUNDLED_RUNTIME,
    LOG_SQLITE_SYSTEM_RUNTIME,
    SQLITE_BUNDLED_SOURCE_ID,
    SQLITE_BUNDLED_VERSION,
    SQLITE_COMPONENT_ENV,
)
from app.core.i18n import t
from app.core.paths import ROOT_DIR
from app.sqlite_runtime import build_sqlite_environment, validate_sqlite_version, verify_sqlite_component
from app.sqlite_runtime.platforms import detect_sqlite_component

COMPONENTS_DIR = ROOT_DIR / "app" / "sqlite_runtime" / "components"
MANIFEST_PATH = COMPONENTS_DIR / "manifest.json"
MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

IMPORT_AND_CONNECT_SCRIPT = """
import asyncio
import importlib
import json
import sys

importlib.import_module(sys.argv[1])

from app.providers.database import engine


async def inspect_connection():
    try:
        async with engine.connect() as connection:
            version, source_id = (
                await connection.exec_driver_sql(
                    "SELECT sqlite_version(), sqlite_source_id()"
                )
            ).one()
            foreign_keys = (
                await connection.exec_driver_sql("PRAGMA foreign_keys")
            ).scalar_one()
            journal_mode = (
                await connection.exec_driver_sql("PRAGMA journal_mode")
            ).scalar_one()
        import sqlite3

        return {
            "version": version,
            "source_id": source_id,
            "driver_version": sqlite3.sqlite_version,
            "foreign_keys": foreign_keys,
            "journal_mode": journal_mode,
        }
    finally:
        await engine.dispose()


print(json.dumps(asyncio.run(inspect_connection())))
"""

SYSTEM_VERSION_SCRIPT = """
import json
import sqlite3

print(json.dumps({"version": sqlite3.sqlite_version}))
"""

UNCOVERED_FALLBACK_SCRIPT = """
import json
import os
import platform
import sys

original_system = platform.system
platform.system = lambda: "UncoveredOS"
os.environ.pop(sys.argv[2], None)
try:
    import app
finally:
    platform.system = original_system

import sqlite3

with sqlite3.connect(sys.argv[1]) as connection:
    connection.execute("CREATE TABLE fallback_business (value TEXT NOT NULL)")
    connection.execute("INSERT INTO fallback_business VALUES (?)", ("available",))
    row = connection.execute("SELECT value FROM fallback_business").fetchone()
    connection_version = connection.execute("SELECT sqlite_version()").fetchone()[0]

print(
    json.dumps(
        {
            "driver_version": sqlite3.sqlite_version,
            "connection_version": connection_version,
            "row": row[0],
        }
    )
)
"""


def _child_environment(database_path: Path) -> dict[str, str]:
    environment = build_sqlite_environment(os.environ)
    environment.pop("PYTEST_CURRENT_TEST", None)
    environment["DATABASE_URL"] = f"sqlite+aiosqlite:///{database_path.resolve().as_posix()}"
    environment["PYTHONUTF8"] = "1"
    return environment


def _run_json_subprocess(
    script: str,
    *,
    environment: dict[str, str],
    arguments: tuple[str, ...] = (),
) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", script, *arguments],
        cwd=ROOT_DIR,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    output_lines = result.stdout.splitlines()
    assert output_lines, result.stderr
    try:
        return json.loads(output_lines[-1])
    except json.JSONDecodeError as error:
        pytest.fail(f"Invalid final JSON output: {error}\nstderr:\n{result.stderr}")


def _copy_component_fixture(tmp_path: Path, component: str) -> tuple[Path, Path]:
    package_dir = tmp_path / "runtime"
    components_dir = package_dir / "components"
    component_metadata = MANIFEST["components"][component]
    component_path = components_dir / component / component_metadata["file"]
    component_path.parent.mkdir(parents=True)
    shutil.copyfile(MANIFEST_PATH, components_dir / "manifest.json")
    shutil.copyfile(COMPONENTS_DIR / component / component_metadata["file"], component_path)
    return package_dir, component_path


@pytest.mark.parametrize("component", tuple(MANIFEST["components"]))
def test_manifest_sqlite_components_are_accepted(component: str) -> None:
    verified_path = verify_sqlite_component(component)

    expected_path = (COMPONENTS_DIR / component / MANIFEST["components"][component]["file"]).resolve()
    assert verified_path == expected_path


@pytest.mark.parametrize("damage", ("modified", "deleted", "manifest"))
def test_sqlite_component_verification_rejects_damaged_copies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    component = "windows-x86_64"
    package_dir, component_path = _copy_component_fixture(tmp_path, component)
    manifest_path = package_dir / "components" / "manifest.json"

    if damage == "modified":
        component_bytes = bytearray(component_path.read_bytes())
        component_bytes[0] ^= 1
        component_path.write_bytes(component_bytes)
    elif damage == "deleted":
        component_path.unlink()
    else:
        bad_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        bad_manifest["version"] = "invalid"
        manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")

    monkeypatch.setattr(sqlite_runtime, "__file__", str(package_dir / "__init__.py"))
    with pytest.raises(RuntimeError) as error:
        verify_sqlite_component(component)

    assert str(error.value) == t(ERR_SQLITE_COMPONENT_INVALID, component=component)


@pytest.mark.parametrize(
    "module_name",
    (
        "start",
        "main",
        "app.workers.general",
        "app.workers.memory",
        "app.workers.terminal",
        "app.workers.background_task",
        "app.workers.message_platform",
        "app.workers.session_reply",
        "app.providers.vector.chroma",
    ),
)
def test_entrypoint_import_uses_verified_sqlite_runtime(
    tmp_path: Path,
    module_name: str,
) -> None:
    environment = _child_environment(tmp_path / "entrypoint.sqlite3")
    runtime = _run_json_subprocess(
        IMPORT_AND_CONNECT_SCRIPT,
        environment=environment,
        arguments=(module_name,),
    )

    component = detect_sqlite_component()
    if component is None:
        assert runtime["driver_version"] == runtime["version"]
        return

    assert runtime["version"] == SQLITE_BUNDLED_VERSION
    assert runtime["source_id"] == SQLITE_BUNDLED_SOURCE_ID
    assert runtime["foreign_keys"] == 1
    assert runtime["journal_mode"].lower() == "wal"


def test_uncovered_platform_falls_back_to_system_sqlite(tmp_path: Path) -> None:
    database_path = tmp_path / "fallback.sqlite3"
    environment = _child_environment(database_path)
    environment.pop(SQLITE_COMPONENT_ENV, None)

    baseline = _run_json_subprocess(SYSTEM_VERSION_SCRIPT, environment=environment)
    fallback = _run_json_subprocess(
        UNCOVERED_FALLBACK_SCRIPT,
        environment=environment,
        arguments=(str(database_path), SQLITE_COMPONENT_ENV),
    )

    assert fallback["driver_version"] == baseline["version"]
    assert fallback["connection_version"] == baseline["version"]
    assert fallback["row"] == "available"


def test_sqlite_component_marker_cannot_force_system_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    component = "windows-x86_64"
    monkeypatch.setattr(sqlite_runtime, "detect_sqlite_component", lambda: component)
    monkeypatch.setenv(SQLITE_COMPONENT_ENV, "system")

    with pytest.raises(RuntimeError) as error:
        sqlite_runtime.initialize_sqlite_runtime()

    assert str(error.value) == t(
        ERR_SQLITE_RUNTIME_MISMATCH,
        expected=component,
        actual="system",
    )


def test_sqlite_version_validation_rejects_old_component_but_allows_system_driver() -> None:
    with pytest.raises(RuntimeError) as error:
        validate_sqlite_version("3.40.0", "old-system-source", component="windows-x86_64")

    assert str(error.value) == t(
        ERR_SQLITE_RUNTIME_MISMATCH,
        expected=f"version={SQLITE_BUNDLED_VERSION}, source_id={SQLITE_BUNDLED_SOURCE_ID}",
        actual="version=3.40.0, source_id=old-system-source",
    )
    validate_sqlite_version("3.40.0", "old-system-source", component=None)


def test_sqlite_runtime_logs_through_project_logger() -> None:
    records = []
    sink_id = logger.add(lambda message: records.append(message.record))
    try:
        sqlite_runtime.log_sqlite_runtime()
    finally:
        logger.remove(sink_id)

    import sqlite3

    record = records[-1]
    component = detect_sqlite_component()
    assert record["extra"]["name"] == "app.sqlite_runtime"
    assert sqlite3.sqlite_version in record["message"]

    if component is None:
        expected_message = t(
            LOG_SQLITE_SYSTEM_RUNTIME,
            platform=platform.platform(),
            version=sqlite3.sqlite_version,
        )
    else:
        expected_message = t(
            LOG_SQLITE_BUNDLED_RUNTIME,
            component=component,
            version=sqlite3.sqlite_version,
        )

    assert record["message"] == expected_message
