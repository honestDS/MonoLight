"""提供平台 SQLite 组件校验、运行库加载、必需功能检查和子进程环境构建。

数据库连接配置与业务建表由数据库封装负责。
"""

import ctypes
import json
import os
import platform
from collections.abc import Mapping
from contextlib import closing
from hashlib import file_digest
from importlib import import_module
from pathlib import Path

from app.core.constants import (
    ERR_SQLITE_COMPONENT_INVALID,
    ERR_SQLITE_FEATURES_MISSING,
    ERR_SQLITE_RUNTIME_LOAD_FAILED,
    ERR_SQLITE_RUNTIME_MISMATCH,
    LOG_SQLITE_BUNDLED_RUNTIME,
    LOG_SQLITE_SYSTEM_RUNTIME,
    SQLITE_BUNDLED_SOURCE_ID,
    SQLITE_BUNDLED_VERSION,
    SQLITE_COMPONENT_ENV,
)
from app.core.i18n import t
from app.sqlite_runtime.platforms import detect_sqlite_component


def verify_sqlite_component(component: str) -> Path:
    # 按清单校验随包组件标识、版本、文件大小和 SHA-256 摘要，返回组件路径。
    try:
        if component not in ("windows-x86_64", "linux-x86_64-glibc", "linux-aarch64-glibc", "linux-x86_64-musl", "linux-aarch64-musl"):
            raise ValueError("unknown SQLite component")

        expected_filename = "sqlite3.dll" if component == "windows-x86_64" else "libsqlite3.so.0"
        component_root = Path(__file__).resolve().parent / "components"
        with (component_root / "manifest.json").open(encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
        if manifest["version"] != SQLITE_BUNDLED_VERSION or manifest["source_id"] != SQLITE_BUNDLED_SOURCE_ID:
            raise ValueError("SQLite manifest runtime mismatch")
        metadata = manifest["components"][component]
        if metadata["file"] != expected_filename:
            raise ValueError("invalid SQLite component filename")
        component_path = component_root / component / expected_filename
        with component_path.open("rb") as component_file:
            actual_digest = file_digest(component_file, "sha256").hexdigest()
        if component_path.stat().st_size != metadata["size"] or actual_digest != metadata["sha256"]:
            raise ValueError("SQLite component verification failed")
        return component_path.resolve()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(t(ERR_SQLITE_COMPONENT_INVALID, component=component)) from error


def validate_sqlite_version(version: str, source_id: str, *, component: str | None) -> None:
    # 使用随包组件时校验实际 SQLite 版本与来源标识。
    if component is None:
        return
    if version != SQLITE_BUNDLED_VERSION or source_id != SQLITE_BUNDLED_SOURCE_ID:
        expected = f"version={SQLITE_BUNDLED_VERSION}, source_id={SQLITE_BUNDLED_SOURCE_ID}"
        actual = f"version={version}, source_id={source_id}"
        raise RuntimeError(t(ERR_SQLITE_RUNTIME_MISMATCH, expected=expected, actual=actual))


def _raise_missing_features(details: str) -> None:
    # 抛出带缺失能力详情的运行库异常。
    raise RuntimeError(t(ERR_SQLITE_FEATURES_MISSING, details=details))


def _verify_sqlite_capabilities(sqlite_module, connection) -> None:
    # 在测试连接上验证线程、外键、JSON、RETURNING 和 FTS5 能力。
    if getattr(sqlite_module, "threadsafety", 0) == 0:
        _raise_missing_features("threadsafety")

    connection.execute("PRAGMA foreign_keys = ON")
    if connection.execute("PRAGMA foreign_keys").fetchone() != (1,):
        _raise_missing_features("foreign_keys")

    connection.execute("CREATE TEMP TABLE monolight_runtime_json (value TEXT NOT NULL)")
    connection.execute("INSERT INTO monolight_runtime_json VALUES (json(?))", ('{"value":42}',))
    if connection.execute("SELECT json_extract(value, '$.value') FROM monolight_runtime_json").fetchone() != (42,):
        _raise_missing_features("JSON read/write")

    connection.execute("CREATE TEMP TABLE monolight_runtime_returning (value INTEGER NOT NULL)")
    if connection.execute("INSERT INTO monolight_runtime_returning VALUES (42) RETURNING value").fetchone() != (42,):
        _raise_missing_features("INSERT RETURNING")

    connection.execute("CREATE VIRTUAL TABLE temp.monolight_runtime_fts USING fts5(content)")
    connection.execute("INSERT INTO monolight_runtime_fts VALUES (?)", ("sqlite runtime",))
    if connection.execute("SELECT content FROM monolight_runtime_fts WHERE monolight_runtime_fts MATCH 'runtime'").fetchone() != ("sqlite runtime",):
        _raise_missing_features("FTS5")


def initialize_sqlite_runtime() -> None:
    # 按平台选择系统或随包 SQLite，核对环境标识并加载、校验随包运行库。
    component = detect_sqlite_component()
    expected_component = component or "system"
    environment_component = os.environ.get(SQLITE_COMPONENT_ENV)
    if environment_component is not None and environment_component != expected_component:
        raise RuntimeError(
            t(
                ERR_SQLITE_RUNTIME_MISMATCH,
                expected=expected_component,
                actual=environment_component,
            )
        )

    if component is None:
        import_module("sqlite3")
        return

    component_path = verify_sqlite_component(component)
    try:
        if component.startswith("linux-"):
            ctypes.CDLL(str(component_path), mode=ctypes.RTLD_GLOBAL)
        else:
            ctypes.CDLL(str(component_path))
    except (OSError, AttributeError) as error:
        raise RuntimeError(t(ERR_SQLITE_RUNTIME_LOAD_FAILED, component=component)) from error

    sqlite_module = import_module("sqlite3")
    if sqlite_module.sqlite_version != SQLITE_BUNDLED_VERSION:
        expected = f"version={SQLITE_BUNDLED_VERSION}, source_id={SQLITE_BUNDLED_SOURCE_ID}"
        actual = f"version={sqlite_module.sqlite_version}, source_id=not queried"
        raise RuntimeError(t(ERR_SQLITE_RUNTIME_MISMATCH, expected=expected, actual=actual))

    try:
        with closing(sqlite_module.connect(":memory:")) as connection:
            version, source_id = connection.execute("SELECT sqlite_version(), sqlite_source_id()").fetchone()
            validate_sqlite_version(version, source_id, component=component)
            _verify_sqlite_capabilities(sqlite_module, connection)
    except sqlite_module.Error as error:
        raise RuntimeError(t(ERR_SQLITE_FEATURES_MISSING, details=str(error))) from error


def log_sqlite_runtime() -> None:
    # 记录实际使用系统或随包组件及 SQLite 版本。
    from app.core.log import get_logger

    sqlite_module = import_module("sqlite3")
    component = detect_sqlite_component()
    if component is None:
        get_logger(__name__).info(
            t(
                LOG_SQLITE_SYSTEM_RUNTIME,
                platform=platform.platform(),
                version=sqlite_module.sqlite_version,
            )
        )
        return
    get_logger(__name__).info(t(LOG_SQLITE_BUNDLED_RUNTIME, component=component, version=sqlite_module.sqlite_version))


def build_sqlite_environment(environment: Mapping[str, str]) -> dict[str, str]:
    # 复制环境并设置 SQLite 组件标识，供子进程沿用选择。
    result = dict(environment)
    component = detect_sqlite_component()
    result[SQLITE_COMPONENT_ENV] = component or "system"
    return result
