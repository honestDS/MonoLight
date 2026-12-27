"""负责 SQLite 启动恢复的协调流程。

本模块负责启动恢复的互斥协调、原数据库及 WAL/SHM 文件保全，
调用候选库重建并执行校验，将通过校验的候选库写回原数据库，同时保存恢复报告。
候选库的具体重建由 sqlite_rebuild 模块承担。
"""

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from app.core.constants import (
    ERR_SQLITE_RECOVERY_BUSY,
    ERR_SQLITE_RECOVERY_FAILED,
    LOG_SQLITE_RECOVERY_COMPLETED,
    LOG_SQLITE_RECOVERY_STARTED,
    SQLITE_INTEGRITY_MAX_ERRORS,
    SQLITE_RECOVERY_DIRECTORY,
)
from app.core.i18n import t
from app.core.log import get_logger
from app.providers.database.sqlite_rebuild import rebuild_sqlite_database


class _RecoveryBusyError(RuntimeError):
    pass


def _sqlite_code(error: BaseException) -> int | None:
    # 提取 SQLite 基础错误码。
    code = getattr(error, "sqlite_errorcode", None)
    return code & 0xFF if isinstance(code, int) else None


def _acquire_exclusive(connection: sqlite3.Connection) -> None:
    # 尝试获得恢复所需独占访问并区分数据库占用。
    try:
        connection.execute("PRAGMA locking_mode = EXCLUSIVE")
        connection.execute("BEGIN EXCLUSIVE")
        connection.execute("ROLLBACK")
    except sqlite3.Error as error:
        if _sqlite_code(error) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise _RecoveryBusyError from error
        raise


def _integrity_check(connection: sqlite3.Connection) -> list[str]:
    # 返回有数量上限的完整性检查结果。
    return [row[0] for row in connection.execute(f"PRAGMA integrity_check({SQLITE_INTEGRITY_MAX_ERRORS})").fetchall()]


def _copy_file(source: Path, target: Path) -> dict[str, Any]:
    # 独占创建目标并分块备份文件，刷盘后返回名称、大小和摘要。
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as source_stream:
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as target_stream:
            while chunk := source_stream.read(1024 * 1024):
                target_stream.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            target_stream.flush()
            os.fsync(target_stream.fileno())
    return {"name": source.name, "size": size, "sha256": digest.hexdigest()}


def _write_report(path: Path, report: dict[str, Any]) -> None:
    # 写入 JSON 恢复报告并刷盘。
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _sync_directory(path: Path) -> None:
    # 在支持的平台同步目录元数据。
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _backup_progress(status: int, _remaining: int, _total: int) -> None:
    # 在 SQLite 备份遇到占用或锁定时中止。
    if (status & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        raise OSError(f"SQLite backup stopped on lock status {status}")


def _failure(error: Exception, backup: Path) -> RuntimeError:
    # 构建携带备份位置和原始错误详情的恢复失败异常。
    return RuntimeError(t(ERR_SQLITE_RECOVERY_FAILED, backup=str(backup), details=str(error)))


def _recover_locked(path: Path, recovery_root: Path) -> Path | None:
    # 在锁保护下复查、备份、重建、验证、写回数据库并保存报告。
    try:
        original = sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True, timeout=0, isolation_level=None)
    except Exception as error:
        if _sqlite_code(error) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise _RecoveryBusyError from error
        raise _failure(error, recovery_root) from error

    with closing(original):
        try:
            original.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
            _acquire_exclusive(original)
        except _RecoveryBusyError:
            raise
        except Exception as error:
            raise _failure(error, recovery_root) from error

        try:
            initial_integrity = _integrity_check(original)
        except sqlite3.Error as error:
            code = _sqlite_code(error)
            if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise _RecoveryBusyError from error
            if code not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                raise
            initial_integrity = []
        if initial_integrity == ["ok"]:
            return None

        backup_dir: Path | None = None
        report: dict[str, Any] | None = None
        try:
            recovery_root.mkdir(mode=0o700, exist_ok=True)
            if os.name != "nt":
                os.chmod(recovery_root, 0o700)
            backup_dir = Path(tempfile.mkdtemp(prefix="startup-", dir=recovery_root))
            report = {
                "version": 1,
                "database": path.name,
                "sqlite_version": sqlite3.sqlite_version,
                "state": "backing_up",
                "files": [],
            }
            original_dir = backup_dir / "original"
            original_dir.mkdir(mode=0o700)
            for source in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
                if not source.exists():
                    continue
                report["files"].append(_copy_file(source, original_dir / source.name))
            report["state"] = "backed_up"
            _write_report(backup_dir / "report.json", report)
            _sync_directory(original_dir)
            _sync_directory(backup_dir)
            _sync_directory(recovery_root)
            _sync_directory(path.parent)
            get_logger(__name__).info(t(LOG_SQLITE_RECOVERY_STARTED, backup=str(backup_dir)))

            result = rebuild_sqlite_database(original_dir / path.name, backup_dir / "recovered.db")
            report["removed_checkpoint_ids"] = list(result.removed_checkpoint_ids)
            report["table_counts"] = result.table_counts
            report["state"] = "validated"
            _write_report(backup_dir / "report.json", report)
            _sync_directory(backup_dir)

            candidate = sqlite3.connect(
                f"{(backup_dir / 'recovered.db').as_uri()}?mode=ro",
                uri=True,
                timeout=0,
                isolation_level=None,
            )
            with closing(candidate):
                candidate.backup(original, pages=256, sleep=0, progress=_backup_progress)

            integrity = _integrity_check(original)
            if integrity != ["ok"]:
                raise RuntimeError(f"Recovered database integrity_check failed: {integrity!r}")
            foreign_key_error = original.execute("PRAGMA foreign_key_check").fetchone()
            if foreign_key_error is not None:
                raise RuntimeError(f"Recovered database foreign_key_check failed: {foreign_key_error!r}")

            report["state"] = "completed"
            _write_report(backup_dir / "report.json", report)
            get_logger(__name__).info(
                t(
                    LOG_SQLITE_RECOVERY_COMPLETED,
                    count=len(result.removed_checkpoint_ids),
                    backup=str(backup_dir),
                )
            )
            return backup_dir
        except Exception as error:
            if report is not None:
                report["state"] = "failed"
                report["details"] = str(error)
                with suppress(OSError):
                    _write_report(backup_dir / "report.json", report)
            raise _failure(error, backup_dir or recovery_root) from error


def recover_sqlite_database(database_path: Path) -> Path | None:
    # 校验路径并取得启动恢复锁，确保恢复结束后释放锁。
    path = database_path.resolve()
    if path.is_dir():
        raise IsADirectoryError(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    recovery_root = path.parent / SQLITE_RECOVERY_DIRECTORY
    try:
        lock = FileLock(f"{path}.startup-recovery.lock", timeout=0)
        lock.acquire()
    except Timeout as error:
        raise RuntimeError(t(ERR_SQLITE_RECOVERY_BUSY, path=str(path))) from error
    except Exception as error:
        raise _failure(error, recovery_root) from error

    try:
        return _recover_locked(path, recovery_root)
    except _RecoveryBusyError as error:
        raise RuntimeError(t(ERR_SQLITE_RECOVERY_BUSY, path=str(path))) from error
    finally:
        lock.release()
