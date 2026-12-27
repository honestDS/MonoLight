"""管理系统 JWT 签名密钥和渠道加密密钥的生成、旧配置迁移、文件锁、校验及持久化读取。

本模块不处理用户认证、JWT 业务载荷或密码。
"""

import errno
import json
import os
import secrets
import stat
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.constants import (
    ERR_SYSTEM_SECRETS_FILE_INVALID,
    ERR_SYSTEM_SECRETS_FILE_MISSING,
    ERR_SYSTEM_SECRETS_MIGRATION_INVALID,
    ERR_SYSTEM_SECRETS_VERSION_UNSUPPORTED,
    SYSTEM_SECRETS_FILE_VERSION,
)
from app.core.i18n import t
from app.core.paths import SYSTEM_SECRETS_LOCK_PATH, SYSTEM_SECRETS_PATH


@dataclass(frozen=True, slots=True)
class SystemSecrets:
    jwt_secret_key: str
    channel_encryption_key: bytes


class SystemSecretsError(RuntimeError):
    def __init__(self, message_key: str, params: Mapping[str, Any] | None = None, **kwargs: Any):
        # 职责：合并错误文案参数并保存可翻译错误信息
        merged_params = dict(params or {})
        merged_params.update(kwargs)
        self.message_key = message_key
        self.params = merged_params
        super().__init__(t(message_key, **merged_params))


_SYSTEM_SECRETS_FIELDS = {"version", "jwt_secret_key", "channel_encryption_key"}
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _raise_file_invalid() -> None:
    # 职责：抛出系统密钥文件格式异常
    raise SystemSecretsError(ERR_SYSTEM_SECRETS_FILE_INVALID)


def _raise_migration_invalid() -> None:
    # 职责：抛出系统密钥迁移或替换参数异常
    raise SystemSecretsError(ERR_SYSTEM_SECRETS_MIGRATION_INVALID)


def _path_exists_without_following_symlink(path: Path) -> bool:
    # 职责：检查路径存在情况并拒绝符号链接
    try:
        path_stat = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        _raise_file_invalid()

    if stat.S_ISLNK(path_stat.st_mode):
        _raise_file_invalid()
    return True


def _existing_file_stat(path: Path) -> os.stat_result:
    # 职责：获取普通文件状态并拒绝链接和其他文件类型
    try:
        path_stat = os.lstat(path)
    except FileNotFoundError:
        _raise_file_invalid()
    except OSError:
        _raise_file_invalid()

    if stat.S_ISLNK(path_stat.st_mode) or not stat.S_ISREG(path_stat.st_mode):
        _raise_file_invalid()
    return path_stat


def _ensure_existing_file_is_unchanged(path: Path, expected_stat: os.stat_result) -> None:
    # 职责：核对当前路径的设备与文件标识仍与预期一致
    current_stat = _existing_file_stat(path)
    if (current_stat.st_dev, current_stat.st_ino) != (expected_stat.st_dev, expected_stat.st_ino):
        _raise_file_invalid()


def _ensure_open_path_is_unchanged(path: Path, file_descriptor: int) -> None:
    # 职责：核对路径与已打开描述符仍指向同一文件
    try:
        path_stat = os.lstat(path)
    except OSError:
        _raise_file_invalid()

    if stat.S_ISLNK(path_stat.st_mode):
        _raise_file_invalid()

    descriptor_stat = os.fstat(file_descriptor)
    if (path_stat.st_dev, path_stat.st_ino) != (descriptor_stat.st_dev, descriptor_stat.st_ino):
        _raise_file_invalid()


def _open_flags(base_flags: int) -> int:
    # 职责：按平台补充二进制和不跟随符号链接的打开标记
    flags = base_flags
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    return flags


def _load_from_file(secrets_path: Path) -> SystemSecrets:
    # 职责：打开并校验密钥文件身份，解析校验内容后返回密钥对象
    if not _path_exists_without_following_symlink(secrets_path):
        raise SystemSecretsError(ERR_SYSTEM_SECRETS_FILE_MISSING)

    file_descriptor: int | None = None
    try:
        file_descriptor = os.open(secrets_path, _open_flags(os.O_RDONLY))
        _ensure_open_path_is_unchanged(secrets_path, file_descriptor)
        with os.fdopen(file_descriptor, "r", encoding="utf-8") as secrets_file:
            file_descriptor = None
            try:
                document = json.load(secrets_file, object_pairs_hook=_object_pairs_to_dict)
            except (UnicodeError, ValueError, RecursionError):
                _raise_file_invalid()
    except FileNotFoundError:
        raise SystemSecretsError(ERR_SYSTEM_SECRETS_FILE_MISSING) from None
    except SystemSecretsError:
        raise
    except (OSError, TypeError):
        _raise_file_invalid()
    finally:
        if file_descriptor is not None:
            os.close(file_descriptor)

    return _parse_document(document)


def _object_pairs_to_dict(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # 职责：将JSON键值对转为字典并拒绝重复键
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            raise ValueError
        document[key] = value
    return document


def _is_hex_key(value: object) -> bool:
    # 职责：判断值是否为64位十六进制字符串
    return isinstance(value, str) and len(value) == 64 and all(char in _HEX_DIGITS for char in value)


def _parse_document(document: object) -> SystemSecrets:
    # 职责：校验文件版本、字段和密钥格式并构造系统密钥对象
    if not isinstance(document, dict) or "version" not in document:
        _raise_file_invalid()

    version = document["version"]
    if type(version) is not int:
        _raise_file_invalid()
    if version != SYSTEM_SECRETS_FILE_VERSION:
        raise SystemSecretsError(ERR_SYSTEM_SECRETS_VERSION_UNSUPPORTED, version=version)

    if set(document) != _SYSTEM_SECRETS_FIELDS:
        _raise_file_invalid()

    jwt_secret_key = document["jwt_secret_key"]
    encryption_key_hex = document["channel_encryption_key"]
    if not isinstance(jwt_secret_key, str) or not jwt_secret_key:
        _raise_file_invalid()
    if not _is_hex_key(encryption_key_hex):
        _raise_file_invalid()

    try:
        channel_encryption_key = bytes.fromhex(encryption_key_hex)
    except ValueError:
        _raise_file_invalid()
    if len(channel_encryption_key) != 32:
        _raise_file_invalid()

    return SystemSecrets(jwt_secret_key, channel_encryption_key)


def load_system_secrets(secrets_path: Path = SYSTEM_SECRETS_PATH) -> SystemSecrets:
    # 职责：读取并校验持久化系统密钥
    return _load_from_file(secrets_path)


def _system_secrets_from_environment(environment: Mapping[str, str]) -> SystemSecrets:
    # 职责：从成对旧环境配置迁入密钥，两项均未提供时生成新密钥
    jwt_present = "JWT_SECRET_KEY" in environment
    encryption_present = "MONOLIGH_ENCRYPTION_KEY" in environment

    if not jwt_present and not encryption_present:
        jwt_secret_key = secrets.token_urlsafe(48)
        encryption_key_hex = secrets.token_hex(32)
    else:
        if not jwt_present or not encryption_present:
            _raise_migration_invalid()
        jwt_secret_key = environment["JWT_SECRET_KEY"]
        encryption_key_hex = environment["MONOLIGH_ENCRYPTION_KEY"]
        if not isinstance(jwt_secret_key, str) or not jwt_secret_key.strip():
            _raise_migration_invalid()
        if not _is_hex_key(encryption_key_hex):
            _raise_migration_invalid()

    if not isinstance(jwt_secret_key, str) or not jwt_secret_key:
        _raise_migration_invalid()
    try:
        channel_encryption_key = bytes.fromhex(encryption_key_hex)
    except (TypeError, ValueError):
        _raise_migration_invalid()
    if len(channel_encryption_key) != 32:
        _raise_migration_invalid()

    return SystemSecrets(jwt_secret_key, channel_encryption_key)


def _acquire_lock(lock_file: Any) -> None:
    # 职责：按平台等待获取独占文件锁
    if os.name == "nt":
        import msvcrt

        while True:
            lock_file.seek(0)
            try:
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EDEADLK):
                    raise
                time.sleep(0.05)
    else:
        import fcntl

        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)


def _release_lock(lock_file: Any) -> None:
    # 职责：按平台释放已获取文件锁
    if os.name == "nt":
        import msvcrt

        lock_file.seek(0)
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def _system_secrets_lock(lock_path: Path) -> Iterator[None]:
    # 职责：校验并打开锁文件，在上下文中持锁并确保退出时释放关闭
    _path_exists_without_following_symlink(lock_path)
    file_descriptor: int | None = None
    lock_file: Any | None = None
    lock_acquired = False
    try:
        file_descriptor = os.open(lock_path, _open_flags(os.O_CREAT | os.O_RDWR), 0o666)
        _ensure_open_path_is_unchanged(lock_path, file_descriptor)
        lock_file = os.fdopen(file_descriptor, "r+b", closefd=True)
        file_descriptor = None

        lock_file.seek(0, os.SEEK_END)
        if lock_file.tell() == 0:
            lock_file.seek(0)
            lock_file.write(b"\0")
        lock_file.flush()
        os.fsync(lock_file.fileno())
        _acquire_lock(lock_file)
        lock_acquired = True
        try:
            yield
        finally:
            if lock_acquired:
                _release_lock(lock_file)
    finally:
        if lock_file is not None:
            lock_file.close()
        elif file_descriptor is not None:
            os.close(file_descriptor)


def _fsync_parent_directory(path: Path) -> None:
    # 职责：在支持的平台尝试同步密钥文件所在目录
    if os.name == "nt":
        return

    directory_descriptor: int | None = None
    try:
        directory_descriptor = os.open(path.parent, _open_flags(os.O_RDONLY))
        os.fsync(directory_descriptor)
    except OSError:
        pass
    finally:
        if directory_descriptor is not None:
            os.close(directory_descriptor)


def _write_system_secrets(
    secrets_path: Path,
    system_secrets: SystemSecrets,
    *,
    replace_existing: bool = False,
) -> bool:
    # 职责：先写临时文件并刷盘，再按创建或替换模式写入密钥文件，返回是否完成写入
    payload = json.dumps(
        {
            "version": SYSTEM_SECRETS_FILE_VERSION,
            "jwt_secret_key": system_secrets.jwt_secret_key,
            "channel_encryption_key": system_secrets.channel_encryption_key.hex(),
        },
        ensure_ascii=True,
        separators=(",", ":"),
    )

    existing_stat: os.stat_result | None = None
    if replace_existing:
        existing_stat = _existing_file_stat(secrets_path)

    temp_path: Path | None = None
    file_descriptor: int | None = None
    try:
        while True:
            candidate_path = secrets_path.parent / f".system-secrets-{uuid.uuid4().hex}.tmp"
            try:
                file_descriptor = os.open(
                    candidate_path,
                    _open_flags(os.O_CREAT | os.O_EXCL | os.O_WRONLY),
                    0o666,
                )
            except FileExistsError:
                continue
            temp_path = candidate_path
            break

        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as temp_file:
            file_descriptor = None
            if replace_existing:
                if existing_stat is None:
                    _raise_file_invalid()
                if os.name != "nt":
                    os.fchmod(temp_file.fileno(), stat.S_IMODE(existing_stat.st_mode))
            temp_file.write(payload)
            temp_file.flush()
            os.fsync(temp_file.fileno())

        if replace_existing:
            if existing_stat is None:
                _raise_file_invalid()
            _ensure_existing_file_is_unchanged(secrets_path, existing_stat)
        elif _path_exists_without_following_symlink(secrets_path):
            return False
        os.replace(temp_path, secrets_path)
        temp_path = None
        _fsync_parent_directory(secrets_path)
        return True
    finally:
        if file_descriptor is not None:
            os.close(file_descriptor)
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass


def initialize_system_secrets(
    secrets_path: Path = SYSTEM_SECRETS_PATH,
    lock_path: Path = SYSTEM_SECRETS_LOCK_PATH,
    environment: Mapping[str, str] | None = None,
) -> SystemSecrets:
    # 职责：在锁内读取现有密钥，文件缺失时迁入或生成并保存，再复读返回
    secrets_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with _system_secrets_lock(lock_path):
        try:
            return load_system_secrets(secrets_path)
        except SystemSecretsError as error:
            if error.message_key != ERR_SYSTEM_SECRETS_FILE_MISSING:
                raise

        system_secrets = _system_secrets_from_environment(environment if environment is not None else os.environ)
        _write_system_secrets(secrets_path, system_secrets)
        return load_system_secrets(secrets_path)


def _validate_replacement_secrets(value: object) -> SystemSecrets:
    # 职责：校验替换操作的密钥对象类型及字段格式
    if not isinstance(value, SystemSecrets):
        _raise_migration_invalid()
    if not isinstance(value.jwt_secret_key, str) or not value.jwt_secret_key:
        _raise_migration_invalid()
    if not isinstance(value.channel_encryption_key, bytes) or len(value.channel_encryption_key) != 32:
        _raise_migration_invalid()
    return value


def replace_system_secrets(
    expected: SystemSecrets,
    replacement: SystemSecrets,
    secrets_path: Path = SYSTEM_SECRETS_PATH,
    lock_path: Path = SYSTEM_SECRETS_LOCK_PATH,
) -> SystemSecrets:
    # 职责：在锁内核对当前值与预期值，按需替换并复读验证
    expected = _validate_replacement_secrets(expected)
    replacement = _validate_replacement_secrets(replacement)
    secrets_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with _system_secrets_lock(lock_path):
        current = load_system_secrets(secrets_path)
        if current == replacement:
            return current
        if current != expected:
            _raise_migration_invalid()
        _write_system_secrets(secrets_path, replacement, replace_existing=True)
        return load_system_secrets(secrets_path)


def get_jwt_secret_key() -> str:
    # 职责：从持久化密钥对象读取JWT签名密钥
    return load_system_secrets().jwt_secret_key


def get_channel_encryption_key() -> bytes:
    # 职责：从持久化密钥对象读取渠道加密密钥
    return load_system_secrets().channel_encryption_key


__all__ = [
    "SystemSecrets",
    "SystemSecretsError",
    "initialize_system_secrets",
    "load_system_secrets",
    "replace_system_secrets",
    "get_jwt_secret_key",
    "get_channel_encryption_key",
]
