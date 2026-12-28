"""
统一配置控制台、进程日志文件与数据库日志写入，提供日志语言、代理身份上下文及文件轮转锁协作。
"""

import asyncio
import errno
import json
import logging
import os
import sys
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import Token
from pathlib import Path

from loguru import logger
from loguru._file_sink import FileSink

from app.core.constants import (
    LOG_FILE_COMPRESSION,
    LOG_FILE_CREATE_MODE,
    LOG_FILE_ENCODING,
    LOG_FILE_ROTATION_LOCK_FILENAME,
    LOG_FILE_ROTATION_LOCK_RETRY_SECONDS,
    LOG_FILE_ROTATION_SIZE,
    LOG_MAIN_AGENT,
    LOG_MESSAGE_MAX_LENGTH,
    LOG_SUBAGENT,
    MSG_LOG_MESSAGE_TRUNCATED,
)
from app.core.i18n import t
from app.core.i18n.context import reset_current_log_locale, set_current_log_locale
from app.core.i18n.locale import DEFAULT_LOCALE
from app.core.paths import DEFAULT_LOG_FILE_PATH, TOOLS_LOG_FILENAME
from app.core.utils.background_task_result import serialize_execution_summary
from app.core.utils.time import get_local_time


def get_profile_log_locale(profile: object | None) -> str:
    """返回配置相关日志统一采用的默认语言。"""
    return DEFAULT_LOCALE


def set_system_log_locale(locale: str | None) -> Token[str | None]:
    """设置系统日志语言并返回恢复令牌。"""
    return set_current_log_locale(locale or DEFAULT_LOCALE)


def reset_system_log_locale(token: Token[str | None]) -> None:
    """按令牌恢复系统日志语言。"""
    reset_current_log_locale(token)


def set_profile_log_locale(profile: object | None) -> Token[str | None]:
    """设置配置相关日志的默认语言上下文。"""
    return set_current_log_locale(get_profile_log_locale(profile))


def reset_profile_log_locale(token: Token[str | None]) -> None:
    """按令牌恢复配置相关日志语言。"""
    reset_current_log_locale(token)


@contextmanager
def profile_log_locale(profile: object | None) -> Iterator[None]:
    """为当前操作设置配置日志语言并在结束后恢复。"""
    token = set_current_log_locale(get_profile_log_locale(profile))
    try:
        yield
    finally:
        reset_current_log_locale(token)


@contextmanager
def agent_log_context(subagent_name: str | None = None, **extra) -> Iterator[None]:
    """为当前操作绑定主代理或子代理身份及附加日志字段。"""
    is_subagent = subagent_name is not None
    context = {
        **extra,
        "agent_role": "subagent" if is_subagent else "main",
        "subagent_name": subagent_name,
        "agent_label": t(LOG_SUBAGENT, name=subagent_name) if is_subagent else t(LOG_MAIN_AGENT),
    }
    with logger.contextualize(**context):
        yield


def _add_agent_log_prefix(record: dict) -> None:
    """按绑定代理标签补充日志消息前缀。"""
    agent_label = record["extra"].get("agent_label")
    if agent_label:
        record["message"] = f"[{agent_label}] {record['message']}"


def _acquire_windows_log_file_rotation_lock(fd: int, *, blocking: bool) -> bool:
    """在 Windows 平台按等待选项获取日志目录轮转锁。"""
    import msvcrt

    while True:
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EDEADLK):
                raise
            if not blocking:
                return False
            time.sleep(LOG_FILE_ROTATION_LOCK_RETRY_SECONDS)
        else:
            return True


def _acquire_log_file_rotation_lock(fd: int, *, blocking: bool) -> bool:
    """按系统平台与等待选项获取日志轮转锁。"""
    if os.name == "nt":
        return _acquire_windows_log_file_rotation_lock(fd, blocking=blocking)

    import fcntl

    operation = fcntl.LOCK_EX
    if not blocking:
        operation |= fcntl.LOCK_NB

    try:
        fcntl.flock(fd, operation)
    except OSError as error:
        if blocking or error.errno not in (errno.EACCES, errno.EAGAIN):
            raise
        return False
    return True


def _release_log_file_rotation_lock(fd: int) -> None:
    """按系统平台释放日志轮转锁。"""
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def log_file_rotation_lock(log_dir: Path, *, blocking: bool) -> Iterator[bool]:
    """目录级轮转锁；锁文件名不随日志文件轮转，仅用于轮转与删除。"""
    lock_path = log_dir / LOG_FILE_ROTATION_LOCK_FILENAME
    with lock_path.open("a+b") as lock_file:
        lock_file.seek(0)
        fd = lock_file.fileno()
        acquired = _acquire_log_file_rotation_lock(fd, blocking=blocking)
        try:
            yield acquired
        finally:
            if acquired:
                _release_log_file_rotation_lock(fd)


def _open_locked_log_file(path: str, flags: int) -> int:
    """打开日志写入文件并按平台协调文件占用与清理期间的路径一致性。"""
    if os.name == "nt":
        # Windows 使用系统文件占用保护，不额外加锁。
        return os.open(path, flags, mode=LOG_FILE_CREATE_MODE)

    import fcntl

    while True:
        fd = os.open(path, flags, mode=LOG_FILE_CREATE_MODE)
        try:
            # 写入期间持有共享锁，防止清理任务删除仍在使用的日志。
            fcntl.flock(fd, fcntl.LOCK_SH)
            # 等待锁期间文件可能已被清理，确认路径仍指向当前文件后再写入。
            fd_stat = os.fstat(fd)
            path_stat = os.stat(path)
        except FileNotFoundError:
            os.close(fd)
            continue
        except BaseException:
            os.close(fd)
            raise

        if fd_stat.st_dev == path_stat.st_dev and fd_stat.st_ino == path_stat.st_ino:
            return fd
        os.close(fd)


def build_process_log_path(log_path: str, process_id: int | None = None) -> str:
    """按进程编号生成独立日志文件路径。"""
    path = Path(log_path)
    pid = process_id if process_id is not None else os.getpid()
    return str(path.with_name(f"{path.stem}.{pid}{path.suffix}"))


class _RotationLockedFileSink(FileSink):
    def __init__(self, path: str, *, compression: str | None = None):
        """创建带目录轮转协调的日志文件写入器。"""
        self._log_dir = Path(path).parent
        self.name = path
        super().__init__(
            path,
            rotation=LOG_FILE_ROTATION_SIZE,
            compression=compression,
            encoding=LOG_FILE_ENCODING,
            opener=_open_locked_log_file,
        )

    def _terminate_file(self, *, is_rotating: bool = False) -> None:
        """按轮转要求在目录锁内完成旧文件收尾及新文件接续。"""
        if not is_rotating:
            super()._terminate_file(is_rotating=False)
            return

        # 本项目固定使用 Loguru 0.7.3，_terminate_file 覆盖旧文件关闭、重命名、压缩及同路径新文件创建；
        # 因此必须锁住整个轮转边界，防止清理在旧文件关闭到新文件创建完成期间删除日志。
        with log_file_rotation_lock(self._log_dir, blocking=True):
            super()._terminate_file(is_rotating=True)


class LogManager:
    _configured = False

    @staticmethod
    def _format_db_log_message(message: str, exception) -> str:
        """将异常堆栈附加到数据库日志正文。"""
        if exception is None:
            return message
        exception_text = "".join(traceback.format_exception(exception.type, exception.value, exception.traceback))
        return f"{message}\n{exception_text}"

    @staticmethod
    def _truncate_tool_log_message(record: dict) -> str:
        """对工具类日志的超大 message 做字符级截断。

        用于数据库 sink，避免超大工具结果撑大数据库存储体积与前端广播 payload；
        文件 sink 直接使用 record["message"] 原文写入，不受此截断影响，保留完整数据用于审计。
        """
        message = record["message"]
        is_tool_log = "tool_call" in record["extra"] or "tool_result" in record["extra"]
        if is_tool_log and message and len(message) > LOG_MESSAGE_MAX_LENGTH:
            message = message[:LOG_MESSAGE_MAX_LENGTH] + t(MSG_LOG_MESSAGE_TRUNCATED, original_length=len(message))
        return message

    @classmethod
    def setup(cls, log_path: str = str(DEFAULT_LOG_FILE_PATH), level: str = "INFO"):
        """配置控制台、按进程划分的文件与数据库写入入口，并接入标准日志。"""
        if cls._configured:
            return

        # 异步数据库写入器
        async def db_sink(message):
            """将日志正文、归属与附加信息组装为数据库日志并写入独立会话。"""
            try:
                from app.core.crud.system.log import system_log_crud
                from app.models.system_log import SystemLogCreate
                from app.providers.database import AsyncSessionLocal

                record = message.record
                # 提取 extra 中的关键字段
                uid = record["extra"].get("uid")
                session_id = record["extra"].get("session_id")

                # 序列化 extra 时使用 default=str 避免非基本类型序列化失败
                # 排除 name, uid, session_id，因为它们已经有专门的列
                extra_data = {}
                for extra_key, extra_value in record["extra"].items():
                    if extra_key not in ["name", "uid", "session_id"]:
                        extra_data[extra_key] = extra_value
                extra_json = json.dumps(extra_data, default=str) if extra_data else None

                # 优先使用 extra 中的 name 作为 module
                module_name = record["extra"].get("name") or record["name"]

                # 仅对工具类日志（tool_call / tool_result）的超大 message 做截断，
                # 避免工具结果撑大数据库存储体积
                db_log_message = cls._format_db_log_message(cls._truncate_tool_log_message(record), record["exception"])

                log_entry = SystemLogCreate(
                    level=record["level"].name,
                    module=module_name,
                    message=db_log_message,
                    uid=uid,
                    session_id=session_id,
                    extra=extra_json,
                    created_at=get_local_time(),  # 显式使用包含时区的本地时间写入数据库
                )

                # 使用全新的 session 处理，规避并发下的 session 冲突与关闭异常
                async with AsyncSessionLocal() as db:
                    await system_log_crud.create(db, obj_in=log_entry)
            except Exception as e:
                # 避免循环日志并打印完整堆栈异常
                sys.stderr.write(f"Error in DB log sink: {str(e)}\n")
                traceback.print_exc(file=sys.stderr)

        # 封装异步函数供 loguru 使用 (DB)
        def db_sink_wrapper(message):
            """将日志写入交由当前事件循环调度。"""
            try:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None

                if loop and loop.is_running():
                    loop.create_task(db_sink(message))
            except Exception as e:
                sys.stderr.write(f"Critical error in DB log sink wrapper: {str(e)}\n")

        # 确保工作目录
        os.getcwd()
        if not os.path.isabs(log_path):
            abs_log_path = str(Path(log_path).resolve())
        else:
            abs_log_path = log_path

        # 处理目录不存在的情况
        Path(abs_log_path).parent.mkdir(parents=True, exist_ok=True)

        # 移除默认处理器
        logger.remove()

        # 添加控制台输出 (带颜色)
        logger.add(
            sys.stdout,
            level=level,
            colorize=True,
            format=("<green>[{time:YYYY-MM-DD HH:mm:ss.SSS}]</green> <level>[{level}]</level> <cyan>[{file}:{line}]</cyan>: <level>{message}</level>"),
        )

        process_log_path = build_process_log_path(abs_log_path)

        # 每个进程写入独立文件，避免 Windows 下多个进程同时轮转同一文件时发生占用冲突。
        logger.add(
            _RotationLockedFileSink(process_log_path, compression=LOG_FILE_COMPRESSION),
            level=level,
            enqueue=True,
            colorize=False,
            format="[{time:YYYY-MM-DD HH:mm:ss.SSS}] [{level}] [{file}:{line}]: {message}",
        )

        # 添加专用工具日志
        tool_log_path = build_process_log_path(str(Path(abs_log_path).parent / TOOLS_LOG_FILENAME))
        logger.add(
            _RotationLockedFileSink(tool_log_path),
            filter=lambda record: "tool_call" in record["extra"] or "tool_result" in record["extra"],
            level="DEBUG",
            enqueue=True,
            colorize=False,
            format="[{time:YYYY-MM-DD HH:mm:ss.SSS}] [{level}] {message}",
        )

        # 数据库同时承担跨进程实时日志传输，因此需记录 DEBUG 及以上级别。
        # 此处必须 enqueue=False，否则会在线程中因缺少事件循环导致异步任务丢失。
        logger.add(
            db_sink_wrapper,
            level="DEBUG",
            enqueue=False,
        )

        # WebSocket 由各 Web Worker 轮询数据库日志后广播，确保跨进程日志可见且不会重复推送。

        # 拦截标准 logging
        class InterceptHandler(logging.Handler):
            def emit(self, record):
                """将标准日志级别、调用来源和异常信息转交统一日志入口。"""
                try:
                    level = logger.level(record.levelname).name
                except ValueError:
                    level = record.levelno

                frame, depth = logging.currentframe(), 2
                while frame is not None and frame.f_code.co_filename == logging.__file__:
                    frame = frame.f_back
                    depth += 1

                get_logger(record.name).opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())

        logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)

        cls._configured = True

    @staticmethod
    def log_tool_call(turn: int, tool_name: str, command: str, session_id: str = "default", uid: str = None):
        # 记录工具调用日志
        lines = []
        for raw_line in command.splitlines():
            line = raw_line.strip()
            if line:
                lines.append(line)
        log_cmd = lines if len(lines) > 1 else command.strip()
        log_cmd = serialize_execution_summary(log_cmd, max_chars=LOG_MESSAGE_MAX_LENGTH)
        get_logger(__name__).bind(tool_call=True, session_id=session_id, uid=uid).info(t("LOG_TOOL_CALL", turn=turn, tool_name=tool_name, args=log_cmd))

    @staticmethod
    def log_tool_result(turn: int, result: str, session_id: str = "default", uid: str = None):
        # 记录工具执行结果日志
        result_summary = serialize_execution_summary(result, max_chars=LOG_MESSAGE_MAX_LENGTH)
        get_logger(__name__).bind(tool_result=True, session_id=session_id, uid=uid).info(t("LOG_TOOL_RESULT", turn=turn, result=result_summary))


def get_logger(name: str):
    """返回绑定模块名称并附加代理标签处理的日志对象。"""
    return logger.bind(name=name).patch(_add_agent_log_prefix)


def channel_log_extra(channel, model_entry: dict) -> dict:
    """构造渠道相关日志扩展信息：渠道名、模型名等"""
    model_id = model_entry["model_id"]
    channel_name = getattr(channel, "name", None)
    return {
        "channel_id": channel.id,
        "channel_name": f"{channel_name} / {model_id}",
        "model_id": model_id,
        "model_name": model_id,
    }
