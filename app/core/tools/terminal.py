"""
将交互终端的读取、写入、调整尺寸和关闭操作转换为持久化命令，校验运行来源并返回快照、输出或操作回执。
"""

import asyncio
import hashlib
import json
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_TERMINAL_COMMAND_TIMEOUT,
    ERR_TERMINAL_TOOL_OPERATION_INVALID,
    ERR_TOOL_MISSING_REQUIRED_ARGUMENTS,
    ERR_TOOL_RUNTIME_CONTEXT_MISSING,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    TERMINAL_READ_MAX_BYTES,
    TERMINAL_TOOL_NAME,
    TERMINAL_TOOL_OPERATIONS,
    TERMINAL_WRITE_MAX_CHARS,
)
from app.core.crud.session.external_work import external_work_crud
from app.core.crud.session.terminal_watch import terminal_watch_reply_crud
from app.core.crud.task.background import background_task_crud
from app.core.exceptions import ParameterException, ResourceNotFoundException
from app.core.i18n import t
from app.core.terminal.input import normalize_terminal_write_input
from app.core.terminal.manager import terminal_session_manager
from app.core.terminal.schemas import (
    TerminalAction,
    TerminalActionReceipt,
    TerminalCloseRequest,
    TerminalOutputReadStatus,
    TerminalReadRequest,
    TerminalReadResult,
    TerminalResizeRequest,
    TerminalSessionSnapshot,
    TerminalStatusRequest,
    TerminalWriteRequest,
    TerminalWriteResult,
)
from app.providers.database import AsyncSessionLocal

from .base import BaseExecutor
from .terminal_watch import TERMINAL_WATCH_TOOL_SCHEMA

_TERMINAL_SESSION_ID_SCHEMA = {
    "type": "string",
    "minLength": 32,
    "maxLength": 128,
    "pattern": r"^[A-Za-z0-9_-]+$",
}

_TERMINAL_REQUEST_ID_SCHEMA = {
    "type": "string",
    "minLength": 16,
    "maxLength": 128,
    "pattern": r"^[A-Za-z0-9_-]+$",
}


TERMINAL_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": TERMINAL_TOOL_NAME,
        "description": (
            "Perform actions on an interactive terminal session: read output/status, write input, resize, or close. "
            "Set operation to 'read', 'write', 'resize', or 'close'. "
            "For 'read': read using the requested offset and max_bytes; use next_offset to paginate while next_offset < latest_offset. "
            "With no new output, the tool automatically observes for changes. Use read_output=false to check status without output; "
            "if the status has not changed, the call waits for an update. eof only means the program has exited. "
            "For 'write': provide exactly one of data or lines. Use lines=['first','second'] for line-by-line input; each item is followed by Enter. "
            "Use lines=[''] to send exactly one Enter. Use data for control characters or input without adding Enter; literal backslash-n stays literal. "
            "Use actual newline characters only when intended; terminal line-ending handling remains platform-specific. "
            f"The normalized input must be at most {TERMINAL_WRITE_MAX_CHARS:,} characters. "
            "A successful receipt confirms only that input was sent, not that the CLI processed it; read separately with operation='read' from read_offset. "
            "request_id may be omitted for the first submission. If the result is uncertain, first query with the original request_id "
            "using operation='read' and read_output=false, then retry only with that same ID. "
            "For 'resize': resize terminal dimensions (columns and rows). "
            "For 'close': close the session, optionally forcing process termination, reclaim all resources, and return the final bounded output."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": list(TERMINAL_TOOL_OPERATIONS),
                    "description": "Terminal operation: read, write, resize, or close.",
                },
                "terminal_session_id": _TERMINAL_SESSION_ID_SCHEMA,
                "data": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": TERMINAL_WRITE_MAX_CHARS,
                    "description": "write only. Input without an added Enter or escape decoding; use lines to submit complete lines.",
                },
                "lines": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "string",
                        "pattern": r"^(?![\s\S]*[\r\n])[\s\S]*$",
                    },
                    "description": "write only. Each string is one line and automatically followed by Enter; an empty string sends Enter once.",
                },
                "request_id": {
                    **_TERMINAL_REQUEST_ID_SCHEMA,
                    "description": "write and read only. Use the same ID for idempotent write submission and reuse it on read to query that original WRITE submission/receipt; reuse it for any retry, never a new ID.",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "read only. Absolute byte offset to read from.",
                },
                "max_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": TERMINAL_READ_MAX_BYTES,
                    "default": TERMINAL_READ_MAX_BYTES,
                    "description": "read only. Maximum bytes to read.",
                },
                "read_output": {
                    "type": "boolean",
                    "default": True,
                    "description": "read only. Set false to query status without reading output.",
                },
                "columns": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1_000,
                    "description": "resize only. Terminal width in columns.",
                },
                "rows": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1_000,
                    "description": "resize only. Terminal height in rows.",
                },
                "force": {
                    "type": "boolean",
                    "default": False,
                    "description": "close only. Force process termination if true.",
                },
            },
            "required": ["operation", "terminal_session_id"],
            "additionalProperties": False,
        },
    },
}


SHELL_COMPANION_TOOL_SCHEMAS = [
    TERMINAL_TOOL_SCHEMA,
    TERMINAL_WATCH_TOOL_SCHEMA,
]
SHELL_COMPANION_TOOL_NAMES = frozenset(schema["function"]["name"] for schema in SHELL_COMPANION_TOOL_SCHEMAS)


class _TerminalExecutor(BaseExecutor):
    def __init__(self, project_root: str, uid: str = "default"):
        """初始化终端工具身份与最近完成的会话快照。"""
        super().__init__(project_root, uid)
        self._completed_snapshot: TerminalSessionSnapshot | None = None

    def _require_runtime_context(self) -> tuple[Any, str, str]:
        """核验并返回数据库、会话及工具调用身份。"""
        tool_call_id = self.dispatch_context.tool_call_id if self.dispatch_context is not None else None
        if self.db is None or not self.session_id or not tool_call_id:
            raise RuntimeError(t(ERR_TOOL_RUNTIME_CONTEXT_MISSING))
        return self.db, self.session_id, tool_call_id

    def _derive_request_id(self, action: TerminalAction) -> str:
        """根据会话、工具调用与操作生成稳定请求标识。"""
        _, session_id, tool_call_id = self._require_runtime_context()
        request_identity = f"{session_id}:{tool_call_id}:{action.value}"
        return hashlib.sha256(request_identity.encode()).hexdigest()

    def _tool_timeout(self) -> float:
        """读取当前工具配置的有效等待时限。"""
        try:
            timeout = self.cfg.tool.tool_timeout
        except Exception:
            return 30.0
        if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and timeout > 0:
            return float(timeout)
        return 30.0

    @staticmethod
    def _dump_model(model: Any) -> str:
        """将终端协议结果序列化为工具响应。"""
        return json.dumps(model.model_dump(mode="json"), ensure_ascii=False)

    async def _wait_for_command(self, command: Any, timeout_seconds: float | None = None) -> dict[str, Any]:
        """依据工具时限等待已提交控制命令的执行结果。"""
        db, _, _ = self._require_runtime_context()
        if command.id is None:
            raise RuntimeError(t(ERR_TOOL_RUNTIME_CONTEXT_MISSING))
        return await terminal_session_manager.wait_for_command_result(
            db,
            command.id,
            self._tool_timeout() if timeout_seconds is None else timeout_seconds,
            terminal_session_id=command.terminal_session_id,
        )

    async def _get_snapshot(self, terminal_session_id: str):
        """读取当前用户与会话所属终端的状态快照。"""
        db, session_id, _ = self._require_runtime_context()
        return await terminal_session_manager.get_snapshot(
            db,
            terminal_session_id,
            self.uid,
            session_id,
        )

    async def _read_once(
        self,
        terminal_session_id: str,
        offset: int,
        max_bytes: int,
    ) -> TerminalReadResult:
        """提交一次有界输出读取并保存结果对应的会话快照。"""
        db, session_id, _ = self._require_runtime_context()
        request = TerminalReadRequest(
            terminal_session_id=terminal_session_id,
            offset=offset,
            max_bytes=max_bytes,
        )
        command, _ = await terminal_session_manager.enqueue_read(
            db,
            self.uid,
            session_id,
            request,
            self._derive_request_id(TerminalAction.READ),
        )
        result = await self._wait_for_command(command)
        snapshot = result.pop("_terminal_snapshot", None)
        self._completed_snapshot = TerminalSessionSnapshot.model_validate(snapshot) if snapshot is not None else None
        return TerminalReadResult.model_validate(result)

    async def _wait_for_resource_release(self, terminal_session_id: str, command_id: int) -> None:
        """在工具等待时限内确认终端会话记录已完成清理。"""
        _, session_id, _ = self._require_runtime_context()
        timeout_seconds = self._tool_timeout()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        while True:
            try:
                async with AsyncSessionLocal() as status_db:
                    await terminal_session_manager.get_owned_session(
                        status_db,
                        terminal_session_id,
                        self.uid,
                        session_id,
                    )
            except ResourceNotFoundException:
                return

            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(
                    t(
                        ERR_TERMINAL_COMMAND_TIMEOUT,
                        command_id=command_id,
                        timeout=timeout_seconds,
                    )
                )
            await asyncio.sleep(min(0.05, remaining))

    async def _build_action_receipt(
        self,
        request: TerminalWriteRequest | TerminalResizeRequest | TerminalCloseRequest,
    ) -> str:
        """提交终端变更命令并组装回执，关闭时协调资源释放与观察结果交接。"""
        db, session_id, _ = self._require_runtime_context()
        command, created = await terminal_session_manager.enqueue_control(
            db,
            self.uid,
            session_id,
            request,
        )
        result = await self._wait_for_command(command)
        snapshot_data = result.pop("_terminal_snapshot", None)
        if snapshot_data is not None:
            snapshot = TerminalSessionSnapshot.model_validate(snapshot_data)
            self._completed_snapshot = snapshot
        else:
            snapshot = await self._get_snapshot(request.terminal_session_id)
        receipt = TerminalActionReceipt(
            terminal_session_id=request.terminal_session_id,
            request_id=request.request_id,
            action=request.action,
            duplicate=not created,
            session_status=snapshot.status,
        )
        response = receipt.model_dump(mode="json")
        if request.action is TerminalAction.CLOSE:
            await self._wait_for_resource_release(request.terminal_session_id, command.id)
            if getattr(db, "info", {}).get(SESSION_REPLY_WORK_CLAIM_INFO_KEY) is not None:
                watches = await background_task_crud.list_terminal_watches(
                    db,
                    uid=self.uid,
                    session_id=session_id,
                    terminal_session_id=request.terminal_session_id,
                )
                await external_work_crud.record_stopped_tasks(
                    db,
                    task_ids=[watch.id for watch in watches if watch.id is not None],
                )
            response.update(
                {
                    "exit_code": result.get("exit_code"),
                    "failure_reason": result.get("failure_reason"),
                    "output": result.get("output", ""),
                    "start_offset": result.get("start_offset"),
                    "next_offset": result.get("next_offset"),
                    "latest_offset": result.get("latest_offset"),
                    "output_truncated": result.get("output_truncated", False),
                    "resources_released": True,
                }
            )
        return json.dumps(response, ensure_ascii=False)


class TerminalToolExecutor(_TerminalExecutor):
    requires_audit = True

    async def _execute_read(
        self,
        terminal_session_id: str,
        offset: int = 0,
        max_bytes: int = TERMINAL_READ_MAX_BYTES,
        request_id: str | None = None,
        read_output: bool = True,
    ) -> str:
        """读取终端状态、按需附带输出及原写入请求结果，并记录已读完成范围。"""
        status_request = TerminalStatusRequest(terminal_session_id=terminal_session_id, request_id=request_id)
        result = await self._read_once(status_request.terminal_session_id, offset, max_bytes) if read_output else None
        snapshot = self._completed_snapshot or await self._get_snapshot(status_request.terminal_session_id)
        response = snapshot.model_dump(mode="json")
        if status_request.request_id is not None:
            db, session_id, _ = self._require_runtime_context()
            response["write_request"] = await terminal_session_manager.get_write_status(
                db,
                status_request.terminal_session_id,
                self.uid,
                session_id,
                status_request.request_id,
            )
        if result is not None:
            response.update(result.model_dump(mode="json"))
            profile_id = getattr(self.profile, "id", None)
            if result.eof is True and result.read_status is not TerminalOutputReadStatus.EXPIRED and result.next_offset == result.latest_offset and isinstance(self.db, AsyncSession) and isinstance(profile_id, int) and not isinstance(profile_id, bool) and profile_id > 0:
                await terminal_watch_reply_crud.record_terminal_read(
                    self.db,
                    uid=self.uid,
                    session_id=self.session_id,
                    profile_id=profile_id,
                    terminal_session_id=result.terminal_session_id,
                    start_offset=result.start_offset,
                    next_offset=result.next_offset,
                )
        return json.dumps(response, ensure_ascii=False)

    async def _execute_write(
        self,
        terminal_session_id: str,
        data: str,
        request_id: str | None = None,
    ) -> str:
        """使用稳定请求标识提交终端输入并返回写入回执与后续读取位置。"""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._tool_timeout()
        await self._get_snapshot(terminal_session_id)
        request_id = self._derive_request_id(TerminalAction.WRITE) if request_id is None else request_id
        request = TerminalWriteRequest(
            terminal_session_id=terminal_session_id,
            request_id=request_id,
            data=data,
        )
        db, session_id, _ = self._require_runtime_context()
        command, created = await terminal_session_manager.enqueue_control(
            db,
            self.uid,
            session_id,
            request,
        )
        try:
            write_result = await self._wait_for_command(command, max(0.0, deadline - loop.time()))
        except TimeoutError as exc:
            return json.dumps(
                {
                    "status": "execution_unknown",
                    "tool_name": TERMINAL_TOOL_NAME,
                    "terminal_session_id": terminal_session_id,
                    "request_id": request_id,
                    "error_code": ERR_TERMINAL_COMMAND_TIMEOUT,
                    "error": str(exc),
                },
                ensure_ascii=False,
            )
        snapshot_data = write_result.pop("_terminal_snapshot", None)
        if snapshot_data is not None:
            latest_snapshot = TerminalSessionSnapshot.model_validate(snapshot_data)
            self._completed_snapshot = latest_snapshot
        else:
            latest_snapshot = await self._get_snapshot(terminal_session_id)
        bytes_written = write_result["bytes_written"]
        output_offset_before_write = write_result.get("output_offset_before_write")
        if not isinstance(output_offset_before_write, int) or isinstance(output_offset_before_write, bool) or output_offset_before_write < 0:
            output_offset_before_write = latest_snapshot.output_buffer.next_offset
        result = TerminalWriteResult(
            terminal_session_id=terminal_session_id,
            request_id=request_id,
            duplicate=not created,
            session_status=latest_snapshot.status,
            bytes_written=bytes_written,
            read_offset=output_offset_before_write,
        )
        return self._dump_model(result)

    async def _execute_resize(
        self,
        terminal_session_id: str,
        columns: int,
        rows: int,
    ) -> str:
        """构建指定行列尺寸的变更请求并返回操作回执。"""
        request = TerminalResizeRequest(
            terminal_session_id=terminal_session_id,
            request_id=self._derive_request_id(TerminalAction.RESIZE),
            columns=columns,
            rows=rows,
        )
        return await self._build_action_receipt(request)

    async def _execute_close(
        self,
        terminal_session_id: str,
        force: bool = False,
    ) -> str:
        """构建终端关闭请求并返回资源回收后的操作结果。"""
        request = TerminalCloseRequest(
            terminal_session_id=terminal_session_id,
            request_id=self._derive_request_id(TerminalAction.CLOSE),
            force=force,
        )
        return await self._build_action_receipt(request)

    async def execute(
        self,
        operation: str,
        terminal_session_id: str,
        *,
        offset: int = 0,
        max_bytes: int = TERMINAL_READ_MAX_BYTES,
        request_id: str | None = None,
        read_output: bool = True,
        columns: int | None = None,
        rows: int | None = None,
        force: bool = False,
        **kwargs,
    ) -> str:
        """按操作校验所需参数并分派终端读取、写入、尺寸调整或关闭。"""
        if operation == "read":
            return await self._execute_read(
                terminal_session_id=terminal_session_id,
                offset=offset,
                max_bytes=max_bytes,
                request_id=request_id,
                read_output=read_output,
            )
        if operation == "write":
            return await self._execute_write(
                terminal_session_id=terminal_session_id,
                data=normalize_terminal_write_input(kwargs),
                request_id=request_id,
            )
        if operation == "resize":
            missing_fields = [field for field, value in (("columns", columns), ("rows", rows)) if value is None]
            if missing_fields:
                raise ParameterException(
                    ERR_TOOL_MISSING_REQUIRED_ARGUMENTS,
                    fields=", ".join(missing_fields),
                )
            return await self._execute_resize(
                terminal_session_id=terminal_session_id,
                columns=columns,
                rows=rows,
            )
        if operation == "close":
            return await self._execute_close(
                terminal_session_id=terminal_session_id,
                force=force,
            )
        raise ParameterException(ERR_TERMINAL_TOOL_OPERATION_INVALID, operation=operation)


__all__ = [
    "SHELL_COMPANION_TOOL_NAMES",
    "SHELL_COMPANION_TOOL_SCHEMAS",
    "TERMINAL_TOOL_SCHEMA",
    "TERMINAL_WATCH_TOOL_SCHEMA",
    "TerminalToolExecutor",
]
