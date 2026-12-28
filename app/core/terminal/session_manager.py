"""
管理终端会话的归属、权限与创建复用，将读取和变更请求交给持久化命令队列，并查询执行结果及审计上下文。
"""

import asyncio
import hashlib
import json
from collections.abc import Iterable
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    AUDIT_TERMINAL_CONTEXT_MAX_CHARS,
    AUDIT_TERMINAL_HISTORY_LIMIT,
    ERR_TERMINAL_ACTION_NOT_ALLOWED,
    ERR_TERMINAL_COMMAND_FAILED,
    ERR_TERMINAL_COMMAND_REQUEST_CONFLICT,
    ERR_TERMINAL_COMMAND_TIMEOUT,
    ERR_TERMINAL_MUTATING_REQUEST_REQUIRED,
    ERR_TERMINAL_PROCESS_ACTION_INVALID,
    ERR_TERMINAL_PTY_CLOSED,
    ERR_TERMINAL_SESSION_ACCESS_DENIED,
    ERR_TERMINAL_SESSION_NOT_FOUND,
    ERR_TOOL_SHELL_INTERACTIVE_AUDIT_BINDING_REQUIRED,
)
from app.core.crud.task.background import background_task_crud
from app.core.crud.terminal.session import (
    terminal_control_command_crud,
    terminal_session_crud,
)
from app.core.exceptions import ForbiddenException, ParameterException, ResourceNotFoundException
from app.core.i18n import t
from app.core.terminal.schemas import (
    ALL_TERMINAL_ACTIONS,
    TERMINAL_SESSION_FINAL_STATUSES,
    TerminalAction,
    TerminalOutputBufferState,
    TerminalPermissionScope,
    TerminalReadRequest,
    TerminalSessionSnapshot,
    TerminalStatusRequest,
)
from app.models.terminal_session import TerminalControlCommand, TerminalControlCommandStatus, TerminalSession

from .manager_common import (
    _TERMINAL_MUTATING_REQUEST_TYPES,
    TerminalMutatingRequest,
)
from .session_runtime_common import (
    _read_without_driver_result,
    _terminal_output_buffer,
)

__all__ = [
    "TerminalSessionManager",
]


class TerminalSessionManager:
    async def create_session(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        original_tool_call_id: str,
        audit_record_id: int | None,
        audit_execution_record_id: int | None,
        command: str,
        working_directory: str,
        allowed_actions: Iterable[TerminalAction | str],
        output_capacity_bytes: int = 1_048_576,
        terminal_session_id: str | None = None,
        commit: bool = True,
    ) -> TerminalSession:
        """校验审计绑定并保存终端会话及权限范围。"""
        self._validate_audit_binding(audit_record_id, audit_execution_record_id)
        if terminal_session_id is not None:
            terminal_session_id = TerminalStatusRequest(terminal_session_id=terminal_session_id).terminal_session_id
        output_buffer = TerminalOutputBufferState(
            capacity_bytes=output_capacity_bytes,
            oldest_offset=0,
            next_offset=0,
            oldest_sequence=1,
            next_sequence=1,
        )
        permission_scope = TerminalPermissionScope(
            owner_uid=uid,
            owner_session_id=session_id,
            original_tool_call_id=original_tool_call_id,
            audit_record_id=audit_record_id,
            audit_execution_record_id=audit_execution_record_id,
            allowed_actions=allowed_actions,
        )
        return await terminal_session_crud.create_session(
            db,
            uid=permission_scope.owner_uid,
            session_id=permission_scope.owner_session_id,
            profile_id=profile_id,
            original_tool_call_id=permission_scope.original_tool_call_id,
            audit_record_id=permission_scope.audit_record_id,
            audit_execution_record_id=permission_scope.audit_execution_record_id,
            command=command,
            working_directory=working_directory,
            allowed_actions=permission_scope.allowed_actions,
            output_capacity_bytes=output_buffer.capacity_bytes,
            terminal_session_id=terminal_session_id,
            commit=commit,
        )

    async def get_or_create_session_for_execution(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        original_tool_call_id: str,
        audit_record_id: int | None,
        audit_execution_record_id: int | None,
        command: str,
        working_directory: str,
        allowed_actions: Iterable[TerminalAction | str],
    ) -> TerminalSession:
        """按审计执行或工具调用身份复用匹配会话，或创建终端记录。"""
        self._validate_audit_binding(audit_record_id, audit_execution_record_id)
        expected_allowed_actions = frozenset(TerminalAction(action).value for action in allowed_actions)
        has_audit_binding = audit_record_id is not None and audit_execution_record_id is not None
        if has_audit_binding:
            existing = await terminal_session_crud.get_by_audit_execution_record_id(db, audit_execution_record_id)
        else:
            existing = await terminal_session_crud.get_by_unaudited_identity(
                db,
                uid=uid,
                session_id=session_id,
                original_tool_call_id=original_tool_call_id,
            )
        if existing is not None:
            self._validate_execution_session(
                existing,
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                original_tool_call_id=original_tool_call_id,
                audit_record_id=audit_record_id,
                audit_execution_record_id=audit_execution_record_id,
                command=command,
                working_directory=working_directory,
                allowed_actions=expected_allowed_actions,
            )
            return existing

        try:
            return await self.create_session(
                db,
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                original_tool_call_id=original_tool_call_id,
                audit_record_id=audit_record_id,
                audit_execution_record_id=audit_execution_record_id,
                command=command,
                working_directory=working_directory,
                allowed_actions=expected_allowed_actions,
            )
        except IntegrityError:
            await db.rollback()
            if has_audit_binding:
                existing = await terminal_session_crud.get_by_audit_execution_record_id(db, audit_execution_record_id)
            else:
                existing = await terminal_session_crud.get_by_unaudited_identity(
                    db,
                    uid=uid,
                    session_id=session_id,
                    original_tool_call_id=original_tool_call_id,
                )
            if existing is None:
                raise
            self._validate_execution_session(
                existing,
                uid=uid,
                session_id=session_id,
                profile_id=profile_id,
                original_tool_call_id=original_tool_call_id,
                audit_record_id=audit_record_id,
                audit_execution_record_id=audit_execution_record_id,
                command=command,
                working_directory=working_directory,
                allowed_actions=expected_allowed_actions,
            )
            return existing

    @staticmethod
    def _validate_execution_session(
        terminal_session: TerminalSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        original_tool_call_id: str,
        audit_record_id: int | None,
        audit_execution_record_id: int | None,
        command: str,
        working_directory: str,
        allowed_actions: frozenset[str],
    ) -> None:
        """核验既有终端与本次执行的归属、命令、目录和权限一致。"""
        if (
            terminal_session.uid != uid
            or terminal_session.session_id != session_id
            or terminal_session.profile_id != profile_id
            or terminal_session.original_tool_call_id != original_tool_call_id
            or terminal_session.audit_record_id != audit_record_id
            or terminal_session.audit_execution_record_id != audit_execution_record_id
            or terminal_session.command != command
            or terminal_session.working_directory != working_directory
            or frozenset(action for action in terminal_session.allowed_actions if action in {available_action.value for available_action in ALL_TERMINAL_ACTIONS}) != allowed_actions
        ):
            raise ForbiddenException(
                ERR_TERMINAL_SESSION_ACCESS_DENIED,
                terminal_session_id=terminal_session.terminal_session_id,
            )

    @staticmethod
    def _validate_audit_binding(
        audit_record_id: int | None,
        audit_execution_record_id: int | None,
    ) -> None:
        """校验审计记录与执行记录的成对关联。"""
        if (audit_record_id is None) != (audit_execution_record_id is None):
            raise RuntimeError(t(ERR_TOOL_SHELL_INTERACTIVE_AUDIT_BINDING_REQUIRED))

    async def get_owned_session(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        uid: str,
        session_id: str,
        *,
        lock: bool = False,
    ) -> TerminalSession:
        """读取并按需锁定指定用户和聊天会话所属的终端。"""
        if lock:
            terminal_session = await terminal_session_crud.lock_session(db, terminal_session_id)
        else:
            terminal_session = await terminal_session_crud.get(db, terminal_session_id)
        if terminal_session is None:
            raise ResourceNotFoundException(
                ERR_TERMINAL_SESSION_NOT_FOUND,
                terminal_session_id=terminal_session_id,
            )
        if terminal_session.uid != uid or terminal_session.session_id != session_id:
            raise ForbiddenException(
                ERR_TERMINAL_SESSION_ACCESS_DENIED,
                terminal_session_id=terminal_session_id,
            )
        return terminal_session

    async def get_audit_context(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        uid: str,
        session_id: str,
    ) -> dict[str, Any]:
        """在字符预算内组装初始命令与近期控制记录供审计使用。"""
        terminal_session = await self.get_owned_session(db, terminal_session_id, uid, session_id)
        commands = await terminal_control_command_crud.list_recent_by_session(
            db,
            terminal_session_id,
            limit=AUDIT_TERMINAL_HISTORY_LIMIT + 1,
        )
        history_truncated = len(commands) > AUDIT_TERMINAL_HISTORY_LIMIT
        recent_commands = commands[:AUDIT_TERMINAL_HISTORY_LIMIT]

        command_text = terminal_session.command or ""
        command_budget = AUDIT_TERMINAL_CONTEXT_MAX_CHARS // 4
        command_truncated = len(command_text) > command_budget
        command = command_text[:command_budget]
        remaining_chars = AUDIT_TERMINAL_CONTEXT_MAX_CHARS - len(command)
        history_truncated = history_truncated or command_truncated
        history: list[dict[str, Any]] = []

        def retain_latest_text(value: str) -> tuple[str, bool]:
            """在剩余字符预算内保留文本尾部并返回裁剪标记。"""
            nonlocal remaining_chars
            if len(value) <= remaining_chars:
                remaining_chars -= len(value)
                return value, False
            if remaining_chars <= 0:
                return "", True
            retained = value[-remaining_chars:]
            remaining_chars = 0
            return retained, True

        for control_command in recent_commands:
            action = getattr(control_command.action, "value", control_command.action)
            status = getattr(control_command.status, "value", control_command.status)
            item: dict[str, Any] = {
                "id": control_command.id,
                "action": action,
                "status": status,
            }
            payload = control_command.payload or {}
            result = control_command.result or {}

            if action == TerminalAction.WRITE.value:
                data = payload.get("data")
                item["data"] = data
                item["data_truncated"] = False
                if isinstance(data, str):
                    item["data"], item["data_truncated"] = retain_latest_text(data)
                    history_truncated = history_truncated or item["data_truncated"]
                if status == TerminalControlCommandStatus.SUCCEEDED.value and "bytes_written" in result:
                    item["bytes_written"] = result["bytes_written"]
            elif action == TerminalAction.READ.value:
                read_status = result.get("read_status")
                read_status_value = getattr(read_status, "value", read_status)
                status_truncated = isinstance(read_status_value, str) and read_status_value.lower() in {
                    "truncated",
                    "expired",
                }
                if "read_status" in result:
                    item["read_status"] = read_status
                output_truncated = bool(result.get("output_truncated", False)) or status_truncated
                if "output" in result:
                    output = result["output"]
                    if isinstance(output, str):
                        item["output"], context_truncated = retain_latest_text(output)
                        output_truncated = output_truncated or context_truncated
                    else:
                        item["output"] = output
                if "output_truncated" in result or output_truncated:
                    item["output_truncated"] = output_truncated
                history_truncated = history_truncated or output_truncated

            history.append(item)

        history.reverse()
        return {
            "terminal_session_id": terminal_session.terminal_session_id,
            "command": command,
            "command_truncated": command_truncated,
            "initial_working_directory": terminal_session.working_directory,
            "status": getattr(terminal_session.status, "value", terminal_session.status),
            "history": history,
            "history_truncated": history_truncated,
            "output_is_live": False,
        }

    async def get_snapshot(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        uid: str,
        session_id: str,
    ) -> TerminalSessionSnapshot:
        """校验状态查看权限并返回终端快照。"""
        terminal_session = await self.get_owned_session(db, terminal_session_id, uid, session_id)
        if TerminalAction.STATUS.value not in terminal_session.allowed_actions:
            raise ForbiddenException(
                ERR_TERMINAL_ACTION_NOT_ALLOWED,
                terminal_session_id=terminal_session_id,
                action=TerminalAction.STATUS.value,
            )
        return self._build_terminal_snapshot(terminal_session)

    @staticmethod
    def _build_terminal_snapshot(terminal_session: TerminalSession) -> TerminalSessionSnapshot:
        """将终端记录组装为包含权限与输出范围的协议快照。"""
        permission_scope = TerminalPermissionScope(
            owner_uid=terminal_session.uid,
            owner_session_id=terminal_session.session_id,
            original_tool_call_id=terminal_session.original_tool_call_id,
            audit_record_id=terminal_session.audit_record_id,
            audit_execution_record_id=terminal_session.audit_execution_record_id,
            allowed_actions=frozenset(action for action in ALL_TERMINAL_ACTIONS if action.value in terminal_session.allowed_actions),
        )
        output_buffer = TerminalOutputBufferState(
            capacity_bytes=terminal_session.output_capacity_bytes,
            oldest_offset=terminal_session.oldest_output_offset,
            next_offset=terminal_session.next_output_offset,
            oldest_sequence=terminal_session.oldest_output_sequence,
            next_sequence=terminal_session.next_output_sequence,
        )
        return TerminalSessionSnapshot(
            terminal_session_id=terminal_session.terminal_session_id,
            status=terminal_session.status,
            permission_scope=permission_scope,
            output_buffer=output_buffer,
            exit_code=terminal_session.exit_code,
            failure_reason=terminal_session.failure_reason,
        )

    async def get_write_status(
        self,
        db: AsyncSession,
        terminal_session_id: str,
        uid: str,
        session_id: str,
        request_id: str,
    ) -> dict[str, Any]:
        """根据写入请求标识读取命令状态及执行结果。"""
        request = TerminalStatusRequest(
            terminal_session_id=terminal_session_id,
            request_id=request_id,
        )
        terminal_session = await self.get_owned_session(
            db,
            request.terminal_session_id,
            uid,
            session_id,
        )
        if TerminalAction.STATUS.value not in terminal_session.allowed_actions:
            raise ForbiddenException(
                ERR_TERMINAL_ACTION_NOT_ALLOWED,
                terminal_session_id=request.terminal_session_id,
                action=TerminalAction.STATUS.value,
            )

        command = await terminal_control_command_crud.get_by_session_request(
            db,
            request.terminal_session_id,
            request.request_id,
        )
        if command is None:
            return {
                "request_id": request.request_id,
                "command_status": "not_found",
                "result": None,
                "error": None,
            }
        if command.action != TerminalAction.WRITE:
            raise ParameterException(
                ERR_TERMINAL_COMMAND_REQUEST_CONFLICT,
                terminal_session_id=request.terminal_session_id,
                action=TerminalAction.WRITE.value,
                request_id=request.request_id,
            )
        return {
            "request_id": request.request_id,
            "command_status": command.status.value,
            "result": command.result,
            "error": command.error,
        }

    async def enqueue_control(
        self,
        db: AsyncSession,
        uid: str,
        session_id: str,
        request: TerminalMutatingRequest,
    ) -> tuple[TerminalControlCommand, bool]:
        """校验操作权限与请求身份并保存或复用终端变更命令。"""
        if not isinstance(request, _TERMINAL_MUTATING_REQUEST_TYPES):
            raise ParameterException(ERR_TERMINAL_MUTATING_REQUEST_REQUIRED)

        terminal_session = await self.get_owned_session(
            db,
            request.terminal_session_id,
            uid,
            session_id,
            lock=True,
        )
        if request.action.value not in terminal_session.allowed_actions:
            raise ForbiddenException(
                ERR_TERMINAL_ACTION_NOT_ALLOWED,
                terminal_session_id=request.terminal_session_id,
                action=request.action.value,
            )

        payload = request.model_dump(mode="json", exclude={"terminal_session_id", "request_id"})
        serialized_payload = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        payload_hash = hashlib.sha256(serialized_payload.encode("utf-8")).hexdigest()
        existing = await terminal_control_command_crud.get_by_session_request(
            db,
            request.terminal_session_id,
            request.request_id,
        )
        if existing is not None:
            self._validate_request_identity(existing, request.action, payload_hash, request.terminal_session_id, request.request_id)
            await self._complete_unowned_terminal_command(db, terminal_session, existing)
            await db.commit()
            return existing, False

        command, created = await terminal_control_command_crud.enqueue(
            db,
            request.terminal_session_id,
            request.request_id,
            request.action,
            payload,
            payload_hash,
        )
        if not created:
            self._validate_request_identity(command, request.action, payload_hash, request.terminal_session_id, request.request_id)
        await self._complete_unowned_terminal_command(db, terminal_session, command)
        return command, created

    async def enqueue_read(
        self,
        db: AsyncSession,
        uid: str,
        session_id: str,
        request: TerminalReadRequest,
        request_id: str,
    ) -> tuple[TerminalControlCommand, bool]:
        """校验读取权限与请求身份并保存或复用读取命令。"""
        terminal_session = await self.get_owned_session(
            db,
            request.terminal_session_id,
            uid,
            session_id,
            lock=True,
        )
        if request.action.value not in terminal_session.allowed_actions:
            raise ForbiddenException(
                ERR_TERMINAL_ACTION_NOT_ALLOWED,
                terminal_session_id=request.terminal_session_id,
                action=request.action.value,
            )

        payload = request.model_dump(mode="json", exclude={"terminal_session_id"})
        serialized_payload = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        payload_hash = hashlib.sha256(serialized_payload.encode("utf-8")).hexdigest()
        existing = await terminal_control_command_crud.get_by_session_request(
            db,
            request.terminal_session_id,
            request_id,
        )
        if existing is not None:
            self._validate_request_identity(existing, request.action, payload_hash, request.terminal_session_id, request_id)
            await self._complete_unowned_terminal_command(db, terminal_session, existing)
            await db.commit()
            return existing, False

        command, created = await terminal_control_command_crud.enqueue(
            db,
            request.terminal_session_id,
            request_id,
            request.action,
            payload,
            payload_hash,
        )
        if not created:
            self._validate_request_identity(command, request.action, payload_hash, request.terminal_session_id, request_id)
        await self._complete_unowned_terminal_command(db, terminal_session, command)
        return command, created

    async def _complete_unowned_terminal_command(
        self,
        db: AsyncSession,
        terminal_session: TerminalSession,
        command: TerminalControlCommand,
    ) -> None:
        """为已结束且已释放归属的终端处理待执行命令及关闭清理。"""
        if terminal_session.status not in TERMINAL_SESSION_FINAL_STATUSES or terminal_session.locked_by is not None or command.id is None or command.status != TerminalControlCommandStatus.PENDING:
            return

        try:
            action = TerminalAction(command.action)
        except (TypeError, ValueError):
            await terminal_control_command_crud.complete_unowned_pending(
                db,
                terminal_session.terminal_session_id,
                command.id,
                error=t(ERR_TERMINAL_PROCESS_ACTION_INVALID, action=command.action),
            )
            return

        if action is TerminalAction.READ:
            try:
                result = _read_without_driver_result(
                    terminal_session.terminal_session_id,
                    _terminal_output_buffer(terminal_session),
                    command.payload,
                )
            except Exception as exc:
                await terminal_control_command_crud.complete_unowned_pending(
                    db,
                    terminal_session.terminal_session_id,
                    command.id,
                    error=str(exc),
                )
            else:
                await terminal_control_command_crud.complete_unowned_pending(
                    db,
                    terminal_session.terminal_session_id,
                    command.id,
                    result=result,
                )
            return

        if action is TerminalAction.CLOSE:
            next_offset = terminal_session.next_output_offset
            result: dict[str, Any] = {
                "status": terminal_session.status.value,
                "exit_code": terminal_session.exit_code,
                "failure_reason": terminal_session.failure_reason,
                "output": "",
                "start_offset": next_offset,
                "next_offset": next_offset,
                "latest_offset": next_offset,
                "output_truncated": next_offset > 0,
            }
            completed = await terminal_control_command_crud.complete_unowned_pending(
                db,
                terminal_session.terminal_session_id,
                command.id,
                result=result,
                commit=False,
            )
            if completed:
                from app.core.background_tasks.terminal_watch_coordinator import persist_terminal_completion

                from .audit_lifecycle import cleanup_terminal_session

                session_status = terminal_session.status.value
                process_exited = session_status == "exited"
                await persist_terminal_completion(
                    db,
                    terminal_session=terminal_session,
                    content={
                        "terminal_session_id": terminal_session.terminal_session_id,
                        "event": "process_exit" if process_exited else "terminal_error",
                        "after_offset": next_offset,
                        "session_status": session_status,
                        "exit_code": terminal_session.exit_code,
                        "failure_reason": terminal_session.failure_reason,
                        "output": "",
                        "start_offset": next_offset,
                        "next_offset": next_offset,
                        "latest_offset": next_offset,
                        "output_truncated": next_offset > 0,
                        "eof": True,
                        "condition": "process_exit",
                        "matched": process_exited,
                        "watch_results": {},
                    },
                    command_results={
                        str(command.id): {
                            "status": TerminalControlCommandStatus.SUCCEEDED.value,
                            "result": result,
                            "error": None,
                            "snapshot": self._build_terminal_snapshot(terminal_session).model_dump(mode="json"),
                        }
                    },
                )
                await cleanup_terminal_session(
                    db,
                    terminal_session=terminal_session,
                    failure_reason=terminal_session.failure_reason or t(ERR_TERMINAL_PTY_CLOSED),
                    cancel_watch=False,
                    process_closed=False,
                )
                await db.commit()
            return

        await terminal_control_command_crud.complete_unowned_pending(
            db,
            terminal_session.terminal_session_id,
            command.id,
            error=t(ERR_TERMINAL_PTY_CLOSED),
        )

    async def wait_for_command_result(
        self,
        db: AsyncSession,
        command_id: int,
        timeout_seconds: float,
        poll_interval_seconds: float = 0.05,
        *,
        terminal_session_id: str | None = None,
    ) -> dict[str, Any]:
        """在等待时限内查询命令或已保存完成结果，返回结果与终端快照。"""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        known_terminal_session_id = terminal_session_id
        while True:
            command = await terminal_control_command_crud.get(db, command_id)
            if command is not None:
                known_terminal_session_id = command.terminal_session_id
                if command.status == TerminalControlCommandStatus.FAILED:
                    raise RuntimeError(
                        t(
                            ERR_TERMINAL_COMMAND_FAILED,
                            error=command.error or "",
                        )
                    )
                if command.status == TerminalControlCommandStatus.SUCCEEDED:
                    terminal_session = await terminal_session_crud.get(db, known_terminal_session_id)
                    if terminal_session is not None:
                        result = dict(command.result or {})
                        result["_terminal_snapshot"] = self._build_terminal_snapshot(terminal_session).model_dump(mode="json")
                        return result

            if known_terminal_session_id is not None:
                entry = await background_task_crud.get_terminal_command_result(
                    db,
                    terminal_session_id=known_terminal_session_id,
                    command_id=command_id,
                )
                if entry is not None:
                    if entry.get("status") == TerminalControlCommandStatus.SUCCEEDED.value:
                        result = dict(entry.get("result") or {})
                        result["_terminal_snapshot"] = entry["snapshot"]
                        return result
                    if entry.get("status") == TerminalControlCommandStatus.FAILED.value:
                        raise RuntimeError(
                            t(
                                ERR_TERMINAL_COMMAND_FAILED,
                                error=entry.get("error") or "",
                            )
                        )

            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(
                    t(
                        ERR_TERMINAL_COMMAND_TIMEOUT,
                        command_id=command_id,
                        timeout=timeout_seconds,
                    )
                )
            await asyncio.sleep(min(poll_interval_seconds, remaining))

    @staticmethod
    def _validate_request_identity(
        command: TerminalControlCommand,
        action: TerminalAction,
        payload_hash: str,
        terminal_session_id: str,
        request_id: str,
    ) -> None:
        """核验重复请求绑定的操作与参数摘要。"""
        if command.action != action or command.payload_hash != payload_hash:
            raise ParameterException(
                ERR_TERMINAL_COMMAND_REQUEST_CONFLICT,
                terminal_session_id=terminal_session_id,
                action=action.value,
                request_id=request_id,
            )
