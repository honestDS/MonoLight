"""
提供当前会话 Todo 计划的读取与整份替换，校验条目和版本要求，并返回计划内容及更新结果。
"""

import inspect
import json
from typing import Any

from app.core.constants import (
    ERR_BACKGROUND_TASK_UNSUPPORTED,
    ERR_TOOL_TODO_CONTENT_INVALID,
    ERR_TOOL_TODO_CONTENT_TOO_LONG,
    ERR_TOOL_TODO_DUPLICATE_CONTENT,
    ERR_TOOL_TODO_EXPECTED_REVISION_INVALID,
    ERR_TOOL_TODO_EXPECTED_REVISION_REQUIRED,
    ERR_TOOL_TODO_ITEM_INVALID,
    ERR_TOOL_TODO_MULTIPLE_IN_PROGRESS,
    ERR_TOOL_TODO_OPERATION_INVALID,
    ERR_TOOL_TODO_READ_EXPECTED_REVISION_FORBIDDEN,
    ERR_TOOL_TODO_READ_REPLACE_EXISTING_FORBIDDEN,
    ERR_TOOL_TODO_READ_TODOS_FORBIDDEN,
    ERR_TOOL_TODO_REPLACE_EXISTING_INVALID,
    ERR_TOOL_TODO_REPLACE_EXISTING_REQUIRED,
    ERR_TOOL_TODO_REVISION_CONFLICT,
    ERR_TOOL_TODO_STATUS_INVALID,
    ERR_TOOL_TODO_TODOS_INVALID,
    ERR_TOOL_TODO_TODOS_REQUIRED,
    ERR_TOOL_TODO_TOO_MANY_ITEMS,
    ERR_TOOL_TODO_UNAVAILABLE,
    ERR_TOOL_UNSUPPORTED_ARGUMENTS,
    MANAGE_TODO_TOOL_NAME,
    SESSION_TODO_ALLOWED_STATUSES,
    SESSION_TODO_MAX_CONTENT_CHARS,
    SESSION_TODO_MAX_ITEMS,
)
from app.core.crud.session.todo import SessionTodoWriteResult, session_todo_crud
from app.core.i18n import t
from app.core.tools.base import BaseExecutor

_TODO_STATUSES = ("pending", "in_progress", "completed")
_TODO_ARGUMENTS = frozenset({"operation", "todos", "expected_revision", "replace_existing"})
_MISSING = object()


MANAGE_TODO_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": MANAGE_TODO_TOOL_NAME,
        "description": "Read or replace the complete Todo plan for the current session.",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["read", "write"],
                    "description": "The operation to perform.",
                },
                "todos": {
                    "type": "array",
                    "maxItems": SESSION_TODO_MAX_ITEMS,
                    "description": "The complete Todo list required for write.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": SESSION_TODO_MAX_CONTENT_CHARS,
                            },
                            "status": {
                                "type": "string",
                                "enum": _TODO_STATUSES,
                            },
                        },
                        "required": ["content", "status"],
                        "additionalProperties": False,
                    },
                },
                "expected_revision": {
                    "type": "integer",
                    "minimum": 0,
                },
                "replace_existing": {
                    "type": "boolean",
                    "default": False,
                },
            },
            "required": ["operation"],
            "additionalProperties": False,
        },
    },
}


def _success(operation: str, revision: int, todos: list[dict[str, str]]) -> str:
    """组装操作成功后的计划版本与待办条目。"""
    return json.dumps(
        {
            "status": "success",
            "operation": operation,
            "revision": revision,
            "todos": todos,
        },
        ensure_ascii=False,
    )


def _failure(operation: str | None, error: str) -> str:
    """将操作与业务提示组装为工具结果。"""
    payload: dict[str, Any] = {"status": "failed"}
    if operation is not None:
        payload["operation"] = operation
    payload["error"] = error
    return json.dumps(payload, ensure_ascii=False)


def validate_manage_todo_arguments(
    arguments: dict[str, Any],
) -> tuple[str | None, list[dict[str, str]] | None, str | None]:
    """校验操作字段、计划版本及待办内容和状态，返回规范条目与校验提示。"""
    if not isinstance(arguments, dict):
        return None, None, t(ERR_TOOL_TODO_OPERATION_INVALID)

    raw_operation = arguments.get("operation")
    operation = raw_operation if isinstance(raw_operation, str) else None

    unsupported = sorted(
        (field for field in arguments if field not in _TODO_ARGUMENTS),
        key=str,
    )
    if unsupported:
        return (
            operation,
            None,
            t(
                ERR_TOOL_UNSUPPORTED_ARGUMENTS,
                tool_name=MANAGE_TODO_TOOL_NAME,
                fields=", ".join(str(field) for field in unsupported),
            ),
        )

    if not isinstance(raw_operation, str) or raw_operation not in {"read", "write"}:
        return operation, None, t(ERR_TOOL_TODO_OPERATION_INVALID)

    if raw_operation == "read":
        if "todos" in arguments:
            return operation, None, t(ERR_TOOL_TODO_READ_TODOS_FORBIDDEN)
        if "expected_revision" in arguments:
            return operation, None, t(ERR_TOOL_TODO_READ_EXPECTED_REVISION_FORBIDDEN)
        if "replace_existing" in arguments:
            return operation, None, t(ERR_TOOL_TODO_READ_REPLACE_EXISTING_FORBIDDEN)
        return operation, None, None

    if "expected_revision" not in arguments:
        return operation, None, t(ERR_TOOL_TODO_EXPECTED_REVISION_REQUIRED)

    expected_revision = arguments["expected_revision"]
    if not isinstance(expected_revision, int) or isinstance(expected_revision, bool) or expected_revision < 0:
        return operation, None, t(ERR_TOOL_TODO_EXPECTED_REVISION_INVALID)

    if "replace_existing" in arguments and not isinstance(arguments["replace_existing"], bool):
        return operation, None, t(ERR_TOOL_TODO_REPLACE_EXISTING_INVALID)

    if "todos" not in arguments:
        return operation, None, t(ERR_TOOL_TODO_TODOS_REQUIRED)

    todos = arguments["todos"]
    if not isinstance(todos, list):
        return operation, None, t(ERR_TOOL_TODO_TODOS_INVALID)
    if len(todos) > SESSION_TODO_MAX_ITEMS:
        return operation, None, t(ERR_TOOL_TODO_TOO_MANY_ITEMS, maximum=SESSION_TODO_MAX_ITEMS)

    normalized_todos: list[dict[str, str]] = []
    seen_contents: set[str] = set()
    in_progress_count = 0
    for item_index, item in enumerate(todos):
        if not isinstance(item, dict) or set(item) != {"content", "status"}:
            return operation, None, t(ERR_TOOL_TODO_ITEM_INVALID, index=item_index)

        content = item["content"]
        if not isinstance(content, str):
            return operation, None, t(ERR_TOOL_TODO_CONTENT_INVALID, index=item_index)
        content = content.strip()
        if not content:
            return operation, None, t(ERR_TOOL_TODO_CONTENT_INVALID, index=item_index)
        if len(content) > SESSION_TODO_MAX_CONTENT_CHARS:
            return (
                operation,
                None,
                t(
                    ERR_TOOL_TODO_CONTENT_TOO_LONG,
                    index=item_index,
                    maximum=SESSION_TODO_MAX_CONTENT_CHARS,
                ),
            )
        if content in seen_contents:
            return operation, None, t(ERR_TOOL_TODO_DUPLICATE_CONTENT, index=item_index)
        seen_contents.add(content)

        status = item["status"]
        if not isinstance(status, str) or status not in SESSION_TODO_ALLOWED_STATUSES:
            return operation, None, t(ERR_TOOL_TODO_STATUS_INVALID, index=item_index)
        if status == "in_progress":
            in_progress_count += 1
            if in_progress_count > 1:
                return operation, None, t(ERR_TOOL_TODO_MULTIPLE_IN_PROGRESS)

        normalized_todos.append({"content": content, "status": status})

    return operation, normalized_todos, None


def _plan_value(plan: Any, field: str) -> Any:
    """从字典或计划对象读取指定字段。"""
    if isinstance(plan, dict):
        return plan.get(field, _MISSING)
    return getattr(plan, field, _MISSING)


def _normalized_plan(plan: Any) -> tuple[int, list[dict[str, str]]] | None:
    """校验已保存计划的版本和待办条目并返回规范结果。"""
    revision = _plan_value(plan, "revision")
    todos = _plan_value(plan, "todos")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
        return None
    _, normalized_todos, error = validate_manage_todo_arguments(
        {
            "operation": "write",
            "todos": todos,
            "expected_revision": 0,
            "replace_existing": True,
        }
    )
    if error is not None or normalized_todos is None:
        return None
    return revision, normalized_todos


async def _rollback_safely(db: Any) -> None:
    """调用当前数据库会话提供的事务回滚入口并等待完成。"""
    try:
        rollback = getattr(db, "rollback", None)
        if not callable(rollback):
            return
        result = rollback()
        if inspect.isawaitable(result):
            await result
    except Exception:
        pass


def _failure_with_plan(
    operation: str,
    error: str,
    revision: int,
    todos: list[dict[str, str]],
) -> str:
    """将业务提示与当前计划版本及条目一并返回。"""
    return json.dumps(
        {
            "status": "failed",
            "operation": operation,
            "error": error,
            "revision": revision,
            "todos": todos,
        },
        ensure_ascii=False,
    )


class ManageTodoExecutor(BaseExecutor):
    requires_audit = False

    def _runtime_identity(self) -> tuple[Any, Any]:
        """优先从分发上下文确定计划所属用户与会话。"""
        dispatch_context = self.dispatch_context
        if dispatch_context is not None:
            return (
                getattr(dispatch_context, "uid", None),
                getattr(dispatch_context, "session_id", None),
            )
        return self.uid, self.session_id

    async def execute(
        self,
        operation: str,
        todos: Any = _MISSING,
        expected_revision: Any = _MISSING,
        replace_existing: Any = _MISSING,
    ) -> str:
        """校验运行身份后读取计划或按预期版本替换计划，并返回当前计划与处理结果。"""
        arguments: dict[str, Any] = {"operation": operation}
        if todos is not _MISSING:
            arguments["todos"] = todos
        if expected_revision is not _MISSING:
            arguments["expected_revision"] = expected_revision
        if replace_existing is not _MISSING:
            arguments["replace_existing"] = replace_existing

        normalized_operation, normalized_todos, validation_error = validate_manage_todo_arguments(arguments)
        if validation_error:
            return _failure(normalized_operation, validation_error)

        dispatch_context = self.dispatch_context
        if dispatch_context is not None and getattr(dispatch_context, "is_background", False):
            return _failure(
                normalized_operation,
                t(ERR_BACKGROUND_TASK_UNSUPPORTED, tool_name=MANAGE_TODO_TOOL_NAME),
            )

        if self.db is None and dispatch_context is not None:
            context_db = getattr(dispatch_context, "db", None)
            if context_db is not None:
                self.db = context_db

        runtime_uid, runtime_session_id = self._runtime_identity()
        if self.db is None or not isinstance(runtime_uid, str) or not runtime_uid.strip() or not isinstance(runtime_session_id, str) or not runtime_session_id.strip():
            return _failure(normalized_operation, t(ERR_TOOL_TODO_UNAVAILABLE))

        try:
            if normalized_operation == "read":
                read_result = await session_todo_crud.read(
                    self.db,
                    uid=runtime_uid,
                    session_id=runtime_session_id,
                )
                if not isinstance(read_result, tuple) or len(read_result) != 2:
                    await _rollback_safely(self.db)
                    return _failure(normalized_operation, t(ERR_TOOL_TODO_UNAVAILABLE))
                session_exists, plan = read_result
                if session_exists is not True:
                    await _rollback_safely(self.db)
                    return _failure(normalized_operation, t(ERR_TOOL_TODO_UNAVAILABLE))
                if plan is None:
                    return _success(normalized_operation, 0, [])
                normalized_plan = _normalized_plan(plan)
                if normalized_plan is None:
                    await _rollback_safely(self.db)
                    return _failure(normalized_operation, t(ERR_TOOL_TODO_UNAVAILABLE))
                revision, stored_todos = normalized_plan
                return _success(normalized_operation, revision, stored_todos)

            write_result = await session_todo_crud.write(
                self.db,
                uid=runtime_uid,
                session_id=runtime_session_id,
                todos=normalized_todos,
                expected_revision=arguments["expected_revision"],
                replace_existing=arguments.get("replace_existing", False),
            )
            if not isinstance(write_result, SessionTodoWriteResult) or write_result.session_exists is not True:
                await _rollback_safely(self.db)
                return _failure(normalized_operation, t(ERR_TOOL_TODO_UNAVAILABLE))

            if write_result.plan is None and write_result.written is True:
                await _rollback_safely(self.db)
                return _failure(normalized_operation, t(ERR_TOOL_TODO_UNAVAILABLE))
            if write_result.plan is None:
                current_revision, current_todos = 0, []
            else:
                normalized_plan = _normalized_plan(write_result.plan)
                if normalized_plan is None:
                    await _rollback_safely(self.db)
                    return _failure(normalized_operation, t(ERR_TOOL_TODO_UNAVAILABLE))
                current_revision, current_todos = normalized_plan

            if write_result.written is not True:
                expected_revision = arguments["expected_revision"]
                if current_revision != expected_revision:
                    await _rollback_safely(self.db)
                    return _failure_with_plan(
                        normalized_operation,
                        t(ERR_TOOL_TODO_REVISION_CONFLICT),
                        current_revision,
                        current_todos,
                    )
                if not arguments.get("replace_existing", False) and any(item["status"] != "completed" for item in current_todos):
                    await _rollback_safely(self.db)
                    return _failure_with_plan(
                        normalized_operation,
                        t(ERR_TOOL_TODO_REPLACE_EXISTING_REQUIRED),
                        current_revision,
                        current_todos,
                    )
                await _rollback_safely(self.db)
                return _failure(normalized_operation, t(ERR_TOOL_TODO_UNAVAILABLE))

            return _success(normalized_operation, current_revision, current_todos)
        except Exception:
            await _rollback_safely(self.db)
            return _failure(normalized_operation, t(ERR_TOOL_TODO_UNAVAILABLE))


__all__ = [
    "MANAGE_TODO_TOOL_NAME",
    "MANAGE_TODO_TOOL_SCHEMA",
    "ManageTodoExecutor",
    "validate_manage_todo_arguments",
]
