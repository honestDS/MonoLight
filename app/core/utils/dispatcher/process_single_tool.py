"""
统一校验模型工具调用的配置、参数与工作流范围，协调系统操作、后台提交和直接执行，并生成带执行状态及预算控制的工具回执。
"""

import asyncio
import json
import os
import re
import time
from typing import (
    Any,
    Literal,
)

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import (
    AsyncSession,
)

from app.core.action_control.tools import (
    execute_tool_action,
    get_tool_action_request,
)
from app.core.constants import (
    AGENT_WORK_TOOL_NAME,
    CONTEXT_WINDOW_TOKENS_PER_K,
    ERR_BACKGROUND_TASK_UNSUPPORTED,
    ERR_TERMINAL_PTY_DIMENSIONS_INVALID,
    ERR_TERMINAL_TOOL_OPERATION_INVALID,
    ERR_TOOL_ARGUMENT_SCHEMA_INVALID,
    ERR_TOOL_EXECUTION_TIMEOUT,
    ERR_TOOL_MISSING_REQUIRED_ARGUMENTS,
    ERR_TOOL_NOT_ENABLED,
    ERR_TOOL_NOT_REGISTERED,
    ERR_TOOL_OPERATION_NOT_FOUND,
    ERR_TOOL_OPERATION_PERMISSION_DENIED,
    ERR_TOOL_ROUND_PRECHECK_FAILED,
    ERR_TOOL_UNSUPPORTED_ARGUMENTS,
    MSG_BACKGROUND_TASK_QUEUED,
    TERMINAL_TOOL_NAME,
    TERMINAL_TOOL_OPERATIONS,
    TERMINAL_WATCH_TOOL_NAME,
    TOOL_WORKFLOW_BACKGROUND_PROACTIVE,
)
from app.core.crud.session.reply_work_item import ensure_session_reply_work_claim
from app.core.dispatchers.context import DispatchMode, build_dispatch_context
from app.core.exceptions import ParameterException
from app.core.i18n import t
from app.core.log import (
    LogManager,
    get_logger,
)
from app.core.paths import get_user_temp_dir
from app.core.prompts import BACKGROUND_TASK_UNSUPPORTED_PROMPT
from app.core.terminal.input import normalize_terminal_write_input
from app.core.terminal.schemas import ShellInteractiveHandoffResult
from app.core.terminal.watch_schema import TerminalWatchRequest
from app.core.tools import (
    KNOWLEDGE_BASE_QUERY_TOOL_NAME,
    MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME,
    TOOL_EXECUTOR_MAP,
    get_tool_parameters_schema,
    get_tool_round_execution_policy,
    get_tools_for_profile,
    is_tool_enabled_for_config,
    resolve_tool_workflow,
    tool_runs_in_background,
    validate_longterm_memory_arguments,
)
from app.core.tools.timeout import resolve_tool_claim_timeout, resolve_tool_execution_timeout
from app.core.utils.dispatcher.helpers import format_exception_message
from app.core.utils.dispatcher.truncate_tool_result import (
    truncate_tool_messages_for_budget,
)
from app.models.message import (
    InternalMessage,
    MessageRole,
)
from app.models.profile import (
    Profile,
    ProfileConfig,
)


def _build_tool_disabled_result(tool_name: str) -> str:
    """生成说明当前工具可用配置的调用回执。"""
    return json.dumps(
        {
            "error": t(ERR_TOOL_NOT_ENABLED, tool_name=tool_name),
            "tool_name": tool_name,
            "status": "failed",
        },
        ensure_ascii=False,
    )


def _build_background_task_queued_result(tool_name: str, task_id: int) -> str:
    """生成后台工具任务已入队的关联回执。"""
    return json.dumps(
        {
            "status": "queued",
            "tool_name": tool_name,
            "task_id": task_id,
            "message": t(MSG_BACKGROUND_TASK_QUEUED, tool_name=tool_name),
        },
        ensure_ascii=False,
    )


def get_queued_background_task_id(content: str | None) -> int | None:
    """从已入队回执中读取后台任务编号。"""
    try:
        payload = json.loads(content or "{}")
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("status") != "queued":
        return None
    task_id = payload.get("task_id")
    return task_id if isinstance(task_id, int) and task_id > 0 else None


def get_queued_child_work_id(content: str | None) -> int | None:
    """从已入队子代理回执中读取工作编号。"""
    try:
        payload = json.loads(content or "{}")
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("status") != "queued":
        return None
    work_id = payload.get("work_id")
    subagent_id = payload.get("subagent_id")
    if not isinstance(work_id, int) or isinstance(work_id, bool) or work_id <= 0:
        return None
    if not isinstance(subagent_id, str) or not subagent_id:
        return None
    return work_id


def get_tool_execution_status(
    tool_result: InternalMessage,
    *,
    is_subagent_result_lookup: bool = False,
) -> Literal["succeeded", "failed", "execution_unknown"]:
    """结合执行字段、回执内容与退出码判定工具结果状态。"""
    if tool_result.tool_execution_status:
        return tool_result.tool_execution_status
    try:
        payload = json.loads(tool_result.content or "{}")
    except (TypeError, ValueError):
        return "succeeded"
    if not isinstance(payload, dict):
        return "succeeded"
    work_id = payload.get("work_id")
    subagent_id = payload.get("subagent_id")
    if is_subagent_result_lookup and isinstance(work_id, int) and not isinstance(work_id, bool) and work_id > 0 and isinstance(subagent_id, str) and subagent_id and "error" not in payload:
        return "succeeded"
    if payload.get("status") == "execution_unknown":
        return "execution_unknown"
    if payload.get("error") or payload.get("status") == "failed":
        return "failed"
    exit_code = payload.get("exit_code")
    if isinstance(exit_code, int) and exit_code != 0:
        return "failed"
    return "succeeded"


def get_handed_off_terminal_session_id(content: str | None) -> str | None:
    """校验交互移交结果并提取终端会话编号。"""
    try:
        payload = json.loads(content or "{}")
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    try:
        handoff = ShellInteractiveHandoffResult.model_validate(payload)
    except (TypeError, ValueError):
        return None
    return handoff.terminal_session_id


def _build_background_task_unsupported_result(tool_name: str) -> str:
    """生成说明当前后台提交适用范围的工具回执。"""
    return json.dumps(
        {
            "status": "failed",
            "tool_name": tool_name,
            "error": t(ERR_BACKGROUND_TASK_UNSUPPORTED, tool_name=tool_name),
            "instruction": BACKGROUND_TASK_UNSUPPORTED_PROMPT.format(tool_name=tool_name),
        },
        ensure_ascii=False,
    )


def _build_tool_error_result(tool_name: str, error_message: str) -> str:
    """将工具名称和业务提示组装为执行回执。"""
    return json.dumps(
        {
            "status": "failed",
            "tool_name": tool_name,
            "error": error_message,
        },
        ensure_ascii=False,
    )


def _get_tool_operation_error(
    tool_name: str,
    args: dict[str, Any],
    parameters_schema: dict[str, Any],
) -> str | None:
    """核对操作名称与当前账号可用操作并返回对应业务提示。"""
    operation = args.get("operation")
    if not isinstance(operation, str):
        return None

    registered_parameters_schema = get_tool_parameters_schema(tool_name, tool_workflow=None)
    if registered_parameters_schema is None:
        return None
    registered_operations = registered_parameters_schema.get("properties", {}).get("operation", {}).get("enum")
    if not isinstance(registered_operations, list):
        return None
    if operation not in registered_operations:
        return t(ERR_TOOL_OPERATION_NOT_FOUND, tool_name=tool_name, operation=operation)

    current_operations = parameters_schema.get("properties", {}).get("operation", {}).get("enum")
    if not isinstance(current_operations, list) or operation in current_operations:
        return None
    return t(
        ERR_TOOL_OPERATION_PERMISSION_DENIED,
        tool_name=tool_name,
        operation=operation,
    )


def _build_tool_timeout_result(tool_name: str, timeout: float | None) -> str:
    """生成记录等待时限及待复核执行状态的工具回执。"""
    return json.dumps(
        {
            "status": "execution_unknown",
            "tool_name": tool_name,
            "error_code": ERR_TOOL_EXECUTION_TIMEOUT,
            "error": t(
                ERR_TOOL_EXECUTION_TIMEOUT,
                tool_name=tool_name,
                timeout=timeout,
            ),
        },
        ensure_ascii=False,
    )


def _build_missing_required_arguments_result(tool_name: str, missing_arguments: list[str]) -> str:
    """生成列明必填参数要求的工具回执。"""
    return json.dumps(
        {
            "status": "failed",
            "tool_name": tool_name,
            "error": t(
                ERR_TOOL_MISSING_REQUIRED_ARGUMENTS,
                fields=", ".join(missing_arguments),
            ),
            "missing_arguments": missing_arguments,
        },
        ensure_ascii=False,
    )


def _build_unsupported_arguments_result(tool_name: str, unsupported_arguments: list[str]) -> str:
    """生成列明需要调整的参数名称的工具回执。"""
    return json.dumps(
        {
            "status": "failed",
            "tool_name": tool_name,
            "error": t(
                ERR_TOOL_UNSUPPORTED_ARGUMENTS,
                tool_name=tool_name,
                fields=", ".join(unsupported_arguments),
            ),
            "unsupported_arguments": unsupported_arguments,
        },
        ensure_ascii=False,
    )


def _schema_type_matches(value: Any, expected_type: str) -> bool:
    """按工具参数协议核对值的基础类型。"""
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return False


def _validate_schema_value(value: Any, schema: dict[str, Any], path: str) -> list[str]:
    """递归校验参数类型、取值范围及对象字段并收集调整提示。"""
    errors: list[str] = []
    expected_type = schema.get("type")
    if isinstance(expected_type, str) and not _schema_type_matches(value, expected_type):
        return [f"{path} must be {expected_type}"]
    if isinstance(expected_type, list) and not any(isinstance(item, str) and _schema_type_matches(value, item) for item in expected_type):
        return [f"{path} has an invalid type"]
    if "enum" in schema and isinstance(schema["enum"], list) and value not in schema["enum"]:
        errors.append(f"{path} must be one of {schema['enum']}")
    if isinstance(value, str):
        if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
            errors.append(f"{path} is shorter than {schema['minLength']}")
        if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
            errors.append(f"{path} is longer than {schema['maxLength']}")
        pattern = schema.get("pattern")
        if isinstance(pattern, str) and re.fullmatch(pattern, value) is None:
            errors.append(f"{path} does not match pattern {pattern}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(schema.get("minimum"), (int, float)) and value < schema["minimum"]:
            errors.append(f"{path} must be at least {schema['minimum']}")
        if isinstance(schema.get("maximum"), (int, float)) and value > schema["maximum"]:
            errors.append(f"{path} must be at most {schema['maximum']}")
    if isinstance(value, list):
        if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
            errors.append(f"{path} must contain at least {schema['minItems']} items")
        if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
            errors.append(f"{path} must contain at most {schema['maxItems']} items")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                errors.extend(_validate_schema_value(item, item_schema, f"{path}[{index}]"))
    if isinstance(value, dict):
        properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        required = schema.get("required") if isinstance(schema.get("required"), list) else []
        for field in required:
            if isinstance(field, str) and field not in value:
                errors.append(f"{path}.{field} is required")
        if schema.get("additionalProperties") is False:
            for field in value:
                if field not in properties:
                    errors.append(f"{path}.{field} is not allowed")
        for field, field_value in value.items():
            field_schema = properties.get(field)
            if isinstance(field_schema, dict):
                errors.extend(_validate_schema_value(field_value, field_schema, f"{path}.{field}"))
    return errors


def _build_schema_validation_result(tool_name: str, errors: list[str]) -> str:
    """汇总参数协议校验提示并组装工具回执。"""
    detail = "; ".join(errors[:10])
    return _build_tool_error_result(tool_name, t(ERR_TOOL_ARGUMENT_SCHEMA_INVALID, tool_name=tool_name, detail=detail))


def _validate_terminal_watch_arguments(args: dict[str, Any]) -> list[str]:
    """按终端观察请求结构校验参数并返回校验提示。"""
    try:
        TerminalWatchRequest.model_validate(args)
    except ValidationError as exc:
        return [str(error.get("msg", error)) for error in exc.errors()]
    return []


def _validate_terminal_tool_arguments(args: dict[str, Any]) -> list[str]:
    """校验终端操作、写入方式与窗口尺寸。"""
    operation = args.get("operation")
    if operation not in TERMINAL_TOOL_OPERATIONS:
        return [t(ERR_TERMINAL_TOOL_OPERATION_INVALID, operation=operation)]
    if operation == "write":
        try:
            normalize_terminal_write_input(args)
        except ParameterException as exc:
            return [exc.render_message()]
        return []
    if operation != "resize":
        return []
    columns = args.get("columns")
    rows = args.get("rows")
    if columns is None or not isinstance(columns, int) or isinstance(columns, bool) or columns < 1 or columns > 1000 or rows is None or not isinstance(rows, int) or isinstance(rows, bool) or rows < 1 or rows > 1000:
        return [t(ERR_TERMINAL_PTY_DIMENSIONS_INVALID)]
    return []


def prevalidate_tool_round_protocol(
    tool_calls: list[Any],
    cfg: ProfileConfig,
) -> dict[str, str]:
    """依据独占、原子和并行策略校验整轮工具组合。"""
    errors: dict[str, str] = {}
    round_call_count = len(tool_calls)
    max_parallel_tools = getattr(getattr(cfg, "tool", None), "max_parallel_tools", round_call_count)
    for tool_call in tool_calls:
        tool_name = tool_call.name
        round_execution_policy = get_tool_round_execution_policy(tool_name)
        policy_is_unknown = round_execution_policy not in ("parallel", "exclusive", "atomic")
        policy_is_exclusive = round_execution_policy == "exclusive" and round_call_count != 1
        policy_is_atomic = round_execution_policy == "atomic" and round_call_count > max_parallel_tools
        if policy_is_unknown or policy_is_exclusive or policy_is_atomic:
            errors[tool_call.id] = json.dumps(
                {
                    "status": "failed",
                    "tool_name": tool_name,
                    "error": t(ERR_TOOL_ROUND_PRECHECK_FAILED),
                    "round_execution_policy": round_execution_policy,
                },
                ensure_ascii=False,
            )
    return errors


def prevalidate_tool_round(
    tool_calls: list[Any],
    cfg: ProfileConfig,
    *,
    goal_mode: bool = False,
    allow_background_submission: bool = True,
    tool_schemas: list[dict[str, Any]] | None = None,
    execution_scope: str | None = None,
    tool_workflow: str | None = None,
) -> dict[str, str]:
    """依据配置、工作流及参数协议预检工具调用并收集回执。"""
    errors: dict[str, str] = {}
    resolved_tool_workflow = resolve_tool_workflow(
        execution_scope=execution_scope,
        tool_workflow=tool_workflow,
    )
    for tool_call in tool_calls:
        tool_name = tool_call.name
        args = dict(tool_call.arguments or {})
        background_requested = bool(args.get("run_in_background", False))
        parameters_schema = get_tool_parameters_schema(
            tool_name,
            tool_schemas=tool_schemas,
            tool_workflow=resolved_tool_workflow,
        )
        required_parameters = parameters_schema.get("required", []) if parameters_schema is not None else []
        declared_properties = parameters_schema.get("properties", {}) if parameters_schema is not None else {}
        missing_arguments = sorted(parameter_name for parameter_name in required_parameters if isinstance(parameter_name, str) and parameter_name not in args)
        unsupported_arguments = sorted(argument_name for argument_name in args if parameters_schema is not None and argument_name not in declared_properties)
        if parameters_schema is None or not is_tool_enabled_for_config(tool_name, cfg):
            errors[tool_call.id] = _build_tool_disabled_result(tool_name)
            continue
        if parameters_schema is not None and (operation_error := _get_tool_operation_error(tool_name, args, parameters_schema)):
            errors[tool_call.id] = _build_tool_error_result(tool_name, operation_error)
            continue
        if missing_arguments:
            errors[tool_call.id] = _build_missing_required_arguments_result(
                tool_name,
                missing_arguments,
            )
            continue
        if unsupported_arguments:
            errors[tool_call.id] = _build_unsupported_arguments_result(
                tool_name,
                unsupported_arguments,
            )
            continue
        if tool_name == TERMINAL_TOOL_NAME and (schema_errors := _validate_terminal_tool_arguments(args)):
            errors[tool_call.id] = _build_schema_validation_result(tool_name, schema_errors)
            continue
        if parameters_schema is not None and (schema_errors := _validate_schema_value(args, parameters_schema, "arguments")):
            errors[tool_call.id] = _build_schema_validation_result(tool_name, schema_errors)
            continue
        if tool_name == TERMINAL_WATCH_TOOL_NAME and (schema_errors := _validate_terminal_watch_arguments(args)):
            errors[tool_call.id] = _build_schema_validation_result(tool_name, schema_errors)
            continue
        memory_validation_error = None
        if tool_name == MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME:
            _, memory_validation_error = validate_longterm_memory_arguments(args)
        if memory_validation_error:
            errors[tool_call.id] = _build_tool_error_result(tool_name, memory_validation_error)
            continue
        if (tool_runs_in_background(tool_name, args) or background_requested) and not allow_background_submission:
            errors[tool_call.id] = _build_background_task_unsupported_result(tool_name)
    return errors


async def _execute_tool_request(
    instance: Any,
    *,
    tool_name: str,
    args: dict[str, Any],
    db: AsyncSession,
    uid: str,
    cfg: ProfileConfig,
    tool_call_id: str,
    actor_uid: str | None,
) -> str:
    """将系统操作交给统一权限入口，普通请求交给工具执行器。"""
    if get_tool_action_request(tool_name, args) is not None:
        result = await execute_tool_action(
            db,
            tool_name=tool_name,
            arguments=args,
            uid=uid,
            cfg=cfg,
            tool_call_id=tool_call_id,
            actor_uid=actor_uid,
        )
        return json.dumps(result, ensure_ascii=False)
    return await instance.execute(**args)


async def process_single_tool(
    tool_call: Any,
    db: AsyncSession,
    profile: Profile,
    cfg: ProfileConfig,
    messages: list[InternalMessage],
    username: str,
    session_id: str,
    turn: int,
    uid: str,
    allowed_knowledge_base_ids: list[int] | None = None,
    active_tasks: set[asyncio.Task] | None = None,
    context_window_k: int = 4,
    allow_background_submission: bool = True,
    *,
    model_id: str | None = None,
    protocol: str | None = None,
    context_summary_boundary_message_id: int | None = None,
    source_message_id: int | None = None,
    dispatch_mode: DispatchMode = "interactive",
    dispatch_source: str = "interactive_tool",
    goal_mode: bool = False,
    execution_scope: str | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_workflow: str | None = None,
    actor_uid: str | None = None,
) -> InternalMessage:
    """校验并执行单个模型工具请求或提交后台任务，控制等待和结果预算后返回回执。"""
    tool_name = tool_call.name
    args = dict(tool_call.arguments or {})
    background_requested = bool(args.pop("run_in_background", False))
    background_required = tool_runs_in_background(tool_name, args)
    run_in_background = background_required or background_requested

    log_args = json.dumps(args, ensure_ascii=False)
    LogManager.log_tool_call(turn, tool_name, log_args, session_id, uid)

    if tool_workflow is None and dispatch_mode == "background":
        resolved_tool_workflow = TOOL_WORKFLOW_BACKGROUND_PROACTIVE
    else:
        resolved_tool_workflow = resolve_tool_workflow(
            execution_scope=execution_scope,
            tool_workflow=tool_workflow,
        )
    is_system_action = get_tool_action_request(tool_name, args) is not None
    if tool_schemas is None or is_system_action:
        tool_schemas, _ = await get_tools_for_profile(
            db,
            profile,
            allow_background=allow_background_submission,
            goal_mode=goal_mode,
            tool_workflow=resolved_tool_workflow,
            actor_uid=actor_uid,
        )

    precheck_errors = prevalidate_tool_round(
        [tool_call],
        cfg,
        goal_mode=goal_mode,
        allow_background_submission=allow_background_submission,
        tool_schemas=tool_schemas,
        execution_scope=execution_scope,
        tool_workflow=resolved_tool_workflow,
    )
    tool_result = precheck_errors.get(tool_call.id)

    if tool_result is None and run_in_background:
        from app.core.background_tasks.manager import background_task_manager

        await ensure_session_reply_work_claim(db)
        task = await background_task_manager.submit(
            db,
            uid=uid,
            session_id=session_id,
            profile=profile,
            tool_call_id=tool_call.id,
            tool_name=tool_name,
            arguments=args,
            allowed_knowledge_base_ids=allowed_knowledge_base_ids,
            source="llm_tool_call",
            messages=messages,
            context_summary_boundary_message_id=context_summary_boundary_message_id,
        )
        tool_result = _build_background_task_queued_result(tool_name, task.id)

    if tool_result is None:
        executor_cls = TOOL_EXECUTOR_MAP.get(tool_name)
        if executor_cls:
            claim_timeout = resolve_tool_claim_timeout(cfg)
            execution_timeout = resolve_tool_execution_timeout(tool_name, cfg)
            claim_timeout_context = asyncio.timeout(claim_timeout)
            task: asyncio.Task | None = None
            try:
                async with claim_timeout_context:
                    await ensure_session_reply_work_claim(db, commit=True)
            except TimeoutError as exc:
                if claim_timeout_context.expired():
                    tool_result = _build_tool_timeout_result(tool_name, claim_timeout)
                else:
                    tool_result = _build_tool_error_result(tool_name, format_exception_message(exc))
            else:
                instance = executor_cls(
                    project_root=os.getcwd(),
                    uid=uid,
                )
                if hasattr(instance, "set_config"):
                    instance.set_config(cfg)
                if hasattr(instance, "set_runtime_context"):
                    dispatch_context = build_dispatch_context(
                        mode=dispatch_mode,
                        source=dispatch_source,
                        uid=uid,
                        session_id=session_id,
                        profile=profile,
                        db=db,
                        tool_call_id=tool_call.id,
                        source_message_id=source_message_id,
                        allowed_knowledge_base_ids=allowed_knowledge_base_ids,
                    )
                    instance.set_runtime_context(dispatch_context=dispatch_context)

                task = asyncio.create_task(
                    _execute_tool_request(
                        instance,
                        tool_name=tool_name,
                        args=args,
                        db=db,
                        uid=uid,
                        cfg=cfg,
                        tool_call_id=tool_call.id,
                        actor_uid=actor_uid,
                    )
                )
                if active_tasks is not None:
                    active_tasks.add(task)

                timeout_context = asyncio.timeout(execution_timeout)
                start_time = time.perf_counter()
                try:
                    async with timeout_context:
                        tool_result = await task
                    if timeout_context.expired():
                        raise TimeoutError
                except asyncio.CancelledError:
                    duration = time.perf_counter() - start_time

                    get_logger("dispatcher").bind(
                        uid=uid,
                        session_id=session_id,
                        tool_name=tool_name,
                        duration=f"{duration:.3f}s",
                    ).warning(t("LOG_TOOL_ABORTED", tool_name=tool_name, duration=f"{duration:.3f}s"))

                    if not task.done():
                        task.cancel()
                    raise
                except TimeoutError as exc:
                    if timeout_context.expired():
                        tool_result = _build_tool_timeout_result(tool_name, execution_timeout)
                    else:
                        tool_result = _build_tool_error_result(tool_name, format_exception_message(exc))
                except Exception as exc:
                    tool_result = _build_tool_error_result(tool_name, format_exception_message(exc))
                finally:
                    if active_tasks is not None:
                        active_tasks.discard(task)
        else:
            tool_result = json.dumps(
                {"error": t(ERR_TOOL_NOT_REGISTERED, tool_name=tool_name)},
                ensure_ascii=False,
            )

    tool_msg = InternalMessage(
        role=MessageRole.TOOL,
        tool_call_id=tool_call.id,
        content=tool_result,
    )
    is_subagent_result_lookup = tool_name == AGENT_WORK_TOOL_NAME and args.get("operation") in ("query_result", "cancel")
    tool_msg.tool_execution_status = get_tool_execution_status(
        tool_msg,
        is_subagent_result_lookup=is_subagent_result_lookup,
    )
    is_recall_tool = tool_name == KNOWLEDGE_BASE_QUERY_TOOL_NAME or (tool_name == MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME and args.get("operation") == "recall")
    is_queued_child_work = tool_name == AGENT_WORK_TOOL_NAME and get_queued_child_work_id(tool_msg.content) is not None
    if not is_recall_tool and get_queued_background_task_id(tool_msg.content) is None and not is_queued_child_work:
        tool_result_budget_tokens = max(1, (context_window_k * CONTEXT_WINDOW_TOKENS_PER_K) // 2)

        truncation_stats = await asyncio.to_thread(
            truncate_tool_messages_for_budget,
            tool_msgs=[tool_msg],
            context_window_k=context_window_k,
            budget_tokens=tool_result_budget_tokens,
            uid=uid,
            session_id=session_id,
            model_id=model_id,
            protocol=protocol,
            spill_dir=get_user_temp_dir(os.getcwd(), uid) / "tool_results",
        )

        if truncation_stats.truncated_count:
            get_logger("dispatcher").bind(
                uid=uid,
                session_id=session_id,
                tool_name=tool_name,
            ).warning(
                t(
                    "LOG_TOOL_RESULT_TRUNCATED",
                    tool_name=tool_name,
                    context_window_k=context_window_k,
                    budget_tokens=tool_result_budget_tokens,
                )
            )

    processed_result = tool_msg.content or ""
    LogManager.log_tool_result(turn, processed_result, session_id, uid)

    return tool_msg
