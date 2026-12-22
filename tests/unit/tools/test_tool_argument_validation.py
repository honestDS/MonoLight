import asyncio
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.constants import ERR_TERMINAL_PTY_DIMENSIONS_INVALID, ERR_TERMINAL_WRITE_INPUT_INVALID, ERR_TOOL_NOT_ENABLED
from app.core.i18n import get_current_locale, set_current_locale, t
from app.core.i18n.context import reset_current_locale
from app.core.tools import (
    IMAGE_GENERATION_TOOL_SCHEMA,
    MANAGE_BACKGROUND_TASKS_TOOL_SCHEMA,
    SEND_FILE_TO_USER_TOOL_SCHEMA,
    SHELL_COMPANION_TOOL_SCHEMAS,
    SHELL_TOOL_SCHEMA,
    get_tool_required_parameters,
)
from app.core.utils.dispatcher import process_single_tool as process_single_tool_module
from app.core.utils.tokenizer import estimate_tokens
from app.models.profile import Profile, ProfileConfig


def test_get_tool_required_parameters_reads_registered_schema():
    assert get_tool_required_parameters("execute_shell") == ["command", "execution_mode"]
    assert get_tool_required_parameters("unknown_tool") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("context_window_k", [1, 8])
async def test_process_single_tool_truncates_large_result_to_half_context_window(monkeypatch, tmp_path, context_window_k):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    profile = Profile(id=1, uid="user-1", name="profile", configs=cfg.model_dump(mode="json"))
    tool_call = SimpleNamespace(
        id="call-large-budget",
        name="execute_shell",
        arguments={"command": "echo large", "execution_mode": "interactive"},
    )
    full_result = json.dumps(
        {"tool_call_id": tool_call.id, "output": "known tool output " * 20_000},
        ensure_ascii=False,
        separators=(",", ":"),
    )

    class FakeExecutor:
        def __init__(self, **_kwargs):
            pass

        async def execute(self, **_kwargs):
            return full_result

    monkeypatch.setitem(process_single_tool_module.TOOL_EXECUTOR_MAP, "execute_shell", FakeExecutor)
    monkeypatch.setattr(process_single_tool_module, "get_user_temp_dir", lambda _root, _uid: tmp_path)

    result = await process_single_tool_module.process_single_tool(
        tool_call,
        db=SimpleNamespace(),
        profile=profile,
        cfg=cfg,
        messages=[],
        username="user",
        session_id="session-1",
        turn=1,
        uid="user-1",
        context_window_k=context_window_k,
        tool_schemas=[SHELL_TOOL_SCHEMA],
    )

    payload = json.loads(result.content)
    full_result_path = Path(payload["full_result_path"])
    assert result.tool_call_id == tool_call.id
    assert payload["tool_call_id"] == tool_call.id
    assert payload["full_result_saved"] is True
    assert payload["original_chars"] == len(full_result)
    assert full_result_path.read_text(encoding="utf-8") == full_result
    assert estimate_tokens(result.content) <= context_window_k * 1000 // 2


@pytest.mark.asyncio
async def test_process_single_tool_spills_large_result_and_returns_absolute_path(monkeypatch, tmp_path):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    profile = Profile(id=1, uid="user-1", name="profile", configs=cfg.model_dump(mode="json"))
    tool_call = SimpleNamespace(
        id="call-large-result",
        name="execute_shell",
        arguments={"command": "echo large", "execution_mode": "interactive"},
    )
    full_result = json.dumps({"html": "x" * 200_000}, ensure_ascii=False)

    class FakeExecutor:
        def __init__(self, **_kwargs):
            pass

        async def execute(self, **_kwargs):
            return full_result

    user_temp_dir = tmp_path / "temp_user-1"
    monkeypatch.setitem(process_single_tool_module.TOOL_EXECUTOR_MAP, "execute_shell", FakeExecutor)
    monkeypatch.setattr(process_single_tool_module, "get_user_temp_dir", lambda _root, _uid: user_temp_dir)

    result = await process_single_tool_module.process_single_tool(
        tool_call,
        db=SimpleNamespace(),
        profile=profile,
        cfg=cfg,
        messages=[],
        username="user",
        session_id="session-1",
        turn=1,
        uid="user-1",
        context_window_k=1,
        tool_schemas=[SHELL_TOOL_SCHEMA],
    )

    payload = json.loads(result.content)
    full_result_path = Path(payload["full_result_path"])
    assert payload["full_result_saved"] is True
    assert full_result_path.is_absolute()
    assert full_result_path.parent == (user_temp_dir / "tool_results").resolve()
    assert full_result_path.read_text(encoding="utf-8") == full_result
    assert payload["original_chars"] == len(full_result)
    assert isinstance(payload.get("html"), str)


@pytest.mark.asyncio
async def test_process_single_tool_moves_result_post_processing_off_event_loop(monkeypatch):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    profile = Profile(id=1, uid="user-1", name="profile", configs=cfg.model_dump(mode="json"))
    tool_call = SimpleNamespace(
        id="call-blocking-post-process",
        name="execute_shell",
        arguments={"command": "echo ok", "execution_mode": "interactive"},
    )

    class FakeExecutor:
        def __init__(self, **_kwargs):
            pass

        async def execute(self, **_kwargs):
            return "tool output"

    def blocking_post_process(**_kwargs):
        time.sleep(0.3)
        return SimpleNamespace(truncated_count=0, removed_chars=0)

    monkeypatch.setitem(process_single_tool_module.TOOL_EXECUTOR_MAP, "execute_shell", FakeExecutor)
    monkeypatch.setattr(process_single_tool_module, "truncate_tool_messages_for_budget", blocking_post_process)

    started_at = time.perf_counter()
    process_task = asyncio.create_task(
        process_single_tool_module.process_single_tool(
            tool_call,
            db=SimpleNamespace(),
            profile=profile,
            cfg=cfg,
            messages=[],
            username="user",
            session_id="session-1",
            turn=1,
            uid="user-1",
            tool_schemas=[SHELL_TOOL_SCHEMA],
        )
    )
    await asyncio.sleep(0.02)
    elapsed = time.perf_counter() - started_at
    await process_task

    assert elapsed < 0.15


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "expected_missing"),
    [
        ({"execution_mode": "non_interactive"}, ["command"]),
        ({"command": "echo ok"}, ["execution_mode"]),
    ],
)
async def test_process_single_tool_returns_failure_for_missing_required_arguments(arguments, expected_missing):
    cfg = ProfileConfig.model_validate(
        {
            "tool": {
                "enabled_tools": ["execute_shell"],
            }
        }
    )
    profile = Profile(
        id=1,
        uid="user-1",
        name="profile",
        configs=cfg.model_dump(mode="json"),
    )
    tool_call = SimpleNamespace(
        id="call-1",
        name="execute_shell",
        arguments=arguments,
    )

    result = await process_single_tool_module.process_single_tool(
        tool_call,
        db=SimpleNamespace(),
        profile=profile,
        cfg=cfg,
        messages=[],
        username="user",
        session_id="session-1",
        turn=1,
        uid="user-1",
        tool_schemas=[SHELL_TOOL_SCHEMA],
    )

    payload = json.loads(result.content)
    assert payload == {
        "status": "failed",
        "tool_name": "execute_shell",
        "error": f"缺少必填参数: {', '.join(expected_missing)}",
        "missing_arguments": expected_missing,
    }
    assert result.tool_call_id == "call-1"


@pytest.mark.parametrize(
    ("tool_name", "arguments", "schema", "expected_detail"),
    [
        ("manage_background_tasks", {"operation": "list", "page": "1"}, MANAGE_BACKGROUND_TASKS_TOOL_SCHEMA, "must be integer"),
        ("manage_background_tasks", {"operation": "list", "size": 101}, MANAGE_BACKGROUND_TASKS_TOOL_SCHEMA, "must be at most 100"),
        ("generate_image", {"prompt": "image", "quality": "ultra"}, IMAGE_GENERATION_TOOL_SCHEMA, "must be one of"),
        ("send_file_to_user", {"files": [{"display_name": "x"}]}, SEND_FILE_TO_USER_TOOL_SCHEMA, "arguments.files[0].path is required"),
    ],
)
def test_prevalidate_tool_round_rejects_full_schema_violations(tool_name, arguments, schema, expected_detail):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": [tool_name]}})
    tool_call = SimpleNamespace(id="call-1", name=tool_name, arguments=arguments)

    errors = process_single_tool_module.prevalidate_tool_round([tool_call], cfg, tool_schemas=[schema])

    payload = json.loads(errors[tool_call.id])
    assert payload["status"] == "failed"
    assert expected_detail in payload["error"]


def test_prevalidate_tool_round_uses_runtime_dynamic_enum():
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["query_knowledge_base"]}})
    dynamic_schema = {
        "type": "function",
        "function": {
            "name": "query_knowledge_base",
            "parameters": {
                "type": "object",
                "properties": {
                    "knowledge_base_id": {"type": "string", "enum": ["7"]},
                    "query": {"type": "string"},
                },
                "required": ["knowledge_base_id", "query"],
                "additionalProperties": False,
            },
        },
    }
    tool_call = SimpleNamespace(id="call-1", name="query_knowledge_base", arguments={"knowledge_base_id": "8", "query": "test"})

    errors = process_single_tool_module.prevalidate_tool_round([tool_call], cfg, tool_schemas=[dynamic_schema])

    assert "must be one of ['7']" in json.loads(errors[tool_call.id])["error"]


@pytest.mark.parametrize(
    "execution_mode",
    ["auto", "AUTO", "Interactive", "NON_INTERACTIVE", None, 1, True, {}],
)
def test_prevalidate_tool_round_rejects_invalid_shell_execution_mode(execution_mode):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(
        id="call-1",
        name="execute_shell",
        arguments={"command": "echo ok", "execution_mode": execution_mode},
    )

    errors = process_single_tool_module.prevalidate_tool_round([tool_call], cfg, tool_schemas=[SHELL_TOOL_SCHEMA])

    payload = json.loads(errors[tool_call.id])
    assert payload["status"] == "failed"
    assert "execution_mode" in payload["error"]


@pytest.mark.parametrize("execution_mode", ["interactive", "non_interactive"])
def test_prevalidate_tool_round_accepts_valid_shell_execution_modes(execution_mode):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(
        id="call-1",
        name="execute_shell",
        arguments={"command": "echo ok", "execution_mode": execution_mode},
    )

    errors = process_single_tool_module.prevalidate_tool_round([tool_call], cfg, tool_schemas=[SHELL_TOOL_SCHEMA])

    assert errors == {}


@pytest.mark.parametrize(
    ("operation", "extra_arguments"),
    [
        ("read", {}),
        ("read", {"read_output": False}),
        ("write", {"data": "input"}),
        ("resize", {"columns": 80, "rows": 24}),
        ("close", {"force": True}),
    ],
)
def test_prevalidate_tool_round_accepts_terminal_tool_operations_when_shell_is_enabled(operation, extra_arguments):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    session_id = "t" * 32
    tool_call = SimpleNamespace(
        id=f"terminal-{operation}",
        name="terminal_tool",
        arguments={
            "operation": operation,
            "terminal_session_id": session_id,
            **extra_arguments,
        },
    )

    errors = process_single_tool_module.prevalidate_tool_round(
        [tool_call],
        cfg,
        tool_schemas=[SHELL_TOOL_SCHEMA, *SHELL_COMPANION_TOOL_SCHEMAS],
    )

    assert errors == {}


def test_prevalidate_tool_round_rejects_terminal_tool_when_shell_is_disabled():
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": []}})
    tool_call = SimpleNamespace(
        id="terminal-tool",
        name="terminal_tool",
        arguments={"operation": "read", "terminal_session_id": "t" * 32},
    )

    errors = process_single_tool_module.prevalidate_tool_round(
        [tool_call],
        cfg,
        tool_schemas=[SHELL_TOOL_SCHEMA, *SHELL_COMPANION_TOOL_SCHEMAS],
    )

    payload = json.loads(errors[tool_call.id])
    assert payload["error"] == t(ERR_TOOL_NOT_ENABLED, tool_name="terminal_tool")


@pytest.mark.parametrize(
    ("arguments", "expected_missing"),
    [
        ({"terminal_session_id": "t" * 32}, ["operation"]),
        ({"operation": "read"}, ["terminal_session_id"]),
    ],
)
def test_prevalidate_tool_round_rejects_terminal_tool_missing_required_arguments(arguments, expected_missing):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(id="terminal-missing", name="terminal_tool", arguments=arguments)

    errors = process_single_tool_module.prevalidate_tool_round(
        [tool_call],
        cfg,
        tool_schemas=SHELL_COMPANION_TOOL_SCHEMAS,
    )

    payload = json.loads(errors[tool_call.id])
    assert payload["status"] == "failed"
    assert payload["tool_name"] == "terminal_tool"
    assert payload["missing_arguments"] == expected_missing


@pytest.mark.parametrize(
    "arguments",
    [
        {"operation": "write", "terminal_session_id": "t" * 32},
        {"operation": "write", "terminal_session_id": "t" * 32, "data": "input", "lines": ["input"]},
        {"operation": "write", "terminal_session_id": "t" * 32, "data": None, "lines": ["input"]},
        {"operation": "write", "terminal_session_id": "t" * 32, "lines": None, "data": "input"},
        {"operation": "write", "terminal_session_id": "t" * 32, "data": ""},
        {"operation": "write", "terminal_session_id": "t" * 32, "lines": []},
        {"operation": "write", "terminal_session_id": "t" * 32, "lines": "input"},
        {"operation": "write", "terminal_session_id": "t" * 32, "lines": ["first", 2]},
        {"operation": "write", "terminal_session_id": "t" * 32, "lines": ["first\r\nsecond"]},
        {"operation": "write", "terminal_session_id": "t" * 32, "data": 123},
        {"operation": "write", "terminal_session_id": "t" * 32, "data": "x" * 65_537},
    ],
)
def test_prevalidate_tool_round_rejects_terminal_write_without_valid_data(arguments):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(id="terminal-write-invalid", name="terminal_tool", arguments=arguments)
    original_arguments = copy.deepcopy(tool_call.arguments)

    errors = process_single_tool_module.prevalidate_tool_round(
        [tool_call],
        cfg,
        tool_schemas=SHELL_COMPANION_TOOL_SCHEMAS,
    )

    payload = json.loads(errors[tool_call.id])
    assert payload["status"] == "failed"
    assert payload["tool_name"] == "terminal_tool"
    assert t(ERR_TERMINAL_WRITE_INPUT_INVALID) in payload["error"]
    assert tool_call.arguments == original_arguments


@pytest.mark.parametrize(
    "write_arguments",
    [
        {"lines": ["你好", "", "世界"]},
        {"data": "\x03\x1b[A\r\n"},
    ],
)
def test_prevalidate_tool_round_accepts_valid_terminal_write_input(write_arguments):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(
        id="terminal-write-valid",
        name="terminal_tool",
        arguments={
            "operation": "write",
            "terminal_session_id": "t" * 32,
            **write_arguments,
        },
    )

    errors = process_single_tool_module.prevalidate_tool_round(
        [tool_call],
        cfg,
        tool_schemas=SHELL_COMPANION_TOOL_SCHEMAS,
    )

    assert errors == {}


@pytest.mark.parametrize(
    "arguments",
    [
        {"operation": "resize", "terminal_session_id": "t" * 32, "rows": 24},
        {"operation": "resize", "terminal_session_id": "t" * 32, "columns": 80},
        {"operation": "resize", "terminal_session_id": "t" * 32, "columns": True, "rows": 24},
        {"operation": "resize", "terminal_session_id": "t" * 32, "columns": 80, "rows": False},
        {"operation": "resize", "terminal_session_id": "t" * 32, "columns": 0, "rows": 24},
        {"operation": "resize", "terminal_session_id": "t" * 32, "columns": 80, "rows": 1_001},
    ],
)
def test_prevalidate_tool_round_rejects_terminal_resize_without_valid_dimensions(arguments):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(id="terminal-resize-invalid", name="terminal_tool", arguments=arguments)

    errors = process_single_tool_module.prevalidate_tool_round(
        [tool_call],
        cfg,
        tool_schemas=SHELL_COMPANION_TOOL_SCHEMAS,
    )

    payload = json.loads(errors[tool_call.id])
    assert payload["status"] == "failed"
    assert payload["tool_name"] == "terminal_tool"


@pytest.mark.parametrize(
    ("locale", "operation", "error_key", "error_params"),
    [
        ("zh", "write", ERR_TERMINAL_WRITE_INPUT_INVALID, {}),
        ("en", "write", ERR_TERMINAL_WRITE_INPUT_INVALID, {}),
        ("zh", "resize", ERR_TERMINAL_PTY_DIMENSIONS_INVALID, {}),
        ("en", "resize", ERR_TERMINAL_PTY_DIMENSIONS_INVALID, {}),
    ],
)
def test_prevalidate_terminal_conditional_validation_details_follow_locale(locale, operation, error_key, error_params):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(
        id="terminal-conditional-invalid",
        name="terminal_tool",
        arguments={"operation": operation, "terminal_session_id": "t" * 32},
    )
    previous_locale = get_current_locale()
    locale_token = set_current_locale(locale)
    try:
        errors = process_single_tool_module.prevalidate_tool_round(
            [tool_call],
            cfg,
            tool_schemas=SHELL_COMPANION_TOOL_SCHEMAS,
        )
        payload = json.loads(errors[tool_call.id])
    finally:
        reset_current_locale(locale_token)

    assert get_current_locale() == previous_locale
    assert t(error_key, locale=locale, **error_params) in payload["error"]


def test_prevalidate_tool_round_rejects_removed_terminal_signal_companion():
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(
        id="terminal-signal",
        name="terminal_signal",
        arguments={"terminal_session_id": "t" * 32, "signal": "interrupt"},
    )
    tool_schemas = [SHELL_TOOL_SCHEMA, *SHELL_COMPANION_TOOL_SCHEMAS]

    assert "terminal_signal" not in {schema["function"]["name"] for schema in SHELL_COMPANION_TOOL_SCHEMAS}
    errors = process_single_tool_module.prevalidate_tool_round([tool_call], cfg, tool_schemas=tool_schemas)

    assert tool_call.id in errors
    assert json.loads(errors[tool_call.id])["status"] == "failed"


def test_prevalidate_tool_round_rejects_removed_terminal_status_as_disabled_tool():
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(
        id="terminal-status",
        name="terminal_status",
        arguments={"terminal_session_id": "t" * 32},
    )

    errors = process_single_tool_module.prevalidate_tool_round(
        [tool_call],
        cfg,
        tool_schemas=[SHELL_TOOL_SCHEMA, *SHELL_COMPANION_TOOL_SCHEMAS],
    )

    payload = json.loads(errors[tool_call.id])
    assert payload == {
        "error": t(ERR_TOOL_NOT_ENABLED, tool_name="terminal_status"),
        "tool_name": "terminal_status",
        "status": "failed",
    }


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected_detail"),
    [
        ("terminal_tool", {"operation": "read", "terminal_session_id": "t" * 31}, "shorter than 32"),
        ("terminal_tool", {"operation": "read", "terminal_session_id": "t" * 32, "offset": -1}, "at least 0"),
        ("terminal_tool", {"operation": "read", "terminal_session_id": "t" * 32, "max_bytes": 16_385}, "at most 16384"),
        ("terminal_tool", {"operation": "read", "terminal_session_id": "t" * 32, "request_id": "invalid request id"}, "does not match pattern"),
        ("terminal_tool", {"operation": "read", "terminal_session_id": "t" * 32, "read_output": "false"}, "must be boolean"),
        ("terminal_tool", {"operation": "read", "terminal_session_id": "t" * 32, "extra": True}, "extra"),
    ],
)
def test_prevalidate_tool_round_rejects_companion_schema_boundaries(tool_name, arguments, expected_detail):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(id="call-1", name=tool_name, arguments=arguments)

    errors = process_single_tool_module.prevalidate_tool_round(
        [tool_call],
        cfg,
        tool_schemas=SHELL_COMPANION_TOOL_SCHEMAS,
    )

    payload = json.loads(errors[tool_call.id])
    assert payload["status"] == "failed"
    assert expected_detail in payload["error"]


def test_prevalidate_tool_round_accepts_terminal_read_request_id_query():
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(
        id="terminal-status-query",
        name="terminal_tool",
        arguments={
            "operation": "read",
            "terminal_session_id": "t" * 32,
            "request_id": "r" * 16,
            "read_output": False,
        },
    )

    errors = process_single_tool_module.prevalidate_tool_round(
        [tool_call],
        cfg,
        tool_schemas=SHELL_COMPANION_TOOL_SCHEMAS,
    )

    assert errors == {}


@pytest.mark.parametrize("max_bytes", [16_384, 1])
def test_prevalidate_tool_round_accepts_terminal_read_page_sizes(max_bytes):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(
        id="terminal-read-page",
        name="terminal_tool",
        arguments={
            "operation": "read",
            "terminal_session_id": "t" * 32,
            "max_bytes": max_bytes,
        },
    )

    errors = process_single_tool_module.prevalidate_tool_round(
        [tool_call],
        cfg,
        tool_schemas=SHELL_COMPANION_TOOL_SCHEMAS,
    )

    assert errors == {}


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("terminal_read", {"terminal_session_id": "t" * 32}),
        ("terminal_write", {"terminal_session_id": "t" * 32, "data": "input"}),
        ("terminal_resize", {"terminal_session_id": "t" * 32, "columns": 80, "rows": 24}),
        ("terminal_close", {"terminal_session_id": "t" * 32}),
    ],
)
def test_prevalidate_tool_round_rejects_removed_terminal_tools_when_shell_is_enabled(tool_name, arguments):
    cfg = ProfileConfig.model_validate({"tool": {"enabled_tools": ["execute_shell"]}})
    tool_call = SimpleNamespace(id=f"removed-{tool_name}", name=tool_name, arguments=arguments)

    assert tool_name not in {schema["function"]["name"] for schema in SHELL_COMPANION_TOOL_SCHEMAS}
    errors = process_single_tool_module.prevalidate_tool_round(
        [tool_call],
        cfg,
        tool_schemas=[SHELL_TOOL_SCHEMA, *SHELL_COMPANION_TOOL_SCHEMAS],
    )

    payload = json.loads(errors[tool_call.id])
    assert payload == {
        "error": t(ERR_TOOL_NOT_ENABLED, tool_name=tool_name),
        "tool_name": tool_name,
        "status": "failed",
    }
