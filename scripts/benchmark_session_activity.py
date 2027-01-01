"""
职责：在工作区 temp 中建立隔离的文件型 SQLite WAL 数据库，交替比较会话活动接口的旧版路由与当前路由。
脚本负责固定合成样本、执行真实回复流事务、测量完整轮询段 CPU/墙钟及延迟，并输出可复核的英文 JSON 结果。
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median, quantiles
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from sqlalchemy import insert, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

from app.api.v1 import chat_sessions as current_chat_sessions
from app.core.crud.session import reply_stream_event as reply_stream_event_module
from app.core.crud.session import reply_work_item as reply_work_item_module
from app.core.crud.session.reply_stream_event import session_reply_stream_event_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.security import get_current_user
from app.models import ChatSession, Profile, SessionReplyStreamEvent, SessionReplyWorkItem, User
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.providers.database import get_db
from app.providers.database.client import CancellationSafeAsyncSession
from app.providers.database.sqlite import configure_sqlite_engine

_BASE_TIME = datetime(2027, 1, 1)
_UID = "benchmark-user"
_SNAPSHOT_TEXT = "synthetic benchmark snapshot " + "x" * 960
_ACTIVITY_PATH = "/api/v1/chat/sessions/activity"
_HISTORY_WORKS = 30
_WORK_SPAN = 31
_CONTENT_BATCH_COUNT = 2
_CONTENT_EVENTS_PER_BATCH = 10
_WRITE_WORKER_ID = "benchmark-writer"
_LOCK_UNTIL = 4_102_444_800
_CASES = (("single-idle", 1, 0, 1), ("many-idle", 100, 0, 1), ("many-idle-pages10", 100, 0, 10), ("mixed-one", 100, 1, 1), ("mixed-ten", 100, 10, 1), ("mixed-ten-pages5", 100, 10, 5), ("mixed-hundred", 100, 100, 1))
_VARIANTS = ("baseline", "candidate")
_CRUD_STREAM_MODULE = "app.core.crud.session.reply_stream_event"
_SESSION_SOURCE_PATH = "app/core/crud/session/session.py"
_STREAM_SOURCE_PATH = "app/core/crud/session/reply_stream_event.py"
_API_SOURCE_PATH = "app/api/v1/chat_sessions.py"

Route = Callable[..., Awaitable[Any]]
Case = tuple[str, int, int, int]


def _positive_integer(value: str) -> int:
    """校验命令行正整数并返回标准整数值。"""
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be a positive integer") from error
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def _non_empty_text(value: str) -> str:
    """校验命令行文本参数并去除首尾空白。"""
    normalized = value.strip()
    if not normalized:
        raise argparse.ArgumentTypeError("value must not be empty")
    return normalized


def _select_cases(raw_cases: str | None) -> tuple[Case, ...]:
    """按名称筛选固定场景并拒绝空项、未知项和重复项。"""
    if raw_cases is None:
        return _CASES
    names = tuple(item.strip() for item in raw_cases.split(","))
    if any(not name for name in names):
        raise ValueError("--cases contains an empty case name")
    known_names = {case[0] for case in _CASES}
    unknown_names = sorted(set(names) - known_names)
    if unknown_names:
        raise ValueError(f"unknown case name: {', '.join(unknown_names)}")
    if len(set(names)) != len(names):
        raise ValueError("--cases contains a duplicate case name")
    selected = []
    for case in _CASES:
        if case[0] in names:
            selected.append(case)
    return tuple(selected)


def _workspace_root() -> Path:
    """解析当前脚本所属的工作区根目录。"""
    return Path(__file__).resolve().parents[1]


def _temp_root(workspace_root: Path) -> Path:
    """校验工作区 temp 目录作为全部临时数据库和结果文件的根边界。"""
    temp_root = (workspace_root / "temp").resolve()
    if not temp_root.is_dir():
        raise ValueError("workspace temp directory must already exist")
    return temp_root


def _resolve_output_path(workspace_root: Path, temp_root: Path, raw_output: str | None) -> Path | None:
    """解析可选 JSON 输出路径并限制其位于现有 workspace temp 目录内。"""
    if raw_output is None:
        return None
    output_path = Path(raw_output)
    if not output_path.is_absolute():
        output_path = workspace_root / output_path
    output_path = output_path.resolve()
    if not output_path.is_relative_to(temp_root):
        raise ValueError("--output must be inside the workspace temp directory")
    if output_path.suffix.lower() != ".json":
        raise ValueError("--output must be a .json path")
    if not output_path.parent.is_dir():
        raise ValueError("the --output parent directory must already exist")
    return output_path


def _state() -> dict[str, object]:
    """生成每条回复工作的固定约 1 KiB 执行快照。"""
    return {"message_source": "http", "work_category": "foreground", "retained_snapshot": _SNAPSHOT_TEXT, "pending_tools": [], "terminal_watch_waits": [], "child_work_waits": []}


def _add_work(
    rows: list[dict[str, object]],
    events: list[dict[str, object]],
    *,
    work_id: int,
    session_id: str,
    sequence_no: int,
    status: SessionReplyWorkStatus,
    phase: str,
    result_message_id: int | None,
    locked_by: str | None = None,
    lock_until: int | None = None,
) -> None:
    """追加固定回复工作及其初始活动事件，供所有数据库变体复用。"""
    rows.append(
        {
            "id": work_id,
            "uid": _UID,
            "session_id": session_id,
            "profile_id": 1,
            "sequence_no": sequence_no,
            "work_type": SessionReplyWorkType.FOREGROUND_REPLY,
            "source_type": SessionReplySourceType.USER_MESSAGE,
            "source_id": f"benchmark-source-{work_id}",
            "dedupe_key": f"benchmark-work-{work_id}",
            "status": status,
            "result_message_id": result_message_id,
            "execution_state": _state(),
            "locked_by": locked_by,
            "lock_until": lock_until,
            "created_at": _BASE_TIME,
            "updated_at": _BASE_TIME,
        }
    )
    events.append(
        {
            "id": work_id,
            "work_id": work_id,
            "sequence_no": 1,
            "event": {
                "type": "reply_activity",
                "phase": phase,
                "work_sequence_no": sequence_no,
                "event_sequence_no": 1,
            },
            "created_at": _BASE_TIME,
        }
    )


async def _seed(
    factory: async_sessionmaker[AsyncSession],
    *,
    session_count: int,
    history_per_session: int,
    active_count: int,
) -> None:
    """写入用户、配置、会话、历史工作和活动事件合成数据。"""
    sessions: list[dict[str, object]] = []
    works: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    for index in range(session_count):
        session_id = f"benchmark-session-{index:03d}"
        message_base = 100_000 + index * 100
        is_active = index < active_count
        latest_message_id = message_base + history_per_session + int(is_active)
        sessions.append(
            {
                "session_id": session_id,
                "uid": _UID,
                "profile_id": 1,
                "source": "http",
                "reply_target_source": "http",
                "title": f"benchmark session {index:03d}",
                "created_at": _BASE_TIME,
                "latest_message_id": latest_message_id,
                "last_message_at": _BASE_TIME,
                "last_read_message_id": latest_message_id,
                "last_read_at": _BASE_TIME,
            }
        )
        for sequence_no in range(1, history_per_session + 1):
            _add_work(
                works,
                events,
                work_id=index * _WORK_SPAN + sequence_no,
                session_id=session_id,
                sequence_no=sequence_no,
                status=SessionReplyWorkStatus.SUCCEEDED,
                phase="completed",
                result_message_id=message_base + sequence_no,
            )
        if is_active:
            _add_work(
                works,
                events,
                work_id=index * _WORK_SPAN + _WORK_SPAN,
                session_id=session_id,
                sequence_no=_WORK_SPAN,
                status=SessionReplyWorkStatus.RUNNING,
                phase="thinking",
                result_message_id=None,
                locked_by=_WRITE_WORKER_ID,
                lock_until=_LOCK_UNTIL,
            )
    async with factory() as db:
        await db.execute(
            insert(User),
            [{"id": 1, "uid": _UID, "username": _UID, "created_at": _BASE_TIME, "updated_at": _BASE_TIME}],
        )
        await db.execute(
            insert(Profile),
            [{"id": 1, "uid": _UID, "name": "benchmark-profile", "configs": {}, "is_default": True}],
        )
        await db.execute(insert(ChatSession), sessions)
        await db.execute(insert(SessionReplyWorkItem), works)
        await db.execute(insert(SessionReplyStreamEvent), events)
        await db.commit()


async def _activity_trigger_names(engine: AsyncEngine) -> list[str]:
    """从 SQLite 系统表读取实际存在的会话活动触发器名称。"""
    async with engine.connect() as connection:
        result = await connection.execute(text("SELECT name FROM sqlite_master WHERE type = 'trigger' AND name GLOB 'trg_session_activity_*' ORDER BY name"))
        return [str(row[0]) for row in result]


async def _drop_activity_triggers(engine: AsyncEngine) -> list[str]:
    """在基线数据库 seed 前删除实际查询到的会话活动触发器。"""
    async with engine.begin() as connection:
        trigger_names = await _activity_trigger_names(engine)
        for trigger_name in trigger_names:
            quoted_name = trigger_name.replace('"', '""')
            await connection.exec_driver_sql(f'DROP TRIGGER "{quoted_name}"')
    return trigger_names


@asynccontextmanager
async def _database(
    temp_root: Path,
    *,
    case_name: str,
    variant: str,
    batch_no: int,
) -> AsyncIterator[tuple[AsyncEngine, async_sessionmaker[AsyncSession], list[str]]]:
    """创建单个 case/variant/batch 文件库，完成建表、触发器处理和样本填充后交给调用方。"""
    directory_prefix = f"session_activity_{case_name}_{variant}_{batch_no}_"
    with tempfile.TemporaryDirectory(dir=temp_root, prefix=directory_prefix) as directory:
        database_path = Path(directory) / "benchmark.sqlite3"
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{database_path.as_posix()}",
            echo=False,
            pool_pre_ping=True,
            pool_size=4,
            max_overflow=0,
            connect_args={"timeout": 30},
        )
        configure_sqlite_engine(engine)
        try:
            async with engine.begin() as connection:
                await connection.run_sync(SQLModel.metadata.create_all)
            trigger_names = await _activity_trigger_names(engine)
            if variant == "baseline":
                trigger_names = await _drop_activity_triggers(engine)
            factory = async_sessionmaker(engine, class_=CancellationSafeAsyncSession, expire_on_commit=False)
            await _seed(
                factory,
                session_count=_case_definition(case_name)[1],
                history_per_session=_HISTORY_WORKS,
                active_count=_case_definition(case_name)[2],
            )
            yield engine, factory, trigger_names
        finally:
            await engine.dispose()


def _case_definition(case_name: str) -> Case:
    """按固定场景名称返回会话数量、活动数量和页面数量。"""
    for case in _CASES:
        if case[0] == case_name:
            return case
    raise ValueError(f"unknown case name: {case_name}")


def _git_output(workspace_root: Path, arguments: list[str]) -> str:
    """在工作区执行只读 Git 命令并返回 UTF-8 文本。"""
    result = subprocess.run(
        arguments,
        cwd=workspace_root,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    return result.stdout


def _exec_crud_module(source: str, module_name: str, filename: str) -> ModuleType:
    """把指定历史 CRUD 源码执行到独立模块 namespace 并返回模块对象。"""
    module = ModuleType(module_name)
    module.__file__ = filename
    module.__package__ = "app.core.crud.session"
    exec(compile(source, filename, "exec"), module.__dict__, module.__dict__)
    return module


def _extract_activity_route(source: str, globals_copy: dict[str, object], filename: str) -> Route:
    """从历史 API 源码 AST 提取活动函数、移除装饰器并在当前 globals 副本中编译。"""
    tree = ast.parse(source, filename=filename)
    function_node: ast.AsyncFunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "get_user_sessions_activity":
            function_node = node
            break
    if function_node is None:
        raise RuntimeError("historical activity route was not found")
    function_node.decorator_list = []
    module_node = ast.Module(body=[function_node], type_ignores=[])
    ast.fix_missing_locations(module_node)
    exec(compile(module_node, filename, "exec"), globals_copy, globals_copy)
    route = globals_copy.get("get_user_sessions_activity")
    if not callable(route):
        raise RuntimeError("historical activity route did not compile")
    return route


def _load_routes(workspace_root: Path, baseline_ref: str) -> tuple[dict[str, Route], str]:
    """解析固定基线 commit 并动态装载旧 CRUD、旧路由与当前候选路由。"""
    baseline_sha = _git_output(workspace_root, ["git", "rev-parse", baseline_ref + "^{commit}"]).strip()
    session_source = _git_output(workspace_root, ["git", "show", f"{baseline_sha}:{_SESSION_SOURCE_PATH}"])
    stream_source = _git_output(workspace_root, ["git", "show", f"{baseline_sha}:{_STREAM_SOURCE_PATH}"])
    api_source = _git_output(workspace_root, ["git", "show", f"{baseline_sha}:{_API_SOURCE_PATH}"])
    stream_module = _exec_crud_module(stream_source, "benchmark_baseline_reply_stream_event", _STREAM_SOURCE_PATH)
    with patch.dict(sys.modules, {_CRUD_STREAM_MODULE: stream_module}):
        session_module = _exec_crud_module(session_source, "benchmark_baseline_session", _SESSION_SOURCE_PATH)
    baseline_session_crud = session_module.__dict__.get("session_crud")
    baseline_stream_crud = stream_module.__dict__.get("session_reply_stream_event_crud")
    if baseline_session_crud is None or baseline_stream_crud is None:
        raise RuntimeError("historical CRUD instances were not loaded")
    api_globals = vars(current_chat_sessions).copy()
    api_globals["session_crud"] = baseline_session_crud
    api_globals["session_reply_stream_event_crud"] = baseline_stream_crud
    baseline_route = _extract_activity_route(api_source, api_globals, _API_SOURCE_PATH)
    return {"baseline": baseline_route, "candidate": current_chat_sessions.get_user_sessions_activity}, baseline_sha


def _build_app(route: Route, factory: async_sessionmaker[AsyncSession]) -> FastAPI:
    """装配只含活动路由的 FastAPI，并为每个请求注入独立数据库会话与固定账号。"""
    app = FastAPI()
    app.add_api_route(_ACTIVITY_PATH, route, methods=["GET"])

    async def _override_get_db() -> AsyncIterator[AsyncSession]:
        """为单次活动请求创建并关闭独立的取消安全数据库会话。"""
        async with factory() as session:
            yield session

    def _override_get_current_user() -> SimpleNamespace:
        """为脚本请求提供固定的合成用户身份。"""
        return SimpleNamespace(uid=_UID, is_superuser=False)

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_current_user] = _override_get_current_user
    return app


def _round_time(round_no: int) -> datetime:
    """返回第 N 轮使用的固定业务时钟，轮间隔为 1.5 秒。"""
    return _BASE_TIME + timedelta(milliseconds=1500 * round_no)


def _phase_for_round(round_no: int) -> str:
    """按每五轮切换一次的规则返回固定 tools/thinking 阶段。"""
    phases = {0: "thinking", 1: "tools"}
    return phases[(round_no // 5) % 2]


def _content_sequence_start(round_no: int, batch_no: int) -> int:
    """计算当前轮次内容批次的首个真实事件序号。"""
    return 2 + (round_no - 1) * (_CONTENT_BATCH_COUNT * _CONTENT_EVENTS_PER_BATCH) + (round_no - 1) // 5 + (batch_no - 1) * _CONTENT_EVENTS_PER_BATCH


def _phase_sequence(round_no: int) -> int:
    """计算每五轮追加的阶段事件真实事件序号。"""
    return 2 + round_no * (_CONTENT_BATCH_COUNT * _CONTENT_EVENTS_PER_BATCH) + (round_no // 5 - 1)


def _content_events(work_id: int, round_no: int, batch_no: int) -> list[dict[str, object]]:
    """构造当前工作一批十条内容事件并保持事件序号递增。"""
    first_sequence_no = _content_sequence_start(round_no, batch_no)
    events: list[dict[str, object]] = []
    for offset in range(_CONTENT_EVENTS_PER_BATCH):
        sequence_no = first_sequence_no + offset
        events.append(
            {
                "type": "content",
                "content": f"benchmark-content-{work_id}-{round_no}-{batch_no}-{offset}",
                "work_sequence_no": _WORK_SPAN,
                "event_sequence_no": sequence_no,
            }
        )
    return events


def _phase_event(work_id: int, round_no: int) -> list[dict[str, object]]:
    """构造当前五轮边界的单条阶段事件。"""
    return [
        {
            "type": "reply_activity",
            "phase": _phase_for_round(round_no),
            "work_sequence_no": _WORK_SPAN,
            "event_sequence_no": _phase_sequence(round_no),
        }
    ]


async def _write_transaction(
    db: AsyncSession,
    *,
    work_id: int,
    events: list[dict[str, object]],
) -> dict[str, object]:
    """在一个真实事务中调用租约更新、批量事件发布和 commit，并记录事务墙钟。"""
    started_at = asyncio.get_running_loop().time()
    claimed = await session_reply_work_item_crud.update_claimed(
        db,
        work_id=work_id,
        worker_id=_WRITE_WORKER_ID,
        values={},
        commit=False,
    )
    if not claimed:
        raise RuntimeError(f"failed to claim benchmark work {work_id}")
    await session_reply_stream_event_crud.publish_batch(
        db,
        work_id=work_id,
        events=events,
        commit=False,
    )
    await db.commit()
    elapsed = asyncio.get_running_loop().time() - started_at
    content_events = 0
    phase_events = 0
    if events[0]["type"] == "content":
        content_events = len(events)
    if events[0]["type"] == "reply_activity":
        phase_events = len(events)
    return {
        "wall_seconds": elapsed,
        "content_events": content_events,
        "phase_events": phase_events,
        "commit_success": True,
    }


async def _write_work_round(
    factory: async_sessionmaker[AsyncSession],
    semaphore: asyncio.Semaphore,
    *,
    work_id: int,
    round_no: int,
) -> list[dict[str, object]]:
    """为一个活动工作独占数据库会话，按顺序提交两批内容及可选阶段事件。"""
    async with semaphore:
        async with factory() as db:
            records: list[dict[str, object]] = []
            for batch_no in range(1, _CONTENT_BATCH_COUNT + 1):
                records.append(
                    await _write_transaction(
                        db,
                        work_id=work_id,
                        events=_content_events(work_id, round_no, batch_no),
                    )
                )
            if round_no % 5 != 0:
                return records
            records.append(
                await _write_transaction(
                    db,
                    work_id=work_id,
                    events=_phase_event(work_id, round_no),
                )
            )
            return records


async def _timed_get(client: httpx.AsyncClient) -> tuple[httpx.Response, float]:
    """发送一个活动 GET 并返回请求响应及独立墙钟延迟。"""
    started_at = asyncio.get_running_loop().time()
    response = await client.get(_ACTIVITY_PATH)
    elapsed = asyncio.get_running_loop().time() - started_at
    return response, elapsed


async def _run_round(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    semaphore: asyncio.Semaphore,
    *,
    active_count: int,
    pages: int,
    round_no: int,
) -> tuple[float, float, list[tuple[httpx.Response, float]], list[list[dict[str, object]]]]:
    """并发执行本轮页面 GET 与活动工作写入，并返回本轮 CPU、墙钟和操作记录。"""
    round_cpu_started = time.process_time()
    round_wall_started = time.perf_counter()
    read_group = asyncio.gather(*(_timed_get(client) for _ in range(pages)))
    write_group = asyncio.gather(*(_write_work_round(factory, semaphore, work_id=index * _WORK_SPAN + _WORK_SPAN, round_no=round_no) for index in range(active_count)))
    clock = _round_time(round_no)
    with patch.object(reply_work_item_module, "get_local_time", lambda: clock), patch.object(reply_stream_event_module, "get_local_time", lambda: clock):
        read_records, write_records = await asyncio.gather(read_group, write_group)
    return time.process_time() - round_cpu_started, time.perf_counter() - round_wall_started, read_records, write_records


def _validate_response_contract(response: httpx.Response, session_count: int) -> dict[str, object]:
    """校验 HTTP 状态、业务码、数据条数和活动行的基本 JSON 契约。"""
    if response.status_code != 200:
        raise RuntimeError(f"unexpected HTTP status: {response.status_code}")
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("code") != 200:
        raise RuntimeError("unexpected activity response code")
    rows = payload.get("data")
    if not isinstance(rows, list) or len(rows) != session_count:
        raise RuntimeError("unexpected activity response row count")
    required_fields = {
        "session_id",
        "reply_activity",
        "latest_message_id",
        "last_active",
        "source",
        "is_loading",
        "is_reply_running",
        "is_context_summarizing",
        "title",
        "is_owned",
        "last_read_message_id",
        "last_read_at",
        "is_running",
        "completed_message_id",
        "completed_status",
        "has_unread_result",
        "subagent_board_revision",
        "subagent_board_profile_id",
    }
    for row in rows:
        if not isinstance(row, dict) or not required_fields.issubset(row):
            raise RuntimeError("activity response row contract mismatch")
        activity = row.get("reply_activity")
        if activity is not None and not isinstance(activity, dict):
            raise RuntimeError("activity response reply_activity contract mismatch")
    return payload


def _validate_intermediate_activity(
    activity: dict[str, object],
    initial_activity: dict[str, object],
    *,
    round_no: int,
) -> None:
    """校验活动行中固定工作字段、阶段事件配对和轮次 revision。"""
    if activity.keys() != initial_activity.keys():
        raise RuntimeError("intermediate reply_activity field order mismatch")
    for key, initial_value in initial_activity.items():
        if key in {"phase", "event_sequence_no", "revision"}:
            continue
        if activity[key] != initial_value:
            raise RuntimeError(f"intermediate reply_activity field mismatch: {key}")

    phase_event_pair = (activity.get("phase"), activity.get("event_sequence_no"))
    valid_phase_event_pairs: set[tuple[object, object]] = set()
    previous_phase_round = ((round_no - 1) // 5) * 5
    if previous_phase_round == 0:
        valid_phase_event_pairs.add(("thinking", 1))
    if previous_phase_round > 0:
        valid_phase_event_pairs.add((_phase_for_round(previous_phase_round), _phase_sequence(previous_phase_round)))
    current_phase_event_pair: tuple[object, object] | None = None
    if round_no % 5 == 0:
        current_phase_event_pair = (_phase_for_round(round_no), _phase_sequence(round_no))
        valid_phase_event_pairs.add(current_phase_event_pair)
    if phase_event_pair not in valid_phase_event_pairs:
        raise RuntimeError("intermediate reply_activity phase/event sequence mismatch")

    previous_revision = _round_time(round_no - 1).isoformat(timespec="microseconds")
    current_revision = _round_time(round_no).isoformat(timespec="microseconds")
    revision = activity.get("revision")
    if revision not in {previous_revision, current_revision}:
        raise RuntimeError("intermediate reply_activity revision mismatch")
    if current_phase_event_pair is not None and phase_event_pair == current_phase_event_pair and revision != current_revision:
        raise RuntimeError("intermediate new phase revision mismatch")


def _validate_intermediate_payload(
    payload: dict[str, object],
    initial_payload: dict[str, object],
    *,
    session_count: int,
    active_count: int,
    round_no: int,
) -> None:
    """按初始完整响应模板校验中间 GET 的外层、排序、业务字段和活动状态。"""
    if payload.keys() != initial_payload.keys():
        raise RuntimeError("intermediate activity response field order mismatch")
    for key, initial_value in initial_payload.items():
        if key == "data":
            continue
        if payload[key] != initial_value:
            raise RuntimeError(f"intermediate activity response field mismatch: {key}")

    rows = payload.get("data")
    initial_rows = initial_payload.get("data")
    if not isinstance(rows, list) or not isinstance(initial_rows, list) or len(rows) != session_count or len(initial_rows) != session_count:
        raise RuntimeError("intermediate activity response row count mismatch")
    for index, (row, initial_row) in enumerate(zip(rows, initial_rows, strict=True)):
        if not isinstance(row, dict) or not isinstance(initial_row, dict):
            raise RuntimeError("intermediate activity row is not an object")
        if row.keys() != initial_row.keys():
            raise RuntimeError("intermediate activity row field order mismatch")
        if index >= active_count and row != initial_row:
            raise RuntimeError("intermediate idle activity row mismatch")
        if index >= active_count:
            continue
        for key, initial_value in initial_row.items():
            if key == "reply_activity":
                continue
            if row[key] != initial_value:
                raise RuntimeError(f"intermediate activity row field mismatch: {key}")
        activity = row.get("reply_activity")
        initial_activity = initial_row.get("reply_activity")
        if not isinstance(activity, dict) or not isinstance(initial_activity, dict):
            raise RuntimeError("intermediate active activity snapshot is missing")
        _validate_intermediate_activity(activity, initial_activity, round_no=round_no)


def _validate_final_row(row: dict[str, object], *, index: int, active: bool, rounds: int) -> None:
    """校验最终活动行的阶段、事件序号和固定时间版本。"""
    work_id = index * _WORK_SPAN + _WORK_SPAN
    work_sequence_no = _WORK_SPAN
    event_sequence_no = 1
    phase = "thinking"
    if rounds >= 5:
        event_sequence_no = _phase_sequence(rounds // 5 * 5)
        phase = _phase_for_round(rounds // 5 * 5)
    revision = _round_time(rounds).isoformat(timespec="microseconds")
    if not active:
        work_id = index * _WORK_SPAN + _HISTORY_WORKS
        work_sequence_no = _HISTORY_WORKS
        event_sequence_no = 1
        phase = None
        revision = _BASE_TIME.isoformat(timespec="microseconds")
    activity = row.get("reply_activity")
    if not isinstance(activity, dict):
        raise RuntimeError("final activity snapshot is missing")
    expected = {
        "phase": phase,
        "work_id": work_id,
        "work_sequence_no": work_sequence_no,
        "event_sequence_no": event_sequence_no,
        "revision": revision,
    }
    for key, value in expected.items():
        if activity.get(key) != value:
            raise RuntimeError(f"final activity field mismatch: {key}")


def _validate_final_payload(payload: dict[str, object], *, session_count: int, active_count: int, rounds: int) -> None:
    """校验最终完整响应中每个样本会话的阶段、版本和业务状态。"""
    rows = payload.get("data")
    if not isinstance(rows, list) or len(rows) != session_count:
        raise RuntimeError("final activity response row count mismatch")
    seen: set[int] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise RuntimeError("final activity row is not an object")
        session_id = row.get("session_id")
        prefix = "benchmark-session-"
        if not isinstance(session_id, str) or not session_id.startswith(prefix):
            raise RuntimeError("unexpected benchmark session id")
        try:
            index = int(session_id[len(prefix) :])
        except ValueError as error:
            raise RuntimeError("unexpected benchmark session id") from error
        if index in seen or index >= session_count:
            raise RuntimeError("final activity session set mismatch")
        seen.add(index)
        _validate_final_row(row, index=index, active=index < active_count, rounds=rounds)
    if len(seen) != session_count:
        raise RuntimeError("final activity session set mismatch")


def _latency_metrics(values: list[float]) -> dict[str, float | None]:
    """把延迟秒样本转换为英文毫秒中位数和 p95 字段。"""
    if not values:
        return {"median_ms": None, "p95_ms": None}
    p95_value = values[0]
    if len(values) > 1:
        p95_value = quantiles(values, n=100, method="inclusive")[94]
    return {"median_ms": median(values) * 1000, "p95_ms": p95_value * 1000}


def _fingerprint(payload: dict[str, object]) -> str:
    """按稳定 JSON 编码计算完整 HTTP 响应 SHA256 指纹。"""
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


async def _measure_variant(
    temp_root: Path,
    *,
    case: Case,
    variant: str,
    batch_no: int,
    route: Route,
    rounds: int,
) -> dict[str, object]:
    """在全新文件库中预热、并发执行完整轮询写入段并完成响应与持久化校验。"""
    case_name, session_count, active_count, pages = case
    async with _database(
        temp_root,
        case_name=case_name,
        variant=variant,
        batch_no=batch_no,
    ) as (_engine, factory, trigger_names):
        app = _build_app(route, factory)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://benchmark") as client:
            initial_payload: dict[str, object] | None = None
            for _ in range(3):
                warmup_response = await client.get(_ACTIVITY_PATH)
                warmup_payload = _validate_response_contract(warmup_response, session_count)
                if initial_payload is None:
                    initial_payload = warmup_payload
                if warmup_payload != initial_payload:
                    raise RuntimeError("warmup activity response is unstable")
            if initial_payload is None:
                raise RuntimeError("warmup did not produce a response")
            round_cpu_seconds: list[float] = []
            round_wall_seconds: list[float] = []
            read_records: list[tuple[httpx.Response, float]] = []
            write_records: list[dict[str, object]] = []
            semaphore = asyncio.Semaphore(4)

            measurement_cpu_started = time.process_time()
            measurement_wall_started = time.perf_counter()
            for round_no in range(1, rounds + 1):
                round_cpu, round_wall, round_reads, round_writes = await _run_round(
                    client,
                    factory,
                    semaphore,
                    active_count=active_count,
                    pages=pages,
                    round_no=round_no,
                )
                round_cpu_seconds.append(round_cpu)
                round_wall_seconds.append(round_wall)
                read_records.extend(round_reads)
                for work_records in round_writes:
                    write_records.extend(work_records)
            final_response, final_elapsed = await _timed_get(client)
            read_records.append((final_response, final_elapsed))
            measurement_cpu_seconds = time.process_time() - measurement_cpu_started
            measurement_wall_seconds = time.perf_counter() - measurement_wall_started
            intermediate_responses_validated = 0
            for read_index, (response, _elapsed) in enumerate(read_records):
                payload = _validate_response_contract(response, session_count)
                round_no = rounds
                if read_index < len(read_records) - 1:
                    round_no = read_index // pages + 1
                    _validate_intermediate_payload(
                        payload,
                        initial_payload,
                        session_count=session_count,
                        active_count=active_count,
                        round_no=round_no,
                    )
                    intermediate_responses_validated += 1
            final_payload = _validate_response_contract(final_response, session_count)
            _validate_final_payload(
                final_payload,
                session_count=session_count,
                active_count=active_count,
                rounds=rounds,
            )
    expected_read_requests = rounds * pages + 1
    expected_write_transactions = active_count * (rounds * _CONTENT_BATCH_COUNT + rounds // 5)
    if len(read_records) != expected_read_requests:
        raise RuntimeError("measured GET request count mismatch")
    if len(write_records) != expected_write_transactions:
        raise RuntimeError("measured write transaction count mismatch")
    content_events = sum(int(record["content_events"]) for record in write_records)
    phase_events = sum(int(record["phase_events"]) for record in write_records)
    expected_content_events = active_count * rounds * _CONTENT_BATCH_COUNT * _CONTENT_EVENTS_PER_BATCH
    expected_phase_events = active_count * (rounds // 5)
    if content_events != expected_content_events:
        raise RuntimeError("measured content event count mismatch")
    if phase_events != expected_phase_events:
        raise RuntimeError("measured phase event count mismatch")
    read_latencies = [elapsed for _response, elapsed in read_records]
    write_latencies = [float(record["wall_seconds"]) for record in write_records]
    commit_success = all(bool(record["commit_success"]) for record in write_records)
    trigger_state = {"baseline": "disabled", "candidate": "enabled"}[variant]
    get_metrics = _latency_metrics(read_latencies)
    write_metrics = _latency_metrics(write_latencies)
    return {
        "variant": variant,
        "trigger_state": trigger_state,
        "trigger_count": len(trigger_names),
        "rounds": rounds,
        "pages_per_round": pages,
        "read_requests": len(read_records),
        "intermediate_responses_validated": intermediate_responses_validated,
        "write_transactions": len(write_records),
        "phase_events": phase_events,
        "content_events": content_events,
        "total_cpu_seconds": measurement_cpu_seconds,
        "cpu_seconds_per_round_median": median(round_cpu_seconds),
        "wall_seconds": measurement_wall_seconds,
        "wall_seconds_per_round_median": median(round_wall_seconds),
        "get_latency_ms_median": get_metrics["median_ms"],
        "get_latency_ms_p95": get_metrics["p95_ms"],
        "write_latency_ms_median": write_metrics["median_ms"],
        "write_latency_ms_p95": write_metrics["p95_ms"],
        "commit_success": commit_success,
        "initial_response_sha256": _fingerprint(initial_payload),
        "final_response_sha256": _fingerprint(final_payload),
        "_initial_payload": initial_payload,
        "_final_payload": final_payload,
    }


def _public_metrics(metrics: dict[str, object]) -> dict[str, object]:
    """移除仅用于内存比较的响应对象，保留可序列化英文测量字段。"""
    public: dict[str, object] = {}
    for key, value in metrics.items():
        if key.startswith("_"):
            continue
        public[key] = value
    return public


def _reduction_percent(baseline: float, candidate: float) -> float | None:
    """计算候选相对基线的 CPU 降幅百分比。"""
    if baseline == 0:
        return None
    return (baseline - candidate) / baseline * 100


async def _measure_case(
    temp_root: Path,
    *,
    case: Case,
    case_index: int,
    batches: int,
    rounds: int,
    routes: dict[str, Route],
) -> dict[str, object]:
    """串行运行一个场景的 AB/BA 批次并比较初始、最终完整响应及 CPU 指标。"""
    case_name, session_count, active_count, pages = case
    batch_results: list[dict[str, object]] = []
    execution_orders = (("baseline", "candidate"), ("candidate", "baseline"))
    for batch_index in range(batches):
        order = execution_orders[(case_index * batches + batch_index) % 2]
        variant_results: dict[str, dict[str, object]] = {}
        for variant in order:
            variant_results[variant] = await _measure_variant(
                temp_root,
                case=case,
                variant=variant,
                batch_no=batch_index + 1,
                route=routes[variant],
                rounds=rounds,
            )
        baseline = variant_results["baseline"]
        candidate = variant_results["candidate"]
        initial_match = baseline["_initial_payload"] == candidate["_initial_payload"]
        final_match = baseline["_final_payload"] == candidate["_final_payload"]
        if not initial_match or not final_match:
            raise RuntimeError(f"complete response mismatch in case {case_name}, batch {batch_index + 1}")
        batch_results.append(
            {
                "batch": batch_index + 1,
                "execution_order": list(order),
                "baseline": _public_metrics(baseline),
                "candidate": _public_metrics(candidate),
                "comparison": {
                    "initial_response_match": initial_match,
                    "final_response_match": final_match,
                    "total_cpu_reduction_percent": _reduction_percent(
                        float(baseline["total_cpu_seconds"]),
                        float(candidate["total_cpu_seconds"]),
                    ),
                    "round_cpu_median_reduction_percent": _reduction_percent(
                        float(baseline["cpu_seconds_per_round_median"]),
                        float(candidate["cpu_seconds_per_round_median"]),
                    ),
                },
            }
        )
    baseline_total_values = [float(batch["baseline"]["total_cpu_seconds"]) for batch in batch_results]
    candidate_total_values = [float(batch["candidate"]["total_cpu_seconds"]) for batch in batch_results]
    baseline_round_values = [float(batch["baseline"]["cpu_seconds_per_round_median"]) for batch in batch_results]
    candidate_round_values = [float(batch["candidate"]["cpu_seconds_per_round_median"]) for batch in batch_results]
    baseline_total_median = median(baseline_total_values)
    candidate_total_median = median(candidate_total_values)
    baseline_round_median = median(baseline_round_values)
    candidate_round_median = median(candidate_round_values)
    return {
        "name": case_name,
        "session_count": session_count,
        "history_per_session": _HISTORY_WORKS,
        "active_count": active_count,
        "pages_per_round": pages,
        "batches": batch_results,
        "summary": {
            "baseline_total_cpu_seconds_median": baseline_total_median,
            "candidate_total_cpu_seconds_median": candidate_total_median,
            "baseline_cpu_seconds_per_round_median": baseline_round_median,
            "candidate_cpu_seconds_per_round_median": candidate_round_median,
            "total_cpu_reduction_percent": _reduction_percent(baseline_total_median, candidate_total_median),
            "round_cpu_median_reduction_percent": _reduction_percent(baseline_round_median, candidate_round_median),
            "commit_success": all(bool(batch[variant]["commit_success"]) for batch in batch_results for variant in _VARIANTS),
        },
    }


async def _benchmark(
    workspace_root: Path,
    temp_root: Path,
    *,
    batches: int,
    rounds: int,
    baseline_ref: str,
    cases: tuple[Case, ...],
) -> dict[str, object]:
    """加载两套路由并串行完成全部文件库场景测量，组装英文环境和结果 JSON。"""
    import sqlite3

    routes, baseline_sha = _load_routes(workspace_root, baseline_ref)
    results: list[dict[str, object]] = []
    for case_index, case in enumerate(cases):
        results.append(
            await _measure_case(
                temp_root,
                case=case,
                case_index=case_index,
                batches=batches,
                rounds=rounds,
                routes=routes,
            )
        )
    return {
        "baseline_commit": baseline_sha,
        "environment": {
            "python": sys.version,
            "sqlite": sqlite3.sqlite_version,
            "os": platform.platform(),
        },
        "settings": {
            "batches": batches,
            "rounds_per_batch": rounds,
            "cases": [case[0] for case in cases],
            "warmup_gets": 3,
            "round_interval_seconds": 1.5,
            "sleep_performed": False,
            "variants": list(_VARIANTS),
        },
        "database_configuration": {
            "mode": "file",
            "journal_mode": "WAL",
            "synchronous": "NORMAL",
            "busy_timeout_ms": 30000,
            "foreign_keys": True,
            "pool_size": 4,
            "max_overflow": 0,
            "connection_timeout_seconds": 30,
            "session_class": "CancellationSafeAsyncSession",
        },
        "measurement_scope": {
            "cpu_clock": "time.process_time over the complete rounds segment and final convergence GET",
            "wall_clock": "time.perf_counter over the complete rounds segment and final convergence GET",
            "latencies": "wall time per GET and per committed write transaction",
            "write_flow": "update_claimed, publish_batch, and one commit per transaction",
            "round_flow": "page GETs and active work writers run concurrently; rounds are sequential",
        },
        "excluded_from_measurement": [
            "network",
            "real authentication",
            "global middleware",
            "deployment data",
        ],
        "results": results,
    }


def _parse_arguments() -> argparse.Namespace:
    """解析批次、轮次、基线引用、输出路径和场景筛选命令行参数。"""
    parser = argparse.ArgumentParser(description="Compare session activity routes with isolated file SQLite WAL databases.")
    parser.add_argument("--batches", type=_positive_integer, default=4)
    parser.add_argument("--rounds", type=_positive_integer, default=20)
    parser.add_argument("--baseline-ref", type=_non_empty_text, default="7a75533f")
    parser.add_argument("--output")
    parser.add_argument("--cases")
    args = parser.parse_args()
    try:
        args.selected_cases = _select_cases(args.cases)
    except ValueError as error:
        parser.error(str(error))
    return args


def _write_json_sync(output_path: Path, payload: dict[str, object]) -> None:
    """以 ASCII 安全编码把完整英文 JSON 写入已校验的 temp 路径。"""
    output_path.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
        encoding="ascii",
    )


async def _run(arguments: argparse.Namespace) -> None:
    """执行测量、按需异步写出 JSON 并把同一结果打印到标准输出。"""
    workspace_root = _workspace_root()
    temp_root = _temp_root(workspace_root)
    output_path = _resolve_output_path(workspace_root, temp_root, arguments.output)
    payload = await _benchmark(
        workspace_root,
        temp_root,
        batches=arguments.batches,
        rounds=arguments.rounds,
        baseline_ref=arguments.baseline_ref,
        cases=arguments.selected_cases,
    )
    if output_path is not None:
        await asyncio.to_thread(_write_json_sync, output_path, payload)
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2))


def main() -> None:
    """解析参数并启动异步文件型 SQLite 比较流程。"""
    asyncio.run(_run(_parse_arguments()))


if __name__ == "__main__":
    main()
