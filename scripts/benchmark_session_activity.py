"""
职责：在独立内存 SQLite 中构造确定性会话活动数据，通过 ASGITransport 顺序测量
活动接口的响应稳定性、进程 CPU、墙钟耗时和 SELECT 数量，并输出完整 JSON 结果。
"""

import argparse
import asyncio
import hashlib
import json
import platform
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from statistics import median
from types import SimpleNamespace

import httpx
from fastapi import FastAPI
from sqlalchemy import event, insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

from app.api.v1.chat_sessions import router
from app.core.security import get_current_user
from app.models import ChatSession, Profile, SessionReplyStreamEvent, SessionReplyWorkItem, User
from app.models.session_reply_work_item import SessionReplySourceType, SessionReplyWorkStatus, SessionReplyWorkType
from app.providers.database import get_db

_BASE_TIME = datetime(2027, 1, 1)
_UID = "benchmark-user"
_SNAPSHOT_TEXT = "synthetic benchmark snapshot " + "x" * 960
_ACTIVITY_PATH = "/api/v1/chat/sessions/activity"
_SCENARIOS = (("empty", 1, 0, False, 1), ("idle", 1, 30, False, 1), ("running", 1, 30, True, 1), ("many-idle", 100, 30, False, 1), ("many-running", 100, 30, True, 1), ("many-idle-pages5", 100, 30, False, 5), ("many-idle-pages10", 100, 30, False, 10))


def _build_app(factory: async_sessionmaker[AsyncSession]) -> FastAPI:
    """构建活动路由并注入脚本专属数据库会话和固定账号。"""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/chat")

    async def _override_get_db() -> AsyncIterator[AsyncSession]:
        """为每个请求提供并关闭独立数据库会话。"""
        async with factory() as session:
            yield session

    def _override_get_current_user() -> SimpleNamespace:
        """提供固定合成账号身份。"""
        return SimpleNamespace(uid=_UID, is_superuser=False)

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_current_user] = _override_get_current_user
    return app


def _state() -> dict[str, object]:
    """生成每条工作使用的固定约 1 KiB 保留快照。"""
    return {"message_source": "http", "work_category": "foreground", "retained_snapshot": _SNAPSHOT_TEXT, "pending_tools": [], "terminal_watch_waits": [], "child_work_waits": []}


def _add_work(rows: list[dict[str, object]], events: list[dict[str, object]], *, work_id: int, session_id: str, sequence_no: int, status: SessionReplyWorkStatus, phase: str, result_message_id: int | None) -> None:
    """追加回复工作及其当前序号的 reply_activity 事件。"""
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
            "created_at": _BASE_TIME,
            "updated_at": _BASE_TIME,
        }
    )
    events.append({"id": work_id, "work_id": work_id, "sequence_no": 1, "event": {"type": "reply_activity", "phase": phase, "work_sequence_no": sequence_no, "event_sequence_no": 1}, "created_at": _BASE_TIME})


async def _seed(factory: async_sessionmaker[AsyncSession], *, session_count: int, history_per_session: int, active: bool) -> None:
    """批量写入用户、配置、会话、回复工作和活动事件合成数据。"""
    sessions: list[dict[str, object]] = []
    works: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    span = history_per_session + int(active)
    for index in range(session_count):
        session_id = f"benchmark-session-{index:03d}"
        message_base = 100_000 + index * 100
        latest_message_id = message_base + max(history_per_session, 1) + int(active)
        sessions.append({"session_id": session_id, "uid": _UID, "profile_id": 1, "title": f"benchmark session {index:03d}", "created_at": _BASE_TIME, "latest_message_id": latest_message_id, "last_message_at": _BASE_TIME, "last_read_message_id": latest_message_id, "last_read_at": _BASE_TIME})
        for sequence_no in range(1, history_per_session + 1):
            _add_work(works, events, work_id=index * span + sequence_no, session_id=session_id, sequence_no=sequence_no, status=SessionReplyWorkStatus.SUCCEEDED, phase="completed", result_message_id=message_base + sequence_no)
        if active:
            sequence_no = history_per_session + 1
            _add_work(works, events, work_id=index * span + sequence_no, session_id=session_id, sequence_no=sequence_no, status=SessionReplyWorkStatus.RUNNING, phase="thinking", result_message_id=None)
    async with factory() as db:
        await db.execute(insert(User), [{"id": 1, "uid": _UID, "username": _UID, "created_at": _BASE_TIME, "updated_at": _BASE_TIME}])
        await db.execute(insert(Profile), [{"id": 1, "uid": _UID, "name": "benchmark-profile", "configs": {}, "is_default": True}])
        await db.execute(insert(ChatSession), sessions)
        if works:
            await db.execute(insert(SessionReplyWorkItem), works)
        if events:
            await db.execute(insert(SessionReplyStreamEvent), events)
        await db.commit()


@asynccontextmanager
async def _scenario_database(session_count: int, history_per_session: int, active: bool):
    """创建、填充并在场景结束时释放独立内存数据库。"""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    def _enable_foreign_keys(dbapi_connection, connection_record):
        """为当前脚本专属 SQLite 连接启用外键约束。"""
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()

    event.listen(engine.sync_engine, "connect", _enable_foreign_keys)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(SQLModel.metadata.create_all)
        factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        await _seed(factory, session_count=session_count, history_per_session=history_per_session, active=active)
        yield engine, factory
    finally:
        event.remove(engine.sync_engine, "connect", _enable_foreign_keys)
        await engine.dispose()


def _check(response: httpx.Response, *, session_count: int, active: bool) -> dict[str, object]:
    """校验 HTTP 状态、业务码、会话数量和运行标记。"""
    if response.status_code != 200:
        raise RuntimeError(f"unexpected HTTP status: {response.status_code}")
    payload = response.json()
    if payload.get("code") != 200:
        raise RuntimeError(f"unexpected response code: {payload.get('code')}")
    rows = payload.get("data")
    if not isinstance(rows, list) or len(rows) != session_count:
        raise RuntimeError("unexpected session count")
    for row in rows:
        if row.get("is_reply_running") is not active:
            raise RuntimeError("unexpected is_reply_running value")
    return payload


async def _run(name: str, session_count: int, history_per_session: int, active: bool, pages: int, batches: int, rounds: int) -> dict[str, object]:
    """运行单个场景的预热、顺序批次测量、稳定性校验和统计汇总。"""
    async with _scenario_database(session_count, history_per_session, active) as (engine, factory):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_build_app(factory)), base_url="http://benchmark") as client:
            counting = False
            select_count = 0

            def _count_selects(connection, cursor, statement, parameters, context, executemany):
                """仅在测量开关开启期间累计 SELECT。"""
                nonlocal select_count
                if not counting:
                    return
                if not statement.lstrip().upper().startswith("SELECT"):
                    return
                select_count += 1

            event.listen(engine.sync_engine, "before_cursor_execute", _count_selects)
            try:
                baseline = None
                for _ in range(3):
                    payload = _check(await client.get(_ACTIVITY_PATH), session_count=session_count, active=active)
                    if baseline is None:
                        baseline = payload
                    if payload != baseline:
                        raise RuntimeError("warmup response is unstable")
                payload_sha256 = hashlib.sha256(json.dumps(baseline, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                results = []
                all_select_counts = []
                requests_per_batch = rounds * pages
                batch_cpu_rates = []
                batch_wall_rates = []
                total_cpu_seconds = 0.0
                for batch in range(batches):
                    batch_select_counts = []
                    batch_cpu_start = time.process_time()
                    batch_wall_start = time.perf_counter()
                    for _ in range(requests_per_batch):
                        select_count = 0
                        counting = True
                        try:
                            response = await client.get(_ACTIVITY_PATH)
                        finally:
                            counting = False
                        payload = _check(response, session_count=session_count, active=active)
                        if payload != baseline:
                            raise RuntimeError("measurement response is unstable")
                        batch_select_counts.append(select_count)
                        all_select_counts.append(select_count)
                    batch_cpu_seconds = time.process_time() - batch_cpu_start
                    batch_wall_seconds = time.perf_counter() - batch_wall_start
                    if len(set(batch_select_counts)) != 1:
                        raise RuntimeError("SELECT count is unstable within a batch")
                    cpu_seconds_per_request = batch_cpu_seconds / requests_per_batch
                    wall_seconds_per_request = batch_wall_seconds / requests_per_batch
                    batch_cpu_rates.append(cpu_seconds_per_request)
                    batch_wall_rates.append(wall_seconds_per_request)
                    total_cpu_seconds += batch_cpu_seconds
                    results.append(
                        {
                            "batch": batch + 1,
                            "requests": requests_per_batch,
                            "cpu_seconds_per_request": cpu_seconds_per_request,
                            "wall_seconds_per_request": wall_seconds_per_request,
                            "selects_per_request": batch_select_counts[0],
                        }
                    )
                if len(set(all_select_counts)) != 1:
                    raise RuntimeError("SELECT count is unstable")
                return {
                    "name": name,
                    "pages": pages,
                    "session_count": session_count,
                    "history_per_session": history_per_session,
                    "active": active,
                    "measurement_requests": len(all_select_counts),
                    "measurement_cpu_seconds": total_cpu_seconds,
                    "selects_per_request": all_select_counts[0],
                    "cpu_ms_per_request_median": median(batch_cpu_rates) * 1000,
                    "wall_ms_per_request_median": median(batch_wall_rates) * 1000,
                    "payload_sha256": payload_sha256,
                    "batches": results,
                }
            finally:
                event.remove(engine.sync_engine, "before_cursor_execute", _count_selects)


async def _benchmark(batches: int, rounds: int) -> dict[str, object]:
    """按固定顺序运行所有场景并组装环境、设置和测量结果。"""
    import sqlite3

    results = []
    for scenario in _SCENARIOS:
        results.append(await _run(*scenario, batches=batches, rounds=rounds))
    settings = {
        "batches": batches,
        "rounds_per_batch": rounds,
        "warmup_requests": 3,
        "requests_per_batch": "rounds_per_batch * pages",
        "database": "sqlite+aiosqlite:///:memory:, one engine per scenario",
        "transport": "httpx.ASGITransport, in-process and sequential",
        "measurement_excludes": ["network", "real login validation", "global middleware", "business data"],
        "cpu_clock": "time.process_time, current process cumulative CPU across threads, not online CPU percentage",
    }
    return {"environment": {"python": sys.version, "platform": platform.platform(), "sqlite": sqlite3.sqlite_version}, "settings": settings, "results": results}


def main() -> None:
    """解析正参数、运行异步基准并只输出完整 JSON。"""
    parser = argparse.ArgumentParser(description="Benchmark /chat/sessions/activity with isolated synthetic SQLite data.")
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    if args.batches <= 0 or args.rounds <= 0:
        parser.error("--batches and --rounds must be positive integers")
    print(json.dumps(asyncio.run(_benchmark(args.batches, args.rounds)), ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
