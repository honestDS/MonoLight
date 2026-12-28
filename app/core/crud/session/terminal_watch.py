"""
终端观察数据访问层，负责投递归属、消费标记、读取进度与回复续接状态的持久化访问。
事务提交由上层流程或具体方法参数管理。
"""

import asyncio
from typing import Any

from sqlalchemy import String, and_, case, cast, func, inspect, literal, or_, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import ERR_SESSION_REPLY_LEASE_LOST, SESSION_REPLY_WORK_CLAIM_INFO_KEY, TERMINAL_WATCH_TOOL_NAME
from app.core.crud.session.reply_work_item import ensure_session_reply_work_claim, session_reply_work_item_crud
from app.core.crud.session.subagent_revision import bump_subagent_board_revisions
from app.core.i18n import t
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.core.utils.time import get_local_time
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.message import Message, MessageRole, MessageType
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkCategory,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.models.terminal_session import TerminalSession
from app.providers.database.time import get_database_timestamp

__all__ = [
    "CRUDTerminalWatchReply",
    "get_terminal_watch_deliveries",
    "terminal_watch_pending_delivery_condition",
    "terminal_watch_reply_crud",
]


_REPLYABLE_TASK_STATUSES = (BackgroundTaskStatus.SUCCEEDED, BackgroundTaskStatus.FAILED)
_ACTIVE_WORK_STATUSES = (
    SessionReplyWorkStatus.RUNNING,
    SessionReplyWorkStatus.READY_FOR_LLM,
    SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
)
_MANUAL_WATCH_STATUSES = (
    BackgroundTaskStatus.PENDING,
    BackgroundTaskStatus.RUNNING,
    BackgroundTaskStatus.SUCCEEDED,
    BackgroundTaskStatus.FAILED,
    BackgroundTaskStatus.CANCELLED,
)


def _is_positive_int(value: Any) -> bool:
    # 职责：判定值的正整数属性。
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _origin_binding(task: BackgroundTask) -> tuple[int, str] | None:
    # 职责：提取任务的来源工作 ID 与身份。
    extra = task.extra if isinstance(task.extra, dict) else {}
    work_id = extra.get("origin_work_id")
    identity = extra.get("origin_work_identity")
    if not _is_positive_int(work_id) or not isinstance(identity, str) or not identity.strip():
        return None
    return work_id, identity


def get_terminal_watch_deliveries(task: BackgroundTask) -> dict[str, dict[str, Any]]:
    # 职责：将投递账本整理为标准映射，并按来源构建默认映射。
    extra = task.extra if isinstance(task.extra, dict) else {}
    raw_deliveries = extra.get("terminal_watch_deliveries")
    if isinstance(raw_deliveries, dict):
        deliveries: dict[str, dict[str, Any]] = {}
        for raw_work_id, raw_delivery in raw_deliveries.items():
            if isinstance(raw_work_id, bool):
                continue
            if isinstance(raw_work_id, int):
                work_id = raw_work_id
            elif isinstance(raw_work_id, str):
                try:
                    work_id = int(raw_work_id)
                except ValueError:
                    continue
            else:
                continue
            if not _is_positive_int(work_id) or not isinstance(raw_delivery, dict):
                continue
            identity = raw_delivery.get("identity")
            if not isinstance(identity, str) or not identity.strip():
                continue
            deliveries[str(work_id)] = {
                "identity": identity,
                "consumed": raw_delivery.get("consumed") is True,
                "routed": raw_delivery.get("routed") is True,
            }
        return deliveries

    origin = _origin_binding(task)
    if origin is None:
        return {}
    work_id, identity = origin
    return {
        str(work_id): {
            "identity": identity,
            "consumed": _status_value(task.reply_status) == BackgroundTaskReplyStatus.SUCCEEDED.value,
            "routed": extra.get("terminal_auto_watch_routed") is True,
        }
    }


def terminal_watch_pending_delivery_condition(work_id: int, identity: str) -> Any:
    # 职责：构建待接收结果的查询条件。
    ledger = BackgroundTask.extra["terminal_watch_deliveries"]
    delivery = ledger[str(work_id)]
    return or_(
        and_(
            delivery["identity"].as_string() == identity,
            delivery["consumed"].as_boolean().is_(False),
        ),
        and_(
            ledger.as_string().is_(None),
            BackgroundTask.extra["origin_work_id"].as_integer() == work_id,
            BackgroundTask.extra["origin_work_identity"].as_string() == identity,
        ),
    )


def _status_value(value: Any) -> Any:
    # 职责：提取状态值。
    return getattr(value, "value", value)


def _contains_task_id(value: Any, task_id: int) -> bool:
    # 职责：从值中识别目标任务 ID。
    if isinstance(value, dict):
        candidate = value.get("task_id")
        return _is_positive_int(candidate) and candidate == task_id
    if _is_positive_int(value):
        return value == task_id
    return False


def _state_contains_task_id(state: Any, task_id: int) -> bool:
    # 职责：从等待状态中识别目标任务 ID。
    if not isinstance(state, dict):
        return False
    return any(_contains_task_id(item, task_id) for key in ("pending_tools", "external_resume_context") for item in (state.get(key) if isinstance(state.get(key), list) else []))


class CRUDTerminalWatchReply:
    async def lock_origin(
        self,
        db: AsyncSession,
        task: BackgroundTask,
        *,
        work_id: int | None = None,
        identity: str | None = None,
    ) -> SessionReplyWorkItem | None:
        # 职责：按来源与归属占用回复工作。
        origin = _origin_binding(task)
        if work_id is None:
            work_id = origin[0] if origin is not None else None
        if identity is None:
            identity = origin[1] if origin is not None else None
        if not _is_positive_int(work_id) or not isinstance(identity, str) or not identity.strip():
            return None
        statement = (
            update(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.id == work_id,
                SessionReplyWorkItem.uid == task.uid,
                SessionReplyWorkItem.session_id == task.session_id,
                SessionReplyWorkItem.profile_id == task.profile_id,
                SessionReplyWorkItem.dedupe_key == identity,
            )
            .values(updated_at=SessionReplyWorkItem.updated_at)
            .returning(SessionReplyWorkItem)
            .execution_options(synchronize_session=False, populate_existing=True)
        )
        result = await db.execute(statement)
        return result.scalars().first()

    async def lock_result(self, db: AsyncSession, task: BackgroundTask) -> BackgroundTask | None:
        # 职责：按任务归属占用观察结果。
        if not _is_positive_int(task.id):
            return None
        statement = (
            update(BackgroundTask)
            .where(
                BackgroundTask.id == task.id,
                BackgroundTask.uid == task.uid,
                BackgroundTask.session_id == task.session_id,
                BackgroundTask.profile_id == task.profile_id,
            )
            .values(id=BackgroundTask.id)
            .returning(BackgroundTask)
            .execution_options(synchronize_session=False, populate_existing=True)
        )
        result = await db.execute(statement)
        return result.scalars().first()

    async def list_pending_results(self, db: AsyncSession, work: SessionReplyWorkItem) -> list[BackgroundTask]:
        # 职责：读取指定工作身份的自动观察待交付结果。
        if not _is_positive_int(work.id) or not isinstance(work.dedupe_key, str) or not work.dedupe_key.strip():
            return []
        statement = (
            select(BackgroundTask)
            .where(
                BackgroundTask.uid == work.uid,
                BackgroundTask.session_id == work.session_id,
                BackgroundTask.profile_id == work.profile_id,
                BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                BackgroundTask.extra["auto_terminal_watch"].as_boolean().is_(True),
                terminal_watch_pending_delivery_condition(work.id, work.dedupe_key),
                BackgroundTask.status.in_(_REPLYABLE_TASK_STATUSES),
                BackgroundTask.auto_reply.is_(True),
                BackgroundTask.reply_status == BackgroundTaskReplyStatus.PENDING,
            )
            .order_by(BackgroundTask.id.asc())
            .execution_options(populate_existing=True)
        )
        result = await db.execute(statement)
        return list(result.scalars().all())

    async def supersede_pending_timeouts(self, db: AsyncSession, task: BackgroundTask) -> int:
        # 职责：以当前观察结果接替同终端、同接收工作的较早到期观察结果，并返回数量。
        if not _is_positive_int(task.id):
            return 0

        arguments = task.arguments if isinstance(task.arguments, dict) else {}
        terminal_session_id = arguments.get("terminal_session_id")
        if not isinstance(terminal_session_id, str) or not terminal_session_id.strip():
            return 0

        result_payload = task.result if isinstance(task.result, dict) else {}
        content = result_payload.get("content")
        event = content.get("event") if isinstance(content, dict) else None
        if not isinstance(event, str) or event not in {
            "timeout",
            "process_exit",
            "terminal_error",
            "observation_error",
            "output",
            "output_contains",
            "quiet_for",
        }:
            return 0

        deliveries = get_terminal_watch_deliveries(task)
        if not deliveries:
            return 0

        pending_tasks: dict[int, BackgroundTask] = {}
        for raw_work_id, delivery in deliveries.items():
            work_id = int(raw_work_id)
            identity = delivery["identity"]
            result = await db.execute(
                select(BackgroundTask)
                .where(
                    BackgroundTask.uid == task.uid,
                    BackgroundTask.session_id == task.session_id,
                    BackgroundTask.profile_id == task.profile_id,
                    BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                    BackgroundTask.arguments["terminal_session_id"].as_string() == terminal_session_id,
                    BackgroundTask.extra["auto_terminal_watch"].as_boolean().is_(True),
                    BackgroundTask.auto_reply.is_(True),
                    BackgroundTask.status.in_(_REPLYABLE_TASK_STATUSES),
                    BackgroundTask.id < task.id,
                    BackgroundTask.result["content"]["event"].as_string() == "timeout",
                    BackgroundTask.reply_status.in_(
                        [
                            BackgroundTaskReplyStatus.PENDING,
                            BackgroundTaskReplyStatus.RUNNING,
                        ]
                    ),
                    terminal_watch_pending_delivery_condition(work_id, identity),
                )
                .order_by(BackgroundTask.id.asc())
                .execution_options(populate_existing=True)
            )
            for previous_task in result.scalars().all():
                if _is_positive_int(previous_task.id):
                    pending_tasks[previous_task.id] = previous_task

        replaced = 0
        for previous_task in sorted(pending_tasks.values(), key=lambda candidate: candidate.id or 0):
            replaced_task = False
            for raw_work_id, delivery in deliveries.items():
                if await self.consume_result(
                    db,
                    previous_task,
                    work_id=int(raw_work_id),
                    identity=delivery["identity"],
                ):
                    replaced_task = True
            if replaced_task:
                replaced += 1
        return replaced

    async def list_watch_states(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        message_work_id: int | None = None,
    ) -> list[dict]:
        # 职责：按用户、会话、配置及消息工作或子代理范围组装观察与终端状态。
        scoped_work = (
            select(
                SessionReplyWorkItem.id,
                SessionReplyWorkItem.subagent_id,
                case(
                    (
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.AGENT_WORK,
                        case(
                            (
                                SessionReplyWorkItem.source_type == SessionReplySourceType.PARENT_WORK,
                                SessionReplyWorkCategory.SUBAGENT.value,
                            ),
                            else_=SessionReplyWorkCategory.SCHEDULED_TASK.value,
                        ),
                    ),
                    else_=func.coalesce(
                        SessionReplyWorkItem.execution_state["work_category"].as_string(),
                        SessionReplyWorkCategory.FOREGROUND.value,
                    ),
                ).label("work_category"),
            )
            .where(
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.profile_id == profile_id,
            )
            .subquery()
        )
        if message_work_id is not None:
            if not _is_positive_int(message_work_id):
                return []
            work_result = await db.execute(select(scoped_work.c.id, scoped_work.c.subagent_id).where(scoped_work.c.id == message_work_id))
            message_work = work_result.mappings().first()
            if message_work is None:
                return []
            if message_work["subagent_id"] is not None:
                watch_scope = BackgroundTask.extra["origin_work_id"].as_integer().in_(select(scoped_work.c.id).where(scoped_work.c.subagent_id == message_work["subagent_id"]))
            else:
                watch_scope = BackgroundTask.extra["origin_work_id"].as_integer() == message_work_id
        else:
            watch_scope = or_(
                BackgroundTask.extra["origin_work_id"].as_integer().is_(None),
                BackgroundTask.extra["origin_work_id"]
                .as_integer()
                .in_(
                    select(scoped_work.c.id).where(
                        scoped_work.c.subagent_id.is_(None),
                        scoped_work.c.work_category == SessionReplyWorkCategory.FOREGROUND.value,
                    )
                ),
            )
        conditions = (
            BackgroundTask.uid == uid,
            BackgroundTask.session_id == session_id,
            BackgroundTask.profile_id == profile_id,
            BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
            watch_scope,
        )
        terminal_session_table_exists = await db.run_sync(lambda sync_session: inspect(sync_session.connection()).has_table(TerminalSession.__tablename__))
        if not terminal_session_table_exists:
            statement = (
                select(
                    BackgroundTask.id,
                    BackgroundTask.tool_call_id,
                    BackgroundTask.arguments,
                    BackgroundTask.status,
                    BackgroundTask.reply_status,
                    BackgroundTask.auto_reply,
                    BackgroundTask.created_at,
                    BackgroundTask.extra["auto_terminal_watch"].as_boolean().label("auto_terminal_watch"),
                    BackgroundTask.result["content"]["event"].as_string().label("event"),
                    literal(None).label("terminal_status"),
                    literal(None).label("command"),
                    literal(None).label("working_directory"),
                    literal(None).label("next_output_offset"),
                    literal(None).label("request_context"),
                    literal(None).label("purpose"),
                )
                .where(
                    *conditions,
                )
                .order_by(BackgroundTask.id.asc())
            )
            result = await db.execute(statement)
            return [dict(row) for row in result.mappings().all()]

        statement = (
            select(
                BackgroundTask.id,
                BackgroundTask.tool_call_id,
                BackgroundTask.arguments,
                BackgroundTask.status,
                BackgroundTask.reply_status,
                BackgroundTask.auto_reply,
                BackgroundTask.created_at,
                BackgroundTask.extra["auto_terminal_watch"].as_boolean().label("auto_terminal_watch"),
                BackgroundTask.result["content"]["event"].as_string().label("event"),
                func.lower(
                    cast(
                        func.coalesce(
                            TerminalSession.status,
                            BackgroundTask.result["content"]["session_status"].as_string(),
                        ),
                        String,
                    )
                ).label("terminal_status"),
                TerminalSession.command.label("command"),
                TerminalSession.working_directory.label("working_directory"),
                TerminalSession.next_output_offset.label("next_output_offset"),
                BackgroundTask.extra["request_context"].label("request_context"),
                BackgroundTask.extra["purpose"].label("purpose"),
            )
            .outerjoin(
                TerminalSession,
                and_(
                    TerminalSession.terminal_session_id == BackgroundTask.arguments["terminal_session_id"].as_string(),
                    TerminalSession.uid == BackgroundTask.uid,
                    TerminalSession.session_id == BackgroundTask.session_id,
                    TerminalSession.profile_id == BackgroundTask.profile_id,
                ),
            )
            .where(
                *conditions,
            )
            .order_by(BackgroundTask.id.asc())
        )
        result = await db.execute(statement)
        return [dict(row) for row in result.mappings().all()]

    async def list_terminal_watch_waiting_work(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
    ) -> list[SessionReplyWorkItem]:
        # 职责：返回指定范围内处于等待、就绪与运行状态的工作，具体观察关联由调用方筛选。
        statement = (
            select(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.profile_id == profile_id,
                SessionReplyWorkItem.status.in_(
                    [
                        SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
                        SessionReplyWorkStatus.READY_FOR_LLM,
                        SessionReplyWorkStatus.RUNNING,
                    ]
                ),
            )
            .order_by(SessionReplyWorkItem.id.asc())
            .execution_options(populate_existing=True)
        )
        result = await db.execute(statement)
        return list(result.scalars().all())

    async def record_terminal_read(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        terminal_session_id: str,
        start_offset: int,
        next_offset: int,
    ) -> None:
        # 职责：在有效工作占用下保存并提交读取区间。
        claim = getattr(db, "info", {}).get(SESSION_REPLY_WORK_CLAIM_INFO_KEY)
        if not isinstance(claim, tuple) or len(claim) != 2 or not _is_positive_int(claim[0]) or not isinstance(claim[1], str) or not claim[1].strip():
            return

        work_id, worker_id = claim
        await ensure_session_reply_work_claim(db)
        work = await session_reply_work_item_crud.get(db, work_id)
        if work is None:
            raise asyncio.CancelledError(t(ERR_SESSION_REPLY_LEASE_LOST))
        await db.refresh(work)
        if work.uid != uid or work.session_id != session_id or work.profile_id != profile_id or work.status != SessionReplyWorkStatus.RUNNING or work.locked_by != worker_id:
            raise asyncio.CancelledError(t(ERR_SESSION_REPLY_LEASE_LOST))

        state = dict(work.execution_state) if isinstance(work.execution_state, dict) else {}
        terminal_reads = dict(state.get("terminal_reads")) if isinstance(state.get("terminal_reads"), dict) else {}
        terminal_reads[terminal_session_id] = {
            "start_offset": start_offset,
            "next_offset": next_offset,
        }
        state["terminal_reads"] = terminal_reads
        updated = await session_reply_work_item_crud.update_claimed(
            db,
            work_id=work_id,
            worker_id=worker_id,
            values={"execution_state": state},
            commit=True,
        )
        if not updated:
            raise asyncio.CancelledError(t(ERR_SESSION_REPLY_LEASE_LOST))
        work.execution_state = state

    async def has_delivered_terminal_read(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        terminal_session_id: str,
        start_offset: int,
        next_offset: int,
    ) -> bool:
        # 职责：判定已交付助手消息对应工作对目标输出位置的覆盖状态。
        statement = (
            select(SessionReplyWorkItem.id)
            .join(Message, Message.id == SessionReplyWorkItem.result_message_id)
            .where(
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.profile_id == profile_id,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.SUCCEEDED,
                SessionReplyWorkItem.event_sent.is_(True),
                SessionReplyWorkItem.result_message_id.is_not(None),
                SessionReplyWorkItem.execution_state["terminal_reads"][terminal_session_id]["start_offset"].as_integer() <= next_offset,
                SessionReplyWorkItem.execution_state["terminal_reads"][terminal_session_id]["next_offset"].as_integer() >= next_offset,
                Message.uid == uid,
                Message.session_id == session_id,
                Message.profile_id == profile_id,
                Message.role == MessageRole.ASSISTANT,
                Message.type == MessageType.TEXT,
            )
            .limit(1)
        )
        result = await db.execute(statement)
        return result.scalar() is not None

    async def manual_watch_covers(self, db: AsyncSession, task: BackgroundTask) -> bool:
        # 职责：判定同终端手动观察或其来源工作持续承接结果的情况。
        arguments = task.arguments if isinstance(task.arguments, dict) else {}
        terminal_session_id = arguments.get("terminal_session_id")
        if not isinstance(terminal_session_id, str) or not terminal_session_id.strip():
            return False

        statement = (
            select(BackgroundTask)
            .where(
                BackgroundTask.uid == task.uid,
                BackgroundTask.session_id == task.session_id,
                BackgroundTask.profile_id == task.profile_id,
                BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                BackgroundTask.arguments["terminal_session_id"].as_string() == terminal_session_id,
                BackgroundTask.status.in_(_MANUAL_WATCH_STATUSES),
            )
            .order_by(BackgroundTask.id.desc())
            .execution_options(populate_existing=True)
        )
        result = await db.execute(statement)
        for manual_task in result.scalars():
            extra = manual_task.extra if isinstance(manual_task.extra, dict) else {}
            if extra.get("auto_terminal_watch") is True:
                continue
            manual_arguments = manual_task.arguments if isinstance(manual_task.arguments, dict) else {}
            if manual_arguments.get("terminal_session_id") != terminal_session_id:
                continue
            if _status_value(manual_task.status) in {
                BackgroundTaskStatus.PENDING.value,
                BackgroundTaskStatus.RUNNING.value,
            }:
                return True

            if _status_value(manual_task.status) not in {
                BackgroundTaskStatus.SUCCEEDED.value,
                BackgroundTaskStatus.FAILED.value,
                BackgroundTaskStatus.CANCELLED.value,
            } or not _is_positive_int(manual_task.id):
                continue
            origin = _origin_binding(manual_task)
            if origin is None:
                continue
            origin_work_id, origin_identity = origin
            work_result = await db.execute(
                select(SessionReplyWorkItem)
                .where(
                    SessionReplyWorkItem.id == origin_work_id,
                    SessionReplyWorkItem.uid == task.uid,
                    SessionReplyWorkItem.session_id == task.session_id,
                    SessionReplyWorkItem.profile_id == task.profile_id,
                    SessionReplyWorkItem.dedupe_key == origin_identity,
                )
                .execution_options(populate_existing=True)
            )
            origin_work = work_result.scalars().first()
            if origin_work is None or _status_value(origin_work.status) not in {status.value for status in _ACTIVE_WORK_STATUSES}:
                continue
            if _state_contains_task_id(origin_work.execution_state, manual_task.id):
                return True
        return False

    async def consume_result(
        self,
        db: AsyncSession,
        task: BackgroundTask,
        *,
        work_id: int | None = None,
        identity: str | None = None,
    ) -> bool:
        # 职责：锁定结果，按工作身份更新消费与路由标记，释放回复占用并刷新状态。
        locked_task = await self.lock_result(db, task)
        if locked_task is None:
            return False
        await db.refresh(locked_task)
        task = locked_task
        if (
            _status_value(task.status) not in {status.value for status in _REPLYABLE_TASK_STATUSES}
            or task.auto_reply is not True
            or _status_value(task.reply_status)
            not in {
                BackgroundTaskReplyStatus.PENDING.value,
                BackgroundTaskReplyStatus.RUNNING.value,
            }
        ):
            return False

        specified_work = work_id is not None or identity is not None
        if specified_work and (not _is_positive_int(work_id) or not isinstance(identity, str) or not identity.strip()):
            return False

        extra = task.extra if isinstance(task.extra, dict) else {}
        raw_deliveries = extra.get("terminal_watch_deliveries")
        deliveries = get_terminal_watch_deliveries(task)
        if specified_work:
            delivery = deliveries.get(str(work_id))
            if delivery is None or delivery["identity"] != identity or delivery["consumed"]:
                return False
            updated_deliveries = {key: dict(value) for key, value in deliveries.items()}
            updated_deliveries[str(work_id)] = {
                "identity": delivery["identity"],
                "consumed": True,
                "routed": True,
            }
        else:
            if isinstance(raw_deliveries, dict) and deliveries and all(delivery["consumed"] for delivery in deliveries.values()):
                return False
            updated_deliveries = {
                key: {
                    "identity": delivery["identity"],
                    "consumed": True,
                    "routed": True,
                }
                for key, delivery in deliveries.items()
            }

        all_consumed = not updated_deliveries or all(delivery["consumed"] for delivery in updated_deliveries.values())
        updated_extra = dict(extra)
        if specified_work or isinstance(raw_deliveries, dict):
            updated_extra["terminal_watch_deliveries"] = updated_deliveries
        updated_extra["terminal_auto_watch_routed"] = all(delivery["routed"] or delivery["consumed"] for delivery in updated_deliveries.values())
        task.extra = updated_extra
        task.reply_status = BackgroundTaskReplyStatus.SUCCEEDED if all_consumed else BackgroundTaskReplyStatus.PENDING
        task.reply_locked_by = None
        task.reply_lock_until = None
        db.add(task)
        await db.flush()
        return True

    async def reopen_completed(self, db: AsyncSession, work: SessionReplyWorkItem) -> bool:
        # 职责：复核已完成工作身份，分配新序号、恢复就绪、重设检查点并维护提交通知与看板版本，提交由调用方完成。
        if not _is_positive_int(work.id) or _status_value(work.status) != SessionReplyWorkStatus.SUCCEEDED.value:
            return False
        if not isinstance(work.dedupe_key, str) or not work.dedupe_key.strip():
            return False

        current_result = await db.execute(
            select(SessionReplyWorkItem.id)
            .where(
                SessionReplyWorkItem.id == work.id,
                SessionReplyWorkItem.uid == work.uid,
                SessionReplyWorkItem.session_id == work.session_id,
                SessionReplyWorkItem.profile_id == work.profile_id,
                SessionReplyWorkItem.dedupe_key == work.dedupe_key,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.SUCCEEDED,
            )
            .limit(1)
        )
        if current_result.scalar() is None:
            return False

        sequence_no = await session_reply_work_item_crud.allocate_sequence_no(db, work.session_id)
        available_at = await get_database_timestamp(db)
        state = dict(work.execution_state) if isinstance(work.execution_state, dict) else {}
        state.pop("response", None)
        state.pop("pending_tools", None)
        state.pop("external_resume_context", None)
        generation = state.get("terminal_resume_generation")
        if not isinstance(generation, int) or isinstance(generation, bool):
            generation = 0
        checkpoint = await session_reply_work_item_crud.get_checkpoint(db, work.id)
        checkpoint = dict(checkpoint) if isinstance(checkpoint, dict) else {}
        checkpoint.pop("files_to_user", None)
        checkpoint.pop("reply_skipped", None)
        checkpoint.pop("deferred_external_results", None)
        checkpoint.pop("pending_resume_message_ids", None)
        if not isinstance(state.get("frozen_context_message_ids"), list):
            checkpoint["messages"] = []
        checkpoint["turn_messages"] = []
        checkpoint["reload_history"] = True
        state.update(
            {
                "terminal_resume_generation": generation + 1,
                "terminal_auto_resume": True,
                "external_resume_pending": True,
            }
        )
        result = await db.execute(
            update(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.id == work.id,
                SessionReplyWorkItem.uid == work.uid,
                SessionReplyWorkItem.session_id == work.session_id,
                SessionReplyWorkItem.profile_id == work.profile_id,
                SessionReplyWorkItem.dedupe_key == work.dedupe_key,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.SUCCEEDED,
            )
            .values(
                status=SessionReplyWorkStatus.READY_FOR_LLM,
                sequence_no=sequence_no,
                available_at=available_at,
                locked_by=None,
                lock_until=None,
                result_message_id=None,
                error=None,
                event_sent=False,
                attempt_count=0,
                execution_state=state,
                updated_at=get_local_time(),
            )
            .execution_options(synchronize_session=False)
        )
        updated = (result.rowcount or 0) == 1
        if updated:
            await session_reply_work_item_crud.save_checkpoint(db, work.id, checkpoint)
            notify_after_commit(
                db,
                NotificationTopic.SESSION_REPLY,
                event="ready",
                resource_type="session_reply_work",
                resource_id=work.id,
                uid=work.uid,
                session_id=work.session_id,
                profile_id=work.profile_id,
            )
        if updated and work.subagent_id is not None:
            await bump_subagent_board_revisions(db, [work.session_id])
        return updated


terminal_watch_reply_crud = CRUDTerminalWatchReply()
