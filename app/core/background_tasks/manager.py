"""
负责后台任务提交、请求上下文与审计关联，以及通知驱动的执行和回传调度。
数据库领取、实际执行和回复交付由各专用模块提供。
"""

import asyncio
from collections import defaultdict
from time import monotonic
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.background_tasks.external_work import reconcile_external_work, resume_external_work_for_task
from app.core.background_tasks.recovery import recover_pending_background_task_replies, recover_pending_background_tasks
from app.core.background_tasks.reply_trigger import trigger_background_task_reply
from app.core.background_tasks.runner import run_background_task
from app.core.background_tasks.terminal_watch_coordinator import create_terminal_watch_subscription
from app.core.confirmation import update_confirmation_message_status
from app.core.constants import (
    ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN,
    ERR_TERMINAL_ACTION_NOT_ALLOWED,
    ERR_TERMINAL_READ_OFFSET_AHEAD,
    NOTIFICATION_ERROR_RETRY_SECONDS,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
    TERMINAL_WATCH_MAX_CONCURRENCY,
    TERMINAL_WATCH_TOOL_NAME,
)
from app.core.crud.audit.audit import audit_crud
from app.core.crud.profile.profile import profile_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.task.background import background_task_crud
from app.core.exceptions import ForbiddenException, ParameterException
from app.core.i18n import t
from app.core.log import get_logger
from app.core.notifications.inbox import NotificationBatch, NotificationInbox
from app.core.notifications.protocol import Notification, NotificationTopic
from app.core.terminal.manager import terminal_session_manager
from app.core.terminal.schemas import TerminalAction
from app.core.terminal.watch_schema import TerminalWatchRequest
from app.core.utils.dispatcher.frozen_context import serialize_frozen_context_messages
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.models.background_task import BackgroundTask, BackgroundTaskReplyMode, BackgroundTaskStatus
from app.models.message import InternalMessage, MessageRole, MessageType
from app.models.profile import Profile, ProfileConfig
from app.models.session_reply_work_item import SessionReplyWorkStatus
from app.providers.database import AsyncSessionLocal

logger = get_logger(__name__)

BACKGROUND_TASK_RECOVERY_INTERVAL_SECONDS = 30
BACKGROUND_TASK_PROFILE_FETCH_LIMIT = 100
BACKGROUND_TASK_REPLY_MAX_CONCURRENCY = 4


def _serialize_request_message(message: InternalMessage) -> dict[str, Any]:
    # 保留用户请求消息的身份、角色、正文和附件，生成来源快照。
    serialized = message.model_dump(mode="json", exclude_none=True)
    return {key: serialized[key] for key in ("id", "role", "content", "attachments") if key in serialized}


def _notification_resource_id(notification: Notification, resource_type: str) -> int | None:
    # 从指定资源类型的通知中解析有效编号。
    resource = notification.resource
    if resource is None or resource.type != resource_type:
        return None
    try:
        resource_id = int(resource.id)
    except ValueError:
        return None
    if resource_id <= 0:
        return None
    return resource_id


class BackgroundTaskSubmission:
    async def submit(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile: Profile,
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        allowed_knowledge_base_ids: list[int] | None = None,
        source: str = "llm_tool_call",
        messages: list[InternalMessage] | None = None,
        context_summary_boundary_message_id: int | None = None,
    ) -> BackgroundTask:
        # 保存请求来源与上下文，校验原回复及审计关联后提交普通任务或终端观察。
        audit_record_id = None
        audit_execution_record_id = None
        submission_messages = messages or []
        purpose = next(
            (message.content for message in reversed(submission_messages) if message.role == MessageRole.ASSISTANT and message.tool_calls and any(tool_call.id == tool_call_id for tool_call in message.tool_calls)),
            None,
        )
        claim_info = getattr(db, "info", {}).get(SESSION_REPLY_WORK_CLAIM_INFO_KEY)
        if claim_info is None:
            request_context: list[dict[str, Any]] = []
            for message in reversed(submission_messages):
                if message.role == MessageRole.USER and message.content is not None:
                    request_context.append(_serialize_request_message(message))
                    break
            extra_payload: dict[str, Any] = {
                "allowed_knowledge_base_ids": allowed_knowledge_base_ids or [],
                "source": source,
                "request_context": request_context,
                "purpose": purpose,
                "reply_mode": BackgroundTaskReplyMode.SUMMARY.value,
            }
        else:
            if not isinstance(claim_info, (tuple, list)) or len(claim_info) != 2 or not isinstance(claim_info[0], int) or isinstance(claim_info[0], bool) or claim_info[0] <= 0 or not isinstance(claim_info[1], str) or not claim_info[1]:
                raise RuntimeError(t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
            origin_work_id, worker_id = claim_info
            origin_work = await session_reply_work_item_crud.get(db, origin_work_id)
            if origin_work is None or origin_work.uid != uid or origin_work.session_id != session_id or origin_work.profile_id != profile.id or origin_work.status != SessionReplyWorkStatus.RUNNING or origin_work.locked_by != worker_id:
                raise RuntimeError(t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))

            request_context: list[dict[str, Any]] = []
            for message_id in origin_work.input_message_ids or []:
                message = await message_crud.get(db, message_id)
                if message is None or message.uid != uid or message.session_id != session_id or message.role != MessageRole.USER or message.type != MessageType.TEXT:
                    continue
                parsed_messages = parse_db_messages_to_internal([message])
                if parsed_messages and parsed_messages[0].role == MessageRole.USER:
                    request_context.append(_serialize_request_message(parsed_messages[0]))
            if not request_context:
                for message in reversed(submission_messages):
                    if message.role == MessageRole.USER and message.content is not None:
                        request_context.append(_serialize_request_message(message))
                        break
            extra_payload = {
                "allowed_knowledge_base_ids": allowed_knowledge_base_ids or [],
                "source": source,
                "origin_work_id": origin_work.id,
                "origin_work_identity": origin_work.dedupe_key,
                "request_context": request_context,
                "purpose": purpose,
                "reply_mode": BackgroundTaskReplyMode.RESUME_ORIGIN.value,
            }
        if isinstance(context_summary_boundary_message_id, int) and not isinstance(context_summary_boundary_message_id, bool) and context_summary_boundary_message_id > 0:
            extra_payload["context_summary_user_boundary_message_id"] = context_summary_boundary_message_id
        if tool_name == TERMINAL_WATCH_TOOL_NAME:
            extra_payload["frozen_context_messages"] = serialize_frozen_context_messages(submission_messages)
        if hasattr(db, "execute"):
            binding = await audit_crud.get_execution_binding_for_tool_call(db, new_tool_call_id=tool_call_id)
            if binding is not None:
                audit_record, execution = binding
                existing = await background_task_crud.get_by_audit_execution_record_id(db, execution.id)
                if existing is not None:
                    return existing
                if execution.status != "running" or audit_record.status != "executing" or audit_record.execution_claim_token != execution.claim_token:
                    raise RuntimeError(t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
                audit_record_id = audit_record.id
                audit_execution_record_id = execution.id
                if "request_context" in extra_payload and not extra_payload["request_context"]:
                    source_assistant_message_id = audit_record.source_assistant_message_id
                    if isinstance(source_assistant_message_id, int) and not isinstance(source_assistant_message_id, bool):
                        history = await message_crud.get_history_backward_by_id(
                            db,
                            session_id=session_id,
                            uid=uid,
                            before_id=source_assistant_message_id,
                            limit=200,
                        )
                        for message in history:
                            if message.role != MessageRole.USER or message.type != MessageType.TEXT:
                                continue
                            parsed_messages = parse_db_messages_to_internal([message])
                            if parsed_messages and parsed_messages[0].role == MessageRole.USER:
                                extra_payload["request_context"] = [_serialize_request_message(parsed_messages[0])]
                                break
                extra_payload["audit_binding"] = {
                    "audit_record_id": audit_record.id,
                    "audit_execution_record_id": execution.id,
                    "claim_token": execution.claim_token,
                    "handoff_state": "persisted",
                }
        origin_work = claim_info is not None
        try:
            if tool_name == TERMINAL_WATCH_TOOL_NAME:
                request = TerminalWatchRequest.model_validate(arguments)
                snapshot = await terminal_session_manager.get_snapshot(
                    db,
                    request.terminal_session_id,
                    uid,
                    session_id,
                )
                if not snapshot.permission_scope.permits(uid, session_id, TerminalAction.READ):
                    raise ForbiddenException(
                        ERR_TERMINAL_ACTION_NOT_ALLOWED,
                        terminal_session_id=request.terminal_session_id,
                        action=TerminalAction.READ.value,
                    )
                if request.after_offset > snapshot.output_buffer.next_offset:
                    raise ParameterException(ERR_TERMINAL_READ_OFFSET_AHEAD)
                task = await create_terminal_watch_subscription(
                    db,
                    uid=uid,
                    session_id=session_id,
                    profile_id=profile.id,
                    tool_call_id=tool_call_id,
                    arguments=arguments,
                    extra=extra_payload,
                )
                if task is None:
                    raise RuntimeError(t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
            else:
                task = await background_task_crud.create_task(
                    db,
                    uid=uid,
                    session_id=session_id,
                    profile_id=profile.id,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    arguments=arguments,
                    auto_reply=not origin_work,
                    extra=extra_payload,
                    audit_record_id=audit_record_id,
                    audit_execution_record_id=audit_execution_record_id,
                )
        except Exception:
            if audit_record_id is not None and audit_execution_record_id is not None:
                await audit_crud.mark_execution_unknown(
                    db,
                    audit_record_id=audit_record_id,
                    execution_record_id=audit_execution_record_id,
                    claim_token=str(extra_payload["audit_binding"]["claim_token"]),
                    error_reason=t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN),
                )
                await update_confirmation_message_status(db, audit_record_id=audit_record_id)
            raise
        logger.bind(
            task_id=task.id,
            uid=uid,
            session_id=session_id,
            profile_id=profile.id,
            tool_name=tool_name,
            source=source,
        ).info(t("LOG_BACKGROUND_TASK_QUEUED"))
        return task


class BackgroundTaskManager(BackgroundTaskSubmission):
    def __init__(self) -> None:
        # 初始化本进程的执行、观察、回传占用与通知控制对象。
        self._running_by_profile: dict[int, set[asyncio.Task]] = defaultdict(set)
        self._running_observers: set[asyncio.Task] = set()
        self._running_replies: set[asyncio.Task] = set()
        self._running_execution_task_ids: set[int] = set()
        self._running_reply_task_ids: set[int] = set()
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        self._inbox = NotificationInbox()
        self._control_inboxes: dict[int, NotificationInbox] = {}

    def start(self, *, inbox: NotificationInbox | None = None) -> asyncio.Task:
        # 建立或复用本进程调度协程并唤醒通知队列。
        if self._task and not self._task.done():
            return self._task
        self._stop_event.clear()
        self._inbox = inbox if inbox is not None else NotificationInbox()
        self._inbox.wake()
        self._task = asyncio.create_task(self._run_loop())
        return self._task

    async def stop(self) -> None:
        # 停止调度并取消本进程的执行、观察和回传任务，清理控制通知。
        self._stop_event.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        async with self._lock:
            active_tasks = [task for tasks in self._running_by_profile.values() for task in tasks if not task.done()]
            active_tasks.extend(task for task in self._running_observers if not task.done())
            active_tasks.extend(task for task in self._running_replies if not task.done())
            self._running_by_profile.clear()
            self._running_observers.clear()
            self._running_replies.clear()
            self._running_execution_task_ids.clear()
            self._running_reply_task_ids.clear()

        for task in active_tasks:
            task.cancel()
        if active_tasks:
            await asyncio.gather(*active_tasks, return_exceptions=True)
        self._control_inboxes.clear()

    async def dispatch_pending_tasks(self, profile_ids: set[int] | None = None) -> None:
        # 按指定或分页取得的配置调度待执行任务。
        if profile_ids is not None and not profile_ids:
            return
        if profile_ids is not None:
            async with AsyncSessionLocal() as db:
                profiles = await profile_crud.get_by_ids(db, profile_ids)
            for profile in profiles:
                await self.schedule(profile)
            return

        offset = 0
        while not self._stop_event.is_set():
            async with AsyncSessionLocal() as db:
                profiles = await profile_crud.get_multi_all(
                    db,
                    skip=offset,
                    limit=BACKGROUND_TASK_PROFILE_FETCH_LIMIT,
                )
            for profile in profiles:
                await self.schedule(profile)
            if len(profiles) < BACKGROUND_TASK_PROFILE_FETCH_LIMIT:
                return
            offset += BACKGROUND_TASK_PROFILE_FETCH_LIMIT

    async def schedule(self, profile: Profile) -> None:
        # 分别按配置执行额度和终端观察额度启动任务并跟踪运行占用。
        if not profile.id:
            return

        cfg = ProfileConfig.model_validate(profile.configs or {})
        max_concurrency = cfg.tool.background_task_max_concurrency
        log = logger.bind(profile_id=profile.id, max_concurrency=max_concurrency)

        async with self._lock:
            running = self._running_by_profile[profile.id]
            running.difference_update({task for task in running if task.done()})
            free_slots = max(0, max_concurrency - len(running))
            log = log.bind(running_count=len(running), free_slots=free_slots)
            if free_slots <= 0:
                log.info(t("LOG_BACKGROUND_TASK_SCHEDULE_NO_SLOT"))
            else:
                async with AsyncSessionLocal() as db:
                    pending_tasks = await background_task_crud.list_pending(
                        db,
                        profile_id=profile.id,
                        limit=free_slots,
                        observer=False,
                    )

                for pending_task in pending_tasks:
                    if pending_task.id is None:
                        continue
                    task_id = pending_task.id
                    if task_id in self._running_execution_task_ids:
                        continue
                    self._running_execution_task_ids.add(task_id)
                    try:
                        task = asyncio.create_task(self._run_task(task_id, profile.id))
                    except BaseException:
                        self._running_execution_task_ids.discard(task_id)
                        raise
                    running.add(task)

            self._running_observers.difference_update({task for task in self._running_observers if task.done()})
            observer_slots = max(0, TERMINAL_WATCH_MAX_CONCURRENCY - len(self._running_observers))
            if observer_slots <= 0:
                return

            async with AsyncSessionLocal() as db:
                pending_observers = await background_task_crud.list_pending(
                    db,
                    profile_id=profile.id,
                    limit=observer_slots,
                    observer=True,
                )

            for pending_observer in pending_observers:
                if pending_observer.id is None:
                    continue
                task_id = pending_observer.id
                if task_id in self._running_execution_task_ids:
                    continue
                self._running_execution_task_ids.add(task_id)
                try:
                    task = asyncio.create_task(self._run_observer(task_id))
                except BaseException:
                    self._running_execution_task_ids.discard(task_id)
                    raise
                self._running_observers.add(task)

    async def dispatch_pending_replies(self, profile_ids: set[int] | None = None) -> None:
        # 在独立的回传并发额度内启动待回传任务。
        if profile_ids is not None and not profile_ids:
            return
        async with self._lock:
            self._running_replies.difference_update({task for task in self._running_replies if task.done()})
            free_slots = max(0, BACKGROUND_TASK_REPLY_MAX_CONCURRENCY - len(self._running_replies))
            if free_slots <= 0:
                return

            async with AsyncSessionLocal() as db:
                pending_replies = await background_task_crud.list_pending_replies(
                    db,
                    limit=free_slots,
                    profile_ids=profile_ids,
                )

            for pending_reply in pending_replies:
                if pending_reply.id is None:
                    continue
                task_id = pending_reply.id
                if task_id in self._running_reply_task_ids:
                    continue
                self._running_reply_task_ids.add(task_id)
                try:
                    task = asyncio.create_task(self._run_reply(task_id))
                except BaseException:
                    self._running_reply_task_ids.discard(task_id)
                    raise
                self._running_replies.add(task)

    async def _notification_profiles(self, batch: NotificationBatch) -> set[int] | None:
        # 解析通知涉及的配置并按需恢复已完成任务的原回复，范围不明时返回全量扫描标记。
        if batch.full_scan:
            return None
        full_scan = False
        profile_ids: set[int] = set()
        task_ids: set[int] = set()
        for notification in batch.notifications:
            is_profile_config = notification.topic == NotificationTopic.PROFILE_CONFIG
            profile_id = notification.scope.profile_id
            if is_profile_config and profile_id is None:
                profile_id = _notification_resource_id(notification, "profile")
            if is_profile_config and profile_id is not None:
                profile_ids.add(profile_id)
            if is_profile_config and profile_id is None:
                full_scan = True
            if is_profile_config:
                continue
            if notification.topic != NotificationTopic.BACKGROUND_TASK:
                full_scan = True
                continue
            profile_id = notification.scope.profile_id
            task_id = _notification_resource_id(notification, "background_task")
            if profile_id is not None:
                profile_ids.add(profile_id)
            if task_id is not None:
                task_ids.add(task_id)
            if profile_id is None and task_id is None:
                full_scan = True
                continue

        if task_ids:
            async with AsyncSessionLocal() as db:
                tasks = await background_task_crud.get_by_ids(db, task_ids)
            for task in tasks:
                if task.profile_id is not None:
                    profile_ids.add(task.profile_id)
                if task.id is not None and task.status in {
                    BackgroundTaskStatus.SUCCEEDED,
                    BackgroundTaskStatus.FAILED,
                    BackgroundTaskStatus.CANCELLED,
                }:
                    await resume_external_work_for_task(task.id)
        if full_scan:
            return None
        return profile_ids

    def _wake_task_controls(self, batch: NotificationBatch) -> None:
        # 将任务变更通知定向或广播到运行任务的控制队列。
        if batch.full_scan:
            for inbox in self._control_inboxes.values():
                inbox.wake()
            return
        for notification in batch.notifications:
            if notification.topic != NotificationTopic.BACKGROUND_TASK:
                continue
            task_id = _notification_resource_id(notification, "background_task")
            inbox = self._control_inboxes.get(task_id) if task_id is not None else None
            if inbox is not None:
                inbox.wake(notification)
            if task_id is not None or notification.event == "capacity":
                continue
            for inbox in self._control_inboxes.values():
                inbox.wake()

    def _wake_capacity(self) -> None:
        # 向调度队列发送并发额度释放通知。
        self._inbox.wake(
            Notification(
                topic=NotificationTopic.BACKGROUND_TASK,
                event="capacity",
                source="background_manager",
            )
        )

    async def _run_loop(self) -> None:
        # 根据通知和恢复周期协调执行、回传与挂起回复恢复。
        next_recovery_at = 0.0
        while not self._stop_event.is_set():
            try:
                batch = self._inbox.take()
                self._wake_task_controls(batch)
                recovery_due = monotonic() >= next_recovery_at
                if batch.full_scan or recovery_due:
                    await recover_pending_background_tasks()
                    await recover_pending_background_task_replies()
                    await reconcile_external_work()
                    next_recovery_at = monotonic() + BACKGROUND_TASK_RECOVERY_INTERVAL_SECONDS
                    profile_ids = None
                else:
                    profile_ids = await self._notification_profiles(batch)
                if profile_ids is None or profile_ids:
                    await self.dispatch_pending_tasks(profile_ids)
                    await self.dispatch_pending_replies(profile_ids)
                await self._inbox.wait(max(0.0, next_recovery_at - monotonic()))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.bind(component="background_task_manager").exception(t("LOG_BACKGROUND_TASK_SCHEDULE_FAILED"))
                self._inbox.wake()
                await asyncio.sleep(NOTIFICATION_ERROR_RETRY_SECONDS)

    async def _run_reply(self, task_id: int) -> None:
        # 触发结果回传并在结束时释放回传占用、唤醒调度。
        try:
            await trigger_background_task_reply(task_id)
        except Exception:
            logger.bind(task_id=task_id).exception("Background task reply failed")
        finally:
            current_task = asyncio.current_task()
            async with self._lock:
                if current_task is not None:
                    self._running_replies.discard(current_task)
                self._running_reply_task_ids.discard(task_id)
            self._wake_capacity()

    async def _run_task(self, task_id: int, profile_id: int) -> None:
        # 为普通任务设置控制通知并执行，结束后释放配置执行占用。
        control_inbox = NotificationInbox()
        self._control_inboxes[task_id] = control_inbox
        try:
            await run_background_task(task_id, control_inbox=control_inbox)
        except Exception:
            logger.bind(task_id=task_id, profile_id=profile_id).exception("Background task execution failed")
        finally:
            current_task = asyncio.current_task()
            async with self._lock:
                running = self._running_by_profile.get(profile_id)
                if running and current_task is not None:
                    running.discard(current_task)
                    if not running:
                        self._running_by_profile.pop(profile_id, None)
                self._running_execution_task_ids.discard(task_id)
            self._control_inboxes.pop(task_id, None)
            self._wake_capacity()

    async def _run_observer(self, task_id: int) -> None:
        # 执行终端观察任务并在结束时释放观察占用和控制通知。
        control_inbox = NotificationInbox()
        self._control_inboxes[task_id] = control_inbox
        try:
            await run_background_task(task_id, control_inbox=control_inbox)
        except Exception:
            logger.bind(task_id=task_id).exception("Background task observer failed")
        finally:
            current_task = asyncio.current_task()
            async with self._lock:
                if current_task is not None:
                    self._running_observers.discard(current_task)
                self._running_execution_task_ids.discard(task_id)
            self._control_inboxes.pop(task_id, None)
            self._wake_capacity()


background_task_manager = BackgroundTaskSubmission()
