"""
负责后台工具任务的领取、执行、超时控制、占用续期和结果保存。
协调审计状态与原回复继续执行；任务调度与结果消息交付由其他模块负责。
"""

import asyncio
import json
import os
import uuid
from time import monotonic
from typing import Any

from app.core.background_tasks.external_work import resume_external_work_for_task
from app.core.background_tasks.terminal_watch_coordinator import complete_terminal_watch_round
from app.core.confirmation import update_confirmation_message_status
from app.core.constants import ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN, ERR_BACKGROUND_TASK_PROFILE_UNAVAILABLE, ERR_TOOL_EXECUTION_TIMEOUT, ERR_TOOL_NOT_REGISTERED, NOTIFICATION_RECONCILE_INTERVAL_SECONDS, TERMINAL_WATCH_TOOL_NAME
from app.core.crud.audit.audit import audit_crud
from app.core.crud.profile.profile import profile_crud
from app.core.crud.task.background import background_task_crud
from app.core.dispatchers.context import build_background_dispatch_context
from app.core.exceptions import BaseBusinessException
from app.core.i18n import t
from app.core.log import get_logger
from app.core.notifications.inbox import NotificationInbox
from app.core.tools import TOOL_EXECUTOR_MAP
from app.core.tools.timeout import resolve_tool_execution_timeout
from app.core.utils.background_task_result import build_background_task_failure_result, build_background_task_success_result, serialize_execution_summary
from app.models.audit import AuditExecutionStatus
from app.models.background_task import BackgroundTask, BackgroundTaskStatus
from app.models.profile import ProfileConfig
from app.providers.database import AsyncSessionLocal

logger = get_logger(__name__)

MAX_BACKGROUND_TASK_RESULT_CHARS = 32000
BACKGROUND_TASK_LEASE_SECONDS = 300
BACKGROUND_TASK_LEASE_RENEW_INTERVAL_SECONDS = 100
BACKGROUND_TASK_LEASE_RETRY_MAX_SECONDS = 10
BACKGROUND_TASK_LEASE_SAFETY_MARGIN_SECONDS = 10


def _to_json_compatible(value: Any, active_container_ids: set[int] | None = None) -> Any:
    # 递归转换可序列化结构，将不支持对象转为文本并标记循环引用。
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    active_ids = active_container_ids if active_container_ids is not None else set()
    if isinstance(value, dict):
        value_id = id(value)
        if value_id in active_ids:
            return "<circular reference>"
        active_ids.add(value_id)
        try:
            return {key if isinstance(key, str) else str(key): _to_json_compatible(item, active_ids) for key, item in value.items()}
        finally:
            active_ids.remove(value_id)

    if isinstance(value, (list, tuple, set, frozenset)):
        value_id = id(value)
        if value_id in active_ids:
            return "<circular reference>"
        active_ids.add(value_id)
        try:
            return [_to_json_compatible(item, active_ids) for item in value]
        finally:
            active_ids.remove(value_id)

    return str(value)


def _limit_result_content(content: Any) -> Any:
    # 检查结果序列化长度，超限时仅保留截断标记和原始长度。
    serialized = json.dumps(content, ensure_ascii=False)
    if len(serialized) <= MAX_BACKGROUND_TASK_RESULT_CHARS:
        return content
    return {
        "truncated": True,
        "original_chars": len(serialized),
    }


def _build_success_result(task: BackgroundTask, raw_result: Any) -> dict[str, Any]:
    # 解析工具字符串结果，转换并限制内容大小后包装成功结果。
    value = raw_result
    if isinstance(raw_result, str):
        try:
            value = json.loads(raw_result)
        except (TypeError, ValueError):
            value = raw_result
    content = _limit_result_content(_to_json_compatible(value))
    return build_background_task_success_result(task.tool_name, content)


def _build_failure_result(task: BackgroundTask, error: str) -> dict[str, Any]:
    # 按工具名称与错误提示构造统一失败结果。
    return build_background_task_failure_result(task.tool_name, error)


def _safe_exception_message(exc: Exception) -> str:
    # 展示业务异常的本地化提示，其他异常统一使用执行结果未知提示。
    if isinstance(exc, BaseBusinessException):
        return str(exc.render_message())
    return t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN)


def _tool_result_succeeded(raw_result: Any) -> bool:
    # 依据错误、失败状态和退出码判断工具返回是否成功。
    if isinstance(raw_result, dict):
        payload = raw_result
    elif isinstance(raw_result, str):
        try:
            payload = json.loads(raw_result)
        except (TypeError, ValueError):
            return True
    else:
        return True
    if not isinstance(payload, dict):
        return True
    return not (payload.get("error") or payload.get("status") == "failed" or (isinstance(payload.get("exit_code"), int) and payload["exit_code"] != 0))


def _audit_binding(task: BackgroundTask) -> tuple[int, int, str] | None:
    # 从任务字段或扩展信息读取审计记录、执行记录与占用凭证。
    audit_record_id = getattr(task, "audit_record_id", None)
    execution_record_id = getattr(task, "audit_execution_record_id", None)
    extra = task.extra if isinstance(task.extra, dict) else {}
    binding = extra.get("audit_binding") if isinstance(extra.get("audit_binding"), dict) else {}
    audit_record_id = audit_record_id or binding.get("audit_record_id")
    execution_record_id = execution_record_id or binding.get("audit_execution_record_id")
    claim_token = binding.get("claim_token")
    if not isinstance(audit_record_id, int) or not isinstance(execution_record_id, int) or not isinstance(claim_token, str) or not claim_token:
        return None
    return audit_record_id, execution_record_id, claim_token


def _build_profile_mismatch_error(task: BackgroundTask) -> str:
    # 生成任务所属配置不可用的错误提示。
    return t(ERR_BACKGROUND_TASK_PROFILE_UNAVAILABLE)


async def _resume_external_task_if_bound(task: BackgroundTask) -> None:
    # 任务绑定原工作且不是自动终端观察时，尝试恢复回复并记录恢复异常。
    task_id = task.id
    extra = task.extra if isinstance(task.extra, dict) else {}
    origin_work_id = extra.get("origin_work_id")
    if not isinstance(task_id, int) or isinstance(task_id, bool) or task_id <= 0:
        return
    if not isinstance(origin_work_id, int) or isinstance(origin_work_id, bool) or origin_work_id <= 0:
        return
    if extra.get("auto_terminal_watch") is True:
        return
    try:
        await resume_external_work_for_task(task_id)
    except Exception as exc:
        logger.error(
            "Failed to resume external work for background task",
            task_id=task_id,
            error=str(exc),
            exc_info=True,
        )


async def _watch_task_control(task_id: int, worker_id: str, log: Any, *, inbox: NotificationInbox | None = None) -> bool:
    # 监测任务删除、取消和占用变化，需要停止执行时返回停止信号。
    control_inbox = inbox if inbox is not None else NotificationInbox()
    while True:
        control_inbox.take()
        try:
            async with AsyncSessionLocal() as db:
                task = await background_task_crud.get(db, task_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error(f"Failed to inspect background task control: {exc}", exc_info=True)
            await control_inbox.wait(NOTIFICATION_RECONCILE_INTERVAL_SECONDS)
            continue

        if task is None:
            log.warning(t("LOG_BACKGROUND_TASK_MISSING"))
            return False
        if task.status == BackgroundTaskStatus.CANCELLED:
            log.info(t("LOG_BACKGROUND_TASK_CANCELLED"))
            return False
        if task.status == BackgroundTaskStatus.RUNNING and task.locked_by != worker_id:
            log.warning(t("LOG_BACKGROUND_TASK_LEASE_LOST"))
            return False
        await control_inbox.wait(NOTIFICATION_RECONCILE_INTERVAL_SECONDS)


async def _renew_task_lease(task_id: int, worker_id: str, log: Any) -> bool:
    # 定期续期任务占用，数据库异常时在剩余有效期内退避重试。
    lease_deadline = monotonic() + BACKGROUND_TASK_LEASE_SECONDS
    retry_delay = 1.0
    await asyncio.sleep(BACKGROUND_TASK_LEASE_RENEW_INTERVAL_SECONDS)
    while True:
        try:
            async with AsyncSessionLocal() as db:
                renewed = await background_task_crud.renew_lease(
                    db,
                    task_id=task_id,
                    worker_id=worker_id,
                    lease_seconds=BACKGROUND_TASK_LEASE_SECONDS,
                )
            if not renewed:
                log.warning(t("LOG_BACKGROUND_TASK_LEASE_LOST"))
                return False
            lease_deadline = monotonic() + BACKGROUND_TASK_LEASE_SECONDS
            retry_delay = 1.0
            await asyncio.sleep(BACKGROUND_TASK_LEASE_RENEW_INTERVAL_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            remaining = lease_deadline - monotonic() - BACKGROUND_TASK_LEASE_SAFETY_MARGIN_SECONDS
            log.error(
                t(
                    "LOG_BACKGROUND_TASK_LEASE_RENEW_FAILED",
                    error=str(exc),
                    retry_seconds=max(0, remaining),
                ),
                exc_info=True,
            )
            if remaining <= 0:
                return False
            await asyncio.sleep(min(retry_delay, remaining))
            retry_delay = min(retry_delay * 2, BACKGROUND_TASK_LEASE_RETRY_MAX_SECONDS)


async def _release_task_claim(task_id: int, worker_id: str, log: Any, expected_lock_until: int | None = None) -> None:
    # 按当前执行者及可选到期时间释放任务占用并记录结果。
    try:
        async with AsyncSessionLocal() as db:
            released = await background_task_crud.release_claim(
                db,
                task_id=task_id,
                worker_id=worker_id,
                expected_lock_until=expected_lock_until,
            )
        if released:
            log.info(t("LOG_BACKGROUND_TASK_CLAIM_RELEASED"))
        else:
            log.warning(t("LOG_BACKGROUND_TASK_CLAIM_RELEASE_SKIPPED"))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.error(
            t("LOG_BACKGROUND_TASK_CLAIM_RELEASE_FAILED", error=str(exc)),
            exc_info=True,
        )


async def run_background_task(
    task_id: int,
    *,
    worker_id: str | None = None,
    control_inbox: NotificationInbox | None = None,
) -> None:
    # 领取任务并监控执行、续期与控制通知，取消或失去占用时收尾释放。
    worker = worker_id or str(uuid.uuid4())
    log = logger.bind(task_id=task_id, worker_id=worker)

    async with AsyncSessionLocal() as db:
        task = await background_task_crud.try_claim(
            db,
            task_id=task_id,
            worker_id=worker,
            lease_seconds=BACKGROUND_TASK_LEASE_SECONDS,
        )
        if not task:
            log.info(t("LOG_BACKGROUND_TASK_CLAIM_SKIPPED"))
            return
        log = log.bind(uid=task.uid, session_id=task.session_id, profile_id=task.profile_id, tool_name=task.tool_name)
        log.info(t("LOG_BACKGROUND_TASK_STARTED"))

    execution_task = asyncio.create_task(_execute_claimed_background_task(task_id, worker, log))
    lease_task = asyncio.create_task(_renew_task_lease(task_id, worker, log))
    control_task = asyncio.create_task(_watch_task_control(task_id, worker, log, inbox=control_inbox))
    try:
        done, _pending = await asyncio.wait(
            {execution_task, lease_task, control_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if execution_task in done:
            await execution_task
        elif control_task in done:
            control_active = await control_task
            if not control_active:
                execution_task.cancel()
                await asyncio.gather(execution_task, return_exceptions=True)
                await asyncio.shield(_release_task_claim(task_id, worker, log))
                return
        else:
            lease_renewed = await lease_task
            if not lease_renewed:
                execution_task.cancel()
                await asyncio.gather(execution_task, return_exceptions=True)
                await asyncio.shield(_release_task_claim(task_id, worker, log))
                return
    except asyncio.CancelledError:
        execution_task.cancel()
        await asyncio.gather(execution_task, return_exceptions=True)
        lease_task.cancel()
        await asyncio.gather(lease_task, return_exceptions=True)
        control_task.cancel()
        await asyncio.gather(control_task, return_exceptions=True)
        await asyncio.shield(_release_task_claim(task_id, worker, log))
        raise
    finally:
        lease_task.cancel()
        await asyncio.gather(lease_task, return_exceptions=True)
        control_task.cancel()
        await asyncio.gather(control_task, return_exceptions=True)


async def _execute_claimed_background_task(task_id: int, worker: str, log: Any) -> bool:
    # 加载配置并调用工具，保存成功、失败或结果未知状态，衔接审计、终端观察及原回复恢复。
    async with AsyncSessionLocal() as db:
        task = await background_task_crud.get(db, task_id)
        if not task:
            log.warning(t("LOG_BACKGROUND_TASK_MISSING"))
            return False

        binding = _audit_binding(task)
        extra = task.extra if isinstance(task.extra, dict) else {}
        auto_terminal_watch = task.tool_name == TERMINAL_WATCH_TOOL_NAME and extra.get("auto_terminal_watch") is True
        execute_invoked = False
        force_unknown = False
        observation_in_progress = False
        terminal_watch_completion_in_progress = False
        try:
            profile = await profile_crud.get(db, task.profile_id)
            if not profile or profile.uid != task.uid:
                error_message = _build_profile_mismatch_error(task)
                log.error(t("LOG_BACKGROUND_TASK_PROFILE_UNAVAILABLE"))
                raise RuntimeError(error_message)
            cfg = ProfileConfig.model_validate(profile.configs or {})
            dispatch_context = build_background_dispatch_context(
                uid=task.uid,
                session_id=task.session_id,
                profile=profile,
                db=db,
                tool_call_id=getattr(task, "tool_call_id", None),
                task_id=task.id,
                allowed_knowledge_base_ids=task.extra.get("allowed_knowledge_base_ids") if isinstance(task.extra, dict) else None,
            )

            executor_cls = TOOL_EXECUTOR_MAP.get(task.tool_name)
            if not executor_cls:
                raise RuntimeError(t(ERR_TOOL_NOT_REGISTERED, tool_name=task.tool_name))

            instance = executor_cls(project_root=os.getcwd(), uid=task.uid)
            if hasattr(instance, "set_config"):
                instance.set_config(cfg)
            if hasattr(instance, "set_runtime_context"):
                instance.set_runtime_context(dispatch_context=dispatch_context)

            args = dict(task.arguments or {})
            args.pop("run_in_background", None)
            if binding is not None:
                audit_record_id, execution_record_id, claim_token = binding
                extra = {
                    **(task.extra if isinstance(task.extra, dict) else {}),
                    "execution_started": True,
                    "audit_binding": {
                        **(task.extra.get("audit_binding", {}) if isinstance(task.extra, dict) and isinstance(task.extra.get("audit_binding"), dict) else {}),
                        "audit_record_id": audit_record_id,
                        "audit_execution_record_id": execution_record_id,
                        "claim_token": claim_token,
                        "execute_started": True,
                    },
                }
                if not await background_task_crud.mark_execution_started(db, task_id=task_id, worker_id=worker, extra=extra):
                    force_unknown = True
                    raise RuntimeError(t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
                if not await audit_crud.mark_execution_started(db, execution_record_id=execution_record_id, claim_token=claim_token):
                    force_unknown = True
                    raise RuntimeError(t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
            else:
                await db.commit()
            execute_invoked = True
            observation_in_progress = True
            execution_timeout = resolve_tool_execution_timeout(task.tool_name, cfg)
            timeout_context = asyncio.timeout(execution_timeout)
            try:
                async with timeout_context:
                    raw_result = await instance.execute(**args)
                if timeout_context.expired():
                    raise TimeoutError
            except TimeoutError:
                if not timeout_context.expired():
                    raise
                timeout_error = t(
                    ERR_TOOL_EXECUTION_TIMEOUT,
                    tool_name=task.tool_name,
                    timeout=execution_timeout,
                )
                timeout_result = {
                    "status": "execution_unknown",
                    "tool_name": task.tool_name,
                    "error_code": ERR_TOOL_EXECUTION_TIMEOUT,
                    "error": timeout_error,
                }
                marked = await background_task_crud.mark_execution_unknown(
                    db,
                    task_id=task_id,
                    worker_id=worker,
                    error=timeout_error,
                    result=timeout_result,
                    auto_reply=task.auto_reply,
                )
                if not marked:
                    return False
                await _resume_external_task_if_bound(task)
                if binding is not None:
                    await update_confirmation_message_status(db, audit_record_id=binding[0])
                return True
            observation_in_progress = False
            await db.refresh(task)
            if task.status == BackgroundTaskStatus.CANCELLED:
                log.info(t("LOG_BACKGROUND_TASK_CANCELLED"))
                await db.commit()
                await _resume_external_task_if_bound(task)
                return False
            if auto_terminal_watch:
                parsed_result = raw_result
                if isinstance(parsed_result, str):
                    try:
                        parsed_result = json.loads(parsed_result)
                    except (TypeError, ValueError):
                        parsed_result = {}
                if not isinstance(parsed_result, dict):
                    parsed_result = {}
                terminal_watch_completion_in_progress = True
                completed = await complete_terminal_watch_round(
                    db,
                    task=task,
                    worker_id=worker,
                    content=parsed_result,
                )
                terminal_watch_completion_in_progress = False
                return completed
            if binding is None:
                tool_succeeded = _tool_result_succeeded(raw_result)
                if tool_succeeded:
                    marked = await background_task_crud.mark_succeeded(
                        db,
                        task_id=task_id,
                        worker_id=worker,
                        result=_build_success_result(task, raw_result),
                        auto_reply=task.auto_reply,
                    )
                else:
                    result_summary = serialize_execution_summary(raw_result, max_chars=1000)
                    task_result = _build_failure_result(task, result_summary)
                    task_result["content"] = _build_success_result(task, raw_result)["content"]
                    marked = await background_task_crud.mark_failed(
                        db,
                        task_id=task_id,
                        worker_id=worker,
                        error=result_summary,
                        result=task_result,
                        auto_reply=task.auto_reply,
                    )
                if not marked:
                    return False
                if tool_succeeded:
                    log.info(t("LOG_BACKGROUND_TASK_SUCCEEDED"))
                else:
                    log.info(t("LOG_BACKGROUND_TASK_FAILED", error=result_summary))
                await _resume_external_task_if_bound(task)
                return True

            audit_record_id, execution_record_id, claim_token = binding
            execution_status = AuditExecutionStatus.SUCCEEDED if _tool_result_succeeded(raw_result) else AuditExecutionStatus.FAILED
            audit_result_summary = serialize_execution_summary(
                raw_result,
                max_chars=1000,
            )
            result_summary = audit_result_summary
            execution_finished = await audit_crud.finish_execution_attempt(
                db,
                execution_record_id=execution_record_id,
                status=execution_status,
                result_summary=audit_result_summary,
                error=None if execution_status == AuditExecutionStatus.SUCCEEDED else audit_result_summary,
                commit=False,
            )
            if not execution_finished:
                await db.rollback()
                await _mark_bound_execution_unknown(db, task, worker, t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
                return False
            if execution_status == AuditExecutionStatus.SUCCEEDED:
                task_result = _build_success_result(task, raw_result)
            else:
                task_result = _build_failure_result(task, result_summary)
                task_result["content"] = _build_success_result(task, raw_result)["content"]
            marked = (
                await background_task_crud.mark_succeeded(
                    db,
                    task_id=task_id,
                    worker_id=worker,
                    result=task_result,
                    auto_reply=task.auto_reply,
                    commit=False,
                )
                if execution_status == AuditExecutionStatus.SUCCEEDED
                else await background_task_crud.mark_failed(
                    db,
                    task_id=task_id,
                    worker_id=worker,
                    error=result_summary,
                    result=task_result,
                    auto_reply=task.auto_reply,
                    commit=False,
                )
            )
            if not marked:
                await db.rollback()
                await _mark_bound_execution_unknown(db, task, worker, t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
                return False
            round_status = await audit_crud.finish_execution_round_if_complete(
                db,
                audit_record_id=audit_record_id,
                claim_token=claim_token,
                commit=False,
            )
            await db.commit()
            await _resume_external_task_if_bound(task)
            if round_status is not None:
                await update_confirmation_message_status(db, audit_record_id=audit_record_id)
            log.info(t("LOG_BACKGROUND_TASK_SUCCEEDED") if execution_status == AuditExecutionStatus.SUCCEEDED else t("LOG_BACKGROUND_TASK_FAILED", error=result_summary))
            return True
        except Exception as exc:
            if terminal_watch_completion_in_progress:
                raise
            if binding is not None and (execute_invoked or force_unknown):
                await _mark_bound_execution_unknown(db, task, worker, t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
                return False
            await db.refresh(task)
            if task.status == BackgroundTaskStatus.CANCELLED:
                log.info(t("LOG_BACKGROUND_TASK_CANCELLED"))
                await db.commit()
                await _resume_external_task_if_bound(task)
                return False
            if binding is None and auto_terminal_watch and observation_in_progress:
                error_message = _safe_exception_message(exc)
                after_offset = args.get("after_offset")
                terminal_watch_error = {
                    "terminal_session_id": args.get("terminal_session_id"),
                    "after_offset": after_offset,
                    "next_offset": after_offset,
                    "event": "observation_error",
                    "eof": False,
                    "error": error_message,
                }
                return await complete_terminal_watch_round(
                    db,
                    task=task,
                    worker_id=worker,
                    content=terminal_watch_error,
                )
            error_message = _safe_exception_message(exc)
            log.error(t("LOG_BACKGROUND_TASK_FAILED", error=error_message), exc_info=True)
            if binding is not None:
                audit_record_id, execution_record_id, claim_token = binding
                audit_error_summary = serialize_execution_summary(
                    error_message,
                    max_chars=1000,
                )
                execution_finished = await audit_crud.finish_execution_attempt(
                    db,
                    execution_record_id=execution_record_id,
                    status=AuditExecutionStatus.FAILED,
                    result_summary=audit_error_summary,
                    error=audit_error_summary,
                    commit=False,
                )
                if not execution_finished:
                    await db.rollback()
                    await _mark_bound_execution_unknown(db, task, worker, t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
                    return False
                marked = await background_task_crud.mark_failed(
                    db,
                    task_id=task_id,
                    worker_id=worker,
                    error=error_message,
                    result=_build_failure_result(task, error_message),
                    auto_reply=task.auto_reply,
                    commit=False,
                )
                if marked:
                    await audit_crud.finish_execution_round_if_complete(
                        db,
                        audit_record_id=audit_record_id,
                        claim_token=claim_token,
                        commit=False,
                    )
                    await db.commit()
                    await _resume_external_task_if_bound(task)
                    await update_confirmation_message_status(db, audit_record_id=audit_record_id)
                    return True
                await db.rollback()
                await _mark_bound_execution_unknown(db, task, worker, t(ERR_BACKGROUND_TASK_EXECUTION_UNKNOWN))
                return False
            marked = await background_task_crud.mark_failed(
                db,
                task_id=task_id,
                worker_id=worker,
                error=error_message,
                result=_build_failure_result(task, error_message),
                auto_reply=task.auto_reply,
            )
            if not marked:
                return False
            await _resume_external_task_if_bound(task)
            return True


async def _mark_bound_execution_unknown(task_db, task: BackgroundTask, worker: str, error: str) -> None:
    # 回滚未完成事务，登记审计与任务的执行结果未知状态，并同步确认及原回复。
    binding = _audit_binding(task)
    if binding is None:
        return
    audit_record_id, execution_record_id, claim_token = binding
    await task_db.rollback()
    await audit_crud.mark_execution_unknown(
        task_db,
        audit_record_id=audit_record_id,
        execution_record_id=execution_record_id,
        claim_token=claim_token,
        error_reason=error,
    )
    marked = await background_task_crud.mark_execution_unknown(
        task_db,
        task_id=task.id,
        worker_id=worker,
        error=error,
        result=_build_failure_result(task, error),
        auto_reply=task.auto_reply,
    )
    if marked:
        await _resume_external_task_if_bound(task)
    await update_confirmation_message_status(task_db, audit_record_id=audit_record_id)
