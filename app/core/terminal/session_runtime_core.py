"""
托管单个终端的 PTY 启动、事件唤醒与命令消费，按租约维护运行快照，并协调进程退出后的资源收尾。
"""

import asyncio
from typing import Any

from app.core.constants import (
    ERR_TERMINAL_PTY_EXIT_CODE_MISSING,
    ERR_TERMINAL_WORKER_STOPPED,
    NOTIFICATION_RECONCILE_INTERVAL_SECONDS,
    TERMINAL_OUTPUT_SYNC_INTERVAL_SECONDS,
)
from app.core.crud.terminal.session import (
    terminal_control_command_crud,
    terminal_session_crud,
)
from app.core.i18n import t
from app.core.terminal.process_config import build_interactive_shell_argv, build_subprocess_env
from app.core.terminal.pty_base import PtyDriver, PtyProcessConfig
from app.core.terminal.pty_factory import create_pty_driver
from app.core.terminal.recovery import (
    capture_terminal_process_identity,
    cleanup_terminal_process_identity,
)
from app.core.terminal.schemas import (
    TERMINAL_SESSION_FINAL_STATUSES,
    TerminalOutputBufferState,
    TerminalSessionStatus,
)
from app.models.terminal_session import TerminalControlCommand, TerminalSession
from app.providers.database import AsyncSessionLocal
from app.providers.database.time import get_database_timestamp

from .manager_common import (
    TERMINAL_PROCESS_IDENTITY_REFRESH_INTERVAL_SECONDS,
    TERMINAL_SESSION_LEASE_SECONDS,
    logger,
)
from .session_runtime_common import (
    _TerminalLeaseLost,
)

__all__ = [
    "TerminalSessionRuntimeCore",
]


class TerminalSessionRuntimeCore:
    def __init__(
        self,
        terminal_session: TerminalSession,
        worker_id: str,
    ) -> None:
        """初始化会话身份、驱动引用与事件及快照跟踪状态。"""
        self.terminal_session = terminal_session
        self.terminal_session_id = terminal_session.terminal_session_id
        self.worker_id = worker_id
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._commands_pending = True
        self._driver_start_finished = asyncio.Event()
        self._driver: PtyDriver | None = None
        self._wait_task: asyncio.Task[int] | None = None
        self._status = terminal_session.status
        self._exit_code = terminal_session.exit_code
        self._failure_reason = terminal_session.failure_reason
        self._process_identity = terminal_session.process_identity
        self._stop_reason: str | None = None
        self._lease_lost_confirmed = False
        self._last_process_identity_refresh_at = 0.0
        self._last_saved_output_buffer: TerminalOutputBufferState | None = None
        self._last_saved_process_identity: dict[str, Any] | None = None
        self._last_runtime_snapshot_at = 0.0

    def wake(self) -> None:
        """标记命令待处理并唤醒运行循环。"""
        self._commands_pending = True
        self._wake_event.set()

    def _wake_after_process_exit(self, _task: asyncio.Task[int]) -> None:
        """在进程等待任务结束时唤醒运行循环。"""
        self._wake_event.set()

    def request_stop(self, reason: str | None = None, *, lease_lost: bool = False) -> None:
        """记录停止原因与租约交接情况并唤醒收尾。"""
        if reason is not None and (self._stop_reason is None or lease_lost):
            self._stop_reason = reason
        elif self._stop_reason is None:
            self._stop_reason = t(ERR_TERMINAL_WORKER_STOPPED)
        if lease_lost:
            self._lease_lost_confirmed = True
        self._stop_event.set()
        self._wake_event.set()

    async def run(self) -> None:
        """协调终端初始化和运行，并在结束时关闭驱动及保存收尾结果。"""
        try:
            if await self._initialize():
                await self._serve()
        except _TerminalLeaseLost:
            self._lease_lost_confirmed = True
        except asyncio.CancelledError:
            self.request_stop(t(ERR_TERMINAL_WORKER_STOPPED))
            raise
        except Exception:
            self.request_stop(t(ERR_TERMINAL_WORKER_STOPPED))
            logger.exception(
                "Terminal session runtime failed",
                extra={"terminal_session_id": self.terminal_session_id},
            )
        finally:
            driver = self._driver
            if driver is not None:
                driver.set_output_callback(None)
            close_cancelled = False
            force_close_failed = False
            try:
                await self.force_close()
            except asyncio.CancelledError:
                close_cancelled = True
            except Exception as exc:
                force_close_failed = True
                self.request_stop(str(exc))
                logger.exception(
                    "Terminal session driver force close failed",
                    extra={"terminal_session_id": self.terminal_session_id},
                )
                try:
                    cleanup_result = await cleanup_terminal_process_identity(self._process_identity)
                except asyncio.CancelledError:
                    close_cancelled = True
                except Exception:
                    logger.exception(
                        "Terminal session process cleanup failed",
                        extra={"terminal_session_id": self.terminal_session_id},
                    )
                else:
                    if cleanup_result.errors:
                        logger.error(
                            "Terminal session process cleanup reported errors",
                            extra={
                                "terminal_session_id": self.terminal_session_id,
                                "errors": cleanup_result.errors,
                            },
                        )
                    else:
                        try:
                            await self.force_close()
                        except asyncio.CancelledError:
                            close_cancelled = True
                        except Exception:
                            logger.exception(
                                "Terminal session driver force close retry failed",
                                extra={"terminal_session_id": self.terminal_session_id},
                            )
                        else:
                            force_close_failed = False
            finally:
                if not force_close_failed:
                    try:
                        await self._await_wait_task()
                    except asyncio.CancelledError:
                        close_cancelled = True
            try:
                await self._finalize_after_run(process_closed=not force_close_failed)
            finally:
                if not force_close_failed:
                    self._driver = None
                    self._wait_task = None
            if close_cancelled:
                raise asyncio.CancelledError

    async def force_close(self) -> None:
        """等待驱动启动阶段结束后请求强制关闭。"""
        self._stop_event.set()
        self._wake_event.set()
        await self._driver_start_finished.wait()
        driver = self._driver
        if driver is not None:
            await driver.close(force=True)

    async def _initialize(self) -> bool:
        """锁定已领取会话、启动 PTY 并保存进程身份与运行状态。"""
        try:
            async with AsyncSessionLocal() as db:
                try:
                    terminal_session = await terminal_session_crud.lock_session(
                        db,
                        self.terminal_session_id,
                        worker_id=self.worker_id,
                    )
                    if terminal_session is None:
                        self._lease_lost_confirmed = True
                        return False

                    config = PtyProcessConfig(
                        argv=build_interactive_shell_argv(self.terminal_session.command),
                        cwd=self.terminal_session.working_directory,
                        env=build_subprocess_env(),
                        output_capacity_bytes=self.terminal_session.output_capacity_bytes,
                    )
                    self._driver = create_pty_driver(config)
                    self._driver.set_output_callback(self._wake_event.set)
                    await self._driver.start()
                    process_identity = await capture_terminal_process_identity(self._driver.pid, self._process_identity) if self._driver.pid is not None else None
                    if process_identity is not None:
                        self._process_identity = process_identity
                    self._last_process_identity_refresh_at = asyncio.get_running_loop().time()
                    self._wait_task = asyncio.create_task(self._driver.wait())
                    self._wait_task.add_done_callback(self._wake_after_process_exit)
                    output_buffer = self._get_output_buffer()
                    process_identity = self._process_identity
                    updated = await terminal_session_crud.update_runtime_snapshot(
                        db,
                        self.terminal_session_id,
                        self.worker_id,
                        TerminalSessionStatus.RUNNING,
                        output_buffer=output_buffer,
                        process_identity=process_identity,
                        commit=False,
                    )
                    if not updated:
                        await db.rollback()
                        raise _TerminalLeaseLost
                    await db.commit()
                    self._record_runtime_snapshot(output_buffer, process_identity)
                except asyncio.CancelledError:
                    raise
                except _TerminalLeaseLost:
                    raise
                except Exception:
                    await db.rollback()
                    raise
            self._status = TerminalSessionStatus.RUNNING
            if self._stop_event.is_set():
                return False
            return True
        except asyncio.CancelledError:
            raise
        except _TerminalLeaseLost:
            raise
        except Exception as exc:
            logger.exception(
                "Terminal session startup failed",
                extra={"terminal_session_id": self.terminal_session_id},
            )
            driver = self._driver
            if driver is not None:
                try:
                    await driver.close(force=True)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "Terminal session startup cleanup failed",
                        extra={"terminal_session_id": self.terminal_session_id},
                    )
                else:
                    self._driver = None
            try:
                await self._update_runtime_snapshot(
                    TerminalSessionStatus.FAILED,
                    output_buffer=self._get_output_buffer(),
                    failure_reason=str(exc),
                )
            except _TerminalLeaseLost:
                return False
            return False
        finally:
            self._driver_start_finished.set()

    async def _serve(self) -> None:
        """结合通知和定时检查处理命令、同步快照及感知进程退出。"""
        loop = asyncio.get_running_loop()
        next_reconcile_at = loop.time()
        while True:
            self._wake_event.clear()
            if self._stop_event.is_set() or self._status in TERMINAL_SESSION_FINAL_STATUSES:
                break
            wait_task = self._wait_task
            if wait_task is not None and wait_task.done():
                await self._complete_natural_exit()
                break

            now = loop.time()
            reconcile_due = now >= next_reconcile_at
            if self._commands_pending or reconcile_due:
                self._commands_pending = False
                await self._validate_session_lease()
                next_reconcile_at = loop.time() + NOTIFICATION_RECONCILE_INTERVAL_SECONDS
                await self._process_pending_commands()

            if self._stop_event.is_set() or self._status in TERMINAL_SESSION_FINAL_STATUSES:
                break

            wait_task = self._wait_task
            if wait_task is not None and wait_task.done():
                await self._complete_natural_exit()
                break

            await self._refresh_process_identity()
            wait_task = self._wait_task
            if wait_task is not None and wait_task.done():
                await self._complete_natural_exit()
                break

            await self._sync_runtime_snapshot_if_due(loop)

            if self._stop_event.is_set() or self._status in TERMINAL_SESSION_FINAL_STATUSES:
                break
            await self._wait_for_runtime_event(loop, next_reconcile_at)

    async def _validate_session_lease(self) -> None:
        """按数据库时间核验当前 Worker 对会话的有效租约。"""
        async with AsyncSessionLocal() as db:
            now = await get_database_timestamp(db)
            terminal_session = await terminal_session_crud.get(db, self.terminal_session_id)
            if terminal_session is None or terminal_session.locked_by != self.worker_id or terminal_session.lock_until is None or terminal_session.lock_until < now:
                raise _TerminalLeaseLost

    async def _process_pending_commands(self) -> None:
        """依次领取并处理控制命令，同步进程身份及输出范围。"""
        loop = asyncio.get_running_loop()
        while not self._stop_event.is_set() and self._status not in TERMINAL_SESSION_FINAL_STATUSES:
            wait_task = self._wait_task
            if wait_task is not None and wait_task.done():
                await self._complete_natural_exit()
                return
            command = await self._claim_next_command()
            if command is None:
                return
            await self._process_command(command)
            wait_task = self._wait_task
            if wait_task is not None and wait_task.done():
                await self._complete_natural_exit()
                return
            await self._refresh_process_identity()
            wait_task = self._wait_task
            if wait_task is not None and wait_task.done():
                await self._complete_natural_exit()
                return
            await self._sync_runtime_snapshot_if_due(loop)

    def _runtime_snapshot_changed(self, output_buffer: TerminalOutputBufferState) -> bool:
        """判断输出范围或进程身份是否有待保存的变化。"""
        return output_buffer != self._last_saved_output_buffer or self._process_identity != self._last_saved_process_identity

    def _record_runtime_snapshot(
        self,
        output_buffer: TerminalOutputBufferState,
        process_identity: dict[str, Any] | None,
    ) -> None:
        """记录最近已保存的运行快照与同步时间。"""
        self._last_saved_output_buffer = output_buffer
        self._last_saved_process_identity = process_identity
        self._last_runtime_snapshot_at = asyncio.get_running_loop().time()

    async def _sync_runtime_snapshot_if_due(self, loop: asyncio.AbstractEventLoop, *, force: bool = False) -> None:
        """在同步期限到达或主动同步时保存有变化的运行快照。"""
        driver = self._driver
        if driver is None:
            return
        snapshot = driver.resource_snapshot()
        if not self._runtime_snapshot_changed(snapshot.output_buffer):
            return
        snapshot_due_at = self._last_runtime_snapshot_at + TERMINAL_OUTPUT_SYNC_INTERVAL_SECONDS
        if not force and loop.time() < snapshot_due_at:
            return

        process_identity = self._process_identity
        await self._update_runtime_snapshot(
            self._status,
            output_buffer=snapshot.output_buffer,
            exit_code=self._exit_code,
            failure_reason=self._failure_reason,
        )
        self._record_runtime_snapshot(snapshot.output_buffer, process_identity)

    async def _wait_for_runtime_event(
        self,
        loop: asyncio.AbstractEventLoop,
        next_reconcile_at: float,
    ) -> None:
        """结合租约检查、身份刷新与输出同步时刻等待事件唤醒。"""
        deadlines = [next_reconcile_at]
        driver = self._driver
        snapshot = None
        if driver is not None:
            snapshot = driver.resource_snapshot()
        if driver is not None and driver.pid is not None:
            deadlines.append(self._last_process_identity_refresh_at + TERMINAL_PROCESS_IDENTITY_REFRESH_INTERVAL_SECONDS)
        if snapshot is not None and self._runtime_snapshot_changed(snapshot.output_buffer):
            deadlines.append(self._last_runtime_snapshot_at + TERMINAL_OUTPUT_SYNC_INTERVAL_SECONDS)

        timeout = max(0.0, min(deadlines) - loop.time())
        try:
            await asyncio.wait_for(self._wake_event.wait(), timeout=timeout)
        except TimeoutError:
            pass

    async def _complete_natural_exit(self) -> None:
        """汇总自然退出的进程结果、关闭驱动并保存会话结束状态。"""
        driver = self._driver
        wait_task = self._wait_task
        if driver is None or wait_task is None:
            return

        exit_code: int | None = None
        failure_reason: str | None = None
        try:
            exit_code = wait_task.result()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failure_reason = str(exc)

        try:
            await driver.close(force=False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if failure_reason is None:
                failure_reason = str(exc)

        snapshot = driver.resource_snapshot()
        if failure_reason is not None:
            await self._update_runtime_snapshot(
                TerminalSessionStatus.FAILED,
                output_buffer=snapshot.output_buffer,
                failure_reason=failure_reason,
            )
            return

        if exit_code is None:
            exit_code = snapshot.exit_code
        if exit_code is None:
            failure_reason = t(ERR_TERMINAL_PTY_EXIT_CODE_MISSING)
            await self._update_runtime_snapshot(
                TerminalSessionStatus.FAILED,
                output_buffer=snapshot.output_buffer,
                failure_reason=failure_reason,
            )
            return

        await self._update_runtime_snapshot(
            TerminalSessionStatus.EXITED,
            output_buffer=snapshot.output_buffer,
            exit_code=exit_code,
        )

    async def _claim_next_command(self) -> TerminalControlCommand | None:
        """为当前 Worker 领取指定终端的下一条控制命令。"""
        async with AsyncSessionLocal() as db:
            return await terminal_control_command_crud.claim_next(
                db,
                self.terminal_session_id,
                self.worker_id,
                TERMINAL_SESSION_LEASE_SECONDS,
            )

    async def _refresh_process_identity(self) -> None:
        """按刷新间隔采集并更新终端进程身份。"""
        driver = self._driver
        if driver is None or driver.pid is None:
            return
        loop = asyncio.get_running_loop()
        now = loop.time()
        if now - self._last_process_identity_refresh_at < TERMINAL_PROCESS_IDENTITY_REFRESH_INTERVAL_SECONDS:
            return
        process_identity = await capture_terminal_process_identity(driver.pid, self._process_identity)
        self._last_process_identity_refresh_at = now
        if process_identity is not None:
            self._process_identity = process_identity
