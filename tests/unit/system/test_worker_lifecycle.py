import asyncio
import secrets
from types import SimpleNamespace

import pytest

from app.core.constants import NOTIFICATION_READY_FILE_ENV
from app.core.notifications.inbox import NotificationInbox
from app.core.notifications.protocol import NotificationTopic
from app.core.terminal.manager import TerminalWorkerCoordinator
from app.workers import background_task as background_task_worker
from app.workers import general as general_worker
from app.workers import memory as memory_worker
from app.workers import message_platform as message_platform_worker
from app.workers import notification as notification_worker
from app.workers import session_reply as session_reply_worker
from app.workers import signals
from app.workers import terminal as terminal_worker


class FakeNotificationRuntime:
    def __init__(self, process_name, *, bind):
        self.process_name = process_name
        self.bind = bind
        self.subscriptions = []
        self.active = False
        self.started = False
        self.stopped = False

    def subscribe(self, topics):
        inbox = NotificationInbox()
        self.subscriptions.append((inbox, tuple(topics)))
        return inbox

    def publish_stream(self, notification):
        return self.active

    async def __aenter__(self):
        self.active = True
        self.started = True
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        self.active = False
        self.stopped = True


@pytest.fixture(autouse=True)
def notification_runtimes(monkeypatch):
    runtimes = []

    async def create_runtime(process_name, *, bind):
        runtime = FakeNotificationRuntime(process_name, bind=bind)
        runtimes.append(runtime)
        return runtime

    for worker in (
        general_worker,
        session_reply_worker,
        background_task_worker,
        message_platform_worker,
        memory_worker,
        terminal_worker,
    ):
        monkeypatch.setattr(worker, "create_notification_runtime", create_runtime)

    yield runtimes

    assert all(runtime.stopped and not runtime.active for runtime in runtimes if runtime.started)


def _assert_general_notification_runtime(notification_runtimes):
    assert len(notification_runtimes) == 1
    runtime = notification_runtimes[0]
    assert runtime.process_name == "general"
    assert runtime.started
    assert runtime.stopped
    assert not runtime.active

    subscriptions = runtime.subscriptions
    inboxes = [inbox for inbox, _ in subscriptions]
    assert len(inboxes) == 5
    assert all(isinstance(inbox, NotificationInbox) for inbox in inboxes)
    assert len({id(inbox) for inbox in inboxes}) == 5
    assert {frozenset(topics) for _, topics in subscriptions} == {
        frozenset(
            (
                NotificationTopic.BACKGROUND_TASK,
                NotificationTopic.PROFILE_CONFIG,
                NotificationTopic.SYSTEM_SETTINGS,
            )
        ),
        frozenset(
            (
                NotificationTopic.SESSION_REPLY,
                NotificationTopic.PROFILE_CONFIG,
                NotificationTopic.SYSTEM_SETTINGS,
            )
        ),
        frozenset((NotificationTopic.MESSAGE_PLATFORM,)),
        frozenset((NotificationTopic.OUTBOX, NotificationTopic.SESSION_REPLY)),
        frozenset((NotificationTopic.SCHEDULED_TASK,)),
    }


@pytest.mark.asyncio
async def test_background_task_worker_starts_and_stops_manager_and_cleaners(monkeypatch):
    events = []
    leased_stop_event = None

    async def create_tables():
        events.append("tables")

    async def clear_background_tasks_on_startup():
        events.append("clear")

    async def run_startup_cleanup(stop_event, *, worker_name: str, other_worker_name, cleanup):
        await cleanup()

    def start_manager(*, inbox):
        assert isinstance(inbox, NotificationInbox)
        events.append("manager-start")

    async def stop_manager():
        events.append("manager-stop")

    async def cleaner(name):
        events.append(f"{name}-start")
        try:
            await asyncio.Event().wait()
        finally:
            events.append(f"{name}-stop")

    async def run_with_lease(worker_name, stop_event, run_owned_worker):
        nonlocal leased_stop_event
        leased_stop_event = stop_event
        events.append(f"lease:{worker_name}")
        await run_owned_worker(stop_event)

    monkeypatch.setattr(background_task_worker, "install_shutdown_signal_handlers", lambda stop_event: None)
    monkeypatch.setattr(background_task_worker, "create_database_tables", create_tables)
    monkeypatch.setattr(background_task_worker, "clear_background_tasks_on_startup", clear_background_tasks_on_startup)
    monkeypatch.setattr(background_task_worker, "run_startup_cleanup", run_startup_cleanup)
    monkeypatch.setattr(background_task_worker, "run_with_worker_lease", run_with_lease)
    monkeypatch.setattr(
        background_task_worker,
        "BackgroundTaskManager",
        lambda: SimpleNamespace(start=start_manager, stop=stop_manager),
    )
    monkeypatch.setattr(background_task_worker, "background_log_cleaner", lambda: cleaner("log-cleaner"))
    monkeypatch.setattr(background_task_worker, "background_log_file_cleaner", lambda: cleaner("log-file-cleaner"))
    monkeypatch.setattr(background_task_worker, "background_temp_cleaner", lambda: cleaner("temp-cleaner"))
    monkeypatch.setattr(background_task_worker, "background_audit_cleaner", lambda: cleaner("audit-cleaner"))
    monkeypatch.setattr(
        background_task_worker,
        "background_file_download_token_cleaner",
        lambda: cleaner("file-download-token-cleaner"),
    )
    monkeypatch.setattr(
        background_task_worker,
        "background_context_summary_cleaner",
        lambda: cleaner("context-summary-cleaner"),
    )

    task = asyncio.create_task(background_task_worker.run_background_task_worker())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert events == [
        "tables",
        "lease:background_task",
        "clear",
        "manager-start",
        "log-cleaner-start",
        "log-file-cleaner-start",
        "temp-cleaner-start",
        "audit-cleaner-start",
        "file-download-token-cleaner-start",
        "context-summary-cleaner-start",
        "manager-stop",
        "log-cleaner-stop",
        "log-file-cleaner-stop",
        "temp-cleaner-stop",
        "audit-cleaner-stop",
        "file-download-token-cleaner-stop",
        "context-summary-cleaner-stop",
    ]


@pytest.mark.asyncio
async def test_worker_starts_and_stops_scheduler_and_message_platform_manager(monkeypatch):
    events = []

    async def create_tables():
        events.append("tables")

    def start_manager(*, config_inbox, outbox_inbox):
        assert isinstance(config_inbox, NotificationInbox)
        assert isinstance(outbox_inbox, NotificationInbox)
        events.append("manager-start")

    async def stop_manager():
        events.append("manager-stop")

    def start_scheduler(*, inbox):
        assert isinstance(inbox, NotificationInbox)
        events.append("scheduler-start")

    async def stop_scheduler():
        events.append("scheduler-stop")

    async def run_with_lease(worker_name, stop_event, run_owned_worker):
        events.append(f"lease:{worker_name}")
        await run_owned_worker(stop_event)

    monkeypatch.setattr(message_platform_worker, "install_shutdown_signal_handlers", lambda stop_event: None)
    monkeypatch.setattr(message_platform_worker, "create_database_tables", create_tables)
    monkeypatch.setattr(message_platform_worker, "run_with_worker_lease", run_with_lease)
    monkeypatch.setattr(
        message_platform_worker,
        "MessagePlatformPollingManager",
        lambda: SimpleNamespace(start=start_manager, stop=stop_manager),
    )
    monkeypatch.setattr(
        message_platform_worker,
        "ScheduledTaskScheduler",
        lambda: SimpleNamespace(start=start_scheduler, stop=stop_scheduler),
    )

    task = asyncio.create_task(message_platform_worker.run_message_platform_worker())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert events == [
        "tables",
        "lease:message_platform",
        "manager-start",
        "scheduler-start",
        "scheduler-stop",
        "manager-stop",
    ]


@pytest.mark.asyncio
async def test_terminal_worker_starts_and_stops_coordinator_inside_worker_lease(
    monkeypatch,
    notification_runtimes,
):
    events = []
    coordinator_inbox = None

    async def create_tables():
        events.append("tables")

    def _start_coordinator(*, inbox):
        nonlocal coordinator_inbox
        assert isinstance(inbox, NotificationInbox)
        assert notification_runtimes[0].active
        coordinator_inbox = inbox
        events.append("coordinator-start")

    async def stop_coordinator():
        events.append("coordinator-stop")

    async def run_with_lease(worker_name, stop_event, run_owned_worker):
        events.append(f"lease:{worker_name}")
        await run_owned_worker(stop_event)

    monkeypatch.setattr(terminal_worker, "install_shutdown_signal_handlers", lambda stop_event: None)
    monkeypatch.setattr(terminal_worker, "create_database_tables", create_tables)
    monkeypatch.setattr(terminal_worker, "run_with_worker_lease", run_with_lease)
    monkeypatch.setattr(terminal_worker.terminal_worker_coordinator, "start", _start_coordinator)
    monkeypatch.setattr(terminal_worker.terminal_worker_coordinator, "stop", stop_coordinator)

    task = asyncio.create_task(terminal_worker.run_terminal_worker())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert events == [
        "tables",
        "lease:terminal",
        "coordinator-start",
        "coordinator-stop",
    ]
    assert len(notification_runtimes) == 1
    runtime = notification_runtimes[0]
    assert runtime.stopped
    assert not runtime.active
    assert len(runtime.subscriptions) == 1
    inbox, topics = runtime.subscriptions[0]
    assert set(topics) == {NotificationTopic.TERMINAL_SESSION, NotificationTopic.TERMINAL_COMMAND}
    assert coordinator_inbox is inbox


@pytest.mark.asyncio
async def test_memory_worker_starts_and_stops_memory_and_knowledge_job_consumers(
    monkeypatch,
    notification_runtimes,
):
    events = []
    captured_stop_event = None
    consumers = {}
    runtime_active_at_start = []
    maintenance_started = asyncio.Event()
    maintenance_stop_events = []
    maintenance_completed = []

    async def create_tables():
        events.append("tables")

    async def _rebuild_search_token_cache(stop_event):
        maintenance_stop_events.append(stop_event)
        maintenance_started.set()
        await stop_event.wait()
        maintenance_completed.append(True)

    def install_shutdown_signal_handlers(stop_event):
        nonlocal captured_stop_event
        captured_stop_event = stop_event

    class FakeConsumer:
        def __init__(self, name):
            self.name = name
            self.inbox = None

        def start(self, *, inbox):
            self.inbox = inbox
            runtime_active_at_start.append(notification_runtimes[0].active)
            events.append(f"{self.name}-start")

        async def stop(self):
            events.append(f"{self.name}-stop")

    def create_memory_job_consumer():
        events.append("memory-create")
        consumer = FakeConsumer("memory")
        consumers[consumer.name] = consumer
        return consumer

    def create_knowledge_job_consumer():
        events.append("knowledge-create")
        consumer = FakeConsumer("knowledge")
        consumers[consumer.name] = consumer
        return consumer

    monkeypatch.setattr(memory_worker, "install_shutdown_signal_handlers", install_shutdown_signal_handlers)
    monkeypatch.setattr(memory_worker, "create_database_tables", create_tables)
    monkeypatch.setattr(memory_worker, "rebuild_search_token_cache", _rebuild_search_token_cache)
    monkeypatch.setattr(memory_worker, "create_memory_job_consumer", create_memory_job_consumer)
    monkeypatch.setattr(memory_worker, "create_knowledge_job_consumer", create_knowledge_job_consumer)

    task = asyncio.create_task(memory_worker.run_memory_worker())
    await asyncio.wait_for(maintenance_started.wait(), timeout=1)
    assert captured_stop_event is not None
    assert not task.done()
    captured_stop_event.set()
    await task

    assert events == [
        "tables",
        "memory-create",
        "knowledge-create",
        "memory-start",
        "knowledge-start",
        "knowledge-stop",
        "memory-stop",
    ]
    assert len(maintenance_stop_events) == 1
    assert maintenance_stop_events[0] is captured_stop_event
    assert maintenance_completed == [True]
    assert len(notification_runtimes) == 1
    runtime = notification_runtimes[0]
    subscriptions = runtime.subscriptions
    assert {frozenset(topics) for _, topics in subscriptions} == {
        frozenset((NotificationTopic.MEMORY_JOB,)),
        frozenset((NotificationTopic.KNOWLEDGE_JOB,)),
    }
    inboxes_by_topic = {topics[0]: inbox for inbox, topics in subscriptions}
    assert inboxes_by_topic[NotificationTopic.MEMORY_JOB] is not inboxes_by_topic[NotificationTopic.KNOWLEDGE_JOB]
    assert consumers["memory"].inbox is inboxes_by_topic[NotificationTopic.MEMORY_JOB]
    assert consumers["knowledge"].inbox is inboxes_by_topic[NotificationTopic.KNOWLEDGE_JOB]
    assert runtime_active_at_start == [True, True]
    assert runtime.stopped


@pytest.mark.asyncio
async def test_session_reply_worker_starts_and_stops_consumer_inside_worker_lease(
    monkeypatch,
    notification_runtimes,
):
    events = []
    consumer_started = asyncio.Event()
    captured_stop_event = None

    async def create_tables():
        events.append("tables")

    async def clear_background_tasks_on_startup():
        pass

    async def run_startup_cleanup(stop_event, *, worker_name: str, other_worker_name, cleanup):
        await cleanup()

    def install_shutdown_signal_handlers(stop_event):
        nonlocal captured_stop_event
        captured_stop_event = stop_event

    class FakeConsumer:
        def __init__(self, *, stream_publisher):
            assert stream_publisher == notification_runtimes[0].publish_stream

        def start(self, *, inbox):
            assert isinstance(inbox, NotificationInbox)
            events.append("consumer-start")
            consumer_started.set()

        async def stop(self):
            events.append("consumer-stop")

    async def run_with_lease(worker_name, stop_event, run_owned_worker):
        events.append(f"lease:{worker_name}")
        await run_owned_worker(stop_event)

    monkeypatch.setattr(session_reply_worker, "install_shutdown_signal_handlers", install_shutdown_signal_handlers)
    monkeypatch.setattr(session_reply_worker, "create_database_tables", create_tables)
    monkeypatch.setattr(session_reply_worker, "clear_background_tasks_on_startup", clear_background_tasks_on_startup)
    monkeypatch.setattr(session_reply_worker, "run_startup_cleanup", run_startup_cleanup)
    monkeypatch.setattr(session_reply_worker, "run_with_worker_lease", run_with_lease)
    monkeypatch.setattr(session_reply_worker, "SessionReplyConsumer", FakeConsumer)

    task = asyncio.create_task(session_reply_worker.run_session_reply_worker())
    await asyncio.wait_for(consumer_started.wait(), timeout=1)
    assert captured_stop_event is not None
    captured_stop_event.set()
    await asyncio.wait_for(task, timeout=1)

    assert events == [
        "tables",
        "lease:session_reply",
        "consumer-start",
        "consumer-stop",
    ]


@pytest.mark.asyncio
async def test_general_worker_runs_all_owned_workers_with_shared_stop_event(
    monkeypatch,
    notification_runtimes,
):
    create_tables_calls = 0
    signal_events = []
    lease_calls = []
    started_roles = []
    all_roles_started = asyncio.Event()
    background_ready = asyncio.Event()
    roles_entered = asyncio.Event()

    async def create_tables():
        nonlocal create_tables_calls
        create_tables_calls += 1

    def install_shutdown_signal_handlers(stop_event):
        signal_events.append(stop_event)

    def record_started_role(worker_name):
        started_roles.append(worker_name)
        if len(started_roles) == 3:
            all_roles_started.set()

    async def run_owned_background_task_worker(owned_stop_event, *, inbox, startup_ready):
        assert isinstance(inbox, NotificationInbox)
        record_started_role("background_task")
        startup_ready.set()
        background_ready.set()
        await owned_stop_event.wait()

    async def run_owned_message_platform_worker(
        owned_stop_event,
        *,
        config_inbox,
        outbox_inbox,
        scheduled_inbox,
    ):
        assert isinstance(config_inbox, NotificationInbox)
        assert isinstance(outbox_inbox, NotificationInbox)
        assert isinstance(scheduled_inbox, NotificationInbox)
        assert background_ready.is_set()
        record_started_role("message_platform")
        await owned_stop_event.wait()

    async def run_owned_session_reply_worker(
        owned_stop_event,
        *,
        inbox,
        startup_cleaned,
        stream_publisher,
    ):
        assert stream_publisher == notification_runtimes[0].publish_stream
        assert isinstance(inbox, NotificationInbox)
        assert startup_cleaned is True
        assert background_ready.is_set()
        record_started_role("session_reply")
        await owned_stop_event.wait()

    async def run_with_lease(worker_name, stop_event, run_owned_worker):
        lease_calls.append((worker_name, stop_event))
        if worker_name != "background_task":
            assert background_ready.is_set()
        if len(lease_calls) == 3:
            roles_entered.set()
        await run_owned_worker(stop_event)

    monkeypatch.setattr(general_worker, "create_database_tables", create_tables)
    monkeypatch.setattr(general_worker, "install_shutdown_signal_handlers", install_shutdown_signal_handlers)
    monkeypatch.setattr(general_worker, "run_owned_background_task_worker", run_owned_background_task_worker)
    monkeypatch.setattr(general_worker, "run_owned_message_platform_worker", run_owned_message_platform_worker)
    monkeypatch.setattr(general_worker, "run_owned_session_reply_worker", run_owned_session_reply_worker)
    monkeypatch.setattr(general_worker, "run_with_worker_lease", run_with_lease)

    task = asyncio.create_task(general_worker.run_general_worker())
    await asyncio.wait_for(all_roles_started.wait(), timeout=1)

    assert create_tables_calls == 1
    assert len(signal_events) == 1
    assert len(lease_calls) == 3
    shared_stop_event = signal_events[0]
    assert all(stop_event is shared_stop_event for _, stop_event in lease_calls)
    assert set(started_roles) == {
        "message_platform",
        "background_task",
        "session_reply",
    }
    assert {worker_name for worker_name, _ in lease_calls} == set(started_roles)
    assert roles_entered.is_set()

    shared_stop_event.set()
    await asyncio.wait_for(task, timeout=1)
    _assert_general_notification_runtime(notification_runtimes)


@pytest.mark.asyncio
async def test_general_worker_stops_other_roles_when_one_lease_returns(
    monkeypatch,
    notification_runtimes,
):
    entered_roles = []
    started_roles = []
    stopped_roles = []
    returned_roles = []
    all_roles_entered = asyncio.Event()
    all_roles_started = asyncio.Event()
    background_ready = asyncio.Event()
    signal_events = []

    async def create_tables():
        return None

    def install_shutdown_signal_handlers(stop_event):
        signal_events.append(stop_event)

    def record_started_role(worker_name):
        started_roles.append(worker_name)
        if len(started_roles) == 3:
            all_roles_started.set()

    async def run_owned_background_task_worker(owned_stop_event, *, inbox, startup_ready):
        assert isinstance(inbox, NotificationInbox)
        record_started_role("background_task")
        startup_ready.set()
        background_ready.set()
        await owned_stop_event.wait()

    async def run_owned_message_platform_worker(
        owned_stop_event,
        *,
        config_inbox,
        outbox_inbox,
        scheduled_inbox,
    ):
        assert isinstance(config_inbox, NotificationInbox)
        assert isinstance(outbox_inbox, NotificationInbox)
        assert isinstance(scheduled_inbox, NotificationInbox)
        assert background_ready.is_set()
        record_started_role("message_platform")
        await all_roles_started.wait()

    async def run_owned_session_reply_worker(
        owned_stop_event,
        *,
        inbox,
        startup_cleaned,
        stream_publisher,
    ):
        assert stream_publisher == notification_runtimes[0].publish_stream
        assert isinstance(inbox, NotificationInbox)
        assert startup_cleaned is True
        assert background_ready.is_set()
        record_started_role("session_reply")
        await owned_stop_event.wait()

    async def run_with_lease(worker_name, stop_event, run_owned_worker):
        entered_roles.append(worker_name)
        if worker_name != "background_task":
            assert background_ready.is_set()
        if len(entered_roles) == 3:
            all_roles_entered.set()
        await run_owned_worker(stop_event)
        if worker_name == "message_platform":
            returned_roles.append(worker_name)
        else:
            stopped_roles.append(worker_name)

    monkeypatch.setattr(general_worker, "create_database_tables", create_tables)
    monkeypatch.setattr(general_worker, "install_shutdown_signal_handlers", install_shutdown_signal_handlers)
    monkeypatch.setattr(general_worker, "run_owned_background_task_worker", run_owned_background_task_worker)
    monkeypatch.setattr(general_worker, "run_owned_message_platform_worker", run_owned_message_platform_worker)
    monkeypatch.setattr(general_worker, "run_owned_session_reply_worker", run_owned_session_reply_worker)
    monkeypatch.setattr(general_worker, "run_with_worker_lease", run_with_lease)

    task = asyncio.create_task(general_worker.run_general_worker())
    await asyncio.wait_for(all_roles_entered.wait(), timeout=1)
    await asyncio.wait_for(all_roles_started.wait(), timeout=1)
    await asyncio.wait_for(task, timeout=1)

    assert set(entered_roles) == {
        "message_platform",
        "background_task",
        "session_reply",
    }
    assert set(started_roles) == set(entered_roles)
    assert returned_roles == ["message_platform"]
    assert len(signal_events) == 1
    assert signal_events[0].is_set()
    assert set(stopped_roles) == {"background_task", "session_reply"}
    _assert_general_notification_runtime(notification_runtimes)


@pytest.mark.asyncio
async def test_terminal_worker_coordinator_can_restart_after_stop(monkeypatch):
    coordinator = TerminalWorkerCoordinator()
    run_count = 0

    async def run():
        nonlocal run_count
        run_count += 1
        await coordinator._stop_event.wait()

    monkeypatch.setattr(coordinator, "_run", run)

    coordinator.start()
    await coordinator.stop()
    assert coordinator._task is None

    coordinator.start()
    await coordinator.stop()
    assert coordinator._task is None
    assert run_count == 2


def test_install_shutdown_signal_handlers_falls_back_to_signal_module(monkeypatch):
    stop_event = asyncio.Event()
    shutdown_signal = object()
    registered_handlers = []

    class Loop:
        def add_signal_handler(self, received_signal, callback):
            assert received_signal is shutdown_signal
            raise NotImplementedError

        def call_soon_threadsafe(self, callback):
            callback()

    monkeypatch.setattr(signals.asyncio, "get_running_loop", lambda: Loop())
    monkeypatch.setattr(
        signals,
        "signal",
        SimpleNamespace(
            SIGINT=None,
            SIGTERM=None,
            SIGBREAK=shutdown_signal,
            signal=lambda received_signal, callback: registered_handlers.append((received_signal, callback)),
        ),
    )

    signals.install_shutdown_signal_handlers(stop_event)
    registered_handlers[0][1]()

    assert registered_handlers[0][0] is shutdown_signal
    assert stop_event.is_set()


def _patch_notification_worker(monkeypatch, server):
    config = SimpleNamespace(host="127.0.0.1", port=0, token=secrets.token_urlsafe(32))
    captured_stop_events = []

    monkeypatch.delenv(NOTIFICATION_READY_FILE_ENV, raising=False)
    monkeypatch.setattr(notification_worker, "install_shutdown_signal_handlers", captured_stop_events.append)
    monkeypatch.setattr(notification_worker, "load_notification_config", lambda: config)
    monkeypatch.setattr(notification_worker, "NotificationServer", lambda _: server)

    return captured_stop_events


@pytest.mark.asyncio
async def test_notification_worker_starts_and_stops_server_after_signal(monkeypatch, tmp_path):
    start_entered = asyncio.Event()
    allow_listen = asyncio.Event()
    stopped = asyncio.Event()
    ready_file = tmp_path / "ready"

    class FakeServer:
        async def start(self):
            start_entered.set()
            await allow_listen.wait()

        async def stop(self):
            stopped.set()

    captured_stop_events = _patch_notification_worker(monkeypatch, FakeServer())
    monkeypatch.setenv(NOTIFICATION_READY_FILE_ENV, str(ready_file))

    task = asyncio.create_task(notification_worker.run_notification_worker())
    try:
        await asyncio.wait_for(start_entered.wait(), timeout=1)
        assert not ready_file.exists()

        allow_listen.set()

        async def _wait_for_report():
            while not ready_file.exists():
                await asyncio.sleep(0.01)

        await asyncio.wait_for(_wait_for_report(), timeout=1)
        assert len(captured_stop_events) == 1
        captured_stop_events[0].set()
        await asyncio.wait_for(task, timeout=1)
    finally:
        allow_listen.set()
        if captured_stop_events:
            captured_stop_events[0].set()
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    assert stopped.is_set()
    assert ready_file.exists()


@pytest.mark.asyncio
async def test_notification_worker_stops_server_and_propagates_cancellation(monkeypatch):
    started = asyncio.Event()
    stopped = asyncio.Event()

    class FakeServer:
        async def start(self):
            started.set()

        async def stop(self):
            stopped.set()

    _patch_notification_worker(monkeypatch, FakeServer())

    task = asyncio.create_task(notification_worker.run_notification_worker())
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert stopped.is_set()


@pytest.mark.asyncio
async def test_notification_worker_stops_partially_started_server_after_start_error(monkeypatch, tmp_path):
    stopped = asyncio.Event()
    partial_resource_open = False
    start_error = OSError("notification bind failed")
    ready_file = tmp_path / "ready"

    class FakeServer:
        async def start(self):
            nonlocal partial_resource_open
            partial_resource_open = True
            raise start_error

        async def stop(self):
            nonlocal partial_resource_open
            partial_resource_open = False
            stopped.set()

    _patch_notification_worker(monkeypatch, FakeServer())
    monkeypatch.setenv(NOTIFICATION_READY_FILE_ENV, str(ready_file))

    with pytest.raises(OSError) as raised:
        await notification_worker.run_notification_worker()

    assert raised.value is start_error
    assert stopped.is_set()
    assert not partial_resource_open
    assert not ready_file.exists()
