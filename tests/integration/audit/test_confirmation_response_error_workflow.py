import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlmodel import select

from app.core.constants import (
    ERR_LLM_OUTPUT_LIMIT_REACHED,
    ERR_LLM_RESPONSE_INCOMPLETE,
    ERR_LLM_RESPONSE_REFUSED,
    ERR_LLM_UNEXPECTED_ERROR,
)
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.i18n import t
from app.core.session_reply_queue.consumer import SessionReplyConsumer
from app.core.session_reply_queue.manager import session_reply_queue_manager
from app.models.audit import AuditExecutionRecord, AuditExecutionStatus, AuditRecord, AuditRecordStatus
from app.models.message import InternalMessage, InternalResponse, Message, MessageRole, MessageType
from app.models.profile import Profile
from app.models.provider_usage import ProviderUsageDetail
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus
from app.models.user import User
from app.providers.llm.client import LLMClient
from tests.integration.audit.confirmation_workflow_support import _profile_config, _seed_pending_confirmation


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["同意", "拒绝"], ids=["approve", "reject"])
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize(
    ("reason", "error_key"),
    [
        ("length", ERR_LLM_OUTPUT_LIMIT_REACHED),
        ("content_filter", ERR_LLM_RESPONSE_REFUSED),
        ("incomplete", ERR_LLM_RESPONSE_INCOMPLETE),
    ],
)
async def test_confirmation_response_error_preserves_audit_and_usage(database_factory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, decision: str, stream: bool, reason: str, error_key: str) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        for module in (
            "app.providers.database",
            "app.core.session_reply_queue.consumer",
            "app.core.session_reply_queue.executor_audit",
            "app.core.session_reply_queue.executor_interactive",
            "app.core.session_reply_queue.executor_lifecycle",
            "app.core.session_reply_queue.executor_metadata",
            "app.core.dispatchers.dispatcher",
            "app.core.crud.channel.cursor",
            "app.core.utils.llm_request_policy",
            "app.core.provider_usage",
            "app.core.message_platforms.notifier",
            "app.core.session.notifier",
        ):
            monkeypatch.setattr(f"{module}.AsyncSessionLocal", factory)

        async with factory() as db:
            db.add(User(uid="owner", username="owner"))
            await db.commit()
        audit_id = await _seed_pending_confirmation(factory, working_directory=tmp_path, include_initial_user_message=True)
        async with factory() as db:
            profile = await db.get(Profile, 1)
            assert profile is not None
            configs = _profile_config()
            configs["channel"]["chat_channel"]["rules"].append({"channel_id": 2, "model_id": "fallback-model", "priority": 2, "weight": 1})
            profile.configs = configs
            await db.commit()

        selections = []
        requests = []
        commands = []

        async def _select_channel(_db, _config, expected_usage, **kwargs):
            assert expected_usage == "CHAT"
            excluded = kwargs.get("excluded_priorities") or set()
            selections.append(set(excluded))
            channel_id = 1
            model_id = "chat-model"
            if 1 in excluded:
                channel_id = 2
                model_id = "fallback-model"
            channel = SimpleNamespace(id=channel_id, name=f"test-{channel_id}", usage_key=f"key-{channel_id}", base_url="https://chat.invalid", get_decrypted_api_key=lambda: "test-key", http_proxy=None)
            model = {"model_id": model_id, "usage": "CHAT", "protocol": "OPENAI", "is_enabled": True, "context_window_k": 32, "max_tokens": 256}
            return channel, model, SimpleNamespace(channel_id=channel_id, model_id=model_id, priority=channel_id, weight=1)

        for module in (
            "app.core.dispatchers.dispatcher",
            "app.core.dispatchers.interactive_runtime",
            "app.core.dispatchers.interactive_generation",
            "app.core.dispatchers.memory.request",
            "app.core.utils.dispatcher.channel_call",
        ):
            monkeypatch.setattr(f"{module}.select_channel", _select_channel)

        def _response(kwargs):
            requests.append(kwargs["model_id"])
            return InternalResponse(
                message=InternalMessage(role=MessageRole.ASSISTANT, content="Partial answer", reasoning_content="Partial reasoning", refusal="Unable to provide this answer" if reason == "content_filter" else None),
                model="chat-model",
                usage={"prompt_tokens": 10, "cached_tokens": 3, "completion_tokens": 4, "total_tokens": 14},
                finish_reason=reason,
            )

        async def _generate(**kwargs):
            return _response(kwargs)

        async def _generate_stream(**kwargs):
            response = _response(kwargs)
            await kwargs["on_content"](response.message.content)
            await kwargs["on_reasoning"](response.message.reasoning_content)
            return response

        async def _process_single_tool(tool_call, *_args, **_kwargs):
            command = tool_call.arguments["command"]
            commands.append(command)
            return InternalMessage(
                role=MessageRole.TOOL,
                tool_call_id=tool_call.id,
                tool_execution_status="succeeded",
                content=json.dumps({"status": "succeeded", "stdout": f"{command}\n", "exit_code": 0}),
            )

        monkeypatch.setattr(LLMClient, "generate", _generate)
        monkeypatch.setattr(LLMClient, "generate_with_stream_callback", _generate_stream)
        monkeypatch.setattr("app.core.session_reply_queue.executor_confirmed.process_single_tool", _process_single_tool)

        async with factory() as db:
            profile = await db.get(Profile, 1)
            assert profile is not None
            _message, work, status, _events = await session_reply_queue_manager.submit_user_message(
                db,
                uid="owner",
                session_id="session-confirmation",
                profile=profile,
                message=decision,
                attachments=None,
                source="http",
                stream_requested=stream,
                actor_username="owner",
            )
            assert status == {"同意": "approved", "拒绝": "rejected"}[decision]
            assert work.id is not None
            work_id = work.id

        async with factory() as db:
            claimed = await session_reply_work_item_crud.claim_next(db, worker_id="confirmation-error", lease_seconds=300)
            assert claimed is not None and claimed.id == work_id
        consumer = SessionReplyConsumer()
        await consumer._run_claimed(work_id, "confirmation-error", claimed.attempt_count, claimed.max_attempts, "zh")

        async with factory() as db:
            work = await db.get(SessionReplyWorkItem, work_id)
            record = await db.get(AuditRecord, audit_id)
            messages = list((await db.execute(select(Message).where(Message.session_id == "session-confirmation").order_by(Message.id))).scalars().all())
            executions = list((await db.execute(select(AuditExecutionRecord).where(AuditExecutionRecord.audit_record_id == audit_id).order_by(AuditExecutionRecord.id))).scalars().all())
            usage = list((await db.execute(select(ProviderUsageDetail).where(ProviderUsageDetail.work_id == work_id))).scalars().all())

        assert work is not None and work.status == SessionReplyWorkStatus.FAILED
        assert record is not None
        errors = [message for message in messages if message.role == MessageRole.ERR]
        assert len(errors) == 1 and work.result_message_id == errors[0].id
        assert errors[0].content == t(error_key)
        assert errors[0].content != t(ERR_LLM_UNEXPECTED_ERROR)
        partials = [message for message in messages if message.role == MessageRole.ASSISTANT and message.type == MessageType.TEXT]
        assert len(partials) == 1
        expected_content = "Partial answer"
        if reason == "content_filter":
            expected_content = "Unable to provide this answer"
        assert partials[0].content == expected_content
        assert partials[0].reasoning_content == "Partial reasoning"
        assert partials[0].provider_metadata is None
        assert requests == ["chat-model"]
        assert selections and not any(selections)
        assert len(usage) == 1
        assert (usage[0].input_tokens, usage[0].cached_tokens, usage[0].output_tokens) == (10, 3, 4)

        results = {}
        for message in messages:
            if message.type != MessageType.TOOL_RESULT or message.audit_record_id != audit_id:
                continue
            internal = InternalMessage.model_validate_json(message.content or "{}")
            results[internal.tool_call_id] = json.loads(internal.content or "{}")
            if decision == "同意":
                assert internal.tool_execution_status == "succeeded"
        assert set(results) == {"original-shell-call-1", "original-shell-call-2"}
        if decision == "同意":
            assert commands == ["echo confirmed-1", "echo confirmed-2"]
            assert record.status == AuditRecordStatus.SUCCEEDED
            assert [execution.status for execution in executions] == [AuditExecutionStatus.SUCCEEDED] * 2
            for index, command in enumerate(commands, start=1):
                result = results[f"original-shell-call-{index}"]
                assert result["status"] == "succeeded"
                assert result["stdout"] == f"{command}\n" and result["exit_code"] == 0
        if decision == "拒绝":
            assert commands == [] and executions == []
            assert record.status == AuditRecordStatus.REJECTED
            assert all(result["status"] == "rejected" for result in results.values())

        await consumer._run_claimed(work_id, "confirmation-error", claimed.attempt_count, claimed.max_attempts, "zh")
        assert requests == ["chat-model"]
        assert len(commands) == len(executions)
