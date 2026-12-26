import json
from copy import deepcopy
from typing import Any

import pytest
from loguru import logger
from sqlalchemy import select

import app.core.dispatchers.interactive_tools as interactive_tools_module
import app.core.session_reply_queue.child_delivery as child_delivery_module
from app.core.constants import (
    AGENT_WORK_TOOL_NAME,
    END_SESSION_TOOL_NAME,
    ERR_LLM_API_RESPONSE_ERROR_WITH_STATUS,
    ERR_LLM_OUTPUT_LIMIT_REACHED,
    ERR_LLM_RESPONSE_INCOMPLETE,
    ERR_LLM_RESPONSE_REFUSED,
    GOAL_EXECUTION_PHASE_FINALIZING,
    SESSION_REPLY_WORK_CLAIM_INFO_KEY,
)
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.subagent import subagent_crud
from app.core.dispatchers import interactive_generation as interactive_generation_module
from app.core.exceptions import BaseBusinessException, LLMContextLengthException
from app.core.i18n import t
from app.core.session_reply_queue.child_delivery import (
    SUBAGENT_RESULT_NOTIFICATION_KIND,
    build_subagent_notification_key,
    deliver_child_work_results,
)
from app.core.session_reply_queue.child_recovery import reconcile_child_work
from app.core.utils.context_budget import calculate_context_summary_trigger_tokens
from app.models.channel import ModelChannel
from app.models.message import InternalMessage, InternalToolCall, Message, MessageRole, MessageType
from app.models.profile import Profile, ProfileConfig
from app.models.session import ChatSession
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.models.subagent import SubagentBoardPost, SubagentToolCall, SubagentWork
from app.transformers.openai import OpenAIChatCompletionsTransformer, OpenAIResponsesTransformer


def _provider_error(error_kind: str) -> tuple[dict[str, Any], int]:
    if error_kind == "context_length":
        return {
            "error": {
                "code": "context_length_exceeded",
                "message": "maximum context length exceeded",
            }
        }, 400
    return {
        "error": {
            "type": "server_error",
            "message": "provider unavailable",
        }
    }, 503


def _error_capture(error_kind: str):
    provider_exceptions: list[BaseBusinessException] = []
    provider_error_messages: list[str] = []

    def raise_provider_error(transformer) -> None:
        raw_error, status = _provider_error(error_kind)
        try:
            transformer._raise_provider_error(
                raw_error,
                message=ERR_LLM_API_RESPONSE_ERROR_WITH_STATUS,
                status=status,
            )
        except BaseBusinessException as exc:
            provider_exceptions.append(exc)
            provider_error_messages.append(exc.render_message())
            raise

    return raise_provider_error, provider_exceptions, provider_error_messages


async def _configure_runtime(runtime, *, include_end_session: bool = False) -> None:
    async with runtime.factory() as db:
        profile = await db.get(Profile, runtime.profile.id)
        assert profile is not None
        configs = deepcopy(profile.configs)
        enabled_tools = [*configs["tool"]["enabled_tools"], AGENT_WORK_TOOL_NAME]
        if include_end_session:
            enabled_tools.append(END_SESSION_TOOL_NAME)
        configs["tool"]["enabled_tools"] = list(dict.fromkeys(enabled_tools))
        profile.configs = configs

        session = await db.get(ChatSession, runtime.session_id)
        assert session is not None
        session.stream_llm_request = False
        await db.commit()


async def _set_session_stream(runtime, enabled: bool) -> None:
    async with runtime.factory() as db:
        session = await db.get(ChatSession, runtime.session_id)
        assert session is not None
        session.stream_llm_request = enabled
        await db.commit()


async def _add_fallback_rule(runtime, protocol: str) -> str:
    fallback_model_id = f"{runtime.chat_model_id}-fallback"
    async with runtime.factory() as db:
        channel = await db.get(ModelChannel, 1)
        assert channel is not None
        primary_entry = next(entry for entry in channel.model_ids or [] if entry.get("model_id") == runtime.chat_model_id and entry.get("usage") == "CHAT")
        channel.model_ids = [
            *channel.model_ids,
            {**primary_entry, "model_id": fallback_model_id, "protocol": protocol},
        ]

        profile = await db.get(Profile, runtime.profile.id)
        assert profile is not None
        configs = deepcopy(profile.configs)
        configs["channel"]["subagent_channel"]["rules"].append(
            {
                "channel_id": 1,
                "model_id": fallback_model_id,
                "priority": 2,
                "weight": 1,
            }
        )
        profile.configs = configs
        await db.commit()
    return fallback_model_id


async def _context_final_trigger(runtime) -> int:
    async with runtime.factory() as db:
        profile = await db.get(Profile, runtime.profile.id)
        channel = await db.get(ModelChannel, 1)
        assert profile is not None and channel is not None
        cfg = ProfileConfig.model_validate(profile.configs)
        model_entry = next(entry for entry in channel.model_ids or [] if entry.get("model_id") == runtime.chat_model_id and entry.get("usage") == "CHAT")
        return calculate_context_summary_trigger_tokens(
            context_window_k=model_entry["context_window_k"],
            max_tokens=model_entry["max_tokens"],
            threshold_percent=cfg.other.context_summary_threshold_percent,
        )


async def _submit_parent(runtime) -> int:
    create_call = InternalToolCall(
        id="provider-failure-create-call",
        name=AGENT_WORK_TOOL_NAME,
        arguments={
            "operation": "create",
            "name": "provider failure child",
            "message": "Complete the isolated task and return the verified result.",
        },
    )
    runtime.outputs.append(InternalMessage(role=MessageRole.ASSISTANT, tool_calls=[create_call]))
    accepted = await runtime.client.post(
        "/api/v1/chat/completions",
        json={
            "session_id": runtime.session_id,
            "request_id": "subagent-provider-failure-parent-request",
            "message": "Create the child task and continue the parent task.",
        },
    )
    assert accepted.status_code == 200
    accepted_data = accepted.json()["data"]
    assert accepted_data["submission_status"] == "accepted"
    return accepted_data["work_id"]


async def _start_parent(runtime) -> tuple[int, int, tuple[Any, Any]]:
    parent_work_id = await _submit_parent(runtime)

    parent_done = await runtime.run_next(independent_only=False)
    assert parent_done is not None
    assert parent_done.id == parent_work_id
    assert parent_done.status == SessionReplyWorkStatus.WAITING_EXTERNAL_WORK

    async with runtime.factory() as db:
        parent = await db.get(SessionReplyWorkItem, parent_work_id)
        assert parent is not None
        child = (
            (
                await db.execute(
                    select(SessionReplyWorkItem).where(
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.AGENT_WORK,
                        SessionReplyWorkItem.source_type == SessionReplySourceType.PARENT_WORK,
                        SessionReplyWorkItem.source_id == str(parent_work_id),
                    )
                )
            )
            .scalars()
            .one()
        )
        assert child.id is not None
        assert child.status == SessionReplyWorkStatus.READY_FOR_LLM
        calls = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().all()
        assert len(calls) == 1
        assert calls[0].delivered is False
        assert calls[0].child_work_id == child.id
        session = await db.get(ChatSession, runtime.session_id)
        assert session is not None
        return parent_work_id, child.id, (session.context_summary, session.context_summary_message_id)


async def _load_parent_call_state(runtime, parent_work_id: int) -> dict[str, Any]:
    async with runtime.factory() as db:
        call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
        receipt_content = None
        if call.tool_result_message_id is not None:
            receipt = await db.get(Message, call.tool_result_message_id)
            assert receipt is not None
            receipt_content = receipt.content
        return {
            "child_work_id": call.child_work_id,
            "subagent_id": call.subagent_id,
            "tool_call_id": call.tool_call_id,
            "arguments": deepcopy(call.arguments),
            "receipt_id": call.tool_result_message_id,
            "receipt_content": receipt_content,
        }


async def _capture_failed_parent(runtime, parent_work_id: int) -> dict[str, Any]:
    async with runtime.factory() as db:
        parent = await db.get(SessionReplyWorkItem, parent_work_id)
        assert parent is not None
        assert parent.status == SessionReplyWorkStatus.FAILED
        assert parent.result_message_id is not None
        error_message = await db.get(Message, parent.result_message_id)
        assert error_message is not None
        assert error_message.role == MessageRole.ERR
        assert error_message.type == MessageType.TEXT
        return {
            "error": parent.error,
            "error_message_id": parent.result_message_id,
            "error_message_content": error_message.content,
            "attempt_count": parent.attempt_count,
        }


async def _fail_parent_with_context_error(runtime, monkeypatch: pytest.MonkeyPatch, parent_work_id: int, before_failure: Any = None) -> dict[str, Any]:
    transformer_cls = OpenAIResponsesTransformer
    raise_provider_error, provider_exceptions, provider_error_messages = _error_capture("context_length")

    async def fail_parent_post_json(transformer, **kwargs):
        if before_failure is not None:
            await before_failure()
        runtime.provider_payloads.append(kwargs["payload"])
        raise_provider_error(transformer)

    with monkeypatch.context() as parent_patch:
        parent_patch.setattr(transformer_cls, "_post_json", fail_parent_post_json)
        parent_done = await runtime.run_next(independent_only=False)

    assert parent_done is not None
    assert parent_done.id == parent_work_id
    assert parent_done.status == SessionReplyWorkStatus.FAILED
    assert len(provider_exceptions) == 1
    assert len(provider_error_messages) == 1
    assert isinstance(provider_exceptions[0], LLMContextLengthException)
    return await _capture_failed_parent(runtime, parent_work_id)


async def _deliver_progress_and_wake_parent(runtime, parent_work_id: int, child_work_id: int) -> None:
    async with runtime.factory() as db:
        call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
        await subagent_crud.create_board_post(
            db,
            uid=runtime.uid,
            session_id=runtime.session_id,
            profile_id=runtime.profile.id,
            subagent_id=call.subagent_id,
            child_work_id=child_work_id,
            stage="progress",
            content="child progress before final result",
        )
        await db.commit()

    async with runtime.factory() as db:
        await deliver_child_work_results(db, child_work_id=child_work_id)
        parent = await db.get(SessionReplyWorkItem, parent_work_id)
        assert parent is not None
        assert parent.status == SessionReplyWorkStatus.READY_FOR_LLM
        state = parent.execution_state if isinstance(parent.execution_state, dict) else {}
        assert state.get("subagent_board_review_pending") is True


async def _assert_call_not_delivered(runtime, parent_work_id: int) -> None:
    async with runtime.factory() as db:
        call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
        assert call.delivered is False


async def _result_notification_payloads(runtime) -> list[dict[str, Any]]:
    async with runtime.factory() as db:
        rows = (
            (
                await db.execute(
                    select(Message)
                    .where(
                        Message.session_id == runtime.session_id,
                        Message.uid == runtime.uid,
                        Message.profile_id == runtime.profile.id,
                        Message.type == MessageType.SUBAGENT_RESULT,
                    )
                    .order_by(Message.id)
                )
            )
            .scalars()
            .all()
        )
        result_payloads: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(row.content or "{}")
            if payload.get("type") == "external_work_resume":
                result_payloads.append(payload)
        return result_payloads


async def _assert_reconcile_is_idempotent(runtime) -> None:
    async with runtime.factory() as db:
        await reconcile_child_work(db)
    first_payloads = await _result_notification_payloads(runtime)
    assert len(first_payloads) == 1

    async with runtime.factory() as db:
        await reconcile_child_work(db)
    assert await _result_notification_payloads(runtime) == first_payloads


async def _assert_failed_parent_child_delivery(
    runtime,
    *,
    parent_work_id: int,
    child_work_id: int,
    call_state: dict[str, Any],
    failure_state: dict[str, Any],
    child_content: str,
) -> None:
    expected_result = {
        "subagent_id": call_state["subagent_id"],
        "work_id": child_work_id,
        "status": "succeeded",
        "content": child_content,
    }
    async with runtime.factory() as db:
        parent = await db.get(SessionReplyWorkItem, parent_work_id)
        assert parent is not None
        assert parent.status == SessionReplyWorkStatus.FAILED
        assert parent.error == failure_state["error"]
        assert parent.result_message_id == failure_state["error_message_id"]
        error_message = await db.get(Message, failure_state["error_message_id"])
        assert error_message is not None
        assert error_message.content == failure_state["error_message_content"]

        call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
        assert call.delivered is True
        assert call.tool_result_message_id == call_state["receipt_id"]
        if call_state["receipt_id"] is not None:
            receipt = await db.get(Message, call_state["receipt_id"])
            assert receipt is not None
            assert receipt.content == call_state["receipt_content"]

        round_row = await db.get(SubagentWork, child_work_id)
        assert round_row is not None
        assert isinstance(round_row.result, dict)
        assert round_row.result["completed"] is True
        assert round_row.result["status"] == "succeeded"
        assert round_row.result["result"]["content"] == child_content

        state = parent.execution_state if isinstance(parent.execution_state, dict) else {}
        for field in ("child_work_waits", "child_work_receipts"):
            assert not any(slot.get("child_work_id") == child_work_id for slot in state.get(field, []))
        assert str(child_work_id) not in state.get("subagent_board_cursors", {})
        assert child_work_id not in state.get("subagent_board_cursors", {})
        assert parent.attempt_count == failure_state["attempt_count"]

        result_payloads = await _result_notification_payloads(runtime)
        assert len(result_payloads) == 1
        result_payload = result_payloads[0]
        assert result_payload["tool_call"]["id"] == call_state["tool_call_id"]
        assert result_payload["tool_call"]["arguments"] == call_state["arguments"]
        assert result_payload["results"] == [expected_result]

        released = await session_reply_work_item_crud.release_completed_checkpoints(db, work_ids=[parent_work_id])
        assert released >= 1
        await db.commit()

    subagent_response = await runtime.client.get(
        f"/api/v1/chat/sessions/subagents/{call_state['subagent_id']}",
        params={"session_id": runtime.session_id, "work_id": child_work_id},
    )
    assert subagent_response.status_code == 200
    detail = subagent_response.json()["data"]
    assert detail["subagent_id"] == call_state["subagent_id"]
    assert detail["work_id"] == child_work_id
    assert detail["status"] == "succeeded"
    assert detail["completed"] is True
    assert detail["result_text"] == child_content


async def _assert_failed_child_delivery(runtime, parent_work_id: int, child_work_id: int, expected_error: str) -> None:
    async with runtime.factory() as db:
        child = await db.get(SessionReplyWorkItem, child_work_id)
        assert child is not None
        assert child.status == SessionReplyWorkStatus.FAILED
        assert child.error == expected_error

        child_messages = (await db.execute(select(Message).where(Message.work_id == child_work_id).order_by(Message.id))).scalars().all()
        error_messages = [message for message in child_messages if message.role == MessageRole.ERR and message.type == MessageType.TEXT]
        assert len(error_messages) == 1
        assert error_messages[0].content == expected_error
        assert child.result_message_id == error_messages[0].id
        assert not [message for message in child_messages if message.role == MessageRole.ASSISTANT and message.type == MessageType.TEXT]

        round_row = await db.get(SubagentWork, child_work_id)
        assert round_row is not None
        assert isinstance(round_row.result, dict)
        assert round_row.result["completed"] is True
        assert round_row.result["status"] == "failed"
        assert round_row.result["error"] == expected_error

        failed_posts = (
            (
                await db.execute(
                    select(SubagentBoardPost).where(
                        SubagentBoardPost.child_work_id == child_work_id,
                        SubagentBoardPost.stage == "failed",
                    )
                )
            )
            .scalars()
            .all()
        )
        assert len(failed_posts) == 1
        assert failed_posts[0].content == expected_error

        call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
        assert call.delivered is True
        assert call.tool_result_message_id is not None
        tool_result = await db.get(Message, call.tool_result_message_id)
        assert tool_result is not None
        assert tool_result.role == MessageRole.TOOL
        assert tool_result.type == MessageType.TOOL_RESULT
        tool_result_message = InternalMessage.model_validate_json(tool_result.content or "{}")
        assert tool_result_message.tool_execution_status == "succeeded"
        tool_result_payload = json.loads(tool_result_message.content or "{}")
        assert tool_result_payload == {
            "subagent_id": call.subagent_id,
            "work_id": child_work_id,
            "status": "queued",
        }

        parent = await db.get(SessionReplyWorkItem, parent_work_id)
        assert parent is not None

        notification_rows = (
            (
                await db.execute(
                    select(Message).where(
                        Message.session_id == runtime.session_id,
                        Message.uid == runtime.uid,
                        Message.profile_id == runtime.profile.id,
                        Message.type == MessageType.SUBAGENT_RESULT,
                        Message.dedupe_key
                        == build_subagent_notification_key(
                            parent,
                            SUBAGENT_RESULT_NOTIFICATION_KIND,
                            f"{call.subagent_id}:{call.tool_call_id}",
                        ),
                    )
                )
            )
            .scalars()
            .all()
        )
        assert len(notification_rows) == 1
        notification_payload = json.loads(notification_rows[0].content or "{}")
        assert notification_payload["results"] == [
            {
                "subagent_id": call.subagent_id,
                "work_id": child_work_id,
                "status": "failed",
                "reason": expected_error,
            }
        ]

        assert parent.status == SessionReplyWorkStatus.READY_FOR_LLM

    assert await runtime.run_next(independent_only=True) is None


async def _context_snapshot(runtime) -> tuple[Any, Any]:
    async with runtime.factory() as db:
        session = await db.get(ChatSession, runtime.session_id)
        assert session is not None
        return session.context_summary, session.context_summary_message_id


async def _resume_parent(runtime, parent_work_id: int, expected_error: str) -> None:
    resume_start = len(runtime.provider_payloads)
    parent_content = "parent completed after receiving the child failure"
    runtime.outputs.append(InternalMessage(role=MessageRole.ASSISTANT, content=parent_content))
    parent_done = await runtime.run_next(independent_only=False)
    assert parent_done is not None
    assert parent_done.id == parent_work_id
    assert parent_done.status == SessionReplyWorkStatus.SUCCEEDED

    resume_payloads = runtime.provider_payloads[resume_start:]
    assert len(resume_payloads) == 1
    assert expected_error in json.dumps(resume_payloads, ensure_ascii=False)

    reply_response = await runtime.client.get(f"/api/v1/chat/reply-works/{parent_work_id}")
    assert reply_response.status_code == 200
    reply_data = reply_response.json()["data"]
    assert reply_data["status"] == SessionReplyWorkStatus.SUCCEEDED.value
    assert reply_data["response"]["choices"][0]["message"]["content"] == parent_content

    history_response = await runtime.client.get(
        "/api/v1/chat/sessions/history",
        params={"session_id": runtime.session_id, "size": 100},
    )
    assert history_response.status_code == 200
    assert expected_error not in json.dumps(history_response.json()["data"], ensure_ascii=False)


@pytest.mark.parametrize("protocol", ["OPENAI", "OPENAI_RESPONSES"], ids=["openai", "openai-responses"])
@pytest.mark.parametrize("phase", ["execution", "context_final"], ids=["execution", "context-final"])
@pytest.mark.parametrize("error_kind", ["provider", "context_length"], ids=["provider", "context-length"])
@pytest.mark.parametrize("upstream_stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.asyncio
async def test_subagent_provider_failure_is_delivered_as_failed_work(
    image_chat_runtime,
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    phase: str,
    error_kind: str,
    upstream_stream: bool,
) -> None:
    async with image_chat_runtime(protocol, goal_mode=False) as runtime:
        await _configure_runtime(runtime)
        parent_work_id, child_work_id, context_before = await _start_parent(runtime)
        fallback_model_id = await _add_fallback_rule(runtime, protocol)
        await _set_session_stream(runtime, upstream_stream)

        transformer_cls = OpenAIChatCompletionsTransformer if protocol == "OPENAI" else OpenAIResponsesTransformer
        raise_provider_error, provider_exceptions, provider_error_messages = _error_capture(error_kind)
        child_payload_start = len(runtime.provider_payloads)

        async def fail_post_json(transformer, **kwargs):
            runtime.provider_payloads.append(kwargs["payload"])
            raise_provider_error(transformer)

        async def fail_stream_json(transformer, **kwargs):
            runtime.provider_payloads.append(kwargs["payload"])
            raise_provider_error(transformer)
            if False:
                yield {}

        context_trigger = await _context_final_trigger(runtime)

        def child_context_estimate(*_args, **_kwargs) -> int:
            return context_trigger if phase == "context_final" else 0

        with monkeypatch.context() as child_patch:
            child_patch.setattr(interactive_generation_module, "estimate_request_context_tokens", child_context_estimate)
            if upstream_stream:
                child_patch.setattr(transformer_cls, "_stream_sse_json", fail_stream_json)
            else:
                child_patch.setattr(transformer_cls, "_post_json", fail_post_json)
            child_done = await runtime.run_next(independent_only=True)

        assert child_done is not None
        assert child_done.id == child_work_id
        assert child_done.status == SessionReplyWorkStatus.FAILED
        expected_requests = 1 if phase == "context_final" else 2
        child_payloads = runtime.provider_payloads[child_payload_start:]
        assert len(child_payloads) == expected_requests
        assert [payload["model"] for payload in child_payloads] == ([runtime.chat_model_id] if expected_requests == 1 else [runtime.chat_model_id, fallback_model_id])
        assert len(provider_exceptions) == expected_requests
        assert len(provider_error_messages) == expected_requests
        assert len(set(provider_error_messages)) == 1
        if error_kind == "context_length":
            assert all(isinstance(exc, LLMContextLengthException) for exc in provider_exceptions)
        expected_error = provider_error_messages[-1]

        await _assert_failed_child_delivery(runtime, parent_work_id, child_work_id, expected_error)
        assert await _context_snapshot(runtime) == context_before
        async with runtime.factory() as db:
            checkpoint = await session_reply_work_item_crud.get_checkpoint(db, child_work_id)
            assert isinstance(checkpoint, dict)
            if phase == "context_final":
                assert checkpoint["execution_phase"] == GOAL_EXECUTION_PHASE_FINALIZING
                assert checkpoint.get("subagent_context_exhausted") is True
            else:
                assert checkpoint.get("subagent_context_exhausted") is not True

        await _set_session_stream(runtime, False)
        await _resume_parent(runtime, parent_work_id, expected_error)
        assert await _context_snapshot(runtime) == context_before


@pytest.mark.parametrize(
    "child_finishes_before_failure",
    [False, True],
    ids=["child-finishes-after-parent-failure", "child-finishes-before-parent-failure"],
)
@pytest.mark.asyncio
async def test_failed_parent_delivers_complete_child_result_without_restarting(
    image_chat_runtime,
    monkeypatch: pytest.MonkeyPatch,
    child_finishes_before_failure: bool,
) -> None:
    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        await _configure_runtime(runtime)
        parent_work_id, child_work_id, _context_before = await _start_parent(runtime)
        call_state = await _load_parent_call_state(runtime, parent_work_id)
        assert call_state["child_work_id"] == child_work_id
        assert call_state["receipt_id"] is not None
        await _deliver_progress_and_wake_parent(runtime, parent_work_id, child_work_id)

        child_content = "complete child result after the parent failure"
        runtime.outputs.append(InternalMessage(role=MessageRole.ASSISTANT, content=child_content))
        transformer_cls = OpenAIResponsesTransformer
        fixture_post_json = transformer_cls._post_json
        child_finished = False

        async def finish_child_before_failure():
            nonlocal child_finished
            with monkeypatch.context() as child_patch:
                child_patch.setattr(transformer_cls, "_post_json", fixture_post_json)
                child_done = await runtime.run_next(independent_only=True)
            assert child_done is not None
            assert child_done.id == child_work_id
            assert child_done.status == SessionReplyWorkStatus.SUCCEEDED
            await _assert_call_not_delivered(runtime, parent_work_id)
            child_finished = True

        before_failure = None
        if child_finishes_before_failure:
            before_failure = finish_child_before_failure
        failure_state = await _fail_parent_with_context_error(runtime, monkeypatch, parent_work_id, before_failure)

        if not child_finished:
            async with runtime.factory() as db:
                call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
                round_row = await db.get(SubagentWork, child_work_id)
                assert call.delivered is False
                assert round_row is not None
                assert round_row.result is None
                pending_parent_ids = await subagent_crud.list_pending_parent_ids(db, after_id=0, limit=100)
                assert parent_work_id not in pending_parent_ids
            child_done = await runtime.run_next(independent_only=True)
            assert child_done is not None
            assert child_done.id == child_work_id
            assert child_done.status == SessionReplyWorkStatus.SUCCEEDED

        await _assert_reconcile_is_idempotent(runtime)
        await _assert_failed_parent_child_delivery(
            runtime,
            parent_work_id=parent_work_id,
            child_work_id=child_work_id,
            call_state=call_state,
            failure_state=failure_state,
            child_content=child_content,
        )


@pytest.mark.asyncio
async def test_failed_parent_before_queued_receipt_keeps_call_recoverable(image_chat_runtime, monkeypatch: pytest.MonkeyPatch) -> None:
    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        await _configure_runtime(runtime)
        parent_work_id = await _submit_parent(runtime)
        original_save_tool_response = interactive_tools_module.save_tool_response

        async def fail_queued_receipt(db, session_id, uid, profile_id, tool_result, messages, turn_messages, *args, **kwargs):
            payload = json.loads(tool_result.content or "{}")
            claim_info = db.info.get(SESSION_REPLY_WORK_CLAIM_INFO_KEY)
            parent_claim_id = claim_info[0] if isinstance(claim_info, tuple) and len(claim_info) == 2 else None
            child_claim_id = payload.get("work_id")
            subagent_claim_id = payload.get("subagent_id")
            matched_call = (
                (
                    await db.execute(
                        select(SubagentToolCall).where(
                            SubagentToolCall.parent_work_id == parent_claim_id,
                            SubagentToolCall.child_work_id == child_claim_id,
                            SubagentToolCall.subagent_id == subagent_claim_id,
                        )
                    )
                )
                .scalars()
                .first()
            )
            should_fail = (
                isinstance(parent_claim_id, int)
                and not isinstance(parent_claim_id, bool)
                and parent_claim_id > 0
                and payload.get("status") == "queued"
                and isinstance(child_claim_id, int)
                and not isinstance(child_claim_id, bool)
                and child_claim_id > 0
                and isinstance(subagent_claim_id, str)
                and bool(subagent_claim_id)
                and matched_call is not None
            )
            if should_fail:
                raise LLMContextLengthException(provider_message="queued child receipt context length exceeded")
            return await original_save_tool_response(db, session_id, uid, profile_id, tool_result, messages, turn_messages, *args, **kwargs)

        with monkeypatch.context() as parent_patch:
            parent_patch.setattr(interactive_tools_module, "save_tool_response", fail_queued_receipt)
            parent_done = await runtime.run_next(independent_only=False)

        assert parent_done is not None
        assert parent_done.id == parent_work_id
        assert parent_done.status == SessionReplyWorkStatus.FAILED
        call_state = await _load_parent_call_state(runtime, parent_work_id)
        assert call_state["receipt_id"] is None
        failure_state = await _capture_failed_parent(runtime, parent_work_id)

        async with runtime.factory() as db:
            call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
            assert call.delivered is False
            assert call.tool_result_message_id is None
            tool_result_rows = (
                (
                    await db.execute(
                        select(Message).where(
                            Message.session_id == runtime.session_id,
                            Message.uid == runtime.uid,
                            Message.profile_id == runtime.profile.id,
                            Message.role == MessageRole.TOOL,
                            Message.type == MessageType.TOOL_RESULT,
                        )
                    )
                )
                .scalars()
                .all()
            )
            queued_results = []
            call_results = []
            for row in tool_result_rows:
                stored_tool_result = InternalMessage.model_validate_json(row.content or "{}")
                payload = json.loads(stored_tool_result.content or "{}")
                if payload.get("status") == "queued":
                    queued_results.append(row)
                if stored_tool_result.tool_call_id == call.tool_call_id:
                    call_results.append((stored_tool_result, payload))
            assert queued_results == []
            if call_results:
                assert len(call_results) == 1
                stored_tool_result, payload = call_results[0]
                assert stored_tool_result.tool_execution_status == "execution_unknown"
                assert payload["status"] == "execution_unknown"

        child_content = "complete child result after the missing queued receipt"
        runtime.outputs.append(InternalMessage(role=MessageRole.ASSISTANT, content=child_content))
        child_done = await runtime.run_next(independent_only=True)
        assert child_done is not None
        assert child_done.id == call_state["child_work_id"]
        assert child_done.status == SessionReplyWorkStatus.SUCCEEDED

        await _assert_failed_parent_child_delivery(
            runtime,
            parent_work_id=parent_work_id,
            child_work_id=call_state["child_work_id"],
            call_state=call_state,
            failure_state=failure_state,
            child_content=child_content,
        )


@pytest.mark.asyncio
async def test_failed_parent_result_notification_rolls_back_and_reconciles(image_chat_runtime, monkeypatch: pytest.MonkeyPatch) -> None:
    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        await _configure_runtime(runtime)
        parent_work_id, child_work_id, _context_before = await _start_parent(runtime)
        call_state = await _load_parent_call_state(runtime, parent_work_id)
        await _deliver_progress_and_wake_parent(runtime, parent_work_id, child_work_id)

        failure_state = await _fail_parent_with_context_error(runtime, monkeypatch, parent_work_id)

        async with runtime.factory() as db:
            call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
            round_row = await db.get(SubagentWork, child_work_id)
            assert call.delivered is False
            assert round_row is not None
            assert round_row.result is None
            pending_parent_ids = await subagent_crud.list_pending_parent_ids(db, after_id=0, limit=100)
            assert parent_work_id not in pending_parent_ids

        child_content = "complete child result after notification rollback"
        runtime.outputs.append(InternalMessage(role=MessageRole.ASSISTANT, content=child_content))
        original_save_message = child_delivery_module.save_message

        async def save_result_then_fail(db, session_id, uid, role, msg_type, content, profile_id, *args, **kwargs):
            raw_content = getattr(content, "content", None)
            payload: dict[str, Any] = {}
            if msg_type == MessageType.SUBAGENT_RESULT and isinstance(raw_content, str):
                payload = json.loads(raw_content or "{}")
            parent = await db.get(SessionReplyWorkItem, parent_work_id)
            should_fail = msg_type == MessageType.SUBAGENT_RESULT and payload.get("type") == "external_work_resume" and parent is not None and parent.status == SessionReplyWorkStatus.FAILED
            if should_fail:
                await original_save_message(db, session_id, uid, role, msg_type, content, profile_id, *args, **kwargs)
                raise RuntimeError("result notification write failure")
            return await original_save_message(db, session_id, uid, role, msg_type, content, profile_id, *args, **kwargs)

        with monkeypatch.context() as result_patch:
            result_patch.setattr(child_delivery_module, "save_message", save_result_then_fail)
            child_done = await runtime.run_next(independent_only=True)

        assert child_done is not None
        assert child_done.id == child_work_id
        assert child_done.status == SessionReplyWorkStatus.SUCCEEDED
        async with runtime.factory() as db:
            call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
            round_row = await db.get(SubagentWork, child_work_id)
            parent = await db.get(SessionReplyWorkItem, parent_work_id)
            assert call.delivered is False
            assert round_row is not None
            assert isinstance(round_row.result, dict)
            assert parent is not None
            assert parent.status == SessionReplyWorkStatus.FAILED
        assert await _result_notification_payloads(runtime) == []

        await _assert_reconcile_is_idempotent(runtime)

        await _assert_failed_parent_child_delivery(
            runtime,
            parent_work_id=parent_work_id,
            child_work_id=child_work_id,
            call_state=call_state,
            failure_state=failure_state,
            child_content=child_content,
        )


@pytest.mark.asyncio
async def test_failed_parent_is_persisted_before_child_result_notification_failure(image_chat_runtime, monkeypatch: pytest.MonkeyPatch) -> None:
    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        await _configure_runtime(runtime)
        parent_work_id, child_work_id, _context_before = await _start_parent(runtime)
        call_state = await _load_parent_call_state(runtime, parent_work_id)
        await _deliver_progress_and_wake_parent(runtime, parent_work_id, child_work_id)

        child_content = "complete child result while the parent is failing"
        runtime.outputs.append(InternalMessage(role=MessageRole.ASSISTANT, content=child_content))
        transformer_cls = OpenAIResponsesTransformer
        fixture_post_json = transformer_cls._post_json
        child_finished = False

        async def finish_child_before_failure():
            nonlocal child_finished
            with monkeypatch.context() as child_patch:
                child_patch.setattr(transformer_cls, "_post_json", fixture_post_json)
                child_done = await runtime.run_next(independent_only=True)
            assert child_done is not None
            assert child_done.id == child_work_id
            assert child_done.status == SessionReplyWorkStatus.SUCCEEDED
            await _assert_call_not_delivered(runtime, parent_work_id)
            child_finished = True

        original_save_message = child_delivery_module.save_message

        async def save_result_then_fail(db, session_id, uid, role, msg_type, content, profile_id, *args, **kwargs):
            raw_content = getattr(content, "content", None)
            payload = json.loads(raw_content or "{}") if msg_type == MessageType.SUBAGENT_RESULT and isinstance(raw_content, str) else {}
            should_fail = msg_type == MessageType.SUBAGENT_RESULT and payload.get("type") == "external_work_resume"
            if should_fail:
                await original_save_message(db, session_id, uid, role, msg_type, content, profile_id, *args, **kwargs)
                raise RuntimeError("ready child result notification write failure")
            return await original_save_message(db, session_id, uid, role, msg_type, content, profile_id, *args, **kwargs)

        with monkeypatch.context() as result_patch:
            result_patch.setattr(child_delivery_module, "save_message", save_result_then_fail)
            with pytest.raises(RuntimeError, match="ready child result notification write failure"):
                await _fail_parent_with_context_error(runtime, monkeypatch, parent_work_id, finish_child_before_failure)

        assert child_finished is True
        async with runtime.factory() as db:
            parent = await db.get(SessionReplyWorkItem, parent_work_id)
            assert parent is not None
            assert parent.status == SessionReplyWorkStatus.FAILED
            assert parent.locked_by is None
            assert parent.lock_until is None
            call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
            assert call.delivered is False
            assert call.tool_result_message_id == call_state["receipt_id"]
            assert await _result_notification_payloads(runtime) == []
            assert parent.result_message_id is not None
            error_message = await db.get(Message, parent.result_message_id)
            assert error_message is not None
            assert error_message.role == MessageRole.ERR
            assert error_message.type == MessageType.TEXT

        failure_state = await _capture_failed_parent(runtime, parent_work_id)
        async with runtime.factory() as db:
            recovered_count, terminal_claims = await session_reply_work_item_crud.recover_expired(db)
            assert recovered_count == 0
            assert terminal_claims == []

        await _assert_reconcile_is_idempotent(runtime)
        await _assert_failed_parent_child_delivery(
            runtime,
            parent_work_id=parent_work_id,
            child_work_id=child_work_id,
            call_state=call_state,
            failure_state=failure_state,
            child_content=child_content,
        )


@pytest.mark.parametrize("protocol", ["OPENAI", "OPENAI_RESPONSES"], ids=["openai", "openai-responses"])
@pytest.mark.parametrize("phase", ["execution", "context_final"], ids=["execution", "context-final"])
@pytest.mark.parametrize(
    "error_key,openai_finish_reason,responses_reason",
    [
        (ERR_LLM_OUTPUT_LIMIT_REACHED, "length", "max_output_tokens"),
        (ERR_LLM_RESPONSE_REFUSED, "content_filter", "content_filter"),
        (ERR_LLM_RESPONSE_INCOMPLETE, "incomplete", "unrecognized_reason"),
    ],
    ids=["length", "content-filter", "incomplete"],
)
@pytest.mark.parametrize("upstream_stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.asyncio
async def test_subagent_incomplete_provider_responses_are_delivered_as_failed_work(
    image_chat_runtime,
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    phase: str,
    error_key: str,
    openai_finish_reason: str,
    responses_reason: str,
    upstream_stream: bool,
) -> None:
    async with image_chat_runtime(protocol, goal_mode=False) as runtime:
        await _configure_runtime(runtime)
        parent_work_id, child_work_id, context_before = await _start_parent(runtime)
        fallback_model_id = await _add_fallback_rule(runtime, protocol)
        await _set_session_stream(runtime, upstream_stream)

        transformer_cls = OpenAIChatCompletionsTransformer if protocol == "OPENAI" else OpenAIResponsesTransformer
        expected_error = t(error_key)
        usage = {"prompt_tokens": 12, "completion_tokens": 0, "total_tokens": 12}
        raw_response = {
            "id": "chatcmpl-subagent-provider-incomplete",
            "object": "chat.completion",
            "model": runtime.chat_model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": None},
                    "finish_reason": openai_finish_reason,
                }
            ],
            "usage": usage,
        }
        terminal_event = {
            "id": "chatcmpl-subagent-provider-incomplete",
            "object": "chat.completion.chunk",
            "model": runtime.chat_model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": openai_finish_reason}],
            "usage": usage,
        }
        if protocol == "OPENAI_RESPONSES":
            usage = {"input_tokens": 12, "output_tokens": 0, "total_tokens": 12}
            raw_response = {
                "id": "resp-subagent-provider-incomplete",
                "object": "response",
                "status": "incomplete",
                "output": [],
                "incomplete_details": {"reason": responses_reason},
                "usage": usage,
            }
            terminal_event = {"type": "response.incomplete", "response": raw_response}

        child_payload_start = len(runtime.provider_payloads)

        async def fake_post_json(transformer, **kwargs):
            runtime.provider_payloads.append(kwargs["payload"])
            return raw_response

        async def fake_stream_sse_json(transformer, **kwargs):
            runtime.provider_payloads.append(kwargs["payload"])
            normalized, _has_payload = kwargs["normalize_event"](terminal_event)
            if normalized is not None:
                yield normalized

        context_trigger = await _context_final_trigger(runtime)

        def child_context_estimate(*_args, **_kwargs) -> int:
            if phase == "context_final":
                return context_trigger
            return 0

        error_records: list[dict[str, Any]] = []

        def collect_consumer_error(message) -> None:
            error_records.append(message.record)

        def is_child_consumer_error(record) -> bool:
            extra = record["extra"]
            return extra.get("name") == "app.core.session_reply_queue.consumer" and extra.get("uid") == runtime.uid and extra.get("work_id") == child_work_id

        transformer_method = "_stream_sse_json"
        fake_request = fake_stream_sse_json
        if not upstream_stream:
            transformer_method = "_post_json"
            fake_request = fake_post_json

        sink_id = logger.add(collect_consumer_error, level="ERROR", filter=is_child_consumer_error)
        try:
            with monkeypatch.context() as child_patch:
                child_patch.setattr(interactive_generation_module, "estimate_request_context_tokens", child_context_estimate)
                child_patch.setattr(transformer_cls, transformer_method, fake_request)
                child_done = await runtime.run_next(independent_only=True)
        finally:
            logger.remove(sink_id)

        assert child_done is not None
        assert child_done.id == child_work_id
        assert child_done.status == SessionReplyWorkStatus.FAILED
        child_payloads = runtime.provider_payloads[child_payload_start:]
        assert len(child_payloads) == 1
        assert child_payloads[0]["model"] == runtime.chat_model_id
        assert fallback_model_id not in json.dumps(child_payloads, ensure_ascii=False)

        await _assert_failed_child_delivery(runtime, parent_work_id, child_work_id, expected_error)
        assert await _context_snapshot(runtime) == context_before

        assert child_done.subagent_id is not None
        subagent_response = await runtime.client.get(
            f"/api/v1/chat/sessions/subagents/{child_done.subagent_id}",
            params={"session_id": runtime.session_id, "work_id": child_work_id},
        )
        assert subagent_response.status_code == 200
        subagent_data = subagent_response.json()["data"]
        assert subagent_data["status"] == "failed"
        assert subagent_data["reason"] == expected_error

        expected_subagent_name = "provider failure child"
        assert len(error_records) == 1
        error_record = error_records[0]
        assert expected_error in error_record["message"]
        assert error_record["extra"]["agent_role"] == "subagent"
        assert error_record["extra"]["subagent_name"] == expected_subagent_name
        assert error_record["extra"]["work_id"] == child_work_id
        assert error_record["extra"]["uid"] == runtime.uid

        await _set_session_stream(runtime, False)
        await _resume_parent(runtime, parent_work_id, expected_error)
        assert await _context_snapshot(runtime) == context_before


@pytest.mark.asyncio
async def test_query_result_reports_failed_subagent_with_successful_tool_execution(image_chat_runtime, monkeypatch: pytest.MonkeyPatch) -> None:
    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        await _configure_runtime(runtime)
        parent_work_id, child_work_id, _ = await _start_parent(runtime)
        raise_provider_error, provider_exceptions, provider_error_messages = _error_capture("provider")

        async def fail_post_json(transformer, **kwargs):
            runtime.provider_payloads.append(kwargs["payload"])
            raise_provider_error(transformer)

        with monkeypatch.context() as child_patch:
            child_patch.setattr(OpenAIResponsesTransformer, "_post_json", fail_post_json)
            child_done = await runtime.run_next(independent_only=True)

        assert child_done is not None and child_done.id == child_work_id and child_done.status == SessionReplyWorkStatus.FAILED
        assert len(provider_exceptions) == len(provider_error_messages) == 1
        expected_error = provider_error_messages[0]
        await _assert_failed_child_delivery(runtime, parent_work_id, child_work_id, expected_error)

        async with runtime.factory() as db:
            child = await db.get(SessionReplyWorkItem, child_work_id)
            parent = await db.get(SessionReplyWorkItem, parent_work_id)
            assert child is not None and child.subagent_id is not None and parent is not None
            subagent_id, parent_message_id = child.subagent_id, int(parent.source_id)

        query_call = InternalToolCall(id="query-failed-child", name=AGENT_WORK_TOOL_NAME, arguments={"operation": "query_result", "subagent_id": subagent_id, "work_id": child_work_id})
        runtime.outputs.extend([InternalMessage(role=MessageRole.ASSISTANT, tool_calls=[query_call]), InternalMessage(role=MessageRole.ASSISTANT, content="parent completed after querying the failed child")])
        parent_done = await runtime.run_next(independent_only=False)
        assert parent_done is not None and parent_done.id == parent_work_id and parent_done.status == SessionReplyWorkStatus.SUCCEEDED

        async with runtime.factory() as db:
            messages = (
                (
                    await db.execute(
                        select(Message)
                        .where(
                            Message.session_id == runtime.session_id,
                            Message.uid == runtime.uid,
                            Message.profile_id == runtime.profile.id,
                            Message.id >= parent_message_id,
                            Message.work_id.is_(None),
                            Message.role.in_((MessageRole.ASSISTANT, MessageRole.TOOL)),
                            Message.type.in_((MessageType.TOOL_CALL, MessageType.TOOL_RESULT)),
                        )
                        .order_by(Message.id)
                    )
                )
                .scalars()
                .all()
            )
            persisted_query_call = None
            query_result_message = None
            for row in messages:
                if row.role == MessageRole.ASSISTANT and row.type == MessageType.TOOL_CALL:
                    assistant_message = InternalMessage.model_validate_json(row.content or "{}")
                    for call in assistant_message.tool_calls or []:
                        if call.name == query_call.name and call.arguments == query_call.arguments:
                            persisted_query_call = call
                elif row.role == MessageRole.TOOL and row.type == MessageType.TOOL_RESULT:
                    tool_result_message = InternalMessage.model_validate_json(row.content or "{}")
                    if persisted_query_call is not None and tool_result_message.tool_call_id == persisted_query_call.id:
                        query_result_message = tool_result_message

            assert persisted_query_call is not None
            assert query_result_message is not None
            assert query_result_message.tool_execution_status == "succeeded"
            assert json.loads(query_result_message.content or "{}") == {
                "subagent_id": subagent_id,
                "work_id": child_work_id,
                "status": "failed",
                "reason": expected_error,
            }


@pytest.mark.asyncio
async def test_subagent_end_session_skip_reply_is_delivered_as_compact_success(image_chat_runtime) -> None:
    async with image_chat_runtime("OPENAI_RESPONSES", goal_mode=False) as runtime:
        await _configure_runtime(runtime, include_end_session=True)
        parent_work_id, child_work_id, _ = await _start_parent(runtime)

        runtime.outputs.append(
            InternalMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=[
                    InternalToolCall(
                        id="child-end-session-skip-reply",
                        name=END_SESSION_TOOL_NAME,
                        arguments={"skip_reply": True},
                    )
                ],
            )
        )
        child_done = await runtime.run_next(independent_only=True)
        assert child_done is not None
        assert child_done.id == child_work_id
        assert child_done.status == SessionReplyWorkStatus.SUCCEEDED

        async with runtime.factory() as db:
            child = await db.get(SessionReplyWorkItem, child_work_id)
            assert child is not None
            assert child.result_message_id is None
            child_reports = (
                (
                    await db.execute(
                        select(Message).where(
                            Message.work_id == child_work_id,
                            Message.role == MessageRole.ASSISTANT,
                            Message.type == MessageType.TEXT,
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert child_reports == []

            round_row = await db.get(SubagentWork, child_work_id)
            assert round_row is not None
            assert isinstance(round_row.result, dict)
            assert round_row.result["completed"] is True
            assert round_row.result["status"] == "succeeded"
            assert round_row.result["result"]["skip_reply"] is True

            board_posts = (
                (
                    await db.execute(
                        select(SubagentBoardPost).where(
                            SubagentBoardPost.child_work_id == child_work_id,
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(board_posts) == 1
            assert board_posts[0].stage == "ended_without_reply"
            assert board_posts[0].content == ""

            call = (await db.execute(select(SubagentToolCall).where(SubagentToolCall.parent_work_id == parent_work_id))).scalars().one()
            assert call.delivered is True
            assert call.tool_result_message_id is not None
            tool_result = await db.get(Message, call.tool_result_message_id)
            assert tool_result is not None
            tool_result_message = InternalMessage.model_validate_json(tool_result.content or "{}")
            assert tool_result_message.tool_execution_status == "succeeded"
            assert json.loads(tool_result_message.content or "{}") == {
                "subagent_id": call.subagent_id,
                "work_id": child_work_id,
                "status": "queued",
            }

            parent = await db.get(SessionReplyWorkItem, parent_work_id)
            assert parent is not None

            notification_rows = (
                (
                    await db.execute(
                        select(Message).where(
                            Message.session_id == runtime.session_id,
                            Message.uid == runtime.uid,
                            Message.profile_id == runtime.profile.id,
                            Message.type == MessageType.SUBAGENT_RESULT,
                            Message.dedupe_key
                            == build_subagent_notification_key(
                                parent,
                                SUBAGENT_RESULT_NOTIFICATION_KIND,
                                f"{call.subagent_id}:{call.tool_call_id}",
                            ),
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(notification_rows) == 1
            notification_payload = json.loads(notification_rows[0].content or "{}")
            assert notification_payload["results"] == [
                {
                    "subagent_id": call.subagent_id,
                    "work_id": child_work_id,
                    "status": "ended_without_reply",
                }
            ]

            assert parent.status == SessionReplyWorkStatus.READY_FOR_LLM

        parent_content = "parent continued after the child ended without a reply"
        runtime.outputs.append(InternalMessage(role=MessageRole.ASSISTANT, content=parent_content))
        parent_done = await runtime.run_next(independent_only=False)
        assert parent_done is not None
        assert parent_done.id == parent_work_id
        assert parent_done.status == SessionReplyWorkStatus.SUCCEEDED


@pytest.mark.parametrize("protocol", ["OPENAI", "OPENAI_RESPONSES"], ids=["openai", "openai-responses"])
@pytest.mark.asyncio
async def test_subagent_end_session_final_provider_failure_is_delivered_without_fallback(
    image_chat_runtime,
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
) -> None:
    async with image_chat_runtime(protocol, goal_mode=False) as runtime:
        await _configure_runtime(runtime, include_end_session=True)
        parent_work_id, child_work_id, context_before = await _start_parent(runtime)
        fallback_model_id = await _add_fallback_rule(runtime, protocol)
        await _set_session_stream(runtime, False)

        runtime.outputs.append(
            InternalMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=[InternalToolCall(id="child-end-session", name=END_SESSION_TOOL_NAME, arguments={})],
            )
        )
        transformer_cls = OpenAIChatCompletionsTransformer if protocol == "OPENAI" else OpenAIResponsesTransformer
        fixture_post_json = transformer_cls._post_json
        raise_provider_error, provider_exceptions, provider_error_messages = _error_capture("provider")
        child_payload_start = len(runtime.provider_payloads)
        end_session_requests = 0

        async def fail_after_end_session(transformer, **kwargs):
            nonlocal end_session_requests
            end_session_requests += 1
            if end_session_requests == 1:
                return await fixture_post_json(transformer, **kwargs)
            runtime.provider_payloads.append(kwargs["payload"])
            raise_provider_error(transformer)

        with monkeypatch.context() as child_patch:
            child_patch.setattr(transformer_cls, "_post_json", fail_after_end_session)
            child_done = await runtime.run_next(independent_only=True)

        assert child_done is not None
        assert child_done.id == child_work_id
        assert child_done.status == SessionReplyWorkStatus.FAILED
        child_payloads = runtime.provider_payloads[child_payload_start:]
        assert end_session_requests == 2
        assert len(child_payloads) == 2
        assert [payload["model"] for payload in child_payloads] == [runtime.chat_model_id, runtime.chat_model_id]
        assert fallback_model_id not in json.dumps(child_payloads, ensure_ascii=False)
        assert len(provider_exceptions) == 1
        assert len(provider_error_messages) == 1
        expected_error = provider_error_messages[0]

        await _assert_failed_child_delivery(runtime, parent_work_id, child_work_id, expected_error)
        assert await _context_snapshot(runtime) == context_before
        await _set_session_stream(runtime, False)
        await _resume_parent(runtime, parent_work_id, expected_error)
        assert await _context_snapshot(runtime) == context_before
