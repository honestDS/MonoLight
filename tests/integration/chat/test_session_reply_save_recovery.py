import json

import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import select

import app.core.dispatchers.interactive_runtime as interactive_runtime_module
import app.core.dispatchers.interactive_tools as interactive_tools_module
import app.core.utils.dispatcher.helpers as dispatcher_helpers_module
from app.core.constants import FILE_TOOL_NAME
from app.core.notifications.protocol import Notification
from app.core.session_reply_queue.executor import execute_session_reply_work
from app.models.message import (
    InternalMessage,
    InternalResponse,
    InternalToolCall,
    Message,
    MessageRole,
    MessageType,
)
from app.models.profile import Profile, ProfileConfig
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus
from app.providers.llm.client import LLMClient
from tests.integration.chat.test_chat_output_limit_workflow import (
    MODEL_ID,
    SESSION_ID,
    UID,
    WORKER_ID,
    _patch_database,
    _seed_work,
)

FINAL_CONTENT = "The note was read and the response was saved."
FINAL_REASONING = "I verified the note before answering."
TOOL_REASONING = "I am inspecting the note."


@pytest.mark.asyncio
async def test_final_reply_save_failure_recovers_without_repeating_tool_execution(database_factory, monkeypatch, tmp_path) -> None:
    note_path = (tmp_path / "note.txt").resolve()
    note_path.write_text("recovery note\n", encoding="utf-8")

    async with database_factory(foreign_keys=True, wal=True) as factory:
        _patch_database(monkeypatch, factory)
        monkeypatch.setattr(dispatcher_helpers_module, "AsyncSessionLocal", factory)

        work_id = await _seed_work(factory, source="ws", stream=True, goal_mode=False)
        async with factory() as db:
            profile = await db.get(Profile, 1)
            assert profile is not None
            profile_config = ProfileConfig.model_validate(profile.configs)
            profile_config.tool.enabled_tools = [FILE_TOOL_NAME]
            profile_config.tool.allowed_operation_dirs = [str(tmp_path.resolve())]
            profile.configs = profile_config.model_dump(mode="json")
            await db.commit()

        generation_calls: list[dict] = []

        async def generate_with_stream_callback(**kwargs) -> InternalResponse:
            generation_calls.append(kwargs)
            if len(generation_calls) == 1:
                await kwargs["on_reasoning"](TOOL_REASONING)
                return InternalResponse(
                    message=InternalMessage(
                        role=MessageRole.ASSISTANT,
                        reasoning_content=TOOL_REASONING,
                        tool_calls=[
                            InternalToolCall(
                                id="recovery-read",
                                name=FILE_TOOL_NAME,
                                arguments={"operation": "read", "path": str(note_path)},
                            )
                        ],
                    ),
                    model=MODEL_ID,
                    finish_reason="tool_calls",
                )
            if len(generation_calls) == 2:
                await kwargs["on_reasoning"](FINAL_REASONING)
                await kwargs["on_content"](FINAL_CONTENT)
                return InternalResponse(
                    message=InternalMessage(
                        role=MessageRole.ASSISTANT,
                        content=FINAL_CONTENT,
                        reasoning_content=FINAL_REASONING,
                    ),
                    model=MODEL_ID,
                    finish_reason="stop",
                )
            raise AssertionError("unexpected additional LLM generation")

        monkeypatch.setattr(
            LLMClient,
            "generate_with_stream_callback",
            staticmethod(generate_with_stream_callback),
        )

        tool_execution_ids: list[str] = []
        original_execute_isolated_tool_call = interactive_tools_module._execute_isolated_tool_call

        async def record_isolated_tool_call(context, tool_call):
            tool_execution_ids.append(tool_call.id)
            return await original_execute_isolated_tool_call(context, tool_call)

        monkeypatch.setattr(interactive_tools_module, "_execute_isolated_tool_call", record_isolated_tool_call)

        original_save_assistant_message = interactive_runtime_module.save_assistant_message
        final_save_failure_injected = False

        async def save_assistant_message_with_one_failure(
            db,
            session_id,
            uid,
            profile_id,
            ai_msg,
            dedupe_key=None,
            created_at=None,
        ):
            nonlocal final_save_failure_injected
            if not ai_msg.tool_calls and ai_msg.content == FINAL_CONTENT and not final_save_failure_injected:
                final_save_failure_injected = True
                raise SQLAlchemyError("injected final save failure")
            return await original_save_assistant_message(
                db,
                session_id,
                uid,
                profile_id,
                ai_msg,
                dedupe_key=dedupe_key,
                created_at=created_at,
            )

        monkeypatch.setattr(interactive_runtime_module, "save_assistant_message", save_assistant_message_with_one_failure)

        realtime_events: list[dict] = []

        def capture(notification: Notification) -> bool:
            event = notification.data.get("event")
            assert isinstance(event, dict)
            realtime_events.append(dict(event))
            return True

        await execute_session_reply_work(work_id, WORKER_ID, stream_publisher=capture)

        async with factory() as db:
            work = await db.get(SessionReplyWorkItem, work_id)
            assert work is not None
            messages = list((await db.execute(select(Message).where(Message.session_id == SESSION_ID, Message.uid == UID).order_by(Message.id))).scalars().all())
            stream_rows = list((await db.execute(select(SessionReplyStreamEvent).where(SessionReplyStreamEvent.work_id == work_id).order_by(SessionReplyStreamEvent.sequence_no))).scalars().all())

        assert final_save_failure_injected is True
        assert len(generation_calls) == 2
        assert tool_execution_ids == ["recovery-read"]
        assert work.status == SessionReplyWorkStatus.SUCCEEDED

        final_messages = [message for message in messages if message.role == MessageRole.ASSISTANT and message.type == MessageType.TEXT]
        assert len(final_messages) == 1
        final_message = final_messages[0]
        assert final_message.content == FINAL_CONTENT
        assert final_message.content
        assert final_message.reasoning_content == FINAL_REASONING
        assert work.result_message_id == final_message.id

        tool_results = [message for message in messages if message.role == MessageRole.TOOL and message.type == MessageType.TOOL_RESULT]
        assert len(tool_results) == 1
        tool_result = InternalMessage.model_validate_json(tool_results[0].content or "{}")
        assert tool_result.tool_call_id == "recovery-read"
        tool_result_payload = json.loads(tool_result.content or "{}")
        assert tool_result_payload["status"] == "success"
        assert tool_result_payload["operation"] == "read"
        assert tool_result_payload["path"] == str(note_path)
        assert tool_result_payload["content"] == "1: recovery note"

        retractions = [event for event in realtime_events if event.get("type") == "fragments_retracted" and event.get("reason") == "persistence_failed"]
        assert len(retractions) == 1
        failed_response_id = retractions[0]["response_id"]
        final_turn_ends = [event for event in realtime_events if event.get("type") == "turn_end" and event.get("response_id") == failed_response_id]
        response_saved = [event for event in realtime_events if event.get("type") == "response_saved" and event.get("response_id") == failed_response_id]
        assert len(final_turn_ends) == 1
        assert len(response_saved) == 1
        assert final_turn_ends[0]["message_id"] == final_message.id
        assert response_saved[0]["message_id"] == final_message.id
        assert realtime_events.index(retractions[0]) < realtime_events.index(final_turn_ends[0]) < realtime_events.index(response_saved[0])
        assert not any(event.get("type") == "error" for event in realtime_events)

        persisted_events = [row.event for row in stream_rows]
        assert any(event.get("type") == "fragments_retracted" and event.get("response_id") == failed_response_id and event.get("reason") == "persistence_failed" for event in persisted_events)
        assert any(event.get("type") == "response_saved" and event.get("response_id") == failed_response_id and event.get("message_id") == final_message.id for event in persisted_events)
