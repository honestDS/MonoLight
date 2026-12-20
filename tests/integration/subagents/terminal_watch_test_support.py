from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.constants import TERMINAL_TOOL_NAME, TERMINAL_WATCH_TOOL_NAME
from app.models.background_task import BackgroundTask
from app.models.message import InternalMessage, InternalToolCall, MessageRole
from app.models.terminal_session import TerminalSession
from app.transformers.openai import OpenAIChatCompletionsTransformer, OpenAIResponsesTransformer


async def _run_shell_until_read_wait(runtime, shell_call: InternalToolCall, child_work_id: int):
    shell_message = InternalMessage(role=MessageRole.ASSISTANT, tool_calls=[shell_call])
    if shell_call.arguments["execution_mode"] == "non_interactive":
        runtime.outputs.append(shell_message)
        return await runtime.run_next(independent_only=True)

    assert shell_call.arguments["execution_mode"] == "interactive"
    runtime.outputs.append(shell_message)
    read_messages = [
        InternalMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[
                InternalToolCall(
                    id=f"call_{uuid4().hex}",
                    name=TERMINAL_TOOL_NAME,
                    arguments={"operation": "read", "terminal_session_id": "0" * 32, "read_output": False},
                )
            ],
        )
        for _ in range(2)
    ]
    for message in read_messages:
        runtime.outputs.append(message)

    async def _assert_no_child_auto_watch():
        async with runtime.factory() as db:
            tasks = (
                (
                    await db.execute(
                        select(BackgroundTask).where(
                            BackgroundTask.uid == runtime.uid,
                            BackgroundTask.session_id == runtime.session_id,
                            BackgroundTask.profile_id == runtime.profile.id,
                            BackgroundTask.tool_name == TERMINAL_WATCH_TOOL_NAME,
                        )
                    )
                )
                .scalars()
                .all()
            )
        assert not any(isinstance(task.extra, dict) and task.extra.get("auto_terminal_watch") is True and task.extra.get("origin_work_id") == child_work_id for task in tasks)

    bound_reads: set[int] = set()

    def _wrap_post_json(original_post_json):
        async def _post_json(transformer, **kwargs):
            if runtime.outputs and runtime.outputs[0] is read_messages[0]:
                await _assert_no_child_auto_watch()
            if runtime.outputs and any(runtime.outputs[0] is message for message in read_messages):
                message = runtime.outputs[0]
                async with runtime.factory() as db:
                    terminal = (
                        (
                            await db.execute(
                                select(TerminalSession).where(
                                    TerminalSession.uid == runtime.uid,
                                    TerminalSession.session_id == runtime.session_id,
                                    TerminalSession.profile_id == runtime.profile.id,
                                    TerminalSession.creator_work_id == child_work_id,
                                    TerminalSession.command == shell_call.arguments["command"],
                                )
                            )
                        )
                        .scalars()
                        .one()
                    )
                    terminal_session_id = terminal.terminal_session_id
                assert message.tool_calls is not None
                message.tool_calls[0].arguments["terminal_session_id"] = terminal_session_id
                bound_reads.add(id(message))
            return await original_post_json(transformer, **kwargs)

        return _post_json

    with pytest.MonkeyPatch.context() as monkeypatch:
        for transformer in (OpenAIChatCompletionsTransformer, OpenAIResponsesTransformer):
            monkeypatch.setattr(transformer, "_post_json", _wrap_post_json(transformer._post_json))
        result = await runtime.run_next(independent_only=True)

    assert len(bound_reads) == len(read_messages), "Both terminal status reads must be requested"
    return result
