"""验证消息引用在上下文总结、冻结压缩和 Token 预算中的业务行为。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlmodel import select

from app.core.utils.context_messages import message_token_text
from app.core.utils.context_summary import reduction as context_summary_reduction
from app.core.utils.context_summary import service as context_summary_service
from app.core.utils.context_summary import stage as context_summary_stage
from app.core.utils.context_summary.boundary import ContextSummaryTriggerMode
from app.core.utils.context_summary.selection import ContextSummaryModelSnapshot
from app.core.utils.dispatcher.frozen_context import (
    compact_frozen_context_messages,
    load_frozen_context_messages,
    serialize_frozen_context_messages,
)
from app.core.utils.dispatcher.markdown_instruction import materialize_user_environment_prompts
from app.core.utils.tokenizer import estimate_tokens
from app.models.message import (
    InternalMessage,
    InternalMessageReference,
    InternalQuotedMessage,
    Message,
    MessageRole,
    MessageType,
    StoredConversationSummary,
)
from app.models.profile import ProfileConfig
from app.models.session import ChatSession
from app.providers.llm.client import estimate_request_context_tokens
from tests.integration.context.context_summary_workflow_support import _context_summary_database as _context_summary_database


def _reference_groups(long_quote: str) -> list[InternalMessageReference]:
    """构造含空值、空串和未知作者的多组引用。"""
    return [
        InternalMessageReference(
            user_message="引用源一",
            quoted_messages=[
                InternalQuotedMessage(role=MessageRole.USER, content="第一条引用", title="第一组"),
                InternalQuotedMessage(role=None, content="", title="未知作者空串"),
            ],
        ),
        InternalMessageReference(
            user_message=None,
            quoted_messages=[InternalQuotedMessage(role=None, content=None, title="未知作者无正文")],
        ),
        InternalMessageReference(
            user_message="",
            quoted_messages=[InternalQuotedMessage(role=MessageRole.ASSISTANT, content=long_quote, title=None)],
        ),
    ]


def _reference_payload(references: list[InternalMessageReference]) -> list[dict]:
    """取得引用分组的 JSON 持久化形态。"""
    return [reference.model_dump(mode="json") for reference in references]


def _expected_reference_projection(long_quote: str) -> list[dict]:
    """返回合成三组引用的固定模型投影预期。"""
    return [
        {
            "user_message": "引用源一",
            "quoted_messages": [
                {"role": "user", "content": "第一条引用", "title": "第一组", "content_available": True},
                {"role": None, "content": "", "title": "未知作者空串", "content_available": True},
            ],
        },
        {
            "user_message": None,
            "quoted_messages": [
                {"role": None, "content": None, "title": "未知作者无正文", "content_available": False},
            ],
        },
        {
            "user_message": "",
            "quoted_messages": [
                {"role": "assistant", "content": long_quote, "title": None, "content_available": True},
            ],
        },
    ]


def _summary_model() -> ContextSummaryModelSnapshot:
    """提供不依赖部署配置的固定总结模型边界。"""
    return ContextSummaryModelSnapshot(
        channel_id=11,
        channel_name="integration-summary",
        model_id="summary-model",
        protocol="openai",
        base_url="https://summary.invalid",
        api_key="integration-test-key",
        priority=1,
        context_window_tokens=65_536,
        max_output_tokens=1024,
        temperature=0.2,
        top_p=None,
        safety_margin_tokens=0,
        input_budget_tokens=64_512,
    )


def _patch_summary_model(
    monkeypatch: pytest.MonkeyPatch,
    prompts: list[str],
    summaries: list[str],
) -> None:
    """只替换固定模型选择边界和外部模型返回，保留真实总结管线。"""
    model = _summary_model()

    async def select_model(*_args, **_kwargs):
        """返回固定的总结模型快照。"""
        return model

    async def call_model(*, model: ContextSummaryModelSnapshot, prompt: str) -> str:
        """记录总结提示并返回固定的短摘要。"""
        prompts.append(prompt)
        return summaries[min(len(prompts) - 1, len(summaries) - 1)]

    monkeypatch.setattr(context_summary_stage, "select_context_summary_model", select_model)
    monkeypatch.setattr(context_summary_reduction, "select_context_summary_model", select_model)
    monkeypatch.setattr(context_summary_stage, "call_context_summary_model", call_model)


@pytest.mark.asyncio
async def test_persisted_summary_references_survive_restart_materialization_and_budget(
    context_summary_database: async_sessionmaker[AsyncSession],
) -> None:
    long_quote = "long quoted context for token budget coverage " * 600
    references = _reference_groups(long_quote)
    covered_user_text = "当前用户原文"
    stored = StoredConversationSummary(
        conversation_summary="原摘要内容",
        user_message=covered_user_text,
        message_references=references,
        covered_user_message_id=3,
    )

    async with context_summary_database() as db:
        db.add(
            ChatSession(
                session_id="reference-restart-session",
                uid="reference-restart-user",
                context_summary=stored.model_dump_json(exclude_none=False),
                context_summary_message_id=3,
                context_summary_revision=2,
            )
        )
        db.add_all(
            [
                Message(
                    id=1,
                    session_id="reference-restart-session",
                    uid="reference-restart-user",
                    profile_id=1,
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content="早先用户原文",
                    message_references=_reference_payload(references[:1]),
                ),
                Message(
                    id=2,
                    session_id="reference-restart-session",
                    uid="reference-restart-user",
                    profile_id=1,
                    role=MessageRole.ASSISTANT,
                    type=MessageType.TEXT,
                    content="早先助手回复",
                ),
                Message(
                    id=3,
                    session_id="reference-restart-session",
                    uid="reference-restart-user",
                    profile_id=1,
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content=covered_user_text,
                    message_references=_reference_payload(references[-1:]),
                    is_processed=True,
                ),
            ]
        )
        await db.commit()

    async with context_summary_database() as db:
        loaded = await context_summary_service.get_context_summary_state(
            db,
            session_id="reference-restart-session",
            uid="reference-restart-user",
        )
        loaded_message = loaded.as_message()

    assert loaded_message is not None
    assert loaded_message.content == covered_user_text
    assert loaded_message.conversation_summary is not None
    assert loaded_message.conversation_summary.content == "原摘要内容"
    assert loaded_message.message_references is not None
    assert _reference_payload(loaded_message.message_references) == _reference_payload(references)
    assert loaded.covered_user_request is not None
    assert loaded.covered_user_request.message_references is not None
    assert _reference_payload(loaded.covered_user_request.message_references) == _reference_payload(references)

    async with context_summary_database() as db:
        restarted = await context_summary_service.get_context_summary_state(
            db,
            session_id="reference-restart-session",
            uid="reference-restart-user",
        )

    restarted_message = restarted.as_message()
    assert restarted_message is not None
    materialized = materialize_user_environment_prompts([restarted_message])[0]
    assert isinstance(materialized.content, str)
    assert json.loads(materialized.content) == {
        "user_message": covered_user_text,
        "message_references": _expected_reference_projection(long_quote),
        "conversation_summary": "原摘要内容",
    }

    without_references = restarted_message.model_copy(update={"message_references": None})
    with_reference_text = message_token_text(restarted_message)
    without_reference_text = message_token_text(without_references)
    assert long_quote in with_reference_text
    assert with_reference_text != without_reference_text
    assert estimate_tokens(with_reference_text, model_id="summary-model", protocol="openai") > estimate_tokens(
        without_reference_text,
        model_id="summary-model",
        protocol="openai",
    )
    assert estimate_request_context_tokens(
        materialize_user_environment_prompts([restarted_message]),
        [],
        model_id="summary-model",
        protocol="openai",
        channel_id=11,
    ) > estimate_request_context_tokens(
        materialize_user_environment_prompts([without_references]),
        [],
        model_id="summary-model",
        protocol="openai",
        channel_id=11,
    )


@pytest.mark.asyncio
async def test_real_summary_and_refinement_persist_all_reference_groups(
    context_summary_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    long_quote = "summary prompt quoted content " * 500
    references = _reference_groups(long_quote)
    covered_user_text = "合并后的当前用户原文"
    session_id = "reference-summary-session"
    uid = "reference-summary-user"
    assistant_history = "可压缩的历史回答 " * 600
    source_messages = [
        InternalMessage(id=1, role=MessageRole.USER, type=MessageType.TEXT, content="早先请求"),
        InternalMessage(id=2, role=MessageRole.ASSISTANT, type=MessageType.TEXT, content="早先回答"),
        InternalMessage(
            id=3,
            role=MessageRole.USER,
            type=MessageType.TEXT,
            content=covered_user_text,
            message_references=references,
        ),
        InternalMessage(id=4, role=MessageRole.ASSISTANT, type=MessageType.TEXT, content=assistant_history),
        InternalMessage(
            id=5,
            role=MessageRole.USER,
            type=MessageType.TEXT,
            content="尚未总结的新请求",
            message_references=references[-1:],
        ),
    ]

    async with context_summary_database() as db:
        db.add(ChatSession(session_id=session_id, uid=uid))
        db.add_all(
            [
                Message(id=1, session_id=session_id, uid=uid, profile_id=1, role=MessageRole.USER, type=MessageType.TEXT, content="早先请求", is_processed=True),
                Message(id=2, session_id=session_id, uid=uid, profile_id=1, role=MessageRole.ASSISTANT, type=MessageType.TEXT, content="早先回答"),
                Message(
                    id=3,
                    session_id=session_id,
                    uid=uid,
                    profile_id=1,
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content=covered_user_text,
                    message_references=_reference_payload(references),
                    is_processed=True,
                ),
                Message(id=4, session_id=session_id, uid=uid, profile_id=1, role=MessageRole.ASSISTANT, type=MessageType.TEXT, content=assistant_history),
                Message(
                    id=5,
                    session_id=session_id,
                    uid=uid,
                    profile_id=1,
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content="尚未总结的新请求",
                    message_references=_reference_payload(references[-1:]),
                    is_processed=True,
                ),
            ]
        )
        await db.commit()

    prompts: list[str] = []
    first_summary_text = "首次摘要中的历史信息 " * 60
    refined_summary_text = "简短摘要"
    _patch_summary_model(monkeypatch, prompts, [first_summary_text, refined_summary_text])
    cfg = ProfileConfig.model_validate({})
    profile = SimpleNamespace(id=1)

    async with context_summary_database() as db:
        first_state = await context_summary_service.ensure_context_summary(
            db,
            session_id=session_id,
            uid=uid,
            profile=profile,
            cfg=cfg,
            before_id=5,
            current_message="",
            context_window_k=8,
            max_tokens=512,
            reserved_tokens=0,
            tools=None,
            safety_margin_tokens=0,
            trigger_mode=ContextSummaryTriggerMode.USER_MESSAGE,
            fixed_upper_message_id=5,
            summary_source_messages=source_messages,
            model_id="summary-model",
            protocol="openai",
            channel_id=11,
            force=True,
        )

    assert first_state.message_id == 4
    first_summary = StoredConversationSummary.model_validate_json(first_state.content or "")
    assert first_summary.conversation_summary == first_summary_text
    assert first_summary.user_message == covered_user_text
    assert first_summary.covered_user_message_id == 3
    assert first_summary.message_references is not None
    assert _reference_payload(first_summary.message_references) == _reference_payload(references)

    first_prompt = json.loads(prompts[0])
    covered_chunks = [chunk for chunk in first_prompt["message_chunks"] if chunk.get("content") == covered_user_text]
    assert len(covered_chunks) == 1
    assert covered_chunks[0]["role"] == MessageRole.USER.value
    assert covered_chunks[0]["message_references"] == _expected_reference_projection(long_quote)
    assert covered_chunks[0]["content"] == covered_user_text

    async with context_summary_database() as db:
        session = (await db.execute(select(ChatSession).where(ChatSession.session_id == session_id))).scalar_one()
        persisted_first = StoredConversationSummary.model_validate_json(session.context_summary or "")
        assert persisted_first.message_references is not None
        assert _reference_payload(persisted_first.message_references) == _reference_payload(references)

    async with context_summary_database() as db:
        reloaded = await context_summary_service.get_context_summary_state(
            db,
            session_id=session_id,
            uid=uid,
        )
    reloaded_message = reloaded.as_message()
    assert reloaded_message is not None
    assert reloaded_message.message_references is not None
    assert _reference_payload(reloaded_message.message_references) == _reference_payload(references)

    async with context_summary_database() as db:
        refined_state = await context_summary_service.ensure_context_summary(
            db,
            session_id=session_id,
            uid=uid,
            profile=profile,
            cfg=cfg,
            before_id=5,
            current_message="",
            context_window_k=8,
            max_tokens=512,
            reserved_tokens=0,
            tools=None,
            safety_margin_tokens=0,
            trigger_mode=ContextSummaryTriggerMode.USER_MESSAGE,
            fixed_upper_message_id=5,
            summary_source_messages=source_messages,
            model_id="summary-model",
            protocol="openai",
            channel_id=11,
            force=True,
        )

    refined_summary = StoredConversationSummary.model_validate_json(refined_state.content or "")
    assert refined_summary.conversation_summary == refined_summary_text
    assert refined_summary.user_message == covered_user_text
    assert refined_summary.covered_user_message_id == 3
    assert refined_summary.message_references is not None
    assert _reference_payload(refined_summary.message_references) == _reference_payload(references)


@pytest.mark.asyncio
async def test_frozen_context_compaction_keeps_references_through_serialization(
    context_summary_database: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    long_quote = "frozen context quoted content " * 30
    references = _reference_groups(long_quote)
    user_text = "固定上下文中的用户请求"
    assistant_text = "compressible assistant body " * 2000
    messages = [
        InternalMessage(role=MessageRole.SYSTEM, content="稳定系统提示"),
        InternalMessage(
            id=1,
            role=MessageRole.USER,
            type=MessageType.TEXT,
            content=user_text,
            message_references=references,
        ),
        InternalMessage(id=2, role=MessageRole.ASSISTANT, type=MessageType.TEXT, content=assistant_text),
    ]
    prompts: list[str] = []
    _patch_summary_model(monkeypatch, prompts, ["固定上下文摘要"])
    cfg = ProfileConfig.model_validate({})

    async with context_summary_database() as db:
        compacted = await compact_frozen_context_messages(
            db,
            session_id="frozen-reference-session",
            uid="frozen-reference-user",
            profile=SimpleNamespace(id=1),
            cfg=cfg,
            messages=messages,
            context_window_k=4,
            max_tokens=512,
            tools=[],
            model_id="summary-model",
            protocol="openai",
            channel_id=11,
            work_id=701,
            safety_margin_tokens=0,
            force=True,
        )

    replacement = compacted[1]
    assert replacement.content == user_text
    assert replacement.conversation_summary is not None
    assert replacement.conversation_summary.content == "固定上下文摘要"
    assert replacement.message_references is not None
    assert _reference_payload(replacement.message_references) == _reference_payload(references)

    restored = load_frozen_context_messages(serialize_frozen_context_messages(compacted))
    assert restored is not None
    assert len(restored) == 1
    assert restored[0].content == user_text
    assert restored[0].conversation_summary is not None
    assert restored[0].conversation_summary.content == "固定上下文摘要"
    assert restored[0].message_references is not None
    assert _reference_payload(restored[0].message_references) == _reference_payload(references)
    assert long_quote in message_token_text(restored[0])


@pytest.mark.asyncio
async def test_summary_without_references_keeps_legacy_fields(
    context_summary_database: async_sessionmaker[AsyncSession],
) -> None:
    stored = StoredConversationSummary(
        conversation_summary="无引用的原摘要",
        user_message="无引用的用户原文",
        covered_user_message_id=1,
    )

    async with context_summary_database() as db:
        db.add(
            ChatSession(
                session_id="ordinary-summary-session",
                uid="ordinary-summary-user",
                context_summary=stored.model_dump_json(exclude_none=True),
                context_summary_message_id=1,
                context_summary_revision=1,
            )
        )
        db.add(
            Message(
                id=1,
                session_id="ordinary-summary-session",
                uid="ordinary-summary-user",
                profile_id=1,
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content="无引用的用户原文",
                is_processed=True,
            )
        )
        await db.commit()

    async with context_summary_database() as db:
        state = await context_summary_service.get_context_summary_state(
            db,
            session_id="ordinary-summary-session",
            uid="ordinary-summary-user",
        )

    message = state.as_message()
    assert message is not None
    assert message.message_references is None
    assert message.content == "无引用的用户原文"
    assert message.conversation_summary is not None
    assert message.conversation_summary.content == "无引用的原摘要"
    materialized = materialize_user_environment_prompts([message])[0]
    assert isinstance(materialized.content, str)
    assert json.loads(materialized.content) == {
        "user_message": "无引用的用户原文",
        "conversation_summary": "无引用的原摘要",
    }
