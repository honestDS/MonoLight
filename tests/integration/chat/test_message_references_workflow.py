"""
验证通用会话引用从持久化、队列冻结、检查点恢复到模型请求投影的完整行为。
"""

import json
from collections.abc import Generator
from datetime import datetime
from typing import Any

import pytest
from loguru import logger
from sqlmodel import select

from app.core.constants import ERR_CHAT_REQUEST_ID_CONFLICT, SESSION_REPLY_WORK_CLAIM_INFO_KEY
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.exceptions import ParameterException
from app.core.i18n import t
from app.core.session_reply_queue import executor_replies
from app.core.session_reply_queue.manager import SessionReplyQueueManager
from app.core.utils.dispatcher.checkpoint_message import CheckpointMessageSerializer
from app.core.utils.dispatcher.fetch_and_merge_new_user_messages import fetch_and_merge_new_user_messages
from app.core.utils.dispatcher.frozen_context import load_frozen_context_messages, serialize_frozen_context_messages
from app.core.utils.dispatcher.markdown_instruction import materialize_user_environment_prompts
from app.core.utils.dispatcher.save_message import save_message
from app.core.utils.message_parser import parse_db_messages_to_internal
from app.core.utils.message_references import load_message_references, serialize_message_references
from app.models.channel import ModelChannel
from app.models.message import (
    InternalMessage,
    InternalMessageReference,
    InternalQuotedMessage,
    Message,
    MessageResponse,
    MessageRole,
    MessageType,
    TextPart,
    VoiceTextPart,
)
from app.models.profile import Profile, ProfileConfig
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplyWorkItem
from app.models.user import User
from app.transformers.openai import OpenAIChatCompletionsTransformer

UID = "message-reference-user"
SESSION_ID = "message-reference-session"
PROFILE_ID = 1
MODEL_ID = "message-reference-model"
WORKER_ID = "message-reference-worker"


@pytest.fixture
def message_log_records() -> Generator[list[dict[str, Any]]]:
    """捕获当前测试会话的 Loguru 消息记录并在测试结束时移除专属 sink。"""
    records: list[dict[str, Any]] = []

    def capture(message) -> None:
        """保存目标用户和会话的最终日志记录。"""
        record = message.record
        extra = record["extra"]
        if extra.get("uid") != UID or extra.get("session_id") != SESSION_ID:
            return
        records.append(record)

    sink_id = logger.add(capture)
    try:
        yield records
    finally:
        logger.remove(sink_id)


def _profile_configs() -> dict[str, Any]:
    """构造关闭记忆与工具并启用合成聊天渠道的固定 Profile 配置。"""
    config = ProfileConfig.model_validate(
        {
            "channel": {
                "chat_channel": {
                    "rules": [{"channel_id": 1, "model_id": MODEL_ID, "priority": 1, "weight": 1}],
                }
            },
            "security": {"audit_threshold": 0},
            "tool": {"enabled_tools": []},
            "other": {"context_summary_threshold_percent": 90},
            "memory": {"enabled": False, "precheck_enabled": False},
        }
    )
    return config.model_dump(mode="json")


def _channel() -> ModelChannel:
    """构造供真实分发链路选择的 OpenAI Chat Completions 合成渠道。"""
    return ModelChannel(
        id=1,
        name="message-reference-channel",
        api_key="enc:v1:test-key",
        base_url="https://llm.invalid",
        model_ids=[
            {
                "model_id": MODEL_ID,
                "usage": "CHAT",
                "protocol": "OPENAI",
                "context_window_k": 32,
                "max_tokens": 128,
                "temperature": 0,
                "top_p": 1,
            }
        ],
    )


async def _seed_context(factory, *, with_channel: bool = False) -> Profile:
    """在隔离 SQLite 中创建固定用户、Profile、会话及可选模型渠道。"""
    profile = Profile(
        id=PROFILE_ID,
        uid=UID,
        name="message reference profile",
        configs=_profile_configs(),
    )
    rows: list[Any] = [
        User(uid=UID, username="message_reference_user"),
        profile,
        ChatSession(
            session_id=SESSION_ID,
            uid=UID,
            profile_id=PROFILE_ID,
            profile_override_id=PROFILE_ID,
            source="http",
            stream_llm_request=False,
            goal_mode=False,
            max_turns=4,
            enable_markdown=False,
        ),
    ]
    if with_channel:
        rows.append(_channel())

    async with factory() as db:
        db.add_all(rows)
        await db.commit()
    return profile


def _references(prefix: str) -> list[InternalMessageReference]:
    """构造带作者、空正文和仅标题引用的合成引用分组。"""
    return [
        InternalMessageReference(
            user_message=f"{prefix}发起引用的原文",
            quoted_messages=[
                InternalQuotedMessage(role=MessageRole.USER, content="", title=f"{prefix}空正文"),
                InternalQuotedMessage(role=MessageRole.ASSISTANT, content=None, title=f"{prefix}摘要"),
                InternalQuotedMessage(role=None, content=None, title=f"{prefix}仅摘要"),
            ],
        )
    ]


async def _submit(
    manager: SessionReplyQueueManager,
    db,
    profile: Profile,
    content: str,
    *,
    references: list[InternalMessageReference] | None = None,
    request_id: str | None = None,
    idempotent: bool = False,
) -> tuple[InternalMessage, SessionReplyWorkItem, str, list[dict[str, Any]]]:
    """通过真实队列管理器提交一条前台用户消息。"""
    return await manager.submit_user_message(
        db,
        uid=UID,
        session_id=SESSION_ID,
        profile=profile,
        message=content,
        attachments=None,
        source="http",
        stream_requested=False,
        context_summary_events_requested=False,
        request_id=request_id,
        idempotent_http_request=idempotent,
        message_references=references,
    )


def _patch_database(monkeypatch, factory) -> None:
    """将真实分发链路中的独立数据库会话指向当前隔离工厂。"""
    modules = (
        "app.core.session_reply_queue.consumer",
        "app.core.session_reply_queue.executor_lifecycle",
        "app.core.session_reply_queue.executor_interactive",
        "app.core.session_reply_queue.executor_metadata",
        "app.core.dispatchers.dispatcher",
        "app.core.crud.channel.cursor",
        "app.core.utils.llm_request_policy",
        "app.core.message_platforms.notifier",
        "app.core.session.notifier",
        "app.core.message_platforms.manager",
        "app.core.message_platforms.weixin_openclaw",
        "app.providers.database",
    )
    for module in modules:
        monkeypatch.setattr(f"{module}.AsyncSessionLocal", factory)

    def get_decrypted_api_key(_channel: ModelChannel) -> str:
        """为隔离模型调用提供合成渠道密钥。"""
        return "test-api-key"

    monkeypatch.setattr(ModelChannel, "get_decrypted_api_key", get_decrypted_api_key)


def _patch_model_http(monkeypatch) -> list[dict[str, Any]]:
    """仅替换 OpenAI 外部 HTTP 边界并返回捕获的模型请求载荷。"""
    payloads: list[dict[str, Any]] = []

    async def fake_post_json(_self, *, payload, **_kwargs) -> dict[str, Any]:
        """记录模型载荷并返回规范的简单助手文本响应。"""
        payloads.append(payload)
        return {
            "id": "message-reference-response",
            "object": "chat.completion",
            "model": MODEL_ID,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "模型回答"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    monkeypatch.setattr(OpenAIChatCompletionsTransformer, "_post_json", fake_post_json)
    return payloads


@pytest.mark.asyncio
async def test_save_message_preserves_reference_fields_and_materializes_plain_messages(database_factory) -> None:
    """验证消息保存、跨会话解析、接口响应和模型物化分别保留正文与引用字段。"""
    references = [
        InternalMessageReference(
            user_message="发起引用的原文",
            quoted_messages=[
                InternalQuotedMessage(role=MessageRole.USER, content="", title="空正文"),
                InternalQuotedMessage(role=MessageRole.ASSISTANT, content=None, title="摘要"),
                InternalQuotedMessage(role=None, content=None, title="仅摘要"),
            ],
        )
    ]
    original_content = "  原始 <xml>正文</xml>  "

    async with database_factory(foreign_keys=True, wal=True) as factory:
        await _seed_context(factory)
        async with factory() as db:
            source = InternalMessage.from_user_input(content=original_content, message_references=references)
            saved = await save_message(
                db,
                SESSION_ID,
                UID,
                MessageRole.USER,
                MessageType.TEXT,
                source,
                PROFILE_ID,
            )
            assert saved.id is not None
            assert saved.content == original_content
            assert saved.message_references is not None
            assert saved.message_references is not source.message_references
            assert saved.message_references[0] is not references[0]
            assert saved.message_references[0].quoted_messages[0] is not references[0].quoted_messages[0]

            row = await db.get(Message, saved.id)
            assert row is not None
            serialized_references = serialize_message_references(references)
            assert serialized_references is not None
            assert row.content == original_content
            assert row.message_references == serialized_references

            materialized = materialize_user_environment_prompts([saved])[0]
            assert isinstance(materialized.content, str)
            materialized_payload = json.loads(materialized.content)
            assert materialized_payload["user_message"] == original_content
            assert materialized_payload["message_references"][0]["user_message"] == "发起引用的原文"
            assert materialized_payload["message_references"][0]["quoted_messages"][1]["title"] == "摘要"
            assert materialized_payload["message_references"][0]["quoted_messages"][2]["content"] is None

            ordinary = InternalMessage.from_user_input(content="普通消息")
            ordinary_materialized = materialize_user_environment_prompts([ordinary])[0]
            assert isinstance(ordinary_materialized.content, str)
            assert json.loads(ordinary_materialized.content) == {"user_message": "普通消息"}
            assert ordinary_materialized.message_references is None

        async with factory() as db:
            restored_row = await db.get(Message, saved.id)
            assert restored_row is not None
            parsed = parse_db_messages_to_internal([restored_row])
            assert len(parsed) == 1
            assert parsed[0].content == original_content
            assert parsed[0].message_references == references

            response = MessageResponse.model_validate(restored_row)
            assert response.content == original_content
            assert response.message_references == serialized_references


@pytest.mark.asyncio
async def test_freeze_merges_reference_groups_and_executor_builds_initial_message(database_factory, monkeypatch) -> None:
    """验证真实提交、领取、冻结合并及执行器初始消息中的引用传递。"""
    first_references = _references("第一组")
    second_references = _references("第二组")
    captured: list[InternalMessage] = []

    async def capture_dispatch(_db, **kwargs: Any) -> dict[str, Any]:
        """捕获真实执行器交给最终交互分发边界的初始消息。"""
        captured.append(kwargs["initial_message"])
        return {"captured": True}

    monkeypatch.setattr(executor_replies, "_dispatch_interactive_work", capture_dispatch)

    async with database_factory(foreign_keys=True, wal=True) as factory:
        profile = await _seed_context(factory)
        manager = SessionReplyQueueManager()
        async with factory() as db:
            first_message, first_work, _, _ = await _submit(
                manager,
                db,
                profile,
                "第一条引用消息",
                references=first_references,
            )
            ordinary_message, _, _, _ = await _submit(manager, db, profile, "普通消息")
            second_message, _, _, _ = await _submit(
                manager,
                db,
                profile,
                "第二条引用消息",
                references=second_references,
            )
            assert first_message.id is not None
            assert ordinary_message.id is not None
            assert second_message.id is not None
            assert first_work.id is not None

            claimed = await session_reply_work_item_crud.claim_next(db, worker_id=WORKER_ID, lease_seconds=300)
            assert claimed is not None
            assert claimed.id == first_work.id
            merged_content, attachments, message_ids = await manager.freeze_foreground_input(
                db,
                work=claimed,
                worker_id=WORKER_ID,
            )
            assert merged_content == "第一条引用消息\n普通消息\n第二条引用消息"
            assert attachments == []
            assert message_ids == [first_message.id, ordinary_message.id, second_message.id]
            assert claimed.input_message_ids == message_ids
            frozen_references = load_message_references(claimed.execution_state["message_references"])
            assert frozen_references == first_references + second_references
            assert [item.user_message for item in frozen_references] == [
                first_references[0].user_message,
                second_references[0].user_message,
            ]

        async with factory() as db:
            frozen_work = await session_reply_work_item_crud.get(db, first_work.id)
            assert frozen_work is not None
            assert frozen_work.input_message_ids == [first_message.id, ordinary_message.id, second_message.id]
            loaded_content, loaded_attachments, loaded_ids = await manager.freeze_foreground_input(
                db,
                work=frozen_work,
                worker_id=WORKER_ID,
            )
            assert loaded_content == merged_content
            assert loaded_attachments == []
            assert loaded_ids == message_ids

            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (frozen_work.id, WORKER_ID)
            result = await executor_replies._execute_foreground(db, frozen_work, WORKER_ID)
            assert result == {"captured": True}

    assert len(captured) == 1
    assert captured[0].role == MessageRole.USER
    assert captured[0].content == "第一条引用消息\n普通消息\n第二条引用消息"
    assert captured[0].message_references == first_references + second_references


@pytest.mark.asyncio
async def test_absorb_and_checkpoint_keep_incremental_references_across_sessions(database_factory, message_log_records) -> None:
    """验证运行中吸收新增引用、工作状态及检查点和冻结上下文的跨会话恢复。"""
    first_references = _references("第一组")
    second_references = _references("第二组")
    third_references = _references("第三组")

    async with database_factory(foreign_keys=True, wal=True) as factory:
        profile = await _seed_context(factory)
        manager = SessionReplyQueueManager()
        async with factory() as db:
            first_message, first_work, _, _ = await _submit(
                manager,
                db,
                profile,
                "初始第一条",
                references=first_references,
            )
            second_message, _, _, _ = await _submit(manager, db, profile, "初始第二条", references=second_references)
            assert first_work.id is not None
            claimed = await session_reply_work_item_crud.claim_next(db, worker_id=WORKER_ID, lease_seconds=300)
            assert claimed is not None
            _, _, initial_message_ids = await manager.freeze_foreground_input(db, work=claimed, worker_id=WORKER_ID)
            assert initial_message_ids == [first_message.id, second_message.id]
            third_message, _, _, _ = await _submit(
                manager,
                db,
                profile,
                "运行中新增第三条",
                references=third_references,
            )
            assert first_message.id is not None
            assert third_message.id is not None

            batch = await manager.absorb_contiguous_foreground_messages(
                db,
                work_id=claimed.id,
                worker_id=WORKER_ID,
            )
            assert batch is not None
            assert batch.source_message_ids == (third_message.id,)
            assert len(batch.messages) == 1
            assert batch.messages[0].content == "运行中新增第三条"
            assert batch.messages[0].message_references == third_references
            all_references = first_references + second_references + third_references
            assert load_message_references(claimed.execution_state["message_references"]) == all_references
            assert claimed.input_message_ids == [first_message.id, second_message.id, third_message.id]
            expected_additional_log = t(
                "LOG_DISPATCHER_NON_STREAM_ADDITIONAL_MESSAGES",
                message=json.dumps(
                    {
                        "user_message": "运行中新增第三条",
                        "message_references": [reference.model_dump(mode="json") for reference in third_references],
                    },
                    ensure_ascii=False,
                ),
                attachments=str([]),
            )
            assert [record["message"] for record in message_log_records] == [expected_additional_log]

            empty_batch = await manager.absorb_contiguous_foreground_messages(
                db,
                work_id=claimed.id,
                worker_id=WORKER_ID,
            )
            assert empty_batch is None
            assert [record["message"] for record in message_log_records] == [expected_additional_log]

        async with factory() as db:
            restored_work = await session_reply_work_item_crud.get(db, first_work.id)
            assert restored_work is not None
            assert load_message_references(restored_work.execution_state["message_references"]) == all_references
            assert restored_work.input_message_ids == [first_message.id, second_message.id, third_message.id]

            checkpoint_messages = [
                InternalMessage.from_user_input(
                    id=first_message.id,
                    content="检查点用户消息",
                    message_references=all_references,
                ),
                InternalMessage(role=MessageRole.ASSISTANT, content="检查点助手消息"),
            ]
            serializer = CheckpointMessageSerializer()
            serialized_groups = serializer.serialize_groups((checkpoint_messages, [checkpoint_messages[0]]))
            await session_reply_work_item_crud.save_checkpoint(
                db,
                restored_work.id,
                {
                    "messages": serialized_groups[0],
                    "turn_messages": serialized_groups[1],
                    "current_turn": 1,
                },
            )
            frozen_payload = serialize_frozen_context_messages(checkpoint_messages)
            frozen_ids = await session_reply_work_item_crud.save_frozen_context(db, restored_work.id, frozen_payload)
            execution_state = dict(restored_work.execution_state)
            execution_state["frozen_context_message_ids"] = frozen_ids
            assert await session_reply_work_item_crud.update_claimed(
                db,
                work_id=restored_work.id,
                worker_id=WORKER_ID,
                values={"execution_state": execution_state},
                commit=False,
            )
            await db.commit()

        async with factory() as db:
            reloaded_work = await session_reply_work_item_crud.get(db, first_work.id)
            assert reloaded_work is not None
            restored_checkpoint = await session_reply_work_item_crud.get_checkpoint(db, reloaded_work.id)
            assert restored_checkpoint is not None
            assert load_message_references(restored_checkpoint["messages"][0]["message_references"]) == all_references
            assert load_message_references(restored_checkpoint["turn_messages"][0]["message_references"]) == all_references

            stored_frozen_context = await session_reply_work_item_crud.get_frozen_context(db, reloaded_work)
            restored_frozen_context = load_frozen_context_messages(stored_frozen_context)
            assert restored_frozen_context is not None
            assert restored_frozen_context[0].message_references == all_references


@pytest.mark.asyncio
async def test_idempotent_submission_reuses_work_and_rejects_reference_conflict(database_factory) -> None:
    """验证相同幂等请求复用消息工作且引用变化保持原记录并报告冲突。"""
    references = _references("原始")
    changed_quotes = [quote.model_copy(deep=True) for quote in references[0].quoted_messages]
    changed_quotes[0] = changed_quotes[0].model_copy(update={"content": "引用正文发生变化"})
    changed_references = [
        InternalMessageReference(
            user_message=references[0].user_message,
            quoted_messages=changed_quotes,
        )
    ]

    async with database_factory(foreign_keys=True, wal=True) as factory:
        profile = await _seed_context(factory)
        manager = SessionReplyQueueManager()
        async with factory() as db:
            first_message, first_work, _, _ = await _submit(
                manager,
                db,
                profile,
                "幂等正文",
                references=references,
                request_id="same-request",
                idempotent=True,
            )
            repeated_message, repeated_work, _, _ = await _submit(
                manager,
                db,
                profile,
                "幂等正文",
                references=references,
                request_id="same-request",
                idempotent=True,
            )
            assert repeated_message.id == first_message.id
            assert repeated_work.id == first_work.id

            with pytest.raises(ParameterException) as conflict:
                await _submit(
                    manager,
                    db,
                    profile,
                    "幂等正文",
                    references=changed_references,
                    request_id="same-request",
                    idempotent=True,
                )
            assert conflict.value.message == ERR_CHAT_REQUEST_ID_CONFLICT

            row = await db.get(Message, first_message.id)
            assert row is not None
            assert row.content == "幂等正文"
            assert row.message_references == serialize_message_references(references)
            messages = list((await db.execute(select(Message).where(Message.session_id == SESSION_ID))).scalars().all())
            works = list((await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.session_id == SESSION_ID))).scalars().all())
            assert len(messages) == 1
            assert len(works) == 1


@pytest.mark.asyncio
async def test_non_queue_fetch_merges_media_and_keeps_reference_groups(database_factory) -> None:
    """验证非队列待处理消息合并媒体正文时保留引用分组并正确标记来源。"""
    first_references = _references("文本")
    second_references = _references("媒体")

    async with database_factory(foreign_keys=True, wal=True) as factory:
        await _seed_context(factory)
        async with factory() as db:
            first_message = await save_message(
                db,
                SESSION_ID,
                UID,
                MessageRole.USER,
                MessageType.TEXT,
                InternalMessage.from_user_input(content="首条正文", message_references=first_references),
                PROFILE_ID,
                is_processed=False,
                created_at=datetime(2026, 1, 1, 0, 0, 1),
            )
            second_message = await save_message(
                db,
                SESSION_ID,
                UID,
                MessageRole.USER,
                MessageType.TEXT,
                InternalMessage.from_user_input(
                    content=[TextPart(text="当前文本"), VoiceTextPart(text="语音转写", input_source="voice")],
                    message_references=second_references,
                ),
                PROFILE_ID,
                is_processed=False,
                created_at=datetime(2026, 1, 1, 0, 0, 2),
            )
            assert first_message.id is not None
            assert second_message.id is not None

            batch = await fetch_and_merge_new_user_messages(db, SESSION_ID, UID)
            assert batch is not None
            assert batch.source_message_ids == (first_message.id, second_message.id)
            assert len(batch.messages) == 1
            combined = batch.messages[0]
            assert isinstance(combined.content, list)
            assert len(combined.content) == 3
            assert type(combined.content[0]) is TextPart
            assert combined.content[0].text == "首条正文"
            assert type(combined.content[1]) is TextPart
            assert combined.content[1].text == "当前文本"
            assert type(combined.content[2]) is VoiceTextPart
            assert combined.content[2].text == "语音转写"
            assert combined.content[2].input_source == "voice"
            assert combined.message_references == first_references + second_references
            assert [item.user_message for item in combined.message_references] == [
                first_references[0].user_message,
                second_references[0].user_message,
            ]

            rows = list((await db.execute(select(Message).where(Message.id.in_([first_message.id, second_message.id])).order_by(Message.id))).scalars().all())
            assert len(rows) == 2
            assert all(row.is_processed for row in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_references", [False, True], ids=["ordinary", "quoted"])
async def test_real_dispatch_projects_references_as_independent_model_fields(database_factory, monkeypatch, message_log_records, with_references) -> None:
    """验证真实队列到 OpenAI 转换链路将用户原文和引用投影为独立字段。"""
    references = None
    if with_references:
        references = _references("模型")
        references[0].quoted_messages.append(
            InternalQuotedMessage(
                role=MessageRole.ASSISTANT,
                content="引用原文\n第二行",
                title="独立引用标题",
            )
        )

    async with database_factory(foreign_keys=True, wal=True) as factory:
        profile = await _seed_context(factory, with_channel=True)
        _patch_database(monkeypatch, factory)
        payloads = _patch_model_http(monkeypatch)
        manager = SessionReplyQueueManager()
        async with factory() as db:
            await _submit(
                manager,
                db,
                profile,
                "模型正文",
                references=references,
            )
            claimed = await session_reply_work_item_crud.claim_next(db, worker_id=WORKER_ID, lease_seconds=300)
            assert claimed is not None
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed.id, WORKER_ID)
            response = await executor_replies._execute_foreground(db, claimed, WORKER_ID)
    assert response["choices"][0]["message"]["content"] == "模型回答"

    expected_user_message = "模型正文"
    if with_references:
        expected_user_message = json.dumps(
            {
                "user_message": "模型正文",
                "message_references": [reference.model_dump(mode="json") for reference in references],
            },
            ensure_ascii=False,
        )
    expected_user_log = t(
        "LOG_DISPATCHER_USER_MESSAGE",
        username="message_reference_user",
        message=expected_user_message,
        attachments=str(None),
    )
    assert [record["message"] for record in message_log_records].count(expected_user_log) == 1

    assert len(payloads) == 1
    model_messages = payloads[0]["messages"]
    user_messages = [message for message in model_messages if message["role"] == MessageRole.USER.value]
    assert len(user_messages) == 1
    user_message = user_messages[0]
    assert user_message["role"] == MessageRole.USER.value
    assert not any(message["role"] == MessageRole.ASSISTANT.value for message in model_messages)
    projected = json.loads(user_message["content"])
    assert projected["user_message"] == "模型正文"

    if with_references:
        quoted_messages = projected["message_references"][0]["quoted_messages"]
        assert [quote["role"] for quote in quoted_messages] == ["user", "assistant", None, "assistant"]
        assert [quote["content"] for quote in quoted_messages] == ["", None, None, "引用原文\n第二行"]
        assert [quote["content_available"] for quote in quoted_messages] == [True, False, False, True]
        assert [quote["title"] for quote in quoted_messages] == [
            "模型空正文",
            "模型摘要",
            "模型仅摘要",
            "独立引用标题",
        ]
        assert references[0].quoted_messages[-1].role == MessageRole.ASSISTANT
        assert references[0].quoted_messages[-1].content == "引用原文\n第二行"
        assert references[0].quoted_messages[-1].title == "独立引用标题"
    if not with_references:
        assert "message_references" not in projected
