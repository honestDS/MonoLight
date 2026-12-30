import json
from datetime import datetime
from hashlib import sha256

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import SPARSE_SEARCH_TOKENIZER_VERSION
from app.core.crud.retrieval import search_token_crud
from app.core.crud.session.message import message_crud
from app.core.memory import chat_history as chat_history_module
from app.core.retrieval import token_cache
from app.models.message import Message, MessageContentFormat, MessageRole, MessageType
from app.models.retrieval import ChatHistorySearchToken

_MISSING = object()


def _message(
    message_id: int,
    *,
    uid: str = "user-1",
    session_id: str = "session-1",
    role: MessageRole = MessageRole.USER,
    message_type: MessageType = MessageType.TEXT,
    content_format: MessageContentFormat = MessageContentFormat.TEXT,
    content: str | None | object = _MISSING,
    created_at: datetime | None = None,
) -> Message:
    message = Message(
        id=message_id,
        uid=uid,
        session_id=session_id,
        profile_id=1,
        role=role,
        type=message_type,
        content_format=content_format,
        content=f"message-{message_id}" if content is _MISSING else content,
        is_processed=True,
    )
    if created_at is not None:
        message.created_at = created_at
    return message


async def _commit(db_session: AsyncSession, *messages: Message) -> None:
    db_session.add_all(messages)
    await db_session.commit()


def _recall_signature(result: chat_history_module.ChatHistoryRecallResult) -> tuple[tuple[object, ...], ...]:
    return tuple(
        (
            item.message_id,
            item.content,
            item.role,
            item.sparse_rank,
            item.sparse_score,
            item.session_id,
            item.created_at,
        )
        for item in result.items
    )


@pytest.mark.asyncio
async def test_chat_history_recall_isolated_by_uid(db_session: AsyncSession):
    await _commit(
        db_session,
        _message(1, uid="user-1", content="shared needle"),
        _message(2, uid="user-2", content="shared needle"),
    )

    result = await chat_history_module.chat_history_recall_service.recall(db_session, "user-1", "needle", top_k=10)

    assert [item.message_id for item in result.items] == [1]


@pytest.mark.asyncio
async def test_chat_history_recall_only_reads_text_user_and_assistant_messages(db_session: AsyncSession):
    await _commit(
        db_session,
        _message(1, role=MessageRole.USER, content="needle user"),
        _message(2, role=MessageRole.ASSISTANT, content="needle assistant"),
        _message(3, role=MessageRole.TOOL, message_type=MessageType.TOOL_RESULT, content="needle tool"),
        _message(4, role=MessageRole.SYSTEM, message_type=MessageType.GUIDANCE, content="needle guidance"),
        _message(5, role=MessageRole.USER, message_type=MessageType.BACKGROUND_TASK_RESULT, content="needle background"),
        _message(6, role=MessageRole.USER, message_type=MessageType.SCHEDULED_TASK_TRIGGER, content="needle scheduled"),
        _message(7, role=MessageRole.SYSTEM, content="needle system"),
        _message(8, role=MessageRole.TOOL, content="needle tool role"),
        _message(9, role=MessageRole.USER, content=""),
        _message(10, role=MessageRole.USER, content="   "),
    )

    result = await chat_history_module.chat_history_recall_service.recall(db_session, "user-1", "needle", top_k=20)

    assert {item.message_id for item in result.items} == {1, 2}


@pytest.mark.asyncio
async def test_chat_history_recall_excludes_current_message_with_before_message_id(db_session: AsyncSession):
    await _commit(
        db_session,
        _message(1, content="old needle"),
        _message(2, content="current needle"),
        _message(3, content="future needle"),
    )

    result = await chat_history_module.chat_history_recall_service.recall(
        db_session,
        "user-1",
        "needle",
        top_k=10,
        before_message_id=2,
    )

    assert [item.message_id for item in result.items] == [1]


@pytest.mark.asyncio
async def test_chat_history_recall_spans_sessions_for_one_uid(db_session: AsyncSession):
    first_created_at = datetime(2026, 8, 4, 12, 31, 0)
    second_created_at = datetime(2026, 8, 4, 12, 32, 0)
    await _commit(
        db_session,
        _message(
            1,
            session_id="session-1",
            created_at=first_created_at,
            content="cross session needle",
        ),
        _message(
            2,
            session_id="session-2",
            role=MessageRole.ASSISTANT,
            created_at=second_created_at,
            content="cross session needle",
        ),
    )

    result = await chat_history_module.chat_history_recall_service.recall(db_session, "user-1", "needle", top_k=10)

    assert {item.message_id for item in result.items} == {1, 2}
    items_by_message_id = {item.message_id: item for item in result.items}
    assert items_by_message_id[1].session_id == "session-1"
    assert items_by_message_id[1].created_at == first_created_at
    assert items_by_message_id[2].session_id == "session-2"
    assert items_by_message_id[2].created_at == second_created_at


@pytest.mark.asyncio
async def test_chat_history_recall_parses_plain_and_multimodal_text(db_session: AsyncSession):
    multimodal_content = json.dumps(
        [
            {"type": "text", "text": "visual needle"},
            {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}},
            {"type": "text", "text": "caption"},
        ],
        ensure_ascii=False,
    )
    await _commit(
        db_session,
        _message(1, content="plain needle"),
        _message(2, content=multimodal_content, content_format=MessageContentFormat.PARTS),
    )

    result = await chat_history_module.chat_history_recall_service.recall(db_session, "user-1", "visual caption", top_k=10)

    assert [item.content for item in result.items] == ["visual needle\n[图片]\ncaption"]
    assert result.items[0].role == MessageRole.USER.value


@pytest.mark.asyncio
async def test_chat_history_recall_strips_assistant_files_without_mutating_persisted_messages(db_session: AsyncSession):
    query = "needle"
    download_token = "download-token-1"
    download_url = f"/api/v1/download-sent?token={download_token}"
    file_metadata = {
        "id": download_token,
        "name": "result.txt",
        "mime_type": "text/plain",
        "size": 12,
        "download_url": download_url,
        "previewable": False,
    }
    assistant_files_content = json.dumps(
        {"type": "assistant_files", "text": "assistant needle body", "files": [file_metadata]},
        ensure_ascii=False,
    )
    user_json_content = json.dumps(
        {"type": "assistant_files", "text": "user needle body", "files": [file_metadata]},
        ensure_ascii=False,
    )
    business_json_content = json.dumps(
        {"type": "business_result", "text": "assistant needle business body"},
        ensure_ascii=False,
    )
    assistant_message = _message(1, role=MessageRole.ASSISTANT, content=assistant_files_content)
    user_message = _message(2, role=MessageRole.USER, content=user_json_content)
    business_message = _message(3, role=MessageRole.ASSISTANT, content=business_json_content)
    assistant_message.attachments = ["/tmp/assistant-source.txt"]
    user_message.attachments = ["/tmp/user-source.txt"]
    business_message.attachments = ["/tmp/business-source.txt"]
    messages = (assistant_message, user_message, business_message)
    expected_contents = {
        1: "assistant needle body\n/tmp/assistant-source.txt",
        2: user_json_content + "\n/tmp/user-source.txt",
        3: business_json_content + "\n/tmp/business-source.txt",
    }
    original_db_values = {message.id: (message.content, message.attachments) for message in messages}

    assert all(query in content for content in expected_contents.values())
    await _commit(db_session, *messages)

    result = await chat_history_module.chat_history_recall_service.recall(db_session, "user-1", query, top_k=10)

    items_by_message_id = {item.message_id: item for item in result.items}
    assert set(items_by_message_id) == set(expected_contents)
    for message_id, expected_content in expected_contents.items():
        item = items_by_message_id[message_id]
        assert item.content == expected_content

    assert download_token not in items_by_message_id[1].content
    assert download_url not in items_by_message_id[1].content

    for message in messages:
        await db_session.refresh(message)
        assert (message.content, message.attachments) == original_db_values[message.id]


@pytest.mark.asyncio
async def test_chat_history_recall_ranks_relevant_messages_and_prefers_newer_ties(db_session: AsyncSession):
    await _commit(
        db_session,
        _message(1, content="alpha match"),
        _message(2, content="alpha match"),
        _message(3, content="beta unrelated"),
    )

    result = await chat_history_module.chat_history_recall_service.recall(db_session, "user-1", "alpha", top_k=10)

    assert [item.message_id for item in result.items] == [2, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("top_k", [1, 3])
async def test_chat_history_recall_returns_full_messages(db_session: AsyncSession, top_k: int):
    original_contents = {message_id: f"{'token ' * 670}TAIL-{message_id}" for message_id in range(1, 4)}
    await _commit(
        db_session,
        *[_message(message_id, content=content) for message_id, content in original_contents.items()],
    )

    result = await chat_history_module.chat_history_recall_service.recall(
        db_session,
        "user-1",
        "token",
        top_k=top_k,
    )

    expected_message_ids = [3, 2, 1][:top_k]
    assert len(result.items) == top_k
    assert [item.message_id for item in result.items] == expected_message_ids
    for item in result.items:
        assert item.content == original_contents[item.message_id]
        assert item.content.endswith(f"TAIL-{item.message_id}")
        assert item.truncated is False


@pytest.mark.asyncio
async def test_chat_history_recall_limits_candidates_to_recent_messages(db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(chat_history_module, "MEMORY_CHAT_HISTORY_RECALL_CANDIDATE_LIMIT", 2)
    await _commit(
        db_session,
        _message(1, content="old needle"),
        _message(2, content="older needle"),
        _message(3, content="oldest needle"),
        _message(4, content="recent message"),
        _message(5, content="latest message"),
    )

    result = await chat_history_module.chat_history_recall_service.recall(db_session, "user-1", "needle", top_k=10)

    assert result.items == ()


@pytest.mark.asyncio
async def test_list_recallable_chat_page_applies_id_bounds_and_limit(db_session: AsyncSession):
    await _commit(
        db_session,
        *[_message(message_id, content=f"needle-{message_id}") for message_id in range(1, 5)],
    )

    page = await message_crud.list_recallable_chat_page(
        db_session,
        uid="user-1",
        before_message_id=5,
        limit=2,
    )

    assert [message.id for message in page] == [4, 3]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("candidate_k", "expected_message_ids"),
    [(1, [20]), (17, [20, 4]), (20, [20, 4, 1])],
)
async def test_chat_history_recall_respects_candidate_window_with_cache_maintenance(
    db_session: AsyncSession,
    candidate_k: int,
    expected_message_ids: list[int],
):
    matching_contents = {
        1: "needle ancient",
        4: "needle boundary",
        20: "needle latest",
    }
    await _commit(
        db_session,
        *[_message(message_id, content=matching_contents.get(message_id, "unrelated filler")) for message_id in range(1, 21)],
    )

    result = await chat_history_module.chat_history_recall_service.recall(
        db_session,
        "user-1",
        "needle",
        top_k=3,
        candidate_k=candidate_k,
    )

    assert [item.message_id for item in result.items] == expected_message_ids
    assert [item.content for item in result.items] == [matching_contents[message_id] for message_id in expected_message_ids]


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_failure", ["cache_read", "cache_write", "cache_prune"])
async def test_chat_history_recall_falls_back_when_cache_sql_fails(database_factory, monkeypatch: pytest.MonkeyPatch, cache_failure: str):
    async with database_factory() as factory:
        async with factory() as db:
            history_messages = [
                _message(10, content="rareneedle old history outside candidate window"),
                _message(20, content="older account history outside candidate window"),
                _message(
                    30,
                    session_id="session-1",
                    role=MessageRole.ASSISTANT,
                    content="rareneedle brief account history",
                    created_at=datetime(2026, 12, 22, 8, 0, 0),
                ),
                _message(
                    40,
                    session_id="session-2",
                    content="rareneedle rareneedle repeated account history with extra words",
                    created_at=datetime(2026, 12, 22, 8, 1, 0),
                ),
                _message(50, content="routine account history entry"),
                _message(55, content="unrelated archived account note"),
                _message(57, content="ordinary account context material"),
            ]
            boundary_message = _message(60, content="rareneedle current boundary message")
            other_account_message = _message(70, uid="user-2", session_id="other-session", content="rareneedle private other account")
            await _commit(db, *history_messages, boundary_message, other_account_message)

            baseline = await chat_history_module.chat_history_recall_service.recall(
                db,
                "user-1",
                "rareneedle",
                top_k=10,
                candidate_k=5,
                before_message_id=boundary_message.id,
            )
            baseline_signature = _recall_signature(baseline)
            assert len(baseline.items) >= 2
            assert len({item.sparse_score for item in baseline.items}) > 1
            assert {item.message_id for item in baseline.items} == {30, 40}
            assert not {boundary_message.id, other_account_message.id} & {item.message_id for item in baseline.items}

            await db.commit()
            history_ids = {message.id for message in history_messages[-5:]}
            account_message_ids = [message.id for message in [*history_messages, boundary_message]]
            await search_token_crud.delete_chat_tokens(db, uid="user-1", message_ids=account_message_ids)
            await db.commit()
            if cache_failure == "cache_prune":
                assert boundary_message.id is not None
                assert isinstance(boundary_message.content, str)
                await search_token_crud.put_chat_token(
                    db,
                    message=boundary_message,
                    content_hash=sha256(boundary_message.content.encode("utf-8")).hexdigest(),
                    tokenizer_version=SPARSE_SEARCH_TOKENIZER_VERSION,
                    tokens=["rareneedle", "current", "boundary", "message"],
                )
                await db.commit()

            tokenized_contents: list[str] = []
            original_tokenize = token_cache.tokenize_for_sparse_search

            def _track_tokenization(content: str) -> list[str]:
                tokenized_contents.append(content)
                return original_tokenize(content)

            monkeypatch.setattr(token_cache, "tokenize_for_sparse_search", _track_tokenization)
            invalid_sql_failures: list[str] = []

            async def _fail_with_invalid_select(session: AsyncSession) -> None:
                try:
                    await session.execute(text("SELECT missing_cache_column FROM chat_history_search_token"))
                except SQLAlchemyError:
                    invalid_sql_failures.append(cache_failure)
                    raise
                raise AssertionError("The invalid cache SELECT unexpectedly succeeded")

            operation_evidence: list[int] = []
            if cache_failure == "cache_read":

                async def _fail_cache_read(session: AsyncSession, *, uid: str, message_ids: list[int]) -> None:
                    operation_evidence.extend(message_ids)
                    await _fail_with_invalid_select(session)

                monkeypatch.setattr(search_token_crud, "get_chat_tokens", _fail_cache_read)
            if cache_failure == "cache_write":
                original_put = search_token_crud.put_chat_token

                async def _write_then_fail(
                    session: AsyncSession,
                    *,
                    message: Message,
                    content_hash: str,
                    tokenizer_version: int,
                    tokens: list[str],
                ) -> None:
                    await original_put(
                        session,
                        message=message,
                        content_hash=content_hash,
                        tokenizer_version=tokenizer_version,
                        tokens=tokens,
                    )
                    assert message.id is not None
                    written_id = await session.scalar(select(ChatHistorySearchToken.message_id).where(ChatHistorySearchToken.message_id == message.id))
                    assert written_id == message.id
                    operation_evidence.append(written_id)
                    await _fail_with_invalid_select(session)

                monkeypatch.setattr(search_token_crud, "put_chat_token", _write_then_fail)
            if cache_failure == "cache_prune":
                original_prune = search_token_crud.prune_chat_tokens

                async def _prune_then_fail(session: AsyncSession, *, uid: str, keep_ids: set[int]) -> None:
                    assert boundary_message.id is not None
                    assert boundary_message.id not in keep_ids
                    await original_prune(session, uid=uid, keep_ids=keep_ids)
                    remaining_id = await session.scalar(
                        select(ChatHistorySearchToken.message_id).where(
                            ChatHistorySearchToken.uid == uid,
                            ChatHistorySearchToken.message_id == boundary_message.id,
                        )
                    )
                    assert remaining_id is None
                    operation_evidence.append(boundary_message.id)
                    await _fail_with_invalid_select(session)

                monkeypatch.setattr(search_token_crud, "prune_chat_tokens", _prune_then_fail)

            recalled = await chat_history_module.chat_history_recall_service.recall(
                db,
                "user-1",
                "rareneedle",
                top_k=10,
                candidate_k=5,
                before_message_id=boundary_message.id,
            )
            assert _recall_signature(recalled) == baseline_signature
            assert not {boundary_message.id, other_account_message.id} & {item.message_id for item in recalled.items}
            assert set(tokenized_contents) == {message.content for message in history_messages[-5:]}
            assert operation_evidence
            assert invalid_sql_failures

            cached_ids_result = await db.execute(select(ChatHistorySearchToken.message_id).where(ChatHistorySearchToken.uid == "user-1"))
            cached_ids = set(cached_ids_result.scalars().all())
            expected_cached_ids = set()
            if cache_failure == "cache_prune":
                expected_cached_ids = history_ids | {boundary_message.id}
            assert cached_ids == expected_cached_ids

            ordinary_message = _message(100, session_id="session-1", content="ordinary message after cache failure")
            await _commit(db, ordinary_message)
            async with factory() as independent_db:
                saved_message = await independent_db.get(Message, ordinary_message.id)
                assert saved_message is not None
                assert saved_message.content == ordinary_message.content


@pytest.mark.asyncio
async def test_chat_history_recall_cache_savepoint_does_not_commit_outer_transaction(database_factory):
    history_messages = [
        _message(1, content="first historical note contains needle"),
        _message(2, session_id="session-2", role=MessageRole.ASSISTANT, content="second conversation mentions needle"),
        _message(3, session_id="session-3", content="third stored history also contains needle"),
    ]
    original_contents = [message.content for message in history_messages]
    history_message_ids = {message.id for message in history_messages}

    async with database_factory() as factory:
        async with factory() as setup_db:
            await _commit(setup_db, *history_messages)

        async with factory() as recall_db:
            cached_before_recall = (await recall_db.scalars(select(ChatHistorySearchToken).where(ChatHistorySearchToken.uid == "user-1"))).all()
            assert cached_before_recall == []

            uncommitted_result = await chat_history_module.chat_history_recall_service.recall(
                recall_db,
                "user-1",
                "needle",
                top_k=10,
            )
            uncommitted_signature = _recall_signature(uncommitted_result)
            assert {item.message_id for item in uncommitted_result.items} == history_message_ids

            uncommitted_tokens = (await recall_db.scalars(select(ChatHistorySearchToken).where(ChatHistorySearchToken.uid == "user-1"))).all()
            assert {token.message_id for token in uncommitted_tokens} == history_message_ids
            assert all(token.tokens for token in uncommitted_tokens)

            await recall_db.rollback()

        async with factory() as independent_db:
            rolled_back_tokens = (await independent_db.scalars(select(ChatHistorySearchToken).where(ChatHistorySearchToken.uid == "user-1"))).all()
            assert rolled_back_tokens == []

            persisted_messages = (await independent_db.scalars(select(Message).where(Message.uid == "user-1").order_by(Message.id))).all()
            assert len(persisted_messages) == len(history_messages)
            assert [message.content for message in persisted_messages] == original_contents

        async with factory() as commit_db:
            committed_result = await chat_history_module.chat_history_recall_service.recall(
                commit_db,
                "user-1",
                "needle",
                top_k=10,
            )
            assert _recall_signature(committed_result) == uncommitted_signature
            await commit_db.commit()

        async with factory() as independent_db:
            committed_tokens = (await independent_db.scalars(select(ChatHistorySearchToken).where(ChatHistorySearchToken.uid == "user-1"))).all()
            assert {token.message_id for token in committed_tokens} == history_message_ids
            assert all(token.tokens for token in committed_tokens)


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [MessageRole.USER, MessageRole.ASSISTANT])
@pytest.mark.parametrize("content", [None, "", "   ", "caption"])
async def test_chat_history_recall_matches_attachment_filename_with_original_scope(
    db_session: AsyncSession,
    role: MessageRole,
    content: str | None,
):
    attachments = ["temp/owner/inspectionneedle-2026.pdf", "temp/owner/daily-notes.txt"]
    created_at = datetime(2026, 12, 30, 12, 0, 0)
    target = _message(1, role=role, session_id="session-1", content=content, created_at=created_at)
    target.attachments = list(attachments)

    empty_message = _message(2, content=None)
    empty_message.attachments = []
    empty_message.message_references = []

    other_user_message = _message(3, uid="user-2", content="inspectionneedle other user")
    other_user_message.attachments = list(attachments)

    work_message = _message(4, content="inspectionneedle independent work")
    work_message.work_id = 88
    work_message.attachments = list(attachments)

    background_message = _message(5, message_type=MessageType.BACKGROUND_TASK_RESULT, content="inspectionneedle background")
    background_message.attachments = list(attachments)

    boundary_message = _message(6, content="inspectionneedle boundary")
    boundary_message.attachments = list(attachments)

    await _commit(db_session, target, empty_message, other_user_message, work_message, background_message, boundary_message)

    result = await chat_history_module.chat_history_recall_service.recall(
        db_session,
        "user-1",
        "inspectionneedle",
        top_k=10,
        candidate_k=1,
        before_message_id=6,
    )

    assert [item.message_id for item in result.items] == [1]
    item = result.items[0]
    expected_content = "\n".join([(content or "").strip(), *attachments]).strip()
    assert item.content == expected_content
    assert item.role == role.value
    assert item.session_id == "session-1"
    assert item.created_at == created_at

    await db_session.refresh(target)
    assert target.content == content
    assert target.attachments == attachments

    cached_token = await db_session.scalar(
        select(ChatHistorySearchToken).where(
            ChatHistorySearchToken.uid == "user-1",
            ChatHistorySearchToken.message_id == target.id,
        )
    )
    assert cached_token is not None
    assert cached_token.content_hash == sha256(item.content.encode("utf-8")).hexdigest()
    assert cached_token.tokens


@pytest.mark.asyncio
async def test_chat_history_recall_matches_message_reference_text_with_original_scope(db_session: AsyncSession):
    message_references = [{"user_message": "", "quoted_messages": [{"role": "user", "content": "referenceneedle context"}]}]
    target = _message(1, uid="user-1", content=None)
    target.message_references = message_references

    other_user_message = _message(2, uid="user-2", content=None)
    other_user_message.message_references = [{"user_message": "", "quoted_messages": [{"role": "user", "content": "referenceneedle context"}]}]

    empty_message = _message(3, uid="user-1", content=None)
    empty_message.attachments = []
    empty_message.message_references = []

    await _commit(db_session, target, other_user_message, empty_message)

    result = await chat_history_module.chat_history_recall_service.recall(
        db_session,
        "user-1",
        "referenceneedle",
        top_k=5,
        candidate_k=1,
        before_message_id=4,
    )

    assert [item.message_id for item in result.items] == [1]
    recalled_content = json.loads(result.items[0].content)
    assert recalled_content["user_message"] == ""
    recalled_reference = recalled_content["message_references"][0]
    assert recalled_reference["user_message"] == ""
    quoted_message = recalled_reference["quoted_messages"][0]
    assert quoted_message["content"] == "referenceneedle context"
    assert quoted_message["role"] == "user"
    assert quoted_message["content_available"] is True

    await db_session.refresh(target)
    assert target.content is None
    assert target.message_references == message_references
    assert target.attachments is None


@pytest.mark.asyncio
async def test_chat_history_recall_refreshes_cache_when_attachment_path_changes(db_session: AsyncSession):
    retired_path = "temp/owner/retiredneedle-2026.pdf"
    replacement_path = "temp/owner/replacementneedle-2026.pdf"
    target = _message(1, content="caption")
    target.attachments = [retired_path]
    await _commit(db_session, target)

    retired_result = await chat_history_module.chat_history_recall_service.recall(
        db_session,
        "user-1",
        "retiredneedle",
        top_k=10,
    )

    assert [item.message_id for item in retired_result.items] == [target.id]
    assert retired_result.items[0].content == f"caption\n{retired_path}"
    cached_token = await db_session.scalar(
        select(ChatHistorySearchToken).where(
            ChatHistorySearchToken.uid == "user-1",
            ChatHistorySearchToken.message_id == target.id,
        )
    )
    assert cached_token is not None
    retired_content_hash = cached_token.content_hash
    assert isinstance(retired_content_hash, str)

    target.attachments = [replacement_path]
    await _commit(db_session, target)

    replacement_result = await chat_history_module.chat_history_recall_service.recall(
        db_session,
        "user-1",
        "replacementneedle",
        top_k=10,
    )

    assert [item.message_id for item in replacement_result.items] == [target.id]
    replacement_content = replacement_result.items[0].content
    assert replacement_content == f"caption\n{replacement_path}"
    assert retired_path not in replacement_content
    updated_token = await db_session.scalar(
        select(ChatHistorySearchToken).where(
            ChatHistorySearchToken.uid == "user-1",
            ChatHistorySearchToken.message_id == target.id,
        )
    )
    assert updated_token is not None
    assert updated_token.content_hash != retired_content_hash
    assert updated_token.content_hash == sha256(replacement_content.encode("utf-8")).hexdigest()

    retired_result_after_update = await chat_history_module.chat_history_recall_service.recall(
        db_session,
        "user-1",
        "retiredneedle",
        top_k=10,
    )

    assert retired_result_after_update.items == ()
    await db_session.refresh(target)
    assert target.content == "caption"
    assert target.attachments == [replacement_path]
