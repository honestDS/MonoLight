import asyncio
import json
import sqlite3
from collections.abc import AsyncGenerator
from hashlib import sha256

import pytest
import pytest_asyncio
from sqlalchemy import delete, event, select, text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.background_tasks import recovery as recovery_module
from app.core.constants import SESSION_REPLY_WORK_CLAIM_INFO_KEY
from app.core.crud.retrieval import search_token_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.dispatchers import dispatcher as dispatcher_module
from app.core.dispatchers.memory.persistence import build_dedupe_key, save_and_execute_recall
from app.core.dispatchers.memory.types import MemoryRecallContext
from app.core.memory.chat_history import chat_history_recall_service
from app.core.retrieval.chat_cache import (
    build_chat_history_chunks,
    load_chat_token_corpus,
    refresh_chat_history_cache,
)
from app.core.session.cleanup import delete_session_data
from app.core.session.message_store import (
    create_chat_message,
    persist_chat_message,
    promote_chat_message,
)
from app.core.session_reply_queue.manager import SessionReplyQueueManager
from app.core.tools import longterm_memory as longterm_memory_module
from app.core.user.deletion import delete_user_data
from app.models.message import InternalMessage, InternalToolCall, Message, MessageCreate, MessageRole, MessageType
from app.models.profile import Profile, ProfileConfig
from app.models.retrieval import ChatHistorySearchToken, ChatHistorySearchWindow
from app.models.session import ChatSession
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)
from app.models.user import User


@pytest_asyncio.fixture
async def chat_history_db(database_factory) -> AsyncGenerator[AsyncSession]:
    async with database_factory(foreign_keys=True) as factory:
        async with factory() as db:
            yield db


def _profile_configs(candidate_k: int, *, precheck_enabled: bool = False) -> dict:
    return ProfileConfig.model_validate(
        {
            "memory": {
                "enabled": True,
                "precheck_enabled": precheck_enabled,
                "chat_history": {"top_k": 1, "candidate_k": candidate_k},
            }
        }
    ).model_dump(mode="json")


async def _seed_account(
    db: AsyncSession,
    *,
    uid: str,
    username: str,
    profiles: dict[int, int],
    sessions: dict[str, int],
) -> None:
    db.add(User(uid=uid, username=username))
    db.add_all(Profile(id=profile_id, uid=uid, name=f"{username}-profile-{profile_id}", configs=_profile_configs(candidate_k)) for profile_id, candidate_k in profiles.items())
    await db.flush()
    db.add_all(ChatSession(session_id=session_id, uid=uid, profile_id=profile_id) for session_id, profile_id in sessions.items())
    await db.commit()


async def _create_message(
    db: AsyncSession,
    *,
    uid: str,
    session_id: str,
    profile_id: int,
    content: str,
    role: MessageRole = MessageRole.USER,
) -> Message:
    return await create_chat_message(
        db,
        obj_in=MessageCreate(
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            role=role,
            type=MessageType.TEXT,
            content=content,
            is_processed=True,
        ),
    )


async def _tokens_for_uid(db: AsyncSession, uid: str) -> list[ChatHistorySearchToken]:
    result = await db.execute(select(ChatHistorySearchToken).where(ChatHistorySearchToken.uid == uid).order_by(ChatHistorySearchToken.message_id).execution_options(populate_existing=True))
    return list(result.scalars().all())


def _token_snapshot(tokens: list[ChatHistorySearchToken]) -> list[tuple[int, str, str, int, list[str]]]:
    return [(token.message_id, token.uid, token.content_hash, token.tokenizer_version, list(token.tokens)) for token in tokens]


async def _messages_for_uid(db: AsyncSession, uid: str) -> list[Message]:
    result = await db.execute(select(Message).where(Message.uid == uid).order_by(Message.id).execution_options(populate_existing=True))
    return list(result.scalars().all())


def _track_tokenizations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from app.core.retrieval import token_cache

    original_tokenize = token_cache.tokenize_for_sparse_search
    tokenized_texts: list[str] = []

    def _track(text: str) -> list[str]:
        tokenized_texts.append(text)
        return original_tokenize(text)

    monkeypatch.setattr(token_cache, "tokenize_for_sparse_search", _track)
    return tokenized_texts


async def _set_profile_candidate_k(db: AsyncSession, profile_id: int, candidate_k: int) -> None:
    profile = await db.get(Profile, profile_id)
    assert profile is not None
    profile.configs = _profile_configs(candidate_k)
    db.add(profile)
    await db.flush()


def _active_work(*, uid: str, session_id: str, profile_id: int, sequence_no: int, source_id: str) -> SessionReplyWorkItem:
    return SessionReplyWorkItem(
        uid=uid,
        session_id=session_id,
        profile_id=profile_id,
        sequence_no=sequence_no,
        work_type=SessionReplyWorkType.FOREGROUND_REPLY,
        source_type=SessionReplySourceType.USER_MESSAGE,
        source_id=source_id,
        dedupe_key=f"chat-history-work-{uid}-{session_id}-{sequence_no}",
        status=SessionReplyWorkStatus.RUNNING,
        input_message_ids=[int(source_id)] if source_id.isdigit() else None,
        locked_by="chat-history-test-worker",
        lock_until=2_000_000_000,
    )


@pytest.mark.asyncio
async def test_chat_token_cache_uses_account_max_rolls_and_allows_manual_recall(
    chat_history_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = chat_history_db
    tokenized_texts = _track_tokenizations(monkeypatch)
    await _seed_account(
        db,
        uid="cache-account-a",
        username="cache_account_a",
        profiles={1: 2, 2: 4},
        sessions={"cache-a-session-one": 1, "cache-a-session-two": 2},
    )
    await _seed_account(
        db,
        uid="cache-account-b",
        username="cache_account_b",
        profiles={3: 2},
        sessions={"cache-b-session": 3},
    )

    account_a_messages = []
    for index in range(1, 7):
        session_id = "cache-a-session-one" if index % 2 else "cache-a-session-two"
        profile_id = 1 if index % 2 else 2
        account_a_messages.append(
            await _create_message(
                db,
                uid="cache-account-a",
                session_id=session_id,
                profile_id=profile_id,
                role=MessageRole.USER if index % 2 else MessageRole.ASSISTANT,
                content=f"alpha marker statement {index}",
            )
        )

    account_b_messages = [
        await _create_message(
            db,
            uid="cache-account-b",
            session_id="cache-b-session",
            profile_id=3,
            content=f"beta marker statement {index}",
        )
        for index in range(1, 4)
    ]

    account_a_tokens = await _tokens_for_uid(db, "cache-account-a")
    account_b_tokens = await _tokens_for_uid(db, "cache-account-b")
    assert {token.message_id for token in account_a_tokens} == {message.id for message in account_a_messages[-4:]}
    assert {token.message_id for token in account_b_tokens} == {message.id for message in account_b_messages[-2:]}
    assert all(token.uid == "cache-account-a" for token in account_a_tokens)
    assert all(token.uid == "cache-account-b" for token in account_b_tokens)

    tokenized_texts.clear()
    rolling_content = "alpha marker statement 7"
    rolling_message = await _create_message(
        db,
        uid="cache-account-a",
        session_id="cache-a-session-one",
        profile_id=1,
        content=rolling_content,
    )
    assert tokenized_texts == [rolling_content]
    assert {token.message_id for token in await _tokens_for_uid(db, "cache-account-a")} == {message.id for message in [*account_a_messages[-3:], rolling_message]}

    tokenized_texts.clear()
    await _set_profile_candidate_k(db, 2, 5)
    await refresh_chat_history_cache(db, uid="cache-account-a")
    assert tokenized_texts == [account_a_messages[2].content]
    assert {token.message_id for token in await _tokens_for_uid(db, "cache-account-a")} == {message.id for message in [*account_a_messages[-4:], rolling_message]}

    tokenized_texts.clear()
    await _set_profile_candidate_k(db, 2, 1)
    await refresh_chat_history_cache(db, uid="cache-account-a")
    assert tokenized_texts == []
    assert {token.message_id for token in await _tokens_for_uid(db, "cache-account-a")} == {
        account_a_messages[-1].id,
        rolling_message.id,
    }

    profile = await db.get(Profile, 1)
    assert profile is not None
    assert ProfileConfig.model_validate(profile.configs).memory.precheck_enabled is False
    manual_recall = await chat_history_recall_service.recall(
        db,
        "cache-account-a",
        "alpha marker",
        top_k=1,
        candidate_k=2,
    )
    assert [(item.message_id, item.content, item.sparse_rank) for item in manual_recall.items] == [(rolling_message.id, rolling_content, 1)]
    isolated_recall = await chat_history_recall_service.recall(
        db,
        "cache-account-b",
        "beta marker",
        top_k=1,
        candidate_k=2,
    )
    assert [(item.message_id, item.content) for item in isolated_recall.items] == [(account_b_messages[-1].id, account_b_messages[-1].content)]
    assert {message.id for message in await _messages_for_uid(db, "cache-account-a")} == {message.id for message in [*account_a_messages, rolling_message]}
    assert {message.id for message in await _messages_for_uid(db, "cache-account-b")} == {message.id for message in account_b_messages}


@pytest.mark.asyncio
async def test_text_updates_invalidate_tokens_and_old_snapshots_cannot_restore_them(chat_history_db: AsyncSession) -> None:
    db = chat_history_db
    await _seed_account(
        db,
        uid="update-account",
        username="update_account",
        profiles={10: 3},
        sessions={"update-session": 10},
    )
    message = await _create_message(
        db,
        uid="update-account",
        session_id="update-session",
        profile_id=10,
        content="orchid marker before",
    )
    stale_snapshot = message.model_copy(deep=True)
    original_token = (await _tokens_for_uid(db, "update-account"))[0]
    assert original_token.tokens == ["orchid", "marker", "before"]

    updated_content = "saffron marker current"
    assert await message_crud.update_content(db, message_id=message.id, content=updated_content)
    assert await _tokens_for_uid(db, "update-account") == []
    updated_recall = await chat_history_recall_service.recall(
        db,
        "update-account",
        "saffron",
        top_k=1,
        candidate_k=3,
    )
    assert [(item.message_id, item.content) for item in updated_recall.items] == [(message.id, updated_content)]
    current_token = (await _tokens_for_uid(db, "update-account"))[0]
    assert current_token.content_hash == sha256(updated_content.encode("utf-8")).hexdigest()
    assert current_token.tokens == ["saffron", "marker", "current"]

    stale_chunks = build_chat_history_chunks([stale_snapshot])
    stale_corpus = await load_chat_token_corpus(
        db,
        uid="update-account",
        raw_messages=[stale_snapshot],
        chunks=stale_chunks,
    )
    assert stale_corpus == [["orchid", "marker", "before"]]
    current_token = (await _tokens_for_uid(db, "update-account"))[0]
    assert current_token.content_hash == sha256(updated_content.encode("utf-8")).hexdigest()
    assert current_token.tokens == ["saffron", "marker", "current"]

    replacement_content = "cobalt marker replacement"
    assert await message_crud.update_content_if_matches(
        db,
        message_id=message.id,
        expected_content=updated_content,
        content=replacement_content,
        message_type=MessageType.TEXT,
    )
    assert await _tokens_for_uid(db, "update-account") == []
    replacement_recall = await chat_history_recall_service.recall(
        db,
        "update-account",
        "cobalt",
        top_k=1,
        candidate_k=3,
    )
    assert [(item.message_id, item.content) for item in replacement_recall.items] == [(message.id, replacement_content)]
    stable_token = (await _tokens_for_uid(db, "update-account"))[0]
    stable_token_values = (stable_token.content_hash, stable_token.tokenizer_version, list(stable_token.tokens))

    assert not await message_crud.update_content_if_matches(
        db,
        message_id=message.id,
        expected_content="no longer current",
        content="must not be written",
        message_type=MessageType.TEXT,
    )
    await db.refresh(message)
    assert message.content == replacement_content
    stable_token = (await _tokens_for_uid(db, "update-account"))[0]
    assert (stable_token.content_hash, stable_token.tokenizer_version, stable_token.tokens) == stable_token_values
    assert [(row.id, row.content) for row in await _messages_for_uid(db, "update-account")] == [(message.id, replacement_content)]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["update_content", "conditional_update", "audit_decision"])
async def test_message_update_commits_when_chat_token_invalidation_delete_fails(database_factory, operation: str) -> None:
    uid = "token-delete-failure-account"
    session_id = "token-delete-failure-session"
    profile_id = 11
    old_content = "oldmarker original text"
    new_content = "newmarker refreshed text"

    async with database_factory(foreign_keys=True) as factory:
        async with factory() as db:
            await _seed_account(db, uid=uid, username="token_delete_failure_account", profiles={profile_id: 2}, sessions={session_id: profile_id})
            message = await _create_message(db, uid=uid, session_id=session_id, profile_id=profile_id, content=old_content)
            assert message.id is not None
            message_id = message.id
            original_tokens = await _tokens_for_uid(db, uid)
            assert len(original_tokens) == 1
            assert original_tokens[0].content_hash == sha256(old_content.encode("utf-8")).hexdigest()
            assert original_tokens[0].tokens == ["oldmarker", "original", "text"]
            original_token_snapshot = _token_snapshot(original_tokens)

            await db.execute(text("CREATE TRIGGER fail_message_token_delete BEFORE DELETE ON chat_history_search_token BEGIN SELECT RAISE(ABORT, 'forced token delete failure'); END"))
            await db.commit()

            if operation == "update_content":
                assert await message_crud.update_content(db, message_id=message_id, content=new_content)
            if operation == "conditional_update":
                assert await message_crud.update_content_if_matches(
                    db,
                    message_id=message_id,
                    expected_content=old_content,
                    message_type=MessageType.TEXT,
                    content=new_content,
                )
            if operation == "audit_decision":
                message.type = MessageType.AUDIT_DECISION
                await persist_chat_message(db, message=message)

        async with factory() as db:
            stored_message = (await db.execute(select(Message).where(Message.id == message_id).execution_options(populate_existing=True))).scalar_one()
            expected_content = old_content
            expected_type = MessageType.AUDIT_DECISION
            if operation != "audit_decision":
                expected_content = new_content
                expected_type = MessageType.TEXT
            assert (stored_message.content, stored_message.type) == (expected_content, expected_type)
            assert _token_snapshot(await _tokens_for_uid(db, uid)) == original_token_snapshot

            query = "newmarker"
            if operation == "audit_decision":
                query = "oldmarker"
            recalled = await chat_history_recall_service.recall(db, uid, query, top_k=1, candidate_k=2)
            if operation == "audit_decision":
                assert recalled.items == ()
            if operation != "audit_decision":
                assert [(item.message_id, item.content) for item in recalled.items] == [(message_id, new_content)]
            if operation == "audit_decision":
                assert _token_snapshot(await _tokens_for_uid(db, uid)) == original_token_snapshot
            if operation != "audit_decision":
                recalled_tokens = await _tokens_for_uid(db, uid)
                assert len(recalled_tokens) == 1
                assert recalled_tokens[0].content_hash == sha256(new_content.encode("utf-8")).hexdigest()
                assert recalled_tokens[0].tokens == ["newmarker", "refreshed", "text"]

            await db.execute(text("DROP TRIGGER IF EXISTS fail_message_token_delete"))
            await db.commit()
            await refresh_chat_history_cache(db, uid=uid)
            refreshed_tokens = await _tokens_for_uid(db, uid)
            if operation == "audit_decision":
                assert refreshed_tokens == []
            if operation != "audit_decision":
                assert len(refreshed_tokens) == 1
                assert refreshed_tokens[0].content_hash == sha256(new_content.encode("utf-8")).hexdigest()
                assert refreshed_tokens[0].tokens == ["newmarker", "refreshed", "text"]


@pytest.mark.asyncio
async def test_active_work_window_preserves_old_tokens_until_terminal_refresh(chat_history_db: AsyncSession) -> None:
    db = chat_history_db
    await _seed_account(
        db,
        uid="window-account",
        username="window_account",
        profiles={20: 2},
        sessions={"window-session": 20},
    )
    source_messages = [
        await _create_message(
            db,
            uid="window-account",
            session_id="window-session",
            profile_id=20,
            content=f"windowneedle original message {index}",
        )
        for index in range(1, 6)
    ]
    work = _active_work(
        uid="window-account",
        session_id="window-session",
        profile_id=20,
        sequence_no=1,
        source_id=str(source_messages[-1].id),
    )
    db.add(work)
    await db.commit()
    assert work.id is not None

    before_message_id = source_messages[-1].id
    first_recall = await chat_history_recall_service.recall(
        db,
        "window-account",
        "windowneedle",
        top_k=3,
        candidate_k=3,
        before_message_id=before_message_id,
        work_id=work.id,
    )
    assert [(item.message_id, item.content) for item in first_recall.items] == [
        (source_messages[3].id, source_messages[3].content),
        (source_messages[2].id, source_messages[2].content),
        (source_messages[1].id, source_messages[1].content),
    ]
    assert [item.sparse_rank for item in first_recall.items] == [1, 2, 3]
    window_result = await db.execute(select(ChatHistorySearchWindow).where(ChatHistorySearchWindow.work_id == work.id).execution_options(populate_existing=True))
    window = window_result.scalar_one()
    assert (window.before_message_id, window.candidate_k) == (before_message_id, 3)

    await _set_profile_candidate_k(db, 20, 1)
    new_message = await _create_message(
        db,
        uid="window-account",
        session_id="window-session",
        profile_id=20,
        content="windowneedle new message 6",
    )
    assert {token.message_id for token in await _tokens_for_uid(db, "window-account")} == {
        source_messages[1].id,
        source_messages[2].id,
        source_messages[3].id,
        new_message.id,
    }
    bounded_recall = await chat_history_recall_service.recall(
        db,
        "window-account",
        "windowneedle",
        top_k=5,
        candidate_k=3,
        before_message_id=before_message_id,
        work_id=work.id,
    )
    assert [item.message_id for item in bounded_recall.items] == [
        source_messages[3].id,
        source_messages[2].id,
        source_messages[1].id,
    ]
    assert [item.sparse_rank for item in bounded_recall.items] == [1, 2, 3]
    assert new_message.id not in {item.message_id for item in bounded_recall.items}

    work = await db.get(SessionReplyWorkItem, work.id)
    assert work is not None
    work.status = SessionReplyWorkStatus.SUCCEEDED
    work.locked_by = None
    work.lock_until = None
    await db.flush()
    await db.refresh(work)
    assert work.status == SessionReplyWorkStatus.SUCCEEDED
    await refresh_chat_history_cache(db, uid="window-account")
    assert {token.message_id for token in await _tokens_for_uid(db, "window-account")} == {new_message.id}
    remaining_windows = await db.execute(select(ChatHistorySearchWindow).where(ChatHistorySearchWindow.uid == "window-account"))
    assert remaining_windows.scalars().all() == []


@pytest.mark.asyncio
async def test_deleting_recent_session_refills_cache_from_older_session(chat_history_db: AsyncSession) -> None:
    db = chat_history_db
    await _seed_account(
        db,
        uid="session-delete-account",
        username="session_delete_account",
        profiles={30: 2},
        sessions={"older-session": 30, "newer-session": 30},
    )
    older_messages = [
        await _create_message(
            db,
            uid="session-delete-account",
            session_id="older-session",
            profile_id=30,
            content=f"olderanchor history message {index}",
        )
        for index in range(1, 4)
    ]
    newer_messages = [
        await _create_message(
            db,
            uid="session-delete-account",
            session_id="newer-session",
            profile_id=30,
            content=f"neweranchor history message {index}",
        )
        for index in range(1, 3)
    ]
    assert {token.message_id for token in await _tokens_for_uid(db, "session-delete-account")} == {message.id for message in newer_messages}

    assert await delete_session_data(
        db,
        session_id="newer-session",
        uid="session-delete-account",
        is_admin=False,
    )
    assert {token.message_id for token in await _tokens_for_uid(db, "session-delete-account")} == {
        older_messages[-2].id,
        older_messages[-1].id,
    }
    remaining_messages = await _messages_for_uid(db, "session-delete-account")
    assert [(message.id, message.session_id) for message in remaining_messages] == [(message.id, "older-session") for message in older_messages]
    recalled = await chat_history_recall_service.recall(
        db,
        "session-delete-account",
        "olderanchor",
        top_k=2,
        candidate_k=2,
    )
    assert [(item.message_id, item.content) for item in recalled.items] == [
        (older_messages[-1].id, older_messages[-1].content),
        (older_messages[-2].id, older_messages[-2].content),
    ]
    remaining_token_ids = {token.message_id for token in await _tokens_for_uid(db, "session-delete-account")}
    assert not ({message.id for message in newer_messages} & remaining_token_ids)


@pytest.mark.asyncio
async def test_deleting_user_data_cascades_only_that_accounts_messages_and_tokens(chat_history_db: AsyncSession) -> None:
    db = chat_history_db
    await _seed_account(
        db,
        uid="deleted-account",
        username="deleted_account",
        profiles={40: 2},
        sessions={"deleted-account-session": 40},
    )
    await _seed_account(
        db,
        uid="retained-account",
        username="retained_account",
        profiles={41: 2},
        sessions={"retained-account-session": 41},
    )
    deleted_messages = [
        await _create_message(
            db,
            uid="deleted-account",
            session_id="deleted-account-session",
            profile_id=40,
            content=f"deletionmarker private {index}",
        )
        for index in range(1, 3)
    ]
    retained_messages = [
        await _create_message(
            db,
            uid="retained-account",
            session_id="retained-account-session",
            profile_id=41,
            content=f"retainedmarker private {index}",
        )
        for index in range(1, 3)
    ]
    assert {token.message_id for token in await _tokens_for_uid(db, "deleted-account")} == {message.id for message in deleted_messages}
    assert {token.message_id for token in await _tokens_for_uid(db, "retained-account")} == {message.id for message in retained_messages}

    deleted_session_ids = await delete_user_data(db, uid="deleted-account")
    assert deleted_session_ids == ["deleted-account-session"]
    assert await _messages_for_uid(db, "deleted-account") == []
    assert await _tokens_for_uid(db, "deleted-account") == []
    assert [(message.id, message.content) for message in await _messages_for_uid(db, "retained-account")] == [(message.id, message.content) for message in retained_messages]
    assert {token.message_id for token in await _tokens_for_uid(db, "retained-account")} == {message.id for message in retained_messages}
    retained_recall = await chat_history_recall_service.recall(
        db,
        "retained-account",
        "retainedmarker",
        top_k=1,
        candidate_k=2,
    )
    assert [(item.message_id, item.content) for item in retained_recall.items] == [(retained_messages[-1].id, retained_messages[-1].content)]


@pytest.mark.asyncio
async def test_private_work_message_is_indexed_only_after_promotion(chat_history_db: AsyncSession) -> None:
    db = chat_history_db
    await _seed_account(
        db,
        uid="promotion-account",
        username="promotion_account",
        profiles={50: 2},
        sessions={"promotion-session": 50},
    )
    work = _active_work(
        uid="promotion-account",
        session_id="promotion-session",
        profile_id=50,
        sequence_no=1,
        source_id="private-source",
    )
    db.add(work)
    await db.commit()
    assert work.id is not None

    private_message = await persist_chat_message(
        db,
        message=Message(
            uid="promotion-account",
            session_id="promotion-session",
            profile_id=50,
            role=MessageRole.ASSISTANT,
            type=MessageType.TEXT,
            content="promotablemarker private reply",
            work_id=work.id,
            is_processed=True,
        ),
    )
    assert private_message.id is not None
    assert private_message.work_id == work.id
    assert await _tokens_for_uid(db, "promotion-account") == []
    assert [(message.id, message.work_id, message.content) for message in await _messages_for_uid(db, "promotion-account")] == [(private_message.id, work.id, "promotablemarker private reply")]

    assert await promote_chat_message(db, message_id=private_message.id, work_id=work.id)
    await db.refresh(private_message)
    assert private_message.work_id is None
    assert {token.message_id for token in await _tokens_for_uid(db, "promotion-account")} == {private_message.id}
    recalled = await chat_history_recall_service.recall(
        db,
        "promotion-account",
        "promotablemarker",
        top_k=1,
        candidate_k=2,
    )
    assert [(item.message_id, item.content) for item in recalled.items] == [(private_message.id, "promotablemarker private reply")]


@pytest.mark.asyncio
async def test_empty_token_lists_are_cached_and_reused(
    chat_history_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = chat_history_db
    tokenized_texts = _track_tokenizations(monkeypatch)
    await _seed_account(
        db,
        uid="empty-token-account",
        username="empty_token_account",
        profiles={60: 1},
        sessions={"empty-token-session": 60},
    )
    message = await _create_message(
        db,
        uid="empty-token-account",
        session_id="empty-token-session",
        profile_id=60,
        content="!!!",
    )
    assert tokenized_texts == ["!!!"]
    token = (await _tokens_for_uid(db, "empty-token-account"))[0]
    assert token.message_id == message.id
    assert token.tokens == []

    first_recall = await chat_history_recall_service.recall(
        db,
        "empty-token-account",
        "unmatchedquery",
        top_k=1,
        candidate_k=1,
    )
    second_recall = await chat_history_recall_service.recall(
        db,
        "empty-token-account",
        "anotherquery",
        top_k=1,
        candidate_k=1,
    )
    assert first_recall.items == ()
    assert second_recall.items == ()
    assert tokenized_texts == ["!!!"]
    cached_token = (await _tokens_for_uid(db, "empty-token-account"))[0]
    assert cached_token.message_id == message.id
    assert cached_token.tokens == []


@pytest.mark.asyncio
async def test_precheck_recall_window_is_released_on_startup_cancellation(database_factory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the persisted precheck call and tool execution without an auxiliary LLM."""
    async with database_factory(foreign_keys=True) as factory:
        monkeypatch.setattr(dispatcher_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(longterm_memory_module, "AsyncSessionLocal", factory)
        monkeypatch.setattr(recovery_module, "AsyncSessionLocal", factory)

        async with factory() as db:
            await _seed_account(
                db,
                uid="precheck-account",
                username="precheck_account",
                profiles={70: 2},
                sessions={"precheck-session": 70},
            )
            profile = await db.get(Profile, 70)
            assert profile is not None
            profile.configs = _profile_configs(2, precheck_enabled=True)
            cfg = ProfileConfig.model_validate(profile.configs)
            await db.commit()

            source_messages = [
                await _create_message(
                    db,
                    uid="precheck-account",
                    session_id="precheck-session",
                    profile_id=70,
                    content=content,
                )
                for content in (
                    "actualwindowneedle original record 1",
                    "actualwindowneedle original record 2",
                    "actualwindowneedle original record 3",
                    "current request",
                )
            ]
            source_values = [(message.id, message.content) for message in source_messages]
            boundary_id = source_messages[-1].id
            assert boundary_id is not None
            work = _active_work(
                uid="precheck-account",
                session_id="precheck-session",
                profile_id=70,
                sequence_no=1,
                source_id=str(boundary_id),
            )
            db.add(work)
            await db.commit()
            assert work.id is not None
            assert work.locked_by is not None
            work_id = work.id
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work_id, work.locked_by)

            history = [InternalMessage(id=message.id, role=MessageRole.USER, content=message.content) for message in source_messages]
            context = MemoryRecallContext(
                db=db,
                uid="precheck-account",
                session_id="precheck-session",
                profile=profile,
                cfg=cfg,
                username="precheck_account",
                messages=list(history),
                turn_messages=[history[-1]],
                current_user_boundary_message_id=boundary_id,
                upper_message_id=None,
                chat_channel=None,
                chat_cursor_key="precheck-test",
                chat_params={"context_window_k": 32},
            )
            assistant_message = InternalMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=[
                    InternalToolCall(
                        id="actual-window-recall",
                        name=longterm_memory_module.MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME,
                        arguments={"operation": "recall", "query": "actualwindowneedle"},
                    )
                ],
            )
            assistant_key = build_dedupe_key("assistant", context)
            tool_key = build_dedupe_key("tool", context)
            await save_and_execute_recall(
                context,
                assistant_message,
                assistant_key=assistant_key,
                tool_key=tool_key,
                response_id="precheck-response",
            )

            tool_message = context.turn_messages[-1]
            assert tool_message.role == MessageRole.TOOL
            assert tool_message.tool_call_id == "actual-window-recall"
            assert isinstance(tool_message.content, str)
            receipt = json.loads(tool_message.content)
            assert receipt["current_session_id"] == "precheck-session"
            assert [(item["role"], item["content"], item["session_id"]) for item in receipt["chat_history"]] == [(MessageRole.USER.value, source_messages[2].content, "precheck-session")]
            stored_tool = (await db.execute(select(Message).where(Message.dedupe_key == tool_key))).scalar_one()
            assert stored_tool.type == MessageType.TOOL_RESULT
            assert isinstance(stored_tool.content, str)
            stored_payload = json.loads(stored_tool.content)
            assert stored_payload["tool_call_id"] == "actual-window-recall"
            assert json.loads(stored_payload["content"]) == receipt

            window = (await db.execute(select(ChatHistorySearchWindow).where(ChatHistorySearchWindow.work_id == work_id))).scalar_one()
            assert (window.uid, window.before_message_id, window.candidate_k) == ("precheck-account", boundary_id, 2)
            assert {token.message_id for token in await _tokens_for_uid(db, "precheck-account")} == {message.id for message in source_messages[1:]}

            later_messages = [
                await _create_message(
                    db,
                    uid="precheck-account",
                    session_id="precheck-session",
                    profile_id=70,
                    content=f"actualwindowneedle newer record {index}",
                )
                for index in range(5, 8)
            ]
            later_values = [(message.id, message.content) for message in later_messages]
            assert {token.message_id for token in await _tokens_for_uid(db, "precheck-account")} == {
                source_messages[1].id,
                source_messages[2].id,
                later_messages[-2].id,
                later_messages[-1].id,
            }
            work.status = SessionReplyWorkStatus.WAITING_EXTERNAL_WORK
            work.locked_by = None
            work.lock_until = None
            await db.commit()

        assert await recovery_module.clear_background_tasks_on_startup() == 1

        async with factory() as db:
            recovered_work = await db.get(SessionReplyWorkItem, work_id)
            assert recovered_work is not None
            assert recovered_work.status == SessionReplyWorkStatus.CANCELLED
            windows = await db.execute(select(ChatHistorySearchWindow).where(ChatHistorySearchWindow.uid == "precheck-account"))
            assert windows.scalars().all() == []
            assert {token.message_id for token in await _tokens_for_uid(db, "precheck-account")} == {
                later_messages[-2].id,
                later_messages[-1].id,
            }
            recalled = await chat_history_recall_service.recall(
                db,
                "precheck-account",
                "actualwindowneedle",
                top_k=2,
                candidate_k=2,
            )
            assert [(item.message_id, item.content) for item in recalled.items] == list(reversed(later_values[-2:]))
            original_rows = [message for message in await _messages_for_uid(db, "precheck-account") if message.type == MessageType.TEXT]
            assert [(message.id, message.content) for message in original_rows] == [*source_values, *later_values]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "idempotent_http_request",
    [False, True],
    ids=["ordinary-http-entry", "idempotent-http-entry"],
)
async def test_foreground_enqueue_retains_pending_chat_search_windows(
    chat_history_db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    idempotent_http_request: bool,
) -> None:
    db = chat_history_db
    tokenized_texts = _track_tokenizations(monkeypatch)
    await _seed_account(
        db,
        uid="queue-window-account",
        username="queue_window_account",
        profiles={80: 2},
        sessions={"queue-window-session": 80},
    )
    profile = await db.get(Profile, 80)
    assert profile is not None
    history = [
        await _create_message(
            db,
            uid="queue-window-account",
            session_id="queue-window-session",
            profile_id=80,
            content=f"archiveanchor historic record {index}",
        )
        for index in range(1, 5)
    ]
    original_rows = [(message.id, message.uid, message.session_id, message.profile_id, message.role, message.type, message.content, message.is_processed, message.created_at) for message in history]
    tokenized_texts.clear()

    manager = SessionReplyQueueManager()
    submissions = []
    for index, question in enumerate(("queued question", "second question", "third question")):
        tokenized_texts.clear()
        if idempotent_http_request:
            message, work, _status, _events = await manager.submit_user_message(
                db,
                uid="queue-window-account",
                session_id="queue-window-session",
                profile=profile,
                message=question,
                attachments=None,
                source="http",
                request_id=f"queue-window-request-{index}",
                idempotent_http_request=True,
            )
            assert tokenized_texts == [question]
            assert message.id is not None
            assert work.id is not None
            assert work.status == SessionReplyWorkStatus.READY_FOR_LLM
            submissions.append((message.id, work.id))
            continue
        message, work = await manager.enqueue_foreground_message(
            db,
            uid="queue-window-account",
            session_id="queue-window-session",
            profile=profile,
            message=question,
            attachments=None,
            source="http",
        )
        assert tokenized_texts == [question]
        assert message.id is not None
        assert work.id is not None
        assert work.status == SessionReplyWorkStatus.READY_FOR_LLM
        submissions.append((message.id, work.id))

    windows = await db.execute(select(ChatHistorySearchWindow).where(ChatHistorySearchWindow.uid == "queue-window-account"))
    assert {window.work_id: (window.before_message_id, window.candidate_k) for window in windows.scalars()} == {work_id: (message_id, 2) for message_id, work_id in submissions}

    await _set_profile_candidate_k(db, 80, 1)
    await db.commit()
    await refresh_chat_history_cache(db, uid="queue-window-account")
    first_message_id, first_work_id = submissions[0]
    assert {token.message_id for token in await _tokens_for_uid(db, "queue-window-account")} == {
        history[-2].id,
        history[-1].id,
        *(message_id for message_id, _work_id in submissions),
    }
    recalled = await chat_history_recall_service.recall(
        db,
        "queue-window-account",
        "archiveanchor",
        top_k=2,
        candidate_k=2,
        before_message_id=first_message_id,
        work_id=first_work_id,
    )
    assert [(item.message_id, item.content) for item in recalled.items] == [
        (history[-1].id, history[-1].content),
        (history[-2].id, history[-2].content),
    ]
    assert [item.sparse_rank for item in recalled.items] == [1, 2]
    stored_rows = await _messages_for_uid(db, "queue-window-account")
    history_ids = {row[0] for row in original_rows}
    assert [(message.id, message.uid, message.session_id, message.profile_id, message.role, message.type, message.content, message.is_processed, message.created_at) for message in stored_rows if message.id in history_ids] == original_rows


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cache_failure",
    ["token_insert", "token_prune", "window_insert"],
    ids=["token-insert", "token-prune", "window-insert"],
)
async def test_chat_cache_sql_failures_do_not_rollback_foreground_submission(database_factory, cache_failure: str) -> None:
    account_uid = "cache-failure-account"
    account_session_id = "cache-failure-session"
    account_profile_id = 100
    isolated_uid = "cache-failure-isolated-account"
    isolated_session_id = "cache-failure-isolated-session"
    isolated_profile_id = 101
    request_content = "cachefailure normal request"
    request_id = f"cache-failure-request-{cache_failure}"
    trigger_name, trigger_sql = {
        "token_insert": (
            "fail_chat_history_token_insert",
            "CREATE TRIGGER fail_chat_history_token_insert BEFORE INSERT ON chat_history_search_token BEGIN SELECT RAISE(ABORT, 'forced token insert failure'); END",
        ),
        "token_prune": (
            "fail_chat_history_token_prune",
            "CREATE TRIGGER fail_chat_history_token_prune BEFORE DELETE ON chat_history_search_token BEGIN SELECT RAISE(ABORT, 'forced token prune failure'); END",
        ),
        "window_insert": (
            "fail_chat_history_window_insert",
            "CREATE TRIGGER fail_chat_history_window_insert BEFORE INSERT ON chat_history_search_window BEGIN SELECT RAISE(ABORT, 'forced window insert failure'); END",
        ),
    }[cache_failure]

    async with database_factory(foreign_keys=True) as factory:
        async with factory() as db:
            await _seed_account(
                db,
                uid=account_uid,
                username="cache_failure_account",
                profiles={account_profile_id: 4},
                sessions={account_session_id: account_profile_id},
            )
            await _seed_account(
                db,
                uid=isolated_uid,
                username="cache_failure_isolated_account",
                profiles={isolated_profile_id: 2},
                sessions={isolated_session_id: isolated_profile_id},
            )
            old_history = [
                await _create_message(
                    db,
                    uid=account_uid,
                    session_id=account_session_id,
                    profile_id=account_profile_id,
                    content=f"sharedanchor archived context {index}",
                )
                for index in range(1, 6)
            ]
            isolated_message = await _create_message(
                db,
                uid=isolated_uid,
                session_id=isolated_session_id,
                profile_id=isolated_profile_id,
                content="sharedanchor isolationmarker private history",
            )
            await db.commit()
            history_snapshot = [(message.id, message.uid, message.session_id, message.profile_id, message.role, message.type, message.content) for message in old_history]
            history_ids = {message.id for message in old_history}
            original_tokens = _token_snapshot(await _tokens_for_uid(db, account_uid))
            isolated_tokens = _token_snapshot(await _tokens_for_uid(db, isolated_uid))
            assert {token[0] for token in original_tokens} == {message.id for message in old_history[-4:]}

            await _set_profile_candidate_k(db, account_profile_id, 2)
            await db.commit()
            await db.execute(text(trigger_sql))
            await db.commit()

            profile = await db.get(Profile, account_profile_id)
            assert profile is not None
            submitted_message, submitted_work, submission_status, confirmation_events = await SessionReplyQueueManager().submit_user_message(
                db,
                uid=account_uid,
                session_id=account_session_id,
                profile=profile,
                message=request_content,
                attachments=None,
                source="http",
                request_id=request_id,
                idempotent_http_request=True,
            )
            assert submitted_message.id is not None
            assert submitted_message.content == request_content
            assert submitted_work.id is not None
            assert submitted_work.status == SessionReplyWorkStatus.READY_FOR_LLM
            assert submission_status == "accepted"
            assert confirmation_events == []
            submitted_message_id = submitted_message.id
            submitted_work_id = submitted_work.id

        async with factory() as db:
            stored_messages = await _messages_for_uid(db, account_uid)
            assert [(message.id, message.uid, message.session_id, message.profile_id, message.role, message.type, message.content) for message in stored_messages if message.id in history_ids] == history_snapshot
            submitted_row = next(message for message in stored_messages if message.id == submitted_message_id)
            assert (submitted_row.uid, submitted_row.session_id, submitted_row.profile_id) == (account_uid, account_session_id, account_profile_id)
            assert (submitted_row.role, submitted_row.type, submitted_row.content, submitted_row.work_id) == (
                MessageRole.USER,
                MessageType.TEXT,
                request_content,
                None,
            )
            assert submitted_row.is_processed is False
            persisted_work = await db.get(SessionReplyWorkItem, submitted_work_id)
            assert persisted_work is not None
            assert (persisted_work.uid, persisted_work.session_id, persisted_work.profile_id) == (account_uid, account_session_id, account_profile_id)
            assert (persisted_work.work_type, persisted_work.source_type, persisted_work.source_id, persisted_work.status) == (
                SessionReplyWorkType.FOREGROUND_REPLY,
                SessionReplySourceType.USER_MESSAGE,
                str(submitted_message_id),
                SessionReplyWorkStatus.READY_FOR_LLM,
            )

            tokens_after_failure = _token_snapshot(await _tokens_for_uid(db, account_uid))
            if cache_failure in {"token_insert", "token_prune"}:
                assert tokens_after_failure == original_tokens
                assert submitted_message_id not in {token[0] for token in tokens_after_failure}
            if cache_failure == "window_insert":
                assert {token[0] for token in tokens_after_failure} == {old_history[-1].id, submitted_message_id}
                current_tokens = await _tokens_for_uid(db, account_uid)
                new_token = next(token for token in current_tokens if token.message_id == submitted_message_id)
                assert "cachefailure" in new_token.tokens
            assert _token_snapshot(await _tokens_for_uid(db, isolated_uid)) == isolated_tokens

            windows_result = await db.execute(select(ChatHistorySearchWindow).where(ChatHistorySearchWindow.uid == account_uid).execution_options(populate_existing=True))
            windows = list(windows_result.scalars().all())
            if cache_failure == "window_insert":
                assert windows == []
            if cache_failure != "window_insert":
                assert [(window.work_id, window.before_message_id, window.candidate_k) for window in windows] == [(submitted_work_id, submitted_message_id, 2)]

            await db.execute(text(f"DROP TRIGGER IF EXISTS {trigger_name}"))
            await db.commit()
            if cache_failure == "window_insert":
                assert await refresh_chat_history_cache(db, uid=account_uid)
                refreshed_tokens = await _tokens_for_uid(db, account_uid)
                assert {token.message_id for token in refreshed_tokens} == {old_history[-1].id, submitted_message_id}
                assert "cachefailure" in next(token for token in refreshed_tokens if token.message_id == submitted_message_id).tokens
                windows_result = await db.execute(select(ChatHistorySearchWindow).where(ChatHistorySearchWindow.uid == account_uid))
                assert windows_result.scalars().all() == []

            recalled_history = await chat_history_recall_service.recall(
                db,
                account_uid,
                "sharedanchor",
                top_k=2,
                candidate_k=2,
                before_message_id=submitted_message_id,
                work_id=submitted_work_id,
            )
            assert [(item.message_id, item.content) for item in recalled_history.items] == [
                (old_history[-1].id, old_history[-1].content),
                (old_history[-2].id, old_history[-2].content),
            ]
            assert [item.sparse_rank for item in recalled_history.items] == [1, 2]

            isolated_recall = await chat_history_recall_service.recall(
                db,
                isolated_uid,
                "sharedanchor",
                top_k=1,
                candidate_k=1,
            )
            assert [(item.message_id, item.content) for item in isolated_recall.items] == [(isolated_message.id, isolated_message.content)]


@pytest.mark.asyncio
@pytest.mark.parametrize("merge_mode", ["freeze", "absorb"])
async def test_merged_chat_search_window_keeps_its_boundary_and_candidate_history(
    chat_history_db: AsyncSession,
    merge_mode: str,
) -> None:
    db = chat_history_db
    await _seed_account(
        db,
        uid="merged-window-account",
        username="merged_window_account",
        profiles={90: 2, 91: 1},
        sessions={"merged-window-primary": 90, "merged-window-roll": 91},
    )
    await _seed_account(
        db,
        uid="merged-window-isolated-account",
        username="merged_window_isolated_account",
        profiles={92: 1},
        sessions={"merged-window-isolated": 92},
    )
    history = [
        await _create_message(
            db,
            uid="merged-window-account",
            session_id="merged-window-primary",
            profile_id=90,
            content=content,
        )
        for content in (
            "historic context record one",
            "historic context record two",
            "historic context record three",
            "historic context record four",
            "historic context record five",
            "historic context record six",
            "archiveanchor rareanchor historic result",
            "archiveanchor common historic result",
        )
    ]
    isolated_message = await _create_message(
        db,
        uid="merged-window-isolated-account",
        session_id="merged-window-isolated",
        profile_id=92,
        content="isolationmarker private account history",
    )
    manager = SessionReplyQueueManager()
    primary_profile = await db.get(Profile, 90)
    assert primary_profile is not None

    async def _enqueue_question(question: str, candidate_k: int) -> tuple[int, SessionReplyWorkItem]:
        await _set_profile_candidate_k(db, 90, candidate_k)
        message, work = await manager.enqueue_foreground_message(
            db,
            uid="merged-window-account",
            session_id="merged-window-primary",
            profile=primary_profile,
            message=question,
            attachments=None,
            source="http",
        )
        assert message.id is not None
        assert work.id is not None
        return message.id, work

    worker_id = f"merged-window-{merge_mode}-worker"
    first_input = await _enqueue_question("first queued question", 2)
    question_ids = [first_input[0]]
    if merge_mode == "freeze":
        second_input = await _enqueue_question("second queued question", 4)
        third_input = await _enqueue_question("third queued question", 3)
        question_ids.extend([second_input[0], third_input[0]])

    claimed_work = await session_reply_work_item_crud.claim_next(db, worker_id=worker_id, lease_seconds=300)
    assert claimed_work is not None and claimed_work.id == first_input[1].id
    if merge_mode == "freeze":
        frozen_input = await manager.freeze_foreground_input(
            db,
            work=claimed_work,
            worker_id=worker_id,
        )
        assert frozen_input[2] == question_ids
    if merge_mode == "absorb":
        assert (await manager.freeze_foreground_input(db, work=claimed_work, worker_id=worker_id))[2] == question_ids
        second_input = await _enqueue_question("second queued question", 4)
        third_input = await _enqueue_question("third queued question", 3)
        question_ids.extend([second_input[0], third_input[0]])
        absorbed_input = await manager.absorb_contiguous_foreground_messages(
            db,
            work_id=claimed_work.id,
            worker_id=worker_id,
        )
        assert absorbed_input is not None
        assert absorbed_input.source_message_ids == tuple(question_ids[1:])

    source_work_items = [second_input[1], third_input[1]]
    assert claimed_work.input_message_ids == question_ids
    assert claimed_work.status == SessionReplyWorkStatus.RUNNING
    for source_work in source_work_items:
        await db.refresh(source_work)
        assert source_work.status == SessionReplyWorkStatus.MERGED
        assert source_work.merged_into_id == claimed_work.id

    windows = list((await db.execute(select(ChatHistorySearchWindow).where(ChatHistorySearchWindow.uid == "merged-window-account"))).scalars().all())
    assert [(window.work_id, window.before_message_id, window.candidate_k) for window in windows] == [(claimed_work.id, question_ids[-1], 4)]

    for profile_id in (90, 91):
        await _set_profile_candidate_k(db, profile_id, 1)
    await db.commit()
    rolling_messages = [
        await _create_message(
            db,
            uid="merged-window-account",
            session_id="merged-window-roll",
            profile_id=91,
            content=f"rolling context record {index}",
        )
        for index in range(1, 4)
    ]
    expected_window_message_ids = {message.id for message in history[-2:]} | set(question_ids[:2])
    token_ids = {token.message_id for token in await _tokens_for_uid(db, "merged-window-account")}
    assert token_ids == expected_window_message_ids | {rolling_messages[-1].id}

    recalled = await chat_history_recall_service.recall(
        db,
        "merged-window-account",
        "rareanchor archiveanchor",
        top_k=2,
        candidate_k=4,
        before_message_id=question_ids[-1],
        work_id=claimed_work.id,
    )
    assert [(item.message_id, item.content) for item in recalled.items] == [(message.id, message.content) for message in history[-2:]]
    assert [item.sparse_rank for item in recalled.items] == [1, 2]

    stored_messages = await _messages_for_uid(db, "merged-window-account")
    stored_ids = {message.id for message in stored_messages}
    assert set(question_ids + [message.id for message in history + rolling_messages]).issubset(stored_ids)
    assert all(message.is_processed for message in stored_messages if message.id in question_ids)
    isolated_recall = await chat_history_recall_service.recall(
        db,
        "merged-window-isolated-account",
        "isolationmarker",
        top_k=1,
        candidate_k=1,
    )
    assert [(item.message_id, item.content) for item in isolated_recall.items] == [(isolated_message.id, isolated_message.content)]
    assert (
        await chat_history_recall_service.recall(
            db,
            "merged-window-account",
            "isolationmarker",
            top_k=1,
            candidate_k=1,
        )
    ).items == ()


@pytest.mark.asyncio
async def test_longterm_recall_returns_chat_history_when_cache_commit_fails(database_factory, monkeypatch: pytest.MonkeyPatch) -> None:
    account_uid = "recall-cache-commit-account"
    account_profile_id = 110
    history_session_id = "recall-cache-commit-history"
    current_session_id = "recall-cache-commit-current"
    isolated_uid = "recall-cache-commit-isolated-account"
    isolated_session_id = "recall-cache-commit-isolated"
    isolated_profile_id = 111
    query = "recallcachemarker"
    tokenized_texts = _track_tokenizations(monkeypatch)

    async with database_factory(foreign_keys=True) as factory:
        monkeypatch.setattr(longterm_memory_module, "AsyncSessionLocal", factory)
        async with factory() as db:
            await _seed_account(
                db,
                uid=account_uid,
                username="recall_cache_commit_account",
                profiles={account_profile_id: 5},
                sessions={history_session_id: account_profile_id, current_session_id: account_profile_id},
            )
            await _seed_account(
                db,
                uid=isolated_uid,
                username="recall_cache_commit_isolated_account",
                profiles={isolated_profile_id: 2},
                sessions={isolated_session_id: isolated_profile_id},
            )
            historical_message = await _create_message(
                db,
                uid=account_uid,
                session_id=history_session_id,
                profile_id=account_profile_id,
                content="recallcachemarker historical result",
            )
            isolated_message = await _create_message(
                db,
                uid=isolated_uid,
                session_id=isolated_session_id,
                profile_id=isolated_profile_id,
                content="recallcachemarker private other account",
            )
            boundary_message = await _create_message(
                db,
                uid=account_uid,
                session_id=current_session_id,
                profile_id=account_profile_id,
                content="recallcachemarker current boundary",
            )
            after_boundary_message = await _create_message(
                db,
                uid=account_uid,
                session_id=current_session_id,
                profile_id=account_profile_id,
                content="recallcachemarker after boundary",
            )
            assert historical_message.id is not None and boundary_message.id is not None and after_boundary_message.id is not None
            assert isolated_message.id is not None
            assert historical_message.id < boundary_message.id < after_boundary_message.id
            assert isolated_message.id < boundary_message.id
            profile = await db.get(Profile, account_profile_id)
            assert profile is not None
            cfg = ProfileConfig.model_validate(profile.configs)
            await db.commit()
            work = _active_work(
                uid=account_uid,
                session_id=current_session_id,
                profile_id=account_profile_id,
                sequence_no=1,
                source_id=str(boundary_message.id),
            )
            db.add(work)
            await db.commit()
            assert work.id is not None and work.locked_by is not None
            db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (work.id, work.locked_by)

            baseline_executor = longterm_memory_module.LongTermMemoryExecutor(project_root=".", uid=account_uid)
            baseline_executor.set_config(cfg)
            baseline_executor.set_runtime_context(
                db=db,
                profile=profile,
                session_id=current_session_id,
                source_message_id=boundary_message.id,
            )
            baseline = json.loads(await baseline_executor.execute(operation="recall", query=query))
            assert baseline["current_session_id"] == current_session_id
            assert [(item["content"], item["session_id"]) for item in baseline["chat_history"]] == [(historical_message.content, history_session_id)]
            assert boundary_message.content not in [item["content"] for item in baseline["chat_history"]]
            assert after_boundary_message.content not in [item["content"] for item in baseline["chat_history"]]
            assert isolated_message.content not in [item["content"] for item in baseline["chat_history"]]

            original_messages = await _messages_for_uid(db, account_uid)
            original_message_snapshot = [(message.id, message.uid, message.session_id, message.profile_id, message.role, message.type, message.content, message.work_id, message.is_processed) for message in original_messages]
            work_result = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.uid == account_uid).execution_options(populate_existing=True))
            original_work_snapshot = [(work.id, work.session_id, work.profile_id, work.sequence_no, work.source_id, work.status, work.input_message_ids, work.locked_by, work.lock_until) for work in work_result.scalars().all()]
            isolated_tokens = _token_snapshot(await _tokens_for_uid(db, isolated_uid))

            await db.execute(delete(ChatHistorySearchToken).where(ChatHistorySearchToken.uid == account_uid))
            await db.commit()
            tokenized_texts.clear()

            commit_failures: list[bool] = []

            class _FailingCacheCommitSession(AsyncSession):
                async def commit(self) -> None:
                    if self.info.get("fail_chat_cache_commit"):
                        commit_failures.append(True)
                        raise OperationalError(
                            "forced chat cache commit failure",
                            None,
                            RuntimeError("forced chat cache commit failure"),
                        )
                    await super().commit()

            failing_factory = async_sessionmaker(
                factory.kw["bind"],
                class_=_FailingCacheCommitSession,
                expire_on_commit=False,
            )
            monkeypatch.setattr(longterm_memory_module, "AsyncSessionLocal", failing_factory)
            original_get_chat_tokens = search_token_crud.get_chat_tokens

            async def _mark_chat_cache_commit_failure(db_session: AsyncSession, **kwargs):
                db_session.info["fail_chat_cache_commit"] = True
                return await original_get_chat_tokens(db_session, **kwargs)

            monkeypatch.setattr(search_token_crud, "get_chat_tokens", _mark_chat_cache_commit_failure)

            failing_executor = longterm_memory_module.LongTermMemoryExecutor(project_root=".", uid=account_uid)
            failing_executor.set_config(cfg)
            failing_executor.set_runtime_context(
                db=db,
                profile=profile,
                session_id=current_session_id,
                source_message_id=boundary_message.id,
            )
            failed_recall = json.loads(await failing_executor.execute(operation="recall", query=query))

            assert commit_failures == [True]
            assert failed_recall == baseline
            assert failed_recall["current_session_id"] == current_session_id
            assert failed_recall["chat_history"]
            assert [(item["content"], item["session_id"]) for item in failed_recall["chat_history"]] == [(historical_message.content, history_session_id)]
            assert historical_message.content in tokenized_texts
            assert await _tokens_for_uid(db, account_uid) == []
            assert _token_snapshot(await _tokens_for_uid(db, isolated_uid)) == isolated_tokens

            unchanged_messages = await _messages_for_uid(db, account_uid)
            assert [(message.id, message.uid, message.session_id, message.profile_id, message.role, message.type, message.content, message.work_id, message.is_processed) for message in unchanged_messages] == original_message_snapshot
            unchanged_work_result = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.uid == account_uid).execution_options(populate_existing=True))
            assert [(work.id, work.session_id, work.profile_id, work.sequence_no, work.source_id, work.status, work.input_message_ids, work.locked_by, work.lock_until) for work in unchanged_work_result.scalars().all()] == original_work_snapshot

            committed_message = await _create_message(
                db,
                uid=account_uid,
                session_id=current_session_id,
                profile_id=account_profile_id,
                content="main business session remains writable",
            )
            await db.commit()
            assert committed_message.id is not None
            await db.refresh(committed_message)
            assert committed_message.content == "main business session remains writable"


@pytest.mark.asyncio
@pytest.mark.parametrize("wal", [False, True], ids=["rollback-journal", "wal"])
@pytest.mark.parametrize("conflict_location", ["token_fill", "window_cleanup"], ids=["token-fill", "window-cleanup"])
async def test_longterm_recall_rebuilds_busy_chat_cache_transaction(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    wal: bool,
    conflict_location: str,
) -> None:
    """Verify a busy chat-cache transaction retries with fresh data and preserves the caller transaction."""
    uid = f"busy-cache-{int(wal)}-{conflict_location}"
    username = f"busy_cache_{int(wal)}_{conflict_location}"
    profile_id = 130
    history_session_id = f"{uid}-history"
    current_session_id = f"{uid}-current"
    pending_uid = f"{uid}-pending"
    history_content = "lockmarker original history"
    updated_history_content = "lockmarker updated history"
    boundary_content = "current boundary"

    async with database_factory(
        foreign_keys=True,
        wal=wal,
        name=f"{uid}.sqlite3",
    ) as factory:
        monkeypatch.setattr(longterm_memory_module, "AsyncSessionLocal", factory)
        engine = factory.kw["bind"]
        sqlite_errorcodes: list[int] = []

        def _collect_sqlite_error(exception_context) -> None:
            """Collect native SQLite error codes emitted by the engine."""
            error_code = getattr(exception_context.original_exception, "sqlite_errorcode", None)
            if isinstance(error_code, int):
                sqlite_errorcodes.append(error_code)

        event.listen(engine.sync_engine, "handle_error", _collect_sqlite_error)
        gate_started = asyncio.Event()
        gate_release = asyncio.Event()
        recall_task = None

        try:
            async with factory() as db:
                await _seed_account(
                    db,
                    uid=uid,
                    username=username,
                    profiles={profile_id: 2},
                    sessions={history_session_id: profile_id, current_session_id: profile_id},
                )
                profile = await db.get(Profile, profile_id)
                assert profile is not None
                cfg = ProfileConfig.model_validate(profile.configs)
                await db.commit()

                historical_message = await _create_message(
                    db,
                    uid=uid,
                    session_id=history_session_id,
                    profile_id=profile_id,
                    content=history_content,
                )
                boundary_message = await _create_message(
                    db,
                    uid=uid,
                    session_id=current_session_id,
                    profile_id=profile_id,
                    content=boundary_content,
                )
                assert historical_message.id is not None and boundary_message.id is not None
                historical_message_id = historical_message.id
                boundary_message_id = boundary_message.id
                assert historical_message_id < boundary_message_id
                await db.commit()

                if conflict_location == "token_fill":
                    await db.execute(delete(ChatHistorySearchToken).where(ChatHistorySearchToken.uid == uid))
                    await db.commit()

                pending_user = User(uid=pending_uid, username=f"{pending_uid}-name")
                db.add(pending_user)
                assert pending_user in db.new

                executor = longterm_memory_module.LongTermMemoryExecutor(project_root=".", uid=uid)
                executor.set_config(cfg)
                executor.set_runtime_context(
                    db=db,
                    profile=profile,
                    session_id=current_session_id,
                    source_message_id=boundary_message_id,
                )

                if conflict_location == "token_fill":
                    original_get_chat_tokens = search_token_crud.get_chat_tokens

                    async def _get_chat_tokens_with_gate(db_session: AsyncSession, **kwargs):
                        """Pause after the first token-cache read so another session can update history."""
                        if gate_started.is_set():
                            return await original_get_chat_tokens(db_session, **kwargs)
                        tokens = await original_get_chat_tokens(db_session, **kwargs)
                        gate_started.set()
                        await gate_release.wait()
                        return tokens

                    monkeypatch.setattr(search_token_crud, "get_chat_tokens", _get_chat_tokens_with_gate)

                if conflict_location == "window_cleanup":
                    original_list_chat_profiles = search_token_crud.list_chat_profiles

                    async def _list_chat_profiles_with_gate(db_session: AsyncSession, *, uid: str) -> list[dict]:
                        """Pause after the first profile read before chat-cache window cleanup writes."""
                        if gate_started.is_set():
                            return await original_list_chat_profiles(db_session, uid=uid)
                        profiles = await original_list_chat_profiles(db_session, uid=uid)
                        gate_started.set()
                        await gate_release.wait()
                        return profiles

                    monkeypatch.setattr(search_token_crud, "list_chat_profiles", _list_chat_profiles_with_gate)

                recall_task = asyncio.create_task(executor.execute(operation="recall", query="lockmarker"))
                await asyncio.wait_for(gate_started.wait(), timeout=10)

                async with factory() as competing_db:
                    result = await competing_db.execute(update(Message).where(Message.id == historical_message_id, Message.uid == uid).values(content=updated_history_content))
                    assert result.rowcount == 1
                    if wal:
                        await competing_db.commit()
                        gate_release.set()
                    if not wal:
                        gate_release.set()
                        await competing_db.commit()

                recall_payload = json.loads(await asyncio.wait_for(recall_task, timeout=15))
                assert recall_payload["current_session_id"] == current_session_id
                assert [(item["content"], item["session_id"]) for item in recall_payload["chat_history"]] == [(updated_history_content, history_session_id)]
                assert boundary_content not in [item["content"] for item in recall_payload["chat_history"]]
                assert history_content not in [item["content"] for item in recall_payload["chat_history"]]

                busy_error_codes = [code for code in sqlite_errorcodes if code & 0xFF == sqlite3.SQLITE_BUSY]
                assert busy_error_codes
                if wal:
                    assert sqlite3.SQLITE_BUSY_SNAPSHOT in busy_error_codes

                assert pending_user in db.new
                await db.rollback()

            async with factory() as verify_db:
                tokens = await _tokens_for_uid(verify_db, uid)
                token_by_message_id = {token.message_id: token for token in tokens}
                assert set(token_by_message_id) == {historical_message_id, boundary_message_id}
                historical_token = token_by_message_id[historical_message_id]
                assert (historical_token.content_hash, historical_token.tokens) == (
                    sha256(updated_history_content.encode("utf-8")).hexdigest(),
                    ["lockmarker", "updated", "history"],
                )
                messages = await _messages_for_uid(verify_db, uid)
                assert [(message.id, message.session_id, message.content) for message in messages] == [
                    (historical_message_id, history_session_id, updated_history_content),
                    (boundary_message_id, current_session_id, boundary_content),
                ]
                assert await verify_db.get(User, pending_uid) is None
        finally:
            gate_release.set()
            try:
                if recall_task is not None and not recall_task.done():
                    recall_task.cancel()
                if recall_task is not None:
                    await asyncio.wait_for(asyncio.gather(recall_task, return_exceptions=True), timeout=10)
            finally:
                event.remove(engine.sync_engine, "handle_error", _collect_sqlite_error)


@pytest.mark.asyncio
async def test_longterm_recall_preserves_calculated_history_when_busy_retries_exhausted(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 BUSY 重试耗尽后仍返回历史，并在后续召回中重建缓存。"""
    uid = "busy-retry-exhausted-account"
    username = "busy_retry_exhausted_account"
    profile_id = 140
    history_session_id = "busy-retry-exhausted-history"
    current_session_id = "busy-retry-exhausted-current"
    history_content = "retryexhausted historical result"
    boundary_content = "retryexhausted current boundary"
    query = "retryexhausted"
    get_chat_tokens_sessions: list[AsyncSession] = []

    async with database_factory(foreign_keys=True, wal=True) as factory:
        monkeypatch.setattr(longterm_memory_module, "AsyncSessionLocal", factory)

        async with factory() as preparation_db:
            await _seed_account(
                preparation_db,
                uid=uid,
                username=username,
                profiles={profile_id: 2},
                sessions={history_session_id: profile_id, current_session_id: profile_id},
            )
            historical_message = await _create_message(
                preparation_db,
                uid=uid,
                session_id=history_session_id,
                profile_id=profile_id,
                content=history_content,
            )
            boundary_message = await _create_message(
                preparation_db,
                uid=uid,
                session_id=current_session_id,
                profile_id=profile_id,
                content=boundary_content,
            )
            assert historical_message.id is not None and boundary_message.id is not None
            historical_message_id = historical_message.id
            boundary_message_id = boundary_message.id
            assert historical_message_id < boundary_message_id
            await preparation_db.execute(delete(ChatHistorySearchToken).where(ChatHistorySearchToken.uid == uid))
            await preparation_db.commit()
            profile = await preparation_db.get(Profile, profile_id)
            assert profile is not None
            cfg = ProfileConfig.model_validate(profile.configs)

        async with factory() as caller_db:
            executor = longterm_memory_module.LongTermMemoryExecutor(project_root=".", uid=uid)
            executor.set_config(cfg)
            executor.set_runtime_context(
                db=caller_db,
                profile=profile,
                session_id=current_session_id,
                source_message_id=boundary_message_id,
            )
            original_get_chat_tokens = search_token_crud.get_chat_tokens

            async def _get_chat_tokens_with_expired_snapshot(db_session: AsyncSession, **kwargs):
                """在每次缓存读取后用真实并发写入使当前快照失效。"""
                tokens = await original_get_chat_tokens(db_session, **kwargs)
                if kwargs.get("uid") != uid:
                    return tokens
                if any(db_session is session for session in get_chat_tokens_sessions):
                    return tokens
                get_chat_tokens_sessions.append(db_session)
                attempt = len(get_chat_tokens_sessions)
                async with factory() as competing_db:
                    result = await competing_db.execute(update(User).where(User.uid == uid).values(username=f"{username}-{attempt}"))
                    assert result.rowcount == 1
                    await competing_db.commit()
                return tokens

            with monkeypatch.context() as conflict_patch:
                conflict_patch.setattr(longterm_memory_module, "SPARSE_SEARCH_CACHE_ACCOUNT_RETRY_DELAY_SECONDS", 0)
                conflict_patch.setattr(search_token_crud, "get_chat_tokens", _get_chat_tokens_with_expired_snapshot)
                exhausted_payload = json.loads(await asyncio.wait_for(executor.execute(operation="recall", query=query), timeout=15))

            expected_attempts = longterm_memory_module.SPARSE_SEARCH_CACHE_ACCOUNT_RETRY_ATTEMPTS + 1
            assert len(get_chat_tokens_sessions) == expected_attempts
            assert len({id(session) for session in get_chat_tokens_sessions}) == expected_attempts
            assert exhausted_payload["current_session_id"] == current_session_id
            assert [(item["role"], item["content"], item["session_id"]) for item in exhausted_payload["chat_history"]] == [(MessageRole.USER.value, history_content, history_session_id)]
            assert boundary_content not in [item["content"] for item in exhausted_payload["chat_history"]]

            async with factory() as verify_db:
                assert await _tokens_for_uid(verify_db, uid) == []
                assert [(message.id, message.session_id, message.content) for message in await _messages_for_uid(verify_db, uid)] == [
                    (historical_message_id, history_session_id, history_content),
                    (boundary_message_id, current_session_id, boundary_content),
                ]

            normal_payload = json.loads(await asyncio.wait_for(executor.execute(operation="recall", query=query), timeout=15))
            assert normal_payload == exhausted_payload

            async with factory() as verify_db:
                tokens = await _tokens_for_uid(verify_db, uid)
                token_by_message_id = {token.message_id: token for token in tokens}
                assert set(token_by_message_id) == {historical_message_id, boundary_message_id}
                assert token_by_message_id[historical_message_id].content_hash == sha256(history_content.encode("utf-8")).hexdigest()
                assert token_by_message_id[historical_message_id].tokens == ["retryexhausted", "historical", "result"]
                assert token_by_message_id[boundary_message_id].content_hash == sha256(boundary_content.encode("utf-8")).hexdigest()
                assert token_by_message_id[boundary_message_id].tokens == ["retryexhausted", "current", "boundary"]
                assert [(message.id, message.session_id, message.content) for message in await _messages_for_uid(verify_db, uid)] == [
                    (historical_message_id, history_session_id, history_content),
                    (boundary_message_id, current_session_id, boundary_content),
                ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_content",
    [
        r'{"type":"assistant_files","text":"anchor \ud800","files":[]}',
        r'{"type":"assistant_files","text":"anchor \udfff","files":[]}',
    ],
    ids=["lone-high-surrogate", "lone-low-surrogate"],
)
async def test_assistant_json_surrogate_escape_preserves_message_cache_and_enqueue(database_factory, raw_content: str) -> None:
    uid = "surrogate-account"
    session_id = "surrogate-session"
    profile_id = 120
    isolated_uid = "surrogate-isolated-account"
    isolated_content = "anchor private other account"
    request_content = "normal follow-up request"
    visible_text = json.loads(raw_content)["text"]

    async with database_factory(foreign_keys=True) as factory:
        async with factory() as db:
            await _seed_account(db, uid=uid, username="surrogate_account", profiles={profile_id: 2}, sessions={session_id: profile_id})
            await _seed_account(db, uid=isolated_uid, username="surrogate_isolated_account", profiles={121: 2}, sessions={"surrogate-isolated-session": 121})
            isolated_message = await _create_message(db, uid=isolated_uid, session_id="surrogate-isolated-session", profile_id=121, content=isolated_content)
            history_message = await _create_message(db, uid=uid, session_id=session_id, profile_id=profile_id, role=MessageRole.ASSISTANT, content=raw_content)
            assert isolated_message.id is not None
            assert history_message.id is not None
            isolated_message_id = isolated_message.id
            history_message_id = history_message.id

        async with factory() as db:
            stored_history = await db.get(Message, history_message_id)
            assert stored_history is not None
            assert (stored_history.uid, stored_history.session_id, stored_history.role, stored_history.type, stored_history.work_id, stored_history.content) == (
                uid,
                session_id,
                MessageRole.ASSISTANT,
                MessageType.TEXT,
                None,
                raw_content,
            )
            tokens = await _tokens_for_uid(db, uid)
            assert len(tokens) == 1
            assert (tokens[0].message_id, tokens[0].content_hash) == (history_message_id, sha256(visible_text.encode("utf-8", errors="surrogatepass")).hexdigest())
            assert "anchor" in tokens[0].tokens
            isolated_tokens = _token_snapshot(await _tokens_for_uid(db, isolated_uid))
            assert {token[0] for token in isolated_tokens} == {isolated_message_id}

            recalled = await chat_history_recall_service.recall(db, uid, "anchor", top_k=1, candidate_k=2)
            assert [(item.message_id, item.role, item.content) for item in recalled.items] == [(history_message_id, MessageRole.ASSISTANT.value, visible_text)]
            isolated_recall = await chat_history_recall_service.recall(db, isolated_uid, "anchor", top_k=1, candidate_k=2)
            assert [(item.message_id, item.content) for item in isolated_recall.items] == [(isolated_message_id, isolated_content)]

            profile = await db.get(Profile, profile_id)
            assert profile is not None
            message, work, status, events = await SessionReplyQueueManager().submit_user_message(
                db,
                uid=uid,
                session_id=session_id,
                profile=profile,
                message=request_content,
                attachments=None,
                source="http",
                request_id="surrogate-follow-up-request",
                idempotent_http_request=True,
            )
            assert message.id is not None
            assert work.id is not None
            assert (status, events) == ("accepted", [])
            submitted_message_id = message.id
            work_id = work.id

        async with factory() as db:
            stored_messages = await _messages_for_uid(db, uid)
            assert [(row.id, row.role, row.type, row.content, row.work_id) for row in stored_messages] == [
                (history_message_id, MessageRole.ASSISTANT, MessageType.TEXT, raw_content, None),
                (submitted_message_id, MessageRole.USER, MessageType.TEXT, request_content, None),
            ]
            assert stored_messages[-1].is_processed is False
            persisted_work = await db.get(SessionReplyWorkItem, work_id)
            assert persisted_work is not None
            assert (persisted_work.uid, persisted_work.session_id, persisted_work.profile_id) == (uid, session_id, profile_id)
            assert (persisted_work.work_type, persisted_work.source_type, persisted_work.source_id, persisted_work.status) == (
                SessionReplyWorkType.FOREGROUND_REPLY,
                SessionReplySourceType.USER_MESSAGE,
                str(submitted_message_id),
                SessionReplyWorkStatus.READY_FOR_LLM,
            )
            assert {token.message_id for token in await _tokens_for_uid(db, uid)} == {history_message_id, submitted_message_id}
            assert _token_snapshot(await _tokens_for_uid(db, isolated_uid)) == isolated_tokens
            assert [(row.id, row.content) for row in await _messages_for_uid(db, isolated_uid)] == [(isolated_message_id, isolated_content)]
            isolated_work = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.uid == isolated_uid))
            assert isolated_work.scalars().all() == []
