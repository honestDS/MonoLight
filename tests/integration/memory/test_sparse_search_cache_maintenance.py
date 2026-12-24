import asyncio
from collections import Counter
from hashlib import sha256

import chromadb
import pytest
from sqlalchemy import select, text, update

from app.core.constants import SPARSE_SEARCH_CACHE_BATCH_SIZE, SPARSE_SEARCH_TOKENIZER_VERSION
from app.core.crud.retrieval import search_token_crud
from app.core.retrieval import maintenance, token_cache
from app.core.retrieval.maintenance import rebuild_search_token_cache
from app.models.memory.store import LongTermMemoryStore
from app.models.message import Message, MessageRole, MessageType
from app.models.profile import Profile, ProfileConfig
from app.models.retrieval import ChatHistorySearchToken, CollectionSearchToken, SparseSearchCollection
from app.models.session import ChatSession
from app.models.user import User
from app.providers import vector as vector_backend


async def _read_persisted_state(factory):
    async with factory() as db:
        chat_result = await db.execute(select(ChatHistorySearchToken).where(ChatHistorySearchToken.uid == "sparse-cache-user").order_by(ChatHistorySearchToken.message_id))
        active_result = await db.execute(select(CollectionSearchToken).where(CollectionSearchToken.collection_name == "backfill-collection").order_by(CollectionSearchToken.item_id))
        missing_result = await db.execute(select(CollectionSearchToken).where(CollectionSearchToken.collection_name == "missing-collection"))
        message_result = await db.execute(select(Message).where(Message.uid == "sparse-cache-user").order_by(Message.id))
        return (
            list(chat_result.scalars().all()),
            list(active_result.scalars().all()),
            list(missing_result.scalars().all()),
            list(message_result.scalars().all()),
        )


async def _seed_sparse_search_retry_data(factory) -> None:
    accounts = (
        ("a-retry-user", "a_retry_user", 81, "a-retry-session"),
        ("b-healthy-user", "b_healthy_user", 82, "b-healthy-session"),
    )
    async with factory() as db:
        for uid, username, profile_id, _session_id in accounts:
            db.add_all(
                [
                    User(uid=uid, username=username),
                    Profile(
                        id=profile_id,
                        uid=uid,
                        name=f"{username} profile",
                        configs=ProfileConfig.model_validate({"memory": {"enabled": True, "chat_history": {"top_k": 1, "candidate_k": 2}}}).model_dump(mode="json"),
                    ),
                ]
            )
        db.add(
            LongTermMemoryStore(
                uid="a-retry-user",
                active_collection_name="a-retry-collection",
                old_collection_name="b-healthy-collection",
            )
        )
        await db.flush()

        messages = []
        for uid, _username, profile_id, session_id in accounts:
            db.add(
                ChatSession(
                    session_id=session_id,
                    uid=uid,
                    profile_id=profile_id,
                    profile_override_id=profile_id,
                )
            )
            await db.flush()
            for role in (MessageRole.USER, MessageRole.ASSISTANT):
                messages.append(
                    Message(
                        uid=uid,
                        session_id=session_id,
                        profile_id=profile_id,
                        role=role,
                        type=MessageType.TEXT,
                        content=f"legacy {uid} {role.value} message",
                    )
                )
        db.add_all(messages)
        await db.commit()


async def _read_sparse_search_retry_state(factory):
    async with factory() as db:
        chat_result = await db.execute(select(ChatHistorySearchToken).order_by(ChatHistorySearchToken.uid, ChatHistorySearchToken.message_id))
        collection_result = await db.execute(select(CollectionSearchToken).order_by(CollectionSearchToken.collection_name, CollectionSearchToken.item_id))
        message_result = await db.execute(select(Message).order_by(Message.id))
        profile_result = await db.execute(select(Profile).order_by(Profile.id))
        store_result = await db.execute(select(LongTermMemoryStore).order_by(LongTermMemoryStore.uid))
        return (
            [(row.uid, row.message_id, row.content_hash, row.tokenizer_version, tuple(row.tokens)) for row in chat_result.scalars().all()],
            [(row.collection_name, row.item_id, row.content_hash, row.tokenizer_version, tuple(row.tokens)) for row in collection_result.scalars().all()],
            [(row.id, row.uid, row.session_id, row.profile_id, row.role, row.type, row.content, row.work_id) for row in message_result.scalars().all()],
            [(row.id, row.uid, row.configs) for row in profile_result.scalars().all()],
            [(row.uid, row.active_collection_name, row.old_collection_name) for row in store_result.scalars().all()],
        )


@pytest.mark.asyncio
async def test_sparse_search_cache_maintenance_resumes_pages_and_reuses_persisted_tokens(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uid = "sparse-cache-user"
    session_id = "sparse-cache-session"
    profile_id = 71
    batch_size = SPARSE_SEARCH_CACHE_BATCH_SIZE
    item_ids = [f"vector-item-{index:03d}" for index in range(205)]
    documents = [f"unique vector document {index:03d}" for index in range(205)]
    documents[100] = ""
    metadatas = [{"source_index": index} for index in range(205)]
    documents_by_id = dict(zip(item_ids, documents))

    async with database_factory(foreign_keys=True) as factory:
        async with factory() as db:
            profile = Profile(
                id=profile_id,
                uid=uid,
                name="sparse cache profile",
                configs=ProfileConfig.model_validate({"memory": {"enabled": True, "chat_history": {"top_k": 1, "candidate_k": 2}}}).model_dump(mode="json"),
            )
            messages = [
                Message(
                    uid=uid,
                    session_id=session_id,
                    profile_id=profile_id,
                    role=role,
                    type=MessageType.TEXT,
                    content=f"legacy chat message {index}",
                )
                for index, role in enumerate((MessageRole.USER, MessageRole.ASSISTANT, MessageRole.USER, MessageRole.ASSISTANT))
            ]
            db.add_all(
                [
                    User(uid=uid, username="sparse_cache_user"),
                    profile,
                    LongTermMemoryStore(
                        uid=uid,
                        active_collection_name="backfill-collection",
                        old_collection_name="missing-collection",
                    ),
                ]
            )
            await db.flush()
            db.add(
                ChatSession(
                    session_id=session_id,
                    uid=uid,
                    profile_id=profile_id,
                    profile_override_id=profile_id,
                )
            )
            await db.flush()
            db.add_all(messages)
            await db.commit()

        chat_rows, active_rows, missing_rows, stored_messages = await _read_persisted_state(factory)
        assert chat_rows == []
        assert active_rows == []
        assert missing_rows == []
        assert [(message.id, message.content) for message in stored_messages] == [(message.id, message.content) for message in messages]

        stop_event = asyncio.Event()
        vector_calls: list[tuple[str, int, int | None, tuple[str, ...]]] = []
        stop_on_first_second_page = True

        async def _get_collection_items(
            collection_name: str,
            offset: int = 0,
            limit: int | None = None,
            include: list[str] | None = None,
        ) -> dict:
            nonlocal stop_on_first_second_page
            vector_calls.append((collection_name, offset, limit, tuple(include or [])))
            if collection_name == "missing-collection":
                raise chromadb.errors.NotFoundError("collection does not exist")
            if collection_name != "backfill-collection":
                raise AssertionError(f"unexpected collection: {collection_name}")
            if limit is None:
                raise AssertionError("maintenance must request a bounded page")

            end = offset + limit
            if collection_name == "backfill-collection" and offset == batch_size and stop_on_first_second_page:
                stop_event.set()
                stop_on_first_second_page = False
            return {
                "ids": item_ids[offset:end],
                "documents": documents[offset:end],
                "metadatas": metadatas[offset:end],
            }

        monkeypatch.setattr(vector_backend, "async_get_collection_items", _get_collection_items)
        tokenized_contents: list[str] = []
        original_tokenizer = token_cache.tokenize_for_sparse_search

        def _track_tokenization(content: str) -> list[str]:
            tokenized_contents.append(content)
            return original_tokenizer(content)

        monkeypatch.setattr(token_cache, "tokenize_for_sparse_search", _track_tokenization)

        expected_chat_tokenizations = [messages[-1].content, messages[-2].content]
        expected_first_tokenizations = expected_chat_tokenizations + documents[:batch_size]
        await rebuild_search_token_cache(stop_event, session_factory=factory)

        assert stop_event.is_set()
        assert vector_calls == [
            ("backfill-collection", 0, batch_size, ("documents", "metadatas")),
            ("backfill-collection", batch_size, batch_size, ("documents", "metadatas")),
        ]
        assert tokenized_contents == expected_first_tokenizations
        chat_rows, active_rows, missing_rows, stored_messages = await _read_persisted_state(factory)
        assert {row.message_id for row in chat_rows} == {messages[-1].id, messages[-2].id}
        assert {row.item_id for row in active_rows} == set(item_ids[:batch_size])
        assert missing_rows == []
        assert [(message.id, message.content) for message in stored_messages] == [(message.id, message.content) for message in messages]
        assert {row.message_id: row.tokens for row in chat_rows} == {message.id: original_tokenizer(message.content) for message in messages[-2:]}

        stop_event.clear()
        expected_all_tokenizations = list(expected_chat_tokenizations)
        for document in documents:
            if document:
                expected_all_tokenizations.append(document)

        full_page_calls = [
            ("backfill-collection", 0, batch_size, ("documents", "metadatas")),
            ("backfill-collection", batch_size, batch_size, ("documents", "metadatas")),
            ("backfill-collection", batch_size * 2, batch_size, ("documents", "metadatas")),
            ("missing-collection", 0, batch_size, ("documents", "metadatas")),
        ]
        await rebuild_search_token_cache(stop_event, session_factory=factory)

        assert stop_event.is_set() is False
        assert vector_calls == [
            ("backfill-collection", 0, batch_size, ("documents", "metadatas")),
            ("backfill-collection", batch_size, batch_size, ("documents", "metadatas")),
            *full_page_calls,
        ]
        assert tokenized_contents == expected_all_tokenizations
        chat_rows, active_rows, missing_rows, stored_messages = await _read_persisted_state(factory)
        assert {row.message_id for row in chat_rows} == {messages[-1].id, messages[-2].id}
        assert {row.item_id for row in active_rows} == set(item_ids) - {item_ids[100]}
        assert len(active_rows) == 204
        assert missing_rows == []
        assert [(message.id, message.content) for message in stored_messages] == [(message.id, message.content) for message in messages]
        for row in active_rows:
            content = documents_by_id[row.item_id]
            assert row.content_hash == sha256(content.encode("utf-8")).hexdigest()
            assert row.tokenizer_version == SPARSE_SEARCH_TOKENIZER_VERSION
            assert row.tokens == original_tokenizer(content)

        cache_snapshot = (
            {row.message_id: (row.content_hash, row.tokenizer_version, tuple(row.tokens)) for row in chat_rows},
            {row.item_id: (row.content_hash, row.tokenizer_version, tuple(row.tokens)) for row in active_rows},
        )
        await rebuild_search_token_cache(stop_event, session_factory=factory)
        assert tokenized_contents == expected_all_tokenizations
        assert vector_calls == [
            ("backfill-collection", 0, batch_size, ("documents", "metadatas")),
            ("backfill-collection", batch_size, batch_size, ("documents", "metadatas")),
            *full_page_calls,
            *full_page_calls,
        ]
        chat_rows, active_rows, missing_rows, _ = await _read_persisted_state(factory)
        assert missing_rows == []
        assert (
            {row.message_id: (row.content_hash, row.tokenizer_version, tuple(row.tokens)) for row in chat_rows},
            {row.item_id: (row.content_hash, row.tokenizer_version, tuple(row.tokens)) for row in active_rows},
        ) == cache_snapshot

        stale_item_id = item_ids[50]
        async with factory() as db:
            stale_row = await db.get(CollectionSearchToken, ("backfill-collection", stale_item_id))
            assert stale_row is not None
            stale_row.tokenizer_version = 0
            await db.commit()

        tokenized_contents.clear()
        await rebuild_search_token_cache(stop_event, session_factory=factory)
        assert tokenized_contents == [documents_by_id[stale_item_id]]
        assert vector_calls == [
            ("backfill-collection", 0, batch_size, ("documents", "metadatas")),
            ("backfill-collection", batch_size, batch_size, ("documents", "metadatas")),
            *full_page_calls,
            *full_page_calls,
            *full_page_calls,
        ]
        chat_rows, active_rows, missing_rows, _ = await _read_persisted_state(factory)
        assert missing_rows == []
        assert (
            {row.message_id: (row.content_hash, row.tokenizer_version, tuple(row.tokens)) for row in chat_rows},
            {row.item_id: (row.content_hash, row.tokenizer_version, tuple(row.tokens)) for row in active_rows},
        ) == cache_snapshot


@pytest.mark.asyncio
async def test_sparse_search_cache_maintenance_rescans_when_collection_generation_changes(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents_by_collection = {
        "change-scope": [f"original source {index:03d}" for index in range(105)],
        "middle-scope": ["middle source"],
        "z-last-scope": [""],
    }
    original_first = documents_by_collection["change-scope"][0]
    source_changed = False
    vector_calls: list[tuple[str, int, int, tuple[str, ...]]] = []

    async with database_factory(foreign_keys=True) as factory:
        async with factory() as db:
            db.add_all(
                [
                    User(uid="change-user", username="change_user"),
                    User(uid="middle-user", username="middle_user"),
                    User(uid="last-user", username="last_user"),
                ]
            )
            await db.flush()
            db.add_all(
                [
                    LongTermMemoryStore(uid="change-user", active_collection_name="change-scope", old_collection_name="change-scope"),
                    LongTermMemoryStore(uid="middle-user", active_collection_name="middle-scope"),
                    LongTermMemoryStore(uid="last-user", active_collection_name="z-last-scope"),
                ]
            )
            await db.commit()

        async with factory() as db:
            first_page = await search_token_crud.list_source_collections(db, limit=2)
            assert first_page == ["change-scope", "middle-scope"]
            assert await search_token_crud.list_source_collections(db, after_collection=first_page[-1], limit=2) == ["z-last-scope"]

        async def _get_collection_items(
            collection_name: str,
            offset: int = 0,
            limit: int | None = None,
            include: list[str] | None = None,
        ) -> dict:
            nonlocal source_changed
            if limit is None:
                raise AssertionError("maintenance must request a bounded page")
            vector_calls.append((collection_name, offset, limit, tuple(include or [])))
            if collection_name == "change-scope" and offset == 100 and not source_changed:
                async with factory() as db:
                    result = await db.execute(update(SparseSearchCollection).where(SparseSearchCollection.collection_name == collection_name).values(generation=SparseSearchCollection.generation + 1))
                    assert result.rowcount == 1
                    await db.commit()
                documents_by_collection[collection_name][0] = "changed first source"
                source_changed = True

            documents = documents_by_collection[collection_name]
            end = min(offset + limit, len(documents))
            return {
                "ids": [f"item-{index:03d}" for index in range(offset, end)],
                "documents": documents[offset:end],
                "metadatas": [{"source_index": index} for index in range(offset, end)],
            }

        monkeypatch.setattr(vector_backend, "async_get_collection_items", _get_collection_items)
        await rebuild_search_token_cache(asyncio.Event(), session_factory=factory)

        assert source_changed is True
        assert vector_calls == [
            ("change-scope", 0, SPARSE_SEARCH_CACHE_BATCH_SIZE, ("documents", "metadatas")),
            ("change-scope", 100, SPARSE_SEARCH_CACHE_BATCH_SIZE, ("documents", "metadatas")),
            ("change-scope", 0, SPARSE_SEARCH_CACHE_BATCH_SIZE, ("documents", "metadatas")),
            ("change-scope", 100, SPARSE_SEARCH_CACHE_BATCH_SIZE, ("documents", "metadatas")),
            ("middle-scope", 0, SPARSE_SEARCH_CACHE_BATCH_SIZE, ("documents", "metadatas")),
            ("z-last-scope", 0, SPARSE_SEARCH_CACHE_BATCH_SIZE, ("documents", "metadatas")),
        ]
        async with factory() as db:
            result = await db.execute(select(CollectionSearchToken))
            tokens = {(row.collection_name, row.item_id): row for row in result.scalars().all()}

        assert set(tokens) == {("change-scope", f"item-{index:03d}") for index in range(105)} | {("middle-scope", "item-000")}
        for index, content in enumerate(documents_by_collection["change-scope"]):
            row = tokens[("change-scope", f"item-{index:03d}")]
            assert row.content_hash == sha256(content.encode("utf-8")).hexdigest()
            assert row.tokenizer_version == SPARSE_SEARCH_TOKENIZER_VERSION
            assert row.tokens == token_cache.tokenize_for_sparse_search(content)
        first = tokens[("change-scope", "item-000")]
        assert first.content_hash != sha256(original_first.encode("utf-8")).hexdigest()
        assert first.tokens == token_cache.tokenize_for_sparse_search("changed first source")
        middle = tokens[("middle-scope", "item-000")]
        assert middle.content_hash == sha256(b"middle source").hexdigest()
        assert middle.tokens == token_cache.tokenize_for_sparse_search("middle source")


@pytest.mark.parametrize(
    "failure_scope",
    ["account_page", "collection_page", "account_rebuild", "account_cache_write", "collection_rebuild"],
)
@pytest.mark.asyncio
async def test_sparse_search_cache_maintenance_retries_transient_failures_and_reuses_tokens(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    failure_scope: str,
) -> None:
    collection_sources = {
        "a-retry-collection": ("retry-item", "retry collection source"),
        "b-healthy-collection": ("healthy-item", "healthy collection source"),
    }
    vector_calls: list[tuple[str, int, int | None, tuple[str, ...]]] = []
    injected_failures: list[str] = []
    account_token_put_uids: list[str] = []

    async with database_factory(foreign_keys=True) as factory:
        await _seed_sparse_search_retry_data(factory)
        initial_state = await _read_sparse_search_retry_state(factory)
        assert initial_state[0] == []
        assert initial_state[1] == []
        assert len(initial_state[2]) == 4
        assert len(initial_state[3]) == 2
        assert initial_state[4] == [("a-retry-user", "a-retry-collection", "b-healthy-collection")]

        async def _get_collection_items(
            collection_name: str,
            offset: int = 0,
            limit: int | None = None,
            include: list[str] | None = None,
        ) -> dict:
            if limit is None:
                raise AssertionError("maintenance must request a bounded page")
            if tuple(include or []) != ("documents", "metadatas"):
                raise AssertionError("maintenance must request documents and metadata")
            if collection_name not in collection_sources:
                raise AssertionError(f"unexpected collection: {collection_name}")
            vector_calls.append((collection_name, offset, limit, tuple(include or [])))
            if offset > 0:
                return {"ids": [], "documents": [], "metadatas": []}
            item_id, content = collection_sources[collection_name]
            return {"ids": [item_id], "documents": [content], "metadatas": [{"source_index": 0}]}

        original_list_account_uids = search_token_crud.list_account_uids

        async def _list_account_uids_with_failure(db, *, after_uid: str | None = None, limit: int = 100) -> list[str]:
            if not injected_failures:
                injected_failures.append(failure_scope)
                raise RuntimeError("temporary account page failure")
            return await original_list_account_uids(db, after_uid=after_uid, limit=limit)

        original_list_source_collections = search_token_crud.list_source_collections

        async def _list_source_collections_with_failure(
            db,
            *,
            after_collection: str | None = None,
            limit: int = SPARSE_SEARCH_CACHE_BATCH_SIZE,
        ) -> list[str]:
            if not injected_failures:
                injected_failures.append(failure_scope)
                raise RuntimeError("temporary collection page failure")
            return await original_list_source_collections(db, after_collection=after_collection, limit=limit)

        original_refresh_chat_history_cache = maintenance.refresh_chat_history_cache

        async def _refresh_chat_history_cache_with_failure(db, *, uid: str, extra_window=None, strict: bool = False) -> None:
            if uid == "a-retry-user" and not injected_failures:
                injected_failures.append(failure_scope)
                raise RuntimeError("temporary account refresh failure")
            await original_refresh_chat_history_cache(db, uid=uid, extra_window=extra_window, strict=strict)

        original_put_chat_token = search_token_crud.put_chat_token

        async def _put_chat_token_with_failure(
            db,
            *,
            message,
            content_hash: str,
            tokenizer_version: int,
            tokens: list[str],
        ) -> None:
            await original_put_chat_token(
                db,
                message=message,
                content_hash=content_hash,
                tokenizer_version=tokenizer_version,
                tokens=tokens,
            )
            account_token_put_uids.append(message.uid)
            if message.uid == "a-retry-user" and not injected_failures:
                injected_failures.append(failure_scope)
                await db.execute(select(text("missing_sparse_search_cache_column")))

        async def _get_collection_items_with_failure(
            collection_name: str,
            offset: int = 0,
            limit: int | None = None,
            include: list[str] | None = None,
        ) -> dict:
            if collection_name == "a-retry-collection" and offset == 0 and not injected_failures:
                injected_failures.append(failure_scope)
                vector_calls.append((collection_name, offset, limit, tuple(include or [])))
                raise RuntimeError("temporary collection page read failure")
            return await _get_collection_items(collection_name, offset=offset, limit=limit, include=include)

        if failure_scope == "account_page":
            monkeypatch.setattr(search_token_crud, "list_account_uids", _list_account_uids_with_failure)
        if failure_scope == "collection_page":
            monkeypatch.setattr(search_token_crud, "list_source_collections", _list_source_collections_with_failure)
        if failure_scope == "account_rebuild":
            monkeypatch.setattr(maintenance, "refresh_chat_history_cache", _refresh_chat_history_cache_with_failure)
        if failure_scope == "account_cache_write":
            monkeypatch.setattr(search_token_crud, "put_chat_token", _put_chat_token_with_failure)
        if failure_scope == "collection_rebuild":
            monkeypatch.setattr(vector_backend, "async_get_collection_items", _get_collection_items_with_failure)
        if failure_scope != "collection_rebuild":
            monkeypatch.setattr(vector_backend, "async_get_collection_items", _get_collection_items)

        monkeypatch.setattr(maintenance, "SPARSE_SEARCH_CACHE_RETRY_DELAY_SECONDS", 0.001)
        tokenized_contents: list[str] = []
        original_tokenizer = token_cache.tokenize_for_sparse_search

        def _track_tokenization(content: str) -> list[str]:
            tokenized_contents.append(content)
            return original_tokenizer(content)

        monkeypatch.setattr(token_cache, "tokenize_for_sparse_search", _track_tokenization)
        await rebuild_search_token_cache(asyncio.Event(), session_factory=factory)

        assert injected_failures == [failure_scope]
        assert any(call[0] == "b-healthy-collection" for call in vector_calls)
        chat_rows, collection_rows, message_rows, profile_rows, store_rows = await _read_sparse_search_retry_state(factory)
        original_message_rows = initial_state[2]
        expected_chat_rows = {
            (
                uid,
                message_id,
                sha256(content.encode("utf-8")).hexdigest(),
                SPARSE_SEARCH_TOKENIZER_VERSION,
                tuple(original_tokenizer(content)),
            )
            for message_id, uid, _session_id, _profile_id, _role, _message_type, content, _work_id in original_message_rows
        }
        expected_collection_rows = {
            (
                collection_name,
                item_id,
                sha256(content.encode("utf-8")).hexdigest(),
                SPARSE_SEARCH_TOKENIZER_VERSION,
                tuple(original_tokenizer(content)),
            )
            for collection_name, (item_id, content) in collection_sources.items()
        }
        expected_contents = [row[6] for row in original_message_rows]
        expected_contents.extend(content for _item_id, content in collection_sources.values())
        if failure_scope == "account_cache_write":
            expected_contents.extend(row[6] for row in original_message_rows if row[1] == "a-retry-user")

        assert set(chat_rows) == expected_chat_rows
        assert set(collection_rows) == expected_collection_rows
        assert Counter(tokenized_contents) == Counter(expected_contents)
        if failure_scope == "account_cache_write":
            assert account_token_put_uids == [
                "a-retry-user",
                "b-healthy-user",
                "b-healthy-user",
                "a-retry-user",
                "a-retry-user",
            ]
        assert message_rows == original_message_rows
        assert profile_rows == initial_state[3]
        assert store_rows == initial_state[4]


@pytest.mark.asyncio
async def test_sparse_search_cache_maintenance_retries_busy_snapshot_with_new_session(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with database_factory(foreign_keys=True, wal=True) as factory:
        await _seed_sparse_search_retry_data(factory)
        profile_query_completed = asyncio.Event()
        release_profile_query = asyncio.Event()
        profile_query_calls = 0
        original_list_chat_profiles = search_token_crud.list_chat_profiles

        async def _list_chat_profiles_with_pause(db, *, uid: str) -> list[dict]:
            nonlocal profile_query_calls
            profiles = await original_list_chat_profiles(db, uid=uid)
            if uid == "a-retry-user":
                profile_query_calls += 1
                if profile_query_calls == 1:
                    profile_query_completed.set()
                    await release_profile_query.wait()
            return profiles

        async def _get_empty_collection_items(
            collection_name: str,
            offset: int = 0,
            limit: int | None = None,
            include: list[str] | None = None,
        ) -> dict:
            return {"ids": [], "documents": [], "metadatas": []}

        monkeypatch.setattr(search_token_crud, "list_chat_profiles", _list_chat_profiles_with_pause)
        monkeypatch.setattr(vector_backend, "async_get_collection_items", _get_empty_collection_items)
        monkeypatch.setattr(maintenance, "SPARSE_SEARCH_CACHE_ACCOUNT_RETRY_DELAY_SECONDS", 0.001)

        stop_event = asyncio.Event()
        worker = asyncio.create_task(rebuild_search_token_cache(stop_event, session_factory=factory))
        try:
            await asyncio.wait_for(profile_query_completed.wait(), timeout=2)
            async with factory() as db:
                result = await db.execute(update(User).where(User.uid == "a-retry-user").values(username="a_retry_user_updated"))
                assert result.rowcount == 1
                await db.commit()
            release_profile_query.set()
            await asyncio.wait_for(worker, timeout=5)
        finally:
            release_profile_query.set()
            stop_event.set()
            await asyncio.wait_for(worker, timeout=5)

        assert profile_query_calls == 2
        initial_state = await _read_sparse_search_retry_state(factory)
        chat_rows = initial_state[0]
        expected_chat_rows = {
            (
                uid,
                message_id,
                sha256(content.encode("utf-8")).hexdigest(),
                SPARSE_SEARCH_TOKENIZER_VERSION,
                tuple(token_cache.tokenize_for_sparse_search(content)),
            )
            for message_id, uid, _session_id, _profile_id, _role, _message_type, content, _work_id in initial_state[2]
        }
        assert set(chat_rows) == expected_chat_rows

        async with factory() as db:
            username = await db.scalar(select(User.username).where(User.uid == "a-retry-user"))
        assert username == "a_retry_user_updated"


@pytest.mark.asyncio
async def test_sparse_search_cache_maintenance_stop_event_exits_retry_wait(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collection_sources = {
        "a-retry-collection": ("retry-item", "retry collection source"),
        "b-healthy-collection": ("healthy-item", "healthy collection source"),
    }

    async with database_factory(foreign_keys=True) as factory:
        await _seed_sparse_search_retry_data(factory)
        monkeypatch.setattr(maintenance, "SPARSE_SEARCH_CACHE_RETRY_DELAY_SECONDS", 1)
        failure_ready = asyncio.Event()
        release_failure = asyncio.Event()
        retry_waiting = asyncio.Event()
        stop_event = asyncio.Event()
        account_page_calls = 0

        async def _list_account_uids_with_failure(db, *, after_uid: str | None = None, limit: int = 100) -> list[str]:
            nonlocal account_page_calls
            account_page_calls += 1
            failure_ready.set()
            await release_failure.wait()
            raise RuntimeError("persistent account page failure")

        async def _get_collection_items(
            collection_name: str,
            offset: int = 0,
            limit: int | None = None,
            include: list[str] | None = None,
        ) -> dict:
            if limit is None:
                raise AssertionError("maintenance must request a bounded page")
            if collection_name not in collection_sources:
                raise AssertionError(f"unexpected collection: {collection_name}")
            if offset > 0:
                return {"ids": [], "documents": [], "metadatas": []}
            item_id, content = collection_sources[collection_name]
            return {"ids": [item_id], "documents": [content], "metadatas": [{"source_index": 0}]}

        original_stop_wait = stop_event.wait

        async def _observe_retry_wait() -> bool:
            retry_waiting.set()
            return await original_stop_wait()

        monkeypatch.setattr(search_token_crud, "list_account_uids", _list_account_uids_with_failure)
        monkeypatch.setattr(vector_backend, "async_get_collection_items", _get_collection_items)
        monkeypatch.setattr(stop_event, "wait", _observe_retry_wait)
        worker = asyncio.create_task(rebuild_search_token_cache(stop_event, session_factory=factory))

        try:
            await asyncio.wait_for(failure_ready.wait(), timeout=2)
            release_failure.set()
            await asyncio.wait_for(retry_waiting.wait(), timeout=2)
            stop_event.set()
            await asyncio.wait_for(worker, timeout=1)
        finally:
            release_failure.set()
            stop_event.set()
            if not worker.done():
                await asyncio.wait_for(worker, timeout=2)

        assert account_page_calls == 1
