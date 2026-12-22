import asyncio
import hashlib
from collections.abc import Sequence
from typing import Any

import pytest
from sqlalchemy import delete, event, select, text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.constants import SPARSE_SEARCH_TOKENIZER_VERSION
from app.core.retrieval import collection_index, hybrid, sparse, token_cache
from app.core.retrieval.schemas import RetrievalChunk
from app.models.retrieval import CollectionSearchToken, SparseSearchCollection

_TOKEN_CACHE_TABLES = (SparseSearchCollection.__table__, CollectionSearchToken.__table__)


class _InMemoryVectorBackend:
    def __init__(self) -> None:
        self.collections: dict[str, dict[str, dict[str, Any]]] = {}
        self.upsert_calls: list[tuple[str, list[str], list[str], int]] = []
        self.delete_collection_calls: list[str] = []
        self.delete_item_calls: list[tuple[str, list[str]]] = []
        self.delete_orphan_calls: list[tuple[str, set[str]]] = []
        self.fail_upsert = False

    async def upsert(
        self,
        collection_name: str,
        item_ids: Sequence[str],
        documents: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Sequence[dict[str, Any]],
        batch_size: int = 100,
    ) -> int:
        self.upsert_calls.append((collection_name, list(item_ids), list(documents), batch_size))
        if self.fail_upsert:
            raise RuntimeError("vector upsert failed")

        collection = self.collections.setdefault(collection_name, {})
        for item_id, document, embedding, metadata in zip(item_ids, documents, embeddings, metadatas):
            collection[item_id] = {
                "document": document,
                "embedding": list(embedding),
                "metadata": dict(metadata),
            }
        return len(item_ids)

    async def delete_collection(self, collection_name: str) -> None:
        self.delete_collection_calls.append(collection_name)
        self.collections.pop(collection_name, None)

    async def delete_collection_if_exists(self, collection_name: str) -> bool:
        self.delete_collection_calls.append(collection_name)
        return self.collections.pop(collection_name, None) is not None

    async def delete_items(self, collection_name: str, ids: Sequence[str], batch_size: int = 100) -> int:
        item_ids = list(ids)
        self.delete_item_calls.append((collection_name, item_ids))
        collection = self.collections.get(collection_name, {})
        for item_id in item_ids:
            collection.pop(item_id, None)
        return len(item_ids)

    async def delete_orphans(self, collection_name: str, valid_item_ids: set[str], batch_size: int = 100) -> int:
        self.delete_orphan_calls.append((collection_name, set(valid_item_ids)))
        collection = self.collections.get(collection_name, {})
        orphan_ids = [item_id for item_id in collection if item_id not in valid_item_ids]
        for item_id in orphan_ids:
            del collection[item_id]
        return len(orphan_ids)


@pytest.fixture
def in_memory_vector_backend(monkeypatch: pytest.MonkeyPatch) -> _InMemoryVectorBackend:
    backend = _InMemoryVectorBackend()
    monkeypatch.setattr(collection_index.vector_backend, "async_upsert_collection_items", backend.upsert)
    monkeypatch.setattr(collection_index.vector_backend, "async_delete_collection", backend.delete_collection)
    monkeypatch.setattr(collection_index.vector_backend, "async_delete_collection_if_exists", backend.delete_collection_if_exists)
    monkeypatch.setattr(collection_index.vector_backend, "async_delete_collection_items", backend.delete_items)
    monkeypatch.setattr(collection_index.vector_backend, "async_delete_orphan_items", backend.delete_orphans)
    return backend


async def _upsert_chunks(collection_name: str, chunks: list[RetrievalChunk], db: AsyncSession) -> int:
    return await collection_index.async_upsert_collection_items(
        collection_name,
        [chunk.id for chunk in chunks],
        [chunk.content for chunk in chunks],
        [[float(index)] for index, _chunk in enumerate(chunks)],
        [chunk.metadata for chunk in chunks],
        db=db,
    )


async def _token_rows(db: AsyncSession, collection_name: str) -> dict[str, CollectionSearchToken]:
    result = await db.execute(select(CollectionSearchToken).where(CollectionSearchToken.collection_name == collection_name).order_by(CollectionSearchToken.item_id).execution_options(populate_existing=True))
    return {token.item_id: token for token in result.scalars().all()}


async def _collection_state(db: AsyncSession, collection_name: str) -> SparseSearchCollection:
    result = await db.execute(select(SparseSearchCollection).where(SparseSearchCollection.collection_name == collection_name).execution_options(populate_existing=True))
    return result.scalar_one()


def _hit_signature(hits: list[sparse.RetrievalHit]) -> list[tuple[str, int | None, float | None, str]]:
    return [(hit.id, hit.sparse_rank, hit.sparse_score, hit.content) for hit in hits]


def test_build_token_payloads_and_bm25_match_fresh_and_cached_corpora() -> None:
    chunks = [
        RetrievalChunk("repeat", "Echo echo 数据 数据"),
        RetrievalChunk("mixed", "Echo 数据 records"),
        RetrievalChunk("english", "phrase phrase records"),
        RetrievalChunk("empty", "!!!"),
    ]

    fresh_corpus, fresh_entries = token_cache.build_token_payloads(chunks, {})
    cached_tokens = {
        entry["item_id"]: CollectionSearchToken(
            collection_name="mixed-language",
            item_id=entry["item_id"],
            content_hash=entry["content_hash"],
            tokenizer_version=entry["tokenizer_version"],
            tokens=entry["tokens"],
        )
        for entry in fresh_entries
    }
    cached_corpus, missing_entries = token_cache.build_token_payloads(chunks, cached_tokens)

    assert fresh_corpus[0].count("echo") == 2
    assert fresh_corpus[-1] == []
    assert [entry["item_id"] for entry in fresh_entries] == [chunk.id for chunk in chunks]
    assert missing_entries == []
    assert cached_corpus == fresh_corpus

    for query in ("echo echo 数据", "数据 records", "phrase phrase"):
        direct_hits = sparse.bm25_search(query, chunks, top_k=4)
        fresh_hits = sparse.bm25_search(query, chunks, top_k=4, tokenized_corpus=fresh_corpus)
        cached_hits = sparse.bm25_search(query, chunks, top_k=4, tokenized_corpus=cached_corpus)

        assert _hit_signature(fresh_hits) == _hit_signature(direct_hits)
        assert _hit_signature(cached_hits) == _hit_signature(direct_hits)


@pytest.mark.asyncio
async def test_collection_upserts_persist_reuse_rebuild_and_isolate_tokens(
    database_factory,
    in_memory_vector_backend: _InMemoryVectorBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with database_factory(tables=_TOKEN_CACHE_TABLES, foreign_keys=True) as factory:
        async with factory() as db:
            tokenized_contents: list[str] = []
            original_tokenizer = token_cache.tokenize_for_sparse_search

            def _counted_tokenizer(content: str) -> list[str]:
                tokenized_contents.append(content)
                return original_tokenizer(content)

            monkeypatch.setattr(token_cache, "tokenize_for_sparse_search", _counted_tokenizer)

            initial_chunks = [
                RetrievalChunk("shared", "alpha alpha orange"),
                RetrievalChunk("stable", "beta beta orange"),
                RetrievalChunk("empty", ""),
            ]
            assert await _upsert_chunks("alpha", initial_chunks, db) == len(initial_chunks)
            await db.commit()

            initial_rows = await _token_rows(db, "alpha")
            assert set(initial_rows) == {chunk.id for chunk in initial_chunks}
            assert initial_rows["empty"].tokens == []
            assert tokenized_contents == [chunk.content for chunk in initial_chunks]

            initial_generation = await collection_index.collection_cache_generation("alpha", db=db)
            assert isinstance(initial_generation, int) and initial_generation > 0
            cached_corpus = await collection_index.load_collection_token_corpus(
                "alpha",
                initial_chunks,
                generation=initial_generation,
                db=db,
            )
            assert tokenized_contents == [chunk.content for chunk in initial_chunks]
            cached_hits = sparse.bm25_search("alpha alpha", initial_chunks, top_k=3, tokenized_corpus=cached_corpus)
            assert [(hit.id, hit.content) for hit in cached_hits] == [("shared", "alpha alpha orange")]

            assert await _upsert_chunks("alpha", initial_chunks, db) == len(initial_chunks)
            await db.commit()
            assert tokenized_contents == [chunk.content for chunk in initial_chunks]
            assert (await _collection_state(db, "alpha")).generation > initial_generation
            assert set(await _token_rows(db, "alpha")) == {chunk.id for chunk in initial_chunks}

            updated_chunks = [
                initial_chunks[0],
                RetrievalChunk("stable", "beta revised revised"),
                initial_chunks[2],
            ]
            assert await _upsert_chunks("alpha", updated_chunks, db) == len(updated_chunks)
            await db.commit()
            assert tokenized_contents[-1:] == [updated_chunks[1].content]
            assert len(tokenized_contents) == len(initial_chunks) + 1

            updated_generation = await collection_index.collection_cache_generation("alpha", db=db)
            updated_corpus = await collection_index.load_collection_token_corpus(
                "alpha",
                updated_chunks,
                generation=updated_generation,
                db=db,
            )
            revised_hits = sparse.bm25_search("revised revised", updated_chunks, top_k=3, tokenized_corpus=updated_corpus)
            assert [(hit.id, hit.content) for hit in revised_hits] == [("stable", "beta revised revised")]
            assert len(tokenized_contents) == len(initial_chunks) + 1

            rows_before_version_change = await _token_rows(db, "alpha")
            stable_tokens = list(rows_before_version_change["stable"].tokens)
            rows_before_version_change["shared"].tokenizer_version = SPARSE_SEARCH_TOKENIZER_VERSION + 1
            await db.commit()
            tokenized_contents.clear()

            assert await _upsert_chunks("alpha", updated_chunks, db) == len(updated_chunks)
            await db.commit()
            version_rows = await _token_rows(db, "alpha")
            assert tokenized_contents == [updated_chunks[0].content]
            assert version_rows["shared"].tokenizer_version == SPARSE_SEARCH_TOKENIZER_VERSION
            assert version_rows["stable"].tokens == stable_tokens
            assert version_rows["empty"].tokens == []

            beta_chunks = [RetrievalChunk("shared", "gamma isolated collection")]
            assert await _upsert_chunks("beta", beta_chunks, db) == 1
            await db.commit()
            beta_rows = await _token_rows(db, "beta")
            alpha_rows = await _token_rows(db, "alpha")
            assert beta_rows["shared"].tokens != alpha_rows["shared"].tokens
            assert tokenized_contents[-1:] == [beta_chunks[0].content]

            beta_generation = await collection_index.collection_cache_generation("beta", db=db)
            beta_corpus = await collection_index.load_collection_token_corpus("beta", beta_chunks, generation=beta_generation, db=db)
            beta_hits = sparse.bm25_search("gamma", beta_chunks, top_k=1, tokenized_corpus=beta_corpus)
            assert [(hit.id, hit.content) for hit in beta_hits] == [("shared", "gamma isolated collection")]


@pytest.mark.asyncio
async def test_item_and_orphan_deletions_only_remove_tokens_from_target_collection(
    database_factory,
    in_memory_vector_backend: _InMemoryVectorBackend,
) -> None:
    async with database_factory(tables=_TOKEN_CACHE_TABLES, foreign_keys=True) as factory:
        async with factory() as db:
            alpha_chunks = [
                RetrievalChunk("x", "alpha first"),
                RetrievalChunk("y", "alpha second"),
                RetrievalChunk("z", "alpha orphan"),
            ]
            beta_chunks = [RetrievalChunk("x", "beta retained")]
            await _upsert_chunks("alpha", alpha_chunks, db)
            await _upsert_chunks("beta", beta_chunks, db)
            await db.commit()

            assert await collection_index.async_delete_collection_items("alpha", ["x"], db=db) == 1
            await db.commit()
            assert set(await _token_rows(db, "alpha")) == {"y", "z"}
            assert set(await _token_rows(db, "beta")) == {"x"}
            assert set(in_memory_vector_backend.collections["alpha"]) == {"y", "z"}
            assert set(in_memory_vector_backend.collections["beta"]) == {"x"}

            state_before_empty_delete = await _collection_state(db, "alpha")
            generation_before_empty_delete = state_before_empty_delete.generation
            vector_delete_calls_before_empty_delete = len(in_memory_vector_backend.delete_item_calls)
            assert await collection_index.async_delete_collection_items("alpha", [], db=db) == 0
            assert (await _collection_state(db, "alpha")).generation == generation_before_empty_delete
            assert len(in_memory_vector_backend.delete_item_calls) == vector_delete_calls_before_empty_delete
            assert set(await _token_rows(db, "alpha")) == {"y", "z"}

            assert await collection_index.async_delete_orphan_items("alpha", {"y"}, db=db) == 1
            await db.commit()
            assert set(await _token_rows(db, "alpha")) == {"y"}
            assert set(await _token_rows(db, "beta")) == {"x"}
            assert set(in_memory_vector_backend.collections["alpha"]) == {"y"}
            assert set(in_memory_vector_backend.collections["beta"]) == {"x"}


@pytest.mark.asyncio
@pytest.mark.parametrize("deletion_kind", ["item", "orphan"])
@pytest.mark.parametrize("external_delete_fails", [False, True], ids=["backend-success", "backend-error"])
async def test_deletions_remove_tokens_refilled_during_external_delete(
    database_factory,
    in_memory_vector_backend: _InMemoryVectorBackend,
    monkeypatch: pytest.MonkeyPatch,
    deletion_kind: str,
    external_delete_fails: bool,
) -> None:
    collection_name = f"delete-race-{deletion_kind}"
    other_collection_name = "delete-race-other"
    target_chunks = [
        RetrievalChunk("keep", "steady orchard baseline"),
        RetrievalChunk("victim", "vanishing quasar target"),
    ]
    other_chunks = [RetrievalChunk("other", "unrelated lantern archive")]

    async with database_factory(tables=_TOKEN_CACHE_TABLES, foreign_keys=True) as factory:
        monkeypatch.setattr(collection_index, "AsyncSessionLocal", factory)
        async with factory.begin() as db:
            await _upsert_chunks(collection_name, target_chunks, db)
            await _upsert_chunks(other_collection_name, other_chunks, db)

        async with factory() as db:
            initial_generation = await collection_index.collection_cache_generation(collection_name, db=db)
            initial_rows = await _token_rows(db, collection_name)
            initial_other_rows = await _token_rows(db, other_collection_name)
        assert initial_generation is not None
        keep_tokens = list(initial_rows["keep"].tokens)
        other_tokens = list(initial_other_rows["other"].tokens)

        intermediate_generations: list[int] = []
        intermediate_hits: list[list[str]] = []

        async def _query_during_delete(name: str) -> None:
            generation = await collection_index.collection_cache_generation(name)
            assert generation is not None
            corpus = await collection_index.load_collection_token_corpus(name, target_chunks, generation=generation)
            async with factory() as db:
                refilled_rows = await _token_rows(db, name)
            assert refilled_rows["victim"].tokens == corpus[1]
            hits = sparse.bm25_search("quasar", target_chunks, top_k=2, tokenized_corpus=corpus)
            intermediate_generations.append(generation)
            intermediate_hits.append([hit.id for hit in hits])

        original_delete_items = collection_index.vector_backend.async_delete_collection_items
        original_delete_orphans = collection_index.vector_backend.async_delete_orphan_items

        async def _delete_items_with_interleaved_query(
            name: str,
            ids: Sequence[str],
            batch_size: int = 100,
        ) -> int:
            await asyncio.wait_for(_query_during_delete(name), timeout=3)
            if external_delete_fails:
                raise RuntimeError("external vector deletion failed")
            return await original_delete_items(name, ids, batch_size)

        async def _delete_orphans_with_interleaved_query(
            name: str,
            valid_item_ids: set[str],
            batch_size: int = 100,
        ) -> int:
            await asyncio.wait_for(_query_during_delete(name), timeout=3)
            if external_delete_fails:
                raise RuntimeError("external vector deletion failed")
            return await original_delete_orphans(name, valid_item_ids, batch_size)

        monkeypatch.setattr(collection_index.vector_backend, "async_delete_collection_items", _delete_items_with_interleaved_query)
        monkeypatch.setattr(collection_index.vector_backend, "async_delete_orphan_items", _delete_orphans_with_interleaved_query)

        delete_operation = collection_index.async_delete_collection_items
        delete_args: tuple[Any, ...] = (collection_name, ["victim"])
        if deletion_kind == "orphan":
            delete_operation = collection_index.async_delete_orphan_items
            delete_args = (collection_name, {"keep"})

        if external_delete_fails:
            with pytest.raises(RuntimeError, match="external vector deletion failed"):
                await delete_operation(*delete_args)
        if not external_delete_fails:
            assert await delete_operation(*delete_args) == 1

        assert len(intermediate_generations) == 1
        intermediate_generation = intermediate_generations[0]
        assert intermediate_generation > initial_generation
        assert intermediate_hits == [["victim"]]

        async with factory() as db:
            final_state = await _collection_state(db, collection_name)
            target_rows = await _token_rows(db, collection_name)
            other_rows = await _token_rows(db, other_collection_name)
            assert final_state.deleted is False
            assert final_state.generation == intermediate_generation + 1
            assert set(target_rows) == {"keep"}
            assert target_rows["keep"].tokens == keep_tokens
            assert set(other_rows) == {"other"}
            assert other_rows["other"].tokens == other_tokens

        expected_target_ids = {"keep", "victim"} if external_delete_fails else {"keep"}
        assert set(in_memory_vector_backend.collections[collection_name]) == expected_target_ids
        assert set(in_memory_vector_backend.collections[other_collection_name]) == {"other"}

        late_corpus = await collection_index.load_collection_token_corpus(
            collection_name,
            target_chunks,
            generation=intermediate_generation,
        )
        late_hits = sparse.bm25_search("quasar", target_chunks, top_k=2, tokenized_corpus=late_corpus)
        assert [hit.id for hit in late_hits] == ["victim"]
        async with factory() as db:
            assert set(await _token_rows(db, collection_name)) == {"keep"}


@pytest.mark.asyncio
async def test_stale_generation_loads_cannot_overwrite_upserts_or_resurrect_deleted_tokens(
    database_factory,
    in_memory_vector_backend: _InMemoryVectorBackend,
) -> None:
    async with database_factory(tables=_TOKEN_CACHE_TABLES, foreign_keys=True) as factory:
        async with factory() as db:
            old_chunks = [RetrievalChunk("item", "outdated lizard alpha")]
            await _upsert_chunks("generation-upsert", old_chunks, db)
            await db.commit()
            old_generation = await collection_index.collection_cache_generation("generation-upsert", db=db)

            new_chunks = [RetrievalChunk("item", "current comet beta")]
            await _upsert_chunks("generation-upsert", new_chunks, db)
            await db.commit()
            new_tokens = list((await _token_rows(db, "generation-upsert"))["item"].tokens)

            stale_corpus = await collection_index.load_collection_token_corpus(
                "generation-upsert",
                old_chunks,
                generation=old_generation,
                db=db,
            )
            stale_hits = sparse.bm25_search("lizard", old_chunks, top_k=1, tokenized_corpus=stale_corpus)
            assert [(hit.id, hit.content) for hit in stale_hits] == [("item", "outdated lizard alpha")]
            current_row = (await _token_rows(db, "generation-upsert"))["item"]
            assert current_row.tokens == new_tokens
            assert current_row.tokens != stale_corpus[0]

            deleted_chunks = [RetrievalChunk("victim", "doomed token")]
            await _upsert_chunks("generation-delete", deleted_chunks, db)
            await db.commit()
            generation_before_delete = await collection_index.collection_cache_generation("generation-delete", db=db)

            await collection_index.async_delete_collection("generation-delete", db=db)
            await db.commit()
            deleted_state = await _collection_state(db, "generation-delete")
            assert deleted_state.deleted is True
            assert await _token_rows(db, "generation-delete") == {}

            late_corpus = await collection_index.load_collection_token_corpus(
                "generation-delete",
                deleted_chunks,
                generation=generation_before_delete,
                db=db,
            )
            late_hits = sparse.bm25_search("doomed", deleted_chunks, top_k=1, tokenized_corpus=late_corpus)
            assert [(hit.id, hit.content) for hit in late_hits] == [("victim", "doomed token")]
            assert await _token_rows(db, "generation-delete") == {}
            assert (await _collection_state(db, "generation-delete")).deleted is True
            assert await collection_index.collection_cache_generation("generation-delete", db=db) is None
            assert "generation-delete" not in in_memory_vector_backend.collections


@pytest.mark.asyncio
async def test_failed_external_upsert_rollback_preserves_published_cache_and_generation(
    database_factory,
    in_memory_vector_backend: _InMemoryVectorBackend,
) -> None:
    async with database_factory(tables=_TOKEN_CACHE_TABLES, foreign_keys=True) as factory:
        async with factory() as db:
            original_chunks = [RetrievalChunk("item", "stable persisted content")]
            await _upsert_chunks("rollback", original_chunks, db)
            await db.commit()

            generation_before_failure = await collection_index.collection_cache_generation("rollback", db=db)
            tokens_before_failure = list((await _token_rows(db, "rollback"))["item"].tokens)
            in_memory_vector_backend.fail_upsert = True

            with pytest.raises(RuntimeError, match="vector upsert failed"):
                await _upsert_chunks("rollback", [RetrievalChunk("item", "unpublished replacement")], db)

            await db.rollback()
            state_after_rollback = await _collection_state(db, "rollback")
            tokens_after_rollback = await _token_rows(db, "rollback")
            assert state_after_rollback.generation == generation_before_failure
            assert state_after_rollback.deleted is False
            assert tokens_after_rollback["item"].tokens == tokens_before_failure
            assert in_memory_vector_backend.collections["rollback"]["item"]["document"] == "stable persisted content"

            corpus = await collection_index.load_collection_token_corpus(
                "rollback",
                original_chunks,
                generation=generation_before_failure,
                db=db,
            )
            hits = sparse.bm25_search("stable", original_chunks, top_k=1, tokenized_corpus=corpus)
            assert [(hit.id, hit.content) for hit in hits] == [("item", "stable persisted content")]


@pytest.mark.asyncio
async def test_collection_index_full_lifecycle_uses_short_database_transactions(
    database_factory,
    in_memory_vector_backend: _InMemoryVectorBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collection_name = "lifecycle-scope"
    probe_name = "independent-write-probe"
    other_name = "untouched-scope"
    item_ids = ["item-a", "item-b", "item-c"]
    documents = ["scarlet comet", "cobalt orchard", "amber archive"]
    metadatas = [{"position": index} for index in range(len(item_ids))]

    async with database_factory(tables=_TOKEN_CACHE_TABLES, foreign_keys=True) as factory:
        monkeypatch.setattr(collection_index, "AsyncSessionLocal", factory)
        async with factory.begin() as db:
            db.add_all(
                [
                    SparseSearchCollection(collection_name=probe_name, generation=0, deleted=False),
                    SparseSearchCollection(collection_name=other_name, generation=0, deleted=False),
                ]
            )
            await db.flush()
            db.add(
                CollectionSearchToken(
                    collection_name=other_name,
                    item_id="keep",
                    content_hash="0" * 64,
                    tokenizer_version=SPARSE_SEARCH_TOKENIZER_VERSION,
                    tokens=["untouched"],
                )
            )

        await in_memory_vector_backend.upsert(
            collection_name,
            item_ids,
            documents,
            [[float(index)] for index in range(len(item_ids))],
            metadatas,
        )
        await in_memory_vector_backend.upsert(other_name, ["keep"], ["other scope content"], [[0.0]], [{}])

        tokenized_contents: list[str] = []
        original_tokenizer = token_cache.tokenize_for_sparse_search

        def _spy_tokenizer(content: str) -> list[str]:
            tokenized_contents.append(content)
            return original_tokenizer(content)

        monkeypatch.setattr(token_cache, "tokenize_for_sparse_search", _spy_tokenizer)

        class ExternalCollection:
            def __init__(self, name: str) -> None:
                self.name = name

            def query(self, *, n_results: int, **_kwargs: Any) -> dict[str, list[list[Any]]]:
                rows = list(in_memory_vector_backend.collections[self.name].items())[:n_results]
                return {
                    "ids": [[item_id for item_id, _item in rows]],
                    "documents": [[item["document"] for _item_id, item in rows]],
                    "metadatas": [[item["metadata"] for _item_id, item in rows]],
                    "distances": [[index / 10 for index in range(len(rows))]],
                }

        def _get_items(name: str, include: list[str] | None = None) -> dict[str, list[Any]]:
            rows = list(in_memory_vector_backend.collections[name].items())
            return {
                "ids": [item_id for item_id, _item in rows],
                "documents": [item["document"] for _item_id, item in rows],
                "metadatas": [item["metadata"] for _item_id, item in rows],
            }

        monkeypatch.setattr(hybrid, "get_collection", lambda name: ExternalCollection(name))
        monkeypatch.setattr(hybrid, "get_collection_items", _get_items)

        cold_hits = await hybrid.hybrid_query_collection(collection_name, [0.0], "scarlet cobalt amber", limit=3)
        async with factory() as db:
            cold_tokens = await _token_rows(db, collection_name)
        assert set(cold_tokens) == set(item_ids)
        assert tokenized_contents == documents
        assert [(hit.id, hit.content) for hit in cold_hits] == list(zip(item_ids, documents))
        assert [hit.dense_rank for hit in cold_hits] == [1, 2, 3]
        assert [hit.sparse_rank for hit in cold_hits] == [1, 2, 3]
        assert all(hit.sparse_score is not None and hit.fusion_score is not None for hit in cold_hits)

        hot_hits = await hybrid.hybrid_query_collection(collection_name, [0.0], "scarlet cobalt amber", limit=3)

        def _signature(hits: list[sparse.RetrievalHit]) -> list[tuple]:
            return [(hit.id, hit.content, hit.dense_rank, hit.sparse_rank, hit.sparse_score, hit.fusion_score) for hit in hits]

        assert _signature(hot_hits) == _signature(cold_hits)
        assert tokenized_contents == documents

        async def _bump_probe_generation() -> None:
            async with factory.begin() as probe_db:
                await probe_db.execute(update(SparseSearchCollection).where(SparseSearchCollection.collection_name == probe_name).values(generation=SparseSearchCollection.generation + 1))

        original_upsert = collection_index.vector_backend.async_upsert_collection_items
        original_delete = collection_index.vector_backend.async_delete_collection

        async def _upsert_with_independent_write(*args: Any, **kwargs: Any) -> int:
            await asyncio.wait_for(_bump_probe_generation(), timeout=3)
            return await original_upsert(*args, **kwargs)

        async def _delete_with_independent_write(name: str) -> None:
            await asyncio.wait_for(_bump_probe_generation(), timeout=3)
            await original_delete(name)

        monkeypatch.setattr(collection_index.vector_backend, "async_upsert_collection_items", _upsert_with_independent_write)
        monkeypatch.setattr(collection_index.vector_backend, "async_delete_collection", _delete_with_independent_write)

        updated_document = "cobalt orchid violet"
        tokenized_contents.clear()
        await collection_index.async_upsert_collection_items(
            collection_name,
            [item_ids[1]],
            [updated_document],
            [[1.0]],
            [metadatas[1]],
        )
        updated_hits = await hybrid.hybrid_query_collection(collection_name, [0.0], "violet", limit=3)
        async with factory() as db:
            updated_tokens = await _token_rows(db, collection_name)
            assert set(updated_tokens) == set(item_ids)
            assert "violet" in updated_tokens[item_ids[1]].tokens
            assert (await _collection_state(db, other_name)).deleted is False
            assert set(await _token_rows(db, other_name)) == {"keep"}
        assert tokenized_contents == [updated_document]
        assert (item_ids[1], updated_document) in [(hit.id, hit.content) for hit in updated_hits]

        await collection_index.async_delete_collection(collection_name)
        async with factory() as db:
            assert await _token_rows(db, collection_name) == {}
            assert (await _collection_state(db, collection_name)).deleted is True
            probe_state = await _collection_state(db, probe_name)
            assert probe_state.generation == 2
            assert probe_state.deleted is False
            assert (await _collection_state(db, other_name)).deleted is False
            assert set(await _token_rows(db, other_name)) == {"keep"}
        assert collection_name not in in_memory_vector_backend.collections
        assert other_name in in_memory_vector_backend.collections


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_stage",
    ["generation_read", "corpus_read", "corpus_write", "cache_commit"],
)
async def test_hybrid_query_preserves_fresh_sparse_scores_when_cache_sql_fails(
    database_factory,
    in_memory_vector_backend: _InMemoryVectorBackend,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    collection_name = f"sparse-cache-sql-failure-{failure_stage}"
    chunks = [
        RetrievalChunk("sparse-hit", "quasar quasar comet"),
        RetrievalChunk("dense-first", "orchard evergreen archive"),
        RetrievalChunk("dense-second", "harbor lantern archive"),
    ]
    dense_item_ids = ["dense-first", "dense-second", "sparse-hit"]

    async with database_factory(tables=_TOKEN_CACHE_TABLES, foreign_keys=True) as factory:
        monkeypatch.setattr(collection_index, "AsyncSessionLocal", factory)
        async with factory() as db:
            assert await _upsert_chunks(collection_name, chunks, db) == len(chunks)
            await db.commit()

        class _ExternalCollection:
            def __init__(self, name: str) -> None:
                self.name = name

            def query(self, *, n_results: int, **_kwargs: Any) -> dict[str, list[list[Any]]]:
                rows = [in_memory_vector_backend.collections[self.name][item_id] for item_id in dense_item_ids[:n_results]]
                return {
                    "ids": [[item_id for item_id in dense_item_ids[:n_results]]],
                    "documents": [[item["document"] for item in rows]],
                    "metadatas": [[item["metadata"] for item in rows]],
                    "distances": [[index / 10 for index in range(len(rows))]],
                }

        def _get_items(name: str, include: list[str] | None = None) -> dict[str, list[Any]]:
            rows = list(in_memory_vector_backend.collections[name].items())
            return {
                "ids": [item_id for item_id, _item in rows],
                "documents": [item["document"] for _item_id, item in rows],
                "metadatas": [item["metadata"] for _item_id, item in rows],
            }

        monkeypatch.setattr(hybrid, "get_collection", lambda name: _ExternalCollection(name))
        monkeypatch.setattr(hybrid, "get_collection_items", _get_items)

        baseline_hits = await hybrid.hybrid_query_collection(collection_name, [0.0], "quasar quasar", limit=3)

        def _hybrid_signature(hits: list[sparse.RetrievalHit]) -> list[tuple]:
            return [(hit.id, hit.content, hit.dense_rank, hit.sparse_rank, hit.sparse_score, hit.fusion_score) for hit in hits]

        baseline_signature = _hybrid_signature(baseline_hits)
        assert [hit.id for hit in baseline_hits] == ["sparse-hit", "dense-first", "dense-second"]
        sparse_hit = baseline_hits[0]
        assert sparse_hit.dense_rank == 3
        assert sparse_hit.sparse_rank == 1
        assert sparse_hit.sparse_score is not None and sparse_hit.sparse_score > 0
        assert all(hit.fusion_score is not None for hit in baseline_hits)

        async with factory() as db:
            await db.execute(delete(CollectionSearchToken).where(CollectionSearchToken.collection_name == collection_name))
            await db.commit()
            assert await _token_rows(db, collection_name) == {}

        injected_failures: list[str] = []

        def _operational_error() -> OperationalError:
            return OperationalError("sparse token cache fault injection", {}, RuntimeError(failure_stage))

        target_collection_name = collection_name
        with monkeypatch.context() as fault_patch:
            if failure_stage == "generation_read":
                original_get_state = collection_index.search_token_crud.get_collection_state

                async def _fail_generation_read(db: AsyncSession, *, collection_name: str) -> Any:
                    if collection_name == target_collection_name:
                        injected_failures.append(failure_stage)
                        raise _operational_error()
                    return await original_get_state(db, collection_name=collection_name)

                fault_patch.setattr(collection_index.search_token_crud, "get_collection_state", _fail_generation_read)

            if failure_stage == "corpus_read":
                original_get_tokens = collection_index.search_token_crud.get_collection_tokens

                async def _fail_corpus_read(db: AsyncSession, *, collection_name: str, item_ids: list[str]) -> Any:
                    if collection_name == target_collection_name:
                        injected_failures.append(failure_stage)
                        raise _operational_error()
                    return await original_get_tokens(db, collection_name=collection_name, item_ids=item_ids)

                fault_patch.setattr(collection_index.search_token_crud, "get_collection_tokens", _fail_corpus_read)

            if failure_stage == "corpus_write":
                original_put_tokens = collection_index.search_token_crud.put_collection_tokens

                async def _write_then_fail(db: AsyncSession, *, collection_name: str, entries: list[dict]) -> None:
                    await original_put_tokens(db, collection_name=collection_name, entries=entries)
                    if collection_name == target_collection_name:
                        injected_failures.append(failure_stage)
                        raise _operational_error()

                fault_patch.setattr(collection_index.search_token_crud, "put_collection_tokens", _write_then_fail)

            if failure_stage == "cache_commit":
                original_put_for_commit = collection_index.search_token_crud.put_collection_tokens

                def _fail_marked_cache_commit(session: Any) -> None:
                    if session.info.pop("fail_sparse_cache_commit", False):
                        injected_failures.append(failure_stage)
                        raise _operational_error()

                class _FailingCacheSession(AsyncSession):
                    def __init__(self, *args: Any, **kwargs: Any) -> None:
                        super().__init__(*args, **kwargs)
                        event.listen(self.sync_session, "before_commit", _fail_marked_cache_commit)

                async def _mark_cache_commit_failure(db: AsyncSession, *, collection_name: str, entries: list[dict]) -> None:
                    await original_put_for_commit(db, collection_name=collection_name, entries=entries)
                    if collection_name == target_collection_name:
                        db.info["fail_sparse_cache_commit"] = True

                cache_factory = async_sessionmaker(
                    factory.kw["bind"],
                    class_=_FailingCacheSession,
                    expire_on_commit=False,
                )
                fault_patch.setattr(collection_index.search_token_crud, "put_collection_tokens", _mark_cache_commit_failure)
                fault_patch.setattr(collection_index, "AsyncSessionLocal", cache_factory)

            failed_hits = await hybrid.hybrid_query_collection(collection_name, [0.0], "quasar quasar", limit=3)

        assert injected_failures == [failure_stage]
        assert _hybrid_signature(failed_hits) == baseline_signature
        async with factory() as db:
            assert await _token_rows(db, collection_name) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("pass_db", [True, False], ids=["caller-transaction", "independent-transactions"])
@pytest.mark.parametrize("failure", ["prepare", "finish", "vector_and_finish"])
@pytest.mark.parametrize(
    ("operation_name", "args", "expected_result", "expected_documents"),
    [
        pytest.param(
            "async_upsert_collection_items",
            (["victim"], ["new violet"], [[1.0]], [{}]),
            1,
            {"keep": "steady orchard", "victim": "new violet"},
            id="upsert",
        ),
        pytest.param("async_delete_collection", (), None, {}, id="delete-collection"),
        pytest.param("async_delete_collection_if_exists", (), True, {}, id="delete-collection-if-exists"),
        pytest.param("async_delete_collection_items", (["victim"],), 1, {"keep": "steady orchard"}, id="delete-items"),
        pytest.param("async_delete_orphan_items", ({"keep"},), 1, {"keep": "steady orchard"}, id="delete-orphans"),
    ],
)
async def test_collection_mutations_survive_cache_sql_errors(
    database_factory,
    in_memory_vector_backend: _InMemoryVectorBackend,
    monkeypatch: pytest.MonkeyPatch,
    pass_db: bool,
    failure: str,
    operation_name: str,
    args: tuple[Any, ...],
    expected_result: int | bool | None,
    expected_documents: dict[str, str],
) -> None:
    initial_chunks = [RetrievalChunk("keep", "steady orchard"), RetrievalChunk("victim", "old quasar")]
    other_chunks = [RetrievalChunk("victim", "isolated lantern")]

    async with database_factory(tables=_TOKEN_CACHE_TABLES, foreign_keys=True) as factory:
        monkeypatch.setattr(collection_index, "AsyncSessionLocal", factory)
        async with factory.begin() as db:
            await _upsert_chunks("target", initial_chunks, db)
            await _upsert_chunks("other", other_chunks, db)
            db.add(SparseSearchCollection(collection_name="business", generation=0, deleted=False))

        async with factory() as db:
            other_generation = (await _collection_state(db, "other")).generation
            other_token = (await _token_rows(db, "other"))["victim"]
            other_signature = (other_token.content_hash, other_token.tokenizer_version, list(other_token.tokens))

        cache_method = "advance_collection"
        if failure != "prepare":
            cache_method = "finish_collection_change"
        original_cache_operation = getattr(collection_index.search_token_crud, cache_method)
        injected = False

        async def _fail_cache(db: AsyncSession, *, collection_name: str, **kwargs: Any) -> Any:
            nonlocal injected
            result = await original_cache_operation(db, collection_name=collection_name, **kwargs)
            if collection_name != "target" or injected:
                return result
            try:
                await db.execute(text("SELECT missing_cache_column FROM sparse_search_collection"))
            except OperationalError:
                injected = True
                raise
            return result

        vector_error = RuntimeError("vector operation failed")

        async def _fail_vector(*_args: Any, **_kwargs: Any) -> Any:
            raise vector_error

        operation = getattr(collection_index, operation_name)
        business_write = update(SparseSearchCollection).where(SparseSearchCollection.collection_name == "business").values(generation=SparseSearchCollection.generation + 1)
        async with factory() as db:
            db_kwargs = {}
            if pass_db:
                await db.execute(business_write)
                db_kwargs["db"] = db

            with monkeypatch.context() as fault_patch:
                fault_patch.setattr(collection_index.search_token_crud, cache_method, _fail_cache)
                if failure == "vector_and_finish":
                    fault_patch.setattr(collection_index.vector_backend, operation_name, _fail_vector)
                    with pytest.raises(RuntimeError) as exc_info:
                        await operation("target", *args, **db_kwargs)
                    assert exc_info.value is vector_error
                if failure != "vector_and_finish":
                    assert await operation("target", *args, **db_kwargs) == expected_result

            assert injected
            if not pass_db:
                await db.execute(business_write)
            await db.commit()

        if failure == "vector_and_finish":
            expected_documents = {chunk.id: chunk.content for chunk in initial_chunks}
        target_vectors = in_memory_vector_backend.collections.get("target", {})
        assert {item_id: item["document"] for item_id, item in target_vectors.items()} == expected_documents
        assert in_memory_vector_backend.collections["other"] == {
            "victim": {"document": "isolated lantern", "embedding": [0.0], "metadata": {}},
        }

        async with factory() as db:
            assert (await _collection_state(db, "business")).generation == 1
            other_state = await _collection_state(db, "other")
            assert (other_state.generation, other_state.deleted) == (other_generation, False)
            other_rows = await _token_rows(db, "other")
            assert set(other_rows) == {"victim"}
            other_token = other_rows["victim"]
            assert (other_token.content_hash, other_token.tokenizer_version, other_token.tokens) == other_signature
            generation = await collection_index.collection_cache_generation("target", db=db)

        chunks = [RetrievalChunk(item_id, item["document"]) for item_id, item in target_vectors.items()]
        if generation is None:
            chunks = chunks or [RetrievalChunk("restored", "restored archive")]
            async with factory.begin() as db:
                await _upsert_chunks("target", chunks, db)
            async with factory() as db:
                generation = await collection_index.collection_cache_generation("target", db=db)
        assert generation is not None

        async with factory.begin() as db:
            await db.execute(
                delete(CollectionSearchToken).where(
                    CollectionSearchToken.collection_name == "target",
                    CollectionSearchToken.item_id == chunks[0].id,
                )
            )
            corpus = await collection_index.load_collection_token_corpus("target", chunks, generation=generation, db=db)

        async with factory() as db:
            rows = await _token_rows(db, "target")
            assert corpus == [token_cache.tokenize_for_sparse_search(chunk.content) for chunk in chunks]
            for chunk, tokens in zip(chunks, corpus):
                row = rows[chunk.id]
                assert row.content_hash == hashlib.sha256(chunk.content.encode()).hexdigest()
                assert row.tokenizer_version == SPARSE_SEARCH_TOKENIZER_VERSION
                assert row.tokens == tokens
