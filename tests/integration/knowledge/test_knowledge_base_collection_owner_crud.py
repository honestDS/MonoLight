"""知识库 collection owner CRUD 和基础设施测试。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime

import pytest
import pytest_asyncio
from sqlalchemy import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlmodel import SQLModel, select

from app.core.crud.knowledge.base import knowledge_base_collection_owner_crud
from app.models import KnowledgeBaseCollectionOwner
from app.models.knowledge_base import KnowledgeBase


def _value_for_required_channel_column(column) -> object:
    enum_class = getattr(column.type, "enum_class", None)
    if enum_class is not None:
        return next(iter(enum_class)).value

    try:
        python_type = column.type.python_type
    except (AttributeError, NotImplementedError):
        return "test"

    if python_type is bool:
        return False
    if python_type is int:
        return 1
    if python_type is float:
        return 1.0
    if python_type is datetime:
        return datetime(2026, 8, 23)
    if python_type is bytes:
        return b"test"
    if python_type is dict:
        return {}
    if python_type is list:
        return []
    return f"test-{column.name}"


def _channel_seed_values() -> dict[str, object]:
    channel_table = SQLModel.metadata.tables["channel"]
    values: dict[str, object] = {"id": 1}
    for column in channel_table.columns:
        if column.name == "id" or column.nullable or column.default is not None or column.server_default is not None:
            continue
        values[column.name] = _value_for_required_channel_column(column)
    return values


async def _seed_channel(session_factory: async_sessionmaker[AsyncSession]) -> None:
    channel_table = SQLModel.metadata.tables["channel"]
    async with session_factory() as session:
        await session.execute(insert(channel_table).values(_channel_seed_values()))
        await session.commit()


@pytest_asyncio.fixture()
async def sqlite_database(
    database_factory,
) -> AsyncIterator[tuple[AsyncEngine, async_sessionmaker[AsyncSession]]]:
    async with database_factory(foreign_keys=True) as factory:
        await _seed_channel(factory)
        yield factory.kw["bind"], factory


async def _create_knowledge_base(session: AsyncSession, collection_name: str, *, uid: str = "user-a") -> KnowledgeBase:
    knowledge_base = KnowledgeBase(
        uid=uid,
        name=f"Knowledge base {collection_name}",
        embedding_channel_id=1,
        embedding_model_id="test-model",
        collection_name=collection_name,
    )
    session.add(knowledge_base)
    await session.commit()
    await session.refresh(knowledge_base)
    return knowledge_base


async def _get_owner(session: AsyncSession, collection_name: str) -> KnowledgeBaseCollectionOwner | None:
    result = await session.execute(select(KnowledgeBaseCollectionOwner).where(KnowledgeBaseCollectionOwner.collection_name == collection_name))
    return result.scalar_one_or_none()


async def _commit_target_collection(
    session_factory: async_sessionmaker[AsyncSession],
    knowledge_base_id: int,
    collection_name: str,
    barrier: asyncio.Barrier,
) -> tuple[int, bool]:
    """在独立数据库会话中提交目标集合并返回提交结果。"""
    async with session_factory() as session:
        knowledge_base = await session.get(KnowledgeBase, knowledge_base_id)
        assert knowledge_base is not None
        knowledge_base.target_collection_name = collection_name
        await barrier.wait()
        try:
            await session.commit()
        except (IntegrityError, ValueError):
            await session.rollback()
            return knowledge_base_id, False
        return knowledge_base_id, True


@pytest.mark.asyncio
async def test_collection_owner_crud_covers_active_and_pending_lifecycle(sqlite_database) -> None:
    _engine, session_factory = sqlite_database

    async with session_factory() as session:
        knowledge_base_a = await _create_knowledge_base(session, "collection-a")
        knowledge_base_b = await _create_knowledge_base(session, "collection-b", uid="user-b")

        assert await knowledge_base_collection_owner_crud.enqueue(
            session,
            knowledge_base_id=knowledge_base_a.id,
            collection_names=[None, "", "queued-a", "queued-a", "queued-b"],
        ) == ["queued-a", "queued-b"]
        assert await knowledge_base_collection_owner_crud.enqueue(
            session,
            knowledge_base_id=knowledge_base_a.id,
            collection_names=["queued-a", "queued-b", "queued-a"],
        ) == ["queued-a", "queued-b"]
        await session.commit()

        assert (
            await knowledge_base_collection_owner_crud.mark_failed(
                session,
                collection_name="collection-b",
                expected_revision=0,
                error="active failure should be ignored",
            )
            is False
        )
        assert (
            await knowledge_base_collection_owner_crud.mark_succeeded(
                session,
                collection_name="collection-b",
                expected_revision=0,
            )
            is False
        )
        active_owner = await _get_owner(session, "collection-b")
        assert active_owner is not None
        assert active_owner.knowledge_base_id == knowledge_base_b.id
        assert active_owner.cleanup_attempt_count == 0
        assert active_owner.cleanup_error is None

        await session.delete(knowledge_base_a)
        await session.commit()

        pending = await knowledge_base_collection_owner_crud.list_pending(session, limit=100)
        assert {owner.collection_name for owner in pending} == {"collection-a", "queued-a", "queued-b"}
        assert all(owner.knowledge_base_id is None for owner in pending)
        assert await knowledge_base_collection_owner_crud.list_pending(session, limit=0) == []
        assert await knowledge_base_collection_owner_crud.list_pending(session, limit=-1) == []

        limited_pending = await knowledge_base_collection_owner_crud.list_pending(session, limit=2)
        assert len(limited_pending) == 2
        assert {owner.collection_name for owner in limited_pending} <= {"collection-a", "queued-a", "queued-b"}
        assert all(owner.knowledge_base_id is None for owner in limited_pending)

        assert (
            await knowledge_base_collection_owner_crud.mark_failed(
                session,
                collection_name="queued-a",
                expected_revision=0,
                error="first cleanup error",
            )
            is True
        )
        assert (
            await knowledge_base_collection_owner_crud.mark_failed(
                session,
                collection_name="queued-a",
                expected_revision=0,
                error="latest cleanup error",
            )
            is True
        )
        failed_owner = await _get_owner(session, "queued-a")
        assert failed_owner is not None
        assert failed_owner.knowledge_base_id is None
        assert failed_owner.cleanup_attempt_count == 2
        assert failed_owner.cleanup_error == "latest cleanup error"

        assert (
            await knowledge_base_collection_owner_crud.mark_succeeded(
                session,
                collection_name="queued-a",
                expected_revision=0,
            )
            is True
        )
        assert (
            await knowledge_base_collection_owner_crud.mark_succeeded(
                session,
                collection_name="queued-a",
                expected_revision=0,
            )
            is False
        )
        assert await _get_owner(session, "queued-a") is None
        assert await _get_owner(session, "collection-b") is not None


@pytest.mark.asyncio
async def test_pending_collection_name_cannot_be_reassigned_after_failure(sqlite_database) -> None:
    _engine, session_factory = sqlite_database

    async with session_factory() as session:
        knowledge_base_a = await _create_knowledge_base(session, "collection-a")
        assert await knowledge_base_collection_owner_crud.enqueue(
            session,
            knowledge_base_id=knowledge_base_a.id,
            collection_names=["retained-collection"],
        ) == ["retained-collection"]
        await session.commit()

        await session.delete(knowledge_base_a)
        await session.commit()
        assert (
            await knowledge_base_collection_owner_crud.mark_failed(
                session,
                collection_name="retained-collection",
                expected_revision=0,
                error="preserve this failure",
            )
            is True
        )

        knowledge_base_b = await _create_knowledge_base(session, "collection-b", uid="user-b")
        with pytest.raises(ValueError):
            await knowledge_base_collection_owner_crud.enqueue(
                session,
                knowledge_base_id=knowledge_base_b.id,
                collection_names=["retained-collection"],
            )
        await session.rollback()

    async with session_factory() as session:
        retained_owner = await _get_owner(session, "retained-collection")
        assert retained_owner is not None
        assert retained_owner.knowledge_base_id is None
        assert retained_owner.cleanup_attempt_count == 1
        assert retained_owner.cleanup_error == "preserve this failure"


@pytest.mark.asyncio
async def test_collection_cleanup_revision_fences_stale_completion(sqlite_database) -> None:
    _engine, session_factory = sqlite_database

    async with session_factory() as session:
        knowledge_base = await _create_knowledge_base(session, "revision-collection")
        await session.commit()
        await session.delete(knowledge_base)
        await session.commit()

        pending = await _get_owner(session, "revision-collection")
        assert pending is not None
        stale_revision = pending.cleanup_revision

        new_revision = await knowledge_base_collection_owner_crud.requeue_orphan(
            session,
            collection_name="revision-collection",
        )
        assert new_revision == stale_revision + 1

        assert (
            await knowledge_base_collection_owner_crud.mark_succeeded(
                session,
                collection_name="revision-collection",
                expected_revision=stale_revision,
            )
            is False
        )
        assert (
            await knowledge_base_collection_owner_crud.mark_failed(
                session,
                collection_name="revision-collection",
                expected_revision=stale_revision,
                error="stale failure",
            )
            is False
        )

        current = await _get_owner(session, "revision-collection")
        assert current is not None
        assert current.cleanup_revision == new_revision
        assert current.cleanup_attempt_count == 0
        assert current.cleanup_error is None

        assert (
            await knowledge_base_collection_owner_crud.mark_succeeded(
                session,
                collection_name="revision-collection",
                expected_revision=new_revision,
            )
            is True
        )
        assert await _get_owner(session, "revision-collection") is None


@pytest.mark.asyncio
async def test_requeue_orphan_recreates_consumed_cleanup_marker(sqlite_database) -> None:
    _engine, session_factory = sqlite_database

    async with session_factory() as session:
        knowledge_base = await _create_knowledge_base(session, "requeued-collection")
        await session.commit()
        await session.delete(knowledge_base)
        await session.commit()

        owner = await _get_owner(session, "requeued-collection")
        assert owner is not None
        assert (
            await knowledge_base_collection_owner_crud.mark_succeeded(
                session,
                collection_name="requeued-collection",
                expected_revision=owner.cleanup_revision,
            )
            is True
        )
        assert await _get_owner(session, "requeued-collection") is None

        revision = await knowledge_base_collection_owner_crud.requeue_orphan(
            session,
            collection_name="requeued-collection",
        )
        assert revision == 1
        requeued = await _get_owner(session, "requeued-collection")
        assert requeued is not None
        assert requeued.knowledge_base_id is None
        assert requeued.cleanup_revision == 1


@pytest.mark.asyncio
async def test_collection_owner_conflict_rolls_back_cross_field_update(sqlite_database) -> None:
    """验证不同知识库跨集合字段冲突后回滚并保留原归属。"""
    _engine, session_factory = sqlite_database

    async with session_factory() as session:
        knowledge_base_a = await _create_knowledge_base(session, "collection-a")
        knowledge_base_b = await _create_knowledge_base(session, "collection-b", uid="user-b")
        knowledge_base_a_id = knowledge_base_a.id
        knowledge_base_b_id = knowledge_base_b.id
        knowledge_base_b.active_collection_name = knowledge_base_a.collection_name

        with pytest.raises(ValueError):
            await session.flush()
        await session.rollback()

    async with session_factory() as verification:
        persisted_a = await verification.get(KnowledgeBase, knowledge_base_a_id)
        persisted_b = await verification.get(KnowledgeBase, knowledge_base_b_id)
        assert persisted_a is not None
        assert persisted_b is not None
        assert persisted_a.collection_name == "collection-a"
        assert persisted_b.collection_name == "collection-b"
        assert persisted_b.active_collection_name is None

        owner = await _get_owner(verification, "collection-a")
        assert owner is not None
        assert owner.knowledge_base_id == knowledge_base_a_id


@pytest.mark.asyncio
async def test_target_collection_owner_cleanup_advances_revision_and_rolls_back(sqlite_database) -> None:
    """验证目标集合归属、取消清理版本和事务回滚的持久化结果。"""
    _engine, session_factory = sqlite_database

    async with session_factory() as session:
        knowledge_base = await _create_knowledge_base(session, "collection-a")
        knowledge_base_id = knowledge_base.id
        knowledge_base.target_collection_name = "target-collection"
        await session.commit()

        target_owner = await _get_owner(session, "target-collection")
        assert target_owner is not None
        assert target_owner.knowledge_base_id == knowledge_base_id
        assert target_owner.cleanup_revision == 0

        knowledge_base.target_collection_name = None
        await session.flush()
        pending_owner = await _get_owner(session, "target-collection")
        assert pending_owner is not None
        await session.refresh(pending_owner)
        assert pending_owner.knowledge_base_id is None
        assert pending_owner.cleanup_revision == 1
        await session.commit()

        knowledge_base.target_collection_name = "rolled-back-target"
        await session.flush()
        transient_owner = await _get_owner(session, "rolled-back-target")
        assert transient_owner is not None
        assert transient_owner.knowledge_base_id == knowledge_base_id
        await session.rollback()

    async with session_factory() as verification:
        persisted = await verification.get(KnowledgeBase, knowledge_base_id)
        assert persisted is not None
        assert persisted.target_collection_name is None

        pending_owner = await _get_owner(verification, "target-collection")
        assert pending_owner is not None
        assert pending_owner.knowledge_base_id is None
        assert pending_owner.cleanup_revision == 1
        assert await _get_owner(verification, "rolled-back-target") is None


@pytest.mark.asyncio
async def test_concurrent_target_collection_owner_claims_leave_one_consistent_commit(database_factory) -> None:
    """验证独立会话并发占用同一目标集合时仅一个事务成功。"""
    async with database_factory(foreign_keys=True, wal=True) as session_factory:
        await _seed_channel(session_factory)
        async with session_factory() as session:
            knowledge_base_a = await _create_knowledge_base(session, "collection-a")
            knowledge_base_b = await _create_knowledge_base(session, "collection-b", uid="user-b")
            knowledge_base_a_id = knowledge_base_a.id
            knowledge_base_b_id = knowledge_base_b.id

        barrier = asyncio.Barrier(2)
        outcomes = await asyncio.wait_for(
            asyncio.gather(
                _commit_target_collection(session_factory, knowledge_base_a_id, "concurrent-target", barrier),
                _commit_target_collection(session_factory, knowledge_base_b_id, "concurrent-target", barrier),
            ),
            timeout=30,
        )
        outcome_by_id = dict(outcomes)
        assert set(outcome_by_id) == {knowledge_base_a_id, knowledge_base_b_id}
        assert sorted(outcome_by_id.values()) == [False, True]

        successful_ids: set[int] = set()
        for knowledge_base_id, committed in outcomes:
            if committed:
                successful_ids.add(knowledge_base_id)
        assert len(successful_ids) == 1
        successful_id = successful_ids.pop()
        failed_ids = {knowledge_base_a_id, knowledge_base_b_id} - {successful_id}
        assert len(failed_ids) == 1
        failed_id = failed_ids.pop()

        async with session_factory() as verification:
            persisted_a = await verification.get(KnowledgeBase, knowledge_base_a_id)
            persisted_b = await verification.get(KnowledgeBase, knowledge_base_b_id)
            assert persisted_a is not None
            assert persisted_b is not None
            persisted_by_id = {
                knowledge_base_a_id: persisted_a,
                knowledge_base_b_id: persisted_b,
            }
            assert persisted_by_id[successful_id].target_collection_name == "concurrent-target"
            assert persisted_by_id[failed_id].target_collection_name is None

            owner_a = await _get_owner(verification, "collection-a")
            owner_b = await _get_owner(verification, "collection-b")
            concurrent_owner = await _get_owner(verification, "concurrent-target")
            assert owner_a is not None
            assert owner_b is not None
            assert concurrent_owner is not None
            assert owner_a.knowledge_base_id == knowledge_base_a_id
            assert owner_b.knowledge_base_id == knowledge_base_b_id
            assert concurrent_owner.knowledge_base_id == successful_id
