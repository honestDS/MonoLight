"""验证消息平台快照与用户、平台、会话及内部消息的数据库关联和级联清理行为。"""

from asyncio import Event, TaskGroup
from functools import partial
from typing import Any

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import delete, select

from app.core.crud.account.user import user_crud
from app.core.crud.message_platform.message import message_platform_message_crud
from app.core.crud.message_platform.platform import message_platform_crud
from app.core.crud.session.session import session_crud
from app.core.user.deletion import delete_user_data
from app.models.message import InternalMessage, Message, MessageRole
from app.models.message_platform import MessagePlatform, MessagePlatformType
from app.models.message_platform_message import MessagePlatformMessage as StoredMessagePlatformMessage
from app.models.message_platform_message import MessagePlatformMessageDirection
from app.models.session import ChatSession
from app.models.user import User
from app.schemas.message_platform import MessagePlatformMessage as MessagePlatformMessagePayload


async def _seed_message_platform_records(db: AsyncSession) -> dict[str, Any]:
    """创建真实父记录，通过消息平台快照 CRUD 保存并关联测试数据。"""
    user_a = User(uid="user-a", username="message-platform-user-a")
    user_b = User(uid="user-b", username="message-platform-user-b")
    platform_a_1 = MessagePlatform(
        name="platform-a-1",
        platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
        uid=user_a.uid,
    )
    platform_a_2 = MessagePlatform(
        name="platform-a-2",
        platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
        uid=user_a.uid,
    )
    platform_b_1 = MessagePlatform(
        name="platform-b-1",
        platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
        uid=user_b.uid,
    )
    db.add_all([user_a, user_b, platform_a_1, platform_a_2, platform_b_1])
    await db.flush()

    session_a_1 = ChatSession(
        session_id="message-platform-session-a-1",
        uid=user_a.uid,
        message_platform_id=platform_a_1.id,
    )
    session_a_2 = ChatSession(
        session_id="message-platform-session-a-2",
        uid=user_a.uid,
        message_platform_id=platform_a_2.id,
    )
    session_b_1 = ChatSession(
        session_id="message-platform-session-b-1",
        uid=user_b.uid,
        message_platform_id=platform_b_1.id,
    )
    message_a_1 = Message(
        session_id=session_a_1.session_id,
        uid=user_a.uid,
        role=MessageRole.USER,
        content="message-a-1",
        profile_id=1,
    )
    message_a_2 = Message(
        session_id=session_a_2.session_id,
        uid=user_a.uid,
        role=MessageRole.ASSISTANT,
        content="message-a-2",
        profile_id=1,
    )
    message_b_1 = Message(
        session_id=session_b_1.session_id,
        uid=user_b.uid,
        role=MessageRole.USER,
        content="message-b-1",
        profile_id=1,
    )
    db.add_all([session_a_1, session_a_2, session_b_1])
    await db.flush()
    db.add_all([message_a_1, message_a_2, message_b_1])
    await db.commit()

    platform_ids = {
        "platform_a_1": int(platform_a_1.id),
        "platform_a_2": int(platform_a_2.id),
        "platform_b_1": int(platform_b_1.id),
    }
    save_specs = (
        ("a_platform_1_linked", user_a.uid, platform_ids["platform_a_1"], "external-a-p1-linked", "conversation-a-p1", "sender-a"),
        ("a_platform_1_session_only", user_a.uid, platform_ids["platform_a_1"], "external-a-p1-session", "conversation-a-p1", "sender-a"),
        ("a_platform_1_unlinked", user_a.uid, platform_ids["platform_a_1"], None, None, None),
        ("a_platform_2_linked", user_a.uid, platform_ids["platform_a_2"], "external-a-p2-linked", "conversation-a-p2", "sender-a"),
        ("b_platform_1_linked", user_b.uid, platform_ids["platform_b_1"], "external-b-p1-linked", "conversation-b-p1", "sender-b"),
    )
    snapshot_records: dict[str, StoredMessagePlatformMessage] = {}
    for snapshot_name, uid, platform_id, external_message_id, external_conversation_id, external_sender_id in save_specs:
        payload = MessagePlatformMessagePayload(
            message=InternalMessage(role=MessageRole.USER, content=f"snapshot-{snapshot_name}"),
            external_message_id=external_message_id,
            external_conversation_id=external_conversation_id,
            external_sender_id=external_sender_id,
        )
        record = await message_platform_message_crud.save(
            db,
            uid=uid,
            platform_id=platform_id,
            direction=MessagePlatformMessageDirection.INBOUND,
            message=payload,
        )
        assert record is not None
        snapshot_records[snapshot_name] = record
    await db.commit()

    link_specs = (
        (
            "a_platform_1_linked",
            user_a.uid,
            platform_ids["platform_a_1"],
            session_a_1.session_id,
            int(message_a_1.id),
        ),
        (
            "a_platform_1_session_only",
            user_a.uid,
            platform_ids["platform_a_1"],
            session_a_1.session_id,
            None,
        ),
        (
            "a_platform_2_linked",
            user_a.uid,
            platform_ids["platform_a_2"],
            session_a_2.session_id,
            int(message_a_2.id),
        ),
        (
            "b_platform_1_linked",
            user_b.uid,
            platform_ids["platform_b_1"],
            session_b_1.session_id,
            int(message_b_1.id),
        ),
    )
    for snapshot_name, uid, platform_id, session_id, internal_message_id in link_specs:
        linked = await message_platform_message_crud.link_internal_message(
            db,
            uid=uid,
            platform_id=platform_id,
            record_id=int(snapshot_records[snapshot_name].id),
            session_id=session_id,
            internal_message_id=internal_message_id,
        )
        assert linked
    await db.commit()

    assert snapshot_records["a_platform_1_linked"].session_id == session_a_1.session_id
    assert snapshot_records["a_platform_1_linked"].internal_message_id == message_a_1.id
    assert snapshot_records["a_platform_1_session_only"].session_id == session_a_1.session_id
    assert snapshot_records["a_platform_1_session_only"].internal_message_id is None
    assert snapshot_records["a_platform_1_unlinked"].session_id is None
    assert snapshot_records["a_platform_1_unlinked"].internal_message_id is None

    return {
        "user_a": user_a,
        "platform_a_1": platform_a_1,
        "session_a_1": session_a_1,
        "message_a_1": message_a_1,
        "snapshot_records": snapshot_records,
    }


async def _list_message_platform_message_ids(db: AsyncSession) -> set[int]:
    """读取当前数据库中的消息平台快照主键集合。"""
    result = await db.execute(select(StoredMessagePlatformMessage.id).order_by(StoredMessagePlatformMessage.id))
    snapshot_ids: set[int] = set()
    for snapshot_id in result.scalars().all():
        snapshot_ids.add(int(snapshot_id))
    return snapshot_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("deletion_kind", ("user", "platform", "session", "message"))
async def test_message_platform_message_cascade_cleanup(database_factory, deletion_kind: str) -> None:
    """验证删除四类父记录时快照的级联范围、回滚恢复和提交后持久化结果。"""
    async with database_factory(foreign_keys=True, wal=True) as session_factory:
        async with session_factory() as db:
            records = await _seed_message_platform_records(db)
            snapshot_records = records["snapshot_records"]
            all_snapshot_ids = await _list_message_platform_message_ids(db)
            deleted_snapshot_names = {
                "user": {
                    "a_platform_1_linked",
                    "a_platform_1_session_only",
                    "a_platform_1_unlinked",
                    "a_platform_2_linked",
                },
                "platform": {
                    "a_platform_1_linked",
                    "a_platform_1_session_only",
                    "a_platform_1_unlinked",
                },
                "session": {"a_platform_1_linked", "a_platform_1_session_only"},
                "message": {"a_platform_1_linked"},
            }
            expected_snapshot_ids = all_snapshot_ids - {int(snapshot_records[snapshot_name].id) for snapshot_name in deleted_snapshot_names[deletion_kind]}
            deletion_statements = {
                "user": delete(User).where(User.uid == records["user_a"].uid),
                "platform": delete(MessagePlatform).where(MessagePlatform.id == int(records["platform_a_1"].id)),
                "session": delete(ChatSession).where(
                    ChatSession.session_id == records["session_a_1"].session_id,
                    ChatSession.uid == records["user_a"].uid,
                ),
                "message": delete(Message).where(Message.id == int(records["message_a_1"].id)),
            }

            deletion_result = await db.execute(deletion_statements[deletion_kind])
            assert deletion_result.rowcount == 1
            await db.flush()
            assert await _list_message_platform_message_ids(db) == expected_snapshot_ids

            await db.rollback()
            assert await _list_message_platform_message_ids(db) == all_snapshot_ids

            deletion_result = await db.execute(deletion_statements[deletion_kind])
            assert deletion_result.rowcount == 1
            await db.commit()

        async with session_factory() as verification_db:
            assert await _list_message_platform_message_ids(verification_db) == expected_snapshot_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_parent", ("user", "platform", "session", "internal_message"))
async def test_message_platform_message_rejects_invalid_parent_reference(database_factory, invalid_parent: str) -> None:
    """验证快照写入四类不存在父引用时由数据库返回完整性错误并保留原记录。"""
    async with database_factory(foreign_keys=True, wal=True) as session_factory:
        async with session_factory() as db:
            records = await _seed_message_platform_records(db)
            original_snapshot_ids = await _list_message_platform_message_ids(db)
            platform_a_1_id = int(records["platform_a_1"].id)
            session_a_1_id = records["session_a_1"].session_id
            invalid_records = {
                "user": StoredMessagePlatformMessage(
                    uid="missing-user",
                    platform_id=platform_a_1_id,
                    direction=MessagePlatformMessageDirection.INBOUND,
                    message={"role": MessageRole.USER.value, "content": "invalid-user"},
                    references=[],
                ),
                "platform": StoredMessagePlatformMessage(
                    uid=records["user_a"].uid,
                    platform_id=999991,
                    direction=MessagePlatformMessageDirection.INBOUND,
                    message={"role": MessageRole.USER.value, "content": "invalid-platform"},
                    references=[],
                ),
                "session": StoredMessagePlatformMessage(
                    uid=records["user_a"].uid,
                    platform_id=platform_a_1_id,
                    session_id="missing-session",
                    direction=MessagePlatformMessageDirection.INBOUND,
                    message={"role": MessageRole.USER.value, "content": "invalid-session"},
                    references=[],
                ),
                "internal_message": StoredMessagePlatformMessage(
                    uid=records["user_a"].uid,
                    platform_id=platform_a_1_id,
                    session_id=session_a_1_id,
                    internal_message_id=999991,
                    direction=MessagePlatformMessageDirection.INBOUND,
                    message={"role": MessageRole.USER.value, "content": "invalid-internal-message"},
                    references=[],
                ),
            }

            with pytest.raises(IntegrityError):
                async with db.begin_nested():
                    db.add(invalid_records[invalid_parent])
                    await db.flush()
            await db.rollback()
            assert await _list_message_platform_message_ids(db) == original_snapshot_ids


@pytest.mark.asyncio
async def test_message_platform_message_id_increases_after_cascade_cleanup(database_factory) -> None:
    """验证级联清理后新消息平台快照继续使用单调递增的 SQLite 主键。"""
    async with database_factory(foreign_keys=True, wal=True) as session_factory:
        async with session_factory() as db:
            records = await _seed_message_platform_records(db)
            old_max_snapshot_id = max(await _list_message_platform_message_ids(db))
            platform_ids = {snapshot_record.platform_id for snapshot_record in records["snapshot_records"].values()}
            platform_delete_result = await db.execute(delete(MessagePlatform).where(MessagePlatform.id.in_(platform_ids)))
            assert platform_delete_result.rowcount == 3
            await db.commit()
            assert await _list_message_platform_message_ids(db) == set()

            new_platform = MessagePlatform(
                name="platform-a-after-cleanup",
                platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                uid=records["user_a"].uid,
            )
            db.add(new_platform)
            await db.flush()
            new_record = await message_platform_message_crud.save(
                db,
                uid=records["user_a"].uid,
                platform_id=int(new_platform.id),
                direction=MessagePlatformMessageDirection.INBOUND,
                message=MessagePlatformMessagePayload(
                    message=InternalMessage(role=MessageRole.USER, content="snapshot-after-cleanup"),
                    external_message_id="external-after-cleanup",
                    external_conversation_id="conversation-after-cleanup",
                    external_sender_id="sender-a",
                ),
            )
            assert new_record is not None
            await db.commit()
            new_snapshot_id = int(new_record.id)
            assert new_snapshot_id > old_max_snapshot_id

        async with session_factory() as verification_db:
            assert await _list_message_platform_message_ids(verification_db) == {new_snapshot_id}


@pytest.mark.asyncio
@pytest.mark.parametrize("first_operation", ("link", "remove"))
async def test_message_platform_message_link_remove_concurrency(database_factory, first_operation: str) -> None:
    """验证链接与删除竞争时按用户生命周期锁完成确定的快照结果。"""
    async with database_factory(foreign_keys=True, wal=True) as session_factory:
        async with session_factory() as seed_db:
            records = await _seed_message_platform_records(seed_db)
            target_record = records["snapshot_records"]["a_platform_1_unlinked"]
            target_record_id = int(target_record.id)
            platform_id = int(records["platform_a_1"].id)
            initial_snapshot_ids = await _list_message_platform_message_ids(seed_db)

        operation_calls = {
            "link": partial(
                message_platform_message_crud.link_internal_message,
                uid=records["user_a"].uid,
                platform_id=platform_id,
                record_id=target_record_id,
                session_id=records["session_a_1"].session_id,
                internal_message_id=int(records["message_a_1"].id),
            ),
            "remove": partial(
                message_platform_message_crud.remove,
                uid=records["user_a"].uid,
                platform_id=platform_id,
                record_id=target_record_id,
            ),
        }
        second_operation = {"link": "remove", "remove": "link"}[first_operation]
        expected_results = {"link": (True, 1), "remove": (1, False)}
        first_operation_completed = Event()
        second_operation_started = Event()
        release_first_operation = Event()

        async with session_factory() as first_db:
            async with session_factory() as second_db:

                async def _run_first_operation() -> bool | int:
                    """执行首个快照操作并在提交前等待竞争事务开始。"""
                    try:
                        result = await operation_calls[first_operation](first_db)
                        first_operation_completed.set()
                        await release_first_operation.wait()
                        await first_db.commit()
                        return result
                    finally:
                        first_operation_completed.set()
                        release_first_operation.set()

                async def _run_second_operation() -> bool | int:
                    """等待首个操作完成后执行第二个快照操作并提交事务。"""
                    await first_operation_completed.wait()
                    second_operation_started.set()
                    result = await operation_calls[second_operation](second_db)
                    await second_db.commit()
                    return result

                async with TaskGroup() as task_group:
                    first_task = task_group.create_task(_run_first_operation())
                    second_task = task_group.create_task(_run_second_operation())
                    await second_operation_started.wait()
                    release_first_operation.set()

        assert (first_task.result(), second_task.result()) == expected_results[first_operation]
        async with session_factory() as verification_db:
            assert await _list_message_platform_message_ids(verification_db) == initial_snapshot_ids - {target_record_id}


@pytest.mark.asyncio
async def test_message_platform_message_user_deletion_blocks_late_save(database_factory) -> None:
    """验证用户删除事务占用用户后晚到快照保存返回空结果并保留其他用户数据。"""
    async with database_factory(foreign_keys=True, wal=True) as session_factory:
        async with session_factory() as seed_db:
            records = await _seed_message_platform_records(seed_db)
            user_b_snapshot_id = int(records["snapshot_records"]["b_platform_1_linked"].id)

        user_reference_locked = Event()
        save_started = Event()
        async with session_factory() as deletion_db:
            async with session_factory() as save_db:

                async def _delete_user() -> None:
                    """按真实用户删除入口清理用户数据并提交用户删除事务。"""
                    try:
                        user_a = await user_crud.get_by_uid(
                            deletion_db,
                            records["user_a"].uid,
                            lock_for_reference_write=True,
                        )
                        assert user_a is not None
                        user_reference_locked.set()
                        await save_started.wait()
                        await delete_user_data(deletion_db, uid=records["user_a"].uid)
                        await deletion_db.delete(user_a)
                        await deletion_db.commit()
                    finally:
                        user_reference_locked.set()

                async def _save_late() -> Any:
                    """等待用户删除事务占用后调用真实快照保存并释放事务。"""
                    await user_reference_locked.wait()
                    save_started.set()
                    try:
                        return await message_platform_message_crud.save(
                            save_db,
                            uid=records["user_a"].uid,
                            platform_id=int(records["platform_a_1"].id),
                            direction=MessagePlatformMessageDirection.INBOUND,
                            message=MessagePlatformMessagePayload(
                                message=InternalMessage(role=MessageRole.USER, content="late-save"),
                                external_message_id="external-late-save",
                                external_conversation_id="conversation-late-save",
                                external_sender_id="sender-a",
                            ),
                        )
                    finally:
                        await save_db.rollback()

                async with TaskGroup() as task_group:
                    deletion_task = task_group.create_task(_delete_user())
                    save_task = task_group.create_task(_save_late())
                    await save_started.wait()

        assert deletion_task.result() is None
        assert save_task.result() is None
        async with session_factory() as verification_db:
            user_result = await verification_db.execute(select(User.uid).order_by(User.uid))
            assert set(user_result.scalars().all()) == {"user-b"}
            assert await _list_message_platform_message_ids(verification_db) == {user_b_snapshot_id}


@pytest.mark.asyncio
@pytest.mark.parametrize("first_operation", ("settings", "link"))
async def test_message_platform_settings_link_concurrency(database_factory, first_operation: str) -> None:
    """验证平台设置同步与快照关联在并发事务中共同完成。"""
    async with database_factory(foreign_keys=True, wal=True) as session_factory:
        async with session_factory() as seed_db:
            records = await _seed_message_platform_records(seed_db)
            records["session_a_1"].source = "weixin-openclaw"
            seed_db.add(records["session_a_1"])
            await seed_db.commit()
            target_record_id = int(records["snapshot_records"]["a_platform_1_unlinked"].id)
            platform_id = int(records["platform_a_1"].id)
            initial_snapshot_ids = await _list_message_platform_message_ids(seed_db)
            user_b_snapshot_id = int(records["snapshot_records"]["b_platform_1_linked"].id)

        first_operation_completed = Event()
        second_operation_started = Event()
        release_first_operation = Event()

        async with session_factory() as first_db:
            async with session_factory() as second_db:

                async def _run_settings(db: AsyncSession) -> int:
                    """更新平台设置并同步受平台绑定的微信会话。"""
                    platform = await message_platform_crud.get_for_update(
                        db,
                        uid=records["user_a"].uid,
                        platform_id=platform_id,
                    )
                    assert platform is not None
                    await message_platform_crud.update(
                        db,
                        db_obj=platform,
                        obj_in={"config": {"session_settings": {"show_reasoning": False}}},
                        commit=False,
                    )
                    return await session_crud.update_settings_for_message_platform(
                        db,
                        uid=records["user_a"].uid,
                        message_platform_id=platform_id,
                        settings={"show_reasoning": False},
                    )

                async def _run_link(db: AsyncSession) -> bool:
                    """将无关联快照链接到指定微信会话和内部消息。"""
                    return await message_platform_message_crud.link_internal_message(
                        db,
                        uid=records["user_a"].uid,
                        platform_id=platform_id,
                        record_id=target_record_id,
                        session_id=records["session_a_1"].session_id,
                        internal_message_id=int(records["message_a_1"].id),
                    )

                operation_calls = {"settings": _run_settings, "link": _run_link}
                second_operation = {"settings": "link", "link": "settings"}[first_operation]

                async def _run_first_operation() -> int | bool:
                    """执行首个设置或关联操作并在提交前等待竞争事务开始。"""
                    try:
                        result = await operation_calls[first_operation](first_db)
                        first_operation_completed.set()
                        await release_first_operation.wait()
                        await first_db.commit()
                        return result
                    finally:
                        first_operation_completed.set()
                        release_first_operation.set()

                async def _run_second_operation() -> int | bool:
                    """等待首个操作完成后执行另一项操作并提交事务。"""
                    await first_operation_completed.wait()
                    second_operation_started.set()
                    result = await operation_calls[second_operation](second_db)
                    await second_db.commit()
                    return result

                async with TaskGroup() as task_group:
                    first_task = task_group.create_task(_run_first_operation())
                    second_task = task_group.create_task(_run_second_operation())
                    await second_operation_started.wait()
                    release_first_operation.set()

        operation_results = {
            first_operation: first_task.result(),
            second_operation: second_task.result(),
        }
        assert operation_results == {"settings": 1, "link": True}

        async with session_factory() as verification_db:
            session_result = await verification_db.execute(
                select(ChatSession).where(
                    ChatSession.uid == records["user_a"].uid,
                    ChatSession.session_id == records["session_a_1"].session_id,
                )
            )
            session = session_result.scalars().one()
            assert session.show_reasoning is False

            platform_result = await verification_db.execute(select(MessagePlatform).where(MessagePlatform.id == platform_id))
            platform = platform_result.scalars().one()
            assert platform.config["session_settings"]["show_reasoning"] is False

            snapshot_result = await verification_db.execute(select(StoredMessagePlatformMessage).where(StoredMessagePlatformMessage.id == target_record_id))
            target_record = snapshot_result.scalars().one()
            assert target_record.session_id == records["session_a_1"].session_id
            assert target_record.internal_message_id == int(records["message_a_1"].id)
            assert target_record.message["content"] == "snapshot-a_platform_1_unlinked"
            assert await _list_message_platform_message_ids(verification_db) == initial_snapshot_ids
            assert user_b_snapshot_id in await _list_message_platform_message_ids(verification_db)
