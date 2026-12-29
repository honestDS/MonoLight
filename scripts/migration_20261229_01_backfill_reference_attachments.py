"""
负责从消息平台原始快照补齐历史引用附件，并同步仍会读取的回复恢复数据。
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import PureWindowsPath
from typing import Any

from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.crud.session.reply_checkpoint_message import session_reply_checkpoint_message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.message_platforms.message_reference import resolve_message_references
from app.models.message import InternalMessage, InternalMessageReference, Message, StoredConversationSummary, TextPart
from app.models.message_platform import MessagePlatform, MessagePlatformType
from app.models.message_platform_message import MessagePlatformMessage as StoredMessagePlatformMessage
from app.models.message_platform_message import MessagePlatformMessageDirection
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplyWorkItem
from app.providers.database import ensure_sqlite_outer_transaction
from app.schemas.message_platform import MessagePlatformMessageReference

MIGRATION_ID = "20261229_01_backfill_reference_attachments"

_BATCH_SIZE = 200
_PLATFORM_TABLE = "message_platform"
_PLATFORM_MESSAGE_TABLE = "message_platform_message"
_MESSAGE_TABLE = "message"
_CHAT_SESSION_TABLE = "chat_session"
_WORK_ITEM_TABLE = "session_reply_work_item"
_CHECKPOINT_TABLES = {
    "session_reply_work_checkpoint",
    "session_reply_checkpoint_message",
    "session_reply_checkpoint_message_reference",
}

ReferenceChange = tuple[list[dict[str, Any]], list[dict[str, Any]]]
ReferenceChanges = dict[tuple[str, str, int], ReferenceChange]


def _extract_text(content: Any) -> str | None:
    """从内部消息正文按顺序提取文字片段。"""
    if isinstance(content, str):
        return content
    if content is None:
        return None
    text_parts: list[str] = []
    for part in content:
        if not isinstance(part, TextPart):
            continue
        text_parts.append(part.text)
    if not text_parts:
        return None
    return "\n".join(text_parts)


def _merge_attachments(existing: list[Any], additions: list[Any]) -> list[Any]:
    """保留现有附件并按 type、path 去重追加快照附件。"""
    merged: list[Any] = []
    seen: set[tuple[str, str]] = set()
    for attachment in existing:
        copied = attachment.model_copy(deep=True)
        merged.append(copied)
        seen.add((copied.type, copied.path))
    for attachment in additions:
        key = (attachment.type, attachment.path)
        if key in seen:
            continue
        seen.add(key)
        merged.append(attachment.model_copy(deep=True))
    return merged


async def _backfill_snapshot_attachment_types(db: AsyncSession) -> None:
    """按微信平台快照主键游标补齐系统命名媒体的附件类型映射。"""
    platform_result = await db.execute(select(MessagePlatform.id).where(MessagePlatform.platform_type == MessagePlatformType.WEIXIN_OPENCLAW))
    platform_ids = list(platform_result.scalars().all())
    if not platform_ids:
        return

    last_id = 0
    while True:
        result = await db.execute(
            select(StoredMessagePlatformMessage)
            .where(
                StoredMessagePlatformMessage.id > last_id,
                StoredMessagePlatformMessage.platform_id.in_(platform_ids),
            )
            .order_by(StoredMessagePlatformMessage.id.asc())
            .limit(_BATCH_SIZE)
            .with_for_update()
        )
        records = list(result.scalars().all())
        if not records:
            return

        for record in records:
            message = InternalMessage.model_validate(record.message)
            attachment_types = dict(message.attachment_types)
            changed = False
            for path in message.attachments or []:
                if path in attachment_types:
                    continue
                name = PureWindowsPath(path).name
                if re.fullmatch(r"weixin_openclaw_img_[0-9a-f]{32}_.+", name):
                    attachment_types[path] = "image"
                    changed = True
                    continue
                if re.fullmatch(r"weixin_openclaw_file_[0-9a-f]{32}_.+", name):
                    attachment_types[path] = "file"
                    changed = True
            if not changed:
                continue
            updated_message = deepcopy(record.message)
            updated_message["attachment_types"] = attachment_types
            record.message = updated_message
            db.add(record)
        await db.flush()
        last_id = int(records[-1].id)


async def _backfill_platform_messages(db: AsyncSession) -> None:
    """按平台快照主键游标补齐引用附件，并保持引用其他字段原值。"""
    last_id = 0
    while True:
        result = await db.execute(
            select(StoredMessagePlatformMessage)
            .where(
                StoredMessagePlatformMessage.id > last_id,
                StoredMessagePlatformMessage.references.is_not(None),
            )
            .order_by(StoredMessagePlatformMessage.id.asc())
            .limit(_BATCH_SIZE)
            .with_for_update()
        )
        records = list(result.scalars().all())
        if not records:
            return

        for record in records:
            if not record.references:
                continue
            original_references = [MessagePlatformMessageReference.model_validate(item) for item in record.references]
            resolved_references = await resolve_message_references(
                db,
                uid=record.uid,
                platform_id=record.platform_id,
                external_conversation_id=record.external_conversation_id,
                references=original_references,
            )
            updated_references = deepcopy(record.references)
            for index, original_reference in enumerate(original_references):
                resolved_reference = resolved_references[index]
                if resolved_reference.attachments == original_reference.attachments:
                    continue
                if not resolved_reference.attachments:
                    continue
                serialized_attachments: list[dict[str, Any]] = []
                for attachment in resolved_reference.attachments:
                    serialized_attachments.append(deepcopy(attachment.model_dump(mode="json")))
                updated_references[index]["attachments"] = serialized_attachments
            if updated_references == record.references:
                continue
            record.references = updated_references
            db.add(record)
        await db.flush()
        last_id = int(records[-1].id)


async def _backfill_internal_messages(db: AsyncSession) -> ReferenceChanges:
    """按消息主键游标严格匹配入站平台分组并补齐内部引用附件。"""
    changes: ReferenceChanges = {}
    last_id = 0
    while True:
        result = await db.execute(
            select(Message)
            .where(
                Message.id > last_id,
                Message.message_references.is_not(None),
            )
            .order_by(Message.id.asc())
            .limit(_BATCH_SIZE)
            .with_for_update()
        )
        messages = list(result.scalars().all())
        if not messages:
            return changes

        for message in messages:
            if not message.message_references:
                continue
            snapshot_result = await db.execute(
                select(StoredMessagePlatformMessage)
                .where(
                    StoredMessagePlatformMessage.uid == message.uid,
                    StoredMessagePlatformMessage.session_id == message.session_id,
                    StoredMessagePlatformMessage.internal_message_id == message.id,
                    StoredMessagePlatformMessage.direction == MessagePlatformMessageDirection.INBOUND,
                )
                .order_by(StoredMessagePlatformMessage.id.asc())
                .with_for_update()
            )
            snapshot_records: list[StoredMessagePlatformMessage] = []
            for snapshot in snapshot_result.scalars().all():
                if not snapshot.references:
                    continue
                snapshot_records.append(snapshot)
            if len(message.message_references) != len(snapshot_records):
                continue

            updated_references = deepcopy(message.message_references)
            for index, (raw_group, snapshot) in enumerate(zip(message.message_references, snapshot_records)):
                source_group = InternalMessageReference.model_validate(raw_group)
                snapshot_message = InternalMessage.model_validate(snapshot.message)
                snapshot_references = [MessagePlatformMessageReference.model_validate(item) for item in snapshot.references]
                if source_group.user_message != _extract_text(snapshot_message.content):
                    continue
                if len(source_group.quoted_messages) != len(snapshot_references):
                    continue
                for quote_index, (source_quote, snapshot_reference) in enumerate(zip(source_group.quoted_messages, snapshot_references)):
                    merged_attachments = _merge_attachments(source_quote.attachments, snapshot_reference.attachments)
                    if merged_attachments == source_quote.attachments:
                        continue
                    serialized_attachments: list[dict[str, Any]] = []
                    for attachment in merged_attachments:
                        serialized_attachments.append(deepcopy(attachment.model_dump(mode="json")))
                    updated_references[index]["quoted_messages"][quote_index]["attachments"] = serialized_attachments
            if updated_references == message.message_references:
                continue
            old_references = deepcopy(message.message_references)
            message.message_references = updated_references
            db.add(message)
            changes[(message.uid, message.session_id, message.id)] = (old_references, updated_references)
        await db.flush()
        last_id = int(messages[-1].id)


def _replace_payload(
    payload: dict[str, Any],
    *,
    uid: str,
    session_id: str,
    changes: ReferenceChanges,
    work_change: ReferenceChange | None,
) -> dict[str, Any]:
    """按载荷消息编号、摘要覆盖编号或工作合并引用替换附件并返回独立副本。"""
    updated = deepcopy(payload)
    existing = payload.get("message_references")
    payload_id = payload.get("id")
    candidate = None
    if payload_id is not None:
        candidate = changes.get((uid, session_id, payload_id))
    if candidate is not None and existing != candidate[0]:
        candidate = None

    summary = payload.get("conversation_summary")
    summary_candidate = None
    if summary is not None:
        summary_candidate = changes.get((uid, session_id, summary.get("covered_user_message_id")))
    if summary_candidate is not None and existing != summary_candidate[0]:
        summary_candidate = None
    if candidate is None:
        candidate = summary_candidate
    if candidate is None and work_change is not None and existing == work_change[0]:
        candidate = work_change
    if candidate is None:
        return updated
    updated["message_references"] = deepcopy(candidate[1])
    return updated


def _replace_payload_group(
    payloads: list[dict[str, Any]],
    *,
    uid: str,
    session_id: str,
    changes: ReferenceChanges,
    work_change: ReferenceChange | None,
) -> list[dict[str, Any]]:
    """按原顺序深拷贝并替换一组恢复消息载荷。"""
    updated: list[dict[str, Any]] = []
    for payload in payloads:
        updated.append(
            _replace_payload(
                payload,
                uid=uid,
                session_id=session_id,
                changes=changes,
                work_change=work_change,
            )
        )
    return updated


def _replace_checkpoint(
    checkpoint: dict[str, Any] | None,
    *,
    uid: str,
    session_id: str,
    changes: ReferenceChanges,
    work_change: ReferenceChange | None,
) -> dict[str, Any] | None:
    """深拷贝检查点并替换其中 messages 与 turn_messages 的引用附件。"""
    if checkpoint is None:
        return None
    updated: dict[str, Any] = {}
    for key, value in checkpoint.items():
        if key in {"messages", "turn_messages"}:
            updated[key] = _replace_payload_group(
                value,
                uid=uid,
                session_id=session_id,
                changes=changes,
                work_change=work_change,
            )
            continue
        updated[key] = deepcopy(value)
    return updated


async def _backfill_summaries(db: AsyncSession, changes: ReferenceChanges) -> None:
    """按会话主键游标更新与旧引用严格一致的上下文摘要。"""
    if not changes:
        return
    last_session_id: str | None = None
    while True:
        conditions = [ChatSession.context_summary.is_not(None)]
        if last_session_id is not None:
            conditions.append(ChatSession.session_id > last_session_id)
        result = await db.execute(select(ChatSession).where(*conditions).order_by(ChatSession.session_id.asc()).limit(_BATCH_SIZE).with_for_update())
        sessions = list(result.scalars().all())
        if not sessions:
            return

        for chat_session in sessions:
            if not chat_session.context_summary:
                continue
            summary_data = json.loads(chat_session.context_summary)
            summary = StoredConversationSummary.model_validate(summary_data)
            change = changes.get((chat_session.uid, chat_session.session_id, summary.covered_user_message_id))
            if change is None:
                continue
            if summary_data.get("message_references") != change[0]:
                continue
            updated_summary = deepcopy(summary_data)
            updated_summary["message_references"] = deepcopy(change[1])
            chat_session.context_summary = json.dumps(updated_summary, ensure_ascii=False, separators=(",", ":"))
            db.add(chat_session)
        await db.flush()
        last_session_id = sessions[-1].session_id


async def _backfill_recovery(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
    state: dict[str, Any],
    uid: str,
    session_id: str,
    changes: ReferenceChanges,
    work_change: ReferenceChange | None,
    recovery_available: bool,
) -> bool:
    """通过现有检查点 CRUD 更新恢复消息，并报告是否释放了旧快照引用。"""
    if not recovery_available:
        return False

    checkpoint = await session_reply_work_item_crud.get_checkpoint(db, work.id)
    updated_checkpoint = _replace_checkpoint(
        checkpoint,
        uid=uid,
        session_id=session_id,
        changes=changes,
        work_change=work_change,
    )
    recovery_changed = False
    if updated_checkpoint != checkpoint:
        await session_reply_work_item_crud.save_checkpoint(db, work.id, updated_checkpoint)
        recovery_changed = True

    frozen_context = await session_reply_work_item_crud.get_frozen_context(db, work)
    if frozen_context is None:
        return recovery_changed
    updated_frozen_context = _replace_payload_group(
        frozen_context,
        uid=uid,
        session_id=session_id,
        changes=changes,
        work_change=work_change,
    )
    if updated_frozen_context == frozen_context:
        return recovery_changed
    frozen_context_message_ids = await session_reply_work_item_crud.save_frozen_context(
        db,
        work.id,
        updated_frozen_context,
    )
    state["frozen_context_message_ids"] = deepcopy(frozen_context_message_ids)
    return True


async def _load_work_input_messages(
    db: AsyncSession,
    *,
    work: SessionReplyWorkItem,
    message_ids: list[int],
) -> dict[int, Message]:
    """按工作用户和会话范围锁定读取输入消息。"""
    if not message_ids:
        return {}
    message_result = await db.execute(
        select(Message)
        .where(
            Message.id.in_(message_ids),
            Message.uid == work.uid,
            Message.session_id == work.session_id,
        )
        .with_for_update()
    )
    messages_by_id: dict[int, Message] = {}
    for message in message_result.scalars().all():
        messages_by_id[message.id] = message
    return messages_by_id


async def _backfill_work_items(
    db: AsyncSession,
    changes: ReferenceChanges,
    *,
    recovery_available: bool,
) -> bool:
    """按工作主键游标更新执行状态、检查点和冻结上下文中的引用附件。"""
    if not changes:
        return False
    last_id = 0
    recovery_changed_any = False
    while True:
        result = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.id > last_id).order_by(SessionReplyWorkItem.id.asc()).limit(_BATCH_SIZE).with_for_update())
        works = list(result.scalars().all())
        if not works:
            return recovery_changed_any

        for work in works:
            state = deepcopy(work.execution_state or {})
            original_state = deepcopy(state)
            message_ids = work.input_message_ids or []
            messages_by_id = await _load_work_input_messages(
                db,
                work=work,
                message_ids=message_ids,
            )

            old_references: list[dict[str, Any]] = []
            new_references: list[dict[str, Any]] = []
            work_inputs_valid = True
            for message_id in message_ids:
                message = messages_by_id.get(message_id)
                if message is None:
                    work_inputs_valid = False
                    continue
                old_message_references = message.message_references
                new_message_references = message.message_references
                change = changes.get((work.uid, work.session_id, message_id))
                if change is not None:
                    old_message_references = change[0]
                    new_message_references = change[1]
                if old_message_references:
                    old_references.extend(deepcopy(old_message_references))
                if new_message_references:
                    new_references.extend(deepcopy(new_message_references))

            old_work_references: list[dict[str, Any]] | None = None
            if old_references:
                old_work_references = old_references
            new_work_references: list[dict[str, Any]] | None = None
            if new_references:
                new_work_references = new_references
            work_change: ReferenceChange | None = None
            if work_inputs_valid and old_work_references != new_work_references:
                work_change = (old_work_references or [], new_work_references or [])
            if work_change is not None and state.get("message_references") == work_change[0]:
                state["message_references"] = deepcopy(work_change[1])

            recovery_changed = await _backfill_recovery(
                db,
                work=work,
                state=state,
                uid=work.uid,
                session_id=work.session_id,
                changes=changes,
                work_change=work_change,
                recovery_available=recovery_available,
            )
            if state != original_state:
                work.execution_state = state
                db.add(work)
            if recovery_changed:
                recovery_changed_any = True
        await db.flush()
        last_id = int(works[-1].id)


async def _cleanup_released_checkpoint_messages(db: AsyncSession, recovery_changed: bool) -> None:
    """分批清理恢复改写后释放的无引用检查点消息。"""
    if not recovery_changed:
        return
    while True:
        cleaned = await session_reply_checkpoint_message_crud.cleanup_unreferenced(db, limit=_BATCH_SIZE)
        if cleaned == 0:
            return


async def migrate(session: AsyncSession) -> None:
    """在调用方事务中补齐历史引用附件并同步仍会读取的恢复数据。"""
    await ensure_sqlite_outer_transaction(session)
    connection = await session.connection()
    existing_tables = await connection.run_sync(lambda sync_connection: set(inspect(sync_connection).get_table_names()))

    if _PLATFORM_TABLE in existing_tables and _PLATFORM_MESSAGE_TABLE in existing_tables:
        await _backfill_snapshot_attachment_types(session)
    if _PLATFORM_MESSAGE_TABLE in existing_tables:
        await _backfill_platform_messages(session)

    changes: ReferenceChanges = {}
    if _MESSAGE_TABLE in existing_tables and _PLATFORM_MESSAGE_TABLE in existing_tables:
        changes = await _backfill_internal_messages(session)
    if _CHAT_SESSION_TABLE in existing_tables:
        await _backfill_summaries(session, changes)

    recovery_available = _CHECKPOINT_TABLES.issubset(existing_tables)
    recovery_changed = False
    if _WORK_ITEM_TABLE in existing_tables and _MESSAGE_TABLE in existing_tables:
        recovery_changed = await _backfill_work_items(
            session,
            changes,
            recovery_available=recovery_available,
        )
    if recovery_available:
        await _cleanup_released_checkpoint_messages(session, recovery_changed)
