"""
负责消息平台实际收发消息快照的存取、外部标识去重与内部消息关联。
关联维护先核对平台归属，按用户、会话和内部消息的顺序协调，事务提交由调用方统一控制。
"""

import hashlib
import json

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import delete, select

from app.core.crud.account.user import user_crud
from app.core.crud.message_platform.platform import message_platform_crud
from app.models.message import Message
from app.models.message_platform import MessagePlatform
from app.models.message_platform_message import MessagePlatformMessage as StoredMessagePlatformMessage
from app.models.message_platform_message import MessagePlatformMessageDirection
from app.models.session import ChatSession
from app.providers.database import ensure_sqlite_outer_transaction
from app.schemas.message_platform import MessagePlatformMessage


class CRUDMessagePlatformMessage:
    """负责消息平台消息快照的基础存取与内部消息关联。"""

    @staticmethod
    def _build_external_key(
        *,
        uid: str,
        platform_id: int,
        external_conversation_id: str | None,
        external_message_id: str | None,
    ) -> str | None:
        """根据用户、平台和外部消息标识生成稳定的去重键。"""
        if external_message_id is None:
            return None
        key_source = json.dumps(
            [uid, platform_id, external_conversation_id, external_message_id],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(key_source.encode("utf-8")).hexdigest()

    async def save(
        self,
        db: AsyncSession,
        *,
        uid: str,
        platform_id: int,
        direction: MessagePlatformMessageDirection,
        message: MessagePlatformMessage,
    ) -> StoredMessagePlatformMessage | None:
        """保存消息平台快照并按外部消息标识返回首次创建的记录。"""
        if await user_crud.get_by_uid(db, uid, lock_for_reference_write=True) is None:
            return None
        platform = await message_platform_crud.get_for_update(db, platform_id=platform_id, uid=uid)
        if platform is None:
            return None

        external_key = self._build_external_key(
            uid=uid,
            platform_id=platform_id,
            external_conversation_id=message.external_conversation_id,
            external_message_id=message.external_message_id,
        )
        message_snapshot = message.message.model_dump(
            mode="json",
            include={"role", "type", "content", "attachments", "attachment_types", "created_at"},
        )
        serialized_references = []
        for reference in message.references:
            serialized_references.append(reference.model_dump(mode="json"))
        stored_message = StoredMessagePlatformMessage(
            uid=uid,
            platform_id=platform_id,
            direction=direction,
            external_message_id=message.external_message_id,
            external_conversation_id=message.external_conversation_id,
            external_sender_id=message.external_sender_id,
            external_key=external_key,
            message=message_snapshot,
            references=serialized_references,
        )

        await ensure_sqlite_outer_transaction(db)
        try:
            async with db.begin_nested():
                db.add(stored_message)
                await db.flush()
        except IntegrityError:
            if external_key is None:
                raise
            result = await db.execute(
                select(StoredMessagePlatformMessage)
                .where(
                    StoredMessagePlatformMessage.uid == uid,
                    StoredMessagePlatformMessage.platform_id == platform_id,
                    StoredMessagePlatformMessage.external_key == external_key,
                )
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            existing = result.scalars().first()
            if existing is not None:
                return existing
            raise
        return stored_message

    async def get(
        self,
        db: AsyncSession,
        *,
        uid: str,
        platform_id: int,
        record_id: int,
    ) -> StoredMessagePlatformMessage | None:
        """按用户、平台和本地主键读取消息平台快照。"""
        result = await db.execute(
            select(StoredMessagePlatformMessage)
            .where(
                StoredMessagePlatformMessage.id == record_id,
                StoredMessagePlatformMessage.uid == uid,
                StoredMessagePlatformMessage.platform_id == platform_id,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def get_by_external_id(
        self,
        db: AsyncSession,
        *,
        uid: str,
        platform_id: int,
        external_conversation_id: str | None,
        external_message_id: str | None,
    ) -> StoredMessagePlatformMessage | None:
        """按精确外部标识读取用户平台范围内的消息快照。"""
        external_key = self._build_external_key(
            uid=uid,
            platform_id=platform_id,
            external_conversation_id=external_conversation_id,
            external_message_id=external_message_id,
        )
        if external_key is None:
            return None
        result = await db.execute(
            select(StoredMessagePlatformMessage)
            .where(
                StoredMessagePlatformMessage.uid == uid,
                StoredMessagePlatformMessage.platform_id == platform_id,
                StoredMessagePlatformMessage.external_key == external_key,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def list_by_internal_message(
        self,
        db: AsyncSession,
        *,
        uid: str,
        platform_id: int,
        internal_message_id: int,
        after_id: int | None = None,
        limit: int = 100,
    ) -> list[StoredMessagePlatformMessage]:
        """按实际片段保存顺序分页读取内部消息关联的平台快照。"""
        statement = select(StoredMessagePlatformMessage).where(
            StoredMessagePlatformMessage.uid == uid,
            StoredMessagePlatformMessage.platform_id == platform_id,
            StoredMessagePlatformMessage.internal_message_id == internal_message_id,
        )
        if after_id is not None:
            statement = statement.where(StoredMessagePlatformMessage.id > after_id)
        statement = statement.order_by(StoredMessagePlatformMessage.id.asc()).limit(limit).execution_options(populate_existing=True)
        result = await db.execute(statement)
        return list(result.scalars().all())

    async def _association_is_valid(
        self,
        db: AsyncSession,
        *,
        uid: str,
        platform_id: int,
        session_id: str,
        internal_message_id: int | None,
    ) -> bool:
        """锁定并核实会话及内部消息的用户、平台归属。"""
        session_result = await db.execute(select(ChatSession).where(ChatSession.uid == uid, ChatSession.session_id == session_id).with_for_update().execution_options(populate_existing=True))
        session = session_result.scalars().first()
        if session is None:
            return False
        if session.message_platform_id != platform_id:
            return False
        if internal_message_id is None:
            return True
        message_result = await db.execute(
            select(Message)
            .where(
                Message.id == internal_message_id,
                Message.uid == uid,
                Message.session_id == session_id,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return message_result.scalars().first() is not None

    async def link_internal_message(
        self,
        db: AsyncSession,
        *,
        uid: str,
        platform_id: int,
        record_id: int,
        session_id: str,
        internal_message_id: int | None = None,
    ) -> bool:
        """核实真实会话归属并补充平台快照的内部消息关联。"""
        if await user_crud.get_by_uid(db, uid, lock_for_reference_write=True) is None:
            return False
        platform_result = await db.execute(select(MessagePlatform.id).where(MessagePlatform.id == platform_id, MessagePlatform.uid == uid))
        if platform_result.scalar_one_or_none() is None:
            return False
        association_is_valid = await self._association_is_valid(
            db,
            uid=uid,
            platform_id=platform_id,
            session_id=session_id,
            internal_message_id=internal_message_id,
        )
        if not association_is_valid:
            return False
        record_result = await db.execute(
            select(StoredMessagePlatformMessage)
            .where(
                StoredMessagePlatformMessage.id == record_id,
                StoredMessagePlatformMessage.uid == uid,
                StoredMessagePlatformMessage.platform_id == platform_id,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        record = record_result.scalars().first()
        if record is None:
            return False
        if record.session_id is not None and record.session_id != session_id:
            return False
        if internal_message_id is not None and record.internal_message_id is not None and record.internal_message_id != internal_message_id:
            return False
        record.session_id = session_id
        if internal_message_id is not None:
            record.internal_message_id = internal_message_id
        db.add(record)
        await db.flush()
        return True

    async def remove(
        self,
        db: AsyncSession,
        *,
        uid: str,
        platform_id: int,
        record_id: int,
    ) -> int:
        """按用户、平台和本地主键删除消息平台快照并刷新事务。"""
        if await user_crud.get_by_uid(db, uid, lock_for_reference_write=True) is None:
            return 0
        result = await db.execute(
            delete(StoredMessagePlatformMessage).where(
                StoredMessagePlatformMessage.id == record_id,
                StoredMessagePlatformMessage.uid == uid,
                StoredMessagePlatformMessage.platform_id == platform_id,
            )
        )
        await db.flush()
        return result.rowcount or 0


message_platform_message_crud = CRUDMessagePlatformMessage()
