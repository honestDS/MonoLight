"""验证带消息引用的确认关键词始终按普通前台消息处理并取消原确认。"""

import pytest
from sqlalchemy import select

from app.core.session_reply_queue.manager import session_reply_queue_manager
from app.models.audit import AuditExecutionRecord, AuditRecord, AuditRecordStatus
from app.models.message import (
    InternalMessageReference,
    InternalQuotedMessage,
    Message,
    MessageRole,
    MessageType,
)
from app.models.profile import Profile, ProfileConfig
from app.models.session import ChatSession
from app.models.session_reply_work_item import (
    SessionReplySourceType,
    SessionReplyWorkItem,
    SessionReplyWorkType,
)
from app.models.user import User
from tests.integration.audit.test_confirmation_entry_flows import add_pending_confirmation


@pytest.mark.asyncio
@pytest.mark.parametrize("high_risk", [False, True])
@pytest.mark.parametrize(
    ("message", "quote_content"),
    [
        ("同意", "一条引用原文"),
        ("同意", None),
        ("拒绝", "一条引用原文"),
        ("拒绝", None),
    ],
)
async def test_quoted_confirmation_words_remain_foreground_messages(database_factory, message, quote_content, high_risk):
    """验证带引用的同意或拒绝会保留引用、取消原确认并进入前台工作。"""
    profile = Profile(
        id=1,
        uid="owner",
        name="test",
        configs=ProfileConfig.model_validate(
            {
                "security": {"audit_threshold": 5},
                "memory": {"enabled": False, "precheck_enabled": False},
            }
        ).model_dump(mode="json"),
    )

    async with database_factory(foreign_keys=True, wal=True) as factory:
        async with factory() as db:
            db.add_all(
                [
                    User(uid="owner", username="owner"),
                    profile,
                    ChatSession(
                        session_id="session-1",
                        uid="owner",
                        profile_id=1,
                        source="http",
                    ),
                ]
            )
            await db.commit()

            record = await add_pending_confirmation(
                db,
                uid="owner",
                session_id="session-1",
                high_risk=high_risk,
            )
            assert record.id is not None
            record_id = record.id
            message_reference = InternalMessageReference(
                user_message=message,
                quoted_messages=[
                    InternalQuotedMessage(
                        role=MessageRole.ASSISTANT,
                        content=quote_content,
                        title="摘要",
                    )
                ],
            )

            returned_message, work, _status, _events = await session_reply_queue_manager.submit_user_message(
                db,
                uid="owner",
                session_id="session-1",
                profile=profile,
                message=message,
                attachments=None,
                source="http",
                has_quote=False,
                stream_requested=False,
                message_references=[message_reference],
            )

            assert returned_message.type == MessageType.TEXT
            assert returned_message.content == message
            assert returned_message.message_references == [message_reference]
            assert work.work_type == SessionReplyWorkType.FOREGROUND_REPLY
            assert work.source_type == SessionReplySourceType.USER_MESSAGE
            assert work.work_type != SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION

        async with factory() as verification_db:
            persisted_record = await verification_db.get(AuditRecord, record_id)
            assert persisted_record is not None
            assert persisted_record.status == AuditRecordStatus.CANCELLED
            assert persisted_record.execution_claim_token is None

            execution_records = await verification_db.scalars(select(AuditExecutionRecord).where(AuditExecutionRecord.audit_record_id == record_id))
            assert execution_records.first() is None

            persisted_message = await verification_db.scalar(
                select(Message)
                .where(
                    Message.uid == "owner",
                    Message.session_id == "session-1",
                    Message.role == MessageRole.USER,
                    Message.type == MessageType.TEXT,
                    Message.content == message,
                )
                .order_by(Message.id.desc())
            )
            assert persisted_message is not None
            assert persisted_message.message_references == [message_reference.model_dump(mode="json")]
            assert [InternalMessageReference.model_validate(item) for item in persisted_message.message_references] == [message_reference]

            persisted_work = await verification_db.get(SessionReplyWorkItem, work.id)
            assert persisted_work is not None
            assert persisted_work.work_type == SessionReplyWorkType.FOREGROUND_REPLY
            assert persisted_work.source_type == SessionReplySourceType.USER_MESSAGE
