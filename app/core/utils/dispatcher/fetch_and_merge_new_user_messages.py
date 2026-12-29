"""
读取会话中待处理的用户消息，合并正文和附件，提交处理标记并保留全部来源消息编号。
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import ERR_CONTEXT_SUMMARY_MESSAGE_ID_REQUIRED
from app.core.crud.session.message import message_crud
from app.core.i18n import t
from app.core.utils.context_messages import merge_user_message_contents
from app.core.utils.dispatcher.user_input_batch import UserInputBatch
from app.core.utils.message_references import merge_message_references
from app.models.message import InternalMessage, MessageRole, decode_message_content


async def fetch_and_merge_new_user_messages(
    db: AsyncSession,
    session_id: str,
    uid: str,
    max_tokens: int = 0,
) -> UserInputBatch | None:
    """
    检索并合并未处理的新产生用户消息
    """
    raw_messages = await message_crud.get_unprocessed_messages(db, session_id=session_id, uid=uid)
    # 仅处理未标记的用户消息
    user_messages = []
    for message in raw_messages:
        if message.role == MessageRole.USER:
            user_messages.append(message)
    if not user_messages:
        return None

    source_message_ids: list[int] = []
    seen_message_ids: set[int] = set()
    for message in user_messages:
        if message.id is None:
            raise ValueError(t(ERR_CONTEXT_SUMMARY_MESSAGE_ID_REQUIRED))
        if message.id not in seen_message_ids:
            seen_message_ids.add(message.id)
            source_message_ids.append(message.id)

    # 合并内容与附件
    merged_content = []
    merged_attachments = []
    for message in user_messages:
        content = decode_message_content(message.content, message.content_format)
        if content:
            if isinstance(content, list):
                merged_content.append(content)
            else:
                merged_content.append(content.strip())
        if message.attachments:
            merged_attachments.extend(message.attachments)

    # 标记为已处理 (通过 ORM 对象属性更新方式)
    for message in user_messages:
        message.is_processed = True
        db.add(message)
    await db.commit()

    # 返回合并后的单条 InternalMessage
    combined_message = InternalMessage.from_user_input(
        id=source_message_ids[-1],
        content=merge_user_message_contents(merged_content) if merged_content else None,
        attachments=list(dict.fromkeys(merged_attachments)) if merged_attachments else None,
        message_references=merge_message_references(user_messages),
    )
    return UserInputBatch(
        messages=(combined_message,),
        source_message_ids=tuple(source_message_ids),
    )
