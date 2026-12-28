"""
接收本次用户输入及附件，关联会话使用的 Profile，并以待处理状态保存初始消息。
"""

from typing import (
    Any,
)

from sqlalchemy.ext.asyncio import (
    AsyncSession,
)

from app.core.constants import ERR_PROFILE_NOT_FOUND
from app.core.crud.session.session import session_crud
from app.core.exceptions import ResourceNotFoundException
from app.core.utils.dispatcher.save_message import save_message
from app.models.message import (
    InternalMessage,
    MessageRole,
    MessageType,
)
from app.models.profile import (
    Profile,
)


async def save_initial_message(
    db: AsyncSession,
    session_id: str,
    uid: str,
    profile: Profile,
    message: Any,
    attachments: list[str] | None,
    source: str = "http",
) -> InternalMessage:
    """建立会话的配置关联并保存本轮待处理用户消息。"""
    # 初始保存消息 (设置 is_processed=False，锁获取后才标记 True)
    profile_id = profile.id if profile and profile.id else -1
    if profile_id > 0:
        session = await session_crud.upsert_profile(
            db,
            session_id=session_id,
            uid=uid,
            profile_id=profile_id,
            source=source,
        )
        if session is None:
            raise ResourceNotFoundException(ERR_PROFILE_NOT_FOUND)

    initial_msg_obj = InternalMessage.from_user_input(
        content=message,
        attachments=attachments,
    )
    return await save_message(
        db,
        session_id,
        uid,
        MessageRole.USER,
        MessageType.TEXT,
        initial_msg_obj,
        profile_id,
        is_processed=False,
    )
