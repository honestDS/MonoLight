"""
在回复工作归属校验后保存工具执行回执与审计关联，并同步本轮和完整对话的消息列表。
"""

from sqlalchemy.ext.asyncio import (
    AsyncSession,
)

from app.core.crud.session.reply_work_item import ensure_session_reply_work_claim
from app.core.utils.dispatcher.save_message import save_message
from app.models.message import (
    InternalMessage,
    MessageRole,
    MessageType,
)


async def save_tool_response(
    db: AsyncSession,
    session_id: str,
    uid: str,
    profile_id: int,
    tool_res: InternalMessage,
    messages: list[InternalMessage],
    turn_messages: list[InternalMessage],
    audit_record_id: int | None = None,
    dedupe_key: str | None = None,
) -> InternalMessage:
    """保存工具结果，补入持久化编号和时间，再追加到对话及本轮消息列表。"""
    stored_tool_res = tool_res.model_copy()

    await ensure_session_reply_work_claim(db, commit=False)
    saved_msg = await save_message(
        db,
        session_id,
        uid,
        MessageRole.TOOL,
        MessageType.TOOL_RESULT,
        stored_tool_res,
        profile_id,
        is_processed=True,
        audit_record_id=audit_record_id,
        audit_tool_call_id=tool_res.tool_call_id if audit_record_id is not None else None,
        dedupe_key=dedupe_key,
    )
    stored_tool_res.id = saved_msg.id
    stored_tool_res.created_at = saved_msg.created_at
    stored_tool_res.type = saved_msg.type
    messages.append(stored_tool_res)
    turn_messages.append(stored_tool_res)
    return stored_tool_res
