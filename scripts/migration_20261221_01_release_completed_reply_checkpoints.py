from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import SESSION_REPLY_CLEANUP_BATCH_SIZE
from app.core.crud.session.reply_checkpoint_message import session_reply_checkpoint_message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud

MIGRATION_ID = "20261221_01_release_completed_reply_checkpoints"


async def migrate(session: AsyncSession) -> None:
    while True:
        released = await session_reply_work_item_crud.release_completed_checkpoints(session, batch_size=SESSION_REPLY_CLEANUP_BATCH_SIZE)
        if released == 0:
            break

    while True:
        cleaned = await session_reply_checkpoint_message_crud.cleanup_unreferenced(session, limit=SESSION_REPLY_CLEANUP_BATCH_SIZE)
        if cleaned == 0:
            break
