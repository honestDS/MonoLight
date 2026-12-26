from sqlalchemy import exists
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.session_reply_queue.child_delivery import complete_failed_parent_child_results
from app.models.session_reply_work_item import SessionReplyWorkItem, SessionReplyWorkStatus
from app.models.subagent import SubagentToolCall
from app.providers.database import ensure_sqlite_outer_transaction

MIGRATION_ID = "20261226_01_complete_failed_subagent_results"

_BATCH_SIZE = 200


async def migrate(session: AsyncSession) -> None:
    await ensure_sqlite_outer_transaction(session)

    last_id = 0
    while True:
        statement = (
            select(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.id > last_id,
                SessionReplyWorkItem.status == SessionReplyWorkStatus.FAILED,
                SessionReplyWorkItem.subagent_id.is_(None),
                exists(
                    select(SubagentToolCall.id).where(
                        SubagentToolCall.parent_work_id == SessionReplyWorkItem.id,
                        SubagentToolCall.delivered.is_(False),
                    )
                ),
            )
            .order_by(SessionReplyWorkItem.id.asc())
            .limit(_BATCH_SIZE)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        rows = list((await session.execute(statement)).scalars().all())
        if not rows:
            break

        for work in rows:
            if work.id is None:
                continue
            await complete_failed_parent_child_results(session, work=work)
            last_id = work.id

    await session.flush()
