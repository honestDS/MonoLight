from sqlalchemy import JSON, Integer, String, and_, cast, column, delete, exists, func, literal, or_, select, table
from sqlalchemy.ext.asyncio import AsyncSession

from app.providers.database import ensure_sqlite_outer_transaction

MIGRATION_ID = "20261226_02_cleanup_orphan_work_messages"

_BATCH_SIZE = 200

_MESSAGE_TYPES = ("SCHEDULED_TASK_TRIGGER", "TOOL_CALL", "TOOL_RESULT")
_SOURCE_TYPES = ("USER_MESSAGE", "TOOL_RESULT", "SCHEDULED_TASK_RUN")

_MESSAGE = table(
    "message",
    column("id", Integer),
    column("type", String),
    column("work_id", Integer),
    column("audit_record_id", Integer),
)

_WORK_ITEM = table(
    "session_reply_work_item",
    column("id", Integer),
    column("input_message_ids", JSON),
    column("result_message_id", Integer),
    column("source_type", String),
    column("source_id", String),
)

_AUDIT_RECORD = table(
    "audit_record",
    column("source_assistant_message_id", Integer),
    column("decision_message_id", Integer),
)

_AUDIT_TOOL_RESULT_VERSION = table(
    "audit_tool_result_version",
    column("source_assistant_message_id", Integer),
    column("message_id", Integer),
)

_SUBAGENT_TOOL_CALL = table(
    "subagent_tool_call",
    column("tool_result_message_id", Integer),
)

_WORK_CHECKPOINT = table(
    "session_reply_work_checkpoint",
    column("work_id", Integer),
    column("checkpoint", JSON),
)

_CHECKPOINT_MESSAGE = table(
    "session_reply_checkpoint_message",
    column("id", Integer),
    column("payload", JSON),
)


def _json_array_contains(json_column, path: str, dialect_name: str):
    if dialect_name == "sqlite":
        json_values = func.json_each(json_column, literal(path)).table_valued("value")
        return exists(select(json_values.c.value).where(json_values.c.value == _MESSAGE.c.id).correlate(_MESSAGE))
    return func.json_contains(json_column, cast(_MESSAGE.c.id, String), literal(path)) == 1


def _candidate_condition(max_message_id: int, dialect_name: str):
    work_item_reference = exists(
        select(_WORK_ITEM.c.id).where(
            or_(
                _WORK_ITEM.c.result_message_id == _MESSAGE.c.id,
                _json_array_contains(_WORK_ITEM.c.input_message_ids, "$", dialect_name),
                and_(
                    _WORK_ITEM.c.source_type.in_(_SOURCE_TYPES),
                    _WORK_ITEM.c.source_id == cast(_MESSAGE.c.id, String),
                ),
            )
        )
    )
    checkpoint_message_reference = exists(select(_CHECKPOINT_MESSAGE.c.id).where(_CHECKPOINT_MESSAGE.c.payload["id"].as_integer() == _MESSAGE.c.id))
    checkpoint_reference = exists(
        select(_WORK_CHECKPOINT.c.work_id).where(
            _json_array_contains(
                _WORK_CHECKPOINT.c.checkpoint,
                "$.pending_resume_message_ids",
                dialect_name,
            )
        )
    )
    return and_(
        _MESSAGE.c.id < max_message_id,
        _MESSAGE.c.work_id.is_not(None),
        _MESSAGE.c.type.in_(_MESSAGE_TYPES),
        _MESSAGE.c.audit_record_id.is_(None),
        ~exists(select(_WORK_ITEM.c.id).where(_WORK_ITEM.c.id == _MESSAGE.c.work_id)),
        ~exists(
            select(_AUDIT_RECORD.c.source_assistant_message_id).where(
                or_(
                    _AUDIT_RECORD.c.source_assistant_message_id == _MESSAGE.c.id,
                    _AUDIT_RECORD.c.decision_message_id == _MESSAGE.c.id,
                )
            )
        ),
        ~exists(
            select(_AUDIT_TOOL_RESULT_VERSION.c.source_assistant_message_id).where(
                or_(
                    _AUDIT_TOOL_RESULT_VERSION.c.source_assistant_message_id == _MESSAGE.c.id,
                    _AUDIT_TOOL_RESULT_VERSION.c.message_id == _MESSAGE.c.id,
                )
            )
        ),
        ~exists(select(_SUBAGENT_TOOL_CALL.c.tool_result_message_id).where(_SUBAGENT_TOOL_CALL.c.tool_result_message_id == _MESSAGE.c.id)),
        ~work_item_reference,
        ~checkpoint_message_reference,
        ~checkpoint_reference,
    )


async def migrate(session: AsyncSession) -> None:
    await ensure_sqlite_outer_transaction(session)

    # 保留最大编号，避免 SQLite 尾部编号复用后再次删除。
    max_result = await session.execute(select(func.max(_MESSAGE.c.id)))
    max_message_id = max_result.scalar()
    if max_message_id is None:
        return

    dialect_name = session.get_bind().dialect.name
    candidate_condition = _candidate_condition(max_message_id, dialect_name)
    last_id = 0
    while True:
        result = await session.execute(select(_MESSAGE.c.id).where(_MESSAGE.c.id > last_id, candidate_condition).order_by(_MESSAGE.c.id.asc()).limit(_BATCH_SIZE).with_for_update())
        message_ids = list(result.scalars().all())
        if not message_ids:
            return

        await session.execute(
            delete(_MESSAGE).where(
                _MESSAGE.c.id.in_(message_ids),
                candidate_condition,
            )
        )
        last_id = message_ids[-1]
