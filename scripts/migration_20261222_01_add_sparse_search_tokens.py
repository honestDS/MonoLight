from sqlalchemy import JSON, Boolean, Column, ForeignKey, Integer, MetaData, String, Table
from sqlalchemy.ext.asyncio import AsyncSession

MIGRATION_ID = "20261222_01_add_sparse_search_tokens"

_METADATA = MetaData()
_MESSAGE = Table(
    "message",
    _METADATA,
    Column("id", Integer, primary_key=True),
)
_SESSION_REPLY_WORK_ITEM = Table(
    "session_reply_work_item",
    _METADATA,
    Column("id", Integer, primary_key=True),
)

_CHAT_HISTORY_SEARCH_TOKEN = Table(
    "chat_history_search_token",
    _METADATA,
    Column("message_id", Integer, ForeignKey("message.id", ondelete="CASCADE"), primary_key=True),
    Column("uid", String(100), nullable=False, index=True),
    Column("content_hash", String(64), nullable=False),
    Column("tokenizer_version", Integer, nullable=False),
    Column("tokens", JSON, nullable=False),
)
_SPARSE_SEARCH_COLLECTION = Table(
    "sparse_search_collection",
    _METADATA,
    Column("collection_name", String(255), primary_key=True),
    Column("generation", Integer, default=0, nullable=False),
    Column("deleted", Boolean, default=False, nullable=False),
)
_COLLECTION_SEARCH_TOKEN = Table(
    "collection_search_token",
    _METADATA,
    Column(
        "collection_name",
        String(255),
        ForeignKey("sparse_search_collection.collection_name", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("item_id", String(255), primary_key=True),
    Column("content_hash", String(64), nullable=False),
    Column("tokenizer_version", Integer, nullable=False),
    Column("tokens", JSON, nullable=False),
)
_CHAT_HISTORY_SEARCH_WINDOW = Table(
    "chat_history_search_window",
    _METADATA,
    Column("work_id", Integer, ForeignKey("session_reply_work_item.id", ondelete="CASCADE"), primary_key=True),
    Column("uid", String(100), nullable=False, index=True),
    Column("before_message_id", Integer, nullable=True),
    Column("candidate_k", Integer, nullable=False),
)

_NEW_TABLES = (
    _CHAT_HISTORY_SEARCH_TOKEN,
    _SPARSE_SEARCH_COLLECTION,
    _COLLECTION_SEARCH_TOKEN,
    _CHAT_HISTORY_SEARCH_WINDOW,
)


async def migrate(session: AsyncSession) -> None:
    connection = await session.connection()
    await connection.run_sync(lambda sync_connection: _METADATA.create_all(sync_connection, tables=list(_NEW_TABLES), checkfirst=True))
