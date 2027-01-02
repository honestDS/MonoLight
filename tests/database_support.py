import asyncio
import hashlib
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.sql.schema import Table
from sqlmodel import SQLModel

from app.models.audit import AuditRecord
from app.models.background_task import BackgroundTask
from app.models.knowledge_base import KnowledgeBase, KnowledgeBaseCollectionOwner
from app.models.memory import LongTermMemoryStore
from app.models.message import Message
from app.models.profile import Profile
from app.models.retrieval import ChatHistorySearchToken, ChatHistorySearchWindow, CollectionSearchToken, SparseSearchCollection
from app.models.session import ChatSession
from app.models.session_activity import SessionActivitySummary
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SessionReplyCheckpointMessage,
    SessionReplyCheckpointMessageReference,
    SessionReplyWorkCheckpoint,
    SessionReplyWorkItem,
)
from app.models.subagent import Subagent, SubagentBoardPost, SubagentToolCall, SubagentWork
from app.models.terminal_session import TerminalSession

_TEMPLATE_ROOT = tempfile.TemporaryDirectory(prefix="monolight-pytest-schema-")
_TEMPLATE_PATHS: dict[tuple[str, ...], Path] = {}


def _resolve_tables(tables: Iterable[Table] | None) -> tuple[tuple[str, ...], tuple[Table, ...] | None]:
    if tables is None:
        resolved = tuple(SQLModel.metadata.tables.values())
        return tuple(sorted(table.key for table in resolved)), None

    resolved = list(tables)
    dependencies = ()
    if Message.__table__ in resolved or Profile.__table__ in resolved:
        dependencies = (
            Message.__table__,
            ChatSession.__table__,
            Profile.__table__,
            ChatHistorySearchToken.__table__,
            ChatHistorySearchWindow.__table__,
            SessionReplyWorkItem.__table__,
        )
    if KnowledgeBase.__table__ in resolved or LongTermMemoryStore.__table__ in resolved:
        dependencies += (SparseSearchCollection.__table__, CollectionSearchToken.__table__)
    if KnowledgeBase.__table__ in resolved:
        dependencies += (KnowledgeBaseCollectionOwner.__table__,)
    if BackgroundTask.__table__ in resolved:
        dependencies += (ChatSession.__table__, SessionActivitySummary.__table__)
    for dependency in dependencies:
        if dependency not in resolved:
            resolved.append(dependency)
    if SessionReplyWorkItem.__table__ in resolved:
        for dependency in (
            AuditRecord.__table__,
            BackgroundTask.__table__,
            TerminalSession.__table__,
            SessionReplyWorkCheckpoint.__table__,
            SessionReplyCheckpointMessage.__table__,
            SessionReplyCheckpointMessageReference.__table__,
            Subagent.__table__,
            SubagentWork.__table__,
            SubagentToolCall.__table__,
            SubagentBoardPost.__table__,
            SessionActivitySummary.__table__,
            SessionReplyStreamEvent.__table__,
        ):
            if dependency not in resolved:
                resolved.append(dependency)
    resolved = tuple(resolved)
    return tuple(sorted(table.key for table in resolved)), resolved


async def clone_sqlite_schema(database_path: str | Path, *, tables: Iterable[Table] | None = None) -> None:
    target_path = Path(database_path)
    schema_key, resolved_tables = _resolve_tables(tables)
    template_path = _TEMPLATE_PATHS.get(schema_key)

    if template_path is None:
        digest = hashlib.sha256("\0".join(schema_key).encode()).hexdigest()[:16]
        template_path = Path(_TEMPLATE_ROOT.name) / f"schema-{digest}.db"
        template_engine = create_async_engine(f"sqlite+aiosqlite:///{template_path.as_posix()}")

        @event.listens_for(template_engine.sync_engine, "connect")
        def configure_template_connection(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA journal_mode=MEMORY")
                cursor.execute("PRAGMA synchronous=OFF")
            finally:
                cursor.close()

        try:
            async with template_engine.begin() as connection:
                await connection.run_sync(
                    lambda sync_connection: SQLModel.metadata.create_all(
                        sync_connection,
                        tables=resolved_tables,
                    )
                )
        finally:
            await template_engine.dispose()

        _TEMPLATE_PATHS[schema_key] = template_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(shutil.copyfile, template_path, target_path)
