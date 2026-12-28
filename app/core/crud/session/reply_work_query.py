"""
会话回复工作读取、检查点与恢复数据访问；为工作 CRUD 组合类提供查询能力。
"""

from copy import deepcopy
from datetime import timedelta
from typing import Any

from sqlalchemy import and_, delete, exists, func, or_, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import ERR_SESSION_REPLY_CHECKPOINT_INVALID
from app.core.crud.session.reply_checkpoint_message import session_reply_checkpoint_message_crud
from app.core.crud.session.reply_work_common import _is_subagent_board_review, _work_category_expression
from app.core.crud.session.reply_work_protection import _TERMINAL_STATUS_VALUES
from app.core.i18n import t
from app.core.utils.time import get_local_time
from app.models.audit import AuditRecord
from app.models.message import Message, MessageRole, MessageType
from app.models.session_reply_stream_event import SessionReplyStreamEvent
from app.models.session_reply_work_item import (
    SESSION_REPLY_ACTIVE_STATUSES,
    SESSION_REPLY_TERMINAL_STATUSES,
    SessionReplySourceType,
    SessionReplyWorkCategory,
    SessionReplyWorkCheckpoint,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)


class CRUDSessionReplyWorkQuery:
    async def get(self, db: AsyncSession, work_id: int) -> SessionReplyWorkItem | None:
        # 按工作编号读取会话回复工作记录。
        result = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.id == work_id))
        return result.scalars().first()

    async def _get_checkpoint_payload(self, db: AsyncSession, work_id: int) -> dict[str, Any] | None:
        # 按工作编号读取检查点存储正文与消息引用。
        result = await db.execute(select(SessionReplyWorkCheckpoint.checkpoint).where(SessionReplyWorkCheckpoint.work_id == work_id))
        return result.scalar_one_or_none()

    async def _save_checkpoint_payload(self, db: AsyncSession, work_id: int, checkpoint: dict[str, Any]) -> None:
        # 按工作编号保存检查点正文与消息引用。
        existing_checkpoint = await self._get_checkpoint_payload(db, work_id)
        if existing_checkpoint is None:
            db.add(SessionReplyWorkCheckpoint(work_id=work_id, checkpoint=checkpoint))
            await db.flush()
            return
        if existing_checkpoint == checkpoint:
            return
        await db.execute(update(SessionReplyWorkCheckpoint).where(SessionReplyWorkCheckpoint.work_id == work_id).values(checkpoint=checkpoint))

    async def get_checkpoint(self, db: AsyncSession, work_id: int) -> dict[str, Any] | None:
        # 读取检查点并恢复其中的消息正文。
        checkpoint = await self._get_checkpoint_payload(db, work_id)
        if checkpoint is None:
            return None
        restored_checkpoint = deepcopy(checkpoint)
        message_keys: list[str] = []
        message_group_lengths: list[int] = []
        message_ids: list[int] = []
        for key in ("messages", "turn_messages"):
            if key not in restored_checkpoint:
                continue
            group_ids = restored_checkpoint[key]
            message_keys.append(key)
            message_group_lengths.append(len(group_ids))
            for message_id in group_ids:
                message_ids.append(message_id)
        if message_keys:
            loaded_messages = await session_reply_checkpoint_message_crud.load_messages(db, work_id, message_ids)
            offset = 0
            for index, key in enumerate(message_keys):
                group_length = message_group_lengths[index]
                restored_checkpoint[key] = loaded_messages[offset : offset + group_length]
                offset += group_length
        return restored_checkpoint

    async def get_checkpoint_metadata(self, db: AsyncSession, work_id: int) -> dict[str, Any] | None:
        # 读取检查点状态元数据，消息正文由完整检查点读取接口承接。
        checkpoint = await self._get_checkpoint_payload(db, work_id)
        if checkpoint is None:
            return None
        metadata: dict[str, Any] = {}
        for key, value in deepcopy(checkpoint).items():
            if key not in ("messages", "turn_messages"):
                metadata[key] = value
        return metadata

    async def save_checkpoint(self, db: AsyncSession, work_id: int, checkpoint: dict[str, Any]) -> None:
        # 保存检查点正文，复用消息表存储其中的消息内容。
        # 调用方须在同一事务内先完成工作行条件写入或持有行锁，以串行化多执行者更新。
        lightweight_checkpoint: dict[str, Any] = {}
        message_keys: list[str] = []
        message_groups: list[list[dict[str, Any]]] = []
        for key, value in checkpoint.items():
            if key == "messages" or key == "turn_messages":
                if not isinstance(value, list):
                    raise ValueError(t(ERR_SESSION_REPLY_CHECKPOINT_INVALID))
                message_keys.append(key)
                message_groups.append(value)
            else:
                lightweight_checkpoint[key] = deepcopy(value)

        message_id_groups = await session_reply_checkpoint_message_crud.save_groups(
            db,
            work_id,
            "checkpoint",
            message_groups,
        )
        for index, key in enumerate(message_keys):
            lightweight_checkpoint[key] = message_id_groups[index]
        await self._save_checkpoint_payload(db, work_id, lightweight_checkpoint)

    async def save_checkpoint_metadata(self, db: AsyncSession, work_id: int, metadata: dict[str, Any]) -> None:
        # 保存检查点元数据并保留既有正文引用。
        if "messages" in metadata or "turn_messages" in metadata:
            raise ValueError(t(ERR_SESSION_REPLY_CHECKPOINT_INVALID))

        existing_checkpoint = await self._get_checkpoint_payload(db, work_id)
        lightweight_checkpoint: dict[str, Any] = {}
        if existing_checkpoint is not None:
            for key in ("messages", "turn_messages"):
                if key in existing_checkpoint:
                    lightweight_checkpoint[key] = deepcopy(existing_checkpoint[key])
        for key, value in metadata.items():
            lightweight_checkpoint[key] = deepcopy(value)
        await self._save_checkpoint_payload(db, work_id, lightweight_checkpoint)

    async def save_frozen_context(self, db: AsyncSession, work_id: int, messages: list[dict[str, Any]]) -> list[int]:
        # 保存冻结上下文消息并返回消息编号。
        message_id_groups = await session_reply_checkpoint_message_crud.save_groups(db, work_id, "frozen", [messages])
        return message_id_groups[0]

    async def get_frozen_context(self, db: AsyncSession, work: SessionReplyWorkItem) -> list[dict[str, Any]] | None:
        # 读取工作记录关联的冻结消息正文。
        execution_state = work.execution_state if isinstance(work.execution_state, dict) else {}
        if "frozen_context_message_ids" not in execution_state:
            return None
        return await session_reply_checkpoint_message_crud.load_messages(
            db,
            work.id,
            execution_state["frozen_context_message_ids"],
        )

    async def delete_checkpoint(self, db: AsyncSession, work_id: int) -> None:
        # 删除工作检查点正文及消息引用。
        # 调用方须在同一事务内先完成工作行条件写入或持有行锁，以串行化多执行者更新。
        await db.execute(delete(SessionReplyWorkCheckpoint).where(SessionReplyWorkCheckpoint.work_id == work_id))
        await session_reply_checkpoint_message_crud.delete_references(db, work_id, "checkpoint")

    async def get_audit_source_work(
        self,
        db: AsyncSession,
        *,
        audit_record_id: int,
        uid: str,
        session_id: str,
        profile_id: int,
    ) -> SessionReplyWorkItem | None:
        # 按审计记录、用户会话与配置范围读取来源工作。
        result = await db.execute(
            select(SessionReplyWorkItem)
            .join(AuditRecord, AuditRecord.source_work_id == SessionReplyWorkItem.id)
            .where(
                AuditRecord.id == audit_record_id,
                AuditRecord.uid == uid,
                AuditRecord.session_id == session_id,
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.profile_id == profile_id,
            )
        )
        return result.scalars().first()

    async def get_message_work_id(self, db: AsyncSession, work: SessionReplyWorkItem) -> int | None:
        # 返回本次工作存储消息的归属范围。
        if work.work_type == SessionReplyWorkType.AGENT_WORK:
            return work.id
        if work.work_type != SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION or work.source_type != SessionReplySourceType.AUDIT_RECORD:
            return None
        try:
            audit_record_id = int(work.source_id)
        except (TypeError, ValueError):
            return None

        result = await db.execute(
            select(Message.work_id)
            .join(AuditRecord, AuditRecord.source_assistant_message_id == Message.id)
            .where(
                AuditRecord.id == audit_record_id,
                AuditRecord.uid == work.uid,
                AuditRecord.session_id == work.session_id,
                Message.uid == work.uid,
                Message.session_id == work.session_id,
                Message.role == MessageRole.ASSISTANT,
                Message.type == MessageType.TOOL_CALL,
                Message.profile_id == work.profile_id,
                Message.work_id.is_not(None),
            )
        )
        return work.id if result.scalar() is not None else None

    async def get_by_dedupe_key(self, db: AsyncSession, dedupe_key: str) -> SessionReplyWorkItem | None:
        # 按去重键读取会话回复工作记录。
        result = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.dedupe_key == dedupe_key))
        return result.scalars().first()

    async def get_by_ids(self, db: AsyncSession, work_ids: set[int]) -> list[SessionReplyWorkItem]:
        # 按工作编号集合读取会话回复工作记录。
        if not work_ids:
            return []
        result = await db.execute(select(SessionReplyWorkItem).where(SessionReplyWorkItem.id.in_(work_ids)))
        return list(result.scalars().all())

    async def get_by_input_message(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        message_id: int,
    ) -> SessionReplyWorkItem | None:
        # 按用户会话与输入消息读取对应工作记录。
        result = await db.execute(
            select(SessionReplyWorkItem).where(
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                or_(
                    and_(
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.FOREGROUND_REPLY,
                        SessionReplyWorkItem.source_type == SessionReplySourceType.USER_MESSAGE,
                        SessionReplyWorkItem.source_id == str(message_id),
                    ),
                    and_(
                        SessionReplyWorkItem.work_type == SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                        SessionReplyWorkItem.execution_state["decision_message_id"].as_integer() == message_id,
                    ),
                ),
            )
        )
        return result.scalars().first()

    async def has_active_interactive_work(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
    ) -> bool:
        # 查询用户会话中处于活动状态的前台回复与已确认工具工作。
        result = await db.execute(
            select(SessionReplyWorkItem.id)
            .where(
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.work_type.in_(
                    [
                        SessionReplyWorkType.FOREGROUND_REPLY,
                        SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                    ]
                ),
                SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
            )
            .limit(1)
        )
        return result.scalar() is not None

    async def list_active_interactive_scopes(self, db: AsyncSession) -> list[tuple[str, str]]:
        # 按工作分类与运行状态读取活跃交互工作的用户会话范围。
        result = await db.execute(
            select(SessionReplyWorkItem.uid, SessionReplyWorkItem.session_id)
            .where(
                SessionReplyWorkItem.subagent_id.is_(None),
                SessionReplyWorkItem.work_type.in_(
                    [
                        SessionReplyWorkType.FOREGROUND_REPLY,
                        SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                    ]
                ),
                SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
                _work_category_expression(SessionReplyWorkItem.__table__) == SessionReplyWorkCategory.FOREGROUND.value,
            )
            .distinct()
        )
        return [(uid, session_id) for uid, session_id in result.all()]

    async def list_recent_http_for_sessions(
        self,
        db: AsyncSession,
        *,
        uid: str,
        is_admin: bool = False,
        session_ids: list[str],
        limit_per_session: int = 30,
    ) -> list[SessionReplyWorkItem]:
        # 按 HTTP 消息来源、用户会话、工作状态与队列序号读取近期交互工作。
        if not session_ids:
            return []

        common_conditions = [
            SessionReplyWorkItem.session_id.in_(session_ids),
            SessionReplyWorkItem.work_type.in_(
                [
                    SessionReplyWorkType.FOREGROUND_REPLY,
                    SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                ]
            ),
            SessionReplyWorkItem.execution_state["message_source"].as_string() == "http",
        ]
        if not is_admin:
            common_conditions.append(SessionReplyWorkItem.uid == uid)
        terminal_ranked = (
            select(
                SessionReplyWorkItem.id.label("work_id"),
                func.row_number()
                .over(
                    partition_by=SessionReplyWorkItem.session_id,
                    order_by=SessionReplyWorkItem.sequence_no.desc(),
                )
                .label("terminal_row_number"),
            )
            .where(
                *common_conditions,
                SessionReplyWorkItem.status.in_(SESSION_REPLY_TERMINAL_STATUSES),
                SessionReplyWorkItem.updated_at >= get_local_time() - timedelta(hours=24),
            )
            .subquery()
        )
        result = await db.execute(
            select(SessionReplyWorkItem)
            .where(
                *common_conditions,
                or_(
                    SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
                    SessionReplyWorkItem.id.in_(select(terminal_ranked.c.work_id).where(terminal_ranked.c.terminal_row_number <= limit_per_session)),
                ),
            )
            .order_by(SessionReplyWorkItem.session_id.desc(), SessionReplyWorkItem.sequence_no.desc())
        )
        return list(result.scalars().all())

    async def get_next_for_session_resume(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        history_message_id: int,
        after_sequence_no: int,
        interactive_only: bool = False,
    ) -> SessionReplyWorkItem | None:
        # 按用户会话、历史消息、工作状态与队列序号读取可恢复工作。
        unseen_turn = exists(
            select(SessionReplyStreamEvent.id).where(
                SessionReplyStreamEvent.work_id == SessionReplyWorkItem.id,
                SessionReplyStreamEvent.event["type"].as_string() == "turn_end",
                SessionReplyStreamEvent.event["message_id"].as_integer() > history_message_id,
            )
        )
        conditions = [
            SessionReplyWorkItem.uid == uid,
            SessionReplyWorkItem.session_id == session_id,
            SessionReplyWorkItem.sequence_no > after_sequence_no,
            SessionReplyWorkItem.status != SessionReplyWorkStatus.MERGED,
        ]
        visibility_conditions = [
            SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
            SessionReplyWorkItem.result_message_id > history_message_id,
            unseen_turn,
        ]
        if interactive_only:
            conditions.append(
                SessionReplyWorkItem.work_type.in_(
                    [
                        SessionReplyWorkType.FOREGROUND_REPLY,
                        SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
                    ]
                )
            )
            visibility_conditions.append(
                and_(
                    SessionReplyWorkItem.status == SessionReplyWorkStatus.CANCELLED,
                    SessionReplyWorkItem.result_message_id.is_(None),
                )
            )
        result = await db.execute(select(SessionReplyWorkItem).where(*conditions, or_(*visibility_conditions)).order_by(SessionReplyWorkItem.sequence_no, SessionReplyWorkItem.id).limit(1))
        return result.scalars().first()

    async def resolve_merged_target(self, db: AsyncSession, work_id: int) -> SessionReplyWorkItem | None:
        # 沿合并链定位实际工作。
        current = await self.get(db, work_id)
        visited: set[int] = set()
        while current and current.status == SessionReplyWorkStatus.MERGED and current.merged_into_id:
            if current.id is None or current.id in visited:
                return None
            visited.add(current.id)
            current = await self.get(db, current.merged_into_id)
        return current

    async def list_contiguous_foreground(
        self,
        db: AsyncSession,
        *,
        work: SessionReplyWorkItem,
    ) -> list[SessionReplyWorkItem]:
        # 按同会话、配置与队列边界读取连续可合并前台工作。
        work_category = _work_category_expression(SessionReplyWorkItem.__table__)
        blocking_sequence_result = await db.execute(
            select(SessionReplyWorkItem.sequence_no)
            .where(
                SessionReplyWorkItem.session_id == work.session_id,
                SessionReplyWorkItem.sequence_no > work.sequence_no,
                SessionReplyWorkItem.status.not_in(_TERMINAL_STATUS_VALUES),
                SessionReplyWorkItem.status != SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
                work_category == SessionReplyWorkCategory.FOREGROUND.value,
                or_(
                    SessionReplyWorkItem.work_type != SessionReplyWorkType.FOREGROUND_REPLY,
                    SessionReplyWorkItem.profile_id != work.profile_id,
                    _is_subagent_board_review(),
                ),
            )
            .order_by(SessionReplyWorkItem.sequence_no)
            .limit(1)
        )
        blocking_sequence = blocking_sequence_result.scalar()
        conditions = [
            SessionReplyWorkItem.session_id == work.session_id,
            SessionReplyWorkItem.sequence_no >= work.sequence_no,
            SessionReplyWorkItem.work_type == SessionReplyWorkType.FOREGROUND_REPLY,
            SessionReplyWorkItem.profile_id == work.profile_id,
            SessionReplyWorkItem.status.in_(
                [
                    SessionReplyWorkStatus.READY_FOR_LLM,
                    SessionReplyWorkStatus.RUNNING,
                ]
            ),
        ]
        if blocking_sequence is not None:
            conditions.append(SessionReplyWorkItem.sequence_no < blocking_sequence)
        result = await db.execute(select(SessionReplyWorkItem).where(and_(*conditions)).order_by(SessionReplyWorkItem.sequence_no))
        contiguous: list[SessionReplyWorkItem] = []
        for item in result.scalars().all():
            if item.id != work.id and item.input_message_ids:
                break
            contiguous.append(item)
        return contiguous
