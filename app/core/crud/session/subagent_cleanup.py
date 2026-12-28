"""
负责子代理空闲身份、历史轮次与工作数据的有界清理，维护关联检查点引用、看板版本及事务提交。
"""

from typing import Any

from sqlalchemy import and_, delete, exists, func, or_, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased
from sqlalchemy.sql import Select
from sqlmodel import select

from app.core.constants import (
    SUBAGENT_CLEANUP_BATCH_SIZE,
    SUBAGENT_RETENTION_LIMIT,
    SUBAGENT_ROUND_RETENTION_LIMIT,
)
from app.core.crud.session.reply_work_protection import reply_work_is_protected
from app.core.crud.session.subagent_revision import bump_subagent_board_revisions
from app.models.message import Message, MessageRole, MessageType
from app.models.session_reply_work_item import (
    SessionReplyCheckpointMessage,
    SessionReplyCheckpointMessageReference,
    SessionReplyWorkItem,
)
from app.models.subagent import Subagent, SubagentToolCall, SubagentWork


def _protected_subagent_calls(*, dialect_name: str, child_work_id: Any | None = None) -> Select:
    # 构建父工作调用关联保留查询。
    parent_work = aliased(SessionReplyWorkItem)
    statement = (
        select(1)
        .select_from(SubagentToolCall)
        .join(parent_work, parent_work.id == SubagentToolCall.parent_work_id)
        .where(
            SubagentToolCall.subagent_id == Subagent.id,
            parent_work.uid == Subagent.uid,
            parent_work.session_id == Subagent.session_id,
            parent_work.profile_id == Subagent.profile_id,
            or_(
                SubagentToolCall.delivered.is_(False),
                reply_work_is_protected(parent_work, dialect_name=dialect_name),
            ),
        )
    )
    if child_work_id is not None:
        statement = statement.where(SubagentToolCall.child_work_id == child_work_id)
    return statement.correlate(Subagent, SubagentWork)


def _subagent_round_work_condition(work: Any, child_work_id: Any) -> Any:
    # 匹配轮次初始工作及续接工作。
    return or_(
        work.id == child_work_id,
        work.execution_state["child_work_id"].as_integer() == child_work_id,
    )


class CRUDSubagentCleanup:
    async def _remove_work_data(
        self,
        db: AsyncSession,
        *,
        work_conditions: list[Any],
        uid: str,
        session_id: str,
        profile_id: int,
    ) -> None:
        # 清理限定归属的工作消息、已释放外部引用的检查点正文与工作。
        work_ids = select(SessionReplyWorkItem.id).where(*work_conditions)
        await db.execute(
            delete(Message)
            .where(
                Message.work_id.in_(work_ids),
                Message.uid == uid,
                Message.session_id == session_id,
                Message.profile_id == profile_id,
            )
            .execution_options(synchronize_session=False)
        )

        checkpoint_message_ids = select(SessionReplyCheckpointMessageReference.message_id).where(SessionReplyCheckpointMessageReference.work_id.in_(work_ids)).distinct()
        other_work_reference = (
            select(1)
            .select_from(SessionReplyCheckpointMessageReference)
            .where(
                SessionReplyCheckpointMessageReference.message_id == SessionReplyCheckpointMessage.id,
                SessionReplyCheckpointMessageReference.work_id.not_in(work_ids),
            )
            .correlate(SessionReplyCheckpointMessage)
        )
        await db.execute(
            delete(SessionReplyCheckpointMessage)
            .where(
                SessionReplyCheckpointMessage.id.in_(checkpoint_message_ids),
                ~exists(other_work_reference),
            )
            .execution_options(synchronize_session=False)
        )
        await db.execute(delete(SessionReplyWorkItem).where(*work_conditions).execution_options(synchronize_session=False))

    async def cleanup_idle(
        self,
        db: AsyncSession,
        *,
        retention_limit: int = SUBAGENT_RETENTION_LIMIT,
        batch_size: int = SUBAGENT_CLEANUP_BATCH_SIZE,
    ) -> int:
        # 按每用户保留数量批量清理符合条件的空闲子代理及工作数据，维护看板版本并提交。
        if batch_size <= 0:
            return 0

        dialect_name = db.get_bind().dialect.name
        protected_work = (
            select(1)
            .select_from(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.subagent_id == Subagent.id,
                SessionReplyWorkItem.uid == Subagent.uid,
                SessionReplyWorkItem.session_id == Subagent.session_id,
                SessionReplyWorkItem.profile_id == Subagent.profile_id,
                reply_work_is_protected(SessionReplyWorkItem, dialect_name=dialect_name),
            )
            .correlate(Subagent)
        )
        unfinished_round = (
            select(1)
            .select_from(SubagentWork)
            .where(
                SubagentWork.subagent_id == Subagent.id,
                or_(SubagentWork.result.is_(None), SubagentWork.waiting_confirmation.is_(True)),
            )
            .correlate(Subagent)
        )
        protected_subagent_calls = _protected_subagent_calls(dialect_name=dialect_name)
        eligible_conditions = (
            Subagent.active_child_work_id.is_(None),
            ~exists(protected_work),
            ~exists(unfinished_round),
            ~exists(protected_subagent_calls),
        )

        deleted_count = 0
        changed_session_ids: set[str] = set()
        try:
            retained_count = max(retention_limit, 0)
            ranked_subagents = (
                select(
                    Subagent.id,
                    func.row_number()
                    .over(
                        partition_by=Subagent.uid,
                        order_by=(Subagent.last_called_at.desc(), Subagent.id.desc()),
                    )
                    .label("retention_rank"),
                )
                .where(*eligible_conditions)
                .subquery()
            )
            candidate_ids = select(ranked_subagents.c.id).where(ranked_subagents.c.retention_rank > retained_count)

            candidate_result = await db.execute(
                select(
                    Subagent.id,
                    Subagent.uid,
                    Subagent.session_id,
                    Subagent.profile_id,
                    Subagent.last_called_at,
                )
                .where(Subagent.id.in_(candidate_ids), *eligible_conditions)
                .order_by(Subagent.last_called_at.asc(), Subagent.id.asc())
                .limit(batch_size)
            )
            candidate_rows = candidate_result.all()

            for candidate_id, uid, session_id, profile_id, last_called_at in candidate_rows:
                update_result = await db.execute(
                    update(Subagent)
                    .where(
                        Subagent.id == candidate_id,
                        Subagent.uid == uid,
                        Subagent.session_id == session_id,
                        Subagent.profile_id == profile_id,
                        Subagent.last_called_at == last_called_at,
                        *eligible_conditions,
                    )
                    .values(last_called_at=Subagent.last_called_at)
                    .execution_options(synchronize_session=False)
                )
                if update_result.rowcount != 1:
                    continue

                work_conditions = [
                    SessionReplyWorkItem.subagent_id == candidate_id,
                    SessionReplyWorkItem.uid == uid,
                    SessionReplyWorkItem.session_id == session_id,
                    SessionReplyWorkItem.profile_id == profile_id,
                ]
                await self._remove_work_data(
                    db,
                    work_conditions=work_conditions,
                    uid=uid,
                    session_id=session_id,
                    profile_id=profile_id,
                )
                delete_result = await db.execute(
                    delete(Subagent)
                    .where(
                        Subagent.id == candidate_id,
                        Subagent.uid == uid,
                        Subagent.session_id == session_id,
                        Subagent.profile_id == profile_id,
                    )
                    .execution_options(synchronize_session=False)
                )

                if delete_result.rowcount == 1:
                    deleted_count += 1
                    changed_session_ids.add(session_id)

            await bump_subagent_board_revisions(db, changed_session_ids)
            await db.commit()
            return deleted_count
        except BaseException:
            await db.rollback()
            raise

    async def cleanup_old_rounds(
        self,
        db: AsyncSession,
        *,
        retention_limit: int = SUBAGENT_ROUND_RETENTION_LIMIT,
        batch_size: int = SUBAGENT_CLEANUP_BATCH_SIZE,
    ) -> int:
        # 按每用户保留数量清理可释放的历史轮次及工作数据，保留当前与活跃轮次及恢复与交付引用，维护看板版本并提交。
        if batch_size <= 0:
            return 0

        dialect_name = db.get_bind().dialect.name
        round_work = aliased(SessionReplyWorkItem)
        round_work_scope = (
            round_work.subagent_id == SubagentWork.subagent_id,
            round_work.uid == Subagent.uid,
            round_work.session_id == Subagent.session_id,
            round_work.profile_id == Subagent.profile_id,
        )
        round_work_ids = (
            select(round_work.id)
            .where(
                *round_work_scope,
                _subagent_round_work_condition(round_work, SubagentWork.child_work_id),
            )
            .correlate(Subagent, SubagentWork)
        )
        protected_round_work = (
            select(1)
            .select_from(round_work)
            .where(
                *round_work_scope,
                _subagent_round_work_condition(round_work, SubagentWork.child_work_id),
                reply_work_is_protected(round_work, dialect_name=dialect_name),
            )
            .correlate(Subagent, SubagentWork)
        )
        other_round_work = aliased(SessionReplyWorkItem)
        protected_source_message = (
            select(1)
            .select_from(Message)
            .join(
                SessionReplyCheckpointMessage,
                and_(
                    SessionReplyCheckpointMessage.payload["id"].as_integer() == Message.id,
                    SessionReplyCheckpointMessage.uid == Subagent.uid,
                    SessionReplyCheckpointMessage.session_id == Subagent.session_id,
                ),
            )
            .join(
                SessionReplyCheckpointMessageReference,
                SessionReplyCheckpointMessageReference.message_id == SessionReplyCheckpointMessage.id,
            )
            .join(other_round_work, other_round_work.id == SessionReplyCheckpointMessageReference.work_id)
            .where(
                Message.work_id.in_(round_work_ids),
                Message.uid == Subagent.uid,
                Message.session_id == Subagent.session_id,
                Message.profile_id == Subagent.profile_id,
                Message.role == MessageRole.ASSISTANT,
                # 旧 TOOL_CALL 源行在后续轮次恢复工具结果时仍可能被要求。
                Message.type == MessageType.TOOL_CALL,
                other_round_work.subagent_id == SubagentWork.subagent_id,
                other_round_work.uid == Subagent.uid,
                other_round_work.session_id == Subagent.session_id,
                other_round_work.profile_id == Subagent.profile_id,
                SessionReplyCheckpointMessageReference.work_id.not_in(round_work_ids),
            )
            .correlate(Subagent, SubagentWork)
        )
        protected_subagent_calls = _protected_subagent_calls(
            dialect_name=dialect_name,
            child_work_id=SubagentWork.child_work_id,
        )
        eligible_rounds = (
            select(
                SubagentWork.child_work_id,
                SubagentWork.subagent_id,
                Subagent.uid,
                Subagent.session_id,
                Subagent.profile_id,
                Subagent.last_called_at,
            )
            .select_from(SubagentWork)
            .join(Subagent, Subagent.id == SubagentWork.subagent_id)
            .where(
                or_(
                    Subagent.latest_child_work_id.is_(None),
                    Subagent.latest_child_work_id != SubagentWork.child_work_id,
                ),
                or_(
                    Subagent.active_child_work_id.is_(None),
                    Subagent.active_child_work_id != SubagentWork.child_work_id,
                ),
                SubagentWork.result.is_not(None),
                SubagentWork.waiting_confirmation.is_(False),
                ~exists(protected_subagent_calls),
                ~exists(protected_round_work),
                ~exists(protected_source_message),
            )
        )

        deleted_count = 0
        changed_session_ids: set[str] = set()
        try:
            ranked_rounds_source = eligible_rounds.add_columns(SubagentWork.created_at.label("round_created_at")).subquery()
            ranked_rounds = select(
                ranked_rounds_source.c.child_work_id,
                func.row_number()
                .over(
                    partition_by=ranked_rounds_source.c.uid,
                    order_by=(
                        ranked_rounds_source.c.round_created_at.desc(),
                        ranked_rounds_source.c.child_work_id.desc(),
                    ),
                )
                .label("retention_rank"),
            ).subquery()
            candidate_ids = select(ranked_rounds.c.child_work_id).where(ranked_rounds.c.retention_rank > max(retention_limit, 0))

            candidate_result = await db.execute(eligible_rounds.where(SubagentWork.child_work_id.in_(candidate_ids)).order_by(SubagentWork.created_at.asc(), SubagentWork.child_work_id.asc()).limit(batch_size))
            candidate_rows = candidate_result.all()
            for child_work_id, subagent_id, uid, session_id, profile_id, last_called_at in candidate_rows:
                update_result = await db.execute(
                    update(Subagent)
                    .where(
                        Subagent.id == subagent_id,
                        Subagent.uid == uid,
                        Subagent.session_id == session_id,
                        Subagent.profile_id == profile_id,
                        Subagent.last_called_at == last_called_at,
                    )
                    .values(last_called_at=Subagent.last_called_at)
                    .execution_options(synchronize_session=False)
                )
                if update_result.rowcount != 1:
                    continue

                recheck_result = await db.execute(
                    eligible_rounds.where(
                        Subagent.id == subagent_id,
                        Subagent.uid == uid,
                        Subagent.session_id == session_id,
                        Subagent.profile_id == profile_id,
                        SubagentWork.child_work_id == child_work_id,
                    ).limit(1)
                )
                if recheck_result.scalar_one_or_none() is None:
                    continue

                work_conditions = [
                    SessionReplyWorkItem.subagent_id == subagent_id,
                    SessionReplyWorkItem.uid == uid,
                    SessionReplyWorkItem.session_id == session_id,
                    SessionReplyWorkItem.profile_id == profile_id,
                    _subagent_round_work_condition(SessionReplyWorkItem, child_work_id),
                ]
                await self._remove_work_data(
                    db,
                    work_conditions=work_conditions,
                    uid=uid,
                    session_id=session_id,
                    profile_id=profile_id,
                )
                deleted_count += 1
                changed_session_ids.add(session_id)

            await bump_subagent_board_revisions(db, changed_session_ids)
            await db.commit()
            return deleted_count
        except BaseException:
            await db.rollback()
            raise
