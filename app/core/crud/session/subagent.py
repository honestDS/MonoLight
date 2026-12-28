"""
负责子代理身份、轮次、工具调用关联、看板阶段记录、交付查询与历史清理。
任务执行与结果交付由业务层承接。
"""

import time
from datetime import datetime
from typing import Any

from sqlalchemy import and_, case, exists, func, or_, update
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select
from sqlmodel import select

from app.core.constants import (
    SUBAGENT_BOARD_POST_DISPLAY_CHARS,
    SUBAGENT_BOARD_PREVIEW_CHARS,
)
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.subagent_cleanup import CRUDSubagentCleanup, _subagent_round_work_condition
from app.core.crud.session.subagent_revision import bump_subagent_board_revisions
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.core.utils.time import get_local_time
from app.models.message import Message, MessageRole, MessageType
from app.models.session_reply_work_item import (
    SESSION_REPLY_ACTIVE_STATUSES,
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
)
from app.models.subagent import Subagent, SubagentBoardPost, SubagentToolCall, SubagentWork


def _board_round_completed():
    # 构建看板轮次结束条件。
    return or_(
        SubagentWork.result.is_not(None),
        SessionReplyWorkItem.status.in_((SessionReplyWorkStatus.FAILED, SessionReplyWorkStatus.CANCELLED)),
        and_(
            SessionReplyWorkItem.status == SessionReplyWorkStatus.SUCCEEDED,
            SubagentWork.waiting_confirmation.is_(False),
        ),
    )


class CRUDSubagent(CRUDSubagentCleanup):
    async def create(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        name: str,
    ) -> Subagent:
        # 创建子代理身份，刷新持久化记录。
        subagent = Subagent(
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            name=name,
        )
        db.add(subagent)
        await db.flush()
        return subagent

    async def get_scoped(
        self,
        db: AsyncSession,
        *,
        subagent_id: str,
        uid: str,
        session_id: str,
        profile_id: int,
        lock: bool = False,
        touch: bool = False,
    ) -> Subagent | None:
        # 按用户、会话和配置重新加载子代理，按参数加锁或更新调用时间。
        conditions = (
            Subagent.id == subagent_id,
            Subagent.uid == uid,
            Subagent.session_id == session_id,
            Subagent.profile_id == profile_id,
        )
        if lock or touch:
            last_called_at = get_local_time() if touch else Subagent.last_called_at
            await db.execute(update(Subagent).where(*conditions).values(last_called_at=last_called_at))

        statement = select(Subagent).where(*conditions).execution_options(populate_existing=True)
        if lock:
            statement = statement.with_for_update()
        result = await db.execute(statement)
        return result.scalars().first()

    async def list_active_scoped(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
    ) -> list[tuple[Subagent, SubagentWork]]:
        # 按用户会话范围返回活跃轮次与身份。
        result = await db.execute(
            select(Subagent, SubagentWork)
            .join(
                SubagentWork,
                (SubagentWork.subagent_id == Subagent.id) & (SubagentWork.child_work_id == Subagent.active_child_work_id),
            )
            .where(
                Subagent.uid == uid,
                Subagent.session_id == session_id,
                Subagent.profile_id == profile_id,
                SubagentWork.result.is_(None),
            )
            .order_by(Subagent.created_at.asc(), Subagent.id.asc())
            .execution_options(populate_existing=True)
        )

        active_rows: list[tuple[Subagent, SubagentWork]] = []
        for subagent, work in result.all():
            active_rows.append((subagent, work))
        return active_rows

    def _board_scope(
        self,
        statement: Select,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        subagent_id: str | None = None,
    ) -> Select:
        # 关联最新轮次与当前工作并限定归属范围。
        statement = (
            statement.select_from(Subagent)
            .join(
                SubagentWork,
                (SubagentWork.child_work_id == Subagent.latest_child_work_id) & (SubagentWork.subagent_id == Subagent.id),
            )
            .join(SessionReplyWorkItem, SessionReplyWorkItem.id == SubagentWork.current_work_id)
            .where(
                Subagent.uid == uid,
                Subagent.session_id == session_id,
                Subagent.profile_id == profile_id,
                SessionReplyWorkItem.subagent_id == Subagent.id,
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.profile_id == profile_id,
            )
        )
        if subagent_id is not None:
            statement = statement.where(Subagent.id == subagent_id)
        return statement

    async def list_for_board(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        limit: int,
        completed: bool | None,
        offset: int = 0,
        subagent_id: str | None = None,
    ) -> list[RowMapping]:
        # 根据结束状态分页读取看板摘要并提供最新阶段预览。
        latest_post_id = (
            select(SubagentBoardPost.id)
            .where(
                SubagentBoardPost.uid == uid,
                SubagentBoardPost.session_id == session_id,
                SubagentBoardPost.profile_id == profile_id,
                SubagentBoardPost.subagent_id == Subagent.id,
                SubagentBoardPost.child_work_id == SubagentWork.child_work_id,
            )
            .order_by(SubagentBoardPost.id.desc())
            .limit(1)
            .correlate(Subagent, SubagentWork)
            .scalar_subquery()
        )
        updated_at = case(
            (SubagentBoardPost.created_at > SessionReplyWorkItem.updated_at, SubagentBoardPost.created_at),
            else_=SessionReplyWorkItem.updated_at,
        ).label("updated_at")
        round_completed = _board_round_completed()
        statement = select(
            Subagent.id.label("subagent_id"),
            Subagent.name.label("name"),
            SubagentWork.child_work_id.label("work_id"),
            SubagentWork.created_at.label("created_at"),
            updated_at,
            round_completed.label("completed"),
            SubagentWork.result["status"].as_string().label("result_status"),
            SessionReplyWorkItem.status.label("work_status"),
            SessionReplyWorkItem.lock_until.label("lock_until"),
            SessionReplyWorkItem.result_message_id.label("result_message_id"),
            SessionReplyWorkItem.execution_state["response"]["skip_reply"].as_boolean().label("skip_reply"),
            SubagentWork.waiting_confirmation.label("waiting_confirmation"),
            SubagentBoardPost.id.label("latest_post_id"),
            SubagentBoardPost.stage.label("post_stage"),
            func.substr(SubagentBoardPost.content, 1, SUBAGENT_BOARD_PREVIEW_CHARS).label("post_preview"),
        )
        statement = self._board_scope(
            statement,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            subagent_id=subagent_id,
        ).outerjoin(SubagentBoardPost, SubagentBoardPost.id == latest_post_id)

        if completed is True:
            statement = statement.where(round_completed).order_by(updated_at.desc(), SubagentWork.child_work_id.desc())
        elif completed is False:
            statement = statement.where(~round_completed).order_by(
                case(
                    (SessionReplyWorkItem.status == SessionReplyWorkStatus.READY_FOR_LLM, 1),
                    else_=0,
                ).asc(),
                SubagentWork.child_work_id.asc(),
            )

        result = await db.execute(statement.offset(offset).limit(limit))
        return list(result.mappings().all())

    async def count_active_for_board(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
    ) -> int:
        # 统计进行中的看板数量。
        statement = self._board_scope(
            select(func.count()),
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
        ).where(~_board_round_completed())
        result = await db.execute(statement)
        return int(result.scalar_one())

    async def lock_parent_for_delivery(
        self,
        db: AsyncSession,
        *,
        work_id: int,
        uid: str,
        session_id: str,
        profile_id: int,
        identity: str,
    ) -> SessionReplyWorkItem | None:
        # 按范围、身份与状态占用父工作以便交付。
        statement = (
            update(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.id == work_id,
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.profile_id == profile_id,
                SessionReplyWorkItem.dedupe_key == identity,
                SessionReplyWorkItem.status.in_(
                    (
                        SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
                        SessionReplyWorkStatus.READY_FOR_LLM,
                        SessionReplyWorkStatus.SUCCEEDED,
                        SessionReplyWorkStatus.FAILED,
                    )
                ),
                SessionReplyWorkItem.subagent_id.is_(None),
            )
            .values(updated_at=get_local_time())
            .returning(SessionReplyWorkItem)
            .execution_options(synchronize_session=False, populate_existing=True)
        )
        result = await db.execute(statement)
        return result.scalars().first()

    async def get_round(self, db: AsyncSession, *, child_work_id: int, subagent_id: str) -> SubagentWork | None:
        # 按子工作与子代理编号重新加载轮次。
        result = await db.execute(
            select(SubagentWork)
            .where(
                SubagentWork.child_work_id == child_work_id,
                SubagentWork.subagent_id == subagent_id,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def list_board_rounds(
        self,
        db: AsyncSession,
        *,
        subagent_id: str,
        limit: int,
        before_id: int | None = None,
    ) -> list[tuple[int, datetime]]:
        # 按轮次编号倒序分页读取子代理历史轮次与创建时间。
        statement = select(SubagentWork.child_work_id, SubagentWork.created_at).where(SubagentWork.subagent_id == subagent_id)
        if before_id is not None:
            statement = statement.where(SubagentWork.child_work_id < before_id)
        result = await db.execute(statement.order_by(SubagentWork.child_work_id.desc()).limit(limit))
        return list(result.all())

    async def get_round_for_work(self, db: AsyncSession, work: SessionReplyWorkItem) -> SubagentWork | None:
        # 按当前工作及执行状态定位并重新加载所属轮次。
        execution_state = work.execution_state if isinstance(work.execution_state, dict) else {}
        child_work_id = execution_state.get("child_work_id", work.id)
        result = await db.execute(
            select(SubagentWork)
            .where(
                SubagentWork.subagent_id == work.subagent_id,
                SubagentWork.child_work_id == child_work_id,
                SubagentWork.current_work_id == work.id,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def list_round_work_items(
        self,
        db: AsyncSession,
        *,
        subagent_id: str,
        child_work_id: int,
        uid: str,
        session_id: str,
        profile_id: int,
    ) -> list[SessionReplyWorkItem]:
        # 按用户、会话和配置读取轮次初始工作与续接工作，按编号升序返回。
        result = await db.execute(
            select(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.subagent_id == subagent_id,
                SessionReplyWorkItem.uid == uid,
                SessionReplyWorkItem.session_id == session_id,
                SessionReplyWorkItem.profile_id == profile_id,
                _subagent_round_work_condition(SessionReplyWorkItem, child_work_id),
            )
            .order_by(SessionReplyWorkItem.id.asc())
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def list_pending_messages(self, db: AsyncSession, *, work: SessionReplyWorkItem) -> list[Message]:
        # 返回工作内待处理的用户文本。
        result = await db.execute(
            select(Message)
            .where(
                Message.work_id == work.id,
                Message.uid == work.uid,
                Message.session_id == work.session_id,
                Message.profile_id == work.profile_id,
                Message.role == MessageRole.USER,
                Message.type == MessageType.TEXT,
                Message.is_processed.is_(False),
            )
            .order_by(Message.id.asc())
            .execution_options(populate_existing=True)
        )
        return list(result.scalars().all())

    async def requeue_for_messages(
        self,
        db: AsyncSession,
        *,
        work: SessionReplyWorkItem,
        worker_id: str,
        execution_state: dict[str, Any],
        checkpoint: dict[str, Any] | None,
        message_id: int | None,
    ) -> bool:
        # 在当前占用下恢复工作就绪状态，维护检查点与结果消息去重键，由调用方提交。
        updated = await session_reply_work_item_crud.update_claimed(
            db,
            work_id=work.id,
            worker_id=worker_id,
            values={
                "status": SessionReplyWorkStatus.READY_FOR_LLM,
                "locked_by": None,
                "lock_until": None,
                "result_message_id": None,
                "execution_state": execution_state,
                "attempt_count": 0,
                "available_at": int(time.time()),
                "error": None,
            },
            checkpoint=checkpoint,
            commit=False,
        )
        if updated and message_id is not None:
            await db.execute(
                update(Message)
                .where(
                    Message.id == message_id,
                    Message.work_id == work.id,
                    Message.uid == work.uid,
                    Message.session_id == work.session_id,
                    Message.profile_id == work.profile_id,
                )
                .values(dedupe_key=None)
            )
        return updated

    async def cancel_work(self, db: AsyncSession, *, work: SessionReplyWorkItem, error: str) -> bool:
        # 结束活动工作并释放占用，登记提交后的容量通知。
        result = await db.execute(
            update(SessionReplyWorkItem)
            .where(
                SessionReplyWorkItem.id == work.id,
                SessionReplyWorkItem.uid == work.uid,
                SessionReplyWorkItem.session_id == work.session_id,
                SessionReplyWorkItem.profile_id == work.profile_id,
                SessionReplyWorkItem.subagent_id == work.subagent_id,
                SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
            )
            .values(
                status=SessionReplyWorkStatus.CANCELLED,
                locked_by=None,
                lock_until=None,
                error=error,
                updated_at=get_local_time(),
            )
            .execution_options(synchronize_session=False)
        )
        if result.rowcount == 1:
            notify_after_commit(
                db,
                NotificationTopic.SESSION_REPLY,
                event="capacity",
                resource_type="session_reply_work",
                resource_id=work.id,
                uid=work.uid,
                session_id=work.session_id,
                profile_id=work.profile_id,
            )
        return result.rowcount == 1

    async def acknowledge_messages(
        self,
        db: AsyncSession,
        *,
        work: SessionReplyWorkItem,
        message_ids: list[int],
    ) -> None:
        # 标记匹配的用户文本为已处理。
        await db.execute(
            update(Message)
            .where(
                Message.id.in_(message_ids),
                Message.work_id == work.id,
                Message.uid == work.uid,
                Message.session_id == work.session_id,
                Message.profile_id == work.profile_id,
                Message.role == MessageRole.USER,
                Message.type == MessageType.TEXT,
                Message.is_processed.is_(False),
            )
            .values(is_processed=True)
        )

    async def create_round(self, db: AsyncSession, *, subagent_id: str, child_work_id: int) -> SubagentWork:
        # 保存子代理轮次关联并刷新记录。
        round_row = SubagentWork(
            subagent_id=subagent_id,
            child_work_id=child_work_id,
            current_work_id=child_work_id,
        )
        db.add(round_row)
        await db.flush()
        return round_row

    async def get_call(self, db: AsyncSession, *, parent_work_id: int, tool_call_id: str) -> SubagentToolCall | None:
        # 按父工作与工具调用标识查询关联记录。
        result = await db.execute(
            select(SubagentToolCall)
            .where(
                SubagentToolCall.parent_work_id == parent_work_id,
                SubagentToolCall.tool_call_id == tool_call_id,
            )
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def create_call(
        self,
        db: AsyncSession,
        *,
        subagent_id: str,
        child_work_id: int,
        parent_work_id: int,
        tool_call_id: str,
        arguments: dict[str, Any],
    ) -> SubagentToolCall:
        # 保存工具调用关联并刷新记录。
        call = SubagentToolCall(
            subagent_id=subagent_id,
            child_work_id=child_work_id,
            parent_work_id=parent_work_id,
            tool_call_id=tool_call_id,
            arguments=arguments,
        )
        db.add(call)
        await db.flush()
        return call

    async def list_calls(
        self,
        db: AsyncSession,
        *,
        parent_work_id: int,
        undelivered_only: bool = True,
    ) -> list[SubagentToolCall]:
        # 按父工作查询工具调用并按参数筛选待交付记录。
        conditions = [SubagentToolCall.parent_work_id == parent_work_id]
        if undelivered_only:
            conditions.append(SubagentToolCall.delivered.is_(False))
        result = await db.execute(select(SubagentToolCall).where(*conditions).order_by(SubagentToolCall.id.asc()).execution_options(populate_existing=True))
        return list(result.scalars().all())

    async def list_unfinished_rounds(
        self,
        db: AsyncSession,
        *,
        after_id: int = 0,
        limit: int = 100,
    ) -> list[SubagentWork]:
        # 按编号分页读取等待结果的轮次。
        result = await db.execute(
            select(SubagentWork)
            .where(
                SubagentWork.result.is_(None),
                SubagentWork.child_work_id > after_id,
            )
            .order_by(SubagentWork.child_work_id.asc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def list_parent_ids_for_child(self, db: AsyncSession, *, child_work_id: int, undelivered_only: bool = True) -> list[int]:
        # 获取子工作对应的父工作编号集合。
        conditions = [SubagentToolCall.child_work_id == child_work_id]
        if undelivered_only:
            conditions.append(SubagentToolCall.delivered.is_(False))
        result = await db.execute(select(SubagentToolCall.parent_work_id).where(*conditions).distinct().order_by(SubagentToolCall.parent_work_id.asc()))
        return list(result.scalars().all())

    async def list_pending_parent_ids(self, db: AsyncSession, *, after_id: int = 0, limit: int = 100) -> list[int]:
        # 按游标获取已有轮次结果或看板进展且符合交付条件的父工作。
        result = await db.execute(
            select(SubagentToolCall.parent_work_id)
            .join(SubagentWork, SubagentWork.child_work_id == SubagentToolCall.child_work_id)
            .join(SessionReplyWorkItem, SessionReplyWorkItem.id == SubagentToolCall.parent_work_id)
            .where(
                SubagentToolCall.delivered.is_(False),
                SessionReplyWorkItem.status.in_(
                    (
                        SessionReplyWorkStatus.WAITING_EXTERNAL_WORK,
                        SessionReplyWorkStatus.READY_FOR_LLM,
                        SessionReplyWorkStatus.SUCCEEDED,
                        SessionReplyWorkStatus.FAILED,
                    )
                ),
                or_(
                    SubagentWork.result.is_not(None),
                    and_(
                        SessionReplyWorkItem.status != SessionReplyWorkStatus.FAILED,
                        exists(
                            select(1)
                            .select_from(SubagentBoardPost)
                            .where(
                                SubagentBoardPost.child_work_id == SubagentWork.child_work_id,
                                SubagentBoardPost.subagent_id == SubagentWork.subagent_id,
                            )
                        ),
                    ),
                ),
                SubagentToolCall.parent_work_id > after_id,
            )
            .distinct()
            .order_by(SubagentToolCall.parent_work_id.asc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def create_board_post(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        subagent_id: str,
        child_work_id: int,
        stage: str,
        content: str,
    ) -> SubagentBoardPost:
        # 复核归属、轮次与工作后写入阶段记录，刷新并推进看板版本。
        subagent = await self.get_scoped(
            db,
            subagent_id=subagent_id,
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            lock=False,
            touch=False,
        )
        if subagent is None:
            raise ValueError(f"Scoped subagent not found for subagent_id={subagent_id}")
        round_row = await self.get_round(db, child_work_id=child_work_id, subagent_id=subagent_id)
        if round_row is None:
            raise ValueError(f"SubagentWork round not found for subagent_id={subagent_id}, child_work_id={child_work_id}")
        work_item = await session_reply_work_item_crud.get(db, child_work_id)
        if work_item is None or work_item.uid != uid or work_item.session_id != session_id or work_item.profile_id != profile_id:
            raise ValueError(f"Work item scope mismatch for child_work_id={child_work_id}")
        post = SubagentBoardPost(
            uid=uid,
            session_id=session_id,
            profile_id=profile_id,
            subagent_id=subagent_id,
            child_work_id=child_work_id,
            stage=stage,
            content=content,
        )
        db.add(post)
        await db.flush()
        await bump_subagent_board_revisions(db, [session_id])
        return post

    async def list_board_posts(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        subagent_id: str,
        child_work_id: int | None = None,
    ) -> list[SubagentBoardPost]:
        # 按归属与轮次查询看板阶段记录。
        conditions = [
            SubagentBoardPost.uid == uid,
            SubagentBoardPost.session_id == session_id,
            SubagentBoardPost.profile_id == profile_id,
            SubagentBoardPost.subagent_id == subagent_id,
        ]
        if child_work_id is not None:
            conditions.append(SubagentBoardPost.child_work_id == child_work_id)
        result = await db.execute(select(SubagentBoardPost).where(*conditions).order_by(SubagentBoardPost.id.asc()).execution_options(populate_existing=True))
        return list(result.scalars().all())

    async def list_board_posts_page(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        subagent_id: str,
        child_work_id: int,
        before_id: int | None = None,
        limit: int,
    ) -> list[RowMapping]:
        # 按归属与轮次分页查询看板阶段记录，正文受展示长度上限约束。
        conditions = [
            SubagentBoardPost.uid == uid,
            SubagentBoardPost.session_id == session_id,
            SubagentBoardPost.profile_id == profile_id,
            SubagentBoardPost.subagent_id == subagent_id,
            SubagentBoardPost.child_work_id == child_work_id,
        ]
        if before_id is not None:
            conditions.append(SubagentBoardPost.id < before_id)
        result = await db.execute(
            select(
                SubagentBoardPost.id,
                SubagentBoardPost.child_work_id,
                SubagentBoardPost.stage,
                func.substr(SubagentBoardPost.content, 1, SUBAGENT_BOARD_POST_DISPLAY_CHARS + 1).label("content"),
                SubagentBoardPost.created_at,
            )
            .where(*conditions)
            .order_by(SubagentBoardPost.id.desc())
            .limit(limit)
        )
        return list(result.mappings().all())

    async def get_latest_board_post(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        profile_id: int,
        subagent_id: str,
        child_work_id: int | None = None,
    ) -> SubagentBoardPost | None:
        # 按归属与轮次查询最新看板阶段记录。
        conditions = [
            SubagentBoardPost.uid == uid,
            SubagentBoardPost.session_id == session_id,
            SubagentBoardPost.profile_id == profile_id,
            SubagentBoardPost.subagent_id == subagent_id,
        ]
        if child_work_id is not None:
            conditions.append(SubagentBoardPost.child_work_id == child_work_id)
        result = await db.execute(select(SubagentBoardPost).where(*conditions).order_by(SubagentBoardPost.id.desc()).limit(1).execution_options(populate_existing=True))
        return result.scalars().first()


subagent_crud = CRUDSubagent()
