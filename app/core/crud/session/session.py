"""
会话数据访问层负责会话归属、平台绑定、配置引用、阅读进度、上下文摘要版本与请求用量数据访问。
会话业务选择由领域层承接。
"""

from typing import Any

from sqlalchemy import and_, case, delete, exists, func, or_, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.crud.base import CRUDBase
from app.core.crud.message_platform.platform import message_platform_crud
from app.core.crud.profile.profile import profile_crud
from app.core.crud.session.reply_stream_event import context_summary_running_expression
from app.core.utils.request_token_baseline import (
    MAIN_DIALOGUE_REQUEST_PURPOSE,
    build_session_cache_metrics,
    extract_session_total_output_tokens,
    merge_session_cache_token_totals,
)
from app.core.utils.time import get_local_time
from app.models.background_task import BackgroundTask, BackgroundTaskReplyStatus, BackgroundTaskStatus
from app.models.context_summary_stage import ContextSummaryFragment, ContextSummaryStage
from app.models.message import Message
from app.models.message_platform import MessagePlatform
from app.models.profile import Profile, ProfileConfig
from app.models.session import ChatSession
from app.models.session_event import SessionEvent
from app.models.session_reply_work_item import SESSION_REPLY_ACTIVE_STATUSES, SessionReplyWorkItem, SessionReplyWorkStatus, SessionReplyWorkType
from app.models.session_todo import SessionTodoPlan
from app.models.subagent import SessionSubagentBoardRevision


# Match resolve_profile_for_session's selection order; only sessions with a subagent need this comparison signal.
def _subagent_board_profile_id_expression():
    # 为已有子代理看板的会话计算当前生效配置，供版本比对。
    override_profile_id = (
        select(Profile.id)
        .where(
            Profile.id == ChatSession.profile_override_id,
            Profile.id > 0,
            Profile.uid == ChatSession.uid,
        )
        .limit(1)
        .correlate(ChatSession)
        .scalar_subquery()
    )
    platform_profile_id = (
        select(Profile.id)
        .join(MessagePlatform, MessagePlatform.profile_id == Profile.id)
        .where(
            MessagePlatform.id == ChatSession.message_platform_id,
            MessagePlatform.uid == ChatSession.uid,
            Profile.id > 0,
            Profile.uid == ChatSession.uid,
        )
        .limit(1)
        .correlate(ChatSession)
        .scalar_subquery()
    )
    default_profile_id = (
        select(Profile.id)
        .where(
            Profile.uid == ChatSession.uid,
            Profile.is_default.is_(True),
        )
        .limit(1)
        .correlate(ChatSession)
        .scalar_subquery()
    )
    return case(
        (
            SessionSubagentBoardRevision.session_id.is_not(None),
            func.coalesce(override_profile_id, platform_profile_id, default_profile_id, 0),
        )
    ).label("subagent_board_profile_id")


class CRUDSession(CRUDBase[ChatSession, ChatSession, ChatSession]):
    async def get_user_activity(self, db: AsyncSession, *, uid: str, is_admin: bool = False) -> list[Any]:
        # 聚合用户与管理员会话活动、回复与后台运行状态、结果阅读进度及看板版本。
        last_active = func.coalesce(ChatSession.last_message_at, ChatSession.created_at).label("last_active")
        active_reply_work = (
            select(1)
            .where(
                SessionReplyWorkItem.session_id == ChatSession.session_id,
                SessionReplyWorkItem.uid == ChatSession.uid,
                SessionReplyWorkItem.status.in_(SESSION_REPLY_ACTIVE_STATUSES),
            )
            .correlate(ChatSession)
        )
        is_loading = exists(active_reply_work).label("is_loading")
        is_reply_running = exists(active_reply_work.where(SessionReplyWorkItem.work_type.in_([SessionReplyWorkType.FOREGROUND_REPLY, SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION]))).label("is_reply_running")
        active_background_task = (
            select(1)
            .where(
                BackgroundTask.session_id == ChatSession.session_id,
                BackgroundTask.uid == ChatSession.uid,
                or_(
                    BackgroundTask.status.in_((BackgroundTaskStatus.PENDING, BackgroundTaskStatus.RUNNING)),
                    and_(
                        BackgroundTask.auto_reply.is_(True),
                        BackgroundTask.reply_status.in_((BackgroundTaskReplyStatus.PENDING, BackgroundTaskReplyStatus.RUNNING)),
                        BackgroundTask.status != BackgroundTaskStatus.CANCELLED,
                    ),
                ),
            )
            .correlate(ChatSession)
        )
        is_running = or_(exists(active_reply_work), exists(active_background_task)).label("is_running")
        completed_message_id = (
            select(SessionReplyWorkItem.result_message_id)
            .where(
                SessionReplyWorkItem.session_id == ChatSession.session_id,
                SessionReplyWorkItem.uid == ChatSession.uid,
                SessionReplyWorkItem.status.in_((SessionReplyWorkStatus.SUCCEEDED, SessionReplyWorkStatus.FAILED)),
                SessionReplyWorkItem.result_message_id.is_not(None),
            )
            .order_by(SessionReplyWorkItem.result_message_id.desc(), SessionReplyWorkItem.id.desc())
            .limit(1)
            .correlate(ChatSession)
            .scalar_subquery()
            .label("completed_message_id")
        )
        completed_status = (
            select(SessionReplyWorkItem.status)
            .where(
                SessionReplyWorkItem.session_id == ChatSession.session_id,
                SessionReplyWorkItem.uid == ChatSession.uid,
                SessionReplyWorkItem.status.in_((SessionReplyWorkStatus.SUCCEEDED, SessionReplyWorkStatus.FAILED)),
                SessionReplyWorkItem.result_message_id.is_not(None),
            )
            .order_by(SessionReplyWorkItem.result_message_id.desc(), SessionReplyWorkItem.id.desc())
            .limit(1)
            .correlate(ChatSession)
            .scalar_subquery()
            .label("completed_status")
        )
        has_unread_result = (completed_message_id > func.coalesce(ChatSession.last_read_message_id, 0)).label("has_unread_result")
        stmt = (
            select(
                ChatSession.session_id,
                ChatSession.uid,
                ChatSession.title,
                ChatSession.source,
                ChatSession.latest_message_id,
                last_active,
                ChatSession.last_read_message_id,
                ChatSession.last_read_at,
                is_loading,
                is_reply_running,
                context_summary_running_expression(),
                is_running,
                completed_message_id,
                completed_status,
                has_unread_result,
                func.coalesce(SessionSubagentBoardRevision.revision, 0).label("subagent_board_revision"),
                _subagent_board_profile_id_expression(),
            )
            .outerjoin(
                SessionSubagentBoardRevision,
                ChatSession.session_id == SessionSubagentBoardRevision.session_id,
            )
            .order_by(last_active.desc(), ChatSession.session_id.asc())
        )
        if not is_admin:
            stmt = stmt.where(ChatSession.uid == uid)
        result = await db.execute(stmt)
        return list(result.all())

    async def list_by_profile_reference(
        self,
        db: AsyncSession,
        *,
        uid: str,
        profile_id: int,
    ) -> list[ChatSession]:
        # 查询当前与覆盖配置引用的会话记录。
        result = await db.execute(
            select(ChatSession)
            .where(
                ChatSession.uid == uid,
                or_(
                    ChatSession.profile_id == profile_id,
                    ChatSession.profile_override_id == profile_id,
                ),
            )
            .order_by(ChatSession.created_at.asc(), ChatSession.session_id.asc())
        )
        return list(result.scalars().all())

    async def unlink_profile_references(
        self,
        db: AsyncSession,
        *,
        profile_ids: set[int],
        excluded_uid: str,
    ) -> int:
        # 为指定用户范围之外的会话解除两类配置引用并刷新状态。
        if not profile_ids:
            return 0

        profile_result = await db.execute(
            update(ChatSession)
            .where(
                ChatSession.uid != excluded_uid,
                ChatSession.profile_id.in_(profile_ids),
            )
            .values(profile_id=None)
        )
        profile_override_result = await db.execute(
            update(ChatSession)
            .where(
                ChatSession.uid != excluded_uid,
                ChatSession.profile_override_id.in_(profile_ids),
            )
            .values(profile_override_id=None)
        )
        await db.flush()
        return (profile_result.rowcount or 0) + (profile_override_result.rowcount or 0)

    async def get_by_session_id(self, db: AsyncSession, session_id: str) -> ChatSession | None:
        # 按会话 ID 查询会话归属记录。
        result = await db.execute(select(ChatSession).where(ChatSession.session_id == session_id))
        return result.scalars().first()

    async def get_latest_for_message_platform(
        self,
        db: AsyncSession,
        *,
        uid: str,
        message_platform_id: int,
        message_platform_user_id: str,
        source: str,
    ) -> ChatSession | None:
        # 查询平台用户的最新会话记录。
        result = await db.execute(
            select(ChatSession)
            .where(
                ChatSession.uid == uid,
                ChatSession.message_platform_id == message_platform_id,
                ChatSession.message_platform_user_id == message_platform_user_id,
                ChatSession.source == source,
            )
            .order_by(ChatSession.created_at.desc(), ChatSession.session_id.desc())
            .limit(1)
        )
        return result.scalars().first()

    async def has_active_interactive_work_for_platform_user(
        self,
        db: AsyncSession,
        *,
        uid: str,
        source: str,
        message_platform_id: int,
        message_platform_user_id: str,
    ) -> bool:
        # 判定平台用户的活动交互工作状态。
        result = await db.execute(
            select(SessionReplyWorkItem.id)
            .join(
                ChatSession,
                and_(
                    ChatSession.session_id == SessionReplyWorkItem.session_id,
                    ChatSession.uid == SessionReplyWorkItem.uid,
                ),
            )
            .where(
                SessionReplyWorkItem.uid == uid,
                ChatSession.uid == uid,
                ChatSession.source == source,
                ChatSession.message_platform_id == message_platform_id,
                ChatSession.message_platform_user_id == message_platform_user_id,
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

    async def bind_message_platform(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str,
        message_platform_id: int,
        message_platform_user_id: str,
        source: str,
    ) -> bool:
        # 复核平台归属与当前绑定条件，写入平台绑定并刷新会话状态。
        platform_exists = select(MessagePlatform.id).where(
            MessagePlatform.id == message_platform_id,
            MessagePlatform.uid == uid,
        )
        result = await db.execute(
            update(ChatSession)
            .where(
                ChatSession.session_id == session_id,
                ChatSession.uid == uid,
                ChatSession.source == source,
                or_(
                    and_(
                        ChatSession.message_platform_id.is_(None),
                        ChatSession.message_platform_user_id.is_(None),
                    ),
                    and_(
                        ChatSession.message_platform_id == message_platform_id,
                        ChatSession.message_platform_user_id == message_platform_user_id,
                    ),
                ),
                exists(platform_exists),
            )
            .values(
                message_platform_id=message_platform_id,
                message_platform_user_id=message_platform_user_id,
            )
            .execution_options(synchronize_session="fetch")
        )
        await db.flush()
        return (result.rowcount or 0) == 1

    async def update_settings_for_message_platform(
        self,
        db: AsyncSession,
        *,
        uid: str,
        message_platform_id: int,
        settings: dict[str, Any],
    ) -> int:
        # 更新用户平台绑定或关联解析出的会话设置并刷新会话状态。
        if not settings:
            return 0

        legacy_result = await db.execute(
            select(ChatSession).where(
                ChatSession.uid == uid,
                ChatSession.source == "weixin-openclaw",
                ChatSession.message_platform_id.is_(None),
            )
        )
        legacy_sessions = list(legacy_result.scalars().all())
        platforms_by_session = await message_platform_crud.get_platforms_for_sessions(
            db,
            sessions=legacy_sessions,
            require_available=False,
        )
        matching_session_ids = [session_id for session_id, platform in platforms_by_session.items() if platform.id == message_platform_id]

        platform_filter = ChatSession.message_platform_id == message_platform_id
        if matching_session_ids:
            platform_filter = or_(
                platform_filter,
                and_(
                    ChatSession.message_platform_id.is_(None),
                    ChatSession.session_id.in_(matching_session_ids),
                ),
            )

        result = await db.execute(
            update(ChatSession)
            .where(
                ChatSession.uid == uid,
                platform_filter,
                ChatSession.source.notin_(("http", "ws")),
            )
            .values(**settings)
            .execution_options(synchronize_session="fetch")
        )
        await db.flush()
        return result.rowcount or 0

    async def get_multi_by_session_ids(
        self,
        db: AsyncSession,
        *,
        session_ids: list[str],
        case_insensitive: bool = False,
        lock_for_update: bool = False,
    ) -> list[ChatSession]:
        # 按会话 ID 批量查询，支持大小写匹配与加锁。
        if not session_ids:
            return []

        if case_insensitive:
            session_id_filter = func.lower(ChatSession.session_id).in_({session_id.lower() for session_id in session_ids})
        else:
            session_id_filter = ChatSession.session_id.in_(session_ids)
        stmt = select(ChatSession).where(session_id_filter)
        if lock_for_update:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def get_by_session_id_for_update(self, db: AsyncSession, *, session_id: str, uid: str) -> ChatSession | None:
        # 按会话归属占用锁定并重载会话记录。
        if db.get_bind().dialect.name == "sqlite":
            await db.execute(
                update(ChatSession)
                .where(
                    ChatSession.session_id == session_id,
                    ChatSession.uid == uid,
                )
                .values(session_id=ChatSession.session_id)
                .execution_options(synchronize_session=False)
            )
        result = await db.execute(
            select(ChatSession)
            .where(
                ChatSession.session_id == session_id,
                ChatSession.uid == uid,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.scalars().first()

    async def mark_read(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        message_id: int,
        commit: bool = True,
    ) -> bool:
        # 校验消息归属并向前推进会话阅读进度。
        message_exists = (
            select(1)
            .where(
                Message.id == message_id,
                Message.uid == ChatSession.uid,
                Message.session_id == ChatSession.session_id,
            )
            .correlate(ChatSession)
        )
        result = await db.execute(
            update(ChatSession)
            .where(
                ChatSession.session_id == session_id,
                ChatSession.uid == uid,
                or_(
                    ChatSession.last_read_message_id.is_(None),
                    ChatSession.last_read_message_id < message_id,
                ),
                exists(message_exists),
            )
            .values(
                last_read_message_id=message_id,
                last_read_at=get_local_time(),
            )
        )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return (result.rowcount or 0) == 1

    async def has_profile_override(self, db: AsyncSession, profile_id: int) -> bool:
        # 查询配置覆盖引用的会话状态。
        result = await db.execute(select(ChatSession.session_id).where(ChatSession.profile_override_id == profile_id).limit(1))
        return result.scalar() is not None

    async def create_or_update_title(self, db: AsyncSession, session_id: str, uid: str, title: str) -> ChatSession:
        # 按会话 ID 更新或创建会话标题并提交。
        session = await self.get_by_session_id(db, session_id)
        if session:
            session.title = title
            db.add(session)
        else:
            session = ChatSession(session_id=session_id, uid=uid, title=title)
            db.add(session)
        await db.commit()
        await db.refresh(session)
        return session

    async def update_context_summary(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str,
        expected_message_id: int | None,
        expected_revision: int,
        expected_content_revision: int = 0,
        summary: str,
        message_id: int,
    ) -> bool:
        # 校验消息边界与摘要、正文版本，保存摘要并推进版本、刷新持久化状态。
        stmt = update(ChatSession).where(ChatSession.session_id == session_id).where(ChatSession.uid == uid).where(ChatSession.context_summary_revision == expected_revision).where(ChatSession.context_content_revision == expected_content_revision)
        if expected_message_id is None:
            stmt = stmt.where(ChatSession.context_summary_message_id.is_(None))
        else:
            stmt = stmt.where(ChatSession.context_summary_message_id == expected_message_id)

        result = await db.execute(
            stmt.values(
                context_summary=summary,
                context_summary_message_id=message_id,
                context_summary_revision=ChatSession.context_summary_revision + 1,
            )
        )
        await db.flush()
        return (result.rowcount or 0) == 1

    async def bump_context_content_revision(
        self,
        db: AsyncSession,
        session_id: str,
        uid: str,
        commit: bool = True,
    ) -> bool:
        # 推进正文与摘要版本并重置摘要，按参数提交或刷新。
        result = await db.execute(
            update(ChatSession)
            .where(
                ChatSession.session_id == session_id,
                ChatSession.uid == uid,
            )
            .values(
                context_summary=None,
                context_summary_message_id=None,
                context_summary_revision=ChatSession.context_summary_revision + 1,
                context_content_revision=ChatSession.context_content_revision + 1,
            )
            .execution_options(synchronize_session=False)
        )
        if commit:
            await db.commit()
        else:
            await db.flush()
        return (result.rowcount or 0) == 1

    async def update_llm_request_metadata(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str,
        metadata: dict[str, Any],
        commit: bool = True,
        update_context: bool = True,
    ) -> bool:
        # 校验主对话用量，合并累计缓存与输出统计，按工作与事件顺序保存主对话请求数据。
        if not isinstance(metadata, dict):
            return False

        required_int_fields = ("input_tokens", "context_window_tokens", "max_output_tokens")
        persisted_metadata = {field: metadata.get(field) for field in required_int_fields}
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in persisted_metadata.values()):
            return False

        optional_int_fields = (
            "channel_id",
            "context_summary_revision",
            "context_content_revision",
            "output_tokens",
            "total_output_tokens",
            "total_input_tokens",
            "total_cached_tokens",
            "cached_tokens",
        )
        for field in optional_int_fields:
            if field not in metadata:
                continue
            value = metadata[field]
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                return False
            if field == "channel_id" and value <= 0:
                return False
            persisted_metadata[field] = value

        if "summary_trigger_tokens" in metadata:
            summary_trigger_tokens = metadata["summary_trigger_tokens"]
            if summary_trigger_tokens is not None and (not isinstance(summary_trigger_tokens, int) or isinstance(summary_trigger_tokens, bool) or summary_trigger_tokens <= 0):
                return False
            persisted_metadata["summary_trigger_tokens"] = summary_trigger_tokens

        has_total_input_tokens = "total_input_tokens" in metadata
        has_total_cached_tokens = "total_cached_tokens" in metadata
        if has_total_input_tokens != has_total_cached_tokens:
            return False
        if has_total_input_tokens and metadata["total_cached_tokens"] > metadata["total_input_tokens"]:
            return False

        if "cache_hit_rate" in metadata:
            value = metadata["cache_hit_rate"]
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                    return False
                value = float(value)
            persisted_metadata["cache_hit_rate"] = value

        for field in ("model_id", "protocol"):
            if field not in metadata:
                continue
            value = metadata[field]
            if not isinstance(value, str) or not value.strip():
                return False
            persisted_metadata[field] = value

        if "input_tokens_source" in metadata:
            input_tokens_source = metadata["input_tokens_source"]
            if not isinstance(input_tokens_source, str) or input_tokens_source not in {"estimated", "provider"}:
                return False
            persisted_metadata["input_tokens_source"] = input_tokens_source

        request_purpose = metadata.get("request_purpose")
        if request_purpose is not None:
            if not isinstance(request_purpose, str) or not request_purpose.strip():
                return False
            if request_purpose != MAIN_DIALOGUE_REQUEST_PURPOSE:
                return True
        if update_context and metadata.get("input_tokens_source") == "estimated":
            return True

        work_sequence_no = metadata.get("work_sequence_no")
        use_work_order = update_context and isinstance(work_sequence_no, int) and not isinstance(work_sequence_no, bool) and work_sequence_no > 0
        event_sequence_no = 0
        if use_work_order:
            event_sequence_no = metadata.get("event_sequence_no", 0)
            if not isinstance(event_sequence_no, int) or isinstance(event_sequence_no, bool) or event_sequence_no < 0:
                return False
            persisted_metadata["work_sequence_no"] = work_sequence_no
            persisted_metadata["event_sequence_no"] = event_sequence_no

        session = await self.get_by_session_id_for_update(
            db,
            session_id=session_id,
            uid=uid,
        )
        if session is None:
            return False

        current_metadata = session.llm_request_metadata if isinstance(session.llm_request_metadata, dict) else {}
        has_cache_metrics = any(
            field in metadata or field in current_metadata
            for field in (
                "total_input_tokens",
                "total_cached_tokens",
            )
        )
        if has_cache_metrics:
            total_input_tokens, total_cached_tokens = merge_session_cache_token_totals(
                current_metadata,
                total_input_tokens=metadata.get("total_input_tokens", 0),
                total_cached_tokens=metadata.get("total_cached_tokens", 0),
            )
            cache_metrics = build_session_cache_metrics(
                total_input_tokens,
                total_cached_tokens,
            )
        else:
            cache_metrics = {}

        has_total_output_tokens = "total_output_tokens" in metadata or "total_output_tokens" in current_metadata
        if has_total_output_tokens:
            total_output_tokens = max(
                extract_session_total_output_tokens(current_metadata),
                metadata.get("total_output_tokens", 0),
            )
        else:
            total_output_tokens = None

        if update_context:
            metadata_to_persist = persisted_metadata
        else:
            metadata_to_persist = dict(current_metadata)
        metadata_to_persist.update(cache_metrics)
        if total_output_tokens is not None:
            metadata_to_persist["total_output_tokens"] = total_output_tokens

        stmt = update(ChatSession).where(
            ChatSession.session_id == session_id,
            ChatSession.uid == uid,
        )
        values = {"llm_request_metadata": metadata_to_persist}
        if use_work_order:
            stmt = stmt.where(
                or_(
                    ChatSession.llm_request_metadata_work_sequence_no.is_(None),
                    ChatSession.llm_request_metadata_work_sequence_no < work_sequence_no,
                    and_(
                        ChatSession.llm_request_metadata_work_sequence_no == work_sequence_no,
                        or_(
                            ChatSession.llm_request_metadata_event_sequence_no.is_(None),
                            ChatSession.llm_request_metadata_event_sequence_no <= event_sequence_no,
                        ),
                    ),
                )
            )
            values.update(
                llm_request_metadata_work_sequence_no=work_sequence_no,
                llm_request_metadata_event_sequence_no=event_sequence_no,
            )

        result = await db.execute(stmt.values(**values))
        if commit:
            await db.commit()
        else:
            await db.flush()
        return (result.rowcount or 0) == 1

    async def delete_by_uid(self, db: AsyncSession, *, uid: str) -> int:
        # 清理用户会话及摘要、消息、事件、计划、回复工作并刷新持久化状态，由调用方提交。
        await db.execute(delete(ContextSummaryFragment).where(ContextSummaryFragment.uid == uid))
        await db.execute(delete(ContextSummaryStage).where(ContextSummaryStage.uid == uid))
        await db.execute(delete(Message).where(Message.uid == uid))
        await db.execute(delete(SessionEvent).where(SessionEvent.uid == uid))
        await db.execute(delete(SessionTodoPlan).where(SessionTodoPlan.uid == uid))
        await db.execute(delete(SessionReplyWorkItem).where(SessionReplyWorkItem.uid == uid))
        result = await db.execute(delete(ChatSession).where(ChatSession.uid == uid))
        await db.flush()
        return result.rowcount or 0

    async def delete_by_session(
        self,
        db: AsyncSession,
        *,
        session_id: str,
        uid: str | None = None,
        is_admin: bool = False,
        commit: bool = True,
    ) -> int:
        # 按用户与管理员范围删除会话，并按参数提交。
        conditions = [ChatSession.session_id == session_id]
        if not is_admin:
            conditions.append(ChatSession.uid == uid)
        result = await db.execute(delete(ChatSession).where(*conditions).execution_options(synchronize_session=False))
        if commit:
            await db.commit()
        return result.rowcount or 0

    async def upsert_profile(self, db: AsyncSession, *, session_id: str, uid: str, profile_id: int, source: str = "http", stream_requested: bool | None = None) -> ChatSession | None:
        # 锁定归属配置，更新同归属会话或按配置新建会话并刷新会话状态。
        profile = await profile_crud.lock_for_runtime_use(
            db,
            profile_id=profile_id,
            uid=uid,
        )
        if profile is None:
            return None
        session = await self.get_by_session_id(db, session_id)
        if session:
            if session.uid != uid:
                return session
            session.profile_id = profile_id
            if not session.source:
                session.source = source
            session.reply_target_source = session.source
            db.add(session)
        else:
            session_settings = ProfileConfig.model_validate(profile.configs).session.model_dump()
            if source in {"http", "ws"}:
                session_settings["stream_llm_request"] = stream_requested if stream_requested is not None else source == "ws"
            session = ChatSession(
                session_id=session_id,
                uid=uid,
                profile_id=profile_id,
                source=source,
                reply_target_source=source,
                **session_settings,
            )
            db.add(session)
        await db.flush()
        return session


session_crud = CRUDSession(ChatSession)
