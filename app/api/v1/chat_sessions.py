"""
提供会话列表、子代理看板、会话控制、设置、指导与历史接口。
负责校验会话访问范围，读取和更新会话状态，并返回会话相关业务结果。
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.error_display import present_chat_payload
from app.core.confirmation.lifecycle import stop_interactive_reply
from app.core.constants import (
    ERR_CHAT_MESSAGE_OR_ATTACHMENTS_REQUIRED,
    ERR_SESSION_GUIDANCE_EXTERNAL_ONLY,
    ERR_SESSION_NO_PERMISSION,
    ERR_SESSION_NOT_FOUND,
    ERR_SESSION_READ_MESSAGE_INVALID,
    ERR_SESSION_READ_ONLY,
    ERR_SESSION_TRANSPORT_CHANGE_ACTIVE,
    ERR_SUBAGENT_NOT_FOUND,
    GUIDANCE_MESSAGE_PREFIX,
    GUIDANCE_MESSAGE_SUFFIX,
    MSG_MESSAGE_LIST_SUCCESS,
    MSG_SESSION_GUIDANCE_CREATED,
    MSG_SESSION_LIST_SUCCESS,
    MSG_SESSION_UPDATED,
    SESSION_MAX_TURNS_UPPER_BOUND,
    SUBAGENT_BOARD_ACTIVE_PAGE_SIZE,
)
from app.core.crud.message_platform.platform import message_platform_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_stream_event import session_reply_stream_event_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.session import session_crud
from app.core.crud.system.setting import system_setting_crud
from app.core.error_display import format_user_error
from app.core.exceptions import ParameterException
from app.core.profile.selection import resolve_profile_for_session
from app.core.profile.validation import get_validated_profile_for_assignment
from app.core.security import get_current_user
from app.core.session.subagent_board import get_session_subagent_detail, list_session_subagents
from app.core.session_reply_queue.manager import get_work_request_ids
from app.core.utils.reply_activity import build_reply_activity
from app.core.utils.session import get_session_for_user
from app.models.message import MessageResponse, MessageRole
from app.providers.database import ensure_sqlite_outer_transaction, get_db
from app.schemas.response import StandardResponse

router = APIRouter()


@router.get("/sessions/activity")
async def get_user_sessions_activity(db: AsyncSession = Depends(get_db), current_user: dict = Depends(get_current_user)):
    # 返回可见会话的活动、回复阶段，以及当前账号所属会话的已读和完成信息。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    sessions = await session_crud.get_user_activity(db, uid=uid, is_admin=is_admin)
    data = []
    for row in sessions:
        reply_activity = None
        if row.reply_work_id is not None:
            reply_activity = build_reply_activity(
                phase=row.reply_phase,
                work_id=row.reply_work_id,
                work_sequence_no=row.reply_work_sequence_no,
                event_sequence_no=row.reply_event_sequence_no,
                updated_at=row.reply_revision_at,
            )
        data.append(
            {
                "session_id": row.session_id,
                "reply_activity": reply_activity,
                "latest_message_id": row.latest_message_id,
                "last_active": row.last_active.strftime("%Y-%m-%d %H:%M:%S") if row.last_active else None,
                "source": row.source or "http",
                "is_loading": bool(row.is_loading),
                "is_reply_running": bool(row.is_reply_running),
                "is_context_summarizing": bool(row.is_context_summarizing),
                "title": row.title,
                "is_owned": row.uid == uid,
                "last_read_message_id": row.last_read_message_id if row.uid == uid else None,
                "last_read_at": row.last_read_at.strftime("%Y-%m-%d %H:%M:%S") if row.uid == uid and row.last_read_at else None,
                "is_running": bool(row.is_running) if row.uid == uid else False,
                "completed_message_id": row.completed_message_id if row.uid == uid else None,
                "completed_status": row.completed_status.value if row.uid == uid and row.completed_status else None,
                "has_unread_result": bool(row.has_unread_result) if row.uid == uid else False,
                "subagent_board_revision": row.subagent_board_revision,
                "subagent_board_profile_id": row.subagent_board_profile_id,
            }
        )
    return StandardResponse.success(data=data, message=MSG_SESSION_LIST_SUCCESS)


@router.get("/sessions/list")
async def get_user_sessions(db: AsyncSession = Depends(get_db), current_user: dict = Depends(get_current_user)):
    # 返回可见会话列表，补充回复工作、平台通信设置及当前回复阶段。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    sessions = await message_crud.get_user_sessions(db, uid=uid, is_admin=is_admin)
    session_ids = [row.session_id for row in sessions]
    activities_by_session = await session_reply_stream_event_crud.get_reply_activities_for_sessions(
        db,
        uid=uid,
        session_ids=session_ids,
        is_admin=is_admin,
    )
    works = await session_reply_work_item_crud.list_recent_http_for_sessions(
        db,
        uid=uid,
        session_ids=session_ids,
        is_admin=is_admin,
    )
    platforms_by_session = await message_platform_crud.get_platforms_for_sessions(
        db,
        sessions=[row for row in sessions if row.stream_llm_request is None and row.source not in {"http", "ws"}],
    )
    reply_works_by_session: dict[str, list[dict]] = {}
    for work in works:
        reply_works_by_session.setdefault(work.session_id, []).append(
            {
                "work_id": work.id,
                "status": work.status.value,
                "request_ids": get_work_request_ids(work),
                "result_message_id": work.result_message_id,
                "merged_into_id": work.merged_into_id,
                "sequence_no": work.sequence_no,
            }
        )

    data = []
    for row in sessions:
        stream_llm_request = row.stream_llm_request
        if stream_llm_request is None:
            if row.source not in {"http", "ws"}:
                platform = platforms_by_session.get(row.session_id)
                stream_llm_request = bool((platform.config or {}).get("stream_llm_request", False)) if platform else False
            else:
                stream_llm_request = row.source == "ws"
        data.append(
            {
                "session_id": row.session_id,
                "uid": row.uid,
                "last_active": row.last_active.strftime("%Y-%m-%d %H:%M:%S") if row.last_active else None,
                "latest_message_id": row.latest_message_id,
                "is_loading": bool(row.is_loading),
                "is_reply_running": bool(row.is_reply_running),
                "is_context_summarizing": bool(row.is_context_summarizing),
                "username": row.username,
                "title": row.title,
                "enable_markdown": row.enable_markdown,
                "stream_llm_request": stream_llm_request,
                "show_tool_calls": row.show_tool_calls,
                "show_reasoning": row.show_reasoning,
                "goal_mode": row.goal_mode,
                "max_turns": row.max_turns,
                "profile_id": row.profile_id,
                "profile_override_id": row.profile_override_id,
                "source": row.source or "http",
                "created_at": row.created_at.strftime("%Y-%m-%d %H:%M:%S") if row.created_at else None,
                "llm_request_metadata": row.llm_request_metadata,
                "context_summary_revision": row.context_summary_revision,
                "context_content_revision": row.context_content_revision,
                "reply_works": reply_works_by_session.get(row.session_id, []),
                "reply_activity": activities_by_session.get(row.session_id),
            }
        )
    return StandardResponse.success(data=data, message=MSG_SESSION_LIST_SUCCESS)


@router.get("/sessions/subagents")
async def list_session_subagent_board(
    session_id: str = Query(min_length=1),
    recent_limit: int = Query(default=10, ge=1, le=100),
    active_page: int = Query(default=1, ge=1),
    selected_subagent_id: str | None = Query(default=None, min_length=1, max_length=32),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 按会话实际 Profile 查询子代理看板的活动列表、近期记录与选中项。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    await ensure_sqlite_outer_transaction(db)
    session = await get_session_for_user(
        db,
        session_id=session_id,
        uid=uid,
        is_admin=is_admin,
    )
    profile = await resolve_profile_for_session(db, uid=session.uid, session_id=session.session_id)
    if not profile:
        return StandardResponse.success(
            data={
                "active": [],
                "recent": [],
                "active_page": 1,
                "active_page_size": SUBAGENT_BOARD_ACTIVE_PAGE_SIZE,
                "active_total": 0,
                "has_more_recent": False,
                "profile_id": None,
                "selected": None,
                "lease_recheck_in_ms": None,
            }
        )
    data = await list_session_subagents(
        db,
        uid=session.uid,
        session_id=session.session_id,
        profile_id=profile.id,
        recent_limit=recent_limit,
        active_page=active_page,
        selected_subagent_id=selected_subagent_id,
    )
    return StandardResponse.success(data=data)


@router.get("/sessions/subagents/{subagent_id}")
async def get_session_subagent_board_detail(
    subagent_id: str,
    session_id: str = Query(min_length=1),
    work_id: int | None = Query(default=None, gt=0),
    before_post_id: int | None = Query(default=None, gt=0),
    before_round_id: int | None = Query(default=None, gt=0),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 校验会话及 Profile 后读取指定子代理的分轮记录和看板详情。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    await ensure_sqlite_outer_transaction(db)
    session = await get_session_for_user(
        db,
        session_id=session_id,
        uid=uid,
        is_admin=is_admin,
    )
    profile = await resolve_profile_for_session(db, uid=session.uid, session_id=session.session_id)
    if not profile:
        raise ParameterException(ERR_SUBAGENT_NOT_FOUND)
    data = await get_session_subagent_detail(
        db,
        uid=session.uid,
        session_id=session.session_id,
        profile_id=profile.id,
        subagent_id=subagent_id,
        work_id=work_id,
        before_post_id=before_post_id,
        before_round_id=before_round_id,
    )
    return StandardResponse.success(data=await present_chat_payload(db, data))


@router.post("/sessions/stop")
async def stop_session(
    session_id: str = Query(min_length=1),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 停止当前账号可操作的 Web 会话交互回复，并返回取消数量。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    session = await session_crud.get_by_session_id(db, session_id)
    if not session:
        return StandardResponse.error(code=404, message=ERR_SESSION_NOT_FOUND)
    if not is_admin and session.uid != uid:
        return StandardResponse.error(code=403, message=ERR_SESSION_NO_PERMISSION)
    if (session.source or "http") not in {"http", "ws"}:
        return StandardResponse.error(code=403, message=ERR_SESSION_READ_ONLY)

    count = await stop_interactive_reply(db, uid=session.uid, session_id=session_id)
    return StandardResponse.success(data={"session_id": session_id, "cancelled_count": count})


class SessionSettingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    transport_mode: Literal["http", "ws"] | None = None
    enable_markdown: bool | None = None
    show_tool_calls: bool | None = None
    show_reasoning: bool | None = None
    goal_mode: StrictBool = Field(default=None)
    stream_llm_request: StrictBool = Field(default=None)
    max_turns: StrictInt = Field(default=None, ge=1, le=SESSION_MAX_TURNS_UPPER_BOUND)
    profile_override_id: int | None = Field(default=None, gt=0)


class SessionGuidanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    content: str = Field(max_length=10000)


class SessionReadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=100)
    message_id: StrictInt = Field(gt=0)


@router.post("/sessions/read")
async def mark_session_read(
    request: SessionReadRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 校验消息属于当前账号的会话后推进已读位置，并返回持久化结果。
    uid = getattr(current_user, "uid", None)
    session = await session_crud.get_by_session_id(db, request.session_id)
    if not session:
        return StandardResponse.error(code=404, message=ERR_SESSION_NOT_FOUND)
    if session.uid != uid:
        return StandardResponse.error(code=403, message=ERR_SESSION_NO_PERMISSION)

    message = await message_crud.get(db, request.message_id)
    if not message or message.session_id != request.session_id or message.uid != uid:
        return StandardResponse.error(code=400, message=ERR_SESSION_READ_MESSAGE_INVALID)

    await session_crud.mark_read(
        db,
        uid=uid,
        session_id=request.session_id,
        message_id=request.message_id,
        commit=True,
    )
    db.expire(session)
    session = await session_crud.get_by_session_id(db, request.session_id)
    if not session:
        return StandardResponse.error(code=404, message=ERR_SESSION_NOT_FOUND)
    if session.last_read_message_id is None or session.last_read_message_id < request.message_id:
        return StandardResponse.error(code=400, message=ERR_SESSION_READ_MESSAGE_INVALID)

    return StandardResponse.success(
        data={
            "session_id": session.session_id,
            "last_read_message_id": session.last_read_message_id,
            "last_read_at": session.last_read_at.strftime("%Y-%m-%d %H:%M:%S") if session.last_read_at else None,
        }
    )


@router.post("/sessions/guidance")
async def create_session_guidance(
    request: SessionGuidanceRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 为有权访问的外部平台会话保存用户指导消息。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    session = await session_crud.get_by_session_id(db, request.session_id)
    if not session:
        return StandardResponse.error(message=ERR_SESSION_NOT_FOUND)
    if not is_admin and session.uid != uid:
        return StandardResponse.error(code=403, message=ERR_SESSION_NO_PERMISSION)
    source = session.source or "http"
    if source in {"http", "ws"}:
        return StandardResponse.error(code=403, message=ERR_SESSION_GUIDANCE_EXTERNAL_ONLY)

    content = request.content.strip()
    if not content:
        return StandardResponse.error(message=ERR_CHAT_MESSAGE_OR_ATTACHMENTS_REQUIRED)

    profile_id = session.profile_id
    if profile_id is None:
        profile_id = await message_crud.get_latest_session_profile_id(
            db,
            session_id=session.session_id,
            uid=session.uid,
        )
    row = await message_crud.create_guidance(
        db,
        session_id=session.session_id,
        uid=session.uid,
        profile_id=profile_id if profile_id is not None else -1,
        content=f"{GUIDANCE_MESSAGE_PREFIX}{content}{GUIDANCE_MESSAGE_SUFFIX}",
    )
    return StandardResponse.success(
        data=MessageResponse.model_validate(row),
        message=MSG_SESSION_GUIDANCE_CREATED,
    )


@router.post("/sessions/setting")
async def update_session_setting(
    request: SessionSettingRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 复核会话权限及当前工作限制后更新通信方式、展示选项和 Profile 覆盖配置。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)

    session = await session_crud.get_by_session_id(db, request.session_id)
    if not session:
        return StandardResponse.error(message=ERR_SESSION_NOT_FOUND)

    if not is_admin and session.uid != uid:
        return StandardResponse.error(message=ERR_SESSION_NO_PERMISSION)
    if request.transport_mode is not None and session.source not in {"http", "ws"}:
        return StandardResponse.error(code=403, message=ERR_SESSION_READ_ONLY)

    transport_changed = False
    if request.transport_mode is not None:
        current_transport_mode = session.source or "http"
        transport_changed = request.transport_mode != current_transport_mode
        if transport_changed and await session_reply_work_item_crud.has_active_interactive_work(
            db,
            uid=session.uid,
            session_id=session.session_id,
        ):
            return StandardResponse.error(code=409, message=ERR_SESSION_TRANSPORT_CHANGE_ACTIVE)
        session.source = request.transport_mode
    if request.stream_llm_request is not None:
        session.stream_llm_request = request.stream_llm_request
    elif transport_changed:
        session.stream_llm_request = None
    if request.enable_markdown is not None:
        session.enable_markdown = request.enable_markdown
    if request.show_tool_calls is not None:
        session.show_tool_calls = request.show_tool_calls
    if request.show_reasoning is not None:
        session.show_reasoning = request.show_reasoning
    if request.goal_mode is not None:
        session.goal_mode = request.goal_mode
    if request.max_turns is not None:
        session.max_turns = request.max_turns
    if "profile_override_id" in request.model_fields_set:
        if request.profile_override_id is None:
            session.profile_override_id = None
        else:
            profile = await get_validated_profile_for_assignment(
                db,
                profile_id=request.profile_override_id,
                uid=session.uid,
            )
            session.profile_override_id = profile.id
    await db.commit()

    return StandardResponse.success(message=MSG_SESSION_UPDATED)


@router.get("/sessions/history")
async def get_session_history(
    session_id: str,
    page: int = 1,
    size: int = 20,
    after_id: Annotated[int | None, Query(ge=0)] = None,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 按权限读取分页或增量会话历史，并应用工具可见性与错误详情设置。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    session = await get_session_for_user(
        db,
        session_id=session_id,
        uid=uid,
        is_admin=is_admin,
        require_exists=False,
    )
    include_tool_messages = session.show_tool_calls if session else True
    offset = (page - 1) * size
    messages = await message_crud.get_history_paged(
        db,
        session_id=session_id,
        uid=session.uid if session else uid,
        limit=size,
        offset=offset,
        after_id=after_id,
        include_tool_messages=include_tool_messages,
    )
    if after_id is None:
        # 倒序取出，正序返回
        messages.reverse()

    data = [MessageResponse.model_validate(m) for m in messages]
    settings = None
    for message in data:
        if message.role != MessageRole.ERR:
            continue
        if settings is None:
            settings = await system_setting_crud.get_error_display_settings(db)
        if settings.show_error_details:
            break
        message.content = format_user_error(message.content, settings)
        message.reasoning_content = None
    return StandardResponse.success(data=data, message=MSG_MESSAGE_LIST_SUCCESS)
