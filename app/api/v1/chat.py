"""
提供 HTTP 与 WebSocket 对话、会话管理及任务看板接口。
校验账号和会话访问范围，衔接公共回复队列、历史读取、会话设置与实时订阅。
"""

import asyncio
import time
import uuid
from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Annotated, Literal

from fastapi import (
    APIRouter,
    Depends,
    Query,
    WebSocket,
    WebSocketDisconnect,
)
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.chat_web import _response_has_background_tasks, web_chat_adapter
from app.api.error_display import present_chat_payload, send_chat_json
from app.core.channel.router import select_channel
from app.core.confirmation.lifecycle import stop_interactive_reply
from app.core.constants import (
    ERR_BACKGROUND_TASK_NOT_FOUND,
    ERR_CHAT_MESSAGE_OR_ATTACHMENTS_REQUIRED,
    ERR_CHAT_REQUEST_ID_REQUIRED,
    ERR_CHAT_STREAM_NOT_SUPPORTED,
    ERR_INTERNAL_SERVER_ERROR,
    ERR_NO_VALID_CHANNEL,
    ERR_SESSION_GUIDANCE_EXTERNAL_ONLY,
    ERR_SESSION_ID_REQUIRED,
    ERR_SESSION_NO_PERMISSION,
    ERR_SESSION_NOT_FOUND,
    ERR_SESSION_READ_MESSAGE_INVALID,
    ERR_SESSION_READ_ONLY,
    ERR_SESSION_TRANSPORT_CHANGE_ACTIVE,
    ERR_SUBAGENT_NOT_FOUND,
    GUIDANCE_MESSAGE_PREFIX,
    GUIDANCE_MESSAGE_SUFFIX,
    MSG_BACKGROUND_TASK_DETAIL_SUCCESS,
    MSG_BACKGROUND_TASK_LIST_SUCCESS,
    MSG_MESSAGE_LIST_SUCCESS,
    MSG_SESSION_CLEARED,
    MSG_SESSION_GUIDANCE_CREATED,
    MSG_SESSION_LIST_SUCCESS,
    MSG_SESSION_TODO_SUCCESS,
    MSG_SESSION_UPDATED,
    MSG_TITLE_GENERATED,
    SESSION_MAX_TURNS_UPPER_BOUND,
    SUBAGENT_BOARD_ACTIVE_PAGE_SIZE,
)
from app.core.crud.message_platform.platform import message_platform_crud
from app.core.crud.session.message import message_crud
from app.core.crud.session.reply_stream_event import session_reply_stream_event_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.crud.session.session import session_crud
from app.core.crud.session.todo import session_todo_crud
from app.core.crud.system.setting import system_setting_crud
from app.core.crud.task.background import background_task_crud
from app.core.dispatchers.dispatcher import ChatDispatcher, format_exception_message
from app.core.error_display import format_user_error
from app.core.exceptions import BaseBusinessException, ForbiddenException, LLMException, ParameterException
from app.core.i18n import t
from app.core.i18n.context import reset_current_locale, set_current_locale
from app.core.i18n.locale import normalize_locale
from app.core.log import (
    channel_log_extra,
    get_logger,
    reset_system_log_locale,
    set_system_log_locale,
)
from app.core.profile.selection import resolve_profile_for_session
from app.core.profile.validation import get_validated_profile_for_assignment
from app.core.provider_usage import ProviderUsageSource
from app.core.security import get_current_user
from app.core.session.cleanup import delete_session_data
from app.core.session.notifier import session_notifier
from app.core.session.subagent_board import get_session_subagent_detail, list_session_subagents
from app.core.session_reply_queue.manager import (
    build_input_accepted_event,
    build_input_queued_event,
    get_work_request_ids,
    is_submission_queued,
    session_reply_queue_manager,
)
from app.core.utils.auxiliary_request import AuxiliaryRequestOutputBudgetError
from app.core.utils.file_access import validate_web_message_files
from app.core.utils.http_proxy import get_channel_http_proxy
from app.core.utils.model_request_headers import get_model_custom_headers
from app.core.utils.session import ensure_web_session_writable, generate_session_title, get_session_for_user
from app.models.background_task import BackgroundTaskResponse
from app.models.channel import resolve_model_protocol
from app.models.message import (
    ChatCompletionRequest,
    MessageResponse,
    MessageRole,
)
from app.models.profile import ProfileConfig, SessionDefaultsConfig
from app.models.session import ChatSession
from app.providers.database import AsyncSessionLocal, ensure_sqlite_outer_transaction, get_db
from app.schemas.response import (
    LLMChoice,
    LLMChoiceMessage,
    LLMResponse,
    StandardResponse,
)

logger = get_logger(__name__)


router = APIRouter(prefix="/chat", tags=["Chat"], dependencies=[Depends(get_current_user)])


def _event_matches_session(event: object, session_id: str | None, *, require_session_id: bool = False) -> bool:
    # 校验事件所属会话，并按调用要求决定是否接受缺少会话标识的事件。
    if not session_id or not isinstance(event, dict):
        return False
    event_session_id = event.get("session_id")
    if event_session_id is None:
        return not require_session_id
    return event_session_id == session_id


async def _create_new_web_session_with_profile_override(
    db: AsyncSession,
    session_id: str,
    uid: str | None,
    source: str,
    profile_override_id: int | None,
    show_tool_calls: bool | None = None,
    show_reasoning: bool | None = None,
    enable_markdown: bool | None = None,
    goal_mode: bool | None = None,
    max_turns: int | None = None,
    force_create: bool = False,
) -> None:
    # 在需要建档时，按 Profile 默认值和请求覆盖配置创建 Web 会话。
    if not force_create and profile_override_id is None and show_tool_calls is None and show_reasoning is None and enable_markdown is None and goal_mode is None and max_turns is None:
        return

    existing_session = await session_crud.get_by_session_id(db, session_id)
    if existing_session and existing_session.uid != uid:
        raise ForbiddenException(ERR_SESSION_NO_PERMISSION)
    if existing_session:
        return

    profile = None
    if profile_override_id is not None:
        profile = await get_validated_profile_for_assignment(
            db,
            profile_id=profile_override_id,
            uid=uid,
        )
    else:
        profile = await resolve_profile_for_session(db, uid=uid, session_id=session_id)

    if profile is None:
        profile_session_defaults = SessionDefaultsConfig()
    else:
        profile_session_defaults = ProfileConfig.model_validate(profile.configs).session

    session_settings = profile_session_defaults.model_dump()
    for setting_name, setting_value in (
        ("goal_mode", goal_mode),
        ("max_turns", max_turns),
        ("show_tool_calls", show_tool_calls),
        ("show_reasoning", show_reasoning),
        ("enable_markdown", enable_markdown),
    ):
        if setting_value is not None:
            session_settings[setting_name] = setting_value
    session_settings["stream_llm_request"] = source == "ws"

    db.add(
        ChatSession(
            session_id=session_id,
            uid=uid,
            profile_override_id=profile.id if profile_override_id is not None else None,
            source=source,
            reply_target_source=source,
            **session_settings,
        )
    )
    await db.commit()


@dataclass
class _WebSocketChatState:
    stream_task: asyncio.Task | None = None
    stream_wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    history_message_id: int = 0
    after_work_sequence_no: int = 0
    delivered_event_sequence_by_work_id: dict[int, int] = field(default_factory=dict)
    current_session_id: str | None = None
    current_owner_uid: str | None = None
    notifier_queue: asyncio.Queue[dict] = field(default_factory=asyncio.Queue)


class NewSessionProfileSetting(BaseModel):
    profile_override_id: int | None = Field(default=None, gt=0)
    show_tool_calls: bool | None = None
    show_reasoning: bool | None = None
    goal_mode: StrictBool = Field(default=None)
    max_turns: StrictInt = Field(default=None, ge=1, le=SESSION_MAX_TURNS_UPPER_BOUND)
    enable_markdown: StrictBool | None = None


async def _cancel_websocket_stream_task(state: _WebSocketChatState) -> None:
    """停止当前连接的流结果订阅，不影响已经持久化的会话回复工作。"""
    stream_task = state.stream_task
    if stream_task is None or stream_task.done():
        return
    stream_task.cancel()
    await asyncio.gather(stream_task, return_exceptions=True)


async def _run_websocket_resume(
    websocket: WebSocket,
    state: _WebSocketChatState,
    uid: str,
    session_id: str,
) -> None:
    """保持当前会话的前台结果订阅，空闲时只等待本连接的唤醒事件。"""
    running_task = asyncio.current_task()
    resume_failed = False
    try:
        async with AsyncExitStack() as stack:
            hub = getattr(websocket.app.state, "session_reply_stream_hub", None)
            stream_inbox = None
            if hub is not None:
                stream_inbox = await stack.enter_async_context(hub.subscribe(uid, session_id, wakeup=state.stream_wakeup))
            while session_id == state.current_session_id:
                await state.stream_wakeup.wait()
                state.stream_wakeup.clear()
                if session_id != state.current_session_id:
                    break

                async for response in session_reply_queue_manager.wait_for_session_stream(
                    uid=uid,
                    session_id=session_id,
                    history_message_id=state.history_message_id,
                    after_work_sequence_no=state.after_work_sequence_no,
                    interactive_only=True,
                    delivered_event_sequence_by_work_id=state.delivered_event_sequence_by_work_id,
                    stream_hub=hub,
                    stream_inbox=stream_inbox,
                ):
                    if session_id != state.current_session_id:
                        continue
                    if not _event_matches_session(response, session_id):
                        continue
                    await send_chat_json(websocket, response)
                    if response.get("type") in {"done", "error", "cancelled", "work_suspended"}:
                        work_sequence_no = response.get("work_sequence_no")
                        if type(work_sequence_no) is int and work_sequence_no >= 0 and session_id == state.current_session_id and state.stream_task is running_task:
                            state.after_work_sequence_no = work_sequence_no

                if session_id != state.current_session_id:
                    break
                if not state.stream_wakeup.is_set():
                    await send_chat_json(
                        websocket,
                        {
                            "type": "resume_complete",
                            "session_id": session_id,
                        },
                    )

    except RuntimeError as exc:
        resume_failed = True
        if not ("websocket.send" in str(exc) and "websocket.close" in str(exc)):
            logger.bind(uid=uid, session_id=session_id).error(t("LOG_CHAT_WS_RUNTIME_ERROR", error=str(exc)))
    except Exception:
        resume_failed = True
        logger.bind(uid=uid, session_id=session_id).error(t("LOG_CHAT_WS_TASK_EXCEPTION"), exc_info=True)
        if session_id == state.current_session_id:
            try:
                await send_chat_json(
                    websocket,
                    {
                        "type": "error",
                        "message": t(ERR_INTERNAL_SERVER_ERROR),
                        "session_id": session_id,
                    },
                )
            except Exception:
                pass
    finally:
        if state.stream_task is running_task:
            state.stream_task = None
            if resume_failed and session_id == state.current_session_id:
                if state.stream_wakeup.is_set() and not running_task.cancelling():
                    _wake_websocket_stream(websocket, state)
                else:
                    try:
                        await send_chat_json(
                            websocket,
                            {
                                "type": "resume_complete",
                                "session_id": session_id,
                            },
                        )
                    except Exception:
                        pass


def _wake_websocket_stream(websocket: WebSocket, state: _WebSocketChatState) -> None:
    # 标记当前连接需要继续接收回复，并按需创建会话流订阅任务。
    state.stream_wakeup.set()
    if state.current_session_id is None or state.current_owner_uid is None:
        return
    if state.stream_task is None or state.stream_task.done():
        state.stream_task = asyncio.create_task(
            _run_websocket_resume(
                websocket,
                state,
                state.current_owner_uid,
                state.current_session_id,
            )
        )


@router.post("/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 创建新会话或提交 HTTP 消息，返回会话编号或回复工作入队回执。
    uid = getattr(current_user, "uid", None)

    if request.stream:
        return StandardResponse.error(code=400, message=ERR_CHAT_STREAM_NOT_SUPPORTED)

    # 如果 session_id 为空，直接生成并返回，由前端发起二次请求
    if not request.session_id:
        new_session_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"monolight:http:{uid}:{request.request_id}")) if request.request_id else str(uuid.uuid4())
        await _create_new_web_session_with_profile_override(
            db,
            session_id=new_session_id,
            uid=uid,
            source="http",
            profile_override_id=request.profile_override_id,
            show_tool_calls=request.show_tool_calls,
            show_reasoning=request.show_reasoning,
            enable_markdown=request.enable_markdown,
            goal_mode=request.goal_mode,
            max_turns=request.max_turns,
            force_create=True,
        )
        return LLMResponse(
            choices=[
                LLMChoice(
                    message=LLMChoiceMessage(role=MessageRole.ASSISTANT, content=new_session_id),
                    finish_reason="new_session",
                    created_at=time.time(),
                )
            ],
            history=[],
        ).model_dump()

    if not request.request_id:
        raise ParameterException(ERR_CHAT_REQUEST_ID_REQUIRED)

    session = await ensure_web_session_writable(
        db,
        session_id=request.session_id,
        uid=uid,
        is_admin=getattr(current_user, "is_superuser", False),
    )
    owner_uid = session.uid if session is not None else uid
    await validate_web_message_files(
        request.message,
        request.attachments,
        uid=owner_uid,
    )
    data = await web_chat_adapter.submit(
        db=db,
        message=request.message,
        uid=owner_uid,
        session_id=request.session_id,
        attachments=request.attachments,
        request_id=request.request_id,
        actor_uid=uid,
        actor_username=getattr(current_user, "username", None),
    )
    return StandardResponse.success(data=data)


@router.get("/reply-works/{work_id}")
async def get_reply_work_status(
    work_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 按权限读取回复工作状态，补充待办、后台活动和错误展示信息。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    status = await session_reply_queue_manager.get_work_status(db, work_id, uid=uid, is_admin=is_admin)
    response = status.get("response")
    if isinstance(response, dict):
        session_id = status["session_id"]
        session = await get_session_for_user(db, session_id=session_id, uid=uid, is_admin=is_admin)
        plan = await session_todo_crud.get_by_session_id(db, uid=session.uid, session_id=session_id)
        response["session_todo"] = {
            "revision": plan.revision if plan else 0,
            "todos": [dict(item) for item in plan.todos] if plan else [],
        }
        if _response_has_background_tasks(response) or await background_task_crud.has_pending_user_activity(
            db,
            uid=session.uid,
            session_id=session_id,
        ):
            response["has_background_tasks"] = True
            response["background_task_poll_interval"] = 2
    return StandardResponse.success(data=await present_chat_payload(db, status))


@router.get("/sessions/activity")
async def get_user_sessions_activity(db: AsyncSession = Depends(get_db), current_user: dict = Depends(get_current_user)):
    # 返回可见会话的活动、回复阶段，以及当前账号所属会话的已读和完成信息。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    sessions = await session_crud.get_user_activity(db, uid=uid, is_admin=is_admin)
    activities_by_session = await session_reply_stream_event_crud.get_reply_activities_for_sessions(
        db,
        uid=uid,
        session_ids=[row.session_id for row in sessions],
        is_admin=is_admin,
    )
    data = [
        {
            "session_id": row.session_id,
            "reply_activity": activities_by_session.get(row.session_id),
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
        for row in sessions
    ]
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


@router.get("/sessions/todo")
async def get_session_todo(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 校验会话访问范围后读取当前待办计划及版本。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    session = await session_crud.get_by_session_id(db, session_id)
    if not session:
        return StandardResponse.error(code=404, message=ERR_SESSION_NOT_FOUND)
    if not is_admin and session.uid != uid:
        return StandardResponse.error(code=403, message=ERR_SESSION_NO_PERMISSION)

    plan = await session_todo_crud.get_by_session_id(
        db,
        uid=session.uid,
        session_id=session_id,
    )
    data = {
        "revision": plan.revision if plan else 0,
        "todos": [dict(item) for item in plan.todos] if plan else [],
    }
    return StandardResponse.success(data=data, message=MSG_SESSION_TODO_SUCCESS)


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


@router.post("/sessions/delete")
async def delete_session(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 按当前账号权限清理会话及关联数据，并提交删除结果。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)

    deleted = await delete_session_data(
        db,
        session_id=session_id,
        uid=uid,
        is_admin=is_admin,
    )
    if not deleted:
        await db.rollback()
        return StandardResponse.error(code=404, message=ERR_SESSION_NOT_FOUND)

    await db.commit()
    return StandardResponse.success(message=MSG_SESSION_CLEARED)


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


class SessionTitleGenerateRequest(BaseModel):
    session_id: str
    first_message: str


@router.post("/sessions/generate-title")
async def generate_title(
    request: SessionTitleGenerateRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 核验会话可写范围后通过辅助渠道生成标题，并按配置进行模型调用回退。
    uid = getattr(current_user, "uid", None)

    try:
        session = await ensure_web_session_writable(
            db,
            session_id=request.session_id,
            uid=uid,
            is_admin=getattr(current_user, "is_superuser", False),
        )
    except BaseBusinessException as exc:
        return StandardResponse.error(code=exc.code, message=exc.message)

    owner_uid = session.uid if session is not None else uid
    profile = await resolve_profile_for_session(db, uid=owner_uid, session_id=request.session_id)
    if not profile:
        return StandardResponse.error(message=ERR_NO_VALID_CHANNEL)

    try:
        auxiliary_channel = ProfileConfig.model_validate(deepcopy(profile.configs or {})).channel.resolve_auxiliary_channel()
    except Exception:
        return StandardResponse.error(message=ERR_NO_VALID_CHANNEL)

    cursor_key = f"{profile.id}:CHAT:AUXILIARY"
    excluded_priorities: set[int] = set()
    budget_error: AuxiliaryRequestOutputBudgetError | None = None
    selection = await select_channel(db, auxiliary_channel, "CHAT", call_context="session_title_generation", cursor_key=cursor_key)
    if not selection:
        return StandardResponse.error(message=ERR_NO_VALID_CHANNEL)

    while True:
        channel, model_entry, _rule = selection
        try:
            await db.commit()
            protocol = resolve_model_protocol(model_entry)
            title = await generate_session_title(
                uid=owner_uid,
                session_id=request.session_id,
                first_message=request.first_message,
                api_key=channel.get_decrypted_api_key(),
                base_url=channel.base_url,
                model_id=model_entry["model_id"],
                protocol=protocol,
                usage_source=ProviderUsageSource.from_channel(
                    channel,
                    model_id=model_entry["model_id"],
                    protocol=protocol,
                ),
                model_entry=model_entry,
                raise_on_error=True,
                http_proxy=get_channel_http_proxy(channel),
                custom_headers=get_model_custom_headers(model_entry),
                timeout=auxiliary_channel.chat_timeout,
            )
            return StandardResponse.success(data={"title": title}, message=MSG_TITLE_GENERATED)
        except LLMException as e:
            # 仅 LLM 调用相关异常做降级；其他异常向上抛出，避免掩盖真实问题
            excluded_priorities.add(_rule.priority)
            if isinstance(e, AuxiliaryRequestOutputBudgetError):
                budget_error = e
            logger.bind(
                uid=owner_uid,
                session_id=request.session_id,
                **channel_log_extra(channel, model_entry),
            ).warning(t("LOG_TITLE_CHANNEL_FAILED", error=format_exception_message(e)))

        selection = await select_channel(
            db,
            auxiliary_channel,
            "CHAT",
            call_context="session_title_generation_retry",
            excluded_priorities=excluded_priorities,
            cursor_key=cursor_key,
        )
        if not selection:
            return StandardResponse.error(message=budget_error.message if budget_error else ERR_NO_VALID_CHANNEL)


@router.get("/background-tasks")
async def list_background_tasks(
    session_id: str | None = None,
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 分页列出当前账号可见的后台任务，可按会话筛选。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    offset = (page - 1) * size
    tasks = await background_task_crud.list_user_tasks(
        db,
        uid=uid,
        session_id=session_id,
        skip=offset,
        limit=size,
        is_admin=is_admin,
    )
    data = [BackgroundTaskResponse.model_validate(task) for task in tasks]
    return StandardResponse.success(data=data, message=MSG_BACKGROUND_TASK_LIST_SUCCESS)


@router.get("/background-tasks/pending-activity")
async def get_background_task_pending_activity(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 返回目标会话的后台任务活动标记，受账号访问范围限制。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    session = await get_session_for_user(
        db,
        session_id=session_id,
        uid=uid,
        is_admin=is_admin,
        require_exists=False,
    )
    has_pending_activity = await background_task_crud.has_pending_user_activity(
        db,
        uid=session.uid if session is not None else uid,
        session_id=session_id,
    )
    return StandardResponse.success(data={"has_pending_activity": has_pending_activity})


@router.get("/background-tasks/{task_id}")
async def get_background_task(
    task_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    # 按账号权限读取指定后台任务的详情。
    uid = getattr(current_user, "uid", None)
    is_admin = getattr(current_user, "is_superuser", False)
    if is_admin:
        task = await background_task_crud.get(db, task_id)
    else:
        task = await background_task_crud.get_user_task(db, task_id=task_id, uid=uid)
    if not task:
        return StandardResponse.error(code=404, message=ERR_BACKGROUND_TASK_NOT_FOUND)
    return StandardResponse.success(data=BackgroundTaskResponse.model_validate(task), message=MSG_BACKGROUND_TASK_DETAIL_SUCCESS)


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


@router.websocket("/ws")
async def chat_websocket(
    websocket: WebSocket,
    current_user: dict = Depends(get_current_user),
):
    """
    WebSocket 对话接口
    认证方式与 HTTP 接口一致（通常通过 Query Token 或 Header）
    """
    await websocket.accept()
    # 从 query 获取 lang 并设置上下文
    lang_param = websocket.query_params.get("lang")
    locale_token = set_current_locale(normalize_locale(lang_param if lang_param is not None else ""))

    uid = getattr(current_user, "uid", None)
    actor_username = getattr(current_user, "username", None)
    is_superuser = getattr(current_user, "is_superuser", False)
    log_locale_token = None
    async with AsyncSessionLocal() as db:
        settings = await system_setting_crud.get_runtime_settings(db)
        log_locale_token = set_system_log_locale(settings.log_locale)

    # 用于追踪当前是否有正在运行的调度任务
    state = _WebSocketChatState()
    receive_task: asyncio.Task | None = None
    notify_task: asyncio.Task | None = None

    try:
        receive_task = asyncio.create_task(websocket.receive_json())
        notify_task = asyncio.create_task(state.notifier_queue.get())
        while True:
            done, _pending = await asyncio.wait({receive_task, notify_task}, return_when=asyncio.FIRST_COMPLETED)

            if notify_task in done:
                event = notify_task.result()
                notify_task = asyncio.create_task(state.notifier_queue.get())
                if _event_matches_session(event, state.current_session_id, require_session_id=True):
                    should_forward = True
                    if event.get("type") == "audit_tool_results_update":
                        async with AsyncSessionLocal() as db:
                            session = await session_crud.get_by_session_id(db, state.current_session_id)
                        if session and not session.show_tool_calls:
                            should_forward = False
                    if should_forward:
                        if event.get("type") == "work_ready" or (event.get("type") in {"proactive_reply", "proactive_reply_error"} and event.get("source") in {"foreground", "confirmed_tool_execution"}):
                            _wake_websocket_stream(websocket, state)
                        else:
                            await send_chat_json(websocket, event)
                if receive_task not in done:
                    continue

            # 接收 JSON 消息
            data = receive_task.result()
            receive_task = asyncio.create_task(websocket.receive_json())
            if data.get("type") == "resume":
                session_id = data.get("session_id")
                if not session_id:
                    await send_chat_json(
                        websocket,
                        {
                            "type": "error",
                            "message": t(ERR_SESSION_ID_REQUIRED),
                            "session_id": state.current_session_id,
                        },
                    )
                    continue

                history_message_id = data.get("history_message_id")
                if type(history_message_id) is not int or history_message_id < 0:
                    history_message_id = 0

                try:
                    async with AsyncSessionLocal() as db:
                        session = await ensure_web_session_writable(
                            db,
                            session_id=session_id,
                            uid=uid,
                            is_admin=is_superuser,
                        )
                except BaseBusinessException as exc:
                    await send_chat_json(
                        websocket,
                        {
                            "type": "error",
                            "message": t(exc.message, **exc.kwargs),
                            "session_id": session_id,
                        },
                    )
                    continue

                owner_uid = session.uid if session is not None else uid
                old_session_id = state.current_session_id
                old_owner_uid = state.current_owner_uid
                await _cancel_websocket_stream_task(state)
                state.delivered_event_sequence_by_work_id.clear()
                if old_session_id and old_owner_uid:
                    await session_notifier.unregister(old_owner_uid, old_session_id, state.notifier_queue)

                state.current_session_id = session_id
                state.current_owner_uid = owner_uid
                state.history_message_id = history_message_id
                state.after_work_sequence_no = 0
                state.stream_wakeup.clear()
                await session_notifier.register(owner_uid, session_id, state.notifier_queue)
                _wake_websocket_stream(websocket, state)
                continue

            message = data.get("message")
            session_id = data.get("session_id")
            attachments = data.get("attachments")
            request_id = data.get("request_id")
            profile_override_id = data.get("profile_override_id")
            history_message_id = data.get("history_message_id")
            if type(history_message_id) is not int or history_message_id < 0:
                history_message_id = 0

            if not message and not attachments:
                await send_chat_json(
                    websocket,
                    {
                        "type": "error",
                        "message": t(ERR_CHAT_MESSAGE_OR_ATTACHMENTS_REQUIRED),
                        "session_id": state.current_session_id,
                        "request_id": request_id,
                    },
                )
                continue

            # 会话 ID 解析与切换逻辑
            old_session_id = state.current_session_id
            created_new_session = False
            if not session_id:
                reuse_current_session = False
                current_owner_uid = state.current_owner_uid or uid
                if old_session_id and current_owner_uid:
                    async with AsyncSessionLocal() as db:
                        reuse_current_session = await session_reply_work_item_crud.has_active_interactive_work(
                            db,
                            uid=current_owner_uid,
                            session_id=old_session_id,
                        )
                if reuse_current_session:
                    session_id = old_session_id
                else:
                    try:
                        profile_setting_data = {
                            "profile_override_id": profile_override_id,
                            "show_tool_calls": data.get("show_tool_calls"),
                            "show_reasoning": data.get("show_reasoning"),
                            "enable_markdown": data.get("enable_markdown"),
                        }
                        if "goal_mode" in data:
                            profile_setting_data["goal_mode"] = data.get("goal_mode")
                        if "max_turns" in data:
                            profile_setting_data["max_turns"] = data.get("max_turns")
                        profile_setting = NewSessionProfileSetting.model_validate(profile_setting_data)
                    except ValidationError as exc:
                        await send_chat_json(
                            websocket,
                            {
                                "type": "error",
                                "message": str(exc),
                                "session_id": state.current_session_id,
                                "request_id": request_id,
                            },
                        )
                        continue

                    new_session_id = str(uuid.uuid4())
                    try:
                        async with AsyncSessionLocal() as db:
                            await _create_new_web_session_with_profile_override(
                                db,
                                session_id=new_session_id,
                                uid=uid,
                                source="ws",
                                profile_override_id=profile_setting.profile_override_id,
                                show_tool_calls=profile_setting.show_tool_calls,
                                show_reasoning=profile_setting.show_reasoning,
                                enable_markdown=profile_setting.enable_markdown,
                                goal_mode=profile_setting.goal_mode,
                                max_turns=profile_setting.max_turns,
                                force_create=True,
                            )
                    except BaseBusinessException as exc:
                        await send_chat_json(
                            websocket,
                            {
                                "type": "error",
                                "message": t(exc.message, **exc.kwargs),
                                "session_id": state.current_session_id,
                                "request_id": request_id,
                            },
                        )
                        continue

                    session_id = new_session_id
                    created_new_session = True

            try:
                async with AsyncSessionLocal() as db:
                    session = await ensure_web_session_writable(
                        db,
                        session_id=session_id,
                        uid=uid,
                        is_admin=is_superuser,
                    )
                    await validate_web_message_files(
                        message,
                        attachments,
                        uid=session.uid if session is not None else uid,
                    )
            except BaseBusinessException as exc:
                await send_chat_json(
                    websocket,
                    {
                        "type": "error",
                        "message": t(exc.message, **exc.kwargs),
                        "session_id": session_id,
                        "request_id": request_id,
                    },
                )
                continue

            owner_uid = session.uid if session is not None else uid
            is_session_switched = old_session_id != session_id
            if is_session_switched:
                old_owner_uid = state.current_owner_uid
                await _cancel_websocket_stream_task(state)
                if old_session_id and old_owner_uid:
                    await session_notifier.unregister(old_owner_uid, old_session_id, state.notifier_queue)
                state.history_message_id = history_message_id
                state.after_work_sequence_no = 0
                state.delivered_event_sequence_by_work_id.clear()
                state.stream_wakeup.clear()
                if old_session_id is not None:
                    logger.bind(uid=uid, old_session=old_session_id, new_session=session_id).info(t("LOG_CHAT_WS_SESSION_SWITCHED"))
            state.current_session_id = session_id
            state.current_owner_uid = owner_uid
            if created_new_session:
                await send_chat_json(
                    websocket,
                    {
                        "type": "session_id",
                        "session_id": session_id,
                        "request_id": request_id,
                    },
                )
            await session_notifier.register(owner_uid, session_id, state.notifier_queue)

            try:
                async with AsyncSessionLocal() as db:
                    await ensure_web_session_writable(
                        db,
                        session_id=session_id,
                        uid=uid,
                        is_admin=is_superuser,
                    )
                    profile = await resolve_profile_for_session(db, uid=owner_uid, session_id=session_id)
                    await ChatDispatcher.validate_initial_message_before_save(db, message, owner_uid, session_id, profile, attachments)
                    _initial_message, work, submission_status, confirmation_update_events = await session_reply_queue_manager.submit_user_message(
                        db,
                        uid=owner_uid,
                        actor_uid=uid,
                        actor_username=actor_username,
                        session_id=session_id,
                        profile=profile,
                        message=message,
                        attachments=attachments,
                        source="ws",
                        request_id=request_id,
                    )
            except BaseBusinessException as exc:
                await send_chat_json(
                    websocket,
                    {
                        "type": "error",
                        "message": t(exc.message, **exc.kwargs),
                        "session_id": session_id,
                        "request_id": request_id,
                    },
                )
                continue

            if request_id:
                await send_chat_json(
                    websocket,
                    build_input_accepted_event(
                        session_id,
                        request_id,
                        work.id,
                        submission_status,
                    ),
                )
            for event in confirmation_update_events:
                if request_id and isinstance(event, dict) and "request_id" not in event:
                    event = {**event, "request_id": request_id}
                await send_chat_json(websocket, event)
            if request_id and is_submission_queued(submission_status):
                await send_chat_json(
                    websocket,
                    build_input_queued_event(
                        session_id,
                        request_id,
                        work.id,
                        submission_status,
                    ),
                )
            _wake_websocket_stream(websocket, state)
            logger.bind(uid=uid, session_id=session_id).info(t("LOG_WS_ACTIVE_STREAM_MESSAGE_SUBMITTED", session_id=session_id))

    except WebSocketDisconnect:
        # 连接关闭只结束传输层；持久化会话回复 work 不依赖 WebSocket 生命周期
        pass
    except Exception:
        # 异常处理
        logger.bind(uid=uid).exception(t("LOG_CHAT_WS_EXCEPTION"))
        try:
            await send_chat_json(websocket, {"type": "error", "message": t(ERR_INTERNAL_SERVER_ERROR)})
        except Exception:
            pass
        try:
            await websocket.close()
        except RuntimeError:
            pass
    finally:
        for task in (receive_task, notify_task):
            if task is not None and not task.done():
                task.cancel()
        receive_tasks = [task for task in (receive_task, notify_task) if task is not None]
        if receive_tasks:
            await asyncio.gather(*receive_tasks, return_exceptions=True)
        if log_locale_token is not None:
            reset_system_log_locale(log_locale_token)
        reset_current_locale(locale_token)

        # 连接断开只停止本连接的流订阅，不触碰 SessionReplyConsumer 正在执行的 work
        await _cancel_websocket_stream_task(state)

        if state.current_session_id:
            await session_notifier.unregister(state.current_owner_uid, state.current_session_id, state.notifier_queue)
