"""
按会话来源整理事件正文与工具提示，协调 Web 通知和平台发件箱，并提供回复结束通知及会话活动投递锁。
"""

import asyncio
import hashlib
import json
from functools import lru_cache
from typing import Any

from filelock import AsyncFileLock
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    MESSAGE_PLATFORM_COMPLETION_TIMEOUT_SECONDS,
    MSG_MESSAGE_PLATFORM_TOOL_USED,
)
from app.core.crud.message_platform.outbox import message_platform_outbox_crud
from app.core.crud.message_platform.platform import message_platform_crud
from app.core.crud.session.session import session_crud
from app.core.i18n import DEFAULT_LOCALE, message_platform_t, t
from app.core.log import get_logger
from app.core.message_platforms.outbound_text import (
    build_outbound_text_policy_registry,
    process_outbound_text_event,
)
from app.core.message_platforms.tool_output import combine_proactive_reply_tool_output
from app.core.paths import TEMP_DIR
from app.core.session.notifier import session_notifier
from app.core.session.source import is_web_session_source
from app.core.utils.reply_activity import ReplyPhase
from app.models.message_platform_outbox import MessagePlatformOutboxDelivery
from app.providers.database import AsyncSessionLocal

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_outbound_text_policy_registry():
    """缓存按平台来源登记的出站文本策略。"""
    from app.adapters.weixin_openclaw.outbound import WEIXIN_OPENCLAW_OUTBOUND_TEXT_POLICY

    return build_outbound_text_policy_registry(
        ("weixin-openclaw", WEIXIN_OPENCLAW_OUTBOUND_TEXT_POLICY),
    )


def normalize_outbox_event(event: dict[str, Any]) -> dict[str, Any]:
    """将事件转换为适合 JSON 保存的独立数据。"""
    return json.loads(json.dumps(event, ensure_ascii=False, default=str))


def _has_proactive_reply_tool_history(event: dict[str, Any]) -> bool:
    """判断主动回复历史是否包含助手工具调用。"""
    history = event.get("history")
    if not isinstance(history, list):
        return False
    return any(item.get("role") == "assistant" and isinstance(item.get("tool_calls"), list) and any(isinstance(tool_call, dict) for tool_call in item["tool_calls"]) for item in history if isinstance(item, dict))


def _has_deliverable_reply_payload(event: dict[str, Any]) -> bool:
    """判断回复是否含可发送正文或文件。"""
    content = event.get("content")
    if isinstance(content, str):
        if content.strip():
            return True
    elif content:
        return True
    return isinstance(event.get("files"), list) and bool(event["files"])


def _get_session_event_delivery(event: dict[str, Any]) -> MessagePlatformOutboxDelivery:
    """按回复活动或主消息选择投递类别。"""
    if event.get("type") == "reply_activity":
        return MessagePlatformOutboxDelivery.AUXILIARY
    return MessagePlatformOutboxDelivery.PRIMARY


async def _get_message_platform_language(uid: str, session_id: str, source: str) -> str:
    """读取会话绑定平台语言并应用默认语言。"""
    async with AsyncSessionLocal() as db:
        platform = await message_platform_crud.get_platform_for_session(
            db,
            uid=uid,
            session_id=session_id,
            source=source,
        )
    return str(getattr(platform, "language", None) or DEFAULT_LOCALE)


def _resolve_event_identity(event: dict[str, Any]) -> dict[str, Any]:
    """按事件、后台任务或定时触发信息确定通知身份。"""
    event_type = str(event.get("type") or "")
    event_source = str(event.get("source") or "")
    if event.get("event_id") is not None:
        return {"event_id": event["event_id"], "type": event_type}
    if event_source == "background_task" and event.get("background_task_id") is not None:
        return {
            "background_task_id": event["background_task_id"],
            "type": event_type,
        }
    if event_source == "scheduled_task" and event.get("trigger_message_id") is not None:
        return {
            "trigger_message_id": event["trigger_message_id"],
            "type": event_type,
        }
    return {"event": event}


def build_outbox_dedupe_key(uid: str, session_id: str, source: str, event: dict[str, Any]) -> str:
    """由用户、会话、来源和事件身份生成重复投递识别键。"""
    payload = json.dumps(
        {
            "uid": uid,
            "session_id": session_id,
            "source": source,
            "identity": _resolve_event_identity(event),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


async def _send_session_event_for_session(uid: str, session_id: str, event: dict[str, Any], session: Any) -> None:
    """整理正文与工具展示后按来源写入 Web 事件或平台发件箱。"""
    source = "http"
    if session is not None and session.source:
        source = session.source
    is_web_source = is_web_session_source(source)
    normalized_event = normalize_outbox_event(event)
    stream_requested = normalized_event.pop("_stream_requested", False) is True
    is_proactive_reply_event = normalized_event.get("type") in {"proactive_reply", "proactive_reply_error"}
    if is_proactive_reply_event and not is_web_source and not _has_deliverable_reply_payload(normalized_event):
        return
    if normalized_event.get("type") == "proactive_reply" and not is_web_source and stream_requested:
        normalized_event.pop("history", None)
    if normalized_event.get("type") == "proactive_reply" and not is_web_source and not stream_requested and session is not None and session.show_tool_calls and _has_proactive_reply_tool_history(normalized_event):
        language = await _get_message_platform_language(uid, session_id, source)
        normalized_event = combine_proactive_reply_tool_output(normalized_event, language=language)
    policy = get_outbound_text_policy_registry().get(source)
    if policy is not None and normalized_event.get("type") != "response_retracted":
        normalized_event = await process_outbound_text_event(uid, session_id, source, normalized_event, policy)
    if is_proactive_reply_event and not is_web_source and not _has_deliverable_reply_payload(normalized_event):
        return
    dedupe_key = build_outbox_dedupe_key(uid, session_id, source, normalized_event)
    delivery = _get_session_event_delivery(normalized_event)
    try:
        if is_web_source:
            created = await session_notifier.notify(
                uid,
                session_id,
                normalized_event,
                dedupe_key=dedupe_key,
            )
        if not is_web_source:
            async with AsyncSessionLocal() as db:
                outbox_item, created = await message_platform_outbox_crud.enqueue(
                    db,
                    dedupe_key=dedupe_key,
                    uid=uid,
                    session_id=session_id,
                    source=source,
                    event=normalized_event,
                    delivery=delivery,
                )
    except Exception:
        if delivery != MessagePlatformOutboxDelivery.AUXILIARY:
            raise
        logger.bind(uid=uid, session_id=session_id, event_type=normalized_event.get("type"), session_source=source).exception("Auxiliary session event notification failed and was ignored")
        return

    if is_web_source:
        logger.bind(
            uid=uid,
            session_id=session_id,
            event_type=event.get("type"),
            session_source=source,
            session_event_created=created,
        ).debug("WebSocket session event notified")
        return
    logger.bind(
        uid=uid,
        session_id=session_id,
        event_type=event.get("type"),
        session_source=source,
        outbox_id=outbox_item.id,
        outbox_created=created,
    ).info(t("LOG_MESSAGE_PLATFORM_SESSION_EVENT_QUEUED"))


async def send_session_event(uid: str, session_id: str, event: dict[str, Any]) -> None:
    """读取会话并提交对应来源的事件通知。"""
    async with AsyncSessionLocal() as db:
        session = await session_crud.get_by_session_id(db, session_id)
    await _send_session_event_for_session(uid, session_id, event, session)


async def get_session_activity_delivery_lock(uid: str, session_id: str) -> AsyncFileLock:
    """创建按用户会话区分的跨进程活动投递文件锁。"""
    await asyncio.to_thread(TEMP_DIR.mkdir, parents=True, exist_ok=True)
    payload = json.dumps([uid, session_id], ensure_ascii=False, separators=(",", ":"))
    lock_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return AsyncFileLock(
        TEMP_DIR / f"session_activity_{lock_hash}.lock",
        run_in_executor=False,
    )


async def send_session_completion_once(uid: str, session_id: str, source: str, *, db: AsyncSession) -> None:
    """在同一平台用户的交互工作结束后限时发送完成提示，并持锁至事务结束。"""
    if is_web_session_source(source):
        return

    from app.core.message_platforms.manager import MessagePlatformPollingManager

    try:
        async with asyncio.timeout(MESSAGE_PLATFORM_COMPLETION_TIMEOUT_SECONDS):
            session = await session_crud.get_by_session_id(db, session_id)
            if session is None:
                return
            if (
                session.message_platform_id is not None
                and session.message_platform_user_id
                and await session_crud.has_active_interactive_work_for_platform_user(
                    db,
                    uid=uid,
                    source=source,
                    message_platform_id=session.message_platform_id,
                    message_platform_user_id=session.message_platform_user_id,
                )
            ):
                return

            lock = await get_session_activity_delivery_lock(uid, session_id)
            await lock.acquire()

            def _release_lock_after_transaction_end(session: Any, transaction: Any) -> None:
                """在最外层事务结束时安排释放活动投递锁并移除监听。"""
                if transaction.parent is not None:
                    return
                loop = asyncio.get_running_loop()
                loop.create_task(lock.release())
                loop.call_soon(event.remove, session, "after_transaction_end", _release_lock_after_transaction_end)

            event.listen(db.sync_session, "after_transaction_end", _release_lock_after_transaction_end)
            await MessagePlatformPollingManager().send_session_event(
                uid,
                session_id,
                source,
                {
                    "type": "reply_activity",
                    "phase": ReplyPhase.COMPLETED.value,
                },
            )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.bind(uid=uid, session_id=session_id, session_source=source).exception("Session completion notification failed and was ignored")


async def send_session_stream_event(uid: str, session_id: str, event: dict[str, Any]) -> None:
    """将平台流中的工具开始与回复撤回事件转交会话通知。"""
    if event.get("type") not in {"tool_start", "response_retracted"}:
        return

    async with AsyncSessionLocal() as db:
        session = await session_crud.get_by_session_id(db, session_id)
    source = session.source if session and session.source else "http"
    if session is None or is_web_session_source(source):
        return

    work_id = event.get("work_id")
    event_sequence_no = event.get("event_sequence_no")
    if work_id is None or event_sequence_no is None:
        return

    response_id = event.get("response_id")
    if event.get("type") == "response_retracted" and (not isinstance(response_id, str) or not response_id.strip()):
        return

    if event.get("type") == "response_retracted":
        await _send_session_event_for_session(
            uid,
            session_id,
            {**event, "event_id": f"stream_response_retracted:{work_id}:{event_sequence_no}"},
            session,
        )
        return

    if not session.show_tool_calls:
        return

    tool_names = event.get("tool_names")
    if not isinstance(tool_names, list):
        tool_names = [event.get("name")]
    tool_names = [name.strip() for name in tool_names if isinstance(name, str) and name.strip()]
    if not tool_names:
        return
    language = await _get_message_platform_language(uid, session_id, source)
    tool_lines = [message_platform_t(MSG_MESSAGE_PLATFORM_TOOL_USED, language=language, name=name) for name in tool_names]

    content = event.get("content")
    parts = [content.strip()] if isinstance(content, str) and content.strip() else []
    parts.extend(tool_lines)
    # Weixin Markdown requires blank lines between paragraphs for visible line breaks.
    await _send_session_event_for_session(
        uid,
        session_id,
        {
            "event_id": f"stream_tool_call:{work_id}:{event_sequence_no}",
            "type": "proactive_reply",
            "source": "stream_tool_call",
            "session_id": session_id,
            "work_id": work_id,
            "content": "\n\n".join(parts),
        },
        session,
    )
