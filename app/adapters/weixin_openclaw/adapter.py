"""
将微信 OpenClaw 的登录、消息轮询和回复事件接入公共对话流程。
维护协议上下文与输入状态续期，将用户消息提交回复队列，并按平台限制交付文本和文件。
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable, MutableSet, Sequence
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.base import BaseChatAdapter
from app.adapters.weixin_openclaw.client import WeixinOpenClawClient
from app.adapters.weixin_openclaw.config import WeixinOpenClawConfig
from app.adapters.weixin_openclaw.constants import (
    TEXT_ITEM_TYPE,
    WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT,
)
from app.adapters.weixin_openclaw.media import WeixinOpenClawMediaMixin
from app.adapters.weixin_openclaw.message import (
    build_session_id,
    convert_inbound_message,
    extract_context_token,
    extract_messages,
    extract_sender_id,
    parse_session_user_id,
    text_item,
    update_sync_buf,
)
from app.adapters.weixin_openclaw.outbound import build_weixin_openclaw_concise_output_system_prompt
from app.adapters.weixin_openclaw.response import convert_send_receipt, extract_event_reply
from app.adapters.weixin_openclaw.schemas import WeixinOpenClawChatResult, WeixinOpenClawMessage
from app.core.confirmation import message_has_quote
from app.core.constants import (
    ERR_MESSAGE_PLATFORM_NOT_FOUND,
    ERR_MESSAGE_PLATFORM_QRCODE_EXPIRED,
    ERR_MESSAGE_PLATFORM_QRCODE_RESPONSE_INVALID,
    ERR_SESSION_ID_REQUIRED,
    ERR_SESSION_NO_PERMISSION,
    ERR_WEIXIN_OPENCLAW_GET_UPDATES_FAILED,
    ERR_WEIXIN_OPENCLAW_SESSION_UNINITIALIZED,
)
from app.core.crud.message_platform.platform import message_platform_crud
from app.core.crud.session.session import session_crud
from app.core.dispatchers.dispatcher import ChatDispatcher
from app.core.exceptions import BaseBusinessException
from app.core.i18n import t
from app.core.log import get_logger
from app.core.message_platforms.base import UnsupportedMessagePlatformEvent
from app.core.message_platforms.message_flow import submit_message_platform_input
from app.core.message_platforms.outbound_text import split_outbound_text_by_newline
from app.core.profile.selection import resolve_profile_for_session
from app.core.utils.context_messages import message_token_text
from app.core.utils.reply_activity import ReplyPhase
from app.core.utils.session import generate_session_title_for_selected_profile
from app.models.message import InternalMessage, MessageRole
from app.models.message_platform import MessagePlatformSessionSettings, MessagePlatformStatus, MessagePlatformType
from app.schemas.message_platform import MessagePlatformMessage, MessagePlatformSendReceiptHandler

logger = get_logger(__name__)

_TYPING_REFRESH_INTERVAL_SECONDS = 10.0
_TYPING_REFRESH_TIMEOUT_SECONDS = 3.0


def _get_outbound_text_metrics(text: str) -> tuple[int, int]:
    # 统计出站文本的字符数和 UTF-8 字节数。
    return len(text), len(text.encode("utf-8"))


def _extract_outbound_text(item_list: list[dict[str, Any]]) -> str | None:
    """从实际出站消息项提取文本正文并按顺序合并。"""
    texts: list[str] = []
    for item in item_list:
        if item.get("type") != TEXT_ITEM_TYPE:
            continue
        text_item = item.get("text_item")
        if not isinstance(text_item, dict):
            continue
        text = text_item.get("text")
        if not isinstance(text, str):
            continue
        texts.append(text)
    if not texts:
        return None
    return "\n".join(texts)


class WeixinOpenClawAdapter(WeixinOpenClawMediaMixin, BaseChatAdapter):
    def __init__(self, config: WeixinOpenClawConfig) -> None:
        # 保存平台配置，创建协议客户端并初始化消息同步、上下文及输入状态管理资源。
        self.config = config
        self.client = WeixinOpenClawClient(config)
        self.sync_buf = config.sync_buf.strip()
        self.context_tokens: dict[str, str] = {}
        self._typing_tasks: dict[str, asyncio.Task[None]] = {}
        self._typing_locks: dict[str, asyncio.Lock] = {}

    async def close(self) -> None:
        # 取消输入状态续期任务并关闭协议客户端。
        typing_tasks = tuple(self._typing_tasks.values())
        for task in typing_tasks:
            task.cancel()
        if typing_tasks:
            await asyncio.gather(*typing_tasks, return_exceptions=True)
        self._typing_tasks.clear()
        self._typing_locks.clear()
        await self.client.close()

    async def request_json(
        self,
        method: str,
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        token_required: bool = True,
        timeout_ms: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        # 将协议请求参数转交客户端执行并返回解析结果。
        return await self.client.request_json(
            method,
            endpoint,
            params=params,
            payload=payload,
            token_required=token_required,
            timeout_ms=timeout_ms,
            headers=headers,
        )

    async def start_login_session(self) -> dict[str, Any]:
        # 申请登录二维码，校验返回字段并构建登录会话信息。
        data = await self.request_json(
            "GET",
            "ilink/bot/get_bot_qrcode",
            params={"bot_type": self.config.bot_type},
            token_required=False,
            timeout_ms=15_000,
        )
        qrcode = str(data.get("qrcode", "")).strip()
        qrcode_img_content = str(data.get("qrcode_img_content", "")).strip()
        if not qrcode or not qrcode_img_content:
            raise BaseBusinessException(message=ERR_MESSAGE_PLATFORM_QRCODE_RESPONSE_INVALID)
        return {
            "qrcode": qrcode,
            "qrcode_img_content": qrcode_img_content,
            "started_at": time.time(),
            "qrcode_status": "wait",
        }

    async def _send_typing(self, user_id: str, status: int) -> None:
        # 按用户上下文申请输入状态凭证并发送指定输入状态。
        context_token = self.context_tokens.get(user_id, "")
        if not context_token:
            return
        config = await self.request_json(
            "POST",
            "ilink/bot/getconfig",
            payload={
                "ilink_user_id": user_id,
                "context_token": context_token,
                "base_info": {"channel_version": self.config.channel_version},
            },
            token_required=True,
        )
        typing_ticket = str(config.get("typing_ticket") or "").strip()
        if not typing_ticket:
            return
        await self.request_json(
            "POST",
            "ilink/bot/sendtyping",
            payload={
                "ilink_user_id": user_id,
                "typing_ticket": typing_ticket,
                "status": status,
                "base_info": {"channel_version": self.config.channel_version},
            },
            token_required=True,
        )

    async def _cancel_typing_task(self, user_id: str) -> None:
        # 移除并取消指定用户的输入状态续期任务。
        task = self._typing_tasks.pop(user_id, None)
        if task is None:
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def cancel_typing(self, user_id: str) -> None:
        # 在用户级锁内停止输入状态续期。
        if not user_id:
            return
        lock = self._typing_locks.setdefault(user_id, asyncio.Lock())
        async with lock:
            await self._cancel_typing_task(user_id)

    async def _renew_typing(self, user_id: str) -> None:
        # 周期刷新指定用户的输入状态，并记录单次刷新异常。
        while True:
            await asyncio.sleep(_TYPING_REFRESH_INTERVAL_SECONDS)
            try:
                async with asyncio.timeout(_TYPING_REFRESH_TIMEOUT_SECONDS):
                    lock = self._typing_locks.setdefault(user_id, asyncio.Lock())
                    async with lock:
                        await self._send_typing(user_id, 1)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.bind(user_id=user_id).exception("Weixin OpenClaw typing renewal failed")

    async def _send_typing_activity(self, user_id: str, status: int) -> None:
        # 根据开始或结束状态协调续期任务及单次输入状态通知。
        if not user_id or (status == 1 and not self.context_tokens.get(user_id, "")):
            return
        if status == 2:
            await self._cancel_typing_task(user_id)
            lock = self._typing_locks.setdefault(user_id, asyncio.Lock())
            async with lock:
                async with asyncio.timeout(_TYPING_REFRESH_TIMEOUT_SECONDS):
                    await self._send_typing(user_id, 2)
            return
        lock = self._typing_locks.setdefault(user_id, asyncio.Lock())
        async with lock:
            task = self._typing_tasks.get(user_id)
            if task is None or task.done():
                self._typing_tasks[user_id] = asyncio.create_task(self._renew_typing(user_id))
            async with asyncio.timeout(_TYPING_REFRESH_TIMEOUT_SECONDS):
                await self._send_typing(user_id, 1)

    async def poll_qrcode_status(self, qrcode: str) -> dict[str, Any]:
        # 查询二维码登录状态并提取账号、凭证与服务地址。
        data = await self.request_json(
            "GET",
            "ilink/bot/get_qrcode_status",
            params={"qrcode": qrcode},
            token_required=False,
            timeout_ms=self.config.long_poll_timeout_ms,
            headers={"iLink-App-ClientVersion": "1"},
        )
        status = str(data.get("status", "wait")).strip()
        token = str(data.get("bot_token") or data.get("token") or "").strip()
        account_id = str(data.get("ilink_bot_id") or data.get("account_id") or data.get("user_id") or "").strip()
        base_url = str(data.get("baseurl") or data.get("base_url") or "").strip()
        user_id = str(data.get("ilink_user_id") or "").strip()
        return {
            "qrcode_status": status,
            "token": token,
            "account_id": account_id,
            "base_url": base_url,
            "user_id": user_id,
        }

    async def send_session_event(
        self,
        uid: str,
        session_id: str,
        event: dict[str, Any],
        *,
        message_platform_user_id: str | None = None,
        on_send_receipt: MessagePlatformSendReceiptHandler | None = None,
    ) -> bool:
        # 将回复活动映射为输入状态，将主动回复事件交付为微信文本和文件；不支持的事件向上报告。
        user_id = message_platform_user_id
        if user_id is None:
            user_id = parse_session_user_id(session_id)
        user_id = user_id.strip()
        event_type = str(event.get("type") or "").strip()
        phase = str(event.get("phase") or "").strip()
        status = 2
        if event_type == "reply_activity" and phase == ReplyPhase.THINKING.value:
            status = 1
        if event_type == "reply_activity" and phase in {
            ReplyPhase.THINKING.value,
            ReplyPhase.COMPLETED.value,
        }:
            await self._send_typing_activity(user_id, status)
            return True
        if event_type not in {"proactive_reply", "proactive_reply_error"}:
            logger.bind(uid=uid, session_id=session_id, event_type=event_type).debug(t("LOG_WEIXIN_OPENCLAW_SESSION_EVENT_IGNORED"))
            raise UnsupportedMessagePlatformEvent(event_type)

        if not user_id:
            logger.bind(uid=uid, session_id=session_id, event_type=event_type).warning(t("LOG_WEIXIN_OPENCLAW_SESSION_EVENT_USER_MISSING"))
            return False

        text, files = extract_event_reply(event)
        has_visible_text = bool(text.strip())
        if not has_visible_text and not files:
            logger.bind(uid=uid, session_id=session_id, event_type=event_type).warning(t("LOG_WEIXIN_OPENCLAW_SESSION_EVENT_EMPTY"))
            return True

        any_sent = False
        text_parts = None
        if has_visible_text:
            text_parts = split_outbound_text_by_newline(
                text,
                utf8_byte_limit=WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT,
            )
        if has_visible_text and text_parts is not None:
            any_sent = await self.reply_text_parts(user_id, text_parts, on_send_receipt=on_send_receipt)
        if has_visible_text and text_parts is None:
            any_sent = await self.reply_text(user_id, text, on_send_receipt=on_send_receipt)
        for file_item in files:
            any_sent = await self.reply_file_item(user_id, file_item, on_send_receipt=on_send_receipt) or any_sent

        if any_sent:
            logger.bind(uid=uid, session_id=session_id, event_type=event_type, file_count=len(files)).info(t("LOG_WEIXIN_OPENCLAW_SESSION_EVENT_SENT"))
            return True
        logger.bind(uid=uid, session_id=session_id, event_type=event_type, file_count=len(files)).warning(t("LOG_WEIXIN_OPENCLAW_SESSION_EVENT_SEND_FAILED"))
        return False

    async def chat(
        self,
        db: AsyncSession,
        message: str | list[dict[str, Any]],
        uid: str,
        session_id: str,
        attachments: list[str] | None = None,
        active_tasks: MutableSet[asyncio.Task] | None = None,
        has_quote: bool = False,
        message_platform_id: int | None = None,
        stream_requested: bool = False,
        message_platform_user_id: str | None = None,
        platform_messages: Sequence[MessagePlatformMessage] | None = None,
    ) -> WeixinOpenClawChatResult:
        # 校验平台和会话归属，应用绑定配置并将微信用户消息提交公共回复队列。
        if not session_id:
            raise BaseBusinessException(message=ERR_SESSION_ID_REQUIRED)
        platform = None
        session = None
        platform_user_id = ""
        if message_platform_id is not None:
            platform = await message_platform_crud.get(db, message_platform_id)
            if platform is None or platform.uid != uid:
                raise BaseBusinessException(message=ERR_MESSAGE_PLATFORM_NOT_FOUND)

            session = await session_crud.get_by_session_id(db, session_id)
            if session is not None and (session.uid != uid or session.source != "weixin-openclaw"):
                raise BaseBusinessException(message=ERR_SESSION_NO_PERMISSION)

            platform_user_id = (message_platform_user_id or "").strip() or (session.message_platform_user_id.strip() if session is not None and session.message_platform_user_id else "") or parse_session_user_id(session_id)
            if not platform_user_id:
                raise BaseBusinessException(message=ERR_WEIXIN_OPENCLAW_SESSION_UNINITIALIZED)

            if session is not None:
                existing_platform_id = session.message_platform_id
                existing_platform_user_id = session.message_platform_user_id
                if not ((existing_platform_id is None and existing_platform_user_id is None) or (existing_platform_id == message_platform_id and existing_platform_user_id == platform_user_id)):
                    raise BaseBusinessException(message=ERR_SESSION_NO_PERMISSION)

        profile = await resolve_profile_for_session(
            db,
            uid=uid,
            session_id=session_id,
            message_platform_id=message_platform_id,
        )
        await ChatDispatcher.validate_initial_message_before_save(
            db,
            message,
            uid,
            session_id,
            profile,
            attachments,
            additional_system_prompt=build_weixin_openclaw_concise_output_system_prompt(),
        )
        profile_id = getattr(profile, "id", None)
        if message_platform_id is not None and isinstance(profile_id, int) and not isinstance(profile_id, bool) and profile_id > 0:
            platform_config = getattr(platform, "config", None)
            settings: dict[str, Any] = {}
            is_new_session = session is None
            if isinstance(platform_config, dict) and "session_settings" in platform_config:
                validated_settings = MessagePlatformSessionSettings.model_validate(platform_config["session_settings"])
                if is_new_session:
                    settings = validated_settings.model_dump(exclude_unset=True)
            if is_new_session and isinstance(platform_config, dict) and "stream_llm_request" in platform_config:
                settings["stream_llm_request"] = bool(platform_config["stream_llm_request"])
            elif session is not None and session.stream_llm_request is None:
                settings["stream_llm_request"] = bool((platform.config or {}).get("stream_llm_request", False))
            session = await session_crud.upsert_profile(
                db,
                session_id=session_id,
                uid=uid,
                profile_id=profile_id,
                source="weixin-openclaw",
                stream_requested=stream_requested,
            )
            if not await session_crud.bind_message_platform(
                db,
                session_id=session_id,
                uid=uid,
                message_platform_id=message_platform_id,
                message_platform_user_id=platform_user_id,
                source="weixin-openclaw",
            ):
                raise BaseBusinessException(message=ERR_SESSION_NO_PERMISSION)
            if settings and session is not None and session.uid == uid and session.source == "weixin-openclaw":
                await session_crud.update(db, db_obj=session, obj_in=settings, commit=False)
        await submit_message_platform_input(
            db,
            uid=uid,
            session_id=session_id,
            profile=profile,
            message=message,
            attachments=attachments,
            source="weixin-openclaw",
            platform_id=message_platform_id,
            platform_messages=platform_messages,
            has_quote=has_quote,
            additional_system_prompt=build_weixin_openclaw_concise_output_system_prompt(),
            stream_requested=stream_requested,
        )
        return WeixinOpenClawChatResult()

    async def poll_messages_once(self) -> list[WeixinOpenClawMessage]:
        # 使用同步游标长轮询新消息，更新游标并转换有效消息。
        data = await self.request_json(
            "POST",
            "ilink/bot/getupdates",
            payload={
                "base_info": {"channel_version": self.config.channel_version},
                "get_updates_buf": self.sync_buf,
            },
            token_required=True,
            timeout_ms=self.config.long_poll_timeout_ms,
        )
        ret = data.get("ret")
        errcode = data.get("errcode", 0)
        if ret not in (None, 0) or int(errcode or 0) != 0:
            raise RuntimeError(
                t(
                    ERR_WEIXIN_OPENCLAW_GET_UPDATES_FAILED,
                    ret=ret,
                    errcode=errcode,
                    errmsg=data.get("errmsg", ""),
                )
            )
        next_sync_buf = update_sync_buf(data)
        if next_sync_buf:
            self.sync_buf = next_sync_buf

        messages: list[WeixinOpenClawMessage] = []
        for item in extract_messages(data):
            converted = await self.convert_message(item)
            if converted is not None:
                messages.append(converted)
        return messages

    async def reply_text(
        self,
        user_id: str,
        text: str,
        *,
        context_token: str = "",
        on_send_receipt: MessagePlatformSendReceiptHandler | None = None,
    ) -> bool:
        # 检查文本字节上限后构造并发送文本消息项。
        character_count, utf8_bytes = _get_outbound_text_metrics(text)
        if utf8_bytes > WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT:
            logger.bind(
                user_id=user_id,
                character_count=character_count,
                utf8_bytes=utf8_bytes,
                utf8_byte_limit=WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT,
            ).warning(
                t(
                    "LOG_WEIXIN_OPENCLAW_OUTBOUND_TEXT_REJECTED",
                    character_count=character_count,
                    utf8_bytes=utf8_bytes,
                    utf8_byte_limit=WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT,
                )
            )
            return False
        return await self.reply_items(
            user_id,
            [text_item(text)],
            context_token=context_token,
            on_send_receipt=on_send_receipt,
        )

    async def reply_text_parts(
        self,
        user_id: str,
        text_parts: tuple[str, str],
        *,
        context_token: str = "",
        on_send_receipt: MessagePlatformSendReceiptHandler | None = None,
    ) -> bool:
        # 按平台字节限制校验两段文本并依次发送。
        if not isinstance(text_parts, tuple) or len(text_parts) != 2:
            return False
        if any(not isinstance(text, str) or not text or len(text.encode("utf-8")) > WEIXIN_OPENCLAW_OUTBOUND_TEXT_UTF8_BYTE_LIMIT for text in text_parts):
            return False
        for text in text_parts:
            if not await self.reply_items(
                user_id,
                [text_item(text)],
                context_token=context_token,
                on_send_receipt=on_send_receipt,
            ):
                return False
        return True

    async def reply_items(
        self,
        user_id: str,
        item_list: list[dict[str, Any]],
        *,
        context_token: str = "",
        on_send_receipt: MessagePlatformSendReceiptHandler | None = None,
        sent_message: InternalMessage | None = None,
    ) -> bool:
        # 使用用户上下文发送消息项，并为消息快照生成通用发送回执。
        token = context_token or self.context_tokens.get(user_id, "")
        if not token:
            logger.bind(user_id=user_id).warning(t("LOG_WEIXIN_OPENCLAW_CONTEXT_TOKEN_MISSING"))
            return False
        if not item_list:
            logger.bind(user_id=user_id).warning(t("LOG_WEIXIN_OPENCLAW_EMPTY_ITEM_LIST_IGNORED"))
            return False
        response = await self.request_json(
            "POST",
            "ilink/bot/sendmessage",
            payload={
                "base_info": {"channel_version": self.config.channel_version},
                "msg": {
                    "from_user_id": self.config.account_id,
                    "to_user_id": user_id,
                    "client_id": uuid.uuid4().hex,
                    "message_type": 2,
                    "message_state": 2,
                    "context_token": token,
                    "item_list": item_list,
                },
            },
            token_required=True,
        )
        if any(response.get(key) not in (None, "", 0, "0") for key in ("ret", "errcode")):
            return False
        text = _extract_outbound_text(item_list)
        if sent_message is None and text is not None:
            sent_message = InternalMessage(role=MessageRole.ASSISTANT, content=text)
        if on_send_receipt is not None and sent_message is not None:
            await on_send_receipt(
                convert_send_receipt(
                    response,
                    user_id=user_id,
                    message=sent_message,
                    account_id=self.config.account_id,
                )
            )
        return True

    async def handle_message(
        self,
        db: AsyncSession,
        message: WeixinOpenClawMessage,
        *,
        uid: str | None = None,
        active_tasks: MutableSet[asyncio.Task] | None = None,
        runtime_validator: Callable[[], Awaitable[bool]] | None = None,
        message_platform_id: int | None = None,
        stream_requested: bool = False,
    ) -> bool:
        # 复核运行条件与平台归属，选择用户会话并分发消息，处理直接回复或补充会话标题。
        resolved_uid = uid or message.user_id
        if runtime_validator is not None and not await runtime_validator():
            logger.bind(uid=resolved_uid, session_id=message.session_id).warning(t("LOG_WEIXIN_OPENCLAW_RUNTIME_INVALID_BEFORE_DISPATCH"))
            return False

        if message_platform_id is not None:
            platform = await message_platform_crud.get_for_update(db, platform_id=message_platform_id, uid=resolved_uid)
            if (
                platform is None
                or not platform.is_enabled
                or platform.status not in {MessagePlatformStatus.CONNECTED, MessagePlatformStatus.ERROR}
                or (platform.status == MessagePlatformStatus.ERROR and platform.last_error == ERR_MESSAGE_PLATFORM_QRCODE_EXPIRED)
                or platform.platform_type != MessagePlatformType.WEIXIN_OPENCLAW
            ):
                raise BaseBusinessException(message=ERR_MESSAGE_PLATFORM_NOT_FOUND)

            latest_session = await session_crud.get_latest_for_message_platform(
                db,
                uid=resolved_uid,
                message_platform_id=message_platform_id,
                message_platform_user_id=message.user_id,
                source="weixin-openclaw",
            )
            selected_session_id = latest_session.session_id if latest_session is not None else None
            if selected_session_id is None:
                legacy_session_id = build_session_id(message.user_id)
                legacy_session = await session_crud.get_by_session_id(db, legacy_session_id)
                if legacy_session is not None and legacy_session.uid == resolved_uid and legacy_session.source == "weixin-openclaw" and (legacy_session.message_platform_user_id is None or legacy_session.message_platform_user_id == message.user_id):
                    legacy_platforms = await message_platform_crud.get_platforms_for_sessions(
                        db,
                        sessions=[legacy_session],
                        require_available=False,
                    )
                    legacy_platform = legacy_platforms.get(legacy_session_id)
                    if legacy_platform is not None and legacy_platform.id == message_platform_id:
                        selected_session_id = legacy_session_id
            message.session_id = selected_session_id or f"weixin-openclaw:{uuid.uuid4().hex}"

        dispatch_text = message.text
        platform_messages = message.platform_messages
        chat_kwargs: dict[str, Any] = {
            "db": db,
            "message": dispatch_text,
            "uid": resolved_uid,
            "session_id": message.session_id,
            "attachments": message.attachments or None,
            "active_tasks": active_tasks,
            "has_quote": message_has_quote(getattr(message, "raw", None)) or any(platform_message.references for platform_message in platform_messages),
            "message_platform_id": message_platform_id,
            "stream_requested": stream_requested,
        }
        if platform_messages:
            chat_kwargs["platform_messages"] = platform_messages
        if message_platform_id is not None:
            chat_kwargs["message_platform_user_id"] = message.user_id
        result = await self.chat(**chat_kwargs)
        if result.text or result.files:
            sent = False
            if result.text:
                sent = await self.reply_text(message.user_id, result.text, context_token=message.context_token)
            for file_item in result.files:
                sent = await self.reply_file_item(message.user_id, file_item, context_token=message.context_token) or sent
            return sent

        if runtime_validator is not None and not await runtime_validator():
            logger.bind(uid=resolved_uid, session_id=message.session_id).warning(t("LOG_WEIXIN_OPENCLAW_RUNTIME_INVALID_BEFORE_REPLY"))
            return False

        await generate_session_title_for_selected_profile(
            db=db,
            uid=resolved_uid,
            session_id=message.session_id,
            first_message=(dispatch_text if isinstance(dispatch_text, str) else message_token_text(InternalMessage(role=MessageRole.USER, content=dispatch_text))),
            message_platform_id=message_platform_id,
        )
        return True

    async def convert_message(self, message: dict[str, Any]) -> WeixinOpenClawMessage | None:
        # 提取发送者、上下文和附件，构造可进入对话流程的微信消息。
        user_id = extract_sender_id(message)
        context_token = extract_context_token(message)
        if context_token and user_id:
            self.context_tokens[user_id] = context_token

        return await convert_inbound_message(self, message)
