import asyncio
from contextlib import asynccontextmanager
from typing import Any

from aiohttp import SocketTimeoutError

from app.adapters.weixin_openclaw import DEFAULT_BASE_URL, DEFAULT_BOT_TYPE, DEFAULT_CHANNEL_VERSION, WeixinOpenClawAdapter, WeixinOpenClawConfig, WeixinOpenClawMessage, normalize_weixin_openclaw_config
from app.adapters.weixin_openclaw.message import merge_message_pair, parse_session_user_id
from app.core.confirmation import is_confirmation_candidate, message_has_quote
from app.core.constants import DEFAULT_MESSAGE_PLATFORM_MERGE_WAIT_MS, ERR_MESSAGE_PLATFORM_QRCODE_EXPIRED, MESSAGE_PLATFORM_MERGE_MAX_WAIT_MS, MESSAGE_PLATFORM_RECONNECT_INTERVAL_SECONDS
from app.core.crud.message_platform.platform import message_platform_crud
from app.core.crud.session.session import session_crud
from app.core.i18n import t
from app.core.log import get_logger
from app.core.message_platforms.base import MessagePlatformHandler
from app.core.message_platforms.inbound_collector import InboundMessageCollector
from app.core.utils.reply_activity import ReplyPhase
from app.models.message_platform import MessagePlatform, MessagePlatformStatus, MessagePlatformType
from app.providers.database import AsyncSessionLocal

logger = get_logger(__name__)


class WeixinOpenClawPlatformHandler(MessagePlatformHandler):
    platform_type = MessagePlatformType.WEIXIN_OPENCLAW
    sources = frozenset({"weixin-openclaw"})

    def __init__(self) -> None:
        self._activity_adapters: dict[int, tuple[tuple, WeixinOpenClawAdapter]] = {}
        self._activity_sessions: dict[tuple[str, str], tuple[int, str]] = {}
        self._activity_lock = asyncio.Lock()

    async def run(self, platform_id: int) -> None:
        adapter: WeixinOpenClawAdapter | None = None
        adapter_signature: tuple | None = None
        collector: InboundMessageCollector[tuple[str, str], WeixinOpenClawMessage] | None = None
        use_stream_dispatch = False
        try:
            while True:
                is_reconnecting = False
                previous_sync_buf = ""
                try:
                    async with AsyncSessionLocal() as db:
                        platform = await self._get_platform_by_id(db, platform_id)
                    if not self.is_pollable(platform):
                        return
                    assert platform is not None
                    is_reconnecting = platform.status == MessagePlatformStatus.ERROR
                    use_stream_dispatch = self._resolve_use_stream_dispatch(platform)
                    previous_sync_buf = str((platform.state or {}).get("sync_buf") or "")
                    next_signature = self._adapter_signature(platform)
                    if adapter is None or adapter_signature != next_signature:
                        if collector is not None:
                            await collector.close()
                            collector = None
                        if adapter is not None:
                            await adapter.close()
                        adapter = self._build_adapter(platform)
                        adapter_signature = next_signature

                        async def dispatch_collected(message: WeixinOpenClawMessage) -> None:
                            await self._handle_message(
                                adapter,
                                message,
                                uid=adapter.config.owner_uid,
                                platform_id=platform_id,
                                adapter_signature=adapter_signature,
                                use_stream_dispatch=use_stream_dispatch,
                            )

                        collector = InboundMessageCollector(
                            quiet_period_seconds=DEFAULT_MESSAGE_PLATFORM_MERGE_WAIT_MS / 1000,
                            max_wait_seconds=MESSAGE_PLATFORM_MERGE_MAX_WAIT_MS / 1000,
                            merge=merge_message_pair,
                            dispatch=dispatch_collected,
                        )
                    else:
                        adapter.sync_buf = previous_sync_buf
                    messages = await adapter.poll_messages_once()
                    async with AsyncSessionLocal() as db:
                        platform = await message_platform_crud.get_for_update(db, platform_id=platform_id)
                        if not self.is_pollable(platform):
                            return
                        assert platform is not None
                        if self._adapter_signature(platform) != adapter_signature:
                            continue
                        use_stream_dispatch = self._resolve_use_stream_dispatch(platform)
                        if adapter.sync_buf != previous_sync_buf or platform.status == MessagePlatformStatus.ERROR or platform.last_error:
                            await message_platform_crud.update_runtime_state(db, platform=platform, state={"sync_buf": adapter.sync_buf}, status=MessagePlatformStatus.CONNECTED, last_error="")
                        config = normalize_weixin_openclaw_config(platform.config)
                        merge_wait_ms = config["message_merge_wait_ms"] if config["merge_single_poll_messages"] else 0
                    assert collector is not None
                    await collector.set_quiet_period(merge_wait_ms / 1000)
                    for message in messages:
                        collector_key = (message.user_id, message.session_id)
                        if is_confirmation_candidate(
                            message.text,
                            attachments=message.attachments,
                            has_quote=message_has_quote(message.raw),
                        ):
                            await collector.flush_and_wait(collector_key)
                            await self._handle_message(
                                adapter,
                                message,
                                uid=adapter.config.owner_uid,
                                platform_id=platform_id,
                                adapter_signature=adapter_signature,
                                use_stream_dispatch=use_stream_dispatch,
                            )
                        else:
                            await collector.add(collector_key, message)
                    if adapter.config.poll_interval_ms > 0:
                        await asyncio.sleep(adapter.config.poll_interval_ms / 1000)
                except asyncio.CancelledError:
                    raise
                except SocketTimeoutError:
                    if is_reconnecting:
                        await asyncio.sleep(MESSAGE_PLATFORM_RECONNECT_INTERVAL_SECONDS)
                    continue
                except Exception as exc:
                    logger.bind(platform_id=platform_id).exception("message platform polling failed")
                    await self._mark_error(platform_id, str(exc) or type(exc).__name__, adapter_signature=adapter_signature)
                    await asyncio.sleep(MESSAGE_PLATFORM_RECONNECT_INTERVAL_SECONDS)
        finally:
            await self._close_platform_activity(platform_id)
            if collector is not None:
                await collector.close()
            if adapter is not None:
                await adapter.close()

    async def _handle_message(
        self,
        adapter: WeixinOpenClawAdapter,
        message: WeixinOpenClawMessage,
        *,
        uid: str,
        platform_id: int,
        adapter_signature: tuple | None,
        use_stream_dispatch: bool,
    ) -> None:
        try:
            await self._save_context_token(platform_id, message, adapter_signature=adapter_signature)

            async def runtime_validator() -> bool:
                try:
                    return await self._is_current_adapter(platform_id, adapter_signature)
                except Exception as exc:
                    logger.bind(uid=uid, session_id=message.session_id, platform_id=platform_id).exception(t("LOG_WEIXIN_OPENCLAW_RUNTIME_VALIDATION_FAILED", error=str(exc)))
                    return False

            async with AsyncSessionLocal() as db:
                await self._dispatch_inbound_message(
                    db,
                    uid=uid,
                    session_id=message.session_id,
                    dispatch=lambda: adapter.handle_message(
                        db,
                        message,
                        uid=uid,
                        runtime_validator=runtime_validator,
                        message_platform_id=platform_id,
                        stream_requested=use_stream_dispatch,
                    ),
                    reply_error=lambda text: adapter.reply_text(
                        message.user_id,
                        text,
                        context_token=message.context_token,
                    ),
                )
        except Exception:
            logger.bind(uid=uid, session_id=message.session_id).exception("message platform message handling failed")

    def is_pollable(self, platform: MessagePlatform | None) -> bool:
        if platform is None or platform.id is None:
            return False
        if not platform.is_enabled:
            return False
        if platform.platform_type != self.platform_type:
            return False
        if platform.status not in (MessagePlatformStatus.CONNECTED, MessagePlatformStatus.ERROR):
            return False
        if platform.status == MessagePlatformStatus.ERROR and platform.last_error == ERR_MESSAGE_PLATFORM_QRCODE_EXPIRED:
            return False
        if not platform.uid:
            return False
        return bool(platform.get_config_secret("token"))

    @staticmethod
    def _build_adapter(platform: MessagePlatform) -> WeixinOpenClawAdapter:
        config = normalize_weixin_openclaw_config(platform.config)
        state = platform.state or {}
        return WeixinOpenClawAdapter(
            WeixinOpenClawConfig(
                token=platform.get_config_secret("token"),
                owner_uid=platform.uid,
                base_url=str(config.get("base_url") or DEFAULT_BASE_URL),
                cdn_base_url=str(config["cdn_base_url"]),
                bot_type=DEFAULT_BOT_TYPE,
                sync_buf=str(state.get("sync_buf") or ""),
                account_id=platform.account_id or "",
                channel_version=DEFAULT_CHANNEL_VERSION,
                api_timeout_ms=config["api_timeout_ms"],
                long_poll_timeout_ms=config["long_poll_timeout_ms"],
                poll_interval_ms=config["poll_interval_ms"],
                max_inbound_media_size_mb=config["max_inbound_media_size_mb"],
            )
        )

    @staticmethod
    def _adapter_signature(platform: MessagePlatform) -> tuple:
        config = normalize_weixin_openclaw_config(platform.config)
        return (
            platform.uid,
            platform.get_config_secret("token"),
            str(config.get("base_url") or DEFAULT_BASE_URL),
            str(config["cdn_base_url"]),
            platform.account_id or "",
            config["api_timeout_ms"],
            config["long_poll_timeout_ms"],
            config["poll_interval_ms"],
            config["max_inbound_media_size_mb"],
        )

    async def _close_platform_activity(self, platform_id: int) -> None:
        async with self._activity_lock:
            await self._close_platform_activity_locked(platform_id)

    async def _close_platform_activity_locked(self, platform_id: int) -> None:
        for scope, activity in tuple(self._activity_sessions.items()):
            if activity[0] == platform_id:
                self._activity_sessions.pop(scope, None)
        activity_entry = self._activity_adapters.pop(platform_id, None)
        if activity_entry is None:
            return
        await activity_entry[1].close()

    async def _mark_error(self, platform_id: int, error: str, *, adapter_signature: tuple | None = None) -> None:
        async with AsyncSessionLocal() as db:
            platform = await message_platform_crud.get_for_update(db, platform_id=platform_id)
            if not self.is_pollable(platform):
                return
            assert platform is not None
            if adapter_signature is not None and self._adapter_signature(platform) != adapter_signature:
                return
            await message_platform_crud.update_runtime_state(db, platform=platform, status=MessagePlatformStatus.ERROR, last_error=error[:1000])

    async def _is_current_adapter(self, platform_id: int, adapter_signature: tuple | None) -> bool:
        if adapter_signature is None:
            return False
        async with AsyncSessionLocal() as db:
            platform = await self._get_platform_by_id(db, platform_id)
            if not self.is_pollable(platform):
                return False
            try:
                assert platform is not None
                return self._adapter_signature(platform) == adapter_signature
            except Exception:
                return False

    @asynccontextmanager
    async def _build_session_adapter(self, uid: str, session_id: str, source: str, *, retain_for_activity: bool = False):
        async with AsyncSessionLocal() as db:
            platform = await message_platform_crud.get_platform_for_session(db, uid=uid, session_id=session_id, source=source)
            if platform is None or platform.status != MessagePlatformStatus.CONNECTED or not self.is_pollable(platform):
                yield None
                return
            session = await session_crud.get_by_session_id(db, session_id)
            if session is None or session.uid != uid or session.source != source:
                yield None
                return
            user_id = (session.message_platform_user_id or "").strip()
            if not user_id and session.message_platform_id is None:
                user_id = parse_session_user_id(session_id)
            if not user_id:
                yield None
                return
            assert platform is not None
            assert platform.id is not None
            platform_id = platform.id
            adapter: WeixinOpenClawAdapter | None = None
            if retain_for_activity:
                adapter = await self._get_activity_adapter(platform)
            if not retain_for_activity:
                adapter = self._build_adapter(platform)
                self._restore_context_tokens(adapter, platform)
            assert adapter is not None
        try:
            yield adapter, user_id, platform_id
        finally:
            if not retain_for_activity:
                await adapter.close()

    async def _get_activity_adapter(self, platform: MessagePlatform) -> WeixinOpenClawAdapter:
        assert platform.id is not None
        platform_id = platform.id
        signature = self._adapter_signature(platform)
        activity_entry = self._activity_adapters.get(platform_id)
        if activity_entry is not None and activity_entry[0] == signature:
            adapter = activity_entry[1]
            self._restore_context_tokens(adapter, platform)
            return adapter
        if activity_entry is not None:
            await self._close_platform_activity_locked(platform_id)
        adapter = self._build_adapter(platform)
        self._activity_adapters[platform_id] = (signature, adapter)
        self._restore_context_tokens(adapter, platform)
        return adapter

    @staticmethod
    def _restore_context_tokens(adapter: WeixinOpenClawAdapter, platform: MessagePlatform) -> None:
        context_tokens = (platform.state or {}).get("context_tokens")
        if not isinstance(context_tokens, dict):
            return
        adapter.context_tokens.update({str(user_id): str(token) for user_id, token in context_tokens.items() if user_id and token})

    async def _save_context_token(
        self,
        platform_id: int,
        message: WeixinOpenClawMessage,
        *,
        adapter_signature: tuple | None,
    ) -> None:
        if not message.context_token or adapter_signature is None:
            return
        async with AsyncSessionLocal() as db:
            platform = await message_platform_crud.get_for_update(db, platform_id=platform_id)
            if not self.is_pollable(platform):
                return
            assert platform is not None
            if self._adapter_signature(platform) != adapter_signature:
                return
            state = dict(platform.state or {})
            context_tokens = state.get("context_tokens") if isinstance(state.get("context_tokens"), dict) else {}
            context_tokens = dict(context_tokens)
            if context_tokens.get(message.user_id) == message.context_token:
                return
            context_tokens[message.user_id] = message.context_token
            await message_platform_crud.update_runtime_state(db, platform=platform, state={"context_tokens": context_tokens})

    async def _send_temporary_event(self, uid: str, session_id: str, source: str, event: dict[str, Any]) -> bool:
        async with self._build_session_adapter(uid, session_id, source) as session_adapter:
            if session_adapter is None:
                return False
            adapter, user_id, _ = session_adapter
            return await adapter.send_session_event(uid, session_id, event, message_platform_user_id=user_id)

    async def _send_activity_thinking(self, uid: str, session_id: str, source: str, event: dict[str, Any]) -> bool:
        async with self._build_session_adapter(uid, session_id, source, retain_for_activity=True) as session_adapter:
            if session_adapter is None:
                return False
            adapter, user_id, platform_id = session_adapter
            self._activity_sessions[(uid, session_id)] = (platform_id, user_id)
            return await adapter.send_session_event(uid, session_id, event, message_platform_user_id=user_id)

    async def _send_activity_completed(self, uid: str, session_id: str, source: str, event: dict[str, Any]) -> bool:
        activity_session = self._activity_sessions.get((uid, session_id))
        if activity_session is None:
            return await self._send_temporary_event(uid, session_id, source, event)
        platform_id, user_id = activity_session
        activity_entry = self._activity_adapters.get(platform_id)
        for scope, activity in tuple(self._activity_sessions.items()):
            if activity == activity_session:
                self._activity_sessions.pop(scope, None)
        if activity_entry is None:
            return False
        adapter = activity_entry[1]
        return await adapter.send_session_event(uid, session_id, event, message_platform_user_id=user_id)

    async def _send_activity_event(
        self,
        uid: str,
        session_id: str,
        source: str,
        event: dict[str, Any],
        reply_phase: str,
    ) -> bool:
        async with self._activity_lock:
            if reply_phase == ReplyPhase.THINKING.value:
                return await self._send_activity_thinking(uid, session_id, source, event)
            return await self._send_activity_completed(uid, session_id, source, event)

    async def send_session_event(self, uid: str, session_id: str, source: str, event: dict[str, Any]) -> bool:
        if source not in self.sources:
            return False
        reply_phase = event.get("phase")
        if event.get("type") == "reply_activity" and reply_phase in (ReplyPhase.THINKING.value, ReplyPhase.COMPLETED.value):
            return await self._send_activity_event(uid, session_id, source, event, reply_phase)
        return await self._send_temporary_event(uid, session_id, source, event)

    async def close_session(self, uid: str, session_id: str) -> None:
        """释放指定会话关联的资源，不发送消息。"""
        async with self._activity_lock:
            activity_session = self._activity_sessions.pop((uid, session_id), None)
            if activity_session is None:
                return
            platform_id, user_id = activity_session
            if any(activity == activity_session for activity in self._activity_sessions.values()):
                return
            activity_entry = self._activity_adapters.get(platform_id)
            if activity_entry is None:
                return
            adapter = activity_entry[1]
            await adapter.cancel_typing(user_id)
            if any(activity[0] == platform_id for activity in self._activity_sessions.values()):
                return
            self._activity_adapters.pop(platform_id, None)
            await adapter.close()

    async def close(self) -> None:
        """关闭处理器持有的全部资源。"""
        async with self._activity_lock:
            activity_adapters = tuple(activity_entry[1] for activity_entry in self._activity_adapters.values())
            self._activity_adapters.clear()
            self._activity_sessions.clear()
            for adapter in activity_adapters:
                await adapter.close()
