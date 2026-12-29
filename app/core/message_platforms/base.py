"""
定义消息平台处理器的轮询、事件投递和资源释放接口，并提供入站分发与用户提示的共用处理。
"""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import ERR_LLM_UNEXPECTED_ERROR
from app.core.crud.message_platform.platform import message_platform_crud
from app.core.crud.system.setting import system_setting_crud
from app.core.error_display import format_user_error
from app.core.exceptions import BaseBusinessException
from app.core.i18n import t
from app.core.log import get_logger
from app.models.message_platform import MessagePlatform, MessagePlatformType
from app.schemas.message_platform import MessagePlatformSendReceiptHandler

logger = get_logger(__name__)


class UnsupportedMessagePlatformEvent(Exception):
    def __init__(self, event_type: str) -> None:
        """记录平台事件类型，供通用层识别能力差异。"""
        self.event_type = event_type
        super().__init__(event_type)


class MessagePlatformHandler(ABC):
    platform_type: MessagePlatformType
    sources: frozenset[str]

    async def _dispatch_inbound_message(
        self,
        db: AsyncSession,
        *,
        uid: str,
        session_id: str,
        dispatch: Callable[[], Awaitable[bool]],
        reply_error: Callable[[str], Awaitable[bool]],
    ) -> bool:
        """协调入站消息分发、事务收尾与用户提示回复，并应用系统展示设置。"""
        try:
            return await dispatch()
        except BaseBusinessException as exc:
            error_message = t(exc.message, default=exc.message, **exc.kwargs)
        except Exception:
            logger.bind(uid=uid, session_id=session_id).exception("message platform message handling failed")
            error_message = t(ERR_LLM_UNEXPECTED_ERROR)

        await db.rollback()
        settings = await system_setting_crud.get_error_display_settings(db)
        await db.rollback()
        user_error = format_user_error(error_message, settings)
        try:
            return await reply_error(user_error)
        except Exception:
            logger.bind(uid=uid, session_id=session_id).exception("message platform error reply failed")
            return False

    async def _get_platform_by_id(self, db: AsyncSession, platform_id: int) -> MessagePlatform | None:
        """按平台标识读取配置记录。"""
        return await message_platform_crud.get(db, platform_id)

    @staticmethod
    def _resolve_use_stream_dispatch(platform: MessagePlatform | None) -> bool:
        """读取平台流式分发开关。"""
        return bool(platform.use_stream_dispatch) if platform is not None else False

    async def close_session(self, uid: str, session_id: str) -> None:
        """释放指定会话关联的资源，不发送消息。"""
        return None

    async def close(self) -> None:
        """关闭处理器持有的全部资源。"""
        return None

    @abstractmethod
    def is_pollable(self, platform: MessagePlatform | None) -> bool:
        """声明平台当前配置是否满足轮询条件的判断接口。"""
        raise NotImplementedError

    @abstractmethod
    async def run(self, platform_id: int) -> None:
        """声明指定平台消息接收循环的执行接口。"""
        raise NotImplementedError

    @abstractmethod
    async def send_session_event(
        self,
        uid: str,
        session_id: str,
        source: str,
        event: dict[str, Any],
        *,
        on_send_receipt: MessagePlatformSendReceiptHandler | None = None,
    ) -> bool:
        """声明按会话与来源投递事件；具体平台可按实际发送交付回执，也可不提供回执或回执标识。"""
        raise NotImplementedError
