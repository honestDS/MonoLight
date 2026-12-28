"""
定义对话入口适配器的公共抽象契约。
约定用户消息处理与会话事件交付入口，具体通信方式交由各适配器实现。
"""

from abc import ABC, abstractmethod
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession


class BaseChatAdapter(ABC):
    @abstractmethod
    async def chat(self, db: AsyncSession, message: str, uid: str, session_id: str = None):
        # 约定处理用户消息并交付对应入口的回复结果或回复事件
        pass

    @abstractmethod
    async def send_session_event(self, uid: str, session_id: str, event: dict[str, Any]) -> None:
        # 约定向指定用户会话交付业务事件的适配入口
        pass
