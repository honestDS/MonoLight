"""
定义工具执行器的共用配置、运行上下文和执行入口，并提供同步操作的线程调度支持。
"""

import abc
import asyncio
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

from app.core.dispatchers.context import DispatchContext
from app.core.log import get_logger


class BaseExecutor(abc.ABC):
    requires_audit: ClassVar[bool]
    # 取值：parallel 可部分限额执行，exclusive 独占整轮，atomic 超限时禁止部分执行。
    round_execution_policy: ClassVar[str] = "parallel"

    def __init__(self, project_root: str, uid: str = "default"):
        """初始化工具所属用户、项目路径与待接入的运行上下文。"""
        self.project_root = Path(project_root)
        self.uid = uid
        self.logger = get_logger(self.__class__.__name__)
        self.cfg = None
        self.db = None
        self.profile = None
        self.session_id = None
        self.source_message_id = None
        self.allowed_knowledge_base_ids = []
        self.dispatch_context: DispatchContext | None = None

    async def run_sync(self, func: Callable, *args: Any, **kwargs: Any) -> Any:
        """使用 asyncio.to_thread 执行同步函数，由系统原生管理线程池并随调度器信号量动态控制并发"""
        p_func = partial(func, *args, **kwargs)
        return await asyncio.to_thread(p_func)

    def set_config(self, cfg):
        """接入当前工具使用的 Profile 配置。"""
        self.cfg = cfg

    def set_runtime_context(
        self,
        db=None,
        profile=None,
        session_id: str | None = None,
        allowed_knowledge_base_ids: list[int] | None = None,
        dispatch_context: DispatchContext | None = None,
        source_message_id: int | None = None,
    ):
        """优先从分发上下文接入数据库、会话与来源消息等执行信息。"""
        self.dispatch_context = dispatch_context
        self.db = dispatch_context.db if dispatch_context else db
        self.profile = dispatch_context.profile if dispatch_context else profile
        self.session_id = dispatch_context.session_id if dispatch_context else session_id
        self.source_message_id = dispatch_context.source_message_id if dispatch_context else source_message_id
        self.allowed_knowledge_base_ids = dispatch_context.allowed_knowledge_base_ids if dispatch_context else (allowed_knowledge_base_ids or [])

    @abc.abstractmethod
    async def execute(self, **kwargs) -> str:
        """执行工具逻辑并返回字符串结果"""
        pass
