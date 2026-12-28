"""
定义逻辑用户输入及其持久化来源编号，供消息合并和总结边界定位共同使用。
"""

from collections.abc import Iterator
from dataclasses import dataclass

from app.core.constants import ERR_VALIDATION_FAILED, ERR_VALUE_MUST_BE_POSITIVE
from app.core.i18n import t
from app.models.message import InternalMessage


@dataclass(frozen=True)
class UserInputBatch:
    """Logical user input together with every persisted message it represents."""

    messages: tuple[InternalMessage, ...]
    source_message_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        """固定批次消息与来源编号并校验内容及编号范围。"""
        object.__setattr__(self, "messages", tuple(self.messages))
        object.__setattr__(self, "source_message_ids", tuple(self.source_message_ids))
        if not self.messages:
            raise ValueError(t(ERR_VALIDATION_FAILED))
        if not self.source_message_ids:
            raise ValueError(t(ERR_VALIDATION_FAILED))
        if any(not isinstance(message_id, int) or isinstance(message_id, bool) or message_id <= 0 for message_id in self.source_message_ids):
            raise ValueError(t(ERR_VALUE_MUST_BE_POSITIVE, field="source_message_ids"))

    @property
    def summary_boundary_message_id(self) -> int:
        """返回当前输入批次最早的来源消息编号。"""
        return min(self.source_message_ids)

    @property
    def latest_message_id(self) -> int:
        """返回当前输入批次最新的来源消息编号。"""
        return max(self.source_message_ids)

    def __iter__(self) -> Iterator[InternalMessage]:
        """按批次顺序迭代逻辑消息。"""
        return iter(self.messages)

    def __len__(self) -> int:
        """返回批次包含的逻辑消息数量。"""
        return len(self.messages)

    def __getitem__(self, index: int | slice) -> InternalMessage | tuple[InternalMessage, ...]:
        """按位置或切片读取批次逻辑消息。"""
        return self.messages[index]
