"""
按当前模型的多模态能力组装新增用户消息，并追加到本轮对话上下文。
"""

from collections.abc import Sequence

from app.core.utils.message_assembler import MessageAssembler
from app.models.message import (
    InternalMessage,
)
from app.models.profile import (
    ProfileConfig,
)


def append_new_user_messages(
    cfg: ProfileConfig,
    messages: list[InternalMessage],
    new_user_msgs: Sequence[InternalMessage],
    image_understanding: bool = False,
    audio_understanding: bool = False,
    video_understanding: bool = False,
):
    """组装新消息的附件内容，并按输入顺序更新对话消息列表。"""
    for nm in new_user_msgs:
        # 确保追加的用户消息中的附件也被正确组装
        if nm.attachments or isinstance(nm.content, list):
            assembled_nm = MessageAssembler.assemble(
                nm,
                tool_config=cfg.tool,
                image_understanding=image_understanding,
                audio_understanding=audio_understanding,
                video_understanding=video_understanding,
                is_history=False,
            )
            messages.append(assembled_nm)
        else:
            messages.append(nm)
