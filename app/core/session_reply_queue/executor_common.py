"""
提供回复工作身份、结果读取、事件组装及顺序元数据辅助，统一前台与独立工作的结果展示。
"""

from datetime import datetime
from typing import Any

from app.core.crud.session.message import message_crud
from app.core.session_reply_queue.manager import (
    build_session_reply_work_event_id,
    build_session_reply_work_identity,
    get_work_request_ids,
)
from app.core.utils.assistant_files import parse_assistant_files_content
from app.core.utils.time import to_timestamp
from app.models.message import Message, MessageRole
from app.models.session_reply_work_item import SessionReplySourceType, SessionReplyWorkItem, SessionReplyWorkType

__all__ = [
    "SESSION_REPLY_WORK_MESSAGE_KEY_PREFIX",
]

SESSION_REPLY_WORK_MESSAGE_KEY_PREFIX = "session-reply-work"


def _work_identity(work: SessionReplyWorkItem) -> str:
    """取得工作记录的稳定业务身份。"""
    return build_session_reply_work_identity(work)


def _result_message_dedupe_key(work: SessionReplyWorkItem) -> str:
    """按工作身份生成结果消息的重复保存识别键。"""
    return f"{SESSION_REPLY_WORK_MESSAGE_KEY_PREFIX}:{_work_identity(work)}:result"


def _error_message_dedupe_key(work: SessionReplyWorkItem) -> str:
    """按工作身份生成提示消息的重复保存识别键。"""
    return f"{SESSION_REPLY_WORK_MESSAGE_KEY_PREFIX}:{_work_identity(work)}:error"


def _message_belongs_to_work(message: Message, work: SessionReplyWorkItem) -> bool:
    """核对消息用户、会话、配置及创建时间是否属于工作范围。"""
    if message.uid != work.uid or message.session_id != work.session_id or message.profile_id != work.profile_id:
        return False
    if not isinstance(message.created_at, datetime) or not isinstance(work.created_at, datetime):
        return False
    return message.created_at.replace(tzinfo=None) >= work.created_at.replace(tzinfo=None)


async def _get_persisted_result(db, work: SessionReplyWorkItem) -> Message | None:
    """按结果引用或工作识别键读取归属匹配的已保存消息。"""
    persisted_result = await db.get(Message, work.result_message_id) if work.result_message_id else None
    if persisted_result is not None and _message_belongs_to_work(persisted_result, work):
        return persisted_result

    persisted_result = await message_crud.get_by_dedupe_key(db, _result_message_dedupe_key(work))
    if persisted_result is not None and _message_belongs_to_work(persisted_result, work):
        return persisted_result

    return None


def _response_from_persisted_message(work: SessionReplyWorkItem, message: Message) -> dict[str, Any]:
    """按前台或独立工作格式还原已保存结果。"""
    content = parse_assistant_files_content(message.content)
    if work.work_type == SessionReplyWorkType.FOREGROUND_REPLY:
        return {
            "choices": [
                {
                    "message": {
                        "role": MessageRole.ASSISTANT,
                        "content": content,
                    },
                    "finish_reason": True,
                    "created_at": to_timestamp(message.created_at),
                }
            ],
            "history": [],
            "files": None,
        }
    return {
        "content": content,
        "history": [],
        "files": [],
    }


def _response_content(response: dict[str, Any]) -> str:
    """从通用正文或模型选择项中提取回复文本。"""
    if isinstance(response.get("content"), str):
        return response["content"]
    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
    return ""


def _event_for_work(work: SessionReplyWorkItem, response: dict[str, Any], *, error: bool = False) -> dict[str, Any]:
    """根据工作类型和来源构建主动回复事件并补充请求及任务关联。"""
    source = {
        SessionReplyWorkType.FOREGROUND_REPLY: "foreground",
        SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION: "confirmed_tool_execution",
        SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY: "background_task",
        SessionReplyWorkType.BACKGROUND_TASK_RESUME: "background_task",
        SessionReplyWorkType.AGENT_WORK: "agent_work",
    }[work.work_type]
    if work.work_type == SessionReplyWorkType.AGENT_WORK and work.source_type == SessionReplySourceType.SCHEDULED_TASK_RUN:
        source = "scheduled_task"
    content = parse_assistant_files_content(_response_content(response))
    event = {
        "event_id": build_session_reply_work_event_id(work, error=error),
        "type": "proactive_reply_error" if error else "proactive_reply",
        "source": source,
        "session_id": work.session_id,
        "work_id": work.id,
        "work_sequence_no": work.sequence_no,
        "content": content,
        "history": response.get("history", []),
        "files": response.get("files", []),
        "request_ids": get_work_request_ids(work),
    }
    if response.get("llm_request_metadata") is not None:
        event["llm_request_metadata"] = response["llm_request_metadata"]
    if response.get("message_id") is not None:
        event["message_id"] = response["message_id"]
    if work.work_type in {SessionReplyWorkType.BACKGROUND_TOOL_SUMMARY, SessionReplyWorkType.BACKGROUND_TASK_RESUME}:
        event["task_id"] = int(work.source_id)
        event["background_task_id"] = int(work.source_id)
    elif work.work_type == SessionReplyWorkType.AGENT_WORK and work.source_type == SessionReplySourceType.SCHEDULED_TASK_RUN:
        event["trigger_message_id"] = int(work.source_id)
    if isinstance(work.execution_state, dict) and work.execution_state.get("stream_requested"):
        event["_stream_requested"] = True
    return event


def _metadata_with_work_order(
    work: SessionReplyWorkItem,
    metadata: Any,
    event_sequence_no: int | None = None,
    *,
    update_session_context: bool = True,
) -> Any:
    """按上下文更新范围筛选展示字段并补充工作与事件顺序。"""
    if not isinstance(metadata, dict):
        return metadata
    if update_session_context:
        ordered_metadata = dict(metadata)
    else:
        session_total_fields = (
            "request_purpose",
            "total_input_tokens",
            "total_cached_tokens",
            "total_output_tokens",
            "cache_hit_rate",
        )
        ordered_metadata = {}
        for field in session_total_fields:
            if field in metadata:
                ordered_metadata[field] = metadata[field]
    ordered_metadata["work_id"] = work.id
    ordered_metadata["work_sequence_no"] = work.sequence_no
    if event_sequence_no is not None:
        ordered_metadata["event_sequence_no"] = event_sequence_no
    return ordered_metadata
