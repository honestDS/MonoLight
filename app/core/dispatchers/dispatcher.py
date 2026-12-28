"""
组合对话校验、完整响应、流式回复和后台分发能力，提供统一的 ChatDispatcher 入口；
集中导出分发所用的渠道、工具、消息及上下文辅助能力，具体流程由对应组件承接。
"""

from app.core.channel.router import select_channel
from app.core.context import ContextManager
from app.core.dispatchers.background import BackgroundDispatcherMixin
from app.core.dispatchers.non_stream import NonStreamDispatcherMixin
from app.core.dispatchers.shared import DispatcherValidationMixin
from app.core.dispatchers.stream import StreamDispatcherMixin
from app.core.tools import get_tools_for_profile
from app.core.utils.dispatcher.helpers import (
    _filter_tool_output_messages,
    _get_tool_schema_name,
    dump_background_proactive_history,
    dump_output_history,
    extract_files_to_user,
    filter_background_proactive_tools,
    format_exception_message,
    get_multimodal_from_entry,
    get_unsupported_background_proactive_tool_names,
    process_single_tool_with_isolated_db,
    reassemble_multimodal_messages,
    resolve_chat_params,
    validate_background_proactive_tool_calls,
)
from app.core.utils.dispatcher.inject_system_prompt import build_system_prompt
from app.core.utils.dispatcher.markdown_instruction import build_user_runtime_instructions
from app.core.utils.dispatcher.process_single_tool import process_single_tool
from app.core.utils.dispatcher.validate_profile_and_cfg import validate_profile_and_cfg
from app.providers.database import AsyncSessionLocal


class ChatDispatcher(
    BackgroundDispatcherMixin,
    DispatcherValidationMixin,
    NonStreamDispatcherMixin,
    StreamDispatcherMixin,
):
    pass


__all__ = [
    "ChatDispatcher",
    "validate_profile_and_cfg",
    "select_channel",
    "process_single_tool",
    "get_tools_for_profile",
    "build_user_runtime_instructions",
    "build_system_prompt",
    "ContextManager",
    "AsyncSessionLocal",
    "dump_background_proactive_history",
    "dump_output_history",
    "extract_files_to_user",
    "filter_background_proactive_tools",
    "_filter_tool_output_messages",
    "format_exception_message",
    "get_multimodal_from_entry",
    "_get_tool_schema_name",
    "get_unsupported_background_proactive_tool_names",
    "process_single_tool_with_isolated_db",
    "reassemble_multimodal_messages",
    "resolve_chat_params",
    "validate_background_proactive_tool_calls",
]
