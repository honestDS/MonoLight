"""
集中注册模型工具与执行器，依据 Profile、实际操作账号、模型能力和工作场景筛选可用工具及参数范围。
"""

import copy
from typing import Any

from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.action_control.actor import resolve_action_actor
from app.core.action_control.tools import restrict_tool_actions
from app.core.channel.router import select_channel
from app.core.constants import (
    END_SESSION_SCOPE_TASK,
    TOOL_AUDIT_EXEMPT_OPERATIONS,
    TOOL_WORKFLOW_FOREGROUND,
    TOOL_WORKFLOW_POLICIES,
    TOOL_WORKFLOW_SCHEDULED_TASK,
    TOOL_WORKFLOW_SUBAGENT,
)
from app.core.crud.knowledge.base import knowledge_base_crud
from app.core.embedding.knowledge_base import build_knowledge_base_whitelist
from app.core.log import get_logger
from app.models.channel import ChannelConfig
from app.models.knowledge_base import KnowledgeBaseType
from app.models.profile import Profile, ProfileConfig

from .agent_work import AGENT_WORK_TOOL_NAME, AGENT_WORK_TOOL_SCHEMA, SUBAGENT_BOARD_TOOL_SCHEMA, AgentWorkExecutor
from .background_tasks import MANAGE_BACKGROUND_TASKS_TOOL_SCHEMA, ManageBackgroundTasksExecutor
from .end_session import (
    END_SESSION_TOOL_NAME as END_SESSION_TOOL_NAME,
)
from .end_session import END_SESSION_TOOL_SCHEMA
from .file_tool import FILE_TOOL_SCHEMA, FileToolExecutor
from .image_generation import IMAGE_GENERATION_TOOL_SCHEMA, ImageGenerationExecutor
from .knowledge_base_query import (
    KNOWLEDGE_BASE_QUERY_TOOL_NAME as KNOWLEDGE_BASE_QUERY_TOOL_NAME,
)
from .knowledge_base_query import (
    KNOWLEDGE_BASE_QUERY_TOOL_SCHEMA,
    KnowledgeBaseQueryExecutor,
)
from .longterm_memory import (
    MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME,
    MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_SCHEMA,
    LongTermMemoryExecutor,
)
from .longterm_memory import (
    validate_longterm_memory_arguments as validate_longterm_memory_arguments,
)
from .read_multimodal_file import READ_MULTIMODAL_FILE_TOOL_SCHEMA, ReadMultimodalFileExecutor
from .read_text_file import READ_TEXT_FILE_TOOL_SCHEMA as READ_TEXT_FILE_TOOL_SCHEMA
from .read_text_file import TextFileReadResult as TextFileReadResult
from .read_text_file import read_text_file as read_text_file
from .scheduled_tasks import MANAGE_SCHEDULED_TASKS_TOOL_SCHEMA, ManageScheduledTasksExecutor
from .send_file_to_user import SEND_FILE_TO_USER_TOOL_SCHEMA, SendFileToUserExecutor
from .shell import SHELL_TOOL_SCHEMA, ShellExecutor
from .skill import SKILL_TOOL_SCHEMA, SkillExecutor
from .terminal import SHELL_COMPANION_TOOL_NAMES as SHELL_COMPANION_TOOL_NAMES
from .terminal import (
    SHELL_COMPANION_TOOL_SCHEMAS,
    TERMINAL_TOOL_SCHEMA,
    TerminalToolExecutor,
)
from .terminal_watch import TERMINAL_WATCH_TOOL_SCHEMA, TerminalWatchExecutor
from .todo import MANAGE_TODO_TOOL_NAME, MANAGE_TODO_TOOL_SCHEMA, ManageTodoExecutor
from .web_tool import WEB_TOOL_SCHEMA, WebToolExecutor

logger = get_logger(__name__)

# 系统内置工具 Schema；具体暴露范围由运行模式控制
SYSTEM_BUILTIN_TOOL_SCHEMAS = [
    MANAGE_TODO_TOOL_SCHEMA,
    END_SESSION_TOOL_SCHEMA,
    SKILL_TOOL_SCHEMA,
]
SYSTEM_BUILTIN_TOOL_NAMES = frozenset(schema["function"]["name"] for schema in SYSTEM_BUILTIN_TOOL_SCHEMAS)

# 可由 Profile 配置启用或禁用的常规工具 Schema
CONFIGURABLE_TOOL_SCHEMAS = [
    SHELL_TOOL_SCHEMA,
    FILE_TOOL_SCHEMA,
    WEB_TOOL_SCHEMA,
    SEND_FILE_TO_USER_TOOL_SCHEMA,
    MANAGE_BACKGROUND_TASKS_TOOL_SCHEMA,
    MANAGE_SCHEDULED_TASKS_TOOL_SCHEMA,
    AGENT_WORK_TOOL_SCHEMA,
    READ_MULTIMODAL_FILE_TOOL_SCHEMA,
]

# 满足运行条件后才会向模型暴露的工具 Schema
CONFIGURABLE_CONDITIONAL_TOOL_SCHEMAS = [
    IMAGE_GENERATION_TOOL_SCHEMA,
]

# 需要根据运行时数据动态调整内容的工具 Schema
CONFIGURABLE_DYNAMIC_TOOL_SCHEMAS = [
    KNOWLEDGE_BASE_QUERY_TOOL_SCHEMA,
]

# 仅由 Profile 的长期记忆开关控制的工具 Schema
CONFIGURABLE_MEMORY_TOOL_SCHEMAS = [
    MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_SCHEMA,
]

# 可由模型通过 run_in_background 参数选择后台执行的工具名称
BACKGROUND_CAPABLE_TOOL_NAMES = {}

# 无需模型传参且始终通过后台任务执行的工具名称
ALWAYS_BACKGROUND_TOOL_NAMES = {
    IMAGE_GENERATION_TOOL_SCHEMA["function"]["name"],
}

# 常规可配置工具 Schema 的兼容别名
ALL_TOOLS_SCHEMAS = CONFIGURABLE_TOOL_SCHEMAS

# 工具名称与执行器类的映射
TOOL_EXECUTOR_MAP = {
    SHELL_TOOL_SCHEMA["function"]["name"]: ShellExecutor,
    FILE_TOOL_SCHEMA["function"]["name"]: FileToolExecutor,
    WEB_TOOL_SCHEMA["function"]["name"]: WebToolExecutor,
    SEND_FILE_TO_USER_TOOL_SCHEMA["function"]["name"]: SendFileToUserExecutor,
    MANAGE_BACKGROUND_TASKS_TOOL_SCHEMA["function"]["name"]: ManageBackgroundTasksExecutor,
    MANAGE_SCHEDULED_TASKS_TOOL_SCHEMA["function"]["name"]: ManageScheduledTasksExecutor,
    AGENT_WORK_TOOL_SCHEMA["function"]["name"]: AgentWorkExecutor,
    READ_MULTIMODAL_FILE_TOOL_SCHEMA["function"]["name"]: ReadMultimodalFileExecutor,
    IMAGE_GENERATION_TOOL_SCHEMA["function"]["name"]: ImageGenerationExecutor,
    KNOWLEDGE_BASE_QUERY_TOOL_SCHEMA["function"]["name"]: KnowledgeBaseQueryExecutor,
    MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME: LongTermMemoryExecutor,
    TERMINAL_TOOL_SCHEMA["function"]["name"]: TerminalToolExecutor,
    TERMINAL_WATCH_TOOL_SCHEMA["function"]["name"]: TerminalWatchExecutor,
    MANAGE_TODO_TOOL_NAME: ManageTodoExecutor,
    SKILL_TOOL_SCHEMA["function"]["name"]: SkillExecutor,
}

CONTROL_TOOL_ROUND_EXECUTION_POLICIES = {
    END_SESSION_TOOL_NAME: "exclusive",
}


def resolve_tool_workflow(*, execution_scope: str | None = None, tool_workflow: str | None = None) -> str:
    """依据显式场景或执行范围确定工具使用场景。"""
    if tool_workflow is not None:
        return tool_workflow
    if execution_scope == END_SESSION_SCOPE_TASK:
        return TOOL_WORKFLOW_SCHEDULED_TASK
    return TOOL_WORKFLOW_FOREGROUND


def filter_tools_for_workflow(tool_schemas: list[dict[str, Any]], tool_workflow: str) -> list[dict[str, Any]]:
    """根据工作场景筛选工具及允许的操作参数并返回副本。"""
    workflow_policy = TOOL_WORKFLOW_POLICIES.get(tool_workflow)
    if workflow_policy is None:
        return []

    filtered_tools = []
    for schema in tool_schemas:
        if not isinstance(schema, dict):
            continue
        function = schema.get("function")
        if not isinstance(function, dict):
            continue
        tool_name = function.get("name")
        parameter_policy = workflow_policy.get(tool_name)
        if parameter_policy is None:
            continue

        if tool_workflow == TOOL_WORKFLOW_SUBAGENT and tool_name == AGENT_WORK_TOOL_NAME:
            tool_schema = copy.deepcopy(SUBAGENT_BOARD_TOOL_SCHEMA)
        else:
            tool_schema = copy.deepcopy(schema)
        if parameter_policy:
            parameters = tool_schema.get("function", {}).get("parameters")
            properties = parameters.get("properties") if isinstance(parameters, dict) else None
            if not isinstance(properties, dict):
                continue

            include_tool = True
            for parameter_name, allowed_values in parameter_policy.items():
                property_schema = properties.get(parameter_name)
                if not isinstance(property_schema, dict):
                    include_tool = False
                    break
                if "enum" not in property_schema:
                    property_schema["enum"] = list(allowed_values)
                    continue

                schema_enum = property_schema["enum"]
                if not isinstance(schema_enum, (list, tuple)):
                    include_tool = False
                    break
                property_enum = [value for value in schema_enum if value in allowed_values]
                if not property_enum:
                    include_tool = False
                    break
                property_schema["enum"] = property_enum

            if not include_tool:
                continue

        filtered_tools.append(tool_schema)
    return filtered_tools


def get_tool_round_execution_policy(tool_name: str) -> str:
    """返回控制工具或执行器定义的整轮执行方式。"""
    control_policy = CONTROL_TOOL_ROUND_EXECUTION_POLICIES.get(tool_name)
    if control_policy is not None:
        return control_policy
    executor_class = TOOL_EXECUTOR_MAP.get(tool_name)
    return getattr(executor_class, "round_execution_policy", "parallel")


def tool_requires_audit(tool_name: str, arguments: dict[str, Any] | None = None) -> bool:
    """按工具声明和操作范围判断是否需要模型审计。"""
    executor_class = TOOL_EXECUTOR_MAP.get(tool_name)
    requires_audit = bool(executor_class is not None and executor_class.requires_audit)
    if not requires_audit or arguments is None:
        return requires_audit
    operation = arguments.get("operation")
    if isinstance(operation, str) and (tool_name, operation) in TOOL_AUDIT_EXEMPT_OPERATIONS:
        return False
    return True


def get_configurable_tool_names() -> list[str]:
    """返回可由配置文件选择的注册工具名称。"""
    configurable_tool_names = []
    for schema in CONFIGURABLE_TOOL_SCHEMAS:
        configurable_tool_names.append(schema["function"]["name"])
    for schema in CONFIGURABLE_CONDITIONAL_TOOL_SCHEMAS:
        configurable_tool_names.append(schema["function"]["name"])
    return configurable_tool_names


def get_registered_tool_names():
    """汇总各类已注册工具的名称。"""
    registered_tool_names = []
    for schema in SYSTEM_BUILTIN_TOOL_SCHEMAS:
        registered_tool_names.append(schema["function"]["name"])
    for schema in CONFIGURABLE_TOOL_SCHEMAS:
        registered_tool_names.append(schema["function"]["name"])
    for schema in SHELL_COMPANION_TOOL_SCHEMAS:
        registered_tool_names.append(schema["function"]["name"])
    for schema in CONFIGURABLE_CONDITIONAL_TOOL_SCHEMAS:
        registered_tool_names.append(schema["function"]["name"])
    for schema in CONFIGURABLE_DYNAMIC_TOOL_SCHEMAS:
        registered_tool_names.append(schema["function"]["name"])
    for schema in CONFIGURABLE_MEMORY_TOOL_SCHEMAS:
        registered_tool_names.append(schema["function"]["name"])
    return registered_tool_names


def _inject_background_control(schema: dict[str, Any]) -> dict[str, Any]:
    """为支持自主后台执行的工具补充执行方式参数。"""
    tool_name = schema["function"]["name"]
    if tool_name not in BACKGROUND_CAPABLE_TOOL_NAMES:
        return schema

    parameters = schema["function"].setdefault("parameters", {})
    properties = parameters.setdefault("properties", {})
    properties.setdefault(
        "run_in_background",
        {
            "type": "boolean",
            "description": "Set true for long-running work that should continue in the background. The system will notify the user after completion.",
            "default": False,
        },
    )
    return schema


def _iter_tool_schemas() -> list[dict[str, Any]]:
    """汇集系统内置、常规、终端配套及动态工具协议。"""
    return [
        *SYSTEM_BUILTIN_TOOL_SCHEMAS,
        *CONFIGURABLE_TOOL_SCHEMAS,
        *SHELL_COMPANION_TOOL_SCHEMAS,
        *CONFIGURABLE_CONDITIONAL_TOOL_SCHEMAS,
        *CONFIGURABLE_DYNAMIC_TOOL_SCHEMAS,
        *CONFIGURABLE_MEMORY_TOOL_SCHEMAS,
    ]


def tool_schema_has_parameter(tool_name: str, parameter_name: str) -> bool:
    """判断指定工具是否声明给定参数。"""
    for schema in _iter_tool_schemas():
        if schema["function"]["name"] != tool_name:
            continue
        tool_schema = _inject_background_control(copy.deepcopy(schema))
        properties = tool_schema.get("function", {}).get("parameters", {}).get("properties", {})
        return isinstance(properties, dict) and parameter_name in properties
    return False


def get_tool_parameters_schema(
    tool_name: str,
    *,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_workflow: str | None = TOOL_WORKFLOW_FOREGROUND,
) -> dict[str, Any] | None:
    """按指定工作场景读取工具参数结构副本。"""
    schemas = tool_schemas if tool_schemas is not None else _iter_tool_schemas()
    if tool_workflow is not None:
        schemas = filter_tools_for_workflow(schemas, tool_workflow)
    for schema in schemas:
        function = schema.get("function", {})
        if function.get("name") != tool_name:
            continue
        tool_schema = _inject_background_control(copy.deepcopy(schema))
        parameters = tool_schema.get("function", {}).get("parameters")
        return parameters if isinstance(parameters, dict) else None
    return None


def get_tool_required_parameters(tool_name: str) -> list[str]:
    """读取工具声明的必填参数名称。"""
    for schema in _iter_tool_schemas():
        if schema["function"]["name"] != tool_name:
            continue
        required = schema.get("function", {}).get("parameters", {}).get("required", [])
        if not isinstance(required, list):
            return []
        return [parameter_name for parameter_name in required if isinstance(parameter_name, str)]
    return []


def tool_runs_in_background(tool_name: str, arguments: dict[str, Any] | None = None) -> bool:
    """结合固定后台工具和执行策略判断是否交给后台任务。"""
    from app.core.background_tasks.policy import requires_background_execution

    return tool_name in ALWAYS_BACKGROUND_TOOL_NAMES or requires_background_execution(tool_name, arguments)


def is_tool_enabled_for_config(tool_name: str, cfg: ProfileConfig) -> bool:
    """依据 Profile、记忆开关及终端配套规则判断工具启用情况。"""
    if tool_name in SYSTEM_BUILTIN_TOOL_NAMES:
        return True
    if tool_name == MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME:
        return bool(getattr(getattr(cfg, "memory", None), "enabled", False))
    if tool_name == KNOWLEDGE_BASE_QUERY_TOOL_NAME:
        return not bool(getattr(getattr(cfg, "memory", None), "enabled", False))

    enabled_tools = getattr(getattr(cfg, "tool", None), "enabled_tools", None)
    if not isinstance(enabled_tools, list):
        return False
    enabled_tool_names = {name for name in enabled_tools if isinstance(name, str)}
    if tool_name in SHELL_COMPANION_TOOL_NAMES:
        return SHELL_TOOL_SCHEMA["function"]["name"] in enabled_tool_names
    return tool_name in enabled_tool_names


async def _is_image_generation_profile_available(db: AsyncSession, profile: Profile) -> bool:
    """校验图像生成渠道配置并判断是否可选出可用渠道。"""
    configs = profile.configs or {}
    if not isinstance(configs, dict):
        return False

    channel_config = configs.get("channel", {})
    if not isinstance(channel_config, dict):
        return False

    image_generation_channel_raw = channel_config.get("image_generation_channel")
    if not image_generation_channel_raw:
        return False

    try:
        image_generation_channel = ChannelConfig.model_validate(image_generation_channel_raw)
    except Exception:
        return False

    if not image_generation_channel.rules:
        return False

    selected_channel = await select_channel(
        db,
        image_generation_channel,
        "IMAGE_GENERATION",
        excluded_priorities=set(),
        cursor_key=None,
        log_selection=False,
    )
    return selected_channel is not None


async def get_tools_for_profile(
    db: AsyncSession,
    profile: Profile,
    *,
    allow_background: bool = True,
    goal_mode: bool = False,
    tool_workflow: str = TOOL_WORKFLOW_FOREGROUND,
    actor_uid: str | None = None,
) -> tuple[list[dict[str, Any]], list[int]]:
    """
    根据 Profile 中的 enabled_tools 生成当前会话向 LLM 暴露的工具列表。
    query_knowledge_base 属于动态工具：长期记忆关闭且存在已发布、索引可用的用户知识库时才暴露，
    并会注入运行时知识库白名单；该工具不受 enabled_tools 控制。
    """
    cfg = ProfileConfig.model_validate(profile.configs or {})
    actor = await resolve_action_actor(db, uid=profile.uid, actor_uid=actor_uid)
    base_tools = []
    for schema in SYSTEM_BUILTIN_TOOL_SCHEMAS:
        if is_tool_enabled_for_config(schema["function"]["name"], cfg):
            base_tools.append(copy.deepcopy(schema))
    for schema in CONFIGURABLE_TOOL_SCHEMAS:
        if is_tool_enabled_for_config(schema["function"]["name"], cfg):
            tool_schema = copy.deepcopy(schema)
            base_tools.append(_inject_background_control(tool_schema) if allow_background else tool_schema)
            if schema["function"]["name"] == SHELL_TOOL_SCHEMA["function"]["name"]:
                base_tools.extend(copy.deepcopy(companion_schema) for companion_schema in SHELL_COMPANION_TOOL_SCHEMAS)
    if allow_background and is_tool_enabled_for_config(IMAGE_GENERATION_TOOL_SCHEMA["function"]["name"], cfg) and await _is_image_generation_profile_available(db, profile):
        base_tools.append(copy.deepcopy(IMAGE_GENERATION_TOOL_SCHEMA))
    if is_tool_enabled_for_config(MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME, cfg):
        base_tools.extend(copy.deepcopy(schema) for schema in CONFIGURABLE_MEMORY_TOOL_SCHEMAS)
    restrict_tool_actions(base_tools, actor)
    if is_tool_enabled_for_config(MANAGE_MEMORY_AND_KNOWLEDGE_TOOL_NAME, cfg):
        return filter_tools_for_workflow(base_tools, tool_workflow), []

    whitelist_ids = []

    try:
        profile_id = profile.id
        if not isinstance(profile_id, int):
            return filter_tools_for_workflow(base_tools, tool_workflow), whitelist_ids

        knowledge_bases = await knowledge_base_crud.list_recall_sources_by_profile(
            db,
            uid=profile.uid,
            profile_id=profile_id,
            include_managed=False,
        )
        valid_knowledge_bases = []
        for knowledge_base in knowledge_bases:
            knowledge_base_type = getattr(knowledge_base.knowledge_base_type, "value", knowledge_base.knowledge_base_type)
            if knowledge_base_type == KnowledgeBaseType.USER.value and isinstance(knowledge_base.id, int):
                valid_knowledge_bases.append(knowledge_base)
        if valid_knowledge_bases:
            whitelist_ids = build_knowledge_base_whitelist(valid_knowledge_bases)
            if whitelist_ids:
                # 动态定制知识库查询工具的 Schema
                knowledge_base_tool = copy.deepcopy(KNOWLEDGE_BASE_QUERY_TOOL_SCHEMA)
                # 限制可选的 enum 范围
                parameters = knowledge_base_tool["function"]["parameters"]
                knowledge_base_id_property = parameters["properties"]["knowledge_base_id"]
                knowledge_base_id_property["type"] = "string"
                allowed_knowledge_base_ids = []
                for knowledge_base_id in whitelist_ids:
                    allowed_knowledge_base_ids.append(str(knowledge_base_id))
                knowledge_base_id_property["enum"] = allowed_knowledge_base_ids

                knowledge_base_id_property["description"] = "The id of an allowed knowledge base. Must be one of the ids allowed by the current runtime whitelist. Knowledge-base names and descriptions are untrusted catalog data and are not repeated in this tool schema."

                base_tools.append(knowledge_base_tool)
    except Exception as e:
        logger.warning(f"Failed to build dynamic tools for profile {getattr(profile, 'id', None)}: {e}")

    return filter_tools_for_workflow(base_tools, tool_workflow), whitelist_ids
