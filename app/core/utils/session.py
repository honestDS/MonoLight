"""
提供会话归属与 Web 写入检查，并依据会话所选 Profile 的辅助渠道协调标题生成、用量记录和结果保存。
"""

from copy import deepcopy

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.channel.router import select_channel
from app.core.constants import ERR_LLM_EMPTY_RESPONSE, ERR_NO_VALID_CHANNEL, ERR_SESSION_NO_PERMISSION, ERR_SESSION_NOT_FOUND, ERR_SESSION_READ_ONLY
from app.core.crud.session.session import session_crud
from app.core.exceptions import BaseBusinessException, ForbiddenException, LLMException, ResourceNotFoundException
from app.core.i18n import t
from app.core.log import channel_log_extra, get_logger
from app.core.profile.selection import resolve_profile_for_session
from app.core.prompts import SESSION_TITLE_PROMPT
from app.core.provider_usage import ProviderUsageSource, record_provider_response_usage
from app.core.session.source import is_web_session_source
from app.core.utils.auxiliary_request import AuxiliaryRequestOutputBudgetError, ensure_auxiliary_output_budget
from app.core.utils.dispatcher.helpers import format_exception_message
from app.core.utils.http_proxy import get_channel_http_proxy
from app.core.utils.llm_request_params import build_session_title_generation_params
from app.core.utils.model_request_headers import get_model_custom_headers
from app.models.channel import resolve_model_protocol
from app.models.message import InternalMessage, MessageRole
from app.models.profile import ProfileConfig
from app.models.provider_usage import ProviderUsageType
from app.models.session import ChatSession
from app.providers.database import AsyncSessionLocal
from app.providers.llm.client import LLMClient

logger = get_logger(__name__)


async def get_session_for_user(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    is_admin: bool = False,
    require_exists: bool = True,
) -> ChatSession | None:
    """读取会话并按用户或管理员身份核验访问范围。"""
    session = await session_crud.get_by_session_id(db, session_id)
    if session is None:
        if require_exists:
            raise ResourceNotFoundException(message=ERR_SESSION_NOT_FOUND)
        return None
    if not is_admin and uid != session.uid:
        raise ForbiddenException(message=ERR_SESSION_NO_PERMISSION)
    return session


async def ensure_web_session_writable(
    db: AsyncSession,
    *,
    session_id: str,
    uid: str,
    is_admin: bool = False,
) -> ChatSession | None:
    """核验会话归属及 Web 来源，返回可写会话或待创建结果。"""
    session = await get_session_for_user(db, session_id=session_id, uid=uid, is_admin=is_admin, require_exists=False)
    if session is None:
        return None
    if not is_web_session_source(session.source):
        raise ForbiddenException(message=ERR_SESSION_READ_ONLY)
    return session


async def generate_session_title(
    uid: str,
    session_id: str,
    first_message: str,
    api_key: str,
    base_url: str,
    model_id: str,
    protocol: str,
    model_entry: dict,
    raise_on_error: bool = False,
    http_proxy: str | None = None,
    custom_headers: dict[str, str] | None = None,
    timeout: float = 60.0,
    usage_source: ProviderUsageSource | None = None,
) -> str | None:
    """
    异步生成会话标题并保存到数据库

    raise_on_error 为 True 时，调用失败将向上抛出异常（供调用方做渠道降级重试）；
    为 False 时沿用旧行为，捕获异常并返回 None。
    """
    logger.bind(uid=uid, session_id=session_id).info(t("LOG_SESSION_TITLE_STARTED", uid=uid, session_id=session_id, model_id=model_id, message=first_message))
    try:
        first_message = first_message.strip()
        if first_message == "":
            return "无标题"

        # 构造起名专用消息列表
        messages = [InternalMessage(role=MessageRole.USER, content=SESSION_TITLE_PROMPT.format(message=first_message))]
        generation_params = build_session_title_generation_params(
            model_entry=model_entry,
            protocol=protocol,
        )

        # 调用 LLM 生成标题
        response = await LLMClient.generate(
            api_key=api_key,
            base_url=base_url,
            model_id=model_id,
            messages=messages,
            **generation_params,
            protocol=protocol,
            http_proxy=http_proxy,
            custom_headers=custom_headers,
            timeout=timeout,
        )
        await record_provider_response_usage(
            response,
            usage_type=ProviderUsageType.SESSION_TITLE,
            source=usage_source if usage_source is not None else ProviderUsageSource(model_id=model_id, protocol=protocol),
            uid=uid,
            session_id=session_id,
        )
        ensure_auxiliary_output_budget(response, max_output_tokens=generation_params["max_tokens"])

        title = (response.message.content or "").strip()
        logger.bind(uid=uid, session_id=session_id).info(t("LOG_SESSION_TITLE_GENERATED", title=title))
        if title:
            # 移除可能存在的引号
            title = title.strip('"').strip("'")
            # 限制长度
            title = title[:50]

            # 这里的 db 需要重新获取，因为是异步任务
            async with AsyncSessionLocal() as db:
                await session_crud.create_or_update_title(db=db, session_id=session_id, uid=uid, title=title)
            return title

        raise LLMException(message=ERR_LLM_EMPTY_RESPONSE)

    except Exception as e:
        msg = t(e.message, default=e.message, **e.kwargs) if isinstance(e, BaseBusinessException) else str(e)
        logger.bind(uid=uid, session_id=session_id).error(t("LOG_SESSION_TITLE_FAILED", error=msg))
        if raise_on_error:
            raise
        return None


async def generate_session_title_for_selected_profile(
    db: AsyncSession,
    uid: str,
    session_id: str,
    first_message: str,
    message_platform_id: int | None = None,
) -> str | None:
    """复用已有标题，或按会话所选 Profile 的辅助渠道优先级生成并保存标题。"""
    first_message = first_message.strip()
    if not first_message:
        return None

    try:
        session = await session_crud.get_by_session_id(db, session_id)
        if session and session.title:
            return session.title

        profile = await resolve_profile_for_session(
            db,
            uid=uid,
            session_id=session_id,
            message_platform_id=message_platform_id,
        )
        if not profile:
            logger.bind(uid=uid, session_id=session_id).warning(t("LOG_TITLE_CHANNEL_FAILED", error=t(ERR_NO_VALID_CHANNEL)))
            return None

        try:
            auxiliary_channel = ProfileConfig.model_validate(deepcopy(profile.configs or {})).channel.resolve_auxiliary_channel()
        except Exception as exc:
            logger.bind(uid=uid, session_id=session_id).warning(t("LOG_TITLE_CHANNEL_FAILED", error=format_exception_message(exc)))
            return None

        excluded_priorities: set[int] = set()
        cursor_key = f"{profile.id}:CHAT:AUXILIARY"
        budget_error: AuxiliaryRequestOutputBudgetError | None = None
        selection = await select_channel(db, auxiliary_channel, "CHAT", call_context="session_title_generation", cursor_key=cursor_key)
        while selection:
            channel, model_entry, rule = selection
            try:
                return await generate_session_title(
                    uid=uid,
                    session_id=session_id,
                    first_message=first_message,
                    api_key=channel.get_decrypted_api_key(),
                    base_url=channel.base_url,
                    model_id=model_entry["model_id"],
                    protocol=resolve_model_protocol(model_entry),
                    model_entry=model_entry,
                    raise_on_error=True,
                    http_proxy=get_channel_http_proxy(channel),
                    custom_headers=get_model_custom_headers(model_entry),
                    timeout=auxiliary_channel.chat_timeout,
                    usage_source=ProviderUsageSource.from_channel(
                        channel,
                        model_id=model_entry["model_id"],
                        protocol=resolve_model_protocol(model_entry),
                    ),
                )
            except Exception as exc:
                excluded_priorities.add(rule.priority)
                if isinstance(exc, AuxiliaryRequestOutputBudgetError):
                    budget_error = exc
                logger.bind(
                    uid=uid,
                    session_id=session_id,
                    **channel_log_extra(channel, model_entry),
                ).warning(t("LOG_TITLE_CHANNEL_FAILED", error=format_exception_message(exc)))

            selection = await select_channel(db, auxiliary_channel, "CHAT", call_context="session_title_generation_retry", excluded_priorities=excluded_priorities, cursor_key=cursor_key)

        final_error = format_exception_message(budget_error) if budget_error else t(ERR_NO_VALID_CHANNEL)
        logger.bind(uid=uid, session_id=session_id).warning(t("LOG_TITLE_CHANNEL_FAILED", error=final_error))
    except Exception as exc:
        logger.bind(uid=uid, session_id=session_id).warning(t("LOG_TITLE_CHANNEL_FAILED", error=format_exception_message(exc)), exc_info=True)

    return None
