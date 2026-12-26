"""Channel API：渠道管理架构适配版

CRUD 支持 model_ids 字段；移除 usage 字段
"""

import copy
import hashlib
import json
from enum import StrEnum
from time import perf_counter

from fastapi import APIRouter, Body, Depends
from pydantic import BaseModel, field_validator
from pydantic import Field as PydanticField
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.channel.model_protection import (
    MemoryOrganizationModelUpdateImpact,
    adapt_memory_organization_settings_for_channel_model_update,
    assert_channel_model_identity_update_allowed,
    assert_channel_not_referenced,
    prepare_channel_model_update,
)
from app.core.constants import (
    DEFAULT_CHAT_MAX_TOKENS,
    ERR_CHANNEL_CHAT_TEST_EMPTY_RESPONSE,
    ERR_CHANNEL_CHAT_TEST_NO_MODEL_ID,
    ERR_CHANNEL_CHAT_TEST_PROMPT_REQUIRED,
    ERR_CHANNEL_IMAGE_GENERATION_TEST_EMPTY_RESPONSE,
    ERR_CHANNEL_MODEL_IDS_ITEM_INVALID,
    ERR_CHANNEL_MODEL_LIFECYCLE_MANAGED,
    ERR_CHANNEL_MODEL_LIST_FAILED,
    ERR_CHANNEL_MODEL_LIST_NO_API_KEY,
    ERR_CHANNEL_MODEL_LIST_NO_URL,
    ERR_CHANNEL_MODEL_NOT_FOUND,
    ERR_CHANNEL_MODEL_PROTOCOL_REQUIRED,
    ERR_CHANNEL_MODEL_PROTOCOL_USAGE_INVALID,
    ERR_CHANNEL_NAME_EXISTS,
    ERR_CHANNEL_NOT_FOUND,
    ERR_CHANNEL_TEST_DIMENSION_ERROR,
    ERR_CHANNEL_TEST_FAILED,
    ERR_CHANNEL_TEST_NO_URL,
    ERR_ONLY_ADMIN_ALLOWED,
    MSG_CHANNEL_CHAT_TEST_SUCCESS,
    MSG_CHANNEL_CREATED,
    MSG_CHANNEL_DELETED,
    MSG_CHANNEL_IMAGE_GENERATION_TEST_SUCCESS,
    MSG_CHANNEL_MODEL_LIST_SUCCESS,
    MSG_CHANNEL_TEST_SUCCESS,
    MSG_CHANNEL_UPDATE_CONFIRMATION_REQUIRED,
    MSG_CHANNEL_UPDATED,
)
from app.core.crud.channel.channel import channel_crud
from app.core.exceptions import (
    BaseBusinessException,
    ForbiddenException,
    ParameterException,
    ResourceNotFoundException,
)
from app.core.i18n import t
from app.core.provider_usage import ProviderUsageSource, record_provider_response_usage
from app.core.security import get_current_user
from app.core.utils.channel_profile_sync import (
    _clear_unavailable_audit_model_refs,
    _preview_channel_model_update_impacts,
    _remove_unavailable_channel_rules,
    _sync_audit_model_id_renames,
    _sync_channel_model_id_renames,
)
from app.core.utils.http_proxy import get_channel_http_proxy, normalize_http_proxy
from app.core.utils.model_request_headers import get_model_custom_headers
from app.core.validation import validate_base_url
from app.models.channel import (
    MODEL_PROTOCOLS_BY_USAGE,
    ChannelCreate,
    ChannelListResponse,
    ChannelModelAdvancedSettings,
    ChannelModelId,
    ChannelModelIdsNormalizationError,
    ChannelResponse,
    ChannelUpdate,
    ImageGenerationQuality,
    ImageGenerationSize,
    ModelChannel,
    ModelProtocol,
    ModelUsage,
    is_channel_model_pending_delete,
    normalize_channel_model_ids,
    resolve_model_protocol,
    validate_channel_api_key,
    validate_channel_model_ids,
)
from app.models.message import InternalMessage, MessageRole
from app.models.provider_usage import ProviderUsageType
from app.providers.database import get_db
from app.providers.embedding import EmbeddingClient
from app.providers.image_generation import ImageGenerationClient
from app.providers.llm.client import LLMClient
from app.schemas.response import (
    PageData,
    StandardResponse,
)


class ChannelHTTPProxyRequest(BaseModel):
    http_proxy: str | None = None

    @field_validator("http_proxy", mode="before")
    @classmethod
    def validate_http_proxy(cls, value: object) -> str | None:
        # 规范化测试或模型列表请求中的 HTTP 代理配置。
        return normalize_http_proxy(value)


class ChannelAPIKeyRequest(ChannelHTTPProxyRequest):
    api_key: str | None = None

    @field_validator("api_key", mode="before")
    @classmethod
    def validate_api_key(cls, value: object) -> str | None:
        # 校验可选渠道访问密钥的输入形式。
        return validate_channel_api_key(value, required=False)


class ChannelModelListRequest(ChannelAPIKeyRequest):
    base_url: str | None = None
    timeout: float = PydanticField(30.0, gt=0, le=120)


class ChannelChatTestMode(StrEnum):
    NON_STREAM = "non_stream"
    STREAM = "stream"


class ChannelChatTestRequest(ChannelAPIKeyRequest):
    prompt: str
    protocol: ModelProtocol | None = None
    base_url: str | None = None
    model_id: ChannelModelId | None = None
    temperature: float | None = PydanticField(None, ge=0, le=2.0)
    top_p: float | None = PydanticField(None, ge=0, le=1.0)
    reasoning_effort: str | None = PydanticField(None, min_length=1, max_length=64)
    max_tokens: int = PydanticField(DEFAULT_CHAT_MAX_TOKENS, ge=0, strict=True)
    timeout: float = PydanticField(60.0, gt=0, le=600)
    advanced_settings: ChannelModelAdvancedSettings = PydanticField(default_factory=ChannelModelAdvancedSettings)
    test_mode: ChannelChatTestMode = ChannelChatTestMode.NON_STREAM

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def normalize_reasoning_effort(cls, value):
        # 清理推理强度设置的空白，并将空字符串视为未指定。
        if value is None or not isinstance(value, str):
            return value
        normalized = value.strip()
        return normalized or None


class ChannelImageGenerationTestRequest(ChannelAPIKeyRequest):
    protocol: ModelProtocol | None = None
    base_url: str | None = None
    model_id: ChannelModelId | None = None
    size: ImageGenerationSize = ImageGenerationSize.SIZE_1024X1024
    quality: ImageGenerationQuality | None = ImageGenerationQuality.AUTO
    timeout: float = PydanticField(60.0, gt=0, le=600)
    advanced_settings: ChannelModelAdvancedSettings = PydanticField(default_factory=ChannelModelAdvancedSettings)


async def check_admin_privilege(current_user=Depends(get_current_user)):
    # 校验当前账号具备渠道管理所需的管理员权限。
    if not getattr(current_user, "is_superuser", False):
        raise ForbiddenException(ERR_ONLY_ADMIN_ALLOWED)
    return current_user


def _clean_channel_model_ids_for_usage(model_ids: list[dict] | None) -> list[dict]:
    # 复制并清理模型标识，为对话模型补默认输出上限并移除无关图像参数。
    normalized_model_ids = []
    for item in model_ids or []:
        normalized_item = copy.deepcopy(item)
        model_id = normalized_item.get("model_id")
        if isinstance(model_id, str):
            normalized_item["model_id"] = model_id.strip()
        if str(normalized_item.get("usage")) == ModelUsage.CHAT.value:
            normalized_item.setdefault("max_tokens", DEFAULT_CHAT_MAX_TOKENS)
        if str(normalized_item.get("usage")) != ModelUsage.IMAGE_GENERATION.value:
            normalized_item.pop("size", None)
            normalized_item.pop("quality", None)
        normalized_model_ids.append(normalized_item)
    return normalized_model_ids


def _prepare_channel_model_ids(model_ids: list[dict] | None) -> tuple[list[dict] | None, dict | None]:
    # 规范化渠道模型条目，并将条目格式错误转换为可返回的错误信息。
    try:
        return normalize_channel_model_ids(_clean_channel_model_ids_for_usage(model_ids)), None
    except ChannelModelIdsNormalizationError as exc:
        return None, {"index": exc.index, "model_id": exc.model_id, "error": exc.error}


_CHANNEL_MODEL_UPDATE_PROFILE_IMPACT_KEYS = (
    "synced_profile_rules",
    "removed_profile_rules",
    "synced_audit_refs",
    "cleared_audit_refs",
)


def _build_channel_model_update_impact_data(
    memory_impact: MemoryOrganizationModelUpdateImpact,
    profile_impacts: dict[str, int],
    *,
    requires_confirmation: bool,
    config_impact_token: str | None = None,
) -> dict[str, object]:
    # 汇总模型变更对记忆整理和 Profile 引用的影响及确认信息。
    data: dict[str, object] = {
        "requires_confirmation": requires_confirmation,
        "synced_memory_organization_settings": memory_impact.synced_settings,
        "retained_memory_organization_settings": memory_impact.retained_settings,
        "disabled_memory_organization_settings": memory_impact.disabled_settings,
        "deferred_memory_organization_settings": memory_impact.deferred_settings,
        "concurrently_disabled_memory_organization_settings": memory_impact.concurrently_disabled_settings,
        "pending_deletion_models": memory_impact.pending_deletion_models,
        "synced_profile_rules": profile_impacts.get("synced_profile_rules", 0),
        "removed_profile_rules": profile_impacts.get("removed_profile_rules", 0),
        "synced_audit_refs": profile_impacts.get("synced_audit_refs", 0),
        "cleared_audit_refs": profile_impacts.get("cleared_audit_refs", 0),
    }
    if config_impact_token is not None:
        data["config_impact_token"] = config_impact_token
    return data


def _build_channel_model_update_confirmation_token(
    *,
    channel_id: int,
    current_channel: ModelChannel,
    target_name: object,
    target_is_active: object,
    target_base_url: object,
    target_http_proxy: object,
    target_api_key: object,
    target_model_ids: list[dict],
    memory_impact: MemoryOrganizationModelUpdateImpact,
    profile_impacts: dict[str, int],
    profile_confirmation_fingerprints: list[str],
) -> str:
    # 生成绑定渠道现状、目标配置和引用影响的确认摘要。
    payload = {
        "channel_id": channel_id,
        "current": {
            "name": current_channel.name,
            "is_active": current_channel.is_active,
            "base_url": current_channel.base_url,
            "http_proxy": current_channel.http_proxy,
            "api_key": current_channel.api_key,
            "model_ids": current_channel.model_ids or [],
        },
        "target": {
            "name": target_name,
            "is_active": target_is_active,
            "base_url": target_base_url,
            "http_proxy": target_http_proxy,
            "api_key": target_api_key,
            "model_ids": target_model_ids,
        },
        "memory_impact": {
            "synced": memory_impact.synced_settings,
            "retained": memory_impact.retained_settings,
            "disabled": memory_impact.disabled_settings,
            "deferred": memory_impact.deferred_settings,
            "pending_deletion_models": memory_impact.pending_deletion_models,
            "fingerprints": memory_impact.confirmation_fingerprints,
        },
        "profile_impacts": profile_impacts,
        "profile_fingerprints": sorted(profile_confirmation_fingerprints),
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _has_channel_model_update_impact(
    memory_impact: MemoryOrganizationModelUpdateImpact,
    profile_impacts: dict[str, int],
) -> bool:
    # 判断模型变更是否影响记忆整理设置或 Profile 引用。
    return memory_impact.has_impact or any(profile_impacts.get(key, 0) for key in _CHANNEL_MODEL_UPDATE_PROFILE_IMPACT_KEYS)


router = APIRouter(prefix="/channels", tags=["Channels"], dependencies=[Depends(check_admin_privilege)])


@router.post("/create", response_model=StandardResponse)
async def create_channel(
    channel_in: ChannelCreate,
    db: AsyncSession = Depends(get_db),
    admin: dict = Depends(check_admin_privilege),
):
    # 校验渠道名称、地址和模型配置后保存渠道及访问密钥。
    channel_in.model_ids, normalization_error = _prepare_channel_model_ids(channel_in.model_ids)
    if normalization_error:
        return StandardResponse.error(code=422, message=ERR_CHANNEL_MODEL_IDS_ITEM_INVALID, **normalization_error)
    if any(is_channel_model_pending_delete(item) for item in channel_in.model_ids or []):
        raise ParameterException(ERR_CHANNEL_MODEL_LIFECYCLE_MANAGED)
    validation_error, validation_kwargs = validate_channel_model_ids(channel_in.model_ids)
    if validation_error:
        return StandardResponse.error(code=422, message=validation_error, **validation_kwargs)

    try:
        validate_base_url(channel_in.base_url, model_ids=channel_in.model_ids)
    except ValueError as exc:
        return StandardResponse.error(code=422, message=str(exc))

    if await channel_crud.get_by_name(db, channel_in.name):
        raise ParameterException(ERR_CHANNEL_NAME_EXISTS)

    db_obj = await channel_crud.create_with_plain_api_key(db, obj_in=channel_in)

    return StandardResponse.success(
        data=ChannelResponse.model_validate(db_obj),
        message=MSG_CHANNEL_CREATED,
    )


@router.get("/types", response_model=StandardResponse)
async def get_channel_types():
    # 返回模型用途与各用途支持的协议列表。
    return StandardResponse.success(
        data={
            "model_protocols": {usage.value: [protocol.value for protocol in protocols] for usage, protocols in MODEL_PROTOCOLS_BY_USAGE.items()},
            "model_usages": [e.value for e in ModelUsage],
        }
    )


@router.get("/list", response_model=StandardResponse)
async def list_channels(
    page: int = 1,
    size: int = 10,
    db: AsyncSession = Depends(get_db),
):
    # 分页返回渠道列表和总数。
    skip = (page - 1) * size
    channels = await channel_crud.get_multi(db, skip=skip, limit=size)
    total = await channel_crud.count(db)

    page_data = PageData(
        items=[ChannelListResponse.model_validate(item) for item in channels],
        total=total,
        page=page,
        size=size,
    )
    return StandardResponse.success(data=page_data)


@router.get("/get", response_model=StandardResponse)
async def get_channel(channel_id: int, db: AsyncSession = Depends(get_db)):
    # 按编号读取渠道详情。
    db_obj = await channel_crud.get(db, channel_id)
    if not db_obj:
        raise ResourceNotFoundException(ERR_CHANNEL_NOT_FOUND)
    return StandardResponse.success(data=ChannelResponse.model_validate(db_obj))


@router.post("/models", response_model=StandardResponse)
async def list_channel_models(
    payload: ChannelModelListRequest = Body(...),
    _admin: dict = Depends(check_admin_privilege),
):
    """检测渠道模型列表。"""
    api_key = payload.api_key
    base_url = payload.base_url

    if not base_url:
        raise ParameterException(ERR_CHANNEL_MODEL_LIST_NO_URL)
    if not api_key:
        raise ParameterException(ERR_CHANNEL_MODEL_LIST_NO_API_KEY)

    try:
        models = await LLMClient.list_models(
            api_key=api_key,
            base_url=base_url,
            timeout=payload.timeout,
            http_proxy=payload.http_proxy,
        )
    except BaseBusinessException as e:
        detail = t(e.message, default=e.message, **e.kwargs)
        raise ParameterException(ERR_CHANNEL_MODEL_LIST_FAILED, detail=detail) from e
    except Exception as e:
        raise ParameterException(ERR_CHANNEL_MODEL_LIST_FAILED, detail=str(e)) from e

    return StandardResponse.success(
        data={"models": models},
        message=MSG_CHANNEL_MODEL_LIST_SUCCESS,
    )


@router.post("/test-chat", response_model=StandardResponse)
async def test_channel_chat(
    payload: ChannelChatTestRequest = Body(...),
    _admin: dict = Depends(check_admin_privilege),
):
    # 按选定的流式或非流式方式测试模型，记录用量并返回回复和延迟信息。
    protocol = payload.protocol
    api_key = payload.api_key
    base_url = payload.base_url
    model_id = payload.model_id

    if not protocol:
        raise ParameterException(ERR_CHANNEL_MODEL_PROTOCOL_REQUIRED)
    if protocol not in MODEL_PROTOCOLS_BY_USAGE[ModelUsage.CHAT]:
        raise ParameterException(ERR_CHANNEL_MODEL_PROTOCOL_USAGE_INVALID)
    if not base_url:
        raise ParameterException(ERR_CHANNEL_MODEL_LIST_NO_URL)
    if not api_key:
        raise ParameterException(ERR_CHANNEL_MODEL_LIST_NO_API_KEY)
    if not model_id or not model_id.strip():
        raise ParameterException(ERR_CHANNEL_CHAT_TEST_NO_MODEL_ID)
    if not payload.prompt.strip():
        raise ParameterException(ERR_CHANNEL_CHAT_TEST_PROMPT_REQUIRED)

    request_kwargs = {
        "protocol": protocol.value.lower(),
        "api_key": api_key,
        "base_url": base_url,
        "model_id": model_id.strip(),
        "messages": [InternalMessage(role=MessageRole.USER, content=payload.prompt)],
        "temperature": payload.temperature if payload.temperature is not None else 0.7,
        "max_tokens": payload.max_tokens or 0,
        "top_p": payload.top_p,
        "reasoning_effort": payload.reasoning_effort,
        "timeout": payload.timeout,
        "http_proxy": payload.http_proxy,
        "custom_headers": payload.advanced_settings.custom_headers,
        "tool_call_placeholder": payload.advanced_settings.tool_call_placeholder,
    }
    first_char_latency_ms = None
    request_start = 0.0

    async def on_content(content: str) -> None:
        # 记录流式测试中首段非空正文到达的耗时。
        nonlocal first_char_latency_ms
        if isinstance(content, str) and content and first_char_latency_ms is None:
            first_char_latency_ms = round((perf_counter() - request_start) * 1000, 2)

    try:
        request_start = perf_counter()
        if payload.test_mode == ChannelChatTestMode.NON_STREAM:
            response = await LLMClient.generate(**request_kwargs)
            latency_ms = round((perf_counter() - request_start) * 1000, 2)
        else:
            response = await LLMClient.generate_with_stream_callback(**request_kwargs, on_content=on_content)
            total_latency_ms = round((perf_counter() - request_start) * 1000, 2)
        await record_provider_response_usage(
            response,
            usage_type=ProviderUsageType.CHANNEL_TEST,
            source=ProviderUsageSource(
                model_id=request_kwargs["model_id"],
                protocol=protocol.value.lower(),
            ),
            uid=getattr(_admin, "uid", None),
        )
        content = response.message.content
        if isinstance(content, str):
            reply = content.strip()
        else:
            reply = json.dumps(content, ensure_ascii=False) if content else ""
        if not reply:
            raise ParameterException(ERR_CHANNEL_CHAT_TEST_EMPTY_RESPONSE)
    except ParameterException:
        raise
    except BaseBusinessException as e:
        detail = t(e.message, default=e.message, **e.kwargs)
        raise ParameterException(ERR_CHANNEL_TEST_FAILED, detail=detail) from e
    except Exception as e:
        raise ParameterException(ERR_CHANNEL_TEST_FAILED, detail=str(e)) from e

    timing_data = (
        {"latency_ms": latency_ms}
        if payload.test_mode == ChannelChatTestMode.NON_STREAM
        else {
            "first_char_latency_ms": first_char_latency_ms,
            "total_latency_ms": total_latency_ms,
        }
    )
    return StandardResponse.success(
        data={"model": response.model, "reply": reply, "usage": response.usage, "test_mode": payload.test_mode.value, **timing_data},
        message=MSG_CHANNEL_CHAT_TEST_SUCCESS,
    )


@router.post("/test-image-generation", response_model=StandardResponse)
async def test_channel_image_generation(
    payload: ChannelImageGenerationTestRequest = Body(...),
    _admin: dict = Depends(check_admin_privilege),
):
    # 使用固定示例请求测试图像模型，并返回首张图片及耗时。
    api_key = payload.api_key
    base_url = payload.base_url
    model_id = payload.model_id
    protocol = payload.protocol

    if not protocol:
        raise ParameterException(ERR_CHANNEL_MODEL_PROTOCOL_REQUIRED)
    if protocol not in MODEL_PROTOCOLS_BY_USAGE[ModelUsage.IMAGE_GENERATION]:
        raise ParameterException(ERR_CHANNEL_MODEL_PROTOCOL_USAGE_INVALID)
    if not base_url:
        raise ParameterException(ERR_CHANNEL_MODEL_LIST_NO_URL)
    if not api_key:
        raise ParameterException(ERR_CHANNEL_MODEL_LIST_NO_API_KEY)
    if not model_id or not model_id.strip():
        raise ParameterException(ERR_CHANNEL_CHAT_TEST_NO_MODEL_ID)

    try:
        request_start = perf_counter()
        response = await ImageGenerationClient.generate_image(
            api_key=api_key,
            base_url=base_url,
            model_id=model_id.strip(),
            protocol=protocol.value.lower(),
            prompt="A simple red apple on a white background.",
            size=payload.size,
            n=1,
            quality=payload.quality,
            timeout=payload.timeout,
            http_proxy=payload.http_proxy,
            custom_headers=payload.advanced_settings.custom_headers,
            usage_type=ProviderUsageType.CHANNEL_TEST,
            usage_uid=getattr(_admin, "uid", None),
        )
        latency_ms = round((perf_counter() - request_start) * 1000, 2)
        images = response.get("data") if isinstance(response, dict) else None
        if not isinstance(images, list) or not images:
            raise ParameterException(ERR_CHANNEL_IMAGE_GENERATION_TEST_EMPTY_RESPONSE)
        first_image = images[0] if isinstance(images[0], dict) else {}
        if not first_image.get("url") and not first_image.get("b64_json"):
            raise ParameterException(ERR_CHANNEL_IMAGE_GENERATION_TEST_EMPTY_RESPONSE)
    except ParameterException:
        raise
    except BaseBusinessException as e:
        detail = t(e.message, default=e.message, **e.kwargs)
        raise ParameterException(ERR_CHANNEL_TEST_FAILED, detail=detail) from e
    except Exception as e:
        raise ParameterException(ERR_CHANNEL_TEST_FAILED, detail=str(e)) from e

    return StandardResponse.success(
        data={
            "model": response.get("model", model_id.strip()) if isinstance(response, dict) else model_id.strip(),
            "image": first_image,
            "latency_ms": latency_ms,
        },
        message=MSG_CHANNEL_IMAGE_GENERATION_TEST_SUCCESS,
    )


@router.post("/update", response_model=StandardResponse)
async def update_channel(
    channel_id: int,
    channel_in: ChannelUpdate,
    db: AsyncSession = Depends(get_db),
    admin: dict = Depends(check_admin_privilege),
):
    # 校验并预览渠道模型变更影响，经必要确认后同步配置引用并保存渠道。
    # 校验 model_ids 合法性（如果传入）
    if channel_in.model_ids is not None:
        channel_in.model_ids, normalization_error = _prepare_channel_model_ids(channel_in.model_ids)
        if normalization_error:
            return StandardResponse.error(code=422, message=ERR_CHANNEL_MODEL_IDS_ITEM_INVALID, **normalization_error)
        validation_error, validation_kwargs = validate_channel_model_ids(channel_in.model_ids)
        if validation_error:
            return StandardResponse.error(code=422, message=validation_error, **validation_kwargs)

    try:
        db_obj = await channel_crud.lock_for_mutation(db, channel_id=channel_id, commit=False)
        if not db_obj:
            raise ResourceNotFoundException(ERR_CHANNEL_NOT_FOUND)

        if channel_in.name and channel_in.name != db_obj.name:
            if await channel_crud.get_by_name(db, channel_in.name):
                raise ParameterException(ERR_CHANNEL_NAME_EXISTS)

        # 更新前捕获旧 model_ids，用于推断 model_id 重命名并同步到绑定的 profile
        old_model_ids = copy.deepcopy(db_obj.model_ids) if db_obj.model_ids else []
        persisted_model_ids = old_model_ids
        available_model_ids = old_model_ids
        profile_old_model_ids = old_model_ids
        pending_deletion_uids_by_model_id = {}
        pending_deletion_models = 0
        if channel_in.model_ids is not None:
            preparation = await prepare_channel_model_update(
                db,
                channel_id=channel_id,
                old_model_ids=old_model_ids,
                requested_model_ids=channel_in.model_ids,
            )
            persisted_model_ids = preparation.persisted_model_ids
            available_model_ids = preparation.available_model_ids
            profile_old_model_ids = preparation.profile_old_model_ids
            pending_deletion_uids_by_model_id = preparation.active_job_uids_by_model_id
            pending_deletion_models = preparation.newly_pending_model_count

        # 跨字段校验：所有可调用模型类型都依赖 base_url 拼接供应商接口路径。
        final_model_ids = available_model_ids if channel_in.model_ids is not None else db_obj.model_ids
        final_base_url = channel_in.base_url if "base_url" in channel_in.model_fields_set else db_obj.base_url
        try:
            validate_base_url(final_base_url, model_ids=final_model_ids)
        except ValueError as exc:
            return StandardResponse.error(code=422, message=str(exc))

        update_data = channel_in.model_dump(exclude_unset=True)
        confirm_config_impact = update_data.pop("confirm_config_impact", channel_in.confirm_config_impact)
        config_impact_token = update_data.pop("config_impact_token", channel_in.config_impact_token)
        api_key = update_data.pop("api_key", None)
        if channel_in.model_ids is not None:
            update_data["model_ids"] = persisted_model_ids
        memory_impact = MemoryOrganizationModelUpdateImpact()
        profile_impacts = {key: 0 for key in _CHANNEL_MODEL_UPDATE_PROFILE_IMPACT_KEYS}

        if channel_in.model_ids is not None:
            await assert_channel_model_identity_update_allowed(
                db,
                channel_id=channel_id,
                old_model_ids=old_model_ids,
                new_model_ids=persisted_model_ids,
                allow_adaptable_memory_organization_settings=True,
            )

            final_name = update_data.get("name", db_obj.name)
            final_is_active = update_data.get("is_active", db_obj.is_active)
            final_base_url = update_data.get("base_url", db_obj.base_url)
            final_http_proxy = update_data.get("http_proxy", db_obj.http_proxy)
            final_api_key = api_key
            if final_api_key is None:
                final_api_key = db_obj.api_key
            final_model_ids = available_model_ids

            preview_memory_impact = await adapt_memory_organization_settings_for_channel_model_update(
                db,
                channel_id=channel_id,
                channel_name=final_name,
                channel_is_active=final_is_active,
                base_url=final_base_url,
                api_key=api_key,
                api_key_loader=db_obj.get_decrypted_api_key,
                http_proxy=final_http_proxy,
                old_model_ids=old_model_ids,
                new_model_ids=final_model_ids,
                pending_deletion_uids_by_model_id=pending_deletion_uids_by_model_id,
                pending_deletion_models=pending_deletion_models,
                apply_changes=False,
            )
            profile_confirmation_fingerprints: list[str] = []
            preview_profile_impacts = await _preview_channel_model_update_impacts(
                db,
                channel_id,
                profile_old_model_ids,
                available_model_ids,
                confirmation_fingerprints=profile_confirmation_fingerprints,
            )
            has_impact = _has_channel_model_update_impact(preview_memory_impact, preview_profile_impacts)
            current_config_impact_token = _build_channel_model_update_confirmation_token(
                channel_id=channel_id,
                current_channel=db_obj,
                target_name=final_name,
                target_is_active=final_is_active,
                target_base_url=final_base_url,
                target_http_proxy=final_http_proxy,
                target_api_key=final_api_key,
                target_model_ids=persisted_model_ids,
                memory_impact=preview_memory_impact,
                profile_impacts=preview_profile_impacts,
                profile_confirmation_fingerprints=profile_confirmation_fingerprints,
            )

            if has_impact and (not confirm_config_impact or config_impact_token != current_config_impact_token):
                return StandardResponse.success(
                    data=_build_channel_model_update_impact_data(
                        preview_memory_impact,
                        preview_profile_impacts,
                        requires_confirmation=True,
                        config_impact_token=current_config_impact_token,
                    ),
                    message=MSG_CHANNEL_UPDATE_CONFIRMATION_REQUIRED,
                )

            memory_impact = preview_memory_impact
            profile_impacts = preview_profile_impacts
            if has_impact:
                memory_impact = await adapt_memory_organization_settings_for_channel_model_update(
                    db,
                    channel_id=channel_id,
                    channel_name=final_name,
                    channel_is_active=final_is_active,
                    base_url=final_base_url,
                    api_key=api_key,
                    api_key_loader=db_obj.get_decrypted_api_key,
                    http_proxy=final_http_proxy,
                    old_model_ids=old_model_ids,
                    new_model_ids=final_model_ids,
                    pending_deletion_uids_by_model_id=pending_deletion_uids_by_model_id,
                    pending_deletion_models=pending_deletion_models,
                    apply_changes=True,
                )

                profile_impacts["synced_profile_rules"] = await _sync_channel_model_id_renames(
                    db,
                    channel_id,
                    profile_old_model_ids,
                    available_model_ids,
                )
                profile_impacts["synced_audit_refs"] = await _sync_audit_model_id_renames(
                    db,
                    channel_id,
                    profile_old_model_ids,
                    available_model_ids,
                )
                profile_impacts["removed_profile_rules"] = await _remove_unavailable_channel_rules(
                    db,
                    channel_id,
                    available_model_ids,
                )
                profile_impacts["cleared_audit_refs"] = await _clear_unavailable_audit_model_refs(
                    db,
                    channel_id,
                    available_model_ids,
                )

        for field, value in update_data.items():
            setattr(db_obj, field, value)
        try:
            validate_base_url(db_obj.base_url, model_ids=db_obj.model_ids)
        except ValueError as exc:
            await db.rollback()
            return StandardResponse.error(code=422, message=str(exc))
        if api_key is not None:
            db_obj.set_api_key_plaintext(api_key)

        db.add(db_obj)
        await db.flush()
        await db.refresh(db_obj)

        await db.commit()
        await db.refresh(db_obj)
    except Exception:
        await db.rollback()
        raise

    response_data = _build_channel_model_update_impact_data(
        memory_impact,
        profile_impacts,
        requires_confirmation=False,
    )
    response_data["channel"] = ChannelResponse.model_validate(db_obj)
    return StandardResponse.success(
        data=response_data,
        message=MSG_CHANNEL_UPDATED,
    )


@router.post("/delete")
async def delete_channel(
    channel_id: int,
    db: AsyncSession = Depends(get_db),
    admin: dict = Depends(check_admin_privilege),
):
    # 复核渠道引用约束，清理失效 Profile 规则和审计引用后删除渠道。
    try:
        db_obj = await channel_crud.lock_for_mutation(db, channel_id=channel_id, commit=False)
        if not db_obj:
            raise ResourceNotFoundException(ERR_CHANNEL_NOT_FOUND)

        await assert_channel_not_referenced(db, channel_id=channel_id)

        removed_profile_rules = await _remove_unavailable_channel_rules(db, channel_id, [])
        cleared_audit_refs = await _clear_unavailable_audit_model_refs(db, channel_id, [])
        await db.delete(db_obj)
        await db.commit()
    except Exception:
        await db.rollback()
        raise

    return StandardResponse.success(
        data={"removed_profile_rules": removed_profile_rules, "cleared_audit_refs": cleared_audit_refs},
        message=MSG_CHANNEL_DELETED,
    )


@router.post("/test-embedding-dimension")
async def test_embedding_dimension(
    channel_id: int,
    model_id: str,
    db: AsyncSession = Depends(get_db),
    admin: dict = Depends(check_admin_privilege),
):
    """自动检测嵌入模型的输出维度。"""
    db_obj = await channel_crud.get(db, channel_id)
    if not db_obj:
        raise ResourceNotFoundException(ERR_CHANNEL_NOT_FOUND)

    if not db_obj.base_url:
        raise ParameterException(ERR_CHANNEL_TEST_NO_URL)

    model_entry = next(
        (item for item in db_obj.model_ids or [] if item.get("model_id") == model_id and str(item.get("usage")) == ModelUsage.EMBEDDING.value and item.get("is_enabled", True)),
        None,
    )
    if model_entry is None:
        raise ParameterException(ERR_CHANNEL_MODEL_NOT_FOUND)

    protocol = resolve_model_protocol(model_entry)
    try:
        embedding_response = await EmbeddingClient.get_embeddings(
            api_key=db_obj.get_decrypted_api_key(),
            base_url=db_obj.base_url,
            model_id=model_id,
            input_texts=["dimension test"],
            protocol=protocol,
            http_proxy=get_channel_http_proxy(db_obj),
            custom_headers=get_model_custom_headers(model_entry),
            usage_source=ProviderUsageSource.from_channel(db_obj, model_id=model_id, protocol=protocol),
        )
        if "data" in embedding_response and len(embedding_response["data"]) > 0:
            dimension = len(embedding_response["data"][0]["embedding"])
            return StandardResponse.success(
                data={"dimension": dimension},
                message=MSG_CHANNEL_TEST_SUCCESS,
                dim=dimension,
            )
        else:
            raise ParameterException(ERR_CHANNEL_TEST_DIMENSION_ERROR)
    except ParameterException:
        raise
    except BaseBusinessException as e:
        detail = t(e.message, default=e.message, **e.kwargs)
        raise ParameterException(ERR_CHANNEL_TEST_FAILED, detail=detail) from e
    except Exception as e:
        raise ParameterException(ERR_CHANNEL_TEST_FAILED, detail=str(e)) from e
