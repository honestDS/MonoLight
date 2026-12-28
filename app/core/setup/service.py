"""
完成首次配置所需的管理员、模型渠道、默认提示词与 Profile 创建，并协调初始化状态及访问凭证交付。
"""

import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import (
    ERR_CHANNEL_NAME_EXISTS,
    ERR_SETUP_CONFLICT,
    ERR_SETUP_STATE_UPDATE_FAILED,
    ERR_USER_NAME_EXISTS,
)
from app.core.crud.account.user import user_crud
from app.core.crud.channel.channel import channel_crud
from app.core.crud.profile.profile import profile_crud
from app.core.crud.profile.prompt import prompt_crud
from app.core.crud.system.setting import system_setting_crud
from app.core.exceptions import ParameterException, ServerException
from app.core.profile.validation import validate_channel_configs
from app.core.prompts import DEFAULT_PROMPT_CONTENT
from app.core.security import create_access_token, get_password_hash
from app.core.tools import get_configurable_tool_names
from app.models.channel import (
    ChannelCreate,
    ChannelModelItem,
    ModelUsage,
)
from app.models.profile import ProfileConfig
from app.schemas.setup import (
    SetupCompleteRequest,
    SetupCompleteResult,
)


async def complete_setup(db: AsyncSession, request: SetupCompleteRequest) -> SetupCompleteResult:
    """在同一事务中保存首次配置、清理初始化会话，并返回账号访问令牌及初始资源标识。"""
    try:
        if not await system_setting_crud.claim_setup(db):
            raise ParameterException(ERR_SETUP_CONFLICT, code=409)

        if await user_crud.get_by_username(db, request.admin.username):
            raise ParameterException(ERR_USER_NAME_EXISTS)
        if await channel_crud.get_by_name(db, request.channel.name):
            raise ParameterException(ERR_CHANNEL_NAME_EXISTS)

        admin_uid = uuid.uuid4().hex
        admin = await user_crud.create(
            db,
            obj_in=request.admin,
            update_dict={
                "uid": admin_uid,
                "hashed_password": get_password_hash(request.admin.password),
                "is_superuser": True,
                "is_active": True,
            },
            commit=False,
        )

        model_items = []
        for model in request.channel.model_ids:
            reasoning_efforts = model.reasoning_efforts if "reasoning_efforts" in model.model_fields_set else ([model.reasoning_effort] if model.reasoning_effort is not None else [])
            model_items.append(
                ChannelModelItem(
                    **model.model_dump(exclude={"reasoning_efforts"}),
                    usage=ModelUsage.CHAT,
                    reasoning_efforts=reasoning_efforts,
                )
            )
        if "reasoning_effort" in request.profile.model_fields_set:
            model_items[0].reasoning_effort = None

        channel = await channel_crud.create_with_plain_api_key(
            db,
            obj_in=ChannelCreate(
                name=request.channel.name,
                api_key=request.channel.api_key,
                base_url=request.channel.base_url,
                http_proxy=request.channel.http_proxy,
                model_ids=[model_item.model_dump(mode="json") for model_item in model_items],
            ),
            commit=False,
        )

        prompt = await prompt_crud.get_by_name(db, name="default", uid=admin.uid)
        if prompt is None:
            prompt = await prompt_crud.create(
                db,
                obj_in={"name": "default", "content": DEFAULT_PROMPT_CONTENT, "uid": admin.uid},
                commit=False,
            )

        reasoning_effort = None
        if model_items[0].reasoning_efforts:
            reasoning_effort = model_items[0].reasoning_efforts[0]
        if "reasoning_effort" in request.profile.model_fields_set:
            reasoning_effort = request.profile.reasoning_effort

        profile_config = ProfileConfig(
            channel={
                "chat_channel": {
                    "rules": [
                        {
                            "channel_id": channel.id,
                            "model_id": request.channel.model_ids[0].model_id,
                            "reasoning_effort": reasoning_effort,
                            "priority": 1,
                            "weight": 100,
                            "is_enabled": True,
                        }
                    ]
                },
                "subagent_channel": {
                    "rules": [
                        {
                            "channel_id": channel.id,
                            "model_id": request.channel.model_ids[0].model_id,
                            "reasoning_effort": reasoning_effort,
                            "priority": 1,
                            "weight": 100,
                            "is_enabled": True,
                        }
                    ]
                },
                "context_summary_channel": {
                    "rules": [
                        {
                            "channel_id": channel.id,
                            "model_id": request.channel.model_ids[0].model_id,
                            "reasoning_effort": reasoning_effort,
                            "priority": 1,
                            "weight": 100,
                            "is_enabled": True,
                        }
                    ]
                },
            },
            security={},
            tool={"enabled_tools": get_configurable_tool_names()},
            session={"goal_mode": True},
            other={"context_summary_threshold_percent": 50},
        )
        await validate_channel_configs(db, profile_config.channel.model_dump())

        profile = await profile_crud.create(
            db,
            obj_in={
                "name": request.profile.name,
                "uid": admin.uid,
                "prompt_id": prompt.id,
                "configs": profile_config.model_dump(),
                "is_default": True,
            },
            commit=False,
        )

        if not await system_setting_crud.set_setup_admin_uid(db, admin_uid=admin.uid):
            raise ServerException(ERR_SETUP_STATE_UPDATE_FAILED)
        if not await system_setting_crud.complete_setup(db):
            raise ServerException(ERR_SETUP_STATE_UPDATE_FAILED)
        await system_setting_crud.clear_setup_session_record(db)

        await db.commit()
        access_token = create_access_token({"sub": admin.username})
        return SetupCompleteResult(
            access_token=access_token,
            token_type="bearer",
            profile_id=profile.id,
            channel_id=channel.id,
        )
    except Exception:
        await db.rollback()
        raise
