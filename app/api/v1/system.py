"""
提供管理员使用的系统设置、语言选项、共享技能和日志监控接口。
通过公共配置、技能和日志服务完成管理操作，并衔接日志历史快照与实时订阅。
"""

import asyncio
import json

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.users import check_admin_privilege
from app.core import paths
from app.core.builtin_skills import restore_skill_marketplace, skill_marketplace_installed
from app.core.constants import (
    ERR_SKILL_ACCESS_FAILED,
    MSG_LOG_LIST_SUCCESS,
    MSG_SKILL_DELETED,
    MSG_SKILL_MARKETPLACE_RESTORED,
    SKILL_PAGE_MAX_LIMIT,
)
from app.core.crud.system.log import system_log_crud
from app.core.crud.system.setting import system_setting_crud
from app.core.exceptions import ServerException
from app.core.i18n.context import reset_current_locale, set_current_locale
from app.core.i18n.locale import DEFAULT_LOCALE, get_available_locales, normalize_locale
from app.core.log import get_logger
from app.core.log.broadcaster import log_broadcaster
from app.core.skills import delete_skill, list_skills
from app.models.system_log import SystemLogResponse
from app.models.system_setting import SystemRuntimeSettings
from app.providers.database import get_db
from app.schemas.response import (
    PageData,
    StandardResponse,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/system", tags=["System Monitoring"], dependencies=[Depends(check_admin_privilege)])


@router.get("/i18n/locales", response_model=StandardResponse)
async def get_i18n_locales():
    # 返回系统默认语言与可选语言列表
    data = {
        "default": DEFAULT_LOCALE,
        "items": list(get_available_locales()),
    }
    return StandardResponse.success(data=data)


@router.get("/settings", response_model=StandardResponse[SystemRuntimeSettings])
async def get_system_settings(db: AsyncSession = Depends(get_db)):
    # 读取当前系统运行设置
    settings = await system_setting_crud.get_runtime_settings(db)
    return StandardResponse.success(data=settings)


@router.post("/settings", response_model=StandardResponse[SystemRuntimeSettings])
async def update_system_settings(settings_in: SystemRuntimeSettings, db: AsyncSession = Depends(get_db)):
    # 保存系统运行设置并返回生效配置
    settings = await system_setting_crud.update_runtime_settings(db, settings_in)
    return StandardResponse.success(data=settings)


@router.get("/skills", response_model=StandardResponse[PageData[dict]])
async def get_skills(
    page: int = Query(1, ge=1),
    size: int = Query(10, ge=1, le=SKILL_PAGE_MAX_LIMIT),
):
    # 分页列出共享技能并补充技能市场安装状态
    try:
        result = await asyncio.to_thread(
            list_skills,
            paths.SKILLS_DIR,
            offset=(page - 1) * size,
            limit=size,
        )
        marketplace_installed = await asyncio.to_thread(skill_marketplace_installed, paths.SKILLS_DIR)
    except (OSError, RuntimeError) as exc:
        raise ServerException(ERR_SKILL_ACCESS_FAILED, cause=str(exc)) from exc

    page_data = PageData(
        items=[{key: skill[key] for key in ("id", "name", "description")} for skill in result["skills"]],
        total=result["total"],
        page=page,
        size=size,
        meta={"marketplace_installed": marketplace_installed},
    )
    return StandardResponse.success(data=page_data)


@router.post("/skills/marketplace/restore", response_model=StandardResponse)
async def restore_marketplace():
    # 为管理员恢复随发布包分发的技能市场入口
    await asyncio.to_thread(restore_skill_marketplace)
    return StandardResponse.success(message=MSG_SKILL_MARKETPLACE_RESTORED)


@router.post("/skills/delete", response_model=StandardResponse)
async def remove_skill(skill_id: str = Query(..., min_length=1)):
    # 按技能标识删除共享目录中的技能
    await asyncio.to_thread(delete_skill, paths.SKILLS_DIR, skill_id)
    return StandardResponse.success(message=MSG_SKILL_DELETED)


@router.get("/logs", response_model=StandardResponse)
async def get_system_logs(
    level: str | None = Query(None, description="日志级别"),
    uid: str | None = Query(None, description="用户UID"),
    session_id: str | None = Query(None, description="会话ID"),
    page: int = Query(1, ge=1),
    size: int = Query(10, ge=1, le=1000),
    db: AsyncSession = Depends(get_db),
):
    """
    分页获取系统日志，支持按级别、用户或会话过滤。
    """
    skip = (page - 1) * size
    logs = await system_log_crud.get_multi_filtered(db, level=level, uid=uid, session_id=session_id, skip=skip, limit=size)
    total = await system_log_crud.count_filtered(db, level=level, uid=uid, session_id=session_id)

    page_data = PageData(
        items=[SystemLogResponse.model_validate(log) for log in logs],
        total=total,
        page=page,
        size=size,
    )
    return StandardResponse.success(data=page_data, message=MSG_LOG_LIST_SUCCESS)


@router.websocket("/logs/ws")
async def system_logs_websocket(
    websocket: WebSocket,
    db: AsyncSession = Depends(get_db),
):
    """
    系统日志实时监控 WebSocket 接口。
    连接后首先下发最近 100 条历史日志，随后进入实时推送模式。
    """
    # 语言上下文需在 accept 之前设置；WebSocket 的 accept 统一由 log_broadcaster.connect 内部完成，此处不再重复 accept
    lang_param = websocket.query_params.get("lang")
    locale_token = set_current_locale(normalize_locale(lang_param if lang_param is not None else ""))

    async def build_history_snapshot() -> tuple[int, dict]:
        # 按当前最高日志编号构建最近一百条的有序历史快照，供实时订阅衔接
        latest_history_id = await system_log_crud.get_latest_id(db)
        history_logs = await system_log_crud.get_recent_through_id(db, through_id=latest_history_id, limit=100)
        history_logs.reverse()

        history_payload = []
        for log in history_logs:
            extra_str = log.extra or ""
            try:
                extra_dict = json.loads(extra_str) if extra_str else {}
            except json.JSONDecodeError:
                extra_dict = {}
            history_payload.append(
                {
                    "timestamp": log.created_at.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                    "level": log.level,
                    "module": log.module,
                    "message": log.message,
                    "uid": log.uid,
                    "session_id": log.session_id,
                    "extra": extra_dict,
                }
            )
        return latest_history_id, {"type": "history", "logs": history_payload}

    try:
        # 历史快照发送与实时订阅注册由广播器串行化，避免首次连接时重复或遗漏日志。
        await log_broadcaster.connect(websocket, build_history_snapshot)

        # 保持连接，等待广播器推送（保持心跳或等待断开）
        while True:
            # 维持连接活跃，检测断开
            await websocket.receive_text()

    except WebSocketDisconnect:
        await log_broadcaster.disconnect(websocket)
    except Exception as e:
        logger.error(f"System logs WS error: {e}")
        await log_broadcaster.disconnect(websocket)
        try:
            await websocket.close()
        except Exception:
            pass
    finally:
        reset_current_locale(locale_token)
