"""
文件职责：装配 HTTP 中间件与公共异常处理。
将错误转换为统一响应，并维护请求语言与系统日志语言上下文。
"""

import os
import time

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.constants import (
    ERR_DB_OPERATION_FAILED,
    ERR_FAVICON_NOT_FOUND,
    ERR_INTERNAL_SERVER_ERROR,
    ERR_REQUEST_VALIDATION_FAILED,
    ERR_VALIDATION_FAILED,
)
from app.core.crud.system.setting import system_setting_crud
from app.core.exceptions import BaseBusinessException, LLMException, ServerException
from app.core.i18n.context import reset_current_locale, set_current_locale
from app.core.i18n.locale import normalize_locale
from app.core.i18n.translator import format_validation_errors
from app.core.log import get_logger, reset_system_log_locale, set_system_log_locale
from app.core.paths import FAVICON_PATH
from app.providers.database import AsyncSessionLocal
from app.schemas.response import StandardResponse

logger = get_logger(__name__)


async def favicon():
    # 提供站点图标文件，文件缺失时返回统一错误响应。
    if os.path.exists(FAVICON_PATH):
        return FileResponse(FAVICON_PATH)
    return JSONResponse(status_code=404, content=StandardResponse.error(code=404, message=ERR_FAVICON_NOT_FOUND).model_dump())


async def sqlalchemy_exception_handler(request: Request, exc: SQLAlchemyError):
    # 记录数据库异常上下文并返回统一数据库错误响应。
    orig = getattr(exc, "orig", None)
    logger.error(
        "Database operation failed: method={} path={} sqlalchemy_error={} db_error={} db_message={}",
        request.method,
        request.url.path,
        type(exc).__name__,
        type(orig).__name__ if orig is not None else None,
        str(orig) if orig is not None else None,
    )
    return JSONResponse(status_code=500, content=StandardResponse.error(code=500, message=ERR_DB_OPERATION_FAILED).model_dump())


async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    # 将 HTTP 异常转换为保留原状态码的统一错误响应。
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return JSONResponse(status_code=exc.status_code, content=StandardResponse.error(code=exc.status_code, message=detail).model_dump())


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # 将请求字段校验结果转换为可翻译的参数错误响应。
    detail = format_validation_errors(exc.errors())
    response = StandardResponse.error(code=422, message=ERR_VALIDATION_FAILED)
    if detail:
        response = StandardResponse.error(code=422, message=ERR_REQUEST_VALIDATION_FAILED, detail=detail)
    return JSONResponse(status_code=422, content=response.model_dump())


async def business_exception_handler(request: Request, exc: BaseBusinessException):
    # 转换业务异常响应，并为模型交互异常保留对话协议格式。
    if isinstance(exc, LLMException):
        ts = int(time.time())
        return JSONResponse(
            status_code=200,
            content={
                "id": f"chatcmpl-err-{ts}",
                "object": "chat.completion",
                "created": ts,
                "model": "monolight-v1",
                "choices": [{"index": 0, "message": {"role": "err", "content": exc.render_message()}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
        )
    return JSONResponse(status_code=exc.code, content=StandardResponse.from_exception(exc).model_dump())


async def global_exception_handler(request: Request, exc: Exception):
    # 记录未处理异常并返回统一服务器错误响应。
    logger.exception(
        "Unhandled exception: method={} path={} error={}",
        request.method,
        request.url.path,
        type(exc).__name__,
    )
    server_exc = ServerException(message=ERR_INTERNAL_SERVER_ERROR, cause=str(exc))
    return JSONResponse(status_code=500, content=StandardResponse.from_exception(server_exc).model_dump())


async def locale_middleware(request: Request, call_next):
    # 设置请求与系统日志语言上下文，并在请求结束后恢复。
    locale_token = set_current_locale(normalize_locale(request.query_params.get("lang") or request.headers.get("Accept-Language")))
    log_locale_token = None
    try:
        async with AsyncSessionLocal() as db:
            settings = await system_setting_crud.get_runtime_settings(db)
            log_locale_token = set_system_log_locale(settings.log_locale)
        return await call_next(request)
    finally:
        if log_locale_token is not None:
            reset_system_log_locale(log_locale_token)
        reset_current_locale(locale_token)


async def root():
    # 返回应用运行状态信息。
    return {"status": "MonoLight is running"}


def register_handlers(app: FastAPI) -> None:
    # 注册站点图标路由及各类公共异常处理器。
    app.add_api_route("/favicon.ico", favicon, methods=["GET"], include_in_schema=False)
    app.add_exception_handler(SQLAlchemyError, sqlalchemy_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(BaseBusinessException, business_exception_handler)
    app.add_exception_handler(Exception, global_exception_handler)


def register_middlewares(app: FastAPI) -> None:
    # 注册跨域访问规则与请求语言中间件。
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_origin_regex=r"^https?://.+$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.middleware("http")(locale_middleware)
