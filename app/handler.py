import os
import time

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.error_display import present_http_response
from app.core.constants import (
    ERR_DB_OPERATION_FAILED,
    ERR_FAVICON_NOT_FOUND,
    ERR_INTERNAL_SERVER_ERROR,
    ERR_REQUEST_VALIDATION_FAILED,
    ERR_VALIDATION_FAILED,
)
from app.core.crud.system.setting import system_setting_crud
from app.core.error_display import present_error_payload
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
    if os.path.exists(FAVICON_PATH):
        return FileResponse(FAVICON_PATH)
    return JSONResponse(status_code=404, content=StandardResponse.error(code=404, message=ERR_FAVICON_NOT_FOUND).model_dump())


async def sqlalchemy_exception_handler(request: Request, exc: SQLAlchemyError):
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
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return JSONResponse(status_code=exc.status_code, content=StandardResponse.error(code=exc.status_code, message=detail).model_dump())


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    detail = format_validation_errors(exc.errors())
    response = StandardResponse.error(code=422, message=ERR_VALIDATION_FAILED)
    if detail:
        response = StandardResponse.error(code=422, message=ERR_REQUEST_VALIDATION_FAILED, detail=detail)
    return JSONResponse(status_code=422, content=response.model_dump())


async def business_exception_handler(request: Request, exc: BaseBusinessException):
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
    logger.exception(
        "Unhandled exception: method={} path={} error={}",
        request.method,
        request.url.path,
        type(exc).__name__,
    )
    server_exc = ServerException(message=ERR_INTERNAL_SERVER_ERROR, cause=str(exc))
    content = StandardResponse.from_exception(server_exc).model_dump()
    settings = getattr(request.state, "error_display_settings", None)
    if settings is not None:
        content = present_error_payload(content, settings)
    return JSONResponse(status_code=500, content=content)


async def locale_middleware(request: Request, call_next):
    locale_token = set_current_locale(normalize_locale(request.query_params.get("lang") or request.headers.get("Accept-Language")))
    log_locale_token = None
    try:
        async with AsyncSessionLocal() as db:
            settings = await system_setting_crud.get_runtime_settings(db)
            request.state.error_display_settings = settings
            log_locale_token = set_system_log_locale(settings.log_locale)
        response = await call_next(request)
        return await present_http_response(response, settings, path=request.url.path)
    finally:
        if log_locale_token is not None:
            reset_system_log_locale(log_locale_token)
        reset_current_locale(locale_token)


async def root():
    return {"status": "MonoLight is running"}


def register_handlers(app: FastAPI) -> None:
    app.add_api_route("/favicon.ico", favicon, methods=["GET"], include_in_schema=False)
    app.add_exception_handler(SQLAlchemyError, sqlalchemy_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(BaseBusinessException, business_exception_handler)
    app.add_exception_handler(Exception, global_exception_handler)


def register_middlewares(app: FastAPI) -> None:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_origin_regex=r"^https?://.+$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.middleware("http")(locale_middleware)
