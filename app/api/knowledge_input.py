"""
为知识录入接口集中执行请求正文和上传文件的字节上限检查。
超过上限时通过公共参数异常返回错误。
"""

from collections.abc import Awaitable, Callable

from fastapi import Request, UploadFile
from fastapi.routing import APIRoute
from starlette.responses import Response

from app.core.constants import (
    ERR_KB_FILE_TOO_LARGE,
    ERR_KB_REQUEST_TOO_LARGE,
    KNOWLEDGE_FILE_MAX_BYTES,
    KNOWLEDGE_FILE_READ_CHUNK_BYTES,
    KNOWLEDGE_REQUEST_MAX_BYTES,
)
from app.core.exceptions import ParameterException


class KnowledgeInputRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        # 为原路由处理器包装知识录入正文大小检查。
        original_handler = super().get_route_handler()

        async def bounded_handler(request: Request) -> Response:
            # 有界读取 POST 请求正文并缓存，校验通过后交给原处理器。
            if request.method == "POST":
                body = bytearray()
                async for chunk in request.stream():
                    if len(body) + len(chunk) > KNOWLEDGE_REQUEST_MAX_BYTES:
                        raise ParameterException(
                            ERR_KB_REQUEST_TOO_LARGE,
                            code=413,
                            max_bytes=KNOWLEDGE_REQUEST_MAX_BYTES,
                        )
                    body.extend(chunk)
                request._body = bytes(body)

            return await original_handler(request)

        return bounded_handler


async def read_knowledge_file(file: UploadFile) -> bytes:
    # 逐块读取上传知识文件，并检查累计字节是否超过文件上限。
    content = bytearray()
    while chunk := await file.read(KNOWLEDGE_FILE_READ_CHUNK_BYTES):
        if len(content) + len(chunk) > KNOWLEDGE_FILE_MAX_BYTES:
            raise ParameterException(
                ERR_KB_FILE_TOO_LARGE,
                code=413,
                max_bytes=KNOWLEDGE_FILE_MAX_BYTES,
            )
        content.extend(chunk)
    return bytes(content)
