import json

import pytest
from starlette.responses import JSONResponse, StreamingResponse

from app.api.error_display import present_http_response
from app.models.system_setting import ErrorDisplaySettings


@pytest.mark.parametrize(
    "path",
    (
        "/api/v1/chat/sessions/history",
        "/api/v1/chat/sessions/activity",
        "/api/v1/chat/sessions/list",
    ),
)
async def test_successful_chat_read_response_preserves_original_chunks(path):
    chunks = [
        b'{\n  "history": [',
        b'\n    {"role": "assistant", "content": "already projected"}\n  ]\n}\n',
    ]
    settings = ErrorDisplaySettings(
        show_error_details=False,
        custom_error_message="Please retry later",
    )

    async def body():
        for chunk in chunks:
            yield chunk

    response = StreamingResponse(body(), media_type="application/json")
    returned = await present_http_response(
        response,
        path=path,
        settings=settings,
    )

    returned_chunks = [chunk async for chunk in returned.body_iterator]

    assert returned_chunks == chunks


async def test_error_json_on_other_path_is_projected_and_content_length_updated():
    settings = ErrorDisplaySettings(
        show_error_details=False,
        custom_error_message="Please retry later",
    )
    original = JSONResponse(
        content={
            "code": 422,
            "message": "raw provider authentication failure: secret",
            "detail": "raw private backend trace with internal diagnostics",
            "data": {"credential": "secret"},
        },
        status_code=422,
    )
    original_content_length = original.headers["content-length"]

    async def body():
        yield original.body

    response = StreamingResponse(
        body(),
        status_code=original.status_code,
        headers=dict(original.headers),
    )

    returned = await present_http_response(
        response,
        path="/api/v1/chat/completions",
        settings=settings,
    )
    returned_body = returned.body

    assert returned.status_code == 422
    assert json.loads(returned_body) == {
        "code": 422,
        "message": "Please retry later",
        "detail": "Please retry later",
        "data": None,
    }
    assert returned.headers["content-length"] == str(len(returned_body))
    assert returned.headers["content-length"] != original_content_length
