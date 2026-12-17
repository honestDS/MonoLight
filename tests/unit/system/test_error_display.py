from copy import deepcopy

import pytest

from app.core.error_display import format_user_error, present_error_payload
from app.core.i18n.context import get_current_locale, reset_current_locale, set_current_locale
from app.models.system_setting import ErrorDisplaySettings


def test_default_settings_keep_original_error_text_and_complete_payload():
    settings = ErrorDisplaySettings()
    payload = {
        "code": 503,
        "message": "provider credentials rejected",
        "detail": "upstream returned a private diagnostic",
        "data": {"token": "secret", "attempt": 2},
        "work_id": "work-17",
        "choices": [{"message": {"role": "err", "content": "raw chat error"}}],
    }

    assert settings.show_error_details is True
    assert format_user_error("original failure", settings) == "original failure"
    assert present_error_payload(payload, settings) == payload


def test_custom_multiline_error_message_is_returned_as_literal_text():
    custom_message = "ERR_GENERIC_ERROR\n{value}"
    settings = ErrorDisplaySettings(show_error_details=False, custom_error_message=custom_message)
    payload = {"type": "error", "message": "private provider error", "content": "private details"}

    assert format_user_error("private provider error", settings) == custom_message
    assert present_error_payload(payload, settings) == {
        "type": "error",
        "message": "ERR_GENERIC_ERROR\n{value}",
        "content": "ERR_GENERIC_ERROR\n{value}",
    }


@pytest.mark.parametrize("locale", ["zh", "en"])
def test_custom_error_message_is_literal_and_preserves_locale(locale):
    custom_message = "ERR_GENERIC_ERROR\n{value}"
    settings = ErrorDisplaySettings(show_error_details=False, custom_error_message=custom_message)
    payload = {"type": "error", "message": "private provider error", "content": "private details"}
    original_locale = get_current_locale()
    locale_token = set_current_locale(locale)
    try:
        assert format_user_error("private provider error", settings) == custom_message
        assert get_current_locale() == locale
        assert present_error_payload(payload, settings) == {
            "type": "error",
            "message": custom_message,
            "content": custom_message,
        }
        assert get_current_locale() == locale
    finally:
        reset_current_locale(locale_token)

    assert get_current_locale() == original_locale


def test_business_error_hides_diagnostics_and_preserves_structural_fields():
    hint = "Please retry later"
    settings = ErrorDisplaySettings(show_error_details=False, custom_error_message=hint)
    payload = {
        "code": 429,
        "message": "rate limit reached for account secret-31",
        "detail": "provider diagnostic with internal request id",
        "data": {"account": "secret-31", "provider_request_id": "request-82"},
        "error": "raw backend failure",
        "work_id": "work-17",
        "request_id": "request-82",
    }
    original = deepcopy(payload)

    expected = {
        "code": 429,
        "message": hint,
        "detail": hint,
        "data": None,
        "error": hint,
        "work_id": "work-17",
        "request_id": "request-82",
    }
    projected = present_error_payload(payload, settings)

    assert projected == expected
    assert payload == original
    assert present_error_payload(projected, settings) == expected


def test_chat_error_projection_preserves_normal_content_and_other_payload_fields():
    hint = "Please retry later"
    settings = ErrorDisplaySettings(show_error_details=False, custom_error_message=hint)
    tool_result = '{"code":500,"message":"raw tool output"}'
    payload = {
        "type": "error",
        "message": "private chat error",
        "content": "private chat content",
        "detail": "private chat details",
        "error": "private chat exception",
        "last_error": "private previous error",
        "migration_error": "private migration error",
        "organization_error": "private organization error",
        "old_collection_cleanup_error": "private cleanup error",
        "publication_job_error": "private publication error",
        "rerank_error": "private rerank error",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "err",
                    "content": "private choice error",
                    "reasoning_content": "private reasoning",
                },
                "finish_reason": "error",
            },
            {
                "index": 1,
                "message": {
                    "role": "assistant",
                    "content": "normal assistant response",
                    "provider_metadata": {"type": "error", "message": "keep provider metadata"},
                },
                "finish_reason": "stop",
            },
        ],
        "history": [
            {
                "role": "err",
                "content": "private historical error",
                "reasoning_content": "private historical reasoning",
            },
            {"role": "user", "content": "normal user text"},
            {
                "role": "assistant",
                "content": "normal historical assistant response",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"query":"keep arguments"}',
                        },
                    }
                ],
            },
            {"role": "tool", "name": "lookup", "content": tool_result},
        ],
        "messages": [
            {
                "role": "err",
                "content": "private message error",
                "reasoning_content": "private message reasoning",
            },
            {"role": "user", "content": "another normal user message"},
            {
                "role": "assistant",
                "content": "another normal assistant response",
                "configs": {"type": "error", "message": "keep message config"},
            },
            {"role": "tool", "content": tool_result},
        ],
        "items": [
            {
                "type": "proactive_reply_error",
                "message": "private proactive error",
                "content": "private proactive content",
                "error": "private proactive exception",
                "detail": "private proactive details",
                "work_id": "work-29",
            }
        ],
        "configs": {"type": "error", "message": "keep top-level config"},
        "arguments": {"type": "error", "message": "keep arguments"},
        "provider_metadata": {"type": "error", "message": "keep top-level metadata"},
        "tool_calls": [
            {
                "id": "call-2",
                "arguments": {"type": "error", "message": "keep tool arguments"},
            }
        ],
    }
    original = deepcopy(payload)

    expected = {
        "type": "error",
        "message": hint,
        "content": hint,
        "detail": hint,
        "error": hint,
        "last_error": hint,
        "migration_error": hint,
        "organization_error": hint,
        "old_collection_cleanup_error": hint,
        "publication_job_error": hint,
        "rerank_error": hint,
        "choices": [
            {
                "index": 0,
                "message": {"role": "err", "content": hint, "reasoning_content": None},
                "finish_reason": "error",
            },
            {
                "index": 1,
                "message": {
                    "role": "assistant",
                    "content": "normal assistant response",
                    "provider_metadata": {"type": "error", "message": "keep provider metadata"},
                },
                "finish_reason": "stop",
            },
        ],
        "history": [
            {"role": "err", "content": hint, "reasoning_content": None},
            {"role": "user", "content": "normal user text"},
            {
                "role": "assistant",
                "content": "normal historical assistant response",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"query":"keep arguments"}',
                        },
                    }
                ],
            },
            {"role": "tool", "name": "lookup", "content": tool_result},
        ],
        "messages": [
            {"role": "err", "content": hint, "reasoning_content": None},
            {"role": "user", "content": "another normal user message"},
            {
                "role": "assistant",
                "content": "another normal assistant response",
                "configs": {"type": "error", "message": "keep message config"},
            },
            {"role": "tool", "content": tool_result},
        ],
        "items": [
            {
                "type": "proactive_reply_error",
                "message": hint,
                "content": hint,
                "error": hint,
                "detail": hint,
                "work_id": "work-29",
            }
        ],
        "configs": {"type": "error", "message": "keep top-level config"},
        "arguments": {"type": "error", "message": "keep arguments"},
        "provider_metadata": {"type": "error", "message": "keep top-level metadata"},
        "tool_calls": [
            {
                "id": "call-2",
                "arguments": {"type": "error", "message": "keep tool arguments"},
            }
        ],
    }
    projected = present_error_payload(payload, settings)

    assert projected == expected
    assert payload == original
    assert present_error_payload(projected, settings) == expected


def test_business_error_preserves_only_safe_file_reason_and_success_blocking_reason():
    hint = "Please retry later"
    settings = ErrorDisplaySettings(show_error_details=False, custom_error_message=hint)
    file_unavailable_payload = {
        "code": 404,
        "message": "RAW",
        "data": {"reason": "file_unavailable", "message": "private trace"},
    }
    original_file_payload = deepcopy(file_unavailable_payload)

    assert present_error_payload(file_unavailable_payload, settings) == {
        "code": 404,
        "message": hint,
        "data": {"reason": "file_unavailable"},
    }
    assert file_unavailable_payload == original_file_payload

    private_error_payload = {
        "code": 404,
        "message": "RAW",
        "data": {"reason": "provider private message"},
    }
    success_payload = {
        "code": 200,
        "message": "OK",
        "data": {"blocking": {"reason": "waiting_for_subagents"}},
    }

    assert present_error_payload(private_error_payload, settings) == {
        "code": 404,
        "message": hint,
        "data": None,
    }
    assert present_error_payload(success_payload, settings) == success_payload
