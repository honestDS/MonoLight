import asyncio
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlmodel import select

import app.core.security as security
from app.api.v1 import system
from app.core.constants import ERR_ONLY_ADMIN_ALLOWED, ERR_UNAUTHORIZED
from app.core.crud.system.setting import system_setting_crud
from app.core.i18n import t
from app.handler import register_handlers
from app.models.system_setting import SystemSetting
from app.models.user import User
from app.providers.database import get_db

TEST_PASSWORD = "integration-password"
TEST_JWT_SECRET = "system-settings-integration-jwt-secret"
SETTINGS_PATH = "/api/v1/system/settings"

RUNTIME_KEYS = (
    "log_locale",
    "log_redaction_enabled",
    "log_retention_days",
    "log_max_entries",
    "temp_dir_max_size_mb",
    "llm_request_max_size_mb",
    "audit_retention_days",
    "audit_report_email",
    "agent_work_max_concurrency",
    "subagent_retention_limit",
    "show_error_details",
    "custom_error_message",
)


@pytest.fixture(scope="module")
def password_hash() -> str:
    return security.get_password_hash(TEST_PASSWORD)


@pytest_asyncio.fixture
async def seed_data(
    setup_session_factory: async_sessionmaker[AsyncSession],
    password_hash: str,
) -> None:
    async with setup_session_factory() as session:
        session.add_all(
            [
                User(uid="admin", username="admin", is_active=True, is_superuser=True, hashed_password=password_hash),
                User(uid="user-a", username="user-a", is_active=True, is_superuser=False, hashed_password=password_hash),
                User(uid="disabled", username="disabled", is_active=False, is_superuser=False, hashed_password=password_hash),
                SystemSetting(key="log_locale", value="en-US"),
                SystemSetting(key="temp_dir_max_size_mb", value="2048"),
                SystemSetting(key="audit_retention_days", value="180"),
                SystemSetting(key="audit_report_email", value="initial@example.com"),
                SystemSetting(key="agent_work_max_concurrency", value="8"),
            ]
        )
        await session.commit()


@pytest_asyncio.fixture
async def api_app(
    seed_data: None,
    setup_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[FastAPI]:
    monkeypatch.setattr(security, "AsyncSessionLocal", setup_session_factory)
    monkeypatch.setattr(security, "get_jwt_secret_key", lambda: TEST_JWT_SECRET)

    app = FastAPI()
    register_handlers(app)
    app.include_router(system.router, prefix="/api/v1")

    async def override_get_db() -> AsyncIterator[AsyncSession]:
        async with setup_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    yield app


async def _settings_snapshot(setup_session_factory: async_sessionmaker[AsyncSession]) -> tuple[tuple[Any, ...], ...]:
    async with setup_session_factory() as session:
        result = await session.execute(select(SystemSetting).order_by(SystemSetting.id))
        return tuple((item.id, item.key, item.value) for item in result.scalars().all())


async def _error_display_snapshot(setup_session_factory: async_sessionmaker[AsyncSession]) -> dict[str, str]:
    result: dict[str, str] = {}
    for _, key, value in await _settings_snapshot(setup_session_factory):
        if key in {"show_error_details", "custom_error_message"}:
            result[key] = value
    return result


def _token(username: str, **claims: Any) -> str:
    return security.create_access_token(data={"sub": username, **claims})


async def _request(
    client: httpx.AsyncClient,
    method: str,
    *,
    token: str | None = None,
    json: dict[str, Any] | None = None,
    params: dict[str, str] | None = None,
) -> httpx.Response:
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    return await client.request(method, SETTINGS_PATH, headers=headers, json=json, params=params)


def _assert_error(response: httpx.Response, code: int, message: str) -> None:
    payload = response.json()
    assert response.status_code == code
    assert set(payload) == {"code", "message", "data"}
    assert payload["code"] == code
    assert payload["message"] == message
    assert payload["data"] is None


VALID_SETTINGS = {
    "log_locale": "en",
    "log_redaction_enabled": True,
    "log_retention_days": 14,
    "log_max_entries": 250000,
    "temp_dir_max_size_mb": 3072,
    "llm_request_max_size_mb": 64,
    "audit_retention_days": 365,
    "audit_report_email": "updated@example.com",
    "agent_work_max_concurrency": 12,
    "subagent_retention_limit": 200,
    "show_error_details": True,
    "custom_error_message": "Configured custom error",
}

INVALID_LLM_REQUEST_MAX_SIZE_VALUES = (0, -1, 1025, 1.5, None, "invalid")
INVALID_STORED_LLM_REQUEST_MAX_SIZE_VALUES = ("-1", "0", "1025", "invalid")
INVALID_AGENT_WORK_MAX_CONCURRENCY_VALUES = (0, 101, None, 1.5, "invalid")
INVALID_SUBAGENT_RETENTION_LIMIT_VALUES = (0, -1, 1000001, 1.5, True, False, None, "200")
INVALID_STORED_SUBAGENT_RETENTION_LIMIT_VALUES = ("0", "-1", "1000001", "invalid")
INVALID_LOG_RETENTION_SETTINGS = (
    ("log_retention_days", 0),
    ("log_retention_days", -1),
    ("log_retention_days", 3651),
    ("log_retention_days", 1.5),
    ("log_retention_days", True),
    ("log_retention_days", False),
    ("log_retention_days", None),
    ("log_retention_days", "14"),
    ("log_max_entries", 0),
    ("log_max_entries", -1),
    ("log_max_entries", 1000001),
    ("log_max_entries", 1.5),
    ("log_max_entries", True),
    ("log_max_entries", False),
    ("log_max_entries", None),
    ("log_max_entries", "250000"),
)


FORBIDDEN_REQUESTS = (
    {"id": "normal-get", "method": "GET", "token_claims": {}, "json": None, "params": None},
    {"id": "normal-valid-post", "method": "POST", "token_claims": {}, "json": VALID_SETTINGS, "params": None},
    {
        "id": "forged-superuser-get",
        "method": "GET",
        "token_claims": {"is_superuser": True},
        "json": None,
        "params": {"uid": "admin", "role": "admin"},
    },
    {
        "id": "forged-superuser-valid-post",
        "method": "POST",
        "token_claims": {"is_superuser": True},
        "json": VALID_SETTINGS,
        "params": {"uid": "admin", "role": "admin"},
    },
)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", FORBIDDEN_REQUESTS, ids=lambda case: case["id"])
async def test_non_superuser_cannot_read_or_write_system_settings(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    case: dict[str, Any],
) -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        before = await _settings_snapshot(setup_session_factory)
        response = await _request(
            client,
            case["method"],
            token=_token("user-a", **case["token_claims"]),
            json=case["json"],
            params=case["params"],
        )
        _assert_error(response, 403, t(ERR_ONLY_ADMIN_ALLOWED))
        assert await _settings_snapshot(setup_session_factory) == before


UNAUTHORIZED_CREDENTIALS = ("missing", "invalid", "expired", "disabled")
UNAUTHORIZED_REQUESTS = (
    {"id": "get", "method": "GET", "json": None},
    {"id": "post", "method": "POST", "json": VALID_SETTINGS},
)


@pytest.mark.asyncio
@pytest.mark.parametrize("credential", UNAUTHORIZED_CREDENTIALS)
@pytest.mark.parametrize("case", UNAUTHORIZED_REQUESTS, ids=lambda case: case["id"])
async def test_system_settings_rejects_unauthorized_credentials_without_changes(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    credential: str,
    case: dict[str, Any],
) -> None:
    if credential == "missing":
        token = None
    elif credential == "invalid":
        token = "not-a-valid-jwt"
    elif credential == "expired":
        token = security.create_access_token(data={"sub": "user-a"}, expires_delta=timedelta(seconds=-1))
    else:
        token = _token("disabled")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        before = await _settings_snapshot(setup_session_factory)
        response = await _request(client, case["method"], token=token, json=case["json"])
        _assert_error(response, 401, t(ERR_UNAUTHORIZED))
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
async def test_superuser_reads_updates_and_persists_normalized_system_settings(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = _token("admin")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        initial = await client.get(SETTINGS_PATH, headers={"Authorization": f"Bearer {token}"})
        assert initial.status_code == 200
        assert initial.json()["code"] == 200
        assert initial.json()["data"] == {
            "log_locale": "en",
            "log_redaction_enabled": False,
            "show_error_details": True,
            "custom_error_message": "",
            "log_retention_days": 7,
            "log_max_entries": 100000,
            "temp_dir_max_size_mb": 2048,
            "llm_request_max_size_mb": 32,
            "audit_retention_days": 180,
            "audit_report_email": "initial@example.com",
            "agent_work_max_concurrency": 8,
            "subagent_retention_limit": 100,
        }

        updated = await client.post(
            SETTINGS_PATH,
            headers={"Authorization": f"Bearer {token}"},
            json={
                "log_locale": " EN-US ",
                "log_redaction_enabled": True,
                "log_retention_days": 14,
                "log_max_entries": 250000,
                "temp_dir_max_size_mb": 3072,
                "llm_request_max_size_mb": 64,
                "audit_retention_days": 365,
                "audit_report_email": "  updated@example.com  ",
                "agent_work_max_concurrency": 12,
                "subagent_retention_limit": 200,
                "custom_error_message": "Configured custom error",
            },
        )
        assert updated.status_code == 200
        assert updated.json()["code"] == 200
        assert updated.json()["data"] == VALID_SETTINGS

        persisted = {key: value for _, key, value in await _settings_snapshot(setup_session_factory) if key in RUNTIME_KEYS}
        assert persisted == {
            "log_locale": "en",
            "log_redaction_enabled": "true",
            "log_retention_days": "14",
            "log_max_entries": "250000",
            "temp_dir_max_size_mb": "3072",
            "llm_request_max_size_mb": "64",
            "audit_retention_days": "365",
            "audit_report_email": "updated@example.com",
            "agent_work_max_concurrency": "12",
            "subagent_retention_limit": "200",
            "custom_error_message": "Configured custom error",
        }

        after = await client.get(SETTINGS_PATH, headers={"Authorization": f"Bearer {token}"})
        assert after.status_code == 200
        assert after.json()["code"] == 200
        assert after.json()["data"] == VALID_SETTINGS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting_key", "value"),
    (
        ("log_retention_days", 1),
        ("log_retention_days", 3650),
        ("log_max_entries", 1),
        ("log_max_entries", 1000000),
    ),
)
async def test_superuser_persists_log_retention_boundaries(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    setting_key: str,
    value: int,
) -> None:
    token = _token("admin")
    payload = {**VALID_SETTINGS, setting_key: value}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        updated = await _request(client, "POST", token=token, json=payload)
        assert updated.status_code == 200
        assert updated.json()["code"] == 200
        assert updated.json()["data"] == payload

        persisted = {key: stored_value for _, key, stored_value in await _settings_snapshot(setup_session_factory) if key == setting_key}
        assert persisted == {setting_key: str(value)}

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert read_back.json()["code"] == 200
        assert read_back.json()["data"][setting_key] == value


@pytest.mark.asyncio
@pytest.mark.parametrize(("setting_key", "invalid_value"), INVALID_LOG_RETENTION_SETTINGS)
async def test_superuser_rejects_invalid_log_retention_settings_without_changes(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    setting_key: str,
    invalid_value: Any,
) -> None:
    token = _token("admin")
    payload = {**VALID_SETTINGS, setting_key: invalid_value}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        before = await _settings_snapshot(setup_session_factory)
        response = await _request(client, "POST", token=token, json=payload)
        assert response.status_code == 422
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "omitted_keys",
    (
        ("log_retention_days",),
        ("log_max_entries",),
        ("log_retention_days", "log_max_entries"),
    ),
)
async def test_omitting_log_retention_settings_preserves_existing_values(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    omitted_keys: tuple[str, ...],
) -> None:
    token = _token("admin")
    existing_values = {"log_retention_days": 21, "log_max_entries": 300000}
    async with setup_session_factory() as session:
        session.add_all(SystemSetting(key=key, value=str(value)) for key, value in existing_values.items())
        await session.commit()

    payload = {key: value for key, value in VALID_SETTINGS.items() if key not in omitted_keys}
    expected_values = {key: existing_values[key] if key in omitted_keys else VALID_SETTINGS[key] for key in existing_values}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        updated = await _request(client, "POST", token=token, json=payload)
        assert updated.status_code == 200
        assert updated.json()["code"] == 200
        assert {key: updated.json()["data"][key] for key in expected_values} == expected_values

        persisted = {key: stored_value for _, key, stored_value in await _settings_snapshot(setup_session_factory) if key in expected_values}
        assert persisted == {key: str(value) for key, value in expected_values.items()}

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert read_back.json()["code"] == 200
        assert {key: read_back.json()["data"][key] for key in expected_values} == expected_values


@pytest.mark.asyncio
@pytest.mark.parametrize("value", (1, 1000000))
async def test_superuser_persists_subagent_retention_limit_boundaries(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    value: int,
) -> None:
    token = _token("admin")
    payload = {**VALID_SETTINGS, "subagent_retention_limit": value}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        updated = await _request(client, "POST", token=token, json=payload)
        assert updated.status_code == 200
        assert updated.json()["code"] == 200
        assert updated.json()["data"] == payload

        persisted = {key: stored_value for _, key, stored_value in await _settings_snapshot(setup_session_factory) if key == "subagent_retention_limit"}
        assert persisted == {"subagent_retention_limit": str(value)}

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert read_back.json()["code"] == 200
        assert read_back.json()["data"] == payload


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_value", INVALID_SUBAGENT_RETENTION_LIMIT_VALUES)
async def test_superuser_rejects_invalid_subagent_retention_limit_without_changes(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    invalid_value: Any,
) -> None:
    token = _token("admin")
    payload = {**VALID_SETTINGS, "subagent_retention_limit": invalid_value}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        before = await _settings_snapshot(setup_session_factory)
        response = await _request(client, "POST", token=token, json=payload)
        assert response.status_code == 422
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
async def test_omitting_subagent_retention_limit_preserves_existing_value(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = _token("admin")
    async with setup_session_factory() as session:
        session.add(SystemSetting(key="subagent_retention_limit", value="321"))
        await session.commit()

    payload = {key: value for key, value in VALID_SETTINGS.items() if key != "subagent_retention_limit"}
    expected = {**payload, "subagent_retention_limit": 321}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        updated = await _request(client, "POST", token=token, json=payload)
        assert updated.status_code == 200
        assert updated.json()["code"] == 200
        assert updated.json()["data"] == expected

        persisted = {key: stored_value for _, key, stored_value in await _settings_snapshot(setup_session_factory) if key == "subagent_retention_limit"}
        assert persisted == {"subagent_retention_limit": "321"}

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert read_back.json()["code"] == 200
        assert read_back.json()["data"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_value", INVALID_STORED_SUBAGENT_RETENTION_LIMIT_VALUES)
async def test_invalid_stored_subagent_retention_limit_falls_back_without_mutation(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    stored_value: str,
) -> None:
    async with setup_session_factory() as session:
        session.add(SystemSetting(key="subagent_retention_limit", value=stored_value))
        await session.commit()

    token = _token("admin")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        before = await _settings_snapshot(setup_session_factory)
        response = await _request(client, "GET", token=token)
        assert response.status_code == 200
        assert response.json()["code"] == 200
        assert response.json()["data"]["subagent_retention_limit"] == 100
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("value", (1, 100))
async def test_superuser_persists_agent_work_max_concurrency_boundaries(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    value: int,
) -> None:
    token = _token("admin")
    payload = {**VALID_SETTINGS, "agent_work_max_concurrency": value}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        updated = await _request(client, "POST", token=token, json=payload)
        assert updated.status_code == 200
        assert updated.json()["code"] == 200
        assert updated.json()["data"] == payload

        persisted = {key: stored_value for _, key, stored_value in await _settings_snapshot(setup_session_factory) if "concurrency" in key}
        assert persisted == {"agent_work_max_concurrency": str(value)}

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert read_back.json()["code"] == 200
        assert read_back.json()["data"] == payload


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_value", INVALID_AGENT_WORK_MAX_CONCURRENCY_VALUES)
async def test_superuser_rejects_invalid_agent_work_max_concurrency_without_changes(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    invalid_value: Any,
) -> None:
    token = _token("admin")
    payload = {**VALID_SETTINGS, "agent_work_max_concurrency": invalid_value}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        before = await _settings_snapshot(setup_session_factory)
        response = await _request(client, "POST", token=token, json=payload)
        assert response.status_code == 422
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
async def test_superuser_can_disable_log_redaction_and_persists_false(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = _token("admin")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        enabled = await _request(client, "POST", token=token, json=VALID_SETTINGS)
        assert enabled.status_code == 200
        assert enabled.json()["data"]["log_redaction_enabled"] is True

        disabled_payload = {**VALID_SETTINGS, "log_redaction_enabled": False}
        disabled = await _request(client, "POST", token=token, json=disabled_payload)
        assert disabled.status_code == 200
        assert disabled.json()["code"] == 200
        assert disabled.json()["data"] == disabled_payload

        persisted = {key: value for _, key, value in await _settings_snapshot(setup_session_factory) if key in RUNTIME_KEYS}
        assert persisted["log_redaction_enabled"] == "false"

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert read_back.json()["data"]["log_redaction_enabled"] is False


@pytest.mark.asyncio
async def test_omitting_log_redaction_enabled_uses_false_default(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = _token("admin")
    payload = {key: value for key, value in VALID_SETTINGS.items() if key != "log_redaction_enabled"}
    expected = {**payload, "log_redaction_enabled": False}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        updated = await _request(client, "POST", token=token, json=payload)
        assert updated.status_code == 200
        assert updated.json()["code"] == 200
        assert updated.json()["data"] == expected

        persisted = {key: value for _, key, value in await _settings_snapshot(setup_session_factory) if key in RUNTIME_KEYS}
        assert persisted["log_redaction_enabled"] == "false"

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert read_back.json()["data"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_value", (None, 0, 1, "true", "false", [], {}))
async def test_superuser_rejects_invalid_log_redaction_enabled_without_changes(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    invalid_value: Any,
) -> None:
    token = _token("admin")
    payload = {**VALID_SETTINGS, "log_redaction_enabled": invalid_value}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        before = await _settings_snapshot(setup_session_factory)
        response = await _request(client, "POST", token=token, json=payload)
        assert response.status_code == 422
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_value", "expected"),
    (("true", True), ("TRUE", True), ("false", False), ("invalid", False), ("1", False)),
)
async def test_stored_log_redaction_enabled_is_parsed_consistently_without_mutation(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    stored_value: str,
    expected: bool,
) -> None:
    async with setup_session_factory() as session:
        session.add(SystemSetting(key="log_redaction_enabled", value=stored_value))
        await session.commit()
        before = await _settings_snapshot(setup_session_factory)
        getter_value = await system_setting_crud.get_log_redaction_enabled(session)

    assert getter_value is expected
    token = _token("admin")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        response = await _request(client, "GET", token=token)
        assert response.status_code == 200
        assert response.json()["code"] == 200
        assert response.json()["data"]["log_redaction_enabled"] is getter_value
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
async def test_error_display_settings_round_trip_and_omitted_updates_preserve_values(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = _token("admin")
    message = "  First line\nSecond line\nThird line  "
    normalized_message = "First line\nSecond line\nThird line"
    error_display = {"show_error_details": False, "custom_error_message": normalized_message}
    other_settings = {}
    for key, value in VALID_SETTINGS.items():
        if key not in {"show_error_details", "custom_error_message"}:
            other_settings[key] = value

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        saved = await _request(
            client,
            "POST",
            token=token,
            json={**other_settings, "show_error_details": False, "custom_error_message": message},
        )
        assert saved.status_code == 200
        assert saved.json()["code"] == 200
        assert {key: saved.json()["data"][key] for key in error_display} == error_display

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert {key: read_back.json()["data"][key] for key in error_display} == error_display

        async with setup_session_factory() as session:
            result = await session.execute(select(SystemSetting.key, SystemSetting.value).where(SystemSetting.key.in_(tuple(error_display))))
            persisted = dict(result.all())
            assert persisted == {"show_error_details": "false", "custom_error_message": normalized_message}
            crud_settings = await system_setting_crud.get_error_display_settings(session)
            assert crud_settings.model_dump() == error_display

        omitted_update = await _request(client, "POST", token=token, json=other_settings)
        assert omitted_update.status_code == 200
        assert {key: omitted_update.json()["data"][key] for key in error_display} == error_display
        persisted_after_omission = {}
        for _, key, value in await _settings_snapshot(setup_session_factory):
            if key in error_display:
                persisted_after_omission[key] = value
        assert persisted_after_omission == {"show_error_details": "false", "custom_error_message": normalized_message}

        reenabled = await _request(
            client,
            "POST",
            token=token,
            json={**other_settings, "show_error_details": True},
        )
        assert reenabled.status_code == 200
        assert reenabled.json()["data"]["show_error_details"] is True
        assert reenabled.json()["data"]["custom_error_message"] == normalized_message

        read_after_reenable = await _request(client, "GET", token=token)
        assert read_after_reenable.status_code == 200
        assert read_after_reenable.json()["data"]["show_error_details"] is True
        assert read_after_reenable.json()["data"]["custom_error_message"] == normalized_message


@pytest.mark.asyncio
async def test_superuser_accepts_500_character_custom_error_message(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = _token("admin")
    message = "x" * 500
    payload = {**VALID_SETTINGS, "custom_error_message": message}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        updated = await _request(client, "POST", token=token, json=payload)
        assert updated.status_code == 200
        assert updated.json()["code"] == 200
        assert updated.json()["data"] == payload

        persisted = {}
        for _, key, value in await _settings_snapshot(setup_session_factory):
            if key in {"show_error_details", "custom_error_message"}:
                persisted[key] = value
        assert persisted == {"show_error_details": "true", "custom_error_message": message}


@pytest.mark.asyncio
async def test_superuser_can_update_log_retention_without_error_display_fields(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = _token("admin")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        initial = await _request(client, "GET", token=token)
        assert initial.status_code == 200
        assert initial.json()["data"]["show_error_details"] is True
        assert initial.json()["data"]["custom_error_message"] == ""

        updated = await _request(
            client,
            "POST",
            token=token,
            json={"log_retention_days": 14, "log_max_entries": 200000},
        )
        assert updated.status_code == 200
        assert updated.json()["code"] == 200
        assert updated.json()["data"]["show_error_details"] is True
        assert updated.json()["data"]["custom_error_message"] == ""
        assert updated.json()["data"]["log_retention_days"] == 14
        assert updated.json()["data"]["log_max_entries"] == 200000
        assert await _error_display_snapshot(setup_session_factory) == {}

        persisted = {}
        for _, key, value in await _settings_snapshot(setup_session_factory):
            if key in {"log_retention_days", "log_max_entries"}:
                persisted[key] = value
        assert persisted == {"log_retention_days": "14", "log_max_entries": "200000"}

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert read_back.json()["data"]["show_error_details"] is True
        assert read_back.json()["data"]["custom_error_message"] == ""
        assert read_back.json()["data"]["log_retention_days"] == 14
        assert read_back.json()["data"]["log_max_entries"] == 200000

        before_invalid_update = await _settings_snapshot(setup_session_factory)
        invalid = await _request(
            client,
            "POST",
            token=token,
            json={"show_error_details": False, "custom_error_message": ""},
        )
        assert invalid.status_code == 422
        assert await _settings_snapshot(setup_session_factory) == before_invalid_update


@pytest.mark.asyncio
@pytest.mark.parametrize("disable_first", (True, False))
async def test_concurrent_error_display_updates_preserve_valid_settings(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    disable_first: bool,
) -> None:
    token = _token("admin")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        baseline = await _request(
            client,
            "POST",
            token=token,
            json={"show_error_details": True, "custom_error_message": "Existing custom error"},
        )
        assert baseline.status_code == 200

        disable_request = _request(client, "POST", token=token, json={"show_error_details": False})
        clear_request = _request(client, "POST", token=token, json={"custom_error_message": ""})
        requests = [clear_request, disable_request]
        if disable_first:
            requests = [disable_request, clear_request]
        responses = await asyncio.gather(*requests)
        for response in responses:
            assert response.status_code in (200, 422)

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        settings = read_back.json()["data"]
        persisted = await _error_display_snapshot(setup_session_factory)
        show_error_details = settings["show_error_details"]
        custom_error_message = settings["custom_error_message"]
        assert persisted["show_error_details"] == str(show_error_details).lower()
        assert persisted["custom_error_message"] == custom_error_message
        assert show_error_details or bool(custom_error_message.strip())


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ("", " \t\n ", "\u3000"))
async def test_superuser_rejects_empty_custom_error_message_without_changes(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    value: str,
) -> None:
    token = _token("admin")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        before = await _settings_snapshot(setup_session_factory)
        response = await _request(
            client,
            "POST",
            token=token,
            json={"show_error_details": False, "custom_error_message": value},
        )
        assert response.status_code == 422
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
async def test_superuser_cannot_disable_error_details_without_custom_message(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = _token("admin")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        before = await _settings_snapshot(setup_session_factory)
        response = await _request(client, "POST", token=token, json={"show_error_details": False})
        assert response.status_code == 422
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
async def test_superuser_can_enable_error_details_with_empty_custom_message(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = _token("admin")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        enabled = await _request(client, "POST", token=token, json={"show_error_details": True})
        assert enabled.status_code == 200
        assert enabled.json()["code"] == 200
        assert enabled.json()["data"]["show_error_details"] is True
        assert enabled.json()["data"]["custom_error_message"] == ""

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert read_back.json()["data"]["show_error_details"] is True
        assert read_back.json()["data"]["custom_error_message"] == ""

        before = await _settings_snapshot(setup_session_factory)
        disabled = await _request(client, "POST", token=token, json={"show_error_details": False})
        assert disabled.status_code == 422
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_show_error_details", (True, False))
@pytest.mark.parametrize("empty_value", ("", " \t\n ", "\u3000"))
async def test_superuser_clears_custom_error_message_without_losing_enabled_setting(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    initial_show_error_details: bool,
    empty_value: str,
) -> None:
    token = _token("admin")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        initial = await _request(
            client,
            "POST",
            token=token,
            json={"show_error_details": initial_show_error_details, "custom_error_message": "Existing custom error"},
        )
        assert initial.status_code == 200

        cleared = await _request(
            client,
            "POST",
            token=token,
            json={"show_error_details": True, "custom_error_message": empty_value},
        )
        assert cleared.status_code == 200
        assert cleared.json()["code"] == 200
        assert cleared.json()["data"]["show_error_details"] is True
        assert cleared.json()["data"]["custom_error_message"] == ""
        assert await _error_display_snapshot(setup_session_factory) == {
            "show_error_details": "true",
            "custom_error_message": "",
        }

        read_after_clear = await _request(client, "GET", token=token)
        assert read_after_clear.status_code == 200
        assert read_after_clear.json()["data"]["show_error_details"] is True
        assert read_after_clear.json()["data"]["custom_error_message"] == ""

        omitted_switch = await _request(client, "POST", token=token, json={"custom_error_message": empty_value})
        assert omitted_switch.status_code == 200
        assert omitted_switch.json()["data"]["show_error_details"] is True
        assert omitted_switch.json()["data"]["custom_error_message"] == ""
        assert await _error_display_snapshot(setup_session_factory) == {
            "show_error_details": "true",
            "custom_error_message": "",
        }

        other_update = await _request(client, "POST", token=token, json={"log_locale": "zh-CN"})
        assert other_update.status_code == 200
        assert other_update.json()["data"]["log_locale"] == "zh"
        assert other_update.json()["data"]["show_error_details"] is True
        assert other_update.json()["data"]["custom_error_message"] == ""
        assert await _error_display_snapshot(setup_session_factory) == {
            "show_error_details": "true",
            "custom_error_message": "",
        }

        before_disable = await _settings_snapshot(setup_session_factory)
        disabled = await _request(
            client,
            "POST",
            token=token,
            json={"show_error_details": False, "log_locale": "en"},
        )
        assert disabled.status_code == 422
        assert await _settings_snapshot(setup_session_factory) == before_disable


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting_key", "invalid_value"),
    (
        pytest.param("show_error_details", None, id="show-details-none"),
        pytest.param("show_error_details", 0, id="show-details-zero"),
        pytest.param("show_error_details", 1, id="show-details-one"),
        pytest.param("show_error_details", "false", id="show-details-string"),
        pytest.param("show_error_details", {}, id="show-details-object"),
        pytest.param("show_error_details", [], id="show-details-list"),
        pytest.param("custom_error_message", None, id="message-none"),
        pytest.param("custom_error_message", 123, id="message-number"),
        pytest.param("custom_error_message", {}, id="message-object"),
        pytest.param("custom_error_message", [], id="message-list"),
        pytest.param("custom_error_message", "x" * 501, id="message-over-limit"),
    ),
)
async def test_superuser_rejects_invalid_error_display_settings_without_changes(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    setting_key: str,
    invalid_value: Any,
) -> None:
    token = _token("admin")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        baseline = await _request(
            client,
            "POST",
            token=token,
            json={**VALID_SETTINGS, "show_error_details": False, "custom_error_message": "stored message"},
        )
        assert baseline.status_code == 200
        before = await _settings_snapshot(setup_session_factory)

        payload = {"show_error_details": True, "custom_error_message": "replacement message"}
        payload[setting_key] = invalid_value
        response = await _request(client, "POST", token=token, json=payload)
        assert response.status_code == 422
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_value", INVALID_LLM_REQUEST_MAX_SIZE_VALUES)
async def test_superuser_rejects_invalid_llm_request_max_size_without_changes(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    invalid_value: Any,
) -> None:
    token = _token("admin")
    payload = {**VALID_SETTINGS, "llm_request_max_size_mb": invalid_value}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        before = await _settings_snapshot(setup_session_factory)
        response = await _request(client, "POST", token=token, json=payload)
        assert response.status_code == 422
        assert await _settings_snapshot(setup_session_factory) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("value", (1, 1024))
async def test_superuser_persists_llm_request_max_size_boundaries(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    value: int,
) -> None:
    token = _token("admin")
    payload = {**VALID_SETTINGS, "llm_request_max_size_mb": value}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        updated = await _request(client, "POST", token=token, json=payload)
        assert updated.status_code == 200
        assert updated.json()["code"] == 200
        assert updated.json()["data"] == payload

        persisted = {key: stored_value for _, key, stored_value in await _settings_snapshot(setup_session_factory) if key in RUNTIME_KEYS}
        assert persisted["llm_request_max_size_mb"] == str(value)

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert read_back.json()["code"] == 200
        assert read_back.json()["data"] == payload


@pytest.mark.asyncio
async def test_legacy_client_omitting_llm_request_max_size_uses_default(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = _token("admin")
    payload = {key: value for key, value in VALID_SETTINGS.items() if key != "llm_request_max_size_mb"}
    expected = {**payload, "llm_request_max_size_mb": 32}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        updated = await _request(client, "POST", token=token, json=payload)
        assert updated.status_code == 200
        assert updated.json()["code"] == 200
        assert updated.json()["data"] == expected

        persisted = {key: stored_value for _, key, stored_value in await _settings_snapshot(setup_session_factory) if key in RUNTIME_KEYS}
        assert persisted["llm_request_max_size_mb"] == "32"

        read_back = await _request(client, "GET", token=token)
        assert read_back.status_code == 200
        assert read_back.json()["code"] == 200
        assert read_back.json()["data"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_value", INVALID_STORED_LLM_REQUEST_MAX_SIZE_VALUES)
async def test_invalid_stored_llm_request_max_size_falls_back_without_mutation(
    api_app: FastAPI,
    setup_session_factory: async_sessionmaker[AsyncSession],
    stored_value: str,
) -> None:
    async with setup_session_factory() as session:
        session.add(SystemSetting(key="llm_request_max_size_mb", value=stored_value))
        await session.commit()
        getter_value = await system_setting_crud.get_llm_request_max_size_mb(session)

    assert getter_value == 32
    token = _token("admin")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_app), base_url="http://test") as client:
        before = await _settings_snapshot(setup_session_factory)
        response = await _request(client, "GET", token=token)
        assert response.status_code == 200
        assert response.json()["code"] == 200
        assert response.json()["data"]["llm_request_max_size_mb"] == getter_value
        assert await _settings_snapshot(setup_session_factory) == before
