from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.v1.chat import router as chat_router
from app.core.crud.session.session import session_crud
from app.models.session import ChatSession
from tests.integration.profiles import test_profile_management_permissions as profile_management

api_context = profile_management.api_context
encryption_key = profile_management.encryption_key

_token = profile_management._token
_create_profile = profile_management._create_profile
_update_profile = profile_management._update_profile
_set_default = profile_management._set_default
_profile_snapshot = profile_management._profile_snapshot
_assert_standard = profile_management._assert_standard
_assert_profile_success = profile_management._assert_profile_success

_SESSION_DEFAULTS = {
    "goal_mode": True,
    "max_turns": 5,
    "stream_llm_request": True,
    "enable_markdown": True,
    "show_tool_calls": True,
    "show_reasoning": True,
}
_ALTERNATE_SESSION_DEFAULTS = {
    "goal_mode": False,
    "max_turns": 11,
    "stream_llm_request": True,
    "enable_markdown": False,
    "show_tool_calls": False,
    "show_reasoning": False,
}
_REQUEST_PROFILE_DEFAULTS = {
    "goal_mode": True,
    "max_turns": 5,
    "stream_llm_request": True,
    "enable_markdown": True,
    "show_tool_calls": False,
    "show_reasoning": True,
}


@pytest.fixture
def profile_chat_api_context(
    api_context: tuple[FastAPI, async_sessionmaker[AsyncSession], dict[str | None, dict[str, int]]],
) -> tuple[FastAPI, async_sessionmaker[AsyncSession], dict[str | None, dict[str, int]]]:
    app, session_factory, profile_ids = api_context
    app.include_router(chat_router, prefix="/api/v1")
    return app, session_factory, profile_ids


async def _profile_configs_for_source(
    session_factory: async_sessionmaker[AsyncSession],
    source_profile_id: int,
) -> dict[str, Any]:
    profiles = await _profile_snapshot(session_factory)
    source_profile = next(profile for profile in profiles if profile["id"] == source_profile_id)
    channel_id = source_profile["configs"]["channel"]["chat_channel"]["rules"][0]["channel_id"]
    return profile_management._profile_configs(channel_id)


async def _create_profile_with_session_defaults(
    client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    source_profile_id: int,
    *,
    name: str,
    session_defaults: dict[str, Any],
) -> dict[str, Any]:
    configs = await _profile_configs_for_source(session_factory, source_profile_id)
    configs["session"] = dict(session_defaults)
    response = await _create_profile(
        client,
        _token("user-a"),
        {"name": name, "configs": configs},
    )
    return _assert_profile_success(response)


async def _new_http_session(
    client: httpx.AsyncClient,
    token: str,
    **settings: Any,
) -> str:
    response = await client.post(
        "/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={"message": "create a session", **settings},
    )
    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "new_session"
    session_id = choice["message"]["content"]
    assert isinstance(session_id, str) and session_id
    return session_id


def _persisted_session_settings(session: ChatSession) -> dict[str, Any]:
    return {name: getattr(session, name) for name in _SESSION_DEFAULTS}


@pytest.mark.asyncio
async def test_regular_user_creates_profile_without_session_defaults_and_sees_saved_values_in_list(
    profile_chat_api_context: tuple[FastAPI, async_sessionmaker[AsyncSession], dict[str | None, dict[str, int]]],
) -> None:
    app, session_factory, profile_ids = profile_chat_api_context
    configs = await _profile_configs_for_source(session_factory, profile_ids["user-a"]["target"])
    configs.pop("session")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        created = _assert_profile_success(
            await _create_profile(
                client,
                _token("user-a"),
                {"name": "session-defaults-omitted", "configs": configs},
            )
        )
        profile_id = created["id"]
        assert created["configs"]["session"] == _SESSION_DEFAULTS

        snapshot = await _profile_snapshot(session_factory)
        stored = next(profile for profile in snapshot if profile["id"] == profile_id)
        assert stored["uid"] == "user-a"
        assert stored["configs"]["session"] == _SESSION_DEFAULTS

        listed = await client.get(
            "/api/v1/profiles/list",
            headers={"Authorization": f"Bearer {_token('user-a')}"},
            params={"page": 1, "size": 100},
        )

    assert listed.status_code == 200
    listed_profile = next(item for item in listed.json()["data"]["items"] if item["id"] == profile_id)
    assert listed_profile["configs"]["session"] == _SESSION_DEFAULTS


@pytest.mark.asyncio
async def test_partial_session_group_update_preserves_other_defaults_and_config_groups(
    profile_chat_api_context: tuple[FastAPI, async_sessionmaker[AsyncSession], dict[str | None, dict[str, int]]],
) -> None:
    app, session_factory, profile_ids = profile_chat_api_context
    profile_id = profile_ids["user-a"]["target"]
    before = await _profile_snapshot(session_factory)
    original = next(profile for profile in before if profile["id"] == profile_id)
    expected_session = {**original["configs"]["session"], "goal_mode": False}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        updated = _assert_profile_success(
            await _update_profile(
                client,
                _token("user-a"),
                profile_id,
                {"configs": {"session": {"goal_mode": False}}},
            )
        )

    after = await _profile_snapshot(session_factory)
    saved = next(profile for profile in after if profile["id"] == profile_id)
    assert saved["configs"]["session"] == expected_session
    assert updated["configs"]["session"] == expected_session
    assert {key: value for key, value in saved["configs"].items() if key != "session"} == {key: value for key, value in original["configs"].items() if key != "session"}


@pytest.mark.asyncio
async def test_http_new_sessions_inherit_default_or_explicit_profile_settings(
    profile_chat_api_context: tuple[FastAPI, async_sessionmaker[AsyncSession], dict[str | None, dict[str, int]]],
) -> None:
    app, session_factory, profile_ids = profile_chat_api_context
    default_profile_id = profile_ids["user-a"]["target"]
    token = _token("user-a")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        _assert_standard(await _set_default(client, token, default_profile_id), 200)
        alternate_profile = await _create_profile_with_session_defaults(
            client,
            session_factory,
            default_profile_id,
            name="session-defaults-explicit-profile",
            session_defaults=_ALTERNATE_SESSION_DEFAULTS,
        )

        default_session_id = await _new_http_session(client, token)
        explicit_session_id = await _new_http_session(
            client,
            token,
            profile_override_id=alternate_profile["id"],
        )

    expected_default = {**_SESSION_DEFAULTS, "stream_llm_request": False}
    expected_alternate = {**_ALTERNATE_SESSION_DEFAULTS, "stream_llm_request": False}
    async with session_factory() as session:
        default_session = await session.get(ChatSession, default_session_id)
        explicit_session = await session.get(ChatSession, explicit_session_id)
        assert default_session is not None
        assert explicit_session is not None
        assert default_session.source == "http"
        assert default_session.profile_override_id is None
        assert _persisted_session_settings(default_session) == expected_default
        assert explicit_session.source == "http"
        assert explicit_session.profile_override_id == alternate_profile["id"]
        assert _persisted_session_settings(explicit_session) == expected_alternate


@pytest.mark.asyncio
async def test_first_http_request_values_override_profile_defaults(
    profile_chat_api_context: tuple[FastAPI, async_sessionmaker[AsyncSession], dict[str | None, dict[str, int]]],
) -> None:
    app, session_factory, profile_ids = profile_chat_api_context
    token = _token("user-a")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        profile = await _create_profile_with_session_defaults(
            client,
            session_factory,
            profile_ids["user-a"]["target"],
            name="session-defaults-request-overrides",
            session_defaults=_REQUEST_PROFILE_DEFAULTS,
        )
        session_id = await _new_http_session(
            client,
            token,
            profile_override_id=profile["id"],
            goal_mode=False,
            max_turns=17,
            enable_markdown=False,
            show_tool_calls=True,
            show_reasoning=False,
        )

    expected = {
        "goal_mode": False,
        "max_turns": 17,
        "stream_llm_request": False,
        "enable_markdown": False,
        "show_tool_calls": True,
        "show_reasoning": False,
    }
    async with session_factory() as session:
        persisted = await session.get(ChatSession, session_id)
        assert persisted is not None
        assert persisted.profile_override_id == profile["id"]
        assert _persisted_session_settings(persisted) == expected


@pytest.mark.asyncio
async def test_profile_edits_switches_and_existing_upserts_do_not_change_session_defaults(
    profile_chat_api_context: tuple[FastAPI, async_sessionmaker[AsyncSession], dict[str | None, dict[str, int]]],
) -> None:
    app, session_factory, profile_ids = profile_chat_api_context
    profile_a_id = profile_ids["user-a"]["target"]
    profile_b_id = profile_ids["user-a"]["default"]
    token = _token("user-a")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _new_http_session(client, token, profile_override_id=profile_a_id)

        changed_a = await _update_profile(
            client,
            token,
            profile_a_id,
            {"configs": {"session": _ALTERNATE_SESSION_DEFAULTS}},
        )
        _assert_profile_success(changed_a)
        changed_b = await _update_profile(
            client,
            token,
            profile_b_id,
            {"configs": {"session": _ALTERNATE_SESSION_DEFAULTS}},
        )
        _assert_profile_success(changed_b)

        switched = await client.post(
            "/api/v1/chat/sessions/setting",
            headers={"Authorization": f"Bearer {token}"},
            json={"session_id": session_id, "profile_override_id": profile_b_id},
        )
        assert switched.status_code == 200
        assert switched.json()["code"] == 200

    original_http_settings = {**_SESSION_DEFAULTS, "stream_llm_request": False}
    async with session_factory() as session:
        persisted = await session.get(ChatSession, session_id)
        assert persisted is not None
        assert persisted.profile_override_id == profile_b_id
        assert _persisted_session_settings(persisted) == original_http_settings

        upserted = await session_crud.upsert_profile(
            session,
            session_id=session_id,
            uid="user-a",
            profile_id=profile_b_id,
            source="weixin-openclaw",
        )
        assert upserted is not None
        await session.commit()

    async with session_factory() as session:
        persisted = await session.get(ChatSession, session_id)
        assert persisted is not None
        assert persisted.profile_id == profile_b_id
        assert persisted.profile_override_id == profile_b_id
        assert _persisted_session_settings(persisted) == original_http_settings


@pytest.mark.asyncio
async def test_new_external_upsert_uses_all_profile_session_defaults(
    profile_chat_api_context: tuple[FastAPI, async_sessionmaker[AsyncSession], dict[str | None, dict[str, int]]],
) -> None:
    _, session_factory, profile_ids = profile_chat_api_context
    profile_id = profile_ids["user-a"]["target"]

    async with session_factory() as session:
        upserted = await session_crud.upsert_profile(
            session,
            session_id="external-session-defaults",
            uid="user-a",
            profile_id=profile_id,
            source="weixin-openclaw",
        )
        assert upserted is not None
        await session.commit()

    async with session_factory() as session:
        persisted = await session.get(ChatSession, "external-session-defaults")
        assert persisted is not None
        assert persisted.profile_id == profile_id
        assert persisted.source == "weixin-openclaw"
        assert _persisted_session_settings(persisted) == _SESSION_DEFAULTS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        pytest.param("goal_mode", 1, id="goal-mode-int"),
        pytest.param("stream_llm_request", "true", id="stream-string"),
        pytest.param("enable_markdown", 0, id="markdown-int"),
        pytest.param("show_tool_calls", "false", id="tool-calls-string"),
        pytest.param("show_reasoning", 1, id="reasoning-int"),
        pytest.param("max_turns", True, id="max-turns-bool"),
        pytest.param("max_turns", 0, id="max-turns-zero"),
    ],
)
async def test_profile_session_settings_reject_invalid_values_without_mutating_data(
    profile_chat_api_context: tuple[FastAPI, async_sessionmaker[AsyncSession], dict[str | None, dict[str, int]]],
    field: str,
    invalid_value: object,
) -> None:
    app, session_factory, profile_ids = profile_chat_api_context
    profile_id = profile_ids["user-a"]["target"]
    before = await _profile_snapshot(session_factory)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await _update_profile(
            client,
            _token("user-a"),
            profile_id,
            {"configs": {"session": {field: invalid_value}}},
        )

    assert response.status_code == 422
    assert await _profile_snapshot(session_factory) == before
