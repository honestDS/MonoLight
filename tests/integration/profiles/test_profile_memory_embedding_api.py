from collections.abc import AsyncGenerator
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel, select

import app.core.crypto as crypto_module
from app.api.v1.profile import router
from app.core.crud.channel.channel import channel_crud
from app.core.crud.memory.store import memory_store_crud
from app.core.crud.profile.profile import profile_crud
from app.core.embedding.common import EmbeddingRuntimeConfig
from app.core.memory import embedding_config as embedding_service
from app.core.security import get_current_user
from app.handler import register_handlers
from app.models.channel import ChannelCreate, ModelChannel
from app.models.knowledge_base import KnowledgeBase, KnowledgeBaseCollectionOwner, KnowledgeBaseProfileBinding
from app.models.memory import (
    LongTermMemoryEmbeddingRevision,
    LongTermMemoryEmbeddingSelectionToken,
    LongTermMemoryIndexStatus,
    LongTermMemoryMutationJob,
    LongTermMemoryRecord,
    LongTermMemoryStore,
)
from app.models.message import Message
from app.models.profile import (
    LongTermMemoryConfig,
    Profile,
    ProfileConfig,
)
from app.models.retrieval import ChatHistorySearchToken, ChatHistorySearchWindow
from app.models.session import ChatSession
from app.models.session_reply_work_item import SessionReplyWorkItem
from app.models.user import User
from app.providers.database import get_db

API_TABLES = [
    User.__table__,
    ModelChannel.__table__,
    Profile.__table__,
    KnowledgeBase.__table__,
    KnowledgeBaseCollectionOwner.__table__,
    KnowledgeBaseProfileBinding.__table__,
    LongTermMemoryStore.__table__,
    LongTermMemoryEmbeddingSelectionToken.__table__,
    LongTermMemoryEmbeddingRevision.__table__,
    LongTermMemoryMutationJob.__table__,
    LongTermMemoryRecord.__table__,
    Message.__table__,
    ChatSession.__table__,
    SessionReplyWorkItem.__table__,
    ChatHistorySearchToken.__table__,
    ChatHistorySearchWindow.__table__,
]


@pytest.fixture(autouse=True)
def encryption_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(crypto_module, "get_channel_encryption_key", lambda: b"\x00" * 32)


def _assert_standard(response: httpx.Response, code: int) -> dict:
    payload = response.json()
    assert response.status_code == code
    assert set(payload) == {"code", "message", "data"}
    assert payload["code"] == code
    assert isinstance(payload["message"], str)
    assert payload["message"]
    return payload


def _chat_model(model_id: str = "chat-model") -> dict:
    return {
        "model_id": model_id,
        "usage": "CHAT",
        "protocol": "OPENAI",
        "context_window_k": 32,
        "max_tokens": 2048,
        "temperature": 0.25,
        "top_p": 0.8,
        "is_enabled": True,
    }


async def _create_chat_channel(db: AsyncSession, *, name: str = "organization-channel") -> ModelChannel:
    return await channel_crud.create_with_plain_api_key(
        db,
        obj_in=ChannelCreate(
            name=name,
            api_key="organization-api-key",
            base_url="https://llm.example/v1",
            is_active=True,
            model_ids=[_chat_model()],
        ),
    )


async def _create_active_store(
    db: AsyncSession,
    *,
    uid: str,
    organization_channel_id: int | None = None,
    organization_model_id: str | None = None,
    auto_organize_enabled: bool = False,
) -> LongTermMemoryStore:
    return await memory_store_crud.create(
        db,
        uid=uid,
        active_embedding_channel_id=7,
        active_embedding_model_id="embed-v1",
        active_embedding_dimensions=3,
        active_embedding_signature="embedding-signature",
        active_embedding_revision=1,
        active_collection_name=f"memory-{uid}",
        index_status=LongTermMemoryIndexStatus.READY,
        auto_organize_enabled=auto_organize_enabled,
        organization_channel_id=organization_channel_id,
        organization_model_id=organization_model_id,
    )


def _memory_config(**overrides: object) -> LongTermMemoryConfig:
    values = {
        "enabled": False,
        "embedding_channel_id": None,
        "embedding_model_id": None,
        "top_k": 5,
        "candidate_k": 10,
    }
    values.update(overrides)
    return LongTermMemoryConfig.model_validate(values)


def _profile_configs(memory: LongTermMemoryConfig | None = None) -> dict:
    return ProfileConfig.model_validate({"memory": (memory or _memory_config()).model_dump()}).model_dump()


@pytest_asyncio.fixture
async def db_session() -> AsyncGenerator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(lambda sync_connection: SQLModel.metadata.create_all(sync_connection, tables=API_TABLES))

    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with session_factory() as session:
            session.add_all(
                [
                    User(uid="user-a", username="user-a", is_superuser=False, is_active=True),
                    User(uid="user-b", username="user-b", is_superuser=False, is_active=True),
                    User(uid="admin-user", username="admin-user", is_superuser=True, is_active=True),
                ]
            )
            await session.commit()
            yield session
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def api_app(db_session: AsyncSession, monkeypatch) -> tuple[FastAPI, SimpleNamespace]:
    app = FastAPI()
    register_handlers(app)
    app.include_router(router, prefix="/api/v1")
    current_user = SimpleNamespace(uid="user-a", is_superuser=False)

    async def override_get_db():
        yield db_session

    def override_get_current_user():
        return current_user

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_get_current_user

    async def fake_load(
        _db,
        channel_id: int,
        model_id: str,
        *,
        lock_for_reference_write: bool = False,
    ) -> EmbeddingRuntimeConfig:
        return EmbeddingRuntimeConfig(
            channel_id=channel_id,
            channel_name=f"channel-{channel_id}",
            model_id=model_id,
            declared_dimensions=1536,
            protocol="openai_embedding",
            timeout=30.0,
            base_url="https://embedding.invalid/v1",
            api_key="test-api-key",
        )

    async def fake_detect(_config: EmbeddingRuntimeConfig) -> int:
        return 3

    monkeypatch.setattr(embedding_service, "load_embedding_runtime_config", fake_load)
    monkeypatch.setattr(embedding_service, "detect_embedding_dimensions", fake_detect)
    return app, current_user


@pytest.mark.asyncio
async def test_profile_memory_embedding_api_success_replay_and_standard_response(
    api_app: tuple[FastAPI, SimpleNamespace],
    db_session: AsyncSession,
) -> None:
    app, _current_user = api_app
    profile = await profile_crud.create(
        db_session,
        obj_in={"uid": "user-a", "name": "profile-a", "configs": _profile_configs()},
    )
    profile_id = profile.id

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        preview_response = await client.post(
            "/api/v1/profiles/memory-embedding-preview",
            json={"profile_id": profile_id, "embedding_channel_id": 7, "embedding_model_id": "embed-v1"},
        )
        preview_payload = preview_response.json()
        assert preview_response.status_code == 200
        assert preview_payload["code"] == 200
        assert set(preview_payload) == {"code", "message", "data"}
        assert preview_payload["data"]["dimensions"] == 3
        assert preview_payload["data"]["actual_dimensions"] == 3
        assert "embedding_selection_signature" in preview_payload["data"]
        assert {key for key in preview_payload["data"] if "signature" in key} == {"embedding_selection_signature"}
        assert "embedding_selection_token" not in preview_payload["data"]
        assert "token" not in preview_payload["data"]
        token = preview_payload["data"]["embedding_selection_signature"]

        current_user = api_app[1]
        current_user.uid = "user-b"
        forbidden_preview = await client.post(
            "/api/v1/profiles/memory-embedding-preview",
            json={"profile_id": profile_id, "embedding_channel_id": 7, "embedding_model_id": "embed-v1"},
        )
        forbidden_confirm = await client.post(
            "/api/v1/profiles/memory-embedding-confirm",
            json={
                "profile_id": profile_id,
                "memory": {"enabled": True},
                "embedding_selection_signature": token,
            },
        )
        for forbidden_response in (forbidden_preview, forbidden_confirm):
            forbidden_payload = _assert_standard(forbidden_response, 404)
            assert forbidden_payload["data"] is None
        selection = (
            (
                await db_session.execute(
                    select(LongTermMemoryEmbeddingSelectionToken).where(
                        LongTermMemoryEmbeddingSelectionToken.uid == "user-a",
                        LongTermMemoryEmbeddingSelectionToken.profile_id == profile_id,
                    )
                )
            )
            .scalars()
            .one()
        )
        assert selection.consumed_at is None
        current_user.uid = "user-a"

        confirm_response = await client.post(
            "/api/v1/profiles/memory-embedding-confirm",
            json={
                "profile_id": profile_id,
                "memory": {"enabled": True, "top_k": 6, "candidate_k": 9, "result_max_chars": 5000},
                "embedding_selection_signature": token,
            },
        )
        confirm_payload = confirm_response.json()
        assert confirm_response.status_code == 200
        assert confirm_payload["code"] == 200
        assert set(confirm_payload) == {"code", "message", "data"}
        assert confirm_payload["data"]["configs"]["memory"]["embedding_channel_id"] == 7
        assert confirm_payload["data"]["configs"]["memory"]["embedding_model_id"] == "embed-v1"
        assert confirm_payload["data"]["configs"]["memory"]["enabled"] is True
        assert confirm_payload["data"]["memory_runtime"]["embedding_channel_id"] == 7
        assert confirm_payload["data"]["memory_runtime"]["embedding_model_id"] == "embed-v1"
        assert confirm_payload["data"]["memory_runtime"]["embedding_dimensions"] == 3
        assert confirm_payload["data"]["memory_runtime"]["embedding_revision"] == 1
        assert confirm_payload["data"]["memory_runtime"]["migration_job_id"] is None

        replay_response = await client.post(
            "/api/v1/profiles/memory-embedding-confirm",
            json={
                "profile_id": profile_id,
                "memory": {"enabled": True, "top_k": 6, "candidate_k": 9, "result_max_chars": 5000},
                "embedding_selection_signature": token,
            },
        )
        replay_payload = replay_response.json()

    assert replay_response.status_code == 400
    assert replay_payload["code"] == 400
    assert set(replay_payload) == {"code", "message", "data"}
    assert replay_payload["data"] is None


@pytest.mark.asyncio
async def test_profile_memory_settings_get_is_user_scoped_and_admin_readable(
    api_app: tuple[FastAPI, SimpleNamespace],
    db_session: AsyncSession,
) -> None:
    app, current_user = api_app
    channel = await _create_chat_channel(db_session)
    await _create_active_store(
        db_session,
        uid="user-a",
        organization_channel_id=channel.id,
        organization_model_id="chat-model",
        auto_organize_enabled=True,
    )
    await _create_active_store(
        db_session,
        uid="user-b",
        organization_channel_id=channel.id,
        organization_model_id="chat-model",
        auto_organize_enabled=False,
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        own_response = await client.get("/api/v1/profiles/memory-settings")
        forbidden_response = await client.get("/api/v1/profiles/memory-settings", params={"uid": "user-b"})

        current_user.is_superuser = True
        admin_response = await client.get("/api/v1/profiles/memory-settings", params={"uid": "user-b"})

    own_payload = _assert_standard(own_response, 200)
    own_organization = own_payload["data"]["organization"]
    assert own_payload["data"]["configured"] is True
    assert own_organization["auto_organize_enabled"] is True
    assert own_organization["channel_id"] == channel.id
    assert own_organization["model_id"] == "chat-model"
    assert own_organization["model"]["channel_name"] == "organization-channel"
    assert own_organization["model"]["model_id"] == "chat-model"

    forbidden_payload = _assert_standard(forbidden_response, 403)
    assert forbidden_payload["data"] is None

    admin_payload = _assert_standard(admin_response, 200)
    admin_organization = admin_payload["data"]["organization"]
    assert admin_payload["data"]["configured"] is True
    assert admin_organization["auto_organize_enabled"] is False
    assert admin_organization["channel_id"] == channel.id
    assert admin_organization["model_id"] == "chat-model"


@pytest.mark.asyncio
async def test_profile_create_and_update_sync_memory_organization_with_user_store(
    api_app: tuple[FastAPI, SimpleNamespace],
    db_session: AsyncSession,
) -> None:
    app, current_user = api_app
    channel = await _create_chat_channel(db_session, name="profile-organization-channel")
    await _create_active_store(db_session, uid="user-a")
    knowledge_base = KnowledgeBase(
        uid="user-a",
        name="profile-organization-kb",
        embedding_channel_id=1,
        embedding_model_id="embed-v1",
        collection_name="profile-organization-binding",
    )
    db_session.add(knowledge_base)
    await db_session.commit()
    await db_session.refresh(knowledge_base)
    assert knowledge_base.id is not None
    knowledge_base_id = int(knowledge_base.id)

    legacy_configs = _profile_configs()
    legacy_configs["memory"].pop("knowledge")
    legacy_configs["channel"]["rerank_channel"] = {
        "kb_query_top_k": 11,
        "rerank_candidate_k": 3,
    }

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        invalid_create = await client.post(
            "/api/v1/profiles/create",
            json={"name": "profile-legacy-knowledge-recall-invalid", "configs": legacy_configs},
        )
        invalid_create_payload = _assert_standard(invalid_create, 422)
        assert invalid_create_payload["data"] is None
        assert (
            await profile_crud.get_by_name(
                db_session,
                "profile-legacy-knowledge-recall-invalid",
                uid="user-a",
            )
            is None
        )

        current_user.is_superuser = True
        create_response = await client.post(
            "/api/v1/profiles/create",
            json={
                "name": "profile-with-organization",
                "configs": _profile_configs(),
                "knowledge_base_ids": [knowledge_base_id],
                "memory_organization": {
                    "auto_organize_enabled": True,
                    "organization_channel_id": channel.id,
                    "organization_model_id": "chat-model",
                },
            },
        )
        current_user.is_superuser = False

    create_payload = _assert_standard(create_response, 200)
    created_data = create_payload["data"]
    profile_id = created_data["id"]
    assert created_data["memory_organization"] == {
        "auto_organize_enabled": True,
        "organization_channel_id": channel.id,
        "organization_model_id": "chat-model",
    }
    assert "memory_organization" not in created_data["configs"]
    assert created_data["knowledge_base_ids"] == [knowledge_base_id]
    store = await memory_store_crud.get_snapshot_by_uid(db_session, uid="user-a")
    assert store is not None
    assert store.auto_organize_enabled is True
    assert store.organization_channel_id == channel.id
    assert store.organization_model_id == "chat-model"

    persisted_before_invalid_update = await profile_crud.get(db_session, profile_id)
    assert persisted_before_invalid_update is not None
    original_configs = ProfileConfig.model_validate(persisted_before_invalid_update.configs).model_dump()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        invalid_update = await client.post(
            "/api/v1/profiles/update",
            params={"profile_id": profile_id},
            json={"configs": legacy_configs},
        )
        invalid_update_payload = _assert_standard(invalid_update, 422)
        assert invalid_update_payload["data"] is None
        persisted_after_invalid_update = await profile_crud.get(db_session, profile_id)
        assert persisted_after_invalid_update is not None
        assert persisted_after_invalid_update.configs == original_configs

        update_response = await client.post(
            "/api/v1/profiles/update",
            params={"profile_id": profile_id},
            json={
                "memory_organization": {
                    "auto_organize_enabled": False,
                    "organization_channel_id": None,
                    "organization_model_id": None,
                },
            },
        )

    update_payload = _assert_standard(update_response, 200)
    updated_data = update_payload["data"]
    assert updated_data["memory_organization"] == {
        "auto_organize_enabled": False,
        "organization_channel_id": None,
        "organization_model_id": None,
    }
    assert "memory_organization" not in updated_data["configs"]
    assert updated_data["knowledge_base_ids"] == [knowledge_base_id]
    binding = (
        (
            await db_session.execute(
                select(KnowledgeBaseProfileBinding).where(
                    KnowledgeBaseProfileBinding.knowledge_base_id == knowledge_base_id,
                    KnowledgeBaseProfileBinding.profile_id == profile_id,
                )
            )
        )
        .scalars()
        .one()
    )
    assert binding.uid == "user-a"
    store = await memory_store_crud.get_snapshot_by_uid(db_session, uid="user-a")
    assert store is not None
    assert store.auto_organize_enabled is False
    assert store.organization_channel_id is None
    assert store.organization_model_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "update"])
@pytest.mark.parametrize("binding_case", ["empty", "own"])
@pytest.mark.parametrize("is_superuser", [False, True])
async def test_profile_knowledge_base_binding_is_scoped_to_profile_owner(
    operation: str,
    binding_case: str,
    is_superuser: bool,
    api_app: tuple[FastAPI, SimpleNamespace],
    db_session: AsyncSession,
) -> None:
    app, current_user = api_app
    current_user.uid = "admin-user" if is_superuser else "user-a"
    current_user.is_superuser = is_superuser
    seed_profile = await profile_crud.create(
        db_session,
        obj_in={"uid": "user-a", "name": "profile-binding-seed", "configs": _profile_configs()},
    )
    knowledge_base = KnowledgeBase(
        uid="user-a",
        name="profile-binding-kb",
        embedding_channel_id=1,
        embedding_model_id="embed-v1",
        collection_name="profile-binding-kb-collection",
    )
    db_session.add(knowledge_base)
    await db_session.commit()
    await db_session.refresh(knowledge_base)
    assert knowledge_base.id is not None
    knowledge_base_id = int(knowledge_base.id)
    existing_binding = KnowledgeBaseProfileBinding(
        knowledge_base_id=knowledge_base_id,
        profile_id=int(seed_profile.id),
        uid="user-a",
    )
    db_session.add(existing_binding)
    await db_session.commit()

    foreign_knowledge_base = KnowledgeBase(
        uid="user-b",
        name="profile-binding-foreign-kb",
        embedding_channel_id=1,
        embedding_model_id="embed-v1",
        collection_name="profile-binding-foreign-kb-collection",
    )
    db_session.add(foreign_knowledge_base)
    await db_session.commit()
    await db_session.refresh(foreign_knowledge_base)
    assert foreign_knowledge_base.id is not None
    foreign_knowledge_base_id = int(foreign_knowledge_base.id)

    async def profile_snapshot() -> list[dict]:
        profiles = (await db_session.execute(select(Profile).order_by(Profile.id))).scalars().all()
        return [
            {
                "id": profile.id,
                "uid": profile.uid,
                "name": profile.name,
                "prompt_id": profile.prompt_id,
                "configs": ProfileConfig.model_validate(profile.configs or {}).model_dump(),
                "is_default": profile.is_default,
            }
            for profile in profiles
        ]

    async def binding_snapshot() -> list[dict]:
        bindings = (await db_session.execute(select(KnowledgeBaseProfileBinding).order_by(KnowledgeBaseProfileBinding.id))).scalars().all()
        return [
            {
                "id": binding.id,
                "knowledge_base_id": binding.knowledge_base_id,
                "profile_id": binding.profile_id,
                "uid": binding.uid,
            }
            for binding in bindings
        ]

    requested_ids = [] if binding_case == "empty" else [knowledge_base_id]
    if operation == "create":
        request_payload = {
            "uid": "user-a",
            "name": f"profile-binding-created-{binding_case}",
            "configs": _profile_configs(_memory_config(top_k=7)),
            "knowledge_base_ids": requested_ids,
        }
        request_path = "/api/v1/profiles/create"
    else:
        request_payload = {
            "name": f"profile-binding-updated-{binding_case}",
            "configs": _profile_configs(_memory_config(top_k=7)),
            "knowledge_base_ids": requested_ids,
        }
        request_path = "/api/v1/profiles/update"

    before_profiles = await profile_snapshot()
    before_bindings = await binding_snapshot()
    rejected_ids = [foreign_knowledge_base_id] if binding_case == "empty" else [knowledge_base_id, foreign_knowledge_base_id]
    rejected_payload = {**request_payload, "knowledge_base_ids": rejected_ids}
    rejected_kwargs = {"json": rejected_payload}
    request_kwargs = {"json": request_payload}
    if operation == "update":
        rejected_kwargs["params"] = {"profile_id": int(seed_profile.id)}
        request_kwargs["params"] = {"profile_id": int(seed_profile.id)}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        rejected_response = await client.post(request_path, **rejected_kwargs)
        rejected_response_payload = _assert_standard(rejected_response, 404)
        assert rejected_response_payload["data"] is None
        assert await profile_snapshot() == before_profiles
        assert await binding_snapshot() == before_bindings

        response = await client.post(request_path, **request_kwargs)

    payload = _assert_standard(response, 200)
    data = payload["data"]
    target_profile_id = data["id"] if operation == "create" else int(seed_profile.id)
    assert data["uid"] == "user-a"
    assert data["knowledge_base_ids"] == requested_ids

    persisted_profile = await profile_crud.get(db_session, target_profile_id)
    assert persisted_profile is not None
    assert persisted_profile.uid == "user-a"
    assert persisted_profile.name == request_payload["name"]
    assert persisted_profile.configs == request_payload["configs"]

    target_bindings = (await db_session.execute(select(KnowledgeBaseProfileBinding).where(KnowledgeBaseProfileBinding.profile_id == target_profile_id).order_by(KnowledgeBaseProfileBinding.id))).scalars().all()
    assert [binding.knowledge_base_id for binding in target_bindings] == requested_ids
    assert all(binding.uid == "user-a" for binding in target_bindings)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "update"])
async def test_regular_user_cannot_operate_other_user_profile_without_mutation(
    operation: str,
    api_app: tuple[FastAPI, SimpleNamespace],
    db_session: AsyncSession,
) -> None:
    app, current_user = api_app
    current_user.uid = "user-a"
    current_user.is_superuser = False
    other_profile = await profile_crud.create(
        db_session,
        obj_in={"uid": "user-b", "name": "profile-other-user", "configs": _profile_configs()},
    )

    async def profile_snapshot() -> list[dict]:
        profiles = (await db_session.execute(select(Profile).order_by(Profile.id))).scalars().all()
        return [
            {
                "id": profile.id,
                "uid": profile.uid,
                "name": profile.name,
                "prompt_id": profile.prompt_id,
                "configs": ProfileConfig.model_validate(profile.configs or {}).model_dump(),
                "is_default": profile.is_default,
            }
            for profile in profiles
        ]

    async def binding_snapshot() -> list[dict]:
        bindings = (await db_session.execute(select(KnowledgeBaseProfileBinding).order_by(KnowledgeBaseProfileBinding.id))).scalars().all()
        return [
            {
                "id": binding.id,
                "knowledge_base_id": binding.knowledge_base_id,
                "profile_id": binding.profile_id,
                "uid": binding.uid,
            }
            for binding in bindings
        ]

    if operation == "create":
        request_path = "/api/v1/profiles/create"
        request_payload = {
            "uid": "user-b",
            "name": "profile-other-user-created",
            "configs": _profile_configs(_memory_config(top_k=7)),
        }
        request_kwargs = {"json": request_payload}
    else:
        request_path = "/api/v1/profiles/update"
        request_kwargs = {
            "params": {"profile_id": int(other_profile.id)},
            "json": {
                "name": "profile-other-user-updated",
                "configs": _profile_configs(_memory_config(top_k=7)),
            },
        }

    before_profiles = await profile_snapshot()
    before_bindings = await binding_snapshot()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(request_path, **request_kwargs)

    payload = _assert_standard(response, 403)
    assert payload["data"] is None
    assert await profile_snapshot() == before_profiles
    assert await binding_snapshot() == before_bindings


@pytest.mark.asyncio
async def test_admin_can_preview_and_confirm_other_user_profile_embedding(
    api_app: tuple[FastAPI, SimpleNamespace],
    db_session: AsyncSession,
) -> None:
    app, current_user = api_app
    current_user.is_superuser = True
    profile = await profile_crud.create(
        db_session,
        obj_in={
            "uid": "user-b",
            "name": "profile-b",
            "configs": _profile_configs(
                _memory_config(
                    top_k=9,
                    candidate_k=19,
                    result_max_chars=9000,
                    chat_history={"top_k": 8, "candidate_k": 80, "result_max_chars": 8000},
                    knowledge={"top_k": 7, "candidate_k": 17, "result_max_chars": 7000},
                )
            ),
        },
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        preview_response = await client.post(
            "/api/v1/profiles/memory-embedding-preview",
            json={"profile_id": profile.id, "embedding_channel_id": 7, "embedding_model_id": "embed-v1"},
        )
        preview_payload = _assert_standard(preview_response, 200)
        signature = preview_payload["data"]["embedding_selection_signature"]
        confirm_response = await client.post(
            "/api/v1/profiles/memory-embedding-confirm",
            json={
                "profile_id": profile.id,
                "memory": {"enabled": True},
                "embedding_selection_signature": signature,
            },
        )

    confirm_payload = _assert_standard(confirm_response, 200)
    assert confirm_payload["data"]["uid"] == "user-b"
    memory_config = confirm_payload["data"]["configs"]["memory"]
    assert memory_config == {
        "enabled": True,
        "precheck_enabled": True,
        "embedding_channel_id": 7,
        "embedding_model_id": "embed-v1",
        "top_k": 9,
        "candidate_k": 19,
        "chat_history": {"top_k": 8, "candidate_k": 80},
        "knowledge": {"top_k": 7, "candidate_k": 17},
    }
    store = await memory_store_crud.get_snapshot_by_uid(db_session, uid="user-b")
    assert store is not None
    assert store.active_embedding_channel_id == 7
    assert store.active_embedding_model_id == "embed-v1"


@pytest.mark.asyncio
async def test_profile_memory_embedding_preview_probe_failure_returns_standard_response_without_token(
    api_app: tuple[FastAPI, SimpleNamespace],
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, _current_user = api_app
    profile = await profile_crud.create(
        db_session,
        obj_in={"uid": "user-a", "name": "profile-a", "configs": _profile_configs()},
    )
    profile_id = profile.id

    async def fail_detect(_config: EmbeddingRuntimeConfig) -> int:
        raise RuntimeError("probe failed")

    monkeypatch.setattr(embedding_service, "detect_embedding_dimensions", fail_detect)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/profiles/memory-embedding-preview",
            json={"profile_id": profile_id, "embedding_channel_id": 7, "embedding_model_id": "embed-v1"},
        )

    payload = response.json()
    assert response.status_code == 502
    assert set(payload) == {"code", "message", "data"}
    assert payload["code"] == 502
    assert isinstance(payload["message"], str)
    assert payload["message"]
    assert payload["data"] is None
    assert "choices" not in payload
    selections = list((await db_session.execute(select(LongTermMemoryEmbeddingSelectionToken))).scalars().all())
    assert selections == []


@pytest.mark.asyncio
@pytest.mark.parametrize("layout", ["nested", "flat"])
async def test_profile_tool_config_discards_legacy_goal_fields_and_persists_parallel_tools(
    layout: str,
    api_app: tuple[FastAPI, SimpleNamespace],
    db_session: AsyncSession,
) -> None:
    app, _current_user = api_app

    def assert_config(configs: dict, expected_max_parallel_tools: int) -> None:
        assert "goal_mode" not in configs
        assert "max_turns" not in configs
        assert "goal_mode" not in configs["tool"]
        assert "max_turns" not in configs["tool"]
        assert configs["tool"]["max_parallel_tools"] == expected_max_parallel_tools

    create_configs = _profile_configs()
    if layout == "nested":
        create_configs["tool"].update(goal_mode=True, max_turns=3, max_parallel_tools=3)
    else:
        for key in ("goal_mode", "max_turns", "max_parallel_tools"):
            create_configs["tool"].pop(key, None)
        create_configs.update(goal_mode=True, max_turns=3, max_parallel_tools=3)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        create_response = await client.post(
            "/api/v1/profiles/create",
            json={"name": f"profile-goal-clean-{layout}", "configs": create_configs},
        )
        create_payload = _assert_standard(create_response, 200)
        created_data = create_payload["data"]
        profile_id = created_data["id"]
        assert_config(created_data["configs"], 3)

        db_session.expire_all()
        persisted_profile = await profile_crud.get(db_session, profile_id)
        assert persisted_profile is not None
        assert_config(persisted_profile.configs, 3)

        updated_configs = created_data["configs"].copy()
        if layout == "nested":
            updated_configs["tool"] = updated_configs["tool"].copy()
            updated_configs["tool"].update(goal_mode=False, max_turns=3, max_parallel_tools=4)
        else:
            updated_configs["tool"] = updated_configs["tool"].copy()
            for key in ("goal_mode", "max_turns", "max_parallel_tools"):
                updated_configs["tool"].pop(key, None)
            updated_configs.update(goal_mode=False, max_turns=3, max_parallel_tools=4)
        update_response = await client.post(
            "/api/v1/profiles/update",
            params={"profile_id": profile_id},
            json={"configs": updated_configs},
        )
        update_payload = _assert_standard(update_response, 200)
        assert_config(update_payload["data"]["configs"], 4)

        db_session.expire_all()
        persisted_profile = await profile_crud.get(db_session, profile_id)
        assert persisted_profile is not None
        assert_config(persisted_profile.configs, 4)

        list_response = await client.get("/api/v1/profiles/list")

    list_payload = _assert_standard(list_response, 200)
    listed_profile = next(item for item in list_payload["data"]["items"] if item["id"] == profile_id)
    assert_config(listed_profile["configs"], 4)


@pytest.mark.asyncio
@pytest.mark.parametrize("layout", ["nested", "flat"])
async def test_profile_subagent_max_concurrency_api_round_trip_and_partial_update(
    layout: str,
    api_app: tuple[FastAPI, SimpleNamespace],
    db_session: AsyncSession,
) -> None:
    app, _current_user = api_app
    create_configs = _profile_configs()
    create_configs["tool"]["max_parallel_tools"] = 7
    create_configs["tool"]["scheduled_task_max_concurrency"] = 6
    if layout == "nested":
        create_configs["tool"]["subagent_max_concurrency"] = 1
        update_configs = {"tool": {"subagent_max_concurrency": 20}}
    else:
        create_configs["tool"].pop("subagent_max_concurrency")
        create_configs["subagent_max_concurrency"] = 1
        update_configs = {"subagent_max_concurrency": 20}

    def assert_tool_config(configs: dict, subagent_max_concurrency: int) -> None:
        assert configs["tool"]["subagent_max_concurrency"] == subagent_max_concurrency
        assert configs["tool"]["max_parallel_tools"] == 7
        assert configs["tool"]["scheduled_task_max_concurrency"] == 6

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        create_response = await client.post(
            "/api/v1/profiles/create",
            json={"name": f"profile-subagent-round-trip-{layout}", "configs": create_configs},
        )
        create_payload = _assert_standard(create_response, 200)
        profile_id = create_payload["data"]["id"]
        assert_tool_config(create_payload["data"]["configs"], 1)

        db_session.expire_all()
        persisted_profile = await profile_crud.get(db_session, profile_id)
        assert persisted_profile is not None
        assert_tool_config(persisted_profile.configs, 1)

        update_response = await client.post(
            "/api/v1/profiles/update",
            params={"profile_id": profile_id},
            json={"configs": update_configs},
        )
        update_payload = _assert_standard(update_response, 200)
        assert_tool_config(update_payload["data"]["configs"], 20)

        db_session.expire_all()
        persisted_profile = await profile_crud.get(db_session, profile_id)
        assert persisted_profile is not None
        assert_tool_config(persisted_profile.configs, 20)

        list_response = await client.get("/api/v1/profiles/list")

    list_payload = _assert_standard(list_response, 200)
    listed_profile = next(item for item in list_payload["data"]["items"] if item["id"] == profile_id)
    assert_tool_config(listed_profile["configs"], 20)


@pytest.mark.asyncio
async def test_profile_subagent_max_concurrency_defaults_to_four_on_create(
    api_app: tuple[FastAPI, SimpleNamespace],
    db_session: AsyncSession,
) -> None:
    app, _current_user = api_app
    create_configs = _profile_configs()
    create_configs["tool"].pop("subagent_max_concurrency")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/profiles/create",
            json={"name": "profile-subagent-default", "configs": create_configs},
        )

    payload = _assert_standard(response, 200)
    profile_id = payload["data"]["id"]
    assert payload["data"]["configs"]["tool"]["subagent_max_concurrency"] == 4
    db_session.expire_all()
    persisted_profile = await profile_crud.get(db_session, profile_id)
    assert persisted_profile is not None
    assert persisted_profile.configs["tool"]["subagent_max_concurrency"] == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "update"])
@pytest.mark.parametrize("invalid_value", [0, 21])
async def test_profile_subagent_max_concurrency_invalid_api_values_do_not_mutate_configs(
    operation: str,
    invalid_value: int,
    api_app: tuple[FastAPI, SimpleNamespace],
    db_session: AsyncSession,
) -> None:
    app, _current_user = api_app
    original_configs = _profile_configs()
    original_configs["tool"]["max_parallel_tools"] = 7
    original_configs["tool"]["scheduled_task_max_concurrency"] = 6
    profile = await profile_crud.create(
        db_session,
        obj_in={"uid": "user-a", "name": "profile-subagent-invalid-original", "configs": original_configs},
    )
    profile_id = profile.id
    persisted_configs = ProfileConfig.model_validate(profile.configs).model_dump()

    invalid_configs = _profile_configs()
    if operation == "create":
        invalid_configs["tool"]["subagent_max_concurrency"] = invalid_value
        request_path = "/api/v1/profiles/create"
        request_kwargs = {
            "json": {
                "name": f"profile-subagent-invalid-{operation}-{invalid_value}",
                "configs": invalid_configs,
            }
        }
    else:
        request_path = "/api/v1/profiles/update"
        request_kwargs = {
            "params": {"profile_id": profile_id},
            "json": {"configs": {"tool": {"subagent_max_concurrency": invalid_value}}},
        }

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(request_path, **request_kwargs)

    payload = _assert_standard(response, 422)
    assert payload["data"] is None
    db_session.expire_all()
    persisted_profile = await profile_crud.get(db_session, profile_id)
    assert persisted_profile is not None
    assert persisted_profile.configs == persisted_configs
