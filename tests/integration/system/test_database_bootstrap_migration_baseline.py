from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import event, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateTable
from sqlmodel import select

import app.providers.database.bootstrap as bootstrap
from app.core import paths
from app.core.constants import SETUP_ADMIN_UID_KEY, SETUP_STATUS_KEY, SETUP_STATUS_PENDING
from app.core.crud.system.setting import DEFAULT_SYSTEM_SETTINGS
from app.models.profile import Profile
from app.models.prompt import PromptLibrary
from app.models.system_setting import SystemSetting
from app.models.user import User


@pytest_asyncio.fixture
async def isolated_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    database_factory,
):
    migration_scripts_dir = tmp_path / "migrations"
    migration_scripts_dir.mkdir()
    monkeypatch.setattr(paths, "SKILLS_DIR", tmp_path / "data" / "skills")
    async with database_factory(create_schema=False, name="database.db") as session_factory:
        monkeypatch.setattr(bootstrap, "engine", session_factory.kw["bind"])
        monkeypatch.setattr(bootstrap, "MIGRATION_SCRIPTS_DIR", migration_scripts_dir)
        yield session_factory, migration_scripts_dir


def _write_migration_script(migration_scripts_dir: Path, script_name: str, source: str) -> None:
    (migration_scripts_dir / script_name).write_text(source, encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("duplicate_uid", "duplicate_username"),
    [
        pytest.param("bootstrap-uid", "other-username", id="uid"),
        pytest.param("other-uid", "bootstrap-username", id="username"),
    ],
)
async def test_repeated_system_initialization_restores_user_unique_indexes(
    isolated_database,
    duplicate_uid: str,
    duplicate_username: str,
) -> None:
    # 验证重复初始化恢复用户唯一约束并保留系统初始数据。
    session_factory, migration_scripts_dir = isolated_database
    _write_migration_script(
        migration_scripts_dir,
        "migration_001_bootstrap_regression.py",
        """
MIGRATION_ID = "bootstrap_regression_001"


async def migrate(session):
    pass
""",
    )

    async with bootstrap.engine.begin() as connection:
        await connection.run_sync(lambda sync_connection: sync_connection.execute(CreateTable(User.__table__)))

    async with session_factory() as session:
        await bootstrap.init_system_data(session)
    async with session_factory() as session:
        await bootstrap.init_system_data(session)

    async with session_factory() as session:
        settings = {}
        for setting in (await session.execute(select(SystemSetting))).scalars().all():
            settings[setting.key] = setting.value
        migration_records = (await session.execute(text("SELECT migration_id, script_name FROM migration_record ORDER BY id"))).all()

    assert settings[SETUP_STATUS_KEY] == SETUP_STATUS_PENDING
    assert settings[SETUP_ADMIN_UID_KEY] == ""
    for key, value in DEFAULT_SYSTEM_SETTINGS.items():
        assert settings[key] == value
    assert migration_records == [
        ("bootstrap_regression_001", "migration_001_bootstrap_regression.py"),
    ]

    async with session_factory() as session:
        session.add(User(uid="bootstrap-uid", username="bootstrap-username"))
        await session.commit()

        session.add(User(uid=duplicate_uid, username=duplicate_username))
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()
        users = (await session.execute(select(User))).scalars().all()

    assert len(users) == 1
    assert users[0].uid == "bootstrap-uid"
    assert users[0].username == "bootstrap-username"


@pytest.mark.asyncio
async def test_bootstrap_stops_on_duplicate_users_without_marking_baseline(isolated_database):
    session_factory, migration_scripts_dir = isolated_database
    _write_migration_script(
        migration_scripts_dir,
        "migration_001_baseline.py",
        """
MIGRATION_ID = "duplicate_user_baseline_001"


async def migrate(session):
    raise RuntimeError("baseline migration entry must not execute")


raise RuntimeError("baseline migration module must not be imported")
""",
    )

    async with bootstrap.engine.begin() as connection:
        await connection.run_sync(lambda sync_connection: sync_connection.execute(CreateTable(User.__table__)))

    async with session_factory() as session:
        session.add_all(
            [
                User(uid="duplicate-uid", username="first-user", is_superuser=False),
                User(uid="duplicate-uid", username="second-user", is_superuser=False),
            ]
        )
        await session.commit()

    async with session_factory() as failed_session:
        with pytest.raises(IntegrityError):
            await bootstrap.init_system_data(failed_session)

    async with session_factory() as session:
        users = (await session.execute(select(User).order_by(User.id))).scalars().all()
        migration_records = (await session.execute(text("SELECT migration_id, script_name FROM migration_record ORDER BY id"))).all()
        settings = (await session.execute(select(SystemSetting))).scalars().all()

    assert [(user.id, user.uid, user.username, user.is_active, user.is_superuser, user.hashed_password) for user in users] == [
        (1, "duplicate-uid", "first-user", True, False, None),
        (2, "duplicate-uid", "second-user", True, False, None),
    ]
    assert migration_records == []
    assert settings == []


@pytest.mark.asyncio
async def test_init_database_schema_marks_fresh_migrations_without_importing_scripts(isolated_database):
    session_factory, migration_scripts_dir = isolated_database
    migrations = {
        "migration_001_first.py": """
MIGRATION_ID = "fresh_migration_001_v1"


async def migrate(session):
    raise RuntimeError("fresh migration function must not execute")


raise RuntimeError("fresh migration module must not be imported")
""",
        "migration_002_second.py": """
MIGRATION_ID = "fresh_migration_002_v1"


async def migrate(session):
    raise RuntimeError("fresh migration function must not execute")


raise RuntimeError("fresh migration module must not be imported")
""",
    }
    for script_name, source in migrations.items():
        _write_migration_script(migration_scripts_dir, script_name, source)

    async with session_factory() as session:
        await bootstrap.init_database_schema(session)
        await bootstrap.init_database_schema(session)

        migration_records = (await session.execute(text("SELECT migration_id, script_name FROM migration_record ORDER BY migration_id"))).all()
        trigger_names = (await session.execute(text("SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'trg_knowledge_base_collection_owner_%' ORDER BY name"))).scalars().all()

    assert migration_records == [
        ("fresh_migration_001_v1", "migration_001_first.py"),
        ("fresh_migration_002_v1", "migration_002_second.py"),
    ]
    assert trigger_names == []


@pytest.mark.asyncio
async def test_schema_only_initialization_resumes_new_migrations_without_setup_data(
    isolated_database,
):
    session_factory, migration_scripts_dir = isolated_database
    _write_migration_script(
        migration_scripts_dir,
        "migration_001_baseline.py",
        """
MIGRATION_ID = "schema_only_baseline_001_v1"


async def migrate(session):
    raise RuntimeError("baseline migration entry must not execute")


raise RuntimeError("baseline migration module must not be imported")
""",
    )

    async with session_factory() as session:
        await bootstrap.init_database_schema(session)
        assert (
            await session.scalar(
                text("SELECT value FROM system_setting WHERE key = :key"),
                {"key": SETUP_STATUS_KEY},
            )
        ) is None
        assert len((await session.execute(select(User).where(User.is_superuser.is_(True)))).scalars().all()) == 0

    _write_migration_script(
        migration_scripts_dir,
        "migration_002_resume.py",
        """
from sqlalchemy import text


MIGRATION_ID = "schema_only_resume_002_v1"


async def migrate(session):
    await session.execute(
        text("CREATE TABLE migration_resume_marker (value TEXT NOT NULL)")
    )
    await session.execute(
        text("INSERT INTO migration_resume_marker (value) VALUES (:value)"),
        {"value": "resumed"},
    )
""",
    )

    for _ in range(2):
        async with session_factory() as session:
            await bootstrap.init_database_schema(session)

    async with session_factory() as session:
        marker_count = (
            await session.execute(
                text("SELECT COUNT(*) FROM migration_resume_marker WHERE value = :value"),
                {"value": "resumed"},
            )
        ).scalar_one()
        records = (await session.execute(text("SELECT migration_id, script_name FROM migration_record ORDER BY id"))).all()

    assert marker_count == 1
    assert records == [
        ("schema_only_baseline_001_v1", "migration_001_baseline.py"),
        ("schema_only_resume_002_v1", "migration_002_resume.py"),
    ]


@pytest.mark.asyncio
async def test_repeated_historical_bootstrap_runs_migration_once_for_superuser_without_setup_status(
    isolated_database,
):
    session_factory, migration_scripts_dir = isolated_database
    script_name = "migration_003_historical_probe.py"
    migration_id = "historical_migration_003_v1"

    await bootstrap.create_database_tables()
    async with session_factory() as session:
        session.add(User(uid="historical-admin", username="historical-admin", is_superuser=True))
        await session.commit()
        setup_status = (await session.execute(text("SELECT value FROM system_setting WHERE key = 'setup_status'"))).scalar_one_or_none()

    _write_migration_script(
        migration_scripts_dir,
        script_name,
        f"""
from sqlalchemy import text


MIGRATION_ID = {migration_id!r}


async def migrate(session):
    await session.execute(
        text("CREATE TABLE migration_execution_marker (value TEXT NOT NULL)")
    )
    await session.execute(
        text("INSERT INTO migration_execution_marker (value) VALUES (:value)"),
        {{"value": "executed"}},
    )
""",
    )

    async with session_factory() as session:
        await bootstrap.init_database_schema(session)
        await bootstrap.init_database_schema(session)

        marker_value = (await session.execute(text("SELECT value FROM migration_execution_marker"))).scalar_one()
        migration_record = (await session.execute(text("SELECT migration_id, script_name FROM migration_record"))).one()

    assert setup_status is None
    assert marker_value == "executed"
    assert migration_record == (migration_id, script_name)


@pytest.mark.asyncio
async def test_historical_migrations_run_in_filename_order_and_commit_each_step(
    isolated_database,
):
    session_factory, migration_scripts_dir = isolated_database
    await bootstrap.create_database_tables()
    async with session_factory() as session:
        session.add(User(uid="ordered-admin", username="ordered-admin", is_superuser=True))
        await session.commit()

    _write_migration_script(
        migration_scripts_dir,
        "migration_010_first.py",
        """
from sqlalchemy import text

MIGRATION_ID = "ordered_010_v1"

async def migrate(session):
    await session.execute(text("CREATE TABLE ordered_migration_marker (value TEXT NOT NULL)"))
    await session.execute(
        text("INSERT INTO ordered_migration_marker (value) VALUES ('first')")
    )
""",
    )
    _write_migration_script(
        migration_scripts_dir,
        "migration_020_second.py",
        """
from sqlalchemy import text

MIGRATION_ID = "ordered_020_v1"

async def migrate(session):
    first = (
        await session.execute(
            text("SELECT value FROM ordered_migration_marker ORDER BY rowid LIMIT 1")
        )
    ).scalar_one()
    if first != "first":
        raise RuntimeError("previous migration is not visible")
    await session.execute(
        text("INSERT INTO ordered_migration_marker (value) VALUES ('second')")
    )
""",
    )

    async with session_factory() as session:
        await bootstrap.init_database_schema(session)
        values = (await session.execute(text("SELECT value FROM ordered_migration_marker ORDER BY rowid"))).scalars().all()
        records = (await session.execute(text("SELECT script_name FROM migration_record ORDER BY id"))).scalars().all()

    assert values == ["first", "second"]
    assert records == ["migration_010_first.py", "migration_020_second.py"]


@pytest.mark.asyncio
async def test_historical_migrations_stop_at_first_failure(
    isolated_database,
):
    session_factory, migration_scripts_dir = isolated_database
    await bootstrap.create_database_tables()
    async with session_factory() as session:
        session.add(User(uid="failure-admin", username="failure-admin", is_superuser=True))
        await session.commit()

    _write_migration_script(
        migration_scripts_dir,
        "migration_010_ok.py",
        """
from sqlalchemy import text

MIGRATION_ID = "failure_010_v1"

async def migrate(session):
    await session.execute(text("CREATE TABLE failure_marker (value TEXT NOT NULL)"))
    await session.execute(text("INSERT INTO failure_marker (value) VALUES ('first')"))
""",
    )
    _write_migration_script(
        migration_scripts_dir,
        "migration_020_fail.py",
        """
MIGRATION_ID = "failure_020_v1"

async def migrate(session):
    raise RuntimeError("expected migration failure")
""",
    )
    _write_migration_script(
        migration_scripts_dir,
        "migration_030_must_not_run.py",
        """
from sqlalchemy import text

MIGRATION_ID = "failure_030_v1"

async def migrate(session):
    await session.execute(text("INSERT INTO failure_marker (value) VALUES ('third')"))
""",
    )

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="expected migration failure"):
            await bootstrap.init_database_schema(session)
        await session.rollback()
        values = (await session.execute(text("SELECT value FROM failure_marker ORDER BY rowid"))).scalars().all()
        records = (await session.execute(text("SELECT script_name FROM migration_record ORDER BY id"))).scalars().all()

    assert values == ["first"]
    assert records == ["migration_010_ok.py"]


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption_point", ["ddl", "record"], ids=["after-ddl", "after-record"])
async def test_interrupted_migration_rolls_back_current_step_and_resumes(
    isolated_database,
    interruption_point: str,
) -> None:
    """验证迁移中断后的已提交状态、DDL 保留和后续重复初始化续跑。"""
    session_factory, migration_scripts_dir = isolated_database
    admin_uid = "bootstrap-interruption-admin"
    await bootstrap.create_database_tables()
    async with session_factory() as session:
        session.add(User(uid=admin_uid, username=admin_uid, is_superuser=True))
        session.add(SystemSetting(key="log_max_entries", value="42"))
        await session.commit()

    _write_migration_script(
        migration_scripts_dir,
        "migration_010_bootstrap_progress.py",
        """
from sqlalchemy import text


MIGRATION_ID = "bootstrap_interruption_010_v1"


async def migrate(session):
    await session.execute(
        text("CREATE TABLE bootstrap_progress (id INTEGER PRIMARY KEY, step VARCHAR(50))")
    )
    await session.execute(
        text("INSERT INTO bootstrap_progress (id, step) VALUES (:id, :step)"),
        {"id": 1, "step": "first"},
    )
""",
    )
    _write_migration_script(
        migration_scripts_dir,
        "migration_020_bootstrap_retry.py",
        """
from sqlalchemy import text


MIGRATION_ID = "bootstrap_interruption_020_v1"


async def migrate(session):
    await session.execute(
        text("CREATE TABLE IF NOT EXISTS bootstrap_retry_payload (id INTEGER PRIMARY KEY)")
    )
    await session.execute(
        text("INSERT INTO bootstrap_progress (id, step) VALUES (:id, :step)"),
        {"id": 2, "step": "resumed"},
    )
""",
    )
    _write_migration_script(
        migration_scripts_dir,
        "migration_030_bootstrap_after.py",
        """
from sqlalchemy import text


MIGRATION_ID = "bootstrap_interruption_030_v1"


async def migrate(session):
    await session.execute(
        text("INSERT INTO bootstrap_progress (id, step) VALUES (:id, :step)"),
        {"id": 3, "step": "after"},
    )
""",
    )

    def _interrupt_after_target(
        _connection,
        _cursor,
        statement,
        parameters,
        _execution_context,
        executemany,
    ) -> None:
        """仅在 020 的目标语句及参数实际执行成功后中断。"""
        normalized_statement = " ".join(statement.split())
        if interruption_point == "ddl" and normalized_statement == "CREATE TABLE IF NOT EXISTS bootstrap_retry_payload (id INTEGER PRIMARY KEY)" and parameters == () and not executemany:
            raise RuntimeError("bootstrap interrupted")
        if (
            interruption_point == "record"
            and normalized_statement == "INSERT INTO migration_record (migration_id, script_name) VALUES (?, ?)"
            and parameters
            == (
                "bootstrap_interruption_020_v1",
                "migration_020_bootstrap_retry.py",
            )
            and not executemany
        ):
            raise RuntimeError("bootstrap interrupted")

    sync_engine = bootstrap.engine.sync_engine
    event.listen(sync_engine, "after_cursor_execute", _interrupt_after_target)
    try:
        async with session_factory() as session:
            with pytest.raises(RuntimeError, match="bootstrap interrupted"):
                await bootstrap.init_system_data(session)
    finally:
        event.remove(sync_engine, "after_cursor_execute", _interrupt_after_target)

    async with session_factory() as session:
        progress = (await session.execute(text("SELECT id, step FROM bootstrap_progress ORDER BY id"))).all()
        migration_records = (await session.execute(text("SELECT migration_id, script_name FROM migration_record ORDER BY id"))).all()
        retry_payload = await session.scalar(
            text("SELECT name FROM sqlite_master WHERE type = 'table' AND name = :table_name"),
            {"table_name": "bootstrap_retry_payload"},
        )
        settings = (await session.execute(select(SystemSetting).order_by(SystemSetting.id))).scalars().all()
        profiles = (await session.execute(select(Profile).where(Profile.uid == admin_uid))).scalars().all()
        prompts = (await session.execute(select(PromptLibrary).where(PromptLibrary.uid == admin_uid))).scalars().all()

    assert progress == [(1, "first")]
    assert migration_records == [
        ("bootstrap_interruption_010_v1", "migration_010_bootstrap_progress.py"),
    ]
    assert retry_payload == "bootstrap_retry_payload"
    assert [(setting.key, setting.value) for setting in settings] == [("log_max_entries", "42")]
    assert profiles == []
    assert prompts == []

    async with session_factory() as session:
        await bootstrap.init_system_data(session)
    async with session_factory() as session:
        await bootstrap.init_system_data(session)

    async with session_factory() as session:
        progress = (await session.execute(text("SELECT id, step FROM bootstrap_progress ORDER BY id"))).all()
        migration_records = (await session.execute(text("SELECT migration_id, script_name FROM migration_record ORDER BY id"))).all()
        log_max_entries = await session.scalar(
            text("SELECT value FROM system_setting WHERE key = :key"),
            {"key": "log_max_entries"},
        )
        profiles = (await session.execute(select(Profile).where(Profile.uid == admin_uid))).scalars().all()
        prompts = (await session.execute(select(PromptLibrary).where(PromptLibrary.uid == admin_uid))).scalars().all()

    assert progress == [(1, "first"), (2, "resumed"), (3, "after")]
    assert migration_records == [
        ("bootstrap_interruption_010_v1", "migration_010_bootstrap_progress.py"),
        ("bootstrap_interruption_020_v1", "migration_020_bootstrap_retry.py"),
        ("bootstrap_interruption_030_v1", "migration_030_bootstrap_after.py"),
    ]
    assert log_max_entries == "42"
    assert len(profiles) == 1
    assert profiles[0].name == "default"
    assert profiles[0].is_default is True
    assert len(prompts) == 1
    assert prompts[0].name == "default"
    assert profiles[0].prompt_id == prompts[0].id


@pytest.mark.asyncio
async def test_repeated_system_initialization_handles_truncated_memory_embedding_index(
    isolated_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证截短索引名下重复初始化、默认设置及用户唯一约束。"""
    session_factory, migration_scripts_dir = isolated_database
    _write_migration_script(
        migration_scripts_dir,
        "migration_001_bootstrap_baseline.py",
        """
MIGRATION_ID = "bootstrap_baseline_001"


async def migrate(session):
    raise RuntimeError("baseline migration function must not execute")


raise RuntimeError("baseline migration module must not be imported")
""",
    )
    monkeypatch.setattr(bootstrap.engine.dialect, "max_index_name_length", 64)

    async with session_factory() as session:
        await bootstrap.init_system_data(session)
    async with session_factory() as session:
        await bootstrap.init_system_data(session)

    async with session_factory() as session:
        settings = {setting.key: setting.value for setting in (await session.execute(select(SystemSetting))).scalars().all()}
        migration_records = (await session.execute(text("SELECT migration_id, script_name FROM migration_record ORDER BY id"))).all()

    assert migration_records == [
        ("bootstrap_baseline_001", "migration_001_bootstrap_baseline.py"),
    ]
    assert settings[SETUP_STATUS_KEY] == SETUP_STATUS_PENDING
    assert settings[SETUP_ADMIN_UID_KEY] == ""
    for key, value in DEFAULT_SYSTEM_SETTINGS.items():
        assert settings[key] == value

    async with session_factory() as session:
        session.add(User(uid="truncated-index-uid", username="first-user"))
        await session.commit()

        session.add(User(uid="truncated-index-uid", username="second-user"))
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()
        users = (await session.execute(select(User).order_by(User.id))).scalars().all()

    assert len(users) == 1
    assert users[0].uid == "truncated-index-uid"
    assert users[0].username == "first-user"
