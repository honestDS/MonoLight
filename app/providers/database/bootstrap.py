"""
数据库启动引导模块。

负责数据库建表、系统初始设置与默认配置，以及一次性迁移的调度，
并调用各领域 CRUD 和技能市场初始化入口；本模块不承载正常请求业务。
"""

import ast
import importlib.util
import logging
from pathlib import Path
from types import ModuleType

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import SQLModel

import app.models  # noqa
from app.core.builtin_skills import initialize_skill_marketplace
from app.core.constants import (
    ERR_DATABASE_TYPE_UNSUPPORTED,
    ERR_MIGRATION_FUNCTION_MISSING,
    ERR_MIGRATION_ID_INVALID,
    ERR_MIGRATION_SCRIPT_INVALID,
    SETUP_STATUS_COMPLETED,
)
from app.core.crud.account.user import user_crud
from app.core.crud.profile.profile import profile_crud
from app.core.crud.profile.prompt import prompt_crud
from app.core.crud.system.setting import system_setting_crud
from app.core.i18n import t
from app.core.prompts import DEFAULT_PROMPT_CONTENT
from app.models.profile import (
    ProfileConfig,
)
from app.sqlite_runtime import log_sqlite_runtime

from .client import engine
from .sqlite import prepare_sqlite_database

logger = logging.getLogger("uvicorn.error")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MIGRATION_SCRIPTS_DIR = PROJECT_ROOT / "scripts"
MIGRATION_RECORD_TABLE = "migration_record"
MIGRATION_FILE_PREFIX = "migration_"
MIGRATION_FILE_SUFFIX = ".py"


def build_default_profile_configs() -> dict:
    # 以 ProfileConfig 生成完整默认配置字典。
    default_config_obj = ProfileConfig(
        channel={},
        security={},
        tool={},
        other={},
    )
    return default_config_obj.model_dump()


async def ensure_default_profile_for_user(session: AsyncSession, uid: str | None) -> None:
    # 为存在且没有任何 Profile 的用户确保默认提示词和默认 Profile。
    if not uid:
        return

    user_obj = await user_crud.get_by_uid(session, uid, lock_for_reference_write=True)
    if not user_obj or await profile_crud.get_by_uid(session, uid):
        return

    prompt_obj = await prompt_crud.get_by_name(session, name="default", uid=uid)
    if prompt_obj:
        prompt_obj = await prompt_crud.get_visible(session, prompt_obj.id, uid=uid, lock_for_reference_write=True)
    if not prompt_obj:
        prompt_obj = await prompt_crud.create(session, obj_in={"name": "default", "content": DEFAULT_PROMPT_CONTENT, "uid": uid}, commit=False)

    await profile_crud.create(
        session,
        obj_in={
            "name": "default",
            "uid": uid,
            "prompt_id": prompt_obj.id,
            "configs": build_default_profile_configs(),
            "is_default": True,
        },
    )


async def _initialize_setup_state_and_get_admin_uid(session: AsyncSession) -> str | None:
    # 初始化首次设置状态并返回经确认且仍有管理员权限的用户标识。
    superuser = await user_crud.get_superuser(session)
    admin_uid = superuser.uid if superuser else None
    status, confirmed_admin_uid = await system_setting_crud.initialize_setup_state(session, admin_uid=admin_uid)
    if status != SETUP_STATUS_COMPLETED or not confirmed_admin_uid:
        return None

    admin_user = await user_crud.get_by_uid(session, confirmed_admin_uid)
    if admin_user and admin_user.is_superuser:
        return admin_user.uid
    return None


async def ensure_migration_record_table(session: AsyncSession, *, commit: bool = True) -> None:
    # 按 SQLite/MySQL 方言创建迁移记录表并按需提交。
    dialect_name = session.get_bind().dialect.name
    if dialect_name == "mysql":
        id_definition = "INTEGER PRIMARY KEY AUTO_INCREMENT"
    elif dialect_name == "sqlite":
        id_definition = "INTEGER PRIMARY KEY AUTOINCREMENT"
    else:
        raise RuntimeError(t(ERR_DATABASE_TYPE_UNSUPPORTED, database_type=dialect_name))
    await session.execute(
        text(
            f"""
            CREATE TABLE IF NOT EXISTS {MIGRATION_RECORD_TABLE} (
                id {id_definition},
                migration_id VARCHAR(255) NOT NULL UNIQUE,
                script_name VARCHAR(255) NOT NULL,
                executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP NOT NULL
            )
            """
        )
    )
    if commit:
        await session.commit()


async def has_migration_executed(session: AsyncSession, migration_id: str) -> bool:
    # 查询指定迁移是否有执行记录。
    result = await session.execute(
        text(f"SELECT 1 FROM {MIGRATION_RECORD_TABLE} WHERE migration_id = :migration_id LIMIT 1"),
        {"migration_id": migration_id},
    )
    return result.scalar() is not None


async def get_executed_migration_ids(session: AsyncSession) -> set[str]:
    # 读取全部已登记迁移标识。
    result = await session.execute(text(f"SELECT migration_id FROM {MIGRATION_RECORD_TABLE}"))
    return set(result.scalars().all())


async def mark_migration_executed(session: AsyncSession, migration_id: str, script_name: str) -> None:
    # 写入迁移完成记录，提交由调用方控制。
    await session.execute(
        text(
            f"""
            INSERT INTO {MIGRATION_RECORD_TABLE} (migration_id, script_name)
            VALUES (:migration_id, :script_name)
            """
        ),
        {"migration_id": migration_id, "script_name": script_name},
    )


def load_migration_module(script_path: Path) -> ModuleType:
    # 动态加载并执行指定迁移模块顶层代码。
    module_name = f"monoligh_migration_{script_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(t(ERR_MIGRATION_SCRIPT_INVALID, script_name=script_path.name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_migration_metadata(script_path: Path) -> tuple[Path, str]:
    # 通过语法树静态校验迁移标识和 migrate 入口，返回路径及标识而不导入执行脚本。
    try:
        source = script_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(script_path))
    except (OSError, SyntaxError, UnicodeError, ValueError, TypeError) as error:
        raise RuntimeError(t(ERR_MIGRATION_SCRIPT_INVALID, script_name=script_path.name)) from error

    migration_id_node: ast.expr | None = None
    has_migration_id = False
    has_migrate_function = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "migrate":
            has_migrate_function = True
        if isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == "MIGRATION_ID" for target in node.targets):
                has_migration_id = True
                migration_id_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "MIGRATION_ID":
            has_migration_id = True
            migration_id_node = node.value

    migration_id: str = script_path.stem
    if has_migration_id:
        if not isinstance(migration_id_node, ast.Constant) or not isinstance(migration_id_node.value, str):
            raise RuntimeError(t(ERR_MIGRATION_ID_INVALID, script_name=script_path.name))
        migration_id = migration_id_node.value
        if not migration_id.strip():
            raise RuntimeError(t(ERR_MIGRATION_ID_INVALID, script_name=script_path.name))
    if not has_migrate_function:
        raise RuntimeError(t(ERR_MIGRATION_FUNCTION_MISSING, script_name=script_path.name))
    return script_path, migration_id


def iter_migration_scripts() -> list[Path]:
    # 按文件名字典序列出迁移脚本。
    if not MIGRATION_SCRIPTS_DIR.exists():
        return []
    return sorted(path for path in MIGRATION_SCRIPTS_DIR.iterdir() if path.is_file() and path.name.startswith(MIGRATION_FILE_PREFIX) and path.name.endswith(MIGRATION_FILE_SUFFIX))


async def _is_fresh_deployment(session: AsyncSession) -> bool:
    # 依据初始化状态与管理员记录判断全新部署。
    setup_status = await system_setting_crud.get_setup_status(session)
    superuser = await user_crud.get_superuser(session)
    return setup_status is None and superuser is None


async def _mark_all_migrations_executed(session: AsyncSession, migration_metadata: list[tuple[Path, str]]) -> None:
    # 为全新部署批量登记迁移并提交记录。
    dialect_name = session.get_bind().dialect.name
    if dialect_name == "mysql":
        insert_prefix = "INSERT IGNORE"
    elif dialect_name == "sqlite":
        insert_prefix = "INSERT OR IGNORE"
    else:
        raise RuntimeError(t(ERR_DATABASE_TYPE_UNSUPPORTED, database_type=dialect_name))

    if migration_metadata:
        await session.execute(
            text(
                f"""
                {insert_prefix} INTO {MIGRATION_RECORD_TABLE} (migration_id, script_name)
                VALUES (:migration_id, :script_name)
                """
            ),
            [{"migration_id": migration_id, "script_name": script_path.name} for script_path, migration_id in migration_metadata],
        )
    await session.commit()


async def _restore_missing_indexes(session: AsyncSession) -> None:
    """依据当前模型元数据恢复已建表中缺失的索引。"""
    connection = await session.connection()

    def _restore_indexes(connection) -> None:
        """按表名和索引名顺序创建模型中缺失的索引。"""
        identifier_preparer = connection.dialect.identifier_preparer
        inspector = inspect(connection)
        for table_name in sorted(SQLModel.metadata.tables):
            table = SQLModel.metadata.tables[table_name]
            if not table.indexes:
                continue
            existing_index_names: set[str] = set()
            for index_info in inspector.get_indexes(table.name, schema=table.schema):
                existing_index_names.add(identifier_preparer.quote(index_info["name"]))
            for index in sorted(table.indexes, key=lambda model_index: model_index.name):
                index_name = identifier_preparer.format_index(index)
                if index_name in existing_index_names:
                    continue
                index.create(connection)

    await connection.run_sync(_restore_indexes)


async def run_once_migration_scripts(session: AsyncSession) -> None:
    # 读取迁移记录后，全新部署登记历史迁移，其余部署按顺序运行未执行迁移并逐项提交。
    migration_metadata: list[tuple[Path, str]] = []
    for script_path in iter_migration_scripts():
        metadata = read_migration_metadata(script_path)
        migration_metadata.append(metadata)
    await ensure_migration_record_table(session)
    executed_migration_ids = await get_executed_migration_ids(session)
    if not executed_migration_ids and await _is_fresh_deployment(session):
        await _restore_missing_indexes(session)
        await _mark_all_migrations_executed(session, migration_metadata)
        return

    for script_path, static_migration_id in migration_metadata:
        if static_migration_id in executed_migration_ids:
            continue
        module = load_migration_module(script_path)
        migration_id = getattr(module, "MIGRATION_ID", script_path.stem)
        migrate_func = getattr(module, "migrate", None)
        if not isinstance(migration_id, str) or not migration_id.strip() or migration_id != static_migration_id:
            raise RuntimeError(t(ERR_MIGRATION_ID_INVALID, script_name=script_path.name))
        if not callable(migrate_func):
            raise RuntimeError(t(ERR_MIGRATION_FUNCTION_MISSING, script_name=script_path.name))

        logger.info("MIGRATION: running %s", migration_id)
        await migrate_func(session)
        await mark_migration_executed(session, migration_id, script_path.name)
        await session.commit()
        executed_migration_ids.add(migration_id)
        logger.info("MIGRATION: completed %s", migration_id)

    await _restore_missing_indexes(session)
    await session.commit()


async def create_database_tables() -> None:
    # 先检查 SQLite 并建表，SQLite 时记录运行库信息。
    await prepare_sqlite_database(engine)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    if engine.dialect.name == "sqlite":
        log_sqlite_runtime()


async def init_database_schema(session: AsyncSession) -> None:
    # 协调建表、迁移和技能市场初始化。
    await create_database_tables()
    await run_once_migration_scripts(session)
    await initialize_skill_marketplace(session)


async def init_system_data(session: AsyncSession):
    # 协调数据库初始化、系统默认设置与确认管理员的默认 Profile 并提交。
    # 1. 基础表初始化与迁移
    await init_database_schema(session)
    confirmed_admin_uid = await _initialize_setup_state_and_get_admin_uid(session)

    # 2. 业务配置初始化
    await system_setting_crud.ensure_defaults(session)

    await ensure_default_profile_for_user(session, confirmed_admin_uid)

    await session.commit()
