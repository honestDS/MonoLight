"""
系统设置 CRUD 负责系统键值设置、初始化状态与会话记录、管理员标记，以及运行设置的读取与保存。
初始化流程与事务协调由上层流程承接，配置解析、持久化读写及提交后通知在本模块完成。
"""

from sqlalchemy import delete, update
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import (
    DEFAULT_LLM_REQUEST_MAX_SIZE_MB,
    DEFAULT_SYSTEM_LOG_MAX_ENTRIES,
    DEFAULT_SYSTEM_LOG_RETENTION_DAYS,
    ERR_DATABASE_TYPE_UNSUPPORTED,
    ERR_SETUP_STATUS_NOT_INITIALIZED,
    ERR_SYSTEM_SETTING_NOT_FOUND_AFTER_INSERT,
    LLM_REQUEST_MAX_SIZE_MB_UPPER_BOUND,
    SESSION_REPLY_RETENTION_LIMIT_UPPER_BOUND,
    SETUP_ADMIN_UID_KEY,
    SETUP_SESSION_RECORD_KEY,
    SETUP_STATUS_COMPLETED,
    SETUP_STATUS_CONFIGURING,
    SETUP_STATUS_KEY,
    SETUP_STATUS_PENDING,
    SKILL_MARKETPLACE_INITIALIZED_KEY,
    SUBAGENT_RETENTION_LIMIT,
    SYSTEM_LOG_MAX_ENTRIES_UPPER_BOUND,
    SYSTEM_LOG_RETENTION_DAYS_UPPER_BOUND,
)
from app.core.crud.base import CRUDBase
from app.core.exceptions import ParameterException
from app.core.i18n import t
from app.core.i18n.locale import DEFAULT_LOCALE, normalize_locale
from app.core.notifications.protocol import NotificationTopic
from app.core.notifications.transactions import notify_after_commit
from app.models.system_setting import ErrorDisplaySettings, SystemRuntimeSettings, SystemSetting

DEFAULT_SYSTEM_SETTINGS = {
    "log_locale": DEFAULT_LOCALE,
    "log_retention_days": str(DEFAULT_SYSTEM_LOG_RETENTION_DAYS),
    "log_max_entries": str(DEFAULT_SYSTEM_LOG_MAX_ENTRIES),
    "temp_dir_max_size_mb": "1024",
    "llm_request_max_size_mb": str(DEFAULT_LLM_REQUEST_MAX_SIZE_MB),
    "audit_retention_days": "90",
    "audit_report_email": "",
    "agent_work_max_concurrency": "4",
    "subagent_retention_limit": str(SUBAGENT_RETENTION_LIMIT),
    "log_redaction_enabled": "false",
    "show_error_details": "true",
    "custom_error_message": "",
}


def _parse_llm_request_max_size_mb(value: str | None) -> int:
    # 解析 LLM 请求大小，应用默认值与范围限制。
    return _parse_bounded_int(
        value,
        default=DEFAULT_LLM_REQUEST_MAX_SIZE_MB,
        upper_bound=LLM_REQUEST_MAX_SIZE_MB_UPPER_BOUND,
    )


def _parse_log_redaction_enabled(value: str | None) -> bool:
    # 解析日志脱敏开关。
    return value is not None and value.strip().lower() == "true"


def _parse_bounded_int(value: str | None, *, default: int, upper_bound: int) -> int:
    # 解析带默认值和上限的整数配置。
    try:
        parsed = int(value) if value is not None else None
    except (TypeError, ValueError):
        return default
    if parsed is None or not 1 <= parsed <= upper_bound:
        return default
    return parsed


def _parse_log_retention(values: dict[str, str | None]) -> tuple[int, int]:
    # 解析日志保留天数与日志条数，应用默认值和范围限制。
    return (
        _parse_bounded_int(
            values.get("log_retention_days"),
            default=DEFAULT_SYSTEM_LOG_RETENTION_DAYS,
            upper_bound=SYSTEM_LOG_RETENTION_DAYS_UPPER_BOUND,
        ),
        _parse_bounded_int(
            values.get("log_max_entries"),
            default=DEFAULT_SYSTEM_LOG_MAX_ENTRIES,
            upper_bound=SYSTEM_LOG_MAX_ENTRIES_UPPER_BOUND,
        ),
    )


def _parse_audit_retention_days(value: str | None) -> int:
    # 解析审计保留天数并应用默认值。
    try:
        return int(value) if value is not None else int(DEFAULT_SYSTEM_SETTINGS["audit_retention_days"])
    except (TypeError, ValueError):
        return int(DEFAULT_SYSTEM_SETTINGS["audit_retention_days"])


def _parse_error_display_settings(values: dict[str, str | None]) -> ErrorDisplaySettings:
    # 解析详细信息与自定义提示展示配置。
    show_error_details = values.get("show_error_details", "true")
    custom_error_message = values.get("custom_error_message", "")
    return ErrorDisplaySettings(
        show_error_details=show_error_details is None or show_error_details.strip().lower() != "false",
        custom_error_message=(custom_error_message or "").strip(),
    )


class CRUDSystemSetting(CRUDBase[SystemSetting, SystemSetting, SystemSetting]):
    async def get_by_key(self, db: AsyncSession, key: str) -> SystemSetting | None:
        # 按键读取系统设置记录。
        result = await db.execute(select(SystemSetting).where(SystemSetting.key == key))
        return result.scalars().first()

    async def _insert_if_missing(self, db: AsyncSession, *, key: str, value: str) -> SystemSetting:
        # 按数据库方言创建初始记录或保留已有值，返回当前记录交调用方提交。
        dialect_name = db.get_bind().dialect.name
        if dialect_name == "sqlite":
            statement = sqlite_insert(SystemSetting).values(key=key, value=value).on_conflict_do_nothing(index_elements=["key"])
        elif dialect_name == "mysql":
            statement = mysql_insert(SystemSetting).values(key=key, value=value).on_duplicate_key_update(value=SystemSetting.value)
        else:
            raise RuntimeError(t(ERR_DATABASE_TYPE_UNSUPPORTED, database_type=dialect_name))
        await db.execute(statement)
        db_obj = await self.get_by_key(db, key)
        if db_obj is None:
            raise RuntimeError(t(ERR_SYSTEM_SETTING_NOT_FOUND_AFTER_INSERT, setting_key=key))
        return db_obj

    async def get_setup_status(self, db: AsyncSession) -> str | None:
        # 读取初始化状态设置并返回当前状态值。
        db_obj = await self.get_by_key(db, SETUP_STATUS_KEY)
        return db_obj.value if db_obj else None

    async def get_setup_session_record(self, db: AsyncSession) -> str | None:
        # 读取初始化会话记录并返回当前会话值。
        db_obj = await self.get_by_key(db, SETUP_SESSION_RECORD_KEY)
        return db_obj.value if db_obj else None

    async def initialize_setup_session_record(self, db: AsyncSession, *, value: str) -> str:
        # 读取或创建初始化会话记录，返回当前会话值。
        db_obj = await self._insert_if_missing(db, key=SETUP_SESSION_RECORD_KEY, value=value)
        return db_obj.value

    async def replace_setup_session_record(self, db: AsyncSession, *, expected_value: str, new_value: str) -> bool:
        # 按期望值替换初始化会话记录，返回条件更新结果。
        result = await db.execute(update(SystemSetting).where(SystemSetting.key == SETUP_SESSION_RECORD_KEY, SystemSetting.value == expected_value).values(value=new_value).execution_options(synchronize_session=False))
        return (result.rowcount or 0) == 1

    async def clear_setup_session_record(self, db: AsyncSession) -> None:
        # 清理初始化会话记录，交调用方完成事务提交。
        await db.execute(delete(SystemSetting).where(SystemSetting.key == SETUP_SESSION_RECORD_KEY))

    async def get_setup_admin_uid(self, db: AsyncSession) -> str | None:
        # 读取确认管理员标记并返回管理员标识。
        db_obj = await self.get_by_key(db, SETUP_ADMIN_UID_KEY)
        if db_obj is None or db_obj.value == "":
            return None
        return db_obj.value

    async def get_llm_request_max_size_mb(self, db: AsyncSession) -> int:
        # 读取并解析 LLM 请求大小配置，应用默认值与范围限制。
        db_obj = await self.get_by_key(db, "llm_request_max_size_mb")
        return _parse_llm_request_max_size_mb(db_obj.value if db_obj else None)

    async def get_log_redaction_enabled(self, db: AsyncSession) -> bool:
        # 读取并解析日志脱敏开关。
        result = await db.execute(select(SystemSetting.value).where(SystemSetting.key == "log_redaction_enabled"))
        return _parse_log_redaction_enabled(result.scalar_one_or_none())

    async def get_error_display_settings(self, db: AsyncSession, *, lock_for_update: bool = False) -> ErrorDisplaySettings:
        # 读取并解析详细信息与自定义提示展示配置，按需加锁。
        statement = select(SystemSetting.key, SystemSetting.value).where(SystemSetting.key.in_(("show_error_details", "custom_error_message")))
        if lock_for_update:
            statement = statement.with_for_update()
        result = await db.execute(statement)
        return _parse_error_display_settings(dict(result.all()))

    async def get_log_retention(self, db: AsyncSession, *, lock_for_update: bool = False) -> tuple[int, int]:
        # 读取并解析日志保留天数与条数配置，按需加锁。
        statement = select(SystemSetting.key, SystemSetting.value).where(SystemSetting.key.in_(("log_retention_days", "log_max_entries")))
        if lock_for_update:
            statement = statement.with_for_update()
        result = await db.execute(statement)
        return _parse_log_retention(dict(result.all()))

    async def get_audit_retention_days(self, db: AsyncSession, *, lock_for_update: bool = False) -> int:
        # 读取并解析审计保留天数配置，按需加锁并归一化为运行设置值。
        statement = select(SystemSetting.value).where(SystemSetting.key == "audit_retention_days")
        if lock_for_update:
            statement = statement.with_for_update()
        result = await db.execute(statement)
        days = _parse_audit_retention_days(result.scalar_one_or_none())
        return SystemRuntimeSettings(audit_retention_days=days).audit_retention_days

    async def initialize_setup_state(self, db: AsyncSession, *, admin_uid: str | None) -> tuple[str, str | None]:
        # 根据管理员标识设置初始化状态，返回当前状态与管理员标识，交调用方提交。
        initial_status = SETUP_STATUS_COMPLETED if admin_uid else SETUP_STATUS_PENDING
        await self._insert_if_missing(db, key=SETUP_STATUS_KEY, value=initial_status)
        await self._insert_if_missing(db, key=SETUP_ADMIN_UID_KEY, value=admin_uid or "")
        if admin_uid:
            await db.execute(update(SystemSetting).where(SystemSetting.key == SETUP_STATUS_KEY).values(value=SETUP_STATUS_COMPLETED).execution_options(synchronize_session=False))
            await db.execute(update(SystemSetting).where(SystemSetting.key == SETUP_ADMIN_UID_KEY, SystemSetting.value == "").values(value=admin_uid).execution_options(synchronize_session=False))
        status = await self.get_setup_status(db)
        if status is None:
            raise RuntimeError(t(ERR_SETUP_STATUS_NOT_INITIALIZED))
        return status, await self.get_setup_admin_uid(db)

    async def claim_setup(self, db: AsyncSession) -> bool:
        # 按当前阶段领取初始化流程并推进至配置阶段，返回领取结果。
        result = await db.execute(update(SystemSetting).where(SystemSetting.key == SETUP_STATUS_KEY, SystemSetting.value == SETUP_STATUS_PENDING).values(value=SETUP_STATUS_CONFIGURING).execution_options(synchronize_session=False))
        return (result.rowcount or 0) == 1

    async def claim_skill_marketplace_initialization(self, db: AsyncSession) -> bool:
        # 领取技能市场首次安装标记，交上层执行安装并返回领取结果。
        await self._insert_if_missing(db, key=SKILL_MARKETPLACE_INITIALIZED_KEY, value="false")
        result = await db.execute(update(SystemSetting).where(SystemSetting.key == SKILL_MARKETPLACE_INITIALIZED_KEY, SystemSetting.value == "false").values(value="true").execution_options(synchronize_session=False))
        return (result.rowcount or 0) == 1

    async def set_setup_admin_uid(self, db: AsyncSession, *, admin_uid: str) -> bool:
        # 写入确认管理员标记，返回条件更新结果，交调用方提交。
        result = await db.execute(update(SystemSetting).where(SystemSetting.key == SETUP_ADMIN_UID_KEY).values(value=admin_uid).execution_options(synchronize_session=False))
        return (result.rowcount or 0) == 1

    async def complete_setup(self, db: AsyncSession) -> bool:
        # 按当前配置阶段推进初始化完成状态，返回推进结果。
        result = await db.execute(update(SystemSetting).where(SystemSetting.key == SETUP_STATUS_KEY, SystemSetting.value == SETUP_STATUS_CONFIGURING).values(value=SETUP_STATUS_COMPLETED).execution_options(synchronize_session=False))
        return (result.rowcount or 0) == 1

    async def get_runtime_settings(self, db: AsyncSession) -> SystemRuntimeSettings:
        # 读取并解析系统设置，归一化为运行设置模型。
        result = await db.execute(select(SystemSetting))
        values = {item.key: item.value for item in result.scalars().all()}
        raw_log_locale = values.get("log_locale", DEFAULT_SYSTEM_SETTINGS["log_locale"])
        raw_temp_dir_max_size_mb = values.get("temp_dir_max_size_mb", DEFAULT_SYSTEM_SETTINGS["temp_dir_max_size_mb"])
        raw_llm_request_max_size_mb = values.get("llm_request_max_size_mb", DEFAULT_SYSTEM_SETTINGS["llm_request_max_size_mb"])
        raw_audit_retention_days = values.get("audit_retention_days", DEFAULT_SYSTEM_SETTINGS["audit_retention_days"])
        raw_audit_report_email = values.get("audit_report_email", DEFAULT_SYSTEM_SETTINGS["audit_report_email"])
        raw_agent_work_max_concurrency = values.get("agent_work_max_concurrency", DEFAULT_SYSTEM_SETTINGS["agent_work_max_concurrency"])
        raw_subagent_retention_limit = values.get("subagent_retention_limit", DEFAULT_SYSTEM_SETTINGS["subagent_retention_limit"])
        raw_log_redaction_enabled = values.get("log_redaction_enabled", DEFAULT_SYSTEM_SETTINGS["log_redaction_enabled"])
        error_display_settings = _parse_error_display_settings(values)
        log_retention_days, log_max_entries = _parse_log_retention(values)
        try:
            temp_dir_max_size_mb = int(raw_temp_dir_max_size_mb)
        except (TypeError, ValueError):
            temp_dir_max_size_mb = int(DEFAULT_SYSTEM_SETTINGS["temp_dir_max_size_mb"])
        audit_retention_days = _parse_audit_retention_days(raw_audit_retention_days)
        try:
            agent_work_max_concurrency = int(raw_agent_work_max_concurrency)
        except (TypeError, ValueError):
            agent_work_max_concurrency = int(DEFAULT_SYSTEM_SETTINGS["agent_work_max_concurrency"])
        llm_request_max_size_mb = _parse_llm_request_max_size_mb(raw_llm_request_max_size_mb)
        subagent_retention_limit = _parse_bounded_int(
            raw_subagent_retention_limit,
            default=SUBAGENT_RETENTION_LIMIT,
            upper_bound=SESSION_REPLY_RETENTION_LIMIT_UPPER_BOUND,
        )
        return SystemRuntimeSettings(
            log_locale=normalize_locale(raw_log_locale),
            temp_dir_max_size_mb=temp_dir_max_size_mb,
            llm_request_max_size_mb=llm_request_max_size_mb,
            log_retention_days=log_retention_days,
            log_max_entries=log_max_entries,
            audit_retention_days=audit_retention_days,
            audit_report_email=str(raw_audit_report_email or "").strip(),
            agent_work_max_concurrency=agent_work_max_concurrency,
            subagent_retention_limit=subagent_retention_limit,
            log_redaction_enabled=_parse_log_redaction_enabled(raw_log_redaction_enabled),
            **error_display_settings.model_dump(),
        )

    async def update_runtime_settings(self, db: AsyncSession, settings: SystemRuntimeSettings) -> SystemRuntimeSettings:
        # 规范运行设置并更新常规字段，校验提示展示组合，登记事务后通知、提交并返回当前设置。
        provided_fields = set(settings.model_fields_set)
        error_display_fields_provided = bool(provided_fields.intersection({"show_error_details", "custom_error_message"}))
        normalized = settings.normalized()
        if error_display_fields_provided and db.get_bind().dialect.name == "sqlite":
            # SQLite 的校验和保存需处于同一写事务中。
            await db.execute(update(SystemSetting).where(SystemSetting.key.in_(("show_error_details", "custom_error_message"))).values(value=SystemSetting.value).execution_options(synchronize_session=False))
        existing_error_display_settings = await self.get_error_display_settings(
            db,
            lock_for_update=error_display_fields_provided,
        )
        effective_show_error_details = existing_error_display_settings.show_error_details
        effective_custom_error_message = existing_error_display_settings.custom_error_message
        if "show_error_details" in provided_fields:
            effective_show_error_details = normalized.show_error_details
        if "custom_error_message" in provided_fields:
            effective_custom_error_message = normalized.custom_error_message
        if error_display_fields_provided and not effective_show_error_details and not effective_custom_error_message:
            raise ParameterException(code=422)
        values = {
            "log_locale": normalized.log_locale,
            "temp_dir_max_size_mb": str(normalized.temp_dir_max_size_mb),
            "llm_request_max_size_mb": str(normalized.llm_request_max_size_mb),
            "audit_retention_days": str(normalized.audit_retention_days),
            "audit_report_email": normalized.audit_report_email,
            "agent_work_max_concurrency": str(normalized.agent_work_max_concurrency),
            "log_redaction_enabled": "true" if normalized.log_redaction_enabled else "false",
        }
        if "log_retention_days" in settings.model_fields_set:
            values["log_retention_days"] = str(normalized.log_retention_days)
        if "log_max_entries" in settings.model_fields_set:
            values["log_max_entries"] = str(normalized.log_max_entries)
        if "subagent_retention_limit" in provided_fields:
            values["subagent_retention_limit"] = str(normalized.subagent_retention_limit)
        if "show_error_details" in provided_fields:
            values["show_error_details"] = "true" if normalized.show_error_details else "false"
        if "custom_error_message" in provided_fields:
            values["custom_error_message"] = normalized.custom_error_message
        for key, value in values.items():
            db_obj = await self.get_by_key(db, key)
            if db_obj:
                db_obj.value = value
                db.add(db_obj)
            else:
                db.add(SystemSetting(key=key, value=value))
        notify_after_commit(db, NotificationTopic.SYSTEM_SETTINGS)
        await db.commit()
        return await self.get_runtime_settings(db)

    async def ensure_defaults(self, db: AsyncSession) -> None:
        # 补齐系统初始设置，交调用方提交。
        for key, value in DEFAULT_SYSTEM_SETTINGS.items():
            if not await self.get_by_key(db, key):
                db.add(SystemSetting(key=key, value=value))


system_setting_crud = CRUDSystemSetting(SystemSetting)
