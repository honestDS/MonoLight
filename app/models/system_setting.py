"""定义系统设置的持久化记录和运行设置校验结构。

涵盖错误显示、日志、资源与并发配置，设置读写由数据访问层负责。
"""

from pydantic import ConfigDict, StrictBool, StrictInt
from sqlmodel import Field, SQLModel

from app.core.constants import (
    CUSTOM_ERROR_MESSAGE_MAX_LENGTH,
    DEFAULT_LLM_REQUEST_MAX_SIZE_MB,
    DEFAULT_SYSTEM_LOG_MAX_ENTRIES,
    DEFAULT_SYSTEM_LOG_RETENTION_DAYS,
    LLM_REQUEST_MAX_SIZE_MB_UPPER_BOUND,
    SESSION_REPLY_RETENTION_LIMIT_UPPER_BOUND,
    SUBAGENT_RETENTION_LIMIT,
    SYSTEM_LOG_MAX_ENTRIES_UPPER_BOUND,
    SYSTEM_LOG_RETENTION_DAYS_UPPER_BOUND,
)
from app.core.i18n.locale import DEFAULT_LOCALE, normalize_locale


class SystemSettingBase(SQLModel):
    key: str = Field(index=True, unique=True, nullable=False, max_length=100)
    value: str = Field(nullable=False, max_length=1000)


class SystemSetting(SystemSettingBase, table=True):
    __tablename__ = "system_setting"

    id: int | None = Field(default=None, primary_key=True, index=True)


class ErrorDisplaySettings(SQLModel):
    show_error_details: StrictBool = Field(default=True)
    custom_error_message: str = Field(
        default="",
        max_length=CUSTOM_ERROR_MESSAGE_MAX_LENGTH,
    )


class SystemRuntimeSettings(ErrorDisplaySettings):
    log_locale: str = Field(default=DEFAULT_LOCALE)
    log_redaction_enabled: StrictBool = Field(default=False)
    log_retention_days: StrictInt = Field(
        default=DEFAULT_SYSTEM_LOG_RETENTION_DAYS,
        ge=1,
        le=SYSTEM_LOG_RETENTION_DAYS_UPPER_BOUND,
    )
    log_max_entries: StrictInt = Field(
        default=DEFAULT_SYSTEM_LOG_MAX_ENTRIES,
        ge=1,
        le=SYSTEM_LOG_MAX_ENTRIES_UPPER_BOUND,
    )
    temp_dir_max_size_mb: int = Field(default=1024, ge=1, le=1048576)
    llm_request_max_size_mb: int = Field(
        default=DEFAULT_LLM_REQUEST_MAX_SIZE_MB,
        ge=1,
        le=LLM_REQUEST_MAX_SIZE_MB_UPPER_BOUND,
    )
    audit_retention_days: int = Field(default=90, ge=1, le=3650)
    audit_report_email: str = Field(default="", max_length=320)
    agent_work_max_concurrency: int = Field(default=4, ge=1, le=100)
    subagent_retention_limit: StrictInt = Field(
        default=SUBAGENT_RETENTION_LIMIT,
        ge=1,
        le=SESSION_REPLY_RETENTION_LIMIT_UPPER_BOUND,
    )

    model_config = ConfigDict(validate_assignment=True)

    def normalized(self) -> "SystemRuntimeSettings":
        # 职责：原地规范化日志语言，去除邮箱和自定义提示首尾空白并返回当前对象。
        self.log_locale = normalize_locale(self.log_locale)
        self.audit_report_email = self.audit_report_email.strip()
        self.custom_error_message = self.custom_error_message.strip()
        return self
