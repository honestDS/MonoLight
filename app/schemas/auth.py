"""
定义登录及修改密码请求的数据结构与密码输入校验边界。
本文件仅校验密码格式，身份认证和密码更新由认证服务负责。
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.validation import validate_password


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=50, examples=["admin"])
    password: str = Field(..., min_length=1, max_length=72, examples=["password"])


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=72)
    new_password: str = Field(..., min_length=8, max_length=72)

    model_config = ConfigDict(extra="forbid")

    @field_validator("current_password")
    @classmethod
    def validate_current_password(cls, value: str) -> str:
        # 按原密码输入规则检查非空、字符长度和 UTF-8 字节上限。
        return validate_password(value, minimum_length=1, require_non_empty=True)

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, value: str) -> str:
        # 按公共新密码规则检查最小长度和 UTF-8 字节上限。
        return validate_password(value, require_non_empty=True)
