"""
负责密码哈希与校验、JWT 签发与解析、OAuth2 Token 提取和当前用户认证。
系统密钥的生成、迁移和持久化由 app.core.system_secrets 负责。
"""

import os
from datetime import (
    UTC,
    datetime,
    timedelta,
)

import bcrypt
from fastapi import (
    Depends,
    HTTPException,
    status,
)
from fastapi.security import OAuth2PasswordBearer
from jose import (
    JWTError,
    jwt,
)
from starlette.requests import HTTPConnection

from app.core.constants import (
    ERR_UNAUTHORIZED,
    JWT_ALGORITHM,
)
from app.core.crud.account.user import user_crud
from app.core.system_secrets import get_jwt_secret_key
from app.models.user import User
from app.providers.database import AsyncSessionLocal


# OAuth2 方案
class UnifiedOAuth2PasswordBearer(OAuth2PasswordBearer):
    async def __call__(self, request: HTTPConnection) -> str | None:
        # 尝试从 Header 获取
        token: str | None = None
        try:
            # OAuth2PasswordBearer.__call__ expects Request, but Request is a subclass of HTTPConnection
            # and in FastAPI/Starlette, they are interchangeable for the purpose of header access.
            token = await super().__call__(request)  # type: ignore
        except HTTPException:
            # 如果 Header 没有（基类抛出异常），尝试从 Query Params 获取
            token = request.query_params.get("token")

        return token


oauth2_scheme = UnifiedOAuth2PasswordBearer(tokenUrl="api/v1/auth/login")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    验证密码。bcrypt 需要 bytes 格式。
    """
    try:
        if not plain_password or not hashed_password:
            return False
        password_bytes = plain_password.encode("utf-8")
        hashed_bytes = hashed_password.encode("utf-8")
        return bcrypt.checkpw(password_bytes, hashed_bytes)
    except Exception:
        return False


def get_password_hash(password: str) -> str:
    """
    生成密码哈希。
    """
    password_bytes = password.encode("utf-8")
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(password_bytes, salt)
    return hashed.decode("utf-8")


def create_access_token(data: dict, expires_delta: timedelta | None = None) -> str:
    # 签发 JWT 访问令牌，并写入指定或系统配置的过期时间。
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(UTC) + expires_delta
    else:
        expire = datetime.now(UTC) + timedelta(minutes=float(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", 60)))
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, get_jwt_secret_key(), algorithm=JWT_ALGORITHM)
    return encoded_jwt


async def get_current_user(token: str = Depends(oauth2_scheme)) -> User:
    # 校验访问令牌并查询仍启用的用户，返回当前认证账号。
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=ERR_UNAUTHORIZED,
        headers={"WWW-Authenticate": "Bearer"},
    )
    if token is None or token == "":
        raise credentials_exception
    try:
        payload = jwt.decode(token, get_jwt_secret_key(), algorithms=[JWT_ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    async with AsyncSessionLocal() as session:
        user = await user_crud.get_by_username(db=session, username=username)
    if user is None or user.is_active is not True:
        raise credentials_exception
    return user
