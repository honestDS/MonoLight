"""
本文件集中定义发布资源与运行数据路径，构造用户级临时/审计路径并创建所需数据目录，具体业务文件读写由调用方负责。
"""

import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from app.core.constants import ERR_AUDIT_RECORD_ID_INVALID, ERR_AUDIT_USER_DIR_INVALID, ERR_AUDIT_USER_ID_INVALID, SKILLS_DIRECTORY
from app.core.i18n import t

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DASHBOARD_DIR = ROOT_DIR / "dashboard"
DASHBOARD_STATIC_DIR = ROOT_DIR / "app" / "static" / "dashboard"
DASHBOARD_INDEX_PATH = DASHBOARD_STATIC_DIR / "index.html"
DASHBOARD_PUBLIC_DIR = DASHBOARD_DIR / "public"
FAVICON_PATH = DASHBOARD_PUBLIC_DIR / "favicon.ico"

DATA_DIR = ROOT_DIR / "data"
SKILLS_DIR = ROOT_DIR / SKILLS_DIRECTORY
BUILTIN_SKILLS_DIR = ROOT_DIR / "app" / "builtin_skills"
SYSTEM_SECRETS_PATH = DATA_DIR / "system_secrets.json"
SYSTEM_SECRETS_LOCK_PATH = DATA_DIR / "system_secrets.lock"
LOGS_DIR = DATA_DIR / "logs"
AUDIT_DIR = DATA_DIR / "audit"
TEMP_DIR = ROOT_DIR / "temp"

SQLITE_DB_PATH = DATA_DIR / "monolight.db"
CHROMA_DB_PATH = DATA_DIR / "chromadb"
DEFAULT_LOG_FILE_PATH = LOGS_DIR / "monolight.log"
TOOLS_LOG_FILENAME = "tools.log"
USER_TEMP_DIR_PREFIX = "temp_"
AUDIT_FILE_PREFIX = "audit_"
AUDIT_FILE_SUFFIX = ".json"
TEST_SESSION_DB_PATH = Path(tempfile.gettempdir()) / "monolight_test_session.db"


def get_user_temp_dir(project_root: str | Path, uid: str) -> Path:
    # 说明：按指定项目根目录和用户标识构造用户临时目录路径。
    return Path(project_root) / TEMP_DIR.name / f"{USER_TEMP_DIR_PREFIX}{uid}"


def get_user_audit_dir(uid: str, *, audit_root: str | Path = AUDIT_DIR) -> Path:
    # 说明：校验用户标识并构造限定在审计根目录下的用户目录路径。
    if not uid or uid in {".", ".."} or PurePosixPath(uid).name != uid or PureWindowsPath(uid).name != uid:
        raise ValueError(t(ERR_AUDIT_USER_ID_INVALID))
    root_path = Path(audit_root).resolve(strict=False)
    user_path = root_path / f"{USER_TEMP_DIR_PREFIX}{uid}"
    if user_path.parent != root_path or user_path.name != f"{USER_TEMP_DIR_PREFIX}{uid}":
        raise ValueError(t(ERR_AUDIT_USER_DIR_INVALID))
    return user_path


def get_audit_file_path(uid: str, audit_record_id: int, *, audit_root: str | Path = AUDIT_DIR) -> Path:
    # 说明：检查审计编号至少为 1，并构造对应用户的报告文件路径。
    if audit_record_id < 1:
        raise ValueError(t(ERR_AUDIT_RECORD_ID_INVALID))
    return get_user_audit_dir(uid, audit_root=audit_root) / f"{AUDIT_FILE_PREFIX}{audit_record_id}{AUDIT_FILE_SUFFIX}"


def ensure_data_dirs() -> None:
    # 说明：创建数据、技能、日志、审计及向量存储目录。
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
