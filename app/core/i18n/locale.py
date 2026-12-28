"""
定义默认及受支持语言，负责语言资源枚举和外部语言标识规范化。
"""

from pathlib import Path
from typing import Literal

DEFAULT_LOCALE = "zh"


def get_available_locales(*, default_first: bool = False) -> tuple[str, ...]:
    """枚举语言资源目录、补齐默认语言并按选项将默认语言前置。"""
    locales_dir = Path(__file__).parent / "locales"
    locales = sorted(path.name for path in locales_dir.iterdir() if path.is_dir() and not path.name.startswith("__"))
    if DEFAULT_LOCALE not in locales:
        locales.insert(0, DEFAULT_LOCALE)
    if default_first:
        locales = [DEFAULT_LOCALE, *(locale for locale in locales if locale != DEFAULT_LOCALE)]
    return tuple(locales)


SUPPORTED_LOCALES = get_available_locales()
type SupportedLocale = Literal[*SUPPORTED_LOCALES]


def normalize_locale(raw: str | None) -> str:
    """提取首个语言偏好、统一为受支持的主语言标识并按默认语言兜底。"""
    if not raw:
        return DEFAULT_LOCALE

    lang = raw.split(",", 1)[0].split(";", 1)[0].replace("_", "-").split("-", 1)[0].strip().lower()

    if lang in SUPPORTED_LOCALES:
        return lang

    return DEFAULT_LOCALE
