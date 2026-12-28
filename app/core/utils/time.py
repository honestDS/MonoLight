"""
按应用时区配置提供本地时间，并将数据库时间转换为时间戳。
"""

import os
from datetime import datetime, timedelta, timezone


def get_local_timezone() -> timezone:
    """
    根据环境变量 LOG_TZ_OFFSET 获取应用时区。
    默认为北京时间 (UTC+8)。
    """
    try:
        offset = int(os.getenv("LOG_TZ_OFFSET", "8"))
    except (ValueError, TypeError):
        offset = 8

    return timezone(timedelta(hours=offset))


def get_local_time() -> datetime:
    """获取当前带时区的本地时间。"""
    return datetime.now(get_local_timezone())


def to_timestamp(value: datetime) -> float:
    """数据库中无时区的时间按应用时区解释。"""
    if value.tzinfo is None:
        value = value.replace(tzinfo=get_local_timezone())
    return value.timestamp()
