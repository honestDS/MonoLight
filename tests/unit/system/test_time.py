from datetime import UTC, datetime, timedelta, timezone

import pytest

from app.core.utils.time import get_local_time, get_local_timezone, to_timestamp


@pytest.mark.parametrize("offset", [8, 0, -5])
def test_naive_timestamp_uses_configured_offset(monkeypatch, offset):
    monkeypatch.setenv("LOG_TZ_OFFSET", str(offset))
    value = datetime(2026, 1, 15, 12, 34, 56, 123456)
    expected = datetime(2026, 1, 15, 12, 34, 56, 123456, tzinfo=timezone(timedelta(hours=offset))).timestamp()

    assert to_timestamp(value) == expected


@pytest.mark.parametrize("offset", [8, 0, -5])
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (
            datetime(2026, 1, 15, 12, 34, 56, tzinfo=UTC),
            datetime(2026, 1, 15, 12, 34, 56, tzinfo=UTC).timestamp(),
        ),
        (
            datetime(2026, 1, 15, 12, 34, 56, tzinfo=timezone(timedelta(hours=5, minutes=30))),
            datetime(2026, 1, 15, 7, 4, 56, tzinfo=UTC).timestamp(),
        ),
    ],
)
def test_aware_timestamp_preserves_instant(monkeypatch, offset, value, expected):
    monkeypatch.setenv("LOG_TZ_OFFSET", str(offset))

    assert to_timestamp(value) == expected


@pytest.mark.parametrize("offset", [8, 0, -5])
def test_local_time_uses_configured_offset(monkeypatch, offset):
    monkeypatch.setenv("LOG_TZ_OFFSET", str(offset))

    assert get_local_time().utcoffset() == timedelta(hours=offset)


@pytest.mark.parametrize("setting", [None, "invalid", ""])
def test_local_timezone_defaults_to_utc_plus_eight(monkeypatch, setting):
    monkeypatch.delenv("LOG_TZ_OFFSET", raising=False)
    if setting is not None:
        monkeypatch.setenv("LOG_TZ_OFFSET", setting)

    assert get_local_timezone().utcoffset(None) == timedelta(hours=8)
