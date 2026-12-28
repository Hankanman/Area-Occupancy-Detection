"""Time normalization utilities.

Timezone policy for this integration:

- Runtime arithmetic/comparisons: **timezone-aware UTC** datetimes.
- Wall-clock bucketing (time priors, daily/weekly/monthly grouping): **Home Assistant local timezone**.
"""

from __future__ import annotations

from datetime import datetime

from homeassistant.util import dt as dt_util


def to_utc(value: datetime) -> datetime:
    """Return a timezone-aware UTC datetime.

    - If `value` is naive, it is assumed to already be UTC.
    - If `value` is timezone-aware in a non-UTC timezone, it is converted to UTC.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=dt_util.UTC)
    return value.astimezone(dt_util.UTC)


def to_local(value: datetime) -> datetime:
    """Return a timezone-aware local datetime for wall-clock bucketing."""
    return dt_util.as_local(to_utc(value))


def local_hour_start(value: datetime) -> datetime:
    """Return the start, in UTC, of the local clock hour holding ``value``.

    Floored on the local clock, so zones offset by 30 or 45 minutes line up
    with the learned slots.
    """
    return to_utc(to_local(value).replace(minute=0, second=0, microsecond=0))


def utc_from_iso(raw: object) -> datetime | None:
    """A stored ISO time as UTC, or ``None`` if ``raw`` isn't a string.

    Text that isn't a time raises, so each reader keeps its own recovery.
    """
    return to_utc(datetime.fromisoformat(raw)) if isinstance(raw, str) else None


# Backwards-compatible aliases (keep time-related helpers out of utils.py)
def ensure_timezone_aware(value: datetime) -> datetime:
    """Ensure a datetime is timezone-aware, assuming UTC if naive.

    NOTE: This does NOT convert timezone-aware values to UTC.
    Prefer `to_utc()` for runtime arithmetic/comparisons.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=dt_util.UTC)
    return value


def ensure_utc_datetime(value: datetime) -> datetime:
    """Backwards-compatible alias for `to_utc()`."""
    return to_utc(value)
