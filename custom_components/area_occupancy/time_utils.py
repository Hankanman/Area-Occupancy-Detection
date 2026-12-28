"""Time normalization utilities.

Timezone policy for this integration:

- Runtime arithmetic/comparisons: **timezone-aware UTC** datetimes.
- Wall-clock bucketing (time priors, daily/weekly/monthly grouping): **Home Assistant local timezone**.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from datetime import datetime, time
from functools import cache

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


def value_at[T](series: Sequence[tuple[datetime, T]], when: datetime) -> T | None:
    """The value in force at ``when``; ``series`` is ``(from, value)``, by time."""
    i = bisect_right(series, when, key=lambda pair: pair[0])
    return series[i - 1][1] if i else None


# --- Sleep window --------------------------------------------------------------


@cache
def parse_time(value: str | None) -> time | None:
    """Parse an ``HH:MM:SS`` config string into a ``time``, or None.

    Cached: the room tracker asks twice for every step, and there are only
    ever a couple of distinct values (the sleep window's ends).
    """
    if not value:
        return None
    try:
        return datetime.strptime(value, "%H:%M:%S").time()
    except TypeError, ValueError:
        return None


def is_night(now: datetime, sleep_start: str | None, sleep_end: str | None) -> bool:
    """Whether ``now`` falls in the configured sleep window (wraps midnight).

    No valid window (missing, unparseable or empty) means never night: the
    distinction would be invented, not learned.
    """
    start, end = parse_time(sleep_start), parse_time(sleep_end)
    if start is None or end is None or start == end:
        return False
    current = to_local(now).time()
    if start < end:
        return start <= current < end
    return current >= start or current < end


def in_sleep_window(
    now: datetime, sleep_start: str | None, sleep_end: str | None
) -> bool:
    """Whether people may be asleep now: always, if no valid window is set."""
    start, end = parse_time(sleep_start), parse_time(sleep_end)
    if start is None or end is None or start == end:
        return True
    return is_night(now, sleep_start, sleep_end)
