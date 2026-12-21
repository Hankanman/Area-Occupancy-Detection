"""The learned occupancy forecast as a run of real hours (#695).

Behind the forecast sensor and the ``get_forecast`` action. The numbers are
:meth:`.prior.Prior.prior_for`, the same ones ``get_time_priors`` returns as
``slots_baseline`` for the time priors card; this module only puts them on a
timeline.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, TypedDict

from homeassistant.util import dt as dt_util

from ..time_utils import to_local, to_utc
from .forecast import FORECAST_RESPONSE_PRECISION
from .prior import DEFAULT_SLOT_MINUTES

if TYPE_CHECKING:
    from .prior import Prior

SLOT = timedelta(minutes=DEFAULT_SLOT_MINUTES)


class ForecastEntry(TypedDict):
    """One hour of the forecast."""

    start: str
    probability: float | None


def floor_hour(value: datetime) -> datetime:
    """Return the start, in UTC, of the local clock hour holding ``value``.

    Floored on the local clock, so zones offset by 30 or 45 minutes line up
    with the learned slots.
    """
    return to_utc(to_local(value).replace(minute=0, second=0, microsecond=0))


def _following(hour: datetime) -> datetime:
    """Return the start, in UTC, of the entry after the one starting at ``hour``.

    An hour later, pulled back to the local clock's hour: where clocks move by
    30 minutes (Lord Howe) a plain hour would stay on :30 and read the wrong
    slot from then on.
    """
    step = floor_hour(hour + SLOT)
    return step if step > hour else hour + SLOT


def next_hour(now: datetime | None = None) -> datetime:
    """Return the start, in UTC, of the hour after the one holding ``now``."""
    return floor_hour(now or dt_util.utcnow()) + SLOT


def hourly_forecast(
    prior: Prior, start: datetime, end: datetime
) -> list[ForecastEntry]:
    """Return the learned forecast for every hour from ``start`` to ``end``.

    Args:
        prior: The area's prior.
        start: Aware datetime; the first entry is the hour holding it.
        end: Aware datetime; hours starting at or after it are left out.

    Returns:
        One entry per local clock hour as it happens, so a daylight-saving
        change skips or repeats one. ``start`` is local time with its offset. ``probability``
        is ``None`` for a weekly slot that has never been observed, which the
        card draws as "no data".
    """
    points = prior.all_time_prior_points()
    # Step in UTC: adding an hour to a local time is wall-clock arithmetic.
    hour = floor_hour(start)
    stop = to_utc(end)
    entries: list[ForecastEntry] = []
    while hour < stop:
        local = to_local(hour)
        day = local.weekday()
        slot = (local.hour * 60 + local.minute) // DEFAULT_SLOT_MINUTES
        probability = (
            round(prior.prior_for(day, slot), FORECAST_RESPONSE_PRECISION)
            if points.get((day, slot))
            else None
        )
        entries.append({"start": local.isoformat(), "probability": probability})
        hour = _following(hour)
    return entries
