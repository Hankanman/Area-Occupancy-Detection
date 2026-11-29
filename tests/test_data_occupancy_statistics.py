"""Tests for the hourly occupancy statistics (#500).

The point of this module is that the prior computed from hourly totals is
the database's prior. The parity tests build random occupied, observed and
away spans and compute both ways with the database's own functions.
"""

from collections.abc import Generator
from datetime import datetime, timedelta
import random
from zoneinfo import ZoneInfo

import pytest

from custom_components.area_occupancy.const import MAX_PRIOR, MIN_PRIOR
from custom_components.area_occupancy.data.analysis import (
    compute_slot_priors,
    observed_coverage,
)
from custom_components.area_occupancy.data.occupancy_statistics import (
    hour_start,
    hourly_totals,
    priors_from_hours,
    seconds_per_hour,
    utc,
)
from homeassistant.util import dt as dt_util


@pytest.fixture(autouse=True)
def london() -> Generator[None]:
    """Local time with a DST change in the test window (25 Oct 2026)."""
    previous = dt_util.get_default_time_zone()
    dt_util.set_default_time_zone(ZoneInfo("Europe/London"))
    yield
    dt_util.set_default_time_zone(previous)


def _random_spans(
    rng: random.Random, start: datetime, end: datetime, count: int, longest_min: int
) -> list[tuple[datetime, datetime]]:
    spans = []
    for _ in range(count):
        offset = rng.uniform(0, (end - start).total_seconds())
        length = rng.uniform(30, longest_min * 60)
        s = start + timedelta(seconds=offset)
        spans.append((s, min(end, s + timedelta(seconds=length))))
    spans.sort()
    merged: list[tuple[datetime, datetime]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _total(spans: list[tuple[datetime, datetime]]) -> float:
    return sum((e - s).total_seconds() for s, e in spans)


class TestSecondsPerHour:
    def test_a_span_is_split_at_hour_boundaries(self) -> None:
        hours = seconds_per_hour([(utc(2026, 11, 1, 10, 45), utc(2026, 11, 1, 12, 15))])
        assert hours == {
            utc(2026, 11, 1, 10): 900.0,
            utc(2026, 11, 1, 11): 3600.0,
            utc(2026, 11, 1, 12): 900.0,
        }

    def test_hour_start(self) -> None:
        assert hour_start(utc(2026, 11, 1, 10, 59)) == utc(2026, 11, 1, 10)


class TestParityWithTheDatabase:
    @pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
    def test_same_priors_as_the_database(self, seed: int) -> None:
        """Global prior, all weekly slots and their week counts match exactly.

        The window starts on an hour (the statistics' resolution) and spans
        the 25 October DST change; ``now`` is mid-hour, so the hour in
        progress counts for the global prior but not for its slot.
        """
        rng = random.Random(seed)
        period_start = utc(2026, 10, 10)
        now = utc(2026, 11, 2, 14, 37)
        observed_raw = _random_spans(rng, period_start, now, 120, 600)
        occupied_raw = _random_spans(rng, period_start, now, 300, 90)
        away = _random_spans(rng, period_start, now, 4, 1500)

        coverage, occupied = observed_coverage(
            observed_raw, occupied_raw, period_start, now, away
        )
        db_global = max(MIN_PRIOR, min(MAX_PRIOR, _total(occupied) / _total(coverage)))
        db_slots, db_points = compute_slot_priors(
            occupied, period_start, now, observed=coverage
        )

        hours = hourly_totals(occupied, coverage)
        current = hours.pop(hour_start(now), (0.0, 0.0))
        result = priors_from_hours(hours, period_start, now, current)

        assert result.global_prior == pytest.approx(db_global, abs=1e-12)
        assert result.time_priors.keys() == db_slots.keys()
        for key, value in db_slots.items():
            assert result.time_priors[key] == pytest.approx(value, abs=1e-12), key
        assert result.data_points == db_points


class TestPriors:
    def test_warm_up_needs_25_observed_hours(self) -> None:
        start = utc(2026, 11, 1)
        hours = {start + timedelta(hours=h): (900.0, 3600.0) for h in range(24)}
        now = start + timedelta(hours=24, minutes=30)
        assert priors_from_hours(hours, start, now).global_prior is None
        result = priors_from_hours(hours, start, now, current=(0.0, 3600.0))
        # 24 x 900 occupied over 25 observed hours.
        assert result.global_prior == pytest.approx(21600 / 90000)

    def test_hours_before_the_window_are_left_out(self) -> None:
        start = utc(2026, 11, 2)
        hours = {
            start - timedelta(hours=1): (3600.0, 3600.0),
            **{start + timedelta(hours=h): (0.0, 3600.0) for h in range(30)},
        }
        result = priors_from_hours(hours, start, start + timedelta(hours=31))
        assert result.occupied_seconds == 0.0
        assert result.global_prior == MIN_PRIOR

    def test_unobserved_hours_count_for_nothing(self) -> None:
        start = utc(2026, 11, 2)
        hours = {start + timedelta(hours=h): (1800.0, 3600.0) for h in range(30)}
        hours[start + timedelta(hours=30)] = (0.0, 0.0)
        result = priors_from_hours(hours, start, start + timedelta(hours=40))
        assert result.observed_seconds == 30 * 3600
        assert result.global_prior == pytest.approx(0.5)
