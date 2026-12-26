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
from custom_components.area_occupancy.learning.analysis import (
    compute_slot_priors,
    observed_coverage,
)
from custom_components.area_occupancy.learning.occupancy_statistics import (
    HourAccumulator,
    HourTotals,
    half_hour_offsets,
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
    @pytest.mark.parametrize(
        "zone", ["Europe/London", "Asia/Kolkata", "America/St_Johns"]
    )
    def test_same_priors_as_the_database(self, seed: int, zone: str) -> None:
        """Global prior, all weekly slots and their week counts match exactly.

        The window starts on an hour and spans the October/November clock
        changes; ``now`` is mid-hour, so the hour in progress counts for the
        global prior but not for its slot. Half-hour zones (India,
        Newfoundland) are exact too, from the first-half series.
        """
        dt_util.set_default_time_zone(ZoneInfo(zone))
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
        current = hours.pop(hour_start(now), HourTotals(0.0, 0.0))
        result = priors_from_hours(hours, period_start, now, current)

        assert result.global_prior == pytest.approx(db_global, abs=1e-12)
        assert result.time_priors.keys() == db_slots.keys()
        for key, value in db_slots.items():
            assert result.time_priors[key] == pytest.approx(value, abs=1e-12), key
        assert result.data_points == db_points


class TestPriors:
    def test_warm_up_needs_25_observed_hours(self) -> None:
        start = utc(2026, 11, 1)
        hours = {
            start + timedelta(hours=h): HourTotals(900.0, 3600.0, 450.0, 1800.0)
            for h in range(24)
        }
        now = start + timedelta(hours=24, minutes=30)
        assert priors_from_hours(hours, start, now).global_prior is None
        result = priors_from_hours(
            hours, start, now, current=HourTotals(0.0, 3600.0, 0.0, 1800.0)
        )
        # 24 x 900 occupied over 25 observed hours.
        assert result.global_prior == pytest.approx(21600 / 90000)

    def test_hours_before_the_window_are_left_out(self) -> None:
        start = utc(2026, 11, 2)
        hours = {
            start - timedelta(hours=1): HourTotals(3600.0, 3600.0, 1800.0, 1800.0),
            **{
                start + timedelta(hours=h): HourTotals(0.0, 3600.0, 0.0, 1800.0)
                for h in range(30)
            },
        }
        result = priors_from_hours(hours, start, start + timedelta(hours=31))
        assert result.occupied_seconds == 0.0
        assert result.global_prior == MIN_PRIOR

    def test_a_mid_hour_window_counts_its_share_of_the_first_hour(self) -> None:
        start = utc(2026, 11, 2)
        hours = {
            start + timedelta(hours=h): HourTotals(900.0, 3600.0, 450.0, 1800.0)
            for h in range(30)
        }
        window_start = start + timedelta(minutes=30)
        result = priors_from_hours(hours, window_start, start + timedelta(hours=31))
        assert result.observed_seconds == pytest.approx(29.5 * 3600)
        assert result.occupied_seconds == pytest.approx(29.5 * 900)

    def test_unobserved_hours_count_for_nothing(self) -> None:
        start = utc(2026, 11, 2)
        hours = {
            start + timedelta(hours=h): HourTotals(1800.0, 3600.0, 900.0, 1800.0)
            for h in range(30)
        }
        hours[start + timedelta(hours=30)] = HourTotals(0.0, 0.0)
        result = priors_from_hours(hours, start, start + timedelta(hours=40))
        assert result.observed_seconds == 30 * 3600
        assert result.global_prior == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("zone", "expected"),
    [
        ("Europe/London", True),
        ("UTC", True),
        ("Asia/Kolkata", True),
        ("Australia/Adelaide", True),
        ("America/St_Johns", True),
        ("Asia/Kathmandu", False),
        ("Pacific/Chatham", False),
    ],
)
def test_half_hour_offsets(zone: str, expected: bool) -> None:
    dt_util.set_default_time_zone(ZoneInfo(zone))
    assert half_hour_offsets(utc(2026, 11, 2, 12)) is expected


class TestHourAccumulator:
    def test_ticks_give_the_same_hours_as_the_spans(self) -> None:
        """Ticking every 10 s through random states equals the span totals."""
        rng = random.Random(7)
        start = utc(2026, 11, 2, 9, 40)
        acc = HourAccumulator()
        occupied_spans: list[tuple[datetime, datetime]] = []
        observed_spans: list[tuple[datetime, datetime]] = []
        hours: dict[datetime, HourTotals] = {}
        state = (False, True)
        t = start
        end = start + timedelta(hours=5)
        while t < end:
            if rng.random() < 0.05:
                occupied = rng.random() < 0.4
                state = (occupied, occupied or rng.random() < 0.9)
            nxt = t + timedelta(seconds=10)
            hours.update(
                acc.observe(t, occupied=state[0], observed=state[1], max_gap_seconds=60)
            )
            if state[1]:
                observed_spans.append((t, nxt))
            if state[0]:
                occupied_spans.append((t, nxt))
            t = nxt
        hours.update(
            acc.observe(end, occupied=False, observed=False, max_gap_seconds=60)
        )
        expected = hourly_totals(occupied_spans, observed_spans)
        expected.pop(hour_start(end), None)
        assert hours.keys() == {k for k in expected if k < hour_start(end)}
        for key, totals in expected.items():
            if key < hour_start(end):
                assert hours[key] == pytest.approx(totals), key

    def test_downtime_counts_for_nothing(self) -> None:
        acc = HourAccumulator()
        t0 = utc(2026, 11, 2, 10)
        acc.observe(t0, occupied=True, observed=True, max_gap_seconds=60)
        acc.observe(
            t0 + timedelta(seconds=30), occupied=True, observed=True, max_gap_seconds=60
        )
        # Home Assistant down for two hours.
        done = acc.observe(
            t0 + timedelta(hours=2), occupied=True, observed=True, max_gap_seconds=60
        )
        assert done == {t0: HourTotals(30.0, 30.0, 30.0, 30.0)}
        assert acc.current == HourTotals(0.0, 0.0)

    def test_unobserved_time_is_neither(self) -> None:
        acc = HourAccumulator()
        t0 = utc(2026, 11, 2, 10)
        acc.observe(t0, occupied=False, observed=False, max_gap_seconds=60)
        acc.observe(
            t0 + timedelta(seconds=50),
            occupied=False,
            observed=True,
            max_gap_seconds=60,
        )
        acc.observe(
            t0 + timedelta(seconds=100),
            occupied=False,
            observed=True,
            max_gap_seconds=60,
        )
        assert acc.current == HourTotals(0.0, 50.0, 0.0, 50.0)

    def test_round_trip_and_malformed(self) -> None:
        acc = HourAccumulator()
        t0 = utc(2026, 11, 2, 10)
        acc.observe(t0, occupied=True, observed=True, max_gap_seconds=60)
        acc.observe(
            t0 + timedelta(seconds=40),
            occupied=False,
            observed=True,
            max_gap_seconds=60,
        )
        assert HourAccumulator.from_dict(acc.to_dict()) == acc
        assert (
            HourAccumulator.from_dict({"hour": "nope", "occupied": "x"})
            == HourAccumulator()
        )
