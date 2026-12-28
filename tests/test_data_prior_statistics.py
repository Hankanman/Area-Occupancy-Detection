"""Tests for the live prior statistics: seed, accumulate, read back (#500)."""

import asyncio
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest
from pytest_homeassistant.components.recorder.common import async_wait_recording_done

from custom_components.area_occupancy.const import MAX_PRIOR, MIN_PRIOR
from custom_components.area_occupancy.learning.intervals import observed_coverage
from custom_components.area_occupancy.learning.occupancy_statistics import (
    HourlyTotals,
    HourTotals,
)
from custom_components.area_occupancy.learning.prior_statistics import (
    KEYED_MARKER,
    PriorStatistics,
)
from custom_components.area_occupancy.learning.recorder_seed import prior_hours
from custom_components.area_occupancy.learning.statistics_store import async_read_hours
from homeassistant.components.recorder import Recorder, get_instance
from homeassistant.components.recorder.tasks import SynchronizeTask
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from .reference_priors import reference_slot_priors
from .times import utc

# The recorder must be set up before ``hass``; see test_data_statistics_store.


@pytest.fixture
def coordinator() -> None:
    """Not needed: these tests use the recorder only."""


@pytest.fixture
def ensure_config_entries_have_state() -> None:
    """Not needed: these tests create no config entries."""


@pytest.fixture
def mock_frame_helper() -> None:
    """Not needed: these tests use the recorder only."""


NOW = utc(2026, 11, 29, 14, 37)
DAYS = 60
Spans = list[tuple[datetime, datetime]]


def _history() -> tuple[Spans, Spans, Spans]:
    """Ten days watched, a two-hour visit each evening, one day away."""
    start = NOW - timedelta(days=10)
    observed = [(start, NOW)]
    occupied = [
        (start + timedelta(days=d, hours=4), start + timedelta(days=d, hours=6))
        for d in range(10)
    ]
    away = [(start + timedelta(days=3), start + timedelta(days=4))]
    return occupied, observed, away


def _database_prior(
    occupied: Spans, observed: Spans, away: Spans, now: datetime
) -> tuple[float, dict[tuple[int, int], float]]:
    """The database's global prior and weekly slots for the same history."""
    window_start = now - timedelta(days=DAYS)
    coverage, occ = observed_coverage(observed, occupied, window_start, now, away)
    total = sum((e - s).total_seconds() for s, e in coverage)
    seen = sum((e - s).total_seconds() for s, e in occ)
    slots, _ = reference_slot_priors(occ, window_start, now, observed=coverage)
    return max(MIN_PRIOR, min(MAX_PRIOR, seen / total)), slots


async def _seeded(hass: HomeAssistant) -> tuple[PriorStatistics, int]:
    occupied, observed, away = _history()
    calls = 0

    async def load(now: datetime) -> tuple[HourlyTotals, HourTotals]:
        nonlocal calls
        calls += 1
        return prior_hours(occupied, observed, away, now - timedelta(days=DAYS), now)

    stats = PriorStatistics(hass, "entry")
    await stats.async_prepare("Lounge", "lounge", NOW, load)
    await async_wait_recording_done(hass)
    return stats, calls


async def test_seeded_priors_equal_the_databases(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    stats, calls = await _seeded(hass)
    assert calls == 1

    result = await stats.async_priors("Lounge", "lounge", NOW, DAYS)
    assert result is not None
    db_global, db_slots = _database_prior(*_history(), NOW)
    assert result.global_prior == pytest.approx(db_global, abs=1e-12)
    assert result.time_priors.keys() == db_slots.keys()
    for key, value in db_slots.items():
        assert result.time_priors[key] == pytest.approx(value, abs=1e-12), key


async def test_live_ticks_carry_on_from_the_seed(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """An occupied, watched hour after the seed is written and counted."""
    stats, _ = await _seeded(hass)
    t = NOW
    end = NOW.replace(minute=0) + timedelta(hours=2, minutes=5)
    while t <= end:
        stats.observe(
            "Lounge", "lounge", t, occupied=True, observed=True, max_gap_seconds=600
        )
        t += timedelta(seconds=10)
    await async_wait_recording_done(hass)

    hours = await async_read_hours(hass, "lounge", NOW.replace(minute=0))
    seeded_hour = NOW.replace(minute=0)
    next_hour = seeded_hour + timedelta(hours=1)
    # The seeded hour keeps the database's 37 minutes and adds the live 23.
    assert hours[seeded_hour] == pytest.approx((23 * 60, 3600.0, 0.0, 1800.0))
    assert hours[next_hour] == pytest.approx((3600.0, 3600.0, 1800.0, 1800.0))

    occupied, observed, away = _history()
    occupied = [*occupied, (NOW, end)]
    db_global, _ = _database_prior(occupied, observed, away, end)
    result = await stats.async_priors("Lounge", "lounge", end, DAYS)
    assert result is not None
    assert result.global_prior == pytest.approx(db_global, abs=1e-9)


async def test_a_restart_reads_the_sums_back_and_never_reseeds(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    stats, _ = await _seeded(hass)
    await stats.async_save()
    sums = stats.series("Lounge").sums  # type: ignore[union-attr]

    restarted = PriorStatistics(hass, "entry")
    await restarted.async_load({"Lounge": "lounge"})

    async def no_seed(now: datetime) -> tuple[HourlyTotals, HourTotals]:
        raise AssertionError("seeded twice")

    await restarted.async_prepare("Lounge", "lounge", NOW, no_seed)
    series = restarted.series("Lounge")
    assert series is not None
    assert series.ready
    assert series.sums == pytest.approx(sums)


async def test_lost_store_is_recovered_from_the_recorder(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """Statistics in the recorder mean seeded, whatever the Store says."""
    await _seeded(hass)

    async def no_seed(now: datetime) -> tuple[HourlyTotals, HourTotals]:
        raise AssertionError("seeded twice")

    fresh = PriorStatistics(hass, "other-entry")
    await fresh.async_prepare("Lounge", "lounge", NOW, no_seed)
    assert fresh.series("Lounge").ready  # type: ignore[union-attr]


async def test_hours_wait_until_ready_then_flush(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    stats, _ = await _seeded(hass)
    await stats.async_save()
    restarted = PriorStatistics(hass, "entry")
    await restarted.async_load({"Lounge": "lounge"})

    # Ticks before the first analysis: the sums aren't known yet.
    later = NOW + timedelta(hours=3)
    for minutes in range(0, 70, 1):
        restarted.observe(
            "Lounge",
            "lounge",
            later + timedelta(minutes=minutes),
            occupied=False,
            observed=True,
            max_gap_seconds=600,
        )
    series = restarted.series("Lounge")
    assert series is not None
    assert series.pending

    async def no_seed(now: datetime) -> tuple[HourlyTotals, HourTotals]:
        raise AssertionError("seeded twice")

    await restarted.async_prepare("Lounge", "lounge", later, no_seed)
    await async_wait_recording_done(hass)
    assert not series.pending
    hours = await async_read_hours(hass, "lounge", later.replace(minute=0))
    # 17:37 to 18:00: all in the second half-hour.
    assert hours[later.replace(minute=0)] == pytest.approx((0.0, 23 * 60, 0.0, 0.0))


# The analysis's time, and the area's turn: the same hour, the hour turning
# before it, the hour turning while the seed loads, and between two ticks.
TURNS = [
    (utc(2026, 11, 29, 12, 20), utc(2026, 11, 29, 12, 40)),
    (utc(2026, 11, 29, 12, 50), utc(2026, 11, 29, 13, 10)),
    (utc(2026, 11, 29, 12, 50), utc(2026, 11, 29, 12, 59)),
    (
        utc(2026, 11, 29, 12, 20) + timedelta(seconds=3),
        utc(2026, 11, 29, 12, 20) + timedelta(seconds=7),
    ),
]


@pytest.mark.parametrize(("analysis", "turn"), TURNS)
async def test_every_second_around_the_seed_counts_once(
    recorder_mock: Recorder, hass: HomeAssistant, analysis: datetime, turn: datetime
) -> None:
    """An area waits its turn while live counting goes on.

    Occupied from 11:00 on, counted live every ten seconds from 12:05: each
    hour holds 3600 s, however long after the analysis began it is seeded.
    """
    stats = PriorStatistics(hass, "entry")
    start = utc(2026, 11, 29, 11)
    clock = utc(2026, 11, 29, 12, 5)

    def tick_until(end: datetime) -> None:
        nonlocal clock
        while clock <= end:
            stats.observe(
                "Lounge",
                "lounge",
                clock,
                occupied=True,
                observed=True,
                max_gap_seconds=600,
            )
            clock += timedelta(seconds=10)

    async def seed(now: datetime) -> tuple[HourlyTotals, HourTotals]:
        tick_until(turn + timedelta(minutes=2))
        span = [(start, now)]
        return prior_hours(span, span, [], start, now)

    tick_until(turn)
    await stats.async_prepare("Lounge", "lounge", analysis, seed)
    tick_until(utc(2026, 11, 29, 14, 1))
    await async_wait_recording_done(hass)

    hours = await async_read_hours(hass, "lounge", start)
    assert hours == {
        start + timedelta(hours=h): pytest.approx((3600.0, 3600.0, 1800.0, 1800.0))
        for h in range(3)
    }


@pytest.mark.parametrize("waited", [601, 86400])
async def test_a_seed_runs_to_now_when_the_last_tick_is_old(
    recorder_mock: Recorder, hass: HomeAssistant, waited: int
) -> None:
    """The next tick won't count the gap, so the seed must."""
    stats = PriorStatistics(hass, "entry")
    stats.observe(
        "Lounge",
        "lounge",
        NOW - timedelta(seconds=waited),
        occupied=True,
        observed=True,
        max_gap_seconds=600,
    )
    asked: list[datetime] = []

    async def seed(now: datetime) -> tuple[HourlyTotals, HourTotals]:
        asked.append(now)
        return {}, HourTotals(0.0, 0.0)

    await stats.async_prepare("Lounge", "lounge", NOW, seed)
    assert asked == [NOW]


async def test_a_seed_never_runs_to_a_tick_still_to_come(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """The clock was a day ahead, then put right: that day hasn't happened."""
    now = dt_util.utcnow()
    stats = PriorStatistics(hass, "entry")
    stats.observe(
        "Lounge",
        "lounge",
        now + timedelta(days=1),
        occupied=True,
        observed=True,
        max_gap_seconds=600,
    )
    asked: list[datetime] = []

    async def seed(end: datetime) -> tuple[HourlyTotals, HourTotals]:
        asked.append(end)
        return {}, HourTotals(0.0, 0.0)

    await stats.async_prepare("Lounge", "lounge", now, seed)
    assert asked == [now]


async def test_remove_clears_the_area(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    stats, _ = await _seeded(hass)
    stats.remove("Lounge", "lounge")
    await async_wait_recording_done(hass)
    assert stats.series("Lounge") is None
    assert await async_read_hours(hass, "lounge", NOW - timedelta(days=DAYS)) == {}


async def test_an_area_removed_while_seeding_writes_nothing(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    occupied, observed, away = _history()
    stats = PriorStatistics(hass, "entry")

    async def load(now: datetime) -> tuple[HourlyTotals, HourTotals]:
        stats.remove("Lounge", "lounge")
        return prior_hours(occupied, observed, away, now - timedelta(days=DAYS), now)

    await stats.async_prepare("Lounge", "lounge", NOW, load)
    await async_wait_recording_done(hass)
    assert stats.series("Lounge") is None
    assert await async_read_hours(hass, "lounge", NOW - timedelta(days=DAYS)) == {}


async def test_nothing_without_the_recorder(hass: HomeAssistant) -> None:
    stats = PriorStatistics(hass, "entry")

    async def no_seed(now: datetime) -> tuple[HourlyTotals, HourTotals]:
        raise AssertionError("no recorder, no seed")

    await stats.async_prepare("Lounge", "lounge", NOW, no_seed)
    assert await stats.async_priors("Lounge", "lounge", NOW, DAYS) is None


async def test_a_rename_keeps_the_hour_in_progress(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """The Store is keyed by the area id, not its name (#892)."""
    stats, _ = await _seeded(hass)
    stats.observe(
        "Lounge", "lounge", NOW, occupied=True, observed=True, max_gap_seconds=600
    )
    stats.observe(
        "Lounge",
        "lounge",
        NOW + timedelta(minutes=5),
        occupied=True,
        observed=True,
        max_gap_seconds=600,
    )
    before = stats.series("Lounge").accumulator.current  # type: ignore[union-attr]
    await stats.async_save()

    renamed = PriorStatistics(hass, "entry")
    await renamed.async_load({"Living Room": "lounge"})
    series = renamed.series("Living Room")
    assert series is not None
    assert series.seeded
    assert series.accumulator.current == before


async def test_a_store_keyed_by_name_is_read_once_then_saved_by_key(
    recorder_mock: Recorder, hass: HomeAssistant, hass_storage: dict
) -> None:
    """Stores from before #892 still load, and move to the key."""
    key = "area_occupancy.prior_statistics.entry"
    hass_storage[key] = {
        "version": 1,
        "key": key,
        "data": {"Lounge": {"accumulator": {}, "seeded": True}},
    }
    stats = PriorStatistics(hass, "entry")
    await stats.async_load({"Lounge": "lounge"})
    assert stats.series("Lounge").seeded  # type: ignore[union-attr]
    await stats.async_save()
    assert set(hass_storage[key]["data"]) == {"lounge", KEYED_MARKER}


async def test_a_removed_areas_leftover_doesnt_stop_the_others_restoring(
    recorder_mock: Recorder, hass: HomeAssistant, hass_storage: dict
) -> None:
    """A Store by name with an entry for an area since removed (#917)."""
    key = "area_occupancy.prior_statistics.entry"
    hass_storage[key] = {
        "version": 1,
        "key": key,
        "data": {
            "Lounge": {"accumulator": {}, "seeded": True},
            "Old Room": {"accumulator": {}, "seeded": True},
        },
    }
    stats = PriorStatistics(hass, "entry")
    await stats.async_load({"Lounge": "lounge"})
    assert stats.series("Lounge").seeded  # type: ignore[union-attr]


async def test_a_keyed_store_with_a_removed_area_stays_keyed(
    recorder_mock: Recorder, hass: HomeAssistant, hass_storage: dict
) -> None:
    """Saved by key before the marker, one area since removed."""
    key = "area_occupancy.prior_statistics.entry"
    hass_storage[key] = {
        "version": 1,
        "key": key,
        "data": {
            "lounge": {"accumulator": {}, "seeded": True},
            "old_room": {"accumulator": {}, "seeded": True},
        },
    }
    stats = PriorStatistics(hass, "entry")
    await stats.async_load({"Lounge": "lounge"})
    assert stats.series("Lounge").seeded  # type: ignore[union-attr]


async def test_one_areas_name_as_anothers_key_takes_nothing_of_it(
    recorder_mock: Recorder, hass: HomeAssistant, hass_storage: dict
) -> None:
    """A Store by name, where "Study"'s key is "den", another area's name (#917)."""
    key = "area_occupancy.prior_statistics.entry"
    hass_storage[key] = {
        "version": 1,
        "key": key,
        "data": {
            "den": {"accumulator": {}, "seeded": True},
            "Study": {"accumulator": {}, "seeded": False},
        },
    }
    stats = PriorStatistics(hass, "entry")
    await stats.async_load({"den": "office", "Study": "den"})
    assert stats.series("den").seeded  # type: ignore[union-attr]
    assert not stats.series("Study").seeded  # type: ignore[union-attr]
    await stats.async_save()
    saved = hass_storage[key]["data"]
    assert saved["office"]["seeded"] is True
    assert saved["den"]["seeded"] is False

    # Saved by key now, and read back the same way.
    again = PriorStatistics(hass, "entry")
    await again.async_load({"den": "office", "Study": "den"})
    assert again.series("den").seeded  # type: ignore[union-attr]
    assert not again.series("Study").seeded  # type: ignore[union-attr]


async def test_a_restart_credits_no_downtime(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """The first tick after a load credits nothing for the gap (#891)."""
    stats = PriorStatistics(hass, "entry")
    stats.observe(
        "Lounge", "lounge", NOW, occupied=True, observed=True, max_gap_seconds=600
    )
    await stats.async_save()

    restarted = PriorStatistics(hass, "entry")
    await restarted.async_load({"Lounge": "lounge"})
    series = restarted.series("Lounge")
    assert series is not None
    assert series.accumulator.last_tick is None
    restarted.observe(
        "Lounge",
        "lounge",
        NOW + timedelta(minutes=3),  # a three-minute restart
        occupied=True,
        observed=True,
        max_gap_seconds=600,
    )
    assert series.accumulator.current.occupied == 0
    assert series.accumulator.current.observed == 0


async def test_the_read_waits_for_the_recorder(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """A just-completed hour is committed before the read (#893)."""
    stats, _ = await _seeded(hass)
    order: list[str] = []
    instance = get_instance(hass)
    real_queue = instance.queue_task

    def _queue(task: object) -> None:
        if isinstance(task, SynchronizeTask):
            order.append("wait")
        real_queue(task)  # type: ignore[arg-type]

    async def _read(*args: object, **kwargs: object) -> dict:
        order.append("read")
        return await async_read_hours(*args, **kwargs)  # type: ignore[arg-type]

    with (
        patch.object(instance, "queue_task", _queue),
        patch(
            "custom_components.area_occupancy.learning.prior_statistics.statistics_store.async_read_hours",
            _read,
        ),
    ):
        await stats.async_priors("Lounge", "lounge", NOW, DAYS)
    assert order == ["wait", "read"]


async def test_a_stuck_recorder_doesnt_hang_the_read(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """The wait is bounded: a recorder that never answers is given up on."""
    stats, _ = await _seeded(hass)
    instance = get_instance(hass)

    with (
        patch.object(instance, "queue_task"),
        patch(
            "custom_components.area_occupancy.learning.statistics_store.RECORDER_WAIT_SECONDS",
            0.05,
        ),
    ):
        result = await asyncio.wait_for(
            stats.async_priors("Lounge", "lounge", NOW, DAYS), timeout=5
        )
    assert result is not None


async def test_the_name_fallback_never_takes_another_areas_key(
    recorder_mock: Recorder, hass: HomeAssistant, hass_storage: dict
) -> None:
    """A new area named like another area's key starts fresh."""
    key = "area_occupancy.prior_statistics.entry"
    hass_storage[key] = {
        "version": 1,
        "key": key,
        "data": {"lounge": {"accumulator": {}, "seeded": True}},
    }
    stats = PriorStatistics(hass, "entry")
    await stats.async_load({"Lounge": "lounge", "lounge": "area-2"})
    assert stats.series("Lounge").seeded  # type: ignore[union-attr]
    assert stats.series("lounge") is None


async def test_partial_hour_takes_fuller_of_recorder_and_pending(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """An hour only partly in the recorder takes the fuller totals (#1227)."""
    stats, _ = await _seeded(hass)
    series = stats.series("Lounge")
    assert series is not None
    hour_a = NOW.replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    hour_b = hour_a - timedelta(hours=1)
    # hour_a: recorder holds only a partial hour; pending has the full hour.
    # hour_b: recorder holds the full hour; pending holds only a partial hour.
    recorder_hours = {
        hour_a: HourTotals(0.0, 600.0, 0.0, 600.0),
        hour_b: HourTotals(1800.0, 3600.0, 900.0, 1800.0),
    }
    series.pending[hour_a] = HourTotals(3600.0, 3600.0, 1800.0, 1800.0)
    series.pending[hour_b] = HourTotals(300.0, 600.0, 300.0, 600.0)

    with patch(
        "custom_components.area_occupancy.learning.prior_statistics.statistics_store.async_read_hours",
        return_value=dict(recorder_hours),
    ):
        result = await stats.async_priors("Lounge", "lounge", NOW, DAYS)

    assert result is not None
    # Both hours use the fuller totals: 3600 + 1800 occupied, 3600 + 3600 observed
    # (plus the seeded in-progress hour in series.accumulator.current).
    current = series.accumulator.current
    assert result.occupied_seconds == pytest.approx(5400.0 + current.occupied)
    assert result.observed_seconds == pytest.approx(7200.0 + current.observed)
