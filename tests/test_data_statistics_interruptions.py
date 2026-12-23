"""Learned statistics through interruptions: clears, purges, crashes, clocks (#1051)."""

import asyncio
from collections.abc import Callable
from datetime import datetime, timedelta
import random
import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pytest_homeassistant.components.recorder.common import async_wait_recording_done
from sqlalchemy.exc import OperationalError

from custom_components.area_occupancy.data import statistics_store as store
from custom_components.area_occupancy.data.house_context import (
    COUNTED,
    HouseContext,
    house_series,
    house_statistic_ids,
)
from custom_components.area_occupancy.data.likelihood_statistics import (
    BinaryHour,
    NumericHour,
    SensorHours,
)
from custom_components.area_occupancy.data.occupancy_statistics import (
    HourlyTotals,
    HourTotals,
    hour_start,
    utc,
)
from custom_components.area_occupancy.data.prior_statistics import PriorStatistics
from custom_components.area_occupancy.data.sensor_statistics import (
    LearnableSensors,
    SensorStatistics,
    series_for,
)
from custom_components.area_occupancy.data.statistics_store import prior_series
from homeassistant.components.recorder import Recorder, get_instance, statistics as rs
from homeassistant.components.recorder.tasks import RecorderTask
from homeassistant.core import HomeAssistant

from .statistics_rows import SeriesRows, async_series_rows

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


T0 = utc(2026, 11, 2)
H = timedelta(hours=1)
M = timedelta(minutes=1)
DOOR = "binary_sensor.door"
CO2 = "sensor.co2"
SENSORS = LearnableSensors({DOOR: ["on"]}, [CO2])
PRIOR = prior_series("a", "A")
SENSOR_SERIES = series_for("a", "A", [DOOR], [CO2])
PriorHistory = tuple[HourlyTotals, HourTotals]
SensorHistory = tuple[dict[datetime, SensorHours], SensorHours]


class Seed:
    """A seed with a fixed history, counting how often it is asked."""

    def __init__(self, hours: int = 0, occupied: float = 1800.0) -> None:
        """The given number of hours before T0, all alike."""
        self.calls: list[set[str]] = []
        self.hours = [T0 - n * H for n in range(1, hours + 1)]
        self.occupied = occupied

    async def prior(self, now: datetime) -> PriorHistory:
        self.calls.append(set())
        row = HourTotals(self.occupied, 3600.0, self.occupied / 2, 1800.0)
        return dict.fromkeys(self.hours, row), HourTotals(0.0, 0.0)

    async def sensors(self, now: datetime, wanted: LearnableSensors) -> SensorHistory:
        self.calls.append({*wanted.binary, *wanted.numeric})
        row = SensorHours(
            self.occupied,
            {DOOR: BinaryHour(600.0, 60.0, 3600.0)} if DOOR in wanted.binary else {},
            {CO2: NumericHour(5, 5000, 5_000_100, 5, 2500, 1_250_100)}
            if CO2 in wanted.numeric
            else {},
        )
        return dict.fromkeys(self.hours, row), SensorHours(0.0, {}, {})


def tick_prior(
    stats: PriorStatistics,
    start: datetime,
    end: datetime,
    occupied: bool | Callable[[datetime], bool],
    step: timedelta = M,
) -> None:
    """Watched ticks from ``start`` to ``end``."""
    at = start
    while at <= end:
        stats.observe(
            "A",
            "a",
            at,
            occupied=occupied(at) if callable(occupied) else occupied,
            observed=True,
            max_gap_seconds=600,
        )
        at += step


def tick_sensors(
    stats: SensorStatistics,
    start: datetime,
    end: datetime,
    *,
    door: bool = True,
    step: timedelta = M,
) -> None:
    """Ticks with the room occupied, the door open and CO2 moving."""
    at = start
    while at <= end:
        stats.observe(
            "A",
            "a",
            at,
            occupied=True,
            binary={DOOR: (door, True)},
            numeric={CO2: 600.0 + at.minute},
            max_gap_seconds=600,
        )
        at += step


async def prior_rows(hass: HomeAssistant) -> dict[str, SeriesRows]:
    """Every row of the area's prior series, each checked for sanity.

    An hour holds 0 to 3600 seconds, by its own value and by the change in
    the running sum, which is what Developer tools and graphs show.
    """
    rows = await async_series_rows(hass, PRIOR)
    for kind, series in rows.items():
        for hour, (state, change, _sum) in series.items():
            assert 0 <= state <= 3600, (kind, hour, state)
            assert change == pytest.approx(state, abs=0.01), (kind, hour)
    return rows


async def analyse(
    stats: PriorStatistics, now: datetime, seed: Seed
) -> tuple[float | None, float]:
    """An analysis' part here: the prior, and the hours it was learned from."""
    await stats.async_prepare("A", "a", now, seed.prior)
    result = await stats.async_priors("A", "a", now, 60)
    assert result is not None
    return result.global_prior, result.observed_seconds / 3600


async def restarted(hass: HomeAssistant) -> PriorStatistics:
    """What the next start loads: whatever was last saved."""
    stats = PriorStatistics(hass, "entry")
    await stats.async_load({"A": "a"})
    return stats


async def restarted_sensors(hass: HomeAssistant) -> SensorStatistics:
    stats = SensorStatistics(hass, "entry")
    await stats.async_load({"A": "a"})
    return stats


# --- 1. Cleared while running ---


async def test_cleared_while_running(recorder_mock: Recorder, hass: HomeAssistant):
    """The old total never lands in one hour, and the room learns again."""
    stats = PriorStatistics(hass, "entry")
    await analyse(stats, T0, Seed())
    end = T0 + timedelta(days=20)
    tick_prior(stats, T0, end, lambda t: t.minute < 30, timedelta(minutes=5))
    before, _ = await analyse(stats, end, Seed())
    assert before == pytest.approx(0.5)

    store.clear(hass, "a")
    # An hour completes before the next analysis finds out.
    tick_prior(stats, end + M, end + H + 5 * M, False)
    found = await stats.async_priors("A", "a", end + H + 5 * M, 60)
    assert found is not None
    assert found.occupied_seconds <= 60
    seed = Seed(24, occupied=0.0)
    await analyse(stats, end + H + 5 * M, seed)
    assert len(seed.calls) == 1
    tick_prior(stats, end + H + 6 * M, end + 24 * H, False)
    after, observed = await analyse(stats, end + 24 * H, seed)
    assert after == pytest.approx(0.01)
    assert observed == pytest.approx(24 + 24 - 1, abs=1.2)
    assert len(seed.calls) == 1
    await prior_rows(hass)


async def test_one_series_cleared_while_running(
    recorder_mock: Recorder, hass: HomeAssistant
):
    """Observed time without its occupied time would read as empty."""
    stats = PriorStatistics(hass, "entry")
    seed = Seed(100)
    await analyse(stats, T0, seed)
    store.clear_series(hass, [PRIOR[store.OCCUPIED].statistic_id])
    tick_prior(stats, T0, T0 + H + 5 * M, lambda t: t.minute < 30)
    prior, _ = await analyse(stats, T0 + H + 5 * M, seed)
    assert len(seed.calls) == 2
    assert prior == pytest.approx(0.5, abs=0.02)
    await prior_rows(hass)


async def test_a_cleared_sensor_is_seeded_on_its_own(
    recorder_mock: Recorder, hass: HomeAssistant
):
    stats = SensorStatistics(hass, "entry")
    seed = Seed(100)
    await stats.async_prepare("A", "a", SENSORS, T0, seed.sensors)
    before = await stats.async_likelihoods("A", "a", SENSORS, T0)
    key = (DOOR, "active_occupied")
    store.clear_series(hass, [SENSOR_SERIES[key].statistic_id])
    tick_sensors(stats, T0, T0 + H + 5 * M, door=False)
    await stats.async_prepare("A", "a", SENSORS, T0 + H + 5 * M, seed.sensors)
    assert seed.calls == [{DOOR, CO2}, {DOOR}]
    after = await stats.async_likelihoods("A", "a", SENSORS, T0)
    assert before is not None
    assert after is not None
    assert after[DOOR]["prob_given_true"] == pytest.approx(
        before[DOOR]["prob_given_true"], rel=0.01
    )
    rows = await async_series_rows(hass, SENSOR_SERIES)
    assert all(
        change == pytest.approx(state, abs=0.01)
        for series in rows.values()
        for state, change, _ in series.values()
    )


async def test_the_house_series_cleared_while_running(
    recorder_mock: Recorder, hass: HomeAssistant
):
    house = HouseContext(hass, "entry")

    def ticks(start: datetime, end: datetime) -> None:
        at = start
        while at <= end:
            house.observe(
                at,
                labels={"A": True},
                observed={},
                adjacency={},
                home="home",
                stat_key="zone_house",
            )
            at += M

    ticks(T0, T0 + 10 * H)
    await house.async_prepare("zone_house")
    store.clear_series(hass, house_statistic_ids("zone_house"))
    ticks(T0 + 10 * H, T0 + 12 * H)
    await house.async_prepare("zone_house")
    # Found empty by an analysis with no hour waiting, too.
    store.clear_series(hass, house_statistic_ids("zone_house"))
    await house.async_prepare("zone_house")
    assert house.book.sums == {}
    ticks(T0 + 12 * H, T0 + 14 * H)
    counted = (await async_series_rows(hass, house_series("zone_house")))[COUNTED]
    assert len(counted) == 2
    assert [change for _, change, _ in counted.values()] == [3600, 3600]


# --- 2. Purged ---


class _Busy(RecorderTask):
    commit_before = False

    def run(self, instance: Recorder) -> None:
        time.sleep(0.5)


async def test_purge_then_analysis_with_a_busy_recorder(
    recorder_mock: Recorder, hass: HomeAssistant
):
    """The clear is still queued when the analysis comes."""
    stats, sensors = PriorStatistics(hass, "entry"), SensorStatistics(hass, "entry")
    await analyse(stats, T0, Seed(500, occupied=3600.0))
    await sensors.async_prepare("A", "a", SENSORS, T0, Seed(500).sensors)
    get_instance(hass).queue_task(_Busy())
    stats.remove("A", "a")
    sensors.remove("A", "a", [DOOR, CO2])
    seed, sensor_seed = Seed(48, occupied=0.0), Seed(48)
    prior, observed = await analyse(stats, T0, seed)
    assert (prior, observed) == (pytest.approx(0.01), 48)
    await sensors.async_prepare("A", "a", SENSORS, T0, sensor_seed.sensors)
    assert (len(seed.calls), len(sensor_seed.calls)) == (1, 1)
    rows = await async_series_rows(hass, {**SENSOR_SERIES})
    assert {len(series) for series in rows.values()} == {48}


async def test_purge_when_the_clear_never_happened(
    recorder_mock: Recorder, hass: HomeAssistant
):
    """Home Assistant stops between the purge and the clear."""
    stats = PriorStatistics(hass, "entry")
    await analyse(stats, T0, Seed(500, occupied=3600.0))
    with patch.object(store, "clear_series"):
        stats.remove("A", "a")
    tick_prior(stats, T0, T0 + M, False)
    await stats.async_save()
    prior, observed = await analyse(
        await restarted(hass), T0 + 2 * M, Seed(48, occupied=0.0)
    )
    assert prior == pytest.approx(0.01)
    assert observed == pytest.approx(48, abs=0.1)


# --- 3. Statistics lost, Stores intact ---


async def test_statistics_lost_and_restarted(
    recorder_mock: Recorder, hass: HomeAssistant
):
    stats = PriorStatistics(hass, "entry")
    sensors = SensorStatistics(hass, "entry")
    seed, sensor_seed = Seed(200), Seed(200)
    await analyse(stats, T0, seed)
    await sensors.async_prepare("A", "a", SENSORS, T0, sensor_seed.sensors)
    await stats.async_save()
    await sensors.async_save()
    store.clear(hass, "a")
    store.clear_series(hass, [s.statistic_id for s in SENSOR_SERIES.values()])

    prior, observed = await analyse(await restarted(hass), T0, seed)
    assert (prior, observed, len(seed.calls)) == (0.5, 200, 2)
    again = await restarted_sensors(hass)
    await again.async_prepare("A", "a", SENSORS, T0, sensor_seed.sensors)
    assert sensor_seed.calls == [{DOOR, CO2}] * 2


async def test_an_area_without_history_is_seeded_once(
    recorder_mock: Recorder, hass: HomeAssistant
):
    """No rows because there was nothing to count: not lost."""
    seed = Seed()
    stats, sensors = PriorStatistics(hass, "entry"), SensorStatistics(hass, "entry")
    for hour in range(3):
        await stats.async_prepare("A", "a", T0 + hour * H, seed.prior)
        await sensors.async_prepare("A", "a", SENSORS, T0 + hour * H, seed.sensors)
        await stats.async_save()
        await sensors.async_save()
        stats, sensors = await restarted(hass), await restarted_sensors(hass)
    assert len(seed.calls) == 2


# --- 4. Stopped in the first seed ---


def _only_first(real: Callable[..., None]) -> Callable[..., None]:
    count = 0

    def queue(*args: Any) -> None:
        nonlocal count
        count += 1
        if count == 1:
            real(*args)

    return queue


async def test_a_crash_during_the_seed(recorder_mock: Recorder, hass: HomeAssistant):
    """Each series commits on its own; only the first got there."""
    stats, sensors = PriorStatistics(hass, "entry"), SensorStatistics(hass, "entry")
    seed = Seed(200)
    for prepare in (
        lambda: stats.async_prepare("A", "a", T0, seed.prior),
        lambda: sensors.async_prepare("A", "a", SENSORS, T0, seed.sensors),
    ):
        real = store.async_add_external_statistics
        with patch.object(store, "async_add_external_statistics", _only_first(real)):
            await prepare()
    # Not saved again: the power went. The next start seeds afresh.
    prior, observed = await analyse(await restarted(hass), T0 + H, seed)
    assert (prior, observed) == (0.5, 200)
    again = await restarted_sensors(hass)
    await again.async_prepare("A", "a", SENSORS, T0 + H, seed.sensors)
    rows = await async_series_rows(hass, SENSOR_SERIES)
    assert rows.keys() == SENSOR_SERIES.keys()
    assert {len(series) for series in rows.values()} == {200}
    await prior_rows(hass)


async def test_a_crash_while_an_added_sensor_is_seeded(
    recorder_mock: Recorder, hass: HomeAssistant
):
    stats = SensorStatistics(hass, "entry")
    seed = Seed(200)
    door_only = LearnableSensors({DOOR: ["on"]}, [])
    await stats.async_prepare("A", "a", door_only, T0, seed.sensors)
    await stats.async_save()
    real = store.async_add_external_statistics
    with patch.object(store, "async_add_external_statistics", _only_first(real)):
        await stats.async_prepare("A", "a", SENSORS, T0, seed.sensors)
    again = await restarted_sensors(hass)
    await again.async_prepare("A", "a", SENSORS, T0 + H, seed.sensors)
    assert seed.calls == [{DOOR}, {CO2}, {CO2}]
    rows = await async_series_rows(hass, SENSOR_SERIES)
    assert rows.keys() == SENSOR_SERIES.keys()
    assert {len(series) for series in rows.values()} == {200}


async def test_a_2026_12_3_store_is_not_seeded_again(
    recorder_mock: Recorder, hass: HomeAssistant, hass_storage: dict[str, Any]
):
    """Its Stores have none of the markers kept since."""
    stats, sensors = PriorStatistics(hass, "entry"), SensorStatistics(hass, "entry")
    await analyse(stats, T0, Seed(1000))
    await sensors.async_prepare("A", "a", SENSORS, T0, Seed(1000).sensors)
    await stats.async_save()
    await sensors.async_save()
    for kind in ("prior", "sensor"):
        data = hass_storage[f"area_occupancy.{kind}_statistics.entry"]["data"]
        for new in ("unfinished", "pending", "known"):
            data["a"].pop(new, None)
    seed = Seed()
    assert await analyse(await restarted(hass), T0, seed) == (0.5, 1000)
    again = await restarted_sensors(hass)
    await again.async_prepare("A", "a", SENSORS, T0, seed.sensors)
    assert seed.calls == []


# --- 5. A wrong clock ---


@pytest.mark.parametrize(
    "jump", [timedelta(days=1), timedelta(days=1095), timedelta(days=-1), 3 * H]
)
@pytest.mark.parametrize("analysed_while_wrong", [False, True])
async def test_the_clock_is_wrong_for_minutes(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    jump: timedelta,
    analysed_while_wrong: bool,
):
    """Two minutes over an hour's end there; then right again."""
    stats = PriorStatistics(hass, "entry")
    seed = Seed(48, occupied=3600.0)
    await analyse(stats, T0, seed)
    tick_prior(stats, T0, T0 + 5 * H + 20 * M, True)
    wrong = T0 + 5 * H + 59 * M + jump
    tick_prior(stats, wrong, wrong + 2 * M, True)
    if analysed_while_wrong:
        await stats.async_prepare("A", "a", wrong + 2 * M, seed.prior)
    tick_prior(stats, T0 + 5 * H + 22 * M, T0 + 6 * H, True)
    for hour in range(6, 40):
        now = T0 + hour * H
        tick_prior(stats, now, now + 5 * M, True)
        await stats.async_prepare("A", "a", now + 5 * M, seed.prior)
        if hour == 10:
            await stats.async_save()
            stats = await restarted(hass)
        tick_prior(stats, now + 6 * M, now + H, True)
    end = T0 + 40 * H
    prior, observed = await analyse(stats, end, seed)
    assert len(seed.calls) == 1
    assert prior == pytest.approx(0.99)
    assert observed == pytest.approx(48 + 40, abs=0.8)
    rows = await async_series_rows(hass, PRIOR)
    for hour, (state, change, _) in rows[store.OBSERVED].items():
        assert 0 <= state <= 3600
        if hour < end:
            assert change == pytest.approx(state, abs=0.01), hour


async def test_the_house_context_after_a_wrong_clock(hass: HomeAssistant):
    house = HouseContext(hass, "entry")

    def tick(at: datetime) -> None:
        house.observe(
            at,
            labels={"A": True, "B": False},
            observed={"B": True},
            adjacency={"B": ["A"]},
            home="home",
            stat_key="zone_house",
        )

    tick(T0 + timedelta(days=1000))
    for minute in range(61):
        tick(T0 + minute * M)
    counts = house.counts_for("A")
    assert counts is not None
    assert counts.totals() == (3600, 3600)
    assert house.book.pending[T0][COUNTED] == 3600


# --- 6. A sensor that changes type ---


async def test_a_sensor_changes_to_numeric_and_back(
    recorder_mock: Recorder, hass: HomeAssistant
):
    sensor = "sensor.x"
    binary = LearnableSensors({sensor: ["on"]}, [])
    numeric = LearnableSensors({}, [sensor])
    stats = SensorStatistics(hass, "entry")

    def ticks(start: datetime, hours: int, kind: LearnableSensors) -> None:
        for minute in range(1, hours * 60 + 1):
            at = start + minute * M
            stats.observe(
                "A",
                "a",
                at,
                occupied=True,
                binary=dict.fromkeys(kind.binary, (at.minute < 20, True)),
                numeric=dict.fromkeys(kind.numeric, float(at.minute)),
                max_gap_seconds=600,
            )

    now = T0
    for kind, hours in ((binary, 50), (numeric, 5), (binary, 5)):
        await stats.async_prepare("A", "a", kind, now, Seed().sensors)
        ticks(now, hours, kind)
        now += hours * H
        await stats.async_save()
        stats = await restarted_sensors(hass)
    await stats.async_prepare("A", "a", binary, now, Seed().sensors)
    rows = await async_series_rows(hass, series_for("a", "A", [sensor], [sensor]))
    reported = rows[(sensor, "reported")]
    assert len(reported) == 55
    for state, change, _ in reported.values():
        assert change == pytest.approx(state, abs=0.01)
        assert 0 <= state <= 3600


# --- 7. A recorder that never answers ---


async def test_a_stuck_recorder_hangs_nothing(
    recorder_mock: Recorder, hass: HomeAssistant
):
    """Seeding, adding, renaming and flushing all give up, and lose nothing."""
    stats, sensors = PriorStatistics(hass, "entry"), SensorStatistics(hass, "entry")
    seed = Seed(24)

    async def never() -> None:
        await asyncio.Event().wait()

    instance = get_instance(hass)
    door_only = LearnableSensors({DOOR: ["on"]}, [])
    with patch.object(store, "RECORDER_WAIT_SECONDS", 0.05):
        async with asyncio.timeout(10):
            with patch.object(instance, "async_block_till_done", never):
                await stats.async_prepare("A", "a", T0, seed.prior)
                await sensors.async_prepare("A", "a", door_only, T0, seed.sensors)
            assert await stats.async_priors("A", "a", T0, 60) is None
            await sensors.async_prepare("A", "a", door_only, T0, seed.sensors)
            with patch.object(instance, "async_block_till_done", never):
                await sensors.async_prepare("A", "a", SENSORS, T0, seed.sensors)
                await sensors.async_rename_entity("A", "a", DOOR, "binary_sensor.d2")
    assert (await analyse(stats, T0, seed))[1] == 24


async def test_a_seed_a_slow_recorder_writes_later(
    recorder_mock: Recorder, hass: HomeAssistant
):
    """Not cleared and written again at every analysis: found, and kept."""
    stats, sensors = PriorStatistics(hass, "entry"), SensorStatistics(hass, "entry")
    seed, sensor_seed = Seed(24), Seed(24)
    with patch.object(store, "RECORDER_WAIT_SECONDS", 0.2):
        get_instance(hass).queue_task(_Busy())
        # The wait before the seed is over, the one after it isn't.
        with patch.object(
            store, "async_recorder_settled", AsyncMock(side_effect=[True, False] * 2)
        ):
            await stats.async_prepare("A", "a", T0, seed.prior)
            await sensors.async_prepare("A", "a", SENSORS, T0, sensor_seed.sensors)
    assert await stats.async_priors("A", "a", T0, 60) is None
    await async_wait_recording_done(hass)
    now = T0 + H + 5 * M
    tick_prior(stats, T0, now, True)
    tick_sensors(sensors, T0, now)
    assert (await analyse(stats, now, seed))[1] == pytest.approx(25, abs=0.1)
    await sensors.async_prepare("A", "a", SENSORS, now, sensor_seed.sensors)
    assert (len(seed.calls), len(sensor_seed.calls)) == (1, 1)
    rows = await async_series_rows(hass, SENSOR_SERIES)
    assert {len(rows[(DOOR, kind)]) for kind in ("active_occupied", "reported")} == {25}
    await prior_rows(hass)


# --- 8. Restarts around the hour, and failed writes ---


async def test_two_restarts_around_the_hour(
    recorder_mock: Recorder, hass: HomeAssistant
):
    """The hour completes between them, before any analysis has run."""
    seed = Seed()
    stats, sensors = PriorStatistics(hass, "entry"), SensorStatistics(hass, "entry")
    await stats.async_prepare("A", "a", T0, seed.prior)
    await sensors.async_prepare("A", "a", SENSORS, T0, seed.sensors)
    stop = T0 + 57 * M
    for start, end in ((T0, stop), (stop, T0 + 61 * M), (T0 + 61 * M, T0 + 65 * M)):
        tick_prior(stats, start, end, True)
        tick_sensors(sensors, start, end)
        await stats.async_save()
        await sensors.async_save()
        stats, sensors = await restarted(hass), await restarted_sensors(hass)
    await stats.async_prepare("A", "a", T0 + 65 * M, seed.prior)
    await sensors.async_prepare("A", "a", SENSORS, T0 + 65 * M, seed.sensors)
    assert (await prior_rows(hass))[store.OBSERVED][T0][0] == 3600
    rows = await async_series_rows(hass, SENSOR_SERIES)
    assert rows[(DOOR, "active_occupied")][T0][0] == 3600
    assert rows[(CO2, "occupied_count")][T0][0] >= 60


async def test_a_failed_write_is_made_again(
    recorder_mock: Recorder, hass: HomeAssistant
):
    stats = PriorStatistics(hass, "entry")
    seed = Seed()
    await analyse(stats, T0, seed)
    tick_prior(stats, T0, T0 + 2 * H + M, True)

    def full(*_args: object) -> None:
        raise OperationalError("insert", {}, Exception("disk is full"))

    with patch.object(rs, "_import_statistics_with_session", full):
        tick_prior(stats, T0 + 2 * H + 2 * M, T0 + 3 * H + 5 * M, True)
        await async_wait_recording_done(hass)
    tick_prior(stats, T0 + 3 * H + 6 * M, T0 + 4 * H + M, True)
    _, observed = await analyse(stats, T0 + 4 * H + M, seed)
    assert observed == pytest.approx(4, abs=0.02)
    rows = (await prior_rows(hass))[store.OBSERVED]
    assert [state for state, *_ in rows.values()] == [3600] * 4


# --- All of it at random, against the truth ---


@pytest.mark.parametrize("number", range(8))
async def test_random_interruptions(
    recorder_mock: Recorder, hass: HomeAssistant, number: int
):
    """Twelve days of stops, crashes, clears, purges and clock changes.

    The truth is counted here, from the ticks alone. No hour may hold more
    than it (but for the minutes a wrong clock puts there), nor less than
    zero, and after a quiet day at the end the last three days, which the
    recorder's history covers, are learned within an hour per crash or jump.
    """
    rng = random.Random(number)
    truth: dict[datetime, list[float]] = {}
    misplaced = 0.0  # seconds counted while the clock was wrong
    history = timedelta(days=3)

    def past(now: datetime) -> dict[datetime, list[float]]:
        return {h: row for h, row in truth.items() if now - history <= h < now}

    async def seed(now: datetime) -> PriorHistory:
        current = hour_start(now)
        hours = {h: HourTotals(*row) for h, row in past(now).items()}
        return hours, hours.pop(current, HourTotals(0.0, 0.0))

    async def sensor_seed(now: datetime, wanted: LearnableSensors) -> SensorHistory:
        current = hour_start(now)
        hours = {
            h: SensorHours(
                row[0],
                {DOOR: BinaryHour(row[0], 0.0, row[1])}
                if DOOR in wanted.binary
                else {},
                {},
            )
            for h, row in past(now).items()
        }
        return hours, hours.pop(current, SensorHours(0.0, {}, {}))

    stats, sensors = PriorStatistics(hass, "entry"), SensorStatistics(hass, "entry")
    learn = LearnableSensors({DOOR: ["on"]}, [])
    end = T0 + timedelta(days=12)
    real, offset, back_at = T0, timedelta(0), T0
    saved = T0
    next_analysis = T0
    previous: tuple[datetime, bool] | None = None
    occupied = True
    recent_loss = 0
    while real < end:
        quiet = real > end - timedelta(days=1)
        if offset and real >= back_at:
            offset, previous = timedelta(0), None
        if rng.random() < 1 / 60:
            occupied = not occupied
        now = real + offset
        if previous is not None:
            at, was = previous
            if offset:
                misplaced += 60
            else:
                row = truth.setdefault(hour_start(at), [0.0] * 4)
                for index, counted in enumerate((was, True)):
                    row[index] += 60 * counted
                    row[index + 2] += 60 * (counted and at.minute < 30)
        previous = (real, occupied)
        stats.observe(
            "A", "a", now, occupied=occupied, observed=True, max_gap_seconds=600
        )
        sensors.observe(
            "A",
            "a",
            now,
            occupied=occupied,
            binary={DOOR: (occupied, True)},
            numeric={},
            max_gap_seconds=600,
        )
        if real >= next_analysis:
            await stats.async_prepare("A", "a", now, seed)
            await sensors.async_prepare("A", "a", learn, now, sensor_seed)
            next_analysis = real + H
        if real - saved >= 10 * M:
            await stats.async_save()
            await sensors.async_save()
            saved = real
        event = rng.random() * 400 if not quiet else 400.0
        if event < 1:  # a restart, clean or not
            if rng.random() < 0.5:
                await stats.async_save()
                await sensors.async_save()
            recent_loss += real > end - history
            stats, sensors = await restarted(hass), await restarted_sensors(hass)
            real = (real + rng.choice([1, 5, 45, 600]) * M).replace(second=0)
            saved, next_analysis, previous = real, real + 5 * M, None
            continue
        if event < 1.3:  # Developer tools
            ids = [s.statistic_id for s in (PRIOR | SENSOR_SERIES).values()]
            store.clear_series(hass, rng.choice([ids, [rng.choice(ids)]]))
        elif event < 1.5:
            stats.remove("A", "a")
            sensors.remove("A", "a", [DOOR])
        elif event < 2 and not offset:
            offset = rng.choice([-26 * H, -H, H, 3 * H, 26 * H, timedelta(days=1000)])
            back_at = real + rng.randint(1, 20) * M
            recent_loss += real > end - history
            previous = None
        real += M
    await stats.async_prepare("A", "a", end, seed)
    await sensors.async_prepare("A", "a", learn, end, sensor_seed)

    prior = await async_series_rows(hass, PRIOR)
    sensor = await async_series_rows(hass, series_for("a", "A", [DOOR], []))
    current = hour_start(real)
    checks = (
        (prior[store.OBSERVED], 1),
        (prior[store.OCCUPIED], 0),
        (prior[store.FIRST_OBSERVED], 3),
        (prior[store.FIRST_OCCUPIED], 2),
        (sensor[(DOOR, "reported")], 1),
        (sensor[(DOOR, "active_occupied")], 0),
        (sensor[("", "occupied_time_with_away")], 0),
    )
    for rows, index in checks:
        for hour, (state, _change, _sum) in rows.items():
            assert 0 <= state <= 3600, hour
            if hour < current:
                true = truth.get(hour, [0.0] * 4)[index]
                assert state <= true + min(misplaced, 1200) + 60, hour
        recent = [h for h in truth if end - history <= h < current]
        missing = sum(
            max(0.0, truth[h][index] - (rows[h][0] if h in rows else 0.0))
            for h in recent
        )
        assert missing <= 3600 * recent_loss + 60
    result = await stats.async_priors("A", "a", real, 3)
    assert result is not None
    assert result.global_prior is not None
    recent_truth = [row for h, row in truth.items() if h >= real - history]
    share = sum(r[0] for r in recent_truth) / sum(r[1] for r in recent_truth)
    assert result.global_prior == pytest.approx(share, abs=0.03)
