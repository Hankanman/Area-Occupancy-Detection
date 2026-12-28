"""Tests for the live sensor statistics in the recorder (#500)."""

from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from pytest_homeassistant.components.recorder.common import async_wait_recording_done

from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.learning import (
    sensor_statistics,
    statistics_store as store,
)
from custom_components.area_occupancy.learning.likelihood_statistics import (
    BinaryHour,
    NumericHour,
    SensorHours,
)
from custom_components.area_occupancy.learning.occupancy_statistics import hour_start
from custom_components.area_occupancy.learning.sensor_statistics import (
    AreaSensors,
    LearnableSensors,
    SensorStatistics,
    learnable_sensors,
    likelihoods_from_hours,
    series_for,
    statistic_ids,
)
from custom_components.area_occupancy.learning.statistics_store import async_move_series
from homeassistant.components.recorder import Recorder
from homeassistant.core import HomeAssistant

from .statistics_rows import async_last_series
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
DOOR = "binary_sensor.door"
CO2 = "sensor.co2"
SENSORS = LearnableSensors(binary={DOOR: ["on"]}, numeric=[CO2])
Seeded = tuple[dict[datetime, SensorHours], SensorHours]


def _history() -> Seeded:
    """Ten days: the door open an hour each evening while occupied, CO2 rising."""
    hours: dict[datetime, SensorHours] = {}
    first = hour_start(NOW - timedelta(days=10))
    hour = first
    while hour < hour_start(NOW):
        evening = hour.hour in (18, 19)
        hours[hour] = SensorHours(
            occupied=3600.0 if evening else 0.0,
            binary={DOOR: BinaryHour(1800.0 if evening else 0.0, 60.0, 3600.0)},
            numeric={
                CO2: NumericHour(6, 6 * 700, 6 * 700**2 + 600, 0, 0, 0)
                if evening
                else NumericHour(0, 0, 0, 3, 3 * 450, 3 * 450**2 + 300)
            },
        )
        hour += timedelta(hours=1)
    current = SensorHours(0.0, {DOOR: BinaryHour(0.0, 0.0, 2220.0)}, {})
    return hours, current


async def _seeded(hass: HomeAssistant) -> tuple[SensorStatistics, int]:
    calls = 0

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        nonlocal calls
        calls += 1
        return _history()

    stats = SensorStatistics(hass, "entry")
    await stats.async_prepare("Lounge", "lounge", SENSORS, NOW, seed)
    await async_wait_recording_done(hass)
    return stats, calls


async def _no_seed(now: datetime, sensors: LearnableSensors) -> Seeded:
    raise AssertionError("seeded twice")


async def test_seeded_likelihoods_equal_the_seed(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    stats, calls = await _seeded(hass)
    assert calls == 1
    hours, current = _history()
    expected = likelihoods_from_hours(hours, current, SENSORS, NOW)

    results = await stats.async_likelihoods("Lounge", "lounge", SENSORS, NOW)
    assert results is not None
    assert results[DOOR]["prob_given_true"] == pytest.approx(
        expected[DOOR]["prob_given_true"]
    )
    assert results[DOOR]["prob_given_false"] == pytest.approx(
        expected[DOOR]["prob_given_false"]
    )
    for key in ("correlation_coefficient", "mean_value_when_occupied", "sample_count"):
        assert results[CO2][key] == pytest.approx(expected[CO2][key]), key
    assert results[CO2]["analysis_error"] is None


def test_empty_time_starts_with_the_sensors_history() -> None:
    """A lamp first seen six hours ago isn't counted as off before that.

    On for the first two and a half of its six hours; the room is empty in
    the first and occupied in the other five. Dividing by the window's empty
    time instead made p(on | empty) nearly nothing.
    """
    now = utc(2026, 11, 29, 14)
    on = {6: (0.0, 3600.0), 5: (3600.0, 0.0), 4: (1800.0, 0.0)}
    hours = {
        now - timedelta(hours=ago): SensorHours(
            3600.0,
            {DOOR: BinaryHour(*on.get(ago, (0.0, 0.0)), 3600.0)},
            {},
        )
        if ago < 6
        else SensorHours(
            0.0, {DOOR: BinaryHour(*on[6], 3600.0)} if ago == 6 else {}, {}
        )
        for ago in range(1, 25)
    }
    # Occupied before the lamp was there: no evidence about it either.
    hours[now - timedelta(hours=20)] = SensorHours(3600.0, {}, {})
    result = likelihoods_from_hours(
        hours, SensorHours(0.0, {}, {}), LearnableSensors({DOOR: ["on"]}, []), now
    )[DOOR]
    assert result["analysis_error"] is None
    assert result["prob_given_true"] == pytest.approx(0.3)
    assert result["prob_given_false"] == pytest.approx(0.95)  # 1.0, clamped


@pytest.mark.parametrize("missing", ["off", "unavailable"])
def test_unwatched_time_is_not_an_empty_room(missing: str) -> None:
    """Off every night, or the sensor unavailable: the same as always on.

    Counted as empty with the door shut, those eight hours made
    p(open | empty) a third too small.
    """
    now = utc(2026, 11, 29)
    always: dict[datetime, SensorHours] = {}
    gaps: dict[datetime, SensorHours] = {}
    for ago in range(1, 20 * 24 + 1):
        hour = now - timedelta(hours=ago)
        occupied = 3600.0 if hour.hour % 4 == 0 else 0.0
        door = BinaryHour(1800.0, 0.0, 3600.0) if occupied else (0.0, 720.0, 3600.0)
        always[hour] = SensorHours(occupied, {DOOR: BinaryHour(*door)}, {})
        if hour.hour >= 8:
            gaps[hour] = always[hour]
        elif missing == "unavailable":
            gaps[hour] = SensorHours(occupied, {DOOR: BinaryHour()}, {})
    only_door = LearnableSensors({DOOR: ["on"]}, [])
    for hours in (always, gaps):
        result = likelihoods_from_hours(
            hours, SensorHours(0.0, {}, {}), only_door, now
        )[DOOR]
        assert result["analysis_error"] is None
        assert result["prob_given_true"] == pytest.approx(0.5)
        assert result["prob_given_false"] == pytest.approx(0.2)


@pytest.mark.parametrize(
    "input_type",
    [
        InputType.MEDIA,
        InputType.APPLIANCE,
        InputType.CARRIED_DEVICES,
        InputType.CUSTOM_BINARY,
    ],
)
def test_a_sensor_unavailable_when_off_still_says_something(
    input_type: InputType,
) -> None:
    """Seen only while it's on, a TV isn't taken to be on all the time."""
    now = utc(2026, 11, 29)
    tv = "media_player.tv"
    hours: dict[datetime, SensorHours] = {}
    for ago in range(1, 20 * 24 + 1):
        hour = now - timedelta(hours=ago)
        occupied = 3600.0 if hour.hour >= 12 else 0.0
        # On for half of the occupied time, and for an hour a night in ten.
        on = hour.hour >= 18 or (hour.hour == 3 and hour.day % 10 == 0)
        row = BinaryHour(
            3600.0 if occupied else 0.0, 0.0 if occupied else 3600.0, 3600.0
        )
        hours[hour] = SensorHours(occupied, {tv: row} if on else {}, {})
    # The first hour of the window: its history starts there.
    hours[now - timedelta(days=20)] = SensorHours(0.0, {tv: BinaryHour(0, 0, 60)}, {})
    entity = SimpleNamespace(
        type=SimpleNamespace(input_type=input_type, active_states=["playing"])
    )
    sensors = learnable_sensors({tv: entity})
    result = likelihoods_from_hours(hours, SensorHours(0.0, {}, {}), sensors, now)[tv]
    assert result["analysis_error"] is None
    assert result["prob_given_true"] == pytest.approx(0.5)
    assert result["prob_given_false"] == pytest.approx(0.05)


async def test_live_ticks_are_written_and_counted(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    stats, _ = await _seeded(hass)
    t = NOW
    end = NOW.replace(minute=0) + timedelta(hours=1, minutes=5)
    while t <= end:
        stats.observe(
            "Lounge",
            "lounge",
            t,
            occupied=True,
            binary={DOOR: (True, True)},
            numeric={CO2: 800.0 if t.minute % 2 else 810.0},
            max_gap_seconds=600,
        )
        t += timedelta(seconds=60)
    await async_wait_recording_done(hass)
    area = stats.area("Lounge")
    assert area is not None
    assert area.last_written == hour_start(NOW)

    hours, current = _history()
    later = await stats.async_likelihoods("Lounge", "lounge", SENSORS, end)
    before = likelihoods_from_hours(hours, current, SENSORS, NOW)
    assert later is not None
    # An hour of the door open while occupied raises p(open | occupied).
    assert later[DOOR]["prob_given_true"] > before[DOOR]["prob_given_true"]
    assert later[CO2]["sample_count"] > before[CO2]["sample_count"]


async def test_a_restart_reads_the_sums_back_and_never_reseeds(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    stats, _ = await _seeded(hass)
    await stats.async_save()
    sums = stats.area("Lounge").sums  # type: ignore[union-attr]

    restarted = SensorStatistics(hass, "entry")
    await restarted.async_load({"Lounge": "lounge"})
    await restarted.async_prepare("Lounge", "lounge", SENSORS, NOW, _no_seed)
    area = restarted.area("Lounge")
    assert area is not None
    assert area.ready
    assert area.sums == pytest.approx(sums)


async def test_remove_clears_the_area(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    stats, _ = await _seeded(hass)
    stats.remove("Lounge", "lounge", [DOOR, CO2])
    await async_wait_recording_done(hass)
    assert stats.area("Lounge") is None
    fresh = SensorStatistics(hass, "entry")
    calls = 0

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        nonlocal calls
        calls += 1
        return {}, SensorHours(0.0, {}, {})

    await fresh.async_prepare("Lounge", "lounge", SENSORS, NOW, seed)
    assert calls == 1


async def test_a_sensor_added_later_is_seeded_on_its_own(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """A sensor new to a seeded area learns from its history (#721).

    The old database backfilled a sensor it hadn't seen with ten days of
    recorder history. The area was seeded with the door alone; adding the
    CO2 sensor seeds just its series, and its likelihood then equals the
    one computed from the same hours directly. The door isn't seeded again.
    """
    door_only = LearnableSensors(binary={DOOR: ["on"]}, numeric=[])
    hours, current = _history()
    asked: list[LearnableSensors] = []

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        asked.append(sensors)
        return hours, current

    stats = SensorStatistics(hass, "entry")
    await stats.async_prepare("Lounge", "lounge", door_only, NOW, seed)
    await async_wait_recording_done(hass)
    await stats.async_prepare("Lounge", "lounge", SENSORS, NOW, seed)
    await async_wait_recording_done(hass)

    assert [set(s.binary) | set(s.numeric) for s in asked] == [{DOOR}, {CO2}]
    results = await stats.async_likelihoods("Lounge", "lounge", SENSORS, NOW)
    expected = likelihoods_from_hours(hours, current, SENSORS, NOW)
    assert results is not None
    assert results[CO2]["sample_count"] == expected[CO2]["sample_count"]
    assert results[CO2]["correlation_coefficient"] == pytest.approx(
        expected[CO2]["correlation_coefficient"]
    )
    assert results[DOOR]["prob_given_true"] == pytest.approx(
        expected[DOOR]["prob_given_true"]
    )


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


@pytest.mark.parametrize("added_later", [False, True])
@pytest.mark.parametrize(("analysis", "turn"), TURNS)
async def test_every_second_around_the_seed_counts_once(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    analysis: datetime,
    turn: datetime,
    added_later: bool,
) -> None:
    """An area waits its turn while live counting goes on.

    The room occupied and the door active from 11:00 on, counted live every
    ten seconds from 12:05: each hour holds 3600 s. The same for a door
    added to an area seeded before.
    """
    stats = SensorStatistics(hass, "entry")
    start = utc(2026, 11, 29, 11)
    clock = utc(2026, 11, 29, 12, 5)
    door = LearnableSensors(binary={DOOR: ["on"]}, numeric=[])

    def tick_until(end: datetime) -> None:
        nonlocal clock
        while clock <= end:
            stats.observe(
                "Lounge",
                "lounge",
                clock,
                occupied=True,
                binary={DOOR: (True, True)},
                numeric={},
                max_gap_seconds=600,
            )
            clock += timedelta(seconds=10)

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        if sensors.binary:
            tick_until(turn + timedelta(minutes=2))
        rows: dict[datetime, SensorHours] = {}
        hour = start
        while hour < now:
            seconds = min(3600.0, (now - hour).total_seconds())
            rows[hour] = SensorHours(
                seconds,
                {e: BinaryHour(seconds, 0.0, seconds) for e in sensors.binary},
                {},
            )
            hour += timedelta(hours=1)
        return rows, rows.pop(hour_start(now), SensorHours(0.0, {}, {}))

    if added_later:
        nobody = LearnableSensors(binary={}, numeric=[])
        await stats.async_prepare("Lounge", "lounge", nobody, start, seed)
    tick_until(turn)
    await stats.async_prepare("Lounge", "lounge", door, analysis, seed)
    tick_until(utc(2026, 11, 29, 14, 1))
    await async_wait_recording_done(hass)

    values = await store.async_read_series(
        hass, series_for("lounge", "Lounge", [DOOR], []), start
    )
    counted = {
        hour: row.get((DOOR, "active_occupied"))
        for hour, row in values.items()
        if (DOOR, "active_occupied") in row
    }
    assert counted == {
        start + timedelta(hours=h): pytest.approx(3600.0) for h in range(3)
    }


async def test_a_returning_sensor_does_not_stop_a_new_one_being_seeded(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """The door comes back with a CO2 sensor added in the same edit.

    The door's series still hold its history, so it carries on from them;
    the CO2 sensor has none, so it is seeded on its own. History is checked
    sensor by sensor, not for the batch.
    """
    door_only = LearnableSensors(binary={DOOR: ["on"]}, numeric=[])
    hours, current = _history()
    asked: list[set[str]] = []

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        asked.append(set(sensors.binary) | set(sensors.numeric))
        return hours, current

    stats = SensorStatistics(hass, "entry")
    await stats.async_prepare("Lounge", "lounge", door_only, NOW, seed)
    await async_wait_recording_done(hass)
    # The door leaves the area...
    none = LearnableSensors(binary={}, numeric=[])
    await stats.async_prepare("Lounge", "lounge", none, NOW, seed)
    # ...and comes back alongside a new CO2 sensor.
    await stats.async_prepare("Lounge", "lounge", SENSORS, NOW, seed)
    await async_wait_recording_done(hass)

    assert asked == [{DOOR}, {CO2}]
    area = stats.area("Lounge")
    assert area is not None
    assert area.sensors == {DOOR, CO2}
    results = await stats.async_likelihoods("Lounge", "lounge", SENSORS, NOW)
    expected = likelihoods_from_hours(hours, current, SENSORS, NOW)
    assert results is not None
    assert results[CO2]["sample_count"] == expected[CO2]["sample_count"]


async def test_a_sensor_renamed_while_it_is_seeded_writes_nothing_old(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """The seed for the old id is dropped; the new id is seeded next time."""
    door_only = LearnableSensors(binary={DOOR: ["on"]}, numeric=[])
    hours, current = _history()
    stats = SensorStatistics(hass, "entry")

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        return hours, current

    await stats.async_prepare("Lounge", "lounge", door_only, NOW, seed)
    await async_wait_recording_done(hass)

    async def seed_then_rename(now: datetime, sensors: LearnableSensors) -> Seeded:
        if CO2 in sensors.numeric:
            await stats.async_rename_entity("Lounge", "lounge", CO2, "sensor.co2_new")
        return hours, current

    await stats.async_prepare("Lounge", "lounge", SENSORS, NOW, seed_then_rename)
    await async_wait_recording_done(hass)

    area = stats.area("Lounge")
    assert area is not None
    assert (area.sensors, area.unfinished) == ({DOOR}, {"sensor.co2_new"})
    old = {
        key: spec
        for key, spec in series_for("lounge", "Lounge", [], [CO2]).items()
        if key[0] == CO2
    }
    last, _ = await async_last_series(hass, old)
    assert last is None


@pytest.mark.parametrize("restarted", [True, False])
@pytest.mark.parametrize("whole", [True, False])
async def test_a_half_seeded_sensor_that_is_renamed_is_seeded_again(
    recorder_mock: Recorder, hass: HomeAssistant, restarted: bool, whole: bool
) -> None:
    """Part of a seed isn't taken for a sensor's whole history (#721).

    The power went, or the recorder was slow, while the CO2 sensor's seed was
    written; its entity id then changed before the next analysis.
    """
    door_only = LearnableSensors(binary={DOOR: ["on"]}, numeric=[])
    new_id = "sensor.co2_lounge"
    renamed = LearnableSensors(binary={DOOR: ["on"]}, numeric=[new_id])
    hours, current = _history()
    asked: list[set[str]] = []

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        asked.append({*sensors.binary, *sensors.numeric})
        ids = {CO2: new_id} if new_id in sensors.numeric else {}
        return {
            hour: SensorHours(
                row.occupied,
                row.binary,
                {ids.get(e, e): v for e, v in row.numeric.items()},
            )
            for hour, row in hours.items()
        }, current

    stats = SensorStatistics(hass, "entry")
    first = SENSORS if whole else door_only
    await stats.async_prepare("Lounge", "lounge", first, NOW, seed)
    await async_wait_recording_done(hass)
    area = stats.area("Lounge")
    assert area is not None
    co2 = {
        key: spec
        for key, spec in series_for("lounge", "Lounge", [], [CO2]).items()
        if key[0] == CO2
    }
    # Only its first three days landed.
    store.clear_series(hass, [spec.statistic_id for spec in co2.values()])
    start = min(hours)
    _ = store.write_series(
        hass,
        co2,
        {
            hour: {
                (CO2, "occupied_count"): float(row.numeric[CO2].occupied_count),
                (CO2, "empty_count"): float(row.numeric[CO2].empty_count),
            }
            for hour, row in hours.items()
            if hour < start + timedelta(days=3)
        },
        {},
        skip_zero=True,
    )
    area.unfinished = {""} if whole else {CO2}
    area.seeded = not whole
    area.awaited = {(CO2, "empty_count"): (max(hours), 1.0)}
    await async_wait_recording_done(hass)
    if restarted:
        await stats.async_save()
        stats = SensorStatistics(hass, "entry")
        await stats.async_load({"Lounge": "lounge"})
    asked.clear()

    await stats.async_rename_entity("Lounge", "lounge", CO2, new_id)
    await async_wait_recording_done(hass)
    await stats.async_prepare("Lounge", "lounge", renamed, NOW, seed)
    await async_wait_recording_done(hass)
    await stats.async_prepare("Lounge", "lounge", renamed, NOW, _no_seed)

    assert asked == [{DOOR, new_id} if whole else {new_id}]
    area = stats.area("Lounge")
    assert area is not None
    assert (area.sensors, area.unfinished) == ({DOOR, new_id}, set())
    results = await stats.async_likelihoods("Lounge", "lounge", renamed, NOW)
    expected = likelihoods_from_hours(hours, current, SENSORS, NOW)
    assert results is not None
    assert results[new_id]["sample_count"] == expected[CO2]["sample_count"]


def _numeric_history(sensors: LearnableSensors) -> Seeded:
    """The CO2 history, for each numeric sensor asked for."""
    hours, current = _history()
    return {
        hour: SensorHours(
            row.occupied, row.binary, dict.fromkeys(sensors.numeric, row.numeric[CO2])
        )
        for hour, row in hours.items()
    }, current


async def _sample_counts(
    stats: SensorStatistics, sensors: LearnableSensors
) -> dict[str, int]:
    results = await stats.async_likelihoods("Lounge", "lounge", sensors, NOW)
    assert results is not None
    return {e: results[e]["sample_count"] for e in sensors.numeric if e in results}


FULL = likelihoods_from_hours(*_history(), SENSORS, NOW)[CO2]["sample_count"]
NEW_ID = "sensor.co2_lounge"
HUMIDITY = "sensor.humidity"


def _with(*numeric: str) -> LearnableSensors:
    return LearnableSensors(binary={DOOR: ["on"]}, numeric=list(numeric))


async def test_a_slow_write_marks_only_what_it_wrote_as_seeded(
    recorder_mock: Recorder, hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One of two new sensors is renamed while their history loads (#721)."""
    stats = SensorStatistics(hass, "entry")

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        if CO2 in sensors.numeric:
            await stats.async_rename_entity("Lounge", "lounge", CO2, NEW_ID)
        return _numeric_history(sensors)

    await stats.async_prepare("Lounge", "lounge", _with(), NOW, seed)
    await async_wait_recording_done(hass)
    # The humidity's write is only seen at the next analysis.
    with monkeypatch.context() as patched:
        patched.setattr(store.HourBook, "landed", lambda *_: False)
        await stats.async_prepare("Lounge", "lounge", _with(CO2, HUMIDITY), NOW, seed)
    await async_wait_recording_done(hass)
    area = stats.area("Lounge")
    assert area is not None
    assert area.awaited is not None

    renamed = _with(NEW_ID, HUMIDITY)
    await stats.async_prepare("Lounge", "lounge", renamed, NOW, seed)
    await async_wait_recording_done(hass)

    assert await _sample_counts(stats, renamed) == {NEW_ID: FULL, HUMIDITY: FULL}
    assert area.unfinished == set()


async def _half_seeded(hass: HomeAssistant, stats: SensorStatistics, id_: str) -> None:
    """Leave three days of a sensor's history, and the mark for the rest."""
    series = {
        key: spec
        for key, spec in series_for("lounge", "Lounge", [], [id_]).items()
        if key[0] == id_
    }
    hours, _ = _history()
    _ = store.write_series(
        hass,
        series,
        {
            hour: {
                (id_, "occupied_count"): float(row.numeric[CO2].occupied_count),
                (id_, "empty_count"): float(row.numeric[CO2].empty_count),
            }
            for hour, row in hours.items()
            if hour < min(hours) + timedelta(days=3)
        },
        {},
        skip_zero=True,
    )
    await async_wait_recording_done(hass)
    area = stats.area("Lounge")
    assert area is not None
    area.unfinished = {id_}


async def test_an_analysis_under_way_keeps_the_mark_of_a_renamed_sensor(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """It still asks for the old id, which must not cost the new one its mark."""
    stats = SensorStatistics(hass, "entry")

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        return _numeric_history(sensors)

    await stats.async_prepare("Lounge", "lounge", _with(), NOW, seed)
    await async_wait_recording_done(hass)
    await _half_seeded(hass, stats, CO2)

    await stats.async_rename_entity("Lounge", "lounge", CO2, NEW_ID)
    for sensors in (_with(CO2), _with(NEW_ID)):
        await stats.async_prepare("Lounge", "lounge", sensors, NOW, seed)
        await async_wait_recording_done(hass)

    assert await _sample_counts(stats, _with(NEW_ID)) == {NEW_ID: FULL}


@pytest.mark.parametrize("moment", ["loading", "writing"])
async def test_a_sensor_renamed_while_its_room_is_seeded_again(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    moment: str,
) -> None:
    """The room's seed is for the old id; the rows under the new are a part."""
    stats = SensorStatistics(hass, "entry")
    due = False

    async def rename() -> None:
        nonlocal due
        if due:
            due = False
            await stats.async_rename_entity("Lounge", "lounge", CO2, NEW_ID)

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        if moment == "loading":
            await rename()
        return _numeric_history(sensors)

    await stats.async_prepare("Lounge", "lounge", _with(), NOW, seed)
    await async_wait_recording_done(hass)
    await _half_seeded(hass, stats, CO2)
    area = stats.area("Lounge")
    assert area is not None
    area.unfinished = {""}
    due = True
    real = store.HourBook.async_read_back

    async def read_back(self: Any, *args: Any) -> Any:
        found = await real(self, *args)
        if moment == "writing" and "" in area.covered:
            await rename()
        return found

    area.covered = set()
    monkeypatch.setattr(store.HourBook, "async_read_back", read_back)
    await stats.async_prepare("Lounge", "lounge", _with(CO2), NOW, seed)
    await async_wait_recording_done(hass)
    assert not due
    for _ in range(2):
        await stats.async_prepare("Lounge", "lounge", _with(NEW_ID), NOW, seed)
        await async_wait_recording_done(hass)
    await stats.async_prepare("Lounge", "lounge", _with(NEW_ID), NOW, _no_seed)

    assert await _sample_counts(stats, _with(NEW_ID)) == {NEW_ID: FULL}
    assert area.unfinished == set()


async def test_a_half_seeded_sensor_away_for_a_while_is_seeded_again(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """Another sensor seeded meanwhile doesn't take its mark."""
    stats = SensorStatistics(hass, "entry")

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        return _numeric_history(sensors)

    await stats.async_prepare("Lounge", "lounge", _with(), NOW, seed)
    await async_wait_recording_done(hass)
    await _half_seeded(hass, stats, CO2)

    both = _with(CO2, HUMIDITY)
    for sensors in (_with(HUMIDITY), both):
        await stats.async_prepare("Lounge", "lounge", sensors, NOW, seed)
        await async_wait_recording_done(hass)

    assert await _sample_counts(stats, both) == {CO2: FULL, HUMIDITY: FULL}


async def test_a_sensor_away_while_its_room_is_seeded_again_is_seeded_later(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """The room's seed leaves its rows alone, and they're only a part (#1078)."""
    stats = SensorStatistics(hass, "entry")

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        return _numeric_history(sensors)

    await stats.async_prepare("Lounge", "lounge", _with(), NOW, seed)
    await async_wait_recording_done(hass)
    await _half_seeded(hass, stats, CO2)
    area = stats.area("Lounge")
    assert area is not None
    # The room's seed was interrupted, with the CO2 sensor in it.
    area.unfinished = {""}
    area.sensors = {DOOR, CO2}

    for sensors in (_with(), _with(CO2)):
        await stats.async_prepare("Lounge", "lounge", sensors, NOW, seed)
        await async_wait_recording_done(hass)

    assert await _sample_counts(stats, _with(CO2)) == {CO2: FULL}
    assert area.unfinished == set()


async def test_a_sensor_that_left_before_its_write_was_seen_is_not_seeded(
    recorder_mock: Recorder, hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its rows weren't looked for, so nobody knows that they landed (#1078)."""
    stats = SensorStatistics(hass, "entry")

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        return _numeric_history(sensors)

    await stats.async_prepare("Lounge", "lounge", _with(), NOW, seed)
    await async_wait_recording_done(hass)
    with monkeypatch.context() as patched:
        patched.setattr(store.HourBook, "landed", lambda *_: False)
        await stats.async_prepare("Lounge", "lounge", _with(CO2, HUMIDITY), NOW, seed)
    await async_wait_recording_done(hass)

    await stats.async_prepare("Lounge", "lounge", _with(HUMIDITY), NOW, _no_seed)

    area = stats.area("Lounge")
    assert area is not None
    assert area.unfinished == {CO2}


async def test_a_rename_during_an_analysis_keeps_the_hours_waiting(
    recorder_mock: Recorder, hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The analysis has the old id, and must not drop the new one's (#1078)."""
    stats = SensorStatistics(hass, "entry")

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        return _numeric_history(sensors)

    await stats.async_prepare("Lounge", "lounge", _with(CO2), NOW, seed)
    await async_wait_recording_done(hass)
    area = stats.area("Lounge")
    assert area is not None
    hour = hour_start(NOW)
    waiting = NumericHour(4, 2800, 1960000, 0, 0, 0)
    area.pending[hour] = SensorHours(3600.0, {}, {CO2: waiting})
    real = store.HourBook.async_read_back

    async def read_back(self: Any, *args: Any) -> Any:
        found = await real(self, *args)
        await stats.async_rename_entity("Lounge", "lounge", CO2, NEW_ID)
        return found

    with monkeypatch.context() as patched:
        patched.setattr(store.HourBook, "async_read_back", read_back)
        await stats.async_prepare("Lounge", "lounge", _with(CO2), NOW, _no_seed)

    assert area.sensors == {DOOR, NEW_ID}
    assert area.pending[hour].numeric == {NEW_ID: waiting}


@pytest.mark.parametrize("moment", ["loading", "reading"])
async def test_a_new_sensor_keeps_the_hour_that_ends_while_it_is_seeded(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    moment: str,
) -> None:
    """The cut-over hour reaches the recorder for the new sensor too.

    The area's live totals roll to the next hour while the CO2 sensor's
    history loads, and write the hour without it; the seed then writes the
    new sensor's share of that hour (seed plus what was counted live after
    the cut-off) into its own series.
    """
    door_only = LearnableSensors(binary={DOOR: ["on"]}, numeric=[])
    hours, current = _history()
    stats = SensorStatistics(hass, "entry")

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        return hours, current

    await stats.async_prepare("Lounge", "lounge", door_only, NOW, seed)
    await async_wait_recording_done(hass)
    cutover = hour_start(NOW)
    stats.observe(
        "Lounge",
        "lounge",
        NOW,
        occupied=True,
        binary={DOOR: (False, True)},
        numeric={CO2: 600.0},
        max_gap_seconds=600,
    )
    seeded_current = SensorHours(0.0, {}, {CO2: NumericHour(4, 2400, 1440000, 0, 0, 0)})

    def end_the_hour() -> None:
        for minutes in (50, 61):
            stats.observe(
                "Lounge",
                "lounge",
                cutover + timedelta(minutes=minutes),
                occupied=True,
                binary={DOOR: (False, True)},
                numeric={CO2: 650.0},
                max_gap_seconds=3600,
            )

    async def seed_across_the_hour(now: datetime, sensors: LearnableSensors) -> Seeded:
        if moment == "loading":
            end_the_hour()
        return hours, seeded_current

    real = sensor_statistics.async_read_series

    async def read_series(*args: Any) -> Any:
        # The area's own hours, read once the history has loaded (#1078).
        if moment == "reading":
            end_the_hour()
        return await real(*args)

    monkeypatch.setattr(sensor_statistics, "async_read_series", read_series)
    await stats.async_prepare("Lounge", "lounge", SENSORS, NOW, seed_across_the_hour)
    await async_wait_recording_done(hass)

    co2 = {
        key: spec
        for key, spec in series_for("lounge", "Lounge", [], [CO2]).items()
        if key[0] == CO2
    }
    last, _ = await async_last_series(hass, co2)
    assert last == cutover
    rows = await real(hass, co2, cutover)
    # The seed's four samples, and the one counted live after it.
    assert rows[cutover][CO2, "occupied_count"] == 5


async def test_a_rename_without_the_recorder_leaves_the_sensor_to_be_reseeded(
    hass: HomeAssistant,
) -> None:
    """Nothing follows a rename whose series couldn't move.

    The old id then leaves the area and the new one is seeded from the
    recorder's (renamed) history, instead of being taken as seeded.
    """
    stats = SensorStatistics(hass, "entry")
    stats._areas["Lounge"] = AreaSensors(seeded=True, sensors={DOOR, CO2})  # noqa: SLF001
    await stats.async_rename_entity("Lounge", "lounge", CO2, "sensor.co2_lounge")
    area = stats.area("Lounge")
    assert area is not None
    assert area.sensors == {DOOR, CO2}


async def test_an_unseeded_sensor_keeps_what_it_has(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """Until a new sensor is seeded, it gets no results from a few live hours."""
    door_only = LearnableSensors(binary={DOOR: ["on"]}, numeric=[])

    async def seed(now: datetime, sensors: LearnableSensors) -> Seeded:
        return _history()

    stats = SensorStatistics(hass, "entry")
    await stats.async_prepare("Lounge", "lounge", door_only, NOW, seed)
    await async_wait_recording_done(hass)
    results = await stats.async_likelihoods("Lounge", "lounge", SENSORS, NOW)
    assert results is not None
    assert CO2 not in results


async def test_a_sensor_rename_moves_its_series(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """Statistics follow an entity id change, rows and sums unchanged (#721)."""
    stats, _ = await _seeded(hass)
    before = await stats.async_likelihoods("Lounge", "lounge", SENSORS, NOW)

    await stats.async_rename_entity("Lounge", "lounge", CO2, "sensor.co2_lounge")
    await async_wait_recording_done(hass)

    renamed = LearnableSensors(binary={DOOR: ["on"]}, numeric=["sensor.co2_lounge"])
    after = await stats.async_likelihoods("Lounge", "lounge", renamed, NOW)
    assert before is not None
    assert after is not None
    assert after["sensor.co2_lounge"]["sample_count"] == before[CO2]["sample_count"]
    assert after["sensor.co2_lounge"]["correlation_coefficient"] == pytest.approx(
        before[CO2]["correlation_coefficient"]
    )
    # The old series are gone from the recorder.
    old_series = {
        key: spec
        for key, spec in series_for("lounge", "Lounge", [], [CO2]).items()
        if key[0] == CO2
    }
    last, sums = await async_last_series(hass, old_series)
    assert last is None
    assert sums == {}


async def test_a_partial_move_leaves_the_sensor_to_be_reseeded(
    recorder_mock: Recorder, hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A series that doesn't land under the new id stops the rename.

    Every old series is kept, including those that did land (so no row
    ends up under neither id), what did land is cleared, and the area
    still holds the old id, so the new one is seeded whole rather than
    taken as having its history.
    """
    stats, _ = await _seeded(hass)
    old_series = {
        key: spec
        for key, spec in series_for("lounge", "Lounge", [], [CO2]).items()
        if key[0] == CO2
    }
    _, before = await async_last_series(hass, old_series)
    # More than one series, so some land and one doesn't.
    assert len(before) > 1
    new_id = "sensor.co2_lounge"
    new_series = {
        key: spec
        for key, spec in series_for("lounge", "Lounge", [], [new_id]).items()
        if key[0] == new_id
    }
    stuck = next(iter(new_series.values())).statistic_id
    real = store.get_last_statistics

    def never_lands(*args: object, **kwargs: object) -> dict[str, list[object]]:
        rows = real(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        rows.pop(stuck, None)
        return rows

    monkeypatch.setattr(store, "get_last_statistics", never_lands)
    await stats.async_rename_entity("Lounge", "lounge", CO2, new_id)
    monkeypatch.undo()
    await async_wait_recording_done(hass)

    area = stats.area("Lounge")
    assert area is not None
    assert area.sensors is not None
    assert CO2 in area.sensors
    assert new_id not in area.sensors
    last, sums = await async_last_series(hass, new_series)
    assert last is None
    assert sums == {}
    _, kept = await async_last_series(hass, old_series)
    assert kept == before


async def test_a_move_onto_the_same_statistic_id_is_skipped(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """Two entity ids that slug to one statistic id: nothing moves or clears.

    Moving onto itself would import the rows into their own series and then
    clear it, deleting the history.
    """
    await _seeded(hass)
    series = {
        key: spec
        for key, spec in series_for("lounge", "Lounge", [], [CO2]).items()
        if key[0] == CO2
    }
    moves = {spec.statistic_id: spec for spec in series.values()}
    assert await async_move_series(hass, moves) == set()
    await async_wait_recording_done(hass)
    last, sums = await async_last_series(hass, series)
    assert last is not None
    assert sums


async def test_nothing_without_the_recorder(hass: HomeAssistant) -> None:
    stats = SensorStatistics(hass, "entry")
    await stats.async_prepare("Lounge", "lounge", SENSORS, NOW, _no_seed)
    assert await stats.async_likelihoods("Lounge", "lounge", SENSORS, NOW) is None


def test_learnable_sensors_skip_ground_truth() -> None:
    def entity(input_type: InputType, states: list[str] | None = None) -> object:
        return SimpleNamespace(
            type=SimpleNamespace(input_type=input_type, active_states=states)
        )

    sensors = learnable_sensors(
        {
            "binary_sensor.motion": entity(InputType.MOTION, ["on"]),
            "binary_sensor.door": entity(InputType.DOOR, ["open"]),
            "media_player.tv": entity(InputType.MEDIA, ["playing"]),
            "sensor.co2": entity(InputType.CO2),
        }
    )
    assert dict(sensors.binary) == {
        "binary_sensor.door": ["open"],
        "media_player.tv": ["playing"],
    }
    assert list(sensors.numeric) == ["sensor.co2"]


def test_statistic_ids_are_valid() -> None:
    ids = statistic_ids("living_room", ["binary_sensor.front_door"])
    assert "area_occupancy:living_room_occupied_time_with_away" in ids
    assert "area_occupancy:living_room_binary_sensor_front_door_active_occupied" in ids
    assert all(":" in i and "__" not in i for i in ids)


async def test_a_rename_keeps_the_seeded_sensors(
    recorder_mock: Recorder, hass: HomeAssistant
) -> None:
    """Keyed by the area id, a rename keeps which sensors were seeded (#892)."""
    stats, _ = await _seeded(hass)
    seeded = stats.area("Lounge").sensors  # type: ignore[union-attr]
    assert seeded
    await stats.async_save()

    renamed = SensorStatistics(hass, "entry")
    await renamed.async_load({"Living Room": "lounge"})
    area = renamed.area("Living Room")
    assert area is not None
    assert area.sensors == seeded
    assert area.accumulator.last_tick is None  # downtime credits nothing (#891)
