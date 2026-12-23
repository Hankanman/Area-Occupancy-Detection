"""A sensor's seed counts it against every hour the room was occupied (#1049).

The recorder's history is real, and read by the coordinator's own seeds: on
the upgrade from a copy of the old database, otherwise from an empty one.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.components.recorder.common import async_wait_recording_done

from custom_components.area_occupancy import database_seed
from custom_components.area_occupancy.const import CONF_VERSION, DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.occupancy_statistics import utc
from custom_components.area_occupancy.data.sensor_statistics import series_for
from custom_components.area_occupancy.data.statistics_store import async_read_series
from custom_components.area_occupancy.db.core import AreaOccupancyDB
from homeassistant.components.recorder import Recorder, get_instance
from homeassistant.components.recorder.db_schema import States, StatesMeta
from homeassistant.components.recorder.util import session_scope
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar

from .conftest import make_area_subentries


@pytest.fixture
def coordinator() -> None:
    """Not needed: these tests build their own, on the recorder's ``hass``."""


@pytest.fixture
def ensure_config_entries_have_state() -> None:
    """Not needed: these tests use a real config entry."""


@pytest.fixture
def mock_frame_helper() -> None:
    """Not needed: these tests use the recorder only."""


NOW = utc(2026, 11, 29, 14, 30)
PIR = "binary_sensor.pir"
KETTLE = "binary_sensor.kettle"
LAMP = "binary_sensor.lamp"


def _ago(hours: float) -> datetime:
    return NOW - timedelta(hours=hours)


def _lounge(hass: HomeAssistant, appliances: list[str]) -> AreaOccupancyCoordinator:
    """A coordinator with one area, nothing learned."""
    area_id = ar.async_get(hass).async_get_or_create("Lounge").id
    row: dict[str, Any] = {
        "area_id": area_id,
        "purpose": "social",
        "threshold": 50.0,
        # A sensor with few activations counts as a PIR and is extended.
        "motion_timeout": 0,
        "motion_sensors": [PIR],
        "appliances": appliances,
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=CONF_VERSION,
        data={},
        options={},
        subentries_data=[
            s.as_dict() | {"data": dict(s.data)}
            for s in make_area_subentries([row], hass).values()
        ],
    )
    entry.add_to_hass(hass)
    house = AreaOccupancyCoordinator(hass, entry)
    house._load_areas_from_config()  # noqa: SLF001
    house.learned_state.migrated = True
    return house


async def _record(
    hass: HomeAssistant, history: Mapping[str, Sequence[tuple[datetime, str]]]
) -> None:
    """Write states straight into the recorder's database."""
    instance = get_instance(hass)

    def write() -> None:
        with session_scope(hass=hass) as session:
            for entity_id, states in history.items():
                meta = StatesMeta(entity_id=entity_id)
                session.add(meta)
                session.flush()
                session.add_all(
                    States(
                        metadata_id=meta.metadata_id,
                        state=state,
                        last_updated_ts=at.timestamp(),
                    )
                    for at, state in states
                )

    await instance.async_add_executor_job(write)
    instance.states_manager._oldest_ts = min(  # noqa: SLF001
        at.timestamp() for states in history.values() for at, _ in states
    )


def _three_hours_a_day() -> list[tuple[datetime, str]]:
    states = [(_ago(230), "off")]
    for day in range(9, -1, -1):
        states += [(_ago(24 * day + 4), "on"), (_ago(24 * day + 1), "off")]
    return states


@pytest.mark.parametrize("purged", [True, False])
async def test_the_upgrade_seeds_sensors_against_every_occupied_hour(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
    purged: bool,
) -> None:
    """Neither a purged area nor one last analysed hours ago misses any.

    The old analysis cached an area's occupied spans; the cache ends at its
    last run and is deleted with the area.
    """
    house = _lounge(hass, [KETTLE])
    states = _three_hours_a_day()
    await _record(hass, {PIR: states, KETTLE: states})
    old = tmp_path / "area_occupancy.db"
    # The old database's last run was before the last three hours.
    freezer.move_to(_ago(6))

    def build() -> AreaOccupancyDB:
        db = AreaOccupancyDB(house, db_path=old)
        db.initialize_database()
        db.save_data()
        return db

    db = await hass.async_add_executor_job(build)
    await db.sync_states()
    spans = db.get_occupied_intervals("Lounge", _ago(24 * 30))
    assert sum((b - a).total_seconds() for a, b in spans) == 27 * 3600
    db.save_occupied_intervals_cache("Lounge", spans, "motion_sensors")
    await hass.async_add_executor_job(db.engine.dispose)

    freezer.move_to(NOW)
    with patch.object(database_seed, "real_database_path", return_value=old):
        source = database_seed.SeedSource(
            house,
            from_file=True,
            forget_areas=frozenset({"Lounge"}) if purged else frozenset(),
        )
        copy = await source.async_database()
        hours, current = await database_seed.async_sensor_seed(
            house, copy, "Lounge", {KETTLE: ["on"]}, [], NOW
        )
        await source.async_close()
    assert sum(h.occupied for h in hours.values()) == pytest.approx(30 * 3600)
    kettle = [h.binary[KETTLE] for h in hours.values() if KETTLE in h.binary]
    assert sum(k.active_occupied for k in kettle) == pytest.approx(30 * 3600)
    assert sum(k.active_empty for k in kettle) == 0
    assert current.occupied == 0


async def test_a_new_install_and_an_added_sensor_learn_from_the_recorder(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
) -> None:
    """Both were counted against an empty room: P(active | occupied) unknown."""
    freezer.move_to(NOW)
    (tmp_path / ".storage").mkdir()
    object.__setattr__(hass.config, "config_dir", str(tmp_path))
    house = _lounge(hass, [KETTLE])
    states = _three_hours_a_day()
    await _record(hass, {PIR: states, KETTLE: states, LAMP: states})

    await house.async_apply_sensor_statistics()
    await house.async_close_seed_source()
    area = house.areas["Lounge"]
    kettle = area.entities.get_entity(KETTLE)
    assert kettle.prob_given_true == pytest.approx(0.95)
    assert kettle.prob_given_false == pytest.approx(0.05)

    area.entities.add_entity(
        area.factory.create_from_config_spec(LAMP, kettle.type.input_type.value)
    )
    await house.async_apply_sensor_statistics()
    await house.async_close_seed_source()
    lamp = area.entities.get_entity(LAMP)
    assert lamp.prob_given_true == pytest.approx(0.95)
    assert lamp.prob_given_false == pytest.approx(0.05)
    assert area.entities.get_entity(KETTLE).prob_given_true == pytest.approx(0.95)


# --- Sensors added to an area 2026.12.3 seeded ---

CO2 = "sensor.co2"
# Minutes on in every 20: while the room is occupied, and while it's empty.
ON_FOR = {PIR: (20, 0), KETTLE: (12, 2), LAMP: (4, 2)}


def _occupied(at: datetime) -> bool:
    return 10 <= at.hour < 13


def _on(entity_id: str, at: datetime) -> bool:
    return at.minute % 20 < ON_FOR[entity_id][not _occupied(at)]


def _co2(at: datetime) -> float:
    """700 on average while occupied, 450 while empty."""
    return (700 if _occupied(at) else 450) + (40 if at.minute % 10 < 5 else -40)


def _state(entity_id: str, at: datetime) -> str:
    if entity_id == CO2:
        return str(_co2(at))
    return "on" if _on(entity_id, at) else "off"


def _states(entity_id: str, start: datetime, end: datetime) -> list[Any]:
    states: list[tuple[datetime, str]] = []
    for minute in range(int((end - start).total_seconds() // 60)):
        at = start + timedelta(minutes=minute)
        state = _state(entity_id, at)
        if not states or state != states[-1][1]:
            states.append((at, state))
    return states


class _AddedTo2026123:
    """A house whose lounge 2026.12.3 seeded some time ago."""

    def __init__(self, hass: HomeAssistant, freezer: FrozenDateTimeFactory) -> None:
        self.hass = hass
        self.freezer = freezer
        self.house = _lounge(hass, [KETTLE])
        self.area = self.house.areas["Lounge"]

    async def analyse(self) -> None:
        await self.house.async_apply_sensor_statistics()
        await self.house.async_close_seed_source()
        await async_wait_recording_done(self.hass)

    async def live(self, start: datetime, end: datetime) -> None:
        """Tick once a minute, then run an analysis."""
        there = self.area.entities.entities
        at = start
        while at <= end:
            self.house.sensor_statistics.observe(
                "Lounge",
                self.area.statistics_key,
                at,
                occupied=_occupied(at),
                binary={e: (_on(e, at), True) for e in (KETTLE, LAMP) if e in there},
                numeric={CO2: _co2(at)} if CO2 in there else {},
                max_gap_seconds=600,
            )
            at += timedelta(minutes=1)
        self.freezer.move_to(end)
        await async_wait_recording_done(self.hass)
        await self.analyse()

    def add(self, entity_id: str, kind: str) -> None:
        self.area.entities.add_entity(
            self.area.factory.create_from_config_spec(entity_id, kind)
        )


@pytest.mark.parametrize(
    "ago",
    [
        timedelta(0),
        timedelta(minutes=20),
        timedelta(hours=1),
        timedelta(hours=4),
        timedelta(days=3),
        timedelta(days=7),
        timedelta(days=20),
    ],
    ids=str,
)
@pytest.mark.parametrize("added_at", [14, 11], ids=["empty", "occupied"])
async def test_a_sensor_added_to_an_area_2026_12_3_seeded(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
    ago: timedelta,
    added_at: int,
) -> None:
    """Never measured against occupied time that release didn't count."""
    (tmp_path / ".storage").mkdir()
    object.__setattr__(hass.config, "config_dir", str(tmp_path))
    now = NOW.replace(hour=added_at)
    seeded = now - ago
    freezer.move_to(seeded)
    for_all = {e: _states(e, seeded - timedelta(days=10), now) for e in (*ON_FOR, CO2)}
    await _record(hass, for_all)
    lounge = _AddedTo2026123(hass, freezer)
    with patch.object(AreaOccupancyDB, "get_occupied_intervals", lambda *_: []):
        await lounge.analyse()
    if ago:
        await lounge.live(seeded, now)
    kind = lounge.area.entities.get_entity(KETTLE).type.input_type.value
    lounge.add(LAMP, kind)
    lounge.add(CO2, "co2")
    await lounge.analyse()
    at = now
    for days in (0, 1, 7):
        if days:
            await lounge.live(at, now + timedelta(days=days))
            at = now + timedelta(days=days)
        _check_added(lounge, days)


def _check_added(lounge: _AddedTo2026123, days: int) -> None:
    """Either as it truly is, or, on the first day, not known yet."""
    lamp = lounge.area.entities.get_entity(LAMP)
    co2 = lounge.area.entities.get_entity(CO2)
    if days or lamp.analysis_error is None:
        assert lamp.analysis_error is None
        assert lamp.prob_given_true == pytest.approx(0.2, abs=0.03)
        assert lamp.prob_given_false == pytest.approx(0.1, abs=0.02)
    if days or co2.learned_gaussian_params is not None:
        learned = co2.learned_gaussian_params
        assert learned is not None
        assert learned.mean_occupied == pytest.approx(700, abs=3)
        assert learned.mean_unoccupied == pytest.approx(450, abs=3)


async def test_a_sensor_added_to_a_whole_area_keeps_its_history(
    recorder_mock: Recorder,
    hass: HomeAssistant,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
) -> None:
    """All ten days of it, where the area's occupied time goes back as far."""
    (tmp_path / ".storage").mkdir()
    object.__setattr__(hass.config, "config_dir", str(tmp_path))
    freezer.move_to(NOW)
    start = NOW - timedelta(days=9)
    await _record(hass, {e: _states(e, start, NOW) for e in ON_FOR})
    lounge = _AddedTo2026123(hass, freezer)
    await lounge.analyse()
    kind = lounge.area.entities.get_entity(KETTLE).type.input_type.value
    lounge.add(LAMP, kind)
    await lounge.analyse()
    series = series_for(lounge.area.statistics_key, "Lounge", [LAMP], [])
    rows = await async_read_series(hass, series, start - timedelta(days=1))
    assert min(
        h for h, row in rows.items() if (LAMP, "reported") in row
    ) <= start + timedelta(hours=1)
