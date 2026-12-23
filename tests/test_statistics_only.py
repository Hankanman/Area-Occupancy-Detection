"""AOD runs on statistics and Stores; the old database only seeds them (#721).

The upgrade reads the old database once, from a copy, and never writes the
real file. These tests hold that path to what the database restored, and
the rest of the database-free runtime to what the database did.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import random
import re
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import (
    CONF_VERSION,
    DB_NAME,
    DOMAIN,
    MAX_PRIOR,
    MIN_CORRELATION_SAMPLES,
    SEED_DB_NAME,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data import statistics_store
from custom_components.area_occupancy.data.analysis import compute_zone_priors
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.data.learned_state import (
    LearnedState,
    correlation_strength,
    entity_snapshot,
    restore_entity,
)
from custom_components.area_occupancy.data.occupancy_statistics import (
    HourAccumulator,
    HourTotals,
    priors_from_hours,
    utc,
)
from custom_components.area_occupancy.data.prior_statistics import (
    keyed_store_data,
    zone_statistics_key,
    zone_statistics_keys,
)
from custom_components.area_occupancy.data.statistics_store import object_id
from custom_components.area_occupancy.database_seed import (
    SeedSource,
    copy_database,
    remove_seed_files,
)
from custom_components.area_occupancy.db.core import AreaOccupancyDB
from custom_components.area_occupancy.db.operations import (
    convert_correlation_to_dict,
    save_area_data,
    save_entity_data,
    save_global_prior,
    save_time_priors,
)
from custom_components.area_occupancy.recorder_seed import RecorderSeed, zone_hours
from custom_components.area_occupancy.service import async_purge_area_data
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar, entity_registry as er
from homeassistant.util import dt as dt_util

from .conftest import make_area_subentries

# ruff: noqa: SLF001


def _read(path: Path) -> bytes:
    """Sync helper for async tests (ASYNC240)."""
    return path.read_bytes()


def _exists(path: Path) -> bool:
    return path.exists()


# --- The throwaway copy ---


def test_the_copy_carries_the_write_ahead_log(tmp_path: Path) -> None:
    source = tmp_path / DB_NAME
    source.write_bytes(b"main")
    source.with_name(f"{DB_NAME}-wal").write_bytes(b"log")
    target = tmp_path / SEED_DB_NAME

    assert copy_database(source, target)

    assert _read(target) == b"main"
    assert _read(target.with_name(f"{SEED_DB_NAME}-wal")) == b"log"
    # The source is only read.
    assert _read(source) == b"main"

    remove_seed_files(target)
    assert not _exists(target)
    assert not _exists(target.with_name(f"{SEED_DB_NAME}-wal"))


def test_no_old_database_no_copy(tmp_path: Path) -> None:
    target = tmp_path / SEED_DB_NAME
    target.write_bytes(b"leftover")
    assert not copy_database(tmp_path / DB_NAME, target)
    assert not _exists(target)


async def test_the_copy_is_caught_up_once_with_its_transitions(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Every seed of the upgrade reads the same copy, brought up to now."""
    source = SeedSource(coordinator)
    db = AsyncMock()
    db.save_data = lambda: None
    source._db = db

    with patch(
        "custom_components.area_occupancy.database_seed.record_transitions_for_entry"
    ) as transitions:
        assert await source.async_database() is db
        assert await source.async_database() is db
    db.sync_states.assert_awaited_once_with()
    transitions.assert_called_once()


async def test_a_copy_left_by_a_crash_is_removed(
    coordinator: AreaOccupancyCoordinator, config_dir: Path
) -> None:
    """After the upgrade nothing opens the copy, so the start tidies it."""
    storage = config_dir / ".storage"
    storage.mkdir(exist_ok=True)
    seed = storage / SEED_DB_NAME
    seed.write_bytes(b"leftover")
    coordinator.learned_state.migrated = True

    await coordinator._async_restore_learned_state()

    assert not _exists(seed)


async def test_a_copy_that_cant_be_removed_doesnt_stop_setup(
    coordinator: AreaOccupancyCoordinator, caplog: pytest.LogCaptureFixture
) -> None:
    coordinator.learned_state.migrated = True
    with patch(
        "custom_components.area_occupancy.database_seed.remove_seed_files",
        side_effect=PermissionError("read-only"),
    ):
        await coordinator._async_restore_learned_state()
    assert "Could not delete the leftover seed database" in caplog.text


# --- The upgrade ---


@pytest.fixture
def config_dir(hass: HomeAssistant, tmp_path: Path) -> Path:
    """Route the old database's path to a temporary config directory."""
    (tmp_path / ".storage").mkdir(exist_ok=True)
    object.__setattr__(hass.config, "config_dir", str(tmp_path))
    return tmp_path


def _write_old_database(
    coordinator: AreaOccupancyCoordinator, area_name: str, sensor: str
) -> Path:
    """An old database on disk with a prior, slots and a learned sensor."""
    path = Path(coordinator.hass.config.config_dir) / ".storage" / DB_NAME
    db = AreaOccupancyDB(coordinator, db_path=path)
    db.initialize_database()
    area = coordinator.get_area(area_name)
    save_area_data(db, area_name)
    entity = area.entities.get_entity(sensor)
    entity.prob_given_true = 0.6
    entity.prob_given_false = 0.08
    entity.decay.is_decaying = True
    entity.decay.decay_start = dt_util.utcnow() - timedelta(minutes=3)
    entity.previous_evidence = False
    save_entity_data(db)
    now = dt_util.utcnow()
    save_global_prior(
        db, area_name, 0.27, now - timedelta(days=30), now, 1000.0, 3700.0, 12
    )
    save_time_priors(
        db,
        area_name,
        {(1, 9): 0.44},
        now - timedelta(days=30),
        now,
        {(1, 9): 3},
    )
    db.engine.dispose()
    return path


def _a_learnable_binary_sensor(area: Any) -> str:
    for entity_id, entity in area.entities.entities.items():
        if (
            entity.type.input_type in (InputType.APPLIANCE, InputType.DOOR)
            and entity.type.active_states
        ):
            return entity_id
    pytest.skip("the test area has no learnable binary sensor")
    return ""


async def test_the_upgrade_carries_the_old_state_over_and_never_writes_the_file(
    coordinator: AreaOccupancyCoordinator, config_dir: Path
) -> None:
    """Prior, slots, likelihoods and decay come back; the file is untouched."""
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    sensor = _a_learnable_binary_sensor(area)
    path = await coordinator.hass.async_add_executor_job(
        _write_old_database, coordinator, area_name, sensor
    )
    before = _read(path)
    # Fresh values, as a new start has them, so each restored one shows.
    entity = area.entities.get_entity(sensor)
    entity.prob_given_true = entity.type.prob_given_true
    entity.prob_given_false = 0.31
    entity.decay.is_decaying = False
    area.prior.clear_cache()
    coordinator.learned_state = LearnedState(coordinator.hass, coordinator.entry_id)

    await coordinator._async_restore_learned_state()

    assert area.prior.global_prior == pytest.approx(0.27)
    assert area.prior.source == "database"
    assert area.prior._cached_time_priors[(1, 9)] == pytest.approx(0.44)
    assert entity.prob_given_true == pytest.approx(0.6)
    assert entity.prob_given_false == pytest.approx(0.08)
    assert entity.decay.is_decaying is True
    assert entity.likelihood_source == "database"
    # Recorded for the next start, but not migrated until seeded.
    assert area.statistics_key in coordinator.learned_state.areas
    assert coordinator.learned_state.migrated is False
    # The copy waits for the first analysis; the real file is unchanged.
    seed = path.with_name(SEED_DB_NAME)
    assert _exists(seed)
    assert _read(path) == before

    await coordinator.async_close_seed_source()
    assert not _exists(seed)
    assert _read(path) == before


async def test_a_new_install_has_nothing_to_migrate(
    coordinator: AreaOccupancyCoordinator, config_dir: Path
) -> None:
    """No old database: migrated at once, and nothing is created on disk."""
    # The shared fixture's own test database is auto-created here; a new
    # install has none.
    remove_seed_files(config_dir / ".storage" / DB_NAME)
    coordinator.learned_state = LearnedState(coordinator.hass, coordinator.entry_id)

    await coordinator._async_restore_learned_state()

    assert coordinator.learned_state.migrated is True
    assert not _exists(config_dir / ".storage" / DB_NAME)
    assert not _exists(config_dir / ".storage" / SEED_DB_NAME)
    assert isinstance(coordinator.seed_source(), RecorderSeed)


async def test_finishing_the_seed_marks_the_upgrade_done(
    coordinator: AreaOccupancyCoordinator, config_dir: Path
) -> None:
    """Once everything is seeded from the copy, the old file is done with."""
    area_name = coordinator.get_area_names()[0]
    sensor = _a_learnable_binary_sensor(coordinator.get_area(area_name))
    path = await coordinator.hass.async_add_executor_job(
        _write_old_database, coordinator, area_name, sensor
    )
    coordinator.learned_state = LearnedState(coordinator.hass, coordinator.entry_id)
    await coordinator._async_restore_learned_state()
    seed = path.with_name(SEED_DB_NAME)
    assert _exists(seed)

    with patch.object(coordinator, "statistics_seeded", return_value=False):
        await coordinator.async_finish_seeding()
    # Not all seeded: the copy goes, the next analysis copies afresh.
    assert coordinator.learned_state.migrated is False
    assert not _exists(seed)

    coordinator.seed_source()
    with patch.object(coordinator, "statistics_seeded", return_value=True):
        await coordinator.async_finish_seeding()
    assert coordinator.learned_state.migrated is True
    assert isinstance(coordinator.seed_source(), RecorderSeed)
    assert _exists(path)


async def test_a_seed_found_by_a_later_analysis_finishes_the_upgrade(
    coordinator: AreaOccupancyCoordinator, config_dir: Path
) -> None:
    """A slow recorder: that analysis reads no seed, so it has no source.

    Left unfinished, the next start would restore the old database's values.
    """
    area_name = coordinator.get_area_names()[0]
    sensor = _a_learnable_binary_sensor(coordinator.get_area(area_name))
    await coordinator.hass.async_add_executor_job(
        _write_old_database, coordinator, area_name, sensor
    )
    coordinator.learned_state = LearnedState(coordinator.hass, coordinator.entry_id)
    await coordinator._async_restore_learned_state()
    with patch.object(coordinator, "statistics_seeded", return_value=False):
        await coordinator.async_finish_seeding()
    assert coordinator._seed_source is None

    with patch.object(coordinator, "statistics_seeded", return_value=True):
        await coordinator.async_finish_seeding()
    assert coordinator.learned_state.migrated is True
    again = LearnedState(coordinator.hass, coordinator.entry_id)
    await again.async_load()
    assert again.migrated is True


async def test_an_old_database_that_could_not_be_read_is_tried_again(
    coordinator: AreaOccupancyCoordinator, config_dir: Path
) -> None:
    """Learning starts from the recorder meanwhile, but the upgrade isn't done."""
    area_name = coordinator.get_area_names()[0]
    sensor = _a_learnable_binary_sensor(coordinator.get_area(area_name))
    await coordinator.hass.async_add_executor_job(
        _write_old_database, coordinator, area_name, sensor
    )
    coordinator.learned_state = LearnedState(coordinator.hass, coordinator.entry_id)
    with patch(
        "custom_components.area_occupancy.database_seed.copy_database",
        side_effect=OSError(28, "No space left on device"),
    ):
        await coordinator._async_restore_learned_state()
    with patch.object(coordinator, "statistics_seeded", return_value=True):
        for _ in range(2):
            await coordinator.async_finish_seeding()
            assert coordinator.learned_state.migrated is False
        # The next start reads it.
        await coordinator._async_restore_learned_state()
        await coordinator.async_finish_seeding()
    assert coordinator.learned_state.migrated is True


@pytest.mark.parametrize(
    "halves",
    [(True, True), (True, False), (False, True), (False, False)],
    ids=["both", "prior only", "sensors only", "neither"],
)
async def test_the_old_database_read_late_replaces_nothing_newer(
    coordinator: AreaOccupancyCoordinator,
    config_dir: Path,
    halves: tuple[bool, bool],
) -> None:
    """An area seeded from the recorder meanwhile keeps what it has learned."""
    seeded = any(halves)
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    await coordinator.hass.async_add_executor_job(
        _write_old_database, coordinator, area_name, _a_learnable_binary_sensor(area)
    )
    coordinator.learned_state = LearnedState(coordinator.hass, coordinator.entry_id)
    with patch(
        "custom_components.area_occupancy.database_seed.copy_database",
        side_effect=OSError(28, "No space left on device"),
    ):
        await coordinator._async_restore_learned_state()
    area.prior.set_global_prior(0.125)
    coordinator._capture_learned_state()
    await coordinator.learned_state.async_save()

    # The next start.
    area.prior.clear_cache()
    coordinator.learned_state = LearnedState(coordinator.hass, coordinator.entry_id)
    await coordinator.learned_state.async_load()
    key = area.statistics_key
    for stats, half in zip(
        (coordinator.prior_statistics, coordinator.sensor_statistics),
        halves,
        strict=True,
    ):
        await stats._store.async_save(
            keyed_store_data({key: {"seeded": True}} if half else {})
        )
        await stats.async_load({area_name: key})
    await coordinator._async_restore_learned_state()

    assert area.prior.global_prior == pytest.approx(0.125 if seeded else 0.27)
    # Told apart from a home whose old history was used, migrated or not.
    with patch.object(coordinator, "statistics_seeded", return_value=True):
        await coordinator.async_finish_seeding()
    again = LearnedState(coordinator.hass, coordinator.entry_id)
    await again.async_load()
    assert (again.migrated, again.not_imported) == (True, seeded)


def _two_area_house(
    hass: HomeAssistant, ids: tuple[str, str], names: tuple[str, str]
) -> AreaOccupancyCoordinator:
    """The same two areas after a restart, by whatever names they have now."""
    registry = ar.async_get(hass)
    for area_id, name in zip(ids, names, strict=True):
        _ = registry.async_update(area_id, name=name)
    entry = MockConfigEntry(
        domain=DOMAIN,
        entry_id="two_areas",
        version=CONF_VERSION,
        data={},
        options={},
        subentries_data=[
            s.as_dict() | {"data": dict(s.data)}
            for s in make_area_subentries(
                [
                    {
                        "area_id": area_id,
                        "purpose": "social",
                        "threshold": 50.0,
                        "motion_sensors": [f"binary_sensor.pir_{n}"],
                        "appliances": [f"switch.appliance_{n}"],
                    }
                    for n, area_id in enumerate(ids)
                ],
                hass,
            ).values()
        ],
    )
    house = AreaOccupancyCoordinator(hass, entry)
    _ = house._load_areas_from_config()
    return house


@pytest.mark.parametrize("renamed", ["before", "after", "swapped", None])
async def test_a_purge_before_the_old_database_is_read_outlives_a_restart(
    hass: HomeAssistant, config_dir: Path, renamed: str | None
) -> None:
    """Nothing the old database holds of a purged area comes back (#1051)."""
    registry = ar.async_get(hass)
    ids = tuple(registry.async_create(name).id for name in ("Den", "Hall"))
    assert len(ids) == 2
    old = _two_area_house(hass, ids, ("Den", "Hall"))

    def write() -> None:
        for n, name in enumerate(("Den", "Hall")):
            _ = _write_old_database(old, name, f"switch.appliance_{n}")
        path = config_dir / ".storage" / DB_NAME
        db = AreaOccupancyDB(old, db_path=path)
        with db.get_session() as session:
            session.add_all(
                db.AreaTransitions(
                    entry_id=old.entry_id,
                    from_area=chain[0],
                    mid_area=chain[1],
                    to_area=chain[2],
                    hour_of_week=9,
                    count=4.0,
                )
                for chain in (
                    ("Den", "", "Hall"),
                    ("Hall", "", "Den"),
                    ("Hall", "Den", "Loft"),
                    ("Hall", "", "Loft"),
                )
            )
            session.commit()
        db.engine.dispose()

    await hass.async_add_executor_job(write)
    names = ("Study", "Hall") if renamed == "before" else ("Den", "Hall")
    house = _two_area_house(hass, ids, names)
    await house.learned_state.async_load()
    with patch(
        "custom_components.area_occupancy.database_seed.copy_database",
        side_effect=OSError(28, "No space left on device"),
    ):
        await house._async_restore_learned_state()
    house._stores_loaded = True
    with patch.object(house, "async_request_refresh", AsyncMock()):
        _ = await async_purge_area_data(hass, house, names[0], house.areas[names[0]])

    # Restarted, and this time the copy works.
    if renamed == "after":
        names = ("Study", "Hall")
    elif renamed == "swapped":
        # Its old name is another area's now.
        _ = registry.async_update(ids[0], name="Spare")
        _ = registry.async_update(ids[1], name="Den")
        names = ("Hall", "Den")
        _ = registry.async_update(ids[0], name="Hall")
    house = _two_area_house(hass, ids, names)
    await house.learned_state.async_load()
    await house._async_restore_learned_state()
    purged, kept = (house.areas[name] for name in names)
    assert purged.prior.global_prior is None
    sensor = purged.entities.get_entity("switch.appliance_0")
    assert sensor.likelihood_source != "database"
    if renamed != "swapped":
        assert kept.prior.global_prior == pytest.approx(0.27)
        assert house._upgrade_counts == {("Hall", ""): {9: {"Loft": 4.0}}}

    def rows() -> set[str]:
        db = source._db
        assert db is not None
        with db.get_session() as session:
            return {name for (name,) in session.query(db.Entities.area_name)}

    # The first analysis seeds from that copy, and any later one's.
    for _ in range(2):
        source = house.seed_source()
        _ = await source.async_open()
        assert await hass.async_add_executor_job(rows) == (
            set() if renamed == "swapped" else {"Hall"}
        )
        await house.async_close_seed_source()

    with patch.object(house, "statistics_seeded", return_value=True):
        await house.async_finish_seeding()
    again = LearnedState(hass, house.entry_id)
    await again.async_load()
    assert again.migrated is True
    assert again.forgotten == set()


async def test_a_purge_drops_the_old_databases_transitions_in_use(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    coordinator.learned_state.migrated = False
    coordinator._upgrade_counts = {
        ("Den", ""): {9: {"Hall": 1.0}},
        ("Hall", "Den"): {9: {"Loft": 1.0}},
        ("Hall", ""): {9: {"Den": 1.0, "Loft": 2.0}},
    }
    await coordinator.async_forget_seed_history("Den")
    assert coordinator._upgrade_counts == {("Hall", ""): {9: {"Loft": 2.0}}}


async def test_a_copy_that_still_holds_a_purged_area_is_not_used(
    coordinator: AreaOccupancyCoordinator, config_dir: Path
) -> None:
    """Deleting its rows failed: the old state isn't restored from it."""
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    sensor = _a_learnable_binary_sensor(area)
    await coordinator.hass.async_add_executor_job(
        _write_old_database, coordinator, area_name, sensor
    )
    area.prior.clear_cache()
    coordinator.learned_state = LearnedState(coordinator.hass, coordinator.entry_id)
    coordinator.learned_state.forget(area.statistics_key)
    with patch(
        "custom_components.area_occupancy.db.operations.sa.or_",
        side_effect=OSError("disk"),
    ):
        await coordinator._async_restore_learned_state()
    assert area.prior.global_prior is None
    assert coordinator._old_database_read is False


@pytest.mark.parametrize("error", [None, RuntimeError("broken")])
async def test_an_analysis_gives_up_on_the_recorder_once(
    coordinator: AreaOccupancyCoordinator, error: Exception | None
) -> None:
    """And nothing of that is left afterwards."""
    data = coordinator.hass.data
    seen: list[bool | None] = []

    async def analysis(*_args: object) -> None:
        seen.append(data.get(statistics_store._GAVE_UP))
        data[statistics_store._GAVE_UP] = True
        if error is not None:
            raise error

    async def sweep(*_args: object) -> None:
        seen.append(data.get(statistics_store._GAVE_UP))

    module = "custom_components.area_occupancy.coordinator"
    with (
        patch(f"{module}.run_full_analysis", analysis),
        patch(f"{module}.async_sweep_removed", sweep),
    ):
        await coordinator.run_analysis()
    assert seen == ([False, True] if error is None else [False])
    assert statistics_store._GAVE_UP not in data


def test_the_runtime_never_reads_a_coordinator_database() -> None:
    """Only ``db/`` and the seed may touch a database.

    The shared test fixture gives every coordinator a ``db`` for the legacy
    and seeding tests, so a stray ``coordinator.db`` in the runtime would
    pass every other test and fail in production. This catches it.
    """
    package = Path(__file__).parent.parent / "custom_components" / "area_occupancy"
    pattern = re.compile(r"\b(?:coordinator|self)\.db\b")
    offenders = [
        f"{path.relative_to(package)}:{number}"
        for path in sorted(package.rglob("*.py"))
        if "db" not in path.relative_to(package).parts[:-1]
        and path.name != "database_seed.py"
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line)
    ]
    assert offenders == []


# --- The learned-state Store ---


async def test_saved_state_round_trips(coordinator: AreaOccupancyCoordinator) -> None:
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    sensor = _a_learnable_binary_sensor(area)
    entity = area.entities.get_entity(sensor)
    entity.prob_given_true = 0.66
    entity.prob_given_false = 0.04
    entity.likelihood_source = "statistics"
    area.prior.apply_statistics(0.31, {(2, 14): 0.5}, {(2, 14): 4})
    coordinator.set_correlations(area_name, {sensor: 0.66})
    await coordinator.async_save_learned_state()

    restored = LearnedState(coordinator.hass, coordinator.entry_id)
    await restored.async_load()
    # Every field asserted below is changed first, so each restore shows.
    entity.prob_given_true = 0.1
    entity.prob_given_false = 0.3
    entity.likelihood_source = "none"
    area.prior.clear_cache()
    area.prior.source = "none"
    assert restored.restore(area)
    assert entity.prob_given_false == pytest.approx(0.04)

    assert entity.prob_given_true == pytest.approx(0.66)
    assert entity.likelihood_source == "statistics"
    assert area.prior.global_prior == pytest.approx(0.31)
    assert area.prior.source == "statistics"
    assert area.prior._cached_time_priors[(2, 14)] == pytest.approx(0.5)
    assert area.prior._cached_time_prior_points[(2, 14)] == 4
    assert restored.correlations(area.statistics_key) == {sensor: 0.66}


def test_motion_keeps_its_configured_likelihoods(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    area = coordinator.get_area(coordinator.get_area_names()[0])
    motion = next(
        e
        for e in area.entities.entities.values()
        if e.type.input_type is InputType.MOTION
    )
    configured = motion.prob_given_true
    data = entity_snapshot(motion)
    data["prob_given_true"] = 0.2
    restore_entity(motion, data)
    assert motion.prob_given_true == configured


def test_a_changed_sensor_definition_is_not_restored(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Learned for other active states: it starts fresh, as a live edit does."""
    area = coordinator.get_area(coordinator.get_area_names()[0])
    entity = area.entities.get_entity(_a_learnable_binary_sensor(area))
    entity.prob_given_true = 0.66
    data = entity_snapshot(entity)
    entity.prob_given_true = 0.2

    changed = {**data, "definition": [*data["definition"][:1], ["off"], None]}
    restore_entity(entity, changed)
    assert entity.prob_given_true == pytest.approx(0.2)

    restore_entity(entity, data)
    assert entity.prob_given_true == pytest.approx(0.66)


def test_an_upgraded_numeric_correlation_keeps_its_sample_count() -> None:
    """The old database's row carries the sample count the multiplier needs."""
    row = SimpleNamespace(
        correlation_coefficient=0.6,
        correlation_type="occupancy_positive",
        confidence=0.9,
        mean_value_when_occupied=700.0,
        mean_value_when_unoccupied=450.0,
        std_dev_when_occupied=10.0,
        std_dev_when_unoccupied=10.0,
        threshold_active=None,
        threshold_inactive=None,
        analysis_error=None,
        calculation_date=None,
        sample_count=MIN_CORRELATION_SAMPLES,
    )
    result = convert_correlation_to_dict(row)
    assert correlation_strength(False, result) == pytest.approx(0.6)


async def test_a_purge_forgets_the_live_likelihoods_too(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Reset learning: the sensors forget, and the save can't bring it back."""
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    sensor = _a_learnable_binary_sensor(area)
    entity = area.entities.get_entity(sensor)
    default = entity.prob_given_true
    entity.prob_given_true = 0.93
    entity.likelihood_source = "statistics"
    coordinator.set_correlations(area_name, {sensor: 0.93})

    with patch.object(coordinator, "async_request_refresh", AsyncMock()):
        await async_purge_area_data(coordinator.hass, coordinator, area_name, area)

    fresh = area.entities.get_entity(sensor)
    assert fresh.prob_given_true == pytest.approx(default)
    assert fresh.likelihood_source == "none"
    assert coordinator.get_cached_correlations(area_name) == {}
    saved = coordinator.learned_state.areas[area.statistics_key]
    assert saved["entities"][sensor]["prob_given_true"] == pytest.approx(default)


def test_an_open_ended_active_range_round_trips(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    area = coordinator.get_area(coordinator.get_area_names()[0])
    entity = next(iter(area.entities.entities.values()))
    entity.learned_active_range = (420.0, float("inf"))
    data = entity_snapshot(entity)
    assert data["active_range"] == [420.0, None]
    entity.learned_active_range = None
    restore_entity(entity, data)
    assert entity.learned_active_range == (420.0, float("inf"))


@pytest.mark.parametrize(
    ("is_binary", "result", "expected"),
    [
        (True, {"prob_given_true": 0.7}, 0.7),
        (True, {"prob_given_true": None}, None),
        (True, {"prob_given_true": 0.0}, None),
        (
            False,
            {"correlation_coefficient": 0.5, "sample_count": MIN_CORRELATION_SAMPLES},
            0.5,
        ),
        (
            False,
            {
                "correlation_coefficient": 0.5,
                "sample_count": MIN_CORRELATION_SAMPLES - 1,
            },
            None,
        ),
        (False, {"correlation_coefficient": -0.4, "sample_count": 500}, None),
        (False, {"sample_count": 500, "analysis_error": "too_few_samples"}, None),
    ],
)
def test_correlation_strength_follows_the_databases_rule(
    is_binary: bool, result: dict[str, Any], expected: float | None
) -> None:
    """``db.correlation.get_entity_correlations``' rule, from a result."""
    strength = correlation_strength(is_binary, result)
    if expected is None:
        assert strength is None
    else:
        assert strength == pytest.approx(expected)


# --- Zones ---


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_zone_statistics_equal_the_old_zone_prior(seed: int) -> None:
    """The zone's hours give the old union/intersection prior exactly."""
    rng = random.Random(seed)
    start = utc(2026, 11, 1)
    now = utc(2026, 11, 20, 13, 20)

    def spans(count: int, longest: int) -> list[tuple[datetime, datetime]]:
        out = []
        for _ in range(count):
            s = start + timedelta(seconds=rng.uniform(0, (now - start).total_seconds()))
            out.append((s, min(now, s + timedelta(minutes=rng.uniform(5, longest)))))
        return sorted(out)

    occupied = [spans(80, 120), spans(60, 90)]
    observed = [spans(40, 900), spans(40, 900)]
    away = spans(3, 600)

    old = compute_zone_priors(
        occupied, start, now, member_observed=observed, excluded=away
    )
    hours, current = zone_hours(occupied, observed, away, start, now)
    new = priors_from_hours(hours, start, now, current)

    assert old is not None
    assert new.global_prior == pytest.approx(old.global_prior, abs=1e-12)
    assert new.time_priors.keys() == old.time_priors.keys()
    for key, value in old.time_priors.items():
        assert new.time_priors[key] == pytest.approx(value, abs=1e-12), key
    assert new.data_points == old.data_points


def test_a_room_with_a_zone_like_id_never_shares_its_series() -> None:
    """A room named "Zone All Areas" has the id ``zone_all_areas``."""
    assert zone_statistics_key("all_areas", {"kitchen"}) == "zone_all_areas"
    stepped = zone_statistics_key("all_areas", {"zone_all_areas"})
    assert stepped.startswith("zone_all_areas_z")
    assert object_id(stepped, "occupied_time") != object_id(
        "zone_all_areas", "occupied_time"
    )


def test_two_zones_never_share_a_series() -> None:
    """Floor ``upper`` stepping aside can't land on floor ``upper_zone`` (#917, #961).

    Compared as the recorder's statistic ids, which collapse ``__``.
    """
    areas = {"zone_floor_upper"}
    zones = ["all_areas", "floor_upper", "floor_upper_zone"]
    keys = zone_statistics_keys(zones, areas)
    ids = {object_id(key, "occupied_time") for key in keys.values()}
    ids |= {object_id(area, "occupied_time") for area in areas}
    assert len(ids) == len(keys) + len(areas)
    assert keys["floor_upper_zone"] == "zone_floor_upper_zone"


def test_a_zones_key_doesnt_move_when_another_zone_comes_or_goes() -> None:
    """A floor gaining or losing members never takes another's series (#917)."""
    areas = {"zone_floor_upper"}
    alone = zone_statistics_keys(["floor_upper"], areas)
    together = zone_statistics_keys(["floor_upper", "floor_upper_zone"], areas)
    assert alone["floor_upper"] == together["floor_upper"]


# --- The seed's hand-over ---


def test_ticks_counted_while_the_seed_loads_are_kept() -> None:
    """Live time after the seed's cut-off is added to the seed's, once."""
    hour = utc(2026, 11, 20, 10)
    acc = HourAccumulator()
    acc.observe(
        hour + timedelta(minutes=5), occupied=True, observed=True, max_gap_seconds=900
    )
    acc.observe(
        hour + timedelta(minutes=10), occupied=True, observed=True, max_gap_seconds=900
    )
    before = acc.snapshot()  # 300 s live before the cut-off, which the seed covers
    acc.observe(
        hour + timedelta(minutes=12), occupied=True, observed=True, max_gap_seconds=900
    )
    seed = HourTotals(600.0, 600.0, 600.0, 600.0)

    assert acc.hand_over(hour, seed, before, {}) == {}
    # The seed's 600 s plus the 120 s counted after the cut-off.
    assert acc.current.observed == pytest.approx(720.0)
    assert acc.current.occupied == pytest.approx(720.0)


def test_an_hour_that_ends_while_the_seed_loads_is_written_whole() -> None:
    hour = utc(2026, 11, 20, 10)
    acc = HourAccumulator()
    acc.observe(
        hour + timedelta(minutes=58), occupied=True, observed=True, max_gap_seconds=900
    )
    before = acc.snapshot()
    rolled = acc.observe(
        hour + timedelta(minutes=61), occupied=True, observed=True, max_gap_seconds=900
    )
    seed = HourTotals(1800.0, 3480.0, 1800.0, 1800.0)

    done = acc.hand_over(hour, seed, before, rolled)
    # The two minutes to 11:00 counted live join the seed's 10:00 hour.
    assert done[hour].observed == pytest.approx(3600.0)
    assert acc.hour == hour + timedelta(hours=1)
    assert acc.current.observed == pytest.approx(60.0)


def test_a_window_start_inside_a_quarter_hour_zone_half_hour() -> None:
    """Kathmandu (+5:45), window from 00:15 UTC: all of 00:15-00:30 is 06:00 local."""
    previous = dt_util.get_default_time_zone()
    dt_util.set_default_time_zone(ZoneInfo("Asia/Kathmandu"))
    try:
        start = utc(2026, 11, 2, 0, 15)
        bucket = utc(2026, 11, 2)
        hours = {bucket: HourTotals(1800.0, 1800.0, 1800.0, 1800.0)}
        result = priors_from_hours(hours, start, utc(2026, 11, 2, 3))
        local = bucket.astimezone(ZoneInfo("Asia/Kathmandu"))
        day = local.weekday()
        # 05:45-06:00 local lies before the window: no time, no week.
        assert result.data_points.get((day, 5), 0) == 0
        assert result.data_points[(day, 6)] == 1
        # Fully occupied: at the slots' upper clamp.
        assert result.time_priors[(day, 6)] > 0.5
    finally:
        dt_util.set_default_time_zone(previous)


# --- The prior's slots ---


def test_a_fully_occupied_area_clamps_to_the_maximum() -> None:
    start = utc(2026, 11, 2)
    hours = {
        start + timedelta(hours=h): HourTotals(3600.0, 3600.0, 1800.0, 1800.0)
        for h in range(30)
    }
    result = priors_from_hours(hours, start, start + timedelta(hours=31))
    assert result.global_prior == MAX_PRIOR


def test_quarter_hour_zones_share_each_half_hour_between_two_slots() -> None:
    """Nepal (+5:45): each UTC half-hour is half in one local hour, half in the next.

    UTC 00:00-00:30 is 05:45-06:15 local: 15 minutes in hour 5, 15 in 6.
    """
    previous = dt_util.get_default_time_zone()
    dt_util.set_default_time_zone(ZoneInfo("Asia/Kathmandu"))
    try:
        start = utc(2026, 11, 2)
        # Occupied only in the first half of UTC 00:00 on each of 30 days.
        hours = {
            start + timedelta(days=d, hours=h): (
                HourTotals(1800.0, 3600.0, 1800.0, 1800.0)
                if h == 0
                else HourTotals(0.0, 3600.0, 0.0, 1800.0)
            )
            for d in range(2)
            for h in range(24)
        }
        result = priors_from_hours(hours, start, start + timedelta(days=2))
        # The second day: local 05:00 and 06:00 are both fully observed
        # (the first day's 05:00 starts at 05:45, when the window opens).
        tuesday = (start + timedelta(days=1)).astimezone(ZoneInfo("Asia/Kathmandu"))
        day = tuesday.weekday()
        # 900 s occupied of 3600 s observed in each of local 05:00 and 06:00.
        assert result.time_priors[(day, 5)] == pytest.approx(0.25)
        assert result.time_priors[(day, 6)] == pytest.approx(0.25)
    finally:
        dt_util.set_default_time_zone(previous)


# --- Following an entity id change ---


async def test_a_renamed_sensor_keeps_what_it_learned(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """HA regenerated the id: AOD follows, config included (#721)."""
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    old = _a_learnable_binary_sensor(area)
    new = f"{old}_renamed"
    entity = area.entities.get_entity(old)
    entity.prob_given_true = 0.71
    coordinator.set_correlations(area_name, {old: 0.71})

    with (
        patch.object(
            coordinator.sensor_statistics, "async_rename_entity", AsyncMock()
        ) as moved,
        patch.object(coordinator, "_rewrite_config_entity_id") as rewrite,
        patch.object(coordinator, "async_save_stores", AsyncMock()),
    ):
        await coordinator.async_rename_source_entity(old, new)

    assert new in area.entities.entities
    assert old not in area.entities.entities
    assert area.entities.get_entity(new).prob_given_true == pytest.approx(0.71)
    assert area.entities.get_entity(new).entity_id == new
    assert coordinator.get_cached_correlations(area_name) == {new: 0.71}
    moved.assert_awaited_once_with(area_name, area.statistics_key, old, new)
    rewrite.assert_called_once_with(old, new)


async def test_learned_state_saved_under_the_old_id_is_found_for_the_new_one(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """A restart between the config and the Store saves loses nothing.

    The Store still has the old id, the config the new one: the registry
    entry, whose id survives renames, joins them up.
    """
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    old = _a_learnable_binary_sensor(area)
    domain, object_id = old.split(".", 1)
    registry = er.async_get(coordinator.hass)
    registry.async_get_or_create(
        domain, "test", f"uid-{object_id}", suggested_object_id=object_id
    )
    entity = area.entities.get_entity(old)
    entity.prob_given_true = 0.77
    coordinator.learned_state.capture(area, {})

    new = f"{old}_renamed"
    registry.async_update_entity(old, new_entity_id=new)
    assert area.entities.rename_entity(old, new)
    renamed = area.entities.get_entity(new)
    renamed.prob_given_true = 0.1

    assert coordinator.learned_state.restore(area)
    assert renamed.prob_given_true == pytest.approx(0.77)


async def test_a_failed_catch_up_starts_the_next_seed_from_a_fresh_copy(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """A part-done catch-up could leave a gap a retry wouldn't fill."""
    source = SeedSource(coordinator)
    db = await source.async_open()
    with (
        patch.object(db, "sync_states", AsyncMock(side_effect=RuntimeError("boom"))),
        pytest.raises(RuntimeError),
    ):
        await source.async_database()
    assert not source.opened
    assert not _exists(source.path)


def test_the_config_is_rewritten_with_the_new_id(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Every exact mention of the old id in the entry and subentries."""
    entry = coordinator.config_entry
    subentry = next(iter(entry.subentries.values()))
    old = next(iter(coordinator._config_entity_ids()))
    with (
        patch.object(
            coordinator.hass.config_entries, "async_update_subentry"
        ) as update_subentry,
        patch.object(coordinator.hass.config_entries, "async_update_entry"),
    ):
        coordinator._rewrite_config_entity_id(old, "sensor.brand_new_id")

    rewritten = [
        call.kwargs["data"]
        for call in update_subentry.call_args_list
        if call.args[1] is subentry
    ]
    assert rewritten
    flat = str(rewritten[0])
    assert old not in flat.replace("sensor.brand_new_id", "")
    assert "sensor.brand_new_id" in flat
