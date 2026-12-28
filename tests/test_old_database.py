"""Homes that still have the old SQLite file, which nothing reads now (#721)."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.components.recorder.common import async_wait_recording_done
from sqlalchemy.exc import OperationalError

from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_MOTION_SENSORS,
    CONF_THRESHOLD,
    CONF_VERSION,
    DB_NAME,
    DOMAIN,
    SEED_DB_NAME,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.learning.analysis_schedule import AnalysisSchedule
from custom_components.area_occupancy.learning.area_statistics import (
    async_apply_sensor_statistics,
    halves_seeded,
)
from custom_components.area_occupancy.learning.occupancy_statistics import HourTotals
from custom_components.area_occupancy.learning.old_database import (
    delete_files,
    old_database_files,
    seed_copy_files,
)
from custom_components.area_occupancy.learning.prior_statistics import keyed_store_data
from custom_components.area_occupancy.learning.statistics_store import (
    prior_series,
    prior_values,
    write_series,
)
from homeassistant.components.recorder import Recorder
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar

from .times import utc

MESSAGE = "This version can't read what Area Occupancy Detection learned"

# The recorder must be set up before ``hass``; these conftest fixtures are
# autouse and request ``hass`` first, so they're replaced here.


@pytest.fixture
def coordinator() -> None:
    """The integration builds it."""


@pytest.fixture
def mock_realistic_config_entry() -> None:
    """Each test builds its own entry."""


@pytest.fixture
def ensure_config_entries_have_state() -> None:
    """Real entries only."""


@pytest.fixture
def mock_frame_helper() -> None:
    """Real ``hass`` sets it up."""


@pytest.fixture
def mock_track_point_in_time_globally() -> None:
    """Real timers."""


@pytest.fixture
def mock_data_update_coordinator_debouncer() -> None:
    """The real debouncer."""


@pytest.fixture(autouse=True)
def quiet(recorder_mock: Recorder, enable_custom_integrations: None) -> Iterator[None]:
    """The first analysis runs only when a test asks for it."""
    with patch.object(AnalysisSchedule, "run", new=AsyncMock()):
        yield


def _home(hass: HomeAssistant) -> tuple[str, MockConfigEntry]:
    area_id = ar.async_get(hass).async_create("Office").id
    hass.states.async_set("binary_sensor.office_motion", "off")
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=CONF_VERSION,
        data={},
        subentries_data=[
            {
                "data": {
                    CONF_AREA_ID: area_id,
                    CONF_MOTION_SENSORS: ["binary_sensor.office_motion"],
                    CONF_THRESHOLD: 62.0,
                },
                "subentry_type": SUBENTRY_TYPE_AREA,
                "title": "Office",
                "unique_id": area_id,
            }
        ],
    )
    entry.add_to_hass(hass)
    return area_id, entry


def _write(files: list[Path]) -> None:
    files[0].parent.mkdir(exist_ok=True)
    for file in files:
        file.write_bytes(file.name.encode())


def _contents(files: list[Path]) -> dict[str, bytes]:
    return {file.name: file.read_bytes() for file in files if file.exists()}


async def _start(hass: HomeAssistant, entry: MockConfigEntry) -> Any:
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry.runtime_data


async def _restart(hass: HomeAssistant, entry: MockConfigEntry) -> Any:
    assert await hass.config_entries.async_unload(entry.entry_id)
    return await _start(hass, entry)


def _put(
    hass_storage: dict[str, Any], entry: MockConfigEntry, kind: str, data: Any
) -> str:
    key = f"{DOMAIN}.{kind}.{entry.entry_id}"
    hass_storage[key] = {"version": 1, "key": key, "data": data}
    return key


def test_every_file_is_known(hass: HomeAssistant) -> None:
    suffixes = ("", "-wal", "-shm", "-journal", ".backup")
    assert [f.name for f in old_database_files(hass)] == [
        f"{DB_NAME}{s}" for s in suffixes
    ]
    assert [f.name for f in seed_copy_files(hass)] == [
        f"{SEED_DB_NAME}{s}" for s in suffixes
    ]


async def test_a_home_that_skipped_2026_12_is_told_once(
    hass: HomeAssistant, hass_storage: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    """It keeps its settings and its file; learning waits for the recorder."""
    area_id, entry = _home(hass)
    files = old_database_files(hass)
    _write(files)
    # What 2026.11 kept in a Store.
    _put(hass_storage, entry, "transition_shadow", {"counts": {}, "seeded": False})
    before = _contents(files)

    house = await _start(hass, entry)
    assert caplog.text.count(MESSAGE) == 1
    assert str(files[0]) in caplog.text
    assert house.areas["Office"].config.threshold == pytest.approx(0.62)
    assert house.areas["Office"].prior.global_prior is None
    saved = hass_storage[f"{DOMAIN}.learned_state.{entry.entry_id}"]["data"]
    assert set(saved["areas"]) == {area_id}

    # Nothing learned yet, and still it isn't said again.
    caplog.clear()
    await _restart(hass, entry)
    assert MESSAGE not in caplog.text
    assert _contents(files) == before


async def test_a_failed_start_doesnt_use_the_message_up(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    _, entry = _home(hass)
    _write(old_database_files(hass)[:1])
    house = AreaOccupancyCoordinator(hass, entry)
    with (
        patch.object(
            house, "_async_restore_learned_state", side_effect=RuntimeError("broken")
        ),
        pytest.raises(Exception, match="broken"),
    ):
        await house.setup()
    await house.async_shutdown()
    assert MESSAGE not in caplog.text

    await _start(hass, entry)
    assert caplog.text.count(MESSAGE) == 1


async def test_a_new_install_is_told_nothing(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    _, entry = _home(hass)
    await _start(hass, entry)
    assert MESSAGE not in caplog.text
    assert not [f for f in old_database_files(hass) if f.exists()]


@pytest.mark.parametrize("migrated", [True, False], ids=["finished", "unfinished"])
async def test_a_home_on_2026_12_starts_with_what_it_learned(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
    migrated: bool,
) -> None:
    """Restored from the Stores, not the file; what's missing is seeded."""
    area_id, entry = _home(hass)
    files = old_database_files(hass)
    _write(files)
    before = _contents(files)
    learned = {
        "name": "Office",
        "created_at": "2026-01-02T03:04:05+00:00",
        "prior": {
            "global_prior": 0.27,
            "calculated_at": "2026-12-20T10:00:00+00:00",
            "source": "database",
            "time_priors": [[1, 9, 0.44, 3]],
        },
        "correlations": {"binary_sensor.office_door": 0.6},
    }
    key = _put(
        hass_storage,
        entry,
        "learned_state",
        {"migrated": migrated, "areas": {area_id: learned}},
    )
    # The prior was seeded before the upgrade stopped; the sensors weren't.
    _put(
        hass_storage,
        entry,
        "prior_statistics",
        keyed_store_data({area_id: {"seeded": True}}),
    )

    house = await _start(hass, entry)

    prior = house.areas["Office"].prior
    assert prior.global_prior == pytest.approx(0.27)
    assert prior.learned_slots()[0][(1, 9)] == pytest.approx(0.44)
    assert house.get_cached_correlations("Office") == {"binary_sensor.office_door": 0.6}
    assert house.learned_state.created_at(area_id).year == 2026
    assert halves_seeded(house, "Office") == (True, False)
    assert MESSAGE not in caplog.text
    # Going back to 2026.12 must not import the old file over this.
    saved = hass_storage[key]["data"]
    assert saved["migrated"] is True
    assert saved["areas"][area_id]["prior"]["global_prior"] == pytest.approx(0.27)
    assert _contents(files) == before

    await async_apply_sensor_statistics(house)
    assert halves_seeded(house, "Office") == (True, True)


@pytest.mark.parametrize("store", ["prior_statistics", "sensor_statistics"])
async def test_a_seeded_half_is_enough_to_have_learned(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
    store: str,
) -> None:
    """The learned state is gone, but an area's own counting isn't."""
    area_id, entry = _home(hass)
    _write(old_database_files(hass)[:1])
    _put(hass_storage, entry, store, keyed_store_data({area_id: {"seeded": True}}))
    await _start(hass, entry)
    assert MESSAGE not in caplog.text


async def test_a_home_that_kept_only_its_statistics_isnt_told_it_lost_them(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    """Its next analysis learns from them, so learning doesn't start again."""
    area_id, entry = _home(hass)
    _write(old_database_files(hass)[:1])
    _ = write_series(
        hass,
        prior_series(area_id, "Office"),
        {utc(2026, 12, 1): prior_values(HourTotals(60.0, 3600.0, 0.0, 1800.0))},
        {},
    )
    await async_wait_recording_done(hass)
    await _start(hass, entry)
    assert MESSAGE not in caplog.text


async def test_unreadable_statistics_dont_stop_the_start(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    _, entry = _home(hass)
    _write(old_database_files(hass)[:1])
    with patch(
        "custom_components.area_occupancy.learning.removal.get_metadata",
        side_effect=OperationalError("select", {}, Exception("locked")),
    ):
        await _start(hass, entry)
    assert MESSAGE not in caplog.text


def test_a_file_that_cant_be_deleted_doesnt_keep_the_rest(tmp_path: Path) -> None:
    files = [tmp_path / name for name in ("a.db", "a.db-wal", "a.db-shm")]
    files[0].mkdir()  # can't be unlinked
    files[2].touch()
    deleted, errors = delete_files(files)
    assert deleted == [files[2]]
    assert not files[2].exists()
    assert [error.filename for error in errors] == [str(files[0])]


async def test_a_leftover_seed_copy_goes_at_every_start(hass: HomeAssistant) -> None:
    _, entry = _home(hass)
    real, copies = old_database_files(hass), seed_copy_files(hass)
    _write(real)
    for start in (_start, _restart):
        _write(copies)
        await start(hass, entry)
        assert _contents(copies) == {}
        assert len(_contents(real)) == len(real)


async def test_a_copy_that_cant_be_deleted_doesnt_stop_setup(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    _, entry = _home(hass)
    _write(seed_copy_files(hass)[:1])
    with patch.object(Path, "unlink", side_effect=PermissionError("read-only")):
        await _start(hass, entry)
    assert "Could not delete a leftover seed database: read-only" in caplog.text
