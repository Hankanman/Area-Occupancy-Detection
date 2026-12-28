"""Set-up, unload and their failures, through a real entry (#1157)."""

from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_AREAS,
    CONF_MOTION_SENSORS,
    CONF_VERSION,
    DOMAIN,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.learning.analysis_schedule import AnalysisSchedule
from custom_components.area_occupancy.panel.page import PANEL_URL_PATH
from custom_components.area_occupancy.utils import loaded_coordinator
from homeassistant.components import frontend
from homeassistant.components.recorder import Recorder
from homeassistant.config_entries import ConfigEntryDisabler, ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import area_registry as ar, device_registry as dr
from homeassistant.helpers.update_coordinator import UpdateFailed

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


async def test_the_coordinator_is_found_only_while_the_entry_is_loaded(
    hass: HomeAssistant,
) -> None:
    """From set-up until unload, and a new one after a reload."""
    ar.async_get(hass).async_create("Office")
    hass.states.async_set("binary_sensor.office_motion", "off")
    entry = MockConfigEntry(
        domain=DOMAIN,
        version=CONF_VERSION,
        subentries_data=[
            {
                "data": {
                    CONF_AREA_ID: "office",
                    CONF_MOTION_SENSORS: ["binary_sensor.office_motion"],
                },
                "subentry_type": SUBENTRY_TYPE_AREA,
                "title": "Office",
                "unique_id": "office",
            }
        ],
    )
    entry.add_to_hass(hass)
    assert loaded_coordinator(hass) is None

    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    first = loaded_coordinator(hass)
    assert first is entry.runtime_data
    assert list(first.areas) == ["Office"]

    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    second = loaded_coordinator(hass)
    assert second is entry.runtime_data
    assert second is not first
    assert first.stop_requested

    assert await hass.config_entries.async_unload(entry.entry_id)
    assert second.stop_requested
    assert loaded_coordinator(hass) is None
    # The actions stay, and say why they can't run.
    with pytest.raises(ServiceValidationError, match="isn't loaded"):
        await hass.services.async_call(
            DOMAIN, "export_config", blocking=True, return_response=True
        )


def _entry(hass: HomeAssistant, *names: str) -> MockConfigEntry:
    """An added entry with one motion-sensed area for each name."""
    areas = []
    for name in names:
        area_id = ar.async_get(hass).async_create(name).id
        hass.states.async_set(f"binary_sensor.{area_id}_motion", "off")
        areas.append(
            {
                "data": {
                    CONF_AREA_ID: area_id,
                    CONF_MOTION_SENSORS: [f"binary_sensor.{area_id}_motion"],
                },
                "subentry_type": SUBENTRY_TYPE_AREA,
                "title": name,
                "unique_id": area_id,
            }
        )
    entry = MockConfigEntry(domain=DOMAIN, version=CONF_VERSION, subentries_data=areas)
    entry.add_to_hass(hass)
    return entry


async def test_a_failed_first_refresh_is_tried_again_later(
    hass: HomeAssistant,
) -> None:
    """Home Assistant retries, and nothing is left running meanwhile."""
    entry = _entry(hass, "Office")

    with patch.object(
        AreaOccupancyCoordinator,
        "_async_update_data",
        side_effect=UpdateFailed("no readings"),
    ):
        assert not await hass.config_entries.async_setup(entry.entry_id)

    assert entry.state is ConfigEntryState.SETUP_RETRY
    assert loaded_coordinator(hass) is None
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_disabling_the_entry_takes_the_page_out_of_the_sidebar(
    hass: HomeAssistant,
) -> None:
    """A reload keeps the page; disabling removes it."""
    entry = _entry(hass, "Office")
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    panels = hass.data[frontend.DATA_PANELS]
    assert PANEL_URL_PATH in panels

    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert PANEL_URL_PATH in panels

    assert await hass.config_entries.async_set_disabled_by(
        entry.entry_id, ConfigEntryDisabler.USER
    )
    await hass.async_block_till_done()
    assert PANEL_URL_PATH not in panels


async def test_moving_an_area_elsewhere_removes_its_old_device(
    hass: HomeAssistant,
) -> None:
    """Home Assistant keeps the subentry's device, so AOD removes it."""
    entry = _entry(hass, "Office", "Study")
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    devices = dr.async_get(hass)

    def names() -> set[str | None]:
        return {
            device.name
            for device in dr.async_entries_for_config_entry(devices, entry.entry_id)
        }

    assert {"Office", "Study"} <= names()
    study = next(s for s in entry.subentries.values() if s.title == "Study")
    den = ar.async_get(hass).async_create("Den").id
    hass.config_entries.async_update_subentry(
        entry, study, data={**study.data, CONF_AREA_ID: den}
    )
    await hass.async_block_till_done()

    assert {"Office", "Den"} <= names()
    assert "Study" not in names()
    assert sorted(loaded_coordinator(hass).areas) == ["Den", "Office"]
    assert await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize("version", [12, 15, 16, 17, 18, 19, 20])
async def test_home_assistant_migrates_an_old_entry_before_setting_it_up(
    hass: HomeAssistant, version: int
) -> None:
    """Set-up has no migration of its own: Home Assistant runs it first."""
    ar.async_get(hass).async_create("Office")
    hass.states.async_set("binary_sensor.office_motion", "off")
    area = {
        CONF_AREA_ID: "office",
        CONF_MOTION_SENSORS: ["binary_sensor.office_motion"],
    }
    # One entry per area before v13, a list of areas up to v18, subentries since.
    if version < 13:
        stored: dict = {"data": area}
    elif version < 19:
        stored = {"data": {CONF_AREAS: [area]}}
    else:
        stored = {
            "subentries_data": [
                {
                    "data": area,
                    "subentry_type": SUBENTRY_TYPE_AREA,
                    "title": "Office",
                    "unique_id": "office",
                }
            ]
        }
    entry = MockConfigEntry(domain=DOMAIN, version=version, **stored)
    entry.add_to_hass(hass)

    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.LOADED
    assert entry.version == CONF_VERSION
    assert list(entry.runtime_data.areas) == ["Office"]


async def test_a_failed_migration_stops_before_set_up(hass: HomeAssistant) -> None:
    """The entry keeps its version, so the migration runs again next time."""
    entry = MockConfigEntry(domain=DOMAIN, version=CONF_VERSION - 1)
    entry.add_to_hass(hass)

    with patch(
        "custom_components.area_occupancy.async_migrate_entry",
        new=AsyncMock(return_value=False),
    ):
        assert not await hass.config_entries.async_setup(entry.entry_id)

    assert entry.state is ConfigEntryState.MIGRATION_ERROR
    assert entry.version == CONF_VERSION - 1
    assert loaded_coordinator(hass) is None
