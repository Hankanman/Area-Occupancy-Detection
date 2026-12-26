"""Finding the running coordinator, through a real set-up and unload (#1157)."""

from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_MOTION_SENSORS,
    CONF_VERSION,
    DOMAIN,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.utils import loaded_coordinator
from homeassistant.components.recorder import Recorder
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import area_registry as ar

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
    with patch.object(AreaOccupancyCoordinator, "run_analysis", new=AsyncMock()):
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
