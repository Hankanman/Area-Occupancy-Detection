"""A home set up for real, for the tests that drive the settings flows (#1157).

A test module imports the fixtures it needs from here. Those named after a
``conftest`` fixture replace it, so that nothing is built by hand.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import (
    CONF_ADJACENT_AREAS,
    CONF_AREA_ID,
    CONF_DECAY_HALF_LIFE,
    CONF_MOTION_SENSORS,
    CONF_OPTION_PREFIX_AREA,
    CONF_PURPOSE,
    CONF_VERSION,
    DOMAIN,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from homeassistant.components.recorder import Recorder
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import area_registry as ar, entity_registry as er

ROOMS = ("office", "kitchen", "lounge")

# The sensor page with every section left as it is.
EVERY_GROUP: dict[str, Any] = {
    "windows_and_doors": {},
    "media": {},
    "appliances": {},
    "environmental": {},
    "power": {},
    "wifi_clients": {},
    "custom": {},
}


# The recorder must be set up before ``hass``; these ``conftest`` fixtures are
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


@pytest.fixture
def home(
    recorder_mock: Recorder, enable_custom_integrations: None, hass: HomeAssistant
) -> Iterator[HomeAssistant]:
    """Three rooms with a motion sensor each, and the recorder's analysis off."""
    for room in ROOMS:
        ar.async_get(hass).async_create(room.title())
        add_entity(hass, f"binary_sensor.{room}_motion", "off", "motion")
    with patch.object(AreaOccupancyCoordinator, "run_analysis", new=AsyncMock()):
        yield hass


def add_entity(
    hass: HomeAssistant, entity_id: str, state: str, device_class: str | None = None
) -> None:
    """Register an entity and give it a state, so the pickers offer it."""
    domain, object_id = entity_id.split(".")
    er.async_get(hass).async_get_or_create(
        domain,
        "test",
        object_id,
        suggested_object_id=object_id,
        original_device_class=device_class,
    )
    attributes = {"device_class": device_class} if device_class else {}
    hass.states.async_set(entity_id, state, attributes)


def area(room: str, **values: Any) -> dict[str, Any]:
    """The stored data of an area with one motion sensor."""
    return {
        CONF_AREA_ID: room,
        CONF_PURPOSE: "social",
        CONF_MOTION_SENSORS: [f"binary_sensor.{room}_motion"],
        CONF_ADJACENT_AREAS: [],
        CONF_DECAY_HALF_LIFE: 0,
        **values,
    }


async def set_up(
    hass: HomeAssistant, *areas: dict[str, Any], options: dict[str, Any] | None = None
) -> MockConfigEntry:
    """Add an entry with these areas and set the integration up."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        unique_id=DOMAIN,
        version=CONF_VERSION,
        options=options or {},
        subentries_data=[
            {
                "data": data,
                "subentry_type": SUBENTRY_TYPE_AREA,
                "title": str(data.get(CONF_AREA_ID, "broken")).title(),
                "unique_id": data.get(CONF_AREA_ID, "broken"),
            }
            for data in areas
        ],
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


def stored(entry: MockConfigEntry) -> dict[str, dict[str, Any]]:
    """Every area subentry's data, by the subentry's unique id."""
    return {
        str(subentry.unique_id): dict(subentry.data)
        for subentry in entry.subentries.values()
    }


def subentry_id(entry: MockConfigEntry, room: str) -> str:
    """The id of a room's subentry."""
    return next(key for key, item in entry.subentries.items() if item.unique_id == room)


async def start_options(hass: HomeAssistant, entry: MockConfigEntry) -> Any:
    """Open the options dialog."""
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["type"] is FlowResultType.MENU
    return result


async def submit(hass: HomeAssistant, result: Any, data: dict[str, Any]) -> Any:
    """Submit a form of the options flow, and let any reload finish."""
    result = await hass.config_entries.options.async_configure(result["flow_id"], data)
    await hass.async_block_till_done()
    return result


async def pick(hass: HomeAssistant, result: Any, step: str) -> Any:
    """Choose a menu option of the options flow."""
    return await submit(hass, result, {"next_step_id": step})


async def open_area(hass: HomeAssistant, entry: MockConfigEntry, room: str) -> Any:
    """Go from the options dialog to one area's menu."""
    result = await pick(hass, await start_options(hass, entry), "manage_areas")
    result = await submit(
        hass, result, {"selected_option": f"{CONF_OPTION_PREFIX_AREA}{room}"}
    )
    assert result["step_id"] == "area_action"
    return result


async def start_area_flow(
    hass: HomeAssistant, entry: MockConfigEntry, room: str | None = None
) -> Any:
    """Press "Add an area", or "Reconfigure" on a room."""
    context: dict[str, Any] = {"source": "user"}
    if room is not None:
        context = {"source": "reconfigure", "subentry_id": subentry_id(entry, room)}
    return await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TYPE_AREA), context=context
    )


async def area_submit(hass: HomeAssistant, result: Any, data: dict[str, Any]) -> Any:
    """Submit a form of an area's own flow, and let any reload finish."""
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], data
    )
    await hass.async_block_till_done()
    return result


async def area_pick(hass: HomeAssistant, result: Any, step: str) -> Any:
    """Choose a menu option of an area's own flow."""
    return await area_submit(hass, result, {"next_step_id": step})


def suggested(result: Any) -> dict[str, Any]:
    """What a form is filled in with, its sections flattened."""
    values: dict[str, Any] = {}
    schemas = [result["data_schema"].schema]
    while schemas:
        for marker, validator in schemas.pop().items():
            inner = getattr(validator, "schema", None)
            if inner is not None and hasattr(inner, "schema"):
                schemas.append(inner.schema)
            elif marker.description and "suggested_value" in marker.description:
                values[str(marker)] = marker.description["suggested_value"]
    return values
