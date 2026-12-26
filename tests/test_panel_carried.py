"""The ticked carried devices the floor plan command sends (#1076)."""

from pathlib import Path
from types import MappingProxyType
from typing import Any

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.integrations.external_plan import NEXTFLOOR
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr

from .test_data_bermuda import add_device
from .test_panel_external_plan import _write, nextfloor_store, send, set_up, storage  # noqa: F401 (pytest fixtures)


def _options(coordinator: AreaOccupancyCoordinator, **options: Any) -> None:
    coordinator.config_entry.options = MappingProxyType(options)


async def test_nothing_is_sent_without_a_tick_or_bermuda(
    send: Any,  # noqa: F811
    coordinator: AreaOccupancyCoordinator,
    hass: HomeAssistant,
) -> None:
    _options(coordinator)
    assert "carried" not in (await send())["result"]
    # Ticked, then Bermuda removed: the page is as it was.
    _options(coordinator, carried_devices=["gone"])
    assert "carried" not in (await send())["result"]
    _ = add_device(hass, "aa", "Sam's watch")
    _options(coordinator, carried_devices=[])
    assert "carried" not in (await send())["result"]


async def test_only_ticked_devices_with_what_finds_them(
    send: Any,  # noqa: F811
    coordinator: AreaOccupancyCoordinator,
    hass: HomeAssistant,
) -> None:
    watch, sensor, tracker = add_device(hass, "aa", "Sam's watch")
    off, _, _ = add_device(hass, "bb", "Tag", sensor_disabled=True)
    _ = add_device(hass, "cc", "Unticked")
    old = dr.async_get(hass).async_get_or_create(
        config_entry_id=watch.primary_config_entry or "",
        identifiers={("bermuda", "old")},
        name="Old phone",
    )
    hass.states.async_set("person.sam", "home", {"device_trackers": [tracker]})
    _options(coordinator, carried_devices=[watch.id, off.id, old.id])

    # No area and no status: the page reads those from the sensor's state.
    assert (await send())["result"]["carried"] == [
        {"device_id": old.id, "name": "Old phone", "area_sensor": None, "people": []},
        {
            "device_id": watch.id,
            "name": "Sam's watch",
            "area_sensor": sensor,
            "people": ["person.sam"],
        },
        {"device_id": off.id, "name": "Tag", "area_sensor": None, "people": []},
    ]


async def test_another_tools_plan_carries_them_too(
    send: Any,  # noqa: F811
    coordinator: AreaOccupancyCoordinator,
    hass: HomeAssistant,
    storage: Path,  # noqa: F811
) -> None:
    watch, _, _ = add_device(hass, "aa", "Sam's watch")
    _options(coordinator, carried_devices=[watch.id])
    set_up(hass, NEXTFLOOR)
    _write(storage, NEXTFLOOR, nextfloor_store())
    result = (await send())["result"]
    assert result["source"] == "nextfloor"
    assert [row["device_id"] for row in result["carried"]] == [watch.id]
