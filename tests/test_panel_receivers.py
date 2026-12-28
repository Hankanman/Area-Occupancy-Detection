"""Bermuda's receivers: finding them, and what the floor plan says of them (#1076)."""

from inspect import unwrap
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.floor_plan.registry import Registry
from custom_components.area_occupancy.integrations.bermuda.devices import (
    Receiver,
    bermuda_receivers,
)
from custom_components.area_occupancy.integrations.external_plan import NEXTFLOOR
from custom_components.area_occupancy.panel.floor_plan import (
    _add_receivers,
    ws_floor_plan,
)
from homeassistant.config_entries import ConfigEntryDisabler
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)

from .test_panel_external_plan import _write, nextfloor_store, send, set_up, storage  # noqa: F401 (pytest fixtures)

WIFI = "aa:bb:cc:11:22:30"
USB = "11:22:33:44:55:66"


def _device(
    hass: HomeAssistant,
    domain: str,
    name: str,
    connection: tuple[str, str],
    data: dict[str, Any] | None = None,
    **more: Any,
) -> dr.DeviceEntry:
    entry = MockConfigEntry(domain=domain, data=data or {})
    entry.add_to_hass(hass)
    return dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id,
        connections={connection},
        name=name,
        **more,
    )


def _proxy(hass: HomeAssistant, name: str = "Hall proxy", wifi: str = WIFI):
    """An ESPHome proxy and the Bluetooth integration's device for it."""
    proxy = _device(hass, "esphome", name, (dr.CONNECTION_NETWORK_MAC, wifi))
    entry = MockConfigEntry(
        domain="bluetooth",
        data={"source_config_entry_id": "x", "source_device_id": proxy.id},
    )
    entry.add_to_hass(hass)
    shadow = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id,
        connections={(dr.CONNECTION_BLUETOOTH, wifi[:-1].upper() + "2")},
        via_device_id=proxy.id,
        name=f"{name} radio",
    )
    return proxy, shadow


def _distance(hass: HomeAssistant, unique_id: str) -> None:
    _ = er.async_get(hass).async_get_or_create(
        "sensor",
        "bermuda",
        unique_id,
        disabled_by=er.RegistryEntryDisabler.INTEGRATION,
    )


def _found(hass: HomeAssistant) -> list[Receiver]:
    registry = Registry(hass)
    return bermuda_receivers(hass, registry.proxies, registry.shadows)


def test_a_proxy_and_an_adapter_are_found_by_their_address(
    hass: HomeAssistant,
) -> None:
    proxy, _ = _proxy(hass)
    adapter = _device(hass, "bluetooth", "hci0", (dr.CONNECTION_BLUETOOTH, USB.upper()))
    assert _found(hass) == []
    _distance(hass, f"de:ad:be:ef:00:01_{WIFI.upper()}_range")
    _distance(hass, f"uuid_1_2_{USB}_range_raw")
    assert sorted(_found(hass), key=lambda r: r.device_id) == sorted(
        [Receiver(proxy.id, None), Receiver(adapter.id, None)],
        key=lambda r: r.device_id,
    )


def test_what_cannot_be_matched_for_certain_is_left_out(hass: HomeAssistant) -> None:
    proxy, _ = _proxy(hass)
    _ = _device(
        hass, "router", "Phone", (dr.CONNECTION_NETWORK_MAC, "aa:bb:cc:00:00:09")
    )
    # The tracked device's own address isn't a receiver's: "Distance" alone.
    _distance(hass, f"{WIFI}_range")
    # Not a receiver of the Bluetooth integration's, and no device at all.
    _distance(hass, "x_aa:bb:cc:00:00:09_range")
    _distance(hass, "x_aa:bb:cc:00:00:08_range")
    assert _found(hass) == []
    # Two receivers answering to one address: neither is picked.
    other = _device(hass, "bluetooth", "hci1", (dr.CONNECTION_BLUETOOTH, WIFI.upper()))
    _distance(hass, f"x_{WIFI}_range")
    assert other.id != proxy.id
    assert _found(hass) == []


def test_the_bluetooth_entry_area_comes_first(hass: HomeAssistant) -> None:
    proxy, shadow = _proxy(hass)
    _distance(hass, f"x_{WIFI}_range")
    devices = dr.async_get(hass)
    areas = ar.async_get(hass)
    hall, study = areas.async_create("Hall").id, areas.async_create("Study").id
    devices.async_update_device(proxy.id, area_id=hall)
    assert _found(hass) == [Receiver(proxy.id, hall)]
    devices.async_update_device(shadow.id, area_id=study)
    assert _found(hass) == [Receiver(proxy.id, study)]


def _placement(
    device_id: str, area_id: str | None, entity_id: str | None = None
) -> dict[str, Any]:
    return {"device_id": device_id, "area_id": area_id, "entity_id": entity_id}


def test_what_is_wrong_with_a_placed_one(hass: HomeAssistant) -> None:
    areas = ar.async_get(hass)
    study, hall = areas.async_create("Study"), areas.async_create("Hallway")
    proxy, _ = _proxy(hass)
    bare, _ = _proxy(hass, "Bare plug", "aa:bb:cc:11:22:40")
    dr.async_get(hass).async_update_device(proxy.id, area_id=hall.id)
    _distance(hass, f"x_{WIFI}_range")
    _distance(hass, "x_aa:bb:cc:11:22:40_range")
    result: dict[str, Any] = {
        "source": "aod",
        "placements": [
            _placement(proxy.id, study.id),
            _placement(proxy.id, hall.id),
            _placement(proxy.id, None),
            _placement(bare.id, study.id),
            _placement("another", study.id),
        ],
    }
    _add_receivers(hass, result)
    assert result["receivers"] == [
        {"device_id": bare.id, "name": "Bare plug", "area_id": None},
        {"device_id": proxy.id, "name": "Hall proxy", "area_id": hall.id},
    ]
    assert [p.get("bermuda_problem") for p in result["placements"]] == [
        "Drawn in the Study, but its area is Hallway. Bermuda goes by the area.",
        None,
        None,
        "It has no area, so Bermuda can't use it to tell the room.",
        None,
    ]


def test_without_receivers_the_reply_is_untouched(hass: HomeAssistant) -> None:
    proxy, _ = _proxy(hass)
    result: dict[str, Any] = {
        "source": "aod",
        "placements": [_placement(proxy.id, None)],
    }
    _add_receivers(hass, result)
    assert result == {"source": "aod", "placements": [_placement(proxy.id, None)]}


@pytest.mark.parametrize("source", ["aod", "neonplan"])
def test_a_part_of_one_stands_for_it_only_on_another_tools_plan(
    hass: HomeAssistant, source: str
) -> None:
    """Other tools place entities; on AOD's plan one may be a probe on a lead."""
    areas = ar.async_get(hass)
    study, hall = areas.async_create("Study"), areas.async_create("Hallway")
    proxy, shadow = _proxy(hass)
    dr.async_get(hass).async_update_device(proxy.id, area_id=hall.id)
    _distance(hass, f"x_{WIFI}_range")
    result: dict[str, Any] = {
        "source": source,
        "placements": [
            _placement(proxy.id, study.id, "sensor.probe"),
            # Bluetooth's own device for the proxy is the proxy.
            _placement(shadow.id, study.id),
        ],
    }
    _add_receivers(hass, result)
    part, stand_in = result["placements"]
    assert ("bermuda_problem" in part) is (source != "aod")
    assert part.get("receiver") == (None if source == "aod" else proxy.id)
    assert "bermuda_problem" in stand_in
    assert stand_in["receiver"] == proxy.id


def test_only_bermudas_own_distances_count_while_it_is_enabled(
    hass: HomeAssistant,
) -> None:
    proxy, _ = _proxy(hass)
    entities = er.async_get(hass)
    unique_id = f"x_{WIFI}_range"
    _ = entities.async_get_or_create("sensor", "other", unique_id)
    _ = entities.async_get_or_create("number", "bermuda", unique_id)
    assert _found(hass) == []

    bermuda = MockConfigEntry(domain="bermuda")
    bermuda.add_to_hass(hass)
    entity = entities.async_get_or_create(
        "sensor", "bermuda", unique_id, config_entry=bermuda
    )
    assert _found(hass) == [Receiver(proxy.id, None)]
    off = MockConfigEntry(domain="bermuda", disabled_by=ConfigEntryDisabler.USER)
    off.add_to_hass(hass)
    _ = entities.async_update_entity(entity.entity_id, config_entry_id=off.entry_id)
    assert _found(hass) == []


def test_an_adapter_known_by_its_stand_in_alone(hass: HomeAssistant) -> None:
    proxy, _ = _proxy(hass)
    # Bermuda names a proxy without a Wi-Fi address by its Bluetooth one.
    _distance(hass, f"x_{WIFI[:-1]}2_range")
    assert _found(hass) == [Receiver(proxy.id, None)]


@pytest.mark.parametrize("rooms", [True, False])
async def test_the_command_sends_them_for_a_plan_with_rooms(
    hass: HomeAssistant,
    send: Any,  # noqa: F811
    coordinator: AreaOccupancyCoordinator,
    rooms: bool,
) -> None:
    proxy, _ = _proxy(hass)
    _distance(hass, f"x_{WIFI}_range")
    if rooms:
        area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
        square = [[0, 0], [4, 0], [4, 4], [0, 4]]
        assert (await send("/save_outline", area_id=area_id, points=square))["success"]
    result = (await send())["result"]
    assert [r["device_id"] for r in result.get("receivers", [])] == (
        [proxy.id] if rooms else []
    )


async def test_the_command_sends_none_to_others_than_admins(
    hass: HomeAssistant,
    send: Any,  # noqa: F811
    coordinator: AreaOccupancyCoordinator,
) -> None:
    _ = _proxy(hass)
    _distance(hass, f"x_{WIFI}_range")
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
    square = [[0, 0], [4, 0], [4, 4], [0, 4]]
    assert (await send("/save_outline", area_id=area_id, points=square))["success"]
    for admin in (True, False):
        connection = Mock()
        connection.user.is_admin = admin
        await unwrap(ws_floor_plan)(hass, connection, {"id": 1})
        result = connection.send_result.call_args.args[1]
        assert ("receivers" in result) is admin


async def test_another_tools_plan_is_told_of_them_too(
    hass: HomeAssistant,
    send: Any,  # noqa: F811
    storage: Path,  # noqa: F811
) -> None:
    proxy, _ = _proxy(hass)
    _distance(hass, f"x_{WIFI}_range")
    set_up(hass, NEXTFLOOR)
    _write(storage, NEXTFLOOR, nextfloor_store())
    result = (await send())["result"]
    assert result["source"] == "nextfloor"
    assert [r["device_id"] for r in result["receivers"]] == [proxy.id]
