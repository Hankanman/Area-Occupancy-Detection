"""The ``area_occupancy/bermuda_setup`` command (#1109)."""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import CARRIED_SETTLE_SECONDS, DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.integrations.external_plan import NEXTFLOOR
from custom_components.area_occupancy.panel.page import async_register_panel
from homeassistant import components
from homeassistant.config_entries import (
    SOURCE_IGNORE,
    ConfigEntryDisabler,
    ConfigEntryState,
)
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)
from homeassistant.setup import async_setup_component

from .loaded import load, unload
from .test_data_bermuda import add_device
from .test_panel_external_plan import _write, set_up, storage  # noqa: F401 (pytest fixtures)
from .test_panel_receivers import _distance, _proxy

INSTALLED = "custom_components.area_occupancy.integrations.bermuda.guide.async_get_custom_components"


@pytest.fixture
async def ask(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    storage: Path,  # noqa: F811
) -> Any:
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    coordinator.config_entry.options = {}
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    last = [0]

    async def _ask() -> dict[str, Any]:
        last[0] += 1
        await client.send_json({"id": last[0], "type": f"{DOMAIN}/bermuda_setup"})
        return await client.receive_json()

    return _ask


def _bermuda(hass: HomeAssistant, **kwargs: Any) -> MockConfigEntry:
    entry = MockConfigEntry(domain="bermuda", **kwargs)
    entry.add_to_hass(hass)
    return entry


@pytest.mark.parametrize(
    ("installed", "state"), [({}, "not_installed"), ({"bermuda": 1}, "not_set_up")]
)
async def test_an_empty_home_without_bermuda_or_bluetooth(
    ask: Any, hass: HomeAssistant, installed: dict[str, int], state: str
) -> None:
    # An ignored discovery isn't a setup.
    _bermuda(hass, source=SOURCE_IGNORE)
    with patch(INSTALLED, AsyncMock(return_value=installed)):
        result = (await ask())["result"]
    assert result == {
        "bermuda": {"state": state, "entry_id": None},
        "bluetooth": False,
        "receivers": [],
        "rooms_without_receiver": [],
        "devices": [],
        "settle_seconds": CARRIED_SETTLE_SECONDS,
        "plan": {"source": "none", "editable": True},
        "distances": {"receivers": [], "devices": []},
        "steps": {
            "bermuda": "todo",
            "receivers": "todo",
            "devices": "blocked",
            "people": "blocked",
            "placement": "blocked",
            "distances": "blocked",
            "walk": "blocked",
        },
    }


@pytest.mark.parametrize(
    ("entry", "running", "state"),
    [
        ({"state": ConfigEntryState.LOADED}, True, "ready"),
        ({"disabled_by": ConfigEntryDisabler.USER}, True, "disabled"),
        ({"state": ConfigEntryState.SETUP_IN_PROGRESS}, True, "starting"),
        ({"state": ConfigEntryState.NOT_LOADED}, False, "starting"),
        ({"state": ConfigEntryState.NOT_LOADED}, True, "failed"),
        ({"state": ConfigEntryState.SETUP_RETRY}, True, "failed"),
        ({"state": ConfigEntryState.SETUP_ERROR}, True, "failed"),
    ],
)
async def test_how_bermuda_is(
    ask: Any,
    hass: HomeAssistant,
    entry: dict[str, Any],
    running: bool,
    state: str,
) -> None:
    added = _bermuda(hass, **entry)
    if not running:
        hass.set_state(CoreState.starting)
    result = (await ask())["result"]
    assert result["bermuda"] == {"state": state, "entry_id": added.entry_id}


async def test_the_scanners_of_a_home_with_nothing_tracked(
    ask: Any, hass: HomeAssistant
) -> None:
    """Bermuda names no receiver yet; Home Assistant's Bluetooth does."""
    proxy, _ = _proxy(hass)
    # A proxy's source is the address of Bluetooth's own device for it; one
    # that leads to no device can't be placed, so isn't listed.
    scanners = [Mock(source="AA:BB:CC:11:22:32"), Mock(source="AA:BB:CC:99:99:99")]
    # Stood in for: the tests don't install what the real one needs.
    fake = Mock(async_current_scanners=Mock(return_value=scanners))
    hass.config.components.add("bluetooth")
    _ = _bermuda(hass, state=ConfigEntryState.LOADED)
    with patch.object(components, "bluetooth", fake, create=True):
        result = (await ask())["result"]
    assert result["bluetooth"] is True
    assert result["receivers"] == [
        {
            "device_id": proxy.id,
            "name": "Hall proxy",
            "area_id": None,
            "known_from": ["bluetooth"],
            "on_plan": False,
            "floor_id": None,
            "problem": None,
        }
    ]
    assert result["steps"]["receivers"] == "todo"
    assert result["steps"]["devices"] == "todo"


def _plan(rooms: list[str], placed: list[str]) -> dict[str, Any]:
    """A made-up NextFloor file: a row of rooms, devices in the first."""
    return {
        "version": 1,
        "minor_version": 2,
        "key": NEXTFLOOR.store_key,
        "data": {
            "revision": 1,
            "building": {
                "version": 1,
                "floors": [
                    {
                        "id": "eg",
                        "name": "Ground",
                        "elevation": 0,
                        "height": 2.6,
                        "rooms": [
                            {
                                "id": f"r_{area_id}",
                                "name": "Drawn",
                                "area_id": area_id,
                                "points": [
                                    [x, 0],
                                    [x + 4, 0],
                                    [x + 4, 4],
                                    [x, 4],
                                ],
                            }
                            for x, area_id in zip(range(0, 40, 4), rooms, strict=False)
                        ],
                        "openings": [],
                        "furniture": [],
                        "placements": [
                            {"device_id": device_id, "x": 1 + i, "z": 1}
                            for i, device_id in enumerate(placed)
                        ],
                    }
                ],
            },
        },
    }


async def test_a_home_part_way_through(
    ask: Any,
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    storage: Path,  # noqa: F811
) -> None:
    areas, devices = ar.async_get(hass), dr.async_get(hass)
    hall = areas.async_create("Hall").id
    study = areas.async_create("Study").id
    attic = areas.async_create("Attic").id
    proxies = []
    for n, name in enumerate(("Attic proxy", "Hall proxy", "Plug", "Spare")):
        proxy, _ = _proxy(hass, name, f"aa:bb:cc:11:22:{n}0")
        devices.async_update_device(proxy.id, area_id=study if n == 0 else hall)
        proxies.append(proxy)
    watch, sensor, tracker = add_device(hass, "w", "Sam's watch", area=hall)
    _ = add_device(hass, "t", "Tag")
    hass.states.async_set("person.sam", "home", {"device_trackers": [tracker]})
    entities = er.async_get(hass)
    for n in range(4):
        _ = entities.async_get_or_create(
            "sensor",
            "bermuda",
            f"w_aa:bb:cc:11:22:{n}0_range",
            device_id=watch.id,
            original_name=f"Distance to {n}",
            disabled_by=er.RegistryEntryDisabler.INTEGRATION if n else None,
            suggested_object_id=f"watch_distance_{n}",
        )
    entry = _bermuda(hass, state=ConfigEntryState.LOADED)
    set_up(hass, NEXTFLOOR)
    # The spare isn't on the plan; the attic proxy's area isn't where it's drawn.
    _write(
        storage,
        NEXTFLOOR,
        _plan([hall, attic], [p.id for p in proxies[:3]]),
    )
    coordinator.config_entry.options = {"carried_devices": [watch.id, "gone"]}
    before = (dict(entry.options), er.async_get(hass).entities.data.copy())

    result = (await ask())["result"]

    assert result["plan"] == {"source": "nextfloor", "editable": False}
    rows = {r["name"]: r for r in result["receivers"]}
    assert list(rows) == ["Attic proxy", "Hall proxy", "Plug", "Spare"]
    assert rows["Attic proxy"] == {
        "device_id": proxies[0].id,
        "name": "Attic proxy",
        "area_id": study,
        "known_from": ["bermuda"],
        "on_plan": True,
        "floor_id": "eg",
        "problem": "Drawn in the Hall, but its area is Study. Bermuda goes by the area.",
    }
    assert rows["Spare"]["on_plan"] is False
    assert result["rooms_without_receiver"] == [
        {
            "floor_id": "eg",
            "floor_name": "Ground",
            "room_id": f"r_{attic}",
            "area_id": attic,
            "name": "Attic",
            "outdoor": False,
            "floor_has_receiver": True,
        }
    ]
    listed = {d["name"]: d for d in result["devices"]}
    assert listed["Sam's watch"] == {
        "device_id": watch.id,
        "name": "Sam's watch",
        "status": "present",
        "ticked": True,
        "people": ["person.sam"],
        "area_id": hall,
        "area_sensor": sensor,
        "address": "w",
        "named": False,
    }
    assert listed["Tag"]["ticked"] is False
    assert listed[""]["status"] == "missing"
    assert (listed[""]["address"], listed[""]["named"]) == (None, False)
    # Only the three on the plan are needed; the first is already on.
    assert result["distances"]["receivers"] == sorted(p.id for p in proxies[:3])
    (distances,) = result["distances"]["devices"]
    assert distances["device_id"] == watch.id
    assert distances["found"] == 3
    assert distances["off"] == [
        {
            "entity_id": f"sensor.watch_distance_{n}",
            "receiver": proxies[n].id,
            "disabled_by": "integration",
            "name": f"Distance to {n}",
        }
        for n in (1, 2)
    ]
    assert result["steps"] == {
        "bermuda": "done",
        "receivers": "done",
        "devices": "done",
        "people": "done",
        "placement": "todo",
        "distances": "todo",
        "walk": "open",
    }
    # Nothing was changed by asking.
    assert before == (dict(entry.options), er.async_get(hass).entities.data.copy())


def _upstairs(plan: dict[str, Any], area_id: str, placed: list[str]) -> None:
    """Give the plan a second floor, of one room with these on it."""
    floor = _plan([area_id], placed)["data"]["building"]["floors"][0]
    floor |= {"id": "og", "name": "First", "elevation": 2.6}
    floor["rooms"][0]["id"] = "r_up"
    plan["data"]["building"]["floors"].append(floor)


@pytest.mark.parametrize(
    ("heard", "found", "off"),
    [
        # Two on one floor and one on the other are no floor's three.
        ((0, 1, 3), 2, ()),
        # Both floors can give a position: each needs its own turned on.
        ((0, 1, 2, 3, 4, 5), 3, (0, 1, 2, 3, 4, 5)),
        # Only downstairs can, so upstairs' sensors aren't asked for.
        ((0, 1, 2, 3), 3, (0, 1, 2)),
    ],
)
async def test_distance_sensors_count_floor_by_floor(
    ask: Any,
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    storage: Path,  # noqa: F811
    heard: tuple[int, ...],
    found: int,
    off: tuple[int, ...],
) -> None:
    areas = ar.async_get(hass)
    down, up = areas.async_create("Hall").id, areas.async_create("Landing").id
    proxies = [
        _proxy(hass, f"Proxy {n}", f"aa:bb:cc:11:22:{n}0")[0].id for n in range(6)
    ]
    watch, _, _ = add_device(hass, "w", "Sam's watch", area=down)
    for n in heard:
        _ = er.async_get(hass).async_get_or_create(
            "sensor",
            "bermuda",
            f"w_aa:bb:cc:11:22:{n}0_range",
            device_id=watch.id,
            disabled_by=er.RegistryEntryDisabler.INTEGRATION,
            suggested_object_id=f"distance_{n}",
        )
    # Another device's sensors make all six receivers known to Bermuda.
    for n in range(6):
        _distance(hass, f"x_aa:bb:cc:11:22:{n}0_range")
    _ = _bermuda(hass, state=ConfigEntryState.LOADED)
    set_up(hass, NEXTFLOOR)
    plan = _plan([down], proxies[:3])
    _upstairs(plan, up, proxies[3:])
    _write(storage, NEXTFLOOR, plan)
    coordinator.config_entry.options = {"carried_devices": [watch.id]}

    result = (await ask())["result"]

    (row,) = result["distances"]["devices"]
    assert row["found"] == found
    assert [s["entity_id"] for s in row["off"]] == [f"sensor.distance_{n}" for n in off]
    # Who turned each off, so the page leaves a person's choice alone.
    assert {s["disabled_by"] for s in row["off"]} <= {"integration"}
    assert result["steps"]["distances"] == "todo"


async def test_scanners_bermuda_names_no_sensor_for_give_no_position(
    ask: Any,
    hass: HomeAssistant,
    storage: Path,  # noqa: F811
) -> None:
    """The floor plan counts Bermuda's receivers only; so does the guide."""
    area_id = ar.async_get(hass).async_create("Hall").id
    made = [_proxy(hass, f"Proxy {n}", f"aa:bb:cc:11:22:{n}0") for n in range(3)]
    scanners = [Mock(source=f"AA:BB:CC:11:22:{n}2") for n in range(3)]
    fake = Mock(async_current_scanners=Mock(return_value=scanners))
    hass.config.components.add("bluetooth")
    set_up(hass, NEXTFLOOR)
    _write(storage, NEXTFLOOR, _plan([area_id], [proxy.id for proxy, _ in made]))
    with patch.object(components, "bluetooth", fake, create=True):
        result = (await ask())["result"]
    assert [r["on_plan"] for r in result["receivers"]] == [True] * 3
    assert result["distances"]["receivers"] == []


async def test_a_floor_with_no_receiver_on_aods_own_plan(
    ask: Any, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    area_id = ar.async_get(hass).async_create("Snug").id
    client_plan = _plan([area_id], [])["data"]["building"]
    with patch(
        "custom_components.area_occupancy.floor_plan.store.load_building",
        AsyncMock(return_value=client_plan),
    ):
        result = (await ask())["result"]
    assert result["plan"] == {"source": "aod", "editable": True}
    assert [r["floor_has_receiver"] for r in result["rooms_without_receiver"]] == [
        False
    ]


async def test_only_administrators_may_ask(ask: Any, hass_admin_user: Any) -> None:
    hass_admin_user.groups = []
    assert (await ask())["error"]["code"] == "unauthorized"


async def test_not_while_unloaded(ask: Any, hass: HomeAssistant) -> None:
    unload(hass)
    assert (await ask())["error"]["code"] == "not_loaded"
