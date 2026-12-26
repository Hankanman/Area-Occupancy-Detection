"""Roughly where a carried device is in its room, as the page is told (#1077)."""

import asyncio
from datetime import timedelta
from inspect import unwrap
import math
from pathlib import Path
from typing import Any
from unittest.mock import Mock

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant.common import async_fire_time_changed

from custom_components.area_occupancy.const import CONF_CARRIED_DEVICES
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.integrations.bermuda.devices import (
    carried_device_candidates,
)
from custom_components.area_occupancy.integrations.external_plan import NEXTFLOOR
from custom_components.area_occupancy.panel import position as panel_position
from custom_components.area_occupancy.panel.floor_plan import ws_floor_plan
from custom_components.area_occupancy.panel.position import (
    UPDATE_EVERY,
    Memory,
    _only_room,
    async_positions,
    ws_positions,
)
from custom_components.area_occupancy.radio.position import HOLD, estimate
from custom_components.area_occupancy.utils import loaded_coordinator
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr, entity_registry as er

from .loaded import load, unload
from .test_data_bermuda import add_device
from .test_panel_external_plan import _write, nextfloor_store, send, set_up, storage  # noqa: F401 (pytest fixtures)
from .test_panel_receivers import _proxy

SQUARE = [[0, 0], [4, 0], [4, 4], [0, 4]]
CORNERS = [(0.2, 0.2), (3.8, 0.2), (3.8, 3.8), (0.2, 3.8)]
PHONE_AT = (1.0, 1.0)


class Home:
    """A 4 x 4 m room with receivers in its corners, and a phone near one."""

    def __init__(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        send: Any,  # noqa: F811
    ) -> None:
        self.hass = hass
        self.coordinator = coordinator
        self.send = send
        self.area = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
        self.sensors: list[str] = []

    async def build(self, receivers: int = 4) -> Home:
        hass = self.hass
        self.device, self.area_sensor, _ = add_device(
            hass, "phone", "Robin's phone", area=self.area
        )
        # The fixture's entry is a mock: its options are just set.
        entry: Any = self.coordinator.config_entry
        entry.options = {CONF_CARRIED_DEVICES: [self.device.id]}
        reply = await self.send("/save_outline", area_id=self.area, points=SQUARE)
        assert reply["success"]
        floor_id = (await self.send())["result"]["building"]["floors"][0]["id"]
        entities = er.async_get(hass)
        for index, (x, z) in enumerate(CORNERS[:receivers]):
            wifi = f"aa:bb:cc:11:22:{index + 3}0"
            proxy, _ = _proxy(hass, f"Proxy {index}", wifi)
            dr.async_get(hass).async_update_device(proxy.id, area_id=self.area)
            reply = await self.send(
                "/save_placement",
                placement={
                    "device_id": proxy.id,
                    "floor_id": floor_id,
                    "x": x,
                    "z": z,
                },
            )
            assert reply["success"], reply
            sensor = entities.async_get_or_create(
                "sensor",
                "bermuda",
                f"phone_{wifi}_range",
                device_id=self.device.id,
                original_name=f"Distance to Proxy {index}",
            )
            self.sensors.append(sensor.entity_id)
        self.distances()
        return self

    def distances(self, at: tuple[float, float] = PHONE_AT, unit: str = "m") -> None:
        for sensor, (x, z) in zip(self.sensors, CORNERS, strict=False):
            metres = math.hypot(at[0] - x, at[1] - z, 1.0)
            value = metres if unit == "m" else metres / 0.3048
            self.hass.states.async_set(
                sensor, str(value), {"unit_of_measurement": unit}
            )

    async def positions(self) -> list[dict[str, Any]]:
        devices = carried_device_candidates(self.hass)
        return await async_positions(self.hass, devices)

    async def reply(self, *, admin: bool) -> dict[str, Any]:
        connection = Mock()
        connection.user.is_admin = admin
        await unwrap(ws_floor_plan)(self.hass, connection, {"id": 1})
        return connection.send_result.call_args.args[1]


@pytest.fixture
def home(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    send: Any,  # noqa: F811
) -> Home:
    return Home(hass, coordinator, send)


async def test_a_circle_in_the_room_round_about_where_it_is(home: Home) -> None:
    await home.build()
    [found] = await home.positions()
    assert found["device_id"] == home.device.id
    assert found["area_id"] == home.area
    assert found["room_id"]
    assert found["floor_id"]
    assert math.dist((found["x"], found["z"]), PHONE_AT) <= found["radius"] < 2.5
    # The unfiltered twin of a distance sensor is not read.
    twin = er.async_get(home.hass).async_get_or_create(
        "sensor",
        "bermuda",
        "phone_aa:bb:cc:11:22:30_range_raw",
        device_id=home.device.id,
    )
    home.hass.states.async_set(twin.entity_id, "30", {"unit_of_measurement": "m"})
    assert await home.positions() == [found]
    # Sensors shown in feet say the same thing.
    home.distances(unit="ft")
    assert await home.positions() == [found]


async def test_no_circle_from_two_receivers(home: Home) -> None:
    await home.build(receivers=2)
    assert await home.positions() == []


@pytest.mark.parametrize("why", ["stale", "off", "unknown", "no room"])
async def test_no_circle_without_fresh_distances_and_one_room(
    hass: HomeAssistant,
    home: Home,
    freezer: FrozenDateTimeFactory,
    why: str,
) -> None:
    await home.build(receivers=3)
    assert await home.positions()
    if why == "stale":
        freezer.tick(timedelta(minutes=2))
    elif why == "off":
        er.async_get(hass).async_update_entity(
            home.sensors[0], disabled_by=er.RegistryEntryDisabler.USER
        )
    elif why == "unknown":
        hass.states.async_set(home.sensors[0], "unknown")
    else:
        hass.states.async_set(home.area_sensor, "unknown", {"area_id": None})
    assert await home.positions() == []


def test_an_area_drawn_twice_has_no_room_to_put_it_in() -> None:
    """With two, there is no telling which one the device is in."""
    room = {"id": "a", "area_id": "hall", "points": SQUARE}
    building = {"floors": [{"id": "g", "rooms": [room]}]}
    assert _only_room(building, "hall") == ("g", room)
    building["floors"].append({"id": "f", "rooms": [{**room, "id": "b"}]})
    assert _only_room(building, "hall") is None


async def test_the_plan_says_circles_can_be_had_and_what_to_turn_on(
    hass: HomeAssistant, home: Home
) -> None:
    await home.build(receivers=3)
    for admin in (True, False):
        result = await home.reply(admin=admin)
        assert result["positions"] is True
        assert "distance_sensors" not in result
    entities = er.async_get(hass)
    for sensor in home.sensors[:2]:
        entities.async_update_entity(
            sensor, disabled_by=er.RegistryEntryDisabler.INTEGRATION
        )
    assert (await home.reply(admin=True))["distance_sensors"] == [
        {
            "device_id": home.device.id,
            "name": "Robin's phone",
            "sensors": ["Distance to Proxy 0", "Distance to Proxy 1"],
        }
    ]
    assert "distance_sensors" not in await home.reply(admin=False)
    # Telling is all: they are still off.
    off = [entities.async_get(s) for s in home.sensors[:2]]
    assert all(entry and entry.disabled for entry in off)


async def test_another_tools_plan_gets_circles_too(
    hass: HomeAssistant,
    home: Home,
    storage: Path,  # noqa: F811
) -> None:
    """Placed as entities of the proxies on NextFloor's plan, read only."""
    await home.build()
    [own] = await home.positions()
    entities = er.async_get(hass)
    drawn = []
    for index, (x, z) in enumerate(CORNERS):
        proxy = dr.async_get(hass).async_get_device(
            connections={(dr.CONNECTION_NETWORK_MAC, f"aa:bb:cc:11:22:{index + 3}0")}
        )
        assert proxy
        part = entities.async_get_or_create(
            "sensor", "esphome", f"signal{index}", device_id=proxy.id
        )
        drawn.append({"entity_id": part.entity_id, "x": x, "z": z})
    theirs = nextfloor_store()
    floor = theirs["data"]["building"]["floors"][0]
    floor["rooms"] = [{"id": "n1", "area_id": home.area, "points": SQUARE}]
    floor["placements"] = drawn
    set_up(hass, NEXTFLOOR)
    _write(storage, NEXTFLOOR, theirs)
    assert (await home.reply(admin=False))["positions"] is True
    [found] = await home.positions()
    assert (found["x"], found["z"]) == (own["x"], own["z"])
    assert found["floor_id"] == floor["id"]


async def test_the_plan_says_nothing_with_two_receivers(home: Home) -> None:
    await home.build(receivers=2)
    result = await home.reply(admin=True)
    assert "positions" not in result
    assert "distance_sensors" not in result


async def _subscribe(hass: HomeAssistant, *, may_read: bool) -> Mock:
    connection = Mock()
    connection.subscriptions = {}
    connection.user.permissions.check_entity.return_value = may_read
    ws_positions(hass, connection, {"id": 7, "type": "positions"})
    await hass.async_block_till_done()
    return connection


def _pushed(connection: Mock) -> list[list[dict[str, Any]]]:
    return [
        call.args[0]["event"]["positions"]
        for call in connection.send_message.call_args_list
    ]


async def test_it_is_pushed_when_it_changes_until_unsubscribed(
    hass: HomeAssistant, home: Home, freezer: FrozenDateTimeFactory
) -> None:
    await home.build()
    connection = await _subscribe(hass, may_read=True)
    assert [len(p) for p in _pushed(connection)] == [1]

    home.distances()
    await _later(hass, freezer)
    assert len(_pushed(connection)) == 1
    home.distances(at=(3.0, 3.0))
    await _later(hass, freezer)
    first, second = _pushed(connection)
    assert first[0]["x"] < second[0]["x"]
    connection.subscriptions[7]()
    home.distances()
    await _later(hass, freezer)
    assert len(_pushed(connection)) == 2


async def test_nothing_for_a_user_who_cannot_read_the_area_sensor(
    hass: HomeAssistant, home: Home
) -> None:
    await home.build()
    connection = await _subscribe(hass, may_read=False)
    assert _pushed(connection) == [[]]
    connection.user.permissions.check_entity.assert_called_with(
        home.area_sensor, "read"
    )
    connection.subscriptions[7]()


async def _later(hass: HomeAssistant, freezer: FrozenDateTimeFactory) -> None:
    # A little over: exactly on time can round to just before it.
    freezer.tick(UPDATE_EVERY + timedelta(seconds=1))
    async_fire_time_changed(hass)
    # An interval's job is a background one.
    await hass.async_block_till_done(wait_background_tasks=True)


@pytest.fixture
def maths(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Each run of the estimate, by whether a circle was already shown."""
    runs: list[bool] = []

    def spy(*args: Any) -> Any:
        runs.append(args[3])
        return estimate(*args)

    monkeypatch.setattr(panel_position, "estimate", spy)
    return runs


async def test_a_circle_is_held_a_short_while_through_a_gap(
    hass: HomeAssistant, home: Home, freezer: FrozenDateTimeFactory
) -> None:
    await home.build()
    memory = Memory()
    devices = carried_device_candidates(hass)
    [first] = await async_positions(hass, devices, memory)
    hass.states.async_set(home.sensors[0], "unknown")
    hass.states.async_set(home.sensors[1], "unknown")
    freezer.tick(timedelta(seconds=HOLD - 1))
    assert await async_positions(hass, devices, memory) == [first]
    # Not for longer, however long the page is open.
    freezer.tick(timedelta(seconds=2))
    assert await async_positions(hass, devices, memory) == []


async def test_a_held_circle_is_dropped_when_bermudas_room_changes(
    hass: HomeAssistant, home: Home
) -> None:
    await home.build()
    memory = Memory()
    devices = carried_device_candidates(hass)
    assert await async_positions(hass, devices, memory)
    hass.states.async_set(home.area_sensor, "Elsewhere", {"area_id": "elsewhere"})
    moved = carried_device_candidates(hass)
    assert await async_positions(hass, moved, memory) == []
    # Back again with nothing fresh to go on: the old one does not return.
    hass.states.async_set(home.area_sensor, "Back", {"area_id": home.area})
    for sensor in home.sensors:
        hass.states.async_set(sensor, "unknown")
    assert await async_positions(hass, devices, memory) == []


async def test_the_maths_is_skipped_while_nothing_changes(
    hass: HomeAssistant, home: Home, maths: list[bool]
) -> None:
    await home.build()
    memory = Memory()
    devices = carried_device_candidates(hass)
    for _ in range(4):
        assert await async_positions(hass, devices, memory)
    # Once to start the circle, once as the keeper of one shown.
    assert maths == [False, True]


async def test_open_pages_share_one_run_and_keep_their_own_permissions(
    hass: HomeAssistant,
    home: Home,
    maths: list[bool],
    freezer: FrozenDateTimeFactory,
) -> None:
    await home.build()
    pages = [await _subscribe(hass, may_read=read) for read in (True, False, True)]
    assert [[len(p) for p in _pushed(page)] for page in pages] == [[1], [0], [1]]
    assert len(maths) == 1
    home.distances(at=(3.0, 3.0))
    await _later(hass, freezer)
    assert len(maths) == 2
    for page in pages:
        page.subscriptions[7]()


async def test_no_circle_is_left_once_unloaded(
    hass: HomeAssistant, home: Home, freezer: FrozenDateTimeFactory
) -> None:
    await home.build()
    connection = await _subscribe(hass, may_read=True)
    coordinator = unload(hass)
    await _later(hass, freezer)
    assert _pushed(connection)[-1] == []
    load(hass, coordinator)
    connection.subscriptions[7]()


@pytest.mark.parametrize("guard", ["busy", "closed"])
async def test_a_slow_run_is_not_overlapped_or_sent_after_leaving(
    hass: HomeAssistant,
    home: Home,
    freezer: FrozenDateTimeFactory,
    monkeypatch: pytest.MonkeyPatch,
    guard: str,
) -> None:
    await home.build()
    calls = 0
    gate = asyncio.Event()

    async def slow(*_: Any) -> list[tuple[str, dict[str, Any]]]:
        nonlocal calls
        calls += 1
        await gate.wait()
        return [(home.area_sensor, {"device_id": home.device.id})]

    monkeypatch.setattr(panel_position, "_async_shared", slow)
    connection = Mock()
    connection.subscriptions = {}
    ws_positions(hass, connection, {"id": 7, "type": "positions"})
    await asyncio.sleep(0)
    if guard == "busy":
        freezer.tick(UPDATE_EVERY + timedelta(seconds=1))
        async_fire_time_changed(hass)
        for _ in range(5):
            await asyncio.sleep(0)
        assert calls == 1
    else:
        connection.subscriptions[7]()
    gate.set()
    await hass.async_block_till_done(wait_background_tasks=True)
    if guard == "busy":
        connection.subscriptions[7]()
    else:
        connection.send_message.assert_not_called()


async def test_a_held_circle_is_dropped_when_the_plan_changes(home: Home) -> None:
    await home.build()
    memory = Memory()
    devices = carried_device_candidates(home.hass)
    assert await async_positions(home.hass, devices, memory)
    for sensor in home.sensors[:2]:
        home.hass.states.async_set(sensor, "unknown")
    room = (await home.send())["result"]["building"]["floors"][0]["rooms"][0]
    bigger = [[0, 0], [5, 0], [5, 4], [0, 4]]
    reply = await home.send(
        "/save_outline", area_id=home.area, points=bigger, room_id=room["id"]
    )
    assert reply["success"], reply
    assert await async_positions(home.hass, devices, memory) == []


async def test_one_devices_trouble_leaves_the_others_circles(
    hass: HomeAssistant, home: Home, monkeypatch: pytest.MonkeyPatch
) -> None:
    await home.build()
    broken, _, _ = add_device(hass, "keys", "Keys", area=home.area)
    real = panel_position.distance_sensors

    def sensors(hass: HomeAssistant, device_id: str, *args: Any) -> Any:
        if device_id == broken.id:
            raise ValueError("odd")
        return real(hass, device_id, *args)

    monkeypatch.setattr(panel_position, "distance_sensors", sensors)
    devices = sorted(
        carried_device_candidates(hass), key=lambda d: d.device_id != broken.id
    )
    assert [p["device_id"] for p in await async_positions(hass, devices)] == [
        home.device.id
    ]


@pytest.mark.parametrize("gone", ["permission", "tick", "AOD"])
async def test_what_goes_during_the_wait_is_not_sent(
    hass: HomeAssistant,
    home: Home,
    freezer: FrozenDateTimeFactory,
    monkeypatch: pytest.MonkeyPatch,
    gone: str,
) -> None:
    await home.build()
    connection = await _subscribe(hass, may_read=True)
    coordinator = loaded_coordinator(hass)
    real = panel_position._async_shared  # noqa: SLF001

    async def withdrawn(*args: Any) -> Any:
        rows = await real(*args)
        if gone == "permission":
            connection.user.permissions.check_entity.return_value = False
        elif gone == "tick":
            coordinator.config_entry.options = {CONF_CARRIED_DEVICES: []}
        else:
            unload(hass)
        return rows

    monkeypatch.setattr(panel_position, "_async_shared", withdrawn)
    home.distances(at=(3.0, 3.0))
    await _later(hass, freezer)
    assert [len(p) for p in _pushed(connection)] == [1, 0]
    connection.subscriptions[7]()
    load(hass, coordinator)


async def test_a_circle_that_runs_out_during_the_maths_is_dropped(
    hass: HomeAssistant,
    home: Home,
    freezer: FrozenDateTimeFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await home.build()
    memory = Memory()
    devices = carried_device_candidates(hass)
    assert await async_positions(hass, devices, memory)
    freezer.tick(timedelta(seconds=HOLD - 1))
    home.distances(at=(3.0, 3.0))

    def slow(*_: Any) -> None:
        freezer.tick(timedelta(seconds=2))

    monkeypatch.setattr(panel_position, "estimate", slow)
    assert await async_positions(hass, devices, memory) == []


async def test_a_run_out_circle_does_not_start_the_next_leniently(
    hass: HomeAssistant,
    home: Home,
    maths: list[bool],
    freezer: FrozenDateTimeFactory,
) -> None:
    await home.build()
    memory = Memory()
    devices = carried_device_candidates(hass)
    assert await async_positions(hass, devices, memory)
    freezer.tick(timedelta(hours=1))
    home.distances(at=(3.0, 3.0))
    assert await async_positions(hass, devices, memory)
    assert maths == [False, False]


async def test_devices_no_longer_carried_are_forgotten(
    hass: HomeAssistant, home: Home
) -> None:
    await home.build()
    memory = Memory()
    assert await async_positions(hass, carried_device_candidates(hass), memory)
    assert await async_positions(hass, [], memory) == []
    assert not memory.held
    assert not memory.answered


async def test_a_reload_between_ticks_starts_again(
    hass: HomeAssistant, home: Home, maths: list[bool]
) -> None:
    await home.build()
    shared = panel_position._async_shared  # noqa: SLF001
    before, after = object(), object()
    for owner in (before, before, after):
        assert await shared(hass, owner, [home.device.id])
    assert maths == [False, False]
