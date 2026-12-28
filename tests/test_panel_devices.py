"""Tests for the floor plan's device commands, on real registries (#935)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import time
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.floor_plan.document import plan_document
from custom_components.area_occupancy.floor_plan.placements import set_placement
from custom_components.area_occupancy.floor_plan.registry import (
    TAP_DOMAINS,
    placements_view,
    public_name,
    refreshed,
    resolve_tap,
    resolve_target,
    unplaced_devices,
)
from custom_components.area_occupancy.integrations.external_plan import NEONPLAN
from custom_components.area_occupancy.panel import floor_plan as panel_floor_plan
from custom_components.area_occupancy.panel.page import async_register_panel
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)
from homeassistant.setup import async_setup_component

from .loaded import load

MAC = "AA:BB:CC:11:22:33"


def _entry(hass: HomeAssistant, domain: str, **data: Any) -> MockConfigEntry:
    entry = MockConfigEntry(domain=domain, data=data)
    entry.add_to_hass(hass)
    return entry


def _device(hass: HomeAssistant, entry: MockConfigEntry, key: str, **more: Any) -> str:
    more.setdefault("identifiers", {(entry.domain, key)})
    more.setdefault("name", key)
    registry = dr.async_get(hass)
    return registry.async_get_or_create(config_entry_id=entry.entry_id, **more).id


def _entity(
    hass: HomeAssistant,
    platform: str,
    domain: str,
    key: str,
    device_id: str | None,
    **more: Any,
) -> er.RegistryEntry:
    return er.async_get(hass).async_get_or_create(
        domain,
        platform,
        key,
        device_id=device_id,
        suggested_object_id=key,
        **more,
    )


def _plan(*placements: dict[str, Any]) -> dict[str, Any]:
    room = {
        "id": "lounge",
        "area_id": "lounge",
        "points": [[0, 0], [4, 0], [4, 4], [0, 4]],
    }
    floor = {"id": "ground", "rooms": [room], "placements": list(placements)}
    return {"floors": [floor]}


@pytest.mark.parametrize(
    "odd",
    [
        {"identifiers": {("odd", "hub", "7")}},
        {"identifiers": {("odd",)}},
        {"identifiers": {("odd", 12345)}},
        {"identifiers": {("odd", "a")}, "name": 42},
    ],
    ids=["three parts", "one part", "a number", "a number for a name"],
)
def test_an_oddly_registered_device_doesnt_break_the_list(
    hass: HomeAssistant, odd: dict[str, Any]
) -> None:
    """Home Assistant checks none of these (#1094)."""
    entry = _entry(hass, "odd")
    device = _device(hass, entry, "a", **odd)
    lamp = _device(hass, _entry(hass, "hue"), "lamp")
    found = {d["device_id"]: d for d in unplaced_devices(hass, _plan())}
    assert set(found) == {device, lamp}
    placed = {"id": "p", "device_id": device, "x": 1, "z": 1}
    assert placements_view(hass, _plan(placed))[0]["orphaned"] is False
    assert resolve_target(hass, {"device_id": device}, {})[1] is None


def test_a_stored_serial_number_that_isnt_text_doesnt_break_the_list(
    hass: HomeAssistant,
) -> None:
    """Refused when registering, but not when Home Assistant loads its file."""
    device = _device(hass, _entry(hass, "odd"), "a", name="Lamp 12345")
    entry = dr.async_get(hass).async_get(device)
    assert isinstance(entry, dr.DeviceEntry)
    object.__setattr__(entry, "serial_number", 12345)
    assert [d["name"] for d in unplaced_devices(hass, _plan())] == ["Lamp"]


def test_every_part_of_an_odd_identifier_stays_out_of_the_name(
    hass: HomeAssistant,
) -> None:
    entry = _entry(hass, "odd")
    ids = {("odd", "serial99", "unit77")}
    _device(hass, entry, "a", identifiers=ids, name="Lamp serial99 unit77")
    assert [d["name"] for d in unplaced_devices(hass, _plan())] == ["Lamp"]


def test_radios_come_from_how_each_integration_registers(hass: HomeAssistant) -> None:
    esphome = _entry(hass, "esphome")
    proxy = _device(
        hass, esphome, "proxy", connections={(dr.CONNECTION_NETWORK_MAC, MAC)}
    )
    # HA's Bluetooth integration adds its own device for a remote scanner,
    # which stands for the ESPHome one and isn't a second thing.
    scanner = _entry(
        hass,
        "bluetooth",
        source_config_entry_id=esphome.entry_id,
        source_device_id=proxy,
    )
    shadow = _device(
        hass,
        scanner,
        "shadow",
        identifiers=set(),
        connections={(dr.CONNECTION_BLUETOOTH, MAC)},
        via_device_id=proxy,
    )
    adapter = _device(
        hass,
        _entry(hass, "bluetooth"),
        "adapter",
        identifiers=set(),
        name=f"hci0 ({MAC})",
        connections={(dr.CONNECTION_BLUETOOTH, "11:22:33:44:55:66")},
    )
    ble = _device(
        hass,
        _entry(hass, "switchbot"),
        "ble",
        connections={(dr.CONNECTION_BLUETOOTH, "22:33:44:55:66:77")},
    )
    zha = _entry(hass, "zha")
    coordinator = _device(hass, zha, "zha-coordinator")
    plug = _device(hass, zha, "plug", via_device_id=coordinator)
    mqtt = _entry(hass, "mqtt")
    bridge = _device(
        hass,
        mqtt,
        "bridge",
        identifiers={("mqtt", "zigbee2mqtt_bridge_0x00124b0000000001")},
    )
    z2m = _device(
        hass,
        mqtt,
        "0x00124b0000000002",
        identifiers={("mqtt", "zigbee2mqtt_0x00124b0000000002")},
        via_device_id=bridge,
    )
    zwave = _device(hass, _entry(hass, "zwave_js"), "3245-2")
    matter = _device(hass, _entry(hass, "matter"), "thready")
    _ = _entity(
        hass,
        "matter",
        "sensor",
        "role",
        matter,
        translation_key="thread_routing_role",
        disabled_by=er.RegistryEntryDisabler.INTEGRATION,
    )

    found = {d["device_id"]: d for d in unplaced_devices(hass, _plan())}

    assert shadow not in found
    assert {key: (found[key]["kind"], found[key]["radios"]) for key in found} == {
        proxy: ("bluetooth_proxy", ["bluetooth_proxy"]),
        adapter: ("bluetooth_proxy", ["bluetooth_proxy"]),
        ble: ("other", ["bluetooth"]),
        coordinator: ("zigbee", ["zigbee"]),
        plug: ("other", ["zigbee"]),
        bridge: ("zigbee", ["zigbee"]),
        z2m: ("other", ["zigbee"]),
        zwave: ("other", ["zwave"]),
        matter: ("other", ["thread"]),
    }
    assert found[adapter]["name"] == "hci0"
    # Z2M names a device after its address until the user renames it.
    assert found[z2m]["name"] is None


def test_what_is_not_offered_or_accepted(hass: HomeAssistant) -> None:
    other = _entry(hass, "hue")
    service = _device(hass, other, "cloud", entry_type=dr.DeviceEntryType.SERVICE)
    disabled = _device(hass, other, "off", disabled_by=dr.DeviceEntryDisabler.USER)
    mine = _device(hass, _entry(hass, DOMAIN), "lounge-occupancy")
    lamp = _device(hass, other, "lamp", serial_number="SN-99887", name="Lamp SN-99887")
    light = _entity(hass, "hue", "light", "lamp", lamp)
    group = _device(
        hass,
        _entry(hass, "mqtt"),
        "zigbee2mqtt_zigbee2mqtt_1",
        manufacturer="Zigbee2MQTT",
        model="Group",
    )

    found = unplaced_devices(hass, _plan())

    assert [(d["device_id"], d["name"], d["area_id"]) for d in found] == [
        (lamp, "Lamp", None)
    ]
    for device_id, problem in (
        (service, "service"),
        (disabled, "disabled"),
        (group, "group"),
        (mine, "own devices"),
        ("nope", "No such device"),
    ):
        said = resolve_target(hass, {"device_id": device_id}, {})[1]
        assert said is not None
        assert problem in said

    assert resolve_target(hass, {"entity_id": "light.nope"}, {})[1] == "No such entity"
    said = resolve_target(
        hass, {"entity_id": light.entity_id, "device_id": service}, {}
    )[1]
    assert said == "That entity isn't on that device"
    fields, problem = resolve_target(hass, {"entity_id": light.entity_id}, {})
    assert problem is None
    assert (fields["device_id"], fields["entity_uid"]) == (lamp, light.id)
    # Back to the whole device.
    fields, problem = resolve_target(hass, {"entity_id": None}, fields)
    assert problem is None
    assert (fields["entity_id"], fields["entity_uid"]) == (None, None)


async def test_reading_placements(hass: HomeAssistant) -> None:
    entry = _entry(hass, "hue")
    sensor = _device(hass, entry, "hall sensor")
    motion = _entity(
        hass,
        "hue",
        "binary_sensor",
        "movement",
        sensor,
        original_device_class="motion",
        config_entry=entry,
    )
    plan = _plan(
        {"id": "a", "device_id": sensor, "x": 1, "y": 2.2, "z": 1},
        {
            "id": "b",
            "device_id": sensor,
            "entity_id": motion.entity_id,
            "entity_uid": motion.id,
            "x": 9,
            "y": None,
            "z": 9,
            "rotation": 0,
            "reach": 3,
        },
        {"id": "c", "device_id": "deleted", "x": 1, "y": None, "z": 1},
        {"id": "d", "entity_id": "sensor.deleted", "x": 1, "z": 1, "kind": "thread"},
        {"id": "broken", "device_id": sensor},
    )
    _ = er.async_get(hass).async_update_entity(
        motion.entity_id, new_entity_id="binary_sensor.renamed"
    )

    a, b, c, d = placements_view(hass, plan)

    assert (a["area_id"], a["kind"], a["kind_default"]) == ("lounge", "motion", True)
    assert (a["fov"], a["fov_default"], a["reach"], a["reach_default"]) == (
        110,
        True,
        7,
        True,
    )
    assert (a["rotation"], a["y"], a["orphaned"]) == (None, 2.2, False)
    assert (b["entity_id"], b["room_id"], b["area_id"]) == (
        "binary_sensor.renamed",
        None,
        None,
    )
    assert (b["rotation"], b["reach"], b["reach_default"], b["fov_default"]) == (
        0,
        3,
        False,
        True,
    )
    assert (c["orphaned"], c["kind"], c["name"], c["fov"]) == (True, None, None, None)
    assert (d["orphaned"], d["kind"], d["radios"]) == (True, "thread", ["thread"])
    # NeonPlan writes 0 for a heading nobody set.
    assert placements_view(hass, plan, source="neonplan")[1]["rotation"] is None
    # An orphan can still be moved; its target isn't checked again.
    assert (
        resolve_target(hass, {"id": "c", "x": 2}, plan["floors"][0]["placements"][2])[1]
        is None
    )

    # A deleted device leaves its placements, orphaned.
    dr.async_get(hass).async_remove_device(sensor)
    await hass.async_block_till_done()
    assert [p["orphaned"] for p in placements_view(hass, plan)] == [True] * 4


def test_a_name_loses_its_addresses(hass: HomeAssistant) -> None:
    for name, public in (
        ("Proxy aabbccddeeff", "Proxy"),
        ("shelly-a8032ab12345", "shelly"),
        ("hub [192.168.1.20]", "hub"),
        ("Sensor 00:12:4b:00:00:00:00:01", "Sensor"),
        ("Bedroom 2 lamp", "Bedroom 2 lamp"),
        ("Facade decadecade", "Facade decadecade"),
    ):
        assert public_name(name) == public


def test_500_devices_are_listed_quickly(hass: HomeAssistant) -> None:
    entry = _entry(hass, "hue")
    for n in range(500):
        device = _device(hass, entry, f"lamp {n}")
        _ = _entity(hass, "hue", "light", f"lamp_{n}", device)
        _ = _entity(
            hass,
            "hue",
            "sensor",
            f"signal_{n}",
            device,
            entity_category=er.EntityCategory.DIAGNOSTIC,
        )

    started = time.perf_counter()
    found = unplaced_devices(hass, _plan())
    listing = time.perf_counter() - started
    placed = [
        {"id": d["device_id"], "device_id": d["device_id"], "x": 1, "z": 1}
        for d in found
    ]
    started = time.perf_counter()
    view = placements_view(hass, _plan(*placed))
    reading = time.perf_counter() - started

    assert len(found) == len(view) == 500
    # A few milliseconds each on a desktop; the bound allows a slow runner.
    assert max(listing, reading) < 2, (listing, reading)


async def test_device_commands(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_read_only_access_token: str,
    tmp_path: Path,
) -> None:
    hass.config.config_dir = str(tmp_path)
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
    lamp = _device(
        hass,
        _entry(hass, "hue"),
        "lamp",
        connections={(dr.CONNECTION_NETWORK_MAC, MAC)},
        serial_number="SN-99887",
    )

    async def call(command: str, using: Any = client, **more: Any) -> dict[str, Any]:
        await using.send_json_auto_id({"type": f"{DOMAIN}/floor_plan{command}", **more})
        return await using.receive_json()

    assert (
        await call("/save_outline", area_id=area_id, points=[[0, 0], [4, 0], [4, 4]])
    )["success"]
    floor_id = (await call(""))["result"]["building"]["floors"][0]["id"]
    unplaced = (await call("/list_unplaced"))["result"]["devices"]
    assert lamp in [d["device_id"] for d in unplaced]

    new = {"device_id": lamp, "floor_id": floor_id, "x": 3, "z": 1}
    reply = await call("/save_placement", placement=new)
    placement = reply["result"]["placement"]
    assert placement["area_id"] == area_id
    reply = await call("/save_placement", placement=new)
    assert reply["error"]["message"] == "That device is already on the plan"
    reply = await call("/save_placement", placement={"id": placement["id"], "x": "NaN"})
    assert reply["error"]["code"] == "invalid_format"
    for key in ("x", "z", "y", "rotation", "fov", "reach"):
        reply = await call(
            "/save_placement", placement={"id": placement["id"], key: True}
        )
        assert reply.get("error", {}).get("code") == "invalid_format", key

    plan = await call("")
    assert "placements" not in plan["result"]["building"]["floors"][0]
    assert [p["id"] for p in plan["result"]["placements"]] == [placement["id"]]
    listed = (await call("/list_unplaced"))["result"]["devices"]
    assert lamp not in [d["device_id"] for d in listed]
    for reply in (plan["result"], unplaced, placement):
        sent = json.dumps(reply)
        assert MAC.casefold() not in sent.casefold()
        assert "SN-99887" not in sent

    lock = _entity(hass, "hue", "lock", "latch", lamp)
    reply = await call(
        "/save_placement", placement={"id": placement["id"], "tap": lock.entity_id}
    )
    assert reply["error"]["message"].startswith("A tap only works")
    bulb = _entity(hass, "hue", "switch", "relay", lamp)
    for tap in (bulb.entity_id, "info", None, bulb.entity_id):
        reply = await call(
            "/save_placement", placement={"id": placement["id"], "tap": tap}
        )
        assert reply["result"]["placement"]["tap"] == tap
    assert (await call(""))["result"]["placements"][0]["tap"] == bulb.entity_id

    # A save brings a renamed entity's stored id up to date.
    light = _entity(hass, "hue", "light", "bulb", lamp)
    reply = await call(
        "/save_placement", placement={**new, "entity_id": light.entity_id}
    )
    part = reply["result"]["placement"]["id"]
    _ = er.async_get(hass).async_update_entity(
        light.entity_id, new_entity_id="light.renamed"
    )
    assert (await call("/save_placement", placement={"id": part, "x": 2}))["success"]
    stored = await panel_floor_plan._load_building(hass)  # noqa: SLF001
    assert [
        p.get("entity_id") for p in stored["floors"][0]["placements"] if p["id"] == part
    ] == ["light.renamed"]
    assert (await call("/delete_placement", placement_id=part))["success"]

    reader = await hass_ws_client(hass, hass_read_only_access_token)
    for command, more in (
        ("/save_placement", {"placement": new}),
        ("/delete_placement", {"placement_id": placement["id"]}),
        ("/list_unplaced", {}),
    ):
        reply = await call(command, reader, **more)
        assert reply["error"]["code"] == "unauthorized"

    # While NeonPlan's plan is the source, AOD's isn't changed.
    from tests.test_data_external_plan import neonplan_store, set_up  # noqa: PLC0415

    set_up(hass)

    storage = tmp_path / ".storage"
    storage.mkdir(exist_ok=True)
    neon_file = storage / NEONPLAN.store_key
    neon = neonplan_store()
    neon["data"]["building"]["floors"][0]["placements"] = [
        {"entity_id": "light.a", "x": 1, "z": 1, "y": None, "rotation": 0}
    ]
    _ = neon_file.write_text(json.dumps(neon))
    (read,) = (await call(""))["result"]["placements"]
    assert (read["rotation"], read["id"]) == (None, "neonplan:ground:light.a")
    for command, more in (
        ("/save_placement", {"placement": new}),
        ("/delete_placement", {"placement_id": placement["id"]}),
        ("/list_unplaced", {}),
        ("/save_placements", {"placements": [{**new, "x": 1, "z": 1}]}),
        ("/remove_guesses", {}),
    ):
        reply = await call(command, **more)
        assert reply["error"]["code"] == "read_only", command
    neon_file.unlink()

    reply = await call("/delete_placement", placement_id=placement["id"])
    assert reply["success"]
    reply = await call("/delete_placement", placement_id=placement["id"])
    assert reply["error"]["code"] == "not_found"
    assert (await call(""))["result"]["placements"] == []


def _sensor(
    hass: HomeAssistant, entry: MockConfigEntry, key: str, device: str, **more: Any
) -> er.RegistryEntry:
    domain = more.pop("domain", "binary_sensor")
    return _entity(hass, entry.domain, domain, key, device, config_entry=entry, **more)


def test_a_pir_is_motion_whatever_class_it_reports(hass: HomeAssistant) -> None:
    mqtt = _entry(hass, "mqtt")
    pir = _device(hass, mqtt, "aqara", manufacturer="Aqara", model="RTCGQ11LM")
    _ = _sensor(hass, mqtt, "pir", pir, original_device_class="occupancy")
    radar = _device(hass, mqtt, "radar")
    _ = _sensor(hass, mqtt, "held", radar, original_device_class="occupancy")
    _ = _sensor(hass, mqtt, "target_distance", radar, domain="sensor")

    kinds = {d["device_id"]: d["kind"] for d in unplaced_devices(hass, _plan())}

    assert kinds == {pir: "motion", radar: "presence"}


@pytest.mark.parametrize("odd", [5, [1], {"a": 1}])
def test_one_odd_stored_value_does_not_break_the_reply(
    hass: HomeAssistant, odd: Any
) -> None:
    lamp = _device(hass, _entry(hass, "hue"), "lamp")
    at = {"x": 1, "z": 1}
    plan = _plan(
        {"id": "a", "entity_id": odd, "device_id": lamp, **at},
        {"id": "b", "device_id": odd, **at},
        {"id": "c", "entity_id": "light.x", "entity_uid": odd, "device_id": odd, **at},
        {"id": odd, "device_id": lamp, **at},
    )

    a, b, c, d = placements_view(hass, plan)

    assert (a["entity_id"], a["device_id"], a["orphaned"]) == (None, lamp, False)
    assert (b["device_id"], b["orphaned"]) == (None, True)
    assert (c["device_id"], d["id"]) == (None, None)
    assert unplaced_devices(hass, plan) == []
    # Without a usable entity id, "a" places the whole lamp.
    assert unplaced_devices(hass, _plan(plan["floors"][0]["placements"][0])) == []
    before = plan["floors"][0]["placements"][1]
    assert resolve_target(hass, {"id": "b", "entity_id": None}, before)[1] is None
    assert refreshed(hass, plan)["floors"][0]["placements"][0]["device_id"] == lamp


def test_a_renamed_then_disabled_entity_can_still_be_moved(
    hass: HomeAssistant,
) -> None:
    hue = _entry(hass, "hue")
    lamp = _device(hass, hue, "lamp")
    light = _sensor(hass, hue, "bulb", lamp, domain="light")
    plan = _plan(
        {
            "id": "a",
            "device_id": lamp,
            "entity_id": light.entity_id,
            "entity_uid": light.id,
            "x": 1,
            "z": 1,
        }
    )
    registry = er.async_get(hass)
    _ = registry.async_update_entity(
        light.entity_id,
        new_entity_id="light.renamed",
        disabled_by=er.RegistryEntryDisabler.USER,
    )

    fresh = refreshed(hass, plan)
    before = fresh["floors"][0]["placements"][0]

    assert before["entity_id"] == "light.renamed"
    assert plan["floors"][0]["placements"][0]["entity_id"] == light.entity_id
    # The page sends the name it was given.
    given = {"id": "a", "entity_id": "light.renamed", "x": 2}
    assert resolve_target(hass, given, before)[1] is None


def test_names_and_models_lose_what_the_device_is_known_by(
    hass: HomeAssistant,
) -> None:
    hue = _entry(hass, "hue")
    device = _device(
        hass,
        hue,
        "XY4471",
        name="Lamp",
        manufacturer="Acme XY4471",
        model="Bulb SN-99887",
        serial_number="SN-99887",
    )
    named = _sensor(
        hass, hue, "bulb", device, domain="light", original_name="Glow SN-99887"
    )
    other = _sensor(
        hass, hue, "strip", device, domain="light", original_name="Strip XY4471"
    )
    hass.states.async_set("sensor.loose", "1", {"friendly_name": f"Loose {MAC}"})
    at = {"x": 1, "z": 1}
    plan = _plan(
        {"id": "a", "entity_id": named.entity_id, "device_id": device, **at},
        {"id": "b", "entity_id": other.entity_id, "device_id": device, **at},
        {"id": "c", "entity_id": "sensor.loose", **at},
    )

    assert [p["name"] for p in placements_view(hass, plan)] == [
        # With the device's name, as Home Assistant shows an entity.
        "Lamp Glow",
        "Lamp Strip",
        "Loose",
    ]
    (listed,) = unplaced_devices(hass, _plan())
    assert (listed["manufacturer"], listed["model"]) == ("Acme", "Bulb")


def test_only_working_entities_say_what_a_device_is(hass: HomeAssistant) -> None:
    hue = _entry(hass, "hue")
    device = _device(hass, hue, "thing")
    _ = _sensor(
        hass,
        hue,
        "glow",
        device,
        domain="light",
        entity_category=er.EntityCategory.CONFIG,
    )
    _ = _sensor(
        hass,
        hue,
        "eye",
        device,
        domain="camera",
        disabled_by=er.RegistryEntryDisabler.USER,
    )

    assert [d["kind"] for d in unplaced_devices(hass, _plan())] == ["other"]


def test_a_placement_says_what_its_device_is_made_of(hass: HomeAssistant) -> None:
    """Disabled and hidden entities too: the page never gets the disabled ones."""
    hue = _entry(hass, "hue")
    device = _device(hass, hue, "opener")
    relay = _sensor(hass, hue, "relay", device, domain="switch")
    _ = _sensor(
        hass,
        hue,
        "latch",
        device,
        domain="lock",
        disabled_by=er.RegistryEntryDisabler.USER,
    )
    _ = _sensor(
        hass,
        hue,
        "contact",
        device,
        domain="binary_sensor",
        original_device_class="garage_door",
        hidden_by=er.RegistryEntryHider.USER,
    )
    at = {"x": 1, "z": 1}
    plan = _plan(
        {"id": "a", "device_id": device, **at},
        {"id": "b", "entity_id": relay.entity_id, **at},
        {"id": "c", "entity_id": "sensor.loose", **at},
    )

    whole, placed, loose = placements_view(hass, plan)

    assert whole["made_of"] == [
        ["binary_sensor", "garage_door", None],
        ["lock", None, None],
        ["switch", None, None],
    ]
    assert placed["made_of"] == whole["made_of"]
    assert loose["made_of"] == []


def test_the_switch_behind_switch_as_x_is_not_part_of_its_device(
    hass: HomeAssistant,
) -> None:
    hue = _entry(hass, "hue")
    device = _device(hass, hue, "relay")
    _ = _sensor(
        hass,
        hue,
        "source",
        device,
        domain="switch",
        hidden_by=er.RegistryEntryHider.INTEGRATION,
    )
    wrapper = _entry(hass, "switch_as_x")
    _ = _entity(hass, "switch_as_x", "light", "wrapper", device, config_entry=wrapper)
    plan = _plan({"id": "a", "device_id": device, "x": 1, "z": 1})

    assert placements_view(hass, plan)[0]["made_of"] == [["light", None, None]]


def test_the_parents_sensors_and_a_users_class_count(hass: HomeAssistant) -> None:
    hue = _entry(hass, "hue")
    controller = _device(hass, hue, "controller")
    contact = _sensor(
        hass, hue, "contact", controller, original_device_class="garage_door"
    )
    _ = _sensor(hass, hue, "other", controller, domain="lock")
    relay = _device(hass, hue, "relay", via_device_id=controller)
    _ = _sensor(hass, hue, "coil", relay, domain="switch")
    plan = _plan({"id": "a", "device_id": relay, "x": 1, "z": 1})

    # The parent's binary sensors only, not the rest of it.
    assert placements_view(hass, plan)[0]["made_of"] == [
        ["binary_sensor", "garage_door", None],
        ["switch", None, None],
    ]
    _ = er.async_get(hass).async_update_entity(contact.entity_id, device_class="window")
    assert placements_view(hass, plan)[0]["made_of"][0][1] == "window"
    # The user's class on one of the device's own, too.
    own = _sensor(hass, hue, "own", relay, original_device_class="problem")
    _ = er.async_get(hass).async_update_entity(own.entity_id, device_class="lock")
    assert ["binary_sensor", "lock", None] in placements_view(hass, plan)[0]["made_of"]


@pytest.mark.parametrize(
    ("platform", "hidden_by"),
    [
        # Hidden by the user beside a switch_as_x entity: not the one it hid.
        ("switch_as_x", er.RegistryEntryHider.USER),
        # Hidden by an integration with no switch_as_x on the device.
        ("hue", er.RegistryEntryHider.INTEGRATION),
    ],
)
def test_any_other_hidden_switch_counts(
    hass: HomeAssistant, platform: str, hidden_by: er.RegistryEntryHider
) -> None:
    hue = _entry(hass, "hue")
    device = _device(hass, hue, "relay")
    _ = _sensor(hass, hue, "coil", device, domain="switch", hidden_by=hidden_by)
    wrapper = _entry(hass, platform) if platform != "hue" else hue
    _ = _entity(hass, platform, "light", "lamp", device, config_entry=wrapper)
    plan = _plan({"id": "a", "device_id": device, "x": 1, "z": 1})

    assert ["switch", None, None] in placements_view(hass, plan)[0]["made_of"]


def test_the_main_light_is_the_one_without_a_name(hass: HomeAssistant) -> None:
    hue = _entry(hass, "hue")
    device = _device(hass, hue, "lamp")
    main = _sensor(hass, hue, "lamp", device, domain="light", has_entity_name=True)
    led = _sensor(
        hass,
        hue,
        "led",
        device,
        domain="light",
        has_entity_name=True,
        original_name="Status LED",
    )
    plan = _plan({"id": "a", "device_id": device, "x": 1, "z": 1})

    def main_light() -> Any:
        return placements_view(hass, plan)[0]["main_light"]

    assert main_light() == main.entity_id
    registry = er.async_get(hass)
    registry.async_remove(main.entity_id)
    assert main_light() is None
    # One that only has no name because it doesn't follow the convention.
    _ = _sensor(hass, hue, "old", device, domain="light")
    assert main_light() is None
    _ = registry.async_update_entity(led.entity_id, name="Renamed")
    assert main_light() is None


def _opener(hass: HomeAssistant) -> tuple[str, dict[str, er.RegistryEntry]]:
    """A relay device with a lock, and another device's switch."""
    hue = _entry(hass, "hue")
    device = _device(hass, hue, "opener")
    other = _device(hass, hue, "other")
    made = {
        "relay": _sensor(hass, hue, "relay", device, domain="switch"),
        "latch": _sensor(hass, hue, "latch", device, domain="lock"),
        "off": _sensor(
            hass,
            hue,
            "off",
            device,
            domain="switch",
            disabled_by=er.RegistryEntryDisabler.USER,
        ),
        "hid": _sensor(
            hass,
            hue,
            "hid",
            device,
            domain="switch",
            hidden_by=er.RegistryEntryHider.USER,
        ),
        "elsewhere": _sensor(hass, hue, "elsewhere", other, domain="switch"),
    }
    return device, made


def test_a_tap_is_one_of_the_devices_own_things_to_switch(
    hass: HomeAssistant,
) -> None:
    device, made = _opener(hass)
    before = {"id": "a", "device_id": device}
    relay = made["relay"]

    for tap in (None, "info"):
        assert resolve_tap(hass, {"tap": tap}, before) == (
            {"tap": tap, "tap_uid": None},
            None,
        )
    assert resolve_tap(hass, {"tap": relay.entity_id}, before) == (
        {"tap": relay.entity_id, "tap_uid": relay.id},
        None,
    )
    for name, problem in (
        ("latch", "only works"),
        ("off", "disabled"),
        ("hid", "hidden"),
        ("elsewhere", "isn't on this device"),
    ):
        said = resolve_tap(hass, {"tap": made[name].entity_id}, before)[1]
        assert said is not None, name
        assert problem in said, name
    assert resolve_tap(hass, {"tap": "switch.nothing"}, before)[1] == "No such entity"


def test_a_tap_never_takes_our_own_or_another_domain(hass: HomeAssistant) -> None:
    device, _ = _opener(hass)
    ours = _entry(hass, DOMAIN)
    own = _sensor(hass, ours, "mine", device, domain="switch")
    before = {"id": "a", "device_id": device}

    said = resolve_tap(hass, {"tap": own.entity_id}, before)[1]
    assert said is not None
    assert "own entities" in said
    # One that reached the store some other way is told as lost.
    latch = er.async_get(hass).async_get_entity_id("lock", "hue", "latch")
    plan = _plan({"id": "a", "device_id": device, "x": 1, "z": 1, "tap": latch})
    view = placements_view(hass, plan)[0]
    assert (view["tap"], view["tap_lost"]) == ("info", True)


def test_a_tap_is_forgotten_with_what_it_was_chosen_for(hass: HomeAssistant) -> None:
    device, made = _opener(hass)
    before = {"id": "a", "device_id": device, "tap": made["relay"].entity_id}

    assert resolve_tap(hass, {"x": 2}, before) == ({"x": 2}, None)
    fields = resolve_tap(hass, {"device_id": "another"}, before)[0]
    assert (fields["tap"], fields["tap_uid"]) == (None, None)


def test_a_tap_follows_a_rename_and_never_falls_back_to_automatic(
    hass: HomeAssistant,
) -> None:
    device, made = _opener(hass)
    registry = er.async_get(hass)
    relay = made["relay"]
    placement = {
        "id": "a",
        "device_id": device,
        "x": 1,
        "z": 1,
        "tap": relay.entity_id,
        "tap_uid": relay.id,
    }

    def told(**more: Any) -> tuple[Any, Any]:
        view = placements_view(hass, _plan(placement), **more)[0]
        return view["tap"], view["tap_lost"]

    assert told() == (relay.entity_id, False)
    # NeonPlan's plan holds no choice, and the public document gets none.
    assert told(source="neonplan") == (None, False)
    view = placements_view(hass, _plan(placement))
    building = {"floors": [], "settings": {}}
    assert "tap" not in json.dumps(
        plan_document(building, [], view, source="aod")["placements"]
    )

    _ = registry.async_update_entity(relay.entity_id, new_entity_id="switch.gate")
    assert told() == ("switch.gate", False)
    stored = refreshed(hass, _plan(placement))["floors"][0]["placements"][0]
    assert stored["tap"] == "switch.gate"

    other = dr.async_get(hass).async_get_device(identifiers={("hue", "other")})
    assert other is not None
    for change in (
        {"disabled_by": er.RegistryEntryDisabler.USER},
        {"hidden_by": er.RegistryEntryHider.USER},
        {"device_id": other.id},
    ):
        _ = registry.async_update_entity("switch.gate", **change)
        assert told() == ("info", True), change
        _ = registry.async_update_entity(
            "switch.gate", disabled_by=None, hidden_by=None, device_id=device
        )
    registry.async_remove("switch.gate")
    # Another entity taking the name isn't the one chosen.
    taker = _sensor(hass, _entry(hass, "zha"), "taker", device, domain="switch")
    _ = registry.async_update_entity(taker.entity_id, new_entity_id="switch.gate")
    placement["tap"] = "switch.gate"
    assert told() == ("info", True)


def test_a_tap_cleared_leaves_no_trace_of_the_choice() -> None:
    building = _plan(
        {
            "id": "a",
            "device_id": "d",
            "x": 1,
            "z": 1,
            "estimated": True,
            "tap": "switch.a",
            "tap_uid": "u",
        }
    )

    plan, placement, _ = set_placement(
        building, {"id": "a", "tap": None, "tap_uid": None}
    )

    assert placement is not None
    assert "tap" not in plan["floors"][0]["placements"][0]
    assert "tap_uid" not in plan["floors"][0]["placements"][0]
    # Choosing isn't moving: the position is still a guess.
    assert plan["floors"][0]["placements"][0]["estimated"] is True


def test_the_pages_tap_domains_are_the_servers() -> None:
    source = Path(
        "custom_components/area_occupancy/frontend/panel/live-devices.js"
    ).read_text(encoding="utf-8")
    actions = source.split("export const TAP_ACTIONS = {")[1].split("};")[0]

    assert set(re.findall(r"(\w+):", actions)) == TAP_DOMAINS


def test_the_pages_tap_rule_is_tried_on_every_platform() -> None:
    """A platform Home Assistant adds must be added to the JavaScript's list."""
    source = Path("tests/frontend/live_devices.test.mjs").read_text(encoding="utf-8")
    listed = source.split("const DOMAINS = (")[1].split(").split(")[0]

    assert set(Platform) <= set(re.findall(r"[a-z_]+", listed))


def test_the_entitys_own_area_wins(hass: HomeAssistant) -> None:
    hue = _entry(hass, "hue")
    hall = ar.async_get(hass).async_create("Hall").id
    porch = ar.async_get(hass).async_create("Porch").id
    device = _device(hass, hue, "lamp")
    _ = dr.async_get(hass).async_update_device(device, area_id=hall)
    light = _sensor(hass, hue, "bulb", device, domain="light", original_name="Bulb")
    _ = er.async_get(hass).async_update_entity(light.entity_id, area_id=porch)
    plan = _plan({"id": "a", "entity_id": light.entity_id, "x": 1, "z": 1})

    assert placements_view(hass, plan)[0]["ha_area_id"] == porch


def test_an_entity_that_is_not_a_thing_is_refused(hass: HomeAssistant) -> None:
    mine = _entity(hass, DOMAIN, "sensor", "probability", None)
    off = _entity(
        hass,
        "hue",
        "light",
        "off",
        None,
        disabled_by=er.RegistryEntryDisabler.USER,
    )
    for entity, problem in ((mine, "own entities"), (off, "disabled")):
        said = resolve_target(hass, {"entity_id": entity.entity_id}, {})[1]
        assert said is not None
        assert problem in said


def test_a_bluetooth_stand_in_is_the_device_it_stands_for(
    hass: HomeAssistant,
) -> None:
    esphome = _entry(hass, "esphome")
    proxy = _device(hass, esphome, "proxy")
    scanner = _entry(
        hass,
        "bluetooth",
        source_config_entry_id=esphome.entry_id,
        source_device_id=proxy,
    )
    shadow = _device(hass, scanner, "shadow", via_device_id=proxy)

    said = resolve_target(hass, {"device_id": shadow}, {})[1]
    assert said is not None
    assert "Bluetooth" in said
    # One placed before the two could be told apart still counts.
    old = {"id": "a", "device_id": shadow, "x": 1, "z": 1}
    assert unplaced_devices(hass, _plan(old)) == []


def test_a_device_with_one_entity_placed_names_it(hass: HomeAssistant) -> None:
    hue = _entry(hass, "hue")
    lamp = _device(hass, hue, "lamp")
    light = _sensor(hass, hue, "bulb", lamp, domain="light")
    plan = _plan({"id": "a", "entity_id": light.entity_id, "x": 1, "z": 1})

    (listed,) = unplaced_devices(hass, plan)

    assert listed["placed_entities"] == [light.entity_id]


def test_neonplans_placements_get_ids_on_read(hass: HomeAssistant) -> None:
    at = {"x": 1, "z": 1, "rotation": 0}
    plan = _plan(
        {"entity_id": "light.a", **at},
        {"entity_id": "light.a", **at},
        {"entity_id": "light.b", **at},
    )
    before = json.dumps(plan)

    view = placements_view(hass, plan, source="neonplan")

    assert [p["id"] for p in view] == [
        "neonplan:ground:light.a",
        "neonplan:ground:light.a#2",
        "neonplan:ground:light.b",
    ]
    assert json.dumps(plan) == before
    assert [p["rotation"] for p in view] == [None] * 3
    assert [p["id"] for p in placements_view(hass, plan)] == [None] * 3


async def test_two_saves_at_once_keep_both(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    tmp_path: Path,
) -> None:
    hass.config.config_dir = str(tmp_path)
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
    hue = _entry(hass, "hue")
    lamps = [_device(hass, hue, key) for key in ("one", "two")]
    await client.send_json_auto_id(
        {
            "type": f"{DOMAIN}/floor_plan/save_outline",
            "area_id": area_id,
            "points": [[0, 0], [4, 0], [4, 4]],
        }
    )
    assert (await client.receive_json())["success"]
    load_building = panel_floor_plan._load_building  # noqa: SLF001

    async def slow(hass: HomeAssistant) -> dict[str, Any]:
        building = await load_building(hass)
        await asyncio.sleep(0.05)
        return building

    floor_id = (await load_building(hass))["floors"][0]["id"]
    with patch.object(panel_floor_plan, "_load_building", slow):
        for lamp in lamps:
            await client.send_json_auto_id(
                {
                    "type": f"{DOMAIN}/floor_plan/save_placement",
                    "placement": {
                        "device_id": lamp,
                        "floor_id": floor_id,
                        "x": 1,
                        "z": 1,
                    },
                }
            )
        for _ in lamps:
            assert (await client.receive_json())["success"]

    placed = (await load_building(hass))["floors"][0]["placements"]
    assert sorted(p["device_id"] for p in placed) == sorted(lamps)


async def test_placing_many_at_once_and_guessed_positions(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    hass_read_only_access_token: str,
    tmp_path: Path,
) -> None:
    """Auto-place's save, the guesses' mark and their removal (#936)."""
    hass.config.config_dir = str(tmp_path)
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
    hue = _entry(hass, "hue")
    one, two = (_device(hass, hue, key) for key in ("one", "two"))

    async def call(command: str, using: Any = client, **more: Any) -> dict[str, Any]:
        await using.send_json_auto_id({"type": f"{DOMAIN}/floor_plan{command}", **more})
        return await using.receive_json()

    async def placed() -> dict[str, dict[str, Any]]:
        return {p["device_id"]: p for p in (await call(""))["result"]["placements"]}

    assert (
        await call("/save_outline", area_id=area_id, points=[[0, 0], [4, 0], [4, 4]])
    )["success"]
    floor_id = (await call(""))["result"]["building"]["floors"][0]["id"]
    guess = {"floor_id": floor_id, "x": 3, "z": 1, "estimated": True}
    batch = [{"device_id": device, **guess} for device in (one, one, "nothing", two)]
    reply = (await call("/save_placements", placements=batch))["result"]
    assert reply["refused"] == [
        {"device_id": one, "reason": "That device is already on the plan"},
        {"device_id": "nothing", "reason": "No such device"},
    ]
    now = await placed()
    assert [now[one]["id"], now[two]["id"]] == reply["ids"]
    assert now[one]["estimated"] is True

    # A height says nothing about where it is; a move, or "it's right", does.
    await call("/save_placement", placement={"id": now[one]["id"], "y": 2})
    assert (await placed())[one]["estimated"] is True
    await call("/save_placement", placement={"id": now[one]["id"], "x": 2})
    await call("/save_placement", placement={"id": now[two]["id"], "estimated": False})
    after = await placed()
    assert [after[d]["estimated"] for d in (one, two)] == [False, False]
    stored = await panel_floor_plan._load_building(hass)  # noqa: SLF001
    assert not [p for p in stored["floors"][0]["placements"] if "estimated" in p]

    # A bulk save brings a renamed entity's stored id up to date too.
    three = _device(hass, hue, "three")
    light = _entity(hass, "hue", "light", "bulb", three)
    part = {"device_id": three, "entity_id": light.entity_id, **guess}
    assert (await call("/save_placement", placement=part))["success"]
    _ = er.async_get(hass).async_update_entity(
        light.entity_id, new_entity_id="light.renamed"
    )
    four = _device(hass, hue, "four")
    assert (await call("/save_placements", placements=[{"device_id": four, **guess}]))[
        "success"
    ]
    stored = await panel_floor_plan._load_building(hass)  # noqa: SLF001
    assert "light.renamed" in [
        p.get("entity_id") for p in stored["floors"][0]["placements"]
    ]

    reader = await hass_ws_client(hass, hass_read_only_access_token)
    for command, more in (
        ("/save_placements", {"placements": batch}),
        ("/remove_guesses", {}),
    ):
        answer = await call(command, reader, **more)
        assert answer["error"]["code"] == "unauthorized"


async def test_removing_guesses_keeps_what_anyone_has_touched(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    tmp_path: Path,
) -> None:
    """Only a guess nobody has said anything about goes (#936)."""
    hass.config.config_dir = str(tmp_path)
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    area_id = coordinator.areas[coordinator.get_area_names()[0]].config.area_id
    hue = _entry(hass, "hue")

    async def call(command: str, **more: Any) -> dict[str, Any]:
        await client.send_json_auto_id(
            {"type": f"{DOMAIN}/floor_plan{command}", **more}
        )
        return await client.receive_json()

    assert (
        await call("/save_outline", area_id=area_id, points=[[0, 0], [9, 0], [9, 9]])
    )["success"]
    floor_id = (await call(""))["result"]["building"]["floors"][0]["id"]
    said = {
        "y": 1,
        "kind": "light",
        "rotation": 90,
        "fov": 100,
        "reach": 3,
        "tap": "info",
    }
    names = ["untouched", "confirmed", "moved", "sure", *said]
    devices = {name: _device(hass, hue, name) for name in names}
    batch = [
        {
            "device_id": device,
            "floor_id": floor_id,
            "x": 3 + i / 2,
            "z": 1,
            "estimated": name != "sure",
        }
        for i, (name, device) in enumerate(devices.items())
    ]
    ids = dict(
        zip(
            names,
            (await call("/save_placements", placements=batch))["result"]["ids"],
            strict=True,
        )
    )
    await call(
        "/save_placement", placement={"id": ids["confirmed"], "estimated": False}
    )
    await call("/save_placement", placement={"id": ids["moved"], "x": 4})
    for name, value in said.items():
        await call("/save_placement", placement={"id": ids[name], name: value})

    reply = await call("/remove_guesses")
    assert reply["result"]["placement_ids"] == [ids["untouched"]]
    left = {p["id"] for p in (await call(""))["result"]["placements"]}
    assert left == set(ids.values()) - {ids["untouched"]}
    assert (await call("/remove_guesses"))["result"]["placement_ids"] == []


async def test_bulk_commands_have_a_limit_a_lock_and_refuse_neonplan(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
    tmp_path: Path,
) -> None:
    """A thousand at most, one writer at a time, and only on AOD's own plan."""
    hass.config.config_dir = str(tmp_path)
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    one = {"device_id": "d", "floor_id": "f", "x": 1, "z": 1}

    async def call(command: str, **more: Any) -> dict[str, Any]:
        await client.send_json_auto_id(
            {"type": f"{DOMAIN}/floor_plan{command}", **more}
        )
        return await client.receive_json()

    too_many = await call("/save_placements", placements=[one] * 1001)
    assert too_many["error"]["code"] == "invalid_format"
    assert (await call("/save_placements", placements=[one] * 1000))["success"]

    lock = panel_floor_plan._floor_plan_lock(hass)  # noqa: SLF001
    for command, more in (
        ("/save_placements", {"placements": [one]}),
        ("/remove_guesses", {}),
    ):
        async with lock:
            await client.send_json_auto_id(
                {"type": f"{DOMAIN}/floor_plan{command}", **more}
            )
            waiting = asyncio.ensure_future(client.receive_json())
            done, _ = await asyncio.wait([waiting], timeout=0.2)
            assert not done, f"{command} didn't wait for the lock"
        assert (await waiting)["success"]
