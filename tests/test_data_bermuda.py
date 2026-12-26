"""Finding the Bermuda devices people could carry, without Bermuda (#1075)."""

from typing import Any
from unittest.mock import patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.integrations.bermuda.devices import (
    CarriedDevice,
    area_id_from_state,
    carried_device_candidates,
)
from homeassistant.config_entries import ConfigEntryDisabler, ConfigEntryState
from homeassistant.core import CoreState, HomeAssistant, State
from homeassistant.helpers import device_registry as dr, entity_registry as er


def add_device(
    hass: HomeAssistant,
    uid: str,
    name: str,
    *,
    area: str | None = "kitchen",
    sensor_disabled: bool = False,
    tracker_disabled: bool = False,
    identifier: tuple[str, str] | None = None,
) -> tuple[dr.DeviceEntry, str, str]:
    """A device as Bermuda registers it; returns it, its sensor and tracker."""
    entry = MockConfigEntry(domain="bermuda", state=ConfigEntryState.LOADED)
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={identifier or ("bermuda", uid)},
        name=name,
    )
    entities = er.async_get(hass)
    ids: dict[str, str] = {}
    for domain, unique_id, disabled in (
        ("sensor", uid, sensor_disabled),
        ("sensor", f"{uid}_floor", False),
        ("device_tracker", uid, tracker_disabled),
    ):
        ids[unique_id if domain == "sensor" else domain] = entities.async_get_or_create(
            domain,
            "bermuda",
            unique_id,
            config_entry=entry,
            device_id=device.id,
            disabled_by=er.RegistryEntryDisabler.USER if disabled else None,
        ).entity_id
    if not sensor_disabled:
        hass.states.async_set(
            ids[uid], area.title() if area else "unknown", {"area_id": area}
        )
    return device, ids[uid], ids["device_tracker"]


def test_nothing_without_bermuda(hass: HomeAssistant) -> None:
    assert carried_device_candidates(hass) == []


def test_renames_are_followed_and_the_person_linked(hass: HomeAssistant) -> None:
    device, sensor, tracker = add_device(hass, "AA", "Sam's watch")
    entities = er.async_get(hass)
    entities.async_update_entity(sensor, new_entity_id="sensor.wrist")
    entities.async_update_entity(tracker, new_entity_id="device_tracker.blue")
    dr.async_get(hass).async_update_device(device.id, name_by_user="Watch")
    hass.states.async_set("sensor.wrist", "Study", {"area_id": "study"})
    hass.states.async_set(
        "person.sam", "home", {"device_trackers": ["device_tracker.blue"]}
    )

    assert carried_device_candidates(hass) == [
        CarriedDevice(
            device_id=device.id,
            address="aa",
            name="Watch",
            named=True,
            area_sensor="sensor.wrist",
            area_id="study",
            people=("person.sam",),
            status="present",
        )
    ]


def test_disabled_entities(hass: HomeAssistant) -> None:
    phone, _, _ = add_device(hass, "aa", "Phone", sensor_disabled=True)
    tag, sensor, _ = add_device(hass, "bb", "Tag", tracker_disabled=True)
    found = carried_device_candidates(hass)
    assert [(d.device_id, d.area_sensor, d.area_id) for d in found] == [
        (phone.id, None, None),
        (tag.id, sensor, "kitchen"),
    ]


def test_a_sensor_turned_off(hass: HomeAssistant) -> None:
    _, sensor, _ = add_device(hass, "aa", "Sam's watch")
    er.async_get(hass).async_update_entity(
        sensor, disabled_by=er.RegistryEntryDisabler.USER
    )

    (device,) = carried_device_candidates(hass)

    assert (device.status, device.area_sensor) == ("sensor_off", None)


async def test_bermuda_turned_off_is_not_a_sensor_turned_off(
    hass: HomeAssistant,
) -> None:
    _, sensor, _ = add_device(hass, "aa", "Sam's watch")
    (entry,) = hass.config_entries.async_entries("bermuda")
    with patch.object(hass.config_entries, "async_reload"):
        await hass.config_entries.async_set_disabled_by(
            entry.entry_id, ConfigEntryDisabler.USER
        )
    await hass.async_block_till_done()
    registered = er.async_get(hass).async_get(sensor)
    assert registered is not None
    assert registered.disabled

    (device,) = carried_device_candidates(hass)

    assert (device.status, device.area_sensor) == ("waiting", None)


def test_scanners_and_global_sensors_are_not_devices(hass: HomeAssistant) -> None:
    entry = MockConfigEntry(domain="bermuda")
    entry.add_to_hass(hass)
    proxy = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={("bermuda", "proxy")}
    )
    entities = er.async_get(hass)
    # A scanner has Bermuda entities but no tracker; the totals have no pair.
    entities.async_get_or_create("number", "bermuda", "proxy", device_id=proxy.id)
    entities.async_get_or_create("sensor", "bermuda", "proxy", device_id=proxy.id)
    entities.async_get_or_create(
        "sensor", "bermuda", "BERMUDA_GLOBAL_PROXY_COUNT", device_id=proxy.id
    )
    # Another integration's tracker and sensor sharing an id aren't Bermuda's.
    for domain in ("sensor", "device_tracker"):
        entities.async_get_or_create(domain, "other", "cc", device_id=proxy.id)
    assert carried_device_candidates(hass) == []


def test_area_from_state() -> None:
    def state(value: str, **attributes: Any) -> State:
        return State("sensor.area", value, attributes)

    assert area_id_from_state(state("Study", area_id="study")) == "study"
    assert area_id_from_state(state("unknown", area_id="study")) is None
    assert area_id_from_state(state("unavailable")) is None
    assert area_id_from_state(state("Nowhere", area_id=None)) is None
    assert area_id_from_state(None) is None


def add_private_ble(hass: HomeAssistant, irk: str) -> str:
    """Private BLE Device's own entry for a phone; returns its tracker."""
    entry = MockConfigEntry(domain="private_ble_device")
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={("private_ble_device", irk)}
    )
    return (
        er.async_get(hass)
        .async_get_or_create(
            "device_tracker",
            "private_ble_device",
            irk,
            config_entry=entry,
            device_id=device.id,
            disabled_by=er.RegistryEntryDisabler.USER,
        )
        .entity_id
    )


@pytest.mark.parametrize("private_first", [True, False])
def test_owner_found_across_separate_device_entries(
    hass: HomeAssistant, private_first: bool
) -> None:
    identifier = ("private_ble_device", "irk1")
    if private_first:
        tracker = add_private_ble(hass, "irk1")
    phone, _, _ = add_device(hass, "irk1", "Phone", identifier=identifier)
    if not private_first:
        tracker = add_private_ble(hass, "irk1")
    owner = er.async_get(hass).async_get(tracker)
    assert owner is not None and owner.device_id != phone.id
    for person in ("person.sam", "person.alex"):
        hass.states.async_set(person, "home", {"device_trackers": [tracker]})

    (found,) = carried_device_candidates(hass)
    assert found.device_id == phone.id
    assert found.people == ("person.alex", "person.sam")


def test_owner_found_on_one_merged_device_entry(hass: HomeAssistant) -> None:
    phone, _, _ = add_device(
        hass, "irk1", "Phone", identifier=("private_ble_device", "irk1")
    )
    other = er.async_get(hass).async_get_or_create(
        "device_tracker", "private_ble_device", "irk1", device_id=phone.id
    )
    hass.states.async_set("person.sam", "home", {"device_trackers": [other.entity_id]})
    (found,) = carried_device_candidates(hass)
    assert found.people == ("person.sam",)


def test_a_tracker_without_an_area_sensor_is_not_a_device(
    hass: HomeAssistant,
) -> None:
    entry = MockConfigEntry(domain="bermuda")
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={("bermuda", "aa")}
    )
    entities = er.async_get(hass)
    entities.async_get_or_create("device_tracker", "bermuda", "aa", device_id=device.id)
    entities.async_get_or_create("sensor", "bermuda", "aa_floor", device_id=device.id)
    assert carried_device_candidates(hass) == []


def test_a_receiver_bluetooth_knows_is_left_out(hass: HomeAssistant) -> None:
    mac = (dr.CONNECTION_BLUETOOTH, "AA:BB:CC:DD:EE:FF")
    adapter = MockConfigEntry(domain="bluetooth")
    adapter.add_to_hass(hass)
    dr.async_get(hass).async_get_or_create(
        config_entry_id=adapter.entry_id, connections={mac}
    )
    proxy, _, _ = add_device(hass, "aa", "Proxy")
    dr.async_get(hass).async_update_device(proxy.id, merge_connections={mac})
    assert carried_device_candidates(hass) == []


def test_missing_and_waiting(hass: HomeAssistant) -> None:
    _, sensor, _ = add_device(hass, "aa", "Phone")

    def found() -> tuple[str, str | None]:
        (device,) = carried_device_candidates(hass)
        return device.status, device.area_id

    hass.states.async_remove(sensor)
    assert found() == ("missing", None)
    hass.states.async_set(sensor, "unavailable", {"restored": True})
    assert found() == ("missing", None)
    hass.states.async_set(sensor, "unavailable")
    assert found() == ("waiting", None)
    hass.states.async_set(sensor, "unknown")
    assert found() == ("present", None)

    hass.states.async_remove(sensor)
    hass.set_state(CoreState.starting)
    assert found() == ("waiting", None)
    hass.set_state(CoreState.running)
    (entry,) = hass.config_entries.async_entries("bermuda")
    entry.mock_state(hass, ConfigEntryState.SETUP_RETRY)
    assert found() == ("waiting", None)
