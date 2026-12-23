"""Finding the Bermuda devices people could carry, without Bermuda (#1075)."""

from typing import Any

from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.data.bermuda import (
    CarriedDevice,
    area_id_from_state,
    carried_device_candidates,
)
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import device_registry as dr, entity_registry as er


def add_device(
    hass: HomeAssistant,
    uid: str,
    name: str,
    *,
    area: str | None = "kitchen",
    sensor_disabled: bool = False,
    tracker_disabled: bool = False,
) -> tuple[dr.DeviceEntry, str, str]:
    """A device as Bermuda registers it; returns it, its sensor and tracker."""
    entry = MockConfigEntry(domain="bermuda")
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={("bermuda", uid)}, name=name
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
    if area is not None:
        hass.states.async_set(ids[uid], area.title(), {"area_id": area})
    return device, ids[uid], ids["device_tracker"]


def test_nothing_without_bermuda(hass: HomeAssistant) -> None:
    assert carried_device_candidates(hass) == []


def test_renames_are_followed_and_the_person_linked(hass: HomeAssistant) -> None:
    device, sensor, tracker = add_device(hass, "aa", "Sam's watch")
    entities = er.async_get(hass)
    entities.async_update_entity(sensor, new_entity_id="sensor.wrist")
    entities.async_update_entity(tracker, new_entity_id="device_tracker.blue")
    dr.async_get(hass).async_update_device(device.id, name_by_user="Watch")
    hass.states.async_set("sensor.wrist", "Study", {"area_id": "study"})
    hass.states.async_set(
        "person.sam", "home", {"device_trackers": ["device_tracker.blue"]}
    )

    assert carried_device_candidates(hass) == [
        CarriedDevice(device.id, "Watch", "sensor.wrist", "study", "person.sam")
    ]


def test_disabled_entities(hass: HomeAssistant) -> None:
    phone, _, _ = add_device(hass, "aa", "Phone", sensor_disabled=True)
    tag, sensor, _ = add_device(hass, "bb", "Tag", tracker_disabled=True)
    found = carried_device_candidates(hass)
    assert [(d.device_id, d.area_sensor, d.area_id) for d in found] == [
        (phone.id, None, None),
        (tag.id, sensor, "kitchen"),
    ]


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
