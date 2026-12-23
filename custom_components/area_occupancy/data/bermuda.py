"""The Bermuda devices a person could carry, read from Home Assistant (#1075).

Only registries and states are read; Bermuda itself is never imported, so
without it there is simply nothing to find.

Bermuda gives each device it tracks an "Area" sensor and a ``device_tracker``
that share one unique id (the device's own, with no suffix). That pairing is
what marks a device here. Its global sensors and its scanners have no such
pair, and names and entity ids are never parsed, as people rename them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.helpers import device_registry as dr, entity_registry as er

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, State

BERMUDA_PLATFORM = "bermuda"


@dataclass(frozen=True, slots=True)
class CarriedDevice:
    """A device Bermuda tracks, which someone might carry."""

    device_id: str
    name: str
    area_sensor: str | None
    """The "Area" sensor's entity id, or None while it is disabled."""
    area_id: str | None
    """The Home Assistant area the device is in now, if Bermuda knows."""
    person: str | None
    """The ``person`` entity that uses this device's tracker."""


def area_id_from_state(state: State | None) -> str | None:
    """The area an "Area" sensor's state puts its device in."""
    if state is None or state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN):
        return None
    area_id = state.attributes.get("area_id")
    return area_id if isinstance(area_id, str) and area_id else None


def _people_by_tracker(hass: HomeAssistant) -> dict[str, str]:
    """Which person each device tracker belongs to."""
    people: dict[str, str] = {}
    for state in hass.states.async_all("person"):
        trackers: list[str] = state.attributes.get("device_trackers") or []
        people.update(dict.fromkeys(trackers, state.entity_id))
    return people


def carried_device_candidates(hass: HomeAssistant) -> list[CarriedDevice]:
    """Every device Bermuda tracks, sorted by name."""
    entries = [
        entry
        for entry in er.async_get(hass).entities.values()
        if entry.platform == BERMUDA_PLATFORM and entry.device_id
    ]
    sensors = {
        (entry.device_id, entry.unique_id): entry
        for entry in entries
        if entry.domain == "sensor"
    }
    devices = dr.async_get(hass)
    people = _people_by_tracker(hass)
    found: dict[str, CarriedDevice] = {}
    for tracker in entries:
        if tracker.domain != "device_tracker" or tracker.device_id is None:
            continue
        sensor = sensors.get((tracker.device_id, tracker.unique_id))
        device = devices.async_get(tracker.device_id)
        if sensor is None or device is None:
            continue
        area_sensor = None if sensor.disabled else sensor.entity_id
        found[device.id] = CarriedDevice(
            device_id=device.id,
            name=device.name_by_user or device.name or "Unnamed device",
            area_sensor=area_sensor,
            area_id=area_id_from_state(
                hass.states.get(area_sensor) if area_sensor else None
            ),
            person=people.get(tracker.entity_id),
        )
    return sorted(found.values(), key=lambda d: (d.name.lower(), d.device_id))
