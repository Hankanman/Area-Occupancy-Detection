"""Bermuda's carried devices and receivers, read from Home Assistant (#1075).

Only registries and states are read; Bermuda itself is never imported, so
without it there is simply nothing to find.

Bermuda gives each device it tracks an "Area" sensor and a ``device_tracker``
that share one unique id (the device's own, with no suffix). That pairing is
what marks a device here; its global sensors have no such pair. Names and
entity ids are never parsed, as people rename them.

A scanner Bermuda also tracks has the pair too. It is left out when the
Bluetooth integration has a device for it, which it does for every adapter and
proxy it receives from. A receiver unknown to that integration is listed.

Home Assistant gives each integration its own device entry, even for the same
physical device, so what belongs to a device (a person's tracker, a receiver)
is looked for on every entry sharing an identifier or connection with it.

The receivers are those Bermuda's per-receiver distance sensors name, with
which of them are placed on the floor plan and what is wrong with one (#1076).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import re
from typing import TYPE_CHECKING, Literal

from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import (
    ATTR_RESTORED,
    ATTR_UNIT_OF_MEASUREMENT,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
    UnitOfLength,
)
from homeassistant.core import CoreState
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.util.unit_conversion import DistanceConverter

from ...radio.position import MIN_RECEIVERS

if TYPE_CHECKING:
    from collections.abc import (
        Container,
        Iterable,
        Iterator,
        Mapping,
        Set as AbstractSet,
    )
    from datetime import datetime
    from typing import Any

    from homeassistant.core import HomeAssistant, State
    from homeassistant.helpers import area_registry as ar

BERMUDA_PLATFORM = "bermuda"
# The unique id of a "Distance to <scanner>" sensor (or its unfiltered twin)
# ends with the scanner's Wi-Fi address if it has one, else its Bluetooth one.
# The plain "Distance" sensor's has no scanner before "_range".
_SCANNER_RANGE = re.compile(
    r".+_((?:[0-9a-f]{2}:){5}[0-9a-f]{2})_range(?:_raw)?", re.IGNORECASE
)

# Bermuda writes its sensors about once a second, and gives up on a receiver
# after 30 s: one older than this is no longer being written.
_FRESH = timedelta(seconds=60)

DeviceStatus = Literal["present", "sensor_off", "missing", "waiting"]
"""Whether a device's Area sensor can say where it is.

``sensor_off``: the sensor is disabled. ``missing``: Bermuda is loaded but no
longer provides it. ``waiting``: Bermuda is starting, not loaded or its sensor is
unavailable, so nothing can be said for now.
"""


@dataclass(frozen=True, slots=True)
class CarriedDevice:
    """A device Bermuda tracks, which someone might carry."""

    device_id: str
    address: str
    """Bermuda's address for it, in lower case."""
    name: str
    named: bool
    """Whether the name was given by hand."""
    area_sensor: str | None
    """The "Area" sensor's entity id, or None while it is disabled."""
    area_id: str | None
    """The Home Assistant area the device is in now, if Bermuda knows."""
    people: tuple[str, ...]
    """The ``person`` entities that use one of this device's trackers."""
    status: DeviceStatus


def area_id_from_state(state: State | None) -> str | None:
    """The area an "Area" sensor's state puts its device in."""
    if state is None or state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN):
        return None
    area_id = state.attributes.get("area_id")
    return area_id if isinstance(area_id, str) and area_id else None


def people_by_tracker(hass: HomeAssistant) -> dict[str, set[str]]:
    """Who each device tracker belongs to."""
    people: dict[str, set[str]] = {}
    for state in hass.states.async_all("person"):
        trackers: list[str] = state.attributes.get("device_trackers") or []
        for tracker in trackers:
            people.setdefault(tracker, set()).add(state.entity_id)
    return people


def _is_receiver(hass: HomeAssistant, related: list[dr.DeviceEntry]) -> bool:
    """Whether the Bluetooth integration receives through this device."""
    return any(
        (entry := hass.config_entries.async_get_entry(device.config_entry_id))
        is not None
        and entry.domain == "bluetooth"
        for device in related
    )


def _status(hass: HomeAssistant, sensor: er.RegistryEntry) -> DeviceStatus:
    """What can be said about a device from its "Area" sensor."""
    if sensor.disabled_by is er.RegistryEntryDisabler.CONFIG_ENTRY:
        # The whole of Bermuda is turned off, not this sensor.
        return "waiting"
    if sensor.disabled:
        return "sensor_off"
    entry = (
        hass.config_entries.async_get_entry(sensor.config_entry_id)
        if sensor.config_entry_id
        else None
    )
    if (
        hass.state is not CoreState.running
        or entry is None
        or entry.state is not ConfigEntryState.LOADED
    ):
        return "waiting"
    # A device Bermuda no longer tracks keeps its registry entry, with no state
    # or only the one Home Assistant restores for it.
    state = hass.states.get(sensor.entity_id)
    if state is None or state.attributes.get(ATTR_RESTORED):
        return "missing"
    if state.state == STATE_UNAVAILABLE:
        return "waiting"
    return "present"


def carried_device_candidates(hass: HomeAssistant) -> list[CarriedDevice]:
    """Every device Bermuda has registered, sorted by name.

    That includes ones it no longer tracks (``status`` of ``missing``).
    """
    entities = er.async_get(hass)
    entries = [
        entry
        for entry in entities.entities.values()
        if entry.platform == BERMUDA_PLATFORM and entry.device_id
    ]
    sensors = {
        (entry.device_id, entry.unique_id): entry
        for entry in entries
        if entry.domain == "sensor"
    }
    devices = dr.async_get(hass)
    people = people_by_tracker(hass)
    found: dict[str, CarriedDevice] = {}
    for tracker in entries:
        if tracker.domain != "device_tracker" or tracker.device_id is None:
            continue
        sensor = sensors.get((tracker.device_id, tracker.unique_id))
        device = devices.async_get(tracker.device_id, include_child_devices=False)
        if sensor is None or device is None:
            continue
        related = [
            device,
            *devices.async_get_devices(
                identifiers=device.identifiers, connections=device.connections
            ),
        ]
        if _is_receiver(hass, related):
            continue
        owners: set[str] = set()
        for other in related:
            for entity in er.async_entries_for_device(entities, other.id, True):
                if entity.domain == "device_tracker":
                    owners |= people.get(entity.entity_id, set())
        status = _status(hass, sensor)
        area_sensor = None if sensor.disabled else sensor.entity_id
        found[device.id] = CarriedDevice(
            device_id=device.id,
            address=tracker.unique_id.lower(),
            named=bool(device.name_by_user),
            name=device.name_by_user or device.name or "Unnamed device",
            area_sensor=area_sensor,
            area_id=area_id_from_state(hass.states.get(sensor.entity_id))
            if status == "present"
            else None,
            people=tuple(sorted(owners)),
            status=status,
        )
    return sorted(found.values(), key=lambda d: (d.name.lower(), d.device_id))


@dataclass(frozen=True, slots=True)
class Receiver:
    """A Bluetooth receiver Bermuda measures distances from."""

    device_id: str
    """The device the plan can hold: the proxy or adapter itself."""
    area_id: str | None
    """The area Bermuda takes it to be in."""


def receiver_at(
    devices: dr.DeviceRegistry,
    address: str,
    proxies: AbstractSet[str],
    shadows: Mapping[str, str],
) -> str | None:
    """The one receiver an address in a distance sensor's unique id leads to."""
    matched = {
        shadows.get(device.id, device.id)
        for device in devices.async_get_devices(
            connections={
                (dr.CONNECTION_NETWORK_MAC, address.lower()),
                (dr.CONNECTION_BLUETOOTH, address.upper()),
            }
        )
    } & proxies
    return matched.pop() if len(matched) == 1 else None


def receiver_area(
    devices: dr.DeviceRegistry, device_id: str, shadows: Mapping[str, str]
) -> str | None:
    """A receiver's area as Bermuda reads it: Bluetooth's own entry first."""
    areas = [
        device.area_id
        for one in (*(s for s, of in shadows.items() if of == device_id), device_id)
        if (device := devices.async_get(one))
    ]
    return next(filter(None, areas), None)


def bermuda_receivers(
    hass: HomeAssistant, proxies: AbstractSet[str], shadows: Mapping[str, str]
) -> list[Receiver]:
    """The receivers named by Bermuda's per-receiver distance sensors.

    Bermuda makes them (disabled, but registered) for each device it tracks,
    so with none tracked no receiver is known. An address counts only if it
    leads to exactly one device the Bluetooth integration receives through
    (``proxies``, with its stand-in devices in ``shadows``); any other is left
    out rather than guessed.
    """
    off = {
        entry.entry_id
        for entry in hass.config_entries.async_entries(BERMUDA_PLATFORM)
        if entry.disabled_by
    }
    addresses = {
        match[1]
        for entry in er.async_get(hass).entities.values()
        if entry.platform == BERMUDA_PLATFORM
        and entry.config_entry_id not in off
        and entry.domain == "sensor"
        and (match := _SCANNER_RANGE.fullmatch(entry.unique_id))
    }
    devices = dr.async_get(hass)
    found: dict[str, Receiver] = {}
    for address in addresses:
        device_id = receiver_at(devices, address, proxies, shadows)
        if device_id is None:
            continue
        found[device_id] = Receiver(
            device_id, receiver_area(devices, device_id, shadows)
        )
    return [found[device_id] for device_id in sorted(found)]


def distance_sensors(
    hass: HomeAssistant,
    device_id: str,
    proxies: AbstractSet[str],
    shadows: Mapping[str, str],
) -> dict[str, er.RegistryEntry]:
    """A carried device's "Distance to" sensor for each receiver, by its device id.

    Disabled ones too, as Bermuda makes them. Not the unfiltered twins.
    """
    devices = dr.async_get(hass)
    found: dict[str, er.RegistryEntry] = {}
    for entry in er.async_entries_for_device(er.async_get(hass), device_id, True):
        if (
            entry.platform == BERMUDA_PLATFORM
            and entry.domain == "sensor"
            and not entry.unique_id.lower().endswith("_raw")
            and (match := _SCANNER_RANGE.fullmatch(entry.unique_id))
            and (receiver := receiver_at(devices, match[1], proxies, shadows))
        ):
            found[receiver] = entry
    return found


def distance_in_metres(state: State | None, now: datetime) -> float | None:
    """What a distance sensor reads now, whatever unit it is shown in."""
    if (
        state is None
        or state.attributes.get(ATTR_RESTORED)
        or now - state.last_reported > _FRESH
    ):
        return None
    try:
        return DistanceConverter.convert(
            float(state.state),
            state.attributes.get(ATTR_UNIT_OF_MEASUREMENT),
            UnitOfLength.METERS,
        )
    except ValueError, HomeAssistantError:
        return None


def placed_receivers(
    placements: Iterable[dict[str, Any]],
    receivers: Container[str],
    shadows: Mapping[str, str],
    source: str,
) -> Iterator[tuple[dict[str, Any], str]]:
    """Each placement (as the page reads it) that is where a receiver is."""
    for placement in placements:
        # AOD's plan can hold a part on its own, a probe on a lead, which isn't
        # where the receiver is. Other tools' plans place nothing but parts.
        if placement["entity_id"] and source == "aod":
            continue
        device_id = placement["device_id"] or ""
        receiver = shadows.get(device_id, device_id)
        if receiver in receivers:
            yield placement, receiver


def receivers_by_floor(
    placements: Iterable[dict[str, Any]],
    receivers: Container[str],
    shadows: Mapping[str, str],
    source: str,
) -> dict[str, set[str]]:
    """The receivers of each floor with enough placed to give a position."""
    floors: dict[str, set[str]] = {}
    for placement, receiver in placed_receivers(placements, receivers, shadows, source):
        floors.setdefault(placement["floor_id"], set()).add(receiver)
    return {f: found for f, found in floors.items() if len(found) >= MIN_RECEIVERS}


def wanted_receivers(
    placements: Iterable[dict[str, Any]],
    receivers: Container[str],
    shadows: Mapping[str, str],
    source: str,
) -> set[str]:
    """The receivers whose distances could give a position.

    Those on a floor with enough of them placed; empty when no floor has.
    """
    floors = receivers_by_floor(placements, receivers, shadows, source)
    return set[str]().union(*floors.values())


def receiver_problem(
    areas: ar.AreaRegistry, drawn_id: str | None, given_id: str | None
) -> str | None:
    """What is wrong with where a placed receiver is, for people.

    ``drawn_id`` is the area of the room it is in, ``given_id`` its own.
    """
    drawn = areas.async_get_area(drawn_id or "")
    given = areas.async_get_area(given_id or "")
    if given is None:
        return "It has no area, so Bermuda can't use it to tell the room."
    if drawn is not None and drawn.id != given.id:
        return (
            f"Drawn in the {drawn.name}, but its area is {given.name}. "
            "Bermuda goes by the area."
        )
    return None


def carried_rows(
    hass: HomeAssistant, ticked: list[str], candidates: list[CarriedDevice]
) -> list[dict[str, Any]]:
    """The devices to list: Bermuda's, and any ticked one it no longer has."""
    rows: list[dict[str, Any]] = [
        {
            "device_id": device.device_id,
            "name": device.name,
            "area_id": device.area_id or "",
            "people": list(device.people),
            "status": device.status,
        }
        for device in candidates
        if device.status != "missing" or device.device_id in ticked
    ]
    found = {device.device_id for device in candidates}
    registry = dr.async_get(hass)
    for device_id in ticked:
        if device_id in found:
            continue
        device = registry.async_get(device_id)
        rows.append(
            {
                "device_id": device_id,
                "name": (device and (device.name_by_user or device.name)) or "",
                "area_id": "",
                "people": [],
                "status": "missing",
            }
        )
    return rows
