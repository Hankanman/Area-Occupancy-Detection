"""What each device Bermuda offers is, and which receiver hears it (#1127).

Read-only and for administrators: Home Assistant's Bluetooth, the registries
and states, read once for each request. Nothing is stored, and Bermuda is never
imported or asked.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import probatio as vol

from homeassistant.components import websocket_api
from homeassistant.components.websocket_api import (
    async_response,
    require_admin,
    websocket_command,  # pyright: ignore[reportUnknownVariableType]
)
from homeassistant.helpers import device_registry as dr, entity_registry as er

from .const import DOMAIN
from .data.bermuda import (
    BERMUDA_PLATFORM,
    people_by_tracker,
    receiver_area,
    receiver_at,
)
from .data.bermuda_devices import (
    Advert,
    Heard,
    address_type,
    app_beacon_address,
    combine,
)
from .panel_devices import Registry

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.typing import VolDictType

MOBILE_APP = "mobile_app"


def _adverts(hass: HomeAssistant, registry: Registry) -> list[Advert]:
    """Everything Home Assistant's Bluetooth hears now, and how strongly."""
    # Only once it is set up: AOD doesn't need Bluetooth.
    from homeassistant.components import bluetooth  # noqa: PLC0415

    now = bluetooth.MONOTONIC_TIME()
    signals: dict[str, dict[str, tuple[int, float | None]]] = {}
    types: dict[str, Any] = {}
    latest: dict[str, float] = {}
    # Each scanner's list is read once. Asking by address would rebuild a local
    # adapter's whole list every time.
    for scanner in bluetooth.async_current_scanners(hass):
        receiver = receiver_at(
            registry.devices, scanner.source, registry.proxies, registry.shadows
        )
        # Only a proxy says when it last heard each one.
        stamps: dict[str, float] = getattr(scanner, "discovered_device_timestamps", {})
        heard = scanner.discovered_devices_and_advertisement_data
        for address, (device, advert) in heard.items():
            if kind := address_type(device.details):
                types[address] = kind
            at = stamps.get(address)
            # Any scanner's time counts for the age, its strength only if the
            # receiver is known.
            if at is not None:
                latest[address] = max(at, latest.get(address, at))
            if receiver is None:
                continue
            signals.setdefault(address, {})[receiver] = (
                advert.rssi,
                None if at is None else now - at,
            )
    return [
        Advert(
            info.address,
            info.name,
            info.manufacturer_data,
            address_type(info.device.details) or types.get(info.address),
            max(0.0, now - max(info.time, latest.get(info.address, info.time))),
            signals.get(info.address, {}),
        )
        for info in bluetooth.async_discovered_service_info(hass, connectable=False)
    ]


def _phones(hass: HomeAssistant) -> dict[str, dict[str, Any]]:
    """The app's phones that have a BLE transmitter, by the beacon they send.

    Found by their integration and the shape of the sensor's ``id``, never by
    names, which people change. Only the Android app has this sensor.
    """
    devices = dr.async_get(hass)
    entities = er.async_get(hass)
    people = people_by_tracker(hass)
    found: dict[str, dict[str, Any]] = {}
    for entry in entities.entities.values():
        if (
            entry.platform != MOBILE_APP
            or entry.domain != "sensor"
            or not entry.device_id
            or (state := hass.states.get(entry.entity_id)) is None
            or (address := app_beacon_address(state.attributes.get("id"))) is None
            or (device := devices.async_get(entry.device_id)) is None
        ):
            continue
        owners: set[str] = set()
        for other in er.async_entries_for_device(entities, device.id, True):
            owners |= people.get(other.entity_id, set())
        found[address] = {
            "device_id": device.id,
            "name": device.name_by_user or device.name,
            "area_id": device.area_id,
            "people": sorted(owners),
            "transmitting": state.state == "Transmitting",
            "power": state.attributes.get("Transmitting power"),
        }
    return found


def _known(
    hass: HomeAssistant, registry: Registry, row: Heard
) -> dict[str, Any] | None:
    """What the device registry has on a row, matched by its addresses.

    Bermuda's own entry counts only for what a person set on it: its name for a
    device is often a stand-in made from the address.
    """
    addresses = [row.value, *row.sent_by]
    matched = registry.devices.async_get_devices(
        connections={
            connection
            for address in addresses
            for connection in (
                (dr.CONNECTION_BLUETOOTH, address.upper()),
                (dr.CONNECTION_NETWORK_MAC, address),
                ("ibeacon", address),
            )
        }
    )
    ours: list[dr.DeviceEntry] = []
    theirs: list[dr.DeviceEntry] = []
    for device in matched:
        entry = hass.config_entries.async_get_entry(device.config_entry_id)
        if entry is None or entry.domain == DOMAIN:
            continue
        (theirs if entry.domain == BERMUDA_PLATFORM else ours).append(device)
    # Sorted so the same entry wins every time.
    ours.sort(key=lambda d: (d.name_by_user is None, d.area_id is None, d.id))
    renamed = [d for d in theirs if d.name_by_user]
    if not (both := [*renamed, *ours]):
        return None
    chosen = [d for d in both if d.name_by_user] or both
    return {
        "device_id": chosen[0].id,
        "name": chosen[0].name_by_user or chosen[0].name,
        "area_id": next(filter(None, (d.area_id for d in [*ours, *theirs])), None),
        "maker": next(filter(None, (d.manufacturer for d in ours)), None),
    }


async def bermuda_devices(hass: HomeAssistant) -> list[dict[str, Any]]:
    """One row for each address or beacon heard, and each phone."""
    if "bluetooth" not in hass.config.components:
        return []
    # Part of Bluetooth's own requirements, so it is there when Bluetooth is.
    from bluetooth_adapters import get_manufacturer_from_mac  # noqa: PLC0415

    registry = Registry(hass)
    heard = combine(_adverts(hass, registry))
    phones = _phones(hass)
    for address in phones:
        _ = heard.setdefault(address, Heard(address, changes=False))
    areas = {
        receiver: receiver_area(registry.devices, receiver, registry.shadows)
        for row in heard.values()
        for receiver in row.signals
    }

    rows: list[dict[str, Any]] = []
    for address, row in heard.items():
        phone = phones.get(address)
        known = _known(hass, registry, row)
        kind = "phone" if phone else "known" if known else "other"
        if kind == "other" and row.sent_by:
            kind = "beacon"
        match = phone or known or {}
        maker = known["maker"] if known else None
        if maker is None and row.public_address:
            # Who registered the block of addresses, from the IEEE's list.
            maker = await get_manufacturer_from_mac(row.public_address)
        rows.append(
            {
                # As Bermuda's own list of choices has it.
                "value": address.upper(),
                "kind": kind,
                "name": match.get("name") or row.name,
                "device_id": match.get("device_id"),
                "area_id": match.get("area_id"),
                "maker": maker,
                "signals": [
                    {"device_id": receiver, "area_id": areas[receiver], "rssi": rssi}
                    for receiver, rssi in sorted(
                        row.signals.items(), key=lambda s: (-s[1], s[0])
                    )
                ],
                "age": None if row.age is None else round(row.age),
                "changes": row.changes,
                "beacon": row.beacon.upper() if row.beacon else None,
                "people": phone["people"] if phone else [],
                "transmitting": phone["transmitting"] if phone else None,
                "power": phone["power"] if phone else None,
            }
        )
    return rows


_SCHEMA: VolDictType = {vol.Required("type"): f"{DOMAIN}/bermuda_devices"}


@websocket_command(_SCHEMA)
@require_admin
@async_response
async def ws_bermuda_devices(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Send what is heard now. Changes and stores nothing."""
    connection.send_result(msg["id"], {"devices": await bermuda_devices(hass)})
