"""What each device Bermuda offers is, and which receiver hears it (#1127).

Read-only and for administrators: Home Assistant's Bluetooth, the registries
and states, read once for each request. Nothing is stored, and Bermuda is never
imported or asked.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import UUID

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
from .data.bermuda_likely import Device, Likely
from .data.bermuda_makers import from_broadcast, from_prefix, short_name
from .panel_devices import Registry

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.typing import VolDictType

MOBILE_APP = "mobile_app"
IBEACON = "ibeacon"

_LOGGER = logging.getLogger(__name__)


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
        # When it last heard each one.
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
            [*info.service_uuids, *info.service_data],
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


def _ibeacon_ids(row: Heard) -> set[tuple[str, str]]:
    """How Home Assistant's iBeacon Tracker may have registered a beacon.

    By identifier only: ``<dashed uuid>_<major>_<minor>``, with ``_<address>``
    after it for a beacon on a fixed address.
    """
    uuid, _, numbers = row.value.partition("_")
    if not numbers:
        return set()
    group = f"{UUID(uuid)}_{numbers}"
    return {(IBEACON, group)} | {
        (IBEACON, f"{group}_{address.upper()}") for address in row.sent_by
    }


def _known(
    hass: HomeAssistant, registry: Registry, row: Heard
) -> dict[str, Any] | None:
    """What the device registry has on a row, matched by its addresses.

    Bermuda's own entry counts only for what a person set on it: its name for a
    device is often a stand-in made from the address.
    """
    addresses = [row.value, *row.sent_by]
    matched = registry.devices.async_get_devices(
        identifiers=_ibeacon_ids(row),
        connections={
            connection
            for address in addresses
            for connection in (
                (dr.CONNECTION_BLUETOOTH, address.upper()),
                (dr.CONNECTION_NETWORK_MAC, address),
                # Bermuda's own, for a beacon.
                (IBEACON, address),
            )
        },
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


async def _vendors() -> Callable[[str], str | None]:
    """The IEEE's list of who registered which addresses, kept offline."""
    try:
        # Bluetooth requires it, so it is normally there.
        import aiooui  # noqa: PLC0415
    except ImportError:
        return lambda _address: None
    if not aiooui.is_loaded():
        try:
            await aiooui.async_load()
        except OSError as err:
            _LOGGER.debug("No makers from addresses: the list can't be read: %s", err)
            return lambda _address: None
    return aiooui.get_vendor


def _maker(
    row: Heard,
    known: dict[str, Any] | None,
    heard: dict[str, Heard],
    vendor: Callable[[str], str | None],
) -> tuple[str | None, bool, str | None]:
    """A row's maker, whether that is certain, and its kind.

    What the registry says comes first, then what the device broadcasts, then
    who registered its address (for a beacon, the addresses sending it).
    """
    maker, kind = from_broadcast(row.manufacturer_data, row.service_uuids)
    if known and (given := short_name(known["maker"])):
        return given, True, kind
    if maker:
        return maker, True, kind
    found = [
        from_prefix(address, heard[address].address_type, vendor)
        for address in row.sent_by or [row.value]
        if address in heard
    ]
    # A certain one first.
    for name, certain in sorted(found, key=lambda f: not f[1]):
        if name:
            return name, certain, kind
    return None, False, kind


def _candidates(hass: HomeAssistant, registry: Registry) -> Likely:
    """The devices a row could be guessed to be.

    Not the receivers, which Bermuda doesn't offer, nor what isn't a thing.
    """
    entries: list[Device] = []
    for device in registry.devices.devices:
        entry = hass.config_entries.async_get_entry(device.config_entry_id)
        if (
            entry is None
            or entry.domain in ("bluetooth", BERMUDA_PLATFORM, DOMAIN)
            or device.disabled_by
            or device.entry_type is dr.DeviceEntryType.SERVICE
            or device.id in registry.proxies
        ):
            continue
        entries.append(
            Device(
                device.id,
                device.name_by_user or device.name,
                short_name(device.manufacturer),
                device.area_id,
                frozenset(
                    value
                    for kind, value in device.connections
                    if kind == dr.CONNECTION_NETWORK_MAC
                ),
                frozenset(value.lower() for _, value in device.connections),
            )
        )
    return Likely(entries)


def _likely(
    likely: Likely,
    row: Heard,
    heard: dict[str, Heard],
    maker: str | None,
    signals: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """The guess for a row that nothing matched exactly."""
    best: dict[str, Any] = signals[0] if signals else {}
    guess = likely.guess(
        addresses=[
            address
            for address in row.sent_by or [row.value]
            if address in heard and heard[address].address_type != "random"
        ],
        name=row.name,
        maker=maker,
        area_id=best.get("area_id"),
        rssi=best.get("rssi"),
    )
    if guess is None:
        return None
    return {
        "device_id": guess.device.device_id,
        "name": guess.device.name,
        "area_id": guess.device.area_id,
        "reason": guess.reason,
        "strong": guess.strong,
    }


def _row(
    hass: HomeAssistant,
    registry: Registry,
    row: Heard,
    heard: dict[str, Heard],
    phone: dict[str, Any] | None,
    areas: dict[str, str | None],
    likely: Likely,
    vendor: Callable[[str], str | None],
) -> dict[str, Any]:
    """One of Bermuda's addresses, as the page shows it."""
    address = row.value
    known = _known(hass, registry, row)
    kind = "phone" if phone else "known" if known else "other"
    if kind == "other" and row.sent_by:
        kind = "beacon"
    match = phone or known or {}
    maker, certain, broadcast = _maker(row, known, heard, vendor)
    signals = [
        {"device_id": receiver, "area_id": areas[receiver], "rssi": rssi}
        for receiver, rssi in sorted(row.signals.items(), key=lambda s: (-s[1], s[0]))
    ]
    return {
        # As Bermuda's own list of choices has it.
        "value": address.upper(),
        "kind": kind,
        "name": match.get("name") or row.name,
        "device_id": match.get("device_id"),
        "area_id": match.get("area_id"),
        "maker": maker,
        "maker_certain": certain,
        "type": broadcast,
        "likely": None
        if match
        else _likely(
            likely,
            row,
            heard,
            # A changing address, or one that may be, is a phone or a
            # wearable, not a thing of the same maker that stays put.
            maker if certain and row.changes is False else None,
            signals,
        ),
        "signals": signals,
        "age": None if row.age is None else round(row.age),
        "changes": row.changes,
        "beacon": row.beacon.upper() if row.beacon else None,
        "people": phone["people"] if phone else [],
        "transmitting": phone["transmitting"] if phone else None,
        "power": phone["power"] if phone else None,
    }


async def bermuda_devices(hass: HomeAssistant) -> list[dict[str, Any]]:
    """One row for each address or beacon heard, and each phone."""
    if "bluetooth" not in hass.config.components:
        return []
    vendor = await _vendors()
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

    likely = _candidates(hass, registry)
    rows: list[dict[str, Any]] = []
    for address, row in heard.items():
        try:
            rows.append(
                _row(
                    hass,
                    registry,
                    row,
                    heard,
                    phones.get(address),
                    areas,
                    likely,
                    vendor,
                )
            )
        except Exception:
            # What strangers' devices send shouldn't empty the whole list.
            _LOGGER.debug("Left a Bluetooth device out of the list", exc_info=True)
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
