"""What can be said about the Bluetooth devices Bermuda offers (#1127).

No Home Assistant here: what was heard goes in, and one row for each of
Bermuda's addresses comes out. Bermuda knows a device by its MAC address, or an
iBeacon by ``<uuid>_<major>_<minor>``, both of which are kept in lower case.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import re
from typing import Any, Literal, cast

AddressType = Literal["public", "random"]

# Manufacturer data under this company id that starts like this is an iBeacon.
# The id is Apple's whoever made the device, so it says nothing about the maker.
_IBEACON_COMPANY = 0x004C
_IBEACON_PREFIX = b"\x02\x15"
_IBEACON_LENGTH = 22  # prefix, uuid, major, minor; a last power byte may follow

# The ``id`` of the Android app's BLE transmitter sensor: uuid_major_minor.
_APP_BEACON = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}_\d{1,5}_\d{1,5}",
    re.IGNORECASE,
)

# A proxy keeps a device for some minutes after it last heard it: a strength
# this much older than the newest one says nothing about now.
STALE_SIGNAL_SECONDS = 60


@dataclass(frozen=True, slots=True)
class Advert:
    """One address as Home Assistant's Bluetooth has it."""

    address: str
    name: str | None
    manufacturer_data: Mapping[int, bytes]
    address_type: AddressType | None
    age: float
    """Seconds since it was last heard."""
    signals: Mapping[str, tuple[int, float | None]]
    """For each receiver: the strength, and how old it is if that is known."""
    service_uuids: Sequence[str] = ()
    """The services it announces, with or without data."""


@dataclass(slots=True)
class Heard:
    """One of Bermuda's addresses."""

    value: str
    name: str | None = None
    age: float | None = None
    signals: dict[str, int] = field(default_factory=dict)
    changes: bool | None = None
    """Whether the address changes; None if that can't be told."""
    address_type: AddressType | None = None
    manufacturer_data: dict[int, bytes] = field(default_factory=dict)
    service_uuids: set[str] = field(default_factory=set)
    sent_by: list[str] = field(default_factory=list)
    """For a beacon: the MAC addresses sending it."""
    beacon: str | None = None
    """For a MAC address: the beacon it sends."""


def beacon_address(manufacturer_data: Mapping[int, bytes]) -> str | None:
    """The address Bermuda gives the iBeacon in this manufacturer data."""
    data = manufacturer_data.get(_IBEACON_COMPANY, b"")
    if len(data) < _IBEACON_LENGTH or not data.startswith(_IBEACON_PREFIX):
        return None
    major = int.from_bytes(data[18:20], "big")
    minor = int.from_bytes(data[20:22], "big")
    return f"{data[2:18].hex()}_{major}_{minor}"


def app_beacon_address(beacon_id: Any) -> str | None:
    """Bermuda's address for the ``id`` of a phone's BLE transmitter sensor.

    The whole id: major and minor are the same on every phone by default.
    """
    if not isinstance(beacon_id, str) or not _APP_BEACON.fullmatch(beacon_id):
        return None
    return beacon_id.replace("-", "").lower()


def address_type(details: Any) -> AddressType | None:
    """The kind of address, where the scanner that heard it says.

    ESPHome proxies give Bluetooth's number (0 and 2 public, 1 and 3 random),
    a local adapter may give BlueZ's word, and others give nothing.
    """
    if not isinstance(details, Mapping):
        return None
    given = cast("Mapping[str, Any]", details)
    if (number := given.get("address_type")) in (0, 1, 2, 3):
        return "random" if number % 2 else "public"
    props: Any = given.get("props")
    word = (
        cast("Mapping[str, Any]", props).get("AddressType")
        if isinstance(props, Mapping)
        else None
    )
    return word if word in ("public", "random") else None


def address_changes(address: str, kind: AddressType | None) -> bool | None:
    """Whether a device will come back under another address.

    The top two bits say so for a random address only: a public one has any
    value there.
    """
    if kind is None:
        return None
    if kind == "public":
        return False
    try:
        top = int(address[:2], 16) >> 6
    except ValueError:
        return None
    # 00 non-resolvable and 01 resolvable both change; 11 is fixed; 10 unused.
    return {0: True, 1: True, 3: False}.get(top)


def clean_name(name: str | None, address: str) -> str | None:
    """A name worth showing: not the address again, nor Bermuda's stand-in."""
    if not name or not (name := name.strip()):
        return None
    plain = re.sub(r"[^0-9a-z]", "", name.lower())
    ours = re.sub(r"[^0-9a-z]", "", address.lower())
    # Bermuda's stand-ins are "<maker or bermuda>_<address>".
    if plain.endswith(ours) or name.lower().startswith("bermuda_"):
        return None
    return name


def _last_heard(advert: Advert) -> float:
    """Seconds since any receiver heard it.

    Home Assistant keeps the best receiver's report, and keeps it for a while
    when another hears the device more weakly, so its time can be well behind.
    """
    ages = [age for _, age in advert.signals.values() if age is not None]
    return min([advert.age, *ages])


def _fresh_signals(advert: Advert) -> dict[str, int]:
    """The strengths recent enough to compare with each other."""
    newest = _last_heard(advert)
    return {
        receiver: rssi
        for receiver, (rssi, age) in advert.signals.items()
        if age is None or age - newest <= STALE_SIGNAL_SECONDS
    }


def combine(adverts: Iterable[Advert]) -> dict[str, Heard]:
    """A row for every address and every beacon heard, by Bermuda's address.

    A beacon sent from several addresses is one row, with each receiver's best
    strength and the newest of the rest.
    """
    found: dict[str, Heard] = {}
    # Newest first, so a beacon takes the name it went by last.
    for advert in sorted(adverts, key=lambda a: (_last_heard(a), a.address)):
        address = advert.address.lower()
        signals = _fresh_signals(advert)
        age = _last_heard(advert)
        name = clean_name(advert.name, address)
        beacon = beacon_address(advert.manufacturer_data)
        found[address] = Heard(
            address,
            name,
            age,
            signals,
            address_changes(address, advert.address_type),
            advert.address_type,
            dict(advert.manufacturer_data),
            set(advert.service_uuids),
            beacon=beacon,
        )
        if beacon is None:
            continue
        row = found.setdefault(beacon, Heard(beacon, changes=False))
        row.name = row.name or name
        row.age = age if row.age is None else min(row.age, age)
        row.sent_by.append(address)
        row.manufacturer_data = {**advert.manufacturer_data, **row.manufacturer_data}
        row.service_uuids.update(advert.service_uuids)
        # The 60 s limit again, against the beacon's newest report: newest
        # address first, so row.age is that already.
        for receiver, (rssi, heard) in advert.signals.items():
            if (age if heard is None else heard) - row.age <= STALE_SIGNAL_SECONDS:
                row.signals[receiver] = max(rssi, row.signals.get(receiver, rssi))
    return found
