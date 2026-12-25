"""Who made a Bluetooth device and what it is, from what it broadcasts (#1127).

Only what can be read with no network and no guesswork: the company id in its
manufacturer data, the 16-bit service ids it announces and, for an address its
maker registered, the address's first half (the OUI). The names behind the
company and service ids come from ``bleak``, which Home Assistant's Bluetooth
requires; without its lists, or if they move, there is simply no maker.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from functools import cache
import re

from .bermuda_devices import AddressType

# Bluetooth SIG assigned numbers, "company identifiers".
_APPLE = 0x004C
_MICROSOFT = 0x0006
_TEST_ONLY = 0xFFFF  # reserved by the SIG for testing

# The kinds that say what a device is. Apple's "Find My" advert (type 0x12) is
# also sent by other makers' tags: Heinrich et al., "Who Can Find My Devices?",
# PoPETs 2021. Microsoft's beacon is sent by any maker's Windows PC: [MS-CDP].
_FIND_MY = "Find My device"
_WINDOWS = "Windows or Microsoft device"

# service id -> (kind, maker)
_SERVICES: dict[int, tuple[str | None, str | None]] = {
    # SIG member UUIDs, Tile, Inc.
    0xFEEC: ("Tile tracker", "Tile"),
    0xFEED: ("Tile tracker", "Tile"),
    # Home Assistant's xiaomi_ble manifest matches this service data.
    0xFE95: ("Xiaomi sensor", "Xiaomi"),
    # Home Assistant's bthome manifest; the format is anyone's to use.
    0xFCD2: ("BTHome sensor", None),
    # SIG member UUIDs (assigned_numbers/uuids/member_uuids.yaml): Google LLC.
    # Android phones of every maker send them, so no maker is claimed.
    0xFCF1: ("Google or Android device", None),
    0xFEF3: ("Google or Android device", None),
    # github.com/google/eddystone: an open beacon format.
    0xFEAA: ("Eddystone beacon", None),
    # SIG member UUIDs give Apple, but every phone's exposure notices used it.
    0xFD6F: (None, None),
}
# The SIG's member UUIDs; below them are standard services, not companies.
_MEMBER_UUIDS = range(0xFC00, 0xFF00)
_SHORT_UUID = re.compile(r"0000([0-9a-f]{4})-0000-1000-8000-00805f9b34fb")

# Words a legal name ends in.
_LEGAL = frozenset(
    "ab ag as asa bv co company corp corporation electronics gmbh holdings inc "  # noqa: SIM905
    "incorporated international kg limited llc ltd oy plc pte sa srl "
    "technologies technology".split()
)
# Companies whose radios are built into other people's products.
_CHIP_MAKERS = (
    "broadcom",
    "cambridge silicon radio",
    "cypress semiconductor",
    "dialog semiconductor",
    "espressif",
    "infineon",
    "mediatek",
    "microchip",
    "nordic semiconductor",
    "qualcomm",
    "realtek",
    "silicon lab",
    "stmicroelectronics",
    "telink",
    "texas instruments",
)


def short_name(legal: str | None) -> str | None:
    """A company's name as people say it, or "<name> chip" for a chip maker."""
    if not legal:
        return None
    name = re.sub(r"\(.*\)", " ", legal).split(",")[0].strip()
    if chip := next((c for c in _CHIP_MAKERS if name.lower().startswith(c)), None):
        kept = name.split()[: len(chip.split())]
        return f"{' '.join(kept)} chip"
    words = name.split()
    while len(words) > 1 and re.sub(r"[^a-z]", "", words[-1].lower()) in _LEGAL:
        _ = words.pop()
    return " ".join(words).rstrip(":") or None


def is_chip(maker: str | None) -> bool:
    """Whether a maker's name is only the maker of the radio."""
    return bool(maker) and str(maker).endswith(" chip")


@cache
def _names() -> tuple[Mapping[int, str], Mapping[int, str]]:
    """``bleak``'s company and service names, empty where it has none."""
    companies: Mapping[int, str] = {}
    services: Mapping[int, str] = {}
    try:
        # A private module, so it may move.
        from bleak.backends._manufacturers import MANUFACTURERS  # noqa: PLC0415

        companies = MANUFACTURERS
    except ImportError:
        pass
    try:
        from bleak.uuids import uuid16_dict  # noqa: PLC0415

        services = uuid16_dict
    except ImportError:
        pass
    return companies, services


def from_broadcast(
    manufacturer_data: Mapping[int, bytes], service_uuids: Iterable[str]
) -> tuple[str | None, str | None]:
    """The maker and the kind of a device, as far as its adverts say."""
    companies, member_names = _names()
    maker: str | None = None
    kind: str | None = None
    # Apple's id last: many makers borrow it.
    for company in sorted(manufacturer_data, key=lambda c: (c == _APPLE, c)):
        data = manufacturer_data[company]
        if company == _APPLE and data[:1] == b"\x02":
            continue  # an iBeacon, from any maker
        if company == _APPLE and data[:1] == b"\x12":
            kind = kind or _FIND_MY
        elif company == _MICROSOFT:
            kind = kind or _WINDOWS
        elif company != _TEST_ONLY:
            maker = maker or short_name(companies.get(company))
    short = sorted(
        int(found[1], 16)
        for uuid in service_uuids
        if (found := _SHORT_UUID.fullmatch(uuid.lower()))
    )
    for service in short:
        if service in _SERVICES:
            its_kind, its_maker = _SERVICES[service]
        elif service in _MEMBER_UUIDS:
            its_kind, its_maker = None, short_name(member_names.get(service))
        else:
            continue
        kind = kind or its_kind
        maker = maker or its_maker
    return maker, kind


def from_prefix(
    address: str,
    kind: AddressType | None,
    vendor: Callable[[str], str | None],
) -> tuple[str | None, bool]:
    """Who registered an address's first half, and whether that is certain.

    Only a public address has a registered one. One of unknown type is looked
    up too unless it says it is locally administered, but a random address can
    hit a real prefix by chance, so what it gives is not certain.
    """
    if kind == "random" or address.count(":") != 5:
        return None, False
    if kind is None:
        try:
            local = int(address[:2], 16) & 0x02
        except ValueError:
            return None, False
        if local:
            return None, False
    return short_name(vendor(address)), kind == "public"
