"""Makers and likely devices for the Bermuda guide (#1127). All made up."""

import sys

import pytest

from custom_components.area_occupancy.radio.ble import makers as bermuda_makers
from custom_components.area_occupancy.radio.ble.likely import Device, Likely
from custom_components.area_occupancy.radio.ble.makers import (
    from_broadcast,
    from_prefix,
    is_chip,
    short_name,
)


def service(short: str) -> str:
    return f"0000{short}-0000-1000-8000-00805f9b34fb"


@pytest.mark.parametrize(
    ("legal", "short"),
    [
        ("Samsung Electronics Co. Ltd.", "Samsung"),
        ("Samsung Electronics Co.,Ltd", "Samsung"),
        ("Apple, Inc.", "Apple"),
        ("Tile: Inc.", "Tile"),
        ("Company", "Company"),
        ("Espressif Incorporated ( () )", "Espressif chip"),
        ("Texas Instruments", "Texas Instruments chip"),
        ("Nordic Semiconductor ASA", "Nordic Semiconductor chip"),
        ("", None),
        (None, None),
    ],
)
def test_legal_names_are_shortened(legal: str | None, short: str | None) -> None:
    assert short_name(legal) == short
    assert is_chip(short) == bool(short and short.endswith("chip"))


@pytest.mark.parametrize(
    ("data", "uuids", "expected"),
    [
        ({0x0075: b"\x01"}, [], ("Samsung", None)),
        ({0x004C: b"\x10\x05"}, [], ("Apple", None)),
        # An iBeacon's Apple id says nothing, and another id beats Apple's.
        ({0x004C: b"\x02\x15" + bytes(21)}, [], (None, None)),
        ({0x004C: b"\x10", 0x038F: b"\x01"}, [], ("Xiaomi", None)),
        ({0x004C: b"\x12\x19"}, [], (None, "Find My device")),
        ({0x0006: b"\x01"}, [], (None, "Windows or Microsoft device")),
        ({0xFFFF: b"\x01"}, [], (None, None)),
        ({}, [service("feed")], ("Tile", "Tile tracker")),
        ({}, [service("fe95")], ("Xiaomi", "Xiaomi sensor")),
        ({}, [service("fcd2")], (None, "BTHome sensor")),
        ({}, [service("fcf1")], (None, "Google or Android device")),
        ({}, [service("fef3").upper()], (None, "Google or Android device")),
        ({0x0075: b""}, [service("fef3")], ("Samsung", "Google or Android device")),
        # A standard service is no company, nor is a long private id.
        ({}, [service("180f"), "12345678-0000-1000-8000-00805f9b34fb"], (None, None)),
        ({}, [service("fd6f")], (None, None)),
    ],
)
def test_what_a_broadcast_says(
    data: dict[int, bytes], uuids: list[str], expected: tuple
) -> None:
    assert from_broadcast(data, uuids) == expected


def test_without_bleaks_lists_there_is_no_maker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for module in ("bleak.backends._manufacturers", "bleak.uuids"):
        monkeypatch.setitem(sys.modules, module, None)
    bermuda_makers._names.cache_clear()  # noqa: SLF001
    try:
        assert from_broadcast({0x0075: b""}, [service("feed")]) == (
            "Tile",
            "Tile tracker",
        )
        assert from_broadcast({0x0075: b""}, [service("fe00")]) == (None, None)
    finally:
        bermuda_makers._names.cache_clear()  # noqa: SLF001


@pytest.mark.parametrize(
    ("address", "kind", "expected"),
    [
        ("00:00:5e:00:00:01", "public", ("Made-up", True)),
        ("00:00:5e:00:00:01", None, ("Made-up", False)),
        ("00:00:5e:00:00:01", "random", (None, False)),
        # Locally administered: nobody registered it.
        ("02:00:5e:00:00:01", None, (None, False)),
        ("02:00:5e:00:00:01", "public", ("Made-up", True)),
        ("0123456789abcdef0123456789abcdef_1_2", "public", (None, False)),
    ],
)
def test_whose_address_it_is(
    address: str, kind: str | None, expected: tuple[str | None, bool]
) -> None:
    assert from_prefix(address, kind, lambda _: "Made-up Ltd") == expected  # type: ignore[arg-type]
    assert from_prefix(address, kind, lambda _: None)[0] is None


def device(
    device_id: str,
    name: str | None = None,
    maker: str | None = None,
    area: str | None = None,
    *macs: str,
) -> Device:
    return Device(device_id, name, maker, area, frozenset(macs), frozenset(macs))


def guess(devices: list[Device], **row: object) -> tuple[str, str] | None:
    values: dict = {
        "addresses": [],
        "name": None,
        "maker": None,
        "area_id": None,
        "rssi": None,
    } | row
    found = Likely(devices).guess(**values)
    return (found.device.device_id, found.reason) if found else None


SPEAKER = device("speaker", "Lounge Soundbar", "Made-up", "lounge", "02:11:22:33:44:10")


@pytest.mark.parametrize(
    ("last", "fits"),
    [("0d", True), ("10", True), ("13", True), ("0c", False), ("14", False)],
)
def test_an_address_close_to_one_devices(last: str, fits: bool) -> None:
    found = guess([SPEAKER], addresses=[f"02:11:22:33:44:{last}"])
    assert found == (("speaker", "address") if fits else None)


def test_an_address_close_to_two_is_no_guess() -> None:
    other = device("other", "Other", None, None, "02:11:22:33:44:13")
    assert guess([SPEAKER, other], addresses=["02:11:22:33:44:12"]) is None
    # The first five bytes must all be the same.
    assert guess([SPEAKER], addresses=["02:11:22:33:45:10"]) is None


def test_two_entries_for_one_device_are_one() -> None:
    """A router and the device's own integration both list it."""
    seen = device("seen", None, None, None, "02:11:22:33:44:10")
    assert guess([seen, SPEAKER], addresses=["02:11:22:33:44:12"]) == (
        "speaker",
        "address",
    )


def test_the_same_name() -> None:
    near = {"rssi": -50}
    assert guess([SPEAKER], name="LOUNGE  soundbar", **near) == ("speaker", "name")
    assert guess([SPEAKER], name="Lounge", **near) is None
    twin = device("twin", "lounge soundbar", None, None, "02:99:00:00:00:01")
    assert guess([SPEAKER, twin], name="Lounge Soundbar", **near) is None


@pytest.mark.parametrize(
    ("rssi", "fits"), [(-79, True), (-80, True), (-81, False), (None, False)]
)
def test_a_name_heard_only_faintly_is_no_guess(rssi: int | None, fits: bool) -> None:
    found = guess([SPEAKER], name="Lounge Soundbar", rssi=rssi)
    assert found == (("speaker", "name") if fits else None)


def test_strong_guesses_that_disagree_say_nothing() -> None:
    tv = device("tv", "Den TV", "Made-up", "lounge", "02:99:00:00:00:01")
    row = {"addresses": ["02:11:22:33:44:12"], "maker": "Made-up"}
    near = {"area_id": "lounge", "rssi": -40}
    assert guess([SPEAKER, tv], name="Den TV", **row, **near) is None
    # And agreeing ones say the first reason.
    assert guess([SPEAKER, tv], name="Lounge Soundbar", rssi=-70, **row) == (
        "speaker",
        "address",
    )


def test_the_only_one_of_a_maker_in_the_room() -> None:
    row = {"maker": "made-up", "area_id": "lounge", "rssi": -65}
    assert guess([SPEAKER], **row) == ("speaker", "maker")
    assert guess([SPEAKER], **row | {"rssi": -66}) is None
    assert guess([SPEAKER], **row | {"area_id": "den"}) is None
    assert guess([SPEAKER], **row | {"maker": None}) is None
    two = device("two", "Another", "Made-up", "lounge", "02:99:00:00:00:01")
    assert guess([SPEAKER, two], **row) is None
    chip = device("chip", "Board", "Espressif chip", "lounge")
    assert guess([chip], **row | {"maker": "Espressif chip"}) is None
    # A strong rule comes before it.
    assert guess([SPEAKER, two], **row, name="Another") == ("two", "name")


@pytest.mark.parametrize(
    "row",
    [
        {"addresses": ["02:11:22:33:44:12"]},
        {"name": "Twin", "rssi": -50},
    ],
)
def test_a_tie_is_not_settled_by_another_rule(row: dict) -> None:
    """Two fit a strong rule: a third mustn't be named by maker."""
    tied = [
        device("a", "Twin", None, None, "02:11:22:33:44:10"),
        device("b", "Twin", None, None, "02:11:22:33:44:11"),
    ]
    tv = device("tv", "TV", "Made-up", "lounge")
    by_maker = {"maker": "Made-up", "area_id": "lounge", "rssi": -50}
    assert guess([tv], **by_maker) == ("tv", "maker")
    assert guess([*tied, tv], **by_maker | row) is None


def test_a_malformed_address_has_no_maker() -> None:
    assert from_prefix("zz:00:00:00:00:01", None, lambda _: "Made-up") == (None, False)
