"""What is said about the Bluetooth devices Bermuda offers (#1127). All made up."""

import pytest

from custom_components.area_occupancy.data.bermuda_devices import (
    Advert,
    address_changes,
    address_type,
    app_beacon_address,
    beacon_address,
    clean_name,
    combine,
)

UUID = "12345678-9abc-def0-1234-56789abcdef0"
BEACON = "123456789abcdef0123456789abcdef0_100_40004"


def ibeacon(major: int = 100, minor: int = 40004, power: bytes = b"\xc5") -> bytes:
    return (
        b"\x02\x15"
        + bytes.fromhex(UUID.replace("-", ""))
        + major.to_bytes(2, "big")
        + minor.to_bytes(2, "big")
        + power
    )


def advert(address: str, **more: object) -> Advert:
    values = {
        "name": None,
        "manufacturer_data": {},
        "address_type": None,
        "age": 1.0,
        "signals": {},
    } | more
    return Advert(address, **values)  # type: ignore[arg-type]


def test_an_ibeacon_is_read_as_bermuda_writes_it() -> None:
    assert beacon_address({76: ibeacon()}) == BEACON
    assert beacon_address({76: ibeacon(power=b"")}) == BEACON
    for data in ({}, {76: b"\x10\x05abc"}, {76: ibeacon()[:21]}, {117: ibeacon()}):
        assert beacon_address(data) is None


def test_the_apps_beacon_id_is_the_same_address() -> None:
    assert app_beacon_address(f"{UUID.upper()}_100_40004") == BEACON
    for other in (None, 7, "100_40004", UUID, f"{UUID}_100"):
        assert app_beacon_address(other) is None


@pytest.mark.parametrize(
    ("details", "kind"),
    [
        ({"address_type": 0}, "public"),
        ({"address_type": 1}, "random"),
        ({"address_type": 2}, "public"),
        ({"address_type": 3}, "random"),
        ({"props": {"AddressType": "random"}}, "random"),
        ({"props": {"Adapter": "hci0"}}, None),
        ({}, None),
        (None, None),
    ],
)
def test_the_kind_of_address_is_only_what_the_scanner_says(
    details: object, kind: str | None
) -> None:
    assert address_type(details) == kind


@pytest.mark.parametrize(
    ("first", "kind", "changes"),
    [
        ("3f", "random", True),
        ("7f", "random", True),
        ("bf", "random", None),
        ("c0", "random", False),
        # A public address has any value in its top bits.
        ("7f", "public", False),
        ("7f", None, None),
    ],
)
def test_which_addresses_change(
    first: str, kind: str | None, changes: bool | None
) -> None:
    assert address_changes(f"{first}:00:00:00:00:01", kind) is changes  # type: ignore[arg-type]


def test_an_address_is_not_a_name() -> None:
    address = "02:00:00:00:00:0a"
    for name in (
        None,
        "",
        " ",
        address.upper(),
        "02-00-00-00-00-0A",
        "bermuda_02_00_00_00_00_0a",
        "made_up_ltd_02_00_00_00_00_0a",
        "bermuda_something",
    ):
        assert clean_name(name, address) is None
    assert clean_name(" Desk lamp ", address) == "Desk lamp"


def test_a_beacon_sent_from_several_addresses_is_one_row() -> None:
    found = combine(
        [
            advert(
                "02:00:00:00:00:01",
                manufacturer_data={76: ibeacon()},
                name="Old name",
                age=40.0,
                address_type="random",
                signals={"hall": (-60, 40.0), "kitchen": (-80, 40.0)},
            ),
            advert(
                "02:00:00:00:00:02",
                manufacturer_data={76: ibeacon()},
                name="New name",
                age=2.0,
                signals={"hall": (-55, 2.0)},
            ),
        ]
    )
    row = found[BEACON]
    assert row.signals == {"hall": -55, "kitchen": -80}
    assert (row.age, row.name, row.changes) == (2.0, "New name", False)
    assert row.sent_by == ["02:00:00:00:00:02", "02:00:00:00:00:01"]
    # The addresses stay, as Bermuda offers them too, each pointing at it.
    assert found["02:00:00:00:00:01"].beacon == BEACON
    assert found["02:00:00:00:00:01"].changes is True
    assert found["02:00:00:00:00:02"].changes is None


def test_a_receiver_that_stopped_hearing_is_left_out() -> None:
    found = combine(
        [
            advert(
                "02:00:00:00:00:01",
                age=1.0,
                signals={
                    "gone": (-30, 90.0),
                    "now": (-70, 1.0),
                    "lately": (-50, 61.0),
                    "unsaid": (-90, None),
                },
            )
        ]
    )
    assert found["02:00:00:00:00:01"].signals == {
        "now": -70,
        "lately": -50,
        "unsaid": -90,
    }


def test_only_a_public_address_is_kept_for_its_maker() -> None:
    found = combine(
        [
            advert("02:00:00:00:00:01", address_type="public"),
            advert("02:00:00:00:00:02", address_type="random"),
            advert("02:00:00:00:00:03"),
        ]
    )
    assert [row.public_address for row in found.values()] == [
        "02:00:00:00:00:01",
        None,
        None,
    ]


def test_last_heard_is_the_newest_any_receiver_has() -> None:
    """Home Assistant's own time can lag behind the proxies'."""
    found = combine(
        [advert("02:00:00:00:00:01", age=56.0, signals={"hall": (-70, 2.0)})]
    )
    assert found["02:00:00:00:00:01"].age == 2.0


@pytest.mark.parametrize("stamped", [True, False])
def test_a_beacons_old_address_doesnt_outshout_its_new_one(stamped: bool) -> None:
    """Each address is fresh by its own report; the beacon by its newest."""
    old = advert(
        "02:00:00:00:00:01",
        age=90.0,
        manufacturer_data={76: ibeacon()},
        signals={"hall": (-30, 90.0 if stamped else None)},
    )
    new = advert(
        "02:00:00:00:00:02",
        age=2.0,
        manufacturer_data={76: ibeacon()},
        signals={"hall": (-70, 2.0 if stamped else None)},
    )
    assert combine([old, new])[BEACON].signals == {"hall": -70}
