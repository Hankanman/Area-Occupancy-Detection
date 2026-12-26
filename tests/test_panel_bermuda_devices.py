"""The ``area_occupancy/bermuda_devices`` command (#1127). All made up."""

from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.panel.bermuda_devices import _vendors
from custom_components.area_occupancy.panel.page import async_register_panel
from homeassistant import components
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)
from homeassistant.setup import async_setup_component

from .loaded import load
from .test_data_bermuda_devices import BEACON, UUID, ibeacon
from .test_panel_receivers import _proxy

VENDOR = "aiooui.get_vendor"
PROXY_SOURCE = "AA:BB:CC:11:22:32"


class Scanner:
    """A receiver and what it heard: address -> (rssi, seconds ago, details)."""

    def __init__(self, source: str, heard: dict[str, tuple[int, float, dict]]) -> None:
        self.source = source
        self.discovered_devices_and_advertisement_data = {
            address: (Mock(details=details), Mock(rssi=rssi))
            for address, (rssi, _, details) in heard.items()
        }
        self.discovered_device_timestamps = {
            address: 1000.0 - age for address, (_, age, _) in heard.items()
        }


def info(
    address: str,
    name: str | None = None,
    data: dict[int, bytes] | None = None,
    age: float = 3.0,
    details: dict[str, Any] | None = None,
    uuids: list[str] | None = None,
) -> Mock:
    found = Mock(
        address=address,
        manufacturer_data=data or {},
        service_uuids=uuids or [],
        service_data={},
        time=1000.0 - age,
        device=Mock(details=details or {}),
    )
    found.name = name or address
    return found


@pytest.fixture
async def ask(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> Any:
    assert await async_setup_component(hass, "websocket_api", {})
    load(hass, coordinator)
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.page.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    last = [0]

    async def _ask(
        infos: list[Mock] | None = None, scanners: list[Scanner] | None = None
    ) -> Any:
        """The rows by their value, with Bluetooth stood in for."""
        last[0] += 1
        fake = Mock(
            MONOTONIC_TIME=Mock(return_value=1000.0),
            async_current_scanners=Mock(return_value=scanners or []),
            async_discovered_service_info=Mock(return_value=infos or []),
        )
        with patch.object(components, "bluetooth", fake, create=True):
            await client.send_json({"id": last[0], "type": f"{DOMAIN}/bermuda_devices"})
            reply = await client.receive_json()
        if not reply["success"]:
            return reply
        if infos and "bluetooth" in hass.config.components:
            fake.async_discovered_service_info.assert_called_once_with(
                hass, connectable=False
            )
        return {row["value"]: row for row in reply["result"]["devices"]}

    return _ask


def _device(
    hass: HomeAssistant, domain: str, *connection: str, **updates: Any
) -> dr.DeviceEntry:
    entry = MockConfigEntry(domain=domain)
    entry.add_to_hass(hass)
    devices = dr.async_get(hass)
    device = devices.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={(domain, connection[1])},
        connections={(connection[0], connection[1])},
        name=updates.pop("name", None),
        manufacturer=updates.pop("maker", None),
    )
    return devices.async_update_device(device.id, **updates) if updates else device


def _phone(
    hass: HomeAssistant, beacon_id: str, state: str = "Transmitting"
) -> dr.DeviceEntry:
    entry = MockConfigEntry(domain="mobile_app")
    entry.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("mobile_app", "made-up")},
        name="Robin's phone",
    )
    entities = er.async_get(hass)
    # Named nothing like a transmitter: it is found by what it is.
    sensor = entities.async_get_or_create(
        "sensor",
        "mobile_app",
        "made-up-sensor",
        suggested_object_id="renamed_by_someone",
        device_id=device.id,
    )
    tracker = entities.async_get_or_create(
        "device_tracker", "mobile_app", "made-up-tracker", device_id=device.id
    )
    hass.states.async_set(
        sensor.entity_id, state, {"id": beacon_id, "Transmitting power": "low"}
    )
    hass.states.async_set(
        "person.robin", "home", {"device_trackers": [tracker.entity_id]}
    )
    return device


async def test_nothing_without_bluetooth(ask: Any, hass: HomeAssistant) -> None:
    _phone(hass, f"{UUID}_100_40004")
    assert await ask([info("02:00:00:00:00:01")]) == {}


async def test_admins_only(ask: Any, hass_admin_user: Any) -> None:
    hass_admin_user.groups = []
    assert (await ask())["error"]["code"] == "unauthorized"


async def test_an_unknown_device_and_who_hears_it(
    ask: Any, hass: HomeAssistant
) -> None:
    hass.config.components.add("bluetooth")
    proxy, _ = _proxy(hass)
    area = ar.async_get(hass).async_create("Made-up room")
    dr.async_get(hass).async_update_device(proxy.id, area_id=area.id)
    address = "02:00:00:00:00:01"
    heard = {address: (-58, 2.0, {"address_type": 1})}
    with patch(VENDOR, Mock(return_value="Nobody")) as vendor:
        rows = await ask(
            [info(address, age=2.4)],
            # The second is a scanner with no device, so it can't be named.
            [Scanner(PROXY_SOURCE, heard), Scanner("02:00:00:00:00:99", heard)],
        )
    assert rows[address] == {
        "value": address,
        "kind": "other",
        "name": None,
        "device_id": None,
        "area_id": None,
        "maker": None,
        "maker_certain": False,
        "type": None,
        "likely": None,
        "signals": [{"device_id": proxy.id, "area_id": area.id, "rssi": -58}],
        "age": 2,
        # Told by the proxy, though the main list didn't say.
        "changes": True,
        "beacon": None,
        "people": [],
        "transmitting": None,
        "power": None,
    }
    # A random address is nobody's to look up.
    vendor.assert_not_called()


async def test_the_maker_of_a_public_address(ask: Any, hass: HomeAssistant) -> None:
    hass.config.components.add("bluetooth")
    address = "02:00:00:00:00:01"
    with patch(VENDOR, Mock(return_value="Made-up Ltd")):
        rows = await ask([info(address, details={"address_type": 0})])
    assert rows[address]["maker"] == "Made-up"
    assert rows[address]["changes"] is False
    assert rows[address]["maker_certain"] is True


async def test_devices_home_assistant_has(ask: Any, hass: HomeAssistant) -> None:
    hass.config.components.add("bluetooth")
    area = ar.async_get(hass).async_create("Made-up room")
    by_ble, by_wifi = "02:00:00:00:00:01", "02:00:00:00:00:02"
    renamed = "02:00:00:00:00:03"
    scales = _device(
        hass,
        "made_up",
        dr.CONNECTION_BLUETOOTH,
        by_ble.upper(),
        name="Scales",
        maker="Made-up Ltd",
        area_id=area.id,
    )
    _device(hass, "made_up_two", dr.CONNECTION_NETWORK_MAC, by_wifi, name="Speaker")
    # Bermuda's own name is a stand-in, until a person chooses one.
    _device(
        hass,
        "bermuda",
        dr.CONNECTION_BLUETOOTH,
        "02:00:00:00:00:04",
        name="bermuda_x",
    )
    _device(
        hass,
        "bermuda",
        dr.CONNECTION_BLUETOOTH,
        renamed.upper(),
        name="bermuda_y",
        name_by_user="Keys",
    )
    rows = await ask([info(a) for a in (by_ble, by_wifi, renamed, "02:00:00:00:00:04")])
    assert [
        (rows[a]["kind"], rows[a]["name"], rows[a]["area_id"], rows[a]["maker"])
        for a in (by_ble, by_wifi, renamed, "02:00:00:00:00:04")
    ] == [
        ("known", "Scales", area.id, "Made-up"),
        ("known", "Speaker", None, None),
        ("known", "Keys", None, None),
        ("other", None, None, None),
    ]
    assert rows[by_ble]["device_id"] == scales.id


async def test_a_beacon_is_known_through_its_address(
    ask: Any, hass: HomeAssistant
) -> None:
    hass.config.components.add("bluetooth")
    source = "02:00:00:00:00:01"
    _device(hass, "made_up", dr.CONNECTION_BLUETOOTH, source.upper(), name="Tag")
    rows = await ask([info(source, data={76: ibeacon()})])
    assert (rows[BEACON.upper()]["kind"], rows[BEACON.upper()]["name"]) == (
        "known",
        "Tag",
    )
    assert rows[source]["beacon"] == BEACON.upper()


async def test_an_unknown_beacon(ask: Any, hass: HomeAssistant) -> None:
    hass.config.components.add("bluetooth")
    rows = await ask([info("02:00:00:00:00:01", data={76: ibeacon()})])
    assert rows[BEACON.upper()]["kind"] == "beacon"
    assert rows[BEACON.upper()]["changes"] is False
    assert rows[BEACON.upper()]["maker"] is None


@pytest.mark.parametrize(("state", "on"), [("Transmitting", True), ("Stopped", False)])
async def test_a_phone_is_listed_heard_or_not(
    ask: Any, hass: HomeAssistant, state: str, on: bool
) -> None:
    hass.config.components.add("bluetooth")
    phone = _phone(hass, f"{UUID.upper()}_100_40004", state)
    quiet = (await ask())[BEACON.upper()]
    assert quiet == {
        "value": BEACON.upper(),
        "kind": "phone",
        "name": "Robin's phone",
        "device_id": phone.id,
        "area_id": None,
        "maker": None,
        "maker_certain": False,
        "type": None,
        "likely": None,
        "signals": [],
        "age": None,
        "changes": False,
        "beacon": None,
        "people": ["person.robin"],
        "transmitting": on,
        "power": "low",
    }
    heard = (await ask([info("02:00:00:00:00:01", data={76: ibeacon()})]))[
        BEACON.upper()
    ]
    assert (heard["kind"], heard["name"], heard["age"]) == (
        "phone",
        "Robin's phone",
        3,
    )


async def test_the_whole_id_must_match(ask: Any, hass: HomeAssistant) -> None:
    """Every phone has the same major and minor unless someone changes them."""
    hass.config.components.add("bluetooth")
    _phone(hass, "00000000-0000-0000-0000-000000000000_100_40004")
    rows = await ask([info("02:00:00:00:00:01", data={76: ibeacon()})])
    assert rows[BEACON.upper()]["kind"] == "beacon"


async def test_the_strongest_receiver_comes_first(
    ask: Any, hass: HomeAssistant
) -> None:
    hass.config.components.add("bluetooth")
    hall, _ = _proxy(hass)
    den, _ = _proxy(hass, "Den proxy", "aa:bb:cc:11:22:40")
    address = "02:00:00:00:00:01"
    for strong, weak in ((hall, den), (den, hall)):
        sources = {hall.id: PROXY_SOURCE, den.id: "AA:BB:CC:11:22:42"}
        rows = await ask(
            [info(address)],
            [
                Scanner(sources[weak.id], {address: (-90, 1.0, {})}),
                Scanner(sources[strong.id], {address: (-50, 1.0, {})}),
            ],
        )
        assert [s["device_id"] for s in rows[address]["signals"]] == [
            strong.id,
            weak.id,
        ]


async def test_makers_from_the_broadcast_and_the_address(
    ask: Any, hass: HomeAssistant
) -> None:
    hass.config.components.add("bluetooth")
    said, unsure, random, sender = (
        "00:00:5e:00:00:01",
        "00:00:5e:00:00:02",
        "00:00:5e:00:00:03",
        "00:00:5e:00:00:04",
    )
    tile = "0000feed-0000-1000-8000-00805f9b34fb"
    with patch(VENDOR, Mock(return_value="Made-up Ltd")):
        rows = await ask(
            [
                info(said, uuids=[tile], details={"address_type": 0}),
                info(unsure),
                info(random, details={"address_type": 1}),
                info(sender, data={76: ibeacon()}, details={"address_type": 0}),
            ]
        )
    assert [
        (rows[a]["maker"], rows[a]["maker_certain"], rows[a]["type"])
        for a in (said.upper(), unsure.upper(), random.upper(), BEACON.upper())
    ] == [
        ("Tile", True, "Tile tracker"),
        ("Made-up", False, None),
        (None, False, None),
        ("Made-up", True, None),
    ]


async def test_a_likely_device(ask: Any, hass: HomeAssistant) -> None:
    hass.config.components.add("bluetooth")
    proxy, _ = _proxy(hass)
    area = ar.async_get(hass).async_create("Made-up room")
    dr.async_get(hass).async_update_device(proxy.id, area_id=area.id)
    bar = _device(
        hass,
        "made_up",
        dr.CONNECTION_NETWORK_MAC,
        "00:00:5e:10:00:10",
        name="Lounge Soundbar",
        area_id=area.id,
        maker="Samsung Electronics Co.,Ltd",
    )
    near, named, maker = (
        "00:00:5e:10:00:12",
        "00:00:5e:20:00:01",
        "00:00:5e:20:00:02",
    )
    random = "00:00:5e:10:00:11"
    heard = {maker: (-50, 1.0, {}), named: (-80, 1.0, {})}
    with patch(VENDOR, Mock(return_value=None)):
        rows = await ask(
            [
                info(near),
                info(named, "lounge soundbar"),
                info(maker, data={0x75: b"x"}, details={"address_type": 0}),
                info(random, details={"address_type": 1}),
                # Next to the proxy's own network address, which isn't offered.
                info("aa:bb:cc:11:22:33"),
            ],
            [Scanner(PROXY_SOURCE, heard)],
        )
    expected = {"device_id": bar.id, "name": "Lounge Soundbar", "area_id": area.id}
    for address, reason, strong in (
        (near, "address", True),
        (named, "name", True),
        (maker, "maker", False),
    ):
        assert rows[address.upper()]["likely"] == expected | {
            "reason": reason,
            "strong": strong,
        }
    assert rows[random.upper()]["likely"] is None
    assert rows["AA:BB:CC:11:22:33"]["likely"] is None


@pytest.mark.parametrize(
    ("details", "address", "data", "guessed"),
    [
        ({"address_type": 0}, "00:00:5e:20:00:02", {}, True),
        ({}, "00:00:5e:20:00:02", {}, False),
        # Sure of the maker, but not that the address stays.
        ({}, "00:00:5e:20:00:02", {0x75: b""}, False),
        # A changing address is never guessed by its maker alone.
        ({"address_type": 1}, "42:00:5e:20:00:02", {0x75: b""}, False),
    ],
)
async def test_an_unsure_maker_guesses_nothing(
    ask: Any,
    hass: HomeAssistant,
    details: dict[str, Any],
    address: str,
    data: dict[int, bytes],
    guessed: bool,
) -> None:
    hass.config.components.add("bluetooth")
    proxy, _ = _proxy(hass)
    area = ar.async_get(hass).async_create("Made-up room")
    dr.async_get(hass).async_update_device(proxy.id, area_id=area.id)
    _device(
        hass,
        "made_up",
        dr.CONNECTION_NETWORK_MAC,
        "00:00:5e:10:00:10",
        area_id=area.id,
        maker="Samsung Electronics Co.,Ltd",
    )
    with patch(VENDOR, Mock(return_value="Samsung Electronics Co.,Ltd")):
        rows = await ask(
            [info(address, data=data, details=details)],
            [Scanner(PROXY_SOURCE, {address: (-50, 1.0, {})})],
        )
    assert bool(rows[address.upper()]["likely"]) is guessed


async def test_no_guess_for_what_is_matched_exactly(
    ask: Any, hass: HomeAssistant
) -> None:
    hass.config.components.add("bluetooth")
    address = "00:00:5e:00:00:01"
    _device(hass, "made_up", dr.CONNECTION_BLUETOOTH, address.upper(), name="Tag")
    _device(hass, "made_up_two", dr.CONNECTION_NETWORK_MAC, "00:00:5e:00:00:02")
    rows = await ask([info(address)])
    assert rows[address.upper()]["likely"] is None


@pytest.mark.parametrize(
    ("domain", "updates", "guessed"),
    [
        ("made_up", {}, True),
        ("bluetooth", {}, False),
        ("bermuda", {}, False),
        (DOMAIN, {}, False),
        ("made_up", {"disabled_by": dr.DeviceEntryDisabler.USER}, False),
        ("made_up", {"entry_type": dr.DeviceEntryType.SERVICE}, False),
    ],
)
async def test_what_can_be_guessed_at(
    ask: Any,
    hass: HomeAssistant,
    domain: str,
    updates: dict[str, Any],
    guessed: bool,
) -> None:
    hass.config.components.add("bluetooth")
    proxy, _ = _proxy(hass)
    # Home Assistant's own Bluetooth device for a proxy isn't the proxy.
    stands_for = {"source_config_entry_id": "x", "source_device_id": proxy.id}
    entry = MockConfigEntry(
        domain=domain, data=stands_for if domain == "bluetooth" else {}
    )
    entry.add_to_hass(hass)
    devices = dr.async_get(hass)
    thing = devices.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={(domain, "thing")},
        name="Thing",
        entry_type=updates.get("entry_type"),
    )
    if "disabled_by" in updates:
        devices.async_update_device(thing.id, disabled_by=updates["disabled_by"])
    address = "02:00:00:00:00:01"
    rows = await ask(
        [info(address, "Thing")],
        [Scanner(PROXY_SOURCE, {address: (-50, 1.0, {})})],
    )
    assert bool(rows[address]["likely"]) is guessed


async def test_a_device_of_ours_is_not_a_match(ask: Any, hass: HomeAssistant) -> None:
    hass.config.components.add("bluetooth")
    address = "02:00:00:00:00:01"
    _device(hass, DOMAIN, dr.CONNECTION_BLUETOOTH, address.upper(), name="An area")
    assert (await ask([info(address)]))[address]["kind"] == "other"


@pytest.mark.parametrize("suffix", ["", "_02:00:00:00:00:0A"])
async def test_a_beacon_the_ibeacon_tracker_has(
    ask: Any, hass: HomeAssistant, suffix: str
) -> None:
    hass.config.components.add("bluetooth")
    entry = MockConfigEntry(domain="ibeacon")
    entry.add_to_hass(hass)
    uuid, major, minor = BEACON.split("_")
    dashed = f"{uuid[:8]}-{uuid[8:12]}-{uuid[12:16]}-{uuid[16:20]}-{uuid[20:]}"
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("ibeacon", f"{dashed}_{major}_{minor}{suffix}")},
        name="Tracked beacon",
    )
    rows = await ask([info("02:00:00:00:00:0a", data={76: ibeacon()})])
    row = rows[BEACON.upper()]
    assert (row["kind"], row["name"], row["device_id"]) == (
        "known",
        "Tracked beacon",
        device.id,
    )


async def test_a_sure_maker_of_a_beacons_senders_comes_first(
    ask: Any, hass: HomeAssistant
) -> None:
    hass.config.components.add("bluetooth")
    unsure, sure = "00:00:5e:00:00:01", "00:00:5e:00:00:02"
    names = {unsure: "Unsure", sure: "Sure"}
    with patch(VENDOR, Mock(side_effect=lambda a: names[a.lower()])):
        rows = await ask(
            [
                info(unsure, data={76: ibeacon()}),
                info(sure, data={76: ibeacon()}, details={"address_type": 0}),
            ]
        )
    row = rows[BEACON.upper()]
    assert (row["maker"], row["maker_certain"]) == ("Sure", True)


async def test_one_bad_row_leaves_the_others(ask: Any, hass: HomeAssistant) -> None:
    hass.config.components.add("bluetooth")
    good, bad = "02:00:00:00:00:01", "02:00:00:00:00:02"

    def vendor(address: str) -> None:
        if address.lower() == bad:
            raise ValueError("Made-up trouble")

    with patch(VENDOR, Mock(side_effect=vendor)):
        rows = await ask(
            [
                info(good, details={"address_type": 0}),
                info(bad, details={"address_type": 0}),
            ]
        )
    assert list(rows) == [good]


async def test_an_unknown_scanners_time_still_dates_a_row(
    ask: Any, hass: HomeAssistant
) -> None:
    hass.config.components.add("bluetooth")
    address = "02:00:00:00:00:01"
    rows = await ask(
        [info(address, age=56.0)],
        [Scanner("02:00:00:00:00:ff", {address: (-50, 1.0, {})})],
    )
    assert (rows[address]["age"], rows[address]["signals"]) == (1, [])


async def test_an_unreadable_maker_list_only_costs_the_makers() -> None:
    with (
        patch("aiooui.is_loaded", return_value=False),
        patch("aiooui.async_load", side_effect=OSError("gone")),
    ):
        vendor = await _vendors()
    assert vendor(PROXY_SOURCE) is None
