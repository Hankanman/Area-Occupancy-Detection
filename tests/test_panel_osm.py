"""The OpenStreetMap commands, end to end, against a mocked server (#948).

The home here is in open sea, and no request leaves the machine.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
import json
import logging
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import pytest
from pytest_homeassistant.common import async_fire_time_changed

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.neonplan import NeonPlanRead
from custom_components.area_occupancy.data.osm_geometry import Frame
from custom_components.area_occupancy.panel import async_register_panel
from custom_components.area_occupancy.panel_osm import (
    DEFAULT_SERVER,
    MAX_REPLY_BYTES,
    USER_AGENT,
    ws_osm_forget,
)
from homeassistant.components.met.const import (
    DEFAULT_HOME_LATITUDE as DEFAULT_LAT,
    DEFAULT_HOME_LONGITUDE as DEFAULT_LON,
)
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util

LAT, LON = -42.123456, -123.654321
LOOKUP = f"{DOMAIN}/floor_plan/osm_lookup"


def _reply(number: str = "7") -> dict[str, Any]:
    frame = Frame(LAT, LON)
    corners = [(-4, -3), (4, -3), (4, 3), (-4, 3), (-4, -3)]
    ring = [list(reversed(frame.to_degrees(*c))) for c in corners]
    return {
        "osm_type": "way",
        "category": "building",
        "type": "house",
        "name": "",
        "address": {"house_number": number, "road": "Nowhere Road", "postcode": "ZZ1"},
        "extratags": {},
        "geojson": {"type": "Polygon", "coordinates": [ring]},
    }


@pytest.fixture
async def send(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    hass_ws_client: Any,
) -> Any:
    """Send one websocket command to the registered page and get its reply."""
    assert await async_setup_component(hass, "websocket_api", {})
    hass.data[DOMAIN] = coordinator
    hass.config.latitude, hass.config.longitude = LAT, LON
    with (
        patch.object(hass.http, "register_view", Mock(), create=True),
        patch(
            "custom_components.area_occupancy.panel.panel_custom.async_register_panel",
            AsyncMock(),
        ),
    ):
        await async_register_panel(hass)
    client = await hass_ws_client(hass)
    last = [0]

    async def _send(type_: str, **more: Any) -> dict[str, Any]:
        last[0] += 1
        await client.send_json({"id": last[0], "type": type_, **more})
        return await client.receive_json()

    return _send


async def test_look_up_accept_and_remove(
    send: Any,
    aioclient_mock: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, "custom_components.area_occupancy")
    aioclient_mock.get(DEFAULT_SERVER, json=_reply())
    assert DEFAULT_SERVER == "https://nominatim.openstreetmap.org/reverse"
    # Loading the plan sends nothing.
    await send(f"{DOMAIN}/floor_plan")
    assert aioclient_mock.call_count == 0

    reply = await send(LOOKUP, consent=True)
    assert aioclient_mock.call_count == 1
    method, url, data, headers = aioclient_mock.mock_calls[0]
    assert method == "GET"
    assert str(url.with_query(None)) == DEFAULT_SERVER
    assert data is None
    assert dict(url.query) == {
        "lat": "-42.12346",
        "lon": "-123.65432",
        "format": "jsonv2",
        "zoom": "18",
        "layer": "address",
        "polygon_geojson": "1",
        "extratags": "1",
        "addressdetails": "1",
    }
    assert headers == {"User-Agent": USER_AGENT}
    assert USER_AGENT.startswith("AreaOccupancyDetection/")
    result = reply["result"]
    assert result["attribution"] == "© OpenStreetMap contributors"
    candidate = result["building"]
    assert candidate["house_number"] == "7"
    assert "anchor" not in candidate
    # The corners to draw on the map, as latitude and longitude.
    assert len(candidate["outline"]) == len(candidate["points"])
    for lat, lon in candidate["outline"]:
        assert (lat, lon) == pytest.approx((LAT, LON), abs=0.0002)
    # Of the address, only the number goes on.
    assert "Nowhere" not in json.dumps(reply)
    assert "ZZ1" not in json.dumps(reply)

    reply = await send(
        f"{DOMAIN}/floor_plan/osm_accept",
        lookup_id=result["lookup_id"],
    )
    assert reply["result"]["outline"]["attribution"]
    building = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    assert building["osm_outline"]["points"] == candidate["points"]
    assert building["osm_outline"]["attribution_url"]
    assert "geo" not in building
    # Drawing a room keeps the outline.
    area_id = (await send(f"{DOMAIN}/floor_plan"))["result"]["areas"][0]["area_id"]
    await send(f"{DOMAIN}/floor_plan/save", rooms={area_id: [100, 100, 300, 300]})
    building = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    assert building["osm_outline"]["points"] == candidate["points"]

    # The anchor is stored, and given only to an admin who asks (#939).
    # The public document has no plan until a room is drawn.
    document = (await send(f"{DOMAIN}/floor_plan/get"))["result"]
    assert document["geo"] is None
    assert "osm_outline" not in json.dumps(document)
    document = (await send(f"{DOMAIN}/floor_plan/get", include_geo=True))["result"]
    assert document["geo"]["lat"] == pytest.approx(LAT, abs=0.001)

    assert (await send(f"{DOMAIN}/floor_plan/osm_remove"))["success"]
    building = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    assert "osm_outline" not in building
    assert building["floors"]
    reply = await send(f"{DOMAIN}/floor_plan/osm_remove")
    assert reply["error"]["code"] == "not_found"
    # Only the lookup asked anything of the server, and nothing said where.
    assert aioclient_mock.call_count == 1
    assert "42.12" not in caplog.text
    assert "123.65" not in caplog.text
    assert "Nowhere" not in caplog.text


@pytest.mark.parametrize("consent", [{}, {"consent": False}])
async def test_nothing_is_sent_without_a_yes(
    send: Any, aioclient_mock: Any, consent: dict[str, Any]
) -> None:
    reply = await send(LOOKUP, **consent)
    assert reply["error"]["code"] == "consent_required"
    assert aioclient_mock.call_count == 0


async def test_only_an_admin_may(
    send: Any, aioclient_mock: Any, hass_admin_user: Any
) -> None:
    hass_admin_user.groups = []
    for type_, more in (
        (LOOKUP, {"consent": True}),
        (f"{DOMAIN}/floor_plan/osm_accept", {"lookup_id": "x"}),
        (f"{DOMAIN}/floor_plan/osm_remove", {}),
    ):
        assert (await send(type_, **more))["error"]["code"] == "unauthorized"
    assert aioclient_mock.call_count == 0


async def test_a_neonplan_plan_is_left_alone(send: Any, aioclient_mock: Any) -> None:
    with patch(
        "custom_components.area_occupancy.panel_floor_plan._neonplan",
        AsyncMock(return_value=NeonPlanRead({"floors": []})),
    ):
        for type_, more in (
            (LOOKUP, {"consent": True}),
            (f"{DOMAIN}/floor_plan/osm_accept", {"lookup_id": "x"}),
        ):
            assert (await send(type_, **more))["error"]["code"] == "read_only"
    assert aioclient_mock.call_count == 0


async def test_a_picked_point_and_server(send: Any, aioclient_mock: Any) -> None:
    server = "https://nominatim.example.test/reverse"
    aioclient_mock.get(server, json=_reply())
    reply = await send(LOOKUP, consent=True, server=server, latitude=LAT, longitude=LON)
    assert reply["success"]
    assert str(aioclient_mock.mock_calls[0][1].with_query(None)) == server


@pytest.mark.parametrize(
    ("more", "code"),
    [
        ({"server": "http://nominatim.example.test/"}, "invalid_server"),
        ({"server": "https://user:pw@nominatim.example.test/"}, "invalid_server"),
        ({"server": "https://"}, "invalid_server"),
        ({"server": "https://[bad"}, "invalid_server"),
        ({"server": 4}, "invalid_server"),
        ({"latitude": 1.0}, "invalid_point"),
        ({"latitude": "1", "longitude": 2}, "invalid_point"),
        ({"latitude": 91, "longitude": 2}, "invalid_point"),
        ({"latitude": 1, "longitude": 181}, "invalid_point"),
        ({"latitude": 1, "longitude": -181}, "invalid_point"),
    ],
)
async def test_bad_input_sends_nothing(
    send: Any, aioclient_mock: Any, more: dict[str, Any], code: str
) -> None:
    assert (await send(LOOKUP, consent=True, **more))["error"]["code"] == code
    assert aioclient_mock.call_count == 0


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        ({"exc": aiohttp.ClientConnectionError(f"{LAT}")}, "cannot_connect"),
        ({"exc": TimeoutError()}, "cannot_connect"),
        ({"status": 302}, "cannot_connect"),
        ({"status": 500, "text": f"{LAT}"}, "cannot_connect"),
        ({"status": 403}, "server_busy"),
        ({"status": 429}, "server_busy"),
        # What a broken server answers, with a 200.
        ({"text": "<html>Internal error</html>"}, "unreadable_reply"),
        ({"text": "[" * 100_000}, "unreadable_reply"),
        ({"json": []}, "unreadable_reply"),
        ({"json": {"error": {"code": 400}}}, "unreadable_reply"),
        # Valid JSON and a house, so only its size can refuse it.
        ({"json": {**_reply(), "pad": "x" * MAX_REPLY_BYTES}}, "unreadable_reply"),
        ({"json": {"error": "Unable to geocode"}}, "nothing_found"),
        ({"json": {**_reply(), "category": "highway"}}, "nothing_found"),
    ],
)
async def test_failures_are_plain_and_not_retried(
    send: Any,
    aioclient_mock: Any,
    caplog: pytest.LogCaptureFixture,
    answer: dict[str, Any],
    code: str,
) -> None:
    aioclient_mock.get(DEFAULT_SERVER, **answer)
    reply = await send(LOOKUP, consent=True)
    assert reply["error"]["code"] == code
    assert "42" not in reply["error"]["message"].replace("429", "")
    assert aioclient_mock.call_count == 1
    assert "42.12" not in caplog.text


async def test_one_lookup_at_a_time(
    hass: HomeAssistant, send: Any, aioclient_mock: Any
) -> None:
    hass.data.setdefault(f"{DOMAIN}_osm_lookup_lock", asyncio.Lock())
    async with hass.data[f"{DOMAIN}_osm_lookup_lock"]:
        reply = await send(LOOKUP, consent=True)
    assert reply["error"]["code"] == "in_progress"
    assert aioclient_mock.call_count == 0


async def test_a_stale_choice_is_refused(send: Any, aioclient_mock: Any) -> None:
    accept = f"{DOMAIN}/floor_plan/osm_accept"
    assert (await send(accept, lookup_id="x"))["error"]["code"] == "not_found"
    aioclient_mock.get(DEFAULT_SERVER, json=_reply())
    lookup_id = (await send(LOOKUP, consent=True))["result"]["lookup_id"]
    assert (await send(accept, lookup_id="x"))["error"]["code"] == "not_found"
    # A second lookup replaces the first.
    newer = (await send(LOOKUP, consent=True))["result"]["lookup_id"]
    reply = await send(accept, lookup_id=lookup_id)
    assert reply["error"]["code"] == "not_found"
    assert (await send(accept, lookup_id=newer))["success"]
    # Once accepted, nothing is held.
    reply = await send(accept, lookup_id=newer)
    assert reply["error"]["code"] == "not_found"


async def test_the_same_spot_is_asked_about_once(
    send: Any, aioclient_mock: Any
) -> None:
    aioclient_mock.get(DEFAULT_SERVER, json=_reply())
    first = (await send(LOOKUP, consent=True))["result"]
    # The same to about a metre, so the same request.
    again = await send(LOOKUP, consent=True, latitude=LAT - 0.000001, longitude=LON)
    assert again["result"]["building"] == first["building"]
    assert aioclient_mock.call_count == 1
    assert (await send(ACCEPT, lookup_id=again["result"]["lookup_id"]))["success"]
    # Accepting is being done: nothing is kept.
    await send(LOOKUP, consent=True)
    assert aioclient_mock.call_count == 2
    # So is Cancel.
    await send(FORGET)
    await send(LOOKUP, consent=True)
    assert aioclient_mock.call_count == 3
    # Another server is another question.
    other = "https://nominatim.example.test/reverse"
    aioclient_mock.get(other, json=_reply())
    await send(LOOKUP, consent=True, server=other)
    assert aioclient_mock.call_count == 4


async def test_nothing_found_is_remembered_and_leaves_nothing_to_accept(
    send: Any, aioclient_mock: Any
) -> None:
    server = "https://nominatim.example.test/reverse"
    aioclient_mock.get(DEFAULT_SERVER, json=_reply())
    aioclient_mock.get(server, json={"error": "Unable to geocode"})
    lookup_id = (await send(LOOKUP, consent=True))["result"]["lookup_id"]
    for _ in range(2):
        reply = await send(LOOKUP, consent=True, server=server)
        assert reply["error"]["code"] == "nothing_found"
    assert aioclient_mock.call_count == 2
    assert (await send(ACCEPT, lookup_id=lookup_id))["error"]["code"] == "not_found"


@pytest.mark.parametrize("home", [(0, 0), (DEFAULT_LAT, DEFAULT_LON)])
async def test_a_home_nobody_set_is_not_looked_up(
    hass: HomeAssistant, send: Any, aioclient_mock: Any, home: tuple[float, float]
) -> None:
    hass.config.latitude, hass.config.longitude = home
    reply = await send(LOOKUP, consent=True)
    assert reply["error"]["code"] == "no_home_location"
    assert aioclient_mock.call_count == 0
    # A click on the map is still a place to ask about.
    aioclient_mock.get(DEFAULT_SERVER, json=_reply())
    assert (await send(LOOKUP, consent=True, latitude=LAT, longitude=LON))["success"]


async def test_requests_are_a_second_apart(send: Any, aioclient_mock: Any) -> None:
    aioclient_mock.get(DEFAULT_SERVER, json=_reply())
    with patch(
        "custom_components.area_occupancy.panel_osm.asyncio.sleep", AsyncMock()
    ) as sleep:
        await send(LOOKUP, consent=True)
        sleep.assert_not_awaited()
        await send(LOOKUP, consent=True, latitude=LAT + 0.001, longitude=LON)
    sleep.assert_awaited_once()
    assert 0 < sleep.await_args_list[0].args[0] <= 1


async def test_remove_works_under_neonplan_and_forgets_the_lookup(
    send: Any, aioclient_mock: Any
) -> None:
    aioclient_mock.get(DEFAULT_SERVER, json=_reply())
    accept = f"{DOMAIN}/floor_plan/osm_accept"
    lookup_id = (await send(LOOKUP, consent=True))["result"]["lookup_id"]
    assert (await send(accept, lookup_id=lookup_id))["success"]
    lookup_id = (await send(LOOKUP, consent=True))["result"]["lookup_id"]
    with patch(
        "custom_components.area_occupancy.panel_floor_plan._neonplan",
        AsyncMock(return_value=NeonPlanRead({"floors": []})),
    ):
        assert (await send(f"{DOMAIN}/floor_plan/osm_remove"))["success"]
    building = (await send(f"{DOMAIN}/floor_plan"))["result"]["building"]
    assert "osm_outline" not in building
    reply = await send(accept, lookup_id=lookup_id)
    assert reply["error"]["code"] == "not_found"


async def test_redirects_are_not_followed(send: Any) -> None:
    session = Mock()
    session.get.side_effect = aiohttp.ClientError
    with patch(
        "custom_components.area_occupancy.panel_osm.async_get_clientsession",
        return_value=session,
    ):
        assert (await send(LOOKUP, consent=True))["error"]["code"] == "cannot_connect"
    session.get.assert_called_once()
    assert session.get.call_args.kwargs["allow_redirects"] is False
    assert session.get.call_args.kwargs["timeout"].total == 30


@pytest.mark.parametrize(
    ("command", "more"),
    [
        (LOOKUP, {"consent": True}),
        (f"{DOMAIN}/floor_plan/osm_accept", {"lookup_id": "x"}),
        (f"{DOMAIN}/floor_plan/osm_remove", {}),
        (f"{DOMAIN}/floor_plan/osm_forget", {}),
    ],
)
async def test_an_unknown_key_is_named_but_its_value_never_logged(
    send: Any,
    aioclient_mock: Any,
    caplog: pytest.LogCaptureFixture,
    command: str,
    more: dict[str, Any],
) -> None:
    reply = await send(command, **more, lat=LAT)
    assert reply["error"] == {"code": "invalid_format", "message": "Unknown key: lat"}
    assert "42.12" not in caplog.text
    assert aioclient_mock.call_count == 0


async def test_a_consent_that_is_not_true_is_not_repeated(
    send: Any, caplog: pytest.LogCaptureFixture
) -> None:
    reply = await send(LOOKUP, consent=f"{LAT}")
    assert reply["error"]["code"] == "consent_required"
    assert "42.12" not in caplog.text


ACCEPT = f"{DOMAIN}/floor_plan/osm_accept"
FORGET = f"{DOMAIN}/floor_plan/osm_forget"


async def test_cancel_drops_the_held_lookup(send: Any, aioclient_mock: Any) -> None:
    aioclient_mock.get(DEFAULT_SERVER, json=_reply())
    lookup_id = (await send(LOOKUP, consent=True))["result"]["lookup_id"]
    assert (await send(FORGET))["success"]
    reply = await send(ACCEPT, lookup_id=lookup_id)
    assert reply["error"]["code"] == "not_found"


async def test_cancel_while_looking_keeps_nothing(
    hass: HomeAssistant, send: Any
) -> None:
    async def fetch(*_: object) -> bytes:
        # Cancel arrives while the server is still answering.
        ws_osm_forget(hass, Mock(), {"id": 1, "type": FORGET})
        return json.dumps(_reply()).encode()

    with patch("custom_components.area_occupancy.panel_osm._fetch", fetch):
        lookup_id = (await send(LOOKUP, consent=True))["result"]["lookup_id"]
    reply = await send(ACCEPT, lookup_id=lookup_id)
    assert reply["error"]["code"] == "not_found"


async def test_a_held_lookup_is_dropped_after_ten_minutes(
    hass: HomeAssistant, send: Any, aioclient_mock: Any
) -> None:
    aioclient_mock.get(DEFAULT_SERVER, json=_reply())
    lookup_id = (await send(LOOKUP, consent=True))["result"]["lookup_id"]
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=590))
    await hass.async_block_till_done()
    assert hass.data[f"{DOMAIN}_osm_lookup"].lookup_id == lookup_id
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=601))
    await hass.async_block_till_done()
    assert f"{DOMAIN}_osm_lookup" not in hass.data
    reply = await send(ACCEPT, lookup_id=lookup_id)
    assert reply["error"]["code"] == "not_found"


@pytest.mark.parametrize("admin", [True, False])
async def test_under_neonplan_an_admin_is_told_a_position_is_held(
    send: Any, aioclient_mock: Any, hass_admin_user: Any, admin: bool
) -> None:
    aioclient_mock.get(DEFAULT_SERVER, json=_reply())
    neon = patch(
        "custom_components.area_occupancy.panel_floor_plan._neonplan",
        AsyncMock(return_value=NeonPlanRead({"floors": []})),
    )
    with neon:
        assert "location_held" not in (await send(f"{DOMAIN}/floor_plan"))["result"]
    lookup_id = (await send(LOOKUP, consent=True))["result"]["lookup_id"]
    assert (await send(ACCEPT, lookup_id=lookup_id))["success"]
    if not admin:
        hass_admin_user.groups = []
    with neon:
        result = (await send(f"{DOMAIN}/floor_plan"))["result"]
    assert result.get("location_held", False) is admin
    # A flag, never the place.
    assert "-42." not in json.dumps(result)


async def test_a_lookup_that_fails_leaves_nothing_to_accept(
    send: Any, aioclient_mock: Any
) -> None:
    server = "https://nominatim.example.test/reverse"
    aioclient_mock.get(DEFAULT_SERVER, json=_reply())
    aioclient_mock.get(server, status=500)
    lookup_id = (await send(LOOKUP, consent=True))["result"]["lookup_id"]
    assert not (await send(LOOKUP, consent=True, server=server))["success"]
    assert (await send(ACCEPT, lookup_id=lookup_id))["error"]["code"] == "not_found"
