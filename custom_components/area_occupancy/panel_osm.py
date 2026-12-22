"""Find the house's outline on OpenStreetMap, for the floor plan (#948).

Looking it up sends a location to a stranger's server, so it happens only when
an administrator says yes in that very call: never on a schedule, at start-up
or again after a failure. The location, the server's reply and the plan's
anchor are never logged, and no error message repeats them.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime
import json
import secrets
from typing import Any, Final, cast

import aiohttp
import probatio as vol
from yarl import URL

from homeassistant.components import websocket_api

# Typed upstream with probatio's ``All`` left generic (see panel.py).
from homeassistant.components.websocket_api import websocket_command  # pyright: ignore[reportUnknownVariableType]
from homeassistant.core import HassJob, HomeAssistant, callback
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.event import async_call_later
from homeassistant.helpers.typing import VolDictType

from .const import DEVICE_SW_VERSION, DOMAIN
from .data.floor_plan import (
    OSM_ATTRIBUTION,
    OSM_ATTRIBUTION_URL,
    OSM_OUTLINE_KEY,
    outline_for_page,
)
from .data.osm_outline import (
    Candidate,
    build_query,
    candidates,
    parse_reply,
    remove_outline_from,
    set_outline_from,
)
from .panel_floor_plan import neonplan_is_source, plan_change, save_plan

# A default must cover the whole world, and its published policy must allow
# use by apps; see docs/docs/technical/floor-plan-format.md.
DEFAULT_SERVER: Final = "https://overpass.private.coffee/api/interpreter"
USER_AGENT: Final = (
    f"AreaOccupancyDetection/{DEVICE_SW_VERSION} "
    "(+https://github.com/Hankanman/Area-Occupancy-Detection)"
)
_TIMEOUT: Final = aiohttp.ClientTimeout(total=30)
# Far more than the buildings within 50 m of anywhere.
MAX_REPLY_BYTES: Final = 2 * 1024 * 1024
_LOOKUP_LOCK: Final = f"{DOMAIN}_osm_lookup_lock"
# The last lookup's buildings, in memory only, for one to be accepted: until
# the page says it is done with them, or for this long.
_LOOKUP: Final = f"{DOMAIN}_osm_lookup"
_HELD_SECONDS: Final = 600
# Counts Cancels, so a lookup still running keeps nothing.
_CANCELLED: Final = f"{DOMAIN}_osm_cancelled"


class LookupFailed(Exception):
    """Why there is nothing to show, as an error code and words for people."""

    def __init__(self, code: str, message: str) -> None:
        """Keep the code beside the message."""
        super().__init__(message)
        self.code: str = code
        self.message: str = message


def _server_url(value: str) -> URL:
    """An https address without credentials, or LookupFailed."""
    invalid = LookupFailed("invalid_server", "The server must be an https:// address")
    try:
        url = URL(value)
        usable = (
            url.scheme == "https"
            and bool(url.host)
            and url.user is None
            and url.password is None
            and len(value) <= 255
        )
    except ValueError:
        raise invalid from None
    if not usable:
        raise invalid
    return url


def _point(hass: HomeAssistant, msg: dict[str, Any]) -> tuple[float, float]:
    """The picked point, or else Home Assistant's home location."""
    if "latitude" not in msg and "longitude" not in msg:
        lat, lon = hass.config.latitude, hass.config.longitude
        if lat == 0 and lon == 0:
            raise LookupFailed(
                "no_home_location", "Home Assistant has no home location set"
            )
        return lat, lon
    lat, lon = msg.get("latitude"), msg.get("longitude")
    if (
        not isinstance(lat, int | float)
        or not isinstance(lon, int | float)
        or not (-90 <= lat <= 90 and -180 <= lon <= 180)
    ):
        raise LookupFailed("invalid_point", "That isn't a place on the map")
    return float(lat), float(lon)


async def _fetch(hass: HomeAssistant, url: URL, query: str) -> bytes:
    """The server's reply to one request. Redirects are not followed."""
    body = bytearray()
    try:
        async with async_get_clientsession(hass).post(
            url,
            data={"data": query},
            headers={"User-Agent": USER_AGENT},
            timeout=_TIMEOUT,
            # A redirect could send the location anywhere, http included.
            allow_redirects=False,
        ) as response:
            if response.status in (429, 504):
                raise LookupFailed(
                    "server_busy", "The map server is busy: try again later"
                )
            if response.status != 200:
                raise LookupFailed(
                    "cannot_connect",
                    f"The map server answered with HTTP {response.status}",
                )
            async for chunk in response.content.iter_chunked(65536):
                body += chunk
                if len(body) > MAX_REPLY_BYTES:
                    raise LookupFailed(
                        "unreadable_reply", "The map server's reply is too large"
                    )
    # Not chained or logged: aiohttp's errors can name the address.
    except aiohttp.ClientError, TimeoutError, ValueError:
        raise LookupFailed("cannot_connect", "Couldn't reach the map server") from None
    return bytes(body)


def _buildings(body: bytes, lat: float, lon: float) -> list[Candidate]:
    """The reply's candidates (executor: the geometry takes a while)."""
    try:
        reply: object = json.loads(body)
    except ValueError, RecursionError:
        reply = None
    footprints = parse_reply(reply)
    if footprints is None:
        raise LookupFailed(
            "unreadable_reply", "The map server's reply couldn't be read"
        )
    # Overpass reports running out of time or memory in a 200 reply, after
    # whatever it had found: the house may be among what is missing.
    if "remark" in cast("dict[str, object]", reply):
        raise LookupFailed("server_busy", "The map server is busy: try again later")
    if found := candidates(footprints, lat, lon):
        return found
    raise LookupFailed("nothing_found", "OpenStreetMap has no building there")


def _listed(index: int, candidate: Candidate) -> dict[str, Any]:
    """A candidate as the page gets it: without its anchor."""
    listed = asdict(candidate)
    del listed["anchor"]
    return {"candidate_id": index, **listed}


def _forget(hass: HomeAssistant) -> None:
    """Drop the last lookup's buildings."""
    if held := hass.data.pop(_LOOKUP, None):
        held[2]()


def _hold(hass: HomeAssistant, lookup_id: str, found: list[Candidate]) -> None:
    """Keep a lookup's buildings for a while."""
    _forget(hass)

    @callback
    def expire(_: datetime) -> None:
        _forget(hass)

    cancel = async_call_later(
        hass, _HELD_SECONDS, HassJob(expire, cancel_on_shutdown=True)
    )
    hass.data[_LOOKUP] = (lookup_id, found, cancel)


def _known(
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
    schema: VolDictType,
) -> bool:
    """Refuse a key the command doesn't take, naming it and never its value."""
    taken = {"id", *(str(key) for key in schema if key is not vol.Extra)}
    if unknown := sorted(set(msg) - taken):
        connection.send_error(
            msg["id"], "invalid_format", f"Unknown key: {', '.join(unknown)}"
        )
        return False
    return True


def _loaded(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> bool:
    if hass.data.get(DOMAIN) is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return False
    return True


async def _own_plan(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> bool:
    """Whether AOD's own plan is the one drawn, so can take an outline."""
    if not _loaded(hass, connection, msg):
        return False
    if await neonplan_is_source(hass):
        connection.send_error(
            msg["id"], "read_only", "The floor plan comes from NeonPlan 3D"
        )
        return False
    return True


# VolDictType has no word for vol.Extra, hence the casts.
_LOOKUP_SCHEMA: VolDictType = cast(
    "VolDictType",
    {
        vol.Required("type"): f"{DOMAIN}/floor_plan/osm_lookup",
        # Checked by hand, unknown keys too: a schema error repeats the value
        # into the log.
        vol.Optional("consent", default=False): object,
        vol.Optional("latitude"): object,
        vol.Optional("longitude"): object,
        vol.Optional("server"): object,
        vol.Extra: object,
    },
)


@websocket_command(_LOOKUP_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_osm_lookup(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """The buildings OpenStreetMap has around a point, nearest first."""
    if not _known(connection, msg, _LOOKUP_SCHEMA):
        return
    if msg["consent"] is not True:
        connection.send_error(
            msg["id"],
            "consent_required",
            "Looking up the house sends its location to a public server: say yes first",
        )
        return
    # NeonPlan's plan can't take an outline, so nothing is sent for it.
    if not await _own_plan(hass, connection, msg):
        return
    lock: asyncio.Lock = hass.data.setdefault(_LOOKUP_LOCK, asyncio.Lock())
    if lock.locked():
        connection.send_error(msg["id"], "in_progress", "A lookup is already running")
        return
    async with lock:
        _forget(hass)
        cancelled = hass.data.get(_CANCELLED, 0)
        try:
            server = msg.get("server", DEFAULT_SERVER)
            url = _server_url(server if isinstance(server, str) else "")
            lat, lon = _point(hass, msg)
            body = await _fetch(hass, url, build_query(lat, lon))
            found = await hass.async_add_executor_job(_buildings, body, lat, lon)
        except LookupFailed as err:
            connection.send_error(msg["id"], err.code, err.message)
            return
        lookup_id = secrets.token_hex(8)
        if hass.data.get(_CANCELLED, 0) == cancelled:
            _hold(hass, lookup_id, found)
    connection.send_result(
        msg["id"],
        {
            "lookup_id": lookup_id,
            "candidates": [_listed(i, c) for i, c in enumerate(found)],
            "attribution": OSM_ATTRIBUTION,
            "attribution_url": OSM_ATTRIBUTION_URL,
        },
    )


_ACCEPT_SCHEMA: VolDictType = cast(
    "VolDictType",
    {
        vol.Required("type"): f"{DOMAIN}/floor_plan/osm_accept",
        vol.Required("lookup_id"): str,
        vol.Required("candidate_id"): vol.All(int, vol.Range(min=0)),
        vol.Extra: object,
    },
)


@websocket_command(_ACCEPT_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_osm_accept(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Keep one building of the last lookup as the plan's outline."""
    if not _known(connection, msg, _ACCEPT_SCHEMA):
        return
    if not await _own_plan(hass, connection, msg):
        return
    lookup_id, found, _ = hass.data.get(_LOOKUP, (None, [], None))
    index: int = msg["candidate_id"]
    if msg["lookup_id"] != lookup_id or index >= len(found):
        connection.send_error(
            msg["id"], "not_found", "That lookup has gone: look up the house again"
        )
        return
    async with plan_change(hass) as plan:
        building = set_outline_from(plan, found[index])
        await save_plan(hass, building)
    # Nothing more needs the other buildings, their numbers or their anchors.
    _forget(hass)
    connection.send_result(
        msg["id"],
        {"outline": outline_for_page(building[OSM_OUTLINE_KEY])},
    )


_REMOVE_SCHEMA: VolDictType = cast(
    "VolDictType",
    {
        vol.Required("type"): f"{DOMAIN}/floor_plan/osm_remove",
        vol.Extra: object,
    },
)


@websocket_command(_REMOVE_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_osm_remove(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Take OpenStreetMap's outline, and the anchor, off the plan."""
    if not _known(connection, msg, _REMOVE_SCHEMA):
        return
    # Even while NeonPlan's plan is drawn: this only takes our own data away.
    if not _loaded(hass, connection, msg):
        return
    _forget(hass)
    async with plan_change(hass) as plan:
        building = remove_outline_from(plan)
        if building is not None:
            await save_plan(hass, building)
    if building is None:
        connection.send_error(msg["id"], "not_found", "The plan has no outline")
        return
    connection.send_result(msg["id"], {})


_FORGET_SCHEMA: VolDictType = cast(
    "VolDictType",
    {
        vol.Required("type"): f"{DOMAIN}/floor_plan/osm_forget",
        vol.Extra: object,
    },
)


@websocket_command(_FORGET_SCHEMA)
@websocket_api.require_admin
@callback
def ws_osm_forget(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Cancel: keep nothing of the last lookup, or of one still running."""
    if not _known(connection, msg, _FORGET_SCHEMA):
        return
    hass.data[_CANCELLED] = hass.data.get(_CANCELLED, 0) + 1
    _forget(hass)
    connection.send_result(msg["id"], {})


# Registered by panel.py with the rest of the page's commands.
OSM_COMMANDS: Final = (ws_osm_lookup, ws_osm_accept, ws_osm_remove, ws_osm_forget)
