"""Find the house's outline on OpenStreetMap, for the floor plan (#948).

Looking it up sends a location to a stranger's server, so it happens only when
an administrator says yes in that very call: never on a schedule, at start-up
or again after a failure. The location, the server's reply and the plan's
anchor are never logged, and no error message repeats them.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import math
import secrets
from typing import Any, Final, cast

import aiohttp
import probatio as vol
from yarl import URL

from homeassistant.components import websocket_api

# Typed upstream with probatio's ``All`` left generic (see panel.py).
from homeassistant.components.websocket_api import websocket_command  # pyright: ignore[reportUnknownVariableType]
from homeassistant.core import CALLBACK_TYPE, HassJob, HomeAssistant, callback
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
    parse_reply,
    pick_building,
    remove_outline_from,
    request_params,
    set_outline_from,
)
from .panel_floor_plan import neonplan_is_source, plan_change, save_plan

# OpenStreetMap's own, under its usage policy
# (https://operations.osmfoundation.org/policies/nominatim/): a lookup an end
# user asks for, at most one a second, attributed, and the server changeable
# without an update.
DEFAULT_SERVER: Final = "https://nominatim.openstreetmap.org/reverse"
_SECONDS_APART: Final = 1.0
_ASKED_AT: Final = f"{DOMAIN}_osm_asked_at"
USER_AGENT: Final = (
    f"AreaOccupancyDetection/{DEVICE_SW_VERSION} "
    "(+https://github.com/Hankanman/Area-Occupancy-Detection)"
)
_TIMEOUT: Final = aiohttp.ClientTimeout(total=30)
# Far more than one building's outline and address.
MAX_REPLY_BYTES: Final = 2 * 1024 * 1024
_LOOKUP_LOCK: Final = f"{DOMAIN}_osm_lookup_lock"
# The lookups since the page was last done, in memory only: until it says it
# is done, or for this long after the newest one.
_LOOKUP: Final = f"{DOMAIN}_osm_lookup"
_HELD_SECONDS: Final = 600
# Where Home Assistant is before anyone says otherwise (``met`` has the same).
_FACTORY_HOME: Final = (52.3731339, 4.8903147)
# Counts Cancels, so a lookup still running keeps nothing.
_CANCELLED: Final = f"{DOMAIN}_osm_cancelled"


@dataclass
class _Held:
    """What the lookups so far have found."""

    # By server and the place as sent, so one spot isn't asked about twice.
    answers: dict[tuple[str, str, str], Candidate | None] = field(default_factory=dict)
    # The newest one, which is the one to accept.
    lookup_id: str = ""
    building: Candidate | None = None
    cancel: CALLBACK_TYPE | None = None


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
        if (lat, lon) in ((0, 0), _FACTORY_HOME):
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


async def _fetch(hass: HomeAssistant, url: URL, params: dict[str, str]) -> bytes:
    """The server's reply to one request. Redirects are not followed."""
    wait = hass.data.get(_ASKED_AT, -math.inf) + _SECONDS_APART - hass.loop.time()
    if wait > 0:
        await asyncio.sleep(wait)
    hass.data[_ASKED_AT] = hass.loop.time()
    body = bytearray()
    try:
        async with async_get_clientsession(hass).get(
            url,
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=_TIMEOUT,
            # A redirect could send the location anywhere, http included.
            allow_redirects=False,
        ) as response:
            if response.status in (403, 429):
                raise LookupFailed(
                    "server_busy",
                    "The map server is refusing or busy: try again later",
                )
            if response.status != 200:
                raise LookupFailed(
                    "cannot_connect",
                    f"The map server answered with HTTP {response.status}",
                )
            async for chunk in response.content.iter_chunked(65536):
                body += chunk
                if len(body) > MAX_REPLY_BYTES:
                    raise _broken()
    # Not chained or logged: aiohttp's errors can name the address.
    except aiohttp.ClientError, TimeoutError, ValueError:
        raise LookupFailed("cannot_connect", "Couldn't reach the map server") from None
    return bytes(body)


def _broken() -> LookupFailed:
    return LookupFailed(
        "unreadable_reply", "The map server isn't working properly: try again later"
    )


def _building(body: bytes, lat: float, lon: float) -> Candidate | None:
    """The reply's building (executor: the geometry takes a while)."""
    try:
        reply: object = json.loads(body)
    except ValueError, RecursionError:
        raise _broken() from None
    found = parse_reply(reply)
    if found is None:
        raise _broken()
    return pick_building(found, lat, lon)


def _listed(building: Candidate) -> dict[str, Any]:
    """The building as the page gets it: without its anchor."""
    listed = asdict(building)
    del listed["anchor"]
    return listed


def _forget(hass: HomeAssistant) -> None:
    """Drop everything the lookups found."""
    held: _Held | None = hass.data.pop(_LOOKUP, None)
    if held and held.cancel:
        held.cancel()


def _hold(
    hass: HomeAssistant,
    lookup_id: str,
    place: tuple[str, str, str],
    building: Candidate | None,
) -> None:
    """Keep a lookup's answer for a while, as the one to accept."""
    held: _Held = hass.data.setdefault(_LOOKUP, _Held())
    held.answers[place] = building
    held.lookup_id, held.building = lookup_id, building

    @callback
    def expire(_: datetime) -> None:
        _forget(hass)

    if held.cancel:
        held.cancel()
    held.cancel = async_call_later(
        hass, _HELD_SECONDS, HassJob(expire, cancel_on_shutdown=True)
    )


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
    """The building OpenStreetMap has at a point."""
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
        cancelled = hass.data.get(_CANCELLED, 0)
        held: _Held | None = hass.data.get(_LOOKUP)
        if held:
            # Whatever this one brings, the last answer is no longer on show.
            held.building = None
        try:
            server = msg.get("server", DEFAULT_SERVER)
            url = _server_url(server if isinstance(server, str) else "")
            lat, lon = _point(hass, msg)
            params = request_params(lat, lon)
            place = (str(url), params["lat"], params["lon"])
            if held and place in held.answers:
                found = held.answers[place]
            else:
                body = await _fetch(hass, url, params)
                found = await hass.async_add_executor_job(_building, body, lat, lon)
        except LookupFailed as err:
            connection.send_error(msg["id"], err.code, err.message)
            return
        lookup_id = secrets.token_hex(8)
        if hass.data.get(_CANCELLED, 0) == cancelled:
            _hold(hass, lookup_id, place, found)
    if found is None:
        connection.send_error(
            msg["id"], "nothing_found", "OpenStreetMap has no outline for this spot"
        )
        return
    connection.send_result(
        msg["id"],
        {
            "lookup_id": lookup_id,
            "building": _listed(found),
            "attribution": OSM_ATTRIBUTION,
            "attribution_url": OSM_ATTRIBUTION_URL,
        },
    )


_ACCEPT_SCHEMA: VolDictType = cast(
    "VolDictType",
    {
        vol.Required("type"): f"{DOMAIN}/floor_plan/osm_accept",
        vol.Required("lookup_id"): str,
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
    """Keep the last lookup's building as the plan's outline."""
    if not _known(connection, msg, _ACCEPT_SCHEMA):
        return
    if not await _own_plan(hass, connection, msg):
        return
    held: _Held | None = hass.data.get(_LOOKUP)
    found = held.building if held and msg["lookup_id"] == held.lookup_id else None
    if found is None:
        connection.send_error(
            msg["id"], "not_found", "That lookup has gone: look up the house again"
        )
        return
    async with plan_change(hass) as plan:
        building = set_outline_from(plan, found)
        await save_plan(hass, building)
    # Nothing more needs its number, name or anchor.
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
