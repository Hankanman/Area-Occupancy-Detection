"""Websocket commands for the house's outline from OpenStreetMap (#948).

The page shows OpenStreetMap's map through Home Assistant's ``map_tiles``,
reads the building shapes out of it, and sends one here to be kept. Nothing is
asked of any server from here. The corners, their place and the anchor are
never logged or put in an error message.
"""

from __future__ import annotations

from typing import Any, Final, cast

import probatio as vol

from homeassistant.components import websocket_api

# Not exported by ``websocket_api``'s stubs for pyright.
from homeassistant.components.websocket_api import websocket_command  # pyright: ignore[reportUnknownVariableType]
from homeassistant.core import HomeAssistant
from homeassistant.helpers.typing import VolDictType

from ..const import DOMAIN
from ..floor_plan.building import OSM_OUTLINE_KEY, outline_for_page
from ..floor_plan.osm_outline import (
    MoveError,
    move_outline_in,
    outline_from_corners,
    remove_outline_from,
    set_outline_from,
)
from ..floor_plan.store import external_refusal, plan_change, save_plan
from ..utils import loaded_coordinator


def _known(
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
    schema: VolDictType,
) -> bool:
    """Refuse a key the command doesn't take, naming it and never its value."""
    taken = {"id", *(str(key) for key in schema if isinstance(key, vol.Marker))}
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
    if loaded_coordinator(hass) is None:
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
    if refusal := await external_refusal(hass):
        connection.send_error(msg["id"], "read_only", refusal)
        return False
    return True


# VolDictType has no word for vol.Extra, hence the casts.
_SAVE_SCHEMA: VolDictType = cast(
    "VolDictType",
    {
        vol.Required("type"): f"{DOMAIN}/floor_plan/osm_save",
        # Checked by hand, unknown keys too: a schema error repeats the value
        # into the log.
        vol.Optional("latitude"): object,
        vol.Optional("longitude"): object,
        vol.Optional("corners"): object,
        vol.Optional("holes_dropped", default=False): object,
        vol.Extra: object,
    },
)


@websocket_command(_SAVE_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_osm_save(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Keep a building as the plan's outline."""
    if not _known(connection, msg, _SAVE_SCHEMA):
        return
    if not await _own_plan(hass, connection, msg):
        return
    found = await hass.async_add_executor_job(
        outline_from_corners,
        msg.get("latitude"),
        msg.get("longitude"),
        msg.get("corners"),
        msg["holes_dropped"],
    )
    if found is None:
        connection.send_error(
            msg["id"],
            "invalid_outline",
            "That shape can't be used as a house's outline",
        )
        return
    async with plan_change(hass) as plan:
        building = set_outline_from(plan, found)
        await save_plan(hass, building)
    connection.send_result(
        msg["id"],
        {"outline": outline_for_page(building[OSM_OUTLINE_KEY])},
    )


_MOVE_SCHEMA: VolDictType = cast(
    "VolDictType",
    {
        vol.Required("type"): f"{DOMAIN}/floor_plan/osm_move",
        vol.Optional("points"): object,
        vol.Optional("dx"): object,
        vol.Optional("dz"): object,
        vol.Optional("turns", default=0): object,
        vol.Extra: object,
    },
)


@websocket_command(_MOVE_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_osm_move(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Line the outline up with the rooms: shift it, turn it by quarters."""
    if not _known(connection, msg, _MOVE_SCHEMA):
        return
    if not await _own_plan(hass, connection, msg):
        return
    try:
        async with plan_change(hass) as plan:
            building = move_outline_in(
                plan,
                msg.get("points"),
                msg.get("dx"),
                msg.get("dz"),
                msg["turns"],
            )
            await save_plan(hass, building)
    except MoveError as err:
        connection.send_error(msg["id"], err.code, str(err))
        return
    connection.send_result(
        msg["id"], {"outline": outline_for_page(building[OSM_OUTLINE_KEY])}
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
    # Even while another tool's plan is drawn: this only takes our own data away.
    if not _loaded(hass, connection, msg):
        return
    async with plan_change(hass) as plan:
        building = remove_outline_from(plan)
        if building is not None:
            await save_plan(hass, building)
    if building is None:
        connection.send_error(msg["id"], "not_found", "The plan has no outline")
        return
    connection.send_result(msg["id"], {})


# Registered by panel/page.py with the rest of the page's commands.
OSM_COMMANDS: Final = (ws_osm_save, ws_osm_move, ws_osm_remove)
