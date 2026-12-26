"""The public, read-only floor plan (#939): one document, two ways to ask.

The ``get_floor_plan`` action and the ``area_occupancy/floor_plan/get``
websocket command both return what ``async_floor_plan`` builds. See
docs/docs/technical/floor-plan-api.md.

The plan's ``geo`` anchor is the home's location. It is given only to a
signed-in administrator who asks: an action run by an automation has no
user, so it never gets it.
"""

from __future__ import annotations

from typing import Any, Final

import probatio as vol

from homeassistant.auth.models import User
from homeassistant.components import websocket_api

# Typed upstream with probatio's ``All`` left generic (see panel/page.py).
from homeassistant.components.websocket_api import websocket_command  # pyright: ignore[reportUnknownVariableType]
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.typing import VolDictType

from ..const import DOMAIN
from ..integrations.external_plan import TOOLS
from ..panel.devices import placements_view
from ..panel.floor_plan import async_load_plans
from ..utils import loaded_coordinator
from .document import plan_document, select_floors


class UnknownFloor(ServiceValidationError):
    """The plan has no floor by that id."""

    def __init__(self, floor_id: str, known: str) -> None:
        """Say which floors it has."""
        super().__init__(
            translation_domain=DOMAIN,
            translation_key="unknown_floor",
            translation_placeholders={"floor_id": floor_id, "known": known},
        )


def _geo(
    building: dict[str, Any], asked: bool, user: User | None, source: str
) -> tuple[dict[str, float] | None, str]:
    """The home's location if this caller may have it, and why if not."""
    if not asked:
        return None, "not_requested"
    if user is None:
        return None, "no_user"
    if not (user.is_active and user.is_admin):
        return None, "not_admin"
    # AOD's own anchor only: nothing else of another tool's file is given.
    anchor = building.get("geo") if source == "aod" else None
    if anchor is None:
        return None, "not_set"
    return {"lat": anchor["lat"], "lon": anchor["lon"]}, "included"


async def async_floor_plan(
    hass: HomeAssistant,
    *,
    floor_id: str | None = None,
    include_geo: bool = False,
    user: User | None = None,
) -> dict[str, Any]:
    """The floor plan document, of one floor or all.

    Another tool's plan while it is the source, else AOD's own, as the
    Occupancy page does. With neither, ``source`` is "none" and the lists are empty.
    Raises UnknownFloor when there is a plan and no such floor on it.
    """
    own, external = await async_load_plans(hass)
    building = own if external.building is None else external.building
    source = external.tool.source if external.tool else "aod"
    floors: list[dict[str, Any]] = building["floors"]
    if not floors:
        source = "none"
    elif floor_id is not None:
        floors = select_floors(floors, floor_id)
        if not floors:
            known = ", ".join(f["id"] for f in building["floors"])
            raise UnknownFloor(floor_id, known)
    # The whole plan's, then those floors': which model shows an entity (#1110)
    # is decided across floors.
    wanted = {floor["id"] for floor in floors}
    placements = [
        placement
        for placement in placements_view(hass, building, source=source)
        if placement["floor_id"] in wanted
    ]
    document = plan_document(building, floors, placements, source=source)
    document["revision"] = external.revision
    # Why a set-up tool's file that is there isn't the source.
    for tool in TOOLS:
        document[f"{tool.source}_problem"] = external.problems.get(tool.source)
    document["geo"], document["geo_status"] = _geo(building, include_geo, user, source)
    return document


GET_FLOOR_PLAN_SCHEMA: Final = vol.Schema(
    {
        vol.Optional("floor_id"): cv.string,
        vol.Optional("include_geo", default=False): cv.boolean,
    }
)

_WS_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/get",
    vol.Optional("floor_id"): str,
    vol.Optional("include_geo", default=False): bool,
}


@websocket_command(_WS_SCHEMA)
@websocket_api.async_response
async def ws_floor_plan_get(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """The floor plan document (#939), for cards and other integrations."""
    if loaded_coordinator(hass) is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    try:
        document = await async_floor_plan(
            hass,
            floor_id=msg.get("floor_id"),
            include_geo=msg["include_geo"],
            user=connection.user,
        )
    except UnknownFloor as err:
        connection.send_error(msg["id"], "not_found", str(err))
        return
    connection.send_result(msg["id"], document)
