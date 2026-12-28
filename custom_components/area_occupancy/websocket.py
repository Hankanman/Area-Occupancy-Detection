"""The refusals every websocket command shares."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .floor_plan.store import external_refusal
from .utils import loaded_coordinator

if TYPE_CHECKING:
    from homeassistant.components import websocket_api
    from homeassistant.core import HomeAssistant

    from .coordinator import AreaOccupancyCoordinator


def refuse_not_loaded(
    connection: websocket_api.ActiveConnection, msg: dict[str, Any]
) -> None:
    """Tell the page AOD isn't loaded; it waits for a reload and tries again."""
    connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")


def loaded_or_refuse(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> AreaOccupancyCoordinator | None:
    """The running coordinator, or None after refusing the command."""
    if (coordinator := loaded_coordinator(hass)) is None:
        refuse_not_loaded(connection, msg)
    return coordinator


async def own_plan(
    hass: HomeAssistant, connection: websocket_api.ActiveConnection, msg: dict[str, Any]
) -> AreaOccupancyCoordinator | None:
    """The coordinator when AOD's own plan is the one drawn, so can be edited.

    None after sending the error: AOD isn't loaded, or another tool draws the plan.
    """
    coordinator = loaded_or_refuse(hass, connection, msg)
    if coordinator is None:
        return None
    if refusal := await external_refusal(hass):
        connection.send_error(msg["id"], "read_only", refusal)
        return None
    return coordinator
