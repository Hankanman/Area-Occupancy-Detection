"""The page's Bermuda guide (#1109): read-only and for administrators.

``integrations/bermuda/guide.py`` works out what it shows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import probatio as vol

from homeassistant.components import websocket_api
from homeassistant.components.websocket_api import (
    async_response,
    require_admin,
    websocket_command,  # pyright: ignore[reportUnknownVariableType]
)

from ..const import CONF_CARRIED_DEVICES, DOMAIN
from ..integrations.bermuda.guide import bermuda_setup
from ..utils import loaded_coordinator

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.typing import VolDictType


_BERMUDA_SETUP_SCHEMA: VolDictType = {vol.Required("type"): f"{DOMAIN}/bermuda_setup"}


@websocket_command(_BERMUDA_SETUP_SCHEMA)
@require_admin
@async_response
async def ws_bermuda_setup(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Send how far the Bermuda setup has got. Changes nothing."""
    if (coordinator := loaded_coordinator(hass)) is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    ticked = list(coordinator.config_entry.options.get(CONF_CARRIED_DEVICES, []))
    connection.send_result(msg["id"], await bermuda_setup(hass, ticked))
