"""The Occupancy page: a sidebar panel for what AOD knows (#712).

Registers a custom panel ("Occupancy" in the sidebar) and the websocket
commands the page reads. The page is plain ES modules in
``frontend/panel/`` (no build step), reusing Home Assistant's own elements
and theme variables. The page also reads AOD's entities live through ``hass``;
the commands carry what entities don't.

The panel exists while at least one config entry is loaded: it is added
with the first and removed with the last. The module itself is a static
path, which Home Assistant can't unregister, so that part is done once per
start.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import probatio as vol

from homeassistant.components import frontend, panel_custom, websocket_api
from homeassistant.components.http import StaticPathConfig
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.typing import VolDictType
from homeassistant.loader import async_get_integration

from .const import DOMAIN, FRONTEND_DIR, FRONTEND_URL_BASE
from .utils import evidence_value

if TYPE_CHECKING:
    from .area import Area
    from .coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)

PANEL_URL_PATH: Final = "area-occupancy"
PANEL_COMPONENT: Final = "area-occupancy-panel"
PANEL_DIR: Final = "panel"
PANEL_ENTRY: Final = "area-occupancy-panel.js"
PANEL_TITLE: Final = "Occupancy"
PANEL_ICON: Final = "mdi:home-analytics"
_STATIC_KEY: Final = f"{DOMAIN}_panel_static"
_COMMANDS_KEY: Final = f"{DOMAIN}_panel_commands"


async def async_register_panel(hass: HomeAssistant) -> None:
    """Add the Occupancy page to the sidebar (idempotent).

    A missing module is logged and skipped: the page is a companion and
    must never stop the integration loading.
    """
    if not hass.data.get(_COMMANDS_KEY):
        websocket_api.async_register_command(hass, ws_overview)
        hass.data[_COMMANDS_KEY] = True

    if PANEL_URL_PATH in hass.data.get(frontend.DATA_PANELS, {}):
        return

    panel_dir = Path(__file__).parent / FRONTEND_DIR / PANEL_DIR
    if not await hass.async_add_executor_job((panel_dir / PANEL_ENTRY).is_file):
        _LOGGER.warning(
            "Occupancy page not found in %s; the sidebar page is unavailable",
            panel_dir,
        )
        return
    base = f"{FRONTEND_URL_BASE}/{PANEL_DIR}"
    if not hass.data.get(_STATIC_KEY):
        # The whole directory: the entry module imports its siblings.
        await hass.http.async_register_static_paths(
            [StaticPathConfig(base, str(panel_dir), cache_headers=False)]
        )
        hass.data[_STATIC_KEY] = True

    integration = await async_get_integration(hass, DOMAIN)
    await panel_custom.async_register_panel(
        hass,
        frontend_url_path=PANEL_URL_PATH,
        webcomponent_name=PANEL_COMPONENT,
        sidebar_title=PANEL_TITLE,
        sidebar_icon=PANEL_ICON,
        # The version in the URL is the cache key, so each release loads
        # the page it shipped with.
        module_url=f"{base}/{PANEL_ENTRY}?v={integration.version}",
        require_admin=False,
        # The app bar pads for the notch and home bar itself; HA's panel
        # host would pad again.
        handle_safe_area=True,
    )


@callback
def async_unregister_panel(hass: HomeAssistant) -> None:
    """Take the Occupancy page out of the sidebar (the last entry unloaded)."""
    if PANEL_URL_PATH in hass.data.get(frontend.DATA_PANELS, {}):
        frontend.async_remove_panel(hass, PANEL_URL_PATH)


# --- Data for the page ---


def area_overview(hass: HomeAssistant, area: Area) -> dict[str, Any]:
    """One area as the overview shows it: where it stands and why."""
    drivers: list[dict[str, Any]] = []
    for entity_id, entity in area.entities.entities.items():
        factor = evidence_value(entity)
        if factor <= 0:
            continue
        state = hass.states.get(entity_id)
        drivers.append(
            {
                "entity_id": entity_id,
                "name": state.name if state is not None else entity_id,
                "input_type": entity.type.input_type.value,
                "evidence": round(factor, 3),
                "decaying": factor < 1.0,
                "weight": round(entity.weight, 3),
            }
        )
    drivers.sort(key=lambda d: (-d["evidence"], -d["weight"]))
    hold = area.coordinator.door_hold_for(area.area_name)
    return {
        "area_name": area.area_name,
        "area_id": area.config.area_id,
        "purpose": str(area.config.purpose),
        "probability": round(area.probability(), 4),
        "threshold": round(area.threshold(), 4),
        "occupied": area.occupied(),
        "prior": round(area.area_prior(), 4),
        "decay": round(area.decay(), 4),
        "held": bool(hold is not None and hold.held),
        "occupancy_entity_id": area.occupancy_entity_id,
        "drivers": drivers,
    }


def overview(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> dict[str, Any]:
    """Every area's overview, in the order they were configured."""
    return {"areas": [area_overview(hass, area) for area in coordinator.areas.values()]}


_OVERVIEW_SCHEMA: VolDictType = {vol.Required("type"): f"{DOMAIN}/overview"}


@websocket_api.websocket_command(_OVERVIEW_SCHEMA)
@callback
def ws_overview(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Subscribe to the overview: one now, then one on every refresh."""
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return

    @callback
    def _send() -> None:
        try:
            payload = overview(hass, coordinator)
        except Exception as err:  # noqa: BLE001 - the page must not take the socket down
            _LOGGER.debug("Overview failed: %s", err)
            payload = {"areas": [], "error": str(err)}
        connection.send_message(websocket_api.event_message(msg["id"], payload))

    unsubscribe: Callable[[], None] = coordinator.async_add_listener(_send)
    connection.subscriptions[msg["id"]] = unsubscribe
    connection.send_result(msg["id"])
    _send()
