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
from .data.forecast import build_area_time_priors
from .data.prior import DEFAULT_SLOT_MINUTES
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
        websocket_api.async_register_command(hass, ws_area)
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
        # As of the latest refresh, which is when the overview is sent.
        "probability": round(area.tick_probability(), 4),
        "threshold": round(area.threshold(), 4),
        "occupied": area.tick_occupied(),
        "prior": round(area.area_prior(), 4),
        "decay": round(area.decay(), 4),
        "held": bool(hold is not None and hold.held),
        "occupancy_entity_id": area.occupancy_entity_id,
        "drivers": drivers,
    }


def _sensor_detail(hass: HomeAssistant, entity: Any) -> dict[str, Any]:
    """One sensor as the area tab shows it: what it reads and what was learned."""
    state = hass.states.get(entity.entity_id)
    gaussian = entity.learned_gaussian_params
    factor = evidence_value(entity)
    return {
        "entity_id": entity.entity_id,
        "name": state.name if state is not None else entity.entity_id,
        "input_type": entity.type.input_type.value,
        "weight": round(entity.weight, 3),
        "evidence": round(factor, 3),
        "active": factor >= 1.0,
        "decaying": 0.0 < factor < 1.0,
        "available": bool(entity.available),
        "prob_given_true": round(entity.prob_given_true, 4),
        "prob_given_false": round(entity.prob_given_false, 4),
        "analysis_error": entity.analysis_error,
        "likelihood_source": getattr(entity, "likelihood_source", None),
        "gaussian": (
            {
                "mean_occupied": round(gaussian.mean_occupied, 3),
                "std_occupied": round(gaussian.std_occupied, 3),
                "mean_unoccupied": round(gaussian.mean_unoccupied, 3),
                "std_unoccupied": round(gaussian.std_unoccupied, 3),
            }
            if gaussian is not None
            else None
        ),
    }


def area_detail(hass: HomeAssistant, area: Area) -> dict[str, Any]:
    """Everything the area tab shows for one area.

    Blocking (the weekly matrix may load the time-prior cache), so call it
    in the executor.
    """
    weekly = build_area_time_priors(area, DEFAULT_SLOT_MINUTES)
    coordinator = area.coordinator
    boost = coordinator.adjacency_boost_for(area.area_name)
    modifier = coordinator.adjacency_decay_modifier_for(area.area_name)
    sensors = sorted(
        (_sensor_detail(hass, e) for e in area.entities.entities.values()),
        key=lambda s: (-s["evidence"], s["input_type"], s["name"]),
    )
    return {
        **area_overview(hass, area),
        "half_life": area.config.decay.half_life,
        "decay_enabled": area.config.decay.enabled,
        "weekly": {
            "slots": weekly["slots_baseline"],
            "data_points": weekly["data_points"],
            "current_slot": weekly["current_slot"],
            "slot_minutes": weekly["slot_minutes"],
        },
        "sensors": sensors,
        "adjacency": {
            # Configured by area id; shown by name where the area is loaded.
            "neighbours": [
                next(
                    (
                        name
                        for name, other in coordinator.areas.items()
                        if other.config.area_id == neighbour
                    ),
                    neighbour,
                )
                for neighbour in area.config.adjacent_areas
            ],
            "boost_from": boost.trajectory_prev if boost and boost.fired else None,
            "decay_modifier": round(modifier.decay_modifier, 3) if modifier else 1.0,
        },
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


_AREA_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/area",
    vol.Required("area_name"): str,
}


@websocket_api.websocket_command(_AREA_SCHEMA)
@websocket_api.async_response
async def ws_area(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """One area in detail, for the area tab."""
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    area = coordinator.areas.get(msg["area_name"])
    if area is None:
        connection.send_error(
            msg["id"], "not_found", f"No area named '{msg['area_name']}'"
        )
        return
    result = await hass.async_add_executor_job(area_detail, hass, area)
    connection.send_result(msg["id"], result)
