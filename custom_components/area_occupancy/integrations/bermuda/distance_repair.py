"""The repair for Bermuda's "Distance to" sensors being off (#1146).

Bermuda makes them switched off, and only they say roughly where in a room a
carried device is. It is raised only when turning them on would give that:
Bermuda running, a device ticked and enough proxies placed on one floor.
"""

from __future__ import annotations

from collections.abc import Mapping
import logging
from typing import TYPE_CHECKING, Any

from homeassistant.core import Event, callback
from homeassistant.helpers import entity_registry as er, issue_registry as ir
from homeassistant.helpers.debounce import Debouncer

from ...const import CONF_CARRIED_DEVICES, DOMAIN
from ...panel.bermuda import bermuda_setup
from .devices import BERMUDA_PLATFORM

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

    from ...coordinator import AreaOccupancyConfigEntry, AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)

DISTANCE_ISSUE = "bermuda_distance_sensors_off"
# The sensors are turned on one after another: look once, after the last.
_SETTLE_SECONDS = 2.0


def _off_by_default(setup: Mapping[str, Any]) -> dict[str, list[str]]:
    """The useful sensors off by Bermuda's default, by carried device id.

    One somebody turned off is their choice, so it is never among them, nor
    are others that wouldn't give a position without it.
    """
    found: dict[str, list[str]] = {}
    for row in setup["distances"]["devices"]:
        off = [
            sensor["entity_id"]
            for sensor in row["off"]
            if sensor["receiver"] in row["reachable"]
        ]
        if off:
            found[row["device_id"]] = off
    return found


def _unsettled(hass: HomeAssistant, setup: Mapping[str, Any]) -> bool:
    """Whether a device the repair is about can't be told of for a moment.

    Its sensors take a while to come back after Bermuda reloads. Taking the
    repair away meanwhile would forget that it was ignored.
    """
    issue = ir.async_get(hass).async_get_issue(DOMAIN, DISTANCE_ISSUE)
    about = str(((issue and issue.data) or {}).get("devices", "")).split(",")
    return any(
        d["device_id"] in about
        and d["ticked"]
        and d["status"] in ("missing", "waiting")
        for d in setup["devices"]
    )


async def async_check_distances(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """Raise the repair, or take it away."""
    ticked = list(coordinator.config_entry.options.get(CONF_CARRIED_DEVICES, []))
    off: dict[str, list[str]] = {}
    names: dict[str, str] = {}
    if ticked and coordinator.integration_config.health_enabled:
        setup = await bermuda_setup(hass, ticked)
        if setup["bermuda"]["state"] in ("starting", "failed"):
            # Nothing can be told until it runs, so what was said stands.
            return
        if setup["bermuda"]["state"] == "ready":
            off = _off_by_default(setup)
            names = {d["device_id"]: d["name"] for d in setup["devices"]}
            if not off and _unsettled(hass, setup):
                return
    if not off:
        ir.async_delete_issue(hass, DOMAIN, DISTANCE_ISSUE)
        return
    ir.async_create_issue(
        hass,
        DOMAIN,
        DISTANCE_ISSUE,
        data={"devices": ",".join(sorted(off))},
        is_fixable=True,
        severity=ir.IssueSeverity.WARNING,
        translation_key=DISTANCE_ISSUE,
        translation_placeholders={
            "devices": ", ".join(
                sorted((names[d] or d for d in off), key=str.casefold)
            ),
            "count": str(sum(map(len, off.values()))),
        },
    )


async def async_turn_on_distances(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> int:
    """Turn on those off by default now, and say how many.

    Home Assistant then reloads Bermuda by itself, about 30 seconds later.
    """
    ticked = list(coordinator.config_entry.options.get(CONF_CARRIED_DEVICES, []))
    off = _off_by_default(await bermuda_setup(hass, ticked))
    registry = er.async_get(hass)
    entity_ids = [entity_id for sensors in off.values() for entity_id in sensors]
    for entity_id in entity_ids:
        _ = registry.async_update_entity(  # pyright: ignore[reportUnknownMemberType]
            entity_id, disabled_by=None
        )
    return len(entity_ids)


def distance_problem(hass: HomeAssistant) -> dict[str, str] | None:
    """What the repair says, for the Health tab, unless it is ignored."""
    issue = ir.async_get(hass).async_get_issue(DOMAIN, DISTANCE_ISSUE)
    if issue is None or not issue.active or issue.dismissed_version:
        return None
    return issue.translation_placeholders


@callback
def async_watch_distances(
    hass: HomeAssistant,
    entry: AreaOccupancyConfigEntry,
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Look now, and when a setting or one of Bermuda's sensors changes.

    So the repair goes as soon as the guide, or a person, turns them on, not
    at the next hourly check.
    """

    async def _check() -> None:
        await async_check_distances(hass, coordinator)

    again = Debouncer(
        hass, _LOGGER, cooldown=_SETTLE_SECONDS, immediate=False, function=_check
    )

    @callback
    def _changed(event: Event[er.EventEntityRegistryUpdatedData]) -> None:
        data = event.data
        if data["action"] != "update" or "disabled_by" not in data["changes"]:
            return
        sensor = er.async_get(hass).async_get(data["entity_id"])
        if sensor and sensor.platform == BERMUDA_PLATFORM:
            again.async_schedule_call()

    entry.async_on_unload(
        hass.bus.async_listen(er.EVENT_ENTITY_REGISTRY_UPDATED, _changed)
    )

    async def _updated(_hass: HomeAssistant, _entry: ConfigEntry) -> None:
        again.async_schedule_call()

    entry.async_on_unload(entry.add_update_listener(_updated))
    entry.async_on_unload(again.async_shutdown)
    again.async_schedule_call()
