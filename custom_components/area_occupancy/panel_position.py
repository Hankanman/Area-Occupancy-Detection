"""Roughly where each carried device is, pushed to the floor plan (#1077).

For display only: nothing here is stored, recorded or read by occupancy. The
page subscribes while its plan shows carried devices, and gets the circles again
when they change. The maths is ``data/plan_position.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
import logging
from typing import TYPE_CHECKING, Any

import voluptuous as vol

from homeassistant.auth.permissions.const import POLICY_READ
from homeassistant.components import websocket_api
from homeassistant.components.websocket_api import websocket_command  # pyright: ignore[reportUnknownVariableType]
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.helpers.typing import VolDictType
from homeassistant.util import dt as dt_util

from .const import CONF_CARRIED_DEVICES, DOMAIN
from .data.bermuda import (
    CarriedDevice,
    bermuda_receivers,
    carried_device_candidates,
    distance_in_metres,
    distance_sensors,
    placed_receivers,
)
from .data.plan_position import Reading, estimate
from .panel_devices import Registry, placements_view
from .panel_floor_plan import async_load_plans

if TYPE_CHECKING:
    from .coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)

# Bermuda holds a rising distance back for 10 s, so more often says little more.
UPDATE_EVERY = timedelta(seconds=5)


def _only_room(
    building: dict[str, Any], area_id: str
) -> tuple[str, dict[str, Any]] | None:
    """The floor and room of an area drawn once, else None.

    With two rooms there's no telling which one the device is in.
    """
    rooms = [
        (floor.get("id"), room)
        for floor in building.get("floors", [])
        for room in floor.get("rooms", [])
        if room.get("area_id") == area_id and len(room.get("points") or []) >= 3
    ]
    return rooms[0] if len(rooms) == 1 else None


async def async_positions(
    hass: HomeAssistant, devices: Sequence[CarriedDevice]
) -> list[dict[str, Any]]:
    """A circle for each of these devices whose place in its room is known.

    In the plan's metres. A device is left out with no room of Bermuda's, or
    too few fresh distances to receivers placed on that room's floor.
    """
    own, external = await async_load_plans(hass)
    if external.tool is not None and external.building is not None:
        building, source = external.building, external.tool.source
    else:
        building, source = own, "aod"
    registry = Registry(hass)
    receivers = {
        r.device_id for r in bermuda_receivers(hass, registry.proxies, registry.shadows)
    }
    placed: dict[str, dict[str, Any]] = {}
    for placement, receiver in placed_receivers(
        placements_view(hass, building, source=source),
        receivers,
        registry.shadows,
        source,
    ):
        _ = placed.setdefault(receiver, placement)
    now = dt_util.utcnow()
    found: list[dict[str, Any]] = []
    for device in devices:
        if not device.area_id or not (at := _only_room(building, device.area_id)):
            continue
        floor_id, room = at
        sensors = distance_sensors(
            hass, device.device_id, registry.proxies, registry.shadows
        )
        readings: list[Reading] = []
        for receiver, placement in placed.items():
            if (sensor := sensors.get(receiver)) is None or sensor.disabled:
                continue
            state = hass.states.get(sensor.entity_id)
            if (distance := distance_in_metres(state, now)) is not None:
                x, z, floor = placement["x"], placement["z"], placement["floor_id"]
                readings.append(Reading(x, z, floor, distance))
        # A grid of points per device: off the event loop.
        circle = await hass.async_add_executor_job(
            estimate, readings, room["points"], floor_id
        )
        if circle is not None:
            found.append(
                {
                    "device_id": device.device_id,
                    "area_id": device.area_id,
                    "floor_id": floor_id,
                    "room_id": room.get("id"),
                    "x": round(circle.x, 2),
                    "z": round(circle.z, 2),
                    "radius": round(circle.radius, 2),
                }
            )
    return found


_POSITIONS_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/positions"  # pyright: ignore[reportAssignmentType]
}


@websocket_command(_POSITIONS_SCHEMA)
@callback
def ws_positions(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Subscribe to the carried devices' circles: now, then whenever they change.

    Only the ticked devices whose "Area" sensor this user may read, which is
    what the page draws a marker from.
    """
    sent: list[dict[str, Any]] | None = None
    busy = False
    closed = False

    async def _send(_now: object = None) -> None:
        nonlocal sent, busy
        coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
        if busy or coordinator is None:
            return
        busy = True
        try:
            ticked = coordinator.config_entry.options.get(CONF_CARRIED_DEVICES, [])
            devices = [
                device
                for device in carried_device_candidates(hass)
                if device.device_id in ticked
                and device.area_sensor
                and connection.user.permissions.check_entity(
                    device.area_sensor, POLICY_READ
                )
            ]
            found = await async_positions(hass, devices) if devices else []
        except Exception as err:  # noqa: BLE001 - a rough extra must not spam the log
            _LOGGER.debug("Positions failed: %s", err)
            found = []
        finally:
            busy = False
        if found != sent and not closed:
            sent = found
            connection.send_message(
                websocket_api.event_message(msg["id"], {"positions": found})
            )

    stop = async_track_time_interval(hass, _send, UPDATE_EVERY)

    @callback
    def _unsubscribe() -> None:
        nonlocal closed
        closed = True
        stop()

    connection.subscriptions[msg["id"]] = _unsubscribe
    connection.send_result(msg["id"])
    _ = hass.async_create_task(_send())
