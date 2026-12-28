"""Roughly where each carried device is, pushed to the floor plan (#1077).

For display only: nothing here is stored, recorded or read by occupancy. The
page subscribes while its plan shows carried devices, and gets the circles again
when they change. The maths is ``radio/position.py``; open pages share one
run of it, and what it said last is remembered in memory alone.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta
import logging
import math
from typing import Any

import probatio as vol

from homeassistant.auth.permissions.const import POLICY_READ
from homeassistant.components import websocket_api
from homeassistant.components.websocket_api import websocket_command  # pyright: ignore[reportUnknownVariableType]
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.helpers.typing import VolDictType
from homeassistant.util import dt as dt_util
from homeassistant.util.hass_dict import HassKey

from ..const import CONF_CARRIED_DEVICES, DOMAIN
from ..floor_plan.registry import Registry, placement_points
from ..floor_plan.store import drawn_plan, external_plan, load_building, plan_revision
from ..integrations.bermuda.devices import (
    CarriedDevice,
    bermuda_receivers,
    carried_device_candidates,
    distance_in_metres,
    distance_sensors,
    placed_receivers,
)
from ..radio.position import HOLD, Estimate, Reading, estimate
from ..utils import loaded_coordinator

_LOGGER = logging.getLogger(__name__)

# Bermuda holds a rising distance back for 10 s, so more often says little more.
UPDATE_EVERY = timedelta(seconds=5)


@dataclass
class Memory:
    """What was said of each device, to answer alike while nothing has changed."""

    # Device id to what the maths was last given, and its answer.
    answered: dict[str, tuple[object, Estimate | None]] = field(default_factory=dict)
    # Device id to the room as it was, the circle shown and when it was made.
    held: dict[str, tuple[object, Estimate, float]] = field(default_factory=dict)
    # AOD's own plan and the save it was read after.
    own: tuple[int, dict[str, Any]] | None = None

    async def drawn(self, hass: HomeAssistant) -> tuple[dict[str, Any], str]:
        """The plan that is drawn, AOD's own read again only once it's saved.

        Another tool's is already kept until its file changes.
        """
        external = await external_plan(hass)
        if external.building is not None:
            return drawn_plan({}, external)
        revision = plan_revision(hass)
        if self.own is None or self.own[0] != revision:
            self.own = (revision, await load_building(hass))
        return drawn_plan(self.own[1], external)

    async def circle(
        self,
        hass: HomeAssistant,
        device_id: str,
        place: tuple[object, ...],
        readings: tuple[Reading, ...],
        outline: Sequence[Sequence[float]],
        floor: str,
    ) -> Estimate | None:
        """The device's circle: a new one, else the last for up to ``HOLD``.

        A change of room or plan (``place``) forgets the last one at once.
        """
        now = hass.loop.time()
        held = self.held.get(device_id)
        # Run out with nobody looking counts as gone: it starts afresh.
        if held and (held[0] != place or now - held[2] > HOLD):
            held = self.held.pop(device_id) and None
        inputs = (place, readings, held is not None)
        if (last := self.answered.get(device_id)) and last[0] == inputs:
            found = last[1]
        else:
            # A grid of points per device: off the event loop.
            found = await hass.async_add_executor_job(
                estimate, readings, outline, floor, held is not None
            )
            self.answered[device_id] = (inputs, found)
        if found:
            self.held[device_id] = (place, found, now)
            return found
        # Asked again: the maths may have waited its turn.
        if held and hass.loop.time() - held[2] <= HOLD:
            return held[1]
        _ = self.held.pop(device_id, None)
        return None

    def forget_all_but(self, device_ids: set[str]) -> None:
        """Drop what was said of devices unticked or removed."""
        for kept in (self.answered, self.held):
            for device_id in kept.keys() - device_ids:
                del kept[device_id]


@dataclass
class _Shared:
    """One run of the maths for every open page."""

    # The integration as it was set up: a reload starts again.
    owner: object = None
    memory: Memory = field(default_factory=Memory)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ticked: list[str] = field(default_factory=list)
    at: float = -math.inf
    # Each circle with the sensor a user must be able to read to be told it.
    found: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


_SHARED: HassKey[_Shared] = HassKey(f"{DOMAIN}_positions")


async def _async_shared(
    hass: HomeAssistant, owner: object, ticked: list[str]
) -> list[tuple[str, dict[str, Any]]]:
    """Every ticked device's circle, made at most once between two ticks."""
    shared = hass.data.get(_SHARED)
    if shared is None or shared.owner is not owner:
        shared = hass.data[_SHARED] = _Shared(owner)
    async with shared.lock:
        now = hass.loop.time()
        fresh = now - shared.at < UPDATE_EVERY.total_seconds() - 1
        if not fresh or shared.ticked != ticked:
            devices = {
                device.device_id: device
                for device in carried_device_candidates(hass)
                if device.device_id in ticked and device.area_sensor
            }
            rows = await async_positions(hass, list(devices.values()), shared.memory)
            shared.found = [
                (devices[row["device_id"]].area_sensor or "", row) for row in rows
            ]
            shared.ticked, shared.at = list(ticked), now
        return shared.found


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
    hass: HomeAssistant,
    devices: Sequence[CarriedDevice],
    memory: Memory | None = None,
) -> list[dict[str, Any]]:
    """A circle for each of these devices whose place in its room is known.

    In the plan's metres. A device is left out with no room of Bermuda's, or
    too few fresh distances to receivers placed on that room's floor.
    """
    memory = memory or Memory()
    building, source = await memory.drawn(hass)
    registry = Registry(hass)
    receivers = {
        r.device_id for r in bermuda_receivers(hass, registry.proxies, registry.shadows)
    }
    placed: dict[str, dict[str, Any]] = {}
    for placement, receiver in placed_receivers(
        placement_points(registry, building, source=source),
        receivers,
        registry.shadows,
        source,
    ):
        _ = placed.setdefault(receiver, placement)
    now = dt_util.utcnow()

    async def _circle(device: CarriedDevice) -> dict[str, Any] | None:
        if not device.area_id or not (at := _only_room(building, device.area_id)):
            # Somewhere else, or nowhere: what was said of it is over.
            _ = memory.held.pop(device.device_id, None)
            return None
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
        place = (
            floor_id,
            room.get("id"),
            tuple(tuple(p) for p in room["points"]),
            tuple((p["x"], p["z"], p["floor_id"]) for p in placed.values()),
        )
        circle = await memory.circle(
            hass,
            device.device_id,
            place,
            tuple(readings),
            room["points"],
            floor_id,
        )
        if circle is None:
            return None
        return {
            "device_id": device.device_id,
            "area_id": device.area_id,
            "floor_id": floor_id,
            "room_id": room.get("id"),
            "x": round(circle.x, 2),
            "z": round(circle.z, 2),
            "radius": round(circle.radius, 2),
        }

    memory.forget_all_but({device.device_id for device in devices})
    found: list[dict[str, Any]] = []
    for device in devices:
        try:
            if circle := await _circle(device):
                found.append(circle)
        except Exception as err:  # noqa: BLE001 - one device's trouble is its own
            _LOGGER.debug("No position for %s: %s", device.device_id, err)
    return found


_POSITIONS_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/positions"
}


def _ticked(hass: HomeAssistant) -> list[str]:
    """The carried devices ticked now; none while AOD is unloaded."""
    coordinator = loaded_coordinator(hass)
    if coordinator is None:
        return []
    ticked: list[str] = coordinator.config_entry.options.get(CONF_CARRIED_DEVICES, [])
    return ticked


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
        coordinator = loaded_coordinator(hass)
        if busy:
            return
        busy = True
        try:
            if coordinator is None:
                # Unloaded: no circle stays, and nothing is remembered.
                _ = hass.data.pop(_SHARED, None)
                found = []
            else:
                ticked = _ticked(hass)
                rows = []
                if ticked:
                    rows = await _async_shared(hass, coordinator, ticked)
                else:
                    _ = hass.data.pop(_SHARED, None)
                # Asked after the wait: permission, the tick or AOD itself may
                # have gone during it.
                still = _ticked(hass)
                found = [
                    row
                    for sensor, row in rows
                    if row["device_id"] in still
                    and connection.user.permissions.check_entity(sensor, POLICY_READ)
                ]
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
