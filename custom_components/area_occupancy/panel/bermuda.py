"""Where a Bermuda setup has got to, for the page's guide (#1109).

Read-only and for administrators: registries, states, config entries, the
plan and the Bluetooth integration's own list of scanners. Bermuda is never
imported.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import probatio as vol

from homeassistant.components import websocket_api
from homeassistant.components.websocket_api import (
    async_response,
    require_admin,
    websocket_command,  # pyright: ignore[reportUnknownVariableType]
)
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import CoreState
from homeassistant.helpers import area_registry as ar, entity_registry as er
from homeassistant.loader import async_get_custom_components

from ..const import CARRIED_SETTLE_SECONDS, CONF_CARRIED_DEVICES, DOMAIN
from ..floor_plan.registry import Registry, placements_view
from ..floor_plan.store import async_load_plans
from ..integrations.bermuda.devices import (
    BERMUDA_PLATFORM,
    bermuda_receivers,
    carried_device_candidates,
    distance_sensors,
    placed_receivers,
    receiver_area,
    receiver_at,
    receivers_by_floor,
)
from ..integrations.bermuda.setup_steps import bermuda_steps
from ..radio.position import MIN_RECEIVERS
from ..utils import loaded_coordinator
from .floor_plan import receiver_problem
from .house import carried_rows

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.typing import VolDictType


async def _bermuda(hass: HomeAssistant) -> tuple[str, str | None]:
    """Whether Bermuda is there and running, and its config entry's id."""
    entries = hass.config_entries.async_entries(BERMUDA_PLATFORM, include_ignore=False)
    if not entries:
        # Home Assistant looks for custom integrations once and keeps the list.
        installed = BERMUDA_PLATFORM in await async_get_custom_components(hass)
        return ("not_set_up" if installed else "not_installed"), None
    entry = entries[0]
    if entry.disabled_by:
        state = "disabled"
    elif entry.state is ConfigEntryState.LOADED:
        state = "ready"
    elif entry.state in (
        ConfigEntryState.SETUP_IN_PROGRESS,
        ConfigEntryState.UNLOAD_IN_PROGRESS,
    ) or (
        entry.state is ConfigEntryState.NOT_LOADED
        and hass.state is not CoreState.running
    ):
        state = "starting"
    else:
        state = "failed"
    return state, entry.entry_id


def _scanners(hass: HomeAssistant, registry: Registry) -> set[str]:
    """The receivers Home Assistant's Bluetooth is scanning with now."""
    if "bluetooth" not in hass.config.components:
        return set()
    # Only once it is set up: AOD doesn't need Bluetooth.
    from homeassistant.components import bluetooth  # noqa: PLC0415

    return {
        device_id
        for scanner in bluetooth.async_current_scanners(hass)
        if (
            device_id := receiver_at(
                registry.devices, scanner.source, registry.proxies, registry.shadows
            )
        )
    }


def _receiver_rows(
    hass: HomeAssistant,
    registry: Registry,
    placements: list[dict[str, Any]],
    source: str,
) -> list[dict[str, Any]]:
    """Every receiver, how it is known, and where it is on the plan."""
    known = {
        r.device_id for r in bermuda_receivers(hass, registry.proxies, registry.shadows)
    }
    scanning = _scanners(hass, registry)
    placed: dict[str, dict[str, Any]] = {}
    for placement, receiver in placed_receivers(
        placements, known | scanning, registry.shadows, source
    ):
        _ = placed.setdefault(receiver, placement)
    areas = ar.async_get(hass)
    rows: list[dict[str, Any]] = []
    for device_id in known | scanning:
        device = registry.devices.async_get(device_id)
        area_id = receiver_area(registry.devices, device_id, registry.shadows)
        at = placed.get(device_id)
        rows.append(
            {
                "device_id": device_id,
                "name": (device and registry.describe(device)[2]) or "Bluetooth proxy",
                "area_id": area_id,
                "known_from": [
                    name
                    for name, ids in (("bermuda", known), ("bluetooth", scanning))
                    if device_id in ids
                ],
                "on_plan": at is not None,
                "floor_id": at["floor_id"] if at else None,
                "problem": receiver_problem(areas, at["area_id"], area_id)
                if at
                else None,
            }
        )
    return sorted(rows, key=lambda row: (row["name"].casefold(), row["device_id"]))


def _rooms_without_receiver(
    hass: HomeAssistant,
    floors: Iterable[dict[str, Any]],
    receivers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The plan's areas with no receiver, which Bermuda can therefore never name."""
    areas = ar.async_get(hass)
    covered = {row["area_id"] for row in receivers}
    placed_on = {row["floor_id"] for row in receivers if row["on_plan"]}
    found: list[dict[str, Any]] = []
    for floor in floors:
        rooms = {r["area_id"]: r for r in floor["rooms"] if r.get("area_id")}
        has_one = floor["id"] in placed_on or not covered.isdisjoint(rooms)
        for area_id, room in rooms.items():
            if area_id in covered:
                continue
            area = areas.async_get_area(area_id)
            found.append(
                {
                    "floor_id": floor["id"],
                    "floor_name": floor.get("name"),
                    "room_id": room.get("id"),
                    "area_id": area_id,
                    "name": area.name if area else room.get("name"),
                    "outdoor": room.get("outdoor") is True,
                    "floor_has_receiver": has_one,
                }
            )
    return found


def _device_rows(hass: HomeAssistant, ticked: list[str]) -> list[dict[str, Any]]:
    """Bermuda's devices, as People and house settings lists them, and more."""
    candidates = carried_device_candidates(hass)
    known = {d.device_id: d for d in candidates}
    return [
        row
        | {
            "area_id": row["area_id"] or None,
            "area_sensor": device.area_sensor if device else None,
            # What ties it to the choice it was ticked as, and whether naming
            # it would replace a name given by hand.
            "address": device.address if device else None,
            "named": device.named if device else False,
            "ticked": row["device_id"] in ticked,
        }
        for row in carried_rows(hass, ticked, candidates)
        for device in (known.get(row["device_id"]),)
    ]


def _distance_rows(
    hass: HomeAssistant,
    registry: Registry,
    devices: list[dict[str, Any]],
    floors: Iterable[set[str]],
) -> list[dict[str, Any]]:
    """For each carried device, its distance sensors on the ``floors``.

    A position comes from one floor's receivers, so ``found`` is the best
    floor's count, and ``off`` holds only sensors of floors that can reach
    ``MIN_RECEIVERS``. ``reachable`` are the receivers of floors that reach it
    without a sensor somebody turned off.
    """
    rows: list[dict[str, Any]] = []
    for device in devices:
        if not device["ticked"] or device["status"] == "missing":
            continue
        sensors = distance_sensors(
            hass, device["device_id"], registry.proxies, registry.shadows
        )
        per_floor = [sensors.keys() & floor for floor in floors]
        useful = set[str]().union(
            *(mine for mine in per_floor if len(mine) >= MIN_RECEIVERS)
        )
        # What could be had without turning on any that a person turned off.
        by_hand = {
            receiver
            for receiver, sensor in sensors.items()
            if sensor.disabled_by not in (None, er.RegistryEntryDisabler.INTEGRATION)
        }
        reachable = set[str]().union(
            *(mine for mine in per_floor if len(mine - by_hand) >= MIN_RECEIVERS)
        )
        off: list[dict[str, Any]] = [
            {
                "entity_id": sensors[receiver].entity_id,
                "disabled_by": sensors[receiver].disabled_by,
                "receiver": receiver,
                # Named as its device page names it.
                "name": sensors[receiver].name
                or sensors[receiver].original_name
                or sensors[receiver].entity_id,
            }
            for receiver in useful
            if sensors[receiver].disabled
        ]
        rows.append(
            {
                "device_id": device["device_id"],
                "found": max(map(len, per_floor), default=0),
                "off": sorted(off, key=lambda sensor: sensor["entity_id"]),
                "reachable": sorted(reachable - by_hand),
            }
        )
    return rows


async def bermuda_setup(hass: HomeAssistant, ticked: list[str]) -> dict[str, Any]:
    """Everything the guide shows, read once.

    ``receivers`` are those Bermuda's distance sensors name (``known_from``
    "bermuda", which takes a tracked device) and those Home Assistant's
    Bluetooth is scanning with ("bluetooth").
    """
    state, entry_id = await _bermuda(hass)
    own, external = await async_load_plans(hass)
    if external.tool is not None and external.building is not None:
        building, source = external.building, external.tool.source
    else:
        building, source = own, "aod"
    plan = source if any(floor["rooms"] for floor in building["floors"]) else "none"

    registry = Registry(hass)
    placements = (
        placements_view(hass, building, source=source) if plan != "none" else []
    )
    receivers = _receiver_rows(hass, registry, placements, source)
    devices = _device_rows(hass, ticked)
    # Bermuda's alone, as the floor plan counts them: a scanner it names no
    # sensor for can't help with a position.
    known = {r["device_id"] for r in receivers if "bermuda" in r["known_from"]}
    floors = receivers_by_floor(placements, known, registry.shadows, source)
    wanted = set[str]().union(*floors.values())
    distances = _distance_rows(hass, registry, devices, floors.values())
    return {
        "bermuda": {"state": state, "entry_id": entry_id},
        "bluetooth": "bluetooth" in hass.config.components,
        "receivers": receivers,
        "rooms_without_receiver": _rooms_without_receiver(
            hass, building["floors"], receivers
        ),
        "devices": devices,
        # How long in a room before occupancy takes notice of a device.
        "settle_seconds": CARRIED_SETTLE_SECONDS,
        # Another tool's plan is changed in that tool.
        "plan": {"source": plan, "editable": source == "aod"},
        "distances": {"receivers": sorted(wanted), "devices": distances},
        "steps": bermuda_steps(
            bermuda=state,
            receivers=receivers,
            devices=devices,
            plan=plan,
            distances=distances,
            positions_possible=bool(wanted),
        ),
    }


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
