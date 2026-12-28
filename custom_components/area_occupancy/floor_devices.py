"""Keep one device for each floor with configured areas (#1177).

Floors, and which areas are on them, belong to Home Assistant and can change at
any time. The floor's entities are made when the entry sets up, so a change
reloads it.
"""

from __future__ import annotations

from datetime import datetime
import logging
from typing import TYPE_CHECKING, Any, Final

from homeassistant.core import CALLBACK_TYPE, Event, HomeAssistant, callback
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    floor_registry as fr,
)
from homeassistant.helpers.event import async_call_later

from .const import ALL_AREAS_IDENTIFIER, DOMAIN

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .coordinator import AreaOccupancyConfigEntry, AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)

FLOOR_DEVICE_PREFIX: Final = "floor_"

#: Deleting a floor changes every area on it, and people move areas one by one.
_SETTLE_SECONDS: Final = 5


def floor_key(floor_id: str) -> str:
    """The key of a floor's device, entities and statistics: may never change."""
    return f"{FLOOR_DEVICE_PREFIX}{floor_id}"


def floors_of(hass: HomeAssistant, area_ids: Iterable[str | None]) -> dict[str, str]:
    """The floors these areas are on: each one's id to its name."""
    areas, floors = ar.async_get(hass), fr.async_get(hass)
    found: dict[str, str] = {}
    for area_id in area_ids:
        area = areas.async_get_area(area_id) if area_id else None
        if area is None or area.floor_id is None or area.floor_id in found:
            continue
        if floor := floors.async_get_floor(area.floor_id):
            found[floor.floor_id] = floor.name
    return found


@callback
def async_remove_old_floors(
    hass: HomeAssistant,
    entry: AreaOccupancyConfigEntry,
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Remove the devices of floors that have no configured area now."""
    wanted = {floor_key(floor_id) for floor_id in coordinator.get_floor_aggregators()}
    # An area's device is named by its area id, which can begin the same way.
    wanted |= set(coordinator.area_ids().values())
    devices = dr.async_get(hass)
    for device in dr.async_entries_for_config_entry(devices, entry.entry_id):
        if any(
            domain == DOMAIN
            and key.startswith(FLOOR_DEVICE_PREFIX)
            and key not in wanted
            for domain, key in device.identifiers
        ):
            _LOGGER.info("Removing the device of a floor no longer used: %s", device.id)
            devices.async_remove_device(device.id)


@callback
def device_in_use(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator, device: dr.DeviceEntry
) -> bool:
    """Whether an area or a floor still needs this device.

    An area deleted in Home Assistant keeps its device until a restart.
    """
    area_ids = set(coordinator.area_ids().values())
    wanted = area_ids & set(ar.async_get(hass).areas)
    # As the floors are now: the coordinator's are from when it was set up.
    wanted |= {floor_key(f) for f in floors_of(hass, area_ids)}
    wanted.add(ALL_AREAS_IDENTIFIER)
    return any(domain == DOMAIN and key in wanted for domain, key in device.identifiers)


@callback
def async_watch_floors(
    hass: HomeAssistant,
    entry: AreaOccupancyConfigEntry,
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Reload the entry once the floors of its areas have changed.

    Not while one of its areas is missing from Home Assistant: loading then
    deletes what that area learned, which waits for a restart so that an area
    deleted by mistake can be made again.
    """
    pending: CALLBACK_TYPE | None = None

    def _changed() -> bool:
        built = {
            floor_id: floor.floor_name
            for floor_id, floor in coordinator.get_floor_aggregators().items()
        }
        area_ids = [area.config.area_id for area in coordinator.areas.values()]
        known = ar.async_get(hass).areas
        if coordinator.stop_requested or any(i and i not in known for i in area_ids):
            return False
        return floors_of(hass, area_ids) != built

    @callback
    def _cancel() -> None:
        nonlocal pending
        if pending is not None:
            pending()
            pending = None

    @callback
    def _settled(_now: datetime) -> None:
        nonlocal pending
        pending = None
        if _changed():
            _LOGGER.info("The floors of the configured areas changed, reloading")
            hass.config_entries.async_schedule_reload(entry.entry_id)

    @callback
    def _updated(_event: Event[Any] | None = None) -> None:
        nonlocal pending
        _cancel()
        if _changed():
            pending = async_call_later(hass, _SETTLE_SECONDS, _settled)

    entry.async_on_unload(_cancel)
    listen = hass.bus.async_listen
    entry.async_on_unload(listen(ar.EVENT_AREA_REGISTRY_UPDATED, _updated))
    entry.async_on_unload(listen(fr.EVENT_FLOOR_REGISTRY_UPDATED, _updated))
    # The floors were read several awaits ago.
    _updated()
