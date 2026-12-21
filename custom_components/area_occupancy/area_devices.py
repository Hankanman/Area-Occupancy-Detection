"""Put each area's device in the Home Assistant area it stands for (#966).

A device is placed at most once, and only while it has no area. Home
Assistant's device registry keeps ``area_id = None`` both for a device that
was never given an area and for one whose area the user cleared, so the two
can't be told apart afterwards. The ids of the devices already dealt with are
kept in a Store: from then on the device's area is the user's alone.

The "All Areas" and floor devices stand for no area and are never placed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.helpers import area_registry as ar, device_registry as dr
from homeassistant.helpers.storage import Store

from .const import DEVICE_AREA_STORE_KEY_PREFIX, DEVICE_AREA_STORE_VERSION, DOMAIN

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

    from .coordinator import AreaOccupancyCoordinator


async def async_place_area_devices(
    hass: HomeAssistant,
    entry: ConfigEntry,
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Give each new area device its Home Assistant area.

    Call once the platforms have added their entities, so the devices exist.
    That is also after their entity ids were generated: Home Assistant puts
    the area's name in the id of an entity added to a device that already has
    one, which would repeat it (``sensor.kitchen_kitchen_...``).
    """
    store: Store[dict[str, list[str]]] = Store(
        hass,
        DEVICE_AREA_STORE_VERSION,
        f"{DEVICE_AREA_STORE_KEY_PREFIX}.{entry.entry_id}",
    )
    stored = await store.async_load()
    before = set(stored["device_ids"]) if stored else set[str]()

    devices = dr.async_get(hass)
    areas = ar.async_get(hass)
    # A removed device's mark goes with it. Home Assistant gives a restored
    # device its old id and area back, so re-adding an area starts afresh.
    placed = {
        device_id for device_id in before if devices.async_get(device_id) is not None
    }
    for area in coordinator.areas.values():
        area_id = area.config.area_id
        # A deleted Home Assistant area: nothing to put the device in.
        if not area_id or areas.async_get_area(area_id) is None:
            continue
        device = devices.async_get_device_by_identifier(
            (DOMAIN, area_id), entry.entry_id
        )
        if device is None or device.id in placed:
            continue
        if device.area_id is None:
            devices.async_update_device(device.id, area_id=area_id)
        placed.add(device.id)

    if placed != before:
        await store.async_save({"device_ids": sorted(placed)})
