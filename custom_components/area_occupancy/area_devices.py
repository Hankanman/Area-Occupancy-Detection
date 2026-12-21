"""Put each area's device in the Home Assistant area it stands for (#966).

A device is placed only while it has no area, and once for each Home
Assistant area. The device registry keeps ``area_id = None`` both for a device
that was never given an area and for one whose area the user cleared, so the
two can't be told apart afterwards. A Store keeps each device already dealt
with, and when the area it was dealt with for was created: from then on the
device's area is the user's alone. An area deleted and created again under the
same id has a new creation time, so its device is placed again.

The "All Areas" and floor devices stand for no area and are never placed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from homeassistant.const import Platform
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)
from homeassistant.helpers.storage import Store

from .const import DEVICE_AREA_STORE_KEY_PREFIX, DEVICE_AREA_STORE_VERSION, DOMAIN

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

    from .coordinator import AreaOccupancyCoordinator

# A device waits until it has these. Home Assistant puts the area's name in the
# id of an entity added to a device that is already in one.
_MAIN_ENTITIES = {
    (Platform.BINARY_SENSOR, "occupancy_status"),
    (Platform.SENSOR, "occupancy_probability"),
}


def _stored_marks(stored: object) -> dict[str, str]:
    """The Store's ``{device id: area created at}``; empty if it isn't that."""
    if not isinstance(stored, Mapping):
        return {}
    marks = cast("Mapping[str, object]", stored).get("devices")
    if not isinstance(marks, Mapping):
        return {}
    return {
        device_id: created
        for device_id, created in cast("Mapping[str, object]", marks).items()
        if isinstance(created, str)
    }


def _has_main_entities(entities: er.EntityRegistry, device_id: str) -> bool:
    """Whether the device's main entities are registered, disabled or not."""
    return {
        (entry.domain, entry.translation_key)
        for entry in er.async_entries_for_device(
            entities, device_id, include_disabled_entities=True
        )
        if entry.platform == DOMAIN
    } >= _MAIN_ENTITIES


async def async_place_area_devices(
    hass: HomeAssistant,
    entry: ConfigEntry,
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Give each new area device its Home Assistant area.

    Call once the platforms have added their entities. A device is left for a
    later setup until its main entities are registered, so their ids don't
    repeat the room (``sensor.kitchen_kitchen_...``). Entities added to an
    already placed device later (sleeping, Wasp in Box) still get such ids.
    """
    store: Store[Any] = Store(
        hass,
        DEVICE_AREA_STORE_VERSION,
        f"{DEVICE_AREA_STORE_KEY_PREFIX}.{entry.entry_id}",
    )
    stored = await store.async_load()
    marks = _stored_marks(stored)

    devices = dr.async_get(hass)
    entities = er.async_get(hass)
    areas = ar.async_get(hass)
    # A removed device's mark goes with it. Home Assistant gives a restored
    # device its old id and area back, so re-adding an area starts afresh.
    placed = {
        device_id: created
        for device_id, created in marks.items()
        if devices.async_get(device_id) is not None
    }
    for area in coordinator.areas.values():
        area_id = area.config.area_id
        # A deleted Home Assistant area: nothing to put the device in.
        if not area_id or (ha_area := areas.async_get_area(area_id)) is None:
            continue
        device = devices.async_get_device_by_identifier(
            (DOMAIN, area_id), entry.entry_id
        )
        created = ha_area.created_at.isoformat()
        if device is None or placed.get(device.id) == created:
            continue
        if not _has_main_entities(entities, device.id):
            continue
        if device.area_id is None:
            _ = devices.async_update_device(  # pyright: ignore[reportUnknownMemberType]
                device.id, area_id=area_id
            )
        placed[device.id] = created

    data = {"devices": placed}
    # Also writes over a Store of the wrong shape; none is made for nothing.
    if data != stored and (placed or stored is not None):
        await store.async_save(data)
