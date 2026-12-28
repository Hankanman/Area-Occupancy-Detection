"""Areas configured in AOD whose Home Assistant area was deleted.

Set-up finds them and removes what they leave at once: the device, the
statistics and the config subentry, without the wait of ``learning.removal``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

from homeassistant.helpers import device_registry as dr

from .config_helpers import iter_area_subentries
from .const import CONF_AREA_ID, DOMAIN

if TYPE_CHECKING:
    from .coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


async def async_cleanup_orphaned_areas(
    coordinator: AreaOccupancyCoordinator, orphaned_area_ids: list[str]
) -> None:
    """Clean up areas whose Home Assistant area was deleted.

    When a user deletes an area from Home Assistant, the AOD config still
    references it. This method removes the orphaned config entries and
    cleans up associated devices, entities, and learned history.

    Args:
        coordinator: The coordinator being set up.
        orphaned_area_ids: List of area_ids no longer in the HA registry.
    """
    if not orphaned_area_ids:
        return

    _LOGGER.info(
        "Cleaning up %d orphaned area(s) (HA area deleted): %s",
        len(orphaned_area_ids),
        ", ".join(orphaned_area_ids),
    )

    device_registry = dr.async_get(coordinator.hass)

    for area_id in orphaned_area_ids:
        # The area's name and sensors, as last saved (keyed by area id).
        saved = coordinator.learned_state.areas.get(area_id, {})
        saved_name = saved.get("name")
        area_name: str | None = saved_name if isinstance(saved_name, str) else None
        saved_ids = saved.get("entity_ids")
        entity_ids = (
            [e for e in cast("list[object]", saved_ids) if isinstance(e, str)]
            if isinstance(saved_ids, list)
            else []
        )

        # Home Assistant removes the device's entities with it.
        device = device_registry.async_get_device_by_identifier(
            (DOMAIN, area_id), coordinator.entry_id
        )
        if device:
            try:
                device_registry.async_remove_device(device.id)
                _LOGGER.debug("Removed device for orphaned area_id '%s'", area_id)
            except (ValueError, KeyError, AttributeError) as err:
                _LOGGER.warning(
                    "Failed to remove device for orphaned area_id '%s': %s",
                    area_id,
                    err,
                )

        coordinator.prior_statistics.remove(area_name or area_id, area_id)
        # The saved sensors: an orphan is never loaded, so an area of its
        # name in ``coordinator.areas`` is a different one (#1208).
        coordinator.sensor_statistics.remove(area_name or area_id, area_id, entity_ids)

        _LOGGER.info(
            "Cleaned up orphaned area (area_id: %s, name: %s)",
            area_id,
            area_name or "unknown",
        )

    # Drop subentries for areas whose HA area was deleted, so the warning
    # does not repeat on every reload.
    orphaned_set = set(orphaned_area_ids)
    orphaned_subentry_ids = [
        subentry_id
        for subentry_id, area_data in iter_area_subentries(coordinator.config_entry)
        if area_data.get(CONF_AREA_ID) in orphaned_set
    ]

    if orphaned_subentry_ids:
        try:
            for subentry_id in orphaned_subentry_ids:
                _ = coordinator.hass.config_entries.async_remove_subentry(
                    coordinator.config_entry, subentry_id
                )
            _LOGGER.info(
                "Removed %d orphaned area(s) from configuration",
                len(orphaned_subentry_ids),
            )
        except (ValueError, KeyError, AttributeError) as err:
            _LOGGER.error("Failed to update config entry after orphan cleanup: %s", err)
