"""Number platform for Area Occupancy Detection integration."""

from __future__ import annotations

import logging

from homeassistant.components.number import NumberEntity, NumberMode
from homeassistant.components.sensor import SensorStateClass
from homeassistant.const import PERCENTAGE, EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .area import AreaDeviceHandle
from .config_helpers import (
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    areas_to_set_up,
    validate_threshold,
)
from .const import CONF_THRESHOLD
from .coordinator import AreaOccupancyConfigEntry, AreaOccupancyCoordinator
from .entity import AreaOccupancyCoordinatorEntity

_LOGGER = logging.getLogger(__name__)

# Setting a threshold saves the configuration, so one at a time.
PARALLEL_UPDATES = 1

NAME_THRESHOLD_NUMBER = "Occupancy Threshold"


class Threshold(AreaOccupancyCoordinatorEntity, NumberEntity):
    """Number entity for adjusting occupancy threshold."""

    _id_name: str = NAME_THRESHOLD_NUMBER

    def __init__(
        self,
        area_handle: AreaDeviceHandle,
    ) -> None:
        """Initialize the threshold entity.

        Args:
            area_handle: Stable reference to the parent Area.
        """
        super().__init__(area_handle)
        self._attr_translation_key = "threshold"
        self._attr_native_min_value = float(THRESHOLD_MIN)
        self._attr_native_max_value = float(THRESHOLD_MAX)
        self._attr_native_step = 1.0
        self._attr_mode = NumberMode.BOX
        self._attr_native_unit_of_measurement = PERCENTAGE
        self._attr_entity_category = EntityCategory.CONFIG
        self._attr_state_class = SensorStateClass.MEASUREMENT

    @property
    def native_value(self) -> float:
        """Return the current threshold value as a percentage."""
        area = self._get_area()
        if area is None:
            return 0.0
        return area.threshold() * 100.0

    async def async_set_native_value(self, value: float) -> None:
        """Set new threshold value (already in percentage)."""
        # Same rule as the config flow (config_helpers.validate_threshold), so
        # every threshold writer agrees on the accepted range.
        if validate_threshold(value) is not None:
            raise ServiceValidationError(
                f"Threshold value must be between {THRESHOLD_MIN} and {THRESHOLD_MAX}"
            )
        area = self._get_area()
        if area is None:
            raise HomeAssistantError(
                f"{self._area_name} is no longer set up in Area Occupancy Detection"
            )
        # Store percentage directly; _load_config will convert to 0.0–1.0 for internal use
        await area.config.update_config({CONF_THRESHOLD: value})


async def async_setup_entry(
    hass: HomeAssistant,
    entry: AreaOccupancyConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Area Occupancy threshold number based on a config entry."""
    coordinator: AreaOccupancyCoordinator = entry.runtime_data

    # A threshold number entity for each area, under its area's subentry.
    for area_name, subentry_id in areas_to_set_up(coordinator):
        _LOGGER.debug("Creating threshold number entity for area: %s", area_name)
        handle = coordinator.get_area_handle(area_name)

        async_add_entities(
            [Threshold(area_handle=handle)],
            update_before_add=False,
            config_subentry_id=subentry_id,
        )
