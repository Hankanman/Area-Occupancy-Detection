"""Mock numeric sensors: environment, power, Wi-Fi clients."""

from __future__ import annotations

from typing import Any

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)

from .entity import MirrorEntity, setup_platform


class MockSensor(MirrorEntity, SensorEntity):
    """Reads its ``input_number``."""

    def __init__(self, spec: dict[str, Any], devices: dict[str, Any]) -> None:
        """Build it with its device class, unit and state class."""
        super().__init__(spec, devices)
        if device_class := spec.get("device_class"):
            self._attr_device_class = SensorDeviceClass(device_class)
        self._attr_native_unit_of_measurement = spec.get("unit")
        self._attr_state_class = SensorStateClass.MEASUREMENT
        self._attr_suggested_display_precision = spec.get("decimals")

    def _mirror(self, value: str | None) -> None:
        try:
            self._attr_native_value = None if value is None else float(value)
        except ValueError:
            self._attr_native_value = None


async_setup_entry = setup_platform("sensor", MockSensor)
