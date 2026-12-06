"""Mock binary sensors: motion, mmWave, doors, windows, appliances."""

from __future__ import annotations

from typing import Any

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.const import STATE_ON

from .entity import MirrorEntity, setup_platform


class MockBinarySensor(MirrorEntity, BinarySensorEntity):
    """On while its ``input_boolean`` is on."""

    def __init__(self, spec: dict[str, Any], devices: dict[str, Any]) -> None:
        """Build it, with its device class if it has one."""
        super().__init__(spec, devices)
        if device_class := spec.get("device_class"):
            self._attr_device_class = BinarySensorDeviceClass(device_class)

    def _mirror(self, value: str | None) -> None:
        self._attr_is_on = None if value is None else value == STATE_ON


async_setup_entry = setup_platform("binary_sensor", MockBinarySensor)
