"""Mock covers: blinds that open in the morning and close in the evening."""

from __future__ import annotations

from typing import Any

from homeassistant.components.cover import (
    CoverDeviceClass,
    CoverEntity,
    CoverEntityFeature,
    CoverState,
)

from .entity import MirrorEntity, setup_platform


class MockCover(MirrorEntity, CoverEntity):
    """Opening, open, closing or closed, as its ``input_select`` says."""

    _attr_device_class = CoverDeviceClass.BLIND
    _attr_supported_features = CoverEntityFeature.OPEN | CoverEntityFeature.CLOSE

    def _mirror(self, value: str | None) -> None:
        self._attr_is_opening = value == CoverState.OPENING
        self._attr_is_closing = value == CoverState.CLOSING
        self._attr_is_closed = None if value is None else value == CoverState.CLOSED

    async def _select(self, option: str) -> None:
        await self.hass.services.async_call(
            "input_select",
            "select_option",
            {"entity_id": self._knob, "option": option},
            blocking=True,
        )

    async def async_open_cover(self, **kwargs: Any) -> None:
        """Open it."""
        await self._select(CoverState.OPEN)

    async def async_close_cover(self, **kwargs: Any) -> None:
        """Close it."""
        await self._select(CoverState.CLOSED)


async_setup_entry = setup_platform("cover", MockCover)
