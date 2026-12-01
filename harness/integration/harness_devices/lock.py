"""Mock locks: the front door."""

from __future__ import annotations

from typing import Any

from homeassistant.components.lock import LockEntity, LockState

from .entity import MirrorEntity, setup_platform


class MockLock(MirrorEntity, LockEntity):
    """Locked or unlocked as its ``input_select`` says; locking moves it."""

    def _mirror(self, value: str | None) -> None:
        self._attr_is_locked = None if value is None else value == LockState.LOCKED

    async def _select(self, option: str) -> None:
        await self.hass.services.async_call(
            "input_select",
            "select_option",
            {"entity_id": self._knob, "option": option},
            blocking=True,
        )

    async def async_lock(self, **kwargs: Any) -> None:
        """Lock it (moves the helper, as a person turning the key would)."""
        await self._select(LockState.LOCKED)

    async def async_unlock(self, **kwargs: Any) -> None:
        """Unlock it."""
        await self._select(LockState.UNLOCKED)


async_setup_entry = setup_platform("lock", MockLock)
