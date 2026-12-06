"""Mock media players: a TV, a games PC."""

from __future__ import annotations

from homeassistant.components.media_player import (
    MediaPlayerEntity,
    MediaPlayerEntityFeature,
    MediaPlayerState,
)

from .entity import MirrorEntity, setup_platform


class MockMediaPlayer(MirrorEntity, MediaPlayerEntity):
    """Playing, paused, idle or off, as its ``input_select`` says.

    Its controls move the helper, so turning it off from a dashboard does
    what turning off a real TV would.
    """

    _attr_supported_features = (
        MediaPlayerEntityFeature.TURN_ON
        | MediaPlayerEntityFeature.TURN_OFF
        | MediaPlayerEntityFeature.PLAY
        | MediaPlayerEntityFeature.PAUSE
        | MediaPlayerEntityFeature.STOP
    )

    def _mirror(self, value: str | None) -> None:
        try:
            self._attr_state = None if value is None else MediaPlayerState(value)
        except ValueError:
            self._attr_state = None

    async def _select(self, option: str) -> None:
        await self.hass.services.async_call(
            "input_select",
            "select_option",
            {"entity_id": self._knob, "option": option},
            blocking=True,
        )

    async def async_turn_on(self) -> None:
        """Turn it on, idle."""
        await self._select(MediaPlayerState.IDLE)

    async def async_turn_off(self) -> None:
        """Turn it off."""
        await self._select(MediaPlayerState.OFF)

    async def async_media_play(self) -> None:
        """Play."""
        await self._select(MediaPlayerState.PLAYING)

    async def async_media_pause(self) -> None:
        """Pause."""
        await self._select(MediaPlayerState.PAUSED)

    async def async_media_stop(self) -> None:
        """Stop, idle."""
        await self._select(MediaPlayerState.IDLE)


async_setup_entry = setup_platform("media_player", MockMediaPlayer)
