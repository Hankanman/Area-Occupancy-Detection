"""Mock buttons: a wall switch that fires an event on each press."""

from __future__ import annotations

from homeassistant.components.event import EventDeviceClass, EventEntity
from homeassistant.core import Event, EventStateChangedData, callback

from .entity import MirrorEntity, setup_platform


class MockButton(MirrorEntity, EventEntity):
    """Fires ``press`` each time its ``input_button`` is pressed.

    Like a Hue or Aqara wall switch: its state is the time of the last
    press, so each press is a new state the integration counts once.
    """

    _attr_device_class = EventDeviceClass.BUTTON
    _attr_event_types = ["press"]

    def _mirror(self, value: str | None) -> None:
        """Nothing to mirror: only presses matter, not the helper's state."""

    @callback
    def _handle_change(self, event: Event[EventStateChangedData]) -> None:
        old, new = event.data["old_state"], event.data["new_state"]
        if (
            event.data["entity_id"] == self._knob
            and old is not None
            and new is not None
            and new.state != old.state
            and self.knob_state() is not None
        ):
            self._trigger_event("press")
        self.async_write_ha_state()


async_setup_entry = setup_platform("event", MockButton)
