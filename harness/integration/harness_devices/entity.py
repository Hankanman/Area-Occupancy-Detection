"""The base every mock entity shares: a real device, a mirrored helper."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import STATE_ON, STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import Event, EventStateChangedData, HomeAssistant, callback
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity import Entity
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.event import async_track_state_change_event

from . import DOMAIN


class MirrorEntity(Entity):
    """An entity on a mock device whose state follows an ``input_*`` helper.

    Spec keys (from the config entry): ``entity_id``, ``unique_id``,
    ``name``, ``device`` (a key of the entry's devices), ``knob`` (the
    helper), and optionally ``online`` (an ``input_boolean`` the entity is
    unavailable without, for the offline fault) and ``device_class``.
    """

    _attr_should_poll = False
    _attr_has_entity_name = False

    def __init__(self, spec: dict[str, Any], devices: dict[str, Any]) -> None:
        """Build the entity from its spec."""
        self._spec = spec
        self.entity_id = spec["entity_id"]
        self._attr_unique_id = spec["unique_id"]
        self._attr_name = spec["name"]
        device = devices[spec["device"]]
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, spec["device"])},
            name=device["name"],
            manufacturer=device.get("manufacturer", "Harness"),
            model=device.get("model"),
            suggested_area=device.get("area"),
        )
        self._knob: str = spec["knob"]
        self._online: str | None = spec.get("online")

    async def async_added_to_hass(self) -> None:
        """Follow the helper (and the online switch) from now on."""
        watched = [self._knob, *([self._online] if self._online else [])]
        self.async_on_remove(
            async_track_state_change_event(self.hass, watched, self._handle_change)
        )
        self._mirror(self.knob_state())

    @callback
    def _handle_change(self, event: Event[EventStateChangedData]) -> None:
        if event.data["entity_id"] == self._knob:
            self._mirror(self.knob_state())
        self.async_write_ha_state()

    def knob_state(self) -> str | None:
        """The helper's state, or ``None`` while it has none."""
        state = self.hass.states.get(self._knob)
        if state is None or state.state in (STATE_UNKNOWN, STATE_UNAVAILABLE):
            return None
        return state.state

    @property
    def available(self) -> bool:
        """Unavailable while an offline fault's switch is off."""
        if self._online is None:
            return True
        state = self.hass.states.get(self._online)
        return state is not None and state.state == STATE_ON

    def _mirror(self, value: str | None) -> None:
        """Take the helper's new value."""
        raise NotImplementedError


def setup_platform(
    platform: str,
    factory: Callable[[dict[str, Any], dict[str, Any]], Entity],
) -> Callable[[HomeAssistant, ConfigEntry, AddEntitiesCallback], Any]:
    """An ``async_setup_entry`` adding the entry's entities for one platform."""

    async def async_setup_entry(
        hass: HomeAssistant,
        entry: ConfigEntry,
        async_add_entities: AddEntitiesCallback,
    ) -> None:
        devices = entry.data.get("devices", {})
        async_add_entities(
            factory(spec, devices)
            for spec in entry.data.get("entities", [])
            if spec["platform"] == platform
        )

    return async_setup_entry
