"""Put a coordinator where the integration looks for the running one."""

from __future__ import annotations

from typing import Any

from pytest_homeassistant.common import MockConfigEntry

from custom_components.area_occupancy.const import DOMAIN
from custom_components.area_occupancy.utils import loaded_coordinator
from homeassistant.core import HomeAssistant


def load(hass: HomeAssistant, coordinator: Any) -> None:
    """Make ``coordinator`` the running one, on its own entry if it's added."""
    unload(hass)
    entry = getattr(coordinator, "config_entry", None)
    entries = hass.config_entries.async_entries(DOMAIN)
    if not any(entry is known for known in entries):
        entry = entries[0] if entries else MockConfigEntry(domain=DOMAIN)
        if not entries:
            entry.add_to_hass(hass)
    entry.runtime_data = coordinator


def unload(hass: HomeAssistant) -> Any:
    """Leave nothing running, and return what was."""
    running = loaded_coordinator(hass)
    for entry in hass.config_entries.async_entries(DOMAIN):
        entry.runtime_data = None
    return running
