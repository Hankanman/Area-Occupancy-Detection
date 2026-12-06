"""Mock devices for Area Occupancy Detection's test harness.

Loaded only into harness instances, never shipped. Each mock sensor is a
real entity on a real device, mirroring an ``input_*`` helper that the
harness (or someone clicking in the UI) moves. Templates did the same job
until devices mattered: a template entity can't belong to a device, so a
combined PIR and mmWave sensor (two entities, one device, which the
integration counts once) couldn't be built, nor could an ``event`` button,
a lock or a cover.

The whole description -- devices, their areas, and every entity with the
helper it mirrors -- is the config entry's data, written by the harness
before Home Assistant starts (``harness/storage.py``).
"""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant

DOMAIN = "harness_devices"

PLATFORMS: list[Platform] = [
    Platform.BINARY_SENSOR,
    Platform.COVER,
    Platform.EVENT,
    Platform.LOCK,
    Platform.MEDIA_PLAYER,
    Platform.SENSOR,
]


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up every mock device in the entry."""
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload the mock devices."""
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
