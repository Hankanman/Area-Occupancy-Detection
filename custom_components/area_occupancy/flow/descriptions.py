"""What the settings forms say about an area."""

from __future__ import annotations

import contextlib
import logging
from typing import Any

import probatio as vol

from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers.selector import (
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
)

from ..config_helpers import normalize_adjacent_areas
from ..const import (
    CONF_ADJACENT_AREAS,
    CONF_APPLIANCES,
    CONF_AREA_ID,
    CONF_BUTTON_SENSORS,
    CONF_COVER_SENSORS,
    CONF_CUSTOM_BINARY_SENSORS,
    CONF_CUSTOM_NUMERIC_SENSORS,
    CONF_DECAY_ENABLED,
    CONF_DECAY_HALF_LIFE,
    CONF_DOOR_SENSORS,
    CONF_LOCK_SENSORS,
    CONF_MEDIA_DEVICES,
    CONF_MOTION_SENSORS,
    CONF_MOTION_TIMEOUT,
    CONF_OPTION_PREFIX_AREA,
    CONF_POWER_SENSORS,
    CONF_PURPOSE,
    CONF_THRESHOLD,
    CONF_WEIGHT_MOTION,
    CONF_WIFI_CLIENTS_SENSORS,
    CONF_WINDOW_SENSORS,
    DEFAULT_DECAY_ENABLED,
    DEFAULT_DECAY_HALF_LIFE,
    DEFAULT_MOTION_TIMEOUT,
    DEFAULT_PURPOSE,
    DEFAULT_THRESHOLD,
    DEFAULT_WEIGHT_MOTION,
)
from ..data.purpose import Purpose
from .choices import format_seconds
from .schemas import ENVIRONMENTAL_SENSOR_KEYS, closed_door_hold_default

_LOGGER = logging.getLogger(__name__)


def resolve_area_id_to_name(hass: HomeAssistant, area_id: str) -> str:
    """Resolve area ID to area name for display.

    Args:
        hass: Home Assistant instance
        area_id: Home Assistant area ID

    Returns:
        Area name from Home Assistant registry

    Raises:
        ValueError: If area ID doesn't exist in registry
    """
    registry = ar.async_get(hass)
    area_entry = registry.async_get_area(area_id)
    if not area_entry:
        raise ValueError(
            f"Area ID '{area_id}' not found in Home Assistant area registry"
        )
    return area_entry.name


def _get_purpose_display_name(purpose: str) -> str:
    """Get display name for a purpose value.

    Args:
        purpose: Purpose enum value string

    Returns:
        Human-readable purpose name
    """
    return Purpose.display_name(purpose)


def find_area_by_sanitized_id(
    areas: list[dict[str, Any]], sanitized_id: str
) -> dict[str, Any] | None:
    """Find an area by matching sanitized area ID.

    Args:
        areas: List of area configurations
        sanitized_id: Sanitized area ID to find

    Returns:
        Area configuration dict if found, None otherwise
    """
    for area in areas:
        area_id = area.get(CONF_AREA_ID)
        if not area_id:
            continue
        area_sanitized = area_id.replace(" ", "_").replace("/", "_")
        if area_sanitized == sanitized_id:
            return area
    return None


def build_area_description_placeholders(
    area_config: dict[str, Any], area_id: str, hass: HomeAssistant | None = None
) -> dict[str, str]:
    """Build description placeholders for the area hub menus.

    Every value is a string so it can be substituted into ``strings.json``
    step descriptions and ``menu_option_descriptions``.

    Args:
        area_config: Area configuration dictionary
        area_id: Area ID
        hass: Home Assistant instance (optional, for resolving area names)

    Returns:
        Dictionary of placeholders for form/menu descriptions
    """

    def _name(some_area_id: str) -> str:
        if hass:
            with contextlib.suppress(ValueError):
                return resolve_area_id_to_name(hass, some_area_id)
        return some_area_id

    def _count(key: str) -> str:
        return str(len(area_config.get(key) or []))

    purpose = area_config.get(CONF_PURPOSE, DEFAULT_PURPOSE)
    adjacent_ids = normalize_adjacent_areas(area_config.get(CONF_ADJACENT_AREAS))
    adjacent = ", ".join(_name(a) for a in adjacent_ids) if adjacent_ids else "none"

    decay_enabled = area_config.get(CONF_DECAY_ENABLED, DEFAULT_DECAY_ENABLED)
    half_life = int(area_config.get(CONF_DECAY_HALF_LIFE, DEFAULT_DECAY_HALF_LIFE) or 0)
    if not decay_enabled:
        decay = "off"
    elif half_life == 0:
        decay = "on (purpose default)"
    else:
        decay = f"on ({format_seconds(half_life)})"

    environmental_count = sum(
        len(area_config.get(key) or []) for key in ENVIRONMENTAL_SENSOR_KEYS
    )
    threshold = area_config.get(CONF_THRESHOLD, DEFAULT_THRESHOLD)

    return {
        "area_name": _name(area_id),
        "purpose": _get_purpose_display_name(purpose),
        "adjacent": adjacent,
        "motion_count": _count(CONF_MOTION_SENSORS),
        "weight_motion": str(
            area_config.get(CONF_WEIGHT_MOTION, DEFAULT_WEIGHT_MOTION)
        ),
        "motion_timeout": format_seconds(
            area_config.get(CONF_MOTION_TIMEOUT, DEFAULT_MOTION_TIMEOUT)
        ),
        "media_count": _count(CONF_MEDIA_DEVICES),
        "door_count": _count(CONF_DOOR_SENSORS),
        "lock_count": _count(CONF_LOCK_SENSORS),
        "window_count": _count(CONF_WINDOW_SENSORS),
        "cover_count": _count(CONF_COVER_SENSORS),
        "appliance_count": _count(CONF_APPLIANCES),
        "button_count": _count(CONF_BUTTON_SENSORS),
        "environmental_count": str(environmental_count),
        "power_count": _count(CONF_POWER_SENSORS),
        "wifi_count": _count(CONF_WIFI_CLIENTS_SENSORS),
        "custom_count": str(
            len(area_config.get(CONF_CUSTOM_BINARY_SENSORS) or [])
            + len(area_config.get(CONF_CUSTOM_NUMERIC_SENSORS) or [])
        ),
        "threshold": str(
            int(threshold) if float(threshold).is_integer() else threshold
        ),
        "decay": decay,
        "wasp": "on" if closed_door_hold_default(area_config) else "off",
    }


def _get_area_summary_info(area: dict[str, Any]) -> str:
    """Get formatted summary information for an area.

    Args:
        area: Area configuration dictionary

    Returns:
        Formatted string with purpose, sensor count, and threshold
    """
    purpose = area.get(CONF_PURPOSE, DEFAULT_PURPOSE)
    purpose_name = _get_purpose_display_name(purpose)

    # Count sensors
    motion_count = len(area.get(CONF_MOTION_SENSORS, []))
    media_count = len(area.get(CONF_MEDIA_DEVICES, []))
    door_count = len(area.get(CONF_DOOR_SENSORS, []))
    lock_count = len(area.get(CONF_LOCK_SENSORS, []))
    window_count = len(area.get(CONF_WINDOW_SENSORS, []))
    appliance_count = len(area.get(CONF_APPLIANCES, []))
    total_sensors = (
        motion_count
        + media_count
        + door_count
        + lock_count
        + window_count
        + appliance_count
    )

    threshold = area.get(CONF_THRESHOLD, DEFAULT_THRESHOLD)

    return (
        f"Purpose: {purpose_name} • {total_sensors} sensors • Threshold: {threshold}%"
    )


def create_area_selector_schema(
    areas: list[dict[str, Any]], hass: HomeAssistant | None = None
) -> vol.Schema:
    """Create schema for area selection step.

    Args:
        areas: List of configured areas
        hass: Home Assistant instance (optional, for resolving area names)

    Returns:
        Schema with SelectSelector in LIST mode (radio buttons) for area selection
    """
    # Ensure areas is a list
    if not isinstance(areas, list):
        areas = []

    options: list[SelectOptionDict] = []

    # Add each area as an option
    for area in areas:
        if not isinstance(area, dict):
            _LOGGER.warning("Skipping invalid area config (not a dict): %s", area)
            continue
        area_id = area.get(CONF_AREA_ID)
        if not area_id:
            _LOGGER.warning(
                "Area config missing area_id, skipping: %s",
                area,
            )
            continue

        # Resolve area name from ID
        area_name = "Unknown"
        if hass:
            try:
                area_name = resolve_area_id_to_name(hass, area_id)
            except ValueError as err:
                # Area was deleted, log and skip it
                _LOGGER.warning(
                    "Area ID '%s' not found in registry (may have been deleted), skipping: %s",
                    area_id,
                    err,
                )
                continue
        else:
            # Fallback to area_id if we can't resolve
            area_name = area_id

        summary = _get_area_summary_info(area)
        # Use area_id for option value (sanitized)
        sanitized_id = area_id.replace(" ", "_").replace("/", "_")
        # Include summary in label for better UX
        options.append(
            {
                "value": f"{CONF_OPTION_PREFIX_AREA}{sanitized_id}",
                "label": f"{area_name} - {summary}",
            }
        )

    return vol.Schema(
        {
            vol.Required("selected_option"): SelectSelector(
                SelectSelectorConfig(
                    options=options,
                    mode=SelectSelectorMode.LIST,
                )
            )
        }
    )
