"""What the settings forms offer to pick from: sensors, states and times."""

from __future__ import annotations

from homeassistant.components.binary_sensor import BinarySensorDeviceClass
from homeassistant.components.sensor import SensorDeviceClass
from homeassistant.const import (
    STATE_CLOSED,
    STATE_HOME,
    STATE_IDLE,
    STATE_NOT_HOME,
    STATE_OFF,
    STATE_ON,
    STATE_OPEN,
    STATE_PAUSED,
    STATE_PLAYING,
    STATE_STANDBY,
    Platform,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

from ..const import DOMAIN, get_state_options

# Offered as suggestions in the custom-sensor state picker; the selector also
# accepts a typed value, so this list only has to cover the common cases.
COMMON_CUSTOM_ACTIVE_STATES: list[str] = [
    STATE_ON,
    STATE_OFF,
    STATE_OPEN,
    STATE_CLOSED,
    STATE_HOME,
    STATE_NOT_HOME,
    STATE_PLAYING,
    STATE_PAUSED,
    STATE_IDLE,
    STATE_STANDBY,
]


def format_seconds(seconds: float) -> str:
    """Render a duration in seconds as a short human string (45s, 5m, 1h 30m)."""
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs or not parts:
        parts.append(f"{secs}s")
    return " ".join(parts)


def get_state_select_options(state_type: str) -> list[dict[str, str]]:
    """Get state options for SelectSelector."""
    states = get_state_options(state_type)
    return [
        {"value": option.value, "label": option.name} for option in states["options"]
    ]


def _entity_contains_keyword(hass: HomeAssistant, entity_id: str, keyword: str) -> bool:
    """Check if entity ID or friendly name contains a keyword.

    Args:
        hass: Home Assistant instance
        entity_id: Entity ID to check
        keyword: Keyword to search for (case-insensitive)

    Returns:
        True if keyword is found in entity_id or friendly name
    """
    # Convert keyword to lowercase for case-insensitive comparison
    keyword_lower = keyword.lower()

    # Check entity ID
    if keyword_lower in entity_id.lower():
        return True

    # Check friendly name from state
    state = hass.states.get(entity_id)
    return bool(state and state.name and keyword_lower in state.name.lower())


def _is_weather_entity(entity_id: str, platform: str | None) -> bool:
    """Check if an entity is from a weather integration.

    Weather entities measure outdoor conditions and are not suitable for
    room occupancy detection.

    Args:
        entity_id: Entity ID to check
        platform: Platform/integration that created the entity

    Returns:
        True if entity is from a weather integration
    """
    # List of weather integration platforms to exclude
    weather_platforms = {
        "weather",
        "met",
        "openweathermap",
        "accuweather",
        "weatherflow",
        "pirateweather",
        "darksky",
        "buienradar",
        "bom",
        "weatherkit",
        "metoffice",
        "nws",
        "dwd",  # Deutscher Wetterdienst (German Weather Service) - official integration
        "dwd_weather",  # DWD Weather by FL550 - HACS custom integration
    }

    # Check if platform is a known weather integration
    if platform and platform.lower() in weather_platforms:
        return True

    # Check if entity_id contains weather-related keywords
    # (as a fallback for entities without platform info)
    # Note: "outdoor" intentionally excluded - too generic, could catch legitimate sensors
    entity_lower = entity_id.lower()
    weather_keywords = ["weather", "forecast"]
    return any(keyword in entity_lower for keyword in weather_keywords)


def get_include_entities(hass: HomeAssistant) -> dict[str, list[str]]:
    """Get lists of entities to include for specific selectors."""
    registry = er.async_get(hass)
    include_appliance_entities = []
    include_button_entities = []
    include_window_entities = []
    include_door_entities = []
    include_temperature_entities = []
    include_humidity_entities = []
    include_pressure_entities = []
    include_air_quality_entities = []
    include_pm25_entities = []
    include_pm10_entities = []
    include_motion_entities = []
    include_wifi_clients_entities = []
    include_custom_binary_entities = []
    include_custom_numeric_entities = []

    door_window_classes = (
        BinarySensorDeviceClass.DOOR,
        BinarySensorDeviceClass.GARAGE_DOOR,
        BinarySensorDeviceClass.OPENING,
        BinarySensorDeviceClass.WINDOW,
    )
    door_classes = (
        BinarySensorDeviceClass.DOOR,
        BinarySensorDeviceClass.GARAGE_DOOR,
    )
    door_keyword_classes = (
        BinarySensorDeviceClass.DOOR,
        BinarySensorDeviceClass.GARAGE_DOOR,
        BinarySensorDeviceClass.OPENING,
    )

    appliance_excluded_classes = [
        BinarySensorDeviceClass.MOTION,
        BinarySensorDeviceClass.OCCUPANCY,
        BinarySensorDeviceClass.PRESENCE,
        *door_window_classes,
    ]

    # Check binary_sensor, switch, fan, and light for potential appliances.
    domains_to_check = [
        Platform.BINARY_SENSOR,
        Platform.SWITCH,
        Platform.FAN,
        Platform.LIGHT,
    ]
    entity_ids = []
    for domain in domains_to_check:
        entity_ids.extend(hass.states.async_entity_ids(domain))

    for eid in entity_ids:
        state = hass.states.get(eid)
        if state:
            device_class = state.attributes.get("device_class")
            if device_class not in appliance_excluded_classes:
                include_appliance_entities.append(eid)

    include_button_entities = [
        *hass.states.async_entity_ids(Platform.BUTTON),
        *hass.states.async_entity_ids(Platform.EVENT),
    ]

    # Check registry for specific door/window classes
    for entry in registry.entities.values():
        if entry.domain == Platform.BINARY_SENSOR:
            # Custom binary sensors have no device_class/domain filter at
            # all — every binary_sensor or sensor entity (except this
            # integration's own outputs) is offered, since the whole point
            # is supporting entities today's typed sections reject (#531).
            if entry.platform != DOMAIN:
                include_custom_binary_entities.append(entry.entity_id)

            device_class = entry.device_class
            original_device_class = entry.original_device_class

            # Check if entity contains "window" or "door" keyword in entity_id or friendly name
            has_window_keyword = _entity_contains_keyword(
                hass, entry.entity_id, "window"
            )
            has_door_keyword = _entity_contains_keyword(hass, entry.entity_id, "door")

            window_class = (BinarySensorDeviceClass.WINDOW,)
            is_window_candidate = (
                device_class in window_class
                or original_device_class in window_class
                or (
                    has_window_keyword
                    and not has_door_keyword
                    and (
                        device_class in door_window_classes
                        or original_device_class in door_window_classes
                    )
                )
            )
            is_door_candidate = (
                device_class in door_classes
                or original_device_class in door_classes
                or (
                    has_door_keyword
                    and (
                        device_class in door_keyword_classes
                        or original_device_class in door_keyword_classes
                    )
                )
                or (
                    not has_window_keyword
                    and (
                        BinarySensorDeviceClass.OPENING
                        in (device_class, original_device_class)
                    )
                )
            )

            if is_window_candidate:
                include_window_entities.append(entry.entity_id)
            if is_door_candidate:
                include_door_entities.append(entry.entity_id)

            # Exclude our own integration's sensors from motion selection
            # to prevent circular dependencies
            if entry.platform != DOMAIN:
                motion_classes = (
                    BinarySensorDeviceClass.MOTION,
                    BinarySensorDeviceClass.OCCUPANCY,
                    BinarySensorDeviceClass.PRESENCE,
                )
                if (
                    entry.device_class in motion_classes
                    or entry.original_device_class in motion_classes
                ):
                    include_motion_entities.append(entry.entity_id)

        # Filter environmental sensors to exclude weather entities
        elif entry.domain == Platform.SENSOR:
            # Skip weather entities
            if _is_weather_entity(entry.entity_id, entry.platform):
                continue

            device_class = entry.device_class
            original_device_class = entry.original_device_class

            # Include temperature sensors (excluding weather)
            temp_class = (SensorDeviceClass.TEMPERATURE,)
            if device_class in temp_class or original_device_class in temp_class:
                include_temperature_entities.append(entry.entity_id)

            # Include humidity sensors (excluding weather)
            humidity_classes = (SensorDeviceClass.HUMIDITY, SensorDeviceClass.MOISTURE)
            if (
                device_class in humidity_classes
                or original_device_class in humidity_classes
            ):
                include_humidity_entities.append(entry.entity_id)

            # Include pressure sensors (excluding weather)
            pressure_classes = (
                SensorDeviceClass.PRESSURE,
                SensorDeviceClass.ATMOSPHERIC_PRESSURE,
            )
            if (
                device_class in pressure_classes
                or original_device_class in pressure_classes
            ):
                include_pressure_entities.append(entry.entity_id)

            # Include air quality sensors (excluding weather)
            aqi_class = (SensorDeviceClass.AQI,)
            if device_class in aqi_class or original_device_class in aqi_class:
                include_air_quality_entities.append(entry.entity_id)

            # Include PM2.5 sensors (excluding weather)
            pm25_class = (SensorDeviceClass.PM25,)
            if device_class in pm25_class or original_device_class in pm25_class:
                include_pm25_entities.append(entry.entity_id)

            # Include PM10 sensors (excluding weather)
            pm10_class = (SensorDeviceClass.PM10,)
            if device_class in pm10_class or original_device_class in pm10_class:
                include_pm10_entities.append(entry.entity_id)

            # Wi-Fi client-count sensors have no reliable device_class to
            # filter by, so offer every sensor-domain entity except this
            # integration's own output sensors (probability, priors, decay,
            # etc.) — selecting one of those would create a feedback loop.
            if entry.platform != DOMAIN:
                include_wifi_clients_entities.append(entry.entity_id)
                # `sensor.` entities can report discrete/string states too
                # (e.g. a HASS.Agent sensor reporting "on"/"off"), not just
                # numeric values, so they're valid custom-binary candidates
                # alongside custom-numeric ones.
                include_custom_binary_entities.append(entry.entity_id)
                include_custom_numeric_entities.append(entry.entity_id)

    # input_boolean helpers are on/off flags that a person or an automation
    # flips (a "showering" or "do not disturb" toggle), so they are natural
    # custom-binary inputs. They sit in neither the binary_sensor nor the
    # sensor domain, so the registry loop above never offered them. Discover
    # them via hass.states, like locks, so YAML-defined helpers without a
    # registry entry are offered too. Disabled registry entries are skipped:
    # a disabled helper no longer updates, so it would never give evidence.
    disabled_input_booleans = {
        entry.entity_id
        for entry in registry.entities.values()
        if entry.domain == "input_boolean" and entry.disabled
    }
    include_custom_binary_entities.extend(
        entity_id
        for entity_id in hass.states.async_entity_ids("input_boolean")
        if entity_id not in disabled_input_booleans
    )

    # Collect all cover entities (blinds, shades, garage doors, shutters, etc.)
    include_cover_entities = [
        entry.entity_id
        for entry in registry.entities.values()
        if entry.entity_id.startswith("cover.") and not entry.disabled
    ]

    # Collect all lock entities (smart locks, e.g. door locks). Locks don't
    # have meaningfully distinct device_class variants the way binary_sensor
    # door/window entities do, so just include the whole domain. Discover
    # via hass.states rather than the entity registry: entities without a
    # unique_id (some MQTT-configured locks, e.g.) have no registry entry
    # and would otherwise be silently excluded from selection. The registry
    # is still consulted, but only to filter out disabled entities.
    disabled_lock_entities = {
        entry.entity_id
        for entry in registry.entities.values()
        if entry.entity_id.startswith("lock.") and entry.disabled
    }
    include_lock_entities = [
        entity_id
        for entity_id in hass.states.async_entity_ids("lock")
        if entity_id not in disabled_lock_entities
    ]

    return {
        "appliance": include_appliance_entities,
        "button": include_button_entities,
        "window": include_window_entities,
        "door": include_door_entities,
        "lock": include_lock_entities,
        "cover": include_cover_entities,
        "temperature": include_temperature_entities,
        "humidity": include_humidity_entities,
        "pressure": include_pressure_entities,
        "air_quality": include_air_quality_entities,
        "pm25": include_pm25_entities,
        "pm10": include_pm10_entities,
        "motion": include_motion_entities,
        "wifi_clients": include_wifi_clients_entities,
        "custom_binary": include_custom_binary_entities,
        "custom_numeric": include_custom_numeric_entities,
    }
