"""What the settings forms offer to pick from: sensors, states and times."""

from __future__ import annotations

from homeassistant.components.binary_sensor import BinarySensorDeviceClass
from homeassistant.components.sensor import SensorDeviceClass
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.selector import SelectOptionDict

from ..const import DOMAIN, get_state_options

# The sensor device classes behind each of the pickers that filters by one.
_SENSOR_CLASSES: dict[str, tuple[SensorDeviceClass, ...]] = {
    "temperature": (SensorDeviceClass.TEMPERATURE,),
    "humidity": (SensorDeviceClass.HUMIDITY, SensorDeviceClass.MOISTURE),
    "pressure": (SensorDeviceClass.PRESSURE, SensorDeviceClass.ATMOSPHERIC_PRESSURE),
    "air_quality": (SensorDeviceClass.AQI,),
    "pm25": (SensorDeviceClass.PM25,),
    "pm10": (SensorDeviceClass.PM10,),
}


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


def get_state_select_options(state_type: str) -> list[SelectOptionDict]:
    """Get state options for SelectSelector."""
    states = get_state_options(state_type)
    return [
        SelectOptionDict(value=option.value, label=option.name)
        for option in states["options"]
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


def _enabled_state_ids(
    hass: HomeAssistant, registry: er.EntityRegistry, domain: str
) -> list[str]:
    """The domain's entities that have a state, less those disabled.

    From ``hass.states`` rather than the registry: entities without a unique_id
    (YAML helpers, some MQTT locks) have no registry entry and would otherwise
    be left out. A disabled entity no longer updates, so it would never give
    evidence.
    """
    disabled = {
        entry.entity_id
        for entry in registry.entities.values()
        if entry.domain == domain and entry.disabled
    }
    return [
        entity_id
        for entity_id in hass.states.async_entity_ids(domain)
        if entity_id not in disabled
    ]


def get_include_entities(hass: HomeAssistant) -> dict[str, list[str]]:
    """Get lists of entities to include for specific selectors."""
    registry = er.async_get(hass)
    include_appliance_entities = []
    include_button_entities = []
    include_window_entities = []
    include_door_entities = []
    include_sensors_by_class: dict[str, list[str]] = {
        name: [] for name in _SENSOR_CLASSES
    }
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

            for name, classes in _SENSOR_CLASSES.items():
                if device_class in classes or original_device_class in classes:
                    include_sensors_by_class[name].append(entry.entity_id)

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
    # flips (a "showering" toggle), so they are natural custom-binary inputs,
    # but sit in neither domain the registry loop above goes through.
    include_custom_binary_entities.extend(
        _enabled_state_ids(hass, registry, "input_boolean")
    )

    # Collect all cover entities (blinds, shades, garage doors, shutters, etc.)
    include_cover_entities = [
        entry.entity_id
        for entry in registry.entities.values()
        if entry.entity_id.startswith("cover.") and not entry.disabled
    ]

    # Collect all lock entities (smart locks, e.g. door locks). Locks don't
    # have meaningfully distinct device_class variants the way binary_sensor
    # door/window entities do, so just include the whole domain.
    include_lock_entities = _enabled_state_ids(hass, registry, "lock")

    return {
        "appliance": include_appliance_entities,
        "button": include_button_entities,
        "window": include_window_entities,
        "door": include_door_entities,
        "lock": include_lock_entities,
        "cover": include_cover_entities,
        **include_sensors_by_class,
        "motion": include_motion_entities,
        "wifi_clients": include_wifi_clients_entities,
        "custom_binary": include_custom_binary_entities,
        "custom_numeric": include_custom_numeric_entities,
    }
