"""Config flow for Area Occupancy Detection integration.

This module handles the configuration flow for the Area Occupancy Detection integration.
It provides both initial configuration and options update capabilities, with comprehensive
validation of all inputs to ensure a valid configuration.
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
from dataclasses import dataclass
import logging
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import probatio as vol

from homeassistant.components.binary_sensor import BinarySensorDeviceClass
from homeassistant.components.sensor import SensorDeviceClass
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentry,
    ConfigSubentryData,
    ConfigSubentryFlow,
    OptionsFlow,
    SubentryFlowResult,
)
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
from homeassistant.core import HomeAssistant, callback
from homeassistant.data_entry_flow import AbortFlow, section
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import area_registry as ar, entity_registry as er
from homeassistant.helpers.selector import (
    AreaSelector,
    AreaSelectorConfig,
    BooleanSelector,
    DurationSelector,
    DurationSelectorConfig,
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TimeSelector,
)

from . import preview
from .config_helpers import (
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    THRESHOLD_STEP,
    WEIGHT_MAX,
    WEIGHT_MIN,
    WEIGHT_STEP,
    apply_purpose_based_decay_default,
    coverage_error,
    find_area_by_id,
    find_area_subentry_id,
    flatten_sectioned_input,
    iter_area_subentries,
    normalize_adjacent_areas,
    remove_area_from_list,
    seconds_to_duration,
    update_area_in_list,
    validate_area_config,
    validate_person_input,
    validate_sensor_states,
)
from .const import (
    AWAY_MODE_ENTITY_DOMAINS,
    CONF_ACTION_ADD_AREA,
    CONF_ACTION_GLOBAL_SETTINGS,
    CONF_ACTION_MANAGE_PEOPLE,
    CONF_ADJACENT_AREAS,
    CONF_AIR_QUALITY_SENSORS,
    CONF_APPLIANCE_ACTIVE_STATES,
    CONF_APPLIANCES,
    CONF_AREA_ID,
    CONF_AWAY_MODE_ENTITY,
    CONF_BUTTON_PULSE_DURATION,
    CONF_BUTTON_SENSORS,
    CONF_CLOSED_DOOR_HOLD,
    CONF_CO2_SENSORS,
    CONF_CO_SENSORS,
    CONF_COVER_ACTIVE_STATES,
    CONF_COVER_SENSORS,
    CONF_CUSTOM_BINARY_ACTIVE_STATES,
    CONF_CUSTOM_BINARY_SENSORS,
    CONF_CUSTOM_NUMERIC_ACTIVE_MAX,
    CONF_CUSTOM_NUMERIC_ACTIVE_MIN,
    CONF_CUSTOM_NUMERIC_SENSORS,
    CONF_DECAY_ENABLED,
    CONF_DECAY_HALF_LIFE,
    CONF_DOOR_ACTIVE_STATE,
    CONF_DOOR_SENSORS,
    CONF_EXCLUDE_FROM_ALL_AREAS,
    CONF_HEALTH_ENABLED,
    CONF_HUMIDITY_SENSORS,
    CONF_ILLUMINANCE_SENSORS,
    CONF_LOCK_ACTIVE_STATE,
    CONF_LOCK_SENSORS,
    CONF_MEDIA_ACTIVE_STATES,
    CONF_MEDIA_DEVICES,
    CONF_MIN_PRIOR_OVERRIDE,
    CONF_MOTION_PROB_GIVEN_FALSE,
    CONF_MOTION_PROB_GIVEN_TRUE,
    CONF_MOTION_SENSORS,
    CONF_MOTION_TIMEOUT,
    CONF_OPTION_PREFIX_AREA,
    CONF_PARTIAL_COVERAGE_SENSORS,
    CONF_PEOPLE,
    CONF_PERSON_CONFIDENCE_THRESHOLD,
    CONF_PERSON_DEVICE_TRACKER,
    CONF_PERSON_ENTITY,
    CONF_PERSON_SLEEP_AREA,
    CONF_PERSON_SLEEP_SENSOR,
    CONF_PERSON_SLEEP_SENSORS,
    CONF_PM10_SENSORS,
    CONF_PM25_SENSORS,
    CONF_POWER_SENSORS,
    CONF_PRESSURE_SENSORS,
    CONF_PURPOSE,
    CONF_SENSOR_PRECISION,
    CONF_SLEEP_END,
    CONF_SLEEP_START,
    CONF_SOUND_PRESSURE_SENSORS,
    CONF_TEMPERATURE_SENSORS,
    CONF_THRESHOLD,
    CONF_VERSION,
    CONF_VOC_SENSORS,
    CONF_WASP_ENABLED,
    CONF_WASP_MAX_DURATION,
    CONF_WEIGHT_APPLIANCE,
    CONF_WEIGHT_BUTTON,
    CONF_WEIGHT_COVER,
    CONF_WEIGHT_CUSTOM_BINARY,
    CONF_WEIGHT_CUSTOM_NUMERIC,
    CONF_WEIGHT_DOOR,
    CONF_WEIGHT_ENVIRONMENTAL,
    CONF_WEIGHT_LOCK,
    CONF_WEIGHT_MEDIA,
    CONF_WEIGHT_MOTION,
    CONF_WEIGHT_POWER,
    CONF_WEIGHT_WIFI_CLIENTS,
    CONF_WEIGHT_WINDOW,
    CONF_WHOLE_ROOM_SENSORS,
    CONF_WIFI_CLIENTS_SENSORS,
    CONF_WINDOW_ACTIVE_STATE,
    CONF_WINDOW_SENSORS,
    DEFAULT_APPLIANCE_ACTIVE_STATES,
    DEFAULT_BUTTON_PULSE_DURATION,
    DEFAULT_COVER_ACTIVE_STATES,
    DEFAULT_CUSTOM_BINARY_ACTIVE_STATES,
    DEFAULT_CUSTOM_NUMERIC_ACTIVE_MAX,
    DEFAULT_CUSTOM_NUMERIC_ACTIVE_MIN,
    DEFAULT_DECAY_ENABLED,
    DEFAULT_DECAY_HALF_LIFE,
    DEFAULT_EXCLUDE_FROM_ALL_AREAS,
    DEFAULT_HEALTH_ENABLED,
    DEFAULT_MEDIA_ACTIVE_STATES,
    DEFAULT_MIN_PRIOR_OVERRIDE,
    DEFAULT_MOTION_PROB_GIVEN_FALSE,
    DEFAULT_MOTION_PROB_GIVEN_TRUE,
    DEFAULT_MOTION_TIMEOUT,
    DEFAULT_PURPOSE,
    DEFAULT_SENSOR_PRECISION,
    DEFAULT_SLEEP_CONFIDENCE_THRESHOLD,
    DEFAULT_SLEEP_END,
    DEFAULT_SLEEP_START,
    DEFAULT_THRESHOLD,
    DEFAULT_WASP_MAX_DURATION,
    DEFAULT_WEIGHT_APPLIANCE,
    DEFAULT_WEIGHT_BUTTON,
    DEFAULT_WEIGHT_COVER,
    DEFAULT_WEIGHT_CUSTOM_BINARY,
    DEFAULT_WEIGHT_CUSTOM_NUMERIC,
    DEFAULT_WEIGHT_DOOR,
    DEFAULT_WEIGHT_ENVIRONMENTAL,
    DEFAULT_WEIGHT_LOCK,
    DEFAULT_WEIGHT_MEDIA,
    DEFAULT_WEIGHT_MOTION,
    DEFAULT_WEIGHT_POWER,
    DEFAULT_WEIGHT_WIFI_CLIENTS,
    DEFAULT_WEIGHT_WINDOW,
    DEFAULT_WINDOW_ACTIVE_STATE,
    DOMAIN,
    DURATION_FIELDS,
    MAX_PROBABILITY,
    MIN_PROBABILITY,
    SUBENTRY_TYPE_AREA,
    get_default_state,
    get_state_options,
)
from .data.purpose import AreaPurpose, Purpose, get_purpose_options

_LOGGER = logging.getLogger(__name__)


# Sensor groups of the "Additional sensors" wizard step, in display order.
# Each is a collapsible section on the add wizard and its own spoke in the
# edit hub (``area_sensors_menu``).
SENSOR_GROUPS: tuple[str, ...] = (
    "windows_and_doors",
    "media",
    "appliances",
    "environmental",
    "power",
    "wifi_clients",
    "custom",
)

# Menu options of the ``area_action`` hub that open one wizard page as a
# standalone edit form (see ``BaseOccupancyFlow._start_section_edit``).
AREA_EDIT_SPOKES: tuple[str, ...] = (
    "edit_basics",
    "edit_motion",
    "edit_sensors",
    "edit_behavior",
)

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

ENVIRONMENTAL_SENSOR_KEYS: tuple[str, ...] = (
    CONF_ILLUMINANCE_SENSORS,
    CONF_HUMIDITY_SENSORS,
    CONF_TEMPERATURE_SENSORS,
    CONF_CO2_SENSORS,
    CONF_CO_SENSORS,
    CONF_SOUND_PRESSURE_SENSORS,
    CONF_PRESSURE_SENSORS,
    CONF_AIR_QUALITY_SENSORS,
    CONF_VOC_SENSORS,
    CONF_PM25_SENSORS,
    CONF_PM10_SENSORS,
)


def _format_seconds(seconds: float) -> str:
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


def _get_state_select_options(state_type: str) -> list[dict[str, str]]:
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


@dataclass(frozen=True, slots=True)
class _Unregistered:
    """What the lists below need to know of an entity with no unique ID.

    Home Assistant's registry leaves such entities out: YAML sensors without
    a ``unique_id``, or states an integration sets directly (BPS's zone
    counts). Their state is all there is to go by.
    """

    entity_id: str
    domain: str
    device_class: str | None
    platform: str = ""
    original_device_class: None = None


def _unregistered(
    hass: HomeAssistant, registry: er.EntityRegistry, domains: tuple[str, ...]
) -> list[_Unregistered]:
    """Entities of these domains that have a state but no registry entry."""
    return [
        _Unregistered(
            state.entity_id, state.domain, state.attributes.get("device_class")
        )
        for state in hass.states.async_all(domains)
        if registry.async_get(state.entity_id) is None
    ]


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

    # Check for specific door/window classes
    for entry in (
        *registry.entities.values(),
        *_unregistered(hass, registry, (Platform.BINARY_SENSOR, Platform.SENSOR)),
    ):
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
    include_cover_entities.extend(
        cover.entity_id for cover in _unregistered(hass, registry, (Platform.COVER,))
    )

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


def _create_windows_and_doors_section_schema(
    defaults: dict[str, Any],
    door_entities: list[str],
    window_entities: list[str],
    cover_entities: list[str],
    lock_entities: list[str],
    door_state_options: list[SelectOptionDict],
    window_state_options: list[SelectOptionDict],
    cover_state_options: list[SelectOptionDict],
    lock_state_options: list[SelectOptionDict],
) -> vol.Schema:
    """Create schema for the combined windows, doors, locks, and covers section."""
    return vol.Schema(
        {
            vol.Optional(
                CONF_DOOR_SENSORS, default=defaults.get(CONF_DOOR_SENSORS, [])
            ): EntitySelector(
                EntitySelectorConfig(include_entities=door_entities, multiple=True)
            ),
            vol.Optional(
                CONF_DOOR_ACTIVE_STATE,
                default=defaults.get(CONF_DOOR_ACTIVE_STATE, get_default_state("door")),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=door_state_options,
                    mode=SelectSelectorMode.DROPDOWN,
                    custom_value=True,
                )
            ),
            vol.Optional(
                CONF_WEIGHT_DOOR,
                default=defaults.get(CONF_WEIGHT_DOOR, DEFAULT_WEIGHT_DOOR),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
            vol.Optional(
                CONF_LOCK_SENSORS, default=defaults.get(CONF_LOCK_SENSORS, [])
            ): EntitySelector(
                EntitySelectorConfig(include_entities=lock_entities, multiple=True)
            ),
            vol.Optional(
                CONF_LOCK_ACTIVE_STATE,
                default=defaults.get(CONF_LOCK_ACTIVE_STATE, get_default_state("lock")),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=lock_state_options,
                    mode=SelectSelectorMode.DROPDOWN,
                    custom_value=True,
                )
            ),
            vol.Optional(
                CONF_WEIGHT_LOCK,
                default=defaults.get(CONF_WEIGHT_LOCK, DEFAULT_WEIGHT_LOCK),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
            vol.Optional(
                CONF_WINDOW_SENSORS, default=defaults.get(CONF_WINDOW_SENSORS, [])
            ): EntitySelector(
                EntitySelectorConfig(include_entities=window_entities, multiple=True)
            ),
            vol.Optional(
                CONF_WINDOW_ACTIVE_STATE,
                default=defaults.get(
                    CONF_WINDOW_ACTIVE_STATE, DEFAULT_WINDOW_ACTIVE_STATE
                ),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=window_state_options,
                    mode=SelectSelectorMode.DROPDOWN,
                    custom_value=True,
                )
            ),
            vol.Optional(
                CONF_WEIGHT_WINDOW,
                default=defaults.get(CONF_WEIGHT_WINDOW, DEFAULT_WEIGHT_WINDOW),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
            vol.Optional(
                CONF_COVER_SENSORS, default=defaults.get(CONF_COVER_SENSORS, [])
            ): EntitySelector(
                EntitySelectorConfig(include_entities=cover_entities, multiple=True)
            ),
            vol.Optional(
                CONF_COVER_ACTIVE_STATES,
                default=defaults.get(
                    CONF_COVER_ACTIVE_STATES, list(DEFAULT_COVER_ACTIVE_STATES)
                ),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=cover_state_options,
                    mode=SelectSelectorMode.DROPDOWN,
                    multiple=True,
                    custom_value=True,
                )
            ),
            vol.Optional(
                CONF_WEIGHT_COVER,
                default=defaults.get(CONF_WEIGHT_COVER, DEFAULT_WEIGHT_COVER),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
        }
    )


def _create_media_section_schema(
    defaults: dict[str, Any], state_options: list[SelectOptionDict]
) -> vol.Schema:
    """Create schema for the media section."""
    return vol.Schema(
        {
            vol.Optional(
                CONF_MEDIA_DEVICES, default=defaults.get(CONF_MEDIA_DEVICES, [])
            ): EntitySelector(
                EntitySelectorConfig(domain=Platform.MEDIA_PLAYER, multiple=True)
            ),
            vol.Optional(
                CONF_MEDIA_ACTIVE_STATES,
                default=defaults.get(
                    CONF_MEDIA_ACTIVE_STATES, DEFAULT_MEDIA_ACTIVE_STATES
                ),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=state_options,
                    multiple=True,
                    mode=SelectSelectorMode.DROPDOWN,
                    custom_value=True,
                )
            ),
            vol.Optional(
                CONF_WEIGHT_MEDIA,
                default=defaults.get(CONF_WEIGHT_MEDIA, DEFAULT_WEIGHT_MEDIA),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
        }
    )


def _create_appliances_section_schema(
    defaults: dict[str, Any],
    include_entities: list[str],
    button_entities: list[str],
    state_options: list[SelectOptionDict],
) -> vol.Schema:
    """Create schema for the appliances section."""
    return vol.Schema(
        {
            vol.Optional(
                CONF_APPLIANCES, default=defaults.get(CONF_APPLIANCES, [])
            ): EntitySelector(
                EntitySelectorConfig(include_entities=include_entities, multiple=True)
            ),
            vol.Optional(
                CONF_APPLIANCE_ACTIVE_STATES,
                default=defaults.get(
                    CONF_APPLIANCE_ACTIVE_STATES, DEFAULT_APPLIANCE_ACTIVE_STATES
                ),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=state_options,
                    multiple=True,
                    mode=SelectSelectorMode.DROPDOWN,
                    custom_value=True,
                )
            ),
            vol.Optional(
                CONF_WEIGHT_APPLIANCE,
                default=defaults.get(CONF_WEIGHT_APPLIANCE, DEFAULT_WEIGHT_APPLIANCE),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
            vol.Optional(
                CONF_BUTTON_SENSORS, default=defaults.get(CONF_BUTTON_SENSORS, [])
            ): EntitySelector(
                EntitySelectorConfig(include_entities=button_entities, multiple=True)
            ),
            vol.Optional(
                CONF_BUTTON_PULSE_DURATION,
                default=seconds_to_duration(
                    defaults.get(
                        CONF_BUTTON_PULSE_DURATION, DEFAULT_BUTTON_PULSE_DURATION
                    )
                ),
            ): DurationSelector(DurationSelectorConfig(enable_day=False)),
            vol.Optional(
                CONF_WEIGHT_BUTTON,
                default=defaults.get(CONF_WEIGHT_BUTTON, DEFAULT_WEIGHT_BUTTON),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
        }
    )


def _create_environmental_section_schema(
    defaults: dict[str, Any],
    temperature_entities: list[str],
    humidity_entities: list[str],
    pressure_entities: list[str],
    air_quality_entities: list[str],
    pm25_entities: list[str],
    pm10_entities: list[str],
) -> vol.Schema:
    """Create schema for the environmental section."""
    return vol.Schema(
        {
            vol.Optional(
                CONF_ILLUMINANCE_SENSORS,
                default=defaults.get(CONF_ILLUMINANCE_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    domain=Platform.SENSOR,
                    device_class=SensorDeviceClass.ILLUMINANCE,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_HUMIDITY_SENSORS, default=defaults.get(CONF_HUMIDITY_SENSORS, [])
            ): EntitySelector(
                EntitySelectorConfig(
                    include_entities=humidity_entities,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_TEMPERATURE_SENSORS,
                default=defaults.get(CONF_TEMPERATURE_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    include_entities=temperature_entities,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_CO2_SENSORS,
                default=defaults.get(CONF_CO2_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    domain=Platform.SENSOR,
                    device_class=SensorDeviceClass.CO2,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_CO_SENSORS,
                default=defaults.get(CONF_CO_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    domain=Platform.SENSOR,
                    device_class=SensorDeviceClass.CO,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_SOUND_PRESSURE_SENSORS,
                default=defaults.get(CONF_SOUND_PRESSURE_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    domain=Platform.SENSOR,
                    device_class=SensorDeviceClass.SOUND_PRESSURE,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_PRESSURE_SENSORS,
                default=defaults.get(CONF_PRESSURE_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    include_entities=pressure_entities,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_AIR_QUALITY_SENSORS,
                default=defaults.get(CONF_AIR_QUALITY_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    include_entities=air_quality_entities,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_VOC_SENSORS,
                default=defaults.get(CONF_VOC_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    domain=Platform.SENSOR,
                    device_class=[
                        SensorDeviceClass.VOLATILE_ORGANIC_COMPOUNDS,
                        SensorDeviceClass.VOLATILE_ORGANIC_COMPOUNDS_PARTS,
                    ],
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_PM25_SENSORS,
                default=defaults.get(CONF_PM25_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    include_entities=pm25_entities,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_PM10_SENSORS,
                default=defaults.get(CONF_PM10_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    include_entities=pm10_entities,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_WEIGHT_ENVIRONMENTAL,
                default=defaults.get(
                    CONF_WEIGHT_ENVIRONMENTAL, DEFAULT_WEIGHT_ENVIRONMENTAL
                ),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
        }
    )


def _create_power_section_schema(defaults: dict[str, Any]) -> vol.Schema:
    """Create schema for the power section."""
    return vol.Schema(
        {
            vol.Optional(
                CONF_POWER_SENSORS,
                default=defaults.get(CONF_POWER_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    domain=Platform.SENSOR,
                    device_class=[
                        SensorDeviceClass.POWER,
                        SensorDeviceClass.CURRENT,
                    ],
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_WEIGHT_POWER,
                default=defaults.get(CONF_WEIGHT_POWER, DEFAULT_WEIGHT_POWER),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
        }
    )


def _create_wifi_clients_section_schema(
    defaults: dict[str, Any], wifi_clients_entities: list[str]
) -> vol.Schema:
    """Create schema for the Wi-Fi client-count section.

    Unlike power sensors, Wi-Fi client-count sensors (e.g. from the UniFi
    Network integration) have no reliable SensorDeviceClass to auto-filter
    by, so this offers every sensor-domain entity except this integration's
    own output sensors (see ``get_include_entities``'s ``wifi_clients`` key)
    rather than a device_class-scanned include list.
    """
    return vol.Schema(
        {
            vol.Optional(
                CONF_WIFI_CLIENTS_SENSORS,
                default=defaults.get(CONF_WIFI_CLIENTS_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    include_entities=wifi_clients_entities,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_WEIGHT_WIFI_CLIENTS,
                default=defaults.get(
                    CONF_WEIGHT_WIFI_CLIENTS, DEFAULT_WEIGHT_WIFI_CLIENTS
                ),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
        }
    )


def _create_custom_section_schema(
    defaults: dict[str, Any],
    custom_binary_entities: list[str],
    custom_numeric_entities: list[str],
    custom_state_options: list[SelectOptionDict],
) -> vol.Schema:
    """Create schema for the custom entities section (#531).

    Unlike every other section, these have no domain/device_class filter
    at all — the whole point is supporting entities today's typed sections
    reject (e.g. an MQTT/HASS.Agent sensor with no matching device_class).
    Binary and numeric are separate InputTypes (not one flexible type)
    because the rest of the codebase classifies InputTypes statically as
    binary or numeric (learning, health checks, probability channel).
    """
    return vol.Schema(
        {
            vol.Optional(
                CONF_CUSTOM_BINARY_SENSORS,
                default=defaults.get(CONF_CUSTOM_BINARY_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    include_entities=custom_binary_entities,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_CUSTOM_BINARY_ACTIVE_STATES,
                default=defaults.get(
                    CONF_CUSTOM_BINARY_ACTIVE_STATES,
                    list(DEFAULT_CUSTOM_BINARY_ACTIVE_STATES),
                ),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=custom_state_options,
                    multiple=True,
                    mode=SelectSelectorMode.DROPDOWN,
                    custom_value=True,
                )
            ),
            vol.Optional(
                CONF_WEIGHT_CUSTOM_BINARY,
                default=defaults.get(
                    CONF_WEIGHT_CUSTOM_BINARY, DEFAULT_WEIGHT_CUSTOM_BINARY
                ),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
            vol.Optional(
                CONF_CUSTOM_NUMERIC_SENSORS,
                default=defaults.get(CONF_CUSTOM_NUMERIC_SENSORS, []),
            ): EntitySelector(
                EntitySelectorConfig(
                    include_entities=custom_numeric_entities,
                    multiple=True,
                )
            ),
            vol.Optional(
                CONF_CUSTOM_NUMERIC_ACTIVE_MIN,
                default=defaults.get(
                    CONF_CUSTOM_NUMERIC_ACTIVE_MIN, DEFAULT_CUSTOM_NUMERIC_ACTIVE_MIN
                ),
            ): NumberSelector(NumberSelectorConfig(mode=NumberSelectorMode.BOX)),
            vol.Optional(
                CONF_CUSTOM_NUMERIC_ACTIVE_MAX,
                default=defaults.get(
                    CONF_CUSTOM_NUMERIC_ACTIVE_MAX, DEFAULT_CUSTOM_NUMERIC_ACTIVE_MAX
                ),
            ): NumberSelector(NumberSelectorConfig(mode=NumberSelectorMode.BOX)),
            vol.Optional(
                CONF_WEIGHT_CUSTOM_NUMERIC,
                default=defaults.get(
                    CONF_WEIGHT_CUSTOM_NUMERIC, DEFAULT_WEIGHT_CUSTOM_NUMERIC
                ),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=WEIGHT_MIN,
                    max=WEIGHT_MAX,
                    step=WEIGHT_STEP,
                    mode=NumberSelectorMode.SLIDER,
                )
            ),
        }
    )


def _create_wasp_in_box_section_schema(defaults: dict[str, Any]) -> vol.Schema:
    """Create schema for the Wasp in Box section (#705).

    The switch is the closed-door hold's: Wasp in Box is the hold since
    2026.12.1. The maximum duration is how long the hold lasts after the
    last motion (0: no limit).
    """
    return vol.Schema(
        {
            vol.Optional(
                CONF_CLOSED_DOOR_HOLD, default=_closed_door_hold_default(defaults)
            ): BooleanSelector(),
            vol.Optional(
                CONF_WASP_MAX_DURATION,
                default=seconds_to_duration(
                    defaults.get(CONF_WASP_MAX_DURATION, DEFAULT_WASP_MAX_DURATION)
                ),
            ): DurationSelector(DurationSelectorConfig(enable_day=True)),
        }
    )


def _create_basics_step_schema(
    *,
    is_editing: bool = False,
    adjacent_options: list[SelectOptionDict] | None = None,
    current: dict[str, Any] | None = None,
) -> dict[vol.Marker, Any]:
    """Create schema for wizard step 1: area selection and purpose.

    Args:
        is_editing: True if editing an existing area (skips area selector).
        adjacent_options: Other areas in this entry available as adjacency
            choices. Each option is `{"value": area_id, "label": area_name}`.
            When None or empty, the adjacency field is omitted (e.g. the
            first area being added has no neighbours to pick from).
        current: The area's saved config when editing. Its purpose and
            adjacency become the fields' defaults: the flow manager fills a
            default into any submission that omits the field, so a fixed
            default silently reset an existing area's purpose to "social"
            and cleared its adjacency.
    """
    current = current or {}
    fields: dict[vol.Marker, Any] = {}
    if not is_editing:
        fields[vol.Required(CONF_AREA_ID)] = AreaSelector()
    purpose_default = current.get(CONF_PURPOSE) or DEFAULT_PURPOSE
    fields[vol.Optional(CONF_PURPOSE, default=purpose_default)] = SelectSelector(
        SelectSelectorConfig(
            options=cast("list[SelectOptionDict]", get_purpose_options()),
            mode=SelectSelectorMode.DROPDOWN,
        )
    )
    if adjacent_options:
        adjacent_default = list(current.get(CONF_ADJACENT_AREAS) or [])
        fields[vol.Optional(CONF_ADJACENT_AREAS, default=adjacent_default)] = (
            SelectSelector(
                SelectSelectorConfig(
                    options=adjacent_options,
                    multiple=True,
                    mode=SelectSelectorMode.DROPDOWN,
                )
            )
        )
    return fields


# The list each sensor field is picked from.
_PICKED_FROM = (
    (CONF_MOTION_SENSORS, "motion"),
    (CONF_PARTIAL_COVERAGE_SENSORS, "motion"),
    (CONF_WHOLE_ROOM_SENSORS, "motion"),
    (CONF_DOOR_SENSORS, "door"),
    (CONF_WINDOW_SENSORS, "window"),
    (CONF_COVER_SENSORS, "cover"),
    (CONF_LOCK_SENSORS, "lock"),
    (CONF_APPLIANCES, "appliance"),
    (CONF_BUTTON_SENSORS, "button"),
    (CONF_TEMPERATURE_SENSORS, "temperature"),
    (CONF_HUMIDITY_SENSORS, "humidity"),
    (CONF_PRESSURE_SENSORS, "pressure"),
    (CONF_AIR_QUALITY_SENSORS, "air_quality"),
    (CONF_PM25_SENSORS, "pm25"),
    (CONF_PM10_SENSORS, "pm10"),
    (CONF_WIFI_CLIENTS_SENSORS, "wifi_clients"),
    (CONF_CUSTOM_BINARY_SENSORS, "custom_binary"),
    (CONF_CUSTOM_NUMERIC_SENSORS, "custom_numeric"),
)


def _include_with_chosen(
    hass: HomeAssistant, draft: Mapping[str, Any]
) -> dict[str, list[str]]:
    """The lists to pick from, with what the area already uses.

    A chosen sensor can be missing for a while, such as when the integration
    that makes it is stopped. The form refuses an entity it doesn't offer, so
    without this the area couldn't be saved until the sensor came back.
    """
    included = get_include_entities(hass)
    for key, source in _PICKED_FROM:
        chosen: list[str] = draft.get(key) or []
        included[source].extend(set(chosen).difference(included[source]))
    return included


def _create_motion_step_schema(
    hass: HomeAssistant,
    include_entities: dict[str, list[str]] | None = None,
) -> dict[vol.Marker, Any]:
    """Create schema for wizard step 2: motion sensor configuration."""
    if include_entities is None:
        include_entities = get_include_entities(hass)

    fields: dict[vol.Marker, Any] = {
        vol.Required(CONF_MOTION_SENSORS, default=[]): EntitySelector(
            EntitySelectorConfig(
                include_entities=include_entities["motion"],
                multiple=True,
            )
        ),
        # Coverage overrides for the room tracker (#767). Empty: learned.
        vol.Optional(CONF_PARTIAL_COVERAGE_SENSORS, default=[]): EntitySelector(
            EntitySelectorConfig(
                include_entities=include_entities["motion"],
                multiple=True,
            )
        ),
        vol.Optional(CONF_WHOLE_ROOM_SENSORS, default=[]): EntitySelector(
            EntitySelectorConfig(
                include_entities=include_entities["motion"],
                multiple=True,
            )
        ),
        vol.Optional(CONF_WEIGHT_MOTION, default=DEFAULT_WEIGHT_MOTION): NumberSelector(
            NumberSelectorConfig(
                min=WEIGHT_MIN,
                max=WEIGHT_MAX,
                step=WEIGHT_STEP,
                mode=NumberSelectorMode.SLIDER,
                unit_of_measurement="weight",
            )
        ),
        vol.Optional(
            CONF_MOTION_TIMEOUT,
            default=seconds_to_duration(DEFAULT_MOTION_TIMEOUT),
        ): DurationSelector(DurationSelectorConfig(enable_day=False)),
        vol.Optional(
            CONF_MOTION_PROB_GIVEN_TRUE,
            default=DEFAULT_MOTION_PROB_GIVEN_TRUE,
        ): NumberSelector(
            NumberSelectorConfig(
                min=MIN_PROBABILITY,
                max=MAX_PROBABILITY,
                step=0.01,
                mode=NumberSelectorMode.BOX,
            )
        ),
        vol.Optional(
            CONF_MOTION_PROB_GIVEN_FALSE,
            default=DEFAULT_MOTION_PROB_GIVEN_FALSE,
        ): NumberSelector(
            NumberSelectorConfig(
                min=0.001,
                max=MAX_PROBABILITY,
                step=0.001,
                mode=NumberSelectorMode.BOX,
            )
        ),
    }

    return fields


def _create_sensors_step_schema(
    hass: HomeAssistant,
    include_entities: dict[str, list[str]] | None = None,
    groups: tuple[str, ...] | list[str] | None = None,
) -> dict[vol.Marker, Any]:
    """Create schema for wizard step 3: additional sensors with sections.

    Args:
        hass: Home Assistant instance.
        include_entities: Pre-computed candidate entities per channel.
        groups: Subset of ``SENSOR_GROUPS`` to render. ``None`` renders every
            group as a collapsed section (the add wizard). A single group is
            rendered expanded (the edit hub's per-group spoke).
    """
    if include_entities is None:
        include_entities = get_include_entities(hass)
    selected = tuple(groups) if groups else SENSOR_GROUPS
    collapsed = len(selected) > 1

    defaults: dict[str, Any] = {}
    door_state_options = _get_state_select_options("door")
    lock_state_options = _get_state_select_options("lock")
    media_state_options = _get_state_select_options("media")
    window_state_options = _get_state_select_options("window")
    cover_state_options = _get_state_select_options("cover")
    appliance_state_options = _get_state_select_options("appliance")
    custom_state_options = _get_state_select_options("custom")

    builders: dict[str, Any] = {
        "windows_and_doors": lambda: _create_windows_and_doors_section_schema(
            defaults,
            include_entities["door"],
            include_entities["window"],
            include_entities["cover"],
            include_entities["lock"],
            cast("list[SelectOptionDict]", door_state_options),
            cast("list[SelectOptionDict]", window_state_options),
            cast("list[SelectOptionDict]", cover_state_options),
            cast("list[SelectOptionDict]", lock_state_options),
        ),
        "media": lambda: _create_media_section_schema(
            defaults, cast("list[SelectOptionDict]", media_state_options)
        ),
        "appliances": lambda: _create_appliances_section_schema(
            defaults,
            include_entities["appliance"],
            include_entities["button"],
            cast("list[SelectOptionDict]", appliance_state_options),
        ),
        "environmental": lambda: _create_environmental_section_schema(
            defaults,
            include_entities["temperature"],
            include_entities["humidity"],
            include_entities["pressure"],
            include_entities["air_quality"],
            include_entities["pm25"],
            include_entities["pm10"],
        ),
        "power": lambda: _create_power_section_schema(defaults),
        "wifi_clients": lambda: _create_wifi_clients_section_schema(
            defaults, include_entities["wifi_clients"]
        ),
        "custom": lambda: _create_custom_section_schema(
            defaults,
            include_entities["custom_binary"],
            include_entities["custom_numeric"],
            cast("list[SelectOptionDict]", custom_state_options),
        ),
    }
    return {
        vol.Required(group): section(builders[group](), {"collapsed": collapsed})
        for group in selected
    }


def _closed_door_hold_default(area: dict[str, Any]) -> bool:
    """The closed-door hold's form default for an area (#558).

    An area saved before the setting existed follows its Wasp in Box
    setting, as the loader does. A new area defaults it on for the
    bathroom purpose, the room most often with one way in.
    """
    if CONF_CLOSED_DOOR_HOLD in area:
        return bool(area[CONF_CLOSED_DOOR_HOLD])
    if CONF_WASP_ENABLED in area:
        return bool(area[CONF_WASP_ENABLED])
    return area.get(CONF_PURPOSE) == AreaPurpose.BATHROOM


def _create_behavior_step_schema(
    defaults: dict[str, Any] | None = None,
) -> dict[vol.Marker, Any]:
    """Create schema for wizard step 4: thresholds, decay, and wasp-in-box."""
    defaults = defaults or {}

    fields: dict[vol.Marker, Any] = {
        vol.Optional(CONF_THRESHOLD, default=DEFAULT_THRESHOLD): NumberSelector(
            NumberSelectorConfig(
                min=THRESHOLD_MIN,
                max=THRESHOLD_MAX,
                step=THRESHOLD_STEP,
                mode=NumberSelectorMode.SLIDER,
            )
        ),
        vol.Optional(
            CONF_DECAY_ENABLED, default=DEFAULT_DECAY_ENABLED
        ): BooleanSelector(),
        vol.Optional(
            CONF_EXCLUDE_FROM_ALL_AREAS, default=DEFAULT_EXCLUDE_FROM_ALL_AREAS
        ): BooleanSelector(),
        vol.Optional(
            CONF_DECAY_HALF_LIFE,
            default=seconds_to_duration(DEFAULT_DECAY_HALF_LIFE),
        ): DurationSelector(DurationSelectorConfig(enable_day=False)),
        vol.Optional(
            CONF_MIN_PRIOR_OVERRIDE,
            default=DEFAULT_MIN_PRIOR_OVERRIDE,
        ): NumberSelector(
            NumberSelectorConfig(
                min=0.0,
                max=1.0,
                step=0.01,
                mode=NumberSelectorMode.SLIDER,
                unit_of_measurement="probability",
            )
        ),
        vol.Required("wasp_in_box"): section(
            _create_wasp_in_box_section_schema(defaults),
            {"collapsed": True},
        ),
    }

    return fields


def _nest_config_for_sections(flat_config: dict[str, Any]) -> dict[str, Any]:  # noqa: C901
    """Restructure flat area config into section-nested format for suggested values.

    Args:
        flat_config: Flat area configuration dictionary

    Returns:
        Nested dictionary matching the sectioned schema structure
    """
    nested: dict[str, Any] = {}

    # Root-level fields
    if CONF_AREA_ID in flat_config:
        nested[CONF_AREA_ID] = flat_config[CONF_AREA_ID]
    if CONF_PURPOSE in flat_config:
        nested[CONF_PURPOSE] = flat_config[CONF_PURPOSE]

    # Motion section
    motion: dict[str, Any] = {}
    for key in (
        CONF_MOTION_SENSORS,
        CONF_PARTIAL_COVERAGE_SENSORS,
        CONF_WHOLE_ROOM_SENSORS,
        CONF_WEIGHT_MOTION,
        CONF_MOTION_TIMEOUT,
        CONF_MOTION_PROB_GIVEN_TRUE,
        CONF_MOTION_PROB_GIVEN_FALSE,
    ):
        if key in flat_config:
            val = flat_config[key]
            # Convert seconds to duration for DurationSelector fields
            if key in DURATION_FIELDS:
                val = seconds_to_duration(val)
            motion[key] = val
    if motion:
        nested["motion"] = motion

    # Windows and doors section
    windows_and_doors: dict[str, Any] = {}
    for key in (
        CONF_DOOR_SENSORS,
        CONF_DOOR_ACTIVE_STATE,
        CONF_WEIGHT_DOOR,
        CONF_LOCK_SENSORS,
        CONF_LOCK_ACTIVE_STATE,
        CONF_WEIGHT_LOCK,
        CONF_WINDOW_SENSORS,
        CONF_WINDOW_ACTIVE_STATE,
        CONF_WEIGHT_WINDOW,
        CONF_COVER_SENSORS,
        CONF_COVER_ACTIVE_STATES,
        CONF_WEIGHT_COVER,
    ):
        if key in flat_config:
            windows_and_doors[key] = flat_config[key]
    if windows_and_doors:
        nested["windows_and_doors"] = windows_and_doors

    # Media section
    media: dict[str, Any] = {}
    for key in (CONF_MEDIA_DEVICES, CONF_MEDIA_ACTIVE_STATES, CONF_WEIGHT_MEDIA):
        if key in flat_config:
            media[key] = flat_config[key]
    if media:
        nested["media"] = media

    # Appliances section
    appliances: dict[str, Any] = {}
    for key in (
        CONF_APPLIANCES,
        CONF_APPLIANCE_ACTIVE_STATES,
        CONF_WEIGHT_APPLIANCE,
        CONF_BUTTON_SENSORS,
        CONF_BUTTON_PULSE_DURATION,
        CONF_WEIGHT_BUTTON,
    ):
        if key in flat_config:
            val = flat_config[key]
            if key in DURATION_FIELDS:
                val = seconds_to_duration(val)
            appliances[key] = val
    if appliances:
        nested["appliances"] = appliances

    # Environmental section
    environmental: dict[str, Any] = {}
    for key in (
        CONF_ILLUMINANCE_SENSORS,
        CONF_HUMIDITY_SENSORS,
        CONF_TEMPERATURE_SENSORS,
        CONF_CO2_SENSORS,
        CONF_CO_SENSORS,
        CONF_SOUND_PRESSURE_SENSORS,
        CONF_PRESSURE_SENSORS,
        CONF_AIR_QUALITY_SENSORS,
        CONF_VOC_SENSORS,
        CONF_PM25_SENSORS,
        CONF_PM10_SENSORS,
        CONF_WEIGHT_ENVIRONMENTAL,
    ):
        if key in flat_config:
            environmental[key] = flat_config[key]
    if environmental:
        nested["environmental"] = environmental

    # Power section
    power: dict[str, Any] = {}
    for key in (CONF_POWER_SENSORS, CONF_WEIGHT_POWER):
        if key in flat_config:
            power[key] = flat_config[key]
    if power:
        nested["power"] = power

    # Wi-Fi clients section
    wifi_clients: dict[str, Any] = {}
    for key in (CONF_WIFI_CLIENTS_SENSORS, CONF_WEIGHT_WIFI_CLIENTS):
        if key in flat_config:
            wifi_clients[key] = flat_config[key]
    if wifi_clients:
        nested["wifi_clients"] = wifi_clients

    # Custom entities section (binary + numeric, unfiltered — #531)
    custom: dict[str, Any] = {}
    for key in (
        CONF_CUSTOM_BINARY_SENSORS,
        CONF_CUSTOM_BINARY_ACTIVE_STATES,
        CONF_WEIGHT_CUSTOM_BINARY,
        CONF_CUSTOM_NUMERIC_SENSORS,
        CONF_CUSTOM_NUMERIC_ACTIVE_MIN,
        CONF_CUSTOM_NUMERIC_ACTIVE_MAX,
        CONF_WEIGHT_CUSTOM_NUMERIC,
    ):
        if key in flat_config:
            custom[key] = flat_config[key]
    if custom:
        nested["custom"] = custom

    # Wasp in box section
    wasp: dict[str, Any] = {}
    for key in (CONF_CLOSED_DOOR_HOLD, CONF_WASP_MAX_DURATION):
        if key in flat_config:
            val = flat_config[key]
            if key in DURATION_FIELDS:
                val = seconds_to_duration(val)
            wasp[key] = val
    if wasp:
        nested["wasp_in_box"] = wasp

    # Parameters section
    parameters: dict[str, Any] = {}
    for key in (
        CONF_THRESHOLD,
        CONF_DECAY_ENABLED,
        CONF_DECAY_HALF_LIFE,
        CONF_MIN_PRIOR_OVERRIDE,
    ):
        if key in flat_config:
            val = flat_config[key]
            if key in DURATION_FIELDS:
                val = seconds_to_duration(val)
            parameters[key] = val
    if parameters:
        nested["parameters"] = parameters

    return nested


def _draft_to_suggested(draft: dict[str, Any], keys: set[str]) -> dict[str, Any]:
    """Extract suggested values from draft, converting duration fields.

    Args:
        draft: Flat area configuration draft
        keys: Set of field keys to extract

    Returns:
        Dictionary of suggested values with durations converted for display
    """
    suggested: dict[str, Any] = {}
    for key in keys:
        if key in draft:
            val = draft[key]
            if key in DURATION_FIELDS:
                val = seconds_to_duration(val)
            suggested[key] = val
    return suggested


def _resolve_area_id_to_name(hass: HomeAssistant, area_id: str) -> str:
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


def _find_area_by_sanitized_id(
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


def _build_area_description_placeholders(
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
                return _resolve_area_id_to_name(hass, some_area_id)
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
        decay = f"on ({_format_seconds(half_life)})"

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
        "motion_timeout": _format_seconds(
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
        "wasp": "on" if _closed_door_hold_default(area_config) else "off",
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


def _handle_step_error(err: Exception) -> str:
    """Handle step errors and convert to user-friendly error message.

    Args:
        err: Exception that occurred during step processing

    Returns:
        Error message string for display to user
    """
    if isinstance(err, HomeAssistantError):
        _LOGGER.error("Validation error: %s", err)
        return str(err)
    if isinstance(err, vol.Invalid):
        _LOGGER.error("Validation error: %s", err)
        return str(err)
    # ValueError, KeyError, TypeError
    _LOGGER.error("Unexpected error: %s", err)
    return "unknown"


def _create_area_selector_schema(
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
                area_name = _resolve_area_id_to_name(hass, area_id)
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


def create_global_settings_schema(defaults: Mapping[str, Any]) -> vol.Schema:
    """Create schema for global settings."""
    return vol.Schema(
        {
            vol.Required(
                CONF_SLEEP_START,
                default=defaults.get(CONF_SLEEP_START, DEFAULT_SLEEP_START),
            ): TimeSelector(),
            vol.Required(
                CONF_SLEEP_END,
                default=defaults.get(CONF_SLEEP_END, DEFAULT_SLEEP_END),
            ): TimeSelector(),
            vol.Required(
                CONF_HEALTH_ENABLED,
                default=defaults.get(CONF_HEALTH_ENABLED, DEFAULT_HEALTH_ENABLED),
            ): BooleanSelector(),
            vol.Required(
                CONF_SENSOR_PRECISION,
                default=defaults.get(CONF_SENSOR_PRECISION, DEFAULT_SENSOR_PRECISION),
            ): vol.All(
                NumberSelector(
                    NumberSelectorConfig(
                        min=0,
                        max=2,
                        step=1,
                        mode=NumberSelectorMode.BOX,
                    )
                ),
                vol.Coerce(int),
            ),
            # The current value is only suggested, not a default: a default
            # would refill the field whenever the user clears it.
            vol.Optional(
                CONF_AWAY_MODE_ENTITY,
                description={"suggested_value": defaults.get(CONF_AWAY_MODE_ENTITY)},
            ): EntitySelector(
                EntitySelectorConfig(domain=list(AWAY_MODE_ENTITY_DOMAINS))
            ),
        }
    )


if TYPE_CHECKING:
    from collections.abc import Callable

    class _FlowBase:
        """What the mixin below uses from Home Assistant's flow classes.

        The mixin is only ever combined with the config flow, the options flow
        or the subentry flow, which provide these. They are declared here, for
        the type checker only. The three flows have different result types, so
        the results are ``Any`` and the arguments aren't checked inside the
        mixin; Home Assistant's own signatures apply at run time. At run time
        this base is ``object``.
        """

        hass: HomeAssistant
        add_suggested_values_to_schema: Callable[..., vol.Schema]
        async_show_form: Callable[..., Any]
        async_show_menu: Callable[..., Any]

else:
    _FlowBase = object


@callback
def async_write_area_rows(
    hass: HomeAssistant, entry: ConfigEntry, areas: list[dict[str, Any]]
) -> None:
    """Write each changed area's data back to its own subentry."""
    by_area_id = {
        data.get(CONF_AREA_ID): data for data in areas if data.get(CONF_AREA_ID)
    }
    for subentry_id, existing in iter_area_subentries(entry):
        new_data = by_area_id.get(existing.get(CONF_AREA_ID))
        if new_data is None or new_data == existing:
            continue
        _ = hass.config_entries.async_update_subentry(
            entry, entry.subentries[subentry_id], data=new_data
        )


class BaseOccupancyFlow(_FlowBase):
    """Base class for config and options flow.

    This class provides shared validation logic used by both the config flow
    and options flow. It ensures consistent validation across both flows.
    """

    if TYPE_CHECKING:

        async def async_step_area_action(
            self, user_input: dict[str, Any] | None = None
        ) -> Any:
            """The hub menu, defined by the flows that use this mixin."""

    def _validate_duplicate_area_id(
        self,
        flattened_input: dict[str, Any],
        areas: list[dict[str, Any]],
        area_id_being_edited: str | None = None,
        hass: HomeAssistant | None = None,
    ) -> dict[str, str]:
        """Validate that area ID is not a duplicate.

        Args:
            flattened_input: The flattened input configuration
            areas: List of existing area configurations
            area_id_being_edited: Optional area ID being edited (to exclude from duplicate check)
            hass: Home Assistant instance (for resolving area names in error messages)

        Returns:
            Dictionary mapping field keys to error translation keys
        """
        errors: dict[str, str] = {}
        area_id = flattened_input.get(CONF_AREA_ID, "")
        if area_id:
            for area in areas:
                existing_area_id = area.get(CONF_AREA_ID)
                if existing_area_id == area_id and (
                    not area_id_being_edited or existing_area_id != area_id_being_edited
                ):
                    errors[CONF_AREA_ID] = "area_already_configured"
                    break
        return errors

    def _validate_config(
        self, data: dict[str, Any], hass: HomeAssistant | None = None
    ) -> dict[str, str]:
        """Validate a flat area configuration and return per-field errors.

        Every hass-free rule lives in ``config_helpers.validate_area_config``
        so other writers (entities, services) validate identically. This
        wrapper adds the one check that needs the registry: the selected
        Home Assistant area must exist.

        Args:
            data: Flat (un-sectioned) area configuration
            hass: Home Assistant instance (for validating the area id)

        Returns:
            Mapping of field key (or ``"base"``) to ``strings.json`` error key.
            Empty when validation passed.
        """
        errors = validate_area_config(data)
        area_id = data.get(CONF_AREA_ID, "")
        if area_id and hass and CONF_AREA_ID not in errors:
            try:
                _resolve_area_id_to_name(hass, area_id)
            except ValueError:
                errors[CONF_AREA_ID] = "area_not_found"
        return errors

    def _prepare_area_action_edit(self) -> None:
        """Prepare state for editing an area."""
        self._area_to_remove = None

    def _prepare_area_action_remove(self) -> None:
        """Prepare state for removing an area."""
        area_id = self._area_being_edited
        self._area_to_remove = area_id
        self._area_being_edited = None

    def _prepare_area_action_cancel(self) -> None:
        """Prepare state for cancelling area action."""
        self._area_to_remove = None
        self._area_being_edited = None

    # ── Multi-step area config wizard ────────────────────────────────

    def _get_wizard_areas(self) -> list[dict[str, Any]]:
        """Get the list of areas for duplicate checking. Overridden by subclasses."""
        raise NotImplementedError

    async def _on_area_config_complete(
        self, config: dict[str, Any]
    ) -> ConfigFlowResult:
        """Handle completion of the area config wizard. Overridden by subclasses."""
        raise NotImplementedError

    def _build_adjacent_area_options(self) -> list[SelectOptionDict]:
        """Build the multi-select options for the adjacency field.

        Returns options for every area configured in this entry except the
        one currently being edited (you can't be adjacent to yourself).
        Labels resolve to the HA area registry name when possible, falling
        back to the raw area_id.
        """
        options: list[SelectOptionDict] = []
        seen: set[str] = set()
        editing_area_id = self._area_being_edited
        for area in self._get_wizard_areas():
            other_area_id = area.get(CONF_AREA_ID)
            # Defensive: malformed persisted data could leave a non-string
            # value here. Comparison still works but downstream
            # ``_resolve_area_id_to_name`` and ``SelectOptionDict`` both
            # expect str — skip rather than crash later.
            if not isinstance(other_area_id, str) or not other_area_id:
                continue
            if other_area_id == editing_area_id or other_area_id in seen:
                continue
            seen.add(other_area_id)
            label = other_area_id
            if self.hass:
                with contextlib.suppress(ValueError):
                    label = _resolve_area_id_to_name(self.hass, other_area_id)
            options.append(SelectOptionDict(value=other_area_id, label=label))
        options.sort(key=lambda opt: opt["label"].lower())
        return options

    def _init_area_wizard(self) -> None:
        """Initialize the area config wizard draft (full linear wizard mode)."""
        self._area_edit_section = None
        self._sensor_group_being_edited = None
        if self._area_being_edited:
            areas = self._get_wizard_areas()
            area = find_area_by_id(areas, self._area_being_edited)
            self._area_config_draft = area.copy() if area else {}
        else:
            self._area_config_draft = {}

    def _get_wizard_placeholders(self) -> dict[str, str]:
        """Get description placeholders showing the area being configured."""
        area_id = self._area_config_draft.get(CONF_AREA_ID, "")
        area_name = "New Area"
        if area_id:
            with contextlib.suppress(ValueError):
                area_name = _resolve_area_id_to_name(self.hass, area_id)
        return {"area_name": area_name}

    # ── Persisting an area ───────────────────────────────────────────

    def _persist_area_subentry(
        self,
        entry: ConfigEntry,
        config: dict[str, Any],
        area_id_being_edited: str | None,
        *,
        create_missing: bool = True,
    ) -> None:
        """Create or update the area's subentry and mirror adjacency.

        Adjacency is mutual but edited per area, so saving one area rewrites
        its neighbours' rows too. The mirror runs over the flat list of every
        area's data -- the same pure transform the list format used -- and
        each changed row is written back to its own subentry.
        """
        areas = [data for _, data in iter_area_subentries(entry)]
        updated = update_area_in_list(areas, config, area_id_being_edited)
        async_write_area_rows(self.hass, entry, updated)
        target_area_id = config.get(CONF_AREA_ID)
        by_area_id = {data.get(CONF_AREA_ID): data for data in updated}

        if (
            create_missing
            and target_area_id
            and find_area_subentry_id(entry, target_area_id) is None
        ):
            self.hass.config_entries.async_add_subentry(
                entry,
                ConfigSubentry(
                    data=MappingProxyType(by_area_id[target_area_id]),
                    subentry_type=SUBENTRY_TYPE_AREA,
                    title=self._area_title(target_area_id),
                    unique_id=str(target_area_id),
                ),
            )

    def _area_title(self, area_id: str) -> str:
        """Human-readable subentry title for an area id."""
        if self.hass:
            with contextlib.suppress(ValueError):
                return _resolve_area_id_to_name(self.hass, area_id)
        return str(area_id)

    def _reset_wizard_state(self) -> None:
        """Clear the per-edit wizard state after a save."""
        self._area_being_edited = None
        self._area_config_draft = {}
        self._area_edit_section = None
        self._sensor_group_being_edited = None

    # ── Live preview (options flow only) ─────────────────────────────

    def _preview_component(self) -> str | None:
        """Name of the frontend preview to show next to sensor/behaviour forms.

        ``None`` disables the preview. The options flow overrides this: a
        preview needs a loaded area to read live evidence from, which the
        initial config flow does not have yet.
        """
        return None

    def _publish_preview_context(self) -> None:
        """Expose the draft to the preview websocket handler (options flow)."""

    # ── Hub-and-spoke editing of an existing area ────────────────────
    #
    # The linear wizard is the right shape for *adding* an area. For
    # *editing* one, each wizard page is reachable directly from the
    # ``area_action`` menu as a spoke that saves on submit. The wizard step
    # handlers stay shared; ``_area_edit_section`` tells them to finish
    # instead of advancing.

    @property
    def _editing_single_section(self) -> bool:
        return self._area_edit_section is not None

    async def _start_section_edit(self, section: str) -> ConfigFlowResult:
        """Open one wizard page as a standalone edit form."""
        self._prepare_area_action_edit()
        self._init_area_wizard()
        self._area_edit_section = section
        if section == "basics":
            return await self.async_step_area_basics()
        if section == "motion":
            return await self.async_step_area_motion()
        if section == "sensors":
            return await self.async_step_area_sensors()
        return await self.async_step_area_behavior()

    async def _complete_section_edit(
        self, updates: dict[str, Any]
    ) -> tuple[dict[str, str], ConfigFlowResult | None]:
        """Merge a single-section edit into the draft, validate, and save.

        Returns ``(errors, result)``: on validation failure ``errors`` is
        non-empty and ``result`` is ``None`` so the caller can re-render its
        form; on success ``result`` is the completed flow result.
        """
        candidate = {**self._area_config_draft, **updates}
        apply_purpose_based_decay_default(candidate, candidate.get(CONF_PURPOSE))
        errors = self._validate_config(candidate, self.hass)
        if errors:
            return errors, None
        self._area_config_draft = candidate
        return {}, await self._on_area_config_complete(candidate)

    async def async_step_edit_basics(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: edit purpose and adjacency only."""
        return await self._start_section_edit("basics")

    async def async_step_edit_motion(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: edit motion sensors only."""
        return await self._start_section_edit("motion")

    async def async_step_edit_behavior(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: edit threshold, decay and wasp-in-box only."""
        return await self._start_section_edit("behavior")

    async def async_step_edit_sensors(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke hub: pick which additional-sensor group to edit."""
        self._prepare_area_action_edit()
        return await self.async_step_area_sensors_menu()

    async def async_step_area_sensors_menu(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Menu of additional-sensor groups for the area being edited."""
        area_id = self._area_being_edited
        area_config = find_area_by_id(self._get_wizard_areas(), area_id or "")
        if not area_id or area_config is None:
            return await self.async_step_area_action()
        return self.async_show_menu(
            step_id="area_sensors_menu",
            menu_options=[f"edit_sensors_{group}" for group in SENSOR_GROUPS]
            + ["cancel_sensors_menu"],
            description_placeholders=_build_area_description_placeholders(
                area_config, area_id, self.hass
            ),
        )

    async def _start_sensor_group_edit(self, group: str) -> ConfigFlowResult:
        """Open one additional-sensor group as a standalone edit form."""
        self._prepare_area_action_edit()
        self._init_area_wizard()
        self._area_edit_section = "sensors"
        self._sensor_group_being_edited = group
        return await self.async_step_area_sensors()

    async def async_step_edit_sensors_windows_and_doors(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: doors, windows, locks and covers."""
        return await self._start_sensor_group_edit("windows_and_doors")

    async def async_step_edit_sensors_media(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: media players."""
        return await self._start_sensor_group_edit("media")

    async def async_step_edit_sensors_appliances(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: appliances."""
        return await self._start_sensor_group_edit("appliances")

    async def async_step_edit_sensors_environmental(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: environmental sensors."""
        return await self._start_sensor_group_edit("environmental")

    async def async_step_edit_sensors_power(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: power sensors."""
        return await self._start_sensor_group_edit("power")

    async def async_step_edit_sensors_wifi_clients(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: Wi-Fi client-count sensors."""
        return await self._start_sensor_group_edit("wifi_clients")

    async def async_step_edit_sensors_custom(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Spoke: custom sensor rows."""
        return await self._start_sensor_group_edit("custom")

    async def async_step_cancel_sensors_menu(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Back from the sensor-group menu to the area menu."""
        return await self.async_step_area_action()

    async def async_step_area_basics(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Wizard step 1: Area selection and purpose."""
        errors: dict[str, str] = {}

        if user_input is not None:
            # Read-only area selector doesn't submit a value when editing,
            # so fill it in from the draft
            if self._area_being_edited and CONF_AREA_ID not in user_input:
                user_input[CONF_AREA_ID] = self._area_config_draft.get(
                    CONF_AREA_ID, self._area_being_edited
                )
            area_id = user_input.get(CONF_AREA_ID, "")
            if not area_id:
                errors[CONF_AREA_ID] = "area_required"
            elif self.hass:
                try:
                    _resolve_area_id_to_name(self.hass, area_id)
                except ValueError:
                    errors[CONF_AREA_ID] = "area_not_found"

            if not errors:
                areas = self._get_wizard_areas()
                errors.update(
                    self._validate_duplicate_area_id(
                        user_input, areas, self._area_being_edited, self.hass
                    )
                )

            if not errors:
                if self._editing_single_section:
                    errors, result = await self._complete_section_edit(user_input)
                    if result is not None:
                        return result
                else:
                    self._area_config_draft.update(user_input)
                    return await self.async_step_area_motion()

        adjacent_options = self._build_adjacent_area_options()
        schema_dict = _create_basics_step_schema(
            is_editing=self._area_being_edited is not None,
            adjacent_options=adjacent_options,
            current=self._area_config_draft if self._area_being_edited else None,
        )
        base_schema = vol.Schema(schema_dict)

        # Apply suggested values from draft or user_input (for error re-display)
        suggested = (
            user_input
            if user_input is not None
            else _draft_to_suggested(
                self._area_config_draft,
                {CONF_AREA_ID, CONF_PURPOSE, CONF_ADJACENT_AREAS},
            )
        )
        if suggested:
            data_schema = self.add_suggested_values_to_schema(base_schema, suggested)
        else:
            data_schema = base_schema

        # Build description placeholders
        if self._area_being_edited and self._area_config_draft.get(CONF_AREA_ID):
            area_name = self._area_config_draft.get(CONF_AREA_ID, "")
            with contextlib.suppress(ValueError):
                area_name = _resolve_area_id_to_name(
                    self.hass, self._area_config_draft[CONF_AREA_ID]
                )
            placeholders = {"mode": "Editing", "area_name": area_name}
        else:
            placeholders = {"mode": "Adding", "area_name": "New Area"}

        return self.async_show_form(
            step_id="area_basics",
            data_schema=data_schema,
            errors=errors,
            description_placeholders=placeholders,
            last_step=self._editing_single_section,
        )

    async def async_step_area_motion(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Wizard step 2: Motion sensor configuration."""
        errors: dict[str, str] = {}

        if user_input is not None:
            flattened = flatten_sectioned_input(user_input)

            if not flattened.get(CONF_MOTION_SENSORS):
                errors["base"] = "motion_required"

            prob_true = flattened.get(
                CONF_MOTION_PROB_GIVEN_TRUE, DEFAULT_MOTION_PROB_GIVEN_TRUE
            )
            prob_false = flattened.get(
                CONF_MOTION_PROB_GIVEN_FALSE, DEFAULT_MOTION_PROB_GIVEN_FALSE
            )
            if prob_true <= prob_false:
                errors["base"] = "prob_true_must_exceed_false"

            if (coverage := coverage_error(flattened)) == "coverage_not_motion":
                # On the list that is wrong: at the top it reads as if the
                # motion sensors were refused (#1057).
                motion = set(flattened.get(CONF_MOTION_SENSORS) or [])
                for key in (CONF_PARTIAL_COVERAGE_SENSORS, CONF_WHOLE_ROOM_SENSORS):
                    if set(flattened.get(key) or []) - motion:
                        errors[key] = coverage
            elif coverage:
                errors["base"] = coverage

            if not errors:
                if self._editing_single_section:
                    errors, result = await self._complete_section_edit(flattened)
                    if result is not None:
                        return result
                else:
                    self._area_config_draft.update(flattened)
                    return await self.async_step_area_sensors()

        schema_dict = _create_motion_step_schema(
            self.hass, _include_with_chosen(self.hass, self._area_config_draft)
        )
        base_schema = vol.Schema(schema_dict)

        # Suggested values
        motion_keys = {
            CONF_MOTION_SENSORS,
            CONF_PARTIAL_COVERAGE_SENSORS,
            CONF_WHOLE_ROOM_SENSORS,
            CONF_WEIGHT_MOTION,
            CONF_MOTION_TIMEOUT,
            CONF_MOTION_PROB_GIVEN_TRUE,
            CONF_MOTION_PROB_GIVEN_FALSE,
        }
        if user_input is not None:
            data_schema = self.add_suggested_values_to_schema(base_schema, user_input)
        else:
            suggested = _draft_to_suggested(self._area_config_draft, motion_keys)
            if suggested:
                data_schema = self.add_suggested_values_to_schema(
                    base_schema, suggested
                )
            else:
                data_schema = base_schema

        self._publish_preview_context()
        return self.async_show_form(
            step_id="area_motion",
            data_schema=data_schema,
            errors=errors,
            description_placeholders=self._get_wizard_placeholders(),
            preview=self._preview_component(),
            last_step=self._editing_single_section,
        )

    async def async_step_area_sensors(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Wizard step 3: Additional sensor configuration (sections)."""
        errors: dict[str, str] = {}

        if user_input is not None:
            flattened = flatten_sectioned_input(user_input)

            # Validate here, while the fields are on screen: a sensor-state
            # error raised on a later step has no field to show against.
            errors.update(
                validate_sensor_states({**self._area_config_draft, **flattened})
            )

            if not errors:
                if self._editing_single_section:
                    errors, result = await self._complete_section_edit(flattened)
                    if result is not None:
                        return result
                else:
                    self._area_config_draft.update(flattened)
                    return await self.async_step_area_behavior()

        groups: tuple[str, ...] = (
            (self._sensor_group_being_edited,)
            if self._sensor_group_being_edited
            else SENSOR_GROUPS
        )
        schema_dict = _create_sensors_step_schema(
            self.hass,
            _include_with_chosen(self.hass, self._area_config_draft),
            groups,
        )
        base_schema = vol.Schema(schema_dict)

        # For edit mode with sections, need nested suggested values
        if user_input is not None:
            data_schema = self.add_suggested_values_to_schema(base_schema, user_input)
        elif self._area_config_draft:
            nested = _nest_config_for_sections(self._area_config_draft)
            suggested = {k: v for k, v in nested.items() if k in groups}
            if suggested:
                data_schema = self.add_suggested_values_to_schema(
                    base_schema, suggested
                )
            else:
                data_schema = base_schema
        else:
            data_schema = base_schema

        self._publish_preview_context()
        return self.async_show_form(
            step_id="area_sensors",
            data_schema=data_schema,
            errors=errors,
            description_placeholders=self._get_wizard_placeholders(),
            preview=self._preview_component(),
            last_step=self._editing_single_section,
        )

    async def async_step_area_behavior(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Wizard step 4: Behavior parameters (threshold, decay, wasp)."""
        errors: dict[str, str] = {}

        if user_input is not None:
            flattened = flatten_sectioned_input(user_input)

            # Validate on a copy to avoid corrupting the draft on failure
            candidate = {**self._area_config_draft, **flattened}

            # Auto-set decay half-life based on purpose
            selected_purpose = candidate.get(CONF_PURPOSE)
            apply_purpose_based_decay_default(candidate, selected_purpose)

            # Run full validation on the complete candidate
            validation_errors = self._validate_config(candidate, self.hass)

            if not validation_errors:
                self._area_config_draft.update(candidate)
                return await self._on_area_config_complete(self._area_config_draft)

            errors.update(validation_errors)

        schema_dict = _create_behavior_step_schema(self._area_config_draft)
        base_schema = vol.Schema(schema_dict)

        # Suggested values - top-level behavior + nested wasp section
        behavior_keys = {
            CONF_THRESHOLD,
            CONF_DECAY_ENABLED,
            CONF_DECAY_HALF_LIFE,
            CONF_MIN_PRIOR_OVERRIDE,
            CONF_EXCLUDE_FROM_ALL_AREAS,
        }
        if user_input is not None:
            data_schema = self.add_suggested_values_to_schema(base_schema, user_input)
        elif self._area_config_draft:
            suggested = _draft_to_suggested(self._area_config_draft, behavior_keys)
            # Build nested wasp section suggested values
            nested = _nest_config_for_sections(self._area_config_draft)
            if "wasp_in_box" in nested:
                suggested["wasp_in_box"] = nested["wasp_in_box"]
            if suggested:
                data_schema = self.add_suggested_values_to_schema(
                    base_schema, suggested
                )
            else:
                data_schema = base_schema
        else:
            data_schema = base_schema

        self._publish_preview_context()
        return self.async_show_form(
            step_id="area_behavior",
            data_schema=data_schema,
            errors=errors,
            description_placeholders=self._get_wizard_placeholders(),
            preview=self._preview_component(),
            last_step=True,
        )


class AreaSubentryFlowHandler(ConfigSubentryFlow, BaseOccupancyFlow):
    """Add or reconfigure one area as a config subentry.

    This is the native path: Home Assistant renders every area on the
    integration page with its own "Add", "Reconfigure" and "Delete", so the
    integration no longer hand-rolls an area list. The wizard and the
    hub-and-spoke edit steps are the same ones the options flow uses -- only
    where the result is written differs.
    """

    def __init__(self) -> None:
        """Initialize the subentry flow."""
        super().__init__()
        self._area_being_edited: str | None = None
        self._area_to_remove: str | None = None
        self._area_config_draft: dict[str, Any] = {}
        self._area_edit_section: str | None = None
        self._sensor_group_being_edited: str | None = None

    @staticmethod
    async def async_setup_preview(hass: HomeAssistant) -> None:
        """Register the preview websocket command on first use.

        Home Assistant calls this once per flow *class* that shows a form
        with a preview, so the subentry flow needs its own copy: without it
        the forms below advertise a preview the frontend then cannot
        subscribe to, and the preview panel reads "Unknown command" unless
        the options flow happened to register it earlier in the same run.
        """
        await preview.async_setup_preview(hass)

    def _get_wizard_areas(self) -> list[dict[str, Any]]:
        """Every configured area, for duplicate and adjacency checks."""
        return [data for _, data in iter_area_subentries(self._get_entry())]

    # The subentry flow ends with a subentry result, the other flows with a
    # config flow result, and the shared base method is typed for the latter.
    async def _on_area_config_complete(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, config: dict[str, Any]
    ) -> SubentryFlowResult:
        """Write the area, mirroring adjacency onto its neighbours."""
        entry = self._get_entry()
        editing = self._area_being_edited
        section = self._area_edit_section
        sensor_group = self._sensor_group_being_edited
        # Neighbours are written here; this area's own row is written by the
        # create/update call below, which is what ends the flow.
        self._persist_area_subentry(entry, config, editing, create_missing=False)
        area_id = str(config.get(CONF_AREA_ID) or "")
        title = self._area_title(area_id)
        self._reset_wizard_state()

        if editing and section is not None:
            # A single-page spoke: save now, then go back to the menu so the
            # user can edit another page without the dialog closing. Saving
            # here means closing the dialog later (e.g. Android Back) loses
            # nothing.
            _ = self.hass.config_entries.async_update_subentry(
                entry, self._get_reconfigure_subentry(), data=config, title=title
            )
            if sensor_group is not None:
                self._area_being_edited = editing
                return cast(
                    "SubentryFlowResult",
                    cast("object", await self.async_step_area_sensors_menu()),
                )
            return await self.async_step_area_action()

        if editing:
            return self.async_update_and_abort(
                entry,
                self._get_reconfigure_subentry(),
                data=config,
                title=title,
            )
        return self.async_create_entry(title=title, data=config, unique_id=area_id)

    def _preview_component(self) -> str | None:
        """Show the live estimate on this flow's forms too.

        Reconfiguring an existing area is the main edit path now, so it gets
        the same preview the options flow has. A brand-new area has nothing
        loaded to preview, and the handler reports that itself.
        """
        return preview.PREVIEW_COMPONENT

    def _publish_preview_context(self) -> None:
        """Hand the draft to the preview handler under this flow's id."""
        flow_id = getattr(self, "flow_id", None)
        if not flow_id or not self.hass:
            return
        preview.register_preview_context(
            self.hass,
            flow_id,
            self._get_entry().entry_id,
            self._area_config_draft.get(CONF_AREA_ID) or self._area_being_edited,
            self._area_config_draft,
        )

    @callback
    def async_remove(self) -> None:
        """Drop the preview context when the flow ends."""
        flow_id = getattr(self, "flow_id", None)
        if flow_id and self.hass:
            preview.unregister_preview_context(self.hass, flow_id)

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add an area: the full linear wizard."""
        self._area_being_edited = None
        self._init_area_wizard()
        # The shared wizard steps are typed with the config flow's result,
        # but under this flow they return its own.
        return cast(
            "SubentryFlowResult", cast("object", await self.async_step_area_basics())
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure an area: the hub menu of per-page spokes."""
        return await self.async_step_area_action()

    async def async_step_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """The hub menu itself.

        A menu's ``step_id`` must have a matching step handler, because the
        flow manager re-enters it when the user picks an option, so this is a
        real step rather than something ``async_step_reconfigure`` renders
        inline.
        """
        subentry = self._get_reconfigure_subentry()
        area_data = dict(subentry.data)
        area_id = area_data.get(CONF_AREA_ID)
        if not area_id:
            return self.async_abort(reason="area_required")

        self._area_being_edited = str(area_id)
        return self.async_show_menu(
            step_id="area_action",
            menu_options=[*AREA_EDIT_SPOKES, "edit_area", "finish_reconfigure"],
            description_placeholders=_build_area_description_placeholders(
                area_data, str(area_id), self.hass
            ),
        )

    async def async_step_finish_reconfigure(
        self, _user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Close the hub. Each spoke has already saved its own page."""
        return self.async_abort(reason="reconfigure_successful")

    async def async_step_edit_area(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Walk every wizard page in order."""
        self._prepare_area_action_edit()
        self._init_area_wizard()
        return cast(
            "SubentryFlowResult", cast("object", await self.async_step_area_basics())
        )


class AreaOccupancyConfigFlow(ConfigFlow, BaseOccupancyFlow, domain=DOMAIN):
    """Handle a config flow for Area Occupancy Detection.

    This class handles the initial configuration flow when the integration is first set up.
    It provides a multi-step configuration process with comprehensive validation.
    """

    VERSION = CONF_VERSION

    def __init__(self) -> None:
        """Initialize config flow.

        Sets up the initial empty data dictionary that will store configuration
        as it is built through the flow.
        """
        self._data: dict[str, Any] = {}
        self._areas: list[
            dict[str, Any]
        ] = []  # Store areas being configured during initial setup
        self._area_being_edited: str | None = None  # Store area ID (not name)
        self._area_to_remove: str | None = None  # Store area ID (not name)
        self._area_config_draft: dict[str, Any] = {}
        self._area_edit_section: str | None = None
        self._sensor_group_being_edited: str | None = None

    def _get_wizard_areas(self) -> list[dict[str, Any]]:
        """Get areas list for duplicate checking."""
        return self._areas

    async def _on_area_config_complete(
        self, config: dict[str, Any]
    ) -> ConfigFlowResult:
        """Handle wizard completion: update areas list and return to menu."""
        self._areas = update_area_in_list(self._areas, config, self._area_being_edited)
        self._area_being_edited = None
        self._area_config_draft = {}
        self._area_edit_section = None
        self._sensor_group_being_edited = None
        return await self.async_step_user()

    @classmethod
    @callback
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Areas are configured as subentries of the single entry."""
        return {SUBENTRY_TYPE_AREA: AreaSubentryFlowHandler}

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step - show area selection form or auto-start first area."""
        # Check if a config entry already exists (e.g., user clicked "Add device" button)
        # In single-instance architecture, only one config entry should exist;
        # areas are added as subentries with the entry's "Add an area" button.
        existing_entries = [
            entry
            for entry in self.hass.config_entries.async_entries(DOMAIN)
            if entry.source != "ignore"
        ]
        if existing_entries and user_input is None:
            # Config entry already exists - point to "Add an area" (#582)
            return self.async_abort(reason="already_configured")

        # If no areas exist yet, automatically start configuring the first area
        # This provides a smoother user experience - users don't need to click "Add New Area" first
        if not self._areas and user_input is None:
            self._area_being_edited = None
            return await self.async_step_area_config()

        # Hybrid approach: Static menu for main actions if areas exist
        # "Finish Setup" maps to async_step_finish_setup
        menu_options = [CONF_ACTION_ADD_AREA]
        if self._areas:
            menu_options.append("manage_areas")
            menu_options.append("finish_setup")

        return self.async_show_menu(
            step_id="user",
            menu_options=menu_options,
        )

    async def async_step_manage_areas(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show list of areas to manage during initial setup."""
        errors: dict[str, str] = {}

        if user_input is not None:
            selected_option = user_input.get("selected_option", "")
            if selected_option.startswith(CONF_OPTION_PREFIX_AREA):
                # User selected an area - extract area ID and go to action step
                sanitized_id = selected_option.replace(CONF_OPTION_PREFIX_AREA, "", 1)
                # Find the actual area by matching sanitized IDs
                area = _find_area_by_sanitized_id(self._areas, sanitized_id)
                if area:
                    self._area_being_edited = area.get(CONF_AREA_ID)
                    return await self.async_step_area_action()
                # If we couldn't find the area, show error
                errors["base"] = "Selected area could not be found"

        return self.async_show_form(
            step_id="manage_areas",
            data_schema=_create_area_selector_schema(self._areas, hass=self.hass),
            errors=errors,
        )

    async def async_step_add_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Add a new area."""
        self._area_being_edited = None
        return await self.async_step_area_config(user_input)

    async def async_step_finish_setup(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Finish setup and create the config entry."""
        errors: dict[str, str] = {}

        if not self._areas:
            errors["base"] = (
                "At least one area must be configured before finishing setup"
            )
            return await self.async_step_user()

        try:
            # Validate all areas before creating entry
            for area in self._areas:
                area_errors = self._validate_config(area, self.hass)
                if area_errors:
                    # Surface the first error found
                    errors.update(area_errors)
                    return await self.async_step_user()

            # Store in new multi-area format
            # Use a fixed title for the integration entry
            await self.async_set_unique_id(DOMAIN)
            try:
                self._abort_if_unique_id_configured()
            except AbortFlow as err:
                if err.reason == "already_configured":
                    # Guide user to use Options Flow instead
                    raise AbortFlow(
                        "already_configured",
                        description_placeholders={
                            "title": "Area Occupancy Detection",
                            "hint": "To add more areas, please use the Options Flow from Settings > Devices & Services > Area Occupancy Detection > Configure.",
                        },
                    ) from err
                raise

            # Each area becomes a config subentry so the integration page
            # lists them natively with their own reconfigure and delete.
            return self.async_create_entry(
                title="Area Occupancy Detection",
                data={},
                subentries=[
                    ConfigSubentryData(
                        data=area,
                        subentry_type=SUBENTRY_TYPE_AREA,
                        title=self._area_title(area.get(CONF_AREA_ID, "")),
                        unique_id=str(area.get(CONF_AREA_ID)),
                    )
                    for area in self._areas
                ],
            )
        except AbortFlow:
            raise
        except HomeAssistantError as err:
            _LOGGER.error("Validation error: %s", err)
            errors["base"] = str(err)
        except vol.Invalid as err:
            _LOGGER.error("Validation error: %s", err)
            errors["base"] = str(err)
        except Exception:
            _LOGGER.exception("Unexpected error creating entry")
            errors["base"] = "unknown"

        return await self.async_step_user()

    async def async_step_area_config(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initialize the area config wizard."""
        self._init_area_wizard()
        return await self.async_step_area_basics()

    async def async_step_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle action selection for a specific area via menu."""
        area_id = self._area_being_edited
        if not area_id:
            return await self.async_step_user()

        area_config = find_area_by_id(self._areas, area_id)
        if not area_config:
            return await self.async_step_user()

        description_placeholders = _build_area_description_placeholders(
            area_config, area_id, self.hass
        )

        return self.async_show_menu(
            step_id="area_action",
            menu_options=[
                *AREA_EDIT_SPOKES,
                "edit_area",
                "remove_area_confirm",
                "cancel_area_action",
            ],
            description_placeholders=description_placeholders,
        )

    async def async_step_edit_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Edit the selected area."""
        self._prepare_area_action_edit()
        return await self.async_step_area_config()

    async def async_step_remove_area_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initiate area removal."""
        self._prepare_area_action_remove()
        return await self.async_step_remove_area()

    async def async_step_cancel_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel area action and return to main menu."""
        self._prepare_area_action_cancel()
        return await self.async_step_user()

    async def async_step_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm removal of an area during initial setup via menu."""
        area_id = self._area_to_remove
        if not area_id:
            return await self.async_step_user()

        return self.async_show_menu(
            step_id="remove_area",
            menu_options=["confirm_remove_area", "cancel_remove_area"],
        )

    async def async_step_confirm_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Execute area removal."""
        area_id = self._area_to_remove
        if not area_id:
            return await self.async_step_user()

        updated_areas = remove_area_from_list(self._areas, area_id)
        if not updated_areas:
            return self.async_abort(reason="cannot_remove_last_area")

        self._areas = updated_areas
        self._area_to_remove = None
        return await self.async_step_user()

    async def async_step_cancel_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel area removal."""
        self._area_to_remove = None
        return await self.async_step_user()

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: ConfigEntry,
    ) -> AreaOccupancyOptionsFlow:
        """Get the options flow."""
        return AreaOccupancyOptionsFlow()


class AreaOccupancyOptionsFlow(OptionsFlow, BaseOccupancyFlow):
    """Handle options flow for global settings, area management, and people management."""

    def __init__(self) -> None:
        """Initialize options flow."""
        super().__init__()
        self._area_being_edited: str | None = None
        self._area_to_remove: str | None = None
        self._area_to_reset: str | None = None  # area_id pending learning reset
        self._area_config_draft: dict[str, Any] = {}
        self._area_edit_section: str | None = None
        self._sensor_group_being_edited: str | None = None
        self._person_being_edited: int | None = None  # Index into people list
        self._person_to_remove: int | None = None  # Index into people list for removal

    @staticmethod
    async def async_setup_preview(hass: HomeAssistant) -> None:
        """Register the preview websocket command on first use."""
        await preview.async_setup_preview(hass)

    def _preview_component(self) -> str | None:
        """Show the live estimate next to the sensor and behaviour forms."""
        return preview.PREVIEW_COMPONENT

    def _publish_preview_context(self) -> None:
        """Hand the draft to the preview handler under this flow's id."""
        flow_id = getattr(self, "flow_id", None)
        if not flow_id or not self.hass:
            return
        preview.register_preview_context(
            self.hass,
            flow_id,
            self.config_entry.entry_id,
            self._area_config_draft.get(CONF_AREA_ID) or self._area_being_edited,
            self._area_config_draft,
        )

    @callback
    def async_remove(self) -> None:
        """Drop the preview context when the flow ends."""
        flow_id = getattr(self, "flow_id", None)
        if flow_id and self.hass:
            preview.unregister_preview_context(self.hass, flow_id)

    def _get_areas_from_config(self) -> list[dict[str, Any]]:
        """Get each configured area's data from its config subentry."""
        return [data for _, data in iter_area_subentries(self.config_entry)]

    def _get_wizard_areas(self) -> list[dict[str, Any]]:
        """Get areas list for duplicate checking."""
        return self._get_areas_from_config()

    async def _on_area_config_complete(
        self, config: dict[str, Any]
    ) -> ConfigFlowResult:
        """Handle wizard completion: write the area to its config subentry.

        The _async_entry_updated listener sees the structural change and
        reloads the integration so entity platforms are rebuilt.
        """
        self._persist_area_subentry(self.config_entry, config, self._area_being_edited)
        self._reset_wizard_state()
        return self.async_create_entry(title="", data=dict(self.config_entry.options))

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show options menu."""
        return self.async_show_menu(
            step_id="init",
            menu_options=[
                CONF_ACTION_ADD_AREA,
                "manage_areas",
                CONF_ACTION_GLOBAL_SETTINGS,
                CONF_ACTION_MANAGE_PEOPLE,
            ],
        )

    async def async_step_add_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Add a new area via the wizard."""
        self._area_being_edited = None
        self._area_config_draft = {}
        self._init_area_wizard()
        return await self.async_step_area_basics()

    async def async_step_manage_areas(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show list of areas to manage."""
        errors: dict[str, str] = {}
        areas = self._get_areas_from_config()

        if user_input is not None:
            selected_option = user_input.get("selected_option", "")
            if selected_option.startswith(CONF_OPTION_PREFIX_AREA):
                sanitized_id = selected_option.replace(CONF_OPTION_PREFIX_AREA, "", 1)
                area = _find_area_by_sanitized_id(areas, sanitized_id)
                if area:
                    self._area_being_edited = area.get(CONF_AREA_ID)
                    return await self.async_step_area_action()
                errors["base"] = "Selected area could not be found"

        return self.async_show_form(
            step_id="manage_areas",
            data_schema=_create_area_selector_schema(areas, hass=self.hass),
            errors=errors,
        )

    async def async_step_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle action selection for a specific area via menu."""
        area_id = self._area_being_edited
        if not area_id:
            return await self.async_step_init()

        areas = self._get_areas_from_config()
        area_config = find_area_by_id(areas, area_id)
        if not area_config:
            return await self.async_step_init()

        description_placeholders = _build_area_description_placeholders(
            area_config, area_id, self.hass
        )

        return self.async_show_menu(
            step_id="area_action",
            menu_options=[
                *AREA_EDIT_SPOKES,
                "edit_area",
                "reset_learning_confirm",
                "remove_area_confirm",
                "cancel_area_action",
            ],
            description_placeholders=description_placeholders,
        )

    async def async_step_edit_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Edit the selected area."""
        self._prepare_area_action_edit()
        self._init_area_wizard()
        return await self.async_step_area_basics()

    async def async_step_remove_area_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initiate area removal."""
        self._prepare_area_action_remove()
        return await self.async_step_remove_area()

    async def async_step_reset_learning_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initiate learning reset for the area being edited."""
        self._area_to_reset = self._area_being_edited
        return await self.async_step_reset_learning()

    async def async_step_cancel_area_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel area action and return to main menu."""
        self._prepare_area_action_cancel()
        return await self.async_step_init()

    async def async_step_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm removal of an area via menu."""
        area_id = self._area_to_remove
        if not area_id:
            return await self.async_step_init()

        return self.async_show_menu(
            step_id="remove_area",
            menu_options=["confirm_remove_area", "cancel_remove_area"],
        )

    async def async_step_confirm_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Execute area removal."""
        area_id = self._area_to_remove
        if not area_id:
            return await self.async_step_init()

        areas = self._get_areas_from_config()
        surviving = remove_area_from_list(areas, area_id)
        if not surviving:
            return self.async_abort(reason="cannot_remove_last_area")

        # Strip the removed area from its neighbours before dropping it, so
        # no adjacency reference is left dangling.
        by_area_id = {
            data.get(CONF_AREA_ID): data for data in surviving if data.get(CONF_AREA_ID)
        }
        for subentry_id, existing in iter_area_subentries(self.config_entry):
            existing_area_id = existing.get(CONF_AREA_ID)
            if existing_area_id == area_id:
                self.hass.config_entries.async_remove_subentry(
                    self.config_entry, subentry_id
                )
                continue
            new_data = by_area_id.get(existing_area_id)
            if new_data is not None and new_data != existing:
                self.hass.config_entries.async_update_subentry(
                    self.config_entry,
                    self.config_entry.subentries[subentry_id],
                    data=new_data,
                )

        self._area_to_remove = None
        return self.async_create_entry(title="", data=dict(self.config_entry.options))

    async def async_step_cancel_remove_area(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel area removal."""
        self._area_to_remove = None
        return await self.async_step_init()

    async def async_step_reset_learning(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Yes/no menu confirming learning reset for the selected area."""
        if not self._area_to_reset:
            return await self.async_step_init()

        return self.async_show_menu(
            step_id="reset_learning",
            menu_options=["confirm_reset_learning", "cancel_reset_learning"],
        )

    async def async_step_confirm_reset_learning(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Execute the per-area learning reset.

        Wipes the area's learned history (intervals, priors, correlations,
        cache) without removing the area from the configuration. Returns to
        the area_action menu so the user can continue editing.
        """
        # Lazy import to avoid pulling service.py into the config-flow load path.
        from .service import (  # noqa: PLC0415
            _find_area_by_area_id,  # pyright: ignore[reportPrivateUsage]
            async_purge_area_data,
        )

        area_id = self._area_to_reset
        if not area_id:
            return await self.async_step_init()

        coordinator = getattr(self.config_entry, "runtime_data", None)
        if coordinator is None:
            _LOGGER.warning(
                "Reset learning aborted for area_id '%s': coordinator not loaded",
                area_id,
            )
            self._area_to_reset = None
            return self.async_abort(reason="reset_learning_failed")

        area_name, area = _find_area_by_area_id(coordinator, area_id)
        if area_name is None or area is None:
            _LOGGER.warning(
                "Reset learning aborted: no configured area found for area_id '%s'",
                area_id,
            )
            self._area_to_reset = None
            return self.async_abort(reason="reset_learning_failed")

        _LOGGER.info(
            "Resetting learned history for area '%s' (area_id=%s) via options flow",
            area_name,
            area_id,
        )

        try:
            await async_purge_area_data(self.hass, coordinator, area_name, area)
        except HomeAssistantError:
            _LOGGER.exception(
                "Reset learning failed for area '%s' (area_id=%s)", area_name, area_id
            )
            self._area_to_reset = None
            return self.async_abort(reason="reset_learning_failed")

        self._area_to_reset = None
        # Stay scoped to the same area so the user lands back in its menu.
        self._area_being_edited = area_id
        return await self.async_step_area_action()

    async def async_step_cancel_reset_learning(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel the learning reset and return to the area_action menu."""
        area_id = self._area_to_reset
        self._area_to_reset = None
        if area_id:
            self._area_being_edited = area_id
            return await self.async_step_area_action()
        return await self.async_step_init()

    async def async_step_global_settings(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage global settings."""
        if user_input is not None:
            # Validate and coerce using the schema
            schema = create_global_settings_schema(self.config_entry.options)
            validated = cast("dict[str, Any]", schema(user_input))

            # Update the config entry options directly
            new_options = dict(self.config_entry.options)
            new_options.update(validated)
            # A cleared optional field is left out of the input, and update()
            # cannot remove a key, so the old value would come back.
            if CONF_AWAY_MODE_ENTITY not in validated:
                new_options.pop(CONF_AWAY_MODE_ENTITY, None)

            return self.async_create_entry(title="", data=new_options)

        # Get current values
        defaults = {
            CONF_SLEEP_START: self.config_entry.options.get(
                CONF_SLEEP_START, DEFAULT_SLEEP_START
            ),
            CONF_SLEEP_END: self.config_entry.options.get(
                CONF_SLEEP_END, DEFAULT_SLEEP_END
            ),
            CONF_HEALTH_ENABLED: self.config_entry.options.get(
                CONF_HEALTH_ENABLED, DEFAULT_HEALTH_ENABLED
            ),
            CONF_SENSOR_PRECISION: self.config_entry.options.get(
                CONF_SENSOR_PRECISION, DEFAULT_SENSOR_PRECISION
            ),
            CONF_AWAY_MODE_ENTITY: self.config_entry.options.get(CONF_AWAY_MODE_ENTITY),
        }

        return self.async_show_form(
            step_id="global_settings",
            data_schema=create_global_settings_schema(defaults),
        )

    def _get_person_display_name(self, person_entity: str) -> str:
        """Get friendly display name for a person entity."""
        person_state = self.hass.states.get(person_entity)
        return (
            person_state.attributes.get("friendly_name", person_entity)
            if person_state
            else person_entity
        )

    async def async_step_manage_people(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage configured people for sleep tracking."""
        errors: dict[str, str] = {}
        people: list[dict[str, Any]] = list(
            self.config_entry.options.get(CONF_PEOPLE, [])
        )

        if user_input is not None:
            selected = user_input.get("selected_option", "")
            if selected == "add_person":
                self._person_being_edited = None
                return await self.async_step_person_config()
            if selected.startswith("person_"):
                try:
                    idx = int(selected.replace("person_", ""))
                except ValueError, TypeError:
                    idx = -1
                if 0 <= idx < len(people):
                    self._person_being_edited = idx
                    return await self.async_step_person_action()
                errors["base"] = "invalid_selection"

        # Build options list - one entry per person
        options: list[SelectOptionDict] = []
        for i, person in enumerate(people):
            person_entity = person.get(CONF_PERSON_ENTITY, "unknown")
            sleep_area = person.get(CONF_PERSON_SLEEP_AREA, "unknown")

            area_name = sleep_area
            with contextlib.suppress(ValueError):
                area_name = _resolve_area_id_to_name(self.hass, sleep_area)

            person_name = self._get_person_display_name(person_entity)
            threshold = person.get(
                CONF_PERSON_CONFIDENCE_THRESHOLD, DEFAULT_SLEEP_CONFIDENCE_THRESHOLD
            )
            options.append(
                {
                    "value": f"person_{i}",
                    "label": f"{person_name} → {area_name} (threshold: {threshold}%)",
                }
            )

        options.append({"value": "add_person", "label": "Add Person"})

        schema = vol.Schema(
            {
                vol.Required("selected_option"): SelectSelector(
                    SelectSelectorConfig(
                        options=options,
                        mode=SelectSelectorMode.LIST,
                    )
                )
            }
        )

        return self.async_show_form(
            step_id="manage_people",
            data_schema=schema,
            errors=errors,
        )

    async def async_step_person_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show action menu for a selected person."""
        idx = self._person_being_edited
        people: list[dict[str, Any]] = list(
            self.config_entry.options.get(CONF_PEOPLE, [])
        )
        if idx is None or not (0 <= idx < len(people)):
            return await self.async_step_init()

        person = people[idx]
        person_name = self._get_person_display_name(
            person.get(CONF_PERSON_ENTITY, "unknown")
        )

        return self.async_show_menu(
            step_id="person_action",
            menu_options=[
                "edit_person",
                "remove_person_confirm",
                "cancel_person_action",
            ],
            description_placeholders={"person_name": person_name},
        )

    async def async_step_edit_person(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Edit the selected person."""
        return await self.async_step_person_config()

    async def async_step_remove_person_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Initiate person removal."""
        self._person_to_remove = self._person_being_edited
        self._person_being_edited = None
        return await self.async_step_remove_person()

    async def async_step_cancel_person_action(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel person action and return to main menu."""
        self._person_being_edited = None
        return await self.async_step_init()

    async def async_step_remove_person(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm removal of a person via menu."""
        idx = self._person_to_remove
        people: list[dict[str, Any]] = list(
            self.config_entry.options.get(CONF_PEOPLE, [])
        )
        if idx is None or not (0 <= idx < len(people)):
            return await self.async_step_init()

        person = people[idx]
        person_name = self._get_person_display_name(
            person.get(CONF_PERSON_ENTITY, "unknown")
        )

        return self.async_show_menu(
            step_id="remove_person",
            menu_options=["confirm_remove_person", "cancel_remove_person"],
            description_placeholders={"person_name": person_name},
        )

    async def async_step_confirm_remove_person(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Execute person removal."""
        idx = self._person_to_remove
        people: list[dict[str, Any]] = list(
            self.config_entry.options.get(CONF_PEOPLE, [])
        )
        if idx is None or not (0 <= idx < len(people)):
            return await self.async_step_init()

        updated_people = [p for i, p in enumerate(people) if i != idx]
        config_data = dict(self.config_entry.options)
        config_data[CONF_PEOPLE] = updated_people
        result = self.async_create_entry(title="", data=config_data)
        self.hass.async_create_task(
            self.hass.config_entries.async_reload(self.config_entry.entry_id)
        )
        self._person_to_remove = None
        return result

    async def async_step_cancel_remove_person(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Cancel person removal."""
        self._person_to_remove = None
        return await self.async_step_init()

    async def async_step_person_config(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Configure a person for sleep tracking."""
        errors: dict[str, str] = {}
        people: list[dict[str, Any]] = list(
            self.config_entry.options.get(CONF_PEOPLE, [])
        )

        # Get defaults for editing
        defaults: dict[str, Any] = {}
        idx = getattr(self, "_person_being_edited", None)
        if idx is not None and 0 <= idx < len(people):
            defaults = dict(people[idx])
            # Migrate old single-sensor key to list for form population
            if (
                CONF_PERSON_SLEEP_SENSORS not in defaults
                and CONF_PERSON_SLEEP_SENSOR in defaults
            ):
                old_val = defaults.pop(CONF_PERSON_SLEEP_SENSOR)
                defaults[CONF_PERSON_SLEEP_SENSORS] = [old_val] if old_val else []

        if user_input is not None:
            # Check for duplicate person entity before validation
            new_entity = user_input.get(CONF_PERSON_ENTITY, "")
            duplicate = any(
                existing.get(CONF_PERSON_ENTITY) == new_entity
                for i, existing in enumerate(people)
                if i != idx
            )
            if duplicate:
                errors["base"] = "person_already_configured"

            if not errors:
                try:
                    person_data = validate_person_input(user_input)

                    # Update or add person
                    updated_people = list(people)
                    if idx is not None and 0 <= idx < len(updated_people):
                        updated_people[idx] = person_data
                    else:
                        updated_people.append(person_data)

                    config_data = dict(self.config_entry.options)
                    config_data[CONF_PEOPLE] = updated_people
                    result = self.async_create_entry(title="", data=config_data)
                    # Trigger integration reload to update sleep presence sensors
                    self.hass.async_create_task(
                        self.hass.config_entries.async_reload(
                            self.config_entry.entry_id
                        )
                    )

                except (vol.Invalid, ValueError, TypeError) as err:
                    errors["base"] = _handle_step_error(err)
                else:
                    return result

        base_schema = vol.Schema(
            {
                vol.Required(CONF_PERSON_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="person")
                ),
                vol.Required(CONF_PERSON_SLEEP_SENSORS): EntitySelector(
                    EntitySelectorConfig(
                        domain=["sensor", "binary_sensor"], multiple=True
                    )
                ),
                vol.Required(CONF_PERSON_SLEEP_AREA): AreaSelector(
                    AreaSelectorConfig()
                ),
                vol.Optional(
                    CONF_PERSON_CONFIDENCE_THRESHOLD,
                    default=DEFAULT_SLEEP_CONFIDENCE_THRESHOLD,
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=1,
                        max=100,
                        step=5,
                        mode=NumberSelectorMode.SLIDER,
                    )
                ),
                vol.Optional(CONF_PERSON_DEVICE_TRACKER): EntitySelector(
                    EntitySelectorConfig(domain="device_tracker")
                ),
            }
        )

        # Use suggested values for edit mode
        suggested = user_input if user_input is not None else defaults
        if suggested:
            data_schema = self.add_suggested_values_to_schema(base_schema, suggested)
        else:
            data_schema = base_schema

        return self.async_show_form(
            step_id="person_config",
            data_schema=data_schema,
            errors=errors,
        )
