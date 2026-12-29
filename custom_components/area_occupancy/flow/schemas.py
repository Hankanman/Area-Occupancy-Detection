"""The settings forms' fields."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import probatio as vol

from homeassistant.components.sensor import SensorDeviceClass
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import section
from homeassistant.helpers.selector import (
    AreaSelector,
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

from ..config_helpers import (
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    THRESHOLD_STEP,
    WEIGHT_MAX,
    WEIGHT_MIN,
    WEIGHT_STEP,
    closed_door_hold,
    seconds_to_duration,
)
from ..const import (
    AWAY_MODE_ENTITY_DOMAINS,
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
    CONF_PARTIAL_COVERAGE_SENSORS,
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
    CONF_WHOLE_HOME_MODEL,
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
    DEFAULT_DOOR_ACTIVE_STATE,
    DEFAULT_EXCLUDE_FROM_ALL_AREAS,
    DEFAULT_HEALTH_ENABLED,
    DEFAULT_LOCK_ACTIVE_STATE,
    DEFAULT_MEDIA_ACTIVE_STATES,
    DEFAULT_MIN_PRIOR_OVERRIDE,
    DEFAULT_MOTION_PROB_GIVEN_FALSE,
    DEFAULT_MOTION_PROB_GIVEN_TRUE,
    DEFAULT_MOTION_TIMEOUT,
    DEFAULT_PURPOSE,
    DEFAULT_SENSOR_PRECISION,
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
    DURATION_FIELDS,
    MAX_PROBABILITY,
    MIN_PROBABILITY,
)
from ..data.purpose import AreaPurpose, get_purpose_options
from .choices import get_include_entities, get_state_select_options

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


# Cast: Home Assistant's selector classes are only partly typed.
_WEIGHT = cast(
    "object",
    NumberSelector(
        NumberSelectorConfig(
            min=WEIGHT_MIN,
            max=WEIGHT_MAX,
            step=WEIGHT_STEP,
            mode=NumberSelectorMode.SLIDER,
        )
    ),
)

# The environmental pickers that list what ``get_include_entities`` found, by
# its key; the others filter by device class.
_ENVIRONMENTAL_CANDIDATES: dict[str, str] = {
    CONF_HUMIDITY_SENSORS: "humidity",
    CONF_TEMPERATURE_SENSORS: "temperature",
    CONF_PRESSURE_SENSORS: "pressure",
    CONF_AIR_QUALITY_SENSORS: "air_quality",
    CONF_PM25_SENSORS: "pm25",
    CONF_PM10_SENSORS: "pm10",
}
_ENVIRONMENTAL_CLASSES: dict[str, str | list[str]] = {
    CONF_ILLUMINANCE_SENSORS: SensorDeviceClass.ILLUMINANCE,
    CONF_CO2_SENSORS: SensorDeviceClass.CO2,
    CONF_CO_SENSORS: SensorDeviceClass.CO,
    CONF_SOUND_PRESSURE_SENSORS: SensorDeviceClass.SOUND_PRESSURE,
    CONF_VOC_SENSORS: [
        SensorDeviceClass.VOLATILE_ORGANIC_COMPOUNDS,
        SensorDeviceClass.VOLATILE_ORGANIC_COMPOUNDS_PARTS,
    ],
}


def _entities(include_entities: list[str]) -> object:
    """A picker of several of these entities."""
    return cast(
        "object",
        EntitySelector(
            EntitySelectorConfig(include_entities=include_entities, multiple=True)
        ),
    )


def _sensors(device_class: str | list[str]) -> object:
    """A picker of several sensors of a device class."""
    return cast(
        "object",
        EntitySelector(
            EntitySelectorConfig(
                domain=Platform.SENSOR, device_class=device_class, multiple=True
            )
        ),
    )


def _states(state_type: str, *, multiple: bool = False) -> object:
    """A picker of active states, which also takes a typed one."""
    return cast(
        "object",
        SelectSelector(
            SelectSelectorConfig(
                options=get_state_select_options(state_type),
                multiple=multiple,
                mode=SelectSelectorMode.DROPDOWN,
                custom_value=True,
            )
        ),
    )


def _create_windows_and_doors_section_schema(
    include_entities: dict[str, list[str]],
) -> vol.Schema:
    """Create schema for the combined windows, doors, locks, and covers section."""
    return vol.Schema(
        {
            vol.Optional(CONF_DOOR_SENSORS, default=[]): _entities(
                include_entities["door"]
            ),
            vol.Optional(
                CONF_DOOR_ACTIVE_STATE, default=DEFAULT_DOOR_ACTIVE_STATE
            ): _states("door"),
            vol.Optional(CONF_WEIGHT_DOOR, default=DEFAULT_WEIGHT_DOOR): _WEIGHT,
            vol.Optional(CONF_LOCK_SENSORS, default=[]): _entities(
                include_entities["lock"]
            ),
            vol.Optional(
                CONF_LOCK_ACTIVE_STATE, default=DEFAULT_LOCK_ACTIVE_STATE
            ): _states("lock"),
            vol.Optional(CONF_WEIGHT_LOCK, default=DEFAULT_WEIGHT_LOCK): _WEIGHT,
            vol.Optional(CONF_WINDOW_SENSORS, default=[]): _entities(
                include_entities["window"]
            ),
            vol.Optional(
                CONF_WINDOW_ACTIVE_STATE, default=DEFAULT_WINDOW_ACTIVE_STATE
            ): _states("window"),
            vol.Optional(CONF_WEIGHT_WINDOW, default=DEFAULT_WEIGHT_WINDOW): _WEIGHT,
            vol.Optional(CONF_COVER_SENSORS, default=[]): _entities(
                include_entities["cover"]
            ),
            vol.Optional(
                CONF_COVER_ACTIVE_STATES, default=list(DEFAULT_COVER_ACTIVE_STATES)
            ): _states("cover", multiple=True),
            vol.Optional(CONF_WEIGHT_COVER, default=DEFAULT_WEIGHT_COVER): _WEIGHT,
        }
    )


def _create_media_section_schema(
    _include_entities: dict[str, list[str]],
) -> vol.Schema:
    """Create schema for the media section."""
    return vol.Schema(
        {
            vol.Optional(CONF_MEDIA_DEVICES, default=[]): EntitySelector(
                EntitySelectorConfig(domain=Platform.MEDIA_PLAYER, multiple=True)
            ),
            vol.Optional(
                CONF_MEDIA_ACTIVE_STATES, default=DEFAULT_MEDIA_ACTIVE_STATES
            ): _states("media", multiple=True),
            vol.Optional(CONF_WEIGHT_MEDIA, default=DEFAULT_WEIGHT_MEDIA): _WEIGHT,
        }
    )


def _create_appliances_section_schema(
    include_entities: dict[str, list[str]],
) -> vol.Schema:
    """Create schema for the appliances section."""
    return vol.Schema(
        {
            vol.Optional(CONF_APPLIANCES, default=[]): _entities(
                include_entities["appliance"]
            ),
            vol.Optional(
                CONF_APPLIANCE_ACTIVE_STATES, default=DEFAULT_APPLIANCE_ACTIVE_STATES
            ): _states("appliance", multiple=True),
            vol.Optional(
                CONF_WEIGHT_APPLIANCE, default=DEFAULT_WEIGHT_APPLIANCE
            ): _WEIGHT,
            vol.Optional(CONF_BUTTON_SENSORS, default=[]): _entities(
                include_entities["button"]
            ),
            vol.Optional(
                CONF_BUTTON_PULSE_DURATION,
                default=seconds_to_duration(DEFAULT_BUTTON_PULSE_DURATION),
            ): DurationSelector(DurationSelectorConfig(enable_day=False)),
            vol.Optional(CONF_WEIGHT_BUTTON, default=DEFAULT_WEIGHT_BUTTON): _WEIGHT,
        }
    )


def _create_environmental_section_schema(
    include_entities: dict[str, list[str]],
) -> vol.Schema:
    """Create schema for the environmental section."""
    fields: dict[vol.Marker, Any] = {
        vol.Optional(key, default=[]): (
            _entities(include_entities[_ENVIRONMENTAL_CANDIDATES[key]])
            if key in _ENVIRONMENTAL_CANDIDATES
            else _sensors(_ENVIRONMENTAL_CLASSES[key])
        )
        for key in ENVIRONMENTAL_SENSOR_KEYS
    }
    fields[
        vol.Optional(CONF_WEIGHT_ENVIRONMENTAL, default=DEFAULT_WEIGHT_ENVIRONMENTAL)
    ] = _WEIGHT
    return vol.Schema(fields)


def _create_power_section_schema(
    _include_entities: dict[str, list[str]],
) -> vol.Schema:
    """Create schema for the power section."""
    return vol.Schema(
        {
            vol.Optional(CONF_POWER_SENSORS, default=[]): _sensors(
                [SensorDeviceClass.POWER, SensorDeviceClass.CURRENT]
            ),
            vol.Optional(CONF_WEIGHT_POWER, default=DEFAULT_WEIGHT_POWER): _WEIGHT,
        }
    )


def _create_wifi_clients_section_schema(
    include_entities: dict[str, list[str]],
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
            vol.Optional(CONF_WIFI_CLIENTS_SENSORS, default=[]): _entities(
                include_entities["wifi_clients"]
            ),
            vol.Optional(
                CONF_WEIGHT_WIFI_CLIENTS, default=DEFAULT_WEIGHT_WIFI_CLIENTS
            ): _WEIGHT,
        }
    )


def _create_custom_section_schema(
    include_entities: dict[str, list[str]],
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
            vol.Optional(CONF_CUSTOM_BINARY_SENSORS, default=[]): _entities(
                include_entities["custom_binary"]
            ),
            vol.Optional(
                CONF_CUSTOM_BINARY_ACTIVE_STATES,
                default=list(DEFAULT_CUSTOM_BINARY_ACTIVE_STATES),
            ): _states("custom", multiple=True),
            vol.Optional(
                CONF_WEIGHT_CUSTOM_BINARY, default=DEFAULT_WEIGHT_CUSTOM_BINARY
            ): _WEIGHT,
            vol.Optional(CONF_CUSTOM_NUMERIC_SENSORS, default=[]): _entities(
                include_entities["custom_numeric"]
            ),
            vol.Optional(
                CONF_CUSTOM_NUMERIC_ACTIVE_MIN,
                default=DEFAULT_CUSTOM_NUMERIC_ACTIVE_MIN,
            ): NumberSelector(NumberSelectorConfig(mode=NumberSelectorMode.BOX)),
            vol.Optional(
                CONF_CUSTOM_NUMERIC_ACTIVE_MAX,
                default=DEFAULT_CUSTOM_NUMERIC_ACTIVE_MAX,
            ): NumberSelector(NumberSelectorConfig(mode=NumberSelectorMode.BOX)),
            vol.Optional(
                CONF_WEIGHT_CUSTOM_NUMERIC, default=DEFAULT_WEIGHT_CUSTOM_NUMERIC
            ): _WEIGHT,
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
                CONF_CLOSED_DOOR_HOLD, default=closed_door_hold_default(defaults)
            ): BooleanSelector(),
            vol.Optional(
                CONF_WASP_MAX_DURATION,
                default=seconds_to_duration(
                    defaults.get(CONF_WASP_MAX_DURATION, DEFAULT_WASP_MAX_DURATION)
                ),
            ): DurationSelector(DurationSelectorConfig(enable_day=True)),
        }
    )


# The builder of each group's section.
_SECTION_SCHEMAS: dict[str, Callable[[dict[str, list[str]]], vol.Schema]] = {
    "windows_and_doors": _create_windows_and_doors_section_schema,
    "media": _create_media_section_schema,
    "appliances": _create_appliances_section_schema,
    "environmental": _create_environmental_section_schema,
    "power": _create_power_section_schema,
    "wifi_clients": _create_wifi_clients_section_schema,
    "custom": _create_custom_section_schema,
}


def create_basics_step_schema(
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


def create_motion_step_schema(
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


def create_sensors_step_schema(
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
    return {
        vol.Required(group): section(
            _SECTION_SCHEMAS[group](include_entities), {"collapsed": collapsed}
        )
        for group in selected
    }


def closed_door_hold_default(area: dict[str, Any]) -> bool:
    """The closed-door hold's form default for an area (#558).

    A stored setting reads as the loader reads it. A new area defaults it on
    for the bathroom purpose, the room most often with one way in.
    """
    if CONF_CLOSED_DOOR_HOLD in area or CONF_WASP_ENABLED in area:
        return closed_door_hold(area)
    return area.get(CONF_PURPOSE) == AreaPurpose.BATHROOM


def create_behavior_step_schema(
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


# The fields inside each section of the forms, which a saved area is nested into.
_SECTION_KEYS: dict[str, tuple[str, ...]] = {
    "windows_and_doors": (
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
    ),
    "media": (CONF_MEDIA_DEVICES, CONF_MEDIA_ACTIVE_STATES, CONF_WEIGHT_MEDIA),
    "appliances": (
        CONF_APPLIANCES,
        CONF_APPLIANCE_ACTIVE_STATES,
        CONF_WEIGHT_APPLIANCE,
        CONF_BUTTON_SENSORS,
        CONF_BUTTON_PULSE_DURATION,
        CONF_WEIGHT_BUTTON,
    ),
    "environmental": (*ENVIRONMENTAL_SENSOR_KEYS, CONF_WEIGHT_ENVIRONMENTAL),
    "power": (CONF_POWER_SENSORS, CONF_WEIGHT_POWER),
    "wifi_clients": (CONF_WIFI_CLIENTS_SENSORS, CONF_WEIGHT_WIFI_CLIENTS),
    "custom": (
        CONF_CUSTOM_BINARY_SENSORS,
        CONF_CUSTOM_BINARY_ACTIVE_STATES,
        CONF_WEIGHT_CUSTOM_BINARY,
        CONF_CUSTOM_NUMERIC_SENSORS,
        CONF_CUSTOM_NUMERIC_ACTIVE_MIN,
        CONF_CUSTOM_NUMERIC_ACTIVE_MAX,
        CONF_WEIGHT_CUSTOM_NUMERIC,
    ),
    "wasp_in_box": (CONF_CLOSED_DOOR_HOLD, CONF_WASP_MAX_DURATION),
}


def nest_config_for_sections(flat_config: dict[str, Any]) -> dict[str, Any]:
    """Restructure flat area config into section-nested format for suggested values.

    Args:
        flat_config: Flat area configuration dictionary

    Returns:
        The values of each section that has any, ready for display
    """
    nested = {
        name: draft_to_suggested(flat_config, set(keys))
        for name, keys in _SECTION_KEYS.items()
    }
    return {name: values for name, values in nested.items() if values}


def draft_to_suggested(draft: dict[str, Any], keys: set[str]) -> dict[str, Any]:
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
            vol.Required(
                CONF_WHOLE_HOME_MODEL,
                default=defaults.get(CONF_WHOLE_HOME_MODEL, False),
            ): BooleanSelector(),
        }
    )
