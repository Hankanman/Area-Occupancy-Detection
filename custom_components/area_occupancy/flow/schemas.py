"""The settings forms' fields."""

from __future__ import annotations

from collections.abc import Mapping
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
    get_default_state,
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

    defaults: dict[str, Any] = {}
    door_state_options = get_state_select_options("door")
    lock_state_options = get_state_select_options("lock")
    media_state_options = get_state_select_options("media")
    window_state_options = get_state_select_options("window")
    cover_state_options = get_state_select_options("cover")
    appliance_state_options = get_state_select_options("appliance")
    custom_state_options = get_state_select_options("custom")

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


def closed_door_hold_default(area: dict[str, Any]) -> bool:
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


def nest_config_for_sections(flat_config: dict[str, Any]) -> dict[str, Any]:  # noqa: C901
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
        }
    )
