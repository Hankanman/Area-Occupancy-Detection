"""Tests for the Area Occupancy Detection config flow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
import voluptuous as vol

from custom_components.area_occupancy.config_flow import (
    AREA_EDIT_SPOKES,
    SENSOR_GROUPS,
    AreaOccupancyConfigFlow,
    AreaOccupancyOptionsFlow,
    AreaSubentryFlowHandler,
    BaseOccupancyFlow,
    _build_area_description_placeholders,
    _create_area_selector_schema,
    _create_basics_step_schema,
    _create_behavior_step_schema,
    _create_motion_step_schema,
    _create_sensors_step_schema,
    _entity_contains_keyword,
    _find_area_by_sanitized_id,
    _format_seconds,
    _get_area_summary_info,
    _get_purpose_display_name,
    _get_state_select_options,
    _handle_step_error,
    _is_weather_entity,
    _nest_config_for_sections,
    create_global_settings_schema,
    get_include_entities,
)
from custom_components.area_occupancy.config_helpers import (
    apply_purpose_based_decay_default,
    apply_symmetric_adjacency,
    find_area_by_id,
    flatten_sectioned_input,
    remove_area_from_list,
    strip_adjacency_references,
    update_area_in_list,
)
from custom_components.area_occupancy.const import (
    CONF_ADJACENT_AREAS,
    CONF_APPLIANCE_ACTIVE_STATES,
    CONF_APPLIANCES,
    CONF_AREA_ID,
    CONF_AWAY_MODE_ENTITY,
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
    CONF_PURPOSE,
    CONF_SLEEP_END,
    CONF_SLEEP_START,
    CONF_TEMPERATURE_SENSORS,
    CONF_THRESHOLD,
    CONF_WASP_ENABLED,
    CONF_WEIGHT_CUSTOM_NUMERIC,
    CONF_WEIGHT_MEDIA,
    CONF_WEIGHT_MOTION,
    CONF_WEIGHT_WIFI_CLIENTS,
    CONF_WHOLE_ROOM_SENSORS,
    CONF_WIFI_CLIENTS_SENSORS,
    CONF_WINDOW_ACTIVE_STATE,
    CONF_WINDOW_SENSORS,
    DEFAULT_PURPOSE,
    DOMAIN,
    SUBENTRY_TYPE_AREA,
)
from custom_components.area_occupancy.preview import PREVIEW_COMPONENT, PREVIEW_DATA_KEY
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import AbortFlow, FlowResultType
from homeassistant.exceptions import HomeAssistantError
from tests.conftest import create_area_config


# ruff: noqa: SLF001, PLC0415
@pytest.mark.parametrize("expected_lingering_timers", [True])
class TestBaseOccupancyFlow:
    """Test BaseOccupancyFlow class."""

    @pytest.fixture
    def flow(self):
        """Create a BaseOccupancyFlow instance."""
        return BaseOccupancyFlow()

    @pytest.mark.parametrize(
        ("config_modification", "should_have_errors", "expected_error_key"),
        [
            ({}, False, None),  # basic_valid
            (
                {"decay_enabled": True, "decay_half_life": 0},
                False,
                None,
            ),  # decay_zero_valid
            ({"weight_motion": 0.0}, False, None),  # weight_min_valid
            ({"weight_motion": 1.0}, False, None),  # weight_max_valid
            (
                {CONF_AREA_ID: "nonexistent_area_id_12345"},
                True,
                "area_not_found",
            ),  # invalid_area_id
        ],
    )
    def test_validate_config_valid_scenarios(
        self,
        flow,
        config_flow_base_config,
        hass,
        config_modification,
        should_have_errors,
        expected_error_key,
    ):
        """Test validating various valid and invalid configuration scenarios."""
        test_config = {**config_flow_base_config, **config_modification}

        errors = flow._validate_config(test_config, hass)
        if should_have_errors:
            assert errors, f"Expected errors but got none for {config_modification}"
            assert expected_error_key in errors.values()
        else:
            assert not errors, f"Expected no errors but got {errors}"

    @pytest.mark.parametrize(
        ("invalid_config", "expected_error_key"),
        [
            (
                {"motion_sensors": []},
                "motion_required",
            ),
            (
                {"weight_motion": 1.5},
                "invalid_weight",
            ),
            (
                {"threshold": 150},
                "invalid_threshold",
            ),
            (
                {"threshold": 0},
                "invalid_threshold",
            ),
            (
                {"threshold": 101},
                "invalid_threshold",
            ),
            (
                {CONF_AREA_ID: ""},
                "area_required",
            ),
            (
                {"decay_enabled": True, "decay_half_life": -1},
                "invalid_decay_half_life",
            ),
            (
                {"decay_enabled": True, "decay_half_life": 5},
                "invalid_decay_half_life",
            ),
            (
                {"decay_enabled": True, "decay_half_life": 3601},
                "invalid_decay_half_life",
            ),
            (
                {CONF_PURPOSE: ""},
                "purpose_required",
            ),
            (
                {CONF_MEDIA_DEVICES: ["media_player.tv"], CONF_MEDIA_ACTIVE_STATES: []},
                "media_states_required",
            ),
            (
                {CONF_APPLIANCES: ["switch.light"], CONF_APPLIANCE_ACTIVE_STATES: []},
                "appliance_states_required",
            ),
            (
                {
                    CONF_DOOR_SENSORS: ["binary_sensor.door1"],
                    CONF_DOOR_ACTIVE_STATE: "",
                },
                "door_state_required",
            ),
            (
                {
                    CONF_LOCK_SENSORS: ["lock.front_door"],
                    CONF_LOCK_ACTIVE_STATE: "",
                },
                "lock_state_required",
            ),
            (
                {
                    CONF_WINDOW_SENSORS: ["binary_sensor.window1"],
                    CONF_WINDOW_ACTIVE_STATE: "",
                },
                "window_state_required",
            ),
            (
                {
                    CONF_MOTION_PROB_GIVEN_TRUE: 0.5,
                    CONF_MOTION_PROB_GIVEN_FALSE: 0.6,
                },
                "prob_true_must_exceed_false",
            ),
            (
                {
                    CONF_MOTION_PROB_GIVEN_TRUE: 0.5,
                    CONF_MOTION_PROB_GIVEN_FALSE: 0.5,
                },
                "prob_true_must_exceed_false",
            ),
        ],
    )
    def test_validate_config_invalid_scenarios(
        self, flow, config_flow_base_config, invalid_config, expected_error_key, hass
    ):
        """Test various invalid configuration scenarios."""
        test_config = {**config_flow_base_config, **invalid_config}
        # Remove None values to test missing keys
        test_config = {k: v for k, v in test_config.items() if v is not None}

        errors = flow._validate_config(test_config, hass)
        assert errors, f"Expected errors but got none for {invalid_config}"
        assert expected_error_key in errors.values(), (
            f"Expected error key '{expected_error_key}' in errors {errors}"
        )


class TestHelperFunctions:
    """Test helper functions."""

    @pytest.mark.parametrize(
        "platform",
        ["door", "lock", "window", "media", "appliance", "unknown"],
    )
    def test_get_state_select_options(self, platform):
        """Test _get_state_select_options function for all platforms."""
        options = _get_state_select_options(platform)
        assert isinstance(options, list)
        assert len(options) > 0
        # Validate structure and content
        for option in options:
            assert "value" in option
            assert "label" in option
            assert isinstance(option["value"], str)
            assert isinstance(option["label"], str)
            assert len(option["value"]) > 0  # Values should not be empty
            assert len(option["label"]) > 0  # Labels should not be empty

    @pytest.mark.parametrize(
        ("purpose", "expected"),
        [
            ("social", None),  # Valid - check it's a non-empty string
            ("invalid_purpose", "Invalid Purpose"),  # Invalid - check exact fallback
        ],
    )
    def test_get_purpose_display_name(self, purpose, expected):
        """Test _get_purpose_display_name function."""
        result = _get_purpose_display_name(purpose)
        if expected is None:
            # Valid purpose - just check it's a non-empty string
            assert isinstance(result, str)
            assert len(result) > 0
        else:
            # Invalid purpose - check exact fallback
            assert result == expected

    @pytest.mark.parametrize(
        ("areas", "sanitized_id", "expected_id"),
        [
            (
                [{CONF_AREA_ID: "living_room", CONF_PURPOSE: "social"}],
                "living_room",
                "living_room",
            ),
            (
                [
                    {CONF_AREA_ID: "living_room", CONF_PURPOSE: "social"},
                    {CONF_AREA_ID: "kitchen", CONF_PURPOSE: "work"},
                ],
                "bedroom",
                None,
            ),
            ([], "living_room", None),
        ],
    )
    def test_find_area_by_sanitized_id(self, areas, sanitized_id, expected_id):
        """Test _find_area_by_sanitized_id function."""
        result = _find_area_by_sanitized_id(areas, sanitized_id)
        if expected_id is None:
            assert result is None
        else:
            assert result is not None
            assert result[CONF_AREA_ID] == expected_id

    def test_build_area_description_placeholders(self):
        """Test _build_area_description_placeholders function."""
        area_config = {
            CONF_AREA_ID: "living_room",
            CONF_PURPOSE: "social",
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
            CONF_MEDIA_DEVICES: ["media_player.tv"],
            CONF_DOOR_SENSORS: ["binary_sensor.door1"],
            CONF_WINDOW_SENSORS: ["binary_sensor.window1"],
            CONF_APPLIANCES: ["switch.light"],
            CONF_THRESHOLD: 60.0,
        }

        placeholders = _build_area_description_placeholders(
            area_config, "living_room", hass=None
        )

        assert (
            placeholders["area_name"] == "living_room"
        )  # Uses area_id when hass is None
        assert placeholders["motion_count"] == "1"
        assert placeholders["media_count"] == "1"
        assert placeholders["door_count"] == "1"
        assert placeholders["window_count"] == "1"
        assert placeholders["appliance_count"] == "1"
        assert placeholders["threshold"] == "60"

    def test_get_area_summary_info(self):
        """Test _get_area_summary_info function."""
        area = {
            CONF_AREA_ID: "living_room",
            CONF_PURPOSE: "social",
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
            CONF_MEDIA_DEVICES: ["media_player.tv"],
            CONF_DOOR_SENSORS: ["binary_sensor.door1"],
            CONF_WINDOW_SENSORS: [],
            CONF_APPLIANCES: [],
            CONF_THRESHOLD: 60.0,
        }

        summary = _get_area_summary_info(area)
        assert isinstance(summary, str)
        assert "living_room" not in summary  # Area ID should not be in summary
        assert "60" in summary  # Threshold should be included
        assert "3" in summary  # Total sensors count

    @pytest.mark.parametrize(
        "areas",
        [
            (
                [
                    {
                        CONF_AREA_ID: "living_room",
                        CONF_PURPOSE: "social",
                        CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
                        CONF_THRESHOLD: 60.0,
                    }
                ]
            ),
            ([]),
        ],
    )
    def test_create_area_selector_schema(self, areas):
        """Test _create_area_selector_schema function."""
        schema = _create_area_selector_schema(areas)
        assert isinstance(schema, vol.Schema)

        # Validate schema structure
        schema_dict = schema.schema
        assert "selected_option" in schema_dict

        # If areas provided, validate options match
        if areas and len(areas) > 0:
            # Get the selector config
            selector = schema_dict["selected_option"]
            # Schema uses vol.Required wrapper, so we need to access the selector
            # The actual validation happens when schema is used, but we can check structure
            assert selector is not None

    def test_entity_contains_keyword_in_entity_id(self, hass):
        """Test _entity_contains_keyword finds keyword in entity_id."""
        # Create a state
        hass.states.async_set("binary_sensor.test_window_sensor", "off", {})

        # Test that keyword is found in entity_id
        assert _entity_contains_keyword(
            hass, "binary_sensor.test_window_sensor", "window"
        )
        assert not _entity_contains_keyword(
            hass, "binary_sensor.test_window_sensor", "door"
        )

    def test_entity_contains_keyword_in_friendly_name(self, hass):
        """Test _entity_contains_keyword finds keyword in friendly name."""
        # Create a state with friendly name
        hass.states.async_set(
            "binary_sensor.test_sensor_1",
            "off",
            {"friendly_name": "Living Room Window"},
        )

        # Test that keyword is found in friendly name
        assert _entity_contains_keyword(hass, "binary_sensor.test_sensor_1", "window")
        assert _entity_contains_keyword(hass, "binary_sensor.test_sensor_1", "living")
        assert not _entity_contains_keyword(hass, "binary_sensor.test_sensor_1", "door")

    def test_entity_contains_keyword_case_insensitive(self, hass):
        """Test _entity_contains_keyword is case insensitive."""
        # Create a state with mixed case friendly name
        hass.states.async_set(
            "binary_sensor.test_sensor_2",
            "off",
            {"friendly_name": "Front DOOR Sensor"},
        )

        # Test case insensitivity
        assert _entity_contains_keyword(hass, "binary_sensor.test_sensor_2", "door")
        assert _entity_contains_keyword(hass, "binary_sensor.test_sensor_2", "DOOR")
        assert _entity_contains_keyword(hass, "binary_sensor.test_sensor_2", "Door")
        assert _entity_contains_keyword(hass, "binary_sensor.test_sensor_2", "front")

    def test_entity_contains_keyword_no_state(self, hass):
        """Test _entity_contains_keyword handles missing state gracefully."""
        # Test with entity that doesn't exist
        result = _entity_contains_keyword(hass, "binary_sensor.nonexistent", "window")
        assert not result

    def test_get_include_entities(self, hass, entity_registry):
        """Test getting include entities."""
        # Register entities
        entity_registry.async_get_or_create(
            "binary_sensor", "test", "door_1", original_device_class="door"
        )
        entity_registry.async_get_or_create(
            "binary_sensor", "test", "window_1", original_device_class="window"
        )
        entity_registry.async_get_or_create("button", "test", "presence_button")
        entity_registry.async_get_or_create("switch", "test", "appliance_1")

        # Create states
        hass.states.async_set(
            "binary_sensor.test_door_1", "off", {"device_class": "door"}
        )
        hass.states.async_set(
            "binary_sensor.test_window_1", "off", {"device_class": "window"}
        )
        hass.states.async_set("button.test_presence_button", "on")
        hass.states.async_set("switch.test_appliance_1", "off")

        result = get_include_entities(hass)

        assert "door" in result
        assert "window" in result
        assert "appliance" in result
        assert "binary_sensor.test_door_1" in result["door"]
        assert "binary_sensor.test_window_1" in result["window"]
        assert "button" in result
        assert "button.test_presence_button" in result["button"]
        assert "button.test_presence_button" not in result["appliance"]
        assert "switch.test_appliance_1" in result["appliance"]

    def test_get_include_entities_lock_domain(self, hass, entity_registry):
        """Test that all lock.* domain entities are included, unfiltered by device_class.

        Locks (e.g. Nuki smart locks) live in a dedicated ``lock`` domain
        distinct from binary_sensor door/window entities, so they're
        collected by domain the same way cover.* entities are — no
        device_class filtering needed.
        """
        entity_registry.async_get_or_create("lock", "test", "front_door")
        entity_registry.async_get_or_create("lock", "test", "back_door")
        hass.states.async_set("lock.test_front_door", "locked")
        hass.states.async_set("lock.test_back_door", "unlocked")

        result = get_include_entities(hass)

        assert "lock" in result
        assert "lock.test_front_door" in result["lock"]
        assert "lock.test_back_door" in result["lock"]

    def test_get_include_entities_lock_without_registry_entry(self, hass):
        """Locks without a unique_id have no registry entry but must still show up.

        Some MQTT-configured locks never register a unique_id, so they have
        no entity-registry entry at all. Discovery must be driven by
        ``hass.states``, not the registry, or these locks would be silently
        unselectable.
        """
        hass.states.async_set("lock.mqtt_side_door", "unlocked")

        result = get_include_entities(hass)

        assert "lock.mqtt_side_door" in result["lock"]

    def test_get_include_entities_excludes_disabled_lock(self, hass, entity_registry):
        """Disabled lock entities must not be offered for selection."""
        from homeassistant.helpers import entity_registry as er

        entry = entity_registry.async_get_or_create("lock", "test", "disabled_lock")
        entity_registry.async_update_entity(
            entry.entity_id, disabled_by=er.RegistryEntryDisabler.USER
        )
        hass.states.async_set("lock.test_enabled_lock", "locked")

        result = get_include_entities(hass)

        assert "lock.test_disabled_lock" not in result["lock"]
        assert "lock.test_enabled_lock" in result["lock"]

    def test_get_include_entities_custom_binary_input_boolean(
        self, hass, entity_registry
    ):
        """input_boolean helpers are offered as custom binary sensors.

        They are on/off flags (e.g. a "showering" toggle) that live in
        neither the binary_sensor nor the sensor domain. Discovery runs off
        ``hass.states`` so YAML helpers without a registry entry show up too,
        and they are offered only as custom binary inputs, not numeric ones.
        """
        entity_registry.async_get_or_create("input_boolean", "test", "showering")
        hass.states.async_set("input_boolean.test_showering", "off")
        hass.states.async_set("input_boolean.yaml_flag", "on")

        result = get_include_entities(hass)

        assert "input_boolean.test_showering" in result["custom_binary"]
        assert "input_boolean.yaml_flag" in result["custom_binary"]
        assert "input_boolean.test_showering" not in result["custom_numeric"]

    def test_get_include_entities_excludes_disabled_input_boolean(
        self, hass, entity_registry
    ):
        """Disabled input_boolean helpers must not be offered for selection.

        A disabled helper no longer updates, so it can never give evidence,
        even if a stale state still exists. Enabled and YAML-only helpers
        keep showing up.
        """
        from homeassistant.helpers import entity_registry as er

        entry = entity_registry.async_get_or_create(
            "input_boolean", "test", "disabled_flag"
        )
        entity_registry.async_update_entity(
            entry.entity_id, disabled_by=er.RegistryEntryDisabler.USER
        )
        hass.states.async_set(entry.entity_id, "off")
        hass.states.async_set("input_boolean.test_enabled_flag", "off")
        hass.states.async_set("input_boolean.yaml_flag", "on")

        result = get_include_entities(hass)

        assert entry.entity_id not in result["custom_binary"]
        assert "input_boolean.test_enabled_flag" in result["custom_binary"]
        assert "input_boolean.yaml_flag" in result["custom_binary"]

    def test_get_include_entities_without_registry_entry(self, hass, entity_registry):
        """Sensors with no unique_id are offered by what their state says.

        BPS sets its zone counts straight into the state machine, and a YAML
        sensor needs no unique_id, so neither is in the entity registry.
        """
        count = "sensor.bps_zone_lounge"
        hass.states.async_set(count, "2", {"unit_of_measurement": "people"})
        hass.states.async_set("binary_sensor.radar", "on", {"device_class": "presence"})
        hass.states.async_set("binary_sensor.patio", "on", {"device_class": "door"})
        hass.states.async_set("sensor.warmth", "20", {"device_class": "temperature"})
        hass.states.async_set("sensor.weather_wind", "3")
        hass.states.async_set("cover.yaml_blind", "open", {"device_class": "blind"})

        result = get_include_entities(hass)

        assert result["custom_numeric"].count(count) == 1
        assert count in result["custom_binary"]
        assert count in result["wifi_clients"]
        assert count not in result["temperature"]
        assert "binary_sensor.radar" in result["motion"]
        assert "binary_sensor.patio" in result["door"]
        assert "sensor.warmth" in result["temperature"]
        assert "cover.yaml_blind" in result["cover"]
        offered = {entity for found in result.values() for entity in found}
        assert "sensor.weather_wind" not in offered

    def test_get_include_entities_registered_once_and_not_our_own(
        self, hass, entity_registry
    ):
        """Having a state doesn't list a registered sensor twice, or list ours."""
        theirs = entity_registry.async_get_or_create("sensor", "test", "power")
        ours = entity_registry.async_get_or_create("sensor", DOMAIN, "probability")
        for entry in (theirs, ours):
            hass.states.async_set(entry.entity_id, "1")

        result = get_include_entities(hass)

        assert result["custom_numeric"].count(theirs.entity_id) == 1
        assert ours.entity_id not in result["custom_numeric"]

    def test_get_include_entities_window_by_original_device_class(
        self, hass, entity_registry
    ):
        """Test that window sensors are detected by original_device_class.

        This tests the fix for the issue where binary_sensor.window type devices
        with only original_device_class set (not device_class) and without
        'window' in the entity_id were not showing up in the window picker.
        """
        # Register a window sensor with only original_device_class set
        # and an entity_id that doesn't contain "window"
        entity_registry.async_get_or_create(
            "binary_sensor",
            "test",
            "living_room_contact",  # No 'window' in name
            original_device_class="window",  # original_device_class is 'window'
        )

        # Create state without device_class attribute (simulating real sensor)
        hass.states.async_set("binary_sensor.test_living_room_contact", "off", {})

        result = get_include_entities(hass)

        # The entity should appear in the window list because of original_device_class
        assert "window" in result
        assert "binary_sensor.test_living_room_contact" in result["window"]

    def test_get_include_entities_door_by_original_device_class(
        self, hass, entity_registry
    ):
        """Test that door sensors are detected by original_device_class.

        This tests the fix for the issue where binary_sensor.door type devices
        with only original_device_class set (not device_class) and without
        'door' in the entity_id were not showing up in the door picker.
        """
        # Register a door sensor with only original_device_class set
        # and an entity_id that doesn't contain "door"
        entity_registry.async_get_or_create(
            "binary_sensor",
            "test",
            "front_entrance_contact",  # No 'door' in name
            original_device_class="door",  # original_device_class is 'door'
        )

        # Create state without device_class attribute (simulating real sensor)
        hass.states.async_set("binary_sensor.test_front_entrance_contact", "off", {})

        result = get_include_entities(hass)

        # The entity should appear in the door list because of original_device_class
        assert "door" in result
        assert "binary_sensor.test_front_entrance_contact" in result["door"]

    def test_get_include_entities_window_by_friendly_name(self, hass, entity_registry):
        """Test that window sensors are detected by friendly name.

        This tests that entities with 'window' in their friendly name (user-visible name)
        are correctly detected as window sensors, even if the entity_id doesn't contain 'window'.
        """
        # Register a sensor with opening device class and an entity_id without 'window'
        entity_registry.async_get_or_create(
            "binary_sensor",
            "test",
            "contact_sensor_1",  # No 'window' in entity_id
            original_device_class="opening",
        )

        # Create state with friendly name containing 'window'
        hass.states.async_set(
            "binary_sensor.test_contact_sensor_1",
            "off",
            {"friendly_name": "Living Room Window", "device_class": "opening"},
        )

        result = get_include_entities(hass)

        # The entity should appear in the window list because of friendly name
        assert "window" in result
        assert "binary_sensor.test_contact_sensor_1" in result["window"]

    def test_get_include_entities_door_by_friendly_name(self, hass, entity_registry):
        """Test that door sensors are detected by friendly name.

        This tests that entities with 'door' in their friendly name (user-visible name)
        are correctly detected as door sensors, even if the entity_id doesn't contain 'door'.
        """
        # Register a sensor with opening device class and an entity_id without 'door'
        entity_registry.async_get_or_create(
            "binary_sensor",
            "test",
            "contact_sensor_2",  # No 'door' in entity_id
            original_device_class="opening",
        )

        # Create state with friendly name containing 'door'
        hass.states.async_set(
            "binary_sensor.test_contact_sensor_2",
            "off",
            {"friendly_name": "Front Door Sensor", "device_class": "opening"},
        )

        result = get_include_entities(hass)

        # The entity should appear in the door list because of friendly name
        assert "door" in result
        assert "binary_sensor.test_contact_sensor_2" in result["door"]

    def test_get_include_entities_ambiguous_door_window_appears_in_both(
        self, hass, entity_registry
    ):
        """Test that ambiguous sensors appear in both door and window lists.

        When an entity has 'window' in its friendly name but door-like device class,
        it should appear in both lists so the user can choose the correct category.
        This fixes issues with Shelly Door/Window sensors that could only be added
        as window sensors.
        """
        # Register a sensor with door device class
        entity_registry.async_get_or_create(
            "binary_sensor",
            "test",
            "contact_3",
            original_device_class="door",
        )

        # Create state with friendly name containing 'window'
        hass.states.async_set(
            "binary_sensor.test_contact_3",
            "off",
            {"friendly_name": "Bedroom Window Contact", "device_class": "door"},
        )

        result = get_include_entities(hass)

        # The entity should appear in both lists since it matches both criteria
        assert "binary_sensor.test_contact_3" in result["window"]
        assert "binary_sensor.test_contact_3" in result["door"]

    def test_get_include_entities_door_with_door_keyword_in_opening(
        self, hass, entity_registry
    ):
        """Test that entities with 'door' keyword and opening device class are detected as doors.

        This tests the fix for the issue where door entities were only showing up in the
        window dropdown. Entities with 'door' in their name/entity_id and device class
        'opening' should be categorized as door sensors.
        """
        # Register a sensor with opening device class and 'door' in entity_id
        entity_registry.async_get_or_create(
            "binary_sensor",
            "test",
            "front_door_contact",  # Has 'door' in entity_id
            original_device_class="opening",
        )

        # Create state
        hass.states.async_set(
            "binary_sensor.test_front_door_contact",
            "off",
            {"friendly_name": "Front Door Contact", "device_class": "opening"},
        )

        result = get_include_entities(hass)

        # The entity should appear in the door list
        assert "door" in result
        assert "binary_sensor.test_front_door_contact" in result["door"]
        # Should NOT be in window list
        assert "binary_sensor.test_front_door_contact" not in result.get("window", [])

    def test_get_include_entities_door_with_garage_door_class_and_door_keyword(
        self, hass, entity_registry
    ):
        """Test that garage door sensors with 'door' keyword are detected as doors.

        Entities with garage_door device class and 'door' in their name should be
        categorized as door sensors.
        """
        # Register a sensor with garage_door device class
        entity_registry.async_get_or_create(
            "binary_sensor",
            "test",
            "garage_contact",  # No 'door' in entity_id
            original_device_class="garage_door",
        )

        # Create state with friendly name containing 'door'
        hass.states.async_set(
            "binary_sensor.test_garage_contact",
            "off",
            {"friendly_name": "Garage Door Sensor", "device_class": "garage_door"},
        )

        result = get_include_entities(hass)

        # The entity should appear in the door list due to garage_door device class
        assert "door" in result
        assert "binary_sensor.test_garage_contact" in result["door"]
        # Should NOT be in window list
        assert "binary_sensor.test_garage_contact" not in result.get("window", [])

    def test_get_include_entities_door_with_both_keywords(self, hass, entity_registry):
        """Test that entities with both 'door' and 'window' keywords are doors."""
        # Register a sensor with opening device class and both keywords in entity_id
        entity_registry.async_get_or_create(
            "binary_sensor",
            "test",
            "door_window_contact",
            original_device_class="opening",
        )

        # Create state with friendly name containing both keywords
        hass.states.async_set(
            "binary_sensor.test_door_window_contact",
            "off",
            {"friendly_name": "Patio Door Window Sensor", "device_class": "opening"},
        )

        result = get_include_entities(hass)

        # The entity should appear in the door list, not the window list
        assert "door" in result
        assert "binary_sensor.test_door_window_contact" in result["door"]
        assert "binary_sensor.test_door_window_contact" not in result.get("window", [])

    def test_is_weather_entity_by_platform(self):
        """Test that weather entities are detected by platform."""
        # Test known weather platforms
        assert _is_weather_entity("sensor.outdoor_temp", "weather") is True
        assert _is_weather_entity("sensor.temp", "openweathermap") is True
        assert _is_weather_entity("sensor.temp", "met") is True
        assert _is_weather_entity("sensor.temp", "accuweather") is True
        assert _is_weather_entity("sensor.temp", "dwd") is True
        assert _is_weather_entity("sensor.temp", "dwd_weather") is True

        # Test non-weather platforms
        assert _is_weather_entity("sensor.room_temp", "zha") is False
        assert _is_weather_entity("sensor.room_temp", "mqtt") is False
        assert _is_weather_entity("sensor.room_temp", "esphome") is False
        assert _is_weather_entity("sensor.bedroom_temp", "ecobee") is False

    def test_is_weather_entity_by_keyword(self):
        """Test that weather entities are detected by entity_id keywords."""
        # Test weather-related keywords in entity_id
        assert _is_weather_entity("sensor.weather_temperature", None) is True
        assert _is_weather_entity("sensor.forecast_humidity", None) is True

        # "outdoor" is intentionally NOT a keyword - too generic
        # Users may have legitimate outdoor sensors (porch, patio) they want to use
        assert _is_weather_entity("sensor.outdoor_pressure", None) is False
        assert (
            _is_weather_entity("sensor.ecobee_outdoor_temperature", "ecobee") is False
        )

        # Test non-weather entity_ids
        assert _is_weather_entity("sensor.living_room_temperature", None) is False
        assert _is_weather_entity("sensor.bedroom_humidity", None) is False
        assert (
            _is_weather_entity("sensor.ecobee_bedroom_temperature", "ecobee") is False
        )

    def test_get_include_entities_excludes_weather_sensors(self, hass, entity_registry):
        """Test that weather sensors are excluded from environmental entities."""
        # Register weather temperature sensor (should be excluded)
        entity_registry.async_get_or_create(
            "sensor",
            "weather",
            "outdoor_temp",
            original_device_class="temperature",
        )
        # Register room temperature sensor (should be included)
        entity_registry.async_get_or_create(
            "sensor",
            "zha",
            "living_room_temp",
            original_device_class="temperature",
        )
        # Register weather humidity sensor (should be excluded)
        entity_registry.async_get_or_create(
            "sensor",
            "openweathermap",
            "outdoor_humidity",
            original_device_class="humidity",
        )
        # Register room humidity sensor (should be included)
        entity_registry.async_get_or_create(
            "sensor",
            "mqtt",
            "bathroom_humidity",
            original_device_class="humidity",
        )

        result = get_include_entities(hass)

        # Check that weather sensors are excluded
        assert "sensor.weather_outdoor_temp" not in result.get("temperature", [])
        assert "sensor.openweathermap_outdoor_humidity" not in result.get(
            "humidity", []
        )

        # Check that room sensors are included
        assert "sensor.zha_living_room_temp" in result["temperature"]
        assert "sensor.mqtt_bathroom_humidity" in result["humidity"]

    def test_get_include_entities_excludes_area_occupancy_motion(
        self, hass, entity_registry
    ):
        """Test that area occupancy sensors are excluded from motion list."""
        # Register an area_occupancy sensor (should be excluded)
        entity_registry.async_get_or_create(
            "binary_sensor",
            DOMAIN,
            "living_room_occupancy",
            original_device_class="occupancy",
        )
        # Register external motion sensor (should be included)
        entity_registry.async_get_or_create(
            "binary_sensor",
            "zha",
            "motion_sensor",
            original_device_class="motion",
        )
        # Register external occupancy sensor (should be included)
        entity_registry.async_get_or_create(
            "binary_sensor",
            "mqtt",
            "room_occupancy",
            original_device_class="occupancy",
        )
        # Register external presence sensor (should be included)
        entity_registry.async_get_or_create(
            "binary_sensor",
            "ble_monitor",
            "person_presence",
            original_device_class="presence",
        )

        result = get_include_entities(hass)

        # Check that our own sensors are excluded
        assert f"binary_sensor.{DOMAIN}_living_room_occupancy" not in result["motion"]

        # Check that external sensors are included
        assert "binary_sensor.zha_motion_sensor" in result["motion"]
        assert "binary_sensor.mqtt_room_occupancy" in result["motion"]
        assert "binary_sensor.ble_monitor_person_presence" in result["motion"]

    def test_get_include_entities_excludes_area_occupancy_wifi_clients(
        self, hass, entity_registry
    ):
        """Wi-Fi client selector must exclude this integration's own sensors.

        The selector has no device_class to filter by, so it would otherwise
        offer this integration's own probability/priors/decay output sensors
        for selection -- feeding them back in as WIFI_CLIENTS evidence would
        create a feedback loop.
        """
        # Register an area_occupancy output sensor (should be excluded)
        entity_registry.async_get_or_create(
            "sensor",
            DOMAIN,
            "living_room_probability",
        )
        # Register an external client-count sensor (should be included)
        entity_registry.async_get_or_create(
            "sensor",
            "unifi",
            "guest_ssid_clients",
        )

        result = get_include_entities(hass)

        assert f"sensor.{DOMAIN}_living_room_probability" not in result["wifi_clients"]
        assert "sensor.unifi_guest_ssid_clients" in result["wifi_clients"]

    def test_get_include_entities_custom_has_no_domain_filter(
        self, hass, entity_registry
    ):
        """Custom sensor selectors must accept entities every typed section rejects.

        The whole point of #531 is supporting entities with no device_class
        that fit no other section -- e.g. an MQTT/HASS.Agent sensor. Unlike
        every other selector, no device_class filtering is applied at all.
        """
        # An entity with no recognizable device_class -- appliance/motion/etc
        # selectors would all reject this.
        entity_registry.async_get_or_create(
            "sensor",
            "hassagent",
            "pc_active_window",
        )
        # A binary_sensor with no recognizable device_class either.
        entity_registry.async_get_or_create(
            "binary_sensor",
            "mqtt",
            "custom_flag",
        )
        # This integration's own output sensor must still be excluded.
        entity_registry.async_get_or_create(
            "sensor",
            DOMAIN,
            "living_room_probability",
        )

        result = get_include_entities(hass)

        assert "sensor.hassagent_pc_active_window" in result["custom_binary"]
        assert "sensor.hassagent_pc_active_window" in result["custom_numeric"]
        assert "binary_sensor.mqtt_custom_flag" in result["custom_binary"]
        assert f"sensor.{DOMAIN}_living_room_probability" not in result["custom_binary"]
        assert (
            f"sensor.{DOMAIN}_living_room_probability" not in result["custom_numeric"]
        )

    def test_wizard_steps_always_include_advanced_fields(self, hass, entity_registry):
        """Test that the former advanced-mode fields are always in the schema.

        show_advanced_options gating was removed (deprecated in HA, removal
        2027.6), so these fields must be present unconditionally in the
        wizard step schemas users actually see.
        """

        def field_names(schema_dict):
            return {getattr(key, "schema", None) for key in schema_dict}

        motion_fields = field_names(_create_motion_step_schema(hass))
        assert CONF_MOTION_PROB_GIVEN_TRUE in motion_fields
        assert CONF_MOTION_PROB_GIVEN_FALSE in motion_fields

        behavior_fields = field_names(_create_behavior_step_schema())
        assert CONF_DECAY_HALF_LIFE in behavior_fields
        assert CONF_MIN_PRIOR_OVERRIDE in behavior_fields


class TestAreaOccupancyConfigFlow:
    """Test AreaOccupancyConfigFlow class."""

    @pytest.mark.parametrize(
        ("areas", "user_input", "expected_step_id", "expected_type", "patch_type"),
        [
            ([], None, "area_basics", FlowResultType.FORM, None),  # auto-start wizard
            (
                [
                    {
                        CONF_AREA_ID: "living_room",
                        CONF_PURPOSE: "social",
                        CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
                    }
                ],
                None,
                "user",
                FlowResultType.MENU,
                None,
            ),  # show menu
        ],
    )
    async def test_async_step_user_scenarios(
        self,
        hass: HomeAssistant,
        config_flow_flow,
        setup_area_registry: dict[str, str],
        areas,
        user_input,
        expected_step_id,
        expected_type,
        patch_type,
    ):
        """Test async_step_user with various scenarios."""
        # Replace hardcoded area IDs with actual area IDs from registry
        living_room_area_id = setup_area_registry.get("Living Room", "living_room")
        for area in areas:
            if area.get(CONF_AREA_ID) == "living_room":
                area[CONF_AREA_ID] = living_room_area_id

        # Set up areas
        config_flow_flow._areas = areas

        if patch_type == "schema":
            result = await config_flow_flow.async_step_user(user_input)
        elif patch_type == "unique_id":
            with (
                patch.object(
                    config_flow_flow, "async_set_unique_id", new_callable=AsyncMock
                ),
                patch.object(config_flow_flow, "_abort_if_unique_id_configured"),
            ):
                result = await config_flow_flow.async_step_user(user_input)
        else:
            result = await config_flow_flow.async_step_user(user_input)

        assert result.get("type") == expected_type
        if expected_step_id:
            assert result.get("step_id") == expected_step_id
        if expected_type == FlowResultType.CREATE_ENTRY:
            assert result.get("title") == "Area Occupancy Detection"
            assert result.get("subentries")
        elif expected_step_id == "user" and expected_type == FlowResultType.FORM:
            assert "data_schema" in result
        elif expected_step_id == "user" and expected_type == FlowResultType.MENU:
            assert "menu_options" in result
        elif expected_step_id == "area_action":
            # _area_being_edited now stores area ID, not name
            assert config_flow_flow._area_being_edited == living_room_area_id

    async def test_async_step_area_action_shows_menu(
        self,
        config_flow_flow,
        config_flow_sample_area,
        setup_area_registry: dict[str, str],
    ):
        """Test async_step_area_action shows a menu with edit/remove/cancel options."""
        living_room_area_id = config_flow_sample_area[CONF_AREA_ID]
        config_flow_flow._areas = [config_flow_sample_area]
        config_flow_flow._area_being_edited = living_room_area_id

        result = await config_flow_flow.async_step_area_action()

        assert result.get("type") == FlowResultType.MENU
        assert result.get("step_id") == "area_action"
        assert "edit_area" in result.get("menu_options", [])
        assert "remove_area_confirm" in result.get("menu_options", [])
        assert "cancel_area_action" in result.get("menu_options", [])

    async def test_async_step_edit_area(
        self,
        config_flow_flow,
        config_flow_sample_area,
        setup_area_registry: dict[str, str],
    ):
        """Test edit_area step prepares edit state."""
        living_room_area_id = config_flow_sample_area[CONF_AREA_ID]
        config_flow_flow._areas = [config_flow_sample_area]
        config_flow_flow._area_being_edited = living_room_area_id

        result = await config_flow_flow.async_step_edit_area()
        assert result.get("step_id") == "area_basics"
        assert config_flow_flow._area_being_edited == living_room_area_id

    async def test_async_step_remove_area_confirm(
        self,
        config_flow_flow,
        config_flow_sample_area,
        setup_area_registry: dict[str, str],
    ):
        """Test remove_area_confirm step sets up removal state."""
        living_room_area_id = config_flow_sample_area[CONF_AREA_ID]
        config_flow_flow._areas = [config_flow_sample_area]
        config_flow_flow._area_being_edited = living_room_area_id

        result = await config_flow_flow.async_step_remove_area_confirm()
        assert result.get("step_id") == "remove_area"
        assert config_flow_flow._area_to_remove == living_room_area_id

    async def test_async_step_cancel_area_action(
        self,
        config_flow_flow,
        config_flow_sample_area,
        setup_area_registry: dict[str, str],
    ):
        """Test cancel_area_action clears state and returns to menu."""
        living_room_area_id = config_flow_sample_area[CONF_AREA_ID]
        config_flow_flow._areas = [config_flow_sample_area]
        config_flow_flow._area_being_edited = living_room_area_id

        result = await config_flow_flow.async_step_cancel_area_action()
        assert result.get("type") == FlowResultType.MENU
        assert config_flow_flow._area_being_edited is None

    async def test_wizard_edit_mode_initializes_draft(
        self, config_flow_flow, setup_area_registry: dict[str, str]
    ):
        """Test that the wizard initializes draft with existing config in edit mode."""
        living_room_area_id = setup_area_registry.get("Living Room", "living_room")
        area_config = create_area_config(
            name="Living Room",
            motion_sensors=["binary_sensor.motion1"],
        )
        area_config[CONF_AREA_ID] = living_room_area_id
        config_flow_flow._areas = [area_config]
        config_flow_flow._area_being_edited = living_room_area_id

        # Initialize wizard - should populate draft from existing config
        result = await config_flow_flow.async_step_area_config()

        assert result.get("step_id") == "area_basics"
        assert (
            config_flow_flow._area_config_draft.get(CONF_AREA_ID) == living_room_area_id
        )
        assert config_flow_flow._area_config_draft.get(CONF_MOTION_SENSORS) == [
            "binary_sensor.motion1"
        ]

    @pytest.mark.parametrize(
        (
            "area_being_edited",
            "area_to_remove",
            "step_method",
            "expected_step_id",
        ),
        [
            (None, None, "async_step_area_action", "user"),
            ("NonExistent", None, "async_step_area_action", "user"),
            (None, None, "async_step_remove_area", "user"),
        ],
        ids=["no_area", "area_not_found", "remove_no_area"],
    )
    async def test_config_flow_edge_cases(
        self,
        config_flow_flow,
        area_being_edited,
        area_to_remove,
        step_method,
        expected_step_id,
    ):
        """Test config flow edge cases."""
        config_flow_flow._areas = [create_area_config(name="Test")]
        config_flow_flow._area_being_edited = area_being_edited
        config_flow_flow._area_to_remove = area_to_remove

        method = getattr(config_flow_flow, step_method)
        result = await method()
        if expected_step_id == "user":
            assert result.get("type") == FlowResultType.MENU
        else:
            assert result.get("type") == FlowResultType.FORM
        assert result.get("step_id") == expected_step_id

    async def test_config_flow_remove_area_shows_menu(
        self,
        config_flow_flow,
        setup_area_registry: dict[str, str],
    ):
        """Test config flow remove area shows confirmation menu."""
        living_room_area_id = setup_area_registry.get("Living Room", "living_room")
        area_config = create_area_config(
            name="Living Room",
            motion_sensors=["binary_sensor.motion1"],
        )
        area_config[CONF_AREA_ID] = living_room_area_id
        config_flow_flow._areas = [area_config]
        config_flow_flow._area_to_remove = living_room_area_id

        result = await config_flow_flow.async_step_remove_area()
        assert result.get("type") == FlowResultType.MENU
        assert result.get("step_id") == "remove_area"
        assert "confirm_remove_area" in result.get("menu_options", [])
        assert "cancel_remove_area" in result.get("menu_options", [])

    async def test_config_flow_confirm_remove_last_area_aborts(
        self,
        config_flow_flow,
        setup_area_registry: dict[str, str],
    ):
        """Test confirming removal of the last area aborts."""
        living_room_area_id = setup_area_registry.get("Living Room", "living_room")
        area_config = create_area_config(
            name="Living Room",
            motion_sensors=["binary_sensor.motion1"],
        )
        area_config[CONF_AREA_ID] = living_room_area_id
        config_flow_flow._areas = [area_config]
        config_flow_flow._area_to_remove = living_room_area_id

        result = await config_flow_flow.async_step_confirm_remove_area()
        assert result.get("type") == FlowResultType.ABORT
        assert result.get("reason") == "cannot_remove_last_area"

    async def test_config_flow_cancel_remove_area(
        self,
        config_flow_flow,
        setup_area_registry: dict[str, str],
    ):
        """Test cancelling area removal clears state and returns to user menu."""
        living_room_area_id = setup_area_registry.get("Living Room", "living_room")
        area_config = create_area_config(name="Living Room")
        area_config[CONF_AREA_ID] = living_room_area_id
        config_flow_flow._area_to_remove = living_room_area_id
        config_flow_flow._areas = [area_config]

        result = await config_flow_flow.async_step_cancel_remove_area()
        assert result.get("type") == FlowResultType.MENU
        assert result.get("step_id") == "user"
        assert config_flow_flow._area_to_remove is None


class TestConfigFlowIntegration:
    """Test config flow integration scenarios."""

    async def test_complete_config_flow(
        self,
        config_flow_flow,
        setup_area_registry: dict[str, str],
    ):
        """Test complete configuration flow through all wizard steps."""
        expected_area_id = setup_area_registry.get("Living Room", "living_room")

        # Step 1: Auto-starts wizard when no areas exist
        result1 = await config_flow_flow.async_step_user()
        assert result1.get("type") == FlowResultType.FORM
        assert result1.get("step_id") == "area_basics"

        # Step 2: Submit basics (area + purpose)
        result2 = await config_flow_flow.async_step_area_basics(
            {CONF_AREA_ID: expected_area_id, CONF_PURPOSE: "social"}
        )
        assert result2.get("type") == FlowResultType.FORM
        assert result2.get("step_id") == "area_motion"

        # Step 3: Submit motion sensors
        result3 = await config_flow_flow.async_step_area_motion(
            {CONF_MOTION_SENSORS: ["binary_sensor.motion1"]}
        )
        assert result3.get("type") == FlowResultType.FORM
        assert result3.get("step_id") == "area_sensors"

        # Step 4: Submit additional sensors (empty sections)
        result4 = await config_flow_flow.async_step_area_sensors(
            {
                "windows_and_doors": {},
                "media": {},
                "appliances": {},
                "environmental": {},
                "power": {},
                "wifi_clients": {},
            }
        )
        assert result4.get("type") == FlowResultType.FORM
        assert result4.get("step_id") == "area_behavior"

        # Step 5: Submit behavior parameters
        result5 = await config_flow_flow.async_step_area_behavior(
            {CONF_THRESHOLD: 60, CONF_DECAY_ENABLED: True, CONF_WASP_ENABLED: False}
        )
        assert result5.get("type") == FlowResultType.MENU
        assert result5.get("step_id") == "user"  # Returns to menu

        # Step 6: Finish setup
        with (
            patch.object(
                config_flow_flow, "async_set_unique_id", new_callable=AsyncMock
            ),
            patch.object(config_flow_flow, "_abort_if_unique_id_configured"),
        ):
            result6 = await config_flow_flow.async_step_finish_setup()

            assert result6.get("type") == FlowResultType.CREATE_ENTRY
            assert result6.get("title") == "Area Occupancy Detection"

            # Each area is created as a config subentry, not a list entry
            assert result6.get("data") == {}
            subentries = result6.get("subentries", [])
            assert len(subentries) == 1
            area_data = dict(subentries[0]["data"])
            assert subentries[0]["subentry_type"] == SUBENTRY_TYPE_AREA
            assert subentries[0]["unique_id"] == expected_area_id
            assert area_data.get(CONF_AREA_ID) == expected_area_id
            assert area_data.get(CONF_MOTION_SENSORS) == ["binary_sensor.motion1"]
            assert area_data.get(CONF_THRESHOLD) == 60

    async def test_wizard_rejects_custom_sensor_errors_on_the_sensor_step(
        self,
        config_flow_flow: AreaOccupancyConfigFlow,
        setup_area_registry: dict[str, str],
    ) -> None:
        """An inverted custom range stops the sensor step, not a later one.

        Caught later, on the behavior step, the error is keyed on a field that
        step does not show, so the form re-renders with no visible message.
        """
        await config_flow_flow.async_step_user()
        await config_flow_flow.async_step_area_basics(
            {
                CONF_AREA_ID: setup_area_registry.get("Living Room", "living_room"),
                CONF_PURPOSE: "social",
            }
        )
        await config_flow_flow.async_step_area_motion(
            {CONF_MOTION_SENSORS: ["binary_sensor.motion1"]}
        )

        result = await config_flow_flow.async_step_area_sensors(
            {
                "custom": {
                    CONF_CUSTOM_NUMERIC_SENSORS: ["sensor.counter"],
                    CONF_CUSTOM_NUMERIC_ACTIVE_MIN: 10.0,
                    CONF_CUSTOM_NUMERIC_ACTIVE_MAX: 2.0,
                },
            }
        )

        assert result.get("step_id") == "area_sensors"
        assert result.get("errors") == {
            CONF_CUSTOM_NUMERIC_SENSORS: "custom_numeric_range_invalid"
        }

    async def test_complete_config_flow_with_lock_sensors(
        self,
        config_flow_flow,
        setup_area_registry: dict[str, str],
    ):
        """Test the wizard persists CONF_LOCK_SENSORS/CONF_LOCK_ACTIVE_STATE (#516)."""
        expected_area_id = setup_area_registry.get("Living Room", "living_room")

        await config_flow_flow.async_step_user()
        await config_flow_flow.async_step_area_basics(
            {CONF_AREA_ID: expected_area_id, CONF_PURPOSE: "social"}
        )
        await config_flow_flow.async_step_area_motion(
            {CONF_MOTION_SENSORS: ["binary_sensor.motion1"]}
        )

        result4 = await config_flow_flow.async_step_area_sensors(
            {
                "windows_and_doors": {
                    CONF_LOCK_SENSORS: ["lock.front_door"],
                    CONF_LOCK_ACTIVE_STATE: "unlocked",
                },
                "media": {},
                "appliances": {},
                "environmental": {},
                "power": {},
            }
        )
        assert result4.get("type") == FlowResultType.FORM
        assert result4.get("step_id") == "area_behavior"

        await config_flow_flow.async_step_area_behavior(
            {CONF_THRESHOLD: 60, CONF_DECAY_ENABLED: True, CONF_WASP_ENABLED: False}
        )

        with (
            patch.object(
                config_flow_flow, "async_set_unique_id", new_callable=AsyncMock
            ),
            patch.object(config_flow_flow, "_abort_if_unique_id_configured"),
        ):
            result6 = await config_flow_flow.async_step_finish_setup()

            assert result6.get("type") == FlowResultType.CREATE_ENTRY
            area_data = dict(result6["subentries"][0]["data"])
            assert area_data.get(CONF_LOCK_SENSORS) == ["lock.front_door"]
            assert area_data.get(CONF_LOCK_ACTIVE_STATE) == "unlocked"

    async def test_config_flow_with_existing_entry(
        self, config_flow_flow, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ):
        """Test config flow when entry already exists."""
        hass.data = {}

        # Use actual area ID from registry
        living_room_area_id = setup_area_registry.get("Living Room", "living_room")

        # When finish setup is selected, it should check for existing entry
        area_config = create_area_config(
            name="Living Room",
            motion_sensors=["binary_sensor.motion1"],
        )
        # Update to use actual area ID from registry
        area_config[CONF_AREA_ID] = living_room_area_id
        config_flow_flow._areas = [area_config]

        with (
            patch.object(
                config_flow_flow, "async_set_unique_id", new_callable=AsyncMock
            ),
            patch.object(
                config_flow_flow,
                "_abort_if_unique_id_configured",
                side_effect=AbortFlow("already_configured"),
            ),
            pytest.raises(AbortFlow, match="already_configured"),
        ):
            # AbortFlow should propagate, but it's caught and shown as error
            await config_flow_flow.async_step_finish_setup()

    async def test_config_flow_user_area_not_found(self, config_flow_flow):
        """Test config flow manage areas step when selected area is not found."""
        flow = config_flow_flow
        flow._areas = [create_area_config(name="Living Room")]

        user_input = {"selected_option": f"{CONF_OPTION_PREFIX_AREA}NonExistent"}
        result = await flow.async_step_manage_areas(user_input)
        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "manage_areas"
        assert "errors" in result
        assert "base" in result["errors"]

    @pytest.mark.parametrize(
        ("areas", "mock_validate_return", "expected_has_errors"),
        [
            ([], None, True),  # no_areas
            (
                [create_area_config(name="Living Room", motion_sensors=[])],
                None,
                True,
            ),  # validation_error (returns errors from real validate)
            (
                [create_area_config(name="Living Room")],
                {"base": "unknown"},
                True,
            ),  # forced_error
        ],
    )
    async def test_config_flow_user_finish_setup_errors(
        self, config_flow_flow, areas, mock_validate_return, expected_has_errors
    ):
        """Test config flow finish setup with various error scenarios."""
        flow = config_flow_flow
        flow._areas = areas

        with (
            patch.object(flow, "async_set_unique_id", new_callable=AsyncMock),
            patch.object(flow, "_abort_if_unique_id_configured"),
        ):
            if mock_validate_return is not None:
                with patch.object(
                    flow, "_validate_config", return_value=mock_validate_return
                ):
                    result = await flow.async_step_finish_setup()
            else:
                result = await flow.async_step_finish_setup()

            # If validation fails, it returns to user menu (or form if no areas)
            if not areas:
                assert result["type"] == FlowResultType.FORM
                assert result["step_id"] == "area_basics"
            else:
                assert result["type"] == FlowResultType.MENU
                assert result["step_id"] == "user"

    async def test_error_recovery_in_config_flow(
        self, config_flow_flow, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ):
        """Test error recovery in config flow via wizard steps."""
        living_room_area_id = setup_area_registry.get("Living Room", "living_room")

        # Initialize wizard
        config_flow_flow._init_area_wizard()

        # Step 1: Submit basics
        result1 = await config_flow_flow.async_step_area_basics(
            {CONF_AREA_ID: living_room_area_id, CONF_PURPOSE: "social"}
        )
        assert result1.get("type") == FlowResultType.FORM
        assert result1.get("step_id") == "area_motion"

        # Step 2: Submit invalid motion (empty sensors) - should show error
        result2 = await config_flow_flow.async_step_area_motion(
            {CONF_MOTION_SENSORS: []}
        )
        assert result2.get("type") == FlowResultType.FORM
        assert result2.get("step_id") == "area_motion"
        assert "errors" in result2

        # Step 2 retry: Submit valid motion sensors
        result3 = await config_flow_flow.async_step_area_motion(
            {CONF_MOTION_SENSORS: ["binary_sensor.motion1"]}
        )
        assert result3.get("type") == FlowResultType.FORM
        assert result3.get("step_id") == "area_sensors"

    async def test_schema_generation_with_entities(self, hass):
        """Test schema generation with available entities."""
        with patch(
            "custom_components.area_occupancy.config_flow.get_include_entities"
        ) as mock_get_entities:
            mock_get_entities.return_value = {
                "appliance": ["binary_sensor.motion1", "binary_sensor.door1"],
                "window": ["binary_sensor.window1"],
                "door": ["binary_sensor.door1"],
                "cover": ["cover.blinds1"],
                "temperature": ["sensor.temp1"],
                "humidity": ["sensor.humidity1"],
                "pressure": ["sensor.pressure1"],
                "air_quality": ["sensor.aqi1"],
                "pm25": ["sensor.pm25_1"],
                "pm10": ["sensor.pm10_1"],
                "motion": ["binary_sensor.motion1"],
            }
            schema_dict = _create_motion_step_schema(hass)
            assert isinstance(schema_dict, dict)
            assert len(schema_dict) > 0


#: The global settings the options flow always submits, whatever else it holds.
GLOBAL_SETTINGS_INPUT = {CONF_SLEEP_START: "23:00:00", CONF_SLEEP_END: "07:00:00"}


class TestGlobalSettingsAwayModeEntity:
    """The away mode entity field of the global settings schema."""

    @pytest.mark.parametrize(
        "entity_id",
        ["input_boolean.vacation", "binary_sensor.house_empty", "switch.away"],
    )
    def test_accepts_boolean_entities(self, entity_id: str) -> None:
        """Toggles, binary sensors and switches can all say the household is away."""
        result = create_global_settings_schema({})(
            {**GLOBAL_SETTINGS_INPUT, CONF_AWAY_MODE_ENTITY: entity_id}
        )

        assert result[CONF_AWAY_MODE_ENTITY] == entity_id

    @pytest.mark.parametrize(
        "entity_id", ["light.kitchen", "person.alex", "sensor.outdoor_temperature"]
    )
    def test_rejects_other_entities(self, entity_id: str) -> None:
        """Only entities with an on/off state can be chosen."""
        with pytest.raises(vol.Invalid):
            create_global_settings_schema({})(
                {**GLOBAL_SETTINGS_INPUT, CONF_AWAY_MODE_ENTITY: entity_id}
            )

    def test_is_optional(self) -> None:
        """Leaving it out is valid and stores nothing: person tracking decides."""
        result = create_global_settings_schema({})(GLOBAL_SETTINGS_INPUT)

        assert CONF_AWAY_MODE_ENTITY not in result


class TestAreaOccupancyOptionsFlow:
    """Test AreaOccupancyOptionsFlow class."""

    async def test_options_flow_init_menu(
        self, config_flow_options_flow, config_flow_mock_config_entry_with_areas
    ) -> None:
        """Test options flow init returns menu."""
        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas

        result = await flow.async_step_init()
        assert result["type"] == FlowResultType.MENU
        assert result["step_id"] == "init"
        assert "menu_options" in result
        assert "add_area" in result["menu_options"]
        assert "manage_areas" in result["menu_options"]
        assert "global_settings" in result["menu_options"]
        assert "manage_people" in result["menu_options"]

    async def test_options_flow_global_settings_save(
        self,
        hass: HomeAssistant,
        config_flow_options_flow,
        config_flow_mock_config_entry_with_areas,
    ):
        """Test that global settings are actually saved."""
        from custom_components.area_occupancy.const import (
            CONF_SENSOR_PRECISION,
            CONF_SLEEP_END,
            CONF_SLEEP_START,
        )

        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas

        # Set initial options
        hass.config_entries.async_update_entry(
            flow.config_entry,
            options={
                CONF_SLEEP_START: "22:00:00",
                CONF_SLEEP_END: "07:00:00",
                CONF_SENSOR_PRECISION: 2,
            },
        )

        # Update global settings
        user_input = {
            CONF_SLEEP_START: "23:00:00",
            CONF_SLEEP_END: "08:00:00",
            CONF_SENSOR_PRECISION: 1.0,  # Float value to test vol.Coerce(int)
        }

        result = await flow.async_step_global_settings(user_input)
        assert result["type"] == FlowResultType.CREATE_ENTRY

        # Verify settings were saved
        result_data = result["data"]
        assert result_data[CONF_SLEEP_START] == "23:00:00"
        assert result_data[CONF_SLEEP_END] == "08:00:00"
        assert result_data[CONF_SENSOR_PRECISION] == 1
        assert isinstance(result_data[CONF_SENSOR_PRECISION], int)

    async def test_options_flow_keeps_carried_devices(
        self,
        hass: HomeAssistant,
        config_flow_options_flow,
        config_flow_mock_config_entry_with_areas,
    ):
        """The flow doesn't know the ticked devices and must not drop them (#1075)."""
        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas
        hass.config_entries.async_update_entry(
            flow.config_entry, options={"carried_devices": ["abc123"]}
        )

        result = await flow.async_step_global_settings(dict(GLOBAL_SETTINGS_INPUT))
        assert result["data"]["carried_devices"] == ["abc123"]

        person = {
            "person_entity": "person.sam",
            "sleep_sensors": ["binary_sensor.sam_asleep"],
            "sleep_area_id": "bedroom",
        }
        with patch.object(hass.config_entries, "async_reload"):
            result = await flow.async_step_person_config(person)
            await hass.async_block_till_done()
        assert result["data"]["carried_devices"] == ["abc123"]

    async def test_options_flow_global_settings_save_away_mode_entity(
        self,
        config_flow_options_flow,
        config_flow_mock_config_entry_with_areas,
    ):
        """An away mode entity chosen in global settings is stored in the options."""
        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas

        result = await flow.async_step_global_settings(
            {**GLOBAL_SETTINGS_INPUT, CONF_AWAY_MODE_ENTITY: "input_boolean.vacation"}
        )

        assert result["type"] == FlowResultType.CREATE_ENTRY
        assert result["data"][CONF_AWAY_MODE_ENTITY] == "input_boolean.vacation"

    async def test_options_flow_global_settings_clears_away_mode_entity(
        self,
        hass: HomeAssistant,
        config_flow_options_flow,
        config_flow_mock_config_entry_with_areas,
    ):
        """Emptying the field removes the stored entity instead of keeping it.

        A cleared optional field is left out of the submitted input, and
        merging the input over the old options cannot remove a key.
        """
        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas
        hass.config_entries.async_update_entry(
            flow.config_entry,
            options={
                **GLOBAL_SETTINGS_INPUT,
                CONF_AWAY_MODE_ENTITY: "input_boolean.vacation",
            },
        )

        result = await flow.async_step_global_settings(GLOBAL_SETTINGS_INPUT)

        assert result["type"] == FlowResultType.CREATE_ENTRY
        assert CONF_AWAY_MODE_ENTITY not in result["data"]
        assert result["data"][CONF_SLEEP_START] == "23:00:00"

    async def test_options_flow_global_settings_form_shows_away_mode_entity(
        self,
        hass: HomeAssistant,
        config_flow_options_flow,
        config_flow_mock_config_entry_with_areas,
    ):
        """The form is filled in with the entity currently stored, empty otherwise."""
        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas

        def suggested(result) -> Any:
            field = next(
                key
                for key in result["data_schema"].schema
                if key == CONF_AWAY_MODE_ENTITY
            )
            return field.description["suggested_value"]

        hass.config_entries.async_update_entry(flow.config_entry, options={})
        result = await flow.async_step_global_settings()
        assert result["type"] == FlowResultType.FORM
        assert suggested(result) is None

        hass.config_entries.async_update_entry(
            flow.config_entry,
            options={CONF_AWAY_MODE_ENTITY: "input_boolean.vacation"},
        )
        result = await flow.async_step_global_settings()
        assert suggested(result) == "input_boolean.vacation"

    async def test_options_flow_area_action_menu_includes_reset_learning(
        self,
        config_flow_options_flow,
        config_flow_mock_config_entry_with_areas,
    ) -> None:
        """area_action menu surfaces ``reset_learning_confirm`` alongside edit/remove."""
        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas

        areas = flow._get_areas_from_config()
        assert areas, "fixture should have at least one configured area"
        flow._area_being_edited = areas[0][CONF_AREA_ID]

        result = await flow.async_step_area_action()
        assert result.get("type") == FlowResultType.MENU
        assert result.get("step_id") == "area_action"
        menu_options = result.get("menu_options", [])
        assert "edit_area" in menu_options
        assert "reset_learning_confirm" in menu_options
        assert "remove_area_confirm" in menu_options

    async def test_options_flow_reset_learning_confirm_shows_yes_no(
        self,
        config_flow_options_flow,
        config_flow_mock_config_entry_with_areas,
    ) -> None:
        """``reset_learning_confirm`` advances to the yes/no menu."""
        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas

        areas = flow._get_areas_from_config()
        flow._area_being_edited = areas[0][CONF_AREA_ID]

        result = await flow.async_step_reset_learning_confirm()
        assert result.get("type") == FlowResultType.MENU
        assert result.get("step_id") == "reset_learning"
        menu_options = result.get("menu_options", [])
        assert "confirm_reset_learning" in menu_options
        assert "cancel_reset_learning" in menu_options
        # State has moved from "being_edited" to "to_reset"
        assert flow._area_to_reset == areas[0][CONF_AREA_ID]

    async def test_options_flow_cancel_reset_learning_returns_to_area_action(
        self,
        config_flow_options_flow,
        config_flow_mock_config_entry_with_areas,
    ) -> None:
        """Cancelling the reset returns to the area_action menu and clears state."""
        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas

        areas = flow._get_areas_from_config()
        area_id = areas[0][CONF_AREA_ID]
        flow._area_to_reset = area_id

        result = await flow.async_step_cancel_reset_learning()
        assert result.get("type") == FlowResultType.MENU
        assert result.get("step_id") == "area_action"
        assert flow._area_to_reset is None
        # The user should land back on the same area they were managing.
        assert flow._area_being_edited == area_id

    async def test_options_flow_confirm_reset_learning_calls_purge_helper(
        self,
        config_flow_options_flow,
        config_flow_mock_config_entry_with_areas,
    ) -> None:
        """Confirm step delegates to async_purge_area_data and returns to area_action."""
        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas

        areas = flow._get_areas_from_config()
        area_id = areas[0][CONF_AREA_ID]
        flow._area_to_reset = area_id

        # Stub coordinator + area lookup; the helper itself is mocked so we
        # don't need a real DB. Only the orchestration in the step matters.
        fake_area = Mock()
        fake_area.config.area_id = area_id
        fake_coordinator = Mock()
        fake_coordinator.areas = {"Living Room": fake_area}
        flow.config_entry.runtime_data = fake_coordinator

        with (
            patch(
                "custom_components.area_occupancy.service._find_area_by_area_id",
                return_value=("Living Room", fake_area),
            ),
            patch(
                "custom_components.area_occupancy.service.async_purge_area_data",
                new=AsyncMock(return_value={"area_id": area_id, "entities_deleted": 7}),
            ) as mock_purge,
        ):
            result = await flow.async_step_confirm_reset_learning()

        mock_purge.assert_awaited_once_with(
            flow.hass,
            fake_coordinator,
            "Living Room",
            fake_area,
        )
        # Returns the user to the area_action menu (still managing the area).
        assert result.get("type") == FlowResultType.MENU
        assert result.get("step_id") == "area_action"
        assert flow._area_to_reset is None
        assert flow._area_being_edited == area_id

    async def test_options_flow_confirm_reset_learning_aborts_when_no_coordinator(
        self,
        config_flow_options_flow,
        config_flow_mock_config_entry_with_areas,
    ) -> None:
        """If runtime_data isn't loaded, the reset aborts cleanly."""
        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas

        areas = flow._get_areas_from_config()
        flow._area_to_reset = areas[0][CONF_AREA_ID]
        flow.config_entry.runtime_data = None

        result = await flow.async_step_confirm_reset_learning()
        assert result.get("type") == FlowResultType.ABORT
        assert result.get("reason") == "reset_learning_failed"
        assert flow._area_to_reset is None

    async def test_options_flow_confirm_reset_learning_aborts_when_purge_raises(
        self,
        config_flow_options_flow,
        config_flow_mock_config_entry_with_areas,
    ) -> None:
        """A HomeAssistantError from the helper aborts the flow without raising."""
        flow = config_flow_options_flow
        flow.config_entry = config_flow_mock_config_entry_with_areas

        areas = flow._get_areas_from_config()
        area_id = areas[0][CONF_AREA_ID]
        flow._area_to_reset = area_id

        fake_area = Mock()
        fake_area.config.area_id = area_id
        fake_coordinator = Mock()
        flow.config_entry.runtime_data = fake_coordinator

        with (
            patch(
                "custom_components.area_occupancy.service._find_area_by_area_id",
                return_value=("Living Room", fake_area),
            ),
            patch(
                "custom_components.area_occupancy.service.async_purge_area_data",
                new=AsyncMock(side_effect=HomeAssistantError("simulated")),
            ),
        ):
            result = await flow.async_step_confirm_reset_learning()

        assert result.get("type") == FlowResultType.ABORT
        assert result.get("reason") == "reset_learning_failed"
        assert flow._area_to_reset is None


class TestHelperFunctionEdgeCases:
    """Test edge cases for helper functions."""

    @pytest.mark.parametrize(
        "areas",
        [
            ("not a list"),  # not_list
            (["not a dict", 123, None]),  # invalid_area_dict
            ([{CONF_PURPOSE: "social"}]),  # missing_name
            ([{CONF_AREA_ID: "", CONF_PURPOSE: "social"}]),  # empty_area_id
            ([{CONF_AREA_ID: "unknown", CONF_PURPOSE: "social"}]),  # unknown_area_id
        ],
    )
    def test_create_area_selector_schema_edge_cases(self, areas):
        """Test _create_area_selector_schema with various edge cases."""
        schema = _create_area_selector_schema(areas)
        assert isinstance(schema, vol.Schema)

        # Schema should handle edge cases gracefully
        # Invalid areas should be filtered out, resulting in empty options if all invalid
        schema_dict = schema.schema
        assert "selected_option" in schema_dict

        # If all areas are invalid, schema should still be valid but have no options
        # (This is tested by the fact that schema creation doesn't raise)

    def test_find_area_by_sanitized_id_unknown_area(self):
        """Test _find_area_by_sanitized_id when area ID is 'unknown'."""
        areas = [{CONF_AREA_ID: "unknown", CONF_PURPOSE: "social"}]
        result = _find_area_by_sanitized_id(areas, "unknown")
        assert result is not None  # Should find it
        assert result[CONF_AREA_ID] == "unknown"

    @pytest.mark.parametrize(
        ("area_being_edited", "should_have_errors", "expected_error_key"),
        [
            (None, True, "area_already_configured"),  # duplicate_raises
            ("test_area", False, None),  # same_area_editing_allowed
        ],
    )
    def test_validate_duplicate_area_id_scenarios(
        self, area_being_edited, should_have_errors, expected_error_key
    ):
        """Test _validate_duplicate_area_id with various scenarios."""
        flow = BaseOccupancyFlow()
        flattened_input = {CONF_AREA_ID: "test_area"}
        areas = [{CONF_AREA_ID: "test_area", CONF_PURPOSE: "social"}]

        errors = flow._validate_duplicate_area_id(
            flattened_input, areas, area_being_edited, None
        )
        if should_have_errors:
            assert errors
            assert expected_error_key in errors.values()
        else:
            assert not errors


class TestStaticMethods:
    """Test static methods."""

    def test_async_get_options_flow(self):
        """Test async_get_options_flow returns OptionsFlow instance."""
        mock_entry = Mock(spec=ConfigEntry)
        result = AreaOccupancyConfigFlow.async_get_options_flow(mock_entry)
        assert isinstance(result, AreaOccupancyOptionsFlow)


class TestNewHelperFunctions:
    """Test newly extracted helper functions."""

    @pytest.mark.parametrize(
        ("purpose", "expected_has_decay_half_life"),
        [
            ("social", True),  # with_purpose
            (None, False),  # no_purpose
        ],
    )
    def test_apply_purpose_based_decay_default(
        self, purpose, expected_has_decay_half_life
    ):
        """Test applying purpose-based decay default."""
        flattened_input = {CONF_PURPOSE: purpose} if purpose else {}
        apply_purpose_based_decay_default(flattened_input, purpose)
        if expected_has_decay_half_life:
            assert CONF_DECAY_HALF_LIFE in flattened_input
        else:
            assert CONF_DECAY_HALF_LIFE not in flattened_input

    def test_apply_purpose_based_decay_default_preserves_custom_value(self):
        """Custom half-life must persist when it doesn't equal the selected purpose default.

        Regression test for #439: values matching *another* purpose's default
        (e.g. 600s = Office default) were silently overwritten to 0 when the
        selected purpose was different (e.g. Social/Living Room = 520s).
        """
        # "social" purpose default is 520s; 600s is the Office default.
        flattened_input = {CONF_PURPOSE: "social", CONF_DECAY_HALF_LIFE: 600}
        apply_purpose_based_decay_default(flattened_input, "social")
        assert flattened_input[CONF_DECAY_HALF_LIFE] == 600

    def test_apply_purpose_based_decay_default_normalises_matching_value(self):
        """Entering the current purpose's default must normalise to 0 (auto)."""
        # "social" purpose default is 520s.
        flattened_input = {CONF_PURPOSE: "social", CONF_DECAY_HALF_LIFE: 520}
        apply_purpose_based_decay_default(flattened_input, "social")
        assert flattened_input[CONF_DECAY_HALF_LIFE] == 0

    def test_apply_purpose_based_decay_default_preserves_arbitrary_value(self):
        """Arbitrary custom values must be preserved verbatim."""
        flattened_input = {CONF_PURPOSE: "social", CONF_DECAY_HALF_LIFE: 777}
        apply_purpose_based_decay_default(flattened_input, "social")
        assert flattened_input[CONF_DECAY_HALF_LIFE] == 777

    def test_flatten_sectioned_input(self):
        """Test flattening sectioned input."""
        user_input = {
            CONF_AREA_ID: "test_area",
            "motion": {
                CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
            },
            CONF_PURPOSE: "social",  # Purpose is now at root level
            "wasp_in_box": {CONF_WASP_ENABLED: True},
        }
        result = flatten_sectioned_input(user_input)
        assert result[CONF_AREA_ID] == "test_area"
        assert result[CONF_MOTION_SENSORS] == ["binary_sensor.motion1"]
        assert result[CONF_PURPOSE] == "social"
        assert result[CONF_WASP_ENABLED] is True

    def test_flatten_sectioned_input_wifi_clients(self):
        """Test flattening the wifi_clients section like other sensor sections."""
        user_input = {
            "wifi_clients": {
                CONF_WIFI_CLIENTS_SENSORS: ["sensor.wifi_clients_guest"],
                CONF_WEIGHT_WIFI_CLIENTS: 0.42,
            },
        }
        result = flatten_sectioned_input(user_input)
        assert result[CONF_WIFI_CLIENTS_SENSORS] == ["sensor.wifi_clients_guest"]
        assert result[CONF_WEIGHT_WIFI_CLIENTS] == 0.42

    def test_nest_config_for_sections_wifi_clients(self):
        """Test that wifi_clients config keys are nested under a wifi_clients section."""
        flat_config = {
            CONF_WIFI_CLIENTS_SENSORS: ["sensor.wifi_clients_guest"],
            CONF_WEIGHT_WIFI_CLIENTS: 0.42,
        }
        nested = _nest_config_for_sections(flat_config)
        assert nested["wifi_clients"] == {
            CONF_WIFI_CLIENTS_SENSORS: ["sensor.wifi_clients_guest"],
            CONF_WEIGHT_WIFI_CLIENTS: 0.42,
        }

    def test_sensors_step_schema_includes_wifi_clients_section(self, hass):
        """Test that the sensors step schema exposes a wifi_clients section."""
        schema_dict = _create_sensors_step_schema(hass)
        section_names = {
            key.schema if hasattr(key, "schema") else key for key in schema_dict
        }
        assert "wifi_clients" in section_names

    def test_flatten_sectioned_input_custom(self):
        """Test flattening the custom section like other sensor sections."""
        user_input = {
            "custom": {
                CONF_CUSTOM_BINARY_SENSORS: ["binary_sensor.custom_flag"],
                CONF_CUSTOM_NUMERIC_SENSORS: ["sensor.custom_metric"],
                CONF_WEIGHT_CUSTOM_NUMERIC: 0.25,
            },
        }
        result = flatten_sectioned_input(user_input)
        assert result[CONF_CUSTOM_BINARY_SENSORS] == ["binary_sensor.custom_flag"]
        assert result[CONF_CUSTOM_NUMERIC_SENSORS] == ["sensor.custom_metric"]
        assert result[CONF_WEIGHT_CUSTOM_NUMERIC] == 0.25

    def test_nest_config_for_sections_custom(self):
        """Test that custom config keys are nested under a custom section."""
        flat_config = {
            CONF_CUSTOM_BINARY_SENSORS: ["binary_sensor.custom_flag"],
            CONF_CUSTOM_NUMERIC_SENSORS: ["sensor.custom_metric"],
            CONF_WEIGHT_CUSTOM_NUMERIC: 0.25,
        }
        nested = _nest_config_for_sections(flat_config)
        assert nested["custom"] == {
            CONF_CUSTOM_BINARY_SENSORS: ["binary_sensor.custom_flag"],
            CONF_CUSTOM_NUMERIC_SENSORS: ["sensor.custom_metric"],
            CONF_WEIGHT_CUSTOM_NUMERIC: 0.25,
        }

    def test_sensors_step_schema_includes_custom_section(self, hass):
        """Test that the sensors step schema exposes a custom section."""
        schema_dict = _create_sensors_step_schema(hass)
        section_names = {
            key.schema if hasattr(key, "schema") else key for key in schema_dict
        }
        assert "custom" in section_names

    @pytest.mark.parametrize(
        ("areas", "search_name", "expected_found", "expected_name"),
        [
            (
                [
                    {CONF_AREA_ID: "living_room", CONF_PURPOSE: "social"},
                    {CONF_AREA_ID: "kitchen", CONF_PURPOSE: "work"},
                ],
                "living_room",
                True,
                "living_room",
            ),  # found
            (
                [{CONF_AREA_ID: "living_room", CONF_PURPOSE: "social"}],
                "bedroom",
                False,
                None,
            ),  # not_found
        ],
    )
    def test_find_area_by_id(self, areas, search_name, expected_found, expected_name):
        """Test finding area by ID."""
        result = find_area_by_id(areas, search_name)
        if expected_found:
            assert result is not None
            assert result[CONF_AREA_ID] == expected_name
        else:
            assert result is None

    @pytest.mark.parametrize(
        (
            "initial_areas",
            "updated_area",
            "old_name",
            "expected_count",
            "expected_purpose",
            "expected_name",
        ),
        [
            (
                [
                    {CONF_AREA_ID: "living_room", CONF_PURPOSE: "social"},
                    {CONF_AREA_ID: "kitchen", CONF_PURPOSE: "work"},
                ],
                {CONF_AREA_ID: "living_room", CONF_PURPOSE: "entertainment"},
                "living_room",
                2,
                "entertainment",
                None,
            ),  # update_existing
            (
                [{CONF_AREA_ID: "living_room", CONF_PURPOSE: "social"}],
                {CONF_AREA_ID: "kitchen", CONF_PURPOSE: "work"},
                None,
                2,
                None,
                "kitchen",
            ),  # add_new
        ],
    )
    def test_update_area_in_list(
        self,
        initial_areas,
        updated_area,
        old_name,
        expected_count,
        expected_purpose,
        expected_name,
    ):
        """Test updating or adding area in list."""
        result = update_area_in_list(initial_areas.copy(), updated_area, old_name)
        assert len(result) == expected_count
        if expected_purpose:
            assert result[0][CONF_PURPOSE] == expected_purpose
        if expected_name:
            assert result[1][CONF_AREA_ID] == expected_name

    def test_remove_area_from_list(self):
        """Test removing an area from list."""
        areas = [
            {CONF_AREA_ID: "living_room", CONF_PURPOSE: "social"},
            {CONF_AREA_ID: "kitchen", CONF_PURPOSE: "work"},
        ]
        result = remove_area_from_list(areas, "living_room")
        assert len(result) == 1
        assert result[0][CONF_AREA_ID] == "kitchen"

    def test_remove_area_from_list_strips_adjacency_references(self):
        """Removing an area also clears its id from other areas' adjacents."""
        areas = [
            {
                CONF_AREA_ID: "hall",
                CONF_PURPOSE: "transit",
                CONF_ADJACENT_AREAS: ["bedroom", "kitchen"],
            },
            {
                CONF_AREA_ID: "bedroom",
                CONF_PURPOSE: "sleep",
                CONF_ADJACENT_AREAS: ["hall"],
            },
            {
                CONF_AREA_ID: "kitchen",
                CONF_PURPOSE: "work",
                CONF_ADJACENT_AREAS: ["hall"],
            },
        ]
        result = remove_area_from_list(areas, "hall")

        assert [a[CONF_AREA_ID] for a in result] == ["bedroom", "kitchen"]
        assert result[0][CONF_ADJACENT_AREAS] == []
        assert result[1][CONF_ADJACENT_AREAS] == []

    def test_apply_symmetric_adjacency_adds_reverse_link(self):
        """Adding 'B' to A's adjacents also adds A to B's adjacents."""
        areas = [
            {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: ["B"]},
            {CONF_AREA_ID: "B", CONF_ADJACENT_AREAS: []},
            {CONF_AREA_ID: "C", CONF_ADJACENT_AREAS: []},
        ]
        result = apply_symmetric_adjacency(areas, areas[0])

        # A's list is unchanged (caller already wrote it)
        assert result[0][CONF_ADJACENT_AREAS] == ["B"]
        # B now contains A
        assert result[1][CONF_ADJACENT_AREAS] == ["A"]
        # C is untouched (not referenced in either direction)
        assert result[2][CONF_ADJACENT_AREAS] == []

    def test_apply_symmetric_adjacency_removes_stale_reverse_link(self):
        """Removing 'B' from A's adjacents also removes A from B's."""
        areas = [
            # A used to be adjacent to B but the user removed B from its list
            {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: []},
            {CONF_AREA_ID: "B", CONF_ADJACENT_AREAS: ["A"]},
        ]
        result = apply_symmetric_adjacency(areas, areas[0])

        assert result[0][CONF_ADJACENT_AREAS] == []
        assert result[1][CONF_ADJACENT_AREAS] == []

    def test_apply_symmetric_adjacency_preserves_unrelated_pairs(self):
        """Editing A→B doesn't disturb pre-existing C→D adjacency."""
        areas = [
            {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: ["B"]},
            {CONF_AREA_ID: "B", CONF_ADJACENT_AREAS: []},
            {CONF_AREA_ID: "C", CONF_ADJACENT_AREAS: ["D"]},
            {CONF_AREA_ID: "D", CONF_ADJACENT_AREAS: ["C"]},
        ]
        result = apply_symmetric_adjacency(areas, areas[0])

        assert result[2][CONF_ADJACENT_AREAS] == ["D"]
        assert result[3][CONF_ADJACENT_AREAS] == ["C"]

    def test_apply_symmetric_adjacency_strips_self_references(self):
        """Malformed self-references (A→A) must be discarded before set ops.

        The UI excludes self from the multi-select, but a hand-edited
        storage file or imported config could carry stray self-links.
        The helper opportunistically cleans them on save in **both** the
        target row and the partner row (i.e. the saved record never
        carries the malformed value forward).
        """
        areas = [
            # Target row mistakenly lists itself as adjacent.
            {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: ["A", "B"]},
            # Partner row mistakenly lists itself, no link to A.
            {CONF_AREA_ID: "B", CONF_ADJACENT_AREAS: ["B"]},
        ]
        result = apply_symmetric_adjacency(areas, areas[0])

        # Target's own self-reference is cleaned out of the saved row.
        assert result[0][CONF_ADJACENT_AREAS] == ["B"]
        # B picks up A (not "A,B" — A's self-ref was discarded before
        # set ops, so target_adjacents is just {"B"}).
        # B's own self-reference is cleaned out of the partner row.
        assert result[1][CONF_ADJACENT_AREAS] == ["A"]

    def test_apply_symmetric_adjacency_normalises_target_non_list_input(self):
        """A bare-string adjacency on the target row is rewritten as a clean list.

        Without the target-row sanitisation, the stored area would
        keep the malformed string verbatim and the next round-trip
        would silently misbehave.
        """
        areas = [
            {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: "B"},  # malformed
            {CONF_AREA_ID: "B", CONF_ADJACENT_AREAS: []},
        ]
        result = apply_symmetric_adjacency(areas, areas[0])

        # Target row is rewritten as a proper list[str].
        assert result[0][CONF_ADJACENT_AREAS] == ["B"]
        # Partner picks up the symmetric link.
        assert result[1][CONF_ADJACENT_AREAS] == ["A"]

    def test_apply_symmetric_adjacency_idempotent_when_already_mutual(self):
        """Re-saving a mutually-adjacent pair is a no-op for the partner."""
        areas = [
            {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: ["B"]},
            {CONF_AREA_ID: "B", CONF_ADJACENT_AREAS: ["A"]},
        ]
        result = apply_symmetric_adjacency(areas, areas[0])

        # B's row is returned as-is (no spurious mutation)
        assert result[1] is areas[1]

    def test_strip_adjacency_references_only_removes_exact_id(self):
        """Stripping 'hall' must not touch areas whose id contains 'hall'."""
        areas = [
            {CONF_AREA_ID: "hall", CONF_ADJACENT_AREAS: []},
            {CONF_AREA_ID: "hallway_north", CONF_ADJACENT_AREAS: ["hall"]},
            {CONF_AREA_ID: "kitchen", CONF_ADJACENT_AREAS: ["hall"]},
        ]
        result = strip_adjacency_references(areas, "hall")

        assert result[0][CONF_AREA_ID] == "hall"
        assert result[1][CONF_ADJACENT_AREAS] == []
        assert result[2][CONF_ADJACENT_AREAS] == []

    def test_update_area_in_list_invokes_symmetric_write(self):
        """End-to-end: editing A's adjacents to add B mutates B's row too."""
        areas = [
            {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: []},
            {CONF_AREA_ID: "B", CONF_ADJACENT_AREAS: []},
        ]
        updated_a = {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: ["B"]}
        result = update_area_in_list(areas, updated_a, "A")

        assert result[0][CONF_ADJACENT_AREAS] == ["B"]
        assert result[1][CONF_ADJACENT_AREAS] == ["A"]

    def test_adjacency_helpers_handle_non_list_adjacent(self):
        """Malformed adjacency values must not be iterated character-by-character.

        Storage is JSON: a hand-edited file or stale import could supply a
        bare string instead of a list. Without normalisation, the set/list
        ops would treat ``"hall"`` as ``["h", "a", "l", "l"]`` and silently
        corrupt the data. None and other scalars must also be handled.
        """
        # strip_adjacency_references with a bare-string adjacent must not
        # substring-match (removed_id="hall" inside "hallway_north" → false
        # positive without normalisation).
        areas = [
            {CONF_AREA_ID: "kitchen", CONF_ADJACENT_AREAS: "hallway_north"},
            {CONF_AREA_ID: "study", CONF_ADJACENT_AREAS: None},
            {CONF_AREA_ID: "lounge", CONF_ADJACENT_AREAS: ("hall",)},
        ]
        result = strip_adjacency_references(areas, "hall")
        # kitchen's bare "hallway_north" must NOT match "hall" (the
        # substring-on-string trap). Helper is non-destructive when
        # nothing matches → row identity preserved.
        assert result[0] is areas[0]
        # study's None: also no match → row preserved as-is.
        assert result[1] is areas[1]
        # lounge had "hall" in a tuple → stripped, leaving [].
        assert result[2][CONF_ADJACENT_AREAS] == []

        # apply_symmetric_adjacency: target with bare-string adjacent should
        # not iterate characters. Target row is also sanitised on the way
        # out so the saved record carries a proper list[str], not the
        # original malformed value.
        symmetric_areas = [
            {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: "B"},  # malformed
            {CONF_AREA_ID: "B", CONF_ADJACENT_AREAS: []},
        ]
        result = apply_symmetric_adjacency(symmetric_areas, symmetric_areas[0])
        # Target row is rewritten as a clean list (single-element).
        assert result[0][CONF_ADJACENT_AREAS] == ["B"]
        # B picks up A as a single id, not as a list of characters from "B"
        assert result[1][CONF_ADJACENT_AREAS] == ["A"]

        # apply_symmetric_adjacency: existing adjacents on a partner area
        # are also tolerated as a non-list.
        symmetric_areas = [
            {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: ["B"]},
            {CONF_AREA_ID: "B", CONF_ADJACENT_AREAS: "A"},  # malformed
        ]
        result = apply_symmetric_adjacency(symmetric_areas, symmetric_areas[0])
        # Already mutual after normalisation → B's row unchanged
        assert result[1] is symmetric_areas[1]

        # update_area_in_list end-to-end with a malformed sibling row.
        areas = [
            {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: []},
            {CONF_AREA_ID: "B", CONF_ADJACENT_AREAS: None},
        ]
        updated_a = {CONF_AREA_ID: "A", CONF_ADJACENT_AREAS: ["B"]}
        result = update_area_in_list(areas, updated_a, "A")
        assert result[0][CONF_ADJACENT_AREAS] == ["B"]
        # B's None is replaced with the normalised single-element list,
        # not a list of None plus A.
        assert result[1][CONF_ADJACENT_AREAS] == ["A"]

        # remove_area_from_list: remove an area, surviving rows with
        # malformed adjacents must not crash.
        areas = [
            {CONF_AREA_ID: "hall", CONF_ADJACENT_AREAS: []},
            {CONF_AREA_ID: "kitchen", CONF_ADJACENT_AREAS: "hall"},  # malformed
            {CONF_AREA_ID: "lounge", CONF_ADJACENT_AREAS: ["hall", "kitchen"]},
        ]
        result = remove_area_from_list(areas, "hall")
        assert [a[CONF_AREA_ID] for a in result] == ["kitchen", "lounge"]
        # kitchen's "hall" is treated as the single removed id → cleared
        assert result[0][CONF_ADJACENT_AREAS] == []
        # lounge keeps kitchen, drops hall
        assert result[1][CONF_ADJACENT_AREAS] == ["kitchen"]

    @pytest.mark.parametrize(
        ("error_type", "error_message", "expected_result"),
        [
            (HomeAssistantError, "Test error", "Test error"),
            (vol.Invalid, "Validation error", "Validation error"),
            (ValueError, "Value error", "unknown"),
            (KeyError, "key", "unknown"),
            (TypeError, "Type error", "unknown"),
        ],
    )
    def test_handle_step_error(self, error_type, error_message, expected_result):
        """Test error handling for different exception types."""
        err = error_type(error_message)
        result = _handle_step_error(err)
        assert result == expected_result

        # Validate error messages are user-friendly (not empty, not technical jargon)
        assert len(result) > 0  # Error messages should not be empty
        if result != "unknown":
            # User-friendly errors should not contain Python traceback info
            assert "Traceback" not in result
            assert "File" not in result
            assert "line" not in result.lower()
            # Should be readable (no excessive technical details)
            assert len(result) < 500  # Reasonable length for user-facing errors


def _saved_area(flow, area_id: str | None = None) -> dict:
    """The area data now stored on the entry, read back from its subentry."""
    areas = [dict(sub.data) for sub in flow.config_entry.subentries.values()]
    assert areas, "expected at least one area subentry"
    if area_id is None:
        return areas[0]
    return next(area for area in areas if area.get(CONF_AREA_ID) == area_id)


class TestSectionEditing:
    """Hub-and-spoke editing: each wizard page reachable and saveable alone."""

    def _area_id(self, flow) -> str:
        areas = flow._get_areas_from_config()
        assert areas
        return areas[0][CONF_AREA_ID]

    async def test_area_action_menu_lists_spokes_first(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)

        result = await flow.async_step_area_action()

        assert result["type"] == FlowResultType.MENU
        assert (
            tuple(result["menu_options"][: len(AREA_EDIT_SPOKES)]) == AREA_EDIT_SPOKES
        )
        placeholders = result["description_placeholders"]
        assert placeholders["threshold"] == "60"
        assert placeholders["decay"] == "on (purpose default)"
        assert placeholders["adjacent"] == "none"
        assert placeholders["wasp"] == "off"

    async def test_config_flow_area_action_menu_lists_spokes(
        self, config_flow_flow, config_flow_sample_area
    ) -> None:
        config_flow_flow._areas = [config_flow_sample_area]
        config_flow_flow._area_being_edited = config_flow_sample_area[CONF_AREA_ID]

        result = await config_flow_flow.async_step_area_action()

        assert result["type"] == FlowResultType.MENU
        for spoke in AREA_EDIT_SPOKES:
            assert spoke in result["menu_options"]
        assert "reset_learning_confirm" not in result["menu_options"]

    async def test_edit_behavior_spoke_saves_only_that_page(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)

        result = await flow.async_step_edit_behavior()
        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "area_behavior"
        assert result["last_step"] is True

        result = await flow.async_step_area_behavior(
            {
                CONF_THRESHOLD: 75,
                CONF_DECAY_ENABLED: True,
                CONF_EXCLUDE_FROM_ALL_AREAS: False,
                CONF_DECAY_HALF_LIFE: {"hours": 0, "minutes": 10, "seconds": 0},
                CONF_MIN_PRIOR_OVERRIDE: 0.0,
                "wasp_in_box": {CONF_WASP_ENABLED: False},
            }
        )

        assert result["type"] == FlowResultType.CREATE_ENTRY
        saved = _saved_area(flow)
        assert saved[CONF_THRESHOLD] == 75
        assert saved[CONF_DECAY_HALF_LIFE] == 600
        # Untouched pages survive a single-section save
        assert saved[CONF_PURPOSE] == "social"
        assert saved[CONF_MOTION_SENSORS] == ["binary_sensor.motion1"]
        # Flow state is cleared for the next edit
        assert flow._area_being_edited is None
        assert flow._area_edit_section is None

    def test_basics_defaults_are_the_areas_current_values_when_editing(
        self,
    ) -> None:
        """A submission that omits purpose or adjacency keeps the saved values.

        The flow manager fills a field's default into any submission that
        leaves the field out, so a fixed default of "social" (and ``[]``)
        silently reset an area's purpose and cleared its adjacency.
        """
        schema = vol.Schema(
            _create_basics_step_schema(
                is_editing=True,
                adjacent_options=[{"value": "kitchen", "label": "Kitchen"}],
                current={CONF_PURPOSE: "sleeping", CONF_ADJACENT_AREAS: ["kitchen"]},
            )
        )

        assert schema({}) == {
            CONF_PURPOSE: "sleeping",
            CONF_ADJACENT_AREAS: ["kitchen"],
        }

    def test_basics_defaults_stay_generic_when_adding(self) -> None:
        schema = vol.Schema(_create_basics_step_schema(is_editing=True))

        assert schema({}) == {CONF_PURPOSE: DEFAULT_PURPOSE}

    async def test_edit_basics_spoke_changes_purpose_and_keeps_rest(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)

        result = await flow.async_step_edit_basics()
        assert result["step_id"] == "area_basics"
        assert result["last_step"] is True

        result = await flow.async_step_area_basics({CONF_PURPOSE: "sleeping"})

        assert result["type"] == FlowResultType.CREATE_ENTRY
        saved = _saved_area(flow)
        assert saved[CONF_PURPOSE] == "sleeping"
        assert saved[CONF_THRESHOLD] == 60.0
        assert saved[CONF_MOTION_SENSORS] == ["binary_sensor.motion1"]

    async def test_edit_motion_spoke_validation_error_keeps_form(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)

        result = await flow.async_step_edit_motion()
        assert result["step_id"] == "area_motion"
        assert result["last_step"] is True

        result = await flow.async_step_area_motion({CONF_MOTION_SENSORS: []})

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "area_motion"
        assert result["errors"] == {"base": "motion_required"}
        # Nothing was saved and the edit is still in progress
        assert flow._area_being_edited == self._area_id(flow)
        assert flow._area_edit_section == "motion"

    async def test_a_coverage_sensor_not_in_the_motion_list_says_so_on_its_list(
        self, config_flow_options_flow
    ) -> None:
        """At the top it read as if the motion sensors were refused (#1057)."""
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)
        _ = await flow.async_step_edit_motion()
        given = {
            CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
            CONF_WHOLE_ROOM_SENSORS: ["binary_sensor.motion1"],
            CONF_PARTIAL_COVERAGE_SENSORS: ["binary_sensor.hall"],
        }

        result = await flow.async_step_area_motion(given)

        assert result["type"] == FlowResultType.FORM
        assert result["errors"] == {
            CONF_PARTIAL_COVERAGE_SENSORS: "coverage_not_motion"
        }

        # As the message says: added to the motion sensors too, it saves.
        given[CONF_MOTION_SENSORS] = ["binary_sensor.motion1", "binary_sensor.hall"]
        result = await flow.async_step_area_motion(given)

        assert result["type"] == FlowResultType.CREATE_ENTRY
        assert _saved_area(flow)[CONF_PARTIAL_COVERAGE_SENSORS] == [
            "binary_sensor.hall"
        ]

    async def test_a_sensor_on_both_coverage_lists_is_refused(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)
        _ = await flow.async_step_edit_motion()

        result = await flow.async_step_area_motion(
            {
                CONF_MOTION_SENSORS: ["binary_sensor.motion1"],
                CONF_WHOLE_ROOM_SENSORS: ["binary_sensor.motion1"],
                CONF_PARTIAL_COVERAGE_SENSORS: ["binary_sensor.motion1"],
            }
        )

        assert result["errors"] == {"base": "coverage_in_both"}

    async def test_edit_sensors_shows_group_menu(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)

        result = await flow.async_step_edit_sensors()

        assert result["type"] == FlowResultType.MENU
        assert result["step_id"] == "area_sensors_menu"
        assert result["menu_options"] == [
            *(f"edit_sensors_{group}" for group in SENSOR_GROUPS),
            "cancel_sensors_menu",
        ]
        assert result["description_placeholders"]["media_count"] == "0"

    async def test_edit_sensors_menu_without_area_falls_back(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = None

        result = await flow.async_step_area_sensors_menu()

        # No area selected: the hub sends the user back to the main menu
        assert result["type"] == FlowResultType.MENU
        assert result["step_id"] == "init"

    async def test_edit_sensor_group_spoke_renders_only_that_group(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)

        result = await flow.async_step_edit_sensors_media()

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "area_sensors"
        assert result["last_step"] is True
        assert [marker.schema for marker in result["data_schema"].schema] == ["media"]

        result = await flow.async_step_area_sensors(
            {
                "media": {
                    CONF_MEDIA_DEVICES: ["media_player.tv"],
                    CONF_MEDIA_ACTIVE_STATES: ["playing"],
                    CONF_WEIGHT_MEDIA: 0.7,
                }
            }
        )

        assert result["type"] == FlowResultType.CREATE_ENTRY
        saved = _saved_area(flow)
        assert saved[CONF_MEDIA_DEVICES] == ["media_player.tv"]
        assert saved[CONF_MOTION_SENSORS] == ["binary_sensor.motion1"]
        assert saved[CONF_THRESHOLD] == 60.0
        assert flow._sensor_group_being_edited is None

    async def test_a_chosen_sensor_that_is_missing_does_not_block_saving(
        self, hass, config_flow_options_flow
    ) -> None:
        """BPS takes its zone counts away when it stops; the form still saves."""
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)
        count = "sensor.bps_zone_lounge"
        chosen = {"custom": {CONF_CUSTOM_NUMERIC_SENSORS: [count]}}
        hass.states.async_set(count, "1")
        await flow.async_step_edit_sensors_custom()
        await flow.async_step_area_sensors(chosen)
        assert _saved_area(flow)[CONF_CUSTOM_NUMERIC_SENSORS] == [count]

        hass.states.async_remove(count)
        flow._area_being_edited = self._area_id(flow)
        form = await flow.async_step_edit_sensors_custom()

        # Home Assistant puts what is submitted through the form's schema.
        checked = form["data_schema"](chosen)
        assert checked["custom"][CONF_CUSTOM_NUMERIC_SENSORS] == [count]
        with pytest.raises(vol.Invalid):
            form["data_schema"](
                {"custom": {CONF_CUSTOM_NUMERIC_SENSORS: ["sensor.never_chosen"]}}
            )

    @pytest.mark.parametrize(
        ("page", "key"),
        [
            ("motion", "motion_sensors"),
            ("motion", "partial_coverage_sensors"),
            ("motion", "whole_room_sensors"),
            ("windows_and_doors", "door_sensors"),
            ("windows_and_doors", "window_sensors"),
            ("windows_and_doors", "cover_sensors"),
            ("windows_and_doors", "lock_sensors"),
            ("appliances", "appliances"),
            ("appliances", "button_sensors"),
            ("environmental", "temperature_sensors"),
            ("environmental", "humidity_sensors"),
            ("environmental", "pressure_sensors"),
            ("environmental", "air_quality_sensors"),
            ("environmental", "pm25_sensors"),
            ("environmental", "pm10_sensors"),
            ("wifi_clients", "wifi_clients_sensors"),
            ("custom", "custom_binary_sensors"),
            ("custom", "custom_numeric_sensors"),
        ],
    )
    async def test_every_field_keeps_a_chosen_sensor_that_is_missing(
        self, hass, config_flow_options_flow, page, key
    ) -> None:
        """Any other entity that isn't there is still refused."""
        flow = config_flow_options_flow
        # An empty list of entities to pick from would let anything through.
        for domain, classes in {
            "binary_sensor": ("motion", "door", "window", "running"),
            "sensor": tuple(
                "temperature humidity pressure aqi pm25 pm10".split()  # noqa: SIM905
            ),
            "cover": ("blind",),
            "lock": (None,),
            "button": (None,),
        }.items():
            for device_class in classes:
                hass.states.async_set(
                    f"{domain}.there_{device_class}",
                    "on",
                    {"device_class": device_class},
                )
        flow._area_config_draft = {key: ["sensor.gone"]}

        if page == "motion":
            form = await flow.async_step_area_motion()
        else:
            flow._sensor_group_being_edited = page
            form = await flow.async_step_area_sensors()

        def submit(entity_id):
            value = {key: [entity_id]}
            return form["data_schema"](value if page == "motion" else {page: value})

        submit("sensor.gone")
        with pytest.raises(vol.Invalid):
            submit("sensor.never_chosen")

    async def test_cancel_sensors_menu_returns_to_area_action(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)

        result = await flow.async_step_cancel_sensors_menu()

        assert result["type"] == FlowResultType.MENU
        assert result["step_id"] == "area_action"

    async def test_add_area_still_runs_the_full_wizard(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        # A previous single-section edit must not leak into the add wizard
        flow._area_edit_section = "behavior"

        result = await flow.async_step_add_area()

        assert result["step_id"] == "area_basics"
        assert result["last_step"] is False
        assert flow._area_edit_section is None

    def test_sensors_schema_group_filter(self, hass: HomeAssistant) -> None:
        full = _create_sensors_step_schema(hass, include_entities=_empty_entities(hass))
        assert [m.schema for m in full] == list(SENSOR_GROUPS)
        only_power = _create_sensors_step_schema(
            hass, include_entities=_empty_entities(hass), groups=("power",)
        )
        assert [m.schema for m in only_power] == ["power"]


def _empty_entities(hass: HomeAssistant) -> dict[str, list[str]]:
    """Candidate-entity map with nothing in it, for schema-shape tests.

    Derived from the real map so a new channel cannot leave this helper
    behind and fail the schema builders with a ``KeyError``.
    """
    return {key: [] for key in get_include_entities(hass)}


class TestAreaDescriptionPlaceholders:
    """Placeholders feed the hub menus' secondary lines."""

    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0, "0s"),
            (45, "45s"),
            (60, "1m"),
            (300, "5m"),
            (5400, "1h 30m"),
            (3661, "1h 1m 1s"),
        ],
    )
    def test_format_seconds(self, seconds: int, expected: str) -> None:
        assert _format_seconds(seconds) == expected

    def test_placeholders_summarise_every_page(
        self, hass: HomeAssistant, setup_area_registry: dict[str, str]
    ) -> None:
        living_room = setup_area_registry["Living Room"]
        kitchen = setup_area_registry["Kitchen"]
        config = {
            CONF_AREA_ID: living_room,
            CONF_PURPOSE: "social",
            CONF_ADJACENT_AREAS: [kitchen],
            CONF_MOTION_SENSORS: ["binary_sensor.a", "binary_sensor.b"],
            CONF_ILLUMINANCE_SENSORS: ["sensor.lux"],
            CONF_TEMPERATURE_SENSORS: ["sensor.t1", "sensor.t2"],
            CONF_THRESHOLD: 55.0,
            CONF_DECAY_ENABLED: True,
            CONF_DECAY_HALF_LIFE: 600,
            CONF_WASP_ENABLED: True,
        }

        placeholders = _build_area_description_placeholders(config, living_room, hass)

        assert placeholders["area_name"] == "Living Room"
        assert placeholders["adjacent"] == "Kitchen"
        assert placeholders["motion_count"] == "2"
        assert placeholders["environmental_count"] == "3"
        assert placeholders["threshold"] == "55"
        assert placeholders["decay"] == "on (10m)"
        assert placeholders["wasp"] == "on"
        assert all(isinstance(v, str) for v in placeholders.values())

    def test_placeholders_decay_off(self) -> None:
        config = {CONF_AREA_ID: "x", CONF_DECAY_ENABLED: False}
        assert _build_area_description_placeholders(config, "x")["decay"] == "off"


class TestFlowPreview:
    """The options flow offers a live preview; the config flow does not."""

    async def test_options_spoke_offers_preview_and_publishes_context(
        self, config_flow_options_flow, hass: HomeAssistant
    ) -> None:
        flow = config_flow_options_flow
        flow.flow_id = "preview-flow"
        areas = flow._get_areas_from_config()
        flow._area_being_edited = areas[0][CONF_AREA_ID]

        result = await flow.async_step_edit_behavior()

        assert result["preview"] == PREVIEW_COMPONENT
        context = hass.data[PREVIEW_DATA_KEY]["preview-flow"]
        assert context["entry_id"] == flow.config_entry.entry_id
        assert context["area_id"] == areas[0][CONF_AREA_ID]
        assert context["draft"][CONF_MOTION_SENSORS] == ["binary_sensor.motion1"]

        flow.async_remove()
        assert "preview-flow" not in hass.data[PREVIEW_DATA_KEY]

    async def test_options_flow_without_flow_id_skips_context(
        self, config_flow_options_flow, hass: HomeAssistant
    ) -> None:
        flow = config_flow_options_flow
        areas = flow._get_areas_from_config()
        flow._area_being_edited = areas[0][CONF_AREA_ID]

        result = await flow.async_step_edit_motion()

        assert result["preview"] == PREVIEW_COMPONENT
        assert not hass.data.get(PREVIEW_DATA_KEY)
        flow.async_remove()  # must not raise either

    async def test_config_flow_has_no_preview(
        self, config_flow_flow, config_flow_sample_area
    ) -> None:
        config_flow_flow._areas = [config_flow_sample_area]
        config_flow_flow._area_being_edited = config_flow_sample_area[CONF_AREA_ID]
        config_flow_flow._init_area_wizard()

        result = await config_flow_flow.async_step_area_behavior()

        assert result.get("preview") is None


class TestCustomSensorsSpoke:
    """The custom-sensors group is its own spoke with its own validation."""

    def _area_id(self, flow) -> str:
        areas = flow._get_areas_from_config()
        assert areas
        return areas[0][CONF_AREA_ID]

    async def test_group_menu_lists_the_custom_spoke(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)

        result = await flow.async_step_edit_sensors()

        assert "edit_sensors_custom" in result["menu_options"]
        assert result["description_placeholders"]["custom_count"] == "0"

    async def test_spoke_renders_only_the_custom_section(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)

        result = await flow.async_step_edit_sensors_custom()

        assert result["type"] == FlowResultType.FORM
        assert result["step_id"] == "area_sensors"
        assert [marker.schema for marker in result["data_schema"].schema] == ["custom"]

    async def test_saving_entities_persists_them(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)
        await flow.async_step_edit_sensors_custom()

        result = await flow.async_step_area_sensors(
            {
                "custom": {
                    CONF_CUSTOM_BINARY_SENSORS: ["sensor.pc"],
                    CONF_CUSTOM_BINARY_ACTIVE_STATES: ["in_use"],
                }
            }
        )

        assert result["type"] == FlowResultType.CREATE_ENTRY
        saved = _saved_area(flow)
        assert saved[CONF_CUSTOM_BINARY_SENSORS] == ["sensor.pc"]
        assert saved[CONF_CUSTOM_BINARY_ACTIVE_STATES] == ["in_use"]
        # An unrelated page is untouched by a single-group save.
        assert saved[CONF_MOTION_SENSORS] == ["binary_sensor.motion1"]

    async def test_binary_entities_without_states_are_rejected(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)
        await flow.async_step_edit_sensors_custom()

        result = await flow.async_step_area_sensors(
            {
                "custom": {
                    CONF_CUSTOM_BINARY_SENSORS: ["sensor.pc"],
                    CONF_CUSTOM_BINARY_ACTIVE_STATES: [],
                }
            }
        )

        assert result["type"] == FlowResultType.FORM
        assert result["errors"] == {
            CONF_CUSTOM_BINARY_SENSORS: "custom_binary_states_required"
        }

    async def test_inverted_numeric_range_is_rejected(
        self, config_flow_options_flow
    ) -> None:
        flow = config_flow_options_flow
        flow._area_being_edited = self._area_id(flow)
        await flow.async_step_edit_sensors_custom()

        result = await flow.async_step_area_sensors(
            {
                "custom": {
                    CONF_CUSTOM_NUMERIC_SENSORS: ["sensor.counter"],
                    CONF_CUSTOM_NUMERIC_ACTIVE_MIN: 10.0,
                    CONF_CUSTOM_NUMERIC_ACTIVE_MAX: 2.0,
                }
            }
        )

        assert result["type"] == FlowResultType.FORM
        assert result["errors"] == {
            CONF_CUSTOM_NUMERIC_SENSORS: "custom_numeric_range_invalid"
        }

    async def test_saved_entities_repopulate_the_form(self) -> None:
        nested = _nest_config_for_sections(
            {
                CONF_CUSTOM_BINARY_SENSORS: ["sensor.pc"],
                CONF_CUSTOM_NUMERIC_SENSORS: ["sensor.counter"],
            }
        )

        assert nested["custom"][CONF_CUSTOM_BINARY_SENSORS] == ["sensor.pc"]
        assert nested["custom"][CONF_CUSTOM_NUMERIC_SENSORS] == ["sensor.counter"]


class TestAreaSubentryFlow:
    """Areas are added and reconfigured as native config subentries.

    The handler is driven directly, like the other flows in this file; the
    round trip through Home Assistant's own subentry flow manager is covered
    by the live-instance checks rather than here.
    """

    def _handler(
        self, hass: HomeAssistant, entry, subentry_id: str | None = None
    ) -> AreaSubentryFlowHandler:
        flow = AreaSubentryFlowHandler()
        flow.hass = hass
        flow.handler = (entry.entry_id, SUBENTRY_TYPE_AREA)
        flow.context = {
            "source": "reconfigure" if subentry_id else "user",
            "entry_id": entry.entry_id,
        }
        if subentry_id:
            flow.context["subentry_id"] = subentry_id
        return flow

    def _subentry_id(self, entry) -> str:
        return next(
            subentry_id
            for subentry_id, subentry in entry.subentries.items()
            if subentry.subentry_type == SUBENTRY_TYPE_AREA
        )

    def _areas(self, entry) -> dict[str, dict]:
        return {
            subentry.title: dict(subentry.data)
            for subentry in entry.subentries.values()
            if subentry.subentry_type == SUBENTRY_TYPE_AREA
        }

    def test_the_config_flow_advertises_the_area_subentry_type(self) -> None:
        supported = AreaOccupancyConfigFlow.async_get_supported_subentry_types(Mock())
        assert supported == {SUBENTRY_TYPE_AREA: AreaSubentryFlowHandler}

    async def test_reconfigure_shows_the_hub_menu(
        self, hass: HomeAssistant, config_flow_mock_config_entry_with_areas
    ) -> None:
        entry = config_flow_mock_config_entry_with_areas
        flow = self._handler(hass, entry, self._subentry_id(entry))

        result = await flow.async_step_reconfigure()

        assert result["type"] == FlowResultType.MENU
        assert result["step_id"] == "area_action"
        assert (
            tuple(result["menu_options"][: len(AREA_EDIT_SPOKES)]) == AREA_EDIT_SPOKES
        )
        assert result["description_placeholders"]["area_name"] == "Living Room"

    async def test_reconfigure_spoke_saves_and_returns_to_the_hub(
        self, hass: HomeAssistant, config_flow_mock_config_entry_with_areas
    ) -> None:
        entry = config_flow_mock_config_entry_with_areas
        flow = self._handler(hass, entry, self._subentry_id(entry))
        await flow.async_step_reconfigure()

        result = await flow.async_step_edit_behavior()
        assert result["step_id"] == "area_behavior"
        assert result["preview"] == PREVIEW_COMPONENT

        result = await flow.async_step_area_behavior(
            {
                CONF_THRESHOLD: 75,
                CONF_DECAY_ENABLED: True,
                CONF_EXCLUDE_FROM_ALL_AREAS: False,
                CONF_DECAY_HALF_LIFE: {"hours": 0, "minutes": 10, "seconds": 0},
                CONF_MIN_PRIOR_OVERRIDE: 0.0,
                "wasp_in_box": {CONF_WASP_ENABLED: False},
            }
        )

        # The page is saved straight away, but the dialog stays open on the
        # hub so another page can be edited.
        assert result["type"] == FlowResultType.MENU
        assert result["step_id"] == "area_action"
        assert result["description_placeholders"]["threshold"] == "75"
        saved = self._areas(entry)["Living Room"]
        assert saved[CONF_THRESHOLD] == 75
        assert saved[CONF_DECAY_HALF_LIFE] == 600
        # Pages the spoke did not touch are preserved.
        assert saved[CONF_MOTION_SENSORS] == ["binary_sensor.motion1"]

        # A second page in the same dialog keeps the first page's save.
        await flow.async_step_edit_basics()
        result = await flow.async_step_area_basics(
            {CONF_AREA_ID: saved[CONF_AREA_ID], CONF_PURPOSE: "sleeping"}
        )
        assert result["step_id"] == "area_action"
        saved = self._areas(entry)["Living Room"]
        assert saved[CONF_PURPOSE] == "sleeping"
        assert saved[CONF_THRESHOLD] == 75

        result = await flow.async_step_finish_reconfigure()
        assert result["type"] == FlowResultType.ABORT
        assert result["reason"] == "reconfigure_successful"

    async def test_reconfigure_sensor_group_returns_to_the_sensor_menu(
        self, hass: HomeAssistant, config_flow_mock_config_entry_with_areas
    ) -> None:
        entry = config_flow_mock_config_entry_with_areas
        flow = self._handler(hass, entry, self._subentry_id(entry))
        await flow.async_step_reconfigure()
        result = await flow.async_step_edit_sensors()
        assert result["step_id"] == "area_sensors_menu"

        result = await flow.async_step_edit_sensors_media()
        assert result["step_id"] == "area_sensors"
        result = await flow.async_step_area_sensors(
            {"media": {CONF_MEDIA_DEVICES: ["media_player.tv"]}}
        )

        assert result["type"] == FlowResultType.MENU
        assert result["step_id"] == "area_sensors_menu"
        assert self._areas(entry)["Living Room"][CONF_MEDIA_DEVICES] == [
            "media_player.tv"
        ]

    async def test_adding_an_area_creates_a_subentry_and_mirrors_adjacency(
        self,
        hass: HomeAssistant,
        config_flow_mock_config_entry_with_areas,
        setup_area_registry: dict[str, str],
    ) -> None:
        entry = config_flow_mock_config_entry_with_areas
        living_room = setup_area_registry["Living Room"]
        kitchen = setup_area_registry["Kitchen"]
        flow = self._handler(hass, entry)

        result = await flow.async_step_user()
        assert result["step_id"] == "area_basics"

        await flow.async_step_area_basics(
            {
                CONF_AREA_ID: kitchen,
                CONF_PURPOSE: "food_prep",
                CONF_ADJACENT_AREAS: [living_room],
            }
        )
        await flow.async_step_area_motion(
            {
                CONF_MOTION_SENSORS: ["binary_sensor.kitchen_motion"],
                CONF_WEIGHT_MOTION: 1.0,
                CONF_MOTION_TIMEOUT: {"hours": 0, "minutes": 5, "seconds": 0},
                CONF_MOTION_PROB_GIVEN_TRUE: 0.95,
                CONF_MOTION_PROB_GIVEN_FALSE: 0.005,
            }
        )
        await flow.async_step_area_sensors({group: {} for group in SENSOR_GROUPS})
        result = await flow.async_step_area_behavior(
            {
                CONF_THRESHOLD: 50,
                CONF_DECAY_ENABLED: True,
                CONF_EXCLUDE_FROM_ALL_AREAS: False,
                CONF_DECAY_HALF_LIFE: {"hours": 0, "minutes": 0, "seconds": 0},
                CONF_MIN_PRIOR_OVERRIDE: 0.0,
                "wasp_in_box": {CONF_WASP_ENABLED: False},
            }
        )

        assert result["type"] == FlowResultType.CREATE_ENTRY
        assert result["title"] == "Kitchen"
        assert result["unique_id"] == kitchen

        # The flow result is the new row; the neighbour was rewritten in place.
        assert dict(result["data"])[CONF_ADJACENT_AREAS] == [living_room]
        assert self._areas(entry)["Living Room"][CONF_ADJACENT_AREAS] == [kitchen]

    async def test_adding_an_already_configured_area_is_rejected(
        self,
        hass: HomeAssistant,
        config_flow_mock_config_entry_with_areas,
        setup_area_registry: dict[str, str],
    ) -> None:
        entry = config_flow_mock_config_entry_with_areas
        flow = self._handler(hass, entry)
        await flow.async_step_user()

        result = await flow.async_step_area_basics(
            {
                CONF_AREA_ID: setup_area_registry["Living Room"],
                CONF_PURPOSE: "social",
            }
        )

        assert result["type"] == FlowResultType.FORM
        assert result["errors"] == {CONF_AREA_ID: "area_already_configured"}

    async def test_reconfigure_without_an_area_id_aborts(
        self, hass: HomeAssistant, config_flow_mock_config_entry_with_areas
    ) -> None:
        entry = config_flow_mock_config_entry_with_areas
        subentry_id = self._subentry_id(entry)
        hass.config_entries.async_update_subentry(
            entry, entry.subentries[subentry_id], data={}
        )
        flow = self._handler(hass, entry, subentry_id)

        result = await flow.async_step_reconfigure()

        assert result["type"] == FlowResultType.ABORT
        assert result["reason"] == "area_required"


class TestAlreadyConfigured:
    """The "Add device" button points to "Add an area" (#582)."""

    async def test_user_step_aborts_with_current_instructions(
        self, config_flow_flow
    ) -> None:
        existing = Mock(source="user")
        with patch.object(
            config_flow_flow.hass.config_entries,
            "async_entries",
            return_value=[existing],
        ):
            result = await config_flow_flow.async_step_user()

        assert result["type"] == "abort"
        assert result["reason"] == "already_configured"
        assert not result.get("description_placeholders")

    def test_message_needs_no_placeholders(self) -> None:
        """The message must have no placeholders.

        The finish-setup abort reuses this reason without placeholders, so
        any in the text showed raw (it used to read "{title}").
        """
        for path in ("strings.json", "translations/en.json"):
            text = json.loads(
                (Path("custom_components/area_occupancy") / path).read_text()
            )["config"]["abort"]["already_configured"]
            assert "{" not in text
            assert "Add an area" in text
