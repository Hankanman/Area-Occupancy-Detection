"""Tests for sensor module."""

from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import pytest

from custom_components.area_occupancy.const import ALL_AREAS_IDENTIFIER
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.sensor import (
    AreaOccupancySensorBase,
    DecaySensor,
    EvidenceSensor,
    PriorsSensor,
    ProbabilitySensor,
    async_setup_entry,
)
from custom_components.area_occupancy.utils import generate_entity_unique_id
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant

# ruff: noqa: SLF001, PLC0415

# Entities name via translation_key + strings.json, so entity.name does not
# resolve to the literal in a bare unit test. Assert the translation_key
# instead; unique_id (built from the NAME_* constant) still guards stability.
_NAME_TO_TRANSLATION_KEY = {
    "Prior Probability": "prior_probability",
    "Occupancy Probability": "occupancy_probability",
    "Decay Status": "decay_status",
    "Evidence": "evidence",
    "Presence Confidence": "presence_confidence",
    "Environmental Confidence": "environmental_confidence",
    "Sensor Health": "sensor_health",
}


class TestAreaOccupancySensorBase:
    """Test AreaOccupancySensorBase class."""

    def test_initialization(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test base sensor initialization."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = AreaOccupancySensorBase(area_handle=handle)
        assert sensor.coordinator == coordinator

    def test_initialization_both_none(self) -> None:
        """Test initialization raises ValueError when both area_handle and all_areas are None."""
        with pytest.raises(
            ValueError, match="area_handle or all_areas must be provided"
        ):
            AreaOccupancySensorBase(area_handle=None, all_areas=None)

    def test_initialization_both_provided(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test initialization when both area_handle and all_areas are provided - uses area_handle."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        all_areas = coordinator.get_all_areas()

        sensor = AreaOccupancySensorBase(area_handle=handle, all_areas=all_areas)

        # Should use area_handle (area_handle or all_areas evaluates to area_handle)
        assert sensor._area_handle == handle
        assert sensor._area_name == area_name  # Not ALL_AREAS_IDENTIFIER

    def test_available_property(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test available property."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = AreaOccupancySensorBase(area_handle=handle)

        coordinator.last_update_success = True
        assert sensor.available is True

        coordinator.last_update_success = False
        assert sensor.available is False

    def test_device_info_property(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test device_info property."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = AreaOccupancySensorBase(area_handle=handle)
        # Device info should match the parent area's device info
        area = coordinator.get_area(area_name)
        assert sensor.device_info == area.device_info()


class TestPercentageSensors:
    """Test sensors that convert values to percentages."""

    @pytest.mark.parametrize(
        ("sensor_class", "expected_name"),
        [
            (
                PriorsSensor,
                "Prior Probability",
            ),
            (
                ProbabilitySensor,
                "Occupancy Probability",
            ),
        ],
    )
    def test_initialization(
        self,
        coordinator: AreaOccupancyCoordinator,
        sensor_class,
        expected_name,
    ) -> None:
        """Test percentage sensor initialization."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = sensor_class(area_handle=handle)

        expected_unique_id_new = generate_entity_unique_id(
            coordinator.entry_id,
            sensor.device_info,
            expected_name,
        )
        assert sensor.unique_id == expected_unique_id_new
        assert sensor.translation_key == _NAME_TO_TRANSLATION_KEY[expected_name]
        assert sensor.native_unit_of_measurement == "%"
        assert sensor.suggested_display_precision == 1

    @pytest.mark.parametrize(
        ("sensor_class", "coordinator_attr"),
        [
            (PriorsSensor, "area_prior"),
            (ProbabilitySensor, "probability"),
        ],
    )
    @pytest.mark.parametrize(
        ("input_value", "expected_percentage"),
        [
            (0.0, 0.0),
            (0.25, 25.0),
            (0.5, 50.0),
            (0.75, 75.0),
            (1.0, 100.0),
        ],
    )
    def test_native_value_conversion(
        self,
        coordinator: AreaOccupancyCoordinator,
        sensor_class,
        coordinator_attr,
        input_value,
        expected_percentage,
    ) -> None:
        """Test percentage conversion for different input values."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        handle = coordinator.get_area_handle(area_name)
        sensor = sensor_class(area_handle=handle)
        # Mock area methods
        if coordinator_attr == "area_prior":
            area.area_prior = Mock(return_value=input_value)
        elif coordinator_attr == "probability":
            area.probability = Mock(return_value=input_value)
        assert sensor.native_value == expected_percentage


class TestEvidenceSensor:
    """Test EvidenceSensor class."""

    def test_initialization(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Test EvidenceSensor initialization."""
        area_name = coordinator_with_sensors.get_area_names()[0]
        handle = coordinator_with_sensors.get_area_handle(area_name)
        sensor = EvidenceSensor(area_handle=handle)

        # unique_id uses entry_id, device_id, and entity_name
        entry_id = coordinator_with_sensors.entry_id
        area = coordinator_with_sensors.get_area(area_name)
        device_id = next(iter(area.device_info().identifiers))[1]
        expected_unique_id = f"{entry_id}_{device_id}_evidence"
        assert sensor.unique_id == expected_unique_id
        assert sensor.translation_key == "evidence"
        assert sensor.entity_category == EntityCategory.DIAGNOSTIC

    def test_native_value_property(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Test native_value property."""
        # Entities are already set up by the fixture
        # Note: coordinator_with_sensors uses mock_realistic_config_entry which has 15 entities
        # plus the 4 added by the fixture, totaling 19.
        area_name = coordinator_with_sensors.get_area_names()[0]
        handle = coordinator_with_sensors.get_area_handle(area_name)
        sensor = EvidenceSensor(area_handle=handle)
        assert sensor.native_value == 19

    def test_native_value_no_entities(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test native_value when no entities."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area._entities = type("obj", (object,), {"entities": {}})()
        handle = coordinator.get_area_handle(area_name)
        sensor = EvidenceSensor(area_handle=handle)
        assert sensor.native_value == 0

    def test_extra_state_attributes(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Test extra_state_attributes property with comprehensive validation."""
        coordinator_with_sensors.data = {"test": "data"}
        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)

        # Use real EntityManager but mock the entities inside
        # Clear existing entities
        area.entities._entities.clear()

        # Create active entity with evidence
        active_entity = Mock()
        active_entity.entity_id = "binary_sensor.active"
        active_entity.name = "Active Entity"
        active_entity.evidence = True
        active_entity.prob_given_true = 0.9
        active_entity.prob_given_false = 0.1
        active_entity.weight = 0.8
        active_entity.state = "on"
        active_entity.decay.is_decaying = False
        active_entity.decay.decay_factor = 1.0
        active_entity.type.weight = 0.8
        active_entity.active = True

        # Create inactive entity without evidence
        # Note: inactive_entities requires evidence=False AND decay.is_decaying=False
        inactive_entity = Mock()
        inactive_entity.entity_id = "binary_sensor.inactive"
        inactive_entity.name = "Inactive Entity"
        inactive_entity.evidence = False
        inactive_entity.prob_given_true = 0.3
        inactive_entity.prob_given_false = 0.7
        inactive_entity.weight = 0.5
        inactive_entity.state = "off"
        inactive_entity.decay.is_decaying = False  # Must be False for inactive_entities
        inactive_entity.decay.decay_factor = 0.6
        inactive_entity.type.weight = 0.5
        inactive_entity.active = False

        area.entities._entities["binary_sensor.active"] = active_entity
        area.entities._entities["binary_sensor.inactive"] = inactive_entity

        handle = coordinator_with_sensors.get_area_handle(area_name)
        sensor = EvidenceSensor(area_handle=handle)
        attributes = sensor.extra_state_attributes

        # Verify all expected keys exist
        assert "evidence" in attributes
        assert "no_evidence" in attributes
        assert "total" in attributes
        assert "details" in attributes

        # Verify values
        assert attributes["evidence"] == "Active Entity"
        assert attributes["no_evidence"] == "Inactive Entity"
        assert attributes["total"] == 2

        # Verify details structure and sorting (evidence first, then by weight descending)
        assert len(attributes["details"]) == 2
        # First entity should be active (has evidence)
        assert attributes["details"][0]["id"] == "binary_sensor.active"
        assert attributes["details"][0]["name"] == "Active Entity"
        assert attributes["details"][0]["evidence"] is True
        assert attributes["details"][0]["prob_given_true"] == 0.9
        assert attributes["details"][0]["prob_given_false"] == 0.1
        assert attributes["details"][0]["weight"] == 0.8
        assert attributes["details"][0]["state"] == "on"
        assert attributes["details"][0]["decaying"] is False
        assert attributes["details"][0]["decay_factor"] == 1.0

        # Second entity should be inactive (no evidence)
        assert attributes["details"][1]["id"] == "binary_sensor.inactive"
        assert attributes["details"][1]["name"] == "Inactive Entity"
        assert attributes["details"][1]["evidence"] is False
        assert (
            attributes["details"][1]["decaying"] is False
        )  # Updated to match test setup
        assert attributes["details"][1]["decay_factor"] == 0.6

    @pytest.mark.parametrize(
        ("sensor_class", "use_all_areas"),
        [
            (EvidenceSensor, False),
            (PriorsSensor, False),
            (PriorsSensor, True),  # All Areas sensor
        ],
    )
    def test_extra_state_attributes_no_data(
        self,
        coordinator: AreaOccupancyCoordinator,
        sensor_class,
        use_all_areas,
    ) -> None:
        """Test extra_state_attributes when coordinator.data is None."""
        coordinator.data = None

        if use_all_areas:
            all_areas = coordinator.get_all_areas()
            sensor = sensor_class(all_areas=all_areas)
        else:
            area_name = coordinator.get_area_names()[0]
            handle = coordinator.get_area_handle(area_name)
            sensor = sensor_class(area_handle=handle)

        assert sensor.extra_state_attributes == {}

    def test_native_value_nonexistent_area(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test native_value when area doesn't exist (e.g., removed during runtime)."""
        # Create sensor for a non-existent area
        # This simulates the case where an area is removed but sensor entity hasn't been cleaned up
        handle = coordinator.get_area_handle("nonexistent_area")
        sensor = EvidenceSensor(area_handle=handle)
        # Should return None instead of raising AttributeError
        assert sensor.native_value is None


class TestDecaySensor:
    """Test DecaySensor class."""

    def test_initialization(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test DecaySensor initialization."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = DecaySensor(area_handle=handle)

        # unique_id uses entry_id, device_id, and entity_name
        entry_id = coordinator.entry_id
        area = coordinator.get_area(area_name)
        device_id = next(iter(area.device_info().identifiers))[1]
        expected_unique_id = f"{entry_id}_{device_id}_decay_status"
        assert sensor.unique_id == expected_unique_id
        assert sensor.translation_key == "decay_status"
        assert sensor.native_unit_of_measurement == "%"
        assert sensor.suggested_display_precision == 1
        assert sensor.entity_category == EntityCategory.DIAGNOSTIC

    @pytest.mark.parametrize(
        ("decay_value", "expected_percentage"),
        [
            (0.0, 100.0),  # (1 - 0.0) * 100
            (0.15, 85.0),  # (1 - 0.15) * 100
            (0.5, 50.0),  # (1 - 0.5) * 100
            (0.85, 15.0),  # (1 - 0.85) * 100
            (1.0, 0.0),  # (1 - 1.0) * 100
        ],
    )
    def test_native_value_property(
        self,
        coordinator: AreaOccupancyCoordinator,
        decay_value: float,
        expected_percentage: float,
    ) -> None:
        """Test native_value property with different decay values."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        handle = coordinator.get_area_handle(area_name)
        sensor = DecaySensor(area_handle=handle)
        # Mock area.decay method
        area.decay = Mock(return_value=decay_value)
        assert sensor.native_value == expected_percentage

    def test_extra_state_attributes_with_decaying_entities(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Test extra_state_attributes with decaying entities - verify structure."""
        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)

        # Mock EntityManager to control decaying_entities
        mock_entity1 = Mock()
        mock_entity1.entity_id = "binary_sensor.appliance1"
        mock_entity1.decay.decay_factor = 0.5
        mock_entity1.decay.half_life = 300.0

        mock_entity2 = Mock()
        mock_entity2.entity_id = "binary_sensor.appliance2"
        mock_entity2.decay.decay_factor = 0.75
        mock_entity2.decay.half_life = 600.0

        area._entities = Mock()
        area._entities.decaying_entities = [mock_entity1, mock_entity2]

        handle = coordinator_with_sensors.get_area_handle(area_name)
        sensor = DecaySensor(area_handle=handle)
        attributes = sensor.extra_state_attributes

        assert "decaying" in attributes
        assert len(attributes["decaying"]) == 2

        # Verify structure of decaying entities
        assert attributes["decaying"][0]["id"] == "binary_sensor.appliance1"
        assert attributes["decaying"][0]["decay"] == "50.00%"  # format_percentage(0.5)
        assert attributes["decaying"][0]["half_life"] == 300.0
        assert attributes["decaying"][1]["id"] == "binary_sensor.appliance2"
        assert attributes["decaying"][1]["decay"] == "75.00%"  # format_percentage(0.75)
        assert attributes["decaying"][1]["half_life"] == 600.0

    def test_extra_state_attributes_error_handling(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test extra_state_attributes error handling with actual error scenarios."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = DecaySensor(area_handle=handle)

        # Test with AttributeError - area.entities doesn't have decaying_entities
        area = coordinator.get_area(area_name)
        original_entities = area._entities
        area._entities = Mock()
        del area._entities.decaying_entities  # Remove attribute to cause AttributeError

        attrs = sensor.extra_state_attributes
        assert attrs == {}  # Should return empty dict on error

        # Restore
        area._entities = original_entities

        # Test with TypeError - decaying_entities raises TypeError
        area._entities = Mock()
        area._entities.decaying_entities = Mock(side_effect=TypeError("Test error"))
        attrs = sensor.extra_state_attributes
        assert attrs == {}  # Should return empty dict on error

        # Restore
        area._entities = original_entities

    def test_decay_sensor_extra_attributes_structure(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test DecaySensor extra_state_attributes structure validation."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        handle = coordinator.get_area_handle(area_name)
        sensor = DecaySensor(area_handle=handle)

        # Test with empty decaying entities (using patch for consistency)
        with patch.object(
            type(area.entities),
            "decaying_entities",
            new_callable=PropertyMock(return_value=[]),
        ):
            attrs = sensor.extra_state_attributes
            assert attrs == {"decaying": []}
            assert isinstance(attrs["decaying"], list)

        # Test with multiple decaying entities
        mock_entity1 = Mock()
        mock_entity1.entity_id = "binary_sensor.entity1"
        mock_entity1.decay.decay_factor = 0.3
        mock_entity1.decay.half_life = 240.0

        mock_entity2 = Mock()
        mock_entity2.entity_id = "binary_sensor.entity2"
        mock_entity2.decay.decay_factor = 0.7
        mock_entity2.decay.half_life = 480.0

        area._entities = Mock()
        area._entities.decaying_entities = [mock_entity1, mock_entity2]
        attrs = sensor.extra_state_attributes

        assert "decaying" in attrs
        assert len(attrs["decaying"]) == 2
        # Verify structure of each decaying entity
        for item in attrs["decaying"]:
            assert "id" in item
            assert "decay" in item
            assert "half_life" in item
            assert isinstance(item["id"], str)
            assert isinstance(item["decay"], str)  # format_percentage returns string
            assert item["decay"].endswith("%")
            assert isinstance(item["half_life"], float)


class TestAllAreasSensors:
    """Test 'All Areas' aggregation sensors."""

    @pytest.mark.parametrize(
        ("sensor_class", "expected_name", "has_entity_category"),
        [
            (PriorsSensor, "Prior Probability", True),
            (ProbabilitySensor, "Occupancy Probability", False),
            (DecaySensor, "Decay Status", True),
        ],
    )
    def test_all_areas_sensor_initialization(
        self,
        coordinator: AreaOccupancyCoordinator,
        sensor_class,
        expected_name,
        has_entity_category,
    ) -> None:
        """Test sensor initialization with AllAreas."""
        all_areas = coordinator.get_all_areas()
        sensor = sensor_class(all_areas=all_areas)

        assert sensor._area_name == ALL_AREAS_IDENTIFIER
        assert sensor._all_areas == all_areas
        assert sensor.coordinator == coordinator
        assert sensor.translation_key == _NAME_TO_TRANSLATION_KEY[expected_name]
        assert sensor.native_unit_of_measurement == "%"

        if has_entity_category:
            assert sensor.entity_category == EntityCategory.DIAGNOSTIC
        else:
            assert (
                not hasattr(sensor, "entity_category") or sensor.entity_category is None
            )

        # Verify device info matches AllAreas device info
        expected_device_info = all_areas.device_info()
        assert sensor.device_info == expected_device_info

    @pytest.mark.parametrize(
        (
            "sensor_class",
            "method_name",
            "input_value",
            "expected_percentage",
            "create_multiple_areas",
        ),
        [
            # PriorsSensor tests
            (PriorsSensor, "area_prior", 0.35, 35.0, False),  # Single area
            (PriorsSensor, "area_prior", 0.45, 45.0, True),  # Multiple areas
            # ProbabilitySensor tests
            (ProbabilitySensor, "probability", 0.65, 65.0, False),
            # DecaySensor tests (decay value converted: (1 - decay) * 100)
            (DecaySensor, "decay", 0.25, 75.0, False),  # (1 - 0.25) * 100
        ],
    )
    def test_all_areas_sensor_native_value(
        self,
        coordinator: AreaOccupancyCoordinator,
        sensor_class,
        method_name,
        input_value,
        expected_percentage,
        create_multiple_areas,
    ) -> None:
        """Test All Areas sensor native_value with different sensor types and area counts."""
        from tests.conftest import create_test_area

        if create_multiple_areas:
            # Create additional area for multiple areas test
            create_test_area(coordinator, area_name="Kitchen", entity_ids=[])

        all_areas = coordinator.get_all_areas()
        sensor = sensor_class(all_areas=all_areas)

        # Mock the appropriate AllAreas method
        setattr(all_areas, method_name, Mock(return_value=input_value))
        assert sensor.native_value == expected_percentage

    def test_all_areas_priors_sensor_extra_attributes_single_area(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test All Areas PriorsSensor extra_state_attributes with single area."""
        coordinator.data = {"ready": True}
        all_areas = coordinator.get_all_areas()
        sensor = PriorsSensor(all_areas=all_areas)

        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)

        # Set up area prior data
        original_prior = area._prior
        mock_prior = SimpleNamespace(
            global_prior=0.33,
            time_prior=0.21,
            day_of_week=3,
            time_slot=5,
        )
        area._prior = mock_prior
        area.area_prior = Mock(return_value=0.47)

        try:
            attrs = sensor.extra_state_attributes
        finally:
            area._prior = original_prior

        assert "areas" in attrs
        assert area_name in attrs["areas"]
        assert attrs["areas"][area_name]["global_prior"] == 0.33
        assert attrs["areas"][area_name]["combined_prior"] == 0.47
        assert attrs["areas"][area_name]["time_prior"] == 0.21
        assert attrs["areas"][area_name]["day_of_week"] == 3
        assert attrs["areas"][area_name]["time_slot"] == 5

    def test_all_areas_priors_sensor_extra_attributes_multiple_areas(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test All Areas PriorsSensor extra_state_attributes with multiple areas."""
        from tests.conftest import create_test_area

        coordinator.data = {"ready": True}
        # Create second area
        create_test_area(coordinator, area_name="Kitchen", entity_ids=[])

        all_areas = coordinator.get_all_areas()
        sensor = PriorsSensor(all_areas=all_areas)

        # Set up priors for both areas
        area_names = coordinator.get_area_names()
        for area_name in area_names:
            area = coordinator.get_area(area_name)
            mock_prior = SimpleNamespace(
                global_prior=0.3,
                time_prior=0.2,
                day_of_week=1,
                time_slot=2,
            )
            area._prior = mock_prior
            area.area_prior = Mock(return_value=0.4)

        try:
            attrs = sensor.extra_state_attributes
        finally:
            # Restore original priors
            for area_name in area_names:
                area = coordinator.get_area(area_name)
                if hasattr(area, "_prior"):
                    # Restore if we can
                    pass

        assert "areas" in attrs
        assert len(attrs["areas"]) == len(area_names)
        for area_name in area_names:
            assert area_name in attrs["areas"]
            assert "global_prior" in attrs["areas"][area_name]
            assert "combined_prior" in attrs["areas"][area_name]

    def test_all_areas_decay_sensor_extra_attributes_single_area(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test All Areas DecaySensor extra_state_attributes with single area."""
        all_areas = coordinator.get_all_areas()
        sensor = DecaySensor(all_areas=all_areas)

        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)

        # Mock decaying entities
        mock_entity = Mock()
        mock_entity.entity_id = "binary_sensor.test"
        mock_entity.decay.decay_factor = 0.5
        mock_entity.decay.half_life = 300.0

        area._entities = Mock()
        area._entities.decaying_entities = [mock_entity]

        attrs = sensor.extra_state_attributes

        assert "decaying" in attrs
        assert len(attrs["decaying"]) == 1
        assert attrs["decaying"][0]["area"] == area_name
        assert attrs["decaying"][0]["id"] == "binary_sensor.test"
        assert attrs["decaying"][0]["half_life"] == 300.0

    def test_all_areas_decay_sensor_extra_attributes_multiple_areas(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test All Areas DecaySensor extra_state_attributes with multiple areas."""
        from tests.conftest import create_test_area

        # Create second area
        create_test_area(coordinator, area_name="Kitchen", entity_ids=[])

        all_areas = coordinator.get_all_areas()
        sensor = DecaySensor(all_areas=all_areas)

        # Set up decaying entities for both areas
        area_names = coordinator.get_area_names()
        for idx, area_name in enumerate(area_names):
            area = coordinator.get_area(area_name)
            mock_entity = Mock()
            mock_entity.entity_id = f"binary_sensor.test{idx}"
            mock_entity.decay.decay_factor = 0.3 + (idx * 0.2)
            mock_entity.decay.half_life = 300.0 + (idx * 100.0)

            area._entities = Mock()
            area._entities.decaying_entities = [mock_entity]

        attrs = sensor.extra_state_attributes

        assert "decaying" in attrs
        assert len(attrs["decaying"]) == len(area_names)
        # Verify all areas are represented
        decaying_areas = {item["area"] for item in attrs["decaying"]}
        assert decaying_areas == set(area_names)
        # Verify half_life is present for each decaying entity
        for item in attrs["decaying"]:
            assert "half_life" in item
            assert isinstance(item["half_life"], float)

    def test_all_areas_sensors_with_no_areas(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test All Areas sensors when coordinator has no areas (edge case)."""
        # Clear all areas
        coordinator.areas.clear()

        all_areas = coordinator.get_all_areas()
        priors_sensor = PriorsSensor(all_areas=all_areas)
        probability_sensor = ProbabilitySensor(all_areas=all_areas)
        decay_sensor = DecaySensor(all_areas=all_areas)

        # AllAreas methods return safe defaults when no areas exist
        # area_prior and probability return MIN_PROBABILITY, decay returns 1.0
        from custom_components.area_occupancy.const import MIN_PROBABILITY

        assert priors_sensor.native_value == MIN_PROBABILITY * 100
        assert probability_sensor.native_value == MIN_PROBABILITY * 100
        assert decay_sensor.native_value == 0.0  # (1 - 1.0) * 100

    def test_all_areas_sensors_native_value_none(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test All Areas sensors when _all_areas is None."""
        all_areas = coordinator.get_all_areas()
        sensor = PriorsSensor(all_areas=all_areas)

        # Simulate _all_areas being None (shouldn't happen but test edge case)
        sensor._all_areas = None
        assert sensor.native_value is None

        attrs = sensor.extra_state_attributes
        assert attrs == {}


class TestAsyncSetupEntry:
    """Test async_setup_entry function."""

    async def test_async_setup_entry_success(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Test successful setup entry.

        Note: "All Areas" sensors are now created automatically when
        at least one area exists (changed from requiring 2+ areas).
        """
        mock_async_add_entities = Mock()
        # Use real coordinator
        mock_config_entry.runtime_data = coordinator

        await async_setup_entry(hass, mock_config_entry, mock_async_add_entities)

        # Called once per area + once for All Areas
        assert mock_async_add_entities.call_count == 2
        entities = []
        for call_args in mock_async_add_entities.call_args_list:
            entities.extend(call_args[0][0])
        # Should have 10 sensors per area + 5 All Areas sensors (no Evidence/Activity/Health/Accuracy for All Areas)
        # With 1 area: 10 (area) + 5 (All Areas) = 15 total
        # Area sensors: ProbabilitySensor, DecaySensor, PriorsSensor, EvidenceSensor,
        #               PresenceProbabilitySensor, EnvironmentalConfidenceSensor,
        #               DetectedActivitySensor, ActivityConfidenceSensor,
        #               SensorHealthSensor, AccuracySensor
        # All Areas: ProbabilitySensor, DecaySensor, PriorsSensor,
        #            PresenceProbabilitySensor, EnvironmentalConfidenceSensor
        assert len(entities) == 15

        entity_types = [type(entity).__name__ for entity in entities]
        expected_types = [
            "PriorsSensor",
            "ProbabilitySensor",
            "EvidenceSensor",
            "DecaySensor",
            "PresenceProbabilitySensor",
            "EnvironmentalConfidenceSensor",
            "DetectedActivitySensor",
            "ActivityConfidenceSensor",
            "SensorHealthSensor",
            "AccuracySensor",
        ]
        # All expected types should be present (from area sensors)
        for expected_type in expected_types:
            assert expected_type in entity_types

        # Verify All Areas sensors are present (no EvidenceSensor for All Areas)
        all_areas_entities = [
            e
            for e in entities
            if hasattr(e, "_area_name") and e._area_name == ALL_AREAS_IDENTIFIER
        ]
        area_entities = [
            e
            for e in entities
            if hasattr(e, "_area_name") and e._area_name != ALL_AREAS_IDENTIFIER
        ]

        # Should have 5 All Areas sensors (PriorsSensor, ProbabilitySensor, DecaySensor,
        # PresenceProbabilitySensor, EnvironmentalConfidenceSensor)
        assert len(all_areas_entities) == 5, (
            f"Expected 5 All Areas sensors, got {len(all_areas_entities)}"
        )
        all_areas_types = [type(e).__name__ for e in all_areas_entities]
        assert "PriorsSensor" in all_areas_types
        assert "ProbabilitySensor" in all_areas_types
        assert "DecaySensor" in all_areas_types
        assert "PresenceProbabilitySensor" in all_areas_types
        assert "EnvironmentalConfidenceSensor" in all_areas_types
        # EvidenceSensor should NOT be in All Areas
        assert "EvidenceSensor" not in all_areas_types
        # Activity sensors should NOT be in All Areas
        assert "DetectedActivitySensor" not in all_areas_types
        assert "ActivityConfidenceSensor" not in all_areas_types

        # Should have 10 area sensors (one for each sensor type)
        assert len(area_entities) == 10, (
            f"Expected 10 area sensors, got {len(area_entities)}"
        )

        # Verify all entities have correct coordinator assignment
        for entity in entities:
            assert entity.coordinator == coordinator


class TestSensorIntegration:
    """Test sensor integration scenarios."""

    def test_all_sensors_with_comprehensive_data(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Test all sensors with comprehensive coordinator data."""
        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)
        # Mock area methods
        area.area_prior = Mock(return_value=0.35)
        area.probability = Mock(return_value=0.65)
        area.decay = Mock(return_value=0.15)

        handle = coordinator_with_sensors.get_area_handle(area_name)
        sensors = [
            PriorsSensor(area_handle=handle),
            ProbabilitySensor(area_handle=handle),
            EvidenceSensor(area_handle=handle),
            DecaySensor(area_handle=handle),
        ]

        expected_values = [35.0, 65.0, 19, 85.0]  # 85.0 = (1 - 0.15) * 100
        for sensor, expected_value in zip(sensors, expected_values, strict=False):
            assert sensor.native_value == expected_value

    @pytest.mark.parametrize(
        "sensor_class",
        [
            PriorsSensor,
            ProbabilitySensor,
            EvidenceSensor,
            DecaySensor,
        ],
    )
    def test_sensor_availability_changes(
        self,
        coordinator_with_sensors: AreaOccupancyCoordinator,
        sensor_class,
    ) -> None:
        """Test sensor behavior when coordinator availability changes."""
        area_name = coordinator_with_sensors.get_area_names()[0]
        handle = coordinator_with_sensors.get_area_handle(area_name)
        sensor = sensor_class(area_handle=handle)

        coordinator_with_sensors.last_update_success = True
        assert sensor.available is True

        coordinator_with_sensors.last_update_success = False
        assert sensor.available is False

    def test_sensor_value_updates(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Test sensor value updates when coordinator data changes."""
        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)
        handle = coordinator_with_sensors.get_area_handle(area_name)
        probability_sensor = ProbabilitySensor(area_handle=handle)
        priors_sensor = PriorsSensor(area_handle=handle)
        decay_sensor = DecaySensor(area_handle=handle)

        # Initial values - mock area methods
        area.probability = Mock(return_value=0.65)
        area.area_prior = Mock(return_value=0.35)
        area.decay = Mock(return_value=0.15)

        assert probability_sensor.native_value == 65.0
        assert priors_sensor.native_value == 35.0
        assert decay_sensor.native_value == 85.0

        # Update area values
        area.probability = Mock(return_value=0.8)
        area.area_prior = Mock(return_value=0.4)
        area.decay = Mock(return_value=0.3)

        assert probability_sensor.native_value == 80.0
        assert priors_sensor.native_value == 40.0
        assert decay_sensor.native_value == 70.0

    def test_priors_sensor_attributes_dont_move_on_tiny_changes(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Attributes change only when the state does (#894).

        The issue's own pair, 0.362249 and 0.362263, straddles 36.225 %, so
        the state moves there too; these two refreshes leave it at 36.22 %.
        """
        coordinator_with_sensors.data = {"ready": True}
        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)
        original_prior = area._prior
        area._prior = SimpleNamespace(
            global_prior=0.47722227908773257,
            time_prior=0.26484287315205485,
            day_of_week=3,
            time_slot=4,
        )
        sensor = PriorsSensor(
            area_handle=coordinator_with_sensors.get_area_handle(area_name)
        )
        precision = sensor._get_sensor_precision()
        try:
            area.area_prior = Mock(return_value=0.362248686347429)
            first = sensor.extra_state_attributes
            first_state = sensor.native_value
            area.area_prior = Mock(return_value=0.3622128475089859)
            second = sensor.extra_state_attributes
            second_state = sensor.native_value
        finally:
            area._prior = original_prior
        assert first_state == second_state
        assert first == second
        # As fine as the state's percentage, and no finer.
        assert first["combined_prior"] == round(0.362248686347429, precision + 2)
        assert first["global_prior"] == round(0.47722227908773257, precision + 2)

    def test_priors_sensor_extra_attributes_include_combined_prior(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Ensure priors sensor reports raw and combined priors separately with full validation."""

        coordinator_with_sensors.data = {"ready": True}
        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)

        combined_value = 0.47
        area.area_prior = Mock(return_value=combined_value)

        original_prior = area._prior
        mock_prior = SimpleNamespace(
            global_prior=0.33,
            time_prior=0.21,
            day_of_week=3,
            time_slot=5,
        )
        area._prior = mock_prior

        handle = coordinator_with_sensors.get_area_handle(area_name)
        sensor = PriorsSensor(area_handle=handle)
        try:
            attrs = sensor.extra_state_attributes
        finally:
            area._prior = original_prior

        # Verify all expected keys exist
        assert "global_prior" in attrs
        assert "combined_prior" in attrs
        assert "time_prior" in attrs
        assert "day_of_week" in attrs
        assert "time_slot" in attrs

        # Verify values and types
        assert attrs["global_prior"] == 0.33
        assert isinstance(attrs["global_prior"], float)
        assert attrs["combined_prior"] == combined_value
        assert isinstance(attrs["combined_prior"], float)
        assert attrs["time_prior"] == 0.21
        assert isinstance(attrs["time_prior"], float)
        assert attrs["day_of_week"] == 3
        assert isinstance(attrs["day_of_week"], int)
        assert attrs["time_slot"] == 5
        assert isinstance(attrs["time_slot"], int)

    def test_evidence_sensor_dynamic_updates(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Test evidence sensor with dynamic entity updates."""
        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)
        # Entities are already set up by the fixture
        handle = coordinator_with_sensors.get_area_handle(area_name)
        evidence_sensor = EvidenceSensor(area_handle=handle)
        assert evidence_sensor.native_value == 19

        # Add entity
        area.entities.entities["new_sensor"] = Mock()
        assert evidence_sensor.native_value == 20

        # Remove entity (remove one of the existing entities)
        del area.entities.entities["binary_sensor.motion"]
        assert evidence_sensor.native_value == 19

    def test_decay_sensor_dynamic_updates(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Test decay sensor with dynamic decay state updates."""
        mock_entity1 = Mock()
        mock_entity1.entity_id = "binary_sensor.motion1"
        mock_entity1.decay.decay_factor = 0.8
        mock_entity1.decay.half_life = 300.0

        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)
        # Mock EntityManager to control decaying_entities
        area._entities = Mock()
        area._entities.decaying_entities = [mock_entity1]

        handle = coordinator_with_sensors.get_area_handle(area_name)
        decay_sensor = DecaySensor(area_handle=handle)
        attrs = decay_sensor.extra_state_attributes
        assert len(attrs["decaying"]) == 1
        assert attrs["decaying"][0]["half_life"] == 300.0

        # Add another decaying entity
        mock_entity2 = Mock()
        mock_entity2.entity_id = "binary_sensor.motion2"
        mock_entity2.decay.decay_factor = 0.6
        mock_entity2.decay.half_life = 600.0

        area._entities.decaying_entities = [
            mock_entity1,
            mock_entity2,
        ]
        attrs = decay_sensor.extra_state_attributes
        assert len(attrs["decaying"]) == 2
        assert attrs["decaying"][0]["half_life"] == 300.0
        assert attrs["decaying"][1]["half_life"] == 600.0

    def test_sensor_error_handling(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Test sensor error handling scenarios."""
        # Test evidence sensor error handling
        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)
        # Mock EntityManager to simulate error
        area._entities = Mock()
        area._entities.entities = Mock()
        area._entities.entities.__len__ = Mock(side_effect=TypeError("Test error"))
        handle = coordinator_with_sensors.get_area_handle(area_name)
        evidence_sensor = EvidenceSensor(area_handle=handle)

        with pytest.raises(TypeError):
            _ = evidence_sensor.native_value

        # Test decay sensor error handling
        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)
        # Mock EntityManager to simulate error
        area._entities = Mock()
        area._entities.decaying_entities = Mock(side_effect=Exception("Test error"))
        handle = coordinator_with_sensors.get_area_handle(area_name)
        decay_sensor = DecaySensor(area_handle=handle)
        assert decay_sensor.extra_state_attributes == {}

    def test_sensor_precision_rounding(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Test that diagnostic sensors round their native_value based on sensor_precision setting."""
        from custom_components.area_occupancy.const import CONF_SENSOR_PRECISION
        from custom_components.area_occupancy.sensor import (
            ActivityConfidenceSensor,
            EnvironmentalConfidenceSensor,
            PresenceProbabilitySensor,
        )

        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)
        handle = coordinator_with_sensors.get_area_handle(area_name)

        probability_sensor = ProbabilitySensor(area_handle=handle)
        priors_sensor = PriorsSensor(area_handle=handle)
        decay_sensor = DecaySensor(area_handle=handle)
        presence_sensor = PresenceProbabilitySensor(area_handle=handle)
        env_sensor = EnvironmentalConfidenceSensor(area_handle=handle)
        activity_sensor = ActivityConfidenceSensor(area_handle=handle)

        # Set up mock methods that return exact values with high precision fraction:
        # Probability = 0.654321 -> 65.4321%
        # Prior = 0.356789 -> 35.6789%
        # Decay = 0.154321 -> (1 - 0.154321) * 100 = 84.5679%
        # Presence = 0.456789 -> 45.6789%
        # Env Confidence = 0.554321 -> 55.4321%
        # Activity Confidence = 0.756789 -> 75.6789%
        area.probability = Mock(return_value=0.654321)
        area.area_prior = Mock(return_value=0.356789)
        area.decay = Mock(return_value=0.154321)
        area.presence_probability = Mock(return_value=0.456789)
        area.environmental_confidence = Mock(return_value=0.554321)

        mock_activity = Mock()
        mock_activity.confidence = 0.756789
        area.detected_activity = Mock(return_value=mock_activity)

        # Backup original options
        original_options = (
            coordinator_with_sensors.integration_config.config_entry.options
        )

        try:
            # 1. Test precision = 2 (default)
            coordinator_with_sensors.integration_config.config_entry.options = {
                CONF_SENSOR_PRECISION: 2
            }
            assert probability_sensor.native_value == 65.43
            assert priors_sensor.native_value == 35.68
            assert decay_sensor.native_value == 84.57
            assert presence_sensor.native_value == 45.68
            assert env_sensor.native_value == 55.43
            assert activity_sensor.native_value == 75.68

            # 2. Test precision = 1
            coordinator_with_sensors.integration_config.config_entry.options = {
                CONF_SENSOR_PRECISION: 1
            }
            assert probability_sensor.native_value == 65.4
            assert priors_sensor.native_value == 35.7
            assert decay_sensor.native_value == 84.6
            assert presence_sensor.native_value == 45.7
            assert env_sensor.native_value == 55.4
            assert activity_sensor.native_value == 75.7

            # 3. Test precision = 0
            coordinator_with_sensors.integration_config.config_entry.options = {
                CONF_SENSOR_PRECISION: 0
            }
            assert probability_sensor.native_value == 65.0
            assert priors_sensor.native_value == 36.0
            assert decay_sensor.native_value == 85.0
            assert presence_sensor.native_value == 46.0
            assert env_sensor.native_value == 55.0
            assert activity_sensor.native_value == 76.0
        finally:
            coordinator_with_sensors.integration_config.config_entry.options = (
                original_options
            )

    def test_occupancy_decoupled_from_precision(
        self, coordinator_with_sensors: AreaOccupancyCoordinator
    ) -> None:
        """Test that internal occupancy logic (threshold matching) is decoupled from precision rounding."""
        from custom_components.area_occupancy.const import CONF_SENSOR_PRECISION

        area_name = coordinator_with_sensors.get_area_names()[0]
        area = coordinator_with_sensors.get_area(area_name)

        # Set threshold to 65% (0.65)
        # Set base probability to 0.649 -> 64.9% (below threshold)
        # However, if precision = 1, it rounds to 65.0%
        # Or if precision = 0, it rounds to 65.0% (exactly at threshold)
        area.config.threshold = 0.65

        # Mock probability to return 0.649 (unrounded raw value)
        area.probability = Mock(return_value=0.649)

        # Backup original options
        original_options = (
            coordinator_with_sensors.integration_config.config_entry.options
        )

        try:
            # Even with precision = 0 (which rounds 64.9 to 65.0), area.occupied() should use raw probability 0.649 and return False.
            coordinator_with_sensors.integration_config.config_entry.options = {
                CONF_SENSOR_PRECISION: 0
            }
            assert area.occupied() is False

            # If probability is 0.651, area.occupied() should return True, regardless of precision
            area.probability = Mock(return_value=0.651)
            assert area.occupied() is True
        finally:
            coordinator_with_sensors.integration_config.config_entry.options = (
                original_options
            )


class TestSensorErrorHandling:
    """Test sensor error handling scenarios."""

    async def test_async_added_to_hass_device_registry_error(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test async_added_to_hass with device registry error."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = ProbabilitySensor(area_handle=handle)
        sensor.hass = hass

        # Mock device registry to raise error when accessing
        mock_registry = Mock()
        mock_registry.async_get_device_by_identifier.side_effect = Exception(
            "Registry error"
        )
        with (
            patch(
                "custom_components.area_occupancy.utils.dr.async_get",
                return_value=mock_registry,
            ),
            pytest.raises(Exception, match="Registry error"),
        ):
            # Should handle error gracefully - exception occurs in the if block
            # The code doesn't catch exceptions, so it will propagate
            await sensor.async_added_to_hass()

    async def test_async_added_to_hass_no_device(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test async_added_to_hass when device doesn't exist."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = ProbabilitySensor(area_handle=handle)
        sensor.hass = hass

        # Mock device registry to return None
        mock_registry = Mock()
        mock_registry.async_get_device_by_identifier.return_value = None
        with patch(
            "custom_components.area_occupancy.utils.dr.async_get",
            return_value=mock_registry,
        ):
            # Should handle gracefully
            await sensor.async_added_to_hass()

    async def test_async_added_to_hass_device_registry_update(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test async_added_to_hass updates device area_id when configured."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        handle = coordinator.get_area_handle(area_name)
        sensor = ProbabilitySensor(area_handle=handle)
        sensor.hass = hass

        # Configure area with area_id
        area.config.area_id = "test_area_id"

        # Mock device registry
        mock_device = Mock()
        mock_device.id = "device_id"
        mock_device.area_id = "different_area_id"  # Different from config

        mock_registry = Mock()
        mock_registry.async_get_device_by_identifier.return_value = mock_device
        mock_registry.async_update_device = Mock()

        with patch(
            "custom_components.area_occupancy.utils.dr.async_get",
            return_value=mock_registry,
        ):
            await sensor.async_added_to_hass()

            # Verify device was updated with correct area_id
            mock_registry.async_update_device.assert_called_once_with(
                "device_id", area_id="test_area_id"
            )

    async def test_async_added_to_hass_all_areas_skipped(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test async_added_to_hass skips device registry update for 'All Areas' sensors."""
        all_areas = coordinator.get_all_areas()
        sensor = ProbabilitySensor(all_areas=all_areas)
        sensor.hass = hass

        mock_registry = Mock()
        mock_registry.async_get_device_by_identifier = Mock()

        with patch(
            "custom_components.area_occupancy.utils.dr.async_get",
            return_value=mock_registry,
        ):
            await sensor.async_added_to_hass()

            # Verify device registry was not accessed (All Areas sensors skip this)
            mock_registry.async_get_device_by_identifier.assert_not_called()

    async def test_async_added_to_hass_no_area_id_config(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test async_added_to_hass skips update when area_id not configured."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        handle = coordinator.get_area_handle(area_name)
        sensor = ProbabilitySensor(area_handle=handle)
        sensor.hass = hass

        # Ensure area_id is not configured
        area.config.area_id = None

        mock_registry = Mock()
        mock_registry.async_update_device = Mock()

        with patch(
            "custom_components.area_occupancy.utils.dr.async_get",
            return_value=mock_registry,
        ):
            await sensor.async_added_to_hass()

            # Verify device was not updated (no area_id configured)
            mock_registry.async_update_device.assert_not_called()

    def test_get_area_returns_none_when_area_removed(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test _get_area() returns None when area is removed after sensor creation."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = ProbabilitySensor(area_handle=handle)

        # Initially should resolve to area
        area = sensor._get_area()
        assert area is not None

        # Remove area from coordinator
        del coordinator.areas[area_name]

        # Now should return None
        area = sensor._get_area()
        assert area is None

    def test_get_area_returns_none_for_all_areas_sensor(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test _get_area() returns None for 'All Areas' sensors."""
        all_areas = coordinator.get_all_areas()
        sensor = ProbabilitySensor(all_areas=all_areas)

        # _get_area() should return None for All Areas sensors
        assert sensor._get_area() is None

    def test_extra_state_attributes_error(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test extra_state_attributes with various error scenarios."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = PriorsSensor(area_handle=handle)
        coordinator.data = {"ready": True}

        # Test with KeyError - area access raises KeyError
        area = coordinator.get_area(area_name)
        original_prior = area._prior
        try:
            # Mock area.prior to raise AttributeError
            area._prior = Mock()
            del area._prior.global_prior  # Remove attribute to cause AttributeError

            attrs = sensor.extra_state_attributes
            assert attrs == {}  # Should return empty dict on error
        finally:
            area._prior = original_prior

        # Test with TypeError - area.area_prior() raises TypeError
        area.area_prior = Mock(side_effect=TypeError("Test error"))
        attrs = sensor.extra_state_attributes
        assert attrs == {}  # Should return empty dict on error

    @pytest.mark.parametrize(
        "sensor_class",
        [
            PriorsSensor,
            ProbabilitySensor,
            DecaySensor,
        ],
    )
    def test_native_value_get_area_returns_none(
        self, coordinator: AreaOccupancyCoordinator, sensor_class
    ) -> None:
        """Test native_value when _get_area() returns None for area-based sensors."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = sensor_class(area_handle=handle)

        # Mock _get_area to return None
        with patch.object(sensor, "_get_area", return_value=None):
            assert sensor.native_value is None

    @pytest.mark.parametrize(
        "sensor_class",
        [
            PriorsSensor,
            ProbabilitySensor,
            DecaySensor,
        ],
    )
    def test_all_areas_sensor_native_value_all_areas_none(
        self, coordinator: AreaOccupancyCoordinator, sensor_class
    ) -> None:
        """Test All Areas sensor native_value when _all_areas is None."""
        all_areas = coordinator.get_all_areas()
        sensor = sensor_class(all_areas=all_areas)

        # Simulate _all_areas being None
        sensor._all_areas = None
        assert sensor.native_value is None

    def test_extra_state_attributes_malformed_coordinator_data(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test extra_state_attributes with malformed coordinator data."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = PriorsSensor(area_handle=handle)

        # Test with empty dict (should return empty dict)
        coordinator.data = {}
        attrs = sensor.extra_state_attributes
        assert attrs == {}

        # Test with None (should return empty dict)
        coordinator.data = None
        attrs = sensor.extra_state_attributes
        assert attrs == {}

    def test_native_value_none_coordinator(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test native_value when coordinator returns None."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = ProbabilitySensor(area_handle=handle)

        fake_area = Mock()
        fake_area.probability.return_value = None
        # Mock area retrieval to return fake area with invalid probability
        with (
            patch.object(sensor, "_get_area", return_value=fake_area),
            pytest.raises(TypeError),
        ):
            # format_float will raise TypeError when None * 100 is passed
            # None * 100 = TypeError, so the property will raise
            _ = sensor.native_value

    def test_native_value_format_error(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test native_value with format_float error - errors should propagate."""
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = ProbabilitySensor(area_handle=handle)

        # Mock format_float to raise error - errors should propagate, not be suppressed
        with (
            patch(
                "custom_components.area_occupancy.sensor.format_float",
                side_effect=TypeError("Format error"),
            ),
            pytest.raises(TypeError, match="Format error"),
        ):
            # format_float errors should propagate (not handled in sensor code)
            _ = sensor.native_value

    async def test_handle_coordinator_update_error(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test _handle_coordinator_update propagates errors from parent.

        Note: ProbabilitySensor._handle_coordinator_update() simply calls super(),
        so errors from the parent CoordinatorEntity should propagate. This is expected
        behavior - the sensor doesn't catch exceptions.
        """
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = ProbabilitySensor(area_handle=handle)

        # Mock parent method to raise error - should propagate
        with (
            patch(
                "homeassistant.helpers.update_coordinator.CoordinatorEntity._handle_coordinator_update",
                side_effect=Exception("Update error"),
            ),
            pytest.raises(Exception, match="Update error"),
        ):
            sensor._handle_coordinator_update()


class TestDiagnosticSensorsDisabledByDefault:
    """Test that diagnostic sensors are disabled by default for new areas."""

    def test_enabled_default_matches_entity_category(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that every diagnostic sensor is disabled by default and every primary sensor is enabled.

        Derived from the class hierarchy rather than a hardcoded list so that new
        sensor classes are covered automatically.
        """
        from custom_components.area_occupancy import sensor as sensor_module

        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)

        sensor_classes = [
            cls
            for cls in vars(sensor_module).values()
            if isinstance(cls, type)
            and issubclass(cls, sensor_module.AreaOccupancySensorBase)
            and cls is not sensor_module.AreaOccupancySensorBase
        ]
        # PriorsSensor, ProbabilitySensor, EvidenceSensor, DecaySensor,
        # PresenceProbabilitySensor, EnvironmentalConfidenceSensor,
        # DetectedActivitySensor, ActivityConfidenceSensor, SensorHealthSensor
        assert len(sensor_classes) >= 9

        for sensor_class in sensor_classes:
            sensor = sensor_class(area_handle=handle)
            is_diagnostic = sensor.entity_category == EntityCategory.DIAGNOSTIC
            assert sensor.entity_registry_enabled_default == (not is_diagnostic), (
                f"{sensor_class.__name__}: expected enabled_default="
                f"{not is_diagnostic} for entity_category={sensor.entity_category}"
            )

    async def test_fresh_setup_disabled_by_integration(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Test that on a fresh setup, diagnostic sensors have disabled_by = 'integration' when registered."""
        from custom_components.area_occupancy.const import DOMAIN
        from homeassistant.helpers import entity_registry as er

        mock_async_add_entities = Mock()
        mock_config_entry.runtime_data = coordinator

        # Register config entry in hass
        mock_config_entry.add_to_hass(hass)

        # Retrieve registry
        registry = er.async_get(hass)

        # Call async_setup_entry
        await async_setup_entry(hass, mock_config_entry, mock_async_add_entities)

        # Retrieve the entities that would be added
        added_entities = []
        for call_args in mock_async_add_entities.call_args_list:
            added_entities.extend(call_args[0][0])

        assert len(added_entities) > 0

        # Simulate how Home Assistant's EntityPlatform registers the entities in the registry
        for entity in added_entities:
            entry = registry.async_get_or_create(
                domain="sensor",
                platform=DOMAIN,
                unique_id=entity.unique_id,
                suggested_object_id=entity.unique_id,
                disabled_by=None
                if entity.entity_registry_enabled_default
                else er.RegistryEntryDisabler.INTEGRATION,
            )

            # Assert disabled state matches expectation. Keyed on
            # entity_category rather than a hardcoded class tuple so a newly
            # added diagnostic sensor is automatically covered (the PR #488
            # review flagged the tuple form as going stale on every addition).
            if entity.entity_category == EntityCategory.DIAGNOSTIC:
                assert entry.disabled_by == er.RegistryEntryDisabler.INTEGRATION
            else:
                assert entry.disabled_by is None

    async def test_existing_install_migration_preserves_state(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Test that for an existing setup, existing registry entries are NOT modified or disabled."""
        from custom_components.area_occupancy.const import DOMAIN
        from homeassistant.helpers import entity_registry as er

        mock_async_add_entities = Mock()
        mock_config_entry.runtime_data = coordinator
        mock_config_entry.add_to_hass(hass)

        registry = er.async_get(hass)

        # Pre-register a diagnostic sensor as active (disabled_by = None)
        # to simulate an existing upgrade setup where the user has it enabled.
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = PriorsSensor(area_handle=handle)

        existing_entry = registry.async_get_or_create(
            domain="sensor",
            platform=DOMAIN,
            unique_id=sensor.unique_id,
            suggested_object_id=sensor.unique_id,
            disabled_by=None,  # explicitly enabled
        )
        assert existing_entry.disabled_by is None

        # Run setup
        await async_setup_entry(hass, mock_config_entry, mock_async_add_entities)

        # Retrieve registry entry again and verify it is still enabled
        entry = registry.async_get(existing_entry.entity_id)
        assert entry.disabled_by is None

    async def test_re_add_area_restores_previous_enabled_state(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Test that deleting and re-adding an area restores the previous enabled state.

        Home Assistant keeps removed entities in the registry's deleted_entities
        store and restores their disabled_by when the same unique_id is
        re-created. So enabled_default does NOT apply on re-add: a diagnostic
        sensor the user had enabled comes back enabled.
        """
        from custom_components.area_occupancy.const import DOMAIN
        from homeassistant.helpers import entity_registry as er

        mock_async_add_entities = Mock()
        mock_config_entry.runtime_data = coordinator
        mock_config_entry.add_to_hass(hass)

        registry = er.async_get(hass)

        # Simulate initial setup where the user has the diagnostic sensor enabled
        area_name = coordinator.get_area_names()[0]
        handle = coordinator.get_area_handle(area_name)
        sensor = PriorsSensor(area_handle=handle)

        existing_entry = registry.async_get_or_create(
            domain="sensor",
            platform=DOMAIN,
            unique_id=sensor.unique_id,
            suggested_object_id=sensor.unique_id,
            disabled_by=None,
        )

        # Simulate deleting the area: HA moves the entity into deleted_entities,
        # preserving its disabled_by state.
        registry.async_remove(existing_entry.entity_id)
        assert registry.async_get_entity_id("sensor", DOMAIN, sensor.unique_id) is None

        # Now simulate re-adding the area (config entry loaded again)
        await async_setup_entry(hass, mock_config_entry, mock_async_add_entities)

        added_entities = []
        for call_args in mock_async_add_entities.call_args_list:
            added_entities.extend(call_args[0][0])

        re_added_sensor = next(e for e in added_entities if isinstance(e, PriorsSensor))
        assert not re_added_sensor.entity_registry_enabled_default

        # Simulate HA registering it again: EntityPlatform passes the
        # INTEGRATION disabler (per enabled_default=False), but the registry
        # restores the previous state from deleted_entities.
        entry = registry.async_get_or_create(
            domain="sensor",
            platform=DOMAIN,
            unique_id=re_added_sensor.unique_id,
            suggested_object_id=re_added_sensor.unique_id,
            disabled_by=er.RegistryEntryDisabler.INTEGRATION,
        )
        # The previous (enabled) state wins over enabled_default.
        assert entry.disabled_by is None


class TestAccuracySensor:
    """Test the shadow-accuracy diagnostic sensor (#499 phase 2)."""

    @staticmethod
    def _metrics():
        from datetime import UTC, datetime

        from custom_components.area_occupancy.data.metrics import (
            AccuracyMetrics,
            CalibrationBin,
        )

        bins = [CalibrationBin(lower=i / 10, upper=(i + 1) / 10) for i in range(10)]
        # Well-separated report card: empty area predicted low, occupied
        # predicted high. suggest_threshold hand-computation: any interior
        # edge between bin 0 and bin 8 is a zero-error boundary; the tie
        # resolves to the lowest edge, 0.1 -> attribute shows 10.0 (%).
        bins[0] = CalibrationBin(
            lower=0.0,
            upper=0.1,
            count=600,
            mean_probability=0.05,
            observed_rate=0.0,
            weight=600.0,
        )
        bins[8] = CalibrationBin(
            lower=0.8,
            upper=0.9,
            count=300,
            mean_probability=0.85,
            observed_rate=1.0,
            weight=300.0,
        )
        return AccuracyMetrics(
            sample_count=900,
            window_start=datetime(2026, 9, 26, 0, 0, tzinfo=UTC),
            window_end=datetime(2026, 9, 26, 12, 0, tzinfo=UTC),
            expected_calibration_error=0.03,
            bins=bins,
            decision_transitions=4,
            truth_transitions=5,
            false_on_rate=0.02,
            false_off_rate=0.05,
            agreement=0.964,
        )

    def test_unavailable_before_first_analysis(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """No metrics cached yet -> state None, empty attributes."""
        from custom_components.area_occupancy.sensor import AccuracySensor

        area_name = coordinator.get_area_names()[0]
        sensor = AccuracySensor(area_handle=coordinator.get_area_handle(area_name))

        assert sensor.native_value is None
        assert sensor.extra_state_attributes == {}
        assert sensor.icon == "mdi:school-outline"

    def test_state_and_attributes_from_cached_metrics(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """State is agreement %, attributes carry the report card."""
        from custom_components.area_occupancy.sensor import AccuracySensor

        area_name = coordinator.get_area_names()[0]
        coordinator.set_accuracy_metrics(area_name, self._metrics())
        sensor = AccuracySensor(area_handle=coordinator.get_area_handle(area_name))

        # agreement 0.964 -> 96.4% at the default 1-decimal precision
        assert sensor.native_value == pytest.approx(96.4)
        assert sensor.icon == "mdi:school"

        attrs = sensor.extra_state_attributes
        assert attrs["expected_calibration_error"] == 0.03
        assert attrs["false_on_rate"] == 0.02
        assert attrs["false_off_rate"] == 0.05
        assert attrs["sample_count"] == 900
        assert attrs["decision_transitions"] == 4
        assert attrs["truth_transitions"] == 5
        # suggest_threshold: 0.1 (see _metrics docstring), exposed as %
        assert attrs["suggested_threshold"] == pytest.approx(10.0)
        # Only populated bins are exported
        assert [b["band"] for b in attrs["calibration_bins"]] == [
            "0.0-0.1",
            "0.8-0.9",
        ]

    def test_calibration_bins_not_recorded(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """The bins list stays out of the recorder (bloat guard, like issues)."""
        from custom_components.area_occupancy.sensor import AccuracySensor

        assert "calibration_bins" in AccuracySensor._unrecorded_attributes

    def test_diagnostic_and_disabled_by_default(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """#488 convention: diagnostic category, disabled by default."""
        from custom_components.area_occupancy.sensor import AccuracySensor

        area_name = coordinator.get_area_names()[0]
        sensor = AccuracySensor(area_handle=coordinator.get_area_handle(area_name))
        assert sensor.entity_category == EntityCategory.DIAGNOSTIC
        assert sensor.entity_registry_enabled_default is False


class TestChurningAttributesNotRecorded:
    """Attributes that move on every refresh stay out of the recorder.

    Each new value is a new state_attributes row; a week of the harness
    house gave one probability sensor ~69,000 of them, from the decay
    factors alone. The attributes stay on the entity for the UI.
    """

    def test_probability_decay_factors(self) -> None:
        from custom_components.area_occupancy.sensor import ProbabilitySensor

        assert "decaying_entities" in ProbabilitySensor._unrecorded_attributes
        # What changes only with evidence or the hourly prior is kept.
        assert "active_entities" not in ProbabilitySensor._unrecorded_attributes
        assert "prior_value" not in ProbabilitySensor._unrecorded_attributes

    def test_detected_activity_confidence(self) -> None:
        from custom_components.area_occupancy.sensor import DetectedActivitySensor

        assert "confidence" in DetectedActivitySensor._unrecorded_attributes
        assert (
            "matching_indicators" not in DetectedActivitySensor._unrecorded_attributes
        )
