"""Tests for service module."""

from dataclasses import asdict
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
import voluptuous as vol

from custom_components.area_occupancy.const import (
    CONF_AREA_ID,
    CONF_AREAS,
    CONF_CLOSED_DOOR_HOLD,
    CONF_DECAY_HALF_LIFE,
    CONF_MOTION_SENSORS,
    CONF_THRESHOLD,
    DEVICE_SW_VERSION,
    DOMAIN,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.decay import Decay as DecayClass
from custom_components.area_occupancy.data.entity import Entity
from custom_components.area_occupancy.data.entity_type import EntityType, InputType
from custom_components.area_occupancy.data.purpose import get_default_decay_half_life
from custom_components.area_occupancy.data.types import GaussianParams
from custom_components.area_occupancy.learning.prior import DEFAULT_SLOT_MINUTES
from custom_components.area_occupancy.service import (
    SET_AREA_OPTION_SCHEMA,
    SETTABLE_AREA_OPTIONS,
    _build_analysis_data,
    _collect_entity_states,
    _collect_likelihood_data,
    _export_config,
    _find_area_by_area_id,
    _get_time_priors,
    _purge_area_history,
    _run_analysis,
    _set_area_option,
    async_setup_services,
)
from custom_components.area_occupancy.tracker.room_tracker import RoomTracker
from homeassistant.core import HomeAssistant, ServiceCall, SupportsResponse
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.util import dt as dt_util

from .loaded import load, unload


# Helper functions to reduce code duplication
def _setup_coordinator_test(
    hass: HomeAssistant,
    mock_config_entry: Mock,
    coordinator: AreaOccupancyCoordinator,
    _entry_id: str = "test_entry_id",
) -> None:
    """Set up common coordinator test configuration."""
    mock_config_entry.runtime_data = coordinator
    load(hass, coordinator)


def _create_service_call(**kwargs) -> Mock:
    """Create a mock service call with common data.

    Args:
        **kwargs: Additional data to include in service call
    """
    mock_call = Mock(spec=ServiceCall)
    mock_call.data = kwargs
    return mock_call


def _create_test_entity_type(
    input_type: InputType = InputType.MOTION,
    weight: float = 0.85,
    prob_given_true: float = 0.8,
    prob_given_false: float = 0.1,
    active_states: list[str] | None = None,
    active_range: tuple[float, float] | None = None,
) -> EntityType:
    """Create a test EntityType with default values.

    Args:
        input_type: The input type enum
        weight: Weight for this entity type
        prob_given_true: Probability given true occupancy
        prob_given_false: Probability given false occupancy
        active_states: List of active states (for binary sensors)
        active_range: Tuple of (min, max) for active range (for numeric sensors)

    Returns:
        EntityType instance
    """
    if active_states is None and active_range is None:
        active_states = ["on"]  # Default for binary sensors
    return EntityType(
        input_type=input_type,
        weight=weight,
        prob_given_true=prob_given_true,
        prob_given_false=prob_given_false,
        active_states=active_states,
        active_range=active_range,
    )


def _create_test_entity(
    entity_id: str,
    entity_type: EntityType,
    hass: HomeAssistant,
    prob_given_true: float | None = None,
    prob_given_false: float | None = None,
    **kwargs,
) -> Entity:
    """Create a test Entity with default values.

    Args:
        entity_id: The entity ID
        entity_type: The EntityType instance
        hass: Home Assistant instance
        prob_given_true: Probability given true (defaults to entity_type value)
        prob_given_false: Probability given false (defaults to entity_type value)
        **kwargs: Additional entity attributes (learned_gaussian_params, analysis_error, etc.)

    Returns:
        Entity instance
    """
    return Entity(
        entity_id=entity_id,
        type=entity_type,
        prob_given_true=prob_given_true or entity_type.prob_given_true,
        prob_given_false=prob_given_false or entity_type.prob_given_false,
        decay=DecayClass(half_life=60.0),
        hass=hass,
        **kwargs,
    )


def _add_entity_to_area(
    area: Any,
    entity: Entity,
    hass: HomeAssistant,
    state: str | None = None,
) -> None:
    """Add an entity to an area and optionally set up hass.states.

    Args:
        area: The area to add the entity to
        entity: The entity to add
        hass: Home Assistant instance
        state: Optional state to set in hass.states for the entity
    """
    area.entities.entities[entity.entity_id] = entity
    if state is not None:
        hass.states.async_set(entity.entity_id, state)


class TestRunAnalysis:
    """Test _run_analysis service function."""

    async def test_run_analysis_success(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Test successful analysis run with real coordinator and area."""
        # Set up coordinator with test data - use area-based access
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)

        # Set up real entity states in hass
        entity_id = "binary_sensor.motion1"
        hass.states.async_set(entity_id, "on")

        # Ensure area has entities (from coordinator fixture)
        # The coordinator fixture loads areas from config, so entities should exist
        assert len(area.entities.entities) > 0

        # Mock run_analysis method - it always runs for all areas
        coordinator.async_analyse = AsyncMock(return_value=None)

        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        mock_service_call = _create_service_call()

        result = await _run_analysis(hass, mock_service_call)

        assert isinstance(result, dict)
        assert "areas" in result
        assert "update_timestamp" in result
        assert isinstance(result["areas"], dict)

        # Verify output structure for the area
        assert area_name in result["areas"]
        area_data = result["areas"][area_name]

        # Verify required fields are present
        assert "area_name" in area_data
        assert "purpose" in area_data
        assert "current_probability" in area_data
        assert "current_occupied" in area_data
        assert "current_threshold" in area_data
        assert "entity_states" in area_data
        assert "likelihoods" in area_data
        assert "total_entities" in area_data

        # Verify entity states were collected
        assert isinstance(area_data["entity_states"], dict)
        assert len(area_data["entity_states"]) == len(area.entities.entities)

        # Verify likelihoods were collected
        assert isinstance(area_data["likelihoods"], dict)
        assert len(area_data["likelihoods"]) == len(area.entities.entities)

        # Verify timestamp format
        assert isinstance(result["update_timestamp"], str)
        assert "T" in result["update_timestamp"] or "Z" in result["update_timestamp"]

        # Verify analysis_time_ms is present and is a number
        assert "analysis_time_ms" in result
        assert isinstance(result["analysis_time_ms"], (int, float))
        assert result["analysis_time_ms"] >= 0

        # Verify device_sw_version is present and matches constant
        assert "device_sw_version" in result
        assert result["device_sw_version"] == DEVICE_SW_VERSION

    async def test_run_analysis_missing_coordinator(self, hass: HomeAssistant) -> None:
        """Test analysis run with missing coordinator."""
        unload(hass)
        mock_service_call = Mock(spec=ServiceCall)
        mock_service_call.data = {}

        with pytest.raises(
            HomeAssistantError,
            match="isn't loaded",
        ):
            await _run_analysis(hass, mock_service_call)

    async def test_run_analysis_reports_a_failure(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """The analysis itself only logs a failure, so the action must say it."""
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        with (
            patch(
                "custom_components.area_occupancy.coordinator.run_full_analysis",
                AsyncMock(side_effect=RuntimeError("Analysis failed")),
            ),
            pytest.raises(
                HomeAssistantError, match="Failed to run analysis: Analysis failed"
            ),
        ):
            await _run_analysis(hass, _create_service_call())

    async def test_run_analysis_reports_what_it_went_on_without(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Failing statistics don't stop the rest, nor go unsaid; each once."""
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        name = coordinator.get_area_names()[0]
        broken = AsyncMock(side_effect=OSError("disk"))
        for store, methods in (
            (coordinator.prior_statistics, ("async_prepare", "async_priors")),
            (coordinator.zone_statistics, ("async_prepare", "async_priors")),
            (coordinator.sensor_statistics, ("async_prepare",)),
            (coordinator.household.context, ("async_prepare",)),
        ):
            for method in methods:
                setattr(store, method, broken)
        coordinator.seed_source = Mock(side_effect=OSError("disk"))
        with pytest.raises(HomeAssistantError) as raised:
            await _run_analysis(hass, _create_service_call())
        assert str(raised.value) == (
            f"The analysis finished without some of its data: the prior statistics for {name}, "
            "the statistics for All Areas, the house statistics, the sensor "
            f"statistics for {name}, the moves between rooms. The log says why"
        )

        # And a later run that works says nothing of it.
        coordinator.analysis_problems.append("something from before")
        with patch(
            "custom_components.area_occupancy.coordinator.run_full_analysis",
            AsyncMock(),
        ):
            assert (await _run_analysis(hass, _create_service_call()))["areas"]

    async def test_run_analysis_while_one_is_running(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        coordinator._analysis_running = True  # noqa: SLF001
        with pytest.raises(HomeAssistantError, match="already running"):
            await _run_analysis(hass, _create_service_call())

    async def test_run_analysis_while_stopping(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        coordinator._stop_requested = True  # noqa: SLF001
        with pytest.raises(HomeAssistantError, match="is stopping"):
            await _run_analysis(hass, _create_service_call())


class TestCollectEntityStates:
    """Test _collect_entity_states helper function."""

    def test_collect_entity_states_with_existing_entities(
        self, hass: HomeAssistant, default_area
    ) -> None:
        """Test collecting states for entities that exist in hass.states."""
        # Set up entities
        entity_id1 = "binary_sensor.motion1"
        entity_id2 = "binary_sensor.motion2"
        entity_type = _create_test_entity_type()
        entity1 = _create_test_entity(entity_id1, entity_type, hass)
        entity2 = _create_test_entity(entity_id2, entity_type, hass)

        _add_entity_to_area(default_area, entity1, hass, state="on")
        _add_entity_to_area(default_area, entity2, hass, state="off")

        result = _collect_entity_states(hass, default_area)

        assert isinstance(result, dict)
        assert result[entity_id1] == "on"
        assert result[entity_id2] == "off"

    def test_collect_entity_states_with_missing_entities(
        self, hass: HomeAssistant, default_area
    ) -> None:
        """Test collecting states for entities that don't exist in hass.states."""
        entity_id = "binary_sensor.missing"
        entity_type = _create_test_entity_type()
        entity = _create_test_entity(entity_id, entity_type, hass)

        _add_entity_to_area(default_area, entity, hass, state=None)

        result = _collect_entity_states(hass, default_area)

        assert isinstance(result, dict)
        assert result[entity_id] == "NOT_FOUND"

    def test_collect_entity_states_with_empty_list(
        self, hass: HomeAssistant, default_area
    ) -> None:
        """Test collecting states when area has no entities."""
        # Clear entities
        default_area.entities.entities.clear()

        result = _collect_entity_states(hass, default_area)

        assert isinstance(result, dict)
        assert len(result) == 0


class TestCollectLikelihoodData:
    """Test _collect_likelihood_data helper function."""

    @pytest.mark.parametrize(
        (
            "entity_id",
            "input_type",
            "active_states",
            "active_range",
            "has_active_range",
            "expected_active_range",
            "analysis_data",
            "analysis_error",
            "correlation_type",
        ),
        [
            (
                "binary_sensor.motion1",
                InputType.MOTION,
                ["on"],
                None,
                False,
                None,
                None,
                None,
                None,
            ),
            (
                "sensor.temperature",
                InputType.TEMPERATURE,
                None,
                (float("-inf"), float("inf")),
                True,
                [None, None],
                None,
                None,
                None,
            ),
            (
                "binary_sensor.motion1",
                InputType.MOTION,
                ["on"],
                None,
                False,
                None,
                GaussianParams(
                    mean_occupied=25.0,
                    std_occupied=5.0,
                    mean_unoccupied=20.0,
                    std_unoccupied=3.0,
                ),
                None,
                "positive",
            ),
        ],
    )
    def test_collect_likelihood_data_entity_configurations(
        self,
        hass: HomeAssistant,
        default_area,
        entity_id: str,
        input_type: InputType,
        active_states: list[str] | None,
        active_range: tuple[float, float] | None,
        has_active_range: bool,
        expected_active_range: list | None,
        analysis_data: GaussianParams | None,
        analysis_error: str | None,
        correlation_type: str | None,
    ) -> None:
        """Test collecting likelihood data for different entity configurations."""
        entity_type = _create_test_entity_type(
            input_type=input_type,
            active_states=active_states,
            active_range=active_range,
        )
        entity = _create_test_entity(
            entity_id,
            entity_type,
            hass,
            learned_gaussian_params=analysis_data,
            analysis_error=analysis_error,
            correlation_type=correlation_type,
        )

        _add_entity_to_area(default_area, entity, hass)

        result = _collect_likelihood_data(default_area)

        assert isinstance(result, dict)
        assert entity_id in result
        entity_data = result[entity_id]

        # Verify active_range handling
        if has_active_range:
            assert "active_range" in entity_data
            assert entity_data["active_range"] == expected_active_range
        else:
            assert "active_range" not in entity_data

        # Verify required fields
        assert "type" in entity_data
        assert "weight" in entity_data
        assert "prob_given_true" in entity_data
        assert "prob_given_false" in entity_data
        assert "is_active" in entity_data

        # Verify active_states if provided (binary sensors)
        if active_states is not None:
            assert "active_states" in entity_data
            assert entity_data["active_states"] == active_states

        # Verify analysis fields are always included
        assert "analysis_data" in entity_data
        assert "analysis_error" in entity_data
        assert "correlation_type" in entity_data

        # Verify analysis data values if provided
        if analysis_data is not None:
            assert entity_data["analysis_data"] == asdict(analysis_data)
        if correlation_type is not None:
            assert entity_data["correlation_type"] == correlation_type

    def test_collect_likelihood_data_filters_none_values(
        self, hass: HomeAssistant, default_area
    ) -> None:
        """Test that None values are filtered except for analysis fields."""
        entity_id = "binary_sensor.motion1"
        entity_type = _create_test_entity_type()
        entity = _create_test_entity(entity_id, entity_type, hass)

        _add_entity_to_area(default_area, entity, hass)

        result = _collect_likelihood_data(default_area)

        assert isinstance(result, dict)
        entity_data = result[entity_id]

        # active_range should not be present (None value filtered)
        assert "active_range" not in entity_data

        # But analysis fields should still be present even if None
        assert "analysis_data" in entity_data
        assert "analysis_error" in entity_data
        assert "correlation_type" in entity_data


class TestBuildAnalysisData:
    """Test _build_analysis_data helper function."""

    def test_build_analysis_data_with_real_area(
        self, hass: HomeAssistant, default_area
    ) -> None:
        """Test building analysis data with real area."""
        area_name = default_area.area_name

        # Set up entity state
        entity_id = "binary_sensor.motion1"
        hass.states.async_set(entity_id, "on")

        result = _build_analysis_data(hass, default_area, area_name)

        assert isinstance(result, dict)
        assert result["area_name"] == area_name
        assert "purpose" in result
        assert "current_probability" in result
        assert "current_occupied" in result
        assert "current_threshold" in result
        assert "entity_states" in result
        assert "likelihoods" in result
        assert "total_entities" in result

    def test_build_analysis_data_filters_none_values(
        self, hass: HomeAssistant, default_area
    ) -> None:
        """Test that None values are filtered from result."""
        area_name = default_area.area_name

        # Set prior values to None
        default_area.prior.global_prior = None
        # Note: time_prior is a property that loads from DB if cache is None,
        # so it will always return a value (DEFAULT_TIME_PRIOR), not None
        default_area.prior.sensor_ids = []

        result = _build_analysis_data(hass, default_area, area_name)

        # None values should be filtered
        assert "global_prior" not in result
        # time_prior will always have a value (property loads from DB if needed)
        # so it should be present in the result
        assert "time_prior" in result
        assert result["time_prior"] is not None
        # Empty lists are NOT filtered (only None values are filtered)
        assert "prior_entity_ids" in result
        assert result["prior_entity_ids"] == []

    def test_build_analysis_data_with_empty_entities(
        self, hass: HomeAssistant, default_area
    ) -> None:
        """Test building analysis data when area has no entities."""
        area_name = default_area.area_name

        # Clear entities
        default_area.entities.entities.clear()

        result = _build_analysis_data(hass, default_area, area_name)

        assert isinstance(result, dict)
        assert result["total_entities"] == 0
        assert result["entity_states"] == {}
        assert result["likelihoods"] == {}


class TestRunAnalysisMultipleAreas:
    """Test _run_analysis with multiple areas."""

    async def test_run_analysis_processes_all_areas(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Test that _run_analysis processes all areas."""
        # Set up entity states
        hass.states.async_set("binary_sensor.kitchen_motion", "on")

        # Mock run_analysis method
        coordinator.async_analyse = AsyncMock(return_value=None)

        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        mock_service_call = _create_service_call()

        result = await _run_analysis(hass, mock_service_call)

        assert isinstance(result, dict)
        assert "areas" in result
        assert isinstance(result["areas"], dict)

        # Verify all areas are in result
        area_names = coordinator.get_area_names()
        assert len(result["areas"]) == len(area_names)

        for area_name in area_names:
            assert area_name in result["areas"]
            area_data = result["areas"][area_name]
            assert "area_name" in area_data
            assert area_data["area_name"] == area_name
            assert "entity_states" in area_data
            assert "likelihoods" in area_data


class TestAsyncSetupServices:
    """Test async_setup_services function."""

    async def test_async_setup_services_registers_and_can_be_called(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that services are registered and can be called."""
        load(hass, coordinator)
        await async_setup_services(hass)

        # Verify services are registered
        services = hass.services.async_services().get(DOMAIN, {})
        assert "run_analysis" in services
        assert "reset_entities" not in services
        assert "get_entity_metrics" not in services
        assert "get_problematic_entities" not in services
        assert "get_area_status" not in services

        # Verify service has no schema (no parameters)
        service = services["run_analysis"]
        assert service.schema is None

        # Mock run_analysis to avoid actual execution
        coordinator.async_analyse = AsyncMock(return_value=None)

        # Call service through Home Assistant
        response = await hass.services.async_call(
            DOMAIN,
            "run_analysis",
            {},
            blocking=True,
            return_response=True,
        )

        # Verify response structure
        assert isinstance(response, dict)
        assert "areas" in response
        assert "update_timestamp" in response
        assert "analysis_time_ms" in response
        assert "device_sw_version" in response
        assert response["device_sw_version"] == DEVICE_SW_VERSION

        # Verify run_analysis was called
        coordinator.async_analyse.assert_called_once()

    async def test_async_setup_services_supports_response_only(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that service is registered with SupportsResponse.ONLY."""
        load(hass, coordinator)
        await async_setup_services(hass)

        services = hass.services.async_services().get(DOMAIN, {})
        service = services["run_analysis"]

        # Verify SupportsResponse.ONLY is set
        assert service.supports_response == SupportsResponse.ONLY


class TestPurgeAreaHistory:
    """Tests for the purge_area_history service."""

    async def test_purge_unknown_area_raises_validation_error(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """A bogus area_id must raise ServiceValidationError with guidance."""
        _setup_coordinator_test(hass, mock_config_entry, coordinator)

        known_ids = sorted(a.config.area_id for a in coordinator.areas.values())
        call = _create_service_call(area_id="does_not_exist")
        with pytest.raises(ServiceValidationError) as excinfo:
            await _purge_area_history(hass, call)

        message = str(excinfo.value)
        assert "does_not_exist" in message
        assert "The configured ones are" in message
        for area_id in known_ids:
            assert area_id in message

    async def test_purge_area_history_deletes_only_target(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Purging one area forgets only that one; others keep their learning."""
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        target_name = coordinator.get_area_names()[0]
        target_area = coordinator.get_area(target_name)
        target_area.prior.set_global_prior(0.42)
        other = {"name": "Other", "prior": {"global_prior": 0.31}}
        learned = coordinator.learned_state
        learned.capture(target_area, {})
        learned.areas["other_id"] = dict(other)

        # Avoid async_request_refresh pulling in real HA plumbing: stub it.
        coordinator.async_request_refresh = AsyncMock()

        call = _create_service_call(area_id=target_area.config.area_id)
        result = await _purge_area_history(hass, call)

        assert result["area_id"] == target_area.config.area_id
        assert result["area_name"] == target_name
        assert result["shell_repersisted"] is True
        # Saved again as it now is: unlearned.
        saved = learned.areas[target_area.statistics_key]
        assert saved["prior"]["global_prior"] is None
        assert learned.areas["other_id"] == other

    async def test_purge_reloads_adjacency_snapshot(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """The purge drops the area's learned transitions from the snapshot."""
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        target_name = coordinator.get_area_names()[0]
        target_area = coordinator.get_area(target_name)

        coordinator.transitions.shadow.seed(
            {"Hallway|": {0: {target_name: 4.0}}}, dt_util.utcnow()
        )
        await coordinator.transitions.async_load_snapshot()
        snapshot = coordinator.transitions.snapshot
        assert snapshot.counts == {("Hallway", ""): {0: {target_name: 4.0}}}

        coordinator.async_request_refresh = AsyncMock()
        call = _create_service_call(area_id=target_area.config.area_id)
        await _purge_area_history(hass, call)

        snapshot = coordinator.transitions.snapshot
        assert snapshot.counts == {}

    async def test_purge_removes_only_the_target_rooms_tracker(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """The purge resets the target's tracker and occupancy decision."""
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        target = coordinator.get_area_names()[0]
        area = coordinator.get_area(target)
        other = RoomTracker()
        coordinator.room_trackers.trackers.update(
            {target: RoomTracker(), "Other": other}
        )
        coordinator.room_trackers.latch.update({target: True, "Other": True})
        coordinator.async_request_refresh = AsyncMock()

        await _purge_area_history(
            hass, _create_service_call(area_id=area.config.area_id)
        )

        assert coordinator.room_trackers.tracker_for(target) is None
        assert not coordinator.room_trackers.occupied_latch(target)
        assert coordinator.room_trackers.tracker_for("Other") is other
        assert coordinator.room_trackers.occupied_latch("Other")

    def test_find_area_by_area_id_returns_match(
        self,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """_find_area_by_area_id resolves by area_id, returns None otherwise."""
        target_name = coordinator.get_area_names()[0]
        target_area = coordinator.get_area(target_name)
        target_area_id = target_area.config.area_id

        name, area = _find_area_by_area_id(coordinator, target_area_id)
        assert name == target_name
        assert area is target_area

        miss_name, miss_area = _find_area_by_area_id(coordinator, "not_a_real_id")
        assert miss_name is None
        assert miss_area is None


class TestExportConfig:
    """The export users paste into bug reports."""

    async def test_areas_come_from_their_subentries(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        # Regression: the export read the legacy CONF_AREAS key, which v19
        # emptied when areas moved into subentries, so it returned an export
        # with no areas in it at all.
        _setup_coordinator_test(hass, mock_config_entry, coordinator)

        result = await _export_config(hass, _create_service_call())

        areas = result[CONF_AREAS]
        assert areas, "the export has no areas"
        assert len(areas) == len(coordinator.get_area_names())
        configured = {
            coordinator.get_area(name).config.area_id
            for name in coordinator.get_area_names()
        }
        assert {area[CONF_AREA_ID] for area in areas} == configured
        # Sensors have to survive the export or it cannot describe an instance.
        assert any(area.get(CONF_MOTION_SENSORS) for area in areas)

    async def test_area_id_is_the_first_key_of_each_area(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        _setup_coordinator_test(hass, mock_config_entry, coordinator)

        result = await _export_config(hass, _create_service_call())

        for area in result[CONF_AREAS]:
            assert next(iter(area)) == CONF_AREA_ID

    async def test_global_settings_are_included(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        coordinator.config_entry.options = {"sleep_start": "22:30:00"}

        result = await _export_config(hass, _create_service_call())

        assert result["sleep_start"] == "22:30:00"

    async def test_a_legacy_entry_still_exports_its_areas(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        # An entry that has not been migrated yet keeps its areas in the
        # legacy list; the export has to describe that instance too.
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        legacy = [{CONF_AREA_ID: "legacy_area", CONF_THRESHOLD: 55.0}]
        coordinator.config_entry.subentries = {}
        coordinator.config_entry.data = {CONF_AREAS: legacy}

        result = await _export_config(hass, _create_service_call())

        assert [area[CONF_AREA_ID] for area in result[CONF_AREAS]] == ["legacy_area"]


class TestSetAreaOption:
    """The one automatable write path into an area's configuration."""

    def _area(self, coordinator: AreaOccupancyCoordinator):
        name = coordinator.get_area_names()[0]
        return name, coordinator.get_area(name)

    async def test_sets_a_tunable_through_the_shared_validator(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        area_name, area = self._area(coordinator)
        area.config.update_config = AsyncMock()

        result = await _set_area_option(
            hass,
            _create_service_call(area_id=area.config.area_id, threshold=70.0),
        )

        area.config.update_config.assert_awaited_once_with({CONF_THRESHOLD: 70.0})
        assert result["area_name"] == area_name
        assert result["updated"] == {CONF_THRESHOLD: 70.0}

    async def test_only_the_named_options_are_written(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        # A call that names one option must not rewrite the rest of the area.
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        _, area = self._area(coordinator)
        area.config.update_config = AsyncMock()

        await _set_area_option(
            hass,
            _create_service_call(area_id=area.config.area_id, wasp_enabled=True),
        )

        # wasp_enabled is the hold's switch under its old name (#705).
        assert area.config.update_config.await_args[0][0] == {
            CONF_CLOSED_DOOR_HOLD: True
        }

    async def test_invalid_value_is_rejected_before_it_is_stored(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        _, area = self._area(coordinator)
        area.config.update_config = AsyncMock()

        with pytest.raises(ServiceValidationError, match="between 1 and 100"):
            await _set_area_option(
                hass,
                _create_service_call(area_id=area.config.area_id, threshold=150.0),
            )

        area.config.update_config.assert_not_awaited()

    async def test_a_setting_stored_earlier_is_not_blamed_on_the_call(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        _, area = self._area(coordinator)
        area.config.update_config = AsyncMock()

        with (
            patch(
                "custom_components.area_occupancy.service.validate_area_config",
                return_value={"base": "motion_required"},
            ),
            pytest.raises(ServiceValidationError) as err,
        ):
            await _set_area_option(
                hass,
                _create_service_call(area_id=area.config.area_id, threshold=50.0),
            )

        assert err.value.translation_key == "stored_options_invalid"
        assert "motion_required" not in str(err.value)
        area.config.update_config.assert_not_awaited()

    async def test_half_life_matching_the_purpose_default_is_normalised(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """The #439/#440 rule applies here too, not just in the config flow.

        Setting the half-life to exactly the area's own purpose default must
        store the 0 sentinel, so the area keeps following its purpose instead
        of pinning a value that only looks the same today.
        """
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        _, area = self._area(coordinator)
        area.config.update_config = AsyncMock()
        purpose_default = int(get_default_decay_half_life(area.config.purpose))

        await _set_area_option(
            hass,
            _create_service_call(
                area_id=area.config.area_id, decay_half_life=purpose_default
            ),
        )

        assert area.config.update_config.await_args[0][0] == {CONF_DECAY_HALF_LIFE: 0}

    async def test_a_custom_half_life_is_preserved(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        _, area = self._area(coordinator)
        area.config.update_config = AsyncMock()

        await _set_area_option(
            hass, _create_service_call(area_id=area.config.area_id, decay_half_life=123)
        )

        assert area.config.update_config.await_args[0][0] == {CONF_DECAY_HALF_LIFE: 123}

    async def test_out_of_range_half_life_is_rejected(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        _, area = self._area(coordinator)
        area.config.update_config = AsyncMock()

        with pytest.raises(
            ServiceValidationError, match="between 10 seconds and 1 hour"
        ):
            await _set_area_option(
                hass,
                _create_service_call(area_id=area.config.area_id, decay_half_life=9),
            )

    async def test_unknown_area_raises_with_guidance(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        _setup_coordinator_test(hass, mock_config_entry, coordinator)

        with pytest.raises(ServiceValidationError) as excinfo:
            await _set_area_option(
                hass, _create_service_call(area_id="nope", threshold=50)
            )

        assert "nope" in str(excinfo.value)
        assert "The configured ones are" in str(excinfo.value)

    def test_schema_rejects_a_call_that_changes_nothing(self) -> None:
        with pytest.raises(vol.Invalid, match="at least one option"):
            SET_AREA_OPTION_SCHEMA({"area_id": "living_room"})

    def test_schema_coerces_a_duration_half_life_to_whole_seconds(self) -> None:
        data = SET_AREA_OPTION_SCHEMA(
            {"area_id": "living_room", "decay_half_life": {"minutes": 5}}
        )
        assert data[CONF_DECAY_HALF_LIFE] == 300

    def test_structural_configuration_is_not_settable(self) -> None:
        """Sensors, adjacency and the area id itself stay in the UI.

        Adjacency in particular has to be mirrored onto the neighbouring
        areas, which only the config flow does.
        """
        for key in (
            "motion_sensors",
            "adjacent_areas",
            "custom_binary_sensors",
            "purpose",
        ):
            assert key not in SETTABLE_AREA_OPTIONS
            with pytest.raises(vol.Invalid):
                SET_AREA_OPTION_SCHEMA({"area_id": "living_room", key: "x"})


CALLS: dict[str, dict[str, Any]] = {
    "run_analysis": {},
    "export_config": {},
    "purge_area_history": {"area_id": "office"},
    "backfill_room_tracker": {},
    "export_training_data": {},
    "get_time_priors": {},
    "get_forecast": {"area_id": ["office"]},
    "get_floor_plan": {},
    "set_area_option": {"area_id": "office", "threshold": 60},
    "tag_area": {"area_id": "office", "occupied": True},
    "end_area_tag": {"area_id": "office"},
    "get_prompts": {},
}


async def test_an_unexpected_error_reaches_the_caller_as_one_of_home_assistants(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    load(hass, coordinator)
    await async_setup_services(hass)
    with (
        patch(
            "custom_components.area_occupancy.service.iter_area_subentries",
            side_effect=OSError("disk"),
        ),
        pytest.raises(HomeAssistantError, match="export_config failed: disk"),
    ):
        await hass.services.async_call(
            DOMAIN, "export_config", blocking=True, return_response=True
        )


class TestActionsWhileNotLoaded:
    """The actions are always there; calling one says AOD isn't loaded (#1157)."""

    async def test_every_action_is_checked_here(self, hass: HomeAssistant) -> None:
        await async_setup_services(hass)
        assert set(hass.services.async_services()[DOMAIN]) == set(CALLS)

    @pytest.mark.parametrize("action", CALLS)
    async def test_it_says_so(self, hass: HomeAssistant, action: str) -> None:
        unload(hass)
        await async_setup_services(hass)
        with pytest.raises(ServiceValidationError, match="isn't loaded"):
            await hass.services.async_call(
                DOMAIN, action, CALLS[action], blocking=True, return_response=True
            )


class TestGetTimePriors:
    """Tests for the get_time_priors service (weekly occupancy forecast)."""

    @staticmethod
    def _seed_prior(area: Any, slots: dict[tuple[int, int], float]) -> None:
        """Warm an area's prior cache so the service needs no DB access."""
        area.prior.global_prior = 0.5
        area.prior._cached_time_priors = dict(slots)  # noqa: SLF001

    async def test_get_time_priors_all_areas(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """With no area_id, every configured area's forecast is returned."""
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        for area_name in coordinator.get_area_names():
            self._seed_prior(
                coordinator.get_area(area_name), {(0, 0): 0.4, (6, 23): 0.6}
            )

        result = await _get_time_priors(hass, _create_service_call())

        assert set(result) == {"slot_minutes", "generated_at", "areas"}
        assert result["slot_minutes"] == DEFAULT_SLOT_MINUTES
        assert isinstance(result["generated_at"], str)
        assert "T" in result["generated_at"]

        for area_name in coordinator.get_area_names():
            area = coordinator.get_area(area_name)
            data = result["areas"][area_name]
            assert set(data) == {
                "area_id",
                "global_prior",
                "slot_minutes",
                "current_slot",
                "threshold",
                "tau_slots",
                "slots",
                "slots_baseline",
                "slots_raw",
                "data_points",
            }
            # The four per-slot maps are parallel: same keys, one entry each.
            assert (
                set(data["slots"])
                == set(data["slots_baseline"])
                == set(data["slots_raw"])
                == set(data["data_points"])
            )
            assert data["area_id"] == area.config.area_id
            assert data["global_prior"] == 0.5
            assert data["slot_minutes"] == DEFAULT_SLOT_MINUTES
            # Slots keyed "day,slot"; the response wires through prior_for().
            # The baseline, not "slots": those blend in the live probability
            # for the slots just ahead of now, so they'd depend on the clock.
            assert data["slots_baseline"]["0,0"] == round(area.prior.prior_for(0, 0), 4)
            assert data["slots_baseline"]["6,23"] == round(
                area.prior.prior_for(6, 23), 4
            )

    async def test_get_time_priors_single_area(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """A supplied area_id restricts the response to that area only."""
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        target_name = coordinator.get_area_names()[0]
        target = coordinator.get_area(target_name)
        self._seed_prior(target, {(1, 1): 0.5})

        result = await _get_time_priors(
            hass, _create_service_call(area_id=target.config.area_id)
        )

        assert set(result["areas"]) == {target_name}
        assert result["areas"][target_name]["area_id"] == target.config.area_id

    async def test_get_time_priors_unknown_area_raises(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """An unknown area_id raises ServiceValidationError with guidance."""
        _setup_coordinator_test(hass, mock_config_entry, coordinator)

        call = _create_service_call(area_id="does_not_exist")
        with pytest.raises(ServiceValidationError) as excinfo:
            await _get_time_priors(hass, call)

        message = str(excinfo.value)
        assert "does_not_exist" in message
        assert "The configured ones are" in message

    async def test_get_time_priors_registered_supports_response_only(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """The service registers with SupportsResponse.ONLY."""
        load(hass, coordinator)
        await async_setup_services(hass)

        services = hass.services.async_services().get(DOMAIN, {})
        assert "get_time_priors" in services
        assert services["get_time_priors"].supports_response == SupportsResponse.ONLY

    async def test_get_time_priors_includes_all_areas_aggregate(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """The 'All Areas' aggregate zone is included in the full response."""
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        for area_name in coordinator.get_area_names():
            self._seed_prior(
                coordinator.get_area(area_name), {(0, 0): 0.4, (6, 23): 0.6}
            )

        result = await _get_time_priors(hass, _create_service_call())

        assert "All Areas" in result["areas"]
        agg = result["areas"]["All Areas"]
        assert agg["area_id"] == "all_areas"
        assert agg["aggregate"] is True
        # Single member → the aggregate equals that member's forecast
        # (the baseline: "slots" near now depend on the clock).
        area = coordinator.get_area(coordinator.get_area_names()[0])
        assert agg["slots_baseline"]["0,0"] == round(area.prior.prior_for(0, 0), 4)

    async def test_get_time_priors_filter_selects_aggregate(
        self,
        hass: HomeAssistant,
        mock_config_entry: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """An area_id of 'all_areas' returns only the aggregate zone."""
        _setup_coordinator_test(hass, mock_config_entry, coordinator)
        for area_name in coordinator.get_area_names():
            self._seed_prior(coordinator.get_area(area_name), {(0, 0): 0.5})

        result = await _get_time_priors(hass, _create_service_call(area_id="all_areas"))

        assert set(result["areas"]) == {"All Areas"}


def test_an_automatic_half_life_is_reported_as_the_purposes(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """0 means automatic; the analysis result gives the number in use."""
    area = coordinator.get_area(coordinator.get_area_names()[0])
    with patch.object(area.config.decay, "half_life", 0):
        result = _build_analysis_data(hass, area, area.area_name)
    assert result["current_prior"] is not None
    assert result["half_life"] == get_default_decay_half_life(area.config.purpose)
