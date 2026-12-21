"""Tests for data.entity module."""

from contextlib import contextmanager
from datetime import datetime, timedelta
import math
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from custom_components.area_occupancy.const import (
    CONF_SLEEP_END,
    CONF_SLEEP_START,
    DEFAULT_BUTTON_PULSE_DURATION,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.decay import Decay
from custom_components.area_occupancy.data.entity import (
    Entity,
    EntityFactory,
    EntityManager,
    SleepOverrideProvider,
)
from custom_components.area_occupancy.data.entity_type import EntityType, InputType
from custom_components.area_occupancy.data.purpose import AreaPurpose
from custom_components.area_occupancy.data.types import GaussianParams
from homeassistant.components.lock import LockState
from homeassistant.const import STATE_OFF, STATE_ON, STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

# ruff: noqa: SLF001


def _set_states_get(hass, mock_get):
    """Helper to set hass.states.get by replacing the entire states object."""
    # Replace the entire states object with a mock that has a get method
    mock_states = MagicMock()
    mock_states.get = mock_get
    mock_states.async_set = hass.states.async_set  # Preserve async_set
    mock_states.async_all = hass.states.async_all  # Preserve other methods if needed
    object.__setattr__(hass, "states", mock_states)


# Helper functions to reduce code duplication
def create_test_entity(
    entity_id: str = "test",
    entity_type: Mock | EntityType = None,
    prob_given_true: float = 0.25,
    prob_given_false: float = 0.05,
    decay: Mock | Decay = None,
    coordinator: Mock | None = None,
    hass: Mock | None = None,
    **kwargs,
) -> Entity:
    """Create a test Entity instance with default values."""
    if entity_type is None:
        entity_type = EntityType(
            input_type=InputType.MOTION,
            weight=0.8,
            prob_given_true=prob_given_true,
            prob_given_false=prob_given_false,
            active_states=[STATE_ON],
        )
    if decay is None:
        decay = Decay(half_life=60.0)  # half_life is required
    if hass is None:
        if coordinator is not None:
            hass = coordinator.hass
        else:
            hass = Mock()

    # Set default analysis_error based on entity type
    if "analysis_error" not in kwargs:
        if entity_type.input_type == InputType.MOTION:
            kwargs["analysis_error"] = "motion_sensor_excluded"
        else:
            kwargs["analysis_error"] = "not_analyzed"

    return Entity(
        entity_id=entity_id,
        type=entity_type,
        prob_given_true=prob_given_true,
        prob_given_false=prob_given_false,
        decay=decay,
        hass=hass,
        last_updated=dt_util.utcnow(),
        previous_evidence=kwargs.get("previous_evidence"),
        analysis_error=kwargs.get("analysis_error"),
    )


def create_test_entity_manager(
    coordinator: AreaOccupancyCoordinator | None = None, area_name: str | None = None
) -> EntityManager:
    """Create a test EntityManager instance with real coordinator.

    Args:
        coordinator: Real coordinator instance (will use coordinator if None)
        area_name: Area name to use (will use first area from coordinator if None)
    """
    if coordinator is None:
        # This will be provided by fixture
        raise ValueError("coordinator must be provided")

    if area_name is None:
        area_name = coordinator.get_area_names()[0]

    with patch(
        "custom_components.area_occupancy.data.entity.EntityFactory"
    ) as mock_factory_class:
        mock_factory = Mock()
        mock_factory.create_all_from_config.return_value = {}
        mock_factory_class.return_value = mock_factory

        return EntityManager(coordinator, area_name=area_name)


def create_mock_entities_with_states() -> dict[str, Mock]:
    """Create mock entities with different states for testing."""
    active_entity = Mock()
    active_entity.state = STATE_ON
    active_entity.evidence = True
    active_entity.decay.is_decaying = False

    inactive_entity = Mock()
    inactive_entity.state = "off"
    inactive_entity.evidence = False
    inactive_entity.decay.is_decaying = False

    decaying_entity = Mock()
    decaying_entity.evidence = False
    decaying_entity.decay.is_decaying = True

    return {
        "active": active_entity,
        "inactive": inactive_entity,
        "decaying": decaying_entity,
    }


class TestEntity:
    """Test the Entity class."""

    def test_initialization(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test entity initialization."""
        entity_type = EntityType(
            input_type=InputType.MOTION,
            weight=0.8,
            prob_given_true=0.25,
            prob_given_false=0.05,
            active_states=[STATE_ON],
        )
        decay = Decay(half_life=60.0)  # half_life is required
        entity = create_test_entity(
            entity_type=entity_type,
            decay=decay,
            coordinator=coordinator,
        )

        assert entity.entity_id == "test"
        assert entity.type == entity_type
        assert entity.prob_given_true == 0.25
        assert entity.prob_given_false == 0.05
        assert entity.decay == decay
        assert entity.hass == coordinator.hass

    def test_initialization_both_hass_and_state_provider_raises_error(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that providing both hass and state_provider raises ValueError."""
        entity_type = EntityType(
            input_type=InputType.MOTION,
            weight=0.8,
            prob_given_true=0.25,
            prob_given_false=0.05,
            active_states=[STATE_ON],
        )
        decay = Decay(half_life=60.0)

        def state_provider(_):
            return None

        with pytest.raises(
            ValueError, match="Cannot provide both hass and state_provider"
        ):
            Entity(
                entity_id="test",
                type=entity_type,
                prob_given_true=0.25,
                prob_given_false=0.05,
                decay=decay,
                hass=coordinator.hass,
                state_provider=state_provider,
            )

    def test_initialization_neither_hass_nor_state_provider_raises_error(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that providing neither hass nor state_provider raises ValueError."""
        entity_type = EntityType(
            input_type=InputType.MOTION,
            weight=0.8,
            prob_given_true=0.25,
            prob_given_false=0.05,
            active_states=[STATE_ON],
        )
        decay = Decay(half_life=60.0)

        with pytest.raises(
            ValueError, match="Either hass or state_provider must be provided"
        ):
            Entity(
                entity_id="test",
                type=entity_type,
                prob_given_true=0.25,
                prob_given_false=0.05,
                decay=decay,
                hass=None,
                state_provider=None,
            )


class TestEntityManager:
    """Test the EntityManager class."""

    def test_initialization(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test manager initialization."""
        area_name = coordinator.get_area_names()[0]
        manager = create_test_entity_manager(coordinator, area_name)

        assert manager.coordinator == coordinator
        assert manager._entities == {}

    @pytest.mark.parametrize(
        ("area_name", "error_message"),
        [
            (None, "Area name is required in multi-area architecture"),
            ("nonexistent", "Area 'nonexistent' not found"),
        ],
    )
    def test_initialization_invalid_area_name(
        self,
        coordinator: AreaOccupancyCoordinator,
        area_name: str | None,
        error_message: str,
    ) -> None:
        """Test EntityManager initialization with invalid area_name raises ValueError."""
        with pytest.raises(ValueError, match=error_message):
            EntityManager(coordinator, area_name=area_name)

    @pytest.mark.parametrize(
        ("property_name", "expected_entities"),
        [
            (
                "active_entities",
                ["active", "decaying"],
            ),  # Both evidence=True and decay.is_decaying=True
            (
                "inactive_entities",
                ["inactive"],
            ),  # Only evidence=False and decay.is_decaying=False
            ("decaying_entities", ["decaying"]),  # Only decay.is_decaying=True
        ],
    )
    def test_entity_filtering_properties(
        self,
        coordinator: AreaOccupancyCoordinator,
        property_name: str,
        expected_entities: list[str],
    ) -> None:
        """Test entity filtering properties (active, inactive, decaying)."""
        area_name = coordinator.get_area_names()[0]
        manager = create_test_entity_manager(coordinator, area_name)
        mock_entities = create_mock_entities_with_states()
        manager._entities = mock_entities

        filtered_entities = getattr(manager, property_name)
        assert len(filtered_entities) == len(expected_entities)
        for entity_name in expected_entities:
            assert mock_entities[entity_name] in filtered_entities

    def test_get_entity(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test getting entity by ID."""
        area_name = coordinator.get_area_names()[0]
        manager = create_test_entity_manager(coordinator, area_name)
        mock_entity = Mock()
        manager._entities = {"test": mock_entity}

        result = manager.get_entity("test")
        assert result == mock_entity

        with pytest.raises(
            ValueError, match="Entity not found for entity: nonexistent"
        ):
            manager.get_entity("nonexistent")

    def test_add_entity(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test adding entity to manager."""
        area_name = coordinator.get_area_names()[0]
        manager = create_test_entity_manager(coordinator, area_name)
        mock_entity = Mock()
        mock_entity.entity_id = "test"

        manager.add_entity(mock_entity)

        assert manager._entities["test"] == mock_entity


class TestEntityPropertiesAndMethods:
    """Test entity properties and methods."""

    @pytest.fixture
    def test_entity(self, coordinator: AreaOccupancyCoordinator) -> Entity:
        """Create a test entity for property testing."""
        return create_test_entity(coordinator=coordinator)

    def test_state_property_edge_cases(
        self, test_entity: Entity, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test state property with edge cases."""
        # Test with no state available
        original_states = coordinator.hass.states
        _set_states_get(coordinator.hass, lambda _: None)
        try:
            assert test_entity.state is None
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

        # Test with state but no state attribute
        mock_state = Mock()
        mock_state.state = "test_state"
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            assert test_entity.state == "test_state"
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_state_property_with_state_provider(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test state property with state_provider instead of hass."""
        entity_type = EntityType(
            input_type=InputType.MOTION,
            weight=0.8,
            prob_given_true=0.25,
            prob_given_false=0.05,
            active_states=[STATE_ON],
        )
        decay = Decay(half_life=60.0)

        # Create state provider that returns object with .state attribute
        mock_state_obj = Mock()
        mock_state_obj.state = "on"

        def state_provider(entity_id):
            if entity_id == "test":
                return mock_state_obj
            return None

        entity = Entity(
            entity_id="test",
            type=entity_type,
            prob_given_true=0.25,
            prob_given_false=0.05,
            decay=decay,
            hass=None,
            state_provider=state_provider,
        )

        assert entity.state == "on"

        # Test with state_provider returning direct value
        def state_provider_direct(entity_id):
            if entity_id == "test":
                return "off"
            return None

        entity.state_provider = state_provider_direct
        assert entity.state == "off"

        # Test with state_provider returning None
        def state_provider_none(entity_id):
            return None

        entity.state_provider = state_provider_none
        assert entity.state is None

    def test_name_property_with_state_provider(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test name property with state_provider."""
        entity_type = EntityType(
            input_type=InputType.MOTION,
            weight=0.8,
            prob_given_true=0.25,
            prob_given_false=0.05,
            active_states=[STATE_ON],
        )
        decay = Decay(half_life=60.0)

        # Create state provider that returns object with .name attribute
        mock_state_obj = Mock()
        mock_state_obj.name = "Test Sensor"

        def state_provider(entity_id):
            if entity_id == "test":
                return mock_state_obj
            return None

        entity = Entity(
            entity_id="test",
            type=entity_type,
            prob_given_true=0.25,
            prob_given_false=0.05,
            decay=decay,
            hass=None,
            state_provider=state_provider,
        )

        assert entity.name == "Test Sensor"

        # Test with state_provider returning object without name
        mock_state_obj_no_name = Mock()
        del mock_state_obj_no_name.name

        def state_provider_no_name(entity_id):
            if entity_id == "test":
                return mock_state_obj_no_name
            return None

        entity.state_provider = state_provider_no_name
        assert entity.name is None

        # Test with state_provider returning None
        def state_provider_none(entity_id):
            return None

        entity.state_provider = state_provider_none
        assert entity.name is None

    @pytest.mark.parametrize(
        ("state_value", "expected_available"),
        [
            (STATE_ON, True),
            ("unavailable", False),
            (None, False),
        ],
    )
    def test_available_property(
        self,
        test_entity: Entity,
        coordinator: AreaOccupancyCoordinator,
        state_value: str | None,
        expected_available: bool,
    ) -> None:
        """Test available property with different states."""
        original_states = coordinator.hass.states
        try:
            if state_value is None:
                _set_states_get(coordinator.hass, lambda _: None)
            else:
                mock_state = Mock()
                mock_state.state = state_value
                _set_states_get(coordinator.hass, lambda _: mock_state)
            assert test_entity.available is expected_available
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    @pytest.mark.parametrize(
        ("state_value", "expected_evidence"),
        [
            ("15", True),  # Within range (10, 20)
            ("25", False),  # Outside range
            ("invalid", False),  # Invalid value
        ],
    )
    def test_evidence_with_active_range(
        self,
        coordinator: AreaOccupancyCoordinator,
        state_value: str,
        expected_evidence: bool,
    ) -> None:
        """Test evidence property with active range."""
        mock_entity_type = Mock()
        mock_entity_type.active_range = (10, 20)
        mock_entity_type.active_states = None  # Ensure this is None for range test

        entity = create_test_entity(
            entity_type=mock_entity_type,
            coordinator=coordinator,
        )

        original_states = coordinator.hass.states
        mock_state = Mock()
        mock_state.state = state_value
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            assert entity.evidence is expected_evidence
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_button_state_change_is_short_lived_presence_evidence(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A state-reported button press uses the configured presence window."""
        entity = create_test_entity(
            entity_type=EntityType(InputType.BUTTON),
            coordinator=coordinator,
        )

        assert entity.evidence is False
        pressed_at = dt_util.utcnow()
        _set_states_get(
            coordinator.hass,
            lambda _: Mock(state=pressed_at.isoformat()),
        )
        assert entity.has_new_evidence() is True
        assert entity.evidence is True
        assert entity.decay.is_decaying is True

        entity.press_recorded_at = dt_util.utcnow() - timedelta(
            seconds=DEFAULT_BUTTON_PULSE_DURATION + 1
        )
        assert entity.evidence is False

    def test_button_state_change_can_be_ignored_when_area_is_occupied(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """An ignored button press must not create presence evidence."""
        entity = create_test_entity(
            entity_type=EntityType(InputType.BUTTON),
            coordinator=coordinator,
        )
        pressed_at = dt_util.utcnow()
        _set_states_get(
            coordinator.hass,
            lambda _: Mock(state=pressed_at.isoformat()),
        )

        assert entity.has_new_evidence(count_button_press=False) is False
        assert entity.evidence is False

    def test_ignored_button_press_keeps_the_recorded_press_fade(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A press ignored mid-pulse must not cancel the recorded press's fade."""
        entity = create_test_entity(
            entity_type=EntityType(InputType.BUTTON),
            coordinator=coordinator,
        )
        first = dt_util.utcnow()
        _set_states_get(coordinator.hass, lambda _: Mock(state=first.isoformat()))
        assert entity.has_new_evidence() is True
        fade_start = entity.decay.decay_start

        second = first + timedelta(seconds=1)
        _set_states_get(coordinator.hass, lambda _: Mock(state=second.isoformat()))
        entity.has_new_evidence(count_button_press=False)

        assert entity.evidence is True
        assert entity.decay.is_decaying is True
        assert entity.decay.decay_start == fade_start

    def test_stale_button_state_change_does_not_start_decay(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A restored old button timestamp must not count as a new press."""
        entity = create_test_entity(
            entity_type=EntityType(InputType.BUTTON),
            coordinator=coordinator,
        )
        pressed_at = dt_util.utcnow() - timedelta(
            seconds=DEFAULT_BUTTON_PULSE_DURATION + 1
        )
        _set_states_get(
            coordinator.hass,
            lambda _: Mock(state=pressed_at.isoformat()),
        )

        assert entity.has_new_evidence() is False
        assert entity.press_recorded_at is None
        assert entity.evidence is False
        assert entity.decay.is_decaying is False

    def test_event_button_state_change_is_a_press(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """An event entity's action state is a press, timed by last_changed.

        Zigbee2MQTT buttons (e.g. the IKEA Bilresa) expose ``event``
        entities whose state is the action, not a timestamp.
        """
        entity = create_test_entity(
            entity_type=EntityType(InputType.BUTTON),
            coordinator=coordinator,
        )

        assert entity.evidence is False
        _set_states_get(
            coordinator.hass,
            lambda _: Mock(state="single", last_changed=dt_util.utcnow()),
        )
        assert entity.has_new_evidence() is True
        assert entity.evidence is True
        assert entity.decay.is_decaying is True

    def test_stale_event_button_state_change_does_not_start_decay(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """An old action state restored after a restart is not a new press."""
        entity = create_test_entity(
            entity_type=EntityType(InputType.BUTTON),
            coordinator=coordinator,
        )
        changed_at = dt_util.utcnow() - timedelta(
            seconds=DEFAULT_BUTTON_PULSE_DURATION + 1
        )
        _set_states_get(
            coordinator.hass,
            lambda _: Mock(state="single", last_changed=changed_at),
        )

        assert entity.has_new_evidence() is False
        assert entity.press_recorded_at is None
        assert entity.evidence is False
        assert entity.decay.is_decaying is False

    def test_button_going_unavailable_is_not_a_press(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """An unavailable write carries no action; it must not count."""
        entity = create_test_entity(
            entity_type=EntityType(InputType.BUTTON),
            coordinator=coordinator,
        )
        _set_states_get(
            coordinator.hass,
            lambda _: Mock(state=STATE_UNAVAILABLE, last_changed=dt_util.utcnow()),
        )

        assert entity.has_new_evidence() is False
        assert entity.press_recorded_at is None
        assert entity.evidence is False

    def test_repeated_press_restarts_the_pulse_decay(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A press during a fade restarts the pulse's decay clock."""
        entity = create_test_entity(
            entity_type=EntityType(InputType.BUTTON),
            coordinator=coordinator,
        )
        entity.record_press(dt_util.utcnow())
        assert entity.decay.is_decaying is True
        # Simulate the fade already running: a stale decay start.
        entity.decay.decay_start = dt_util.utcnow() - timedelta(seconds=60)

        entity.record_press(dt_util.utcnow())

        assert entity.decay.is_decaying is True
        assert entity.decay.decay_start > dt_util.utcnow()

    def test_press_time_for_report(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Reports are presses by state kind.

        Fresh timestamp, stale timestamp, action name, or unavailable.
        """
        entity = create_test_entity(
            entity_type=EntityType(InputType.BUTTON),
            coordinator=coordinator,
        )
        now = dt_util.utcnow()
        reported = now + timedelta(seconds=1)

        fresh = entity.press_time_for_report(now.isoformat(), reported)
        assert fresh is not None
        assert abs((fresh - now).total_seconds()) < 1

        stale = (now - timedelta(seconds=DEFAULT_BUTTON_PULSE_DURATION + 1)).isoformat()
        assert entity.press_time_for_report(stale, reported) is None

        action = entity.press_time_for_report("single", reported)
        assert action == reported

        assert entity.press_time_for_report(STATE_UNAVAILABLE, reported) is None
        assert entity.press_time_for_report(None, reported) is None

    def test_has_new_evidence_transitions(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test has_new_evidence method with evidence transitions."""
        # Create a proper mock entity type with active_states
        mock_entity_type = Mock()
        mock_entity_type.active_states = [STATE_ON]
        mock_entity_type.active_range = None

        entity = create_test_entity(
            entity_type=mock_entity_type,
            coordinator=coordinator,
        )

        original_states = coordinator.hass.states
        # Test initial state: entity becomes available with positive evidence (unknown→on)
        mock_state = Mock()
        mock_state.state = STATE_ON
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            assert (
                entity.has_new_evidence()
            )  # Should trigger refresh for unknown→occupied

            # Test transition from True to False
            mock_state.state = "off"
            assert entity.has_new_evidence()  # Should detect transition

            # Test transition from False to True
            mock_state.state = STATE_ON
            assert entity.has_new_evidence()  # Should detect transition
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

        # Test unknown→off (None→False) does NOT trigger refresh
        entity2 = create_test_entity(
            entity_type=mock_entity_type,
            coordinator=coordinator,
            previous_evidence=None,
        )
        mock_state_off = Mock()
        mock_state_off.state = "off"
        _set_states_get(coordinator.hass, lambda _: mock_state_off)
        try:
            assert not entity2.has_new_evidence()  # No refresh for unknown→clear
            assert entity2.previous_evidence is False
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_has_new_evidence_lock_unlocked_active(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test has_new_evidence for a LOCK entity with the default 'unlocked' active state."""
        lock_entity_type = EntityType(
            input_type=InputType.LOCK,
            weight=0.3,
            prob_given_true=0.2,
            prob_given_false=0.02,
            active_states=[LockState.UNLOCKED],
        )
        entity = create_test_entity(
            entity_id="lock.front_door",
            entity_type=lock_entity_type,
            coordinator=coordinator,
        )
        assert entity.type.input_type == InputType.LOCK
        assert entity.type.active_states == [LockState.UNLOCKED]

        original_states = coordinator.hass.states
        mock_state = Mock()
        mock_state.state = LockState.UNLOCKED
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            # unknown -> unlocked is evidence of occupancy
            assert entity.has_new_evidence()
            assert entity.previous_evidence is True

            # unlocked -> locked is a transition, should refresh
            mock_state.state = LockState.LOCKED
            assert entity.has_new_evidence()
            assert entity.previous_evidence is False

            # locked -> unlocked is a transition, should refresh again
            mock_state.state = LockState.UNLOCKED
            assert entity.has_new_evidence()
            assert entity.previous_evidence is True
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_entity_properties_comprehensive(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test comprehensive entity properties including name, weight, active, decay_factor."""
        # Create entity with proper type - only use active_states, not both
        entity_type = EntityType(
            input_type=InputType.MOTION,
            weight=0.85,
            prob_given_true=0.25,
            prob_given_false=0.05,
            active_states=[STATE_ON],
            active_range=None,  # Don't provide both active_states and active_range
        )

        # Create decay with specific behavior - set up for decay_factor < 1.0
        decay = Decay(half_life=30.0)  # 30 second half-life
        decay.is_decaying = True
        # Use timezone-aware datetime to match dt_util.utcnow() in Decay class
        decay.decay_start = dt_util.utcnow() - timedelta(seconds=60)  # 1 minute ago

        entity = create_test_entity(
            entity_type=entity_type,
            decay=decay,
            coordinator=coordinator,
        )

        original_states = coordinator.hass.states
        # Test name property
        mock_state = Mock()
        mock_state.name = "Test Motion Sensor"
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            assert entity.name == "Test Motion Sensor"

            # Test weight property
            assert entity.weight == 0.85

            # Test active_states and active_range properties
            assert entity.active_states == [STATE_ON]
            assert entity.active_range is None

            # Test active property when evidence is True
            mock_state.state = STATE_ON
            assert entity.active is True

            # Test decay_factor when evidence is True (should return 1.0)
            assert entity.decay_factor == 1.0

            # Test decay_factor when evidence is False (should return decay.decay_factor)
            mock_state.state = "off"
            # decay_factor should be < 1.0 since decay is running and started 1 minute ago
            assert entity.decay_factor < 1.0
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_information_gain_highly_informative(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test information_gain for highly informative sensors (large pgt/pgf gap)."""
        # Motion sensor: prob_given_true=0.95, prob_given_false=0.02.
        entity = create_test_entity(
            prob_given_true=0.95,
            prob_given_false=0.02,
            coordinator=coordinator,
        )
        gain = entity.information_gain
        assert gain > 0.9
        assert gain <= 1.0

    def test_information_gain_uninformative(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test information_gain for uninformative sensors (pgt ≈ pgf)."""
        entity_type = EntityType(
            input_type=InputType.DOOR,
            weight=0.3,
            prob_given_true=0.50,
            prob_given_false=0.50,
            active_states=["closed"],
        )
        entity = create_test_entity(
            entity_type=entity_type,
            prob_given_true=0.50,
            prob_given_false=0.50,
            coordinator=coordinator,
            analysis_error=None,
        )
        gain = entity.information_gain
        assert gain == 0.0

    def test_information_gain_with_analysis_error(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test information_gain is clamped to 0.1 for sensors with analysis errors."""
        entity = create_test_entity(
            prob_given_true=0.95,
            prob_given_false=0.02,
            coordinator=coordinator,
            analysis_error="no_correlation",
        )
        assert entity.information_gain == 0.1

    def test_information_gain_not_analyzed_uses_likelihoods(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test information_gain for not_analyzed and motion_excluded uses likelihoods."""
        # NOT_ANALYZED should not trigger the low-gain clamp.
        entity = create_test_entity(
            prob_given_true=0.95,
            prob_given_false=0.02,
            coordinator=coordinator,
            analysis_error="not_analyzed",
        )
        assert entity.information_gain > 0.9

        # MOTION_EXCLUDED should not trigger the low-gain clamp.
        entity2 = create_test_entity(
            prob_given_true=0.95,
            prob_given_false=0.02,
            coordinator=coordinator,
            analysis_error="motion_sensor_excluded",
        )
        assert entity2.information_gain > 0.9

    def test_effective_weight(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test effective_weight = weight × information_gain."""
        # Highly informative sensor.
        entity_type = EntityType(
            input_type=InputType.MOTION,
            weight=0.85,
            prob_given_true=0.95,
            prob_given_false=0.02,
            active_states=[STATE_ON],
        )
        entity = create_test_entity(
            entity_type=entity_type,
            prob_given_true=0.95,
            prob_given_false=0.02,
            coordinator=coordinator,
        )
        assert entity.effective_weight == pytest.approx(
            entity.weight * entity.information_gain, abs=1e-6
        )
        assert entity.effective_weight > 0.8  # Nearly full weight.

    def test_effective_weight_uninformative_is_zero(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test effective_weight is zero for uninformative sensors."""
        entity_type = EntityType(
            input_type=InputType.DOOR,
            weight=0.3,
            prob_given_true=0.50,
            prob_given_false=0.50,
            active_states=["closed"],
        )
        entity = create_test_entity(
            entity_type=entity_type,
            prob_given_true=0.50,
            prob_given_false=0.50,
            coordinator=coordinator,
            analysis_error=None,
        )
        assert entity.effective_weight == 0.0

    def test_entity_methods_update_decay(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test update_decay method."""
        entity = create_test_entity(coordinator=coordinator)

        # Test update_decay
        decay_start = dt_util.utcnow()
        entity.update_decay(decay_start, True)
        assert entity.decay.decay_start == decay_start
        assert entity.decay.is_decaying is True

    def test_has_new_evidence_edge_cases(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test has_new_evidence method with edge cases and decay interactions."""
        mock_entity_type = Mock()
        mock_entity_type.active_states = [STATE_ON]
        mock_entity_type.active_range = None

        entity = create_test_entity(
            entity_type=mock_entity_type,
            coordinator=coordinator,
            previous_evidence=None,  # Start with None
        )

        original_states = coordinator.hass.states
        # Test with current evidence None (entity unavailable)
        _set_states_get(coordinator.hass, lambda _: None)
        try:
            assert not entity.has_new_evidence()
            assert entity.previous_evidence is None
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

        # Test with previous evidence None and current evidence False (unknown→clear)
        mock_state_off = Mock()
        mock_state_off.state = "off"
        _set_states_get(coordinator.hass, lambda _: mock_state_off)
        try:
            assert not entity.has_new_evidence()  # No refresh for unknown→clear
            assert entity.previous_evidence is False
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

        # Reset to None for the next test
        entity.previous_evidence = None

        # Test with previous evidence None but current evidence available (e.g. unknown→occupied)
        mock_state = Mock()
        mock_state.state = STATE_ON
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            assert (
                entity.has_new_evidence()
            )  # Should trigger refresh for unknown→occupied
            assert entity.previous_evidence is True
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

        # Test decay interaction when evidence becomes True
        entity.decay.is_decaying = True
        entity.decay.stop_decay = Mock()

        # Set state to off to establish previous_evidence as False
        mock_state_off = Mock()
        mock_state_off.state = "off"
        _set_states_get(coordinator.hass, lambda _: mock_state_off)
        try:
            entity.has_new_evidence()  # This sets previous_evidence to False
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

        # Reset the mock to count only the next call
        entity.decay.stop_decay.reset_mock()

        # Now change to on - this should trigger stop_decay
        mock_state_on = Mock()
        mock_state_on.state = STATE_ON
        _set_states_get(coordinator.hass, lambda _: mock_state_on)
        try:
            assert entity.has_new_evidence()  # Should detect transition and stop decay
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)
        # stop_decay is called twice: once for inconsistent state, once for transition
        assert entity.decay.stop_decay.call_count == 2

    def test_has_new_evidence_unavailable_transitions(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test has_new_evidence handles entity becoming unavailable correctly.

        When an entity with positive evidence becomes unavailable, decay should start.
        """
        mock_entity_type = Mock()
        mock_entity_type.active_states = [STATE_ON]
        mock_entity_type.active_range = None

        entity = create_test_entity(
            entity_type=mock_entity_type,
            coordinator=coordinator,
            previous_evidence=True,  # Entity previously had evidence
        )

        # Mock decay methods
        entity.decay.start_decay = Mock()
        entity.decay.stop_decay = Mock()
        entity.decay.is_decaying = False

        original_states = coordinator.hass.states

        # Test: Entity becomes unavailable (None state)
        _set_states_get(coordinator.hass, lambda _: None)
        try:
            result = entity.has_new_evidence()

            # Should return False (no "new evidence" to trigger refresh)
            assert result is False

            # But decay should have started since we lost positive evidence
            entity.decay.start_decay.assert_called_once()

            # previous_evidence should be updated to None
            assert entity.previous_evidence is None
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_has_new_evidence_unavailable_from_false(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test has_new_evidence when entity with no evidence becomes unavailable.

        When an entity without evidence becomes unavailable, no decay change needed.
        """
        mock_entity_type = Mock()
        mock_entity_type.active_states = [STATE_ON]
        mock_entity_type.active_range = None

        entity = create_test_entity(
            entity_type=mock_entity_type,
            coordinator=coordinator,
            previous_evidence=False,  # Entity previously had no evidence
        )

        # Mock decay methods
        entity.decay.start_decay = Mock()
        entity.decay.stop_decay = Mock()
        entity.decay.is_decaying = False

        original_states = coordinator.hass.states

        # Test: Entity becomes unavailable (None state)
        _set_states_get(coordinator.hass, lambda _: None)
        try:
            result = entity.has_new_evidence()

            # Should return False
            assert result is False

            # Decay should NOT have started (no evidence to lose)
            entity.decay.start_decay.assert_not_called()

            # previous_evidence should be updated to None
            assert entity.previous_evidence is None
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_has_new_evidence_available_with_evidence(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test has_new_evidence when unavailable entity becomes available with evidence.

        When an entity becomes available with positive evidence (e.g. unknown→occupied
        during startup), decay should stop AND a refresh should be triggered so the
        coordinator recalculates probability.
        """
        mock_entity_type = Mock()
        mock_entity_type.active_states = [STATE_ON]
        mock_entity_type.active_range = None

        entity = create_test_entity(
            entity_type=mock_entity_type,
            coordinator=coordinator,
            previous_evidence=None,  # Entity was unavailable
        )

        # Mock decay methods
        entity.decay.start_decay = Mock()
        entity.decay.stop_decay = Mock()
        entity.decay.is_decaying = True  # Decay was running

        # Record last_updated before the call
        old_last_updated = entity.last_updated

        original_states = coordinator.hass.states

        # Test: Entity becomes available with evidence
        mock_state = Mock()
        mock_state.state = STATE_ON
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            result = entity.has_new_evidence()

            # Should return True to trigger coordinator refresh (unknown→occupied)
            assert result is True

            # Decay should be stopped since entity has positive evidence
            entity.decay.stop_decay.assert_called_once()

            # previous_evidence should be updated to True
            assert entity.previous_evidence is True

            # last_updated should be stamped (same as normal transition path)
            assert entity.last_updated >= old_last_updated
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_entity_factory_create_from_db(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test EntityFactory.create_from_db method."""
        with (
            patch(
                "custom_components.area_occupancy.data.entity.EntityType"
            ) as mock_entity_type_class,
            patch(
                "custom_components.area_occupancy.data.entity.Decay"
            ) as mock_decay_class,
        ):
            # Mock the create methods
            mock_entity_type = Mock()
            # EntityType is instantiated directly in create_from_db, not via create()
            mock_entity_type_class.return_value = mock_entity_type

            mock_decay = Mock()
            mock_decay_class.return_value = (
                mock_decay  # Decay uses __init__, not create()
            )

            # Mock database entity object
            mock_db_entity = Mock()
            mock_db_entity.entity_id = "binary_sensor.test"
            mock_db_entity.entity_type = "motion"
            mock_db_entity.prob_given_true = 0.8
            mock_db_entity.prob_given_false = 0.1
            mock_db_entity.decay_start = dt_util.utcnow()
            mock_db_entity.is_decaying = False
            mock_db_entity.last_updated = dt_util.utcnow()
            mock_db_entity.evidence = True

            # Add to_dict method to return proper dictionary
            def mock_to_dict():
                return {
                    "entity_id": "binary_sensor.test",
                    "entity_type": "motion",
                    "prob_given_true": 0.8,
                    "prob_given_false": 0.1,
                    "decay_start": mock_db_entity.decay_start,
                    "is_decaying": False,
                    "last_updated": mock_db_entity.last_updated,
                    "evidence": True,
                    "weight": 0.5,  # Add default weight
                }

            mock_db_entity.to_dict = mock_to_dict

            # Mock config - get area for config access
            area_name = coordinator.get_area_names()[0]
            area = coordinator.get_area(area_name)
            area.config.decay.half_life = 300.0

            # Set configured motion sensor likelihoods (motion sensors use configured values, not database values)
            # Use non-default values (0.88/0.03) to prove configured values override both DB values (0.8/0.1)
            # and static defaults (0.95/0.02)
            area.config.sensors.motion_prob_given_true = 0.88
            area.config.sensors.motion_prob_given_false = 0.03

            # EntityFactory requires area_name
            factory = EntityFactory(coordinator, area_name=area_name)
            entity = factory.create_from_db(mock_db_entity)

            # Verify entity creation
            # Motion sensors use configured likelihoods, not database values or defaults
            assert entity.entity_id == "binary_sensor.test"
            assert entity.type == mock_entity_type
            assert entity.decay == mock_decay
            assert (
                entity.prob_given_true == 0.88
            )  # Uses configured value (0.88), not database value (0.8) or default (0.95)
            assert (
                entity.prob_given_false == 0.03
            )  # Uses configured value (0.03), not database value (0.1) or default (0.02)
            assert entity.previous_evidence is True

            # Verify factory calls - EntityType is instantiated directly
            # The actual call uses EntityType(input_type_enum, ...) not EntityType.create()
            mock_entity_type_class.assert_called()
            mock_decay_class.assert_called_once()
            # Decay is now created with __init__, not create()
            decay_call_args = mock_decay_class.call_args
            assert decay_call_args.kwargs.get("half_life") == 300.0

    @pytest.mark.parametrize(
        ("field_name", "invalid_value", "exception_type", "error_message"),
        [
            (
                "entity_id",
                "",
                ValueError,
                "Entity ID cannot be empty",
            ),
            (
                "entity_type",
                "",
                ValueError,
                "Entity type cannot be empty",
            ),
            (
                "prob_given_true",
                "invalid",
                TypeError,
                "Failed to convert numeric fields",
            ),
        ],
    )
    def test_create_from_db_validation_errors(
        self,
        coordinator: AreaOccupancyCoordinator,
        field_name: str,
        invalid_value: str,
        exception_type: type[Exception],
        error_message: str,
    ) -> None:
        """Test create_from_db validation errors."""
        area_name = coordinator.get_area_names()[0]
        factory = EntityFactory(coordinator, area_name=area_name)

        mock_db_entity = Mock()

        # Build base dict with valid values
        base_dict = {
            "entity_id": "test",
            "entity_type": "motion",
            "prob_given_true": 0.8,
            "prob_given_false": 0.1,
            "weight": 0.5,
        }
        # Override the invalid field
        base_dict[field_name] = invalid_value

        def mock_to_dict():
            return base_dict

        mock_db_entity.to_dict = mock_to_dict

        with pytest.raises(exception_type, match=error_message):
            factory.create_from_db(mock_db_entity)

    def test_entity_manager_get_entities_by_input_type(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test EntityManager.get_entities_by_input_type method."""
        # Create manager with mocked factory
        with patch(
            "custom_components.area_occupancy.data.entity.EntityFactory"
        ) as mock_factory_class:
            mock_factory = Mock()
            mock_factory.create_all_from_config.return_value = {}
            mock_factory_class.return_value = mock_factory

            # EntityManager requires area_name
            area_name = coordinator.get_area_names()[0]
            manager = EntityManager(coordinator, area_name=area_name)

            # Create test entities with different input types
            motion_entity = create_test_entity("motion_1", coordinator=coordinator)
            motion_entity.type.input_type = InputType.MOTION

            media_entity = create_test_entity("media_1", coordinator=coordinator)
            media_entity.type.input_type = InputType.MEDIA

            door_entity = create_test_entity("door_1", coordinator=coordinator)
            door_entity.type.input_type = InputType.DOOR

            manager._entities = {
                "motion_1": motion_entity,
                "media_1": media_entity,
                "door_1": door_entity,
            }

            # Test filtering by motion type
            motion_entities = manager.get_entities_by_input_type(InputType.MOTION)
            assert len(motion_entities) == 1
            assert "motion_1" in motion_entities
            assert motion_entities["motion_1"] == motion_entity

            # Test filtering by media type
            media_entities = manager.get_entities_by_input_type(InputType.MEDIA)
            assert len(media_entities) == 1
            assert "media_1" in media_entities
            assert media_entities["media_1"] == media_entity

            # Test filtering by non-existent type
            empty_entities = manager.get_entities_by_input_type(InputType.APPLIANCE)
            assert len(empty_entities) == 0

    def test_evidence_property_edge_case_no_active_config(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test evidence property when neither active_states nor active_range is configured."""
        # Create entity type with no active configuration
        mock_entity_type = Mock()
        mock_entity_type.active_states = None
        mock_entity_type.active_range = None

        entity = create_test_entity(
            entity_type=mock_entity_type,
            coordinator=coordinator,
        )

        # Set up a valid state
        original_states = coordinator.hass.states
        mock_state = Mock()
        mock_state.state = "some_state"
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            # Should return None when neither active_states nor active_range is configured
            assert entity.evidence is None
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_update_correlation(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test update_correlation method."""
        entity = create_test_entity(coordinator=coordinator)

        # Test with valid positive correlation
        correlation_data = {
            "confidence": 0.8,
            "correlation_type": "strong_positive",
            "mean_value_when_unoccupied": 10.0,
            "std_dev_when_unoccupied": 2.0,
        }
        # Store original values before update
        original_prob_true = entity.prob_given_true
        original_prob_false = entity.prob_given_false

        entity.update_correlation(correlation_data)
        # Active > 10 + 2*2 = 14
        assert entity.learned_active_range == (14.0, float("inf"))
        assert entity.active_range == (14.0, float("inf"))
        # Since occupied stats are missing, Gaussian params should not be set
        assert entity.learned_gaussian_params is None
        # prob_given_true/false should NOT be updated (no fallback)
        assert entity.prob_given_true == original_prob_true
        assert entity.prob_given_false == original_prob_false

        # Test with valid negative correlation
        correlation_data = {
            "confidence": 0.8,
            "correlation_type": "strong_negative",
            "mean_value_when_unoccupied": 10.0,
            "std_dev_when_unoccupied": 2.0,
        }
        entity.update_correlation(correlation_data)
        # Active < 10 - 2*2 = 6
        assert entity.learned_active_range == (float("-inf"), 6.0)
        assert entity.active_range == (float("-inf"), 6.0)
        # Since occupied stats are missing, Gaussian params should not be set
        assert entity.learned_gaussian_params is None
        # prob_given_true/false should NOT be updated (no fallback)
        assert entity.prob_given_true == original_prob_true
        assert entity.prob_given_false == original_prob_false

        # Test with low confidence - should set range but NOT update probabilities
        correlation_data = {
            "confidence": 0.2,
            "correlation_type": "strong_positive",
            "mean_value_when_unoccupied": 10.0,
            "std_dev_when_unoccupied": 2.0,
        }
        entity.update_correlation(correlation_data)
        # Range should be set even with low confidence
        assert entity.learned_active_range == (14.0, float("inf"))
        # Since occupied stats are missing, Gaussian params should not be set
        assert entity.learned_gaussian_params is None
        # prob_given_true/false should NOT be updated (no fallback)
        assert entity.prob_given_true == original_prob_true
        assert entity.prob_given_false == original_prob_false

        # Test with invalid data (missing keys)
        correlation_data = {
            "confidence": 0.9,
            "correlation_type": "strong_positive",
            # missing mean/std
        }
        entity.update_correlation(correlation_data)
        assert entity.learned_active_range is None

        # Test with 'none' correlation type
        correlation_data = {
            "confidence": 0.9,
            "correlation_type": "none",
            "mean_value_when_unoccupied": 10.0,
            "std_dev_when_unoccupied": 2.0,
        }
        entity.update_correlation(correlation_data)
        assert entity.learned_active_range is None

        # Test with None data
        entity.update_correlation(None)
        assert entity.learned_active_range is None

    def test_update_correlation_with_occupied_stats(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test update_correlation with occupied stats stores Gaussian params."""
        entity = create_test_entity(coordinator=coordinator)

        # Test with occupied stats provided
        correlation_data = {
            "confidence": 0.8,
            "correlation_type": "strong_positive",
            "mean_value_when_unoccupied": 10.0,
            "std_dev_when_unoccupied": 2.0,
            "mean_value_when_occupied": 20.0,
            "std_dev_when_occupied": 3.0,
        }

        entity.update_correlation(correlation_data)

        # Should store Gaussian params
        assert entity.learned_gaussian_params is not None
        assert entity.learned_gaussian_params.mean_occupied == 20.0
        assert entity.learned_gaussian_params.std_occupied == 3.0
        assert entity.learned_gaussian_params.mean_unoccupied == 10.0
        assert entity.learned_gaussian_params.std_unoccupied == 2.0

        # Should also set learned_active_range: one-sided, never capped at
        # the occupied mean + 2σ (26.0)
        assert entity.learned_active_range == (14.0, float("inf"))  # 10+2*2

    def test_update_correlation_binary_sensor(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test update_correlation with binary sensor type doesn't set learned_active_range."""
        # Create a binary sensor entity (APPLIANCE)
        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.APPLIANCE),
        )

        correlation_data = {
            "confidence": 0.8,
            "correlation_type": "strong_positive",
            "mean_value_when_unoccupied": 10.0,
            "std_dev_when_unoccupied": 2.0,
            "mean_value_when_occupied": 20.0,
            "std_dev_when_occupied": 3.0,
        }

        entity.update_correlation(correlation_data)

        # Binary sensors shouldn't have learned_active_range
        assert entity.learned_active_range is None
        # But should still store Gaussian params if provided
        assert entity.learned_gaussian_params is not None

    @pytest.mark.parametrize(
        ("correlation_type", "expected_range"),
        [
            ("positive", (14.0, float("inf"))),
            ("negative", (float("-inf"), 6.0)),
        ],
    )
    def test_update_correlation_weak_correlation_types(
        self,
        coordinator: AreaOccupancyCoordinator,
        correlation_type: str,
        expected_range: tuple[float, float],
    ) -> None:
        """Test update_correlation with weak correlation types (positive/negative, not just strong_*)."""
        entity = create_test_entity(coordinator=coordinator)

        correlation_data = {
            "confidence": 0.6,
            "correlation_type": correlation_type,
            "mean_value_when_unoccupied": 10.0,
            "std_dev_when_unoccupied": 2.0,
        }

        entity.update_correlation(correlation_data)

        # Should set range same as strong_* types
        assert entity.learned_active_range == expected_range

    @pytest.mark.parametrize(
        ("correlation_type", "mean_occupied", "std_occupied", "expected_range"),
        [
            # Positive correlation: upper_bound <= lower_bound -> fallback to open-ended
            # unoccupied: mean=10, std=2 -> lower_bound = 10 + 2*2 = 14
            # occupied: mean=12, std=1 -> upper_bound = 12 + 2*1 = 14
            # Since upper_bound (14) <= lower_bound (14), should fallback to open-ended
            (
                "strong_positive",
                12.0,
                1.0,
                (14.0, float("inf")),
            ),
            # Negative correlation: lower_bound >= upper_bound -> fallback to open-ended
            # unoccupied: mean=10, std=2 -> upper_bound = 10 - 2*2 = 6
            # occupied: mean=8, std=1 -> lower_bound = 8 - 2*1 = 6
            # Since lower_bound (6) >= upper_bound (6), should fallback to open-ended
            (
                "strong_negative",
                8.0,
                1.0,
                (float("-inf"), 6.0),
            ),
        ],
    )
    def test_update_correlation_overlapping_stats(
        self,
        coordinator: AreaOccupancyCoordinator,
        correlation_type: str,
        mean_occupied: float,
        std_occupied: float,
        expected_range: tuple[float, float],
    ) -> None:
        """Test update_correlation with overlapping stats falls back to open-ended range."""
        entity = create_test_entity(coordinator=coordinator)

        correlation_data = {
            "confidence": 0.8,
            "correlation_type": correlation_type,
            "mean_value_when_unoccupied": 10.0,
            "std_dev_when_unoccupied": 2.0,
            "mean_value_when_occupied": mean_occupied,  # Very close to unoccupied
            "std_dev_when_occupied": std_occupied,  # Small std
        }

        entity.update_correlation(correlation_data)

        # Should fallback to open-ended range when stats overlap
        assert entity.learned_active_range == expected_range

    def test_strong_reading_is_not_capped_out_of_the_range(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A shower's 96-99% humidity must stay active (it was capped at 95.8).

        Learned on a live Bathroom: unoccupied 62.5 +/- 6.3, occupied
        71.2 +/- 12.3. Hand-computed lower bound 62.5 + 2 * 6.3 = 75.1; the old
        upper bound 71.2 + 2 * 12.3 = 95.8 switched the evidence off above it.
        """
        entity = create_test_entity(coordinator=coordinator)
        entity.update_correlation(
            {
                "confidence": 0.8,
                "correlation_type": "positive",
                "mean_value_when_unoccupied": 62.5,
                "std_dev_when_unoccupied": 6.3,
                "mean_value_when_occupied": 71.2,
                "std_dev_when_occupied": 12.3,
            }
        )
        low, high = entity.learned_active_range
        assert low == pytest.approx(75.1)
        assert high == float("inf")

    def test_falling_sensor_is_not_floored_out_of_the_range(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """The mirror: a reading far below the learned range stays active."""
        entity = create_test_entity(coordinator=coordinator)
        entity.update_correlation(
            {
                "confidence": 0.8,
                "correlation_type": "negative",
                "mean_value_when_unoccupied": 500.0,
                "std_dev_when_unoccupied": 20.0,
                "mean_value_when_occupied": 450.0,
                "std_dev_when_occupied": 10.0,
            }
        )
        low, high = entity.learned_active_range
        assert low == float("-inf")
        assert high == pytest.approx(460.0)

    def test_update_correlation_unknown_type(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test update_correlation with unknown/invalid correlation_type."""
        entity = create_test_entity(coordinator=coordinator)

        correlation_data = {
            "confidence": 0.8,
            "correlation_type": "invalid_type",  # Unknown correlation type
            "mean_value_when_unoccupied": 10.0,
            "std_dev_when_unoccupied": 2.0,
        }

        entity.update_correlation(correlation_data)

        # Should set learned_active_range to None for unknown types
        assert entity.learned_active_range is None

    def test_update_binary_likelihoods(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test update_binary_likelihoods method."""
        # Create a binary sensor entity (light)
        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.APPLIANCE),
        )

        # Test with valid likelihood data
        likelihood_data = {
            "prob_given_true": 0.75,
            "prob_given_false": 0.15,
            "analysis_error": None,
            "correlation_type": "binary_likelihood",
        }

        entity.update_binary_likelihoods(likelihood_data)

        assert entity.prob_given_true == 0.75
        assert entity.prob_given_false == 0.15
        assert entity.analysis_error is None
        assert entity.correlation_type == "binary_likelihood"
        assert entity.learned_gaussian_params is None
        assert entity.learned_active_range is None

        # Test with error
        likelihood_data = {
            "prob_given_true": None,
            "prob_given_false": None,
            "analysis_error": "no_occupied_intervals",
        }

        entity.update_binary_likelihoods(likelihood_data)

        # Should reset to EntityType defaults
        assert entity.prob_given_true == entity.type.prob_given_true
        assert entity.prob_given_false == entity.type.prob_given_false
        assert entity.analysis_error == "no_occupied_intervals"
        assert entity.learned_gaussian_params is None
        assert entity.learned_active_range is None

    @pytest.mark.parametrize("empty_input", [{}, None])
    def test_update_binary_likelihoods_empty_input(
        self,
        coordinator: AreaOccupancyCoordinator,
        empty_input: dict | None,
    ) -> None:
        """Test update_binary_likelihoods with empty input returns early."""
        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.APPLIANCE),
        )

        # Set some initial values
        entity.prob_given_true = 0.8
        entity.prob_given_false = 0.2

        # Call with empty input (empty dict or None)
        entity.update_binary_likelihoods(empty_input)

        # Values should remain unchanged (early return)
        assert entity.prob_given_true == 0.8
        assert entity.prob_given_false == 0.2

    def test_get_likelihoods_binary_sensor(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_likelihoods for binary sensors."""
        # Create a binary sensor entity (light)
        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.APPLIANCE),
        )

        # Initially not analyzed - should use EntityType defaults
        assert entity.analysis_error == "not_analyzed"
        prob_true, prob_false = entity.get_likelihoods()
        assert prob_true == entity.type.prob_given_true
        assert prob_false == entity.type.prob_given_false

        # After analysis - should use learned probabilities
        entity.update_binary_likelihoods(
            {
                "prob_given_true": 0.8,
                "prob_given_false": 0.1,
                "analysis_error": None,
            }
        )

        prob_true, prob_false = entity.get_likelihoods()
        assert prob_true == 0.8
        assert prob_false == 0.1

        # After failed analysis - should use EntityType defaults
        entity.update_binary_likelihoods(
            {
                "prob_given_true": None,
                "prob_given_false": None,
                "analysis_error": "no_occupied_intervals",
            }
        )

        prob_true, prob_false = entity.get_likelihoods()
        assert prob_true == entity.type.prob_given_true
        assert prob_false == entity.type.prob_given_false

    def test_get_likelihoods_motion_sensor(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_likelihoods for motion sensors - always uses configured values."""
        # Create a motion sensor entity
        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.MOTION),
            prob_given_true=0.95,
            prob_given_false=0.02,
        )

        # Motion sensors always use configured values, not EntityType defaults
        prob_true, prob_false = entity.get_likelihoods()
        assert prob_true == 0.95
        assert prob_false == 0.02

        # Even if analysis_error changes, motion sensors still use configured values
        entity.analysis_error = "some_error"
        prob_true, prob_false = entity.get_likelihoods()
        assert prob_true == 0.95
        assert prob_false == 0.02

    def test_get_likelihoods_numeric_sensor_with_gaussian(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_likelihoods for numeric sensor with Gaussian params."""
        # Create a numeric sensor entity (CO2)
        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.CO2),
        )

        # Set up Gaussian parameters
        entity.learned_gaussian_params = GaussianParams(
            mean_occupied=1000.0,
            std_occupied=100.0,
            mean_unoccupied=400.0,
            std_unoccupied=50.0,
        )

        # Set current state value
        original_states = coordinator.hass.states
        mock_state = Mock()
        mock_state.state = "800.0"  # Between occupied and unoccupied means
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            prob_true, prob_false = entity.get_likelihoods()

            # Should calculate Gaussian PDFs
            # Both probabilities should be positive
            assert prob_true > 0.0
            assert prob_false > 0.0
            # Value 800 is between means (400 and 1000), so both PDFs should be reasonable
            # The exact relationship depends on std devs, so just verify they're calculated
            assert isinstance(prob_true, float)
            assert isinstance(prob_false, float)
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_get_likelihoods_numeric_sensor_nan_in_mean(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_likelihoods with NaN/inf in mean values falls back to defaults."""

        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.CO2),
        )

        # Set Gaussian params with NaN in mean_occupied
        entity.learned_gaussian_params = GaussianParams(
            mean_occupied=float("nan"),
            std_occupied=100.0,
            mean_unoccupied=400.0,
            std_unoccupied=50.0,
        )

        prob_true, prob_false = entity.get_likelihoods()
        # Should fall back to EntityType defaults
        assert prob_true == entity.type.prob_given_true
        assert prob_false == entity.type.prob_given_false

        # Test with inf in mean_unoccupied
        entity.learned_gaussian_params = GaussianParams(
            mean_occupied=1000.0,
            std_occupied=100.0,
            mean_unoccupied=float("inf"),
            std_unoccupied=50.0,
        )

        prob_true, prob_false = entity.get_likelihoods()
        assert prob_true == entity.type.prob_given_true
        assert prob_false == entity.type.prob_given_false

    def test_get_likelihoods_numeric_sensor_nan_in_state(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_likelihoods with NaN/inf in state value uses mean of means."""

        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.CO2),
        )

        entity.learned_gaussian_params = GaussianParams(
            mean_occupied=1000.0,
            std_occupied=100.0,
            mean_unoccupied=400.0,
            std_unoccupied=50.0,
        )

        original_states = coordinator.hass.states
        # Test with NaN state (string that converts to NaN float)
        mock_state = Mock()
        mock_state.state = "nan"  # Lowercase nan converts to NaN float
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            prob_true, prob_false = entity.get_likelihoods()
            # Should use mean of means (1000 + 400) / 2 = 700
            assert prob_true > 0.0
            assert prob_false > 0.0
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

        # Test with inf state (string that converts to inf float)
        mock_state_inf = Mock()
        mock_state_inf.state = "inf"
        _set_states_get(coordinator.hass, lambda _: mock_state_inf)
        try:
            prob_true, prob_false = entity.get_likelihoods()
            # Should use mean of means when state is inf
            assert prob_true > 0.0
            assert prob_false > 0.0
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_get_likelihoods_numeric_sensor_invalid_state(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_likelihoods with invalid (non-numeric) state uses mean of means."""
        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.CO2),
        )

        entity.learned_gaussian_params = GaussianParams(
            mean_occupied=1000.0,
            std_occupied=100.0,
            mean_unoccupied=400.0,
            std_unoccupied=50.0,
        )

        original_states = coordinator.hass.states
        # Test with non-numeric state
        mock_state = Mock()
        mock_state.state = "invalid"
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            prob_true, prob_false = entity.get_likelihoods()
            # Should use mean of means as fallback
            assert prob_true > 0.0
            assert prob_false > 0.0
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_get_likelihoods_numeric_sensor_no_state(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_likelihoods with no state available uses mean of means."""
        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.CO2),
        )

        entity.learned_gaussian_params = GaussianParams(
            mean_occupied=1000.0,
            std_occupied=100.0,
            mean_unoccupied=400.0,
            std_unoccupied=50.0,
        )

        original_states = coordinator.hass.states
        _set_states_get(coordinator.hass, lambda _: None)
        try:
            prob_true, prob_false = entity.get_likelihoods()
            # Should use mean of means when state is unavailable
            assert prob_true > 0.0
            assert prob_false > 0.0
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_get_likelihoods_numeric_sensor_std_zero(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_likelihoods with std <= 0 clamps to minimum 0.05."""
        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.CO2),
        )

        entity.learned_gaussian_params = GaussianParams(
            mean_occupied=1000.0,
            std_occupied=0.0,  # Zero std - will be clamped to 0.05
            mean_unoccupied=400.0,
            std_unoccupied=-1.0,  # Negative std - will be clamped to 0.05
        )

        original_states = coordinator.hass.states
        mock_state = Mock()
        mock_state.state = "800.0"
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            prob_true, prob_false = entity.get_likelihoods()
            # Should handle zero/negative std by clamping to 0.05
            # Both probabilities should be valid floats (not NaN/inf)
            assert isinstance(prob_true, float)
            assert isinstance(prob_false, float)
            assert prob_true >= 0.0
            assert prob_false >= 0.0
            # With clamped std, calculations should succeed
            # (exact values depend on Gaussian PDF calculation)
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)

    def test_get_likelihoods_numeric_sensor_nan_in_density(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_likelihoods with NaN/inf in calculated densities falls back to defaults."""

        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.CO2),
        )

        entity.learned_gaussian_params = GaussianParams(
            mean_occupied=1000.0,
            std_occupied=100.0,
            mean_unoccupied=400.0,
            std_unoccupied=50.0,
        )

        # Mock _calculate_gaussian_density to return inf for p_true to test inf handling
        original_calc = entity._calculate_gaussian_density

        def mock_calc_inf(value, mean, std):
            if mean == entity.learned_gaussian_params.mean_occupied:
                return float("inf")
            return original_calc(value, mean, std)

        entity._calculate_gaussian_density = mock_calc_inf

        original_states = coordinator.hass.states
        mock_state = Mock()
        mock_state.state = "800.0"
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            prob_true, prob_false = entity.get_likelihoods()
            # Should fall back to EntityType defaults when p_true is inf
            assert prob_true == entity.type.prob_given_true
            assert prob_false == entity.type.prob_given_false
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)
            entity._calculate_gaussian_density = original_calc

    @pytest.mark.parametrize(
        ("target_mean", "mean_key"),
        [
            ("mean_occupied", "mean_occupied"),
            ("mean_unoccupied", "mean_unoccupied"),
        ],
    )
    def test_get_likelihoods_numeric_sensor_nan_density(
        self,
        coordinator: AreaOccupancyCoordinator,
        target_mean: str,
        mean_key: str,
    ) -> None:
        """Test get_likelihoods when density is NaN/inf falls back to defaults."""

        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.CO2),
        )

        entity.learned_gaussian_params = GaussianParams(
            mean_occupied=1000.0,
            std_occupied=100.0,
            mean_unoccupied=400.0,
            std_unoccupied=50.0,
        )

        # Mock _calculate_gaussian_density to return NaN for target mean
        original_calc = entity._calculate_gaussian_density

        def mock_calc_nan(value, mean, std):
            if mean == getattr(entity.learned_gaussian_params, mean_key):
                return float("nan")
            return original_calc(value, mean, std)

        entity._calculate_gaussian_density = mock_calc_nan

        original_states = coordinator.hass.states
        mock_state = Mock()
        mock_state.state = "800.0"
        _set_states_get(coordinator.hass, lambda _: mock_state)
        try:
            prob_true, prob_false = entity.get_likelihoods()
            # Should fall back to EntityType defaults when density is NaN
            assert prob_true == entity.type.prob_given_true
            assert prob_false == entity.type.prob_given_false
        finally:
            object.__setattr__(coordinator.hass, "states", original_states)
            entity._calculate_gaussian_density = original_calc

    def test_get_likelihoods_numeric_sensor_no_gaussian_params(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_likelihoods for numeric sensor without Gaussian params uses defaults."""
        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.CO2),
        )

        # No Gaussian params set
        assert entity.learned_gaussian_params is None

        prob_true, prob_false = entity.get_likelihoods()
        # Should use EntityType defaults
        assert prob_true == entity.type.prob_given_true
        assert prob_false == entity.type.prob_given_false

    def test_is_continuous_likelihood_property(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test is_continuous_likelihood property."""
        entity = create_test_entity(
            coordinator=coordinator,
            entity_type=EntityType(input_type=InputType.CO2),
        )

        # Without Gaussian params, should be False
        assert entity.is_continuous_likelihood is False

        # With Gaussian params, should be True
        entity.learned_gaussian_params = GaussianParams(
            mean_occupied=1000.0,
            std_occupied=100.0,
            mean_unoccupied=400.0,
            std_unoccupied=50.0,
        )
        assert entity.is_continuous_likelihood is True

    def test_calculate_gaussian_density_std_zero(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test _calculate_gaussian_density with std <= 0 returns 0.0."""
        entity = create_test_entity(coordinator=coordinator)

        # Test with std = 0
        density = entity._calculate_gaussian_density(100.0, 50.0, 0.0)
        assert density == 0.0

        # Test with std < 0
        density = entity._calculate_gaussian_density(100.0, 50.0, -1.0)
        assert density == 0.0

    def test_calculate_gaussian_density_normal_calculation(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test _calculate_gaussian_density with normal values."""
        entity = create_test_entity(coordinator=coordinator)

        # Test with value equal to mean (should give highest density)
        density_at_mean = entity._calculate_gaussian_density(50.0, 50.0, 10.0)
        assert density_at_mean > 0.0

        # Test with value away from mean (should give lower density)
        density_away = entity._calculate_gaussian_density(70.0, 50.0, 10.0)
        assert density_away > 0.0
        assert density_away < density_at_mean

    def test_calculate_gaussian_density_extreme_values(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test _calculate_gaussian_density with extreme values."""
        entity = create_test_entity(coordinator=coordinator)

        # Test with very large numbers
        density = entity._calculate_gaussian_density(1e100, 1e100, 1e50)
        assert isinstance(density, float)
        assert density >= 0.0

        # Test with very small numbers
        density = entity._calculate_gaussian_density(1e-100, 1e-100, 1e-50)
        assert isinstance(density, float)
        assert density >= 0.0

    @pytest.mark.asyncio
    async def test_entity_manager_cleanup(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test EntityManager cleanup method."""
        # Create manager with mocked factory
        with patch(
            "custom_components.area_occupancy.data.entity.EntityFactory"
        ) as mock_factory_class:
            original_entity = Mock()
            original_entity.entity_id = "original"
            new_entity = Mock()
            new_entity.entity_id = "new"

            mock_factory = Mock()
            # First call during initialization
            mock_factory.create_all_from_config.return_value = {
                "original": original_entity
            }
            mock_factory_class.return_value = mock_factory

            # EntityManager requires area_name
            area_name = coordinator.get_area_names()[0]
            manager = EntityManager(coordinator, area_name=area_name)

            # Verify initial state
            assert "original" in manager._entities
            assert manager._entities["original"] == original_entity

            # Update factory to return new entities after cleanup
            mock_factory.create_all_from_config.return_value = {"new": new_entity}

            # Test cleanup method - should clear and recreate entities
            await manager.cleanup()

            # Verify entities were cleared and recreated
            assert "original" not in manager._entities
            assert "new" in manager._entities
            assert manager._entities["new"] == new_entity
            # Verify factory was called (initialization + cleanup)
            assert mock_factory.create_all_from_config.call_count == 2


class TestMediaIsTvSource:
    """Test Entity.media_is_tv_source property."""

    @pytest.fixture
    def test_entity(self, coordinator: AreaOccupancyCoordinator) -> Entity:
        """Create a test entity for property testing."""
        return create_test_entity(coordinator=coordinator)

    def test_true_when_source_is_tv(
        self, test_entity: Entity, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A media_player with source='TV' is relaying TV audio."""
        mock_state = Mock()
        mock_state.attributes = {"source": "TV", "device_class": "speaker"}
        _set_states_get(coordinator.hass, lambda _: mock_state)
        assert test_entity.media_is_tv_source is True

    def test_true_when_source_is_tv_case_insensitive(
        self, test_entity: Entity, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Source comparison is case-insensitive."""
        mock_state = Mock()
        mock_state.attributes = {"source": "tv"}
        _set_states_get(coordinator.hass, lambda _: mock_state)
        assert test_entity.media_is_tv_source is True

    def test_true_for_sonos_htastream_content_id(
        self, test_entity: Entity, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Sonos ARC/optical passthrough uses an x-sonos-htastream content id."""
        mock_state = Mock()
        mock_state.attributes = {
            "source": None,
            "media_content_id": "x-sonos-htastream:RINCON_ABC123:spdif",
        }
        _set_states_get(coordinator.hass, lambda _: mock_state)
        assert test_entity.media_is_tv_source is True

    def test_false_for_playlist_source(
        self, test_entity: Entity, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A named playlist/radio source is not TV passthrough."""
        mock_state = Mock()
        mock_state.attributes = {
            "source": "Ghislain Late Night Vibes Mix",
            "media_content_id": "spotify:playlist:abc123",
        }
        _set_states_get(coordinator.hass, lambda _: mock_state)
        assert test_entity.media_is_tv_source is False

    def test_false_when_no_state(
        self, test_entity: Entity, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """No HA state available means we can't tell — default to False."""
        _set_states_get(coordinator.hass, lambda _: None)
        assert test_entity.media_is_tv_source is False

    def test_false_when_no_attributes(
        self, test_entity: Entity, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A state object with no/empty attributes defaults to False."""
        mock_state = Mock()
        mock_state.attributes = {}
        _set_states_get(coordinator.hass, lambda _: mock_state)
        assert test_entity.media_is_tv_source is False

    def test_uses_state_provider_when_present(self) -> None:
        """state_provider path is checked the same way as the hass path."""
        entity_type = EntityType(
            input_type=InputType.MEDIA,
            weight=0.4,
            prob_given_true=0.5,
            prob_given_false=0.1,
            active_states=[STATE_ON],
        )
        decay = Decay(half_life=60.0)

        state_obj = Mock()
        state_obj.attributes = {"source": "TV"}

        entity = Entity(
            entity_id="media_player.speaker",
            type=entity_type,
            prob_given_true=0.5,
            prob_given_false=0.1,
            decay=decay,
            state_provider=lambda _entity_id: state_obj,
        )

        assert entity.media_is_tv_source is True


class TestMediaContentKind:
    """Test Entity.media_content_kind property (#696)."""

    @pytest.fixture
    def test_entity(self, coordinator: AreaOccupancyCoordinator) -> Entity:
        """Create a test entity for property testing."""
        return create_test_entity(coordinator=coordinator)

    @pytest.mark.parametrize(
        ("content_type", "expected"),
        [
            ("movie", "tv"),
            ("tvshow", "tv"),
            ("episode", "tv"),
            ("video", "tv"),
            ("channel", "tv"),
            ("MUSIC", "music"),
            ("track", "music"),
            ("podcast", "music"),
            ("app", None),
            ("url", None),
            ("playlist", None),
            (None, None),
        ],
    )
    def test_maps_media_content_type(
        self,
        test_entity: Entity,
        coordinator: AreaOccupancyCoordinator,
        content_type: str | None,
        expected: str | None,
    ) -> None:
        """Content types that name TV or music map; the rest say nothing."""
        mock_state = Mock()
        mock_state.attributes = {"media_content_type": content_type}
        _set_states_get(coordinator.hass, lambda _: mock_state)
        assert test_entity.media_content_kind == expected

    def test_none_when_no_state(
        self, test_entity: Entity, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """No HA state: nothing to read."""
        _set_states_get(coordinator.hass, lambda _: None)
        assert test_entity.media_content_kind is None


class TestEntityFactory:
    """Test the EntityFactory class."""

    def test_initialization(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Test factory initialization."""
        # EntityFactory requires area_name
        area_name = coordinator.get_area_names()[0]
        factory = EntityFactory(coordinator, area_name=area_name)
        assert factory.coordinator == coordinator

    def test_initialization_invalid_area_name(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test EntityFactory initialization with invalid area_name raises ValueError."""
        with pytest.raises(ValueError, match="Area 'nonexistent' not found"):
            EntityFactory(coordinator, area_name="nonexistent")

    @patch("custom_components.area_occupancy.data.entity.EntityType")
    @patch("custom_components.area_occupancy.data.entity.Decay")
    def test_create_from_config_spec(
        self,
        mock_decay_class: Mock,
        mock_entity_type_class: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Test creating entity from config spec."""
        mock_entity_type = Mock()
        # EntityType is instantiated directly, not via create()
        mock_entity_type_class.return_value = mock_entity_type
        mock_decay = Mock()
        mock_decay_class.return_value = mock_decay  # Decay uses __init__, not create()

        # EntityFactory requires area_name
        area_name = coordinator.get_area_names()[0]
        factory = EntityFactory(coordinator, area_name=area_name)
        entity = factory.create_from_config_spec("test_entity", "motion")

        assert entity.entity_id == "test_entity"
        assert entity.type == mock_entity_type
        assert entity.decay == mock_decay
        assert entity.hass == coordinator.hass

    @patch("custom_components.area_occupancy.data.entity.EntityType")
    @patch("custom_components.area_occupancy.data.entity.Decay")
    def test_create_all_from_config(
        self,
        mock_decay_class: Mock,
        mock_entity_type_class: Mock,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Test creating all entities from config."""
        mock_entity_type = Mock()
        # EntityType is instantiated directly, not via create()
        mock_entity_type_class.return_value = mock_entity_type
        mock_decay = Mock()
        mock_decay_class.return_value = mock_decay  # Decay uses __init__, not create()

        # Mock config with sensors - use area config if available
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.sensors.motion = ["binary_sensor.motion1"]
        area.config.sensors.media = ["media_player.tv"]
        # EntityFactory requires area_name
        factory = EntityFactory(coordinator, area_name=area_name)
        entities = factory.create_all_from_config()

        # Should create entities for all configured sensors
        assert len(entities) >= 2  # At least motion and media sensors
        assert "binary_sensor.motion1" in entities
        assert "media_player.tv" in entities

    def test_get_entity_type_mapping(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test get_entity_type_mapping method."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.sensors.motion = ["binary_sensor.motion1", "binary_sensor.motion2"]
        area.config.sensors.media = ["media_player.tv"]
        area.config.sensors.appliance = ["switch.light"]
        area.config.sensors.door = ["binary_sensor.door"]
        area.config.sensors.window = ["binary_sensor.window"]
        area.config.sensors.co2 = ["sensor.co2"]
        area.config.sensors.co = ["sensor.co"]

        factory = EntityFactory(coordinator, area_name=area_name)
        mapping = factory.get_entity_type_mapping()

        # Verify mapping contains all configured sensors
        assert "binary_sensor.motion1" in mapping
        assert mapping["binary_sensor.motion1"] == "motion"
        assert "binary_sensor.motion2" in mapping
        assert mapping["binary_sensor.motion2"] == "motion"
        assert "media_player.tv" in mapping
        assert mapping["media_player.tv"] == "media"
        assert "switch.light" in mapping
        assert mapping["switch.light"] == "appliance"
        assert "binary_sensor.door" in mapping
        assert mapping["binary_sensor.door"] == "door"
        assert "binary_sensor.window" in mapping
        assert mapping["binary_sensor.window"] == "window"
        assert "sensor.co2" in mapping
        assert mapping["sensor.co2"] == "co2"
        assert "sensor.co" in mapping
        assert mapping["sensor.co"] == "co"

    def test_get_entity_type_mapping_includes_wifi_clients(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that wifi_clients sensors are included in the entity type mapping."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.sensors.wifi_clients = ["sensor.wifi_clients_guest"]

        factory = EntityFactory(coordinator, area_name=area_name)
        mapping = factory.get_entity_type_mapping()

        assert "sensor.wifi_clients_guest" in mapping
        assert mapping["sensor.wifi_clients_guest"] == "wifi_clients"

    def test_wifi_clients_uses_own_weight_not_environmental(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """WIFI_CLIENTS must use weights.wifi_clients, not the environmental weight.

        Unlike TEMPERATURE/CO2/etc. (which all share config_weight via
        _WEIGHT_KEY_FOR_INPUT_TYPE mapping to "environmental"), WIFI_CLIENTS is
        a presence-channel type and is NOT in that map, so it should resolve
        its own weight key.
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)

        # Environmental weight deliberately different from wifi_clients weight
        area.config.weights.environmental = 0.7
        area.config.weights.wifi_clients = 0.42

        entity_id = "sensor.wifi_clients_office"
        area.config.sensors.wifi_clients = [entity_id]

        factory = EntityFactory(coordinator, area_name=area_name)
        entity = factory.create_from_config_spec(entity_id, "wifi_clients")

        assert entity.weight == 0.42
        assert entity.type.input_type == InputType.WIFI_CLIENTS

    def test_wifi_clients_default_active_range(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that a wifi_clients entity gets the (1, inf) default active_range."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity_id = "sensor.wifi_clients_guest"
        area.config.sensors.wifi_clients = [entity_id]

        factory = EntityFactory(coordinator, area_name=area_name)
        entity = factory.create_from_config_spec(entity_id, "wifi_clients")

        assert entity.type.active_range == (1.0, float("inf"))
        assert entity.type.active_states is None

    def test_get_entity_type_mapping_includes_custom_binary_and_numeric(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Test that custom_binary/custom_numeric sensors are included in the mapping."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.sensors.custom_binary = ["binary_sensor.custom_flag"]
        area.config.sensors.custom_numeric = ["sensor.custom_metric"]

        factory = EntityFactory(coordinator, area_name=area_name)
        mapping = factory.get_entity_type_mapping()

        assert mapping["binary_sensor.custom_flag"] == "custom_binary"
        assert mapping["sensor.custom_metric"] == "custom_numeric"

    def test_custom_binary_uses_user_supplied_active_states(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A custom_binary entity must use the user-configured active_states.

        Unlike appliance/door/etc, custom_binary has no meaningful default
        active state ahead of time -- the whole point of #531 is supporting
        entities with unknown state semantics.
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.sensor_states.custom_binary = ["detected", "active"]

        entity_id = "binary_sensor.hassagent_pc_active"
        area.config.sensors.custom_binary = [entity_id]

        factory = EntityFactory(coordinator, area_name=area_name)
        entity = factory.create_from_config_spec(entity_id, "custom_binary")

        assert entity.type.active_states == ["detected", "active"]
        assert entity.type.active_range is None
        assert entity.type.input_type == InputType.CUSTOM_BINARY

    def test_custom_numeric_uses_user_supplied_active_range(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A custom_numeric entity must use the user-configured min/max range.

        custom_numeric is the first InputType to actually populate the
        generic ``f"{input_type.value}_active_range"`` override hook on
        AreaConfig -- every other numeric type still relies on the
        DEFAULT_TYPES fallback.
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.custom_numeric_active_range = (5.0, 50.0)

        entity_id = "sensor.custom_metric"
        area.config.sensors.custom_numeric = [entity_id]

        factory = EntityFactory(coordinator, area_name=area_name)
        entity = factory.create_from_config_spec(entity_id, "custom_numeric")

        assert entity.type.active_range == (5.0, 50.0)
        assert entity.type.active_states is None
        assert entity.type.input_type == InputType.CUSTOM_NUMERIC

    def test_custom_binary_and_numeric_use_own_weights(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """custom_binary/custom_numeric must resolve their own weight keys."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.weights.custom_binary = 0.55
        area.config.weights.custom_numeric = 0.15

        area.config.sensors.custom_binary = ["binary_sensor.custom_flag"]
        area.config.sensors.custom_numeric = ["sensor.custom_metric"]

        factory = EntityFactory(coordinator, area_name=area_name)
        binary_entity = factory.create_from_config_spec(
            "binary_sensor.custom_flag", "custom_binary"
        )
        numeric_entity = factory.create_from_config_spec(
            "sensor.custom_metric", "custom_numeric"
        )

        assert binary_entity.weight == 0.55
        assert numeric_entity.weight == 0.15

    @pytest.mark.parametrize(
        ("input_type", "sensor_attr", "entity_id"),
        [
            ("temperature", "temperature", "sensor.temp"),
            ("humidity", "humidity", "sensor.hum"),
            ("illuminance", "illuminance", "sensor.lux"),
            ("co2", "co2", "sensor.co2"),
            ("pressure", "pressure", "sensor.press"),
        ],
    )
    def test_environmental_weight_applied_to_subtypes(
        self,
        coordinator: AreaOccupancyCoordinator,
        input_type: str,
        sensor_attr: str,
        entity_id: str,
    ) -> None:
        """Test that the environmental weight config applies to all env sensor sub-types."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)

        # Set a non-default environmental weight
        area.config.weights.environmental = 0.7

        # Configure a sensor of the given type
        setattr(area.config.sensors, sensor_attr, [entity_id])

        factory = EntityFactory(coordinator, area_name=area_name)
        entity = factory.create_from_config_spec(entity_id, input_type)

        assert entity.weight == 0.7, (
            f"Environmental weight 0.7 should apply to {input_type} sensor, "
            f"got {entity.weight}"
        )

    def test_create_from_db_environmental_weight(
        self,
        coordinator: AreaOccupancyCoordinator,
    ) -> None:
        """Test that create_from_db applies the environmental weight to env sub-types."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)

        # Set a non-default environmental weight
        area.config.weights.environmental = 0.7

        factory = EntityFactory(coordinator, area_name=area_name)

        # Mock a DB entity for a temperature sensor with an invalid weight
        # so the config weight is used as fallback
        mock_db_entity = Mock()
        mock_db_entity.to_dict = lambda: {
            "entity_id": "sensor.db_temp",
            "entity_type": "temperature",
            "prob_given_true": 0.5,
            "prob_given_false": 0.05,
            "weight": -1.0,  # Invalid — should fall back to config
            "is_decaying": False,
            "decay_start": dt_util.utcnow(),
            "last_updated": dt_util.utcnow(),
            "evidence": None,
        }

        entity = factory.create_from_db(mock_db_entity)
        assert entity.weight == 0.7, (
            f"DB-loaded temperature sensor should use environmental config weight 0.7, "
            f"got {entity.weight}"
        )


# ruff: noqa: SLF001
@pytest.fixture
def mock_numeric_entity():
    """Create a mock numeric entity for testing."""
    entity_type = EntityType(
        input_type=InputType.TEMPERATURE,
        weight=0.1,
        prob_given_true=0.5,
        prob_given_false=0.5,
        active_range=None,
    )
    decay = Decay(half_life=60.0)

    return Entity(
        entity_id="sensor.temp",
        type=entity_type,
        prob_given_true=0.5,
        prob_given_false=0.5,
        decay=decay,
        state_provider=lambda x: "20.0",
        last_updated=dt_util.utcnow(),
    )


@pytest.fixture
def mock_binary_entity():
    """Create a mock binary entity for testing."""
    entity_type = EntityType(
        input_type=InputType.MEDIA,
        weight=0.7,
        prob_given_true=0.5,
        prob_given_false=0.5,
        active_states=[STATE_ON],
    )
    decay = Decay(half_life=60.0)

    return Entity(
        entity_id="media_player.tv",
        type=entity_type,
        prob_given_true=0.5,
        prob_given_false=0.5,
        decay=decay,
        state_provider=lambda x: STATE_ON,
        last_updated=dt_util.utcnow(),
    )


def _at_hour(hour: int):
    """Freeze Decay's wall clock at the given hour (UTC == local in tests)."""
    when = datetime(2023, 1, 15, hour, 0, 0, tzinfo=dt_util.UTC)
    return (
        patch("homeassistant.util.dt.utcnow", return_value=when),
        patch("homeassistant.util.dt.as_local", return_value=when),
    )


@contextmanager
def _clock(hour: int):
    """Context manager pinning the clock to ``hour``."""
    p1, p2 = _at_hour(hour)
    with p1, p2:
        yield


class TestSleepOverrideFromAreaSleepSensor:
    """The Sleeping half-life follows the area's own Sleep Presence sensor.

    ``EntityFactory`` gives Sleeping-purpose entities a provider that reads
    ``area.sleep_entity_id`` and its state at call time:
    on -> asleep, off -> awake (any hour), missing/unknown/unavailable/no
    sensor -> the Sleep Start/End clock window (23:00-07:00 here).
    """

    SLEEP_ID = "binary_sensor.master_sleep_presence"

    @pytest.fixture
    def sleeping_area(
        self,
        coordinator: AreaOccupancyCoordinator,
        mock_realistic_config_entry: Mock,
    ):
        """Return (area, factory) for a Sleeping area on its default half-life."""
        mock_realistic_config_entry.options = {
            CONF_SLEEP_START: "23:00:00",
            CONF_SLEEP_END: "07:00:00",
        }
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        area.config.purpose = AreaPurpose.SLEEPING
        # 0 -> purpose default, so the #481 custom half-life bypass is off.
        area.config.decay.half_life = 0
        area.sleep_entity_id = None
        return area, EntityFactory(coordinator, area_name=area_name)

    @staticmethod
    def _make(factory: EntityFactory) -> Decay:
        decay = factory.create_from_config_spec("binary_sensor.motion1", "motion").decay
        assert decay._base_half_life == decay.purpose.half_life, (
            "setup invariant: custom half-life bypass must not be engaged"
        )
        return decay

    def test_on_means_asleep_even_outside_clock_window(
        self, hass: HomeAssistant, sleeping_area
    ) -> None:
        area, factory = sleeping_area
        area.sleep_entity_id = self.SLEEP_ID
        hass.states.async_set(self.SLEEP_ID, STATE_ON)
        decay = self._make(factory)
        with _clock(12):
            assert decay.half_life == decay.purpose.half_life

    def test_off_means_awake_even_inside_clock_window(
        self, hass: HomeAssistant, sleeping_area
    ) -> None:
        area, factory = sleeping_area
        area.sleep_entity_id = self.SLEEP_ID
        hass.states.async_set(self.SLEEP_ID, STATE_OFF)
        decay = self._make(factory)
        with _clock(2):
            assert decay.half_life == decay.purpose.awake_half_life

    @pytest.mark.parametrize("degraded", [STATE_UNKNOWN, STATE_UNAVAILABLE])
    def test_unknown_unavailable_use_clock_window(
        self, hass: HomeAssistant, sleeping_area, degraded: str
    ) -> None:
        area, factory = sleeping_area
        area.sleep_entity_id = self.SLEEP_ID
        hass.states.async_set(self.SLEEP_ID, degraded)
        decay = self._make(factory)
        with _clock(2):  # inside window -> asleep, NOT awake
            assert decay.half_life == decay.purpose.half_life
        with _clock(12):  # outside window -> awake
            assert decay.half_life == decay.purpose.awake_half_life

    def test_missing_entity_uses_clock_window(
        self, hass: HomeAssistant, sleeping_area
    ) -> None:
        area, factory = sleeping_area
        area.sleep_entity_id = "binary_sensor.never_created"
        decay = self._make(factory)
        with _clock(2):
            assert decay.half_life == decay.purpose.half_life
        with _clock(12):
            assert decay.half_life == decay.purpose.awake_half_life

    def test_no_people_sleep_entity_id_none_uses_clock_window(
        self, hass: HomeAssistant, sleeping_area
    ) -> None:
        """No sleep sensor on the area (no people assigned) -> clock window.

        A same-named state exists and is 'off' to prove it is NOT consulted.
        """
        area, factory = sleeping_area
        assert area.sleep_entity_id is None
        hass.states.async_set(self.SLEEP_ID, STATE_OFF)
        decay = self._make(factory)
        with _clock(2):
            assert decay.half_life == decay.purpose.half_life
        with _clock(12):
            assert decay.half_life == decay.purpose.awake_half_life

    def test_late_registration_is_picked_up(
        self, hass: HomeAssistant, sleeping_area
    ) -> None:
        """sleep_entity_id None at factory time, set later -> still honoured.

        Mirrors SleepPresenceSensor.async_added_to_hass, which registers the
        id after the EntityManager/factory has already built the entities.
        """
        area, factory = sleeping_area
        decay = self._make(factory)  # built while sleep_entity_id is None
        with _clock(2):
            assert decay.half_life == decay.purpose.half_life  # clock

        area.sleep_entity_id = self.SLEEP_ID  # registered late
        hass.states.async_set(self.SLEEP_ID, STATE_OFF)
        with _clock(2):
            assert decay.half_life == decay.purpose.awake_half_life

        area.sleep_entity_id = None  # sensor removed again
        with _clock(2):
            assert decay.half_life == decay.purpose.half_life

    def test_tracks_live_state_without_recreation(
        self, hass: HomeAssistant, sleeping_area
    ) -> None:
        """One Decay follows off -> on -> unavailable -> off with no rebuild."""
        area, factory = sleeping_area
        area.sleep_entity_id = self.SLEEP_ID
        hass.states.async_set(self.SLEEP_ID, STATE_OFF)
        decay = self._make(factory)
        awake, asleep = decay.purpose.awake_half_life, decay.purpose.half_life
        with _clock(12):
            assert decay.half_life == awake
            hass.states.async_set(self.SLEEP_ID, STATE_ON)
            assert decay.half_life == asleep
            hass.states.async_set(self.SLEEP_ID, STATE_UNAVAILABLE)
            assert decay.half_life == awake  # clock: noon is outside window
            hass.states.async_set(self.SLEEP_ID, STATE_OFF)
            assert decay.half_life == awake
        with _clock(2):
            assert decay.half_life == awake  # off wins inside the window
            hass.states.async_set(self.SLEEP_ID, STATE_UNAVAILABLE)
            assert decay.half_life == asleep  # clock: inside window

    def test_lookup_is_by_area_name_on_every_call(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        sleeping_area,
    ) -> None:
        """The provider looks the area up by name per call (no held reference).

        Whatever object is registered under the area name at call time is the
        one consulted. This does NOT claim a replaced Area keeps its sleep id.
        """
        _area, factory = sleeping_area
        decay = self._make(factory)
        other = SimpleNamespace(sleep_entity_id=self.SLEEP_ID)
        hass.states.async_set(self.SLEEP_ID, STATE_OFF)
        with (
            patch.dict(coordinator.areas, {factory.area_name: other}),
            _clock(2),
        ):
            assert decay.half_life == decay.purpose.awake_half_life

    def test_replaced_area_without_sleep_id_falls_back_to_clock(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        sleeping_area,
    ) -> None:
        """Documents real behaviour after an Area is replaced.

        A new Area starts with ``sleep_entity_id=None`` and nothing
        re-registers it, so the area uses the clock window even though the
        sleep sensor state is 'off'. (No production path replaces the Area
        today: settings edits keep the same Area, see the refresh test.)
        """
        area, factory = sleeping_area
        area.sleep_entity_id = self.SLEEP_ID
        hass.states.async_set(self.SLEEP_ID, STATE_OFF)
        decay = self._make(factory)
        fresh_area = SimpleNamespace(sleep_entity_id=None)
        with patch.dict(coordinator.areas, {factory.area_name: fresh_area}):
            with _clock(2):
                assert decay.half_life == decay.purpose.half_life  # clock: asleep
            with _clock(12):
                assert decay.half_life == decay.purpose.awake_half_life

    def test_persisted_sleep_id_honoured_after_refresh_from_config(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        sleeping_area,
    ) -> None:
        """Settings-edit path (#577): same Area, id registered BEFORE the rebuild.

        ``refresh_from_config`` rebuilds the entities but the Area (and its
        already-registered ``sleep_entity_id``) persists, so the rebuilt
        entities must still honour it.
        """
        area, _ = sleeping_area
        area.sleep_entity_id = self.SLEEP_ID
        hass.states.async_set(self.SLEEP_ID, STATE_OFF)
        old_ids = set(area.entities.entities)
        area.entities.refresh_from_config()
        assert area.sleep_entity_id == self.SLEEP_ID
        decays = [
            e.decay
            for e in area.entities.entities.values()
            if e.decay.sleep_override_provider is not None
        ]
        assert decays and old_ids, "rebuilt entities must carry the provider"
        with _clock(2):
            for decay in decays:
                assert decay.half_life == decay.purpose.awake_half_life

    def test_warning_is_once_per_area_not_per_entity(
        self,
        hass: HomeAssistant,
        sleeping_area,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Several sensors in one area log ONE warning per degradation."""
        area, factory = sleeping_area
        area.sleep_entity_id = self.SLEEP_ID
        hass.states.async_set(self.SLEEP_ID, STATE_UNAVAILABLE)
        decays = [
            factory.create_from_config_spec(eid, "motion").decay
            for eid in ("binary_sensor.m1", "binary_sensor.m2", "binary_sensor.m3")
        ]

        def warnings() -> int:
            return sum(1 for r in caplog.records if r.levelname == "WARNING")

        with caplog.at_level("DEBUG", logger="custom_components.area_occupancy"):
            caplog.clear()
            for _ in range(2):  # two ticks across all entities
                for decay in decays:
                    _ = decay.half_life
            assert warnings() == 1

            hass.states.async_set(self.SLEEP_ID, STATE_ON)
            for decay in decays:
                _ = decay.half_life
            caplog.clear()
            hass.states.async_set(self.SLEEP_ID, STATE_UNKNOWN)
            for decay in decays:
                _ = decay.half_life
            assert warnings() == 1  # warns again after recovery + new degradation

    def test_custom_half_life_bypasses_sleep_sensor(
        self,
        hass: HomeAssistant,
        coordinator: AreaOccupancyCoordinator,
        sleeping_area,
    ) -> None:
        """A user-configured half-life wins over the sleep sensor (#481)."""
        area, factory = sleeping_area
        area.config.decay.half_life = 123
        area.sleep_entity_id = self.SLEEP_ID
        hass.states.async_set(self.SLEEP_ID, STATE_OFF)
        decay = factory.create_from_config_spec("binary_sensor.motion1", "motion").decay
        with _clock(12):
            assert decay.half_life == 123
        hass.states.async_set(self.SLEEP_ID, STATE_ON)
        with _clock(12):
            assert decay.half_life == 123

    def test_non_sleeping_purpose_gets_no_provider(
        self, hass: HomeAssistant, sleeping_area
    ) -> None:
        area, factory = sleeping_area
        area.config.purpose = AreaPurpose.SOCIAL
        area.sleep_entity_id = self.SLEEP_ID
        hass.states.async_set(self.SLEEP_ID, STATE_OFF)
        entity = factory.create_from_config_spec("binary_sensor.motion1", "motion")
        assert entity.decay.sleep_override_provider is None
        assert entity.decay.purpose.awake_half_life is None
        with _clock(12):
            assert entity.decay.half_life == entity.decay._base_half_life

    def test_sleep_sensor_own_entity_gets_no_provider(
        self, hass: HomeAssistant, sleeping_area
    ) -> None:
        """The SleepPresenceSensor's own entity bypasses sleeping semantics."""
        area, factory = sleeping_area
        area.sleep_entity_id = self.SLEEP_ID
        entity = factory.create_from_config_spec(self.SLEEP_ID, "sleep")
        assert entity.decay.sleep_override_provider is None


class TestSleepOverrideProviderUnit:
    """Direct tests of SleepOverrideProvider logging and state lookups."""

    ENTITY = "binary_sensor.sleep_presence"

    @staticmethod
    def _coordinator(hass: HomeAssistant, sleep_entity_id: str | None):
        area = SimpleNamespace(sleep_entity_id=sleep_entity_id)
        return SimpleNamespace(hass=hass, areas={"bedroom": area}), area

    def test_warns_once_then_debug_then_warns_again_after_recovery(
        self, hass: HomeAssistant, caplog: pytest.LogCaptureFixture
    ) -> None:
        coord, _ = self._coordinator(hass, self.ENTITY)
        hass.states.async_set(self.ENTITY, STATE_UNAVAILABLE)
        provider = SleepOverrideProvider(coord, "bedroom")
        logger = "custom_components.area_occupancy.data.entity"
        with caplog.at_level("DEBUG", logger=logger):
            caplog.clear()
            assert provider() is None
            assert [r.levelname for r in caplog.records] == ["WARNING"]

            for _ in range(2):
                caplog.clear()
                assert provider() is None
                assert [r.levelname for r in caplog.records] == ["DEBUG"]

            hass.states.async_set(self.ENTITY, STATE_ON)
            caplog.clear()
            assert provider() is True
            assert not caplog.records

            hass.states.async_set(self.ENTITY, STATE_UNKNOWN)
            caplog.clear()
            assert provider() is None
            assert [r.levelname for r in caplog.records] == ["WARNING"]

    def test_no_sleep_sensor_is_silent(
        self, hass: HomeAssistant, caplog: pytest.LogCaptureFixture
    ) -> None:
        """No people / no sleep sensor is a normal setup: never log."""
        coord, _ = self._coordinator(hass, None)
        provider = SleepOverrideProvider(coord, "bedroom")
        with caplog.at_level("DEBUG", logger="custom_components.area_occupancy"):
            assert provider() is None
        assert not caplog.records

    def test_unknown_area_is_none(self, hass: HomeAssistant) -> None:
        coord, _ = self._coordinator(hass, self.ENTITY)
        assert SleepOverrideProvider(coord, "not_an_area")() is None

    def test_one_state_lookup_per_call(self, hass: HomeAssistant) -> None:
        hass.states.async_set(self.ENTITY, STATE_ON)
        calls: list[str] = []
        real = hass.states

        class _Counting:
            def get(self, entity_id: str):
                calls.append(entity_id)
                return real.get(entity_id)

        area = SimpleNamespace(sleep_entity_id=self.ENTITY)
        coord = SimpleNamespace(
            hass=SimpleNamespace(states=_Counting()), areas={"bedroom": area}
        )
        assert SleepOverrideProvider(coord, "bedroom")() is True
        assert calls == [self.ENTITY]


class TestGaussianLikelihood:
    """Test Gaussian likelihood calculation for Entity class."""

    def test_is_continuous_likelihood_property(self, mock_numeric_entity):
        """Test is_continuous_likelihood property."""
        # Initially false
        assert not mock_numeric_entity.is_continuous_likelihood

        # Set gaussian params
        mock_numeric_entity.learned_gaussian_params = GaussianParams(
            mean_occupied=22.0,
            std_occupied=1.0,
            mean_unoccupied=20.0,
            std_unoccupied=1.0,
        )

        # Now true
        assert mock_numeric_entity.is_continuous_likelihood

    @pytest.mark.parametrize(
        ("value", "mean", "std", "expected_density", "tolerance"),
        [
            # Peak density (at mean): 1 / (sqrt(2*pi) * 1) ≈ 0.3989
            (20.0, 20.0, 1.0, 0.3989, 0.0001),
            # 1 std dev away: 0.3989 * exp(-0.5 * 1^2) ≈ 0.2420
            (21.0, 20.0, 1.0, 0.2420, 0.0001),
            # 2 std dev away: 0.3989 * exp(-0.5 * 2^2) ≈ 0.0540
            (22.0, 20.0, 1.0, 0.0540, 0.0001),
            # Small std dev (higher peak): 1 / (sqrt(2*pi) * 0.1) ≈ 3.989
            (20.0, 20.0, 0.1, 3.989, 0.001),
        ],
    )
    def test_calculate_gaussian_density(
        self, mock_numeric_entity, value, mean, std, expected_density, tolerance
    ):
        """Test _calculate_gaussian_density method."""
        density = mock_numeric_entity._calculate_gaussian_density(value, mean, std)
        assert abs(density - expected_density) < tolerance

    @pytest.mark.parametrize(
        ("value", "expected_p_t", "expected_p_f", "comparison"),
        [
            # Value = 22 (Occupied Mean): P(val|Occ) peak (~0.3989), P(val|Unocc) 2 std (~0.054)
            ("22.0", 0.3989, 0.0540, "gt"),
            # Value = 20 (Unoccupied Mean): P(val|Occ) 2 std (~0.054), P(val|Unocc) peak (~0.3989)
            ("20.0", 0.0540, 0.3989, "lt"),
            # Value = 21 (Middle): equal distance from both means, densities equal (~0.2420)
            ("21.0", 0.2420, 0.2420, "eq"),
        ],
    )
    def test_get_likelihoods_continuous_numeric(
        self, mock_numeric_entity, value, expected_p_t, expected_p_f, comparison
    ):
        """Test get_likelihoods with continuous parameters for numeric sensor."""
        # Setup: Occupied Mean 22, Std 1; Unoccupied Mean 20, Std 1
        mock_numeric_entity.learned_gaussian_params = GaussianParams(
            mean_occupied=22.0,
            std_occupied=1.0,
            mean_unoccupied=20.0,
            std_unoccupied=1.0,
        )

        mock_numeric_entity.state_provider = lambda x: value
        p_t, p_f = mock_numeric_entity.get_likelihoods()

        assert abs(p_t - expected_p_t) < 0.001
        assert abs(p_f - expected_p_f) < 0.001

        if comparison == "gt":
            assert p_t > p_f  # Favors occupied
        elif comparison == "lt":
            assert p_t < p_f  # Favors unoccupied
        else:  # eq
            assert abs(p_t - p_f) < 0.0001  # Equal densities

    @pytest.mark.parametrize(
        ("state", "analysis_error", "expected_p_t", "expected_p_f"),
        [
            # Analyzed successfully - should return learned probabilities regardless of state
            (STATE_ON, None, 0.8, 0.1),
            (STATE_OFF, None, 0.8, 0.1),
            # Not analyzed - should use EntityType defaults
            (STATE_ON, "not_analyzed", 0.5, 0.5),
        ],
    )
    def test_get_likelihoods_binary_sensor_static(
        self, mock_binary_entity, state, analysis_error, expected_p_t, expected_p_f
    ):
        """Test get_likelihoods for binary sensor using static probabilities."""
        # Binary sensors use static probabilities, not Gaussian PDF
        mock_binary_entity.prob_given_true = 0.8
        mock_binary_entity.prob_given_false = 0.1
        mock_binary_entity.analysis_error = analysis_error
        mock_binary_entity.learned_gaussian_params = None

        mock_binary_entity.state_provider = lambda x: state
        p_t, p_f = mock_binary_entity.get_likelihoods()

        if analysis_error is None:
            # Should return learned probabilities
            assert p_t == expected_p_t
            assert p_f == expected_p_f
        else:
            # Should use EntityType defaults
            assert p_t == mock_binary_entity.type.prob_given_true
            assert p_f == mock_binary_entity.type.prob_given_false

    def test_get_likelihoods_fallback(self, mock_numeric_entity):
        """Test get_likelihoods fallback behavior uses EntityType defaults."""
        # No params -> returns EntityType defaults (not stored prob_given_true/false)
        mock_numeric_entity.learned_gaussian_params = None
        # Change stored values to verify we use EntityType defaults
        mock_numeric_entity.prob_given_true = 0.9
        mock_numeric_entity.prob_given_false = 0.1
        p_t, p_f = mock_numeric_entity.get_likelihoods()
        # Should use EntityType defaults (0.5, 0.5), not stored values
        assert p_t == 0.5
        assert p_f == 0.5

        # With params but invalid state -> uses representative value (average of means)
        mock_numeric_entity.learned_gaussian_params = GaussianParams(
            mean_occupied=22.0,
            std_occupied=1.0,
            mean_unoccupied=20.0,
            std_unoccupied=1.0,
        )
        mock_numeric_entity.state_provider = lambda x: "unavailable"
        p_t, p_f = mock_numeric_entity.get_likelihoods()
        # Should use representative value (average of means = 21.0) to calculate probabilities
        # This will give non-zero probabilities based on Gaussian PDF
        assert p_t > 0.0
        assert p_f > 0.0
        assert p_t != 0.5  # Should be calculated, not default
        assert p_f != 0.5  # Should be calculated, not default

    def test_update_correlation_populates_params(self, mock_numeric_entity):
        """Test update_correlation populates Gaussian params."""
        correlation_data = {
            "confidence": 0.8,
            "correlation_type": "strong_positive",
            "mean_value_when_occupied": 22.0,
            "mean_value_when_unoccupied": 20.0,
            "std_dev_when_occupied": 1.5,
            "std_dev_when_unoccupied": 1.2,
        }

        mock_numeric_entity.update_correlation(correlation_data)

        assert mock_numeric_entity.learned_gaussian_params is not None
        assert mock_numeric_entity.learned_gaussian_params.mean_occupied == 22.0
        assert mock_numeric_entity.learned_gaussian_params.std_occupied == 1.5
        assert mock_numeric_entity.learned_gaussian_params.mean_unoccupied == 20.0
        assert mock_numeric_entity.learned_gaussian_params.std_unoccupied == 1.2

        # Should also populate learned_active_range for UI
        assert mock_numeric_entity.learned_active_range is not None

    def test_update_correlation_missing_params(self, mock_numeric_entity):
        """Test update_correlation handles missing occupied stats."""
        correlation_data = {
            "confidence": 0.8,
            "correlation_type": "strong_positive",
            "mean_value_when_unoccupied": 20.0,
            "std_dev_when_unoccupied": 1.2,
            # Missing occupied stats
        }

        mock_numeric_entity.update_correlation(correlation_data)

        # Should NOT populate gaussian params
        assert mock_numeric_entity.learned_gaussian_params is None
        # Should still populate active range (open-ended)
        assert mock_numeric_entity.learned_active_range is not None
        assert mock_numeric_entity.learned_active_range[1] == float("inf")
        # Should NOT update stored prob_given_true/false (no fallback)

    def test_get_likelihoods_nan_mean_occupied(self, mock_numeric_entity):
        """Test get_likelihoods with NaN mean_occupied falls back to EntityType defaults."""

        mock_numeric_entity.learned_gaussian_params = GaussianParams(
            mean_occupied=float("nan"),
            std_occupied=1.0,
            mean_unoccupied=20.0,
            std_unoccupied=1.0,
        )

        p_t, p_f = mock_numeric_entity.get_likelihoods()

        # Should fallback to EntityType defaults
        assert p_t == mock_numeric_entity.type.prob_given_true
        assert p_f == mock_numeric_entity.type.prob_given_false

    def test_get_likelihoods_nan_mean_unoccupied(self, mock_numeric_entity):
        """Test get_likelihoods with NaN mean_unoccupied falls back to EntityType defaults."""

        mock_numeric_entity.learned_gaussian_params = GaussianParams(
            mean_occupied=22.0,
            std_occupied=1.0,
            mean_unoccupied=float("nan"),
            std_unoccupied=1.0,
        )

        p_t, p_f = mock_numeric_entity.get_likelihoods()

        # Should fallback to EntityType defaults
        assert p_t == mock_numeric_entity.type.prob_given_true
        assert p_f == mock_numeric_entity.type.prob_given_false

    def test_get_likelihoods_inf_mean_occupied(self, mock_numeric_entity):
        """Test get_likelihoods with inf mean_occupied falls back to EntityType defaults."""

        mock_numeric_entity.learned_gaussian_params = GaussianParams(
            mean_occupied=float("inf"),
            std_occupied=1.0,
            mean_unoccupied=20.0,
            std_unoccupied=1.0,
        )

        p_t, p_f = mock_numeric_entity.get_likelihoods()

        # Should fallback to EntityType defaults
        assert p_t == mock_numeric_entity.type.prob_given_true
        assert p_f == mock_numeric_entity.type.prob_given_false

    def test_get_likelihoods_inf_mean_unoccupied(self, mock_numeric_entity):
        """Test get_likelihoods with inf mean_unoccupied falls back to EntityType defaults."""

        mock_numeric_entity.learned_gaussian_params = GaussianParams(
            mean_occupied=22.0,
            std_occupied=1.0,
            mean_unoccupied=float("inf"),
            std_unoccupied=1.0,
        )

        p_t, p_f = mock_numeric_entity.get_likelihoods()

        # Should fallback to EntityType defaults
        assert p_t == mock_numeric_entity.type.prob_given_true
        assert p_f == mock_numeric_entity.type.prob_given_false

    def test_get_likelihoods_nan_state_value(self, mock_numeric_entity):
        """Test get_likelihoods with NaN state value uses mean of means."""

        mock_numeric_entity.learned_gaussian_params = GaussianParams(
            mean_occupied=22.0,
            std_occupied=1.0,
            mean_unoccupied=20.0,
            std_unoccupied=1.0,
        )

        # Set state to NaN
        mock_numeric_entity.state_provider = lambda x: float("nan")

        p_t, p_f = mock_numeric_entity.get_likelihoods()

        # Should use mean of means (21.0) and calculate valid densities
        assert not math.isnan(p_t)
        assert not math.isnan(p_f)
        assert not math.isinf(p_t)
        assert not math.isinf(p_f)
        assert p_t > 0.0
        assert p_f > 0.0

    def test_get_likelihoods_inf_state_value(self, mock_numeric_entity):
        """Test get_likelihoods with inf state value uses mean of means."""

        mock_numeric_entity.learned_gaussian_params = GaussianParams(
            mean_occupied=22.0,
            std_occupied=1.0,
            mean_unoccupied=20.0,
            std_unoccupied=1.0,
        )

        # Set state to inf
        mock_numeric_entity.state_provider = lambda x: float("inf")

        p_t, p_f = mock_numeric_entity.get_likelihoods()

        # Should use mean of means (21.0) and calculate valid densities
        assert not math.isnan(p_t)
        assert not math.isnan(p_f)
        assert not math.isinf(p_t)
        assert not math.isinf(p_f)
        assert p_t > 0.0
        assert p_f > 0.0

    def test_get_likelihoods_motion_sensor_uses_configured_values(self):
        """Test that motion sensors always use configured prob_given_true/false."""
        entity_type = EntityType(
            input_type=InputType.MOTION,
            weight=0.85,
            prob_given_true=0.95,  # EntityType default
            prob_given_false=0.02,  # EntityType default
            active_states=[STATE_ON],
        )
        decay = Decay(half_life=60.0)

        # Create motion sensor with different configured values
        motion_entity = Entity(
            entity_id="binary_sensor.motion",
            type=entity_type,
            prob_given_true=0.9,  # Configured value (different from EntityType)
            prob_given_false=0.05,  # Configured value (different from EntityType)
            decay=decay,
            state_provider=lambda x: STATE_ON,
            last_updated=dt_util.utcnow(),
        )

        # Even with Gaussian params, motion sensors should use configured values
        motion_entity.learned_gaussian_params = GaussianParams(
            mean_occupied=0.9,
            std_occupied=0.3,
            mean_unoccupied=0.1,
            std_unoccupied=0.3,
        )

        p_t, p_f = motion_entity.get_likelihoods()
        # Should use configured values, not Gaussian params or EntityType defaults
        assert p_t == 0.9
        assert p_f == 0.05


class TestRefreshFromConfig:
    """A settings edit must not make the area forget (live report, 2026.9.3).

    Removing a door sensor from the Lounge reset its media player's learned
    prob_given_true from 0.897 to the 0.65 default until the next hourly
    analysis, and every sensor's decay state with it.
    """

    MEDIA = "media_player.mock_tv_player"
    DOOR = "binary_sensor.door_sensor"
    MOTION = "binary_sensor.motion_sensor_1"

    @staticmethod
    def _learn(entity, p_true: float, p_false: float) -> None:
        entity.update_binary_likelihoods(
            {
                "prob_given_true": p_true,
                "prob_given_false": p_false,
                "analysis_error": None,
                "correlation_type": "binary_likelihood",
            }
        )

    def test_learned_likelihoods_and_decay_survive(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        manager = coordinator.get_area().entities
        media = manager.get_entity(self.MEDIA)
        self._learn(media, 0.897, 0.01)
        started = dt_util.utcnow() - timedelta(seconds=90)
        media.update_decay(started, True)
        media.previous_evidence = False

        manager.refresh_from_config()

        after = manager.get_entity(self.MEDIA)
        assert after is not media
        assert after.get_likelihoods() == (0.897, 0.01)
        assert after.decay.is_decaying
        assert after.decay.decay_start == started
        assert after.previous_evidence is False

    def test_stuck_tracking_survives(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A flagged TV that resumed playing stays released after an edit."""
        manager = coordinator.get_area().entities
        media = manager.get_entity(self.MEDIA)
        flagged = dt_util.utcnow() - timedelta(hours=20)
        resumed = dt_util.utcnow() - timedelta(minutes=5)
        media.stuck_since = flagged
        media.active_state_changed_at = resumed
        media.previous_state = "playing"

        manager.refresh_from_config()

        after = manager.get_entity(self.MEDIA)
        assert after.stuck_since == flagged
        assert after.active_state_changed_at == resumed
        assert after.previous_state == "playing"

    def test_changed_meaning_starts_fresh(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A sensor whose active states changed forgets what the old ones meant."""
        manager = coordinator.get_area().entities
        media = manager.get_entity(self.MEDIA)
        door = manager.get_entity(self.DOOR)
        self._learn(media, 0.897, 0.01)
        self._learn(door, 0.05, 0.2)
        # The config now says playing/buffering; the live object still has
        # the old playing/paused, as it would right after the edit.
        media.type = EntityType(
            input_type=InputType.MEDIA,
            weight=media.type.weight,
            active_states=["playing", "paused", "idle"],
        )

        manager.refresh_from_config()

        after = manager.get_entity(self.MEDIA)
        assert after.get_likelihoods() == (
            after.type.prob_given_true,
            after.type.prob_given_false,
        )
        # An unrelated sensor in the same area keeps its learning.
        assert manager.get_entity(self.DOOR).get_likelihoods() == (0.05, 0.2)

    def test_motion_likelihoods_stay_from_config(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        manager = coordinator.get_area().entities
        motion = manager.get_entity(self.MOTION)
        configured = motion.get_likelihoods()
        motion.prob_given_true = 0.5

        manager.refresh_from_config()

        assert manager.get_entity(self.MOTION).get_likelihoods() == configured


def _media(state: dict[str, str]) -> Entity:
    """A media player active for 30 hours, in whatever ``state`` holds."""
    return Entity(
        entity_id="media_player.tv",
        type=EntityType(
            input_type=InputType.MEDIA,
            weight=0.7,
            active_states=["playing", "paused"],
        ),
        prob_given_true=0.9,
        prob_given_false=0.1,
        decay=Decay(half_life=300),
        state_provider=lambda _eid: Mock(state=state["value"]),
        last_updated=dt_util.utcnow() - timedelta(hours=30),
        previous_evidence=True,
    )


class TestActiveStateChanges:
    """A move between two active states ends a stuck stretch.

    ``last_updated`` only moves when the evidence flips, so a stuck TV that
    resumed playing (paused to playing) used to stay stuck, and muted, until
    it went idle or off.
    """

    def test_resuming_a_stuck_tv_releases_it(self) -> None:
        state = {"value": "paused"}
        entity = _media(state)
        entity.has_new_evidence()
        entity.stuck_since = entity.last_updated
        assert entity.is_stuck
        before = entity.last_updated

        state["value"] = "playing"

        assert entity.has_new_evidence()  # it counts again: new evidence
        assert not entity.is_stuck
        assert entity.stuck_since is None
        assert entity.last_updated == before  # the evidence never flipped
        assert entity.active_since > before
        assert not entity.decay.is_decaying

    def test_resuming_an_unflagged_tv_is_no_new_evidence(self) -> None:
        state = {"value": "paused"}
        entity = _media(state)
        entity.has_new_evidence()

        state["value"] = "playing"

        assert not entity.has_new_evidence()
        assert entity.active_state_changed_at is not None

    def test_an_unchanged_state_is_no_move(self) -> None:
        """An attribute update, or the first look, moves nothing."""
        entity = _media({"value": "paused"})

        entity.has_new_evidence()
        entity.has_new_evidence()

        assert entity.active_state_changed_at is None
        assert entity.active_since == entity.last_updated

    def test_numeric_readings_are_no_moves(self) -> None:
        """A changing value inside an active range is not a change of state."""
        reading = {"value": "150"}
        entity = Entity(
            entity_id="sensor.tv_power",
            type=EntityType(
                input_type=InputType.POWER, weight=0.5, active_range=(50.0, 1000.0)
            ),
            prob_given_true=0.9,
            prob_given_false=0.1,
            decay=Decay(half_life=300),
            state_provider=lambda _eid: Mock(state=reading["value"]),
            previous_evidence=True,
        )
        entity.has_new_evidence()

        reading["value"] = "180"
        entity.has_new_evidence()

        assert entity.active_state_changed_at is None


class TestOffline:
    """Offline is ``unavailable`` or gone; ``unknown`` is reachable."""

    @pytest.mark.parametrize(
        ("state", "offline"),
        [("unavailable", True), (None, True), ("unknown", False), ("playing", False)],
    )
    def test_offline(self, state: str | None, offline: bool) -> None:
        entity = _media({"value": state})
        if state is None:
            entity.state_provider = lambda _eid: None  # gone from HA

        assert entity.offline is offline


class TestEntityDeviceId:
    """``Entity.device_id`` names the physical device a channel belongs to."""

    def test_reads_the_device_from_the_entity_registry(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Two channels of one device resolve to the same device id."""
        from pytest_homeassistant.common import MockConfigEntry  # noqa: PLC0415

        from homeassistant.helpers import device_registry as dr, entity_registry as er  # noqa: PLC0415

        hass = coordinator.hass
        device_owner = MockConfigEntry(domain="test")
        device_owner.add_to_hass(hass)
        device = dr.async_get(hass).async_get_or_create(
            config_entry_id=device_owner.entry_id,
            identifiers={("test", "presence_sensor")},
        )
        entity_registry = er.async_get(hass)
        movement = entity_registry.async_get_or_create(
            "binary_sensor", "test", "presence_movement", device_id=device.id
        )
        occupancy = entity_registry.async_get_or_create(
            "binary_sensor", "test", "presence_occupancy", device_id=device.id
        )

        assert (
            create_test_entity(
                entity_id=movement.entity_id, coordinator=coordinator
            ).device_id
            == device.id
        )
        assert (
            create_test_entity(
                entity_id=occupancy.entity_id, coordinator=coordinator
            ).device_id
            == device.id
        )

    def test_none_without_a_registry_entry(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """An entity the registry doesn't know has no device."""
        entity = create_test_entity(
            entity_id="binary_sensor.not_registered", coordinator=coordinator
        )
        assert entity.device_id is None

    def test_none_for_state_provider_instances(self) -> None:
        """Without hass there is no registry to read."""
        entity = Entity(
            entity_id="binary_sensor.provided",
            type=EntityType(
                input_type=InputType.MOTION,
                weight=1.0,
                prob_given_true=0.95,
                prob_given_false=0.005,
                active_states=[STATE_ON],
            ),
            prob_given_true=0.95,
            prob_given_false=0.005,
            decay=Decay(half_life=60.0),
            state_provider=lambda _entity_id: None,
        )
        assert entity.device_id is None
