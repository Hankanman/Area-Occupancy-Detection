"""Tests for utils module."""

from dataclasses import dataclass
import math
from typing import Any
from unittest.mock import Mock

import pytest

from custom_components.area_occupancy.const import MAX_PROBABILITY, MIN_PROBABILITY
from custom_components.area_occupancy.data.entity_type import DEFAULT_TYPES, InputType
from custom_components.area_occupancy.utils import (
    activity_boost_fade,
    apply_activity_boost,
    clamp_probability,
    combine_priors,
    combined_probability,
    device_info_identifiers,
    environmental_confidence,
    extract_device_identifier_from_device_info,
    format_float,
    format_percentage,
    logit,
    map_binary_state_to_semantic,
    presence_probability,
    sigmoid,
    sigmoid_probability,
    tracker_presence_probability,
)

_UNDEFINED = object()


@dataclass(slots=True)
class _DataclassDeviceInfo:
    """The shape of HA 2026.12's DeviceInfo: a dataclass, not a mapping.

    Unset fields hold a sentinel, and the deprecated dict-style ``.get`` must
    not be called (it logs a deprecation and breaks in HA 2027.12).
    """

    identifiers: Any = _UNDEFINED

    def get(self, key: str, default: Any = None) -> Any:
        """Fail if the deprecated dict-style read is used."""
        raise AssertionError(f"dict-style DeviceInfo.get({key!r}) was called")


class TestDeviceInfoIdentifiers:
    """Identifiers are read from both DeviceInfo shapes (#819)."""

    def test_dict_device_info(self) -> None:
        """A 2026.11 TypedDict DeviceInfo is read with .get."""
        assert device_info_identifiers(
            {"identifiers": {("area_occupancy", "kitchen")}}
        ) == {("area_occupancy", "kitchen")}

    def test_dict_without_identifiers(self) -> None:
        """A dict with no identifiers gives an empty set."""
        assert device_info_identifiers({}) == set()

    def test_dataclass_device_info_reads_attribute(self) -> None:
        """A 2026.12 dataclass DeviceInfo is read by attribute, never .get."""
        info = _DataclassDeviceInfo(identifiers={("area_occupancy", "kitchen")})
        assert device_info_identifiers(info) == {("area_occupancy", "kitchen")}  # type: ignore[arg-type]

    def test_dataclass_unset_identifiers(self) -> None:
        """An unset (sentinel) identifiers field gives an empty set."""
        assert device_info_identifiers(_DataclassDeviceInfo()) == set()  # type: ignore[arg-type]

    def test_extract_identifier_from_dataclass(self) -> None:
        """The unique-id helper takes the identifier from a dataclass too."""
        info = _DataclassDeviceInfo(identifiers={("area_occupancy", "kitchen")})
        assert extract_device_identifier_from_device_info(info) == "kitchen"  # type: ignore[arg-type]

    def test_extract_identifier_unset(self) -> None:
        """No identifiers means no device identifier."""
        assert (
            extract_device_identifier_from_device_info(_DataclassDeviceInfo()) is None
        )  # type: ignore[arg-type]


def _create_mock_entity(
    evidence: bool | None = True,
    prob_given_true: float = 0.8,
    prob_given_false: float = 0.1,
    weight: float = 1.0,
    is_decaying: bool = False,
    decay_factor: float = 1.0,
    is_continuous: bool = False,
    input_type: InputType = InputType.MOTION,
    effective_weight: float | None = None,
) -> Mock:
    """Create a mock entity for testing the sigmoid probability model.

    Args:
        evidence: Entity evidence state (True/False/None)
        prob_given_true: Probability given true
        prob_given_false: Probability given false
        weight: Entity weight
        is_decaying: Whether entity is decaying
        decay_factor: Decay factor (0.0 to 1.0)
        is_continuous: Whether entity uses continuous likelihood
        input_type: The type of input (motion, temperature, etc.)
        effective_weight: Effective weight (defaults to weight if not specified)

    Returns:
        Mock entity object
    """
    entity = Mock()
    entity.evidence = evidence
    entity.decay.decay_factor = decay_factor
    entity.decay.is_decaying = is_decaying
    # decay_factor property returns 1.0 when evidence is True, otherwise decay.decay_factor
    entity.decay_factor = 1.0 if evidence is True else decay_factor
    entity.prob_given_true = prob_given_true
    entity.prob_given_false = prob_given_false
    entity.weight = weight
    # effective_weight defaults to weight (full information gain).
    entity.effective_weight = (
        effective_weight if effective_weight is not None else weight
    )
    entity.is_continuous_likelihood = is_continuous
    entity.type = Mock()
    entity.type.input_type = input_type
    entity.type.strength_multiplier = DEFAULT_TYPES.get(input_type, {}).get(
        "strength_multiplier", 2.0
    )
    return entity


class TestUtils:
    """Test utility functions."""

    @pytest.mark.parametrize(
        ("input_value", "expected"),
        [
            # Basic formatting
            (1.234567, 1.23),
            (1.0, 1.0),
            (0.999, 1.0),
            (0.001, 0.0),
            # Edge cases
            (0.0, 0.0),
            (-1.234567, -1.23),
            (999.999, 1000.0),
            # Very large numbers
            (1234567.89, 1234567.89),
            # Very small numbers
            (0.0001, 0.0),
            # String conversion (format_float can handle strings)
            ("1.234567", 1.23),
            ("0", 0.0),
        ],
    )
    def test_format_float(self, input_value, expected) -> None:
        """Test float formatting to 2 decimal places."""
        assert format_float(input_value) == expected

    def test_format_float_custom_precision(self) -> None:
        """Test float formatting with custom precision settings."""
        # Test default precision (2)
        assert format_float(1.234567) == 1.23

        # Test precision = 1
        assert format_float(1.234567, 1) == 1.2
        assert format_float(1.2789, 1) == 1.3

        # Test precision = 0
        assert format_float(1.234567, 0) == 1.0
        assert format_float(1.789, 0) == 2.0
        assert format_float(0.0, 0) == 0.0

    @pytest.mark.parametrize(
        ("input_value", "expected"),
        [
            # Basic percentage formatting
            (0.5, "50.00%"),
            (0.123, "12.30%"),
            (1.0, "100.00%"),
            (0.0, "0.00%"),
            # Edge cases
            (0.999, "99.90%"),
            (0.001, "0.10%"),
            (1.5, "150.00%"),
            (-0.1, "-10.00%"),
            # Very large percentages
            (10.0, "1000.00%"),
            # Very small percentages
            (0.0001, "0.01%"),
            # Negative percentages
            (-0.5, "-50.00%"),
        ],
    )
    def test_format_percentage(self, input_value, expected) -> None:
        """Test percentage formatting."""
        assert format_percentage(input_value) == expected

    @pytest.mark.parametrize(
        ("input_value", "expected"),
        [
            # Test values within range
            (0.5, 0.5),
            (0.0, MIN_PROBABILITY),
            (1.0, MAX_PROBABILITY),
            # Test values outside range
            (-0.1, MIN_PROBABILITY),
            (1.5, MAX_PROBABILITY),
            (0.01, MIN_PROBABILITY),  # Assuming MIN_PROBABILITY > 0.01
            (0.99, MAX_PROBABILITY),  # Assuming MAX_PROBABILITY < 0.99
        ],
    )
    def test_clamp_probability(self, input_value, expected) -> None:
        """Test clamp_probability function with various input values."""
        assert clamp_probability(input_value) == expected

    @pytest.mark.parametrize(
        ("input_value", "expected"),
        [
            (float("inf"), MAX_PROBABILITY),
            (float("-inf"), MIN_PROBABILITY),
            (float("nan"), MAX_PROBABILITY),  # NaN clamped to MAX_PROBABILITY
        ],
    )
    def test_clamp_probability_edge_cases(self, input_value, expected) -> None:
        """Test clamp_probability handles edge cases (inf, nan) correctly."""
        result = clamp_probability(input_value)
        if math.isnan(input_value):
            assert not math.isnan(result)
            assert not math.isinf(result)
            assert result == expected
        else:
            assert result == expected


class TestCombinePriors:
    """Test combine_priors function.

    Tests verify that area and time priors are correctly combined using weighted
    averaging in logit space, with proper handling of edge cases.
    """

    def test_basic_combine_priors(self) -> None:
        """Test basic prior combination with explicit expected behavior."""
        # With equal priors, result should be the same
        result = combine_priors(0.5, 0.5)
        assert abs(result - 0.5) < 1e-6

        # With different priors, result should be between them
        result = combine_priors(0.3, 0.7)
        assert 0.3 < result < 0.7  # Should be between the two priors

        # With default time_weight (0.4), result should be closer to area_prior
        result = combine_priors(0.2, 0.8)
        assert 0.2 < result < 0.8
        # Should be closer to area_prior (0.2) than time_prior (0.8)
        assert abs(result - 0.2) < abs(result - 0.8)

    def test_combine_priors_edge_cases(self) -> None:
        """Test combine_priors handles edge cases correctly."""
        # Zero time_weight should return area_prior only
        result = combine_priors(0.3, 0.7, time_weight=0.0)
        assert abs(result - clamp_probability(0.3)) < 1e-6

        # Full time_weight should return time_prior only
        result = combine_priors(0.3, 0.7, time_weight=1.0)
        assert abs(result - clamp_probability(0.7)) < 1e-6

        # Zero priors should be clamped to MIN_PROBABILITY
        result = combine_priors(0.0, 0.0)
        assert abs(result - MIN_PROBABILITY) < 1e-6

        # Maximum priors should be clamped to MAX_PROBABILITY
        result = combine_priors(1.0, 1.0)
        assert abs(result - MAX_PROBABILITY) < 1e-6

        # Identical priors should return the same value
        result = combine_priors(0.5, 0.5)
        assert abs(result - 0.5) < 1e-6

        # Extreme time_weight values should be clamped
        result_neg = combine_priors(0.3, 0.7, time_weight=-0.1)
        result_over = combine_priors(0.3, 0.7, time_weight=1.5)
        expected_zero = combine_priors(0.3, 0.7, time_weight=0.0)
        expected_one = combine_priors(0.3, 0.7, time_weight=1.0)
        assert abs(result_neg - expected_zero) < 1e-10
        assert abs(result_over - expected_one) < 1e-10


class TestMapBinaryStateToSemantic:
    """Test map_binary_state_to_semantic function.

    Tests mapping of binary sensor states ('on'/'off') to semantic states
    ('open'/'closed') for door and window sensors.
    """

    @pytest.mark.parametrize(
        ("input_state", "active_states", "expected_result", "description"),
        [
            ("off", ["closed"], "closed", "door closed (off -> closed)"),
            ("on", ["open"], "open", "door open (on -> open)"),
            ("on", ["open"], "open", "window open (on -> open)"),
            ("off", ["closed"], "closed", "window closed (off -> closed)"),
        ],
    )
    def test_map_binary_state_to_semantic(
        self, input_state, active_states, expected_result, description
    ):
        """Test mapping binary states to semantic states."""
        result = map_binary_state_to_semantic(input_state, active_states)
        assert result == expected_result

    @pytest.mark.parametrize(
        ("input_state", "active_states", "expected_result"),
        [
            ("off", ["on"], "off"),  # No mapping when semantic not in active_states
            ("on", ["off"], "on"),  # No mapping when semantic not in active_states
        ],
    )
    def test_no_mapping_when_semantic_not_present(
        self, input_state, active_states, expected_result
    ):
        """Test that no mapping occurs when semantic states not in active_states."""
        result = map_binary_state_to_semantic(input_state, active_states)
        assert result == expected_result

    def test_mapping_preserves_other_states(self):
        """Test that non-binary states are preserved."""
        result = map_binary_state_to_semantic("playing", ["playing", "paused"])
        assert result == "playing"


class TestSigmoidFunctions:
    """Test sigmoid-based probability functions.

    Tests verify the weighted sigmoid probability model including:
    - Basic sigmoid and logit mathematical properties
    - Additive contributions from multiple sensors
    - Correlation weight integration
    - Decay factor handling
    - Presence vs environmental sensor separation
    """

    def test_sigmoid_basic_properties(self) -> None:
        """Test that sigmoid has correct mathematical properties."""
        # sigmoid(0) = 0.5
        assert abs(sigmoid(0) - 0.5) < 1e-6

        # sigmoid is bounded (0, 1)
        assert 0 < sigmoid(-10) < 0.5
        assert 0.5 < sigmoid(10) < 1

        # sigmoid is monotonically increasing
        assert sigmoid(-2) < sigmoid(-1) < sigmoid(0) < sigmoid(1) < sigmoid(2)

        # Symmetry: sigmoid(-x) = 1 - sigmoid(x)
        for x in [-3, -1, 0, 1, 3]:
            assert abs(sigmoid(-x) - (1 - sigmoid(x))) < 1e-6

    def test_sigmoid_numerical_stability(self) -> None:
        """Test sigmoid handles extreme values without overflow."""
        # Very large negative values should approach 0
        result_neg = sigmoid(-100)
        assert result_neg >= 0  # May be exactly 0 due to floating point
        assert result_neg < 0.01
        assert not math.isnan(result_neg)
        assert not math.isinf(result_neg)

        # Very large positive values should approach 1
        result_pos = sigmoid(100)
        assert result_pos <= 1  # May be exactly 1 due to floating point
        assert result_pos > 0.99
        assert not math.isnan(result_pos)
        assert not math.isinf(result_pos)

    def test_logit_basic_properties(self) -> None:
        """Test that logit has correct mathematical properties."""
        # logit(0.5) = 0
        assert abs(logit(0.5)) < 1e-6

        # logit is the inverse of sigmoid
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            assert abs(sigmoid(logit(p)) - p) < 1e-6

        # logit is monotonically increasing
        assert logit(0.2) < logit(0.5) < logit(0.8)

    def test_logit_clamping(self) -> None:
        """Test that logit clamps values to valid range."""
        # Values at or beyond bounds are clamped to MIN/MAX_PROBABILITY
        result_zero = logit(0.0)
        result_one = logit(1.0)

        # Should produce finite values (not -inf or +inf)
        assert not math.isinf(result_zero)
        assert not math.isinf(result_one)

    def test_sigmoid_probability_empty_entities(self) -> None:
        """Test that sigmoid_probability returns prior when no entities."""
        prior = 0.3
        result = sigmoid_probability({}, prior=prior)
        assert abs(result - clamp_probability(prior)) < 1e-6

    def test_sigmoid_probability_single_active_sensor(self) -> None:
        """Test single active motion sensor significantly increases probability."""
        motion = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )

        prior = 0.3
        result = sigmoid_probability({"motion": motion}, prior=prior)

        # Active motion sensor should significantly increase probability
        assert result > prior
        assert result > 0.5  # Should be well above neutral

    def test_sigmoid_probability_inactive_sensor_no_penalty(self) -> None:
        """Test that inactive sensors don't penalize probability (OR-like behavior)."""
        motion = _create_mock_entity(
            evidence=False,  # Inactive
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )

        prior = 0.5
        result = sigmoid_probability({"motion": motion}, prior=prior)

        # Inactive sensor should NOT decrease probability (key difference from Bayesian)
        # With no active sensors, result should be close to prior
        assert abs(result - clamp_probability(prior)) < 0.1

    def test_sigmoid_probability_multiple_sensors_additive(self) -> None:
        """Test that multiple active sensors are additive (OR-like, not AND-like)."""
        motion1 = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )
        motion2 = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )
        motion3 = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )

        prior = 0.3
        result_1 = sigmoid_probability({"m1": motion1}, prior=prior)
        result_2 = sigmoid_probability({"m1": motion1, "m2": motion2}, prior=prior)
        result_3 = sigmoid_probability(
            {"m1": motion1, "m2": motion2, "m3": motion3}, prior=prior
        )

        # Each additional sensor should increase probability (or hit ceiling)
        assert result_1 > prior
        assert result_2 >= result_1
        assert result_3 >= result_2

    def test_sigmoid_probability_with_decay(self) -> None:
        """Test that decaying sensors contribute proportionally to decay factor."""
        # Sensor with full evidence
        motion_active = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )

        # Sensor that has decayed to 50%
        motion_decay_50 = _create_mock_entity(
            evidence=False,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            is_decaying=True,
            decay_factor=0.5,
            input_type=InputType.MOTION,
        )

        # Sensor that has fully decayed
        motion_decay_0 = _create_mock_entity(
            evidence=False,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            is_decaying=True,
            decay_factor=0.0,
            input_type=InputType.MOTION,
        )

        prior = 0.3
        result_active = sigmoid_probability({"m": motion_active}, prior=prior)
        result_decay_50 = sigmoid_probability({"m": motion_decay_50}, prior=prior)
        result_decay_0 = sigmoid_probability({"m": motion_decay_0}, prior=prior)

        # Active > 50% decay > 0% decay
        assert result_active > result_decay_50 > result_decay_0
        # 0% decay should be close to prior
        assert abs(result_decay_0 - clamp_probability(prior)) < 0.1

    def test_sigmoid_probability_with_correlations(self) -> None:
        """Test that correlation weights scale contributions."""
        motion = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )

        prior = 0.3

        # No correlation data (default 1.0)
        result_no_corr = sigmoid_probability({"motion": motion}, prior=prior)

        # Strong correlation (1.0)
        result_strong_corr = sigmoid_probability(
            {"motion": motion}, prior=prior, correlations={"motion": 1.0}
        )

        # Weak correlation (0.3)
        result_weak_corr = sigmoid_probability(
            {"motion": motion}, prior=prior, correlations={"motion": 0.3}
        )

        # No correlation should equal strong correlation
        assert abs(result_no_corr - result_strong_corr) < 1e-6

        # Weak correlation should contribute less
        assert result_strong_corr > result_weak_corr
        assert result_weak_corr > clamp_probability(prior)

    def test_sigmoid_probability_zero_weight_ignored(self) -> None:
        """Test that zero-weight sensors are ignored."""
        motion_zero = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=0.0,
            input_type=InputType.MOTION,
        )

        motion_normal = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )

        prior = 0.5
        result_zero = sigmoid_probability({"m": motion_zero}, prior=prior)
        result_normal = sigmoid_probability({"m": motion_normal}, prior=prior)

        # Zero weight should return prior
        assert abs(result_zero - clamp_probability(prior)) < 1e-6
        # Normal weight should be different
        assert result_normal > result_zero

    def test_sigmoid_probability_motion_strength_multiplier(self) -> None:
        """Test that motion sensors (multiplier 3.0) produce higher results than 2.0."""
        # Motion sensor with default multiplier (3.0)
        motion_high = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )

        # Same sensor but with multiplier overridden to 2.0
        motion_low = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )
        motion_low.type.strength_multiplier = 2.0

        prior = 0.15
        result_high = sigmoid_probability({"m": motion_high}, prior=prior)
        result_low = sigmoid_probability({"m": motion_low}, prior=prior)

        # 3.0 multiplier should produce higher probability than 2.0
        assert result_high > result_low
        # Both should be above prior
        assert result_high > prior
        assert result_low > prior


class TestPresenceEnvironmentalSplit:
    """Test presence and environmental probability separation."""

    def test_presence_probability_filters_to_presence_types(self) -> None:
        """Test that presence_probability only considers presence sensor types."""
        motion = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )
        temperature = _create_mock_entity(
            evidence=True,
            prob_given_true=0.09,
            prob_given_false=0.01,
            weight=0.1,
            input_type=InputType.TEMPERATURE,
        )

        entities = {"motion": motion, "temperature": temperature}
        prior = 0.3

        result = presence_probability(entities, prior=prior)
        result_motion_only = sigmoid_probability({"motion": motion}, prior=prior)

        # Should only use motion (presence type), ignoring temperature
        assert abs(result - result_motion_only) < 1e-6

    def test_presence_probability_no_presence_sensors(self) -> None:
        """Test presence_probability with no presence sensors returns reduced prior."""
        temperature = _create_mock_entity(
            evidence=True,
            prob_given_true=0.09,
            prob_given_false=0.01,
            weight=0.1,
            input_type=InputType.TEMPERATURE,
        )

        prior = 0.6
        result = presence_probability({"temp": temperature}, prior=prior)

        # Should return prior * 0.5 (reduced due to no presence sensors)
        expected = clamp_probability(prior * 0.5)
        assert abs(result - expected) < 1e-6

    def test_environmental_confidence_filters_to_env_types(self) -> None:
        """Test that environmental_confidence only considers environmental types."""
        motion = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )
        temperature = _create_mock_entity(
            evidence=True,
            prob_given_true=0.09,
            prob_given_false=0.01,
            weight=0.1,
            input_type=InputType.TEMPERATURE,
        )

        entities = {"motion": motion, "temperature": temperature}

        result = environmental_confidence(entities)
        result_temp_only = sigmoid_probability({"temperature": temperature}, prior=0.5)

        # Should only use temperature (environmental type), ignoring motion
        assert abs(result - result_temp_only) < 1e-6

    def test_environmental_confidence_no_env_sensors(self) -> None:
        """Test environmental_confidence with no env sensors returns 0.5 (neutral)."""
        motion = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )

        result = environmental_confidence({"motion": motion})

        # Should return 0.5 (neutral) when no environmental sensors
        assert result == 0.5

    def test_wifi_clients_counted_in_presence_not_environmental(self) -> None:
        """WIFI_CLIENTS is a presence-channel type, not environmental (issue #515).

        This is the load-bearing assertion for the feature: wifi_clients must
        be picked up by presence_probability() and explicitly excluded from
        environmental_confidence(), since it was deliberately added to
        PRESENCE_INPUT_TYPES rather than ENVIRONMENTAL_INPUT_TYPES.
        """
        wifi_clients = _create_mock_entity(
            evidence=True,
            prob_given_true=0.3,
            prob_given_false=0.03,
            weight=0.35,
            input_type=InputType.WIFI_CLIENTS,
        )
        temperature = _create_mock_entity(
            evidence=True,
            prob_given_true=0.09,
            prob_given_false=0.01,
            weight=0.1,
            input_type=InputType.TEMPERATURE,
        )

        entities = {"wifi_clients": wifi_clients, "temperature": temperature}
        prior = 0.4

        # presence_probability() must include wifi_clients and ignore temperature
        presence_result = presence_probability(entities, prior=prior)
        presence_wifi_only = sigmoid_probability(
            {"wifi_clients": wifi_clients}, prior=prior
        )
        assert abs(presence_result - presence_wifi_only) < 1e-6

        # environmental_confidence() must ignore wifi_clients and only use temperature
        env_result = environmental_confidence(entities)
        env_temp_only = sigmoid_probability({"temperature": temperature}, prior=0.5)
        assert abs(env_result - env_temp_only) < 1e-6

        # Sanity: a wifi_clients-only entity dict must NOT be neutral under
        # environmental_confidence() being falsely non-neutral - it must be
        # exactly neutral (0.5) since wifi_clients contributes nothing there.
        assert environmental_confidence({"wifi_clients": wifi_clients}) == 0.5


class TestCombinedProbability:
    """Test combined probability function."""

    def test_combined_probability_equal_inputs(self) -> None:
        """Test combined probability with equal presence and environmental."""
        result = combined_probability(presence=0.5, environmental=0.5)
        assert abs(result - 0.5) < 1e-6

    def test_combined_probability_presence_dominant(self) -> None:
        """Test that presence dominates the environmental adjustment."""
        # High presence, low environmental
        result_high_presence = combined_probability(presence=0.8, environmental=0.2)
        # Low presence, high environmental
        result_high_env = combined_probability(presence=0.2, environmental=0.8)

        # High presence should result in higher overall probability
        assert result_high_presence > result_high_env

        # The environmental term is a damped logit contribution, so presence
        # decides which side of 0.5 the result lands on.
        assert result_high_presence > 0.5

    def test_combined_probability_environmental_influence(self) -> None:
        """Test that environmental has some influence on result."""
        result_env_low = combined_probability(presence=0.5, environmental=0.2)
        result_env_high = combined_probability(presence=0.5, environmental=0.8)

        # Environmental still moves the result via its damped logit contribution
        assert result_env_high > result_env_low

    def test_combined_probability_clamping(self) -> None:
        """Test that combined probability is properly clamped."""
        result_extreme_high = combined_probability(presence=0.99, environmental=0.99)
        result_extreme_low = combined_probability(presence=0.01, environmental=0.01)

        # Should be within MIN/MAX bounds
        assert MIN_PROBABILITY <= result_extreme_high <= MAX_PROBABILITY
        assert MIN_PROBABILITY <= result_extreme_low <= MAX_PROBABILITY

    def test_combined_probability_neutral_env_returns_presence(self) -> None:
        """Neutral environmental (0.5) must leave presence untouched.

        Area._base_probability() short-circuits to presence when there are no
        environmental sensors (env == 0.5 exactly). This asserts the formula
        agrees with that short-circuit, so the two branches stay continuous.
        """
        for presence in (0.01, 0.2, 0.5, 0.8, 0.945, 0.99):
            assert combined_probability(presence, 0.5) == pytest.approx(
                presence, abs=1e-9
            )

    def test_combined_probability_supporting_env_never_lowers(self) -> None:
        """Supporting environmental evidence must never lower the presence estimate."""
        # Environmental contributions are non-negative, so environmental >= 0.5
        # always. Averaging used to pull confident presence back toward 0.5,
        # so adding a supporting environmental sensor reduced the probability.
        for presence in (0.6, 0.8, 0.9, 0.95, 0.99):
            for environmental in (0.5, 0.505, 0.6, 0.9):
                combined = combined_probability(presence, environmental)
                # 1e-9 absorbs logit/sigmoid float round-trip error.
                assert combined >= min(presence, MAX_PROBABILITY) - 1e-9


class TestSigmoidModelBehavior:
    """Verify characteristic behaviors of the sigmoid probability model."""

    def test_inactive_sensors_no_penalty_sigmoid(self) -> None:
        """Verify sigmoid doesn't penalize inactive sensors."""
        active_sensor = _create_mock_entity(
            evidence=True,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MOTION,
        )
        inactive_sensor = _create_mock_entity(
            evidence=False,
            prob_given_true=0.95,
            prob_given_false=0.02,
            weight=1.0,
            input_type=InputType.MEDIA,
        )

        prior = 0.5
        entities = {"active": active_sensor, "inactive": inactive_sensor}

        result_sigmoid = sigmoid_probability(entities, prior=prior)
        result_active_only = sigmoid_probability({"active": active_sensor}, prior=prior)

        # In sigmoid model, inactive sensor should NOT decrease probability
        # Result should be very similar to active-only
        assert abs(result_sigmoid - result_active_only) < 0.1

    def test_full_dynamic_range_sigmoid(self) -> None:
        """Test that sigmoid achieves fuller dynamic range than typical Bayesian."""
        # Create multiple strongly active sensors
        sensors = {}
        for i in range(3):
            sensors[f"motion_{i}"] = _create_mock_entity(
                evidence=True,
                prob_given_true=0.95,
                prob_given_false=0.02,
                weight=1.0,
                input_type=InputType.MOTION,
            )

        prior = 0.3
        result = sigmoid_probability(sensors, prior=prior)

        # With 3 strong active sensors, should achieve high probability
        assert result > 0.9  # Should approach upper range


class TestApplyActivityBoost:
    """Test apply_activity_boost function."""

    def test_zero_boost_returns_base(self) -> None:
        """Zero boost should return base probability unchanged."""
        base = 0.5
        result = apply_activity_boost(base, activity_boost=0.0, activity_confidence=1.0)
        assert result == base

    def test_zero_confidence_returns_base(self) -> None:
        """Zero confidence should return base probability unchanged."""
        base = 0.5
        result = apply_activity_boost(base, activity_boost=1.5, activity_confidence=0.0)
        assert result == base

    def test_showering_boost_from_half(self) -> None:
        """Showering boost (1.5) at full confidence from base=0.5 should increase significantly."""
        result = apply_activity_boost(0.5, activity_boost=1.5, activity_confidence=1.0)
        # logit(0.5)=0, 0+1.5=1.5, sigmoid(1.5)≈0.82
        assert result == pytest.approx(0.82, abs=0.02)

    def test_watching_tv_boost(self) -> None:
        """Watching TV boost (1.2) at full confidence from base=0.5."""
        result = apply_activity_boost(0.5, activity_boost=1.2, activity_confidence=1.0)
        # logit(0.5)=0, 0+1.2=1.2, sigmoid(1.2)≈0.77
        assert result == pytest.approx(0.77, abs=0.02)

    def test_partial_confidence_scales_boost(self) -> None:
        """Partial confidence should scale the boost proportionally."""
        full = apply_activity_boost(0.5, activity_boost=1.5, activity_confidence=1.0)
        half = apply_activity_boost(0.5, activity_boost=1.5, activity_confidence=0.5)
        # Half confidence → half effective boost → smaller increase
        assert half < full
        assert half > 0.5  # Still a boost

    def test_boost_from_high_base(self) -> None:
        """Boost from a high base probability should still increase but clamped."""
        result = apply_activity_boost(0.9, activity_boost=1.5, activity_confidence=1.0)
        assert result > 0.9
        assert result <= MAX_PROBABILITY

    def test_boost_from_low_base(self) -> None:
        """Boost from a low base should still increase probability."""
        result = apply_activity_boost(0.3, activity_boost=1.0, activity_confidence=1.0)
        assert result > 0.3

    def test_result_always_clamped(self) -> None:
        """Result should always be within MIN_PROBABILITY to MAX_PROBABILITY."""
        result = apply_activity_boost(0.99, activity_boost=5.0, activity_confidence=1.0)
        assert MIN_PROBABILITY <= result <= MAX_PROBABILITY


class TestActivityBoostFade:
    """The boost fades in above the threshold instead of vanishing at it.

    Live report: a Bathroom's showering boost (1.5 x confidence 0.744 = 1.116
    logits) was released when the sensor-only probability crossed the 0.5
    threshold, so the published probability fell from 0.7565 to 0.4971 in one
    step.
    """

    def test_no_boost_at_or_below_the_threshold(self) -> None:
        assert activity_boost_fade(0.5, 0.5) == 0.0
        assert activity_boost_fade(0.3, 0.5) == 0.0

    def test_full_boost_one_logit_above(self) -> None:
        assert activity_boost_fade(sigmoid(1.0), 0.5) == pytest.approx(1.0)
        assert activity_boost_fade(0.95, 0.5) == 1.0

    def test_half_way_up_is_half_a_boost(self) -> None:
        assert activity_boost_fade(sigmoid(0.5), 0.5) == pytest.approx(0.5)

    def test_it_follows_a_threshold_other_than_half(self) -> None:
        """Headroom is measured from the threshold, not from 0.5."""
        threshold = 0.7
        assert activity_boost_fade(threshold, threshold) == 0.0
        assert activity_boost_fade(
            sigmoid(logit(threshold) + 0.25), threshold
        ) == pytest.approx(0.25)

    def test_no_cliff_as_the_base_crosses_the_threshold(self) -> None:
        """The published probability is continuous across the threshold."""

        def published(base: float) -> float:
            return apply_activity_boost(
                base, 1.5, 0.744 * activity_boost_fade(base, 0.5)
            )

        assert abs(published(0.5001) - published(0.4999)) < 0.001

    def test_the_live_bathroom_no_longer_drops_26_points(self) -> None:
        """Base 50.4% just before the crossing now publishes ~50.9%, not 75.7%."""
        base = 0.504
        # headroom = logit(0.504) = 0.016 -> boost 1.116 * 0.016 = 0.0179
        published = apply_activity_boost(
            base, 1.5, 0.744 * activity_boost_fade(base, 0.5)
        )
        assert published == pytest.approx(sigmoid(logit(base) + 0.0179), abs=1e-3)
        assert 0.504 < published < 0.52

    def test_the_boost_never_pulls_below_the_base(self) -> None:
        """The fade only shrinks a boost: occupied status can't change."""
        for base in (0.5, 0.52, 0.6, 0.8, 0.99):
            faded = apply_activity_boost(
                base, 1.5, 0.9 * activity_boost_fade(base, 0.5)
            )
            assert faded >= base - 1e-12


class TestGroundTruthActiveFloor:
    """One active motion sensor clears the threshold whatever the prior.

    Hand-computed with ``prior = 0.0206`` (a kitchen occupied ~2% of the day,
    from a live report): ``bias = logit(0.0206) = -3.8618`` and the floored
    signal is ``logit(0.75) - bias = 1.0986 + 3.8618 = 4.9604``. Motion's
    fixed signal is ``0.95 * 3.0 = 2.85``, which gave
    ``sigmoid(-3.8618 + 2.85) = 26.7%`` before the floor: never occupied.
    """

    PRIOR = 0.0206

    @staticmethod
    def _motion(**overrides: Any) -> Mock:
        params: dict[str, Any] = {
            "evidence": True,
            "prob_given_true": 0.95,
            "prob_given_false": 0.005,
            "weight": 1.0,
            "input_type": InputType.MOTION,
        }
        return _create_mock_entity(**(params | overrides))

    def test_single_active_motion_reaches_the_floor_on_a_low_prior(self) -> None:
        result = sigmoid_probability({"m": self._motion()}, prior=self.PRIOR)

        assert result == pytest.approx(0.75, abs=1e-4)

    def test_sleep_is_floored_too(self) -> None:
        sleep = self._motion(input_type=InputType.SLEEP)

        assert sigmoid_probability({"s": sleep}, prior=self.PRIOR) == pytest.approx(
            0.75, abs=1e-4
        )

    def test_the_floor_still_decays(self) -> None:
        """Half decayed: z = -3.8618 + 0.5 * 4.9604 = -1.3816 -> 20.07%."""
        decaying = self._motion(evidence=False, is_decaying=True, decay_factor=0.5)

        result = sigmoid_probability({"m": decaying}, prior=self.PRIOR)

        assert result == pytest.approx(0.2007, abs=1e-4)

    def test_weight_still_scales_the_floor(self) -> None:
        """Weight 0.5 halves the floored signal: the same -1.3816 -> 20.07%."""
        result = sigmoid_probability({"m": self._motion(weight=0.5)}, prior=self.PRIOR)

        assert result == pytest.approx(0.2007, abs=1e-4)

    def test_areas_whose_prior_already_clears_it_are_unchanged(self) -> None:
        """A prior that motion alone already lifts past 75% is untouched.

        Prior 0.15: floor signal 1.0986 + 1.7346 = 2.8332 < 2.85, so the
        fixed signal still applies: sigmoid(-1.7346 + 2.85) = 75.31%.
        """
        result = sigmoid_probability({"m": self._motion()}, prior=0.15)

        assert result == pytest.approx(0.7531, abs=1e-4)

    def test_secondary_sensors_are_not_floored(self) -> None:
        """A door keeps its fixed 0.2 * 2.0 = 0.4: sigmoid(-3.8618 + 0.4) = 3.04%."""
        door = self._motion(
            prob_given_true=0.2, prob_given_false=0.02, input_type=InputType.DOOR
        )

        result = sigmoid_probability({"d": door}, prior=self.PRIOR)

        assert result == pytest.approx(0.0304, abs=1e-4)


class TestGroundTruthHold:
    """One motion sensor holds its area above threshold for a half-life.

    Live report (2026.9.3): a 2.53%-prior bathroom with a 450 s half-life
    went vacant ~160 s after the last motion, mid-shower. Hand-computed:
    ``bias = logit(0.0253) = -3.6513``. The 75% floor's signal was
    ``1.0986 + 3.6513 = 4.7499``, so decay crossed 50% at
    ``f = 3.6513 / 4.7499 = 0.769``, i.e. 450 * log2(1 / 0.769) = 170.8 s.
    With a 50% threshold the hold signal is ``2 * (0 + 3.6513) = 7.3027``,
    which crosses exactly at ``f = 0.5``: one half-life, 450 s.
    """

    PRIOR = 0.0253

    @staticmethod
    def _motion(**overrides: Any) -> Mock:
        params: dict[str, Any] = {
            "evidence": True,
            "prob_given_true": 0.95,
            "prob_given_false": 0.005,
            "weight": 1.0,
            "input_type": InputType.MOTION,
        }
        return _create_mock_entity(**(params | overrides))

    def _decayed(self, factor: float) -> float:
        motion = self._motion(evidence=False, is_decaying=True, decay_factor=factor)
        return sigmoid_probability({"m": motion}, prior=self.PRIOR, threshold=0.5)

    def test_active_motion_reads_near_certain(self) -> None:
        """sigmoid(-3.6513 + 7.3027) = 97.47% (was the 75% floor)."""
        result = sigmoid_probability(
            {"m": self._motion()}, prior=self.PRIOR, threshold=0.5
        )

        assert result == pytest.approx(0.9747, abs=1e-4)

    def test_still_occupied_where_it_used_to_drop(self) -> None:
        """Still occupied where it used to drop.

        160 s in (f = 0.782): 88.69% now, 51.58% before; at the old 171 s
        crossing (f = 0.769): 87.70%, not 50.03%.
        """
        assert self._decayed(0.782) == pytest.approx(0.88689, abs=1e-4)
        assert self._decayed(0.769) == pytest.approx(0.87701, abs=1e-4)

    def test_crosses_the_threshold_at_one_half_life(self) -> None:
        """At f = 0.5 it is exactly the threshold; f = 0.45 (~518 s) is below."""
        assert self._decayed(0.5) == pytest.approx(0.5, abs=1e-6)
        assert self._decayed(0.45) == pytest.approx(0.40972, abs=1e-4)

    def test_rooms_that_already_hold_longer_are_unchanged(self) -> None:
        """A 30% prior room is unchanged.

        Motion's own 2.85 beats the floor (1.946) and the hold (1.695), so it
        stays sigmoid(-0.8473 + 2.85) = 88.11%.
        """
        result = sigmoid_probability({"m": self._motion()}, prior=0.3, threshold=0.5)

        assert result == pytest.approx(0.88108, abs=1e-4)

    def test_without_a_threshold_only_the_floor_applies(self) -> None:
        assert sigmoid_probability(
            {"m": self._motion()}, prior=self.PRIOR
        ) == pytest.approx(0.75, abs=1e-4)

    def test_hold_is_at_full_configured_weight_for_a_noisy_sensor(self) -> None:
        """p_t 0.95 / p_f 0.2 gives information gain 0.75 / 0.95 = 0.78947.

        Before, effective_weight carried that gain into the floor too: at
        f = 0.5, z = -3.6513 + 0.5 * 0.78947 * 7.3027 = -0.7687 -> 31.68%,
        so the hold ended near 300 s. Divided back out, it is exactly the
        threshold at one half-life, and 97.47% while active.
        """
        gain = 0.75 / 0.95
        noisy = self._motion(prob_given_false=0.2, effective_weight=gain)
        decaying = self._motion(
            prob_given_false=0.2,
            effective_weight=gain,
            evidence=False,
            is_decaying=True,
            decay_factor=0.5,
        )

        assert sigmoid_probability(
            {"m": noisy}, prior=self.PRIOR, threshold=0.5
        ) == pytest.approx(0.9747, abs=1e-4)
        assert sigmoid_probability(
            {"m": decaying}, prior=self.PRIOR, threshold=0.5
        ) == pytest.approx(0.5, abs=1e-6)

    def test_a_lower_configured_weight_still_scales_the_hold(self) -> None:
        """Weight 0.5: contribution 0.5 * 7.3027 = 3.6513 -> exactly 50%."""
        half = self._motion(
            weight=0.5, effective_weight=0.5 * 0.75 / 0.95, prob_given_false=0.2
        )

        assert sigmoid_probability(
            {"m": half}, prior=self.PRIOR, threshold=0.5
        ) == pytest.approx(0.5, abs=1e-6)


class TestAwayPriorEvidence:
    """What the 1% away prior does to evidence (#584), hand-computed.

    bias = logit(0.01) = -4.5951. Motion's hold (threshold 0.5) is
    2 * 4.5951 = 9.1902, so one active motion sensor still reads 99% (an
    intruder or house-sitter stays visible). A TV left playing: p_t 0.65,
    p_f 0.02, gain 0.9692, signal 0.65 * 2 = 1.3 -> z = -3.335 -> 3.44%; at
    a normal 30% prior the same TV alone reads 60.17%.
    """

    @staticmethod
    def _tv() -> Mock:
        gain = (0.65 - 0.02) / 0.65
        return _create_mock_entity(
            evidence=True,
            prob_given_true=0.65,
            prob_given_false=0.02,
            weight=1.0,
            effective_weight=gain,
            input_type=InputType.MEDIA,
        )

    def test_motion_still_reads_occupied(self) -> None:
        motion = _create_mock_entity(
            evidence=True, prob_given_true=0.95, prob_given_false=0.005
        )
        assert sigmoid_probability(
            {"m": motion}, prior=0.01, threshold=0.5
        ) == pytest.approx(0.99, abs=1e-4)

    def test_a_playing_tv_no_longer_holds_the_room(self) -> None:
        assert sigmoid_probability(
            {"tv": self._tv()}, prior=0.01, threshold=0.5
        ) == pytest.approx(0.03439, abs=1e-4)
        assert sigmoid_probability(
            {"tv": self._tv()}, prior=0.3, threshold=0.5
        ) == pytest.approx(0.6017, abs=1e-4)


class TestFadingHold:
    """A fading motion sensor releases its area after one half-life.

    Live report (2026.10.2): a 41.8%-prior bedroom (threshold 50%) took
    ~48 min to clear after one motion pulse. Hand-computed:
    ``bias = logit(0.418) = -0.33099``; motion's fixed 2.85 beats the floor
    (1.4296) and the hold (2 * 0.33099 = 0.66198), so it faded from 2.85
    and crossed 50% only at f = 0.33099 / 2.85 = 0.1161, i.e. 3.11
    half-lives (32 min awake, 62 min asleep). Fading from the hold instead
    crosses at f = 0.5: one half-life, whatever the prior.
    """

    PRIOR = 0.418

    @staticmethod
    def _motion(**overrides: Any) -> Mock:
        params: dict[str, Any] = {
            "evidence": True,
            "prob_given_true": 0.95,
            "prob_given_false": 0.005,
            "weight": 1.0,
            "input_type": InputType.MOTION,
        }
        return _create_mock_entity(**(params | overrides))

    def _fading(self, factor: float, prior: float | None = None) -> float:
        motion = self._motion(evidence=False, is_decaying=True, decay_factor=factor)
        return sigmoid_probability(
            {"m": motion}, prior=prior or self.PRIOR, threshold=0.5
        )

    def test_active_is_unchanged(self) -> None:
        """sigmoid(-0.33099 + 2.85) = 92.55%, as before."""
        assert sigmoid_probability(
            {"m": self._motion()}, prior=self.PRIOR, threshold=0.5
        ) == pytest.approx(0.92546, abs=1e-4)

    def test_still_counts_in_full_during_the_motion_timeout(self) -> None:
        """Decay pending (factor 1.0, the PIR timeout): still 92.55%."""
        assert self._fading(1.0) == pytest.approx(0.92546, abs=1e-4)

    def test_releases_at_one_half_life(self) -> None:
        """At f = 0.5 exactly 50%; at f = 0.45 49.17% (was 74.91% at f = 0.5)."""
        assert self._fading(0.5) == pytest.approx(0.5, abs=1e-6)
        assert self._fading(0.45) == pytest.approx(0.49173, abs=1e-4)

    def test_a_30_percent_room_no_longer_holds_175_half_lives(self) -> None:
        """30% prior: hold 1.6946, f = 0.5 -> exactly 50% (was 64.05%)."""
        assert self._fading(0.5, prior=0.3) == pytest.approx(0.5, abs=1e-6)

    def test_without_a_threshold_fading_is_unchanged(self) -> None:
        """No threshold, no hold: fades from 2.85 as before (74.91% at f=0.5)."""
        motion = self._motion(evidence=False, is_decaying=True, decay_factor=0.5)
        assert sigmoid_probability({"m": motion}, prior=self.PRIOR) == pytest.approx(
            0.74914, abs=1e-4
        )


class TestOneDeviceCountsOnce:
    """Channels of one physical device count once, at their strongest.

    Live report (2026.10.2): a study with a combined PIR and mmWave sensor
    (one device, a motion and an occupancy entity) stayed occupied two
    half-lives after a few seconds of motion. Hand-computed with the
    ``TestFadingHold`` room (prior 41.8%, threshold 50%, hold 0.66198): two
    fading channels summed give ``z = -0.33099 + 2 * 0.66198 * 0.5 =
    0.33099``, 58.20% at one half-life; counted once, exactly 50%.
    """

    PRIOR = 0.418

    @staticmethod
    def _channel(device_id: str | None, **overrides: Any) -> Mock:
        params: dict[str, Any] = {
            "evidence": True,
            "prob_given_true": 0.95,
            "prob_given_false": 0.005,
            "weight": 1.0,
            "input_type": InputType.MOTION,
        }
        entity = _create_mock_entity(**(params | overrides))
        entity.device_id = device_id
        return entity

    def _fading_pair(
        self, first_device: str | None, second_device: str | None
    ) -> float:
        fading = {"evidence": False, "is_decaying": True, "decay_factor": 0.5}
        return sigmoid_probability(
            {
                "movement": self._channel(first_device, **fading),
                "occupancy": self._channel(second_device, **fading),
            },
            prior=self.PRIOR,
            threshold=0.5,
        )

    def test_same_device_releases_at_one_half_life(self) -> None:
        """Two fading channels of one device: exactly 50% at f = 0.5."""
        assert self._fading_pair("sensor_1", "sensor_1") == pytest.approx(0.5, abs=1e-6)

    def test_different_devices_still_add_up(self) -> None:
        """Two devices are two observations: 58.20% at f = 0.5, as before."""
        assert self._fading_pair("sensor_1", "sensor_2") == pytest.approx(
            0.58200, abs=1e-4
        )

    def test_channels_without_a_device_still_add_up(self) -> None:
        """No device to group by: summed as before."""
        assert self._fading_pair(None, None) == pytest.approx(0.58200, abs=1e-4)

    def test_same_device_active_counts_one_channel(self) -> None:
        """Both channels on: sigmoid(-0.33099 + 2.85) = 92.55%, one sensor's worth."""
        probability = sigmoid_probability(
            {
                "movement": self._channel("sensor_1"),
                "occupancy": self._channel("sensor_1"),
            },
            prior=self.PRIOR,
            threshold=0.5,
        )
        assert probability == pytest.approx(0.92546, abs=1e-4)

    def test_the_strongest_channel_wins(self) -> None:
        """One channel on, the other fading: the active one sets the contribution."""
        probability = sigmoid_probability(
            {
                "movement": self._channel("sensor_1"),
                "occupancy": self._channel(
                    "sensor_1", evidence=False, is_decaying=True, decay_factor=0.5
                ),
            },
            prior=self.PRIOR,
            threshold=0.5,
        )
        assert probability == pytest.approx(0.92546, abs=1e-4)

    def test_other_types_on_the_device_are_not_grouped(self) -> None:
        """A door on the same device is separate evidence and still adds up."""
        door = self._channel("sensor_1", input_type=InputType.DOOR, prob_given_true=0.2)
        alone = sigmoid_probability(
            {"movement": self._channel("sensor_1")}, prior=self.PRIOR, threshold=0.5
        )
        with_door = sigmoid_probability(
            {"movement": self._channel("sensor_1"), "door": door},
            prior=self.PRIOR,
            threshold=0.5,
        )
        assert with_door > alone


class TestTrackerPresenceSleepFloor:
    """An active sleep sensor keeps its floor on the room tracker's path (#743)."""

    PRIOR = 0.5

    @staticmethod
    def _sleep(**overrides: Any) -> Mock:
        params: dict[str, Any] = {
            "evidence": True,
            "prob_given_true": 0.95,
            "prob_given_false": 0.005,
            "weight": 1.0,
            "input_type": InputType.SLEEP,
        }
        return _create_mock_entity(**(params | overrides))

    def test_a_low_tracker_does_not_drown_a_sleeper(self) -> None:
        alone = sigmoid_probability(
            {"s": self._sleep()}, prior=self.PRIOR, threshold=0.5
        )
        result = tracker_presence_probability(
            {"s": self._sleep()}, 0.01, [], prior=self.PRIOR, threshold=0.5
        )
        assert alone >= 0.75
        assert result == pytest.approx(alone)

    def test_a_high_tracker_still_adds_the_sleeper(self) -> None:
        sleep = self._sleep()
        expected = sigmoid(
            logit(0.9)
            + _evidence_logit_of({"s": sleep}, self.PRIOR)
            - logit(self.PRIOR)
        )
        result = tracker_presence_probability(
            {"s": sleep}, 0.9, [], prior=self.PRIOR, threshold=0.5
        )
        assert result == pytest.approx(clamp_probability(expected))

    def test_a_hand_worked_case(self) -> None:
        # An idle sensor adds nothing to the weighted sum beyond the prior's
        # own bias, so the other sensors read exactly the prior and the
        # tracker stands alone, whatever the prior. Worked by hand, with a
        # tracker at 0.9 and a prior of 0.2:
        #   z = logit(0.9) + (logit(0.2) + 0) - logit(0.2) = logit(0.9)
        #   probability = 0.9
        # A wrong sign or a missing prior term would move it off 0.9.
        result = tracker_presence_probability(
            {"s": self._sleep(evidence=False)},
            0.9,
            [],
            prior=0.2,
            threshold=0.5,
        )
        assert result == pytest.approx(0.9)

    def test_an_idle_sleep_sensor_sets_no_floor(self) -> None:
        result = tracker_presence_probability(
            {"s": self._sleep(evidence=False)}, 0.01, [], prior=self.PRIOR
        )
        assert result < 0.05

    def _fading(self, prior: float, **kwargs: Any) -> float:
        fading = self._sleep(evidence=False, is_decaying=True, decay_factor=0.65)
        return tracker_presence_probability(
            {"s": fading}, 0.02, [], prior=prior, threshold=0.8, **kwargs
        )

    def test_a_fade_that_counts_adds_to_the_tracker(self) -> None:
        # hold = 2 * (logit(0.8) - logit(0.58)) = 2.127; faded: 1.383
        #   z = logit(0.02) + 1.383 = -2.509 -> 7.5%
        assert self._fading(0.58) == pytest.approx(0.0752, abs=1e-3)

    @pytest.mark.parametrize("prior", [0.58, 0.02])
    def test_a_fade_that_does_not_count_leaves_the_tracker_alone(
        self, prior: float
    ) -> None:
        """#1135: at the away prior the same fade read 90%."""
        assert self._fading(0.02) > 0.5
        assert self._fading(prior, count_fading_sleep=False) == pytest.approx(0.02)

    def test_an_active_sleep_sensor_counts_either_way(self) -> None:
        results = {
            tracker_presence_probability(
                {"s": self._sleep()},
                0.02,
                [],
                prior=self.PRIOR,
                threshold=0.8,
                count_fading_sleep=counts,
            )
            for counts in (True, False)
        }
        assert len(results) == 1
        assert results.pop() >= 0.8


def _evidence_logit_of(entities: dict[str, Mock], prior: float) -> float:
    from custom_components.area_occupancy.utils import evidence_logit  # noqa: PLC0415

    return evidence_logit(entities, prior, None, 0.5)
