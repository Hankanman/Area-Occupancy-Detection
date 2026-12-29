"""Tests for learned sensor fusion (#501)."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from custom_components.area_occupancy.const import (
    FUSION_GATE_MIN_SECONDS,
    FUSION_MIN_SAMPLES,
    FUSION_SHRINK_SAMPLES,
    MAX_WEIGHT,
)
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity import entity_signature
from custom_components.area_occupancy.data.entity_type import (
    ENVIRONMENTAL_INPUT_TYPES,
    PRESENCE_INPUT_TYPES,
    InputType,
)
from custom_components.area_occupancy.flow.preview import PreviewEntity
from custom_components.area_occupancy.learning.fusion import (
    CalibrationTally,
    FusionLearner,
    FusionState,
    FusionTick,
    blend_weight,
)
from custom_components.area_occupancy.panel.page import area_detail
from custom_components.area_occupancy.utils import (
    clamp_probability,
    evidence_logit,
    fusion_logit,
    logit,
    sigmoid,
    sigmoid_probability,
)
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

T0 = datetime(2026, 9, 26, 12, 0, 0, tzinfo=UTC)


def _tick(
    seconds: float, features: dict[str, float], fixed: float, truth: bool = False
) -> FusionTick:
    return FusionTick(
        timestamp=T0 + timedelta(seconds=seconds),
        fixed_logit=fixed,
        features=features,
        truth=truth,
    )


class TestGradientStep:
    """Hand-computed logistic gradient expectations."""

    def test_single_occupied_tick_raises_weight(self) -> None:
        """Hand-computed: one y=1 tick moves w from 0.5 to ~0.545063.

        fixed = logit(0.3) = -0.847298; x = 1.9; w0 = default = 0.5
        z = -0.847298 + 0.5*1.9 = 0.102702 -> p = sigmoid(z) = 0.525653
        grad = (p - 1)*x + l2*(w0 - d) = -0.901259 + 0
        w1 = 0.5 - 0.05*grad = 0.545063
        """
        learner = FusionLearner()
        ticks = [_tick(0, {"binary_sensor.door": 1.9}, logit(0.3), truth=True)]

        consumed = learner.update(ticks, {"binary_sensor.door": 0.5})

        assert consumed == 1
        assert learner.state.samples == 1
        assert learner.state.weights["binary_sensor.door"] == pytest.approx(
            0.545063, abs=1e-5
        )

    def test_single_empty_tick_lowers_weight(self) -> None:
        """Hand-computed: one y=0 tick moves w from 0.5 to ~0.450063.

        Same setup, y = 0: grad = p*x = 0.998741; w1 = 0.450063.
        """
        learner = FusionLearner()
        ticks = [_tick(0, {"binary_sensor.door": 1.9}, logit(0.3))]

        learner.update(ticks, {"binary_sensor.door": 0.5})

        assert learner.state.weights["binary_sensor.door"] == pytest.approx(
            0.450063, abs=1e-5
        )

    def test_the_rest_of_the_logit_is_the_offset(self) -> None:
        """Motion already explaining the occupancy leaves little to learn.

        The same occupied tick with the rest of the live logit at +4 (motion
        active): z = 4 + 0.95 = 4.95, p = 0.992965, grad = -0.013366,
        w1 = 0.500668. Fitted against the prior alone (the shadow learner's
        bug) it would have climbed to 0.545063 as above.
        """
        learner = FusionLearner()

        learner.update([_tick(0, {"s.a": 1.9}, 4.0, truth=True)], {"s.a": 0.5})

        assert learner.state.weights["s.a"] == pytest.approx(0.500668, abs=1e-5)

    def test_weight_clamped_to_bounds(self) -> None:
        """Weights never go negative or above MAX_WEIGHT.

        Lower bound: an empty tick with a huge feature drives the
        gradient far below zero. Upper bound: an occupied tick predicted
        near-certainly EMPTY (w starts at 0, very negative offset) with a
        huge feature gives grad ~ (p-1)*100 ~ -95 -> unclamped step
        w = 0 + 0.05*95 = 4.75, clamped to MAX_WEIGHT.
        """
        learner = FusionLearner(FusionState(weights={"s.a": 0.01, "s.b": 0.0}))
        empty_tick = [_tick(0, {"s.a": 100.0}, logit(0.9))]
        # A second later: the learner skips ticks it has already trained on.
        occupied_tick = [_tick(1, {"s.b": 100.0}, logit(0.05), truth=True)]

        learner.update(empty_tick, {"s.a": 0.01})
        learner.update(occupied_tick, {"s.b": 0.0})

        assert learner.state.weights["s.a"] == 0.0
        assert learner.state.weights["s.b"] == MAX_WEIGHT

    def test_cold_start_identity(self) -> None:
        """With no ticks consumed, nothing is learned."""
        learner = FusionLearner()
        consumed = learner.update([], {"s.a": 0.5})
        assert consumed == 0
        assert learner.state.weights == {}
        assert learner.state.samples == 0
        assert learner.weight("s.a", 0.5) == 0.5

    def test_absent_entities_are_not_touched(self) -> None:
        """An entity with zero evidence (absent from features) keeps its weight."""
        learner = FusionLearner(FusionState(weights={"s.absent": 0.7}))
        learner.update([_tick(0, {"s.present": 1.0}, 0.0)], {"s.present": 0.4})
        assert learner.state.weights["s.absent"] == 0.7

    def test_l2_pulls_toward_default(self) -> None:
        """A weight far above default drifts down when the error is tiny."""
        learner = FusionLearner(FusionState(weights={"s.a": 0.9}))
        before = learner.state.weights["s.a"]
        ticks = [_tick(0, {"s.a": 10.0}, logit(0.5), truth=True)]
        learner.update(ticks, {"s.a": 0.2})
        assert learner.state.weights["s.a"] < before


class TestBlend:
    """Shrinking the learned weight towards the configured one."""

    def test_no_samples_is_the_configured_weight(self) -> None:
        assert blend_weight(0.4, 0.9, 0) == 0.4

    def test_a_day_of_evidence_is_the_midpoint(self) -> None:
        assert blend_weight(0.4, 0.9, FUSION_SHRINK_SAMPLES) == pytest.approx(0.65)

    def test_many_samples_approach_the_learned_weight(self) -> None:
        """Ninety-nine days of ticks: 0.4 + 0.99 * 0.5 = 0.895."""
        assert blend_weight(0.4, 0.9, 99 * FUSION_SHRINK_SAMPLES) == pytest.approx(
            0.895
        )

    def test_learner_weight_uses_the_sensor_samples(self) -> None:
        learner = FusionLearner(
            FusionState(
                weights={"s.a": 0.9}, entity_samples={"s.a": FUSION_SHRINK_SAMPLES}
            )
        )
        assert learner.weight("s.a", 0.4) == pytest.approx(0.65)
        assert learner.weight("s.unknown", 0.4) == 0.4


class TestTrainedThrough:
    """Each tick is trained on once, however many windows offer it."""

    def test_overlapping_windows_train_each_tick_once(self) -> None:
        learner = FusionLearner()
        ticks = [
            _tick(0, {"s.a": 1.9}, logit(0.3)),
            _tick(60, {"s.a": 1.9}, logit(0.3)),
        ]

        assert learner.update(ticks, {"s.a": 0.5}) == 2
        weight = learner.state.weights["s.a"]
        assert learner.update(ticks, {"s.a": 0.5}) == 0

        assert learner.state.weights["s.a"] == weight
        assert learner.state.samples == 2
        assert learner.state.trained_through == T0 + timedelta(seconds=60)

    def test_only_newer_ticks_are_consumed(self) -> None:
        learner = FusionLearner()
        learner.update([_tick(0, {"s.a": 1.0}, 0.0)], {"s.a": 0.5})

        consumed = learner.update(
            [_tick(0, {"s.a": 1.0}, 0.0), _tick(30, {"s.a": 1.0}, 0.0)],
            {"s.a": 0.5},
        )

        assert consumed == 1
        assert learner.state.samples == 2


def _tally(p: float, *, on: bool, truth: bool, seconds: float) -> CalibrationTally:
    tally = CalibrationTally()
    tally.add(p, on=on, truth=truth, seconds=seconds)
    return tally


def _gated(
    configured: CalibrationTally, learned: CalibrationTally, **state: object
) -> FusionLearner:
    return FusionLearner(
        FusionState(
            score_days={"2026-09-26": {"configured": configured, "learned": learned}},
            **state,  # type: ignore[arg-type]
        )
    )


WEEK = FUSION_GATE_MIN_SECONDS


class TestGate:
    """Learned weights apply only while they score no worse."""

    def test_opens_when_learned_does_better(self) -> None:
        """The learned weights agree more and calibrate better.

        Configured: p 0.5, decided empty, truth occupied (agreement 0,
        ECE 0.5). Learned: p 0.9, decided occupied (agreement 1, ECE 0.1).
        """
        learner = _gated(
            _tally(0.5, on=False, truth=True, seconds=WEEK),
            _tally(0.9, on=True, truth=True, seconds=WEEK),
        )
        assert learner.gate(T0) == {"open": True, "reason": "no_worse", "seconds": WEEK}

    def test_waits_for_a_week_of_scores(self) -> None:
        learner = _gated(
            _tally(0.5, on=False, truth=True, seconds=WEEK - 10),
            _tally(0.9, on=True, truth=True, seconds=WEEK - 10),
        )
        assert learner.gate(T0)["open"] is False
        assert learner.gate(T0)["reason"] == "collecting"

    def test_stays_shut_on_worse_agreement(self) -> None:
        learner = _gated(
            _tally(0.9, on=True, truth=True, seconds=WEEK),
            _tally(0.5, on=False, truth=True, seconds=WEEK),
        )
        assert learner.gate(T0)["reason"] == "worse_agreement"
        assert learner.gate(T0)["open"] is False

    def test_stays_shut_on_worse_calibration(self) -> None:
        """Both agree throughout; learned ECE 0.3 vs configured 0.1."""
        learner = _gated(
            _tally(0.9, on=True, truth=True, seconds=WEEK),
            _tally(0.7, on=True, truth=True, seconds=WEEK),
        )
        assert learner.gate(T0)["reason"] == "worse_calibration"

    def test_tolerates_a_hair_worse_calibration(self) -> None:
        """Learned ECE 0.105 vs configured 0.1 is inside the 0.01 tolerance."""
        learner = _gated(
            _tally(0.9, on=True, truth=True, seconds=WEEK),
            _tally(0.895, on=True, truth=True, seconds=WEEK),
        )
        assert learner.gate(T0)["open"] is True

    def test_an_empty_learner_is_shut(self) -> None:
        assert FusionLearner().gate(T0)["open"] is False


class TestGateCalendar:
    """Old scores don't keep the gate open."""

    def test_scores_from_weeks_ago_expire(self) -> None:
        """A week of good scores, then a month without any: shut again."""
        learner = _gated(
            _tally(0.5, on=False, truth=True, seconds=WEEK),
            _tally(0.9, on=True, truth=True, seconds=WEEK),
        )
        assert learner.gate(T0 + timedelta(days=13))["open"] is True
        assert learner.gate(T0 + timedelta(days=14))["reason"] == "collecting"
        assert learner.gate(T0 + timedelta(days=30))["open"] is False

    def test_future_dated_scores_do_not_count(self) -> None:
        """A clock set back: scores dated after today are ignored."""
        learner = _gated(
            _tally(0.5, on=False, truth=True, seconds=WEEK),
            _tally(0.9, on=True, truth=True, seconds=WEEK),
        )
        assert learner.gate(T0 - timedelta(days=1))["reason"] == "collecting"

    async def test_a_new_day_rechecks_the_gates(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A gate that shut at midnight stops its weights before the next tick."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity_id, entity = _learnable(area)
        learner = coordinator.fusion.ensure_learner(area_name)
        learner.state.weights = {entity_id: 0.9}
        _open_gate(learner)
        now = dt_util.utcnow()
        coordinator.fusion.refresh_gates(now)
        assert entity.learned_fusion is not None

        coordinator.fusion.refresh_gates(now + timedelta(days=15))
        assert entity.learned_fusion is None


def _typed(input_type: InputType) -> object:
    """A stand-in entity: fusion_logit only reads its input type."""

    class _Type:
        pass

    class _Entity:
        pass

    entity = _Entity()
    entity.type = _Type()  # type: ignore[attr-defined]
    entity.type.input_type = input_type  # type: ignore[attr-defined]
    return entity


class TestUncappedLogit:
    """The offset comes from the logit before any clamp (review of #751)."""

    async def test_evidence_logit_is_the_probability_before_the_clamp(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area = coordinator.get_area(coordinator.get_area_names()[0])
        entities = area.entities.entities
        z = evidence_logit(entities, 0.3, {}, area.config.threshold)
        assert sigmoid_probability(
            entities, 0.3, {}, area.config.threshold
        ) == clamp_probability(sigmoid(z))
        assert evidence_logit({}, 0.3) == pytest.approx(logit(0.3))

    async def test_fusion_logit_adds_damped_environmental_evidence(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Presence logit + 0.2 x environmental logit, nothing clamped."""
        area = coordinator.get_area(coordinator.get_area_names()[0])
        entities = area.entities.entities
        presence = {
            k: e
            for k, e in entities.items()
            if e.type.input_type in PRESENCE_INPUT_TYPES
        }
        environmental = {
            k: e
            for k, e in entities.items()
            if e.type.input_type in ENVIRONMENTAL_INPUT_TYPES
        }
        expected = (
            evidence_logit(presence, 0.3, {}, 0.5) if presence else logit(0.15)
        ) + (0.2 * evidence_logit(environmental, 0.5, {}) if environmental else 0.0)
        assert fusion_logit(entities, 0.3, {}, 0.5) == pytest.approx(expected)

    def test_environmental_confidence_keeps_its_clamp(self) -> None:
        """Presence logit -2, environmental logit 10.

        Live: env confidence clamps to 0.99, so the sum is
        -2 + 0.2 * logit(0.99) = -2 + 0.919 = -1.081 (p 0.253), not
        -2 + 0.2 * 10 = 0 (p 0.5).
        """
        with patch(
            "custom_components.area_occupancy.utils.evidence_logit",
            side_effect=lambda entities, prior=0.5, *a, **k: (
                -2.0 if "p" in entities else 10.0
            ),
        ):
            presence = _typed(InputType.DOOR)
            environmental = _typed(InputType.CO2)
            z = fusion_logit({"p": presence, "e": environmental}, 0.3)
        assert z == pytest.approx(-2.0 + 0.2 * logit(0.99))
        assert sigmoid(z) == pytest.approx(0.2533, abs=1e-4)

    async def test_a_saturated_tick_keeps_its_true_offset(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Every sensor active on a high prior pins the probability at 0.99.

        The logit that put it there is far past logit(0.99) = 4.595, and the
        offset plus the learnable terms still sums to it.
        """
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity_class = type(next(iter(area.entities.entities.values())))
        with (
            patch.object(type(area), "area_prior", return_value=0.9),
            patch.object(
                entity_class, "evidence", new_callable=PropertyMock, return_value=True
            ),
        ):
            await coordinator.async_refresh()
            tick = coordinator.fusion.ticks_for(area_name)[-1]
            probability = area.probability()
            learnable = sum(
                area.entities.entities[e].effective_weight * x
                for e, x in tick.features.items()
            )
            live = fusion_logit(
                area.entities.entities,
                0.9,
                coordinator.get_cached_correlations(area_name),
                area.config.threshold,
            )
        assert probability == pytest.approx(0.99)
        assert live > logit(0.99)
        assert tick.fixed_logit + learnable == pytest.approx(live)


class TestGateOnTheDecayTimer:
    """With decay off everywhere, the timer ticks without update()."""

    async def test_the_timer_path_rechecks_the_gates(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity_id, entity = _learnable(area)
        learner = coordinator.fusion.ensure_learner(area_name)
        learner.state.weights = {entity_id: 0.9}
        _open_gate(learner)
        coordinator.fusion.refresh_gates(dt_util.utcnow())
        assert entity.learned_fusion is not None
        for each in coordinator.areas.values():
            each.config.decay.enabled = False
        coordinator.door_holds.holds.clear()
        later = dt_util.utcnow() + timedelta(days=15)

        with (
            patch.object(coordinator, "async_refresh", new=AsyncMock()) as refresh,
            patch.object(coordinator, "_start_decay_timer"),
            patch(
                "custom_components.area_occupancy.coordinator.dt_util.utcnow",
                return_value=later,
            ),
        ):
            await coordinator._handle_decay_timer(later)  # noqa: SLF001

        assert entity.learned_fusion is None
        refresh.assert_awaited()


class TestSnapshot:
    """Diagnostics shape."""

    def test_below_min_samples_reports_counters_only(self) -> None:
        learner = FusionLearner(
            FusionState(weights={"s.a": 0.4}, samples=FUSION_MIN_SAMPLES - 1)
        )
        block = learner.snapshot({"s.a": 0.5}, T0)
        assert block["engaged"] is False
        assert block["gate"]["reason"] == "collecting"
        assert "shadow_mode" not in block
        assert "weights" not in block

    def test_not_engaged_while_the_room_tracker_is_in_use(self) -> None:
        """The gate can be open and the weights still not used (#1226)."""
        learner = _gated(
            _tally(0.5, on=False, truth=True, seconds=WEEK),
            _tally(0.9, on=True, truth=True, seconds=WEEK),
        )
        assert learner.snapshot({}, T0)["engaged"] is True

        block = learner.snapshot({}, T0, tracked=True)
        assert block["gate"]["open"] is True
        assert block["engaged"] is False
        assert block["room_tracker_in_use"] is True

    def test_reports_configured_learned_and_blended(self) -> None:
        learner = FusionLearner(
            FusionState(
                weights={"s.a": 0.9},
                samples=FUSION_MIN_SAMPLES,
                entity_samples={"s.a": FUSION_SHRINK_SAMPLES},
            )
        )
        block = learner.snapshot({"s.a": 0.4}, T0)
        assert block["weights"]["s.a"] == {
            "configured_weight": 0.4,
            "learned_weight": 0.9,
            "blended_weight": 0.65,
            "samples": FUSION_SHRINK_SAMPLES,
        }


class TestStateSerialization:
    """Storage round-trip."""

    def test_round_trip(self) -> None:
        state = FusionState(
            weights={"s.a": 0.42},
            samples=123,
            entity_samples={"s.a": 7},
            signatures={"s.a": "x"},
            trained_through=T0,
        )
        restored = FusionState.from_dict(state.to_dict())
        assert restored == state

    def test_malformed_falls_back_to_empty(self) -> None:
        state = FusionState.from_dict({"weights": "garbage", "samples": "x"})
        assert state.weights == {}
        assert state.samples == 0


class TestSyncEntities:
    """Removed or re-meant sensors don't keep stale learning."""

    def test_removed_sensor_is_forgotten(self) -> None:
        state = FusionState(
            weights={"door_2": 0.99, "tv": 0.6},
            entity_samples={"door_2": 500, "tv": 800},
        )
        learner = FusionLearner(state)

        dropped = learner.sync_entities({"tv": "media|playing|None"})

        assert dropped == ["door_2"]
        assert state.weights == {"tv": 0.6}
        assert state.entity_samples == {"tv": 800}
        assert state.signatures == {"tv": "media|playing|None"}

    def test_dropping_a_learned_weight_clears_the_gate_scores(self) -> None:
        learner = _gated(
            _tally(0.5, on=False, truth=True, seconds=WEEK),
            _tally(0.9, on=True, truth=True, seconds=WEEK),
            weights={"tv": 0.9, "door": 0.2},
        )
        assert learner.gate(T0)["open"] is True

        learner.sync_entities({"door": "door|open|None"})

        assert learner.state.score_days == {}
        assert learner.gate(T0)["reason"] == "collecting"

    def test_a_new_fingerprint_keeps_the_scores(self) -> None:
        """Adopting a first fingerprint drops nothing, so the scores stay."""
        learner = _gated(
            _tally(0.5, on=False, truth=True, seconds=WEEK),
            _tally(0.9, on=True, truth=True, seconds=WEEK),
            weights={"tv": 0.9},
        )
        learner.sync_entities({"tv": "media|playing|None"})
        assert learner.gate(T0)["open"] is True

    def test_changed_meaning_is_forgotten(self) -> None:
        state = FusionState(
            weights={"tv": 0.9},
            entity_samples={"tv": 800},
            signatures={"tv": "media|paused,playing|None"},
        )

        dropped = FusionLearner(state).sync_entities(
            {"tv": "media|buffering,playing|None"}
        )

        assert dropped == ["tv"]
        assert state.weights == {}

    def test_entity_samples_count_ticks_with_a_feature(self) -> None:
        ticks = [
            _tick(10 * i, {"a": 1.0} if i % 2 else {"a": 1.0, "b": 1.0}, 0.0)
            for i in range(4)
        ]
        learner = FusionLearner()

        learner.update(ticks, {"a": 0.5, "b": 0.5})

        assert learner.state.samples == 4
        assert learner.state.entity_samples == {"a": 4, "b": 2}


def _scored_tick(
    seconds: float, *, x: float = 1.0, fixed_logit: float = -1.0, truth: bool = True
) -> FusionTick:
    return FusionTick(
        timestamp=T0 + timedelta(seconds=seconds),
        fixed_logit=fixed_logit,
        features={"binary_sensor.door": x},
        truth=truth,
    )


def _past_min(
    weight: float = 2.0, samples: int = FUSION_SHRINK_SAMPLES
) -> FusionLearner:
    learner = FusionLearner()
    learner.state.samples = FUSION_MIN_SAMPLES
    learner.state.weights = {"binary_sensor.door": weight}
    learner.state.entity_samples = {"binary_sensor.door": samples}
    return learner


class TestScore:
    """Configured vs learned scoring, out of sample."""

    def test_hand_computed_scores(self) -> None:
        """Learned weight 2, configured 1, a day of samples: blended 1.5.

        fixed_logit = -1, x = 1: configured z = 0 -> p = 0.5; learned
        z = -1 + 1.5 = 0.5 -> p = sigmoid(0.5) = 0.622459. Truth occupied,
        two ticks 10 s apart (the last reuses the gap), so 20 s per model:
        configured ECE 0.5, learned 0.377541. At threshold 0.6 configured
        decides empty (agreement 0), learned occupied (agreement 1).
        """
        learner = _past_min()
        scored = learner.score(
            [_scored_tick(0), _scored_tick(10)], {"binary_sensor.door": 1.0}, 0.6
        )
        assert scored == 2
        calibration = learner.calibration()
        assert calibration["days"] == 1
        configured, learned = calibration["configured"], calibration["learned"]
        assert configured["seconds"] == 20.0
        assert configured["expected_calibration_error"] == pytest.approx(0.5)
        assert learned["expected_calibration_error"] == pytest.approx(0.3775, abs=1e-4)
        assert configured["agreement"] == 0.0
        assert learned["agreement"] == 1.0
        assert configured["false_off_rate"] is None
        assert calibration["daily"] == [
            {"date": "2026-09-26", "configured_ece": 0.5, "learned_ece": 0.3775}
        ]

    def test_unlearned_weights_reproduce_configured(self) -> None:
        learner = _past_min(samples=0)
        learner.score(
            [_scored_tick(0, truth=False), _scored_tick(10, truth=False)],
            {"binary_sensor.door": 1.0},
            0.6,
        )
        calibration = learner.calibration()
        assert calibration["configured"] == calibration["learned"]

    def test_below_min_samples_scores_nothing(self) -> None:
        learner = _past_min()
        learner.state.samples = FUSION_MIN_SAMPLES - 1
        assert learner.score([_scored_tick(0), _scored_tick(10)], {}, 0.6) == 0
        assert learner.calibration() is None

    def test_trained_ticks_are_not_scored(self) -> None:
        learner = _past_min()
        learner.state.trained_through = T0 + timedelta(seconds=10)
        ticks = [_scored_tick(s) for s in (0, 10, 20, 30)]
        assert learner.score(ticks, {}, 0.6) == 2

    def test_gaps_are_capped(self) -> None:
        """A restart gap counts MAX_TICK_GAP_SECONDS (60 s), not hours."""
        learner = _past_min()
        learner.score(
            [_scored_tick(0), _scored_tick(7200), _scored_tick(7210)], {}, 0.6
        )
        assert learner.calibration()["configured"]["seconds"] == 80.0

    def test_days_pool_exactly_and_prune(self) -> None:
        """Pooled figures are sums across days; 45 days kept, 30 pooled."""
        learner = _past_min()
        for day in range(50):
            start = day * 86400
            truth = day % 2 == 0
            learner.score(
                [
                    _scored_tick(start, truth=truth),
                    _scored_tick(start + 10, truth=truth),
                ],
                {"binary_sensor.door": 1.0},
                0.6,
            )
        assert len(learner.state.score_days) == 45
        calibration = learner.calibration()
        assert calibration["days"] == 30
        assert calibration["configured"]["expected_calibration_error"] == 0.0
        assert calibration["configured"]["seconds"] == 600.0
        assert {row["configured_ece"] for row in calibration["daily"]} == {0.5}

    def test_scores_round_trip(self) -> None:
        learner = _past_min()
        learner.score([_scored_tick(0), _scored_tick(10)], {}, 0.6)
        restored = FusionLearner(FusionState.from_dict(learner.state.to_dict()))
        assert restored.calibration() == learner.calibration()

    def test_malformed_scores_fall_back_to_empty(self) -> None:
        data = _past_min().state.to_dict()
        data["score_days"] = {"2026-09-26": {"configured": {"bin_weight": [1.0]}}}
        assert FusionState.from_dict(data) == FusionState()


def _open_gate(learner: FusionLearner) -> None:
    """A week of better learned scores, dated today (the gate reads the clock)."""
    learner.state.score_days = {
        dt_util.now().date().isoformat(): {
            "configured": _tally(0.5, on=False, truth=True, seconds=WEEK),
            "learned": _tally(0.9, on=True, truth=True, seconds=WEEK),
        }
    }


def _learnable(area) -> tuple[str, object]:
    for entity_id, entity in area.entities.entities.items():
        if entity.type.input_type not in (InputType.MOTION, InputType.SLEEP):
            return entity_id, entity
    pytest.skip("the fixture area has no learnable sensor")


class TestCoordinatorWiring:
    """Ticks, the gate and the live weights."""

    async def test_update_records_fusion_ticks(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        await coordinator.async_refresh()
        ticks = coordinator.fusion.ticks_for(area_name)
        assert ticks, "update() should record a fusion tick per area"
        area = coordinator.get_area(area_name)
        for entity_id in ticks[-1].features:
            input_type = area.entities.entities[entity_id].type.input_type
            assert input_type not in (InputType.MOTION, InputType.SLEEP)

    async def test_fixed_logit_plus_learnable_is_the_live_logit(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        await coordinator.async_refresh()
        tick = coordinator.fusion.ticks_for(area_name)[-1]
        area = coordinator.get_area(area_name)
        learnable = sum(
            area.entities.entities[e].effective_weight * x
            for e, x in tick.features.items()
        )
        assert tick.fixed_logit + learnable == pytest.approx(
            fusion_logit(
                area.entities.entities,
                area.area_prior(),
                coordinator.get_cached_correlations(area_name),
                area.config.threshold,
            )
        )

    async def test_closed_gate_leaves_the_configured_weights(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """Cold start and a shut gate: exactly today's weights."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity_id, entity = _learnable(area)
        learner = coordinator.fusion.ensure_learner(area_name)
        learner.state.weights = {entity_id: MAX_WEIGHT}
        learner.state.entity_samples = {entity_id: 10**6}

        assert coordinator.fusion.apply(area_name) is False
        assert entity.learned_fusion is None
        assert entity.effective_weight == entity.configured_weight

    async def test_open_gate_blends_the_learned_weights(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity_id, entity = _learnable(area)
        motion = [
            e
            for e in area.entities.entities.values()
            if e.type.input_type == InputType.MOTION
        ]
        learner = coordinator.fusion.ensure_learner(area_name)
        learner.state.weights = {entity_id: 0.9, **{m.entity_id: 0.0 for m in motion}}
        learner.state.entity_samples = {entity_id: FUSION_SHRINK_SAMPLES}
        _open_gate(learner)

        assert coordinator.fusion.apply(area_name) is True
        assert entity.learned_fusion == (0.9, FUSION_SHRINK_SAMPLES)
        assert entity.effective_weight == pytest.approx(
            (entity.configured_weight + 0.9) / 2
        )
        # Motion is the label: never learned, whatever the state holds.
        for m in motion:
            assert m.learned_fusion is None

        # The gate shutting again restores the configured weights.
        learner.state.score_days = {}
        assert coordinator.fusion.apply(area_name) is False
        assert entity.learned_fusion is None

    async def test_the_configured_weights_apply_while_the_room_tracker_does(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """The next tick swaps them as a tracker starts or stops (#1226)."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity_id, entity = _learnable(area)
        learner = coordinator.fusion.ensure_learner(area_name)
        learner.state.weights = {entity_id: 0.9}
        learner.state.entity_samples = {entity_id: FUSION_SHRINK_SAMPLES}
        _open_gate(learner)
        now = dt_util.utcnow()
        fusion = coordinator.fusion
        assert fusion.refresh_gates(now) is True
        assert entity.learned_fusion is not None

        with patch.object(type(area), "room_tracker", return_value=object()):
            # The same day, so only the tracker starting can have done it.
            assert fusion.refresh_gates(now) is True
            assert entity.learned_fusion is None
            assert entity.effective_weight == entity.configured_weight
            assert fusion.refresh_gates(now) is False
            assert fusion.apply(area_name) is False

        # What it learned is kept, and used once the tracker isn't.
        assert learner.state.weights == {entity_id: 0.9}
        assert fusion.refresh_gates(now) is True
        assert entity.learned_fusion == (0.9, FUSION_SHRINK_SAMPLES)

    async def test_a_changed_sensor_loses_its_weight_before_it_applies(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A weight restored or learned under other active states never applies."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity_id, entity = _learnable(area)
        learner = coordinator.fusion.ensure_learner(area_name)
        learner.state.weights = {entity_id: 0.9}
        learner.state.entity_samples = {entity_id: FUSION_SHRINK_SAMPLES}
        learner.state.signatures = {entity_id: "meant|something|else"}
        _open_gate(learner)

        # The weight goes, and with it the scores that vouched for it.
        assert coordinator.fusion.apply(area_name) is False
        assert entity.learned_fusion is None
        assert entity_id not in learner.state.weights
        assert learner.state.score_days == {}

    async def test_apply_records_the_fingerprints(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        """A sensor first learned this hour has its fingerprint stored at once."""
        area_name = coordinator.get_area_names()[0]
        area = coordinator.get_area(area_name)
        entity_id, entity = _learnable(area)
        learner = coordinator.fusion.ensure_learner(area_name)
        learner.state.weights = {entity_id: 0.9}

        coordinator.fusion.apply(area_name)

        assert learner.state.signatures == {entity_id: entity_signature(entity)}

    async def test_preview_blends_the_candidate_weight(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area = coordinator.get_area(coordinator.get_area_names()[0])
        _, entity = _learnable(area)
        entity.learned_fusion = (0.9, FUSION_SHRINK_SAMPLES)
        proxy = PreviewEntity(
            entity, 0.4, entity.prob_given_true, entity.prob_given_false
        )
        assert proxy.effective_weight == pytest.approx(
            (0.4 * proxy.information_gain + 0.9) / 2
        )

    async def test_panel_shows_the_learned_weight_on_the_config_scale(
        self, hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area = coordinator.get_area(coordinator.get_area_names()[0])
        entity_id, entity = _learnable(area)
        sensors = {s["entity_id"]: s for s in area_detail(hass, area)["sensors"]}
        assert sensors[entity_id]["learned_weight"] is None

        if entity.configured_weight <= 0:
            pytest.skip("the fixture sensor carries no information")
        entity.learned_fusion = (MAX_WEIGHT, 10**9)
        sensors = {s["entity_id"]: s for s in area_detail(hass, area)["sensors"]}
        expected = entity.weight * entity.effective_weight / entity.configured_weight
        assert sensors[entity_id]["learned_weight"] == pytest.approx(expected, abs=1e-3)

    async def test_save_and_reload_round_trip(
        self, coordinator: AreaOccupancyCoordinator
    ) -> None:
        area_name = coordinator.get_area_names()[0]
        learner = coordinator.fusion.ensure_learner(area_name)
        learner.state.weights["binary_sensor.test"] = 0.33
        learner.state.samples = 42

        await coordinator.fusion.async_save()
        stored = await coordinator.fusion._store.async_load()  # noqa: SLF001
        key = coordinator.get_area(area_name).statistics_key
        restored = FusionState.from_dict(stored[key])
        assert restored.weights == {"binary_sensor.test": 0.33}
        assert restored.samples == 42
