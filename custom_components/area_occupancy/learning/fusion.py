"""Learned sensor fusion (#501).

The evidence combination in ``utils.sigmoid_probability`` is, structurally,
a logistic model:

    p = sigmoid(logit(prior) + Σ_i effective_weight_i · x_i)

where ``x_i = evidence_i · correlation_i · prob_given_true_i ·
strength_multiplier_i``: every factor but the weight is already learned or
derived per home. This module learns the weights per sensor, by online
logistic-regression steps against the ground-truth label (the one the
accuracy metrics score against), batched once per analysis cycle over the
ticks ``area_fusion`` keeps.

Each sensor's weight is fitted on the rest of the live logit as a fixed
offset (prior, motion, sleep, every other sensor), so it learns only what
the sensor adds to everything else. The logit is the uncapped one
(``utils.fusion_logit``): presence plus environmental evidence at its
damping, before the 0.01/0.99 clamp. The activity boost and the
closed-door hold, applied after, are left out of the model. Fitting against the prior alone, as the
shadow learner did, asked each sensor to explain occupancy by itself, which
pushed most weights to their limits.

How a learned weight reaches the live model:

* **Shrinkage.** A sensor's weight is its configured weight (configured ×
  information gain) moved towards the learned one by its own sample count:
  ``d + n/(n + FUSION_SHRINK_SAMPLES) · (w − d)``. With no samples it is
  exactly today's weight.
* **The gate.** Each hour, before training, the new ticks are scored twice
  out of sample: once with the configured weights and once with the
  shrunk learned ones. An area uses its learned weights only while its
  latest ``FUSION_GATE_DAYS`` of scores say they do no worse
  (:meth:`FusionLearner.gate`). It closes again by itself if they stop
  helping, for instance when a sensor's meaning drifts.
* **No negative weights.** The live evidence is one-sided
  (``combined_probability`` relies on non-negative contributions), so
  weights clamp to ``[0, MAX_WEIGHT]``.
* **MOTION and SLEEP are not learned:** the ground-truth label is made from
  them. Media is part of the label too but stays learnable; its weight
  reads optimistically, and the gate decides whether it helps.
* **L2 anchor** towards the configured weight, so a day's batch can't
  swing a weight far without sustained evidence.

Like ``metrics.py``, this module has no coordinator, HA or storage
dependencies: callers gather the inputs and pass them in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import pairwise
from typing import Any

from ..const import (
    FUSION_GATE_DAYS,
    FUSION_GATE_ECE_TOLERANCE,
    FUSION_GATE_MIN_SECONDS,
    FUSION_L2,
    FUSION_LEARNING_RATE,
    FUSION_MIN_SAMPLES,
    FUSION_SHRINK_SAMPLES,
    MAX_TICK_GAP_SECONDS,
    MAX_WEIGHT,
)
from ..time_utils import to_local
from ..utils import clamp_probability, sigmoid
from .metrics import DEFAULT_CALIBRATION_BINS, _is_occupied_at

# Days of calibration tallies kept, and how many of the latest are pooled
# into the diagnostics comparison.
SCORE_HISTORY_DAYS = 45
SCORE_WINDOW_DAYS = 30
# Seconds of each truth class before a false-on/false-off rate is reported
# (as metrics.ACCURACY_MIN_CLASS_SECONDS).
SCORE_MIN_CLASS_SECONDS = 3600.0
# The two scored models.
CONFIGURED = "configured"
LEARNED = "learned"


def blend_weight(configured: float, learned: float, samples: int) -> float:
    """A sensor's weight: configured, moved towards learned by its samples.

    ``configured + n/(n + FUSION_SHRINK_SAMPLES) · (learned − configured)``.
    No samples gives the configured weight exactly; a day of evidence
    (``FUSION_SHRINK_SAMPLES`` ticks) gives the midpoint.
    """
    n = max(samples, 0)
    share = n / (n + FUSION_SHRINK_SAMPLES)
    return configured + share * (learned - configured)


@dataclass
class CalibrationTally:
    """Time-weighted calibration and decision sums, mergeable across days.

    The same quantities ``metrics.compute_accuracy_metrics`` reports, kept
    as sums so hourly batches add up into exact daily and monthly figures.
    """

    bin_weight: list[float] = field(
        default_factory=lambda: [0.0] * DEFAULT_CALIBRATION_BINS
    )
    bin_probability: list[float] = field(
        default_factory=lambda: [0.0] * DEFAULT_CALIBRATION_BINS
    )
    bin_hits: list[float] = field(
        default_factory=lambda: [0.0] * DEFAULT_CALIBRATION_BINS
    )
    true_on: float = 0.0
    false_on: float = 0.0
    false_off: float = 0.0
    true_off: float = 0.0

    def add(self, probability: float, *, on: bool, truth: bool, seconds: float) -> None:
        """Credit ``seconds`` of one prediction against the truth."""
        bins = len(self.bin_weight)
        p = min(max(probability, 0.0), 1.0)
        idx = min(int(p * bins), bins - 1)
        self.bin_weight[idx] += seconds
        self.bin_probability[idx] += p * seconds
        if truth:
            self.bin_hits[idx] += seconds
        if on and truth:
            self.true_on += seconds
        elif on:
            self.false_on += seconds
        elif truth:
            self.false_off += seconds
        else:
            self.true_off += seconds

    def merge(self, other: CalibrationTally) -> None:
        """Add another tally's sums into this one."""
        for name in ("bin_weight", "bin_probability", "bin_hits"):
            mine = getattr(self, name)
            for i, value in enumerate(getattr(other, name)):
                mine[i] += value
        self.true_on += other.true_on
        self.false_on += other.false_on
        self.false_off += other.false_off
        self.true_off += other.true_off

    def summary(self) -> dict[str, Any]:
        """ECE, agreement and the two error rates (None where unknown)."""
        total = sum(self.bin_weight)
        if total <= 0:
            return {"seconds": 0.0}
        ece = sum(
            abs(prob - hits)
            for prob, hits in zip(self.bin_probability, self.bin_hits, strict=True)
        )
        truth_off = self.true_off + self.false_on
        truth_on = self.true_on + self.false_off
        return {
            "seconds": round(total, 1),
            # Σ_bins (w/W)·|Σpw/w − Σhw/w| = Σ_bins |Σpw − Σhw| / W
            "expected_calibration_error": round(ece / total, 4),
            "agreement": round((self.true_on + self.true_off) / total, 4),
            "false_on_rate": round(self.false_on / truth_off, 4)
            if truth_off >= SCORE_MIN_CLASS_SECONDS
            else None,
            "false_off_rate": round(self.false_off / truth_on, 4)
            if truth_on >= SCORE_MIN_CLASS_SECONDS
            else None,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize (JSON-safe)."""
        return vars(self).copy()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationTally:
        """Restore; raises on malformed data (callers fall back to empty)."""
        tally = cls(**{k: data[k] for k in data if k in cls.__dataclass_fields__})
        for name in ("bin_weight", "bin_probability", "bin_hits"):
            values = [float(v) for v in getattr(tally, name)]
            if len(values) != DEFAULT_CALIBRATION_BINS:
                raise ValueError(name)
            setattr(tally, name, values)
        return tally


@dataclass(frozen=True)
class FusionTick:
    """One coordinator refresh's training row for an area.

    ``fixed_logit`` is the live logit minus the learnable terms
    ``Σ effective_weight_i · x_i``: everything the learned weights don't
    touch (prior, motion and sleep), taken from the uncapped logit
    (``utils.fusion_logit``) so a tick pinned at 0.99 still carries its
    true offset. ``features`` maps entity_id to its
    ``x_i`` product (evidence · correlation · prob_given_true ·
    strength_multiplier), sparse: entities with zero evidence are absent.
    """

    timestamp: datetime
    fixed_logit: float
    features: dict[str, float]
    # Live ground-truth label (learning.ground_truth); None falls back to the
    # occupied intervals passed to ``update``.
    truth: bool | None = None
    # The area's live probability at this tick, for reference.
    probability: float | None = None


@dataclass
class FusionState:
    """Serializable learned-weight state for one area."""

    weights: dict[str, float] = field(default_factory=dict)
    samples: int = 0
    # Ticks each entity contributed a nonzero feature to (its own sample
    # count; ``samples`` counts the area's ticks).
    entity_samples: dict[str, int] = field(default_factory=dict)
    # Fingerprint (type, active states) each weight was learned under.
    signatures: dict[str, str] = field(default_factory=dict)
    # Timestamp of the newest tick already trained on. The analysis passes
    # its whole 24h window every hour, so without this each tick would be
    # stepped ~24 times and ``samples`` would pass the reporting gate early.
    trained_through: datetime | None = None
    # Local date -> {"configured": tally, "learned": tally}: how the
    # configured and the learned weights scored that day.
    score_days: dict[str, dict[str, CalibrationTally]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "weights": dict(self.weights),
            "samples": self.samples,
            "entity_samples": dict(self.entity_samples),
            "signatures": dict(self.signatures),
            "trained_through": (
                self.trained_through.isoformat() if self.trained_through else None
            ),
            "score_days": {
                day: {model: t.to_dict() for model, t in tallies.items()}
                for day, tallies in self.score_days.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FusionState:
        """Restore from storage; malformed payloads fall back to empty."""
        try:
            return cls(
                weights={
                    str(k): float(v) for k, v in (data.get("weights") or {}).items()
                },
                samples=int(data.get("samples", 0)),
                entity_samples={
                    str(k): int(v)
                    for k, v in (data.get("entity_samples") or {}).items()
                },
                signatures={
                    str(k): str(v) for k, v in (data.get("signatures") or {}).items()
                },
                trained_through=(
                    datetime.fromisoformat(raw)
                    if (raw := data.get("trained_through"))
                    else None
                ),
                score_days={
                    str(day): {
                        str(model): CalibrationTally.from_dict(t)
                        for model, t in tallies.items()
                    }
                    for day, tallies in (data.get("score_days") or {}).items()
                },
            )
        except AttributeError, KeyError, TypeError, ValueError:
            return cls()


class FusionLearner:
    """Online logistic-weight learner for one area."""

    def __init__(self, state: FusionState | None = None) -> None:
        """Initialize from persisted state (or empty)."""
        self.state = state or FusionState()

    def weight(self, entity_id: str, configured: float) -> float:
        """The shrunk learned weight for one sensor (configured if unlearned)."""
        learned = self.state.weights.get(entity_id)
        if learned is None:
            return configured
        return blend_weight(
            configured, learned, self.state.entity_samples.get(entity_id, 0)
        )

    def update(
        self,
        ticks: list[FusionTick],
        occupied_intervals: list[tuple[datetime, datetime]],
        defaults: dict[str, float],
        *,
        learning_rate: float = FUSION_LEARNING_RATE,
        l2: float = FUSION_L2,
    ) -> int:
        """Run one gradient pass over a batch of ticks.

        For each tick the label is the ground truth at its timestamp and the
        prediction is ``sigmoid(fixed_logit + Σ w_i · x_i)``, with each
        unseen entity's weight starting at its configured value. The
        logistic-loss gradient for each present feature is ``(ŷ − y) · x_i``
        plus the L2 pull ``l2 · (w_i − default_i)``, and the stepped weight
        clamps to ``[0, MAX_WEIGHT]``.

        Entities absent from a tick's features (zero evidence) get no update
        from it: their loss gradient is zero there, and applying the L2 pull
        only alongside real gradient signal keeps an entity that stops
        appearing where its evidence left it.

        Args:
            ticks: Training rows, any order; already-trained ones are skipped.
            occupied_intervals: Ground-truth ``(start, end)`` intervals, for
                ticks without a label of their own.
            defaults: entity_id -> its configured effective weight
                (configured weight × information gain): the starting value
                and the L2 anchor.
            learning_rate: SGD step size (``FUSION_LEARNING_RATE``).
            l2: Anchor strength towards ``defaults`` (``FUSION_L2``).

        Ticks at or before ``state.trained_through`` are skipped, so a tick
        contributes one gradient step however many overlapping windows it
        is offered in.

        Returns:
            The number of new ticks consumed.
        """
        if self.state.trained_through is not None:
            ticks = [t for t in ticks if t.timestamp > self.state.trained_through]
        if not ticks:
            return 0
        weights = self.state.weights
        for tick in ticks:
            occupied = (
                tick.truth
                if tick.truth is not None
                else _is_occupied_at(tick.timestamp, occupied_intervals)
            )
            y = 1.0 if occupied else 0.0
            z = tick.fixed_logit
            for entity_id, x in tick.features.items():
                w = weights.get(entity_id, defaults.get(entity_id, 0.0))
                z += w * x
            error = sigmoid(z) - y
            for entity_id, x in tick.features.items():
                default = defaults.get(entity_id, 0.0)
                w = weights.get(entity_id, default)
                gradient = error * x + l2 * (w - default)
                w -= learning_rate * gradient
                weights[entity_id] = min(max(w, 0.0), MAX_WEIGHT)
                self.state.entity_samples[entity_id] = (
                    self.state.entity_samples.get(entity_id, 0) + 1
                )
        self.state.samples += len(ticks)
        self.state.trained_through = max(t.timestamp for t in ticks)
        return len(ticks)

    def score(
        self,
        ticks: list[FusionTick],
        occupied_intervals: list[tuple[datetime, datetime]],
        defaults: dict[str, float],
        threshold: float,
    ) -> int:
        """Score the configured weights against the shrunk learned ones.

        Call before :meth:`update` with the same batch: each new tick is then
        predicted by weights that have not yet trained on it, so the score
        is out of sample. Both models hold everything but the weights
        fixed: ``sigmoid(fixed_logit + Σ w_i · x_i)``, with the configured
        weights (``defaults``) for one and :meth:`weight` for the other.
        Both are tallied, time-weighted (gap to the next tick, capped at
        ``MAX_TICK_GAP_SECONDS``), into the tick's local day, deciding
        "occupied" at ``threshold``.

        Nothing is scored below ``FUSION_MIN_SAMPLES``.

        Returns:
            The number of ticks scored.
        """
        if self.state.samples < FUSION_MIN_SAMPLES:
            return 0
        ticks = sorted(
            (
                t
                for t in ticks
                if self.state.trained_through is None
                or t.timestamp > self.state.trained_through
            ),
            key=lambda t: t.timestamp,
        )
        if len(ticks) < 2:
            return 0
        gaps = [
            min(
                max((b.timestamp - a.timestamp).total_seconds(), 0.0),
                MAX_TICK_GAP_SECONDS,
            )
            for a, b in pairwise(ticks)
        ]
        gaps.append(gaps[-1])
        for tick, seconds in zip(ticks, gaps, strict=True):
            if seconds <= 0:
                continue
            truth = (
                tick.truth
                if tick.truth is not None
                else _is_occupied_at(tick.timestamp, occupied_intervals)
            )
            z_configured = z_learned = tick.fixed_logit
            for entity_id, x in tick.features.items():
                configured = defaults.get(entity_id, 0.0)
                z_configured += configured * x
                z_learned += self.weight(entity_id, configured) * x
            day = to_local(tick.timestamp).date().isoformat()
            tallies = self.state.score_days.setdefault(
                day, {CONFIGURED: CalibrationTally(), LEARNED: CalibrationTally()}
            )
            for model, z in ((CONFIGURED, z_configured), (LEARNED, z_learned)):
                p = clamp_probability(sigmoid(z))
                tallies.setdefault(model, CalibrationTally()).add(
                    p, on=p >= threshold, truth=truth, seconds=seconds
                )
        for day in sorted(self.state.score_days)[:-SCORE_HISTORY_DAYS]:
            del self.state.score_days[day]
        return len(ticks)

    def _pooled(
        self, days: int, now: datetime | None = None
    ) -> tuple[list[str], dict[str, CalibrationTally]]:
        """The latest ``days`` of tallies, and their sums per model.

        With ``now``, only dates in the ``days`` calendar days up to and
        including its local date count, so neither scores from long ago nor
        future-dated ones (a clock set back) do.
        """
        latest = sorted(self.state.score_days)
        if now is not None:
            today = to_local(now).date()
            first = (today - timedelta(days=days - 1)).isoformat()
            # Bounded on both sides: a clock that went backwards mustn't let
            # future-dated scores count or crowd out today's.
            latest = [d for d in latest if first <= d <= today.isoformat()]
        latest = latest[-days:]
        pooled = {CONFIGURED: CalibrationTally(), LEARNED: CalibrationTally()}
        for day in latest:
            for model, tally in pooled.items():
                if model in self.state.score_days[day]:
                    tally.merge(self.state.score_days[day][model])
        return latest, pooled

    def gate(self, now: datetime) -> dict[str, Any]:
        """Whether this area uses its learned weights, and why.

        Open while the out-of-sample scores of the ``FUSION_GATE_DAYS``
        calendar days up to ``now`` hold at least ``FUSION_GATE_MIN_SECONDS``,
        and over them the learned weights match or beat the configured
        weights' agreement with no more than ``FUSION_GATE_ECE_TOLERANCE``
        worse calibration error. An area that stopped scoring for weeks
        doesn't open on old results.
        """
        _, pooled = self._pooled(FUSION_GATE_DAYS, now)
        configured = pooled[CONFIGURED].summary()
        learned = pooled[LEARNED].summary()
        seconds = configured.get("seconds", 0.0)
        if seconds < FUSION_GATE_MIN_SECONDS:
            return {"open": False, "reason": "collecting", "seconds": seconds}
        better_agreement = learned["agreement"] >= configured["agreement"]
        calibrated = (
            learned["expected_calibration_error"]
            <= configured["expected_calibration_error"] + FUSION_GATE_ECE_TOLERANCE
        )
        if not better_agreement:
            reason = "worse_agreement"
        elif not calibrated:
            reason = "worse_calibration"
        else:
            reason = "no_worse"
        return {
            "open": better_agreement and calibrated,
            "reason": reason,
            "seconds": seconds,
        }

    def calibration(self) -> dict[str, Any] | None:
        """Configured vs learned scores, pooled over the latest days."""
        days, pooled = self._pooled(SCORE_WINDOW_DAYS)
        if not days:
            return None
        daily = []
        for day in days:
            tallies = self.state.score_days[day]
            row: dict[str, Any] = {"date": day}
            for model in pooled:
                if model in tallies:
                    row[f"{model}_ece"] = (
                        tallies[model].summary().get("expected_calibration_error")
                    )
            daily.append(row)
        return {
            "days": len(days),
            CONFIGURED: pooled[CONFIGURED].summary(),
            LEARNED: pooled[LEARNED].summary(),
            "daily": daily,
        }

    def sync_entities(self, signatures: dict[str, str]) -> list[str]:
        """Forget entities that left the area or changed meaning.

        A removed sensor's weight is dead weight; a sensor whose active
        states changed learned what the old states meant. Either way its
        weight and sample count go, and a changed one starts again from its
        configured weight. An entity with no stored fingerprint adopts the
        current one. Dropping a learned weight also clears the area's gate
        scores, which measured the model that included it, so the area uses
        its configured weights until it has a fresh week of scores.

        Args:
            signatures: entity_id -> fingerprint for the area's current
                entities.

        Returns:
            The entity ids whose learning was discarded.
        """
        state = self.state
        dropped = [
            entity_id
            for entity_id in set(state.weights) | set(state.entity_samples)
            if entity_id not in signatures
            or state.signatures.get(entity_id, signatures[entity_id])
            != signatures[entity_id]
        ]
        if any(entity_id in state.weights for entity_id in dropped):
            # The scores measured a model that included the dropped weight,
            # so they can't vouch for the one left: the gate starts again.
            state.score_days.clear()
        for entity_id in dropped:
            state.weights.pop(entity_id, None)
            state.entity_samples.pop(entity_id, None)
            state.signatures.pop(entity_id, None)
        state.signatures = {
            entity_id: signatures[entity_id] for entity_id in state.weights
        }
        return sorted(dropped)

    def snapshot(self, defaults: dict[str, float], now: datetime) -> dict[str, Any]:
        """Return the JSON-safe diagnostics block for this area.

        Below the sample gate only the counters are reported: a weight
        learned from an hour of data is noise.
        """
        gate = self.gate(now)
        block: dict[str, Any] = {
            "engaged": gate["open"],
            "gate": gate,
            "samples": self.state.samples,
            "min_samples": FUSION_MIN_SAMPLES,
        }
        if self.state.samples >= FUSION_MIN_SAMPLES:
            block["weights"] = {
                entity_id: {
                    # Configured weight × information gain: the anchor.
                    "configured_weight": round(defaults.get(entity_id, 0.0), 4),
                    "learned_weight": round(w, 4),
                    # Shrunk by the sensor's samples: what applies while
                    # the gate is open.
                    "blended_weight": round(
                        self.weight(entity_id, defaults.get(entity_id, 0.0)), 4
                    ),
                    "samples": self.state.entity_samples.get(entity_id, 0),
                }
                for entity_id, w in sorted(self.state.weights.items())
            }
        if (calibration := self.calibration()) is not None:
            block["calibration"] = calibration
        return block
