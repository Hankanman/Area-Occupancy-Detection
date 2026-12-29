"""Every area's learned fusion (#501): its ticks, learners and saved state.

The learning itself is in ``fusion``. This keeps one learner per area with the
ticks it trains on, hands the sensors their learned weights while the area's
gate is open and its room tracker isn't in use, and owns the Store they are saved in. The coordinator holds one
and calls it at setup, on each tick and when it saves.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from datetime import date, datetime
import logging
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..const import (
    ACCURACY_TICK_BUFFER_MAXLEN,
    ENVIRONMENTAL_DAMPING,
    FUSION_STORE_KEY_PREFIX,
    FUSION_STORE_VERSION,
    MAX_TICK_GAP_SECONDS,
)
from ..data.entity import entity_signature
from ..data.entity_type import (
    ENVIRONMENTAL_INPUT_TYPES,
    PRESENCE_INPUT_TYPES,
    InputType,
)
from ..time_utils import to_local, to_utc
from ..utils import evidence_value, fusion_logit, rekey
from .fusion import FusionLearner, FusionState, FusionTick
from .occupancy_statistics import clock_went_back

if TYPE_CHECKING:
    from ..area.area import Area
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


class AreaFusion:
    """The learned fusion of every area of one config entry."""

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Start with nothing learned; ``async_restore`` reads the Store."""
        self._coordinator: AreaOccupancyCoordinator = coordinator
        # Sparse per-entity features, one row per tick.
        self._ticks: dict[str, deque[FusionTick]] = {}
        self._learners: dict[str, FusionLearner] = {}
        # The local date the gates were last checked. A gate only changes
        # with the scores (each analysis) or the date (its 14-day window),
        # so a new day re-checks them before the next tick uses a weight.
        self._gate_date: date | None = None
        # The areas whose room tracker was in use at the last check: starting
        # or stopping one changes which weights the area uses (#1226).
        self._tracked: frozenset[str] = frozenset()
        self._store: Store[dict[str, dict[str, Any]]] = Store(
            coordinator.hass,
            FUSION_STORE_VERSION,
            f"{FUSION_STORE_KEY_PREFIX}.{coordinator.entry_id}",
        )

    async def async_restore(self, names_then: Mapping[str, str]) -> None:
        """Restore the known areas' learners.

        The sensors of any area whose gate is open get their learned weights.
        """
        stored = self._coordinator.by_area_name(
            await self._store.async_load(), names_then
        )
        for area_name in self._coordinator.areas:
            if area_name in stored:
                state = FusionState.from_dict(stored[area_name])
                if state.trained_through is not None:
                    # Never later than now: a clock that was ahead (#1208).
                    state.trained_through = min(
                        to_utc(state.trained_through), dt_util.utcnow()
                    )
                self._learners[area_name] = FusionLearner(state)
            _ = self.apply(area_name)

    async def async_save(self) -> None:
        """Persist learned-fusion state via the HA storage helper."""
        if not self._coordinator.can_save:
            return
        await self._store.async_save(
            self._coordinator.by_area_id(
                {n: f.state.to_dict() for n, f in self._learners.items()}
            )
        )

    def forget(self, area_name: str) -> None:
        """Drop the area's learner and ticks (a learning reset, #1208).

        Its live sensors go back to their configured weights at once.
        """
        _ = self._learners.pop(area_name, None)
        _ = self._ticks.pop(area_name, None)
        _ = self.apply(area_name)

    def learner_for(self, area_name: str) -> FusionLearner | None:
        """Return the area's fusion learner, if any ticks/state exist."""
        return self._learners.get(area_name)

    def ensure_learner(self, area_name: str) -> FusionLearner:
        """Return the area's fusion learner, creating it if absent."""
        return self._learners.setdefault(area_name, FusionLearner())

    def ticks_for(self, area_name: str) -> list[FusionTick]:
        """Return a snapshot of the area's fusion training ticks."""
        return list(self._ticks.get(area_name, ()))

    def defaults(self, area: Area) -> dict[str, float]:
        """Each sensor's configured effective weight: the learner's anchor."""
        return {
            entity_id: entity.configured_weight
            for entity_id, entity in area.entities.entities.items()
        }

    def _sync(self, area: Area, learner: FusionLearner) -> None:
        """Forget what was learned of sensors that left or changed meaning."""
        dropped = learner.sync_entities(
            {
                entity_id: entity_signature(entity)
                for entity_id, entity in area.entities.entities.items()
            }
        )
        if dropped:
            _LOGGER.debug("Fusion for area %s: forgot %s", area.area_name, dropped)

    def train(self, area_name: str, since: datetime) -> None:
        """Score, train on and apply the area's ticks from ``since`` (#501).

        Scores the configured against the learned weights on the new ticks,
        then makes one gradient pass over them.
        """
        area = self._coordinator.areas[area_name]
        if (learner := self._learners.get(area_name)) is not None:
            self._sync(area, learner)
        ticks = [t for t in self.ticks_for(area_name) if t.timestamp >= since]
        if ticks:
            defaults = self.defaults(area)
            learner = self.ensure_learner(area_name)
            # Score first, so each tick is predicted by weights that have
            # not trained on it yet.
            _ = learner.score(ticks, defaults, area.config.threshold)
            consumed = learner.update(ticks, defaults)
            _LOGGER.debug(
                "Fusion for area %s: consumed=%d total_samples=%d tracked_entities=%d",
                area_name,
                consumed,
                learner.state.samples,
                len(learner.state.weights),
            )
        engaged = self.apply(area_name)
        _LOGGER.debug("Fusion for area %s: engaged=%s", area_name, engaged)

    def record(
        self,
        area_name: str,
        area: Area,
        now: datetime,
        *,
        truth: bool,
    ) -> None:
        """Keep one tick for the area's learner to train on.

        Each sensor's feature product, and the rest of the uncapped live
        logit as a fixed offset, so a weight learns only what its sensor adds
        to everything else. evidence_value() is the helper
        sigmoid_probability uses, so the features cannot drift from the live
        math. MOTION/SLEEP are left out: the ground-truth label is made from
        them. Environmental sensors enter the live logit at
        ENVIRONMENTAL_DAMPING, so their features carry it too; a type in
        neither channel isn't counted.
        """
        correlations = self._coordinator.get_cached_correlations(area_name)
        features: dict[str, float] = {}
        # Σ effective_weight · x, the part of the live logit being learned.
        learnable = 0.0
        counted = area.counted_entities()
        for entity_id, entity in counted.items():
            input_type = entity.type.input_type
            if entity.weight <= 0 or input_type in (
                InputType.MOTION,
                InputType.SLEEP,
            ):
                continue
            if input_type in ENVIRONMENTAL_INPUT_TYPES:
                channel = ENVIRONMENTAL_DAMPING
            elif input_type in PRESENCE_INPUT_TYPES:
                channel = 1.0
            else:
                continue
            evidence = evidence_value(entity)
            if evidence <= 0.0:
                continue
            correlation = correlations.get(entity_id, 1.0)
            strength_multiplier = getattr(entity.type, "strength_multiplier", 2.0)
            features[entity_id] = (
                channel
                * evidence
                * correlation
                * entity.prob_given_true
                * strength_multiplier
            )
            learnable += entity.effective_weight * features[entity_id]
        live_logit = fusion_logit(
            counted,
            area.area_prior(),
            correlations,
            area.config.threshold,
        )
        ticks = self._ticks.setdefault(
            area_name, deque(maxlen=ACCURACY_TICK_BUFFER_MAXLEN)
        )
        # After the clock is set back (#1208), drop the ticks stamped with
        # times still to come and train from the new time.
        if ticks and clock_went_back(
            now, ticks[-1].timestamp, None, MAX_TICK_GAP_SECONDS
        ):
            ticks.clear()
        learner = self._learners.get(area_name)
        if learner is not None and clock_went_back(
            now, learner.state.trained_through, None, MAX_TICK_GAP_SECONDS
        ):
            learner.state.trained_through = now
        ticks.append(
            FusionTick(
                timestamp=now,
                fixed_logit=live_logit - learnable,
                features=features,
                truth=truth,
            )
        )

    def refresh_gates(self, now: datetime) -> bool:
        """Re-check which weights every area uses, when that may have changed.

        Scores leave a gate's window at midnight, so a gate can shut
        between analyses, and a room tracker can start or stop being used at
        any time (#1226); this runs before each tick's probabilities, in
        ``update()`` and on the decay timer's direct path.

        Returns:
            Whether any sensor's learned weight changed, so the caller can
            publish the new probabilities.
        """
        today = to_local(now).date()
        tracked = frozenset(
            area_name
            for area_name, area in self._coordinator.areas.items()
            if area.room_tracker() is not None
        )
        if today == self._gate_date and tracked == self._tracked:
            return False
        self._gate_date = today
        self._tracked = tracked
        before = {
            (area_name, entity_id): entity.learned_fusion
            for area_name, area in self._coordinator.areas.items()
            for entity_id, entity in area.entities.entities.items()
        }
        for area_name in self._coordinator.areas:
            _ = self.apply(area_name, now)
        return any(
            entity.learned_fusion != before.get((area_name, entity_id))
            for area_name, area in self._coordinator.areas.items()
            for entity_id, entity in area.entities.entities.items()
        )

    def apply(self, area_name: str, now: datetime | None = None) -> bool:
        """Hand the area's sensors their learned weights while its gate is open.

        Each learnable sensor gets (learned weight, samples), which its
        ``effective_weight`` blends with the configured weight; with the
        gate closed, or for a sensor not learned yet, it gets None and the
        configured weight applies. Motion and sleep are never learned.

        While the area's room tracker is in use, the configured weights apply
        whatever the gate says (#1226). The weights are fitted, and the gate
        scored, against a label that counts the motion timeout as occupied,
        and on the figure without the tracker, so neither says how a weight
        does on top of it. Learning goes on, ready for when it isn't in use.

        First the learner forgets sensors that left the area or whose
        active states changed, and records the fingerprints of the rest, so
        a weight restored at startup or learned this hour never outlives a
        change of meaning.

        Returns:
            Whether the area uses its learned weights.
        """
        area = self._coordinator.areas.get(area_name)
        if area is None:
            return False
        learner = self._learners.get(area_name)
        if learner is not None:
            self._sync(area, learner)
        engaged = (
            learner is not None
            and area.room_tracker() is None
            and learner.gate(now or dt_util.utcnow())["open"]
        )
        for entity_id, entity in area.entities.entities.items():
            learned = learner.state.weights.get(entity_id) if learner else None
            if (
                not engaged
                or learner is None
                or learned is None
                or entity.type.input_type in (InputType.MOTION, InputType.SLEEP)
            ):
                entity.learned_fusion = None
                continue
            entity.learned_fusion = (
                learned,
                learner.state.entity_samples.get(entity_id, 0),
            )
        return engaged

    def rename_entity(self, area_name: str, old: str, new: str) -> None:
        """Carry an area's sensor over to its new entity id.

        Its learned weight, and the ticks still to be learned from: an old
        id left in either reads as a sensor that left the room, which also
        clears the room's scores (#1083).
        """
        learner = self._learners.get(area_name)
        if learner is not None:
            rekey(learner.state.weights, old, new)
            rekey(learner.state.entity_samples, old, new)
            rekey(learner.state.signatures, old, new)
        for tick in self._ticks.get(area_name, ()):
            rekey(tick.features, old, new)
