"""When someone was really there, as each area's own sensors tell it.

Holds each area's live labeller (#603) with its Store, the labels of the
latest tick, which areas are being watched at all, and what kind each motion
sensor is (PIR or presence). The labelling rule is in ``ground_truth``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

from homeassistant.core import Event, callback
from homeassistant.helpers.storage import Store

from ..const import (
    GROUND_TRUTH_STORE_KEY_PREFIX,
    GROUND_TRUTH_STORE_VERSION,
    OBSERVED_GAP_TOLERANCE_SECONDS,
    PRESENCE_RELEASE_HALF_LIFE,
)
from ..data.entity_type import GROUND_TRUTH_INPUT_TYPES, InputType
from ..tracker.room_tracker import KIND_PIR
from ..tracker.sensor_kind import sensor_kind, with_behaviour
from .ground_truth import LabelerState, LiveLabeler, holds_like_presence

if TYPE_CHECKING:
    from ..area import Area
    from ..coordinator import AreaOccupancyCoordinator


class AreaGroundTruth:
    """The ground truth of one config entry's areas."""

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Start with nothing seen; ``async_restore`` reads the Store."""
        self._coordinator: AreaOccupancyCoordinator = coordinator
        # Live ground-truth labellers (#603): label each tick by the same
        # rule the recorder seed applies after the fact.
        self.labelers: dict[str, LiveLabeler] = {}
        self._store: Store[dict[str, dict[str, Any]]] = Store(
            coordinator.hass,
            GROUND_TRUTH_STORE_VERSION,
            f"{GROUND_TRUTH_STORE_KEY_PREFIX}.{coordinator.entry_id}",
        )
        # Each area's latest label.
        self.labels: dict[str, bool] = {}
        # Each area's observed flag this tick, for the zones' statistics.
        self.observed: dict[str, bool] = {}
        # When each area last had a motion sensor reporting, for observed
        # time (gaps up to OBSERVED_GAP_TOLERANCE_SECONDS are bridged).
        self._motion_reported_at: dict[str, datetime] = {}
        # Each motion sensor's kind (PIR or presence) and why, read from the
        # device (tracker.sensor_kind); cleared when the entity registry changes.
        self.sensor_kinds: dict[str, tuple[str, str]] = {}

    async def async_restore(self, names_then: Mapping[str, str]) -> None:
        """Restore the live ground-truth labellers (#603) for known areas."""
        stored_labels = self._coordinator.by_area_name(
            await self._store.async_load(), names_then
        )
        for area_name in self._coordinator.areas:
            if area_name in stored_labels:
                self.labelers[area_name] = LiveLabeler(
                    LabelerState.from_dict(stored_labels[area_name])
                )

    async def async_save(self) -> None:
        """Persist the live labellers via the HA storage helper."""
        if not self._coordinator.can_save:
            return
        await self._store.async_save(
            self._coordinator.by_area_id(
                {n: labeler.state.to_dict() for n, labeler in self.labelers.items()}
            )
        )

    def label(self, area_name: str, area: Area, now: datetime) -> bool:
        """This tick's ground-truth label for an area (learning.ground_truth).

        Motion sensors are tracked one by one (for the PIR-or-presence
        call). Sleep counts as present while active, and a media player while
        the room's sensors back it, as for the live probability: a TV that
        comes on by itself is no one (#1201). Sensors flagged stuck active
        don't count.
        """
        players = self._coordinator.room_trackers.media_readings(area_name, area, now)
        motion: dict[str, bool] = {}
        other_present = False
        for entity_id, entity in area.entities.entities.items():
            input_type = entity.type.input_type
            if input_type not in GROUND_TRUTH_INPUT_TYPES:
                continue
            active = (
                entity.evidence is True
                and getattr(entity, "is_stuck", False) is not True
            )
            if input_type == InputType.MOTION:
                motion[entity_id] = active
            elif active and players.get(entity_id, True) is True:
                other_present = True
        labeler = self.labelers.setdefault(area_name, LiveLabeler())
        timeout = area.config.sensors.motion_timeout
        label = labeler.observe(
            now=now,
            motion=motion,
            other_present=other_present,
            timeout_seconds=timeout,
            pulse={
                entity_id: self.sensor_kind(entity_id)[0] == KIND_PIR
                for entity_id in motion
            },
        )
        # The live probability bridges a PIR sensor's gaps the same way:
        # it counts in full for the motion timeout after it turns off, then
        # decays. Sensors that hold "on" while someone is there don't.
        for entity_id in motion:
            entity = area.entities.entities[entity_id]
            pulse = labeler.state.pulse.get(entity_id, True)
            entity.decay_delay = float(timeout) if pulse else 0.0
            # A presence sensor turning off is the room emptying (#697).
            entity.decay.release_half_life = (
                None if pulse else PRESENCE_RELEASE_HALF_LIFE
            )
        return label

    def motion_reporting(self, area_name: str, area: Area, now: datetime) -> bool:
        """Whether the area is watched: a motion sensor reporting (#574).

        Any state but ``unknown``/``unavailable`` counts, as it does for the
        recorder seed, and a gap of up to
        ``OBSERVED_GAP_TOLERANCE_SECONDS`` since one last reported is
        bridged, as the seed merges its spans.
        """
        if any(
            entity.type.input_type is InputType.MOTION and entity.available
            for entity in area.entities.entities.values()
        ):
            self._motion_reported_at[area_name] = now
            return True
        last = self._motion_reported_at.get(area_name)
        return (
            last is not None
            and (now - last).total_seconds() <= OBSERVED_GAP_TOLERANCE_SECONDS
        )

    def learn_activations(
        self, area_name: str, recorded: Mapping[str, Sequence[float]]
    ) -> set[str]:
        """Take the recorder seed's activations, and say which sensors are PIRs.

        The seed and the live labeller so judge a sensor by one history and
        one rule, and apply the motion timeout to the same sensors (#1055).

        Args:
            area_name: The area being seeded.
            recorded: entity_id -> lengths in seconds of its finished "on"
                stretches, oldest first.
        """
        self.labelers.setdefault(area_name, LiveLabeler()).adopt(recorded)
        return {e for e in recorded if self.sensor_kind(e)[0] == KIND_PIR}

    def sensor_kind(self, entity_id: str) -> tuple[str, str]:
        """A motion sensor's kind (PIR or presence) and the reason for it."""
        found = self.sensor_kinds.get(entity_id)
        if found is None:
            found = sensor_kind(self._coordinator.hass, entity_id)
            self.sensor_kinds[entity_id] = found
        # Not cached: behaviour changes as the sensor is used (#1055).
        return with_behaviour(found, self._holds_like_presence(entity_id))

    def _holds_like_presence(self, entity_id: str) -> bool:
        """Whether the sensor's recent activations are a presence sensor's.

        Read from the area that has seen the most of them, so a sensor shared
        between areas has one kind.
        """
        seen = [
            labeler.state
            for labeler in self.labelers.values()
            if entity_id in labeler.state.durations
        ]
        if not seen:
            return False
        state = max(seen, key=lambda s: len(s.durations[entity_id]))
        return holds_like_presence(
            state.durations[entity_id], state.pulse.get(entity_id) is False
        )

    @callback
    def clear_sensor_kinds(self, _event: Event[Any] | None = None) -> None:
        """A registry changed (a sibling entity, a model): read kinds again."""
        self.sensor_kinds.clear()

    def rename_entity(self, area_name: str, old: str, new: str) -> None:
        """Follow a sensor's new entity id."""
        labeler = self.labelers.get(area_name)
        if labeler is not None:
            labeler.rename(old, new)
