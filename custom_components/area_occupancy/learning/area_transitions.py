"""How people move between areas: the live counts, and who is next to whom.

Holds the live transition learner (#603) with its Store, the recent ends of
occupancy that make a trajectory, and the snapshot of neighbours and counts
that is read on every sensor change. The learning itself is in
``transitions``, ``trajectory`` and ``adjacency``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import logging
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError

from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..const import TRANSITION_SHADOW_STORE_KEY_PREFIX, TRANSITION_SHADOW_STORE_VERSION
from ..time_utils import to_local
from .adjacency import AdjacencySnapshot, Trajectory
from .prior_statistics import KEYED_BY_STATISTICS_KEY, KEYED_MARKER, keyed_store_data
from .trajectory import TrajectoryTracker
from .transitions import UNCONFIGURED, TransitionShadow, TransitionShadowState

if TYPE_CHECKING:
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


class AreaTransitions:
    """Movement between the areas of one config entry."""

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Start with nothing counted; ``async_restore`` reads the Store."""
        self._coordinator: AreaOccupancyCoordinator = coordinator
        # Fed every area's latest ground-truth label.
        self.shadow: TransitionShadow = TransitionShadow()
        self._store: Store[dict[str, Any]] = Store(
            coordinator.hass,
            TRANSITION_SHADOW_STORE_VERSION,
            f"{TRANSITION_SHADOW_STORE_KEY_PREFIX}.{coordinator.entry_id}",
        )
        # Departures across the household: where each person was before the
        # area they're in now.
        self.tracker: TrajectoryTracker = TrajectoryTracker()
        # In-memory adjacency index + transition counts. The coordinator's
        # ``update`` runs on every sensor state change, so it is kept ready
        # here; ``async_load_snapshot`` rebuilds it whenever it can change
        # (setup, options update, area purge, hourly analysis).
        self.snapshot: AdjacencySnapshot = AdjacencySnapshot()

    async def async_restore(self, names_then: Mapping[str, str]) -> None:
        """Restore the live transition counts (#603), back under area names.

        An area that isn't configured is marked (``UNCONFIGURED``), so it
        can't be taken for one with the same name, until the sweep for
        removed areas forgets it.
        """
        stored = await self._store.async_load()
        if not stored:
            return
        shadow = TransitionShadow(TransitionShadowState.from_dict(stored))
        ids = self._coordinator.area_statistics_keys()
        names = {key: name for name, key in ids.items()}

        def name_of(key: str) -> str:
            area_id = key.removeprefix(UNCONFIGURED)
            return names.get(area_id, UNCONFIGURED + area_id)

        if stored.get(KEYED_MARKER) == KEYED_BY_STATISTICS_KEY:
            shadow.rekey(name_of)
        else:
            # Name to id then; where two areas had one name, a configured
            # area wins over a leftover.
            ids_then = {
                name: key
                for key, name in sorted(
                    names_then.items(), key=lambda item: item[0] in names
                )
            }

            def name_now(old: str) -> str:
                if old.startswith(UNCONFIGURED):
                    return name_of(old)
                area_id = ids_then.get(old)
                # An area with no recorded name goes by its current one.
                if area_id is None and ids.get(old) not in names_then:
                    area_id = ids.get(old)
                # 2026.12.x, gone back to, saves the ids it finds here as if
                # they were names, beside its own (#1065).
                if area_id is None and old in names:
                    area_id = old
                # No area known by it: "?" can't be in an area id.
                return name_of(f"?{old}" if area_id is None else area_id)

            shadow.rekey(name_now)
        self.shadow = shadow

    async def async_save(self) -> None:
        """Persist the live transition counts via the HA storage helper."""
        if not self._coordinator.can_save:
            return
        ids = self._coordinator.area_ids()
        shadow = TransitionShadow(
            TransitionShadowState.from_dict(self.shadow.state.to_dict())
        )
        # A removed area is already marked; an unmarked name no area has is
        # never written.
        shadow.rekey(
            lambda name: (
                ids.get(name) or (name if name.startswith(UNCONFIGURED) else None)
            )
        )
        await self._store.async_save(keyed_store_data(shadow.state.to_dict()))

    async def async_seed(self) -> None:
        """Seed the live transition learner's counts, once (#500, #721).

        From the recorder's history, current to now, unless the live counts
        already hold more: an upgrade from 2026.12 that never finished has
        weeks of them, and the recorder usually keeps ten days. The snapshot
        picks them up when it is rebuilt at the end of the analysis.
        """
        if self.shadow.state.seeded:
            return
        try:
            counts = await self._coordinator.seed_source().async_transitions()
        except (HomeAssistantError, SQLAlchemyError, OSError, RuntimeError) as err:
            _LOGGER.warning("Could not seed the area transitions: %s", err)
            self._coordinator.analysis_problems.append("the moves between rooms")
            return
        if counts is None:
            return
        self.shadow.seed(counts, dt_util.utcnow())
        await self.async_save()
        _LOGGER.info(
            "Area transitions seeded: %d chains",
            len(self.shadow.state.counts),
        )

    def adjacency_index(self) -> dict[str, set[str]]:
        """Each area's configured neighbours, by AOD area name.

        The config stores neighbours as Home Assistant area ids; they are
        resolved to the area names the rest of AOD uses, and a neighbour
        that isn't a configured area is dropped (it could never signal
        occupancy). The rule the old ``AreaRelationships`` sync applied.
        """
        name_by_id = {
            area.config.area_id: name
            for name, area in self._coordinator.areas.items()
            if area.config.area_id
        }
        index: dict[str, set[str]] = {}
        for name, area in self._coordinator.areas.items():
            neighbours: set[str] = set()
            adjacent: list[object] = getattr(area.config, "adjacent_areas", None) or []
            for value in adjacent:
                key = str(value) if value else ""
                if key in name_by_id:
                    neighbours.add(name_by_id[key])
                elif key in self._coordinator.areas:
                    neighbours.add(key)
            if neighbours:
                index[name] = neighbours
        return index

    async def async_load_snapshot(self) -> None:
        """Rebuild the in-memory adjacency index and transition counts.

        The index comes from the config, the counts from the live learner
        (#500). Called at setup, after an options update or an area purge, and
        after each analysis.
        """
        self.snapshot = AdjacencySnapshot(
            adjacency_index=self.adjacency_index(),
            counts=self.shadow.snapshot_counts(),
        )

    def trajectory_for(self, target_area: str, *, now: datetime) -> Trajectory:
        """Return the trajectory describing recent ends excluding target.

        Hour-of-week is computed from ``now`` in the user's local
        timezone — matches the bucketing convention in
        ``learning.transitions``.
        """
        local = to_local(now)
        hour_of_week = local.weekday() * 24 + local.hour
        return self.tracker.trajectory_for(
            target_area, hour_of_week=hour_of_week, now=now
        )
