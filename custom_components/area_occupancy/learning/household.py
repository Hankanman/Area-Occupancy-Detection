"""Who is home, and what that does to each area's prior.

Holds whether the house reads away (#584), each area's learned away prior
with its Store, and the house-wide context that shifts the priors while
someone is home (#690). The learning itself is in ``away`` and
``house_context``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta
import logging
from typing import TYPE_CHECKING, Any, cast

from homeassistant.const import STATE_ON
from homeassistant.core import State
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..const import (
    AWAY_STORE_KEY_PREFIX,
    AWAY_STORE_VERSION,
    DEFAULT_LOOKBACK_DAYS,
    MAX_PRIOR,
    MIN_PRIOR,
    PRIOR_FLOOR_THRESHOLD_MARGIN,
)
from ..data.entity_type import InputType
from ..utils import logit, sigmoid
from .away import AwayPrior, AwayPriorState, Home, HouseholdAway, anyone_home
from .house_context import HOUSE_STATISTICS_KEY, HouseContext

if TYPE_CHECKING:
    from ..area import Area
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)


def _motion_active(area: Area) -> bool:
    """Whether a non-stuck motion or presence sensor of the area is on (#584)."""
    return any(
        entity.type.input_type == InputType.MOTION
        and entity.evidence is True
        and getattr(entity, "is_stuck", False) is not True
        for entity in area.entities.entities.values()
    )


class Household:
    """The people of one config entry's home, together."""

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Start with nothing learned; ``async_restore`` reads the Store."""
        self._coordinator: AreaOccupancyCoordinator = coordinator
        # Motion, which ends "away" whatever the phones say.
        self._override: HouseholdAway = HouseholdAway()
        # House-wide context (#690): per-area counts by context cell, which
        # shift each area's prior, and house-wide hourly statistics.
        self.context: HouseContext = HouseContext(
            coordinator.hass, coordinator.entry_id
        )
        # Whether the house read away, and each area's context shift, at the
        # last published refresh, so the decay timer can publish when either
        # changes with no sensor event.
        self._published_away: bool = False
        self._published_shifts: dict[str, float] = {}
        # Each area's last non-stuck motion, for its away prior.
        self._last_area_motion: dict[str, datetime] = {}
        # Each area's learned away prior, used in place of its prior while
        # the house reads away.
        self._away_priors: dict[str, AwayPrior] = {}
        self._store: Store[dict[str, dict[str, Any]]] = Store(
            coordinator.hass,
            AWAY_STORE_VERSION,
            f"{AWAY_STORE_KEY_PREFIX}.{coordinator.entry_id}",
        )
        # Spans the away-mode entity was on over the learning window,
        # refreshed before each prior recalculation; prior learning leaves
        # them out (#574/#584). Empty without an away-mode entity.
        self.away_spans: list[tuple[datetime, datetime]] = []

    def away_entity_on(self) -> bool:
        """Whether the configured away-mode entity reads ``on`` (#573)."""
        entity_id = self._coordinator.integration_config.away_mode_entity
        if not entity_id:
            return False
        state = self._coordinator.hass.states.get(entity_id)
        return state is not None and state.state == STATE_ON

    def anyone_home(self) -> Home:
        """What the phones and the away entity say: home, away or unknown.

        From every ``person`` entity, with the away-mode entity overriding
        them while it is on (``learning.away.anyone_home``). Motion isn't
        considered: see :meth:`away`.
        """
        return anyone_home(
            (
                state.state
                for state in self._coordinator.hass.states.async_all("person")
            ),
            self.away_entity_on(),
        )

    def away(self, now: datetime | None = None) -> bool:
        """Whether the house reads away for the probability (#584).

        The phones (or the away entity) say away, and no motion has been
        seen anywhere in the house for ``AWAY_MOTION_GRACE_SECONDS``.
        Unknown presence never counts as away.
        """
        return self._override.away(self.anyone_home(), now or dt_util.utcnow())

    def snapshot(self) -> dict[str, Any]:
        """The away-mode state for diagnostics (#584)."""
        last = self._override.last_override
        return {
            "anyone_home": self.anyone_home(),
            "away_entity_on": self.away_entity_on(),
            "away": self.away(),
            # When people moving about last ended (or kept ending) away.
            "last_override": last.isoformat() if last else None,
        }

    def observe_motion(self, now: datetime) -> None:
        """Note each area's motion; people moving about end "away" (#584).

        Non-stuck motion and presence sensors only: a media player can be
        on a timer.
        """
        for area_name, area in self._coordinator.areas.items():
            if _motion_active(area):
                self._override.saw_motion(area_name, now)

    async def async_restore(self, names_then: Mapping[str, str]) -> None:
        """Restore the learned away priors (#584) for known areas."""
        stored_away = self._coordinator.by_area_name(
            await self._store.async_load(), names_then
        )
        for area_name in self._coordinator.areas:
            if area_name in stored_away:
                restored = AwayPriorState.from_dict(stored_away[area_name])
                # Downtime isn't away time: credit nothing for it (#891).
                restored.last_tick = None
                self._away_priors[area_name] = AwayPrior(restored)

    async def async_save_away_priors(self) -> None:
        """Persist the learned away priors via the HA storage helper."""
        if not self._coordinator.can_save:
            return
        await self._store.async_save(
            self._coordinator.by_area_id(
                {n: learner.state.to_dict() for n, learner in self._away_priors.items()}
            )
        )

    async def async_save_context(self) -> None:
        """Persist the house-wide context, keyed by each area's id (#690)."""
        if not self._coordinator.can_save:
            return
        await self.context.async_save(self._coordinator.area_statistics_keys())

    def record(self, area_name: str, area: Area, now: datetime, *, away: bool) -> None:
        """Feed this tick into the area's away prior.

        Args:
            area_name: The area.
            area: The area itself, for its motion.
            now: The tick.
            away: Whether the house reads away for the probability.
        """
        # The area's away prior (#584), learned over the time the phones
        # (or the away entity) said away, before motion overrides it, from
        # motion alone (bridged by the motion timeout): a TV on a timer
        # mustn't teach the room it's occupied while everyone is out.
        if _motion_active(area):
            self._last_area_motion[area_name] = now
        last_motion = self._last_area_motion.get(area_name)
        moving = last_motion is not None and (
            (now - last_motion).total_seconds() <= area.config.sensors.motion_timeout
        )
        self._away_priors.setdefault(area_name, AwayPrior()).observe(
            now=now, away=self.anyone_home() == "away", present=moving, engaged=away
        )

    def observe_context(
        self,
        now: datetime,
        *,
        latest: Mapping[str, bool],
        observed: Mapping[str, bool],
    ) -> None:
        """Feed this tick into the house-wide context (#690).

        Read on the next tick: an area's factor comes from its previous
        cell, so nothing decided this tick feeds back into its context.

        Args:
            now: The tick.
            latest: Each area's latest ground-truth label.
            observed: Each area's observed flag this tick.
        """
        labels = {
            name: latest[name] for name in self._coordinator.areas if name in latest
        }
        if not labels:
            return
        # The house's state as the probability sees it: people moving about
        # count as home whatever the phones say (away, or nobody tracked).
        if self.away(now):
            home: Home = "away"
        elif self.anyone_home() == "unknown" and not self._override.overridden(now):
            home = "unknown"
        else:
            home = "home"
        self.context.observe(
            now,
            labels=labels,
            observed=observed,
            adjacency=self._coordinator.transitions.snapshot.adjacency_index,
            home=home,
            stat_key=HOUSE_STATISTICS_KEY,
        )

    def forget(self, area_name: str) -> None:
        """Drop the area's learned away prior (a learning reset, #1208)."""
        _ = self._away_priors.pop(area_name, None)

    def away_prior_for(self, area_name: str) -> AwayPrior | None:
        """The area's away-prior learner, if it has ticked."""
        return self._away_priors.get(area_name)

    def prior_in_force(
        self, area_name: str, home_prior: float, threshold: float | None = None
    ) -> float:
        """An area's prior right now.

        Its away prior while the house is away (#584). Otherwise its learned
        prior shifted by what its current house-wide context has shown
        (#690): no shift until the area has a day of counted context, and
        never raised to the area's threshold.

        Args:
            area_name: The area.
            home_prior: Its learned prior.
            threshold: The area's occupancy threshold, which a raise stops
                short of.
        """
        if self.away():
            learner = self._away_priors.get(area_name) or AwayPrior()
            return learner.value(home_prior)
        offset = self.context.factor_for(area_name)
        if offset == 0.0:
            return home_prior
        shifted = max(MIN_PRIOR, min(MAX_PRIOR, sigmoid(logit(home_prior) + offset)))
        if offset > 0 and threshold is not None:
            # Context alone must never hold an empty room occupied: raised,
            # the prior stops short of the threshold, as prior floors do
            # (#435). Whether someone is still there is for the evidence
            # (and sojourn) to say. A learned prior already above that line
            # isn't lowered here, just not raised further.
            ceiling = max(home_prior, threshold - PRIOR_FLOOR_THRESHOLD_MARGIN)
            shifted = min(shifted, ceiling)
        return shifted

    async def async_refresh_away_spans(self) -> None:
        """Load when the away-mode entity was on, for the one-time seed (#584).

        Only the seed of history from before statistics reads these spans.
        Live prior learning leaves out the same thing, time the away-mode
        entity is on (:meth:`away_entity_on`); everyday outings the phones
        report stay in the prior. The away prior (``learning.away.AwayPrior``)
        learns from the phones. Any state other than ``on`` (including
        ``unavailable``) counts as home, as it does for health alerts. A
        recorder failure leaves the spans empty, which is today's behaviour.
        """
        entity_id = self._coordinator.integration_config.away_mode_entity
        if not entity_id:
            self.away_spans = []
            return
        # Lazy import: recorder history is only needed with an away entity.
        from homeassistant.components.recorder.history import get_significant_states  # noqa: PLC0415
        from homeassistant.helpers.recorder import get_instance  # noqa: PLC0415

        end = dt_util.utcnow()
        start = end - timedelta(days=DEFAULT_LOOKBACK_DAYS)
        try:
            history = await get_instance(self._coordinator.hass).async_add_executor_job(
                lambda: get_significant_states(
                    self._coordinator.hass,
                    start,
                    end,
                    [entity_id],
                    minimal_response=False,
                )
            )
        except (HomeAssistantError, OSError, RuntimeError) as err:
            _LOGGER.debug("Could not read away-mode history: %s", err)
            self._coordinator.analysis_problems.append("the away-mode history")
            self.away_spans = []
            return
        # ``minimal_response=False`` returns full State objects.
        states = sorted(
            cast("list[State]", (history or {}).get(entity_id, [])),
            key=lambda st: st.last_changed,
        )
        spans: list[tuple[datetime, datetime]] = []
        for current, following in zip(states, [*states[1:], None], strict=True):
            if current.state != STATE_ON:
                continue
            span_end = following.last_changed if following is not None else end
            spans.append((current.last_changed, span_end))
        self.away_spans = spans

    def mark_published(self, now: datetime) -> None:
        """Note the house's state and context as this refresh publishes them."""
        self._published_away = self.away(now)
        self._published_shifts = self._context_shifts()

    def changed_since_published(self, now: datetime) -> bool:
        """Whether priors have changed since then with no sensor event.

        The house reading away (or no longer), or an area's context shift
        changing (a neighbour band ticking over). While it stays away,
        context isn't applied, so its changes don't count.
        """
        away = self.away(now)
        return away != self._published_away or (
            not away and self._context_shifts_changed()
        )

    def _context_shifts(self) -> dict[str, float]:
        """Each area's current context shift, rounded, for change detection."""
        return {
            name: round(self.context.factor_for(name), 3)
            for name in self._coordinator.areas
        }

    def _context_shifts_changed(self) -> bool:
        """Whether any area's context shift differs from the last published.

        An area missing from either side counts as no shift, so a house
        whose areas have no counted context yet never triggers a refresh.
        """
        current = self._context_shifts()
        published = self._published_shifts
        return any(
            current.get(name, 0.0) != published.get(name, 0.0)
            for name in current.keys() | published.keys()
        )
