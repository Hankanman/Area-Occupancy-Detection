"""Decay model for Area Occupancy Detection."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
import logging

from homeassistant.util import dt as dt_util

from ..time_utils import parse_time, to_local, to_utc
from .purpose import Purpose, get_purpose

_LOGGER = logging.getLogger(__name__)


class Decay:
    """Decay model for Area Occupancy Detection."""

    def __init__(
        self,
        half_life: float,
        is_decaying: bool = False,
        decay_start: datetime | None = None,
        purpose: str | None = None,
        sleep_start: str | None = None,
        sleep_end: str | None = None,
        sleep_override_provider: Callable[[], bool | None] | None = None,
    ) -> None:
        """Initialize the decay model.

        Args:
            half_life: Purpose-based half-life in seconds.
            is_decaying: Whether decay is currently active.
            decay_start: When decay began. Defaults to current time if None.
            purpose: Area purpose string.
            sleep_start: Sleep start time string (HH:MM:SS).
            sleep_end: Sleep end time string (HH:MM:SS).
            sleep_override_provider: Zero-arg callable returning the
                *current* sleep state of the area's own Sleep Presence
                sensor: True (asleep), False (awake), or None (no sleep
                sensor / its state is unknown or unavailable). Decay has no
                hass access, so the caller injects it. It is called fresh
                on every half-life calculation, so the result tracks live
                state instead of whatever it was when this Decay was
                constructed. A non-None result takes priority over the
                sleep_start/sleep_end clock window; None falls back to the
                clock window.
        """
        # Ensure decay_start is timezone-aware
        if decay_start is not None:
            self.decay_start = to_utc(decay_start)
        else:
            self.decay_start = dt_util.utcnow()

        self._base_half_life = half_life
        self.is_decaying = is_decaying
        self._purpose = get_purpose(purpose) if purpose is not None else None
        self.sleep_start = sleep_start
        self.sleep_end = sleep_end
        self.sleep_override_provider = sleep_override_provider
        # Adjacent-areas Phase 4 multiplier — coordinator sets it per
        # tick to stretch the effective half-life when this entity's
        # area has silent adjacent neighbours. Defaults to 1.0 (no
        # change). Multiplies the purpose/sleep-resolved half-life.
        self._modifier_factor: float = 1.0
        # A presence sensor (mmWave and the like) holds "on" while someone
        # is there, so its turning off is itself the room emptying: its
        # evidence fades over this half-life instead of the room's, when
        # the coordinator sets it (#697). None leaves the room's.
        self._release_half_life: float | None = None
        # The half-life the decay so far ran at. The sleep window's edges and
        # a sleep sensor change the half-life with no setter to catch it, so
        # reads re-base against this and ``tick`` keeps the progress (#889).
        self._last_half_life: float | None = None

    @property
    def ran_at_half_life(self) -> float | None:
        """The half-life the decay so far ran at, if a tick has recorded one."""
        return self._last_half_life

    def carry_half_life_from(self, other: Decay) -> None:
        """Take the half-life another decay ran at: a settings refresh (#889).

        The refresh copies the start and state; without this, a sleep switch
        not yet ticked would lose its re-base.
        """
        self._last_half_life = other.ran_at_half_life

    @property
    def purpose(self) -> Purpose | None:
        """Return the resolved Purpose instance, or None."""
        return self._purpose

    def _ran_at(self) -> float:
        """The half-life the decay so far ran at.

        Usually the one in force, but a sleep switch since the last tick has
        already changed that; re-basing from it would lose the switch (#889).
        """
        return (
            self._last_half_life if self._last_half_life is not None else self.half_life
        )

    def _keep_progress(self, old_half_life: float) -> None:
        """Keep the decay made so far across a half-life change.

        ``decay_factor`` divides the whole elapsed time by the current
        half-life, so while decaying, ``decay_start`` is moved to keep the
        decay made so far (in half-lives) unchanged; the new half-life
        applies from now on. Otherwise a change would re-scale the entire
        decay retroactively and the factor would jump.
        """
        new_half_life = self.half_life
        self.decay_start = self._start_for(new_half_life, old_half_life)
        self._last_half_life = new_half_life

    def _start_for(self, half_life: float, old_half_life: float | None) -> datetime:
        """``decay_start`` re-based so the decay made at ``old_half_life`` stays.

        Unchanged when not decaying, before the decay has started, or when
        there's no change to re-base across.
        """
        if (
            not self.is_decaying
            or old_half_life is None
            or old_half_life <= 0
            or half_life <= 0
            or half_life == old_half_life
        ):
            return self.decay_start
        now = dt_util.utcnow()
        elapsed = (now - self.decay_start).total_seconds()
        if elapsed <= 0:
            return self.decay_start
        return now - timedelta(seconds=elapsed * half_life / old_half_life)

    @property
    def release_half_life(self) -> float | None:
        """The presence sensor's release half-life, if it has one (#697)."""
        return self._release_half_life

    @release_half_life.setter
    def release_half_life(self, value: float | None) -> None:
        """Set it from now on, keeping any decay made so far."""
        if value == self._release_half_life:
            return
        old_half_life = self._ran_at()
        self._release_half_life = value
        self._keep_progress(old_half_life)

    def set_modifier_factor(self, factor: float) -> None:
        """Set a multiplier that stretches the half-life.

        Nothing sets it since the adjacency decay modifier was retired
        (#690); it stays 1.0 until a learner (sojourn) needs it. Clamped to
        ``[1.0, +inf)``: a factor below 1 would speed decay.

        A change applies from now on, keeping the decay made so far
        (``_keep_progress``); otherwise the factor would jump up or down on
        every tick the neighbours' probabilities moved.
        """
        new_factor = max(1.0, float(factor))
        if new_factor == self._modifier_factor:
            return
        old_half_life = self._ran_at()
        self._modifier_factor = new_factor
        self._keep_progress(old_half_life)

    @property
    def modifier_factor(self) -> float:
        """Current decay-modifier multiplier (1.0 = no change)."""
        return self._modifier_factor

    @property
    def half_life(self) -> float:
        """Return the effective half-life based on purpose, sleep window, and modifier."""
        base = self._resolve_purpose_half_life() * self._modifier_factor
        if self._release_half_life is not None:
            return min(base, self._release_half_life)
        return base

    def _resolve_purpose_half_life(self) -> float:
        """Return the half-life before the adjacency modifier is applied."""
        # If no purpose or purpose has no awake_half_life, use base half-life
        if self._purpose is None or self._purpose.awake_half_life is None:
            return self._base_half_life

        # A user-configured half-life overrides the sleep/awake switching:
        # the awake_half_life alternative only applies when the half-life
        # is the purpose's own default (#481).
        if self._base_half_life != self._purpose.half_life:
            return self._base_half_life

        # The area's own Sleep Presence sensor, when it reports a definite
        # on/off, takes priority over the clock window. Resolved via a live
        # callable on every calculation, never frozen at construction time.
        if self.sleep_override_provider is not None:
            override = self.sleep_override_provider()
            if override is not None:
                if override:
                    return self._base_half_life
                return self._purpose.awake_half_life
            # None (no sensor / unknown / unavailable): fall through to the
            # clock-based window below.

        # If sleep times are not configured, use base half-life
        if not self.sleep_start or not self.sleep_end:
            return self._base_half_life

        try:
            # Parse sleep times
            now = to_local(dt_util.utcnow())
            start_time = parse_time(self.sleep_start)
            end_time = parse_time(self.sleep_end)
            if start_time is None or end_time is None:
                raise ValueError("Unreadable sleep window")  # noqa: TRY301 logged below

            current_time = now.time()

            # Not ``is_night``: here the end second is inside, and a window
            # whose ends are equal is that one instant.
            is_sleeping = False
            if start_time <= end_time:
                # Same day window (e.g., 13:00 to 15:00)
                is_sleeping = start_time <= current_time <= end_time
            else:
                # Overnight window (e.g., 23:00 to 07:00)
                is_sleeping = current_time >= start_time or current_time <= end_time

            if is_sleeping:
                # Use the configured half-life (should be high for sleeping)
                return self._base_half_life
        except ValueError, TypeError:
            _LOGGER.exception("Error calculating half-life for sleeping purpose")
            return self._base_half_life

        # Outside sleep window, use the purpose's awake half-life
        return self._purpose.awake_half_life

    @property
    def decay_factor(self) -> float:
        """Freshness of last motion edge ∈[0,1].

        This is a pure read-only property that calculates the decay factor
        without modifying state. Use tick() to update state based on the
        decay factor.

        Returns:
            1.0 if not decaying or decay_start is in the future
            0.0 if half_life is invalid (zero or negative)
            Calculated factor otherwise (0.0 to 1.0)
        """
        if not self.is_decaying:
            return 1.0

        # Across a sleep-window edge or a sleep sensor change, keep the decay
        # made so far rather than re-scale it all (#889). Read-only: ``tick``
        # makes it stick.
        start = self._start_for(self.half_life, self._last_half_life)
        age = (dt_util.utcnow() - start).total_seconds()

        # Handle negative age (decay_start in future) - no decay has occurred yet
        if age < 0:
            return 1.0

        # Handle zero or negative half_life - prevent division by zero
        if self.half_life <= 0:
            _LOGGER.warning(
                "Invalid half_life value %s detected, treating as immediate decay",
                self.half_life,
            )
            return 0.0

        factor = float(0.5 ** (age / self.half_life))
        # Return 0.0 when factor drops below practical threshold
        if factor < 0.05:
            return 0.0
        return factor

    def tick(self) -> float:
        """Update decay state and return current decay factor.

        This method should be called periodically (e.g., by the decay timer)
        to update the decay state. It stops decay when the factor drops below
        the practical threshold (5%) or when half_life is invalid.

        Returns:
            The current decay factor (0.0 to 1.0)
        """
        half_life = self.half_life
        if self._last_half_life is not None and half_life != self._last_half_life:
            self._keep_progress(self._last_half_life)
        self._last_half_life = half_life
        factor = self.decay_factor

        # Stop decay if factor has reached practical zero or half_life is invalid
        if self.is_decaying and factor <= 0.0:
            self.is_decaying = False

        return factor

    def start_decay(self, delay: float = 0.0) -> None:
        """Begin decay **only if not already running**.

        Args:
            delay: Seconds the evidence still counts in full before it
                starts to fade (a PIR sensor's motion timeout). Until then
                ``decay_factor`` is 1.0.
        """
        if not self.is_decaying:
            self.is_decaying = True
            self.decay_start = dt_util.utcnow() + timedelta(seconds=max(delay, 0.0))
            self._last_half_life = self.half_life

    def stop_decay(self) -> None:
        """Stop decay **only if already running**."""
        if self.is_decaying:
            self.is_decaying = False
