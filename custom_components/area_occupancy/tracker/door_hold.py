"""Closed-door hold: a room with one way in stays occupied while it is shut (#558).

Motion sensors lose people who keep still: someone in the bath or shower
looks like an empty room once the PIR stops seeing them. If the room has
one way in and its door has stayed shut since someone was seen inside,
they can't have left. This is what Wasp in Box did, as a virtual motion
sensor; here it is a floor on the area's probability instead, so it isn't
learned from as if it were real motion and isn't capped by a weight.

A closed door says nothing about *who* is behind it, so the hold only arms
on evidence that someone is there, and prefers a lost hold to a false one:

* **Arm** when the door closes after motion started *while it was open*
  (someone came in and shut it behind them: the PIR only sees them once they
  are inside), or while a stronger current signal confirms someone is in the
  room (an mmWave presence sensor, media, an appliance, power draw...). Motion
  while the door is already shut arms it as well.
* **Do not arm** when the PIR was already on before the door opened and is
  merely still on after it closes: that is as likely to be someone leaving,
  trailing off over the sensor's off-delay. It arms later only if the PIR
  clears and then fires again (someone is moving about inside), stays on for
  longer than its own clear time after the close (#868, see
  :func:`clear_time`), or a stronger signal confirms.
* **Release** as soon as any door opens.
* **Expire** ``max_hold`` after the last motion seen behind the closed
  door (0: never, as Wasp in Box's maximum duration); the floor then fades
  towards the prior over the area's half-life instead of snapping off.

``motion_window`` is the area's motion timeout: how recent the motion that
started while the door was open must be when the door closes.

While held the probability is floored at ``GROUND_TRUTH_ACTIVE_FLOOR``
(75%, the motion floor), or just above the area's threshold if that is
higher, so a held room always reads as occupied.

Whether a room has one way in is a fact about the house, so it is a
per-area setting (``closed_door_hold``), not something learned.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
from typing import Any, cast

from ..const import DEFAULT_WASP_MAX_DURATION, GROUND_TRUTH_ACTIVE_FLOOR
from ..data.entity_type import InputType
from ..learning.intervals import is_active_state, is_valid_state
from ..time_utils import ensure_utc_datetime
from ..utils import clamp_probability, logit

# Input types that, while active, say more about someone being in the room
# right now than a PIR that has gone quiet: they can confirm a hold on their
# own. Environmental readings (humidity, temperature, CO2...) are left out:
# they lag, so they can't tell someone leaving a steamy room from someone
# staying in it. An mmWave presence sensor is a motion-type entity with the
# ``presence`` device class and is added alongside these by ``DoorHolds``.
# Carried devices are left out: a phone left behind a shut door isn't someone.
DOOR_HOLD_CONFIRMING_TYPES: frozenset[InputType] = frozenset(
    {
        InputType.MEDIA,
        InputType.APPLIANCE,
        InputType.POWER,
        InputType.WIFI_CLIENTS,
        InputType.BUTTON,
        InputType.CUSTOM_BINARY,
        InputType.CUSTOM_NUMERIC,
    }
)
# Logits above the threshold the hold sits at when the threshold is above
# the 75% floor (so floating point can't land it a hair under).
HOLD_THRESHOLD_MARGIN = 0.05
# Half-lives after which a fading hold is dropped (2^-6: under 2% left).
FADE_HALF_LIVES = 6
# A PIR's clear time is learned from this many of its latest "on" runs, and
# needs at least ``CLEAR_TIME_MIN_RUNS``. Shorter runs than
# ``CLEAR_TIME_MIN_RUN`` seconds are blips, which would pull it too low.
CLEAR_TIME_RUNS = 50
CLEAR_TIME_MIN_RUNS = 20
CLEAR_TIME_RECENT_RUNS = 5
CLEAR_TIME_MIN_RUN = 5.0
# Seconds past its clear time a PIR must stay on after the close (#868).
CLEAR_TIME_MARGIN = 5.0


def _safe_half_life(value: float) -> float:
    """The fade half-life, at least a second; a non-finite value fades fast."""
    return max(value, 1.0) if math.isfinite(value) else 1.0


def hold_logit(threshold: float) -> float:
    """The logit a held room is floored at."""
    return max(
        logit(GROUND_TRUTH_ACTIVE_FLOOR),
        logit(clamp_probability(threshold)) + HOLD_THRESHOLD_MARGIN,
    )


def clear_time(
    rows: Iterable[tuple[datetime, str]], active_states: Collection[str]
) -> float | None:
    """How long a motion sensor stays on after its last trigger, in seconds.

    A single trigger gives a sensor's shortest run, so this is a low (10th)
    percentile of its latest runs, and no less than the shortest of the last
    few, so that a longer off-delay set on the sensor is taken up quickly.
    Erring high only loses a hold. Only whole runs count (quiet, on, quiet):
    one cut off by ``unavailable``, ``unknown`` or the start of the history
    would read short.

    Args:
        rows: The sensor's recorded ``(time, state)`` changes, oldest first.
        active_states: The states that count as on.

    Returns:
        The clear time, or None with too few runs to say.
    """
    runs: list[float] = []
    quiet = False
    since: datetime | None = None
    for at, state in rows:
        if not is_valid_state(state):
            quiet, since = False, None
        elif is_active_state(state, active_states):
            if quiet:
                quiet, since = False, at
        else:
            if since is not None:
                length = (at - since).total_seconds()
                if length >= CLEAR_TIME_MIN_RUN:
                    runs.append(length)
            quiet, since = True, None
    runs = runs[-CLEAR_TIME_RUNS:]
    if len(runs) < CLEAR_TIME_MIN_RUNS:
        return None
    low = sorted(runs)[math.ceil(len(runs) / 10) - 1]
    return max(low, min(runs[-CLEAR_TIME_RECENT_RUNS:]))


@dataclass
class DoorHoldState:
    """One area's hold state (persisted, so a restart keeps a hold)."""

    # Set while held: the last motion seen behind the closed door (or the
    # arming time), which ``max_hold`` counts from.
    held_from: datetime | None = None
    # When the current hold began (motion renews ``held_from``, not this);
    # shown by the Wasp in Box sensor (#705).
    held_since: datetime | None = None
    # Set while fading after ``max_hold``: when the fade began.
    fade_from: datetime | None = None
    # The doors' state at the previous observation (None: not seen yet).
    doors_open: bool | None = None
    # Whether motion was on at the previous observation (for rising edges).
    motion_on_previous: bool | None = None
    # Which motion sensors were on at the previous observation, when the
    # caller says (None: not known), so one starting while another is
    # already on still counts as motion starting.
    motion_active: list[str] | None = None
    # Whether a stronger signal was on at the previous observation.
    presence_on_previous: bool | None = None
    # When motion last started while a door was open (cleared on opening and
    # on closing): someone arriving through the door.
    motion_rising_at: datetime | None = None
    # After a door closed with the PIR already on and no arrival seen:
    # ``"trailing"`` while it is still on, ``"cleared"`` once it has gone off
    # (fresh motion then arms). None otherwise.
    awaiting: str | None = None
    # When the doors last shut with a PIR "trailing": PIRs still on are timed
    # from here (only while ``awaiting`` is "trailing"). Not persisted: after
    # a restart the door may have been open.
    closed_at: datetime | None = None
    # Whether the hold has been confirmed since the door shut: motion
    # started behind the shut door, or a stronger signal said someone is
    # there. A hold armed only by "motion started while it was open, then
    # it shut" is not: that is also someone shutting the door on their way
    # out, with the PIR trailing off (#866).
    confirmed: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "held_from": self.held_from.isoformat() if self.held_from else None,
            "held_since": self.held_since.isoformat() if self.held_since else None,
            "fade_from": self.fade_from.isoformat() if self.fade_from else None,
            "doors_open": self.doors_open,
            "motion_on_previous": self.motion_on_previous,
            "motion_active": self.motion_active,
            "presence_on_previous": self.presence_on_previous,
            "motion_rising_at": (
                self.motion_rising_at.isoformat() if self.motion_rising_at else None
            ),
            "awaiting": self.awaiting,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DoorHoldState:
        """Restore from storage; malformed payloads fall back to empty."""

        def _ts(key: str) -> datetime | None:
            raw = data.get(key)
            return ensure_utc_datetime(datetime.fromisoformat(raw)) if raw else None

        try:
            doors_open = data.get("doors_open")
            motion_on = data.get("motion_on_previous")
            presence_on = data.get("presence_on_previous")
            awaiting = data.get("awaiting")
            active = data.get("motion_active")
            return cls(
                motion_active=(
                    [str(e) for e in cast("list[object]", active)]
                    if isinstance(active, list)
                    else None
                ),
                held_from=_ts("held_from"),
                held_since=_ts("held_since"),
                fade_from=_ts("fade_from"),
                doors_open=None if doors_open is None else bool(doors_open),
                motion_on_previous=None if motion_on is None else bool(motion_on),
                presence_on_previous=(
                    None if presence_on is None else bool(presence_on)
                ),
                motion_rising_at=_ts("motion_rising_at"),
                awaiting=awaiting if awaiting in ("trailing", "cleared") else None,
                # Not restored: a restart can't show the door stayed shut
                # while Home Assistant was down, so the hold needs fresh
                # confirmation (#645: a lost hold over a false one).
                confirmed=False,
            )
        except AttributeError, TypeError, ValueError:
            return cls()


class DoorHold:
    """The closed-door hold for one area."""

    def __init__(self, state: DoorHoldState | None = None) -> None:
        """Initialize from persisted state (or empty)."""
        self.state = state or DoorHoldState()

    @property
    def held(self) -> bool:
        """Whether the hold is on (not counting a fade)."""
        return self.state.held_from is not None

    @property
    def waiting_on_trailing(self) -> bool:
        """Whether a PIR staying on could still arm the hold with no event."""
        return self.state.awaiting == "trailing" and self.state.closed_at is not None

    def observe(
        self,
        now: datetime,
        *,
        doors_open: bool | None,
        motion_on: bool,
        motion_window: float,
        max_hold: float,
        fade_half_life: float,
        presence_on: bool = False,
        active_motion: Collection[str] | None = None,
        motion_runs: Mapping[str, tuple[datetime, float]] | None = None,
    ) -> None:
        """Update the hold from the area's doors and motion at ``now``.

        Args:
            now: The observation time.
            doors_open: Whether any of the area's doors is open; None when
                no door is known to be open and at least one reads unknown
                or unavailable. An unreadable door arms nothing and releases
                nothing: a hold already on carries on until it expires.
            motion_on: Whether any of its motion sensors is active.
            motion_window: The area's motion timeout in seconds: motion that
                started while the door was open counts as an arrival if it
                began within this long of the door closing.
            max_hold: Seconds after the last motion the hold lasts; 0 for
                no limit (as Wasp in Box's maximum duration). A negative or
                non-finite value is replaced by the default, never read as
                "no limit".
            fade_half_life: Half-life of the fade after ``max_hold``.
            presence_on: Whether a stronger current signal than the PIR (an
                mmWave presence sensor, media, an appliance, power...)
                confirms someone is in the area.
            active_motion: The motion sensors on now, if known. Motion then
                "starts" when any one of them comes on, even while another
                is already on; otherwise when ``motion_on`` goes from off to
                on.
            motion_runs: For each motion sensor on now whose clear time is
                known: when it came on, and that clear time in seconds.
        """
        now = ensure_utc_datetime(now)
        state = self.state
        if not math.isfinite(motion_window):
            motion_window = 0.0
        if not math.isfinite(max_hold) or max_hold < 0:
            max_hold = float(DEFAULT_WASP_MAX_DURATION)
        fade_half_life = _safe_half_life(fade_half_life)
        # A timestamp after "now" (a restored state, or the clock moving back)
        # must not stretch a hold: count from now instead.
        for name in (
            "held_from",
            "held_since",
            "fade_from",
            "motion_rising_at",
            "closed_at",
        ):
            stamp = getattr(state, name)
            if stamp is not None and stamp > now:
                setattr(state, name, now)
        motion_rising = motion_on and state.motion_on_previous is not True
        if active_motion is not None:
            active = sorted(set(active_motion))
            if state.motion_active is not None:
                motion_rising = bool(set(active) - set(state.motion_active))
            state.motion_active = active
        if doors_open is None:
            # Nothing known about the doors: keep what we have. The pending
            # arrival is dropped (we can't tell it from a departure now) but
            # ``awaiting`` stays, so a trailing PIR can't arm once they read
            # closed again.
            state.motion_on_previous = motion_on
            state.presence_on_previous = presence_on
            state.motion_rising_at = None
            state.closed_at = None
            self._expire(now, max_hold, fade_half_life)
            return
        just_closed = state.doors_open is True and not doors_open
        just_opened = state.doors_open is not True and doors_open
        presence_rising = presence_on and state.presence_on_previous is not True
        state.doors_open = doors_open
        state.motion_on_previous = motion_on
        state.presence_on_previous = presence_on
        if just_opened:
            state.motion_rising_at = None
            state.awaiting = None
        if doors_open:
            if motion_rising:
                state.motion_rising_at = now
            state.held_from = None
            state.held_since = None
            state.fade_from = None
            state.confirmed = False
            return
        arm = False
        # Whether this arming is evidence that someone is behind the shut
        # door, rather than only someone having come through it.
        confirms = False
        if just_closed:
            arrived = (
                state.motion_rising_at is not None
                and (now - state.motion_rising_at).total_seconds() <= motion_window
            )
            state.motion_rising_at = None
            if arrived or presence_on:
                arm = True
                confirms = presence_on
                state.awaiting = None
            elif motion_on:
                state.awaiting = "trailing"
                state.closed_at = now
        elif state.awaiting == "trailing":
            # Another sensor starting behind the shut door is someone inside;
            # the one still on from before the door shut is not.
            if presence_on or motion_rising or self._outlasted(now, motion_runs):
                arm = True
                confirms = True
            elif not motion_on:
                state.awaiting = "cleared"
        elif state.awaiting == "cleared":
            arm = presence_on or motion_rising
            confirms = arm
        elif motion_on or presence_rising:
            # Motion renews the hold (max_hold counts from the last motion);
            # a stronger signal arms it once, when it comes on, so a TV left
            # on behind a closed door does not hold the room for ever.
            arm = True
            confirms = motion_rising or presence_rising or presence_on
        if arm:
            expired = (
                state.held_from is not None
                and max_hold > 0
                and (now - state.held_from).total_seconds() >= max_hold
            )
            if state.held_from is None or expired:
                # A new hold, including one arming after the last ran out
                # unobserved (a restart past its deadline).
                state.held_since = now
                state.confirmed = False
            state.confirmed = state.confirmed or confirms
            state.held_from = now
            state.fade_from = None
            state.awaiting = None
        self._expire(now, max_hold, fade_half_life)

    def _outlasted(
        self, now: datetime, motion_runs: Mapping[str, tuple[datetime, float]] | None
    ) -> bool:
        """Whether a PIR on since before the close has outstayed its clear time.

        Someone who left can't keep it on that long after the door shut.
        """
        closed = self.state.closed_at
        if closed is None or not motion_runs:
            return False
        elapsed = (now - closed).total_seconds()
        return any(
            since <= closed and elapsed > clear + CLEAR_TIME_MARGIN
            for since, clear in motion_runs.values()
        )

    def _expire(self, now: datetime, max_hold: float, fade_half_life: float) -> None:
        """End a hold that ran past ``max_hold`` and drop a finished fade."""
        state = self.state
        if (
            state.held_from is not None
            and max_hold > 0
            and (now - state.held_from).total_seconds() >= max_hold
        ):
            # Fade from the moment the hold ran out, not from this tick.
            state.fade_from = state.held_from + timedelta(seconds=max_hold)
            state.held_from = None
            state.held_since = None
        if (
            state.fade_from is not None
            and (now - state.fade_from).total_seconds()
            >= FADE_HALF_LIVES * fade_half_life
        ):
            state.fade_from = None
        if state.held_from is None and state.fade_from is None:
            # Nothing held or fading: the next hold starts unconfirmed.
            state.confirmed = False

    def floor_logit(
        self,
        now: datetime,
        *,
        bias: float,
        threshold: float,
        fade_half_life: float,
    ) -> float | None:
        """The logit the area's probability is floored at, or None.

        Held: :func:`hold_logit`. Fading: that level decaying towards
        ``bias`` (the prior's logit) with ``fade_half_life``, as evidence
        decays. Otherwise None.
        """
        state = self.state
        target = hold_logit(threshold)
        if state.held_from is not None:
            return target
        if state.fade_from is None:
            return None
        elapsed = max((ensure_utc_datetime(now) - state.fade_from).total_seconds(), 0)
        if target <= bias:
            return None
        left: float = 0.5 ** (elapsed / _safe_half_life(fade_half_life))
        return bias + (target - bias) * left
