"""The room tracker: is anyone still in this room? (#743, #734).

Plain English first. A room's sensors tell us when someone moves, not
whether anyone is there: a sleeper, a reader or someone in the shower goes
quiet while still in the room, and a TV on a timer or a stray PIR trigger
makes an empty room look busy. The half-life decay answered "how long has
it been quiet?" with one fixed curve per room. The room tracker instead
keeps track of the room itself, the way a person would: someone came in, so
the room is occupied until they are seen leaving; a quiet night after
someone went to bed is a sleeper, not an empty room.

How it works (the sojourn model, for the technically curious)
-------------------------------------------------------------

Each room is a small hidden-state model, stepped every ``STEP_SECONDS``:

* **States.** ``ACTIVE`` (someone there and moving), ``STILL`` (someone
  there, quiet: reading, asleep, in the shower), ``EMPTY``, and ``PHANTOM``
  (empty, but a sensor is going off anyway: a pet, a curtain, a TV on a
  timer). The room is occupied in ``ACTIVE`` and ``STILL``.
* **Changes happen at a way in or out.** Someone arriving or leaving shows
  as a door opening or an adjacent room lighting up (the *signal*). It
  only counts when the room's own sensors were active in the last
  ``GATE_SECONDS``: leaving means moving to the door, arriving means moving
  once through it, and someone walking past outside while you sit still
  changes nothing. A still person can't leave without moving first, and
  nobody arrives already still. A phantom comes and goes without a signal
  but never becomes a person or sits still.
* **What the sensors say.** Every motion sensor (PIR or presence/mmWave)
  and media player is its own channel, with its own chance of turning on
  in each state, by night and day and by whether it was on the step before
  (activity comes in bursts). That is how a room learns that its mmWave
  holds a sleeper while its PIR doesn't, or that its TV runs on with nobody
  there.

The belief over the four states is updated causally (forward filtering) at
every step; P(occupied) is ``P(ACTIVE) + P(STILL)``.
An unavailable channel is unknown, not off, unless it was on just before
(``DROPPED_SECONDS``).

Where the numbers come from
---------------------------

**Defaults** are fitted once, offline, from the development harness's
simulated households, where the truth is known
(``scripts/fit_tracker_defaults.py``), and shipped in
``room_tracker_defaults.json``: transitions by room purpose group
(sleeping, passageway, bathroom, other) and emissions by sensor kind (PIR, presence,
media). **Each home then adapts them** once a day, on the last
``HISTORY_DAYS`` of its own steps, by expectation-maximisation pulled
towards the defaults (a MAP fit). There are no labels in a real home, so
the fit uses only the moments the room is known to be empty from hindsight
(:func:`empty_labels`): a gap between two visits that started with someone
coming in and ended with someone leaving, or hours of complete silence.
Those were right 79-100% of the time in the harness households.

Until a room has ``ENGAGE_DAYS`` of history, and while it is stuck on (it
calls the room occupied through most of its long silences,
:func:`run_adapt`), the area keeps the half-life decay: the cold-start
curve and the fallback.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from functools import cache
from itertools import pairwise
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np

from ..const import DECAY_INTERVAL
from ..learning.likelihood_statistics import rekey
from ..time_utils import ensure_utc_datetime, to_local

#: One step of the tracker: the coordinator's tick.
STEP_SECONDS = float(DECAY_INTERVAL)

#: States.
ACTIVE, STILL, EMPTY, PHANTOM = 0, 1, 2, 3
STATES = 4
#: The belief before anything is known.
INITIAL_BELIEF = (0.25, 0.25, 0.45, 0.05)

#: Sensor kinds (emissions are learned per kind) and room purpose groups
#: (transitions are learned per group).
KIND_PIR = "pir"
KIND_PRESENCE = "presence"
KIND_MEDIA = "media"
KINDS = (KIND_PIR, KIND_PRESENCE, KIND_MEDIA)
GROUP_SLEEPING = "sleeping"
GROUP_PASSAGEWAY = "passageway"
#: Short visits with long still spells (a shower, a bath).
GROUP_BATHROOM = "bathroom"
GROUP_OTHER = "other"

# --- The signal ------------------------------------------------------------

#: A door opening or a neighbour lighting up counts for this long.
SIGNAL_SECONDS = 120.0
#: When the room goes quiet, a signal from this long before...
ONSET_BACK_SECONDS = 120.0
#: ...to this long after counts as someone leaving (people often sit still
#: before they get up and go, so the neighbour lights up after the room's
#: own sensors have gone quiet).
ONSET_AFTER_SECONDS = 180.0
#: A signal counts only if the room's own sensors were active this recently.
GATE_SECONDS = 120.0

_SIGNAL_STEPS = round(SIGNAL_SECONDS / STEP_SECONDS)
_ONSET_BACK_STEPS = round(ONSET_BACK_SECONDS / STEP_SECONDS)
_ONSET_AFTER_STEPS = round(ONSET_AFTER_SECONDS / STEP_SECONDS)
_GATE_STEPS = round(GATE_SECONDS / STEP_SECONDS)
#: Steps of history the signal at one step depends on.
SIGNAL_WINDOW_STEPS = _ONSET_AFTER_STEPS + _ONSET_BACK_STEPS + 1

# --- Transitions -------------------------------------------------------------

#: Fixed transitions, per step. A phantom never sits still or becomes a
#: person without a signal; nobody arrives already still.
_NEVER = 1e-7
#: Without a signal: departures, arrivals and a still person leaving are
#: rare. Starting values, learned (with a prior) from there.
_QUIET_LEAVE = 1e-4
_QUIET_ENTER = 1e-5
_QUIET_STILL_LEAVE = 1e-6

#: Expectation-maximisation.
FIT_ITERATIONS = 8  # the first fit
FIT_WARM_ITERATIONS = 2  # each day after, from yesterday's values
#: Pseudo-steps of prior weight towards the starting values, per row and
#: per emission cell, in the offline (truth) fit and the home's MAP fit.
TRAIN_TRANSITION_PRIOR = 1000.0
ADAPT_TRANSITION_PRIOR = 2000.0
ADAPT_EMISSION_PRIOR = 2000.0
#: Hindsight labels clamp the other states by this factor while fitting.
_CLAMP = 1e-6

# --- History and engagement ----------------------------------------------

HISTORY_DAYS = 14
ENGAGE_DAYS = 7
#: Stuck on: the causal output calls the room occupied through more than
#: this share of the past week's long silences (every channel quiet for
#: ``QUIET_EMPTY_HOURS``, or ``QUIET_EMPTY_HOURS_SLEEPING`` in a sleeping
#: room when the silence touches the sleep window). Those are mostly real emptiness (79-100% on the harness), so a
#: working tracker sits well under half of it and a stuck one near all of
#: it. Agreement with the other hindsight labels isn't the test: in some
#: rooms they are only 74-87% right, so a perfect tracker could fail it.
STUCK_SHARE = 0.5
#: An engaged room falls back to decay only after being stuck on at this
#: many daily fits in a row, so one odd week doesn't flip it back and forth.
STUCK_DAYS_TO_DISENGAGE = 2
#: A gap between looks longer than this (a restart) counts as an edge on
#: the step after it: a door may have opened unseen.
MAX_GAP_SECONDS = 60.0
#: In a room with no door sensor, its motion sensors coming on after this
#: long quiet count as an edge (#777): nothing else can say someone came in,
#: and without a cue an arrival is explained as a phantom. It counts in a
#: passageway with a door sensor too, while an adjacent room is active (#1070).
ONSET_QUIET_SECONDS = 60.0
_ONSET_QUIET_STEPS = round(ONSET_QUIET_SECONDS / STEP_SECONDS)
#: A sensor that can't be read, but was on this recently, counts as off rather
#: than unknown: one dropping in and out must not hold an empty room on.
DROPPED_SECONDS = 600.0
_HISTORY_STEPS = round(HISTORY_DAYS * 86400 / STEP_SECONDS)
#: Across a gap the belief is carried through at most a day of steps; the
#: quiet transitions barely move it after that.
_COAST_MAX_STEPS = round(86400 / STEP_SECONDS)
#: A history record marking steps with no observation (a restart).
_BREAK = -1

# --- Hindsight empty labels ----------------------------------------------

#: PIR runs closer than this (and with no way in between) form one visit.
_EPISODE_GAP_STEPS = round(120 / STEP_SECONDS)
#: A visit has at least this many runs, or this much activity.
_EPISODE_MIN_RUNS = 3
_EPISODE_MIN_STEPS = round(60 / STEP_SECONDS)
#: Between two visits, after the first ended with someone leaving and the
#: second began with someone coming in: empty, minus this settle time
#: after the departure...
_SETTLE_STEPS = round(300 / STEP_SECONDS)
#: ...when what is left is at least this long.
_MIN_EMPTY_STEPS = round(600 / STEP_SECONDS)
#: Hours of silence on every channel that mean empty; in a sleeping room a
#: silence touching the sleep window needs the longer time, since a sleeper
#: is still for a night, never this long.
QUIET_EMPTY_HOURS = 3.0
QUIET_EMPTY_HOURS_SLEEPING = 16.0
_QUIET_MARGIN_STEPS = round(1800 / STEP_SECONDS)

_DEFAULTS_FILE = Path(__file__).with_name("room_tracker_defaults.json")


# --- Night -------------------------------------------------------------------


@cache
def parse_time(value: str | None) -> time | None:
    """Parse an ``HH:MM:SS`` config string into a ``time``, or None.

    Cached: it runs for every step (twice), and there are only ever a
    couple of distinct values (the sleep window's ends).
    """
    if not value:
        return None
    try:
        return datetime.strptime(value, "%H:%M:%S").time()
    except TypeError, ValueError:
        return None


def is_night(now: datetime, sleep_start: str | None, sleep_end: str | None) -> bool:
    """Whether ``now`` falls in the configured sleep window (wraps midnight).

    No valid window (missing, unparseable or empty) means never night: the
    distinction would be invented, not learned.
    """
    start, end = parse_time(sleep_start), parse_time(sleep_end)
    if start is None or end is None or start == end:
        return False
    current = to_local(ensure_utc_datetime(now)).time()
    if start < end:
        return start <= current < end
    return current >= start or current < end


def in_sleep_window(
    now: datetime, sleep_start: str | None, sleep_end: str | None
) -> bool:
    """Whether people may be asleep now: always, if no valid window is set."""
    start, end = parse_time(sleep_start), parse_time(sleep_end)
    if start is None or end is None or start == end:
        return True
    return is_night(now, sleep_start, sleep_end)


# --- Parameters ----------------------------------------------------------------


def _fixed_transitions(key: int, *, learn_quiet: bool) -> dict[tuple[int, int], float]:
    """Transitions held fixed in the fit, for a ``(signal, night)`` key.

    ``key`` is ``signal * 2 + night``. With ``learn_quiet``, the quiet
    (no-signal) departures and arrivals are learned rather than fixed.
    """
    fixed = {
        (EMPTY, STILL): _NEVER,
        (PHANTOM, STILL): _NEVER,
        (ACTIVE, PHANTOM): _NEVER,
        (STILL, PHANTOM): _NEVER,
    }
    if key < 2:
        fixed[(PHANTOM, ACTIVE)] = _QUIET_ENTER
        if not learn_quiet:
            fixed[(ACTIVE, EMPTY)] = _QUIET_LEAVE
            fixed[(EMPTY, ACTIVE)] = _QUIET_ENTER
            fixed[(STILL, EMPTY)] = _QUIET_STILL_LEAVE
    return fixed


def initial_transitions() -> np.ndarray:
    """Starting transitions, before any fit: ``(4 keys, STATES, STATES)``."""
    result = np.empty((4, STATES, STATES))
    for key in range(4):
        m = np.zeros((STATES, STATES))
        signal = key >= 2
        m[ACTIVE, STILL] = 0.01
        m[ACTIVE, EMPTY] = 0.2 if signal else _QUIET_LEAVE
        m[STILL, ACTIVE] = 0.002
        m[STILL, EMPTY] = 0.05 if signal else _QUIET_STILL_LEAVE
        m[EMPTY, ACTIVE] = 0.3 if signal else _QUIET_ENTER
        m[EMPTY, PHANTOM] = 0.001
        m[PHANTOM, ACTIVE] = 0.001 if signal else _QUIET_ENTER
        m[PHANTOM, EMPTY] = 0.1
        for (i, j), value in _fixed_transitions(key, learn_quiet=False).items():
            m[i, j] = value
        for i in range(STATES):
            m[i, i] = 1.0 - (m[i].sum() - m[i, i])
        result[key] = m
    return result


def initial_emissions() -> np.ndarray:
    """Starting emissions for one channel: ``[state, night, previous] -> P(on)``."""
    table = np.empty((STATES, 2, 2))
    table[ACTIVE, :, 0], table[ACTIVE, :, 1] = 0.05, 0.9
    table[STILL, :, 0], table[STILL, :, 1] = 0.002, 0.9
    table[EMPTY, :, 0], table[EMPTY, :, 1] = 0.0005, 0.5
    table[PHANTOM, :, 0], table[PHANTOM, :, 1] = 0.05, 0.8
    return table


@dataclass
class TrackerParams:
    """A room's transitions and its channels' emissions."""

    transitions: np.ndarray  # (4 keys, STATES, STATES)
    emissions: list[np.ndarray]  # per channel: (STATES, 2, 2)

    def copy(self) -> TrackerParams:
        """A deep copy."""
        return TrackerParams(
            self.transitions.copy(), [t.copy() for t in self.emissions]
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize (JSON-safe)."""
        return {
            "transitions": self.transitions.tolist(),
            "emissions": [t.tolist() for t in self.emissions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], channels: int) -> TrackerParams:
        """Restore; raises ValueError on a malformed or mismatched shape."""
        transitions = np.asarray(data["transitions"], dtype=float)
        emissions = [np.asarray(t, dtype=float) for t in data["emissions"]]
        if (
            transitions.shape != (4, STATES, STATES)
            or len(emissions) != channels
            or any(t.shape != (STATES, 2, 2) for t in emissions)
            or not np.isfinite(transitions).all()
            or not all(np.isfinite(t).all() for t in emissions)
        ):
            raise ValueError("malformed room tracker parameters")
        return cls(transitions, emissions)


@cache
def _load_defaults() -> dict[str, Any]:
    """The shipped defaults (``room_tracker_defaults.json``), or empty."""
    try:
        defaults: dict[str, Any] = json.loads(_DEFAULTS_FILE.read_text())
    except OSError, ValueError:
        return {}
    return defaults


def preload_defaults() -> None:
    """Read the shipped defaults now.

    The file is read once and cached, and the first read is blocking I/O, so
    setup calls this in the executor before the first refresh rather than
    letting a tracker's first step do it on the event loop.
    """
    _ = _load_defaults()


def default_params(group: str, kinds: list[str]) -> TrackerParams:
    """The shipped starting values for a room of ``group`` with these channels.

    Falls back to the "other" group, then to the built-in starting values,
    for anything the defaults file doesn't cover.
    """
    groups = _load_defaults().get("groups", {})
    chosen: dict[str, Any] = groups.get(group) or groups.get(GROUP_OTHER) or {}
    transitions = (
        np.asarray(chosen["transitions"], dtype=float)
        if "transitions" in chosen
        else initial_transitions()
    )
    tables: dict[str, Any] = chosen.get("emissions", {})
    emissions = [
        np.asarray(tables[kind], dtype=float) if kind in tables else initial_emissions()
        for kind in kinds
    ]
    return TrackerParams(transitions, emissions)


# --- Signals and labels from step records ------------------------------------


@dataclass
class Steps:
    """A run of tracker steps, as arrays (one column per step).

    Attributes:
        on: ``(channels, T)`` 0/1, each channel's state.
        edge: ``(T,)`` someone may have come or gone at this step: a door of
            the room opened, an adjacent room's sensors came on, or the
            room's own onset counted as an arrival (#777, #1070).
        neighbour: ``(T,)`` some adjacent room's sensors are on.
        neighbour_known: ``(T,)`` the adjacent-room activity could be read.
        night: ``(T,)`` the step is in the sleep window.
        observed: ``(T,)`` the step was seen (not a break in the history).
        known: ``(channels, T)`` whether each channel could be read. ``None``
            means every observed channel is readable (legacy/test steps).
    """

    on: np.ndarray
    edge: np.ndarray
    neighbour: np.ndarray
    night: np.ndarray
    observed: np.ndarray
    neighbour_known: np.ndarray | None = None
    known: np.ndarray | None = None

    @property
    def length(self) -> int:
        """Number of steps."""
        return int(self.edge.shape[0])

    @property
    def readable(self) -> np.ndarray:
        """``(channels, T)`` bool: the step was seen and the channel readable."""
        seen = np.broadcast_to(self.observed.astype(bool), self.on.shape)
        return seen if self.known is None else seen & self.known.astype(bool)

    @property
    def heard(self) -> np.ndarray:
        """``(T,)`` bool: the step was seen, with at least one channel readable.

        One dead sensor doesn't blind a room whose others still answer.
        """
        if not self.on.shape[0]:
            return self.observed.astype(bool)
        return np.asarray(self.readable.any(axis=0), dtype=bool)


def signal_at(
    on: np.ndarray, edge: np.ndarray, known: np.ndarray | None = None
) -> bool:
    """The (gated) signal at the last step of a short window.

    Args:
        on: ``(channels, W)`` the channels over the last ``W`` steps, most
            recent last (``W`` up to ``SIGNAL_WINDOW_STEPS``).
        edge: ``(W,)`` the edges over the same steps.
        known: ``(channels, W)`` whether each channel was readable; None for all.

    Returns:
        Whether someone could have come in or gone out just now: an edge in
        the last ``SIGNAL_SECONDS``, or the room went quiet in the last
        ``ONSET_AFTER_SECONDS`` with an edge from ``ONSET_BACK_SECONDS``
        before that until now; and in either case the room's own sensors
        were active in the last ``GATE_SECONDS``.
    """
    width = edge.shape[0]
    if width == 0:
        return False
    any_on = np.asarray(on.any(axis=0) if on.shape[0] else np.zeros(width), dtype=bool)
    if not any_on[max(width - 1 - _GATE_STEPS, 0) :].any():
        return False
    if edge[max(width - 1 - _SIGNAL_STEPS, 0) :].any():
        return True
    if on.shape[0] == 0:
        return False
    for q in range(max(width - 1 - _ONSET_AFTER_STEPS, 1), width):
        off = on[:, q - 1] & ~on[:, q]
        # A sensor that can't be read didn't go quiet.
        went_quiet = bool((off if known is None else off & known[:, q]).any())
        if went_quiet and edge[max(q - _ONSET_BACK_STEPS, 0) :].any():
            return True
    return False


def signal_series(steps: Steps) -> np.ndarray:
    """:func:`signal_at` at every step, from the steps before it.

    The same rule over whole arrays: a fit covers 14 days of steps, too many
    to ask one at a time (#1208). Change the two together.
    """
    on = steps.on.astype(bool)
    length = steps.length
    if not length or not on.shape[0]:
        return np.zeros(length, dtype=np.int8)
    at = np.arange(length)
    lo = np.maximum(at + 1 - SIGNAL_WINDOW_STEPS, 0)

    def latest(flags: np.ndarray) -> np.ndarray:
        """The last step so far that is flagged, -1 before the first."""
        return np.maximum.accumulate(np.where(flags, at, -1))

    gated = latest(np.asarray(on.any(axis=0))) >= np.maximum(at - _GATE_STEPS, lo)
    edged = latest(steps.edge.astype(bool))
    recent_edge = edged >= np.maximum(at - _SIGNAL_STEPS, lo)
    # A sensor that can't be read didn't go quiet.
    went_quiet = np.zeros(length, dtype=bool)
    went_quiet[1:] = (on[:, :-1] & ~on[:, 1:] & steps.readable[:, 1:]).any(axis=0)
    # The first quiet at or after each step (``length``: none). The earliest
    # in the window is the one an edge is most easily near enough to.
    next_quiet = np.append(
        np.minimum.accumulate(np.where(went_quiet, at, length)[::-1])[::-1], length
    )
    quiet = next_quiet[np.maximum(at - _ONSET_AFTER_STEPS, lo + 1)]
    after_quiet = (quiet <= at) & (edged >= lo) & (edged >= quiet - _ONSET_BACK_STEPS)
    # A step nobody saw coasts on the quiet transitions, as live does
    # (``_coast``), so the fit and the live belief agree across gaps (#882).
    signal = steps.observed.astype(bool) & gated & (recent_edge | after_quiet)
    return np.asarray(signal, dtype=np.int8)


def _runs(series: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of True as ``(start, end)``, end exclusive."""
    padded = np.concatenate(([False], series.astype(bool), [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(changes[::2].tolist(), changes[1::2].tolist(), strict=True))


def empty_labels(steps: Steps, pir: list[int], *, sleeping: bool) -> np.ndarray:
    """Hindsight labels of when the room was certainly empty.

    1 where empty, -1 where unknown (never "occupied": the occupied side
    can't be told reliably from the sensors, see the module docstring).

    Three rules, right 79-100% of the time on the harness households
    (shared bedrooms are the low end):

    1. **Between two visits.** Visits are clusters of PIR runs (a new one
       starts at a way in). The gap between a visit that ended with an
       edge (someone leaving) and one that began with an edge (someone
       coming in) is empty, after a settle time.
    2. **Long silence.** Every channel quiet for ``QUIET_EMPTY_HOURS``
       (``QUIET_EMPTY_HOURS_SLEEPING`` in a sleeping room).
    3. **Carried across phantoms.** After such a silence the room stays
       empty through any activity with no way in (no door, no neighbour
       activity in the 120 s before it), until something starts with one.

    Args:
        steps: The history.
        pir: Indices of the PIR channels.
        sleeping: Whether the room's purpose is sleeping.
    """
    total = steps.length
    labels = np.full(total, -1, dtype=np.int8)
    edge = steps.edge.astype(bool)
    heard = steps.heard
    neighbour_known = (
        np.ones(total, dtype=bool)
        if steps.neighbour_known is None
        else steps.neighbour_known.astype(bool)
    )
    back = _ONSET_BACK_STEPS
    after = _ONSET_AFTER_STEPS

    def edge_in(lo: int, hi: int) -> bool:
        return bool(edge[max(lo, 0) : max(hi + 1, 0)].any())

    def seen(lo: int, hi: int) -> bool:
        """Whether every step in ``[lo, hi)`` was seen (no restart or outage)."""
        return bool(heard[max(lo, 0) : max(hi, 0)].all())

    # 1. Between two visits.
    pir_on = np.asarray(
        steps.on[pir].any(axis=0) if pir else np.zeros(total), dtype=bool
    )
    clusters: list[list[int]] = []  # [start, end, runs, active steps]
    for start, end in _runs(pir_on):
        if (
            clusters
            and start - clusters[-1][1] < _EPISODE_GAP_STEPS
            and not edge_in(clusters[-1][1] - back, start)
            and seen(clusters[-1][1], start)
        ):
            clusters[-1][1] = end
            clusters[-1][2] += 1
            clusters[-1][3] += end - start
        else:
            clusters.append([start, end, 1, end - start])
    visits = [
        (c[0], c[1])
        for c in clusters
        if c[2] >= _EPISODE_MIN_RUNS or c[3] >= _EPISODE_MIN_STEPS
    ]
    for (_, end), (nxt, _) in pairwise(visits):
        # Not across a restart: anyone could have come in while unseen.
        if (
            edge_in(end - back, end + after)
            and edge_in(nxt - back, nxt)
            and seen(end, nxt)
        ):
            lo, hi = end + _SETTLE_STEPS, nxt - back
            if hi - lo >= _MIN_EMPTY_STEPS:
                labels[lo : hi + 1] = 1

    # 2 and 3. Long silences, carried across phantoms.
    any_on = np.asarray(
        steps.on.any(axis=0) if steps.on.shape[0] else np.zeros(total), dtype=bool
    )
    way_in = edge | steps.neighbour.astype(bool)
    hours = QUIET_EMPTY_HOURS_SLEEPING if sleeping else QUIET_EMPTY_HOURS
    quiet_steps = round(hours * 3600 / STEP_SECONDS)
    for start, end in _runs(~any_on & heard):
        if end - start < quiet_steps or start == 0 or end >= total:
            continue
        labels[start + _QUIET_MARGIN_STEPS : end - _QUIET_MARGIN_STEPS] = 1
        k = end
        # The carry stops at a restart, or while the rooms next door can't be
        # read: anyone could have come in unseen.
        while k < total and heard[k] and neighbour_known[k]:
            if (
                any_on[k]
                and not any_on[k - 1]
                and way_in[max(k - back, 0) : k + 1].any()
            ):
                break
            labels[k] = 1
            k += 1
    return labels


# --- Filtering and fitting ---------------------------------------------------


def presence_off_ignored(on: np.ndarray, kinds: list[str] | None) -> np.ndarray:
    """``(T,)`` the steps at which a presence channel's "off" counts for nothing.

    Where a PIR channel is on (#798). A presence sensor is one of the
    strongest signs of a person, but its silence isn't a strong one (a PC in
    use, a bed pad or a chair covers part of the room), and someone moving
    about the room isn't at the desk: a PIR switching on must not be
    explained away as a fault because the presence sensor stayed quiet.
    """
    total = on.shape[1] if on.ndim == 2 else 0
    if not kinds:
        return np.zeros(total, dtype=bool)
    pir = [c for c, kind in enumerate(kinds) if kind == KIND_PIR and c < on.shape[0]]
    if not pir:
        return np.zeros(total, dtype=bool)
    return np.asarray(on[pir].astype(bool).any(axis=0), dtype=bool)


def off_beside_held_ignored(
    on: np.ndarray,
    kinds: list[str] | None,
    known: np.ndarray | None = None,
) -> np.ndarray:
    """``(channels, T)`` where a PIR or presence channel's "off" counts for nothing.

    Where another channel has stayed on (on at this step and the one
    before). Someone sitting still under a mmWave, or with the TV on, doesn't
    set the PIR off: its silence then says nobody is moving, not that nobody
    is there (#850). Without this, a minute of a quiet PIR beside a held
    sensor read as the room emptying, and the room cleared under them.

    The same goes for a presence channel beside another held one (#945): a
    mmWave that loses someone sitting at a desk drops out many times a day,
    while the PC they're using stays in use. Each dropout counted as strong
    evidence of an empty room, and a held presence sensor adds little back
    (its "on" is nearly as likely held on in an empty room, once learned), so
    the room cleared under them.
    """
    channels, total = on.shape if on.ndim == 2 else (0, 0)
    out = np.zeros((channels, total), dtype=bool)
    if not kinds or channels < 2 or total == 0:
        return out
    current = on.astype(bool)
    previous = np.concatenate((np.zeros((channels, 1), dtype=bool), current[:, :-1]), 1)
    readable = (
        np.ones(current.shape, dtype=bool) if known is None else known.astype(bool)
    )
    previous_readable = np.concatenate(
        (np.zeros((channels, 1), dtype=bool), readable[:, :-1]), 1
    )
    held = current & previous & readable & previous_readable
    held_count = held.sum(axis=0)
    for c, kind in enumerate(kinds[:channels]):
        if kind in (KIND_PIR, KIND_PRESENCE):
            # Another channel held: the count less this channel's own hold.
            out[c] = (held_count - held[c]) > 0
    return out


def _emission_matrix(
    params: TrackerParams,
    steps: Steps,
    partial: list[bool] | None = None,
    kinds: list[str] | None = None,
) -> np.ndarray:
    """``(T, STATES)`` likelihood of each step's observation in each state.

    Unobserved steps (breaks) carry no evidence, and nor does a partial
    channel (#767) reading off: a bed sensor off doesn't mean the room is
    empty, only that nobody is in the bed. A presence channel's "off" is
    also weak evidence, and none at all while a PIR is on (#798). A PIR's or
    presence channel's "off" counts for nothing while another channel stays
    on (#850, #945).
    """
    log_l = np.zeros((steps.length, STATES))
    night = steps.night.astype(int)
    flags = partial or [False] * len(params.emissions)
    kind_of = kinds or [""] * len(params.emissions)
    quiet_off = presence_off_ignored(steps.on, kinds)
    still_off = off_beside_held_ignored(steps.on, kinds, steps.known)
    for c, (table, on, part, kind) in enumerate(
        zip(params.emissions, steps.on, flags, kind_of, strict=True)
    ):
        on = on.astype(int)
        prev = np.concatenate(([0], on[:-1]))
        for state in range(STATES):
            p = table[state][night, prev]
            off = np.full_like(p, 1.0) if part else 1.0 - p
            if kind == KIND_PRESENCE:
                off = np.where(quiet_off | still_off[c], 1.0, off)
            elif kind == KIND_PIR:
                off = np.where(still_off[c], 1.0, off)
            likelihood = np.where(on == 1, p, off)
            log_l[:, state] += np.log(np.where(steps.readable[c], likelihood, 1.0))
    log_l -= log_l.max(axis=1, keepdims=True)
    return np.exp(log_l)


def _keys(signal: np.ndarray, steps: Steps) -> np.ndarray:
    keys: np.ndarray = signal.astype(int) * 2 + steps.night.astype(int)
    return keys


def forward(
    params: TrackerParams,
    emissions: np.ndarray,
    keys: np.ndarray,
    belief: tuple[float, ...] = INITIAL_BELIEF,
) -> np.ndarray:
    """Causal (forward) filtering: ``(T, STATES)`` belief after each step.

    A plain-Python inner loop: with four states, numpy's per-call overhead
    costs more than the arithmetic.
    """
    total = emissions.shape[0]
    mats = [params.transitions[k].tolist() for k in range(4)]
    em = emissions.tolist()
    out = [[0.0] * STATES for _ in range(total)]
    v = list(belief)
    for t in range(total):
        if t:
            m = mats[keys[t]]
            v = [
                v[0] * m[0][j] + v[1] * m[1][j] + v[2] * m[2][j] + v[3] * m[3][j]
                for j in range(STATES)
            ]
        e = em[t]
        v = [v[j] * e[j] for j in range(STATES)]
        z = v[0] + v[1] + v[2] + v[3]
        v = [x / z for x in v] if z > 0 else list(INITIAL_BELIEF)
        out[t] = v
    return np.asarray(out)


def _backward(
    params: TrackerParams, emissions: np.ndarray, keys: np.ndarray
) -> np.ndarray:
    total = emissions.shape[0]
    mats = [params.transitions[k].tolist() for k in range(4)]
    em = emissions.tolist()
    out = [[1.0] * STATES for _ in range(total)]
    v = [1.0] * STATES
    for t in range(total - 1, 0, -1):
        m = mats[keys[t]]
        w = [em[t][j] * v[j] for j in range(STATES)]
        v = [
            m[i][0] * w[0] + m[i][1] * w[1] + m[i][2] * w[2] + m[i][3] * w[3]
            for i in range(STATES)
        ]
        z = v[0] + v[1] + v[2] + v[3]
        v = [x / z for x in v] if z > 0 else [1.0] * STATES
        out[t - 1] = v
    return np.asarray(out)


def fit(
    params: TrackerParams,
    steps: Steps,
    labels: np.ndarray | None,
    *,
    iterations: int,
    prior: TrackerParams | None = None,
    transition_prior: float = TRAIN_TRANSITION_PRIOR,
    emission_prior: float | None = None,
    learn_quiet: bool = True,
    partial: list[bool] | None = None,
    kinds: list[str] | None = None,
    signal: np.ndarray | None = None,
) -> tuple[TrackerParams, np.ndarray]:
    """Expectation-maximisation, optionally pulled towards ``prior`` (MAP).

    Args:
        params: Starting values (not modified).
        steps: The history to fit.
        labels: Per step 0 (occupied), 1 (empty) or -1 (unknown): hindsight
            labels that clamp the state while fitting. ``None`` for none.
        iterations: EM rounds.
        prior: Values to pull towards; defaults to ``params``.
        transition_prior: Pseudo-steps of pull per transition row.
        emission_prior: Pseudo-steps of pull per emission cell; ``None``
            for the light, uninformative pull used when fitting the truth.
        learn_quiet: Learn the no-signal departure and arrival rates.
        partial: Per channel, whether it covers part of the room (its "off"
            carries no evidence; its on-rate is still learned).
        kinds: Per channel kind; a presence channel's phantom reading is
            tied to empty's (see :func:`tie_phantom`).
        signal: :func:`signal_series` of ``steps``, if the caller has it.

    Returns:
        ``(fitted params, smoothed belief (T, STATES))``. The smoothed
        belief sees the whole history (forward and backward), which is what
        the learned threshold learns against.
    """
    result = params.copy()
    anchor = (prior or params).copy()
    if signal is None:
        signal = signal_series(steps)
    keys = _keys(signal, steps)
    night = steps.night.astype(int)
    smoothed = np.zeros((steps.length, STATES))
    for _ in range(iterations):
        em = _emission_matrix(result, steps, partial, kinds)
        if labels is not None:
            em = em.copy()
            em[labels == 0, EMPTY] *= _CLAMP
            em[labels == 0, PHANTOM] *= _CLAMP
            em[labels == 1, ACTIVE] *= _CLAMP
            em[labels == 1, STILL] *= _CLAMP
        alpha = forward(result, em, keys)
        beta = _backward(result, em, keys)
        smoothed = alpha * beta
        smoothed /= smoothed.sum(axis=1, keepdims=True)
        # Expected transitions, per key.
        mt = result.transitions[keys[1:]]
        xi = alpha[:-1, :, None] * mt * (em[1:] * beta[1:])[:, None, :]
        xi /= xi.sum(axis=(1, 2), keepdims=True)
        new_t = np.empty_like(result.transitions)
        for key in range(4):
            counts = xi[keys[1:] == key].sum(axis=0)
            fixed = _fixed_transitions(key, learn_quiet=learn_quiet)
            m = np.zeros((STATES, STATES))
            for i in range(STATES):
                free = [j for j in range(STATES) if (i, j) not in fixed]
                budget = 1.0 - sum(v for (r, _), v in fixed.items() if r == i)
                pseudo = {
                    j: transition_prior * anchor.transitions[key, i, j] for j in free
                }
                total = sum(counts[i, j] + pseudo[j] for j in free)
                for j in range(STATES):
                    m[i, j] = (
                        fixed[(i, j)]
                        if (i, j) in fixed
                        else budget * (counts[i, j] + pseudo[j]) / total
                    )
            if key >= 2:
                # A signal can't make a departure or an arrival less likely
                # than without one: not below the quiet rate just fitted for
                # the same day or night (keys 0 and 1 come first).
                quiet = new_t[key - 2]
                for i, j, floor in (
                    (ACTIVE, EMPTY, _QUIET_LEAVE),
                    (EMPTY, ACTIVE, _QUIET_ENTER),
                ):
                    # Never more than the row has left: the diagonal stays a
                    # probability.
                    room = 1.0 - (m[i].sum() - m[i, i] - m[i, j])
                    m[i, j] = min(max(m[i, j], floor, float(quiet[i, j])), room)
                    m[i, i] = max(1.0 - (m[i].sum() - m[i, i]), 0.0)
            new_t[key] = m
        result.transitions = new_t
        _ = floor_arrival(result)
        # Emissions.
        for c, on in enumerate(steps.on):
            on = on.astype(int)
            prev = np.concatenate(([0], on[:-1]))
            readable = steps.readable[c]
            # A reading after one nobody could make still counts above, as if
            # from off, but it doesn't teach what "from off" looks like.
            previous_readable = np.concatenate(([True], readable[:-1]))
            usable = readable & previous_readable
            table = result.emissions[c]
            for state in range(STATES):
                for n in (0, 1):
                    for pv in (0, 1):
                        sel = usable & (night == n) & (prev == pv)
                        w = smoothed[sel, state]
                        hits = float((w * on[sel]).sum())
                        weight = float(w.sum())
                        if emission_prior is None:
                            table[state, n, pv] = (hits + 0.05) / (weight + 0.1)
                        else:
                            p0 = anchor.emissions[c][state, n, pv]
                            table[state, n, pv] = (hits + emission_prior * p0) / (
                                weight + emission_prior
                            )
        if kinds is not None:
            _ = tie_phantom(result, kinds)
    return result, smoothed


#: The least chance per step, with no entry cue, that an empty room has
#: someone arrive (#778). Below it, an arrival the cues miss is explained as a
#: phantom for minutes; at it, the room's own sensors switch it on.
ARRIVAL_FLOOR = 0.001


def floor_arrival(params: TrackerParams) -> TrackerParams:
    """Raise empty -> active and phantom -> active to ``ARRIVAL_FLOOR``, in place.

    For every key (#778), so a cue never makes an arrival less likely than
    no cue does. The second lets someone first taken for a phantom be
    recognised once their activity goes on: without it, a fitted 0 made the
    mistake permanent. Staying put gives up the difference, and only what it
    can't cover comes from the rest of the row in proportion, so the row
    still sums to 1 (a never-transition stays 0).
    """
    for m in params.transitions:
        for source in (EMPTY, PHANTOM):
            short = ARRIVAL_FLOOR - m[source, ACTIVE]
            if short <= 0:
                continue
            m[source, ACTIVE] = ARRIVAL_FLOOR
            # From staying put first, which leaves the fixed rates as they
            # are; only what that can't cover comes from the rest.
            take = min(short, m[source, source])
            m[source, source] -= take
            left = short - take
            if left > 0:
                others = [j for j in range(STATES) if j not in (source, ACTIVE)]
                pool = sum(m[source, j] for j in others)
                for j in others:
                    m[source, j] -= left * m[source, j] / pool if pool > 0 else 0.0
    return params


def tie_phantom(params: TrackerParams, kinds: list[str]) -> TrackerParams:
    """Read a presence channel in the phantom state as in empty (#777), in place.

    A phantom is a motion sensor firing with no one there. A presence channel
    (a PC in use, a bed sensor) staying on is not that failure, so it mustn't
    be evidence for it: otherwise someone sitting at a desk with the mmWave
    quiet drains into phantom and the room clears under them.
    """
    for c, kind in enumerate(kinds):
        if c >= len(params.emissions):
            break
        table = params.emissions[c]
        if kind != KIND_MEDIA:
            # A motion or presence sensor staying on is never evidence that
            # the room emptied (#850): someone there holds it at least as
            # well as an empty room does. A fit could learn otherwise at
            # night, from few nights, and clear a room under a sleeper.
            for state in (ACTIVE, STILL):
                table[state, :, 1] = np.maximum(table[state, :, 1], table[EMPTY, :, 1])
        if kind == KIND_PRESENCE:
            table[PHANTOM] = table[EMPTY]
        else:
            # A fault doesn't hold a sensor on longer than a person moving
            # does (#778): continued activity must never favour phantom.
            table[PHANTOM, :, 1] = np.minimum(table[PHANTOM, :, 1], table[ACTIVE, :, 1])
    return params


# --- Partial coverage (#767) ------------------------------------------------

#: A presence channel covers part of the room (a bed, a chair, a desk) when
#: it is on at fewer than this share of the room's PIR onsets: someone walking
#: about the room isn't in the bed. A room-wide sensor (mmWave) is on at
#: nearly all of them. Inside the band a channel keeps its last answer, so
#: one near the line doesn't flip from day to day. (A wider band that caught
#: a desk sensor at 72% was tried for #798: it left the room occupied for
#: about 9 h a week with every sensor quiet, so a presence sensor's "off" is
#: silenced beside a moving PIR instead, see ``presence_off_ignored``.)
PARTIAL_MAX_SHARE = 0.5
PARTIAL_BAND_LOW = 0.35
PARTIAL_BAND_HIGH = 0.65
#: PIR onsets needed before the share decides; until then a channel is
#: treated as room-wide, as it always was.
PARTIAL_MIN_ONSETS = 30


def learn_partial(
    steps: Steps, kinds: list[str], previous: list[bool | None]
) -> list[bool | None]:
    """Which presence channels cover only part of the room, from history.

    Only presence channels are judged, and only in a room with a PIR to
    judge them against. A PIR onset needs readable readings before and after;
    each presence channel is judged only at its readable onsets. ``None``
    means not known (treated as room-wide).

    Args:
        steps: The room's history.
        kinds: Each channel's sensor kind.
        previous: Each channel's last answer, for the hysteresis band.
    """
    observed = steps.observed.astype(bool)
    readable = (
        np.ones_like(steps.on, dtype=bool)
        if steps.known is None
        else steps.known.astype(bool)
    )
    # An onset needs the step before seen too: a PIR already on when a break
    # ends didn't just switch on, and an unreadable PIR reading can't prove
    # the sensor changed state.
    seen_before = np.concatenate(([False], observed[:-1]))
    onsets = np.zeros(steps.length, dtype=bool)
    for c, kind in enumerate(kinds):
        if kind != KIND_PIR:
            continue
        on = steps.on[c].astype(bool)
        prev = np.concatenate(([False], on[:-1]))
        prev_readable = np.concatenate(([False], readable[c, :-1]))
        onsets |= on & ~prev & readable[c] & prev_readable & observed & seen_before
    out: list[bool | None] = []
    for c, kind in enumerate(kinds):
        last = previous[c] if c < len(previous) else None
        if kind != KIND_PRESENCE:
            out.append(None)
            continue
        readable_onsets = onsets & readable[c]
        count = int(readable_onsets.sum())
        if count < PARTIAL_MIN_ONSETS:
            out.append(last)
            continue
        share = float(steps.on[c][readable_onsets].mean())
        if last is None:
            out.append(share < PARTIAL_MAX_SHARE)
        elif share < PARTIAL_BAND_LOW:
            out.append(True)
        elif share > PARTIAL_BAND_HIGH:
            out.append(False)
        else:
            out.append(last)
    return out


def occupied_probability(belief: np.ndarray) -> np.ndarray:
    """P(occupied) from beliefs: ``ACTIVE + STILL``."""
    occupied: np.ndarray = belief[..., ACTIVE] + belief[..., STILL]
    return occupied


# --- History ------------------------------------------------------------------


def _rising(
    doors_open: bool,
    neighbour_present: dict[str, bool | None],
    doors_before: bool,
    neighbours_before: dict[str, bool | None],
) -> bool:
    """An edge: a door opened, or a neighbour's sensors came on."""
    return (doors_open and not doors_before) or any(
        present is True and neighbours_before.get(name) is False
        for name, present in neighbour_present.items()
    )


def _last_readable_neighbours(
    previous: dict[str, bool | None], current: dict[str, bool | None]
) -> dict[str, bool | None]:
    """Keep the last readable activity for each currently adjacent room."""
    return {
        name: reading if reading is not None else previous.get(name)
        for name, reading in current.items()
    }


def any_reading(readings: Iterable[bool | None]) -> bool | None:
    """On if any sensor is on, off if any can be read, else None (unknown)."""
    read = [reading for reading in readings if reading is not None]
    return any(read) if read else None


def _neighbours_known(readings: list[bool | None]) -> bool:
    """Whether the rooms next door are known: one is on, or none is unreadable."""
    return any(readings) or None not in readings


def _record(on: list[bool], edge: bool, neighbour: bool) -> int:
    """Pack one step's channels, edge and neighbour activity."""
    mask = 0
    for index, value in enumerate(on):
        if value:
            mask |= 1 << index
    channels = len(on)
    return mask | (int(edge) << channels) | (int(neighbour) << (channels + 1))


def _readability_record(
    known: list[bool] | None, neighbour_known: bool | None
) -> int | None:
    """Pack readability separately from the legacy-compatible step record."""
    if known is None:
        return None
    channels = len(known)
    return sum(int(readable) << index for index, readable in enumerate(known)) | (
        int(neighbour_known is True) << channels
    )


def on_step_grid(at: datetime) -> datetime:
    """``at`` moved to the nearest point of the shared 10 s clock.

    The decay timer ticks on this clock (#879), so a history that starts on
    it puts every tick in the middle of its step, whatever the handler's
    latency, and no tick is ever rounded into the next step.
    """
    at = ensure_utc_datetime(at)
    # Half up, as ``History.slot_of`` rounds, not ``round``'s half-to-even.
    seconds = math.floor(at.timestamp() / STEP_SECONDS + 0.5) * STEP_SECONDS
    return datetime.fromtimestamp(seconds, tz=at.tzinfo)


def step_grid_from(at: datetime) -> datetime:
    """The first point of the shared 10 s clock at or after ``at``."""
    at = ensure_utc_datetime(at)
    seconds = math.ceil(at.timestamp() / STEP_SECONDS) * STEP_SECONDS
    return datetime.fromtimestamp(seconds, tz=at.tzinfo)


@dataclass
class History:
    """The room's recent steps, run-length encoded.

    Attributes:
        start: When the first step was.
        runs: ``[record, count]`` pairs; a record of ``_BREAK`` marks steps
            nothing was seen (a restart).
        readability_runs: Per-step readability masks. Missing masks mean the
            legacy record was readable.
    """

    start: datetime | None = None
    runs: list[list[int]] = field(default_factory=list)
    readability_runs: list[tuple[int | None, int]] = field(default_factory=list)
    #: ``length``, kept up to date by the methods below so a step doesn't
    #: re-sum the whole history (once per tick live, and 86,400 times in a
    #: 10-day backfill). Recounted if ``runs`` is replaced.
    _length: int = field(default=0, init=False, repr=False, compare=False)
    _counted: list[list[int]] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def length(self) -> int:
        """Steps held."""
        if self._counted is not self.runs:
            self._length = sum(count for _, count in self.runs)
            self._counted = self.runs
        return self._length

    @property
    def observed_steps(self) -> int:
        """Steps actually seen (breaks left out)."""
        return sum(count for record, count in self.runs if record != _BREAK)

    def last_look(self, channels: int) -> tuple[datetime, list[bool]] | None:
        """The latest step that was seen: when, and which channels it read."""
        back = 0
        for record, count in reversed(self.runs):
            if record != _BREAK:
                break
            back += count
        if self.start is None or back >= self.length:
            return None
        at = self.start + timedelta(seconds=(self.length - 1 - back) * STEP_SECONDS)
        mask: int | None = None
        for readability, count in reversed(self.readability_runs):
            if back < count:
                mask = readability
                break
            back -= count
        return at, [mask is None or bool((mask >> c) & 1) for c in range(channels)]

    def slot_of(self, at: datetime) -> int:
        """The step ``at`` falls in, counted from ``start`` on the 10 s clock."""
        if self.start is None:
            return 0
        return math.floor((at - self.start).total_seconds() / STEP_SECONDS + 0.5)

    def replace_last(self, record: int, readability: int | None = None) -> None:
        """Replace the latest step's record and its mask, if provided."""
        if not self.runs:
            return
        self.runs[-1][1] -= 1
        if self.runs[-1][1] == 0:
            _ = self.runs.pop()
        if self.runs and self.runs[-1][0] == record:
            self.runs[-1][1] += 1
        else:
            self.runs.append([record, 1])
        if readability is not None or self.readability_runs:
            length = self.length
            if not self.readability_runs and length:
                self.readability_runs = [(None, length)]
            if self.readability_runs:
                previous_record, previous_count = self.readability_runs[-1]
                if previous_count == 1:
                    _ = self.readability_runs.pop()
                else:
                    self.readability_runs[-1] = (
                        previous_record,
                        previous_count - 1,
                    )
                if (
                    self.readability_runs
                    and self.readability_runs[-1][0] == readability
                ):
                    previous_record, previous_count = self.readability_runs[-1]
                    self.readability_runs[-1] = (previous_record, previous_count + 1)
                else:
                    self.readability_runs.append((readability, 1))

    def append(
        self,
        record: int,
        at: datetime,
        count: int = 1,
        *,
        readability: int | None = None,
    ) -> None:
        """Append steps and their readability mask, then trim old history."""
        if count <= 0:
            return
        if self.start is None:
            self.start = on_step_grid(at)
        length = self.length  # brings the count up to date first
        if self.runs and self.runs[-1][0] == record:
            self.runs[-1][1] += count
        else:
            self.runs.append([record, count])
        if readability is not None or self.readability_runs:
            if not self.readability_runs and length:
                self.readability_runs = [(None, length)]
            if self.readability_runs and self.readability_runs[-1][0] == readability:
                previous_record, previous_count = self.readability_runs[-1]
                self.readability_runs[-1] = (previous_record, previous_count + count)
            else:
                self.readability_runs.append((readability, count))
        self._length = length + count
        excess = self._length - _HISTORY_STEPS
        trim = excess
        while excess > 0 and self.runs:
            first = self.runs[0]
            drop = min(first[1], excess)
            first[1] -= drop
            excess -= drop
            self._length -= drop
            self.start = self.start + timedelta(seconds=drop * STEP_SECONDS)
            if first[1] == 0:
                _ = self.runs.pop(0)
        while trim > 0 and self.readability_runs:
            first_record, first_count = self.readability_runs[0]
            drop = min(first_count, trim)
            trim -= drop
            if first_count == drop:
                _ = self.readability_runs.pop(0)
            else:
                self.readability_runs[0] = (first_record, first_count - drop)

    def steps(
        self, channels: int, sleep_start: str | None, sleep_end: str | None
    ) -> Steps:
        """Unpack into :class:`Steps`."""
        total = self.length
        records = np.empty(total, dtype=np.int64)
        position = 0
        for record, count in self.runs:
            records[position : position + count] = record
            position += count
        observed = records != _BREAK
        clean = np.where(observed, records, 0)
        on = np.array(
            [(clean >> c) & 1 for c in range(channels)], dtype=np.int8
        ).reshape(channels, total)
        edge = ((clean >> channels) & 1).astype(np.int8)
        neighbour = ((clean >> (channels + 1)) & 1).astype(np.int8)
        if self.readability_runs:
            readability = np.empty(total, dtype=np.int64)
            position = 0
            all_readable = (1 << (channels + 1)) - 1
            for mask, count in self.readability_runs:
                readability[position : position + count] = (
                    all_readable if mask is None else mask
                )
                position += count
            if position != total:
                raise ValueError("malformed room tracker readability history")
            neighbour_known = ((readability >> channels) & 1).astype(bool)
            known = np.array(
                [((readability >> c) & 1).astype(bool) for c in range(channels)],
                dtype=bool,
            ).reshape(channels, total)
        else:
            neighbour_known = np.ones(total, dtype=bool)
            known = np.ones((channels, total), dtype=bool)
        known &= observed
        night = np.zeros(total, dtype=np.int8)
        if self.start is not None and total:
            # The sleep window by minute of the day, local time. Once a
            # minute is plenty, on the clock's minutes so the window's edges
            # land within a step of where they are (#770 review).
            base = self.start
            into = base.second + base.microsecond / 1e6
            first = math.ceil((60 - into) / STEP_SECONDS) % 6 if into else 0
            if first:
                night[:first] = is_night(base, sleep_start, sleep_end)
            for t in range(first, total, 6):
                night[t : t + 6] = is_night(
                    base + timedelta(seconds=t * STEP_SECONDS), sleep_start, sleep_end
                )
        return Steps(
            on=on,
            edge=edge,
            neighbour=neighbour,
            neighbour_known=neighbour_known & observed,
            night=night,
            observed=observed.astype(np.int8),
            known=known,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize (JSON-safe)."""
        data: dict[str, Any] = {
            "start": self.start.isoformat() if self.start else None,
            "runs": self.runs,
        }
        if self.readability_runs:
            data["readability_runs"] = [
                [record, count] for record, count in self.readability_runs
            ]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> History:
        """Restore; raises ValueError on malformed data."""
        start = data.get("start")
        runs = [[int(r), int(c)] for r, c in data.get("runs", [])]
        if any(c <= 0 for _, c in runs):
            raise ValueError("malformed room tracker history")
        readability_runs = [
            (None if r is None else int(r), int(c))
            for r, c in data.get("readability_runs", [])
        ]
        if any(c <= 0 for _, c in readability_runs) or (
            readability_runs
            and sum(c for _, c in readability_runs) != sum(c for _, c in runs)
        ):
            raise ValueError("malformed room tracker readability history")
        # A history saved before #879 starts anywhere: moving it onto the
        # clock shifts it by at most half a step.
        return cls(
            start=on_step_grid(datetime.fromisoformat(start)) if start else None,
            runs=runs,
            readability_runs=readability_runs,
        )


# --- The live tracker -------------------------------------------------------


@dataclass
class TrackerState:
    """What persists for one room (JSON-safe via ``to_dict``)."""

    channels: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    group: str = GROUP_OTHER
    history: History = field(default_factory=History)
    #: The room's own fitted parameters, once adapted.
    params: TrackerParams | None = None
    fitted_at: datetime | None = None
    engaged: bool = False
    #: Why it isn't engaged ("" when it is).
    reason: str = "collecting history"
    #: Last engagement check: share of the past week's long silences (all
    #: channels quiet for hours) the tracker called empty.
    empty_agreement: float | None = None
    #: Daily fits in a row that found the room stuck on.
    stuck_days: int = 0
    #: The learned switch-on and clear levels (#499), once learning has
    #: started; None until then (the slider and ``CLEAR_DEFAULT`` apply).
    learned_on: float | None = None
    learned_clear: float | None = None
    #: Why the levels aren't learning yet ("" when they are).
    threshold_reason: str = "collecting history"
    #: The live belief as of the last step, so a restart carries it on.
    belief: list[float] | None = None
    #: Per channel, whether the daily fit found it covers only part of the
    #: room (#767); absent until it has enough PIR onsets to tell.
    partial_learned: dict[str, bool] = field(default_factory=dict)
    #: The area's coverage settings the fit was made under, so a change
    #: (even across a restart) is noticed and refits.
    partial_override: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize (JSON-safe)."""
        return {
            "channels": self.channels,
            "kinds": self.kinds,
            "group": self.group,
            "history": self.history.to_dict(),
            "params": self.params.to_dict() if self.params else None,
            "fitted_at": self.fitted_at.isoformat() if self.fitted_at else None,
            "engaged": self.engaged,
            "reason": self.reason,
            "empty_agreement": self.empty_agreement,
            "stuck_days": self.stuck_days,
            "learned_on": self.learned_on,
            "learned_clear": self.learned_clear,
            "threshold_reason": self.threshold_reason,
            "belief": self.belief,
            "partial_learned": self.partial_learned,
            "partial_override": self.partial_override,
        }

    @classmethod
    def from_dict(cls, raw: object) -> TrackerState:
        """Restore; raises ValueError (or KeyError/TypeError) on malformed data."""
        if not isinstance(raw, dict):
            raise TypeError("room tracker record is not a mapping")
        data = cast("dict[str, Any]", raw)
        channels = [str(c) for c in data.get("channels", [])]
        params = data.get("params")
        fitted = data.get("fitted_at")
        agreement = data.get("empty_agreement")
        return cls(
            channels=channels,
            kinds=[str(k) for k in data.get("kinds", [])],
            group=str(data.get("group", GROUP_OTHER)),
            history=History.from_dict(data.get("history") or {}),
            params=TrackerParams.from_dict(params, len(channels)) if params else None,
            fitted_at=ensure_utc_datetime(datetime.fromisoformat(fitted))
            if fitted
            else None,
            engaged=bool(data.get("engaged", False)),
            reason=str(data.get("reason", "collecting history")),
            empty_agreement=float(agreement) if agreement is not None else None,
            stuck_days=max(int(data.get("stuck_days", 0)), 0),
            learned_on=_optional_level(data.get("learned_on")),
            learned_clear=_optional_level(data.get("learned_clear")),
            threshold_reason=str(data.get("threshold_reason", "collecting history")),
            belief=_valid_belief(data.get("belief")),
            partial_learned={
                str(k): bool(v)
                for k, v in cast(
                    "dict[Any, Any]", data.get("partial_learned") or {}
                ).items()
                if str(k) in channels
            },
            partial_override={
                str(k): bool(v)
                for k, v in cast(
                    "dict[Any, Any]", data.get("partial_override") or {}
                ).items()
                if str(k) in channels
            },
        )


def _valid_belief(value: Any) -> list[float] | None:
    """A stored belief, normalised, or None if it isn't four sensible numbers."""
    if not isinstance(value, list):
        return None
    items = cast("list[float]", value)
    if len(items) != STATES:
        return None
    try:
        belief = [float(x) for x in items]
    except TypeError, ValueError:
        return None
    total = sum(belief)
    if not all(math.isfinite(x) and x >= 0.0 for x in belief) or total <= 0.0:
        return None
    return [x / total for x in belief]


def _optional_level(value: Any) -> float | None:
    """A stored level in (0, 1), or None; raises ValueError on anything else."""
    if value is None:
        return None
    level = float(value)
    if not 0.0 < level < 1.0:
        raise ValueError(f"malformed learned level: {value!r}")
    return level


@dataclass
class AdaptJob:
    """A copy of what one room's daily fit needs (see ``RoomTracker.snapshot``)."""

    channels: list[str]
    kinds: list[str]
    group: str
    history: History
    start: TrackerParams
    prior: TrackerParams
    warm: bool
    #: Whether the room is engaged now, and its run of stuck-on fits.
    engaged: bool = False
    stuck_days: int = 0
    #: The area's configured threshold (the slider) and the learned levels.
    slider: float = 0.5
    learned_on: float | None = None
    learned_clear: float | None = None
    #: The tracker's configuration generation when the job was taken.
    generation: int = 0
    #: Partial coverage (#767): what the last fit learned, and the area's
    #: overrides (channel -> partial), which win.
    partial_learned: dict[str, bool] = field(default_factory=dict)
    partial_override: dict[str, bool] = field(default_factory=dict)


@dataclass
class AdaptResult:
    """What one room's daily fit decided."""

    params: TrackerParams | None
    empty_agreement: float | None
    engaged: bool
    reason: str
    learned_on: float | None = None
    learned_clear: float | None = None
    threshold_reason: str = "collecting history"
    stuck_days: int = 0
    #: Partial coverage as learned by this fit (#767); None keeps the last.
    partial_learned: dict[str, bool] | None = None


# --- The learned threshold (#499) ----------------------------------------

#: The default clear level until one is learned (matches the coordinator's
#: ``ROOM_TRACKER_CLEAR_DEFAULT``).
CLEAR_DEFAULT = 0.03
#: A room whose own values settle near or above ``CLEAR_DEFAULT`` with nobody
#: there clears this many times above where it settles (#1124)...
REST_MARGIN = 1.5
#: ...unless that is above this: settling so high, the tracker can't tell
#: someone still from nobody, and the room is left as it is.
REST_CLEAR_MAX = 0.15
#: Learning needs this much history...
THRESHOLD_LEARN_DAYS = HISTORY_DAYS
#: ...with at least this many hours each of occupied and empty.
THRESHOLD_MIN_CLASS_HOURS = 12.0
#: The switch-on level stays within this of the slider.
THRESHOLD_BAND = 0.15
#: Neither level moves more than this per daily fit.
THRESHOLD_MAX_STEP = 0.02
#: Candidates, finer than the slider's 0.1 steps.
_ON_STEP = 0.01
_CLEAR_CANDIDATES = tuple(round(0.01 * i, 2) for i in range(1, 21))
#: A false clear (a minute or more) costs as much as this many minutes of
#: the room held with nobody there: a light going off on someone is worse
#: than one left on.
FALSE_CLEAR_COST_MINUTES = 30.0
_FALSE_CLEAR_MIN_STEPS = round(60 / STEP_SECONDS)


def resting_probability(
    params: TrackerParams, unheard: list[bool], *, night: bool
) -> float:
    """P(occupied) an empty room settles at: every sensor off, no way in seen.

    ``unheard`` marks the channels whose "off" says nothing: one covering only
    part of the room (#767), or one that can't be read.

    It never reaches 0, as someone may always have come in unseen
    (``ARRIVAL_FLOOR``). The less readily the room's sensors have been seen to
    react, the less their silence says and the higher it settles.
    """
    quiet = np.ones(STATES)
    for table, says_nothing in zip(params.emissions, unheard, strict=True):
        if not says_nothing:
            quiet *= 1.0 - table[:, int(night), 0]
    # The belief that a quiet step leaves as it was: the leading left
    # eigenvector of a step's transitions times its evidence.
    values, vectors = np.linalg.eig((params.transitions[int(night)] * quiet).T)
    settled = np.abs(np.real(vectors[:, int(np.argmax(np.real(values)))]))
    return float((settled[ACTIVE] + settled[STILL]) / settled.sum())


def clear_level(
    params: TrackerParams, unheard: list[bool], group: str, *, night: bool
) -> float:
    """The level an occupied room clears below, until one is learned (#499).

    ``CLEAR_DEFAULT``, or a little above where the room settles when that is
    too high for the default ever to be reached (#1124). Not in a sleeping
    room at night: it settles high because someone asleep is as quiet as
    nobody.
    """
    if night and group == GROUP_SLEEPING:
        return CLEAR_DEFAULT
    level = REST_MARGIN * resting_probability(params, unheard, night=night)
    return level if CLEAR_DEFAULT < level <= REST_CLEAR_MAX else CLEAR_DEFAULT


def clear_levels(
    params: TrackerParams, steps: Steps, partial: list[bool], group: str
) -> np.ndarray:
    """``(T,)``: :func:`clear_level` at each step, for the channels read then."""
    unheard = ~steps.readable | np.array(partial, dtype=bool)[:, None]
    # One number for each mix of unheard channels and day or night.
    case = steps.night.astype(np.int64)
    for channel in unheard:
        case = case * 2 + channel
    levels = np.empty(steps.length)
    for value, first in zip(*np.unique(case, return_index=True), strict=True):
        levels[case == value] = clear_level(
            params,
            [bool(x) for x in unheard[:, first]],
            group,
            night=bool(steps.night[first]),
        )
    return levels


def hysteresis(p_occ: np.ndarray, on: float, clear: float | np.ndarray) -> np.ndarray:
    """Occupied from ``on`` or above until below ``clear``, vectorised.

    ``clear`` is one level, or one for each step.

    Returns:
        ``(T,)`` bool decisions, starting unoccupied.
    """
    events: np.ndarray = np.where(p_occ >= on, 1, np.where(p_occ < clear, -1, 0))
    steps: np.ndarray = np.arange(len(events))
    index = np.where(events != 0, steps, -1)
    last = np.maximum.accumulate(index)
    filled = np.where(last >= 0, events[np.maximum(last, 0)], -1)
    decisions: np.ndarray = filled == 1
    return decisions


def decision_cost(
    decided: np.ndarray, occupied: np.ndarray, observed: np.ndarray
) -> float:
    """Minutes held with nobody there, plus ``FALSE_CLEAR_COST_MINUTES`` per false clear."""
    seen = observed.astype(bool)
    phantom = float((decided & ~occupied & seen).sum()) * STEP_SECONDS / 60.0
    missed = occupied & ~decided & seen
    clears = 0
    for start, end in _runs(missed):
        clears += end - start >= _FALSE_CLEAR_MIN_STEPS
    return phantom + FALSE_CLEAR_COST_MINUTES * clears


def learn_levels(
    p_occ: np.ndarray,
    hindsight: np.ndarray,
    observed: np.ndarray,
    *,
    slider: float,
    current_on: float | None,
    current_clear: float | None,
) -> tuple[float | None, float | None, str]:
    """One day's step of the learned switch-on and clear levels.

    Scores every (on, clear) pair on the tracker's own causal output
    against its hindsight view of the history (occupied where its smoothed
    belief says over 50%), picks the cheapest (:func:`decision_cost`), and
    moves each level at most ``THRESHOLD_MAX_STEP`` towards it. The
    switch-on level stays within ``THRESHOLD_BAND`` of the slider; moving
    the slider doesn't reset it, only re-bounds it.

    Returns:
        ``(on, clear, reason)``: the new levels (the current ones, possibly
        None, while the data isn't there yet) and why not, or "".
    """
    seen = observed.astype(bool)
    days = float(seen.sum()) * STEP_SECONDS / 86400
    occupied = (hindsight >= 0.5) & seen
    occupied_hours = float(occupied.sum()) * STEP_SECONDS / 3600
    empty_hours = float((~occupied & seen).sum()) * STEP_SECONDS / 3600
    if days < THRESHOLD_LEARN_DAYS - 0.5:
        return (
            current_on,
            current_clear,
            f"collecting history ({days:.1f} of {THRESHOLD_LEARN_DAYS} days)",
        )
    if min(occupied_hours, empty_hours) < THRESHOLD_MIN_CLASS_HOURS:
        return (
            current_on,
            current_clear,
            (
                f"needs {THRESHOLD_MIN_CLASS_HOURS:.0f} h each of occupied and empty "
                f"(has {occupied_hours:.0f} h and {empty_hours:.0f} h)"
            ),
        )
    low = max(slider - THRESHOLD_BAND, 0.05)
    high = min(slider + THRESHOLD_BAND, 0.95)
    candidates_on = np.round(np.arange(low, high + 1e-9, _ON_STEP), 2)
    best: tuple[float, float, float] | None = None
    for on in candidates_on:
        for clear in _CLEAR_CANDIDATES:
            if clear >= on:
                continue
            cost = decision_cost(hysteresis(p_occ, float(on), clear), occupied, seen)
            if best is None or cost < best[0]:
                best = (cost, float(on), clear)
    if best is None:
        return current_on, current_clear, "no candidate levels"
    _, best_on, best_clear = best
    on = slider if current_on is None else current_on
    clear = CLEAR_DEFAULT if current_clear is None else current_clear
    on += float(np.clip(best_on - on, -THRESHOLD_MAX_STEP, THRESHOLD_MAX_STEP))
    clear += float(np.clip(best_clear - clear, -THRESHOLD_MAX_STEP, THRESHOLD_MAX_STEP))
    on = float(np.clip(on, low, high))
    clear = float(
        np.clip(clear, _CLEAR_CANDIDATES[0], min(_CLEAR_CANDIDATES[-1], on - 0.01))
    )
    return round(on, 4), round(clear, 4), ""


def run_adapt(
    job: AdaptJob, sleep_start: str | None, sleep_end: str | None
) -> AdaptResult:
    """Fit a room's own values and decide whether to engage.

    CPU-bound, and touches nothing shared: run it in an executor. A
    forward-backward pass over up to ``HISTORY_DAYS`` of steps per round,
    ``FIT_ITERATIONS`` rounds the first time, ``FIT_WARM_ITERATIONS`` after.

    The room engages once it has ``ENGAGE_DAYS`` of history, unless it is
    stuck on: its causal output calls the room occupied through more than
    ``STUCK_SHARE`` of the past week's long silences (see
    :func:`long_silences`).
    """
    channels = len(job.channels)
    if channels == 0:
        return AdaptResult(None, None, False, "no motion or media sensors")
    if job.history.observed_steps == 0:
        # The forward pass needs at least one step (#882).
        return AdaptResult(None, None, False, "no history yet")
    # Days actually seen: time Home Assistant was off doesn't count.
    days = job.history.observed_steps * STEP_SECONDS / 86400
    steps = job.history.steps(channels, sleep_start, sleep_end)
    pir = [i for i, kind in enumerate(job.kinds) if kind == KIND_PIR]
    stuck_days = job.stuck_days
    labels = empty_labels(steps, pir, sleeping=job.group == GROUP_SLEEPING)
    # Partial coverage (#767): learned from the history, overridden by the
    # area's settings.
    learned = learn_partial(
        steps, job.kinds, [job.partial_learned.get(c) for c in job.channels]
    )
    partial_learned = {
        c: flag
        for c, flag in zip(job.channels, learned, strict=True)
        if flag is not None
    }
    partial = [
        job.partial_override.get(c, bool(flag))
        for c, flag in zip(job.channels, learned, strict=True)
    ]
    signal = signal_series(steps)
    fitted, smoothed = fit(
        job.start,
        steps,
        labels,
        iterations=FIT_WARM_ITERATIONS if job.warm else FIT_ITERATIONS,
        prior=job.prior,
        transition_prior=ADAPT_TRANSITION_PRIOR,
        emission_prior=ADAPT_EMISSION_PRIOR,
        partial=partial,
        kinds=job.kinds,
        signal=signal,
    )
    if not _finite(fitted):
        # A degenerate fit is never stored and never engages a room, but it
        # doesn't drop one already engaged: it keeps its last good values.
        return AdaptResult(
            None,
            None,
            job.engaged,
            "" if job.engaged else "fit failed: non-finite values",
            stuck_days=stuck_days,
            partial_learned=partial_learned,
        )
    keys = _keys(signal, steps)
    p_occ = occupied_probability(
        forward(fitted, _emission_matrix(fitted, steps, partial, job.kinds), keys)
    )
    recent = np.zeros(steps.length, dtype=bool)
    recent[max(steps.length - round(ENGAGE_DAYS * 86400 / STEP_SECONDS), 0) :] = True
    silent = long_silences(steps, sleeping=job.group == GROUP_SLEEPING) & recent
    # Share of the long silences the area, deciding as it does live (on at
    # the switch-on level, held until below the clear level), let go.
    clear: float | np.ndarray
    if job.learned_clear is not None:
        clear = job.learned_clear
    else:
        clear = clear_levels(fitted, steps, partial, job.group)
    held = hysteresis(
        p_occ, job.slider if job.learned_on is None else job.learned_on, clear
    )
    agreement = float(1.0 - held[silent].mean()) if silent.any() else None
    # The learned threshold (#499) is not applied yet. Scored against the
    # tracker's own hindsight, it can't see false clears: wherever the
    # tracker wrongly lets someone go, its hindsight agrees, so clearing
    # early looked free and the clear level climbed to the top of its range
    # (0.19 on the harness), doubling false clears in bathrooms and
    # kitchens. It needs a label that sees them; until then the levels stay
    # at the slider and CLEAR_DEFAULT. learn_levels() is kept for that.
    learned_on: float | None = None
    learned_clear: float | None = None
    threshold_reason = "not learning yet (#499)"
    del smoothed

    def result(engaged: bool, reason: str, stuck: int = 0) -> AdaptResult:
        return AdaptResult(
            fitted,
            agreement,
            engaged,
            reason,
            learned_on=learned_on,
            learned_clear=learned_clear,
            threshold_reason=threshold_reason,
            stuck_days=stuck,
            partial_learned=partial_learned,
        )

    if days < ENGAGE_DAYS:
        # Rounded down, so 6.96 days doesn't read as "7.0 of 7".
        shown = math.floor(days * 10) / 10
        return result(False, f"collecting history ({shown:.1f} of {ENGAGE_DAYS} days)")
    if agreement is not None and 1.0 - agreement > STUCK_SHARE:
        stuck_days += 1
        message = f"stuck on: held the room through {1.0 - agreement:.0%} of its long silences"
        if job.engaged and stuck_days < STUCK_DAYS_TO_DISENGAGE:
            # Already on the tracker: one bad day isn't enough to drop it.
            return result(True, "", stuck_days)
        return result(False, message, stuck_days)
    return result(True, "")


def _finite(params: TrackerParams) -> bool:
    """Whether every transition and emission value is a finite number."""
    return bool(
        np.isfinite(params.transitions).all()
        and all(np.isfinite(t).all() for t in params.emissions)
    )


def long_silences(steps: Steps, *, sleeping: bool) -> np.ndarray:
    """``(T,)`` bool: inside a long silence of every readable channel.

    Silences of ``QUIET_EMPTY_HOURS`` or more, trimmed by
    ``_QUIET_MARGIN_STEPS`` at each end. In a sleeping room a silence that
    touches the sleep window must last ``QUIET_EMPTY_HOURS_SLEEPING``, since
    a sleeper is still for hours; one wholly outside it needs only
    ``QUIET_EMPTY_HOURS`` (#767). A lived-in bedroom never goes 16 hours
    quiet, so with the long rule alone it was never checked. A silence still
    going on counts once it is long enough, so a tracker stuck on through it
    is caught before anything moves again.
    """
    total = steps.length
    mask = np.zeros(total, dtype=bool)
    any_on = np.asarray(
        steps.on.any(axis=0) if steps.on.shape[0] else np.zeros(total), dtype=bool
    )
    night = steps.night.astype(bool)
    short = round(QUIET_EMPTY_HOURS * 3600 / STEP_SECONDS)
    long = round(QUIET_EMPTY_HOURS_SLEEPING * 3600 / STEP_SECONDS)
    for start, end in _runs(~any_on & steps.heard):
        if start == 0:
            continue
        needed = long if sleeping and night[start:end].any() else short
        if end - start >= needed:
            mask[start + _QUIET_MARGIN_STEPS : end - _QUIET_MARGIN_STEPS] = True
    return mask


def held_pir(on: list[bool], earlier: list[bool], kinds: list[str]) -> list[bool]:
    """``on``, with each PIR channel kept on if it was on ``earlier`` in the step.

    A PIR pulse shorter than a step is on at one look and off at the next;
    the step still saw someone move (#841). Other kinds keep their latest
    state.
    """
    return [
        value
        or (c < len(earlier) and earlier[c] and c < len(kinds) and kinds[c] == KIND_PIR)
        for c, value in enumerate(on)
    ]


class RoomTracker:
    """One room's tracker: steps live, adapts daily, decides when to engage."""

    def __init__(self, state: TrackerState | None = None) -> None:
        """Initialise from saved state, or empty."""
        self.state: TrackerState = state or TrackerState()
        self._belief: list[float] = list(self.state.belief or INITIAL_BELIEF)
        self._window: deque[tuple[list[bool], bool, list[bool]]] = deque(
            maxlen=SIGNAL_WINDOW_STEPS
        )
        self._doors_open: bool = False
        self._has_doors: bool = True
        #: Seen, quiet steps in a row before the current one, and the count
        #: the current step started from (for a revise). An unseen step
        #: breaks the run: an outage isn't quiet (#777).
        self._quiet_run: int = 0
        self._quiet_before: int = 0
        self._neighbours: dict[str, bool | None] = {}
        #: When each channel last read on, unless it has read off since.
        self._read_on: dict[str, datetime] = {}
        self._defaults: TrackerParams | None = None
        #: Bumped when the channels change, so a fit of the old room is refused.
        self._generation: int = 0
        #: The step in progress: the belief and inputs before it, and whether
        #: it has an edge. None when there's no step to redo.
        self._before: tuple[list[float], bool, dict[str, bool | None]] | None = None
        self._edge: bool = False
        #: The step in progress's channel bits, so a later look in the same
        #: step keeps a PIR that was on earlier in it (#841).
        self._step_on: list[bool] = []
        #: The last look's raw channel states. A sensor changing refreshes the
        #: coordinator, so a PIR on at the last look of the step before was
        #: still on when this step began (#841). Empty after a gap.
        self._last_look: list[bool] = []
        #: Whether the last look was in the sleep window; None before one.
        self._night: bool | None = None
        #: Whether each channel could be read at the last step taken.
        self._known: list[bool] = []
        #: Whether this process has taken a step since it started (or since
        #: the room was reconfigured): the first one counts as an edge.
        self._started: bool = False

    @property
    def _partial_override(self) -> dict[str, bool]:
        """The area's partial-coverage settings (#767): channel -> partial."""
        return self.state.partial_override

    # -- configuration --

    def configure(
        self,
        channels: list[str],
        kinds: list[str],
        group: str,
        partial_override: dict[str, bool] | None = None,
    ) -> None:
        """Set the room's channels, purpose group and partial-coverage settings.

        A change of channels makes the history and fitted values meaningless,
        so both are dropped and the room starts over (on decay meanwhile).
        A change of group only changes which defaults apply; a change of a
        channel's kind also drops the stored fit, keeping the history, so the
        next tick refits under the new kind's rules. The partial-coverage
        settings (#767) apply from the next step; the history is kept.
        """
        override = {
            c: bool(v) for c, v in (partial_override or {}).items() if c in channels
        }
        if override != self.state.partial_override:
            # A changed setting (compared with the one saved alongside the
            # fit, so a change across a restart counts too): the stored fit
            # and any fit running now assumed the old coverage; refit on the
            # next tick.
            self._generation += 1
            self.state.fitted_at = None
            self.state.partial_override = override
        if channels != self.state.channels:
            self.state = TrackerState(
                channels=list(channels), partial_override=override
            )
            self._belief = list(INITIAL_BELIEF)
            self._window.clear()
            self._before = None
            self._step_on = []
            self._last_look = []
            self._started = False
            self._quiet_run = 0
            self._quiet_before = 0
            self._generation += 1
        if kinds != self.state.kinds or group != self.state.group:
            if self.state.kinds and kinds != self.state.kinds:
                # A sensor changed kind (#896): the stored fit was made under
                # the old kind's rules, so the defaults stand in until the
                # next tick refits from the history, which stays.
                self.state.params = None
                self.state.fitted_at = None
                # Learned coverage was learned under the old kind too: a PIR
                # mustn't keep a presence channel's "partial" flag. Explicit
                # overrides stay.
                for channel, old, new in zip(
                    self.state.channels, self.state.kinds, kinds, strict=False
                ):
                    if old != new:
                        _ = self.state.partial_learned.pop(channel, None)
            self.state.kinds = list(kinds)
            self.state.group = group
            self._defaults = None
            # A fit running now used the old kinds' defaults and labels.
            self._generation += 1

    def rename_entity(self, old: str, new: str) -> None:
        """Follow a channel's new entity id, keeping its column and history."""
        state = self.state
        state.channels = [new if c == old else c for c in state.channels]
        # What was found and set for it goes with it: a part-of-the-room
        # sensor that lost its flag would let its "off" empty the room.
        rekey(state.partial_learned, old, new)
        rekey(state.partial_override, old, new)
        rekey(self._read_on, old, new)

    @property
    def defaults(self) -> TrackerParams:
        """The shipped starting values for this room."""
        if self._defaults is None:
            self._defaults = default_params(self.state.group, self.state.kinds)
        return self._defaults

    @property
    def params(self) -> TrackerParams:
        """The values in use: the room's own once fitted, else the defaults."""
        # Tied in place (idempotent): a fit stored before #777 is read the same way.
        return floor_arrival(
            tie_phantom(self.state.params or self.defaults, self.state.kinds)
        )

    @property
    def partial(self) -> list[bool]:
        """Per channel, whether it covers only part of the room (#767).

        The area's setting if it has one, else what the fit learned, else
        room-wide.
        """
        learned = self.state.partial_learned
        return [
            self._partial_override.get(c, learned.get(c, False))
            for c in self.state.channels
        ]

    # -- live --

    def observe(
        self,
        now: datetime,
        *,
        channel_on: dict[str, bool | None],
        doors_open: bool | None,
        neighbour_present: dict[str, bool | None],
        night: bool,
        observed: bool = True,
        has_doors: bool = True,
        masked: bool = False,
        whole_step: bool = False,
    ) -> None:
        """Take one look: record the step and update the belief.

        Steps sit on the 10 s clock counted from the history's start, so the
        history keeps wall-clock time. A look within the step already taken
        revises that step (the latest look stands; an edge seen in either
        counts), so an arrival shows on the refresh it triggers rather than
        at the next tick. Missed steps are recorded as breaks, which carry no
        evidence, and the belief carries on across them. After a gap of more
        than ``MAX_GAP_SECONDS``, or on the first look after a restart, the
        step counts as an edge: a door may have opened unseen.

        Args:
            now: When.
            channel_on: Each channel's state: on, off, or None when unreadable.
            doors_open: Whether a door of the room reads open; None when no
                door can be read, which keeps the last known state (an
                unreadable door coming back open is not an opening).
            neighbour_present: Each adjacent room's raw activity.
            night: Whether it's in the sleep window.
            observed: False when the room's motion sensors can't be read:
                the step is recorded as unseen, not as quiet.
            has_doors: Whether the room has a door sensor. Without one, its
                motion sensors coming on after ``ONSET_QUIET_SECONDS`` of quiet
                count as an edge (#777). In a passageway they also do with
                one, while an adjacent room is active (#1070).
            masked: A channel that is on reads off only because it is held
                off (media while away, #831). The room isn't seen quiet, so
                the channel reading on again later isn't an arrival.
            whole_step: ``channel_on`` already says what each channel did
                over the whole step (a replay, which reads the recorder), so
                a PIR isn't carried over from the last look (#841).
        """
        now = ensure_utc_datetime(now)
        self._night = night
        if doors_open is None:
            doors_open = self._doors_open
        history = self.state.history
        # A player that stops counting (#1106) is unknown at once: only a sensor
        # that can't be read is taken as off for having just been on.
        known = [
            channel_on.get(entity_id) is not None
            or (kind != KIND_MEDIA and self._dropped(entity_id, now))
            for entity_id, kind in zip(
                self.state.channels, self.state.kinds, strict=True
            )
        ]
        for entity_id in self.state.channels:
            if channel_on.get(entity_id) is True:
                self._read_on[entity_id] = now
            elif channel_on.get(entity_id) is False:
                _ = self._read_on.pop(entity_id, None)
        on = [channel_on.get(entity_id) is True for entity_id in self.state.channels]
        resumed = False
        if not history.runs:
            history.start = None
        else:
            slot = history.slot_of(now)
            last = history.length - 1
            if slot <= last:
                if not observed:
                    self._last_look = []  # an unreadable look: nothing carries
                # An unreadable look doesn't revise the step: the last
                # readable one stands (unseen, not quiet).
                if observed and slot == last and self._before is not None:
                    self._revise(
                        on,
                        doors_open,
                        neighbour_present,
                        night,
                        has_doors,
                        masked,
                        known,
                    )
                return
            missing = slot - last - 1
            if not observed:
                # The motion sensors can't be read: an unseen step, like a gap.
                self._skip(missing + 1, now, night)
                return
            if missing:
                self._last_look = []  # unseen steps between: nothing carries
            resumed = not self._started or missing * STEP_SECONDS > MAX_GAP_SECONDS
            if missing >= _HISTORY_STEPS:
                # Away for longer than the history holds: it starts over.
                self.state.history = history = History()
            elif missing:
                history.append(_BREAK, now, count=missing)
            self._coast(missing, night)
        if not observed:
            return
        if whole_step:
            # A whole-step reading isn't a look: a live look after a replay
            # mustn't carry it over.
            self._last_look = []
        else:
            carried, self._last_look = self._last_look, list(on)
            on = held_pir(on, carried, self.state.kinds)
        known = [
            readable or (active and kind == KIND_PIR)
            for active, readable, kind in zip(on, known, self.state.kinds, strict=True)
        ]
        self._started = True
        motion = [
            active
            for active, kind in zip(on, self.state.kinds, strict=False)
            if kind != KIND_MEDIA
        ]
        edge = (
            resumed
            or _rising(
                doors_open, neighbour_present, self._doors_open, self._neighbours
            )
            or self._unseen_arrival(
                motion, self._quiet_run, has_doors, neighbour_present
            )
        )
        self._has_doors = has_doors
        # A held-off channel means the room wasn't quiet: a later look in
        # this step mustn't count an onset from the quiet before it.
        self._quiet_before = 0 if masked else self._quiet_run
        self._quiet_run = (
            0
            if any(motion) or masked or not self._motion_read(known)
            else self._quiet_run + 1
        )
        self._before = (list(self._belief), self._doors_open, dict(self._neighbours))
        self._step_on = list(on)
        self._edge = edge
        self._doors_open = doors_open
        self._neighbours = _last_readable_neighbours(
            self._neighbours, neighbour_present
        )
        neighbour_values = list(neighbour_present.values())
        neighbour_known = _neighbours_known(neighbour_values)
        history.append(
            _record(
                on,
                edge,
                any(value is True for value in neighbour_values),
            ),
            now,
            readability=_readability_record(known, neighbour_known),
        )
        self._window.append((on, edge, known))
        self._step(on, night, known)

    def _skip(self, count: int, now: datetime, night: bool) -> None:
        """Record ``count`` unseen steps ending now, and carry the belief on."""
        history = self.state.history
        if count >= _HISTORY_STEPS:
            self.state.history = History()
        else:
            history.append(_BREAK, now, count=count)
        self._coast(count, night)
        # A later look in this step mustn't redo it from an older belief.
        self._before = None
        self._last_look = []

    def _dropped(self, entity_id: str, now: datetime) -> bool:
        """Whether an unreadable channel was on until just now."""
        since = self._read_on.get(entity_id)
        return since is not None and (now - since).total_seconds() <= DROPPED_SECONDS

    def _motion_read(self, known: list[bool]) -> bool:
        """Whether a motion sensor could be read, or the room has none to read."""
        motion = [
            readable
            for readable, kind in zip(known, self.state.kinds, strict=True)
            if kind != KIND_MEDIA
        ]
        return not motion or any(motion)

    @staticmethod
    def _onset(on: list[bool], quiet_steps: int) -> bool:
        """Whether ``on`` starts activity after ``ONSET_QUIET_SECONDS`` seen quiet."""
        return any(on) and quiet_steps >= _ONSET_QUIET_STEPS

    def _unseen_arrival(
        self,
        motion: list[bool],
        quiet_steps: int,
        has_doors: bool,
        neighbour_present: dict[str, bool | None],
    ) -> bool:
        """Whether the room's own onset is an arrival no door or neighbour showed.

        Always in a room with no door sensor (#777). With one, a door is how
        people come in and motion without it is suspect, except in a
        passageway: a hallway's sensor is often on the front door, while
        people walk in from rooms that were active already, so none lights
        up (#1070). There it counts while an adjacent room is active.
        """
        if not self._onset(motion, quiet_steps):
            return False
        return not has_doors or (
            self.state.group == GROUP_PASSAGEWAY
            and any(present is True for present in neighbour_present.values())
        )

    def _revise(
        self,
        on: list[bool],
        doors_open: bool,
        neighbour_present: dict[str, bool | None],
        night: bool,
        has_doors: bool = True,
        masked: bool = False,
        known: list[bool] | None = None,
    ) -> None:
        """Redo the step in progress with a later look.

        The latest look stands, except that a PIR on at any look in the step
        stays on for it: a pulse shorter than a step, on at one look and off
        by the next, is still someone moving (#841). A presence sensor or
        media player keeps its latest state.
        """
        if self._before is None:
            return
        if known is None:
            known = [True] * len(on)
        self._last_look = list(on)
        on = held_pir(on, self._step_on, self.state.kinds)
        known = [
            readable or (active and kind == KIND_PIR)
            for active, readable, kind in zip(on, known, self.state.kinds, strict=True)
        ]
        self._step_on = list(on)
        motion = [
            active
            for active, kind in zip(on, self.state.kinds, strict=False)
            if kind != KIND_MEDIA
        ]
        belief, doors_before, neighbours_before = self._before
        neighbour_baseline = {
            name: reading if reading is not None else self._neighbours.get(name)
            for name, reading in neighbours_before.items()
        }
        for name, reading in self._neighbours.items():
            _ = neighbour_baseline.setdefault(name, reading)
        self._edge = (
            self._edge
            or _rising(doors_open, neighbour_present, doors_before, neighbour_baseline)
            or self._unseen_arrival(
                motion, self._quiet_before, has_doors, neighbour_present
            )
        )
        if masked:
            # As in observe: this look's own motion onset still counts, but
            # a later look in the step mustn't count the held-off player
            # reading on again as one.
            self._quiet_before = 0
        self._has_doors = has_doors
        self._quiet_run = (
            0
            if any(motion) or masked or not self._motion_read(known)
            else self._quiet_before + 1
        )
        self._doors_open = doors_open
        self._neighbours = _last_readable_neighbours(
            self._neighbours, neighbour_present
        )
        neighbour_values = list(neighbour_present.values())
        neighbour_known = _neighbours_known(neighbour_values)
        self.state.history.replace_last(
            _record(
                on,
                self._edge,
                any(value is True for value in neighbour_values),
            ),
            readability=_readability_record(known, neighbour_known),
        )
        self._window[-1] = (on, self._edge, known)
        self._belief = list(belief)
        self._step(on, night, known)

    def _coast(self, missing: int, night: bool) -> None:
        """Carry the belief across ``missing`` unseen steps (no evidence)."""
        if missing <= 0:
            return
        self._quiet_run = 0  # unseen steps aren't quiet
        silent = [False] * len(self.state.channels)
        unknown = [False] * len(self.state.channels)
        for _ in range(min(missing, SIGNAL_WINDOW_STEPS)):
            self._window.append((silent, False, unknown))
        m = self.params.transitions[int(night)]
        belief = self._belief
        for _ in range(min(missing, _COAST_MAX_STEPS)):
            belief = [
                sum(belief[i] * m[i][j] for i in range(STATES)) for j in range(STATES)
            ]
        total = sum(belief)
        self._belief = (
            [x / total for x in belief] if total > 0 else list(INITIAL_BELIEF)
        )
        # What is saved must follow the belief across an unseen stretch too.
        self.state.belief = self._belief

    def _step(self, on: list[bool], night: bool, known: list[bool]) -> None:
        self._known = list(known)
        params = self.params
        width = len(self._window)
        window_on = np.array([w[0] for w in self._window], dtype=bool).T.reshape(
            len(on), width
        )
        window_edge = np.array([w[1] for w in self._window], dtype=bool)
        window_known = np.array([w[2] for w in self._window], dtype=bool).T.reshape(
            len(on), width
        )
        signal = signal_at(window_on, window_edge, window_known)
        key = int(signal) * 2 + int(night)
        m = params.transitions[key]
        v = [
            sum(self._belief[i] * m[i][j] for i in range(STATES)) for j in range(STATES)
        ]
        prev = self._window[-2][0] if width > 1 else [False] * len(on)
        partial = self.partial
        kinds = self.state.kinds
        # A PIR on silences a presence channel's "off" (#798), as in the fit.
        pir_on = any(
            value for value, kind in zip(on, kinds, strict=False) if kind == KIND_PIR
        )
        # Channels held on (on now and at the step before), as in the fit (#850).
        held = [bool(value and was) for value, was in zip(on, prev, strict=False)]
        for c, value in enumerate(on):
            if not known[c]:
                continue  # says nothing, neither on nor off
            if not value and partial[c]:
                continue  # a bed sensor off says nothing about the room (#767)
            if not value and pir_on and c < len(kinds) and kinds[c] == KIND_PRESENCE:
                continue  # silent presence beside a moving PIR says nothing (#798)
            if (
                not value
                and c < len(kinds)
                and kinds[c] in (KIND_PIR, KIND_PRESENCE)
                and any(h for i, h in enumerate(held) if i != c)
            ):
                # A quiet PIR (#850) or presence sensor (#945) beside a held
                # one: someone still, or out of that sensor's view.
                continue
            table = params.emissions[c]
            for state in range(STATES):
                p = table[state, int(night), int(prev[c])]
                v[state] *= p if value else 1.0 - p
        z = sum(v)
        self._belief = [x / z for x in v] if z > 0 else list(INITIAL_BELIEF)
        self.state.belief = self._belief

    @property
    def probability(self) -> float:
        """P(occupied) now."""
        return self._belief[ACTIVE] + self._belief[STILL]

    @property
    def clear_level(self) -> float:
        """The level the room clears below: learned, or :func:`clear_level`."""
        if self.state.learned_clear is not None:
            return self.state.learned_clear
        if self._night is None or not self.state.channels:
            return CLEAR_DEFAULT
        known = self._known
        unheard = [
            covers_part or (c < len(known) and not known[c])
            for c, covers_part in enumerate(self.partial)
        ]
        return clear_level(self.params, unheard, self.state.group, night=self._night)

    @property
    def belief(self) -> tuple[float, ...]:
        """The belief over ``(ACTIVE, STILL, EMPTY, PHANTOM)``."""
        return tuple(self._belief)

    @property
    def engaged(self) -> bool:
        """Whether the area should use the tracker rather than decay."""
        return self.state.engaged

    # -- daily --

    def snapshot(self, slider: float = 0.5) -> AdaptJob:
        """What the daily fit needs, copied so live steps can carry on.

        Take it in the event loop, run :func:`run_adapt` on it in an
        executor, and hand the result back to :meth:`apply_adapt`.

        Args:
            slider: The area's configured threshold.
        """
        state = self.state
        return AdaptJob(
            slider=slider,
            learned_on=state.learned_on,
            learned_clear=state.learned_clear,
            channels=list(state.channels),
            kinds=list(state.kinds),
            group=state.group,
            history=History(
                start=state.history.start,
                runs=[list(run) for run in state.history.runs],
                readability_runs=list(state.history.readability_runs),
            ),
            start=(state.params or self.defaults).copy(),
            prior=self.defaults.copy(),
            warm=state.params is not None,
            engaged=state.engaged,
            stuck_days=state.stuck_days,
            generation=self._generation,
            partial_learned=dict(state.partial_learned),
            partial_override=dict(self._partial_override),
        )

    def job_is_current(self, job: AdaptJob) -> bool:
        """Whether a fit job was taken under the room's current configuration."""
        return (
            job.generation == self._generation and job.channels == self.state.channels
        )

    def apply_adapt(self, job: AdaptJob, result: AdaptResult, now: datetime) -> None:
        """Take a finished fit, unless the room was reconfigured meanwhile."""
        if not self.job_is_current(job):
            return
        state = self.state
        if result.params is not None:
            state.params = result.params
        state.fitted_at = ensure_utc_datetime(now)
        state.empty_agreement = result.empty_agreement
        state.engaged = result.engaged
        state.reason = result.reason
        state.stuck_days = result.stuck_days
        state.learned_on = result.learned_on
        state.learned_clear = result.learned_clear
        state.threshold_reason = result.threshold_reason
        if result.partial_learned is not None:
            state.partial_learned = dict(result.partial_learned)

    def adapt(
        self, now: datetime, sleep_start: str | None, sleep_end: str | None
    ) -> dict[str, Any]:
        """Snapshot, fit and apply in one go (tests and offline use).

        Returns:
            A summary for diagnostics.
        """
        job = self.snapshot()
        self.apply_adapt(job, run_adapt(job, sleep_start, sleep_end), now)
        return self.summary()

    def smoothed_probability(
        self, sleep_start: str | None, sleep_end: str | None
    ) -> tuple[Steps, np.ndarray]:
        """The hindsight P(occupied) over the history, for the learned threshold."""
        steps = self.state.history.steps(
            len(self.state.channels), sleep_start, sleep_end
        )
        keys = _keys(signal_series(steps), steps)
        params = self.params
        em = _emission_matrix(params, steps, self.partial, self.state.kinds)
        alpha = forward(params, em, keys)
        beta = _backward(params, em, keys)
        smoothed = alpha * beta
        smoothed /= smoothed.sum(axis=1, keepdims=True)
        return steps, occupied_probability(smoothed)

    def summary(self) -> dict[str, Any]:
        """For diagnostics."""
        state = self.state
        return {
            "engaged": state.engaged,
            "reason": state.reason,
            "group": state.group,
            "channels": dict(zip(state.channels, state.kinds, strict=False)),
            # Channels covering only part of the room, and why (#767).
            "partial": {
                c: "setting" if c in self._partial_override else "learned"
                for c, flag in zip(state.channels, self.partial, strict=True)
                if flag
            },
            "history_days": round(
                state.history.observed_steps * STEP_SECONDS / 86400, 2
            ),
            "fitted_at": state.fitted_at.isoformat() if state.fitted_at else None,
            "empty_agreement": None
            if state.empty_agreement is None
            else round(state.empty_agreement, 4),
            "learned_threshold": {
                "on": state.learned_on,
                "clear": state.learned_clear,
                "reason": state.threshold_reason,
            },
            "probability": round(self.probability, 4),
            "belief": self.belief_summary(),
        }

    def belief_summary(self) -> dict[str, float]:
        """The belief by state name, rounded: one read of one list."""
        return {
            name: round(value, 4)
            for name, value in zip(
                ("active", "still", "empty", "phantom"), self._belief, strict=True
            )
        }


def logit_of(probability: float) -> float:
    """Log-odds, clamped to the integration's probability bounds."""
    from ..utils import clamp_probability  # noqa: PLC0415

    p = clamp_probability(probability)
    return math.log(p / (1.0 - p))
