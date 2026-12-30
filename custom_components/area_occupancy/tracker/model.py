"""The room tracker's model: what a room is and what its sensors say.

The four states, the sensor kinds and purpose groups, the parameters and their
shipped defaults, a run of steps as arrays, the signal of a way in or out, each
step's emissions and the forward and backward filters. Plain arithmetic with no
live state; every other tracker module builds on it, and it imports none of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..const import DECAY_INTERVAL

__all__ = [
    "ACTIVE",
    "ARRIVAL_FLOOR",
    "EMPTY",
    "GROUP_BATHROOM",
    "GROUP_OTHER",
    "GROUP_PASSAGEWAY",
    "GROUP_SLEEPING",
    "INITIAL_BELIEF",
    "KINDS",
    "KIND_MEDIA",
    "KIND_PIR",
    "KIND_PRESENCE",
    "PHANTOM",
    "SIGNAL_WINDOW_STEPS",
    "STATES",
    "STEP_SECONDS",
    "STILL",
    "_ONSET_AFTER_STEPS",
    "_ONSET_BACK_STEPS",
    "_QUIET_ENTER",
    "_QUIET_LEAVE",
    "Steps",
    "TrackerParams",
    "_backward",
    "_emission_matrix",
    "_fixed_transitions",
    "_keys",
    "_runs",
    "default_params",
    "floor_arrival",
    "forward",
    "initial_emissions",
    "initial_transitions",
    "occupied_probability",
    "off_beside_held_ignored",
    "preload_defaults",
    "presence_off_ignored",
    "purpose_group",
    "signal_at",
    "signal_series",
    "tie_phantom",
]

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


def purpose_group(purpose: str | None) -> str:
    """The group of an area purpose: three have their own, the rest "other"."""
    own = (GROUP_SLEEPING, GROUP_PASSAGEWAY, GROUP_BATHROOM)
    return next((group for group in own if group == purpose), GROUP_OTHER)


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


_DEFAULTS_FILE = Path(__file__).with_name("room_tracker_defaults.json")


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
    costs more than the arithmetic. One long list per state, not one short
    list per step: a fortnight is 120,000 steps, and that many new lists make
    Python stop everything, Home Assistant included, to look for garbage.
    """
    total = emissions.shape[0]
    mats = [params.transitions[k].tolist() for k in range(4)]
    em = emissions.T.tolist()
    out = [[0.0] * total for _ in range(STATES)]
    v = list(belief)
    for t in range(total):
        if t:
            m = mats[keys[t]]
            v = [
                v[0] * m[0][j] + v[1] * m[1][j] + v[2] * m[2][j] + v[3] * m[3][j]
                for j in range(STATES)
            ]
        v = [v[j] * em[j][t] for j in range(STATES)]
        z = v[0] + v[1] + v[2] + v[3]
        v = [x / z for x in v] if z > 0 else list(INITIAL_BELIEF)
        for j in range(STATES):
            out[j][t] = v[j]
    return np.stack(out, axis=1)


def _backward(
    params: TrackerParams, emissions: np.ndarray, keys: np.ndarray
) -> np.ndarray:
    # One list per state, as in :func:`forward`.
    total = emissions.shape[0]
    mats = [params.transitions[k].tolist() for k in range(4)]
    em = emissions.T.tolist()
    out = [[1.0] * total for _ in range(STATES)]
    v = [1.0] * STATES
    for t in range(total - 1, 0, -1):
        m = mats[keys[t]]
        w = [em[j][t] * v[j] for j in range(STATES)]
        v = [
            m[i][0] * w[0] + m[i][1] * w[1] + m[i][2] * w[2] + m[i][3] * w[3]
            for i in range(STATES)
        ]
        z = v[0] + v[1] + v[2] + v[3]
        v = [x / z for x in v] if z > 0 else [1.0] * STATES
        for j in range(STATES):
            out[j][t - 1] = v[j]
    return np.stack(out, axis=1)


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


def occupied_probability(belief: np.ndarray) -> np.ndarray:
    """P(occupied) from beliefs: ``ACTIVE + STILL``."""
    occupied: np.ndarray = belief[..., ACTIVE] + belief[..., STILL]
    return occupied
