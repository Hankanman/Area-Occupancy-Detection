"""The room tracker: is anyone still in this room? (#743, #734).

Plain English first. A room's sensors tell us when someone moves, not
whether anyone is there. A sleeper, reader or someone in the shower can
stay quiet while still in the room. A TV on a timer or a stray PIR trigger
can make an empty room look busy. The half-life decay answers how long
it has been quiet. This tracker estimates whether the room is occupied.

How it works (the sojourn model)
--------------------------------

Each room has four hidden states: ACTIVE (occupied and moving), STILL
(occupied and quiet), EMPTY, and PHANTOM (empty with spurious activity).
The causal filter updates their probabilities every STEP_SECONDS. The
reported occupancy probability is P(ACTIVE) + P(STILL).

A door opening or a neighbour becoming active can make an arrival or
departure more likely, but only near recent activity in the room itself.
Without a door, the room's own motion onset after observed quiet can
also open the live gate (#777). A media player is emission evidence, not
motion evidence for this gate. A restart is a possible crossing, not a
verified door opening or neighbour onset. Transitions without a signal
are possible; the gate is not proof of anyone crossing a boundary.

Each channel has a probability of being on by hidden state, day/night,
and its previous reading. An unavailable channel carries no evidence.
A partial sensor reading off does not tell us the room is empty (#767).
A presence sensor reading off is also ignored beside an active PIR (#798).

Where the numbers come from
---------------------------

Defaults come from room_tracker_defaults.json, fitted offline from the
simulated households (scripts/fit_tracker_defaults.py). The integration
can preload the file off the event loop. The home uses a MAP fit anchored
at these defaults when it has enough observed history and plausible empty
examples. A fully observed gap between PIR visits needs two door cues, or
two independent neighbour onsets and a longer quiet interval. These are
weak labels, not ground truth. Silence alone is never a label, and the
fit does not propagate vacancy through a phantom. Sleeping rooms do not
use these ambiguous empty labels. Coverage can still be learned from
paired PIR/presence observations, independently of vacancy labels.

The area uses half-life decay before engagement and when repeated,
corroborated quiet gaps indicate a stuck-on tracker. Without credible
labels the tracker can use its defaults after ENGAGE_DAYS; it does not
fit a new model from silence. Learned decision levels remain disabled
(#499) because model hindsight is not independent occupancy evidence.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from functools import lru_cache
from itertools import pairwise
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np

from ..const import DECAY_INTERVAL
from ..time_utils import ensure_utc_datetime, to_local

# --- Time base and hidden states -------------------------------------------

#: The coordinator tick, in seconds.
STEP_SECONDS = float(DECAY_INTERVAL)
if not math.isfinite(STEP_SECONDS) or STEP_SECONDS <= 0:
    raise ValueError("DECAY_INTERVAL must be finite and positive")

ACTIVE, STILL, EMPTY, PHANTOM = range(4)
STATES = 4
INITIAL_BELIEF = (0.25, 0.25, 0.45, 0.05)
KIND_PIR, KIND_PRESENCE, KIND_MEDIA = "pir", "presence", "media"
KINDS = (KIND_PIR, KIND_PRESENCE, KIND_MEDIA)
GROUP_SLEEPING, GROUP_PASSAGEWAY, GROUP_BATHROOM, GROUP_OTHER = (
    "sleeping",
    "passageway",
    "bathroom",
    "other",
)

# --- Signal, history and adaptation settings -------------------------------

#: A crossing cue must be close to motion in the room to affect the filter.
SIGNAL_SECONDS, ONSET_BACK_SECONDS, ONSET_AFTER_SECONDS, GATE_SECONDS = (
    120.0,
    120.0,
    180.0,
    120.0,
)
#: Rolling history size and minimum observed days before engagement.
HISTORY_DAYS, ENGAGE_DAYS = 14, 7
#: Outage duration for a synthetic edge; quiet duration for a doorless onset.
MAX_GAP_SECONDS, ONSET_QUIET_SECONDS = 60.0, 60.0
#: Long-silence diagnostics only. Neither threshold is a training label.
QUIET_EMPTY_HOURS, QUIET_EMPTY_HOURS_SLEEPING = 3.0, 16.0
#: A repeated high held share in corroborated gaps triggers the fallback.
STUCK_SHARE, STUCK_DAYS_TO_DISENGAGE = 0.5, 2
#: First fit versus daily warm fit.
FIT_ITERATIONS, FIT_WARM_ITERATIONS = 8, 2
#: Prior weights, in pseudo-observations.
TRAIN_TRANSITION_PRIOR, ADAPT_TRANSITION_PRIOR, ADAPT_EMISSION_PRIOR = (
    1000.0,
    2000.0,
    2000.0,
)
#: Structural near-zero transitions and no-signal starting rates.
_NEVER, _QUIET_LEAVE, _QUIET_ENTER, _QUIET_STILL_LEAVE = 1e-7, 1e-4, 1e-5, 1e-6
#: Offline truth can strongly constrain the fit; household labels cannot.
_CLAMP, _EPS = 1e-6, 1e-12
_HOME_LABEL_CLAMP = 0.1
_HOME_LABEL_MAX_STEPS_PER_GAP_SECONDS = 60.0
#: Keep missed entry cues from trapping real arrivals in PHANTOM (#778).
ARRIVAL_FLOOR = 0.001
#: Run-length record for a slot with no observation.
_BREAK = -1
_DEFAULTS_FILE = Path(__file__).with_name("room_tracker_defaults.json")


def _steps(seconds: float) -> int:
    return math.ceil(seconds / STEP_SECONDS)


_SIGNAL_STEPS = math.floor(SIGNAL_SECONDS / STEP_SECONDS)
_ONSET_BACK_STEPS = math.floor(ONSET_BACK_SECONDS / STEP_SECONDS)
_ONSET_AFTER_STEPS = math.floor(ONSET_AFTER_SECONDS / STEP_SECONDS)
_GATE_STEPS = math.floor(GATE_SECONDS / STEP_SECONDS)
SIGNAL_WINDOW_STEPS = max(
    _SIGNAL_STEPS + 1,
    _GATE_STEPS + 1,
    _ONSET_AFTER_STEPS + max(1, _ONSET_BACK_STEPS) + 1,
)
_ONSET_QUIET_STEPS = _steps(ONSET_QUIET_SECONDS)
_HISTORY_STEPS = _steps(HISTORY_DAYS * 86400)
_EPISODE_GAP_STEPS = _steps(120)
_EPISODE_MIN_RUNS, _EPISODE_MIN_STEPS = 3, _steps(60)
_SETTLE_STEPS, _MIN_EMPTY_STEPS = _steps(300), _steps(600)
_QUIET_MARGIN_STEPS = _steps(1800)


# --- Night ------------------------------------------------------------------


@lru_cache(maxsize=64)
def parse_time(value: str | None) -> time | None:
    """Parse an HH:MM:SS configuration value; invalid values mean no window."""
    if not value:
        return None
    try:
        return datetime.strptime(value, "%H:%M:%S").time()
    except TypeError, ValueError:
        return None


def _sleep_window(start: str | None, end: str | None) -> tuple[time, time] | None:
    a, b = parse_time(start), parse_time(end)
    return (a, b) if a is not None and b is not None and a != b else None


def is_night(now: datetime, sleep_start: str | None, sleep_end: str | None) -> bool:
    """Test local wall-clock time, including a sleep window that wraps midnight."""
    window = _sleep_window(sleep_start, sleep_end)
    if window is None:
        return False
    start, end = window
    current = to_local(ensure_utc_datetime(now)).time()
    return start <= current < end if start < end else current >= start or current < end


# --- Parameters -------------------------------------------------------------


def _fixed_transitions(key: int, *, learn_quiet: bool) -> dict[tuple[int, int], float]:
    """Return the probabilities held fixed for a signal/day-night transition key."""
    fixed = {
        (EMPTY, STILL): _NEVER,
        (PHANTOM, STILL): _NEVER,
        (ACTIVE, PHANTOM): _NEVER,
        (STILL, PHANTOM): _NEVER,
    }
    if key < 2:
        fixed[PHANTOM, ACTIVE] = ARRIVAL_FLOOR
        if not learn_quiet:
            fixed.update(
                {
                    (ACTIVE, EMPTY): _QUIET_LEAVE,
                    (EMPTY, ACTIVE): ARRIVAL_FLOOR,
                    (STILL, EMPTY): _QUIET_STILL_LEAVE,
                }
            )
    return fixed


def initial_transitions() -> np.ndarray:
    """Return the built-in transition matrices, indexed by signal * 2 + night."""
    result = np.zeros((4, STATES, STATES))
    for key, m in enumerate(result):
        signal = key >= 2
        m[ACTIVE, STILL] = 0.01
        m[ACTIVE, EMPTY] = 0.2 if signal else _QUIET_LEAVE
        m[STILL, ACTIVE] = 0.002
        m[STILL, EMPTY] = 0.05 if signal else _QUIET_STILL_LEAVE
        m[EMPTY, ACTIVE] = 0.3 if signal else ARRIVAL_FLOOR
        m[EMPTY, PHANTOM] = 0.001
        m[PHANTOM, ACTIVE], m[PHANTOM, EMPTY] = ARRIVAL_FLOOR, 0.1
        for (i, j), value in _fixed_transitions(key, learn_quiet=False).items():
            m[i, j] = value
        np.fill_diagonal(m, 1 - m.sum(axis=1))
    return result


def initial_emissions() -> np.ndarray:
    """Return one channel table indexed by state, night, and previous reading."""
    table = np.empty((STATES, 2, 2))
    table[:, :, 0] = np.array([0.05, 0.002, 0.0005, 0.05])[:, None]
    table[:, :, 1] = np.array([0.9, 0.9, 0.5, 0.8])[:, None]
    return table


def _valid_table(table: np.ndarray, shape: tuple[int, ...]) -> bool:
    return bool(
        table.shape == shape
        and np.isfinite(table).all()
        and (table >= 0).all()
        and (table <= 1).all()
    )


def _valid_transitions(table: np.ndarray) -> bool:
    return _valid_table(table, (4, STATES, STATES)) and bool(
        np.allclose(table.sum(axis=2), 1.0, rtol=0, atol=1e-8)
    )


@dataclass
class TrackerParams:
    """A room's transitions and its channels' emissions."""

    transitions: np.ndarray
    emissions: list[np.ndarray]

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
        try:
            result = cls(
                np.asarray(data["transitions"], dtype=float),
                [np.asarray(t, dtype=float) for t in data["emissions"]],
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("malformed room tracker parameters") from exc
        if len(result.emissions) != channels or not _finite(result):
            raise ValueError("malformed room tracker parameters")
        return result


def _finite(params: TrackerParams) -> bool:
    return _valid_transitions(params.transitions) and all(
        _valid_table(t, (STATES, 2, 2)) for t in params.emissions
    )


@lru_cache(maxsize=1)
def _load_defaults() -> dict[str, Any]:
    try:
        raw = json.loads(_DEFAULTS_FILE.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    return cast(dict[str, Any], raw) if isinstance(raw, dict) else {}


def preload_defaults() -> None:
    """Read the shipped defaults once; call from the setup executor."""
    _ = _load_defaults()


def default_params(group: str, kinds: list[str]) -> TrackerParams:
    """Load group defaults, falling back to other and then built-in values."""
    raw_groups = _load_defaults().get("groups")
    groups = cast(dict[str, Any], raw_groups) if isinstance(raw_groups, dict) else {}
    candidates = [
        cast(dict[str, Any], g)
        for key in dict.fromkeys((group, GROUP_OTHER))
        if isinstance(g := groups.get(key), dict)
    ]
    transitions = initial_transitions()
    for candidate in candidates:
        try:
            table = np.asarray(candidate.get("transitions"), dtype=float)
        except TypeError, ValueError, OverflowError:
            continue
        if _valid_transitions(table):
            transitions = table
            break
    emissions: list[np.ndarray] = []
    for kind in kinds:
        for candidate in candidates:
            tables = candidate.get("emissions")
            if not isinstance(tables, dict):
                continue
            emission_tables = cast(dict[str, Any], tables)
            try:
                table = np.asarray(emission_tables.get(kind), dtype=float)
            except TypeError, ValueError, OverflowError:
                continue
            if _valid_table(table, (STATES, 2, 2)):
                emissions.append(table)
                break
        else:
            emissions.append(initial_emissions())
    return TrackerParams(transitions, emissions)


# --- Signals and hindsight labels ------------------------------------------


@dataclass
class Steps:
    """Unpacked observations, one column per slot.

    ``edge`` drives live filtering. ``access`` and ``adjacent_edge`` carry
    stronger provenance for hindsight labels. ``observed`` is slot-wide;
    ``known`` distinguishes unavailable channels inside observed slots.
    """

    on: np.ndarray
    edge: np.ndarray
    neighbour: np.ndarray
    night: np.ndarray
    observed: np.ndarray
    access: np.ndarray | None = None  # Verified door opening, when available.
    adjacent_edge: np.ndarray | None = None  # Observed neighbour rising edge.
    known: np.ndarray | None = (
        None  # (channels, T); None means all observed channels are readable.
    )

    @property
    def length(self) -> int:
        """Number of steps."""
        return int(self.edge.size)


def signal_at(
    on: np.ndarray, edge: np.ndarray, fully_known: np.ndarray | None = None
) -> bool:
    """Evaluate a gated crossing cue at the end of a causal window.

    The extended lookback uses a fully observed room-motion falling edge,
    not one channel switching off while another is still on.
    """
    width = edge.size
    if not width:
        return False
    any_on = np.asarray(on.any(axis=0))
    if not any_on[max(width - 1 - _GATE_STEPS, 0) :].any():
        return False
    if edge[max(width - 1 - _SIGNAL_STEPS, 0) :].any():
        return True
    for q in range(max(width - 1 - _ONSET_AFTER_STEPS, 1), width):
        if (
            any_on[q - 1]
            and not any_on[q]
            and (fully_known is None or fully_known[q])
            and edge[max(q - _ONSET_BACK_STEPS, 0) :].any()
        ):
            return True
    return False


def signal_series(steps: Steps, kinds: list[str] | None = None) -> np.ndarray:
    """Replay the same crossing gate as live, without crossing unseen slots."""
    out = np.zeros(steps.length, dtype=np.int8)
    motion_mask = (
        np.ones(steps.on.shape[0], dtype=bool)
        if kinds is None
        else np.array([k != KIND_MEDIA for k in kinds], dtype=bool)
    )
    motion = steps.on[motion_mask]
    fully_known = (
        None
        if steps.known is None
        else np.asarray(steps.known[motion_mask].all(axis=0))
    )
    segment_start = 0
    for t, seen in enumerate(steps.observed):
        if not seen:
            segment_start = t + 1
            continue
        lo = max(segment_start, t + 1 - SIGNAL_WINDOW_STEPS)
        out[t] = signal_at(
            motion[:, lo : t + 1],
            steps.edge[lo : t + 1],
            None if fully_known is None else fully_known[lo : t + 1],
        )
    return out


def _runs(series: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], series.astype(bool), [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1]).tolist()
    return list(zip(changes[::2], changes[1::2], strict=True))


def empty_labels(steps: Steps, pir: list[int], *, sleeping: bool) -> np.ndarray:
    """Mark plausible empty gaps between visits; -1 is unknown.

    Visits are clusters of PIR runs. Both ends of the gap need corroboration.
    A running TV, presence signal, unknown reading, or intermediate crossing
    can invalidate the whole gap. Long silence and phantom carry never label
    a room empty. These heuristics cannot prove that a person has left.
    """
    labels = np.full(steps.length, -1, dtype=np.int8)
    if not pir or sleeping or (steps.access is None and steps.adjacent_edge is None):
        # Shared bedrooms and quiet sleepers cannot be resolved from these cues.
        return labels
    seen = steps.observed.astype(bool)
    edge = steps.edge.astype(bool) & seen
    access = (
        steps.access.astype(bool) & seen
        if steps.access is not None
        else np.zeros(steps.length, dtype=bool)
    )
    adjacent = (
        steps.adjacent_edge.astype(bool) & seen
        if steps.adjacent_edge is not None
        else np.zeros(steps.length, dtype=bool)
    )
    fully_seen = seen if steps.known is None else seen & steps.known.all(axis=0)
    any_on = np.asarray(steps.on.any(axis=0))
    pir_on = np.asarray(steps.on[pir].any(axis=0)) & seen

    def edge_in(lo: int, hi: int, source: np.ndarray = edge) -> bool:
        return bool(source[max(lo, 0) : hi + 1].any())

    clusters: list[list[int]] = []
    for start, end in _runs(pir_on):
        if (
            clusters
            and start - clusters[-1][1] < _EPISODE_GAP_STEPS
            and not edge_in(clusters[-1][1] - _ONSET_BACK_STEPS, start)
            and seen[clusters[-1][1] : start].all()
        ):
            cluster = clusters[-1]
            cluster[1] = end
            cluster[2] += 1
            cluster[3] += end - start
        else:
            clusters.append([start, end, 1, end - start])
    visits = [
        (a, b)
        for a, b, runs, duration in clusters
        if runs >= _EPISODE_MIN_RUNS or duration >= _EPISODE_MIN_STEPS
    ]
    for (_, end), (nxt, _) in pairwise(visits):
        lo, hi = end + _SETTLE_STEPS, nxt - _ONSET_BACK_STEPS
        if (
            hi - lo < _MIN_EMPTY_STEPS
            or not fully_seen[end:nxt].all()
            or any_on[end:nxt].any()
        ):
            continue
        # Door openings are stronger evidence. Without them, require two
        # independently observed neighbour onsets and a longer quiet gap.
        # A restart edge or a room's own motion onset is never enough.
        departure_lo = end - _ONSET_BACK_STEPS
        departure_hi = min(end + _ONSET_AFTER_STEPS, nxt - 1)
        arrival_lo = nxt - _ONSET_BACK_STEPS
        door_pair = edge_in(departure_lo, departure_hi, access) and edge_in(
            arrival_lo, nxt, access
        )
        neighbour_pair = (
            hi - lo >= _steps(1800)
            and edge_in(end, departure_hi, adjacent)
            and edge_in(arrival_lo, nxt - 1, adjacent)
        )
        if (
            fully_seen[max(departure_lo, 0) : nxt + 1].all()
            and (door_pair or neighbour_pair)
            and not (edge | access | adjacent)[lo:hi].any()
            and not steps.neighbour[lo:hi].any()
        ):
            labels[lo:hi] = 1
    return labels


# --- Filtering and fitting --------------------------------------------------


def presence_off_ignored(on: np.ndarray, kinds: list[str] | None) -> np.ndarray:
    """Return the steps where an active PIR makes presence-off uninformative."""
    pir = np.asarray(
        [
            c
            for c, kind in enumerate(kinds or [])
            if kind == KIND_PIR and c < on.shape[0]
        ],
        dtype=int,
    )
    if not pir.size:
        return cast(np.ndarray, np.zeros(on.shape[1], dtype=bool))
    pir_on: np.ndarray = np.take(on, pir, axis=0)
    return np.asarray(pir_on.any(axis=0), dtype=bool)


def off_beside_held_ignored(on: np.ndarray, kinds: list[str] | None) -> np.ndarray:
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
    held = current & previous
    held_count = held.sum(axis=0)
    for c, kind in enumerate(kinds[:channels]):
        if kind in (KIND_PIR, KIND_PRESENCE):
            # Another channel held: the count less this channel's own hold.
            out[c] = (held_count - held[c]) > 0
    return out


def _previous(on: np.ndarray, observed: np.ndarray) -> np.ndarray:
    prev = np.zeros_like(on, dtype=np.intp)
    prev[1:] = on[:-1] * observed[:-1]
    return prev


def _ignored_off(
    on: np.ndarray, part: bool, kind: str, pir_on: np.ndarray
) -> np.ndarray:
    return (on == 0) & (part | (pir_on if kind == KIND_PRESENCE else False))


def _emission_matrix(
    params: TrackerParams,
    steps: Steps,
    partial: list[bool] | None = None,
    kinds: list[str] | None = None,
) -> np.ndarray:
    """Build relative observation likelihoods of shape (T, STATES).

    Scale in log space before exponentiating. Missing and censored readings
    contribute a factor of one rather than evidence for vacancy. Unobserved
    steps (breaks), partial channels reading off, and a presence channel's
    "off" beside a moving PIR carry no evidence either (#767, #798); a
    PIR's or presence channel's "off" counts for nothing while another
    channel stays on (#850, #945).
    """
    log_l = np.zeros((steps.length, STATES))
    night = steps.night.astype(np.intp)
    seen = steps.observed.astype(bool)
    flags = [False] * len(params.emissions) if partial is None else partial
    kind_of = [""] * len(params.emissions) if kinds is None else kinds
    pir_on = presence_off_ignored(steps.on, kinds)
    still_off = off_beside_held_ignored(steps.on, kinds)
    for c, (table, on, part, kind) in enumerate(
        zip(params.emissions, steps.on, flags, kind_of, strict=True)
    ):
        known = seen if steps.known is None else seen & steps.known[c]
        prev = _previous(on, known)
        ignored = _ignored_off(on, part, kind, pir_on) | (still_off[c] & (on == 0))
        p = table[:, night, prev].T
        likelihood = np.where(on[:, None], p, 1 - p)
        log_l += np.log(
            np.clip(np.where((ignored | ~known)[:, None], 1.0, likelihood), _EPS, 1.0)
        )
    log_l[~seen] = 0.0
    log_l -= log_l.max(axis=1, keepdims=True)
    return np.exp(log_l)


def _keys(signal: np.ndarray, steps: Steps) -> np.ndarray:
    # Unseen slots carry no signal, so they coast on the no-signal matrices,
    # as live does (``_coast``).
    return signal.astype(int) * 2 + steps.night.astype(int)


def _normalise_rows(values: np.ndarray) -> np.ndarray:
    total = values.sum(axis=-1, keepdims=True)
    return np.divide(values, total, out=np.zeros_like(values), where=total > 0)


def forward(
    params: TrackerParams,
    emissions: np.ndarray,
    keys: np.ndarray,
    belief: tuple[float, ...] = INITIAL_BELIEF,
) -> np.ndarray:
    """Return causal beliefs after each slot, including the transition at slot zero."""
    mats, em = params.transitions.tolist(), emissions.tolist()
    out: list[list[float]] = []
    v = [float(x) for x in belief]
    for key, e in zip(keys, em, strict=True):
        m = mats[key]
        v = [
            (v[0] * m[0][j] + v[1] * m[1][j] + v[2] * m[2][j] + v[3] * m[3][j]) * e[j]
            for j in range(STATES)
        ]
        z = sum(v)
        v = [x / z for x in v] if z > 0 else list(INITIAL_BELIEF)
        out.append(v)
    return np.asarray(out, dtype=float).reshape(-1, STATES)


def _backward(
    params: TrackerParams, emissions: np.ndarray, keys: np.ndarray
) -> np.ndarray:
    """Return relative future likelihoods; scale each row to avoid underflow."""
    mats, em = params.transitions.tolist(), emissions.tolist()
    out = [[1.0] * STATES for _ in em]
    v = [1.0] * STATES
    for t in range(len(em) - 1, 0, -1):
        m = mats[keys[t]]
        w = [em[t][j] * v[j] for j in range(STATES)]
        v = [r[0] * w[0] + r[1] * w[1] + r[2] * w[2] + r[3] * w[3] for r in m]
        z = sum(v)
        v = [x / z for x in v] if z > 0 else [1.0] * STATES
        out[t - 1] = v
    return np.asarray(out, dtype=float).reshape(-1, STATES)


def _smooth(
    params: TrackerParams, em: np.ndarray, keys: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    alpha, beta = forward(params, em, keys), _backward(params, em, keys)
    return alpha, beta, _normalise_rows(alpha * beta)


def _raise_rate(m: np.ndarray, source: int, dest: int, floor: float) -> None:
    # Preserve other off-diagonal constraints; never spend more than the diagonal.
    take = min(max(floor - m[source, dest], 0.0), m[source, source])
    m[source, dest] += take
    m[source, source] -= take


def floor_arrival(params: TrackerParams) -> TrackerParams:
    """Enforce a minimum arrival rate while preserving each row sum (#778)."""
    for m in params.transitions:
        for source in (EMPTY, PHANTOM):
            _raise_rate(m, source, ACTIVE, ARRIVAL_FLOOR)
            short = ARRIVAL_FLOOR - m[source, ACTIVE]
            if short > 0:
                # Preserve the structural STILL constraint whenever possible.
                donor = PHANTOM if source == EMPTY else EMPTY
                take = min(short, m[source, donor])
                m[source, donor] -= take
                m[source, ACTIVE] += take
                left = short - take
                if left > 0:
                    m[source, STILL] -= left
                    m[source, ACTIVE] += left
    return params


def tie_phantom(params: TrackerParams, kinds: list[str]) -> TrackerParams:
    """Tie presence PHANTOM to EMPTY; cap phantom burst persistence (#777, #778)."""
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
            table[PHANTOM, :, 1] = np.minimum(table[PHANTOM, :, 1], table[ACTIVE, :, 1])
    return params


def _check_fit_args(
    label_clamp: float,
    iterations: int,
    transition_prior: float,
    emission_prior: float | None,
    labels: np.ndarray | None,
    steps: Steps,
) -> None:
    """Reject malformed fit settings and label arrays."""
    if not 0 < label_clamp <= 1:
        raise ValueError("invalid label likelihood multiplier")
    if iterations < 0 or not math.isfinite(transition_prior) or transition_prior < 0:
        raise ValueError("invalid transition fit settings")
    if emission_prior is not None and (
        not math.isfinite(emission_prior) or emission_prior < 0
    ):
        raise ValueError("invalid emission prior")
    if labels is not None and (
        labels.shape != (steps.length,) or not np.isin(labels, [-1, 0, 1]).all()
    ):
        raise ValueError("invalid occupancy labels")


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
    label_clamp: float = _CLAMP,
) -> tuple[TrackerParams, np.ndarray]:
    """Run constrained MAP updates and return the final smoothed beliefs.

    Labels are -1 (unknown), 0 (occupied), or 1 (empty). Offline truth and
    weak household labels use different likelihood multipliers. Unobserved
    transitions do not count towards the transition M-step. Censored cells
    are anchored instead of estimating a Bernoulli rate from biased counts.
    The returned smoothing pass uses the final, not penultimate, parameters.
    """
    _check_fit_args(
        label_clamp, iterations, transition_prior, emission_prior, labels, steps
    )
    result, anchor = params.copy(), (prior or params).copy()
    _ = floor_arrival(result)
    if kinds is not None:
        _ = tie_phantom(result, kinds)
        _ = tie_phantom(anchor, kinds)
    keys = _keys(signal_series(steps, kinds), steps)
    seen = steps.observed.astype(bool)
    adjacent_seen = seen[:-1] & seen[1:]
    flags = [False] * len(result.emissions) if partial is None else partial
    kind_of = [""] * len(result.emissions) if kinds is None else kinds
    pir_on = presence_off_ignored(steps.on, kinds)
    still_off = off_beside_held_ignored(steps.on, kinds)
    # Freeze cells with censored off samples rather than fitting on-only data.
    selections: list[
        tuple[np.ndarray, str, list[list[np.ndarray]], list[list[bool]]]
    ] = []
    for c, (on, part, kind) in enumerate(zip(steps.on, flags, kind_of, strict=True)):
        known = seen if steps.known is None else seen & steps.known[c]
        prev = _previous(on, known)
        ignored = _ignored_off(on, part, kind, pir_on) | (still_off[c] & (on == 0))
        masks = [
            [known & (steps.night == n) & (prev == pv) for pv in (0, 1)] for n in (0, 1)
        ]
        frozen = [
            [part or bool((mask & ignored).any()) for mask in row] for row in masks
        ]
        for n in (0, 1):
            for pv in (0, 1):
                if frozen[n][pv]:
                    result.emissions[c][:, n, pv] = anchor.emissions[c][:, n, pv]
        selections.append((on, kind, masks, frozen))

    def likelihood() -> np.ndarray:
        em = _emission_matrix(result, steps, partial, kinds)
        if labels is not None:
            em[(labels == 0) & seen, EMPTY:] *= label_clamp
            em[(labels == 1) & seen, :EMPTY] *= label_clamp
        return em

    for _ in range(iterations if seen.any() else 0):
        em = likelihood()
        alpha, beta, smoothed = _smooth(result, em, keys)
        target = keys[1:][adjacent_seen]
        xi = (
            alpha[:-1][adjacent_seen, :, None]
            * result.transitions[target]
            * (em[1:] * beta[1:])[adjacent_seen, None, :]
        )
        xi = _normalise_rows(xi.reshape(-1, STATES * STATES)).reshape(
            -1, STATES, STATES
        )
        new_t = np.zeros_like(result.transitions)
        for key, m in enumerate(new_t):
            counts = xi[target == key].sum(axis=0)
            fixed = _fixed_transitions(key, learn_quiet=learn_quiet)
            for i in range(STATES):
                free = [j for j in range(STATES) if (i, j) not in fixed]
                for j in range(STATES):
                    m[i, j] = fixed.get((i, j), 0.0)
                budget = 1.0 - m[i].sum()
                weights = (
                    counts[i, free]
                    + transition_prior * anchor.transitions[key, i, free]
                )
                if not weights.sum():
                    weights = result.transitions[key, i, free].copy()
                if not weights.sum():
                    weights[free.index(i)] = 1.0
                m[i, free] = budget * weights / weights.sum()
            if key >= 2:
                for i, j in (
                    (ACTIVE, EMPTY),
                    (STILL, EMPTY),
                    (EMPTY, ACTIVE),
                    (PHANTOM, ACTIVE),
                ):
                    _raise_rate(m, i, j, float(new_t[key - 2, i, j]))
        result.transitions = new_t
        _ = floor_arrival(result)
        for c, (on, kind, masks, frozen) in enumerate(selections):
            table, base = result.emissions[c], anchor.emissions[c]
            for n in (0, 1):
                for pv in (0, 1):
                    sel = masks[n][pv]
                    if frozen[n][pv] or not sel.any():
                        continue
                    w = smoothed[sel]
                    hits, weight = on[sel] @ w, w.sum(axis=0)
                    strength = 0.1 if emission_prior is None else emission_prior
                    p0 = 0.5 if emission_prior is None else base[:, n, pv]
                    if kind == KIND_PRESENCE:
                        # One shared Bernoulli parameter: pool both state counts.
                        hits[EMPTY] += hits[PHANTOM]
                        weight[EMPTY] += weight[PHANTOM]
                    _ = np.divide(
                        hits + strength * p0,
                        weight + strength,
                        out=table[:, n, pv],
                        where=weight + strength > 0,
                    )
        if kinds is not None:
            _ = tie_phantom(result, kinds)
    return result, _smooth(result, likelihood(), keys)[2]


# --- Partial coverage (#767, #798) ------------------------------------------

#: Hysteresis prevents a sensor near the boundary from flipping every day.
PARTIAL_MAX_SHARE, PARTIAL_BAND_LOW, PARTIAL_BAND_HIGH = 0.5, 0.35, 0.65
PARTIAL_MIN_ONSETS = 30


def learn_partial(
    steps: Steps, kinds: list[str], previous: list[bool | None]
) -> list[bool | None]:
    """Infer partial presence coverage from comparable PIR onsets.

    Require a readable presence channel and a seen PIR step before the onset.
    An outage is not an onset and a missing presence value is not a miss.
    """
    seen = steps.observed.astype(bool)
    seen_before = np.zeros_like(seen)
    seen_before[1:] = seen[:-1]
    onsets = np.zeros(steps.length, dtype=bool)
    for c, kind in enumerate(kinds):
        if kind == KIND_PIR:
            on = steps.on[c].astype(bool)
            known = seen if steps.known is None else seen & steps.known[c]
            previous_known = (
                seen_before
                if steps.known is None
                else np.r_[False, known[:-1]][: known.size]
            )
            onsets |= on & ~_previous(on, known).astype(bool) & known & previous_known
    out: list[bool | None] = []
    for c, kind in enumerate(kinds):
        last = previous[c] if c < len(previous) else None
        comparable = onsets if steps.known is None else onsets & steps.known[c]
        count = int(comparable.sum())
        if kind != KIND_PRESENCE:
            out.append(None)
        elif count < PARTIAL_MIN_ONSETS:
            out.append(last)
        else:
            share = float(steps.on[c, comparable].mean())
            out.append(
                share < PARTIAL_MAX_SHARE
                if last is None
                else True
                if share < PARTIAL_BAND_LOW
                else False
                if share > PARTIAL_BAND_HIGH
                else last
            )
    return out


def occupied_probability(belief: np.ndarray) -> np.ndarray:
    """Return P(ACTIVE) + P(STILL) for one belief or a series of beliefs."""
    return belief[..., ACTIVE] + belief[..., STILL]


# --- Packed observations and history ---------------------------------------


def _rising(
    doors_open: bool,
    neighbour_present: dict[str, bool],
    doors_before: bool,
    neighbours_before: dict[str, bool],
) -> bool:
    return (doors_open and not doors_before) or any(
        present and not neighbours_before.get(name, False)
        for name, present in neighbour_present.items()
    )


def _record(on: list[bool], edge: bool, neighbour: bool) -> int:
    """Pack channel states, a generic edge, and adjacent activity into low bits."""
    return (
        sum(int(v) << i for i, v in enumerate(on))
        | (int(edge) << len(on))
        | (int(neighbour) << (len(on) + 1))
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
    """Run-length encoded history on the tracker clock.

    Each run stores a packed record and a positive count. A break is unseen,
    not a row of off readings. ``start`` moves as the rolling window trims.
    """

    start: datetime | None = None
    runs: list[list[int]] = field(default_factory=list)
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

    @property
    def trailing_breaks(self) -> int:
        """Unseen steps at the end of the history."""
        return self.runs[-1][1] if self.runs and self.runs[-1][0] == _BREAK else 0

    def slot_of(self, at: datetime) -> int:
        """The step ``at`` falls in, counted from ``start`` on the 10 s clock."""
        return (
            0
            if self.start is None
            else math.floor((at - self.start).total_seconds() / STEP_SECONDS + 0.5)
        )

    def replace_last(self, record: int) -> None:
        """Replace the latest step's record: a later look within the same step."""
        if not self.runs or self.runs[-1][0] == record:
            return
        self.runs[-1][1] -= 1
        if not self.runs[-1][1]:
            _ = self.runs.pop()
        if self.runs and self.runs[-1][0] == record:
            self.runs[-1][1] += 1
        else:
            self.runs.append([record, 1])

    def append(self, record: int, at: datetime, count: int = 1) -> None:
        """Add ``count`` steps, then drop anything older than ``HISTORY_DAYS``."""
        if count <= 0:
            return
        if self.start is None:
            self.start = on_step_grid(at)
        length = self.length
        if self.runs and self.runs[-1][0] == record:
            self.runs[-1][1] += count
        else:
            self.runs.append([record, count])
        self._length = length + count
        excess = max(0, self._length - _HISTORY_STEPS)
        if excess:
            self.start += timedelta(seconds=excess * STEP_SECONDS)
            self._length -= excess
            i = 0
            while excess >= self.runs[i][1]:
                excess -= self.runs[i][1]
                i += 1
            self.runs[i][1] -= excess
            if i:
                del self.runs[:i]

    def steps(
        self, channels: int, sleep_start: str | None, sleep_end: str | None
    ) -> Steps:
        """Unpack into :class:`Steps`."""
        total = self.length
        dtype = object if channels > 29 else np.int64
        records = np.empty(total, dtype=dtype)
        position = 0
        for record, count in self.runs:
            records[position : position + count] = record
            position += count
        observed = records != _BREAK
        clean = np.where(observed, records, 0)
        on = np.array(
            [(clean >> c) & 1 for c in range(channels)], dtype=np.int8
        ).reshape(channels, total)
        night = np.zeros(total, dtype=np.int8)
        if self.start is not None and _sleep_window(sleep_start, sleep_end) is not None:
            for t in range(total):
                night[t] = is_night(
                    self.start + timedelta(seconds=t * STEP_SECONDS),
                    sleep_start,
                    sleep_end,
                )
        # Legacy records have no high bits: their observed channels are readable.
        unknown = np.array(
            [(clean >> (channels + 4 + c)) & 1 for c in range(channels)], dtype=bool
        ).reshape(channels, total)
        return Steps(
            on,
            ((clean >> channels) & 1).astype(np.int8),
            ((clean >> (channels + 1)) & 1).astype(np.int8),
            night,
            observed,
            ((clean >> (channels + 2)) & 1).astype(bool),
            ((clean >> (channels + 3)) & 1).astype(bool),
            ~unknown & observed,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize (JSON-safe)."""
        return {
            "start": self.start.isoformat() if self.start else None,
            "runs": [run.copy() for run in self.runs],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> History:
        """Restore; raises ValueError on malformed data."""
        start = data.get("start")
        runs = [[int(r), int(c)] for r, c in data.get("runs", [])]
        if (
            any(r < _BREAK or c <= 0 for r, c in runs)
            or (runs and not start)
            or sum(c for _, c in runs) > _HISTORY_STEPS
        ):
            raise ValueError("malformed room tracker history")
        # A history saved before the clock grid (#879) starts anywhere:
        # moving it onto the clock shifts it by at most half a step.
        parsed = ensure_utc_datetime(datetime.fromisoformat(start)) if start else None
        return cls(on_step_grid(parsed) if parsed is not None else None, runs)


def _valid_belief(value: Any) -> list[float] | None:
    if type(value) is not list:
        return None
    items = cast(list[Any], value)
    if len(items) != STATES:
        return None
    try:
        belief = [float(x) for x in items]
    except TypeError, ValueError, OverflowError:
        return None
    if not all(math.isfinite(x) and x >= 0 for x in belief):
        return None
    total = sum(belief)
    return [x / total for x in belief] if math.isfinite(total) and total > 0 else None


# --- Persisted state and fit snapshots --------------------------------------

_STATE_VERSION = 3


@dataclass
class TrackerState:
    """Persisted configuration, observations, fit, and last causal belief."""

    channels: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    group: str = GROUP_OTHER
    history: History = field(default_factory=History)
    params: TrackerParams | None = None
    fitted_at: datetime | None = None
    engaged: bool = False
    reason: str = "collecting history"
    empty_agreement: float | None = None
    stuck_days: int = 0
    learned_on: float | None = None
    learned_clear: float | None = None
    threshold_reason: str = "not learning yet (#499)"
    belief: list[float] | None = None
    partial_learned: dict[str, bool] = field(default_factory=dict)
    partial_override: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize (JSON-safe)."""
        return {
            "version": _STATE_VERSION,
            "channels": self.channels.copy(),
            "kinds": self.kinds.copy(),
            "group": self.group,
            "history": self.history.to_dict(),
            "params": self.params.to_dict() if self.params is not None else None,
            "fitted_at": self.fitted_at.isoformat() if self.fitted_at else None,
            "engaged": self.engaged,
            "reason": self.reason,
            "empty_agreement": self.empty_agreement,
            "stuck_days": self.stuck_days,
            "learned_on": self.learned_on,
            "learned_clear": self.learned_clear,
            "threshold_reason": self.threshold_reason,
            "belief": self.belief.copy() if self.belief else None,
            "partial_learned": self.partial_learned.copy(),
            "partial_override": self.partial_override.copy(),
        }

    @classmethod
    def from_dict(cls, raw: object) -> TrackerState:
        """Restore; raises ValueError (or KeyError/TypeError) on malformed data."""
        if not isinstance(raw, dict):
            raise TypeError("room tracker record is not a mapping")
        raw = cast(dict[str, Any], raw)
        version = raw.get("version", 1)
        if version not in (1, 2, _STATE_VERSION):
            raise ValueError(f"unsupported room tracker version: {version!r}")
        channels = [str(c) for c in raw.get("channels", [])]
        kinds = [str(k) for k in raw.get("kinds", [])]
        if len(channels) != len(kinds) or len(set(channels)) != len(channels):
            raise ValueError("malformed channel configuration")
        history = History.from_dict(raw.get("history") or {})
        if any(record >= 1 << (2 * len(channels) + 4) for record, _ in history.runs):
            raise ValueError("history record exceeds channel layout")

        def coverage(key: str) -> dict[str, bool]:
            values: Any = raw.get(key) or {}
            if not isinstance(values, dict):
                raise TypeError(f"malformed {key}")
            typed: dict[str, Any] = cast(dict[str, Any], values)
            return {c: typed[c] for c in channels if isinstance(typed.get(c), bool)}

        state = cls(
            channels=channels,
            kinds=kinds,
            group=str(raw.get("group", GROUP_OTHER)),
            history=history,
            partial_learned=coverage("partial_learned"),
            partial_override=coverage("partial_override"),
        )
        if version < _STATE_VERSION:
            # Keep observations, not fits trained with legacy evidence rules.
            state.reason = "refit required after label migration"
            return state
        if raw.get("params") is not None:
            try:
                state.params = TrackerParams.from_dict(raw["params"], len(channels))
            except ValueError:
                state.reason = "refit required: invalid stored parameters"
                return state
        if raw.get("fitted_at"):
            state.fitted_at = ensure_utc_datetime(
                datetime.fromisoformat(raw["fitted_at"])
            )
        state.engaged = bool(raw.get("engaged", False))
        state.reason = str(raw.get("reason", state.reason))
        agreement = raw.get("empty_agreement")
        if agreement is not None and 0 <= float(agreement) <= 1:
            state.empty_agreement = float(agreement)
        state.stuck_days = max(int(raw.get("stuck_days", 0)), 0)
        state.belief = _valid_belief(raw.get("belief"))
        # Do not reactivate previously persisted experimental decision levels.
        return state


@dataclass
class AdaptJob:
    """An isolated fit snapshot; generation and sequence guard the handoff."""

    channels: list[str]
    kinds: list[str]
    group: str
    history: History
    start: TrackerParams
    prior: TrackerParams
    warm: bool
    engaged: bool = False
    stuck_days: int = 0
    slider: float = 0.5
    learned_on: float | None = None
    learned_clear: float | None = None
    generation: int = 0
    partial_learned: dict[str, bool] = field(default_factory=dict)
    partial_override: dict[str, bool] = field(default_factory=dict)
    sequence: int = 0


@dataclass
class AdaptResult:
    """Fit output and engagement decision; None parameters keep the current model."""

    params: TrackerParams | None
    empty_agreement: float | None
    engaged: bool
    reason: str
    learned_on: float | None = None
    learned_clear: float | None = None
    threshold_reason: str = "not learning yet (#499)"
    stuck_days: int = 0
    partial_learned: dict[str, bool] | None = None


# --- Decision thresholds (#499) --------------------------------------------

CLEAR_DEFAULT = 0.03
THRESHOLD_LEARN_DAYS, THRESHOLD_MIN_CLASS_HOURS = HISTORY_DAYS, 12.0
THRESHOLD_BAND, THRESHOLD_MAX_STEP, _ON_STEP = 0.15, 0.02, 0.01
_CLEAR_CANDIDATES = tuple(i / 100 for i in range(1, 21))
FALSE_CLEAR_COST_MINUTES, _FALSE_CLEAR_MIN_STEPS = 30.0, _steps(60)


def hysteresis(p_occ: np.ndarray, on: float, clear: float) -> np.ndarray:
    """Turn on at or above on; hold until strictly below clear."""
    events = np.where(p_occ >= on, 1, np.where(p_occ < clear, -1, 0))
    last = np.maximum.accumulate(np.where(events != 0, np.arange(events.size), -1))
    return (last >= 0) & (events[np.maximum(last, 0)] == 1)


def decision_cost(
    decided: np.ndarray, occupied: np.ndarray, observed: np.ndarray
) -> float:
    """Score held-empty minutes and penalize sustained false clears."""
    seen = observed.astype(bool)
    phantom = float((decided & ~occupied & seen).sum()) * STEP_SECONDS / 60
    clears = sum(
        b - a >= _FALSE_CLEAR_MIN_STEPS for a, b in _runs(occupied & ~decided & seen)
    )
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
    """Offline experiment only; the live tracker never calls this function."""
    seen = observed.astype(bool)
    occupied = (hindsight >= 0.5) & seen
    days = seen.sum() * STEP_SECONDS / 86400
    if days < THRESHOLD_LEARN_DAYS - 0.5:
        return (
            current_on,
            current_clear,
            f"collecting history ({days:.1f} of {THRESHOLD_LEARN_DAYS} days)",
        )
    occupied_hours = occupied.sum() * STEP_SECONDS / 3600
    empty_hours = (~occupied & seen).sum() * STEP_SECONDS / 3600
    if min(occupied_hours, empty_hours) < THRESHOLD_MIN_CLASS_HOURS:
        return (
            current_on,
            current_clear,
            f"needs {THRESHOLD_MIN_CLASS_HOURS:.0f} h each of occupied and empty",
        )
    slider = _slider(slider)
    low, high = max(slider - THRESHOLD_BAND, 0.05), min(slider + THRESHOLD_BAND, 0.95)
    on = slider if current_on is None else current_on
    clear = CLEAR_DEFAULT if current_clear is None else current_clear
    candidates = (
        (
            decision_cost(hysteresis(p_occ, a, b), occupied, seen),
            abs(a - on) + abs(b - clear),
            a,
            b,
        )
        for a in (
            i / 100
            for i in range(
                math.ceil(low * 100 - 1e-8), math.floor(high * 100 + 1e-8) + 1
            )
        )
        for b in _CLEAR_CANDIDATES
        if b < a
    )
    _, _, best_on, best_clear = min(candidates)
    on = float(
        np.clip(
            on + np.clip(best_on - on, -THRESHOLD_MAX_STEP, THRESHOLD_MAX_STEP),
            low,
            high,
        )
    )
    clear = float(
        np.clip(
            clear
            + np.clip(best_clear - clear, -THRESHOLD_MAX_STEP, THRESHOLD_MAX_STEP),
            _CLEAR_CANDIDATES[0],
            min(_CLEAR_CANDIDATES[-1], on - _ON_STEP),
        )
    )
    return round(on, 4), round(clear, 4), ""


def _slider(value: float) -> float:
    return float(np.clip(value, 0.05, 0.95)) if math.isfinite(value) else 0.5


# --- Daily adaptation and engagement ---------------------------------------


def long_silences(
    steps: Steps, *, sleeping: bool, sleep_window_known: bool = False
) -> np.ndarray:
    """Find long, fully observed quiet runs, trimmed at both ends.

    A sleeping room without a valid sleep window uses the conservative
    sixteen-hour rule. The mask is diagnostic, never an empty label.
    """
    mask = np.zeros(steps.length, dtype=bool)
    seen = steps.observed.astype(bool)
    if steps.known is not None:
        seen &= steps.known.all(axis=0)
    for start, end in _runs(~steps.on.any(axis=0) & seen):
        if start == 0:
            continue
        use_long = sleeping and (not sleep_window_known or steps.night[start:end].any())
        hours = QUIET_EMPTY_HOURS_SLEEPING if use_long else QUIET_EMPTY_HOURS
        if end - start >= _steps(hours * 3600):
            mask[start + _QUIET_MARGIN_STEPS : end - _QUIET_MARGIN_STEPS] = True
    return mask


def run_adapt(
    job: AdaptJob, sleep_start: str | None, sleep_end: str | None
) -> AdaptResult:
    """Fit an isolated snapshot; call from an executor in the integration."""
    channels = len(job.channels)
    if not channels:
        return AdaptResult(None, None, False, "no motion or media sensors")
    if job.history.observed_steps == 0:
        # The forward pass needs at least one step (#882).
        return AdaptResult(None, None, False, "no history yet")
    days = job.history.observed_steps * STEP_SECONDS / 86400
    if days < ENGAGE_DAYS:
        shown = math.floor(days * 10) / 10
        return AdaptResult(
            None, None, False, f"collecting history ({shown:.1f} of {ENGAGE_DAYS} days)"
        )
    steps = job.history.steps(channels, sleep_start, sleep_end)
    sleeping = job.group == GROUP_SLEEPING
    labels = empty_labels(
        steps, [i for i, k in enumerate(job.kinds) if k == KIND_PIR], sleeping=sleeping
    )
    learned = learn_partial(
        steps, job.kinds, [job.partial_learned.get(c) for c in job.channels]
    )
    coverage = dict(zip(job.channels, learned, strict=True))
    partial = [job.partial_override.get(c, bool(coverage[c])) for c in job.channels]
    if not (labels == 1).any():
        # Do not let an unlabeled, quiet history redefine occupied states.
        # Use the shipped model; coverage learning is independent of the fit.
        if job.warm and not job.engaged:
            return AdaptResult(
                None,
                None,
                False,
                "insufficient corroborated empty history",
                stuck_days=job.stuck_days,
                partial_learned={
                    c: flag for c, flag in coverage.items() if flag is not None
                },
            )
        return AdaptResult(
            None,
            None,
            True,
            "",
            partial_learned={
                c: flag for c, flag in coverage.items() if flag is not None
            },
        )
    # Correlated steps in a single quiet gap are not independent labels.
    # Sample at most one minute of tracker steps, spread across each gap.
    training_labels = np.full_like(labels, -1)
    for start, end in _runs(labels == 1):
        count = min(end - start, _steps(_HOME_LABEL_MAX_STEPS_PER_GAP_SECONDS))
        positions = np.linspace(start, end - 1, count + 2, dtype=int)[1:-1]
        training_labels[positions] = 1
    fitted, _ = fit(
        job.start,
        steps,
        training_labels,
        iterations=FIT_WARM_ITERATIONS if job.warm else FIT_ITERATIONS,
        prior=job.prior,
        transition_prior=ADAPT_TRANSITION_PRIOR,
        emission_prior=ADAPT_EMISSION_PRIOR,
        # No-signal departures stay rare in unlabeled household data.
        learn_quiet=False,
        partial=partial,
        kinds=job.kinds,
        label_clamp=_HOME_LABEL_CLAMP,
    )
    if not _finite(fitted):
        return AdaptResult(
            None,
            None,
            job.engaged,
            "" if job.engaged else "fit failed: invalid probabilities",
            stuck_days=job.stuck_days,
        )
    keys = _keys(signal_series(steps, job.kinds), steps)
    p_occ = occupied_probability(
        forward(fitted, _emission_matrix(fitted, steps, partial, job.kinds), keys)
    )
    held = hysteresis(p_occ, _slider(job.slider), CLEAR_DEFAULT)
    # Diagnostic only unless corroborated by visit boundaries. Silence alone
    # must not disable a tracker that is correctly holding a quiet occupant.
    recent = slice(-_steps(ENGAGE_DAYS * 86400), None)
    silent = long_silences(
        steps,
        sleeping=sleeping,
        sleep_window_known=_sleep_window(sleep_start, sleep_end) is not None,
    )
    evidence = (silent & (labels == 1))[recent]
    enough = len(_runs(evidence)) >= 2 and int(evidence.sum()) >= _steps(3600)
    agreement = float(1 - held[recent][evidence].mean()) if enough else None
    stuck = agreement is not None and 1 - agreement > STUCK_SHARE
    stuck_days = job.stuck_days + 1 if stuck else 0
    engaged = not stuck or (job.engaged and stuck_days < STUCK_DAYS_TO_DISENGAGE)
    reason = (
        ""
        if engaged or agreement is None
        else f"stuck on: held through {1 - agreement:.0%} of corroborated quiet time"
    )
    return AdaptResult(
        fitted,
        agreement,
        engaged,
        reason,
        stuck_days=stuck_days,
        partial_learned={c: flag for c, flag in coverage.items() if flag is not None},
    )


# --- The live tracker -------------------------------------------------------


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
    """Live filter with replaceable slots and isolated daily fit snapshots."""

    def __init__(self, state: TrackerState | None = None) -> None:
        """Initialise from saved state, or empty."""
        self.state: TrackerState = state if state is not None else TrackerState()
        self._belief: list[float] = list(self.state.belief or INITIAL_BELIEF)
        self._window: deque[tuple[list[bool], bool, bool]] = deque(
            maxlen=SIGNAL_WINDOW_STEPS
        )
        self._doors_open: bool | None = None
        self._door_fresh: bool = False
        #: The door's last readable state in the current unbroken chain of
        #: looks: an unreadable look breaks it, so an opening is only access
        #: when a readable closed read is followed by a readable open one.
        self._door_run: bool | None = None
        self._neighbours: dict[str, bool] = {}
        self._quiet_run: int = 0
        self._quiet_before: int = 0
        self._defaults: TrackerParams | None = None
        self._generation: int = 0
        self._sequence: int = 0
        self._applied_sequence: int = 0
        self._before: tuple[list[float], bool | None, dict[str, bool]] | None = None
        self._before_window: list[tuple[list[bool], bool, bool]] = []
        self._edge: bool = False
        self._access: bool = False
        self._adjacent_edge: bool = False
        self._resumed_slot: bool = False
        #: The step in progress's channel bits, so a later look in the same
        #: step keeps a PIR that was on earlier in it (#841).
        self._step_on: list[bool] = []
        #: The last look's raw channel states. A sensor changing refreshes the
        #: coordinator, so a PIR on at the last look of the step before was
        #: still on when this step began (#841). Empty after a gap.
        self._last_look: list[bool] = []
        self._started: bool = False
        self._params_identity: TrackerParams | None = None
        self._live_params: TrackerParams | None = None
        self._restore_window()

    def _restore_window(self) -> None:
        channels = len(self.state.channels)
        for record, count in reversed(self.state.history.runs):
            if record == _BREAK:
                break
            on = [bool(record & (1 << c)) for c in range(channels)]
            motion_known = all(
                kind == KIND_MEDIA or not (record & (1 << (channels + 4 + c)))
                for c, kind in enumerate(self.state.kinds)
            )
            item = (on, bool(record & (1 << channels)), motion_known)
            self._window.extendleft(
                [item] * min(count, SIGNAL_WINDOW_STEPS - len(self._window))
            )
            if len(self._window) == SIGNAL_WINDOW_STEPS:
                break

    # -- configuration --

    @property
    def _partial_override(self) -> dict[str, bool]:
        return self.state.partial_override

    def configure(
        self,
        channels: list[str],
        kinds: list[str],
        group: str,
        partial_override: dict[str, bool] | None = None,
    ) -> None:
        """Set the room's channels, kinds, purpose group and coverage settings.

        A change of channels makes the history and fitted values meaningless,
        so both are dropped and the room starts over (on decay meanwhile). A
        change of kinds or group keeps the history but drops the fit and the
        engagement, so the next tick refits under the new rules. The
        partial-coverage settings (#767) apply from the next step; a changed
        setting drops the fit too, since it was fitted under the old rule.
        """
        if len(channels) != len(kinds) or len(set(channels)) != len(channels):
            raise ValueError(
                "channel IDs must be unique and each channel must have a kind"
            )
        override = {
            c: bool(v) for c, v in (partial_override or {}).items() if c in channels
        }
        state = self.state
        if channels != state.channels:
            self.state = TrackerState(
                channels=list(channels),
                kinds=list(kinds),
                group=group,
                partial_override=override,
            )
            self._belief = list(INITIAL_BELIEF)
            self._window.clear()
            self._before = None
            self._step_on = []
            self._last_look = []
            self._started = False
            self._doors_open = None
            self._door_fresh = False
            self._door_run = None
            self._neighbours.clear()
            self._before_window.clear()
            self._quiet_run = self._quiet_before = 0
        elif kinds != state.kinds or group != state.group:
            if state.kinds and kinds != state.kinds:
                # A sensor changed kind (#896): learned coverage was learned
                # under the old kind's rules, so only the changed channels
                # lose it; explicit overrides stay.
                for channel, old, new in zip(
                    state.channels, state.kinds, kinds, strict=False
                ):
                    if old != new:
                        _ = state.partial_learned.pop(channel, None)
            state.kinds, state.group = list(kinds), group
            state.partial_override = override
            state.params = state.fitted_at = state.empty_agreement = None
            state.engaged, state.stuck_days = False, 0
            state.reason = "refit required after configuration change"
            # The window's motion-known flags were computed under the old kinds.
            self._window.clear()
            self._before_window.clear()
            self._before = None
            self._quiet_run = self._quiet_before = 0
        elif override != state.partial_override:
            # Old emissions were fitted under a different missing-evidence rule.
            state.partial_override = override
            state.params = state.fitted_at = state.empty_agreement = None
            state.engaged, state.stuck_days = False, 0
            state.reason = "refit required after coverage change"
        else:
            return
        self._defaults = self._params_identity = self._live_params = None
        self._generation += 1

    @property
    def defaults(self) -> TrackerParams:
        """The shipped starting values for this room."""
        if self._defaults is None:
            self._defaults = default_params(self.state.group, self.state.kinds)
        return self._defaults

    @property
    def params(self) -> TrackerParams:
        """The values in use: the room's own once fitted, else the defaults."""
        source = self.state.params if self.state.params is not None else self.defaults
        if self._params_identity is not source or self._live_params is None:
            self._params_identity = source
            self._live_params = floor_arrival(
                tie_phantom(source.copy(), self.state.kinds)
            )
        return self._live_params

    @property
    def partial(self) -> list[bool]:
        """Per channel, whether it covers only part of the room (#767).

        The area's setting if it has one, else what the fit learned, else
        room-wide.
        """
        return [
            self._partial_override.get(c, self.state.partial_learned.get(c, False))
            for c in self.state.channels
        ]

    # -- live --

    @staticmethod
    def _onset(on: list[bool], quiet_steps: int) -> bool:
        return any(on) and quiet_steps >= _ONSET_QUIET_STEPS

    def observe(
        self,
        now: datetime,
        *,
        channel_on: dict[str, bool | None],
        doors_open: bool | None,
        neighbour_present: dict[str, bool],
        night: bool,
        observed: bool = True,
        has_doors: bool = True,
        masked: bool = False,
        whole_step: bool = False,
    ) -> None:
        """Record one slot or revise it with a later readable observation.

        Missing keys or None values are unknown, not off. A same-slot retry
        restores the pre-slot belief and signal window before filtering again.
        An unreadable door keeps its last state, but can't verify an
        opening: only a readable closed baseline before a readable open
        counts as access.

        Args:
            now: When.
            channel_on: Each channel's state: on, off, or None when it
                can't be read (unknown, not off).
            doors_open: Whether a door of the room reads open; None when no
                door can be read, which keeps the last known state without
                verifying a later opening.
            neighbour_present: Each adjacent room's raw activity.
            night: Whether it's in the sleep window.
            observed: False when the room's motion sensors can't be read:
                the step is recorded as unseen, not as quiet.
            has_doors: Whether the room has a door sensor. Without one, its
                own sensors coming on after ``ONSET_QUIET_SECONDS`` of quiet
                count as an edge (#777).
            masked: A channel that is on reads off only because it is held
                off (media while away, #831). The room isn't seen quiet, so
                the channel reading on again later isn't an arrival.
            whole_step: ``channel_on`` already says what each channel did
                over the whole step (a replay, which reads the recorder), so
                a PIR isn't carried over from the last look (#841).
        """
        now = ensure_utc_datetime(now)
        history = self.state.history
        known = [channel_on.get(c) is not None for c in self.state.channels]
        on = [bool(channel_on.get(c)) for c in self.state.channels]
        observed = observed and (not known or any(known))
        slot = history.slot_of(now)
        last = history.length - 1
        if slot <= last:
            if not observed:
                self._last_look = []  # an unreadable look: nothing carries
            if slot == last and observed and self._before is not None:
                self._revise(
                    on,
                    doors_open,
                    neighbour_present,
                    night,
                    has_doors,
                    masked=masked,
                    known=known,
                )
            return
        missing = slot - last - 1
        outage = history.trailing_breaks + missing
        resumed = not self._started or outage * STEP_SECONDS > MAX_GAP_SECONDS
        if not observed:
            self._skip(missing + 1, now, night)
            return
        if missing:
            self._last_look = []  # unseen steps between: nothing carries
            self._append_breaks(missing, now - timedelta(seconds=STEP_SECONDS))
            self._coast(missing, night)
        if whole_step:
            # A whole-step reading isn't a look: a live look after a replay
            # mustn't carry it over.
            self._last_look = []
        else:
            carried, self._last_look = self._last_look, list(on)
            on = held_pir(on, carried, self.state.kinds)
        self._before = (
            self._belief.copy(),
            self._doors_open if self._door_fresh else None,
            self._neighbours.copy(),
        )
        self._door_run = self._before[1]
        # A held-off channel means the room wasn't quiet: this step's onset
        # can't count the quiet before it.
        self._quiet_before = 0 if masked else self._quiet_run
        self._before_window = list(self._window)
        self._edge = self._access = self._adjacent_edge = False
        self._resumed_slot = resumed
        self._apply_observation(
            on,
            doors_open,
            neighbour_present,
            night,
            has_doors,
            masked=masked,
            at=now,
            known=known,
        )

    def _append_breaks(self, count: int, end: datetime) -> None:
        if count >= _HISTORY_STEPS:
            self.state.history = History()
            count = _HISTORY_STEPS
        start = end - timedelta(seconds=(count - 1) * STEP_SECONDS)
        self.state.history.append(_BREAK, start, count)

    def _skip(self, count: int, now: datetime, night: bool) -> None:
        prior_breaks = self.state.history.trailing_breaks + count - 1
        self._append_breaks(count, now)
        self._coast(count - 1, night)
        self._before = (
            self._belief.copy(),
            self._doors_open if self._door_fresh else None,
            self._neighbours.copy(),
        )
        self._door_run = self._before[1]
        self._quiet_before = self._quiet_run
        self._before_window = list(self._window)
        self._edge = self._access = self._adjacent_edge = False
        self._resumed_slot = (
            not self._started or prior_breaks * STEP_SECONDS > MAX_GAP_SECONDS
        )
        self._coast(1, night)
        self._last_look = []
        self._step_on = []

    def _revise(
        self,
        on: list[bool],
        doors_open: bool | None,
        neighbour_present: dict[str, bool],
        night: bool,
        has_doors: bool = True,
        masked: bool = False,
        *,
        known: list[bool] | None = None,
    ) -> None:
        if self._before is None:
            return
        # The latest look stands, except that a PIR on at any look in the
        # step stays on for it (#841): a pulse shorter than a step, on at
        # one look and off by the next, is still someone moving.
        self._last_look = list(on)
        on = held_pir(on, self._step_on, self.state.kinds)
        self._step_on = list(on)
        if self.state.history.trailing_breaks:
            _, self._doors_open, self._neighbours = self._before
            self._door_fresh = self._before[1] is not None
        self._window.clear()
        self._window.extend(self._before_window)
        self._apply_observation(
            on,
            doors_open,
            neighbour_present,
            night,
            has_doors,
            masked=masked,
            at=None,
            known=[True] * len(on) if known is None else known,
        )

    def _apply_observation(
        self,
        on: list[bool],
        doors_open: bool | None,
        neighbour_present: dict[str, bool],
        night: bool,
        has_doors: bool,
        *,
        masked: bool = False,
        at: datetime | None,
        known: list[bool],
    ) -> None:
        assert self._before is not None
        belief, door_before, neighbours_before = self._before
        door_readable = doors_open is not None
        if doors_open is None:
            doors_open = self._doors_open
            self._door_fresh = False
        else:
            self._door_fresh = True
        any_on = any(on)
        self._access |= (
            has_doors
            and door_before is False
            and self._door_run is False
            and doors_open is True
        )
        # The first neighbour reading after a restart is not a verified rise.
        self._adjacent_edge |= any(
            value and name in neighbours_before and not neighbours_before[name]
            for name, value in neighbour_present.items()
        )
        self._edge |= (
            self._resumed_slot
            or self._access
            or self._adjacent_edge
            or _rising(False, neighbour_present, False, neighbours_before)
            or (not has_doors and self._onset([any_on], self._quiet_before))
        )
        motion_known = all(
            flag or kind == KIND_MEDIA
            for flag, kind in zip(known, self.state.kinds, strict=True)
        )
        self._quiet_run = (
            0 if any_on or not motion_known or masked else self._quiet_before + 1
        )
        if masked:
            # As in observe: this look's own onset still counts, but a later
            # look in the step mustn't count the held-off player reading on
            # again as one.
            self._quiet_before = 0
        self._doors_open = doors_open
        self._door_run = doors_open if door_readable else None
        self._neighbours = dict(neighbour_present)
        self._step_on = list(on)
        self._started = True
        record = (
            _record(on, self._edge, any(neighbour_present.values()))
            | (int(self._access) << (len(on) + 2))
            | (int(self._adjacent_edge) << (len(on) + 3))
            | sum(int(not flag) << (len(on) + 4 + c) for c, flag in enumerate(known))
        )
        if at is None:
            self.state.history.replace_last(record)
        else:
            self.state.history.append(record, at)
        self._window.append((on, self._edge, motion_known))
        self._belief = belief.copy()
        self._step(on, night, known)

    def _coast(self, missing: int, night: bool) -> None:
        """Apply the replay's no-signal day matrix to slots with unknown time context."""
        if missing <= 0:
            return
        self._quiet_run = 0
        self._window.clear()
        self._doors_open = None
        self._door_fresh = False
        self._neighbours.clear()
        m = np.linalg.matrix_power(self.params.transitions[int(night)], missing)
        self._belief = _normalise_rows(np.asarray(self._belief) @ m).tolist()
        self.state.belief = self._belief.copy()

    def _step(
        self, on: list[bool], night: bool, known: list[bool] | None = None
    ) -> None:
        params = self.params
        width = len(self._window)
        window_on = np.asarray([w[0] for w in self._window], dtype=bool).T.reshape(
            len(on), width
        )
        window_edge = np.asarray([w[1] for w in self._window], dtype=bool)
        motion = window_on[
            np.array([k != KIND_MEDIA for k in self.state.kinds], dtype=bool)
        ]
        fully_known = np.asarray([w[2] for w in self._window], dtype=bool)
        key = int(signal_at(motion, window_edge, fully_known)) * 2 + int(night)
        v = np.asarray(self._belief) @ params.transitions[key]
        prev = self._window[-2][0] if width > 1 else [False] * len(on)
        pir_on = any(
            v and k == KIND_PIR for v, k in zip(on, self.state.kinds, strict=True)
        )
        # Channels held on (on now and at the step before), as in the fit (#850).
        held = [bool(value and was) for value, was in zip(on, prev, strict=False)]
        log_l = np.zeros(STATES)
        for c, (value, part, kind) in enumerate(
            zip(on, self.partial, self.state.kinds, strict=True)
        ):
            if known is not None and not known[c]:
                continue
            if not value and (part or (pir_on and kind == KIND_PRESENCE)):
                continue
            if (
                not value
                and kind in (KIND_PIR, KIND_PRESENCE)
                and any(h for i, h in enumerate(held) if i != c)
            ):
                # A quiet PIR (#850) or presence sensor (#945) beside a held
                # one: someone still, or out of that sensor's view.
                continue
            p = params.emissions[c][:, int(night), int(prev[c])]
            log_l += np.log(np.clip(p if value else 1 - p, _EPS, 1.0))
        v *= np.exp(log_l - log_l.max())
        self._belief = (
            _normalise_rows(v).tolist() if v.sum() > 0 else list(INITIAL_BELIEF)
        )
        self.state.belief = self._belief.copy()

    @property
    def probability(self) -> float:
        """P(occupied) now: ACTIVE + STILL."""
        return self._belief[ACTIVE] + self._belief[STILL]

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
        """Copy live inputs before dispatching the fit to an executor."""
        state = self.state
        self._sequence += 1
        return AdaptJob(
            channels=state.channels.copy(),
            kinds=state.kinds.copy(),
            group=state.group,
            history=History(
                state.history.start, [r.copy() for r in state.history.runs]
            ),
            start=self.params.copy(),
            prior=self.defaults.copy(),
            warm=state.params is not None,
            engaged=state.engaged,
            stuck_days=state.stuck_days,
            slider=slider,
            generation=self._generation,
            partial_learned=state.partial_learned.copy(),
            partial_override=self._partial_override.copy(),
            sequence=self._sequence,
        )

    def job_is_current(self, job: AdaptJob) -> bool:
        """Whether a fit job was taken under the room's current configuration."""
        return (
            job.generation == self._generation and job.channels == self.state.channels
        )

    def apply_adapt(self, job: AdaptJob, result: AdaptResult, now: datetime) -> None:
        """Reject stale results from reconfigured rooms or out-of-order jobs."""
        if (
            job.generation != self._generation
            or job.channels != self.state.channels
            or job.sequence <= self._applied_sequence
        ):
            return
        self._applied_sequence = job.sequence
        state = self.state
        if result.params is not None:
            state.params = result.params
        state.fitted_at = ensure_utc_datetime(now)
        state.empty_agreement, state.engaged, state.reason = (
            result.empty_agreement,
            result.engaged,
            result.reason,
        )
        state.stuck_days = result.stuck_days
        state.learned_on = state.learned_clear = None
        state.threshold_reason = result.threshold_reason
        if result.partial_learned is not None:
            state.partial_learned = result.partial_learned.copy()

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
        """The hindsight P(occupied) over the history."""
        steps = self.state.history.steps(
            len(self.state.channels), sleep_start, sleep_end
        )
        keys = _keys(signal_series(steps, self.state.kinds), steps)
        params = self.params
        em = _emission_matrix(params, steps, self.partial, self.state.kinds)
        return steps, occupied_probability(_smooth(params, em, keys)[2])

    def summary(self) -> dict[str, Any]:
        """For diagnostics."""
        state = self.state
        return {
            "engaged": state.engaged,
            "reason": state.reason,
            "group": state.group,
            "channels": dict(zip(state.channels, state.kinds, strict=True)),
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
        """The belief by state name, rounded."""
        return dict(
            zip(
                ("active", "still", "empty", "phantom"),
                (round(v, 4) for v in self._belief),
                strict=True,
            )
        )


def logit_of(probability: float) -> float:
    """Return log odds within the integration probability bounds."""
    from ..utils import clamp_probability  # noqa: PLC0415

    p = clamp_probability(probability)
    return math.log(p / (1 - p))
