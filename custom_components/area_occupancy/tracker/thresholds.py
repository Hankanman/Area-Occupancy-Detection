"""Where the room tracker's occupied decision switches on and clears.

The resting probability of an empty room, the clear level that follows from it,
the on/clear hysteresis, and the learned levels (#499), which nothing applies
yet. Imports :mod:`.model` and :mod:`.history`.
"""

from __future__ import annotations

import numpy as np

from ..const import ROOM_TRACKER_CLEAR_DEFAULT
from .history import HISTORY_DAYS
from .model import (
    ACTIVE,
    GROUP_SLEEPING,
    STATES,
    STEP_SECONDS,
    STILL,
    Steps,
    TrackerParams,
    _runs,
)

# --- The learned threshold (#499) ----------------------------------------

#: The default clear level until one is learned.
CLEAR_DEFAULT = ROOM_TRACKER_CLEAR_DEFAULT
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
