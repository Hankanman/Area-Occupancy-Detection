"""The room tracker's daily fit: a home's own values, and whether to engage.

Hindsight labels of certain emptiness, expectation-maximisation pulled towards
the defaults, which presence sensors cover only part of a room, and
:func:`run_adapt` with the job it takes and the result it returns. Imports
:mod:`.model`, :mod:`.history` and :mod:`.thresholds`; never the live tracker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
import math

import numpy as np

from .history import History
from .model import (
    _ONSET_AFTER_STEPS,
    _ONSET_BACK_STEPS,
    _QUIET_ENTER,
    _QUIET_LEAVE,
    ACTIVE,
    EMPTY,
    GROUP_SLEEPING,
    KIND_PIR,
    KIND_PRESENCE,
    PHANTOM,
    STATES,
    STEP_SECONDS,
    STILL,
    Steps,
    TrackerParams,
    _backward,
    _emission_matrix,
    _fixed_transitions,
    _keys,
    _runs,
    floor_arrival,
    forward,
    occupied_probability,
    signal_series,
    tie_phantom,
)
from .thresholds import clear_levels, hysteresis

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


def empty_labels(steps: Steps, pir: list[int], *, sleeping: bool) -> np.ndarray:
    """Hindsight labels of when the room was certainly empty.

    1 where empty, -1 where unknown (never "occupied": the occupied side
    can't be told reliably from the sensors, see the docstring of :mod:`.room_tracker`).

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
        belief sees the whole history (forward and backward); it is what
        :func:`learn_levels` scores against, which nothing runs yet (#499).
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
    days = job.history.observed_days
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
    fitted, _ = fit(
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
