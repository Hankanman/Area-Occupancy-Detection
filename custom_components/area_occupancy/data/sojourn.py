"""Sojourn: how long a silent room stays occupied, learned as two causes (#743).

Today's decay is a fixed exponential: after the last evidence, the room
fades on ``half_life`` seconds whoever was in it and however they left. The
question decay actually has to answer is

    P(someone is still here | the room's sensors have been silent for s)

and this module learns it from the room's own silences.

### Why two causes

A room goes quiet for one of two reasons: everyone just left, or someone
is still there and not moving. The two look the same at the start of the
silence and differ in how it ends:

* **departed** (probability ``q``): the silence lasts until someone comes
  back in, so its length follows the room's *return* time;
* **stayed** (``1 - q``): it lasts until the person moves again, the
  room's *stay* time.

Each silence is one episode with a length (or censored at
``SOJOURN_EPISODE_MAX_SECONDS``) and an onset **signal**: a door of the
room opening, or a neighbouring room's own sensors coming on, from
``SOJOURN_LOOKBACK_SECONDS`` before the silence until
``SOJOURN_SIGNAL_AFTER_SECONDS`` after it. The look-back matters: a PIR or
mmWave sensor holds on for a while after the person goes, so by the time
the room is silent they are already next door (#743 step 1 found that was
why the previous, label-based learner missed most exits). A signal makes a
departure more likely, so ``q`` is learned for each case.

The departure chances and both hazard curves are fitted together by EM
over the episodes (binned into ``SOJOURN_BIN_EDGES``, recency-weighted).
No episode is labelled by hand: a resume is not assumed to be the same
person, and a signal is not assumed to be an exit. Then

    P(still here | silent s, signal) =
        (1 - q) S_stay(s) / ((1 - q) S_stay(s) + q S_return(s)).

### Sleepers: the night hold (#734)

A sleeper barely moves, so a bedroom's night silences are long and end
with the room resuming in the morning, which by length alone looks just
like someone who left and came back much later; the fit can't tell them
apart. What does is how the silence ends: a sleeper wakes up inside the
room, while someone returning comes in past a door or a neighbour first.
At night the house is quiet enough for that to be reliable. So a silence
in the sleep window with no onset signal follows the **night hold**: the
share of such silences that resumed with no signal just before
(``night_hold``). It needs no room purpose: a living room's night
silences end with someone walking in, so its hold is learned low.

### Where it can be trusted

The fit separates the causes when silences really are informative: a
room with a presence-style sensor (one that holds "on" while someone is
there, such as mmWave) goes quiet only when it empties, and a passageway
is passed through. In a room with only PIR sensors and several occupants,
one person leaving while another sits still looks the same as the room
emptying, and the harness showed the fit doing worse than the exponential
there. The coordinator therefore marks each area **eligible** or not
(``eligible`` in the state, from the ground-truth labeller's per-sensor
PIR-or-presence call); only eligible areas will use the learned curve.

The learned curve is blended with the exponential baseline by the
episodes behind it (``SOJOURN_BLEND_PRIOR``), so a new room starts on
today's decay. Episodes are split by context (sleep window vs waking
hours, weekend vs weekday) where a context has enough of them.

Shadow until #745 step 5: computed, persisted and in diagnostics, never
read by the probability path.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
import math
from typing import Any, cast

from ..const import MAX_TICK_GAP_SECONDS
from ..time_utils import ensure_utc_datetime, to_local


# Silence-duration bins (upper edges, seconds), geometric from just above
# the tick cadence to beyond the episode cap. Log spacing matches the
# shape of dwell distributions: resolution where exits actually happen
# (seconds to minutes), coarser in the tail where episodes are rare.
def _build_edges() -> tuple[float, ...]:
    edges: list[float] = []
    edge = 8.0
    while edge < 24000.0:
        edges.append(edge)
        edge *= 1.7
    edges.append(24000.0)
    return tuple(edges)


SOJOURN_BIN_EDGES = _build_edges()
_BINS = len(SOJOURN_BIN_EDGES)

# A silence still going after this long is censored: the room may be empty
# for the night or someone may be asleep in it.
SOJOURN_EPISODE_MAX_SECONDS = 6 * 3600.0
# How far before the silence a door or neighbour still counts as its
# onset signal: covers a PIR's or mmWave's hold after someone leaves.
SOJOURN_LOOKBACK_SECONDS = 120.0
# And how far into the silence.
SOJOURN_SIGNAL_AFTER_SECONDS = 180.0
# Hazard priors per bin, each worth SOJOURN_HAZARD_PRIOR_WEIGHT episodes:
# a still person moves again soon, an empty room is re-entered slowly.
# They also start the EM, so it begins from the reading that tells the two
# causes apart.
SOJOURN_STAY_HAZARD_PRIOR = 0.5
SOJOURN_RETURN_HAZARD_PRIOR = 0.05
SOJOURN_HAZARD_PRIOR_WEIGHT = 2.0
# Starting departure chances (no signal, signal) for the EM.
SOJOURN_INITIAL_DEPARTURE = (0.2, 0.6)
# EM rounds from the priors (it converges slowly: the two curves trade
# episodes back and forth), and from the previous fit.
SOJOURN_EM_ITERATIONS = 200
SOJOURN_EM_WARM_ITERATIONS = 20
# Episodes count 0.5**(age / this) in the fit: old patterns fade.
SOJOURN_FORGET_HALF_LIFE_DAYS = 90.0
# Episodes' worth of weight before the learned curve counts as much as
# the exponential baseline.
SOJOURN_BLEND_PRIOR = 30.0
# A context needs this much episode weight for its own fit; below that
# the pooled fit answers.
SOJOURN_MIN_CONTEXT_WEIGHT = 50.0
# The room counts as "held" for episode start when the live decision
# says occupied OR the probability is at least this fraction of the
# threshold: catches borderline cases the binary decision already gave
# up on, while still excluding clearly empty rooms.
SOJOURN_START_MIN_THRESHOLD_FRAC = 0.5
# Closed episodes retained, oldest dropped first.
SOJOURN_EPISODES_KEPT = 4000

# Recency reference for states with no tick history: far enough in the
# past that every episode weighs 1.0 (no forgetting without a clock).
# ``timezone(timedelta(0))`` instead of ``timezone.utc``: identical, and
# keeps ruff's UP017 and basedpyright's ``datetime.UTC`` lookup happy.
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone(timedelta(0)))

_OUTCOMES = ("resumed", "censored")


def _parse_hhmmss(value: str | None) -> time | None:
    """Parse an ``HH:MM:SS`` config string into a ``time``, or None."""
    if not value:
        return None
    try:
        return datetime.strptime(value, "%H:%M:%S").time()
    except TypeError, ValueError:
        return None


def _sleep_window(
    sleep_start: str | None, sleep_end: str | None
) -> tuple[time, time] | None:
    """The configured sleep window as ``(start, end)``, or None.

    Overnight windows (start > end, e.g. 22:00–08:00) wrap midnight.
    Missing, unparseable or empty (start == end) bounds mean "no sleep
    window".
    """
    start = _parse_hhmmss(sleep_start)
    end = _parse_hhmmss(sleep_end)
    if start is None or end is None or start == end:
        return None
    return start, end


def _within_window(current: time, start: time, end: time) -> bool:
    """Whether ``current`` falls inside ``[start, end)``, wrapping midnight."""
    if start < end:
        return start <= current < end
    return current >= start or current < end


def sojourn_context(
    now: datetime, sleep_start: str | None, sleep_end: str | None
) -> str:
    """The episode's context key: sleep/wake × weekend/weekday.

    Returns e.g. ``"night"``, ``"day_weekend"``, ``"any_weekend"``.
    ``"any"`` is used when no valid sleep window is configured: the
    day/night distinction would be invented, not learned.
    """
    local = to_local(ensure_utc_datetime(now))
    window = _sleep_window(sleep_start, sleep_end)
    if window is None:
        base = "any"
    elif _within_window(local.time(), *window):
        base = "night"
    else:
        base = "day"
    return f"{base}_weekend" if local.weekday() >= 5 else base


def _bin(silence_seconds: float) -> int:
    """The bin a silence length falls in (the last bin is open-ended)."""
    return min(bisect_left(SOJOURN_BIN_EDGES, silence_seconds), _BINS - 1)


def _survival_to(hazards: list[float], j: int) -> float:
    """Chance of no event in bins ``0 .. j-1``."""
    survival = 1.0
    for i in range(j):
        survival *= 1.0 - hazards[i]
    return survival


def _survival_at(hazards: list[float], silence_seconds: float) -> float:
    """Chance of no event by ``silence_seconds``.

    Within a bin the hazard is spread evenly over its width (log-linear
    survival), so the curve has no steps at the bin edges.
    """
    if silence_seconds <= 0.0:
        return 1.0
    j = _bin(silence_seconds)
    survival = _survival_to(hazards, j)
    lower = SOJOURN_BIN_EDGES[j - 1] if j > 0 else 0.0
    upper = SOJOURN_BIN_EDGES[j]
    frac = min(max((silence_seconds - lower) / (upper - lower), 0.0), 1.0)
    return survival * (1.0 - hazards[j]) ** frac


@dataclass
class SojournEpisode:
    """One closed silence (persisted)."""

    start: datetime
    silence_seconds: float
    # "resumed" (the room's sensors came back) or "censored" (still silent
    # at the cap, or a tick gap hid how it ended).
    outcome: str
    # A door or neighbour signal around the silence's start.
    signal: bool
    # Context key from ``sojourn_context`` at the start.
    context: str
    # The area's slowest effective decay half-life at the start: the
    # exponential baseline the curve is compared with.
    half_life_seconds: float
    # For a resumed silence: whether a door or neighbour signal came just
    # before it ended (someone coming in). None when censored.
    entry: bool | None = None

    @property
    def night(self) -> bool:
        """Whether the silence started in the sleep window."""
        return self.context.startswith("night")

    @property
    def end(self) -> datetime:
        """When the episode closed."""
        return self.start + timedelta(seconds=self.silence_seconds)

    @property
    def censored(self) -> bool:
        """Whether the silence's end wasn't seen."""
        return self.outcome == "censored"

    def weight(self, now: datetime) -> float:
        """Recency weight: 0.5**(age / SOJOURN_FORGET_HALF_LIFE_DAYS)."""
        age_days = (
            max((ensure_utc_datetime(now) - self.end).total_seconds(), 0.0) / 86400.0
        )
        return 0.5 ** (age_days / SOJOURN_FORGET_HALF_LIFE_DAYS)

    def to_dict(self) -> dict[str, Any]:
        """Serialize (JSON-safe)."""
        return {
            "start": self.start.isoformat(),
            "silence_seconds": self.silence_seconds,
            "outcome": self.outcome,
            "signal": self.signal,
            "context": self.context,
            "half_life_seconds": self.half_life_seconds,
            "entry": self.entry,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SojournEpisode:
        """Restore; raises ValueError on malformed data."""
        silence = float(data["silence_seconds"])
        half_life = float(data.get("half_life_seconds", 0.0))
        outcome = str(data["outcome"])
        if (
            not math.isfinite(silence)
            or silence < 0
            or outcome not in _OUTCOMES
            or not math.isfinite(half_life)
            or half_life < 0
        ):
            raise ValueError(f"malformed sojourn episode: {data!r}")
        return cls(
            start=ensure_utc_datetime(datetime.fromisoformat(data["start"])),
            silence_seconds=silence,
            outcome=outcome,
            signal=bool(data.get("signal", False)),
            context=str(data.get("context") or ""),
            half_life_seconds=half_life,
            entry=None if data.get("entry") is None else bool(data["entry"]),
        )


@dataclass(frozen=True)
class SojournFit:
    """The fitted two-cause model for one set of episodes."""

    # Departure chance without and with an onset signal.
    departure: tuple[float, float]
    # Per-bin hazards of the silence ending: a still person moving again,
    # and someone coming back into an empty room.
    stay_hazards: tuple[float, ...]
    return_hazards: tuple[float, ...]
    # Recency-weighted episodes behind it.
    weight: float

    def p_still(self, silence_seconds: float, signal: bool) -> float:
        """P(someone is still here | silent for ``silence_seconds``)."""
        q = self.departure[int(signal)]
        stayed = (1.0 - q) * _survival_at(list(self.stay_hazards), silence_seconds)
        departed = q * _survival_at(list(self.return_hazards), silence_seconds)
        total = stayed + departed
        return stayed / total if total > 0.0 else 0.0

    def p_departed(self, silence_seconds: float, signal: bool, censored: bool) -> float:
        """P(the room had emptied | how the whole silence went), for audits."""
        q = self.departure[int(signal)]
        j = _bin(silence_seconds)
        return _posterior(
            q, list(self.stay_hazards), list(self.return_hazards), j, censored
        )


def _likelihood(hazards: list[float], j: int, censored: bool) -> float:
    """P(the silence ends in bin ``j``), or P(still silent past it) if censored."""
    survival = _survival_to(hazards, j)
    return survival if censored else survival * hazards[j]


def _posterior(
    q: float, stay: list[float], ret: list[float], j: int, censored: bool
) -> float:
    departed = q * _likelihood(ret, j, censored)
    stayed = (1.0 - q) * _likelihood(stay, j, censored)
    total = departed + stayed
    return departed / total if total > 0.0 else q


def fit_two_cause(
    cells: dict[tuple[int, bool, bool], float],
    iterations: int | None = None,
    start: SojournFit | None = None,
) -> SojournFit:
    """Fit the departure chances and both hazard curves by EM.

    Args:
        cells: ``(bin, censored, signal)`` -> summed episode weight. Binning
            first keeps the fit to a few dozen cells however many episodes
            there are.
        iterations: EM rounds; by default ``SOJOURN_EM_ITERATIONS`` from
            the priors, or ``SOJOURN_EM_WARM_ITERATIONS`` from ``start``.
        start: A previous fit to continue from. A few new episodes move it
            only a little, so it needs far fewer rounds than starting over.
    """
    if start is not None:
        q = list(start.departure)
        stay = list(start.stay_hazards)
        ret = list(start.return_hazards)
    else:
        q = list(SOJOURN_INITIAL_DEPARTURE)
        stay = [SOJOURN_STAY_HAZARD_PRIOR] * _BINS
        ret = [SOJOURN_RETURN_HAZARD_PRIOR] * _BINS
    if iterations is None:
        iterations = (
            SOJOURN_EM_WARM_ITERATIONS if start is not None else SOJOURN_EM_ITERATIONS
        )
    k = SOJOURN_HAZARD_PRIOR_WEIGHT
    items = list(cells.items())
    total = sum(w for _, w in items)
    for _ in range(iterations if total > 0 else 0):
        departed_weight = [0.0, 0.0]
        signal_weight = [0.0, 0.0]
        responsibilities: list[float] = []
        for (j, censored, signal), weight in items:
            r = _posterior(q[int(signal)], stay, ret, j, censored)
            responsibilities.append(r)
            departed_weight[int(signal)] += weight * r
            signal_weight[int(signal)] += weight
        # Beta(1, 1) prior: a case with no episodes stays at a coin toss
        # rather than dividing by zero.
        q = [(departed_weight[s] + 1.0) / (signal_weight[s] + 2.0) for s in (0, 1)]
        if q[1] < q[0]:
            # A door or a neighbour lighting up can't make it LESS likely
            # that the room emptied. Without this, a room where every
            # silence is a departure lets the "stay" curve take over its
            # quick returns, and the labels swap (#743).
            pooled = (sum(departed_weight) + 1.0) / (sum(signal_weight) + 2.0)
            q = [pooled, pooled]
        for hazards, prior, departed in (
            (ret, SOJOURN_RETURN_HAZARD_PRIOR, True),
            (stay, SOJOURN_STAY_HAZARD_PRIOR, False),
        ):
            at_risk = [0.0] * _BINS
            events = [0.0] * _BINS
            for ((j, censored, _), weight), r in zip(
                items, responsibilities, strict=True
            ):
                share = weight * (r if departed else 1.0 - r)
                # A censored silence survived every bin before its own; an
                # ended one was at risk in its own bin and ended there.
                for i in range(j if censored else j + 1):
                    at_risk[i] += share
                if not censored:
                    events[j] += share
            for i in range(_BINS):
                hazards[i] = (events[i] + k * prior) / (at_risk[i] + k)
    return SojournFit(
        departure=(q[0], q[1]),
        stay_hazards=tuple(stay),
        return_hazards=tuple(ret),
        weight=total,
    )


@dataclass
class SojournState:
    """One area's sojourn learner (persisted)."""

    # The room went silent at ``episode_start`` while held occupied.
    episode_start: datetime | None = None
    episode_signal: bool = False
    episode_half_life: float = 0.0
    episode_context: str = ""
    present: bool | None = None
    doors_open: bool | None = None
    # Each neighbour's own sensors at the last tick, for rising edges.
    neighbours: dict[str, bool] = field(default_factory=dict)
    # Times of recent door / neighbour signals, for the look-back.
    signals: list[datetime] = field(default_factory=list)
    last_tick: datetime | None = None
    # Most recent effective half-life seen: the baseline survival_at
    # blends towards when no per-episode value is supplied.
    last_half_life: float = 0.0
    # Whether the coordinator judges the room's silences informative (a
    # presence-style sensor, or a passageway). Only eligible rooms will
    # use the learned curve.
    eligible: bool = False
    # Closed episodes, oldest first.
    episodes: list[SojournEpisode] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "episode_start": self.episode_start.isoformat()
            if self.episode_start
            else None,
            "episode_signal": self.episode_signal,
            "episode_half_life": self.episode_half_life,
            "episode_context": self.episode_context,
            "present": self.present,
            "doors_open": self.doors_open,
            "neighbours": dict(self.neighbours),
            "signals": [t.isoformat() for t in self.signals],
            "last_tick": self.last_tick.isoformat() if self.last_tick else None,
            "last_half_life": self.last_half_life,
            "eligible": self.eligible,
            "episodes": [e.to_dict() for e in self.episodes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SojournState:
        """Restore from storage; malformed payloads fall back to empty.

        Tolerant per field: a malformed episode is skipped rather than
        discarding the whole area's history.
        """
        try:
            start = data.get("episode_start")
            last_tick = data.get("last_tick")
            present = data.get("present")
            doors_open = data.get("doors_open")
            episodes: list[SojournEpisode] = []
            for raw in cast(list[Any], data.get("episodes") or []):
                if not isinstance(raw, dict):
                    continue
                try:
                    episodes.append(SojournEpisode.from_dict(cast(dict[str, Any], raw)))
                except KeyError, TypeError, ValueError:
                    continue
            return cls(
                episode_start=ensure_utc_datetime(datetime.fromisoformat(start))
                if start
                else None,
                episode_signal=bool(data.get("episode_signal", False)),
                episode_half_life=float(data.get("episode_half_life", 0.0)),
                episode_context=str(data.get("episode_context") or ""),
                present=None if present is None else bool(present),
                doors_open=None if doors_open is None else bool(doors_open),
                neighbours={
                    str(k): bool(v)
                    for k, v in cast(
                        dict[Any, Any], data.get("neighbours") or {}
                    ).items()
                },
                signals=[
                    ensure_utc_datetime(datetime.fromisoformat(str(t)))
                    for t in cast(list[Any], data.get("signals") or [])
                ],
                last_tick=ensure_utc_datetime(datetime.fromisoformat(last_tick))
                if last_tick
                else None,
                last_half_life=float(data.get("last_half_life", 0.0)),
                eligible=bool(data.get("eligible", False)),
                episodes=episodes,
            )
        except AttributeError, KeyError, TypeError, ValueError:
            return cls()


class SojournLearner:
    """Learns P(still occupied | silent for s) for one area."""

    def __init__(self, state: SojournState | None = None) -> None:
        """Initialize from persisted state (or empty)."""
        self.state: SojournState = state or SojournState()
        # Fits by context ("" = pooled), rebuilt on demand after an episode
        # closes, each continuing from the one before (``_previous``).
        self._fits: dict[str, SojournFit] | None = None
        self._previous: dict[str, SojournFit] = {}
        # The night hold, ``(rate, weight)``, rebuilt after an episode closes.
        self._hold: tuple[float, float] | None = None

    def observe(
        self,
        now: datetime,
        *,
        room_held: bool,
        present: bool,
        doors_open: bool,
        neighbours: dict[str, bool],
        half_life_seconds: float,
        context: str = "",
        eligible: bool = False,
    ) -> None:
        """Record one tick.

        Args:
            now: The tick time.
            room_held: The room counts as occupied for episode purposes:
                the live decision OR a near-threshold probability (see
                ``SOJOURN_START_MIN_THRESHOLD_FRAC``).
            present: Whether any of the room's ground-truth sensors is
                active (raw, no motion timeout).
            doors_open: Whether one of the room's doors is open.
            neighbours: Adjacent room -> whether any of ITS ground-truth
                sensors is active (raw, no motion timeout, so a busy room's
                re-triggers still show as rising edges).
            half_life_seconds: The area's slowest effective decay half-life
                this tick: the exponential baseline.
            context: ``sojourn_context`` key for this tick.
            eligible: Whether the room's silences are informative enough
                for the learned curve to be used.
        """
        now = ensure_utc_datetime(now)
        state = self.state
        state.last_half_life = half_life_seconds
        state.eligible = eligible
        if (
            state.last_tick is not None
            and (now - state.last_tick).total_seconds() > MAX_TICK_GAP_SECONDS
        ):
            # A tick gap hides how the silence went: censor it at the last
            # tick seen and start again from now.
            if state.episode_start is not None:
                self._close(
                    (state.last_tick - state.episode_start).total_seconds(),
                    "censored",
                )
            state.present = present
            state.doors_open = doors_open
            state.neighbours = dict(neighbours)
            state.signals = []
            state.last_tick = now
            return

        signal = (doors_open and state.doors_open is False) or any(
            on and state.neighbours.get(name) is False
            for name, on in neighbours.items()
        )
        if signal:
            state.signals.append(now)
        horizon = now - timedelta(seconds=SOJOURN_LOOKBACK_SECONDS)
        state.signals = [t for t in state.signals if t >= horizon]

        was_present = state.present
        if state.episode_start is not None:
            silence = (now - state.episode_start).total_seconds()
            if present:
                # state.signals holds the last SOJOURN_LOOKBACK_SECONDS of
                # door and neighbour edges, this tick's included.
                self._close(silence, "resumed", entry=bool(state.signals))
            elif silence >= SOJOURN_EPISODE_MAX_SECONDS:
                self._close(silence, "censored")
            elif signal and silence <= SOJOURN_SIGNAL_AFTER_SECONDS:
                state.episode_signal = True
        if (
            state.episode_start is None
            and was_present is True
            and not present
            and room_held
        ):
            state.episode_start = now
            state.episode_signal = bool(state.signals)
            state.episode_half_life = half_life_seconds
            state.episode_context = context

        state.present = present
        state.doors_open = doors_open
        state.neighbours = dict(neighbours)
        state.last_tick = now

    def _close(self, silence: float, outcome: str, entry: bool | None = None) -> None:
        """Record the open episode as finished."""
        state = self.state
        assert state.episode_start is not None
        state.episodes.append(
            SojournEpisode(
                start=state.episode_start,
                silence_seconds=max(silence, 0.0),
                outcome=outcome,
                signal=state.episode_signal,
                context=state.episode_context,
                half_life_seconds=state.episode_half_life,
                entry=entry,
            )
        )
        del state.episodes[:-SOJOURN_EPISODES_KEPT]
        state.episode_start = None
        state.episode_signal = False
        self._fits = None
        self._hold = None

    def _reference_now(self) -> datetime:
        """The clock the recency weights are measured against.

        ``last_tick`` while the learner is live; for a restored or
        hand-built state without ticks, the newest episode end. With
        neither, ``_EPOCH`` makes every weight 1.0.
        """
        if self.state.last_tick is not None:
            return self.state.last_tick
        if self.state.episodes:
            return max(e.end for e in self.state.episodes)
        return _EPOCH

    def fits(self) -> dict[str, SojournFit]:
        """The pooled fit (key ``""``) and one per context with enough weight."""
        if self._fits is not None:
            return self._fits
        now = self._reference_now()
        cells: dict[str, dict[tuple[int, bool, bool], float]] = {"": {}}
        for episode in self.state.episodes:
            weight = episode.weight(now)
            key = (_bin(episode.silence_seconds), episode.censored, episode.signal)
            for ctx in ("", episode.context):
                bucket = cells.setdefault(ctx, {})
                bucket[key] = bucket.get(key, 0.0) + weight
                if not episode.context:
                    break
        fits: dict[str, SojournFit] = {}
        for ctx, bucket in cells.items():
            if ctx and sum(bucket.values()) < SOJOURN_MIN_CONTEXT_WEIGHT:
                continue
            fits[ctx] = fit_two_cause(bucket, start=self._previous.get(ctx))
        self._fits = fits
        self._previous = fits
        return fits

    def fit_for(self, context: str | None = None) -> SojournFit:
        """The context's own fit, or the pooled one while it is thin."""
        fits = self.fits()
        return fits.get(context or "", fits[""])

    def night_hold(self) -> tuple[float, float]:
        """How often a quiet night with nobody seen leaving holds a sleeper.

        Over the silences that started in the sleep window with no onset
        signal and later resumed: confirmed when the room woke up from
        inside (no door or neighbour signal just before the resume), not
        when someone came in. In the morning that tells a sleeper from an
        empty room almost perfectly (#734), where silence lengths can't.

        Returns:
            ``(rate, weight)``: the confirmed share with a Beta(1, 1) prior,
            and the recency-weighted silences behind it.
        """
        if self._hold is not None:
            return self._hold
        now = self._reference_now()
        confirmed = total = 0.0
        for episode in self.state.episodes:
            if not episode.night or episode.signal or episode.entry is None:
                continue
            weight = episode.weight(now)
            total += weight
            if not episode.entry:
                confirmed += weight
        self._hold = ((confirmed + 1.0) / (total + 2.0), total)
        return self._hold

    def survival_at(
        self,
        silence_seconds: float,
        *,
        signal: bool = False,
        context: str | None = None,
        baseline_half_life: float | None = None,
    ) -> float:
        """P(still occupied | silent for ``silence_seconds``).

        A silence in the sleep window with nobody seen leaving follows the
        night hold; any other follows the two-cause fit. Either is blended
        with the exponential baseline ``2**(-s / half_life)`` by the
        silences behind it, so a room with little history stays on today's
        decay.
        """
        if silence_seconds <= 0.0:
            return 1.0
        half_life = (
            baseline_half_life
            if baseline_half_life is not None
            else self.state.last_half_life
        )
        baseline = 0.5 ** (silence_seconds / half_life) if half_life > 0 else None
        if context and context.startswith("night") and not signal:
            learned, weight = self.night_hold()
        else:
            fit = self.fit_for(context)
            weight = fit.weight
            learned = fit.p_still(silence_seconds, signal) if weight > 0.0 else 0.5
        if weight <= 0.0:
            return baseline if baseline is not None else 0.5
        if baseline is None:
            return learned
        share = weight / (weight + SOJOURN_BLEND_PRIOR)
        return share * learned + (1.0 - share) * baseline

    def summary(self) -> dict[str, Any] | None:
        """The fitted model, for diagnostics."""
        if not self.state.episodes and self.state.episode_start is None:
            return None

        def curve(fit: SojournFit) -> dict[str, Any]:
            return {
                "departure_chance": {
                    "no_signal": round(fit.departure[0], 4),
                    "signal": round(fit.departure[1], 4),
                },
                "p_still": {
                    key: {
                        f"{int(s)}s": round(fit.p_still(s, signal), 4)
                        for s in (60.0, 300.0, 1800.0)
                    }
                    for key, signal in (("no_signal", False), ("signal", True))
                },
                "weight": round(fit.weight, 1),
            }

        fits = self.fits()
        hold_rate, hold_weight = self.night_hold()
        outcomes: dict[str, int] = dict.fromkeys(_OUTCOMES, 0)
        for episode in self.state.episodes:
            outcomes[episode.outcome] += 1
        return {
            "shadow_mode": True,
            "engaged": False,
            "eligible": self.state.eligible,
            "episodes": len(self.state.episodes),
            "with_signal": sum(1 for e in self.state.episodes if e.signal),
            "outcomes": outcomes,
            **curve(fits[""]),
            "night_hold": {
                "rate": round(hold_rate, 4),
                "weight": round(hold_weight, 1),
            },
            "contexts": {
                ctx: {
                    "episodes": sum(1 for e in self.state.episodes if e.context == ctx),
                    **curve(fit),
                }
                for ctx, fit in sorted(fits.items())
                if ctx
            },
            "open_episode": self.state.episode_start is not None,
        }
