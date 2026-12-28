"""Area transitions, learned live (#603).

Which room people go to next: each area's live ground-truth label
(:mod:`.ground_truth`) going occupied is a "start" and going empty an "end".
:class:`TransitionShadow` counts 1-hop ``X -> Y`` and 2-hop ``W -> X -> Y``
chains between adjacent areas from that stream, bucketed by hour of week,
with a recency half-life.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import math
from typing import Any, Final, cast

from ..const import (
    ADJACENCY_RECENCY_HALF_LIFE_DAYS,
    ADJACENCY_TRAJECTORY_WINDOW_S,
    ADJACENCY_TRANSITION_WINDOW_S,
    MAX_TICK_GAP_SECONDS,
)
from ..time_utils import ensure_utc_datetime, to_local
from .occupancy_statistics import clock_went_back

#: Starts the key of an area that isn't configured. No area name has it, so
#: its counts never merge with those of an area named like its id (#1052).
UNCONFIGURED: Final = "\0"

# Decayed counts below this are dropped so dead chains do not pile up in
# storage.
MIN_KEPT_COUNT = 1e-4
MAX_RECENT_ENDS = 8
MAX_DIFF_HISTORY_DAYS = 90
HOURS_PER_WEEK = 7 * 24

Counts = dict[str, dict[int, dict[str, float]]]  # "from|mid" -> hour -> to -> n


def _hour_of_week(ts: datetime) -> int:
    local = to_local(ts)
    return local.weekday() * 24 + local.hour


def _total(counts: Counts) -> float:
    return sum(
        n for by_hour in counts.values() for t in by_hour.values() for n in t.values()
    )


def _as_count(value: object) -> float | None:
    """Return ``value`` as a finite, non-negative float, else ``None``."""
    if isinstance(value, bool):
        return None
    try:
        number = float(cast("str | float", value))
    except TypeError, ValueError, OverflowError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _parse_datetime(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return ensure_utc_datetime(datetime.fromisoformat(raw))
    except ValueError, OverflowError:
        return None


def _parse_day(raw: object) -> date | None:
    if not isinstance(raw, str):
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def _mapping(raw: object) -> dict[object, object] | None:
    """``raw`` as a mapping of unknown keys and values, or None."""
    return cast("dict[object, object]", raw) if isinstance(raw, dict) else None


def _sequence(raw: object) -> list[object] | tuple[object, ...] | None:
    """``raw`` as a list or tuple of unknown items, or None."""
    if isinstance(raw, list):
        return cast("list[object]", raw)
    if isinstance(raw, tuple):
        return cast("tuple[object, ...]", raw)
    return None


def _parse_counts(raw: object) -> Counts:
    chains = _mapping(raw)
    if chains is None:
        return {}
    counts: Counts = {}
    for chain, raw_by_hour in chains.items():
        by_hour = _mapping(raw_by_hour)
        if not isinstance(chain, str) or by_hour is None:
            continue
        hours: dict[int, dict[str, float]] = {}
        for raw_hour, raw_tos in by_hour.items():
            tos = _mapping(raw_tos)
            if isinstance(raw_hour, bool) or tos is None:
                continue
            try:
                hour = int(cast("str | int", raw_hour))
            except TypeError, ValueError, OverflowError:
                continue
            if not 0 <= hour < HOURS_PER_WEEK:
                continue
            valid = {
                to: n
                for to, raw_n in tos.items()
                if isinstance(to, str) and (n := _as_count(raw_n)) is not None
            }
            if valid:
                hours[hour] = valid
        if hours:
            counts[chain] = hours
    return counts


def _parse_recent_ends(raw: object) -> list[tuple[str, datetime]]:
    if not isinstance(raw, list):
        return []
    ends: list[tuple[str, datetime]] = []
    for raw_item in cast("list[object]", raw):
        item = _sequence(raw_item)
        if item is None or len(item) != 2:
            continue
        area, raw_time = item
        if isinstance(area, str) and (ts := _parse_datetime(raw_time)) is not None:
            ends.append((area, ts))
    return ends[-MAX_RECENT_ENDS:]


def _parse_diff_history(raw: object) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    history: list[dict[str, Any]] = []
    for raw_item in cast("list[object]", raw):
        item = _mapping(raw_item)
        if item is None:
            continue
        day = item.get("date")
        diff = _as_count(item.get("max_diff"))
        if _parse_day(day) is not None and diff is not None:
            history.append({"date": day, "max_diff": diff})
    return history[-MAX_DIFF_HISTORY_DAYS:]


@dataclass
class TransitionShadowState:
    """Live transition counts and the detector's short memory (persisted)."""

    counts: Counts = field(default_factory=dict)
    last_decay: datetime | None = None
    # Set once the recorder's history has been counted in (#500).
    seeded: bool = False
    # Areas currently labelled occupied, and recent "end" events.
    occupied: dict[str, bool] = field(default_factory=dict)
    recent_ends: list[tuple[str, datetime]] = field(default_factory=list)
    # Daily gaps to the old database's shares, from before 2026.12: kept as
    # diagnostics report them, but nothing adds to them any more.
    diff_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "counts": {
                chain: {str(h): dict(t) for h, t in by_hour.items()}
                for chain, by_hour in self.counts.items()
            },
            "last_decay": self.last_decay.isoformat() if self.last_decay else None,
            "seeded": self.seeded,
            "occupied": dict(self.occupied),
            "recent_ends": [(a, t.isoformat()) for a, t in self.recent_ends],
            "diff_history": [dict(e) for e in self.diff_history],
        }

    @classmethod
    def from_dict(cls, data: object) -> TransitionShadowState:
        """Restore from storage; malformed parts are dropped individually."""
        raw = _mapping(data)
        if raw is None:
            return cls()
        occupied = _mapping(raw.get("occupied")) or {}
        return cls(
            counts=_parse_counts(raw.get("counts")),
            last_decay=_parse_datetime(raw.get("last_decay")),
            seeded=raw.get("seeded") is True,
            occupied={k: bool(v) for k, v in occupied.items() if isinstance(k, str)},
            recent_ends=_parse_recent_ends(raw.get("recent_ends")),
            diff_history=_parse_diff_history(raw.get("diff_history")),
        )


class TransitionShadow:
    """Detects area transitions from live labels."""

    def __init__(
        self, state: TransitionShadowState | None = None, *, decays: bool = True
    ) -> None:
        """Initialize from persisted state (or empty).

        Args:
            state: The counts and memory to carry on from.
            decays: False to count every transition whole, for a replay.
        """
        self.state = state if state is not None else TransitionShadowState()
        self._decays: bool = decays

    def _decay(self, now: datetime) -> None:
        state = self.state
        if state.last_decay is not None and now <= state.last_decay:
            # A small step back keeps the anchor, or the next tick would
            # decay that time twice. After a larger one (the clock was
            # ahead) it starts again from the new time (#1208).
            if clock_went_back(now, state.last_decay, None, MAX_TICK_GAP_SECONDS):
                state.last_decay = now
            return
        if state.last_decay is not None:
            hours = (now - state.last_decay).total_seconds() / 3600
            factor = 0.5 ** (hours / (24 * ADJACENCY_RECENCY_HALF_LIFE_DAYS))
            for chain in list(state.counts):
                by_hour = state.counts[chain]
                for hour in list(by_hour):
                    tos = by_hour[hour]
                    for to_area in list(tos):
                        tos[to_area] *= factor
                        if tos[to_area] < MIN_KEPT_COUNT:
                            del tos[to_area]
                    if not tos:
                        del by_hour[hour]
                if not by_hour:
                    del state.counts[chain]
        state.last_decay = now

    def areas(self) -> set[str]:
        """Every area the counts and the detector's memory mention."""
        state = self.state
        found = {*state.occupied, *(area for area, _ in state.recent_ends)}
        for chain, by_hour in state.counts.items():
            found.update(chain.split("|"))
            found.update(to for tos in by_hour.values() for to in tos)
        return found - {""}

    def rekey(self, key_of: Callable[[str], str | None]) -> None:
        """Rename every area, adding counts that land on the same one.

        An area ``key_of`` gives ``None`` for is dropped.
        """
        state = self.state
        counts: Counts = {}
        for chain, by_hour in state.counts.items():
            from_area, _, mid_area = chain.partition("|")
            new_from = key_of(from_area)
            new_mid = key_of(mid_area) if mid_area else ""
            if new_from is None or new_mid is None:
                continue
            for hour, tos in by_hour.items():
                for to_area, n in tos.items():
                    if (to_key := key_of(to_area)) is None:
                        continue
                    target = counts.setdefault(f"{new_from}|{new_mid}", {})
                    row = target.setdefault(hour, {})
                    row[to_key] = row.get(to_key, 0.0) + n
        state.counts = counts
        state.occupied = {
            key: v for a, v in state.occupied.items() if (key := key_of(a)) is not None
        }
        state.recent_ends = [
            (key, t) for a, t in state.recent_ends if (key := key_of(a)) is not None
        ]

    def seed(self, counts: Counts, now: datetime) -> None:
        """Replace the counts with ones from the recorder's history, once.

        ``counts`` must be decayed up to ``now``; decay carries on from there.
        Both cover the time up to now, so whichever holds more is kept: live
        counts can go back further than the recorder does.
        """
        now = ensure_utc_datetime(now)
        self._decay(now)
        if _total(counts) >= _total(self.state.counts):
            self.state.counts = {
                chain: {hour: dict(tos) for hour, tos in by_hour.items()}
                for chain, by_hour in counts.items()
            }
            self.state.last_decay = now
        self.state.seeded = True

    def forget_area(self, area_name: str) -> None:
        """Drop every chain through a removed area."""
        state = self.state
        for chain in list(state.counts):
            from_area, _, mid_area = chain.partition("|")
            if area_name in (from_area, mid_area):
                del state.counts[chain]
                continue
            by_hour = state.counts[chain]
            for hour in list(by_hour):
                _ = by_hour[hour].pop(area_name, None)
                if not by_hour[hour]:
                    del by_hour[hour]
            if not by_hour:
                del state.counts[chain]
        _ = state.occupied.pop(area_name, None)
        state.recent_ends = [(a, t) for a, t in state.recent_ends if a != area_name]

    def snapshot_counts(self) -> dict[tuple[str, str], dict[int, dict[str, float]]]:
        """A copy of the counts, keyed as ``AdjacencySnapshot.counts`` is."""
        counts: dict[tuple[str, str], dict[int, dict[str, float]]] = {}
        for chain, by_hour in self.state.counts.items():
            from_area, _, mid_area = chain.partition("|")
            counts[(from_area, mid_area)] = {
                hour: dict(tos) for hour, tos in by_hour.items()
            }
        return counts

    def _count(self, from_area: str, mid_area: str, to_area: str, hour: int) -> None:
        tos = self.state.counts.setdefault(f"{from_area}|{mid_area}", {}).setdefault(
            hour, {}
        )
        tos[to_area] = tos.get(to_area, 0.0) + 1.0

    def observe(
        self,
        *,
        now: datetime,
        labels: dict[str, bool],
        adjacency: dict[str, set[str]],
    ) -> None:
        """Record one tick of every area's label.

        Args:
            now: The tick time.
            labels: area name -> live ground-truth label (full snapshot).
            adjacency: area name -> its configured adjacent areas.
        """
        now = ensure_utc_datetime(now)
        state = self.state
        if self._decays:
            self._decay(now)

        transition_window = timedelta(seconds=ADJACENCY_TRANSITION_WINDOW_S)
        trajectory_window = timedelta(seconds=ADJACENCY_TRAJECTORY_WINDOW_S)
        ends: deque[tuple[str, datetime]] = deque(
            state.recent_ends, maxlen=MAX_RECENT_ENDS
        )

        # Ends first, so an area emptying in the same tick another fills
        # is a candidate "from" for it.
        for area_name, label in labels.items():
            if state.occupied.get(area_name, False) and not label:
                if ends and ends[-1][0] == area_name:
                    ends[-1] = (area_name, now)
                else:
                    ends.append((area_name, now))

        for area_name, label in labels.items():
            if not label or state.occupied.get(area_name, False):
                continue
            while ends and now - ends[0][1] > trajectory_window:
                _ = ends.popleft()
            if not ends:
                continue
            x_area, x_end = ends[-1]
            if (
                x_area == area_name
                or now - x_end > transition_window
                or area_name not in adjacency.get(x_area, set())
            ):
                continue
            hour = _hour_of_week(now)
            self._count(x_area, "", area_name, hour)
            if len(ends) >= 2:
                w_area, w_end = ends[-2]
                if x_end - w_end <= trajectory_window and x_area in adjacency.get(
                    w_area, set()
                ):
                    self._count(w_area, x_area, area_name, hour)

        state.occupied = dict(labels)
        state.recent_ends = list(ends)
