"""House-wide context: how the rest of the house shifts a room's prior (#690).

Whether a room is occupied depends on the rest of the house: whether
anyone is home, how many other rooms are occupied, and how long ago a
neighbouring room was. Each area counts its observed and occupied time in
every context cell, and the live probability adjusts the area's prior by
what its current cell has shown.

**Cells** (``home|others|neighbour``, 3 × 4 × 4 = 48 per area):

* *home*: ``home`` (someone home by the phones, or people moving about),
  ``away`` (the house reads away, :mod:`.away`) or ``unknown`` (nobody
  tracked);
* *others*: other areas occupied now, 0, 1, 2 or 3+;
* *neighbour*: time since an adjacent area was last occupied, in
  ``NEIGHBOUR_BINS`` (under 1 minute, 1 to 3, 3 to 10, over 10 or never).
  Bins rather than one fixed window: the factor learns which spans matter
  for each room, and the cells mean the same thing for ever, so counts
  gathered months apart stay comparable.

**The factor**: the logit of the cell's occupied share, shrunk towards the
area's overall share by ``CONTEXT_PSEUDO_SECONDS`` of pseudo-time, less the
logit of that overall share. A cell the area has rarely been in adds next
to nothing; one it has spent days in adds what those days showed. Bounded
by ``CONTEXT_MAX_LOGIT``, and zero until the area has
``CONTEXT_MIN_OBSERVED_SECONDS`` of counted time, so a new install reads as
it did before. It replaces the hand-tuned adjacency boost and decay
modifier (#454): the neighbour bins learn that effect from the room's own
history instead.

Context comes from the ground-truth labels of the other areas, not their
decisions, and the factor reads the previous tick's cell, so nothing a room
decides this tick can feed back into its own context.

**House-wide hourly series** in long-term statistics: seconds counted,
room-seconds occupied, seconds someone was home and seconds presence was
known. Four rows an hour for the whole house; the recorder never purges
them. Hour of the week needs no counts here: the prior's hourly series
already hold it per area.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
import logging
import math
from typing import TYPE_CHECKING, Any, Final, cast

from homeassistant.helpers.storage import Store

from ..const import (
    CONTEXT_MAX_LOGIT,
    CONTEXT_MIN_OBSERVED_SECONDS,
    CONTEXT_PSEUDO_SECONDS,
    DOMAIN,
    MAX_TICK_GAP_SECONDS,
)
from ..time_utils import ensure_utc_datetime
from ..utils import clamp_probability, logit
from . import statistics_store
from .occupancy_statistics import HOUR, hour_start
from .prior_statistics import recorder_ready
from .statistics_store import Series

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .away import Home

_LOGGER = logging.getLogger(__name__)

STORE_VERSION: Final = 1
STORE_KEY_PREFIX: Final = f"{DOMAIN}.house_context"

# Upper edges, in seconds, of the time-since-neighbour bins; the last bin
# is everything longer (or a neighbour never seen occupied).
NEIGHBOUR_BINS: Final[tuple[float, ...]] = (60.0, 180.0, 600.0)
NEIGHBOUR_BIN_LABELS: Final[tuple[str, ...]] = ("<1m", "1-3m", "3-10m", ">10m")
# Other areas occupied, as buckets: 0, 1, 2 or 3+.
MAX_OTHERS_BUCKET: Final = 3
# Observed time a cell needs before diagnostics report its share.
MIN_CELL_SECONDS: Final = 3600.0
# Completed house hours held while the statistics aren't ready, as for the
# prior (``prior_statistics.MAX_PENDING_HOURS``).
MAX_PENDING_HOURS: Final = 48

HOME_STATES: Final[tuple[Home, ...]] = ("home", "away", "unknown")
_HOME_BY_NAME: Final[dict[str, Home]] = {state: state for state in HOME_STATES}

# The house-wide series' kinds, and what each counts per hour.
COUNTED: Final = "context_counted_time"
ROOMS_OCCUPIED: Final = "rooms_occupied_time"
ANYONE_HOME: Final = "anyone_home_time"
PRESENCE_KNOWN: Final = "presence_known_time"
HOUSE_KINDS: Final = (COUNTED, ROOMS_OCCUPIED, ANYONE_HOME, PRESENCE_KNOWN)
_HOUSE_NAMES: Final = {
    COUNTED: "house context counted time",
    ROOMS_OCCUPIED: "rooms occupied time",
    ANYONE_HOME: "anyone home time",
    PRESENCE_KNOWN: "presence known time",
}
# The statistics key the house series sit under: fixed, so writing,
# reading back and removal always agree, whatever areas come and go. A
# clash needs an area whose id plus one of its own kinds spells one of
# these ids exactly (an area with the id ``zone_house_rooms``), which no
# Home Assistant area name produces in practice.
HOUSE_STATISTICS_KEY: Final = "zone_house"


def neighbour_bin(seconds: float | None) -> int:
    """The time-since-neighbour bin for a gap (``None``: never seen)."""
    if seconds is None:
        return len(NEIGHBOUR_BINS)
    for index, edge in enumerate(NEIGHBOUR_BINS):
        if seconds < edge:
            return index
    return len(NEIGHBOUR_BINS)


def cell_key(home: Home, others: int, neighbour: int) -> str:
    """The counts' key for one context cell."""
    others = min(max(others, 0), MAX_OTHERS_BUCKET)
    neighbour = min(max(neighbour, 0), len(NEIGHBOUR_BINS))
    return f"{home}|{others}|{neighbour}"


def parse_cell(key: str) -> tuple[Home, int, int] | None:
    """A cell key's parts, or ``None`` if it isn't one."""
    parts = key.split("|")
    if len(parts) != 3:
        return None
    home = _HOME_BY_NAME.get(parts[0])
    if home is None:
        return None
    try:
        others, neighbour = int(parts[1]), int(parts[2])
    except ValueError:
        return None
    if not 0 <= others <= MAX_OTHERS_BUCKET or not 0 <= neighbour <= len(
        NEIGHBOUR_BINS
    ):
        return None
    return home, others, neighbour


def _seconds(raw: object) -> float:
    """A stored seconds value, or 0 if it isn't a finite non-negative number."""
    if not isinstance(raw, int | float) or isinstance(raw, bool):
        return 0.0
    try:
        value = float(raw)
    except OverflowError:  # an integer too large for a float
        return 0.0
    return value if math.isfinite(value) and value >= 0 else 0.0


def _when(raw: object) -> datetime | None:
    """A stored ISO time, or ``None``."""
    if not isinstance(raw, str):
        return None
    try:
        return ensure_utc_datetime(datetime.fromisoformat(raw))
    except ValueError:
        return None


@dataclass
class ContextCounts:
    """One area's observed and occupied seconds per context cell.

    Each tick credits the time since the previous tick to the previous
    tick's cell and label; gaps longer than ``MAX_TICK_GAP_SECONDS`` (a
    restart, a stall) credit nothing, as in the other per-tick learners.
    """

    # cell key -> [occupied seconds, observed seconds]
    cells: dict[str, list[float]] = field(default_factory=dict)
    last_tick: datetime | None = None
    last_cell: str | None = None
    last_occupied: bool = False
    last_observed: bool = False

    def observe(
        self, now: datetime, cell: str, *, occupied: bool, observed: bool
    ) -> None:
        """Record one tick.

        Args:
            now: The tick time.
            cell: This tick's context cell (:func:`cell_key`).
            occupied: The area's live ground-truth label.
            observed: Whether the area is observed (occupied, or a motion
                sensor reporting), as the prior counts it.
        """
        now = ensure_utc_datetime(now)
        last = self.last_tick
        if last is not None and now < last:
            # Older than what's held (the clock stepped back): keep the
            # newest sample's cell and label with its own timestamp.
            return
        if last is not None and self.last_cell is not None:
            gap = (now - last).total_seconds()
            if 0 < gap <= MAX_TICK_GAP_SECONDS and (
                self.last_observed or self.last_occupied
            ):
                row = self.cells.setdefault(self.last_cell, [0.0, 0.0])
                row[1] += gap
                if self.last_occupied:
                    row[0] += gap
        self.last_tick = now
        self.last_cell = cell
        self.last_occupied = occupied
        self.last_observed = observed

    def totals(self) -> tuple[float, float]:
        """Occupied and observed seconds over every cell."""
        occupied = sum(row[0] for row in self.cells.values())
        observed = sum(row[1] for row in self.cells.values())
        return occupied, observed

    def factor(self, cell: str | None) -> float:
        """The logit offset the cell's history gives the area's prior.

        ``logit((o_c + S·p̄) / (n_c + S)) − logit(p̄)``, where ``o_c`` and
        ``n_c`` are the cell's occupied and observed seconds, ``p̄`` the
        area's overall share and ``S`` = ``CONTEXT_PSEUDO_SECONDS``. Zero
        for an unknown cell or before ``CONTEXT_MIN_OBSERVED_SECONDS`` of
        counted time; bounded by ``CONTEXT_MAX_LOGIT``.
        """
        if cell is None:
            return 0.0
        occupied, observed = self.totals()
        if observed < CONTEXT_MIN_OBSERVED_SECONDS:
            return 0.0
        overall = clamp_probability(occupied / observed)
        cell_occupied, cell_observed = self.cells.get(cell, (0.0, 0.0))
        shrunk = clamp_probability(
            (cell_occupied + CONTEXT_PSEUDO_SECONDS * overall)
            / (cell_observed + CONTEXT_PSEUDO_SECONDS)
        )
        offset = logit(shrunk) - logit(overall)
        return max(-CONTEXT_MAX_LOGIT, min(CONTEXT_MAX_LOGIT, offset))

    def snapshot(self) -> dict[str, Any]:
        """The diagnostics block: hours, share and factor per cell and factor."""
        cells: dict[str, Any] = {}
        marginals: dict[str, dict[str, list[float]]] = {
            "home": {},
            "others_occupied": {},
            "neighbour_since": {},
        }
        for key in sorted(self.cells):
            parsed = parse_cell(key)
            if parsed is None:
                continue
            occupied, observed = self.cells[key]
            cells[key] = {
                **_rate(occupied, observed),
                "factor": round(self.factor(key), 3),
            }
            home, others, neighbour = parsed
            for name, value in (
                ("home", home),
                (
                    "others_occupied",
                    f"{others}+" if others == MAX_OTHERS_BUCKET else str(others),
                ),
                ("neighbour_since", NEIGHBOUR_BIN_LABELS[neighbour]),
            ):
                row = marginals[name].setdefault(value, [0.0, 0.0])
                row[0] += occupied
                row[1] += observed
        return {
            "current_cell": self.last_cell,
            "current_factor": round(self.factor(self.last_cell), 3),
            "cells": cells,
            "by_factor": {
                name: {value: _rate(*row) for value, row in sorted(rows.items())}
                for name, rows in marginals.items()
            },
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "cells": {key: list(row) for key, row in self.cells.items()},
            "last_tick": self.last_tick.isoformat() if self.last_tick else None,
            "last_cell": self.last_cell,
            "last_occupied": self.last_occupied,
            "last_observed": self.last_observed,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContextCounts:
        """Restore from storage, dropping anything malformed."""
        cells: dict[str, list[float]] = {}
        raw_cells = data.get("cells")
        if isinstance(raw_cells, dict):
            for key, row in cast(dict[object, object], raw_cells).items():
                if (
                    isinstance(key, str)
                    and parse_cell(key) is not None
                    and isinstance(row, list)
                    and len(cast(list[object], row)) == 2
                ):
                    occupied, observed = (_seconds(v) for v in cast(list[object], row))
                    cells[key] = [min(occupied, observed), observed]
        last_cell = data.get("last_cell")
        return cls(
            cells=cells,
            last_tick=_when(data.get("last_tick")),
            last_cell=(
                last_cell
                if isinstance(last_cell, str) and parse_cell(last_cell) is not None
                else None
            ),
            last_occupied=data.get("last_occupied") is True,
            last_observed=data.get("last_observed") is True,
        )


def _rate(occupied: float, observed: float) -> dict[str, Any]:
    """Hours observed and, once there are enough, the share occupied."""
    return {
        "observed_hours": round(observed / 3600, 2),
        "occupied_hours": round(occupied / 3600, 2),
        "p_occupied": (
            round(occupied / observed, 4) if observed >= MIN_CELL_SECONDS else None
        ),
    }


@dataclass
class HouseHours:
    """The house-wide totals for the hour in progress.

    Each tick credits the time since the previous one at the previous
    tick's rates (seconds per second: 1 for counted time, the number of
    rooms occupied for room-seconds), split at hour boundaries. A gap
    longer than ``MAX_TICK_GAP_SECONDS`` credits nothing.
    """

    hour: datetime | None = None
    totals: dict[str, float] = field(default_factory=dict)
    last_tick: datetime | None = None
    last_rates: dict[str, float] = field(default_factory=dict)

    def observe(
        self, now: datetime, rates: Mapping[str, float]
    ) -> dict[datetime, dict[str, float]]:
        """Record one tick; returns any hours it completed, by start."""
        now = ensure_utc_datetime(now)
        completed: dict[datetime, dict[str, float]] = {}
        last = self.last_tick
        if last is not None and now < last:
            # The clock stepped back: keep the newest sample's rates.
            return completed
        if last is not None and (now - last).total_seconds() <= MAX_TICK_GAP_SECONDS:
            current = last
            while current < now:
                bucket = hour_start(current)
                step_end = min(now, bucket + HOUR)
                self._roll(bucket, completed)
                seconds = (step_end - current).total_seconds()
                for kind, rate in self.last_rates.items():
                    self.totals[kind] = self.totals.get(kind, 0.0) + rate * seconds
                current = step_end
        self._roll(hour_start(now), completed)
        self.last_tick = now
        self.last_rates = {kind: float(rates.get(kind, 0.0)) for kind in HOUSE_KINDS}
        return completed

    def _roll(
        self, bucket: datetime, completed: dict[datetime, dict[str, float]]
    ) -> None:
        if self.hour is None:
            self.hour = bucket
            return
        if bucket <= self.hour:
            return
        if self.totals.get(COUNTED, 0.0) > 0:
            completed[self.hour] = dict(self.totals)
        self.hour = bucket
        self.totals = {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the HA storage helper (JSON-safe)."""
        return {
            "hour": self.hour.isoformat() if self.hour else None,
            "totals": dict(self.totals),
            "last_tick": self.last_tick.isoformat() if self.last_tick else None,
            "last_rates": dict(self.last_rates),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HouseHours:
        """Restore from storage, dropping anything malformed."""

        def channels(raw: object) -> dict[str, float]:
            if not isinstance(raw, dict):
                return {}
            values = cast(dict[object, object], raw)
            return {kind: _seconds(values.get(kind)) for kind in HOUSE_KINDS}

        return cls(
            hour=_when(data.get("hour")),
            totals=channels(data.get("totals")),
            last_tick=_when(data.get("last_tick")),
            last_rates=channels(data.get("last_rates")),
        )


def house_series(stat_key: str) -> dict[str, Series]:
    """The house-wide series, by kind, under ``stat_key`` (``zone_house``)."""
    return {
        kind: Series(statistics_store.object_id(stat_key, kind), _HOUSE_NAMES[kind])
        for kind in HOUSE_KINDS
    }


def house_statistic_ids(stat_key: str) -> list[str]:
    """The house-wide series' statistic ids."""
    return [spec.statistic_id for spec in house_series(stat_key).values()]


class HouseContext:
    """The house-wide context for one config entry: counts, series, Store."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        """Set up the Store; nothing is read until :meth:`async_load`."""
        self.hass: HomeAssistant = hass
        self._store: Store[dict[str, Any]] = Store(
            hass, STORE_VERSION, f"{STORE_KEY_PREFIX}.{entry_id}"
        )
        self._counts: dict[str, ContextCounts] = {}
        # When each area's live label was last true, for the neighbour bins.
        # Saved, and restored only while still inside the longest bin, so a
        # quick restart doesn't forget a neighbour that was just occupied.
        self._last_occupied: dict[str, datetime] = {}
        self.hours: HouseHours = HouseHours()
        self.last_context: dict[str, Any] = {}
        # Running sums and the last hour written, read back from the
        # recorder; ``None`` until then.
        self._sums: dict[str, float] | None = None
        self._last_written: datetime | None = None
        self._pending: dict[datetime, dict[str, float]] = {}

    @property
    def statistics_ready(self) -> bool:
        """Whether completed hours go straight to the recorder."""
        return self._sums is not None

    def counts_for(self, area_name: str) -> ContextCounts | None:
        """An area's context counts, if any were recorded."""
        return self._counts.get(area_name)

    def factor_for(self, area_name: str) -> float:
        """The logit offset an area's current context gives its prior."""
        counts = self._counts.get(area_name)
        return counts.factor(counts.last_cell) if counts is not None else 0.0

    async def async_load(
        self, area_keys: Mapping[str, str], now: datetime | None = None
    ) -> None:
        """Restore known areas' counts, recent occupancy and pending hours.

        Args:
            area_keys: Each configured area's name to its stable statistics
                key (its area id), which the Store is keyed by: a rename
                keeps its counts, and a reused name doesn't inherit another
                area's.
            now: The time of the load (defaults to now).
        """
        now = ensure_utc_datetime(now or datetime.now(UTC))
        stored = await self._store.async_load() or {}
        name_by_key = {key: name for name, key in area_keys.items()}
        areas = stored.get("areas")
        if isinstance(areas, dict):
            for key, data in cast(dict[object, object], areas).items():
                name = name_by_key.get(key) if isinstance(key, str) else None
                if name is None or not isinstance(data, dict):
                    continue
                payload = cast(dict[str, Any], data)
                counts = ContextCounts.from_dict(payload)
                # A cell from before a long gap isn't this tick's context:
                # the first probability after it would use stale context.
                if counts.last_tick is None or (
                    (now - counts.last_tick).total_seconds() > MAX_TICK_GAP_SECONDS
                ):
                    counts.last_cell = None
                # The time since the last tick was downtime, not observed:
                # the first tick after the load credits nothing (#891).
                counts.last_tick = None
                self._counts[name] = counts
                seen = _when(payload.get("last_occupied"))
                if (
                    seen is not None
                    and 0 <= (now - seen).total_seconds() < (NEIGHBOUR_BINS[-1])
                ):
                    self._last_occupied[name] = seen
        hours = stored.get("hours")
        if isinstance(hours, dict):
            self.hours = HouseHours.from_dict(cast(dict[str, Any], hours))
            self.hours.last_tick = None  # downtime credits nothing (#891)
        pending = stored.get("pending")
        if isinstance(pending, dict):
            for raw_hour, raw_totals in cast(dict[object, object], pending).items():
                hour = _when(raw_hour)
                if hour is not None and isinstance(raw_totals, dict):
                    totals = cast(dict[object, object], raw_totals)
                    self._pending[hour] = {
                        kind: _seconds(totals.get(kind)) for kind in HOUSE_KINDS
                    }
            for hour in sorted(self._pending)[:-MAX_PENDING_HOURS]:
                del self._pending[hour]

    async def async_save(self, area_keys: Mapping[str, str]) -> None:
        """Save counts, recent occupancy, the hour in progress and held hours.

        Args:
            area_keys: Each configured area's name to its statistics key.
        """
        areas: dict[str, Any] = {}
        for name, counts in self._counts.items():
            key = area_keys.get(name)
            if key is None:
                continue
            seen = self._last_occupied.get(name)
            areas[key] = {
                **counts.to_dict(),
                "last_occupied": seen.isoformat() if seen else None,
            }
        await self._store.async_save(
            {
                "areas": areas,
                "hours": self.hours.to_dict(),
                # Completed hours the recorder hasn't taken yet; written
                # after a restart, skipping any already there.
                "pending": {
                    hour.isoformat(): dict(totals)
                    for hour, totals in self._pending.items()
                },
            }
        )

    def observe(
        self,
        now: datetime,
        *,
        labels: Mapping[str, bool],
        observed: Mapping[str, bool],
        adjacency: Mapping[str, Collection[str]],
        home: Home,
        stat_key: str,
    ) -> None:
        """Record one tick for every area and the house.

        Args:
            now: The tick time.
            labels: Each area's live ground-truth label.
            observed: Whether each area is observed (as the prior counts).
            adjacency: Each area's neighbours.
            home: The house's state: ``home`` (someone home, or people
                moving about), ``away`` (it reads away) or ``unknown``.
            stat_key: The house series' statistics key.
        """
        now = ensure_utc_datetime(now)
        for name, label in labels.items():
            if label:
                self._last_occupied[name] = now
        occupied_total = sum(1 for label in labels.values() if label)
        cells: dict[str, str] = {}
        for name, label in labels.items():
            others = occupied_total - (1 if label else 0)
            since = [
                (now - seen).total_seconds()
                for other in adjacency.get(name, ())
                if other != name and (seen := self._last_occupied.get(other))
            ]
            # A neighbour occupied now is "under a minute" ago.
            cells[name] = cell_key(
                home, others, neighbour_bin(min(since) if since else None)
            )
            self._counts.setdefault(name, ContextCounts()).observe(
                now,
                cells[name],
                occupied=label,
                observed=label or observed.get(name, False),
            )
        self.last_context = {
            "home": home,
            "rooms_occupied": occupied_total,
            "cells": cells,
        }
        done = self.hours.observe(
            now,
            {
                COUNTED: 1.0,
                ROOMS_OCCUPIED: float(occupied_total),
                ANYONE_HOME: 1.0 if home == "home" else 0.0,
                PRESENCE_KNOWN: 0.0 if home == "unknown" else 1.0,
            },
        )
        if not done:
            return
        if self.statistics_ready and recorder_ready(self.hass):
            # Hours held while the recorder was away go first, in the same
            # batch: written after a newer hour, the watermark would already
            # be past them and they'd be skipped.
            batch = {**self._pending, **done}
            self._pending = {}
            self._write(stat_key, batch)
            return
        self._pending.update(done)
        for hour in sorted(self._pending)[:-MAX_PENDING_HOURS]:
            del self._pending[hour]

    def _write(self, stat_key: str, hours: Mapping[datetime, dict[str, float]]) -> None:
        last = self._last_written
        new = {h: v for h, v in hours.items() if last is None or h > last}
        if not new:
            return
        self._sums = statistics_store.write_series(
            self.hass, house_series(stat_key), new, self._sums or {}, skip_zero=True
        )
        self._last_written = max(new)

    async def async_prepare(self, stat_key: str) -> None:
        """Read the running sums back from the recorder, then flush held hours.

        There's no history to seed: collection starts with this release.
        """
        if not recorder_ready(self.hass):
            return
        if self._sums is None:
            (
                self._last_written,
                self._sums,
            ) = await statistics_store.async_last_series(
                self.hass, house_series(stat_key)
            )
        if self._pending:
            self._write(stat_key, self._pending)
            self._pending = {}

    def forget_area(self, area_name: str) -> None:
        """Drop a removed area's counts."""
        _ = self._counts.pop(area_name, None)
        _ = self._last_occupied.pop(area_name, None)

    def snapshot(self) -> dict[str, Any]:
        """The house-wide diagnostics block."""
        return {
            "current": dict(self.last_context),
            "statistics_ready": self.statistics_ready,
            "last_hour_written": (
                self._last_written.isoformat() if self._last_written else None
            ),
            "pending_hours": len(self._pending),
        }
