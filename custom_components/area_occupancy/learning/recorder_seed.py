"""Seeding statistics and Stores from the recorder's history (#500, #721).

A series that has never been counted (a new install, an area or sensor added
later, a purged area) starts from the history the recorder still has: its
state changes are read directly and counted as the live learners count.

Each area's occupancy sensors (motion, media, sleep) are read once and kept
as spans while an analysis needs them. The learnable sensors are read one at
a time and folded into hours at once, so memory holds one sensor's history,
not the house's.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise
import logging
import math
from typing import TYPE_CHECKING, Any, cast, final

from homeassistant.const import (
    COMPRESSED_STATE_LAST_UPDATED,
    COMPRESSED_STATE_STATE,
    STATE_OFF,
    STATE_ON,
)
from homeassistant.util import dt as dt_util
from homeassistant.util.async_ import run_callback_threadsafe

from ..const import (
    DEFAULT_LOOKBACK_DAYS,
    HA_RECORDER_DAYS,
    MAX_INTERVAL_SECONDS,
    MIN_INTERVAL_SECONDS,
    OBSERVED_GAP_TOLERANCE_SECONDS,
    RETENTION_RAW_NUMERIC_SAMPLES_DAYS,
)
from ..data.entity_type import InputType
from ..health.monitor import stuck_active_threshold
from ..time_utils import ensure_utc_datetime
from ..tracker.backfill import media_counts
from ..tracker.door_hold import clear_time
from ..tracker.readings import read_doors
from ..tracker.recorder_backfill import Room, room_media
from .ground_truth import extend_pulses
from .intervals import (
    Row,
    Span,
    coalesce_state_rows,
    entity_active_states,
    intersect_intervals,
    is_active_state,
    is_timestamp_in_prepared_intervals,
    is_valid_state,
    merge_overlapping_intervals,
    merge_with_tolerance,
    observed_coverage,
    prepare_occupied_intervals,
    resolve_active_states,
    subtract_intervals,
)
from .likelihood_statistics import BinaryHour, NumericHour, SensorHours
from .occupancy_statistics import (
    HourlyTotals,
    HourTotals,
    hour_start,
    hourly_totals,
    seconds_per_hour,
)
from .transitions import Counts, TransitionShadow

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from ..area import Area
    from ..coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)

PriorSeed = tuple[HourlyTotals, HourTotals]
SensorSeed = tuple[dict[datetime, SensorHours], SensorHours]

# History read to learn a motion sensor's clear time (#868).
CLEAR_TIME_HISTORY_DAYS = 7

# What tells occupancy; everything else is only learned from.
GROUND_TRUTH_TYPES = (InputType.MOTION, InputType.MEDIA, InputType.SLEEP)


# --- Counting spans into hours ---


def _completed(hours: HourlyTotals, now: datetime) -> PriorSeed:
    """The completed hours, and the hour in progress."""
    current_hour = hour_start(now)
    current = hours.pop(current_hour, HourTotals(0.0, 0.0))
    return {h: v for h, v in hours.items() if h < current_hour}, current


def prior_hours(
    occupied: Sequence[Span],
    observed: Sequence[Span],
    away: Sequence[Span],
    start: datetime,
    now: datetime,
) -> PriorSeed:
    """The prior's hours from an area's spans, away time left out.

    Returns:
        The completed hours, and the hour in progress.
    """
    coverage, occupied_in_coverage = observed_coverage(
        list(observed), list(occupied), start, now, away
    )
    return _completed(hourly_totals(occupied_in_coverage, coverage), now)


def zone_hours(
    member_occupied: Sequence[Sequence[Span]],
    member_observed: Sequence[Sequence[Span]],
    away: Sequence[Span],
    start: datetime,
    now: datetime,
) -> PriorSeed:
    """A zone's prior hours, as the old zone prior counted them (#557).

    The zone is occupied whenever any member room is (the union of their
    occupied spans), and watched only while every member is (the
    intersection of their observed spans), plus any occupied time; away
    time is left out of both. This is ``compute_zone_priors``' arithmetic,
    turned into hours.

    Returns:
        The completed hours, and the hour in progress.
    """
    begin = ensure_utc_datetime(start)
    end = ensure_utc_datetime(now)
    union = merge_overlapping_intervals(
        [
            (max(ensure_utc_datetime(a), begin), min(ensure_utc_datetime(b), end))
            for spans in member_occupied
            for a, b in spans
            if ensure_utc_datetime(b) > begin and ensure_utc_datetime(a) < end
        ]
    )
    shared: list[Span] = [(begin, end)]
    for spans in member_observed:
        shared = intersect_intervals(shared, merge_overlapping_intervals(list(spans)))
    coverage, occupied = observed_coverage(shared, union, begin, end, away)
    return _completed(hourly_totals(occupied, coverage), now)


def sensor_hours(
    occupied: Sequence[Span],
    binary: Iterable[tuple[str, tuple[Sequence[Span], Sequence[Span]]]],
    numeric: Iterable[tuple[str, Iterable[tuple[datetime, float]]]],
    now: datetime,
) -> SensorSeed:
    """Sensor hours from an area's history.

    Binary sensors are split by overlap with the occupied spans; a numeric
    sample goes to the class of the instant it was taken (end exclusive).
    Each sensor is consumed before the next is asked for, so ``binary`` and
    ``numeric`` can read as they go.

    Args:
        occupied: The area's occupied spans.
        binary: Entity id, and its active spans and spans with any state.
        numeric: Entity id and its samples.
        now: End of the history.

    Returns:
        The completed hours, and the hour in progress.
    """
    busy_spans = merge_with_tolerance(list(occupied), timedelta(0))
    occupied_hours = seconds_per_hour(busy_spans)
    binary_hours: dict[datetime, dict[str, BinaryHour]] = {}
    for entity_id, (active_spans, reported) in binary:
        active = merge_with_tolerance(list(active_spans), timedelta(0))
        idle_spans = subtract_intervals(active, busy_spans)
        busy = seconds_per_hour(subtract_intervals(active, idle_spans))
        idle = seconds_per_hour(idle_spans)
        seen = seconds_per_hour(merge_with_tolerance(list(reported), timedelta(0)))
        for hour in set(busy) | set(idle) | set(seen):
            binary_hours.setdefault(hour, {})[entity_id] = BinaryHour(
                busy.get(hour, 0.0), idle.get(hour, 0.0), seen.get(hour, 0.0)
            )
    starts, ends = prepare_occupied_intervals(list(occupied))
    numeric_hours: dict[datetime, dict[str, list[float]]] = {}
    for entity_id, samples in numeric:
        for at, value in samples:
            if not math.isfinite(value):
                continue
            row = numeric_hours.setdefault(hour_start(at), {}).setdefault(
                entity_id, [0.0] * 6
            )
            offset = 0 if is_timestamp_in_prepared_intervals(at, starts, ends) else 3
            row[offset] += 1
            row[offset + 1] += value
            row[offset + 2] += value * value
    hours = {
        hour: SensorHours(
            occupied=occupied_hours.get(hour, 0.0),
            binary=binary_hours.get(hour, {}),
            numeric={
                k: NumericHour(*v) for k, v in numeric_hours.get(hour, {}).items()
            },
        )
        for hour in set(occupied_hours) | set(binary_hours) | set(numeric_hours)
    }
    current_hour = hour_start(now)
    current = hours.pop(current_hour, SensorHours(0.0, {}, {}))
    return {h: v for h, v in hours.items() if h < current_hour}, current


# --- Recorded states into spans ---


def state_rows(
    states: Sequence[tuple[datetime, str]],
    end: datetime,
    active_states: frozenset[str] | set[str],
    longest_seconds: float | None = None,
) -> list[Row]:
    """One sensor's recorded states as ``(state, start, end)`` rows.

    Each state runs to the next one, the last to ``end``. Time without a
    usable state (unavailable, unknown) is left out, as is a blink of under
    ``MIN_INTERVAL_SECONDS`` in an inactive state; an active stretch counts
    for at most ``longest_seconds``.
    """
    shortest = timedelta(seconds=MIN_INTERVAL_SECONDS)
    rows: list[Row] = []
    for index, (at, state) in enumerate(states):
        until = states[index + 1][0] if index + 1 < len(states) else end
        if is_active_state(state, active_states):
            # Capped before merging: a state repeated after the cap (a
            # restart records it again) is fresh evidence.
            if longest_seconds is not None:
                until = min(until, at + timedelta(seconds=longest_seconds))
            rows.append((state, at, until))
        elif is_valid_state(state) and until - at >= shortest:
            rows.append((state, at, until))
    return coalesce_state_rows(rows, active_states, cap_seconds=longest_seconds)


def _without_stuck(
    states: Sequence[tuple[datetime, str]], limit: timedelta | None, end: datetime
) -> list[tuple[datetime, str]]:
    """A motion sensor's states, off once it has been on for ``limit``."""
    kept: list[tuple[datetime, str]] = []
    for (at, state), (until, _) in pairwise([*states, (end, "")]):
        kept.append((at, state))
        if limit is not None and state == STATE_ON and until - at > limit:
            kept.append((at + limit, STATE_OFF))
    return kept


def numeric_samples(
    states: Iterable[tuple[datetime, str]], start: datetime
) -> Iterator[tuple[datetime, float]]:
    """The usable samples from ``start`` on, one per instant."""
    previous: datetime | None = None
    for at, state in states:
        try:
            value = float(state)
        except TypeError, ValueError:
            continue
        if at < start or at == previous or not math.isfinite(value):
            continue
        previous = at
        yield at, value


def transition_counts(
    occupied: Mapping[str, Sequence[Span]],
    adjacency: dict[str, set[str]],
) -> Counts:
    """Replay the areas' occupied spans through the live transition learner."""
    changes: dict[datetime, dict[str, bool]] = {}
    for area_name, spans in occupied.items():
        for start, end in spans:
            changes.setdefault(start, {})[area_name] = True
            changes.setdefault(end, {})[area_name] = False
    # Without decay: the first counts are taken whole.
    learner = TransitionShadow(decays=False)
    labels = dict.fromkeys(occupied, False)
    for at in sorted(changes):
        labels |= changes[at]
        learner.observe(now=at, labels=labels, adjacency=adjacency)
    return learner.state.counts


# --- Reading the recorder ---


def _read_states(
    hass: HomeAssistant,
    entity_id: str,
    start: datetime,
    end: datetime,
    *,
    state_at_start: bool,
) -> list[tuple[datetime, str]]:
    """One entity's recorded states, oldest first (recorder's executor)."""
    # Lazy import: recorder history is only needed while seeding.
    from homeassistant.components.recorder.history import get_significant_states  # noqa: PLC0415

    # Not ``minimal_response``: it drops a state repeated after a restart.
    found = get_significant_states(
        hass,
        start,
        end,
        [entity_id],
        include_start_time_state=state_at_start,
        no_attributes=True,
        compressed_state_format=True,
    )
    return [
        (
            dt_util.utc_from_timestamp(row[COMPRESSED_STATE_LAST_UPDATED]),
            row[COMPRESSED_STATE_STATE],
        )
        for row in cast("list[dict[str, Any]]", found.get(entity_id, []))
    ]


async def async_clear_times(
    hass: HomeAssistant, sensors: Mapping[str, Collection[str]], now: datetime
) -> dict[str, float]:
    """Each motion sensor's clear time, from its recent history (#868).

    Args:
        hass: Home Assistant.
        sensors: entity_id -> the states that count as on.
        now: The end of the history read.

    Returns:
        The sensors with enough runs to say (see ``door_hold.clear_time``).
    """
    from homeassistant.helpers.recorder import get_instance  # noqa: PLC0415

    start = now - timedelta(days=CLEAR_TIME_HISTORY_DAYS)

    def read() -> dict[str, float]:
        found: dict[str, float] = {}
        for entity_id, active_states in sensors.items():
            rows = _read_states(hass, entity_id, start, now, state_at_start=False)
            if (seconds := clear_time(rows, active_states)) is not None:
                found[entity_id] = seconds
        return found

    return await get_instance(hass).async_add_executor_job(read)


@dataclass(frozen=True)
class AreaHistory:
    """What an area's occupancy sensors recorded, up to ``end``."""

    end: datetime
    occupied: list[Span]
    observed: list[Span]
    # Media players are learned from too, so their rows are kept.
    media: dict[str, list[Row]]


@final
class RecorderSeed:
    """Computes seeds from the recorder's history.

    One is made for the analyses that need it and dropped after each. All
    the work, reads and counting, runs in the recorder's executor. A read
    that fails keeps nothing, so the next try starts over.
    """

    def __init__(self, coordinator: AreaOccupancyCoordinator) -> None:
        """Start with nothing read."""
        self._coordinator = coordinator
        self._areas: dict[str, AreaHistory] = {}
        # Taken here, on the event loop: the executor mustn't iterate the live
        # entities, which change while it reads.
        self._active_states = entity_active_states(coordinator)

    async def _async_run[**P, T](
        self, target: Callable[P, T], *args: P.args, **kwargs: P.kwargs
    ) -> T:
        from homeassistant.helpers.recorder import get_instance  # noqa: PLC0415

        return await get_instance(self._coordinator.hass).async_add_executor_job(
            lambda: target(*args, **kwargs)
        )

    async def async_prior(self, area_name: str, now: datetime) -> PriorSeed:
        """An area's prior hours."""
        return await self._async_run(self._prior, area_name, now)

    async def async_zone(self, area_names: Sequence[str], now: datetime) -> PriorSeed:
        """A zone's prior hours, from its member areas."""
        return await self._async_run(self._zone, area_names, now)

    async def async_sensors(
        self,
        area_name: str,
        binary: Mapping[str, Sequence[str]],
        numeric: Sequence[str],
        now: datetime,
    ) -> SensorSeed:
        """The hours of an area's learnable sensors, only those named."""
        return await self._async_run(self._sensors, area_name, binary, numeric, now)

    async def async_transitions(self) -> Counts | None:
        """The area-to-area transition counts, current to now."""
        return await self._async_run(self._transitions, dt_util.utcnow())

    async def async_close(self) -> None:
        """Forget what was read."""
        self._areas = {}

    # Everything below runs in the recorder's executor.

    def _states(self, entity_id: str, end: datetime) -> list[tuple[datetime, str]]:
        """One sensor's recorded states."""
        return _read_states(
            self._coordinator.hass,
            entity_id,
            end - timedelta(days=HA_RECORDER_DAYS),
            end,
            state_at_start=True,
        )

    def _rows(
        self, entity_id: str, states: Sequence[tuple[datetime, str]], end: datetime
    ) -> tuple[list[Row], list[Row]]:
        """One sensor's rows: as recorded, and as evidence of occupancy.

        Evidence stops after ``MAX_INTERVAL_SECONDS``: a sensor on for longer
        is more likely stuck. What a sensor is learned from isn't capped, as
        it isn't live: a door can stand open for days.
        """
        active = self._active_states.get(entity_id) or {STATE_ON}
        return (
            state_rows(states, end, active),
            state_rows(states, end, active, MAX_INTERVAL_SECONDS),
        )

    def _media_counts(
        self,
        area: Area,
        states: Mapping[str, Sequence[tuple[datetime, str]]],
        now: datetime,
    ) -> dict[str, list[Span]]:
        """When each media player counted as someone there, as live (#1201).

        A motion sensor on for longer than the health check allows is stuck, so
        it reads off from then on, as it does live.
        """
        limit = stuck_active_threshold(InputType.MOTION, area.purpose.purpose)
        # It reads the device registry, so on the event loop.
        room = run_callback_threadsafe(
            self._coordinator.hass.loop, Room.of, area
        ).result()
        doors = room.ids(InputType.DOOR) if room.closed_door_hold else []
        changes = {
            # A sensor added since the others were read has nothing to say yet.
            entity_id: _without_stuck(states.get(entity_id, []), limit, now)
            for entity_id in room.ids(InputType.MOTION)
        }
        changes |= {entity_id: self._states(entity_id, now) for entity_id in doors}
        changes |= {
            entity_id: states[entity_id]
            for entity_id in room.ids(InputType.MEDIA)
            if entity_id in states
        }
        return media_counts(room_media(room, changes), now, read_doors)

    def _area(self, area_name: str, now: datetime) -> AreaHistory:
        """Read the area's occupancy sensors, once per analysis."""
        if (known := self._areas.get(area_name)) is not None:
            return known
        area = self._coordinator.areas[area_name]
        kinds = {
            entity_id: entity.type.input_type
            for entity_id, entity in list(area.entities.entities.items())
            if entity.type.input_type in GROUND_TRUTH_TYPES
        }
        _LOGGER.info(
            "Reading recorder history to seed area %s from %d occupancy sensor(s): %s",
            area_name,
            len(kinds),
            sorted(kinds),
        )
        rows: dict[str, list[Row]] = {}
        media: dict[str, list[Row]] = {}
        states = {entity_id: self._states(entity_id, now) for entity_id in kinds}
        for entity_id, kind in kinds.items():
            recorded, rows[entity_id] = self._rows(entity_id, states[entity_id], now)
            if kind is InputType.MEDIA:
                media[entity_id] = recorded
        counts = self._media_counts(area, states, now) if media else {}
        motion: dict[str, list[Span]] = {}
        present: list[Span] = []
        for entity_id, kind in kinds.items():
            occupied_states = (
                {STATE_ON}
                if kind is InputType.MOTION
                else resolve_active_states(area.config.sensor_states, kind)
            )
            # Longer than this and the health check calls the sensor stuck,
            # so the rest is no evidence of anyone.
            limit = stuck_active_threshold(kind, area.purpose.purpose)
            spans = [
                (start, end if limit is None else min(end, start + limit))
                for state, start, end in rows[entity_id]
                if state in occupied_states
            ]
            if kind is InputType.MOTION:
                motion[entity_id] = spans
            elif kind is InputType.MEDIA:
                present += intersect_intervals(
                    merge_overlapping_intervals(spans), counts.get(entity_id, [])
                )
            else:
                present += spans
        # The coordinator's call on which sensors are PIRs, so the seed and
        # live labelling apply the motion timeout alike. A stretch still
        # running has no length yet.
        lengths = {
            entity_id: [(end - at).total_seconds() for at, end in spans if end < now]
            for entity_id, spans in motion.items()
        }
        pulse_ids = run_callback_threadsafe(
            self._coordinator.hass.loop,
            self._coordinator.ground_truth.learn_activations,
            area_name,
            lengths,
        ).result()
        timeout = timedelta(seconds=area.config.sensors.motion_timeout)
        history = AreaHistory(
            end=now,
            occupied=[
                (start, min(end, now))
                for start, end in merge_overlapping_intervals(
                    present + extend_pulses(motion, pulse_ids, timeout)
                )
            ],
            # Watched while any motion sensor had a state (#574).
            observed=merge_with_tolerance(
                [
                    (start, end)
                    for entity_id in motion
                    for _state, start, end in rows[entity_id]
                ],
                timedelta(seconds=OBSERVED_GAP_TOLERANCE_SECONDS),
            ),
            media=media,
        )
        self._areas[area_name] = history
        return history

    def _prior(self, area_name: str, now: datetime) -> PriorSeed:
        area = self._area(area_name, now)
        start = hour_start(now - timedelta(days=DEFAULT_LOOKBACK_DAYS))
        away = self._coordinator.household.away_spans
        return prior_hours(area.occupied, area.observed, away, start, now)

    def _zone(self, area_names: Sequence[str], now: datetime) -> PriorSeed:
        areas = [self._area(name, now) for name in area_names]
        return zone_hours(
            [area.occupied for area in areas],
            [area.observed for area in areas],
            self._coordinator.household.away_spans,
            hour_start(now - timedelta(days=DEFAULT_LOOKBACK_DAYS)),
            now,
        )

    def _sensors(
        self,
        area_name: str,
        binary: Mapping[str, Sequence[str]],
        numeric: Sequence[str],
        now: datetime,
    ) -> SensorSeed:
        area = self._area(area_name, now)
        # The occupancy sensors may have been read a little earlier; stop
        # where they do, or the time since would count as empty.
        end = area.end

        def binary_spans() -> Iterator[tuple[str, tuple[list[Span], list[Span]]]]:
            for entity_id, active_states in binary.items():
                rows = area.media.get(entity_id)
                if rows is None:
                    rows, _ = self._rows(entity_id, self._states(entity_id, end), end)
                active = [
                    (start, end)
                    for state, start, end in rows
                    if is_active_state(state, active_states)
                ]
                yield entity_id, (active, [(start, end) for _, start, end in rows])

        def samples() -> Iterator[tuple[str, Iterator[tuple[datetime, float]]]]:
            start = end - timedelta(days=RETENTION_RAW_NUMERIC_SAMPLES_DAYS)
            for entity_id in numeric:
                states = _read_states(
                    self._coordinator.hass, entity_id, start, end, state_at_start=False
                )
                yield entity_id, numeric_samples(states, start)

        return sensor_hours(area.occupied, binary_spans(), samples(), now)

    def _transitions(self, now: datetime) -> Counts:
        adjacency = self._coordinator.transitions.adjacency_index()
        occupied = {name: self._area(name, now).occupied for name in sorted(adjacency)}
        return transition_counts(occupied, adjacency)
