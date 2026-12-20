"""Replay a harness instance's recording as room tracker steps.

The room tracker (``custom_components/area_occupancy/data/room_tracker.py``)
steps every ``STEP_SECONDS`` on each room's channels, its door and
neighbour edges, and the sleep window. This rebuilds those steps from an
instance's recorder, together with the truth, so the integration's own
fitting and filtering code can be run and graded offline: to fit the
shipped defaults (``scripts/fit_tracker_defaults.py``) and to audit the
tracker against what the harness actually drove.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

from harness.score import TRUTH_FILE, intersect, read_truth
import numpy as np

from custom_components.area_occupancy.const import (
    DEFAULT_SLEEP_END,
    DEFAULT_SLEEP_START,
)
from custom_components.area_occupancy.data import room_tracker as rt

Span = tuple[datetime, datetime]

#: States that count as "on" for each kind of channel.
_ON_STATES = {"binary_sensor": {"on"}, "media_player": {"playing"}}

#: Recorded states that mean the entity couldn't be read, not that it was off.
_UNKNOWN_STATES = {"unavailable", "unknown"}


@dataclass(slots=True)
class RoomReplay:
    """One room of a recording, as the tracker would have seen it.

    Attributes:
        name: The area's name.
        group: Its purpose group (``rt.GROUP_*``).
        channels: Its channel entity ids.
        kinds: Each channel's kind (``rt.KIND_*``).
        steps: The steps.
        occupied: ``(T,)`` the truth, 1 while occupied.
        start: When the first step was.
    """

    name: str
    group: str
    channels: list[str]
    kinds: list[str]
    steps: rt.Steps
    occupied: np.ndarray
    start: datetime


def _kind(entity_id: str) -> str:
    """The harness's channel kind from its entity id (the labeller's call live)."""
    if entity_id.startswith("media_player."):
        return rt.KIND_MEDIA
    return rt.KIND_PIR if "_motion_" in entity_id else rt.KIND_PRESENCE


def group_of(purpose: str | None) -> str:
    """The tracker's purpose group for an area purpose."""
    if purpose == "sleeping":
        return rt.GROUP_SLEEPING
    if purpose == "passageway":
        return rt.GROUP_PASSAGEWAY
    if purpose == "bathroom":
        return rt.GROUP_BATHROOM
    return rt.GROUP_OTHER


def _areas(config_dir: Path) -> list[dict[str, Any]]:
    entries = json.loads((config_dir / ".storage/core.config_entries").read_text())
    return [
        {"name": sub["title"], **sub["data"]}
        for entry in entries["data"]["entries"]
        if entry["domain"] == "area_occupancy"
        for sub in entry.get("subentries", [])
    ]


def _series(
    recorder: Path, entity_ids: Iterable[str]
) -> dict[str, list[tuple[datetime, str]]]:
    """Each entity's recorded ``(when, state)`` changes, oldest first."""
    wanted = list(entity_ids)
    if not wanted:
        return {}
    connection = sqlite3.connect(f"file:{recorder}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            f"""
            SELECT m.entity_id, s.state, s.last_updated_ts
            FROM states s JOIN states_meta m ON s.metadata_id = m.metadata_id
            WHERE m.entity_id IN ({",".join("?" * len(wanted))})
            ORDER BY m.entity_id, s.last_updated_ts
            """,  # noqa: S608 -- placeholders only
            wanted,
        ).fetchall()
    finally:
        connection.close()
    changes: dict[str, list[tuple[datetime, str]]] = {}
    for entity_id, state, stamp in rows:
        changes.setdefault(entity_id, []).append(
            (datetime.fromtimestamp(stamp, UTC), state)
        )
    return changes


def _on_spans(
    series: list[tuple[datetime, str]], entity_id: str, now: datetime
) -> list[Span]:
    """The entity's "on" stretches (``playing`` for a media player)."""
    on_states = _ON_STATES.get(entity_id.split(".", 1)[0], {"on"})
    return [
        (at, following[0])
        for (at, state), following in zip(series, [*series[1:], (now, "")], strict=True)
        if state in on_states
    ]


def _off_spans(
    series: list[tuple[datetime, str]], entity_id: str, now: datetime
) -> list[Span]:
    """Stretches where the entity read a real off, not unavailable/unknown."""
    on_states = _ON_STATES.get(entity_id.split(".", 1)[0], {"on"})
    return [
        (at, following[0])
        for (at, state), following in zip(series, [*series[1:], (now, "")], strict=True)
        if state not in on_states and state not in _UNKNOWN_STATES
    ]


def _mark(spans: Iterable[Span], start: datetime, total: int) -> np.ndarray:
    series = np.zeros(total, dtype=np.int8)
    for a, b in spans:
        # Half-open [a, b): the first sample at or after each boundary.
        lo = max(math.ceil((a - start).total_seconds() / rt.STEP_SECONDS), 0)
        hi = min(math.ceil((b - start).total_seconds() / rt.STEP_SECONDS), total)
        if hi > lo:
            series[lo:hi] = 1
    return series


def replay(config_dir: Path) -> list[RoomReplay]:
    """Every area of an instance, over the time its truth covers."""
    recorder = config_dir / "home-assistant_v2.db"
    truth = read_truth(config_dir / TRUTH_FILE)
    start, end = truth.covered[0][0], truth.covered[-1][1]
    total = int((end - start).total_seconds() // rt.STEP_SECONDS)
    areas = _areas(config_dir)
    by_slug = {a.get("area_id"): a for a in areas}
    channels_of = {
        a["name"]: [*a.get("motion_sensors", []), *a.get("media_devices", [])]
        for a in areas
    }
    doors_of = {a["name"]: list(a.get("door_sensors", [])) for a in areas}
    now = datetime.now(UTC)
    series_of = _series(
        recorder,
        {e for ids in channels_of.values() for e in ids}
        | {e for ids in doors_of.values() for e in ids},
    )

    def on_mark(entity_id: str) -> np.ndarray:
        return _mark(
            _on_spans(series_of.get(entity_id, []), entity_id, now), start, total
        )

    def off_mark(entity_id: str) -> np.ndarray:
        return _mark(
            _off_spans(series_of.get(entity_id, []), entity_id, now), start, total
        )

    def verified_rises(on: np.ndarray, off: np.ndarray) -> np.ndarray:
        """0->1 only across a step the entity read as really off, not unknown."""
        prev_off = np.concatenate(([0], (on[:-1] == 0) & (off[:-1] == 1)))
        return (on.astype(bool) & prev_off.astype(bool)).astype(np.int8)

    activity = {
        name: np.max([on_mark(e) for e in ids], axis=0)
        if ids
        else np.zeros(total, dtype=np.int8)
        for name, ids in channels_of.items()
    }
    # A neighbour reads as really off only when every channel does.
    quiet = {
        name: (
            np.min([off_mark(e) for e in ids], axis=0)
            if ids
            else np.zeros(total, dtype=np.int8)
        )
        for name, ids in channels_of.items()
    }

    night = np.zeros(total, dtype=np.int8)
    for t in range(0, total, 6):
        night[t : t + 6] = rt.is_night(
            start + timedelta(seconds=t * rt.STEP_SECONDS),
            DEFAULT_SLEEP_START,
            DEFAULT_SLEEP_END,
        )
    covered = np.zeros(total, dtype=np.int8)
    for a, b in truth.covered:
        covered |= _mark([(a, b)], start, total)

    rooms: list[RoomReplay] = []
    for area in areas:
        name = area["name"]
        ids = channels_of[name]
        neighbours = [
            by_slug[s]["name"] for s in area.get("adjacent_areas", []) if s in by_slug
        ]
        edge = np.zeros(total, dtype=np.int8)
        access = np.zeros(total, dtype=np.int8)
        adjacent_edge = np.zeros(total, dtype=np.int8)
        neighbour = np.zeros(total, dtype=np.int8)
        for door in doors_of[name]:
            access |= verified_rises(on_mark(door), off_mark(door))
        for other in neighbours:
            adjacent_edge |= verified_rises(activity[other], quiet[other])
            neighbour |= activity[other]
        edge = access | adjacent_edge
        on = (
            np.array([on_mark(e) for e in ids], dtype=np.int8)
            if ids
            else np.zeros((0, total), dtype=np.int8)
        )
        occupied = _mark(
            intersect(truth.occupied.get(name, []), truth.covered), start, total
        )
        rooms.append(
            RoomReplay(
                name=name,
                group=group_of(area.get("purpose")),
                channels=ids,
                kinds=[_kind(e) for e in ids],
                steps=rt.Steps(
                    on=on,
                    edge=edge,
                    neighbour=neighbour,
                    night=night.copy(),
                    observed=covered.copy(),
                    access=access,
                    adjacent_edge=adjacent_edge,
                ),
                occupied=occupied,
                start=start,
            )
        )
    return rooms
