"""How far a Bermuda setup has got, step by step (#1109).

Pure: it judges only what it is given, so the page doesn't have to. Nothing
says the walk test was done, so it is only ever ``open`` or ``blocked``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from ...radio.position import MIN_RECEIVERS

StepStatus = Literal["done", "todo", "blocked", "open"]


def _status(done: bool, blocked: bool) -> StepStatus:
    if blocked:
        return "blocked"
    return "done" if done else "todo"


def bermuda_steps(
    *,
    bermuda: str,
    receivers: Sequence[Mapping[str, Any]],
    devices: Sequence[Mapping[str, Any]],
    plan: str,
    distances: Sequence[Mapping[str, Any]],
    positions_possible: bool,
) -> dict[str, StepStatus]:
    """Each step's status, from the rows the command sends.

    ``blocked`` means something an earlier step gives is missing.

    Args:
        bermuda: Bermuda's state; only ``ready`` counts.
        receivers: Rows with ``area_id``, ``known_from``, ``on_plan``,
            ``floor_id`` and ``problem``.
        devices: Rows with ``status`` and ``ticked``.
        plan: The plan's source, ``none`` without a room to place in.
        distances: A row per ticked device: sensors ``found`` and those ``off``.
        positions_possible: Whether any floor has enough receivers placed.
    """
    ready = bermuda == "ready"
    tracked = [d for d in devices if d["status"] != "missing"]
    carried = any(d["ticked"] for d in tracked)
    # A walk reads the device's "Area" sensor, so that has to be on.
    walkable = any(d["ticked"] and d["status"] != "sensor_off" for d in tracked)
    named = any(r["area_id"] for r in receivers)
    # Positions use Bermuda's receivers alone, not every scanner listening.
    placed = Counter(
        r["floor_id"]
        for r in receivers
        if r["on_plan"] and "bermuda" in r["known_from"]
    )
    return {
        "bermuda": _status(ready, False),
        # Proxies can be set up before Bermuda is.
        "receivers": _status(
            bool(receivers) and all(r["area_id"] for r in receivers), False
        ),
        # Bermuda finds nothing to choose from without a receiver.
        "devices": _status(bool(tracked), not ready or not (tracked or receivers)),
        "people": _status(carried, not (ready and tracked)),
        # One floor with enough for a position is enough: a spare left unplaced
        # doesn't hold it up. A receiver with no area is the receivers step's
        # to fix.
        "placement": _status(
            max(placed.values(), default=0) >= MIN_RECEIVERS
            and not any(r["area_id"] and r["problem"] for r in receivers),
            not receivers or plan == "none",
        ),
        "distances": _status(
            all(d["found"] >= MIN_RECEIVERS and not d["off"] for d in distances),
            not (ready and carried and positions_possible),
        ),
        "walk": "open" if ready and walkable and named else "blocked",
    }
