"""Roughly where in a room a phone or tag is, from receiver distances (#1077).

Pure maths, for display only: nothing here affects occupancy. The room is
Bermuda's, and the answer never leaves it. Positions and distances are in
metres, as the floor plan holds them; ``x`` and ``z`` are its two ground
axes. ``scripts/simulate_plan_position.py`` measures the error.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from .plan_links import contains

MIN_RECEIVERS = 3
# Heights the plan doesn't hold: a phone in a pocket or on a table, and a
# receiver in a socket or on a wall, differ by about this.
HEIGHT_DIFFERENCE = 1.0
# How wrong a distance is, as a natural log. About 10 dB at Bermuda's default
# attenuation of 3: wider than fading alone, chosen in simulation so that the
# truth is inside the circle about as often as ``CONFIDENCE`` says.
_SPREAD = 0.8
# How much too long every distance may be together (body, calibration).
_MAX_BIAS = 1.0
# Student-t degrees of freedom: a wall or a body puts some far out.
_TAILS = 2.0
# A reading this far off counts half: far ones are the least trustworthy.
_NEAR = 4.0
# The share of the probability inside the circle.
CONFIDENCE = 0.68
# At this share of the circle "anywhere in the room" needs, say nothing.
_NO_BETTER = 0.85
# Grid cells along the room's longer side, and the finest worth trying.
_CELLS = 30
_FINEST = 0.2


@dataclass(frozen=True, slots=True)
class Reading:
    """One placed receiver and the distance Bermuda gives to it."""

    x: float
    z: float
    floor: str
    distance: float


@dataclass(frozen=True, slots=True)
class Estimate:
    """A circle the device is probably in."""

    x: float
    z: float
    radius: float
    """``CONFIDENCE`` of the probability is this close to the centre."""


def _grid(outline: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    """Evenly spaced points inside the room."""
    points = [list(p) for p in outline]
    xs, zs = [p[0] for p in points], [p[1] for p in points]
    step = max(_FINEST, max(max(xs) - min(xs), max(zs) - min(zs)) / _CELLS)
    return [
        (x, z)
        for i in range(math.ceil((max(xs) - min(xs)) / step))
        for j in range(math.ceil((max(zs) - min(zs)) / step))
        if contains(
            points, x := min(xs) + (i + 0.5) * step, z := min(zs) + (j + 0.5) * step
        )
    ]


def _cost(x: float, z: float, readings: Sequence[Reading]) -> float:
    """How badly the distances fit a device at this point (lower is better).

    Errors are ratios, so compared as logs. What all the distances share is
    taken out first (within reason): the pattern between them says where,
    more than their size does.
    """
    errors = [
        math.log(r.distance) - math.log(math.hypot(x - r.x, z - r.z, HEIGHT_DIFFERENCE))
        for r in readings
    ]
    weights = [1 / (1 + (r.distance / _NEAR) ** 2) for r in readings]
    ranked = sorted(zip(errors, weights, strict=True))
    half, seen, bias = sum(weights) / 2, 0.0, 0.0
    for error, weight in ranked:
        seen += weight
        if seen >= half:
            bias = min(max(error, 0.0), _MAX_BIAS)
            break
    count = len(readings)
    # Weights say which readings to believe, not how many there are.
    scale = count / sum(weights)
    return (
        sum(
            w
            * scale
            * (_TAILS + 1)
            / 2
            * math.log1p(((e - bias) / _SPREAD) ** 2 / _TAILS)
            for e, w in zip(errors, weights, strict=True)
        )
        + 0.5 * (bias / _SPREAD) ** 2
    )


def _within(
    points: Sequence[tuple[float, float]],
    chances: Sequence[float],
    centre: tuple[float, float],
) -> float:
    """The radius round ``centre`` holding ``CONFIDENCE`` of the chances."""
    total, seen = sum(chances), 0.0
    for distance, chance in sorted(
        (math.dist(p, centre), c) for p, c in zip(points, chances, strict=True)
    ):
        seen += chance
        if seen >= CONFIDENCE * total:
            return distance
    return 0.0


def _mean(
    points: Sequence[tuple[float, float]], chances: Sequence[float]
) -> tuple[float, float]:
    """The weighted middle, moved into the room if it falls outside it."""
    total = sum(chances)
    mean = (
        sum(p[0] * c for p, c in zip(points, chances, strict=True)) / total,
        sum(p[1] * c for p, c in zip(points, chances, strict=True)) / total,
    )
    return min(points, key=lambda p: math.dist(p, mean))


def estimate(
    readings: Sequence[Reading],
    outline: Sequence[Sequence[float]],
    floor: str,
) -> Estimate | None:
    """Where in the room the device probably is, or None if that isn't known.

    Only receivers on the room's floor count: a floor or ceiling weakens the
    signal by an amount nothing here knows, so another floor's distance says
    little about where across the room something is. None with fewer than
    ``MIN_RECEIVERS``, or when the circle would be about as big as the room.
    """
    usable = [
        r
        for r in readings
        if r.floor == floor and math.isfinite(r.distance) and r.distance > 0
    ]
    if len({(r.x, r.z) for r in usable}) < MIN_RECEIVERS:
        return None
    if not (points := _grid(outline)):
        return None
    costs = [_cost(x, z, usable) for x, z in points]
    best = min(costs)
    chances = [math.exp(best - c) for c in costs]
    centre = _mean(points, chances)
    radius = _within(points, chances, centre)
    anywhere = [1.0] * len(points)
    if radius >= _NO_BETTER * _within(points, anywhere, _mean(points, anywhere)):
        return None
    return Estimate(*centre, radius)
