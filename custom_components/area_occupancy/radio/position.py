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

from ..floor_plan.links import contains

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
# Say nothing either when the pattern between the distances fits best a spot
# more than this far outside the room, looking up to ``_BEYOND`` round it.
_BEYOND = 1.5
_OUTSIDE = 0.25
# By at least this much (log-likelihood), so near ties stay answered.
_CLEARLY = 0.005
# Easier to keep a circle than to start one, so it doesn't come and go with
# every wobble of the distances.
_NO_BETTER_SHOWN = 0.97
_OUTSIDE_SHOWN = 1.0
# The longest a circle stays on after the last answer (seconds).
HOLD = 30.0
# Testing a point against a wall costs time per corner: more are thinned out.
_MAX_CORNERS = 64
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


def _grid(
    outline: Sequence[Sequence[float]], finest: float = _FINEST
) -> list[tuple[float, float]]:
    """Evenly spaced points inside the room."""
    points = [list(p) for p in outline]
    xs, zs = [p[0] for p in points], [p[1] for p in points]
    step = max(finest, max(max(xs) - min(xs), max(zs) - min(zs)) / _CELLS)
    return [
        (x, z)
        for i in range(math.ceil((max(xs) - min(xs)) / step))
        for j in range(math.ceil((max(zs) - min(zs)) / step))
        if contains(
            points, x := min(xs) + (i + 0.5) * step, z := min(zs) + (j + 0.5) * step
        )
    ]


def _cost(
    x: float, z: float, readings: Sequence[Reading], pattern: bool = False
) -> float:
    """How badly the distances fit a device at this point (lower is better).

    Errors are ratios, so compared as logs. What all the distances share is
    taken out first (within reason): the pattern between them says where,
    more than their size does. With ``pattern``, their size is no matter at
    all: whatever they share is taken out, however much and at no cost.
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
            bias = error if pattern else min(max(error, 0.0), _MAX_BIAS)
            break
    count = len(readings)
    # Weights say which readings to believe, not how many there are.
    scale = count / sum(weights)
    return sum(
        w * scale * (_TAILS + 1) / 2 * math.log1p(((e - bias) / _SPREAD) ** 2 / _TAILS)
        for e, w in zip(errors, weights, strict=True)
    ) + (0.0 if pattern else 0.5 * (bias / _SPREAD) ** 2)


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


def _from_edge(outline: Sequence[Sequence[float]], x: float, z: float) -> float:
    """How far a point is from the nearest wall."""
    nearest = math.inf
    for (ax, az), (bx, bz) in zip(outline, [*outline[1:], outline[0]], strict=True):
        dx, dz = bx - ax, bz - az
        along = ((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz or 1.0)
        along = min(1.0, max(0.0, along))
        nearest = min(nearest, math.dist((x, z), (ax + along * dx, az + along * dz)))
    return nearest


def _how_far_out(
    outline: Sequence[Sequence[float]],
    points: Sequence[tuple[float, float]],
    readings: Sequence[Reading],
) -> float:
    """How far outside the room a clearly better spot lies; else 0.

    Judged alike inside and out on the pattern between the distances alone, so
    that all of them reading long doesn't look like being through a wall.
    """
    xs, zs = [p[0] for p in outline], [p[1] for p in outline]
    x0, x1 = min(xs) - _BEYOND, max(xs) + _BEYOND
    z0, z1 = min(zs) - _BEYOND, max(zs) + _BEYOND
    room = [list(p) for p in outline]
    box = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    # A very large room's grid is too coarse to have a point in the band.
    outside = min(
        (
            (_cost(x, z, readings, True), x, z)
            for x, z in _grid(box, 2 * _FINEST)
            if not contains(room, x, z)
        ),
        default=None,
    )
    if outside is None:
        return 0.0
    cost, x, z = outside
    inside = min(_cost(*point, readings, True) for point in points)
    return _from_edge(outline, x, z) if cost < inside - _CLEARLY else 0.0


def _simplified(
    corners: Sequence[Sequence[float]], tolerance: float
) -> list[Sequence[float]]:
    """The outline without the corners that move it less than ``tolerance``.

    Ramer-Douglas-Peucker, from the first corner and the one furthest off.
    """
    ring = [*corners, corners[0]]
    far = max(range(len(corners)), key=lambda i: math.dist(ring[0], ring[i]))
    kept = {0, far}
    spans = [(0, far), (far, len(corners))]
    while spans:
        start, end = spans.pop()
        if end - start < 2:
            continue
        (ax, az), (bx, bz) = ring[start][:2], ring[end][:2]
        length = (bx - ax) ** 2 + (bz - az) ** 2
        off, corner = 0.0, start
        for i in range(start + 1, end):
            x, z = ring[i][0], ring[i][1]
            along = ((x - ax) * (bx - ax) + (z - az) * (bz - az)) / (length or 1.0)
            along = min(max(along, 0.0), 1.0)
            gap = math.hypot(x - ax - along * (bx - ax), z - az - along * (bz - az))
            if gap > off:
                off, corner = gap, i
        if off > tolerance:
            kept.add(corner)
            spans += [(start, corner), (corner, end)]
    return [corners[i] for i in sorted(kept)]


def _thinned(outline: Sequence[Sequence[float]]) -> Sequence[Sequence[float]]:
    """The room's outline with few enough corners, and still its shape."""
    tolerance = _FINEST / 4
    while len(outline) > _MAX_CORNERS:
        fewer = _simplified(outline, tolerance)
        if len(fewer) < 3:
            break
        outline, tolerance = fewer, tolerance * 2
    return outline


def estimate(
    readings: Sequence[Reading],
    outline: Sequence[Sequence[float]],
    floor: str,
    shown: bool = False,
) -> Estimate | None:
    """Where in the room the device probably is, or None if that isn't known.

    Only receivers on the room's floor count: a floor or ceiling weakens the
    signal by an amount nothing here knows, so another floor's distance says
    little about where across the room something is. None with fewer than
    ``MIN_RECEIVERS``, when the circle would be about as big as the room, or
    when the distances point outside it. ``shown`` is for a device that has a
    circle now, which is let go less readily.
    """
    outline = _thinned(outline)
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
    widest = _within(points, anywhere, _mean(points, anywhere))
    if radius >= (_NO_BETTER_SHOWN if shown else _NO_BETTER) * widest:
        return None
    if _how_far_out(outline, points, usable) > (_OUTSIDE_SHOWN if shown else _OUTSIDE):
        return None
    return Estimate(*centre, radius)
