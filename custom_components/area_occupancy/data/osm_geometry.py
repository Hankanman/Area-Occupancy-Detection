"""The geometry of a building found on OpenStreetMap (#948). Pure.

Rings are corners in order, the first not repeated. In the world they are
metres ``(east, north)`` of a point; on the plan ``(x, z)``, x right and z
down the page.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import itertools
import math
from typing import Final

# WGS84, the datum of OpenStreetMap's coordinates.
_A: Final = 6378137.0
_E2: Final = 0.00669437999014

type Ring = list[tuple[float, float]]

# A wall within this many degrees of the main direction is square to it.
_SQUARE_TOLERANCE: Final = 5.0
# The share of the walls' length that has to be square for there to be one.
_SQUARE_SHARE: Final = 0.6


def _ecef(lat: float, lon: float) -> tuple[float, float, float]:
    phi, lam = math.radians(lat), math.radians(lon)
    n = _A / math.sqrt(1 - _E2 * math.sin(phi) ** 2)
    return (
        n * math.cos(phi) * math.cos(lam),
        n * math.cos(phi) * math.sin(lam),
        n * (1 - _E2) * math.sin(phi),
    )


@dataclass(frozen=True)
class Frame:
    """The flat ground touching the Earth at one point.

    A tangent plane rather than scaled degrees, so nothing special happens
    near the poles or at the 180° meridian.
    """

    lat: float
    lon: float

    def _axes(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        phi, lam = math.radians(self.lat), math.radians(self.lon)
        east = (-math.sin(lam), math.cos(lam), 0.0)
        north = (
            -math.sin(phi) * math.cos(lam),
            -math.sin(phi) * math.sin(lam),
            math.cos(phi),
        )
        return east, north

    def to_metres(self, lat: float, lon: float) -> tuple[float, float]:
        """A place as metres east and north of the frame's point."""
        origin, place = _ecef(self.lat, self.lon), _ecef(lat, lon)
        offset = [p - o for p, o in zip(place, origin, strict=True)]
        east, north = self._axes()
        return (
            sum(a * b for a, b in zip(offset, east, strict=True)),
            sum(a * b for a, b in zip(offset, north, strict=True)),
        )

    def chord(self, lat: float, lon: float) -> float:
        """The straight-line distance to a place, through the Earth if need be."""
        return math.dist(_ecef(self.lat, self.lon), _ecef(lat, lon))

    def to_degrees(self, east: float, north: float) -> tuple[float, float]:
        """The latitude and longitude this far from the frame's point."""
        axis_east, axis_north = self._axes()
        x, y, z = (
            o + east * e + north * n
            for o, e, n in zip(
                _ecef(self.lat, self.lon), axis_east, axis_north, strict=True
            )
        )
        return (
            math.degrees(math.atan2(z, math.hypot(x, y) * (1 - _E2))),
            math.degrees(math.atan2(y, x)),
        )


def turn(ring: Ring, north: float) -> Ring:
    """World corners on a plan whose north is ``north`` degrees clockwise from up."""
    cos, sin = math.cos(math.radians(north)), math.sin(math.radians(north))
    return [(e * cos + n * sin, e * sin - n * cos) for e, n in ring]


def edges(ring: Ring) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Each wall of a ring, as its two ends."""
    return list(itertools.pairwise([*ring, ring[0]]))


def square_north(ring: Ring) -> float | None:
    """The plan's ``north`` that puts the walls square to the page.

    The smallest turn that does it, so within 45° either way of north up.
    None when too little of the outline runs one way (a round building).
    """
    walls = [
        # Compass bearing folded to a quarter turn, and length.
        (math.degrees(math.atan2(e2 - e1, n2 - n1)) % 90, math.hypot(e2 - e1, n2 - n1))
        for (e1, n1), (e2, n2) in edges(ring)
    ]

    def near(direction: float) -> list[tuple[float, float]]:
        offs = (((bearing - direction + 45) % 90 - 45, size) for bearing, size in walls)
        return [(off, size) for off, size in offs if abs(off) <= _SQUARE_TOLERANCE]

    best = max((d for d, _ in walls), key=lambda d: sum(s for _, s in near(d)))
    square = near(best)
    length = sum(size for _, size in square)
    if length < _SQUARE_SHARE * sum(size for _, size in walls):
        return None
    direction = best + sum(off * size for off, size in square) / length
    # ``direction`` is a bearing; the page shows it at bearing + north.
    return round((-direction + 45) % 90 - 45, 2) % 360.0


def _to_segment(
    point: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = 0.0
    if length:
        t = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length
        t = min(1.0, max(0.0, t))
    return math.dist(point, (a[0] + t * dx, a[1] + t * dy))


def simplify(ring: Ring, tolerance: float) -> Ring:
    """The ring without corners that don't matter.

    Corners on a straight wall and tiny jogs go. Every corner of the original
    stays within ``tolerance`` of the wall that replaced it, so no wall moves
    further than that.
    """
    kept = list(range(len(ring)))
    while len(kept) > 3:
        best: tuple[float, int] | None = None
        for i, index in enumerate(kept):
            before, after = kept[i - 1], kept[(i + 1) % len(kept)]
            span = (after - before) % len(ring)
            worst = 0.0
            # Every original corner the new wall would stand for.
            for step in range(1, span):
                point = ring[(before + step) % len(ring)]
                worst = max(worst, _to_segment(point, ring[before], ring[after]))
                if worst > tolerance:
                    break
            if worst <= tolerance and (best is None or worst < best[0]):
                best = (worst, index)
        if best is None:
            break
        kept.remove(best[1])
    return [ring[i] for i in kept]


def area(ring: Ring) -> float:
    """The area enclosed, whichever way round."""
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in edges(ring))) / 2


def contains_origin(ring: Ring) -> bool:
    """Whether the point the ring is measured from is inside it (even-odd)."""
    inside = False
    for (ax, ay), (bx, by) in edges(ring):
        if (ay > 0) != (by > 0) and ax - ay * (bx - ax) / (by - ay) > 0:
            inside = not inside
    return inside


def distance_from_origin(ring: Ring) -> float:
    """How far the nearest wall is from the point the ring is measured from."""
    return min(_to_segment((0.0, 0.0), a, b) for a, b in edges(ring))


def origin_at_corner(ring: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """The top left of the ring's bounding box on the plan."""
    return min(x for x, _ in ring), min(z for _, z in ring)
