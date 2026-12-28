"""Plain plan geometry, shared by the floor plan and the radio maths.

Points are ``[x, z]`` in metres, ``x`` right and ``z`` down the plan.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Final

type Points = Sequence[Sequence[float]]

# Further than 1 km from the origin is no part of a home.
MAX_COORD: Final = 1000.0


def contains(points: Points, x: float, z: float) -> bool:
    """Whether the point is inside the outline (even-odd)."""
    inside = False
    j = len(points) - 1
    for i, (xi, zi) in enumerate(points):
        xj, zj = points[j]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            inside = not inside
        j = i
    return inside


def finite(value: object) -> float | None:
    """A finite number, or None: never a bool, nor an int past float's range."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def signed_area(points: Sequence[Sequence[float]]) -> float:
    """Positive when the outline runs clockwise on the plan (z down)."""
    return (
        sum(
            x1 * z2 - x2 * z1
            for (x1, z1), (x2, z2) in zip(
                points, (*points[1:], *points[:1]), strict=True
            )
        )
        / 2
    )


def segment_distance(
    point: Sequence[float], a: Sequence[float], b: Sequence[float]
) -> float:
    """How far a point is from the segment from ``a`` to ``b``."""
    ax, az = a[0], a[1]
    dx, dz = b[0] - ax, b[1] - az
    length = dx * dx + dz * dz
    t = ((point[0] - ax) * dx + (point[1] - az) * dz) / length if length else 0.0
    t = min(1.0, max(0.0, t))
    return math.dist((point[0], point[1]), (ax + t * dx, az + t * dz))


@dataclass(frozen=True)
class Wall:
    """One wall of a room: its start, length, direction and inward normal."""

    start: tuple[float, float]
    length: float
    along: tuple[float, float]
    inward: tuple[float, float]

    def project(self, x: float, z: float) -> float:
        """How far along the wall's line the point is, from its start."""
        dx, dz = x - self.start[0], z - self.start[1]
        return dx * self.along[0] + dz * self.along[1]

    def depth(self, x: float, z: float) -> float:
        """How far the point is from the wall's line, into the room."""
        dx, dz = x - self.start[0], z - self.start[1]
        return dx * self.inward[0] + dz * self.inward[1]

    def at(self, offset: float) -> tuple[float, float]:
        """The point this far along the wall."""
        return (
            self.start[0] + self.along[0] * offset,
            self.start[1] + self.along[1] * offset,
        )

    def clamp(self, offset: float, width: float) -> float:
        """The offset nearest this one that keeps the whole width on the wall."""
        half = min(width, self.length) / 2
        return min(self.length - half, max(half, offset))

    def fit(self, offset: float, width: float) -> float:
        """``clamp``, to the millimetre the plan is kept to."""
        return round(self.clamp(offset, width), 3) + 0.0


def wall_of(points: Points, edge: object) -> Wall | None:
    """The outline's wall from corner ``edge`` to the next, if it has one."""
    if isinstance(edge, bool) or not isinstance(edge, int):
        return None
    if not 0 <= edge < len(points):
        return None
    (ax, az), (bx, bz) = points[edge], points[(edge + 1) % len(points)]
    length = math.hypot(bx - ax, bz - az)
    if length <= 0:
        return None
    ux, uz = (bx - ax) / length, (bz - az) / length
    # Clockwise on the plan (z down), the room is to the wall's right.
    inward = (-uz, ux) if signed_area(points) > 0 else (uz, -ux)
    return Wall((ax, az), length, (ux, uz), inward)
