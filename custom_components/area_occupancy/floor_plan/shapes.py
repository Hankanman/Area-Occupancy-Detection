"""Room outlines that aren't rectangles (#931): what makes one valid.

A room's outline is a list of corners in metres (x right, z down), kept to
the millimetre. An outline is valid when it is a simple polygon (no edge
crosses or touches another, apart from neighbours meeting at their shared
corner), every edge is at least ``MIN_EDGE`` long, and it doesn't overlap another room on its floor. Rooms may share walls,
or part of one: touching is not overlapping.

The arithmetic is exact (fractions of millimetres), so a shared wall is
never read as a sliver of overlap, nor a hairline overlap as a wall.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
import itertools
from typing import Final

MIN_EDGE: Final = 0.1
"""The shortest wall a room may have, in metres."""

type Point = tuple[Fraction, Fraction]


def _exact(points: Sequence[Sequence[float]]) -> list[Point]:
    # Whole millimetres: the plan keeps outlines to the millimetre.
    return [
        (Fraction(round(x * 1000), 1000), Fraction(round(z * 1000), 1000))
        for x, z in points
    ]


def _edges(points: list[Point]) -> list[tuple[Point, Point]]:
    return [(points[i], points[(i + 1) % len(points)]) for i in range(len(points))]


def _twice_area(points: list[Point]) -> Fraction:
    return sum(
        (a[0] * b[1] - b[0] * a[1] for a, b in _edges(points)),
        start=Fraction(0),
    )


def _cross(o: Point, a: Point, b: Point) -> Fraction:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _on_segment(p: Point, a: Point, b: Point) -> bool:
    """Whether ``p`` lies on the segment from ``a`` to ``b`` (ends included)."""
    return (
        _cross(a, b, p) == 0
        and min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
    )


def _touch(a: Point, b: Point, c: Point, d: Point) -> bool:
    """Whether segments ``ab`` and ``cd`` share any point."""
    d1, d2 = _cross(c, d, a), _cross(c, d, b)
    d3, d4 = _cross(a, b, c), _cross(a, b, d)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True
    return (
        _on_segment(a, c, d)
        or _on_segment(b, c, d)
        or _on_segment(c, a, b)
        or _on_segment(d, a, b)
    )


def _crossing(a: Point, b: Point, c: Point, d: Point) -> Point | None:
    """Where lines ``ab`` and ``cd`` meet, if they meet at one point within both."""
    denominator = (b[0] - a[0]) * (d[1] - c[1]) - (b[1] - a[1]) * (d[0] - c[0])
    if denominator == 0:
        return None
    t = ((c[0] - a[0]) * (d[1] - c[1]) - (c[1] - a[1]) * (d[0] - c[0])) / denominator
    u = ((c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])) / denominator
    if not (0 <= t <= 1 and 0 <= u <= 1):
        return None
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def _strictly_inside(points: list[Point], p: Point) -> bool:
    """Inside the outline and not on it (even-odd rule)."""
    if any(_on_segment(p, a, b) for a, b in _edges(points)):
        return False
    inside = False
    for (ax, az), (bx, bz) in _edges(points):
        if (az > p[1]) != (bz > p[1]):
            x = ax + (p[1] - az) * (bx - ax) / (bz - az)
            if p[0] < x:
                inside = not inside
    return inside


def _self_crossing(points: list[Point]) -> bool:
    edges = _edges(points)
    n = len(edges)
    for i in range(n):
        a, b = edges[i]
        for j in range(i + 1, n):
            c, d = edges[j]
            if j == i + 1 or (i == 0 and j == n - 1):
                # Neighbours share a corner; they must not run back over
                # each other.
                shared, other = (b, d) if j == i + 1 else (a, c)
                far = a if j == i + 1 else b
                if _cross(shared, far, other) == 0 and (
                    _on_segment(other, shared, far) or _on_segment(far, shared, other)
                ):
                    return True
            elif _touch(a, b, c, d):
                return True
    return False


def _pieces(points: list[Point], other: list[Point]) -> list[tuple[Point, Point]]:
    """The outline's edges, split wherever the other outline meets them."""
    pieces: list[tuple[Point, Point]] = []
    for a, b in _edges(points):
        cuts = {a, b}
        for c, d in _edges(other):
            for p in (c, d):
                if _on_segment(p, a, b):
                    cuts.add(p)
            if (meet := _crossing(a, b, c, d)) is not None:
                cuts.add(meet)
        dx, dz = b[0] - a[0], b[1] - a[1]
        ordered = sorted(cuts, key=lambda p: (p[0] - a[0]) * dx + (p[1] - a[1]) * dz)
        pieces.extend(itertools.pairwise(ordered))
    return pieces


def _reaches_into(points: list[Point], other: list[Point]) -> bool:
    """Whether the room inside this outline shares any area with ``other``.

    Split where the outlines meet, each piece of this outline lies wholly
    inside ``other``, wholly outside it, or along one of its walls. A piece
    inside means the rooms overlap. A piece along a wall is shared: the
    rooms overlap there only if both lie on the same side of it, which the
    two outlines' directions say exactly. If neither happens anywhere, then
    neither happens the other way round either, or the rooms share no area.
    """
    turn = 1 if _twice_area(points) > 0 else -1
    other_turn = 1 if _twice_area(other) > 0 else -1
    for a, b in _pieces(points, other):
        middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        wall = next(
            ((c, d) for c, d in _edges(other) if _on_segment(middle, c, d)), None
        )
        if wall is None:
            if _strictly_inside(other, middle):
                return True
            continue
        c, d = wall
        # Along the other's wall: the same way round or opposite?
        same_way = (b[0] - a[0]) * (d[0] - c[0]) + (b[1] - a[1]) * (d[1] - c[1]) > 0
        # Each room is on the same side of its walls as its winding turns,
        # so both are on one side when the windings and directions agree.
        if (turn == other_turn) == same_way:
            return True
    return False


def overlaps(
    points: Sequence[Sequence[float]], other: Sequence[Sequence[float]]
) -> bool:
    """Whether two valid outlines share any area (a shared wall doesn't count)."""
    a, b = _exact(points), _exact(other)
    return _reaches_into(a, b) or _reaches_into(b, a)


def outline_problem(
    points: Sequence[Sequence[float]],
    others: Sequence[tuple[str, Sequence[Sequence[float]]]] = (),
) -> str | None:
    """What's wrong with a room's outline, for people, or None if it's fine.

    ``others`` are the other rooms on its floor, as (name, outline).
    """
    exact = _exact(points)
    if len(exact) < 3:
        return "A room needs at least three corners"
    if len(set(exact)) != len(exact):
        return "Two corners are in the same place"
    shortest = min(
        ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 for a, b in _edges(exact)),
    )
    if shortest < Fraction(MIN_EDGE).limit_denominator(1000) ** 2:
        return f"Every wall must be at least {round(MIN_EDGE * 100)} cm long"
    # A flat outline (all corners on one line) always runs back over
    # itself, so this also rules out a room with no floor area.
    if _self_crossing(exact):
        return "The walls cross each other"
    for name, outline in others:
        if overlaps(points, outline):
            return f"It overlaps {name}"
    return None
