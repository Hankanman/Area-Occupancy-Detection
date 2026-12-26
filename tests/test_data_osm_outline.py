"""Tests for the OpenStreetMap outline's pure parts (#948).

Every place here is made up, in open sea or ice.
"""

from __future__ import annotations

from collections.abc import Sequence
import itertools
import json
import math
from typing import Any

import pytest

from custom_components.area_occupancy.floor_plan.building import (
    MAX_ROOM_POINTS,
    OSM_ATTRIBUTION,
    clean_building,
    empty_building,
    for_page,
)
from custom_components.area_occupancy.floor_plan.osm_geometry import (
    Frame,
    simplify,
    square_north,
    turn,
)
from custom_components.area_occupancy.floor_plan.osm_outline import (
    MAX_SENT_CORNERS,
    Outline,
    outline_from_corners,
    remove_outline_from,
    set_outline_from,
)

# Mid-ocean.
SEA = (-42.0, -123.0)


def _way(
    corners: list[tuple[float, float]], at: tuple[float, float] = SEA
) -> dict[str, Any]:
    """Corners as metres (east, north) of ``at``, as the page sends them."""
    return {
        "latitude": at[0],
        "longitude": at[1],
        "corners": [[east, -north] for east, north in corners],
        "holes_dropped": False,
    }


def _box(
    width: float, depth: float, east: float = 0.0, north: float = 0.0
) -> list[tuple[float, float]]:
    """A box around (east, north)."""
    w, d = width / 2, depth / 2
    return [
        (east - w, north - d),
        (east + w, north - d),
        (east + w, north + d),
        (east - w, north + d),
    ]


def _bearing(
    corners: Sequence[tuple[float, float]], degrees: float
) -> list[tuple[float, float]]:
    """Turned clockwise, as compass bearings go."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return [(e * c + n * s, n * c - e * s) for e, n in corners]


def _find(sent: dict[str, Any]) -> list[Outline]:
    """The outline as a list: of one, or of none."""
    found = outline_from_corners(**sent)
    return [] if found is None else [found]


def _vincenty(a: tuple[float, float], b: tuple[float, float]) -> float:
    """The geodesic distance on WGS84 (Vincenty's inverse formula)."""
    major, flat = 6378137.0, 1 / 298.257223563
    minor = major * (1 - flat)
    u1 = math.atan((1 - flat) * math.tan(math.radians(a[0])))
    u2 = math.atan((1 - flat) * math.tan(math.radians(b[0])))
    delta = math.radians((b[1] - a[1] + 180) % 360 - 180)
    lam, previous = delta, math.inf
    sin_sigma = cos_sigma = sigma = cos2_alpha = cos_2m = 0.0
    while abs(lam - previous) >= 1e-12:
        sin_sigma = math.hypot(
            math.cos(u2) * math.sin(lam),
            math.cos(u1) * math.sin(u2) - math.sin(u1) * math.cos(u2) * math.cos(lam),
        )
        cos_sigma = math.sin(u1) * math.sin(u2) + math.cos(u1) * math.cos(
            u2
        ) * math.cos(lam)
        sigma = math.atan2(sin_sigma, cos_sigma)
        sin_alpha = math.cos(u1) * math.cos(u2) * math.sin(lam) / sin_sigma
        cos2_alpha = 1 - sin_alpha**2
        cos_2m = (
            cos_sigma - 2 * math.sin(u1) * math.sin(u2) / cos2_alpha
            if cos2_alpha
            else 0.0
        )
        c = flat / 16 * cos2_alpha * (4 + flat * (4 - 3 * cos2_alpha))
        previous = lam
        lam = delta + (1 - c) * flat * sin_alpha * (
            sigma + c * sin_sigma * (cos_2m + c * cos_sigma * (2 * cos_2m**2 - 1))
        )
    k = cos2_alpha * (major**2 - minor**2) / minor**2
    big_a = 1 + k / 16384 * (4096 + k * (-768 + k * (320 - 175 * k)))
    big_b = k / 1024 * (256 + k * (-128 + k * (74 - 47 * k)))
    delta_sigma = (
        big_b
        * sin_sigma
        * (
            cos_2m
            + big_b
            / 4
            * (
                cos_sigma * (2 * cos_2m**2 - 1)
                - big_b / 6 * cos_2m * (4 * sin_sigma**2 - 3) * (4 * cos_2m**2 - 3)
            )
        )
    )
    return minor * big_a * (sigma - delta_sigma)


@pytest.mark.parametrize(
    "at",
    [
        (0.0, -30.0),
        SEA,
        (60.0, -35.0),
        (-77.0, -140.0),
        (89.9995, 20.0),
        (-89.9995, -100.0),
        (-15.0, 179.9999),
        (-15.0, -179.9999),
    ],
)
def test_projection_matches_the_geodesic_to_millimetres(
    at: tuple[float, float],
) -> None:
    frame = Frame(*at)
    for bearing in range(0, 360, 30):
        east = 100 * math.sin(math.radians(bearing))
        north = 100 * math.cos(math.radians(bearing))
        place = frame.to_degrees(east, north)
        assert -180 <= place[1] <= 180
        assert _vincenty(at, place) == pytest.approx(100, abs=0.003)
        assert frame.to_metres(*place) == pytest.approx((east, north), abs=0.003)


def test_projection_directions_south_of_the_equator_and_across_180() -> None:
    frame = Frame(-15.0, 179.9999)
    east, north = frame.to_metres(-14.9999, -179.9999)
    # A tenth of a thousandth of a degree north, two of them east.
    assert north == pytest.approx(11.06, abs=0.01)
    assert east == pytest.approx(21.5, abs=0.1)


@pytest.mark.parametrize("north", [0.0, 90.0])
def test_north_is_where_north_points_clockwise_from_up(north: float) -> None:
    # With north at 90 it points right: a place due north is drawn right.
    ((x, z),) = turn([(0.0, 1.0)], north)
    assert (x, z) == pytest.approx((1.0, 0.0) if north else (0.0, -1.0))


def test_a_turned_house_is_squared_with_the_smallest_turn() -> None:
    # A house whose long walls run 30 degrees east of north.
    (found,) = _find(_way(_bearing(_box(6, 12), 30)))
    # North points 30 degrees anticlockwise from up, not 60 clockwise.
    assert found.north == pytest.approx(330, abs=0.01)
    assert found.squared
    assert sorted(found.points) == [
        pytest.approx(p, abs=0.002) for p in [[0, 0], [0, 12], [6, 0], [6, 12]]
    ]


def test_the_anchor_is_the_plans_origin() -> None:
    corners = _bearing(_box(6, 12), 30)
    (found,) = _find(_way(corners))
    east, north = Frame(*SEA).to_metres(*found.anchor)
    ((x, z),) = turn([(east, north)], found.north)
    drawn = [[a - x, b - z] for a, b in turn(corners, found.north)]
    assert sorted(found.points) == [pytest.approx(p, abs=0.02) for p in sorted(drawn)]


@pytest.mark.parametrize("sides", [6, 8, 16, 64])
def test_a_round_building_has_no_direction(sides: int) -> None:
    ring = [
        (
            8 * math.cos(2 * math.pi * i / sides),
            8 * math.sin(2 * math.pi * i / sides),
        )
        for i in range(sides)
    ]
    assert square_north(ring) is None
    (found,) = _find(_way(ring))
    assert (found.north, found.squared) == (0.0, False)


def test_a_bay_window_does_not_move_the_walls_direction() -> None:
    ring = [(0, 0), (10, 0), (10, 8), (7, 8), (6, 9), (4, 9), (3, 8), (0, 8)]
    assert square_north(_bearing(ring, 10)) == pytest.approx(350, abs=0.01)


def test_simplify_drops_straight_points_and_tiny_jogs_only() -> None:
    ring = [
        (0.0, 0.0),
        (3.0, 0.02),
        (5.0, 0.0),
        (5.03, 0.03),
        (10.0, 0.0),
        (10.0, 8.0),
        (6.0, 8.0),
        # A step of 20 cm is part of the house.
        (6.0, 8.2),
        (0.0, 8.2),
    ]
    assert simplify(ring, 0.05) == [ring[i] for i in (0, 4, 5, 6, 7, 8)]


def test_simplify_never_moves_a_wall_far() -> None:
    # A gentle curve: each point is near its neighbours' chord, not all of it.
    ring = [(x, 0.001 * x * x) for x in range(21)] + [(20.0, 10.0), (0.0, 10.0)]
    kept = simplify(ring, 0.05)
    assert 4 < len(kept) < len(ring)
    for x, y in ring[:21]:
        (ax, ay), (bx, by) = next(
            (a, b) for a, b in itertools.pairwise(kept) if a[0] <= x <= b[0]
        )
        assert abs(y - (ay + (by - ay) * (x - ax) / (bx - ax))) <= 0.06


def _comb(teeth: int) -> list[tuple[float, float]]:
    """A simple outline with four corners a tooth, all of them real."""
    ring: list[tuple[float, float]] = [(0.0, 0.0), (teeth * 1.0, 0.0)]
    for i in reversed(range(teeth)):
        ring += [(i + 0.5, 10.0), (i + 0.5, 11.0), (i + 0.0, 11.0), (i + 0.0, 10.0)]
    return ring


def test_no_more_corners_than_a_plan_holds() -> None:
    assert len(_find(_way(_comb(40)))[0].points) <= MAX_ROOM_POINTS
    assert len(simplify(_comb(60), 0.1)) > MAX_ROOM_POINTS
    assert _find(_way(_comb(60))) == []


@pytest.mark.parametrize(
    "ring",
    [
        # A step of 7 cm and a corner cut by 6 cm: both shorter than a wall.
        [(0, 0), (5, 0), (5, 0.07), (10, 0.07), (10, 8), (0, 8)],
        [(0, 0), (10, 0), (10, 7.96), (9.96, 8), (0, 8)],
    ],
)
def test_a_small_step_or_chamfer_does_not_lose_the_house(
    ring: list[tuple[float, float]],
) -> None:
    (found,) = _find(_way([(e - 5, n - 4) for e, n in ring]))
    assert len(found.points) == 4


def test_remove_puts_north_back() -> None:
    before = clean_building({"settings": {"north": 123.0}})
    (first,) = _find(_way(_bearing(_box(6, 12), 30)))
    (second,) = _find(_way(_bearing(_box(6, 12), 10)))
    plan = set_outline_from(set_outline_from(before, first), second)
    removed = remove_outline_from(plan)
    assert removed is not None
    assert removed["settings"]["north"] == 123.0


def test_the_page_gets_only_the_outlines_allowed_keys() -> None:
    (found,) = _find(_way(_box(6, 12)))
    plan = set_outline_from(empty_building(), found)
    plan["osm_outline"]["anchor"] = [1, 2]
    assert set(for_page(plan)["osm_outline"]) == {
        "points",
        "source",
        "starting_point",
        "north",
        "squared",
        "holes_dropped",
        "attribution",
        "attribution_url",
    }


def test_the_outline_survives_cleaning_and_moves_no_room() -> None:
    building = empty_building()
    building["floors"] = [
        {
            "id": "ground",
            "elevation": 0,
            "rooms": [{"id": "a", "points": [[3, 3], [6, 3], [6, 6], [3, 6]]}],
        }
    ]
    before = clean_building(building)
    (found,) = _find(_way(_bearing(_box(6, 12), 30)))
    plan = set_outline_from(before, found)
    assert plan["floors"] == before["floors"]
    assert plan["settings"]["north"] == found.north
    # The outline is centred on the rooms, so the origin is not its corner.
    assert plan["geo"] != {"lat": found.anchor[0], "lon": found.anchor[1]}
    assert clean_building(clean_building(plan)) == plan
    outline = plan["osm_outline"]
    assert (outline["source"], outline["starting_point"]) == ("OpenStreetMap", True)

    page = for_page(plan)
    assert page["osm_outline"]["attribution"] == OSM_ATTRIBUTION
    assert page["osm_outline"]["attribution_url"].startswith("https://")
    assert "geo" not in page
    assert str(plan["geo"]["lat"]) not in json.dumps(page)

    removed = remove_outline_from(plan)
    assert removed == before
    assert remove_outline_from(before) is None
    # A north changed since is kept.
    plan["settings"]["north"] = 12.0
    kept = remove_outline_from(plan)
    assert kept is not None
    assert kept["settings"]["north"] == 12.0


@pytest.mark.parametrize("outline", [None, "x", {}, {"points": [[0, 0]]}])
def test_a_damaged_outline_is_dropped(outline: object) -> None:
    assert "osm_outline" not in clean_building({"osm_outline": outline})


def _world(plan: dict[str, Any], point: list[float]) -> tuple[float, float]:
    """A point of the plan as a latitude and longitude."""
    ((east, north),) = turn([(point[0], point[1])], plan["settings"]["north"])
    return Frame(plan["geo"]["lat"], plan["geo"]["lon"]).to_degrees(east, north)


def test_the_outline_is_centred_on_the_lowest_rooms_and_the_anchor_follows() -> None:
    (found,) = _find(_way(_bearing(_box(6, 12), 30)))

    def room(room_id: str, x: float, z: float, **more: Any) -> dict[str, Any]:
        points = [[x, z], [x + 4, z], [x + 4, z + 2], [x, z + 2]]
        return {"id": room_id, "points": points, **more}

    building: dict[str, Any] = {
        "floors": [
            {"id": "up", "elevation": 2.5, "rooms": [room("u", 90, 90)]},
            {"id": "cellar", "elevation": -2.5, "rooms": []},
            {
                "id": "ground",
                "elevation": 0,
                # A garden says nothing about where the house is.
                "rooms": [room("g", 20, 30), room("y", -60, 0, outdoor=True)],
            },
        ]
    }
    bare = set_outline_from(empty_building(), found)
    plan = set_outline_from(building, found)
    before, after = bare["osm_outline"]["points"], plan["osm_outline"]["points"]
    xs, zs = [p[0] for p in after], [p[1] for p in after]
    assert ((min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2) == pytest.approx(
        (22, 31), abs=0.002
    )
    assert plan["floors"] == clean_building(building)["floors"]
    assert plan["geo"] != bare["geo"]
    for old, new in zip(before, after, strict=True):
        # The same corner of the house is still at the same place on Earth.
        assert _world(plan, new) == pytest.approx(_world(bare, old), abs=3e-7)


def test_repeated_and_closing_corners_are_dropped() -> None:
    a, b, c, d = _box(8, 6)
    (found,) = _find(_way([a, a, b, c, d, a]))
    assert len(found.points) == 4


@pytest.mark.parametrize(
    "corners",
    [
        _box(2, 2),
        _box(150, 150),
        [(0, 0), (20, 10), (20, 0), (0, 4)],
        _box(8, 6, east=1001),
        _box(8, 6)[:2],
    ],
)
def test_what_cannot_be_a_house_is_refused(
    corners: list[tuple[float, float]],
) -> None:
    assert _find(_way(corners)) == []


def test_courtyards_are_said() -> None:
    (found,) = _find({**_way(_box(8, 6)), "holes_dropped": True})
    assert found.holes_dropped


def test_more_corners_than_the_most_sent_are_refused() -> None:
    # A wall in small steps: simplifies to a box, but only up to the limit.
    def box(extra: int) -> dict[str, Any]:
        wall = [(i * 20 / extra, 0.0) for i in range(extra)]
        return _way([*wall, (20, 0), (20, 10), (0, 10)])

    assert _find(box(MAX_SENT_CORNERS - 3))
    assert _find(box(MAX_SENT_CORNERS - 2)) == []


def test_hostile_input_is_refused_without_raising() -> None:
    nan, huge = math.nan, 10**400
    good = _way(_box(8, 6))
    bad: list[object] = [
        None,
        "x",
        {},
        [],
        [1],
        [1, 2, 3],
        [nan, 1],
        [huge, 1],
        [True, 1],
        [math.inf, 1],
        "ab",
    ]
    for corner in bad:
        assert _find({**good, "corners": [*good["corners"], corner]}) == []
    others: list[object] = [None, "x", {}, 3]
    for corners in others:
        assert _find({**good, "corners": corners}) == []
    for key, limit in (("latitude", 91), ("longitude", 181)):
        for value in (None, "1", True, nan, huge, limit, -limit):
            assert _find({**good, key: value}) == []
    for value in (None, 0, 1, "no"):
        assert _find({**good, "holes_dropped": value}) == []
