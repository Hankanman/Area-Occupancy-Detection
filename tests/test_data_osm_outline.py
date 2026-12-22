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

from custom_components.area_occupancy.data import osm_outline
from custom_components.area_occupancy.data.floor_plan import (
    OSM_ATTRIBUTION,
    clean_building,
    empty_building,
    for_page,
)
from custom_components.area_occupancy.data.osm_geometry import (
    Frame,
    simplify,
    square_north,
    turn,
)
from custom_components.area_occupancy.data.osm_outline import (
    Candidate,
    build_query,
    candidates,
    parse_reply,
    remove_outline_from,
    set_outline_from,
)

# Mid-ocean.
SEA = (-42.0, -123.0)


def _places(
    corners: list[tuple[float, float]], at: tuple[float, float] = SEA
) -> list[dict[str, float]]:
    """Metres (east, north) of ``at`` as Overpass geometry."""
    frame = Frame(*at)
    return [
        dict(zip(("lat", "lon"), frame.to_degrees(*c), strict=True)) for c in corners
    ]


def _way(
    corners: list[tuple[float, float]],
    at: tuple[float, float] = SEA,
    tags: dict[str, Any] | None = None,
) -> dict[str, Any]:
    geometry = _places([*corners, corners[0]], at)
    return {
        "type": "way",
        "tags": {"building": "yes", **(tags or {})},
        "geometry": geometry,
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


def _find(
    elements: list[dict[str, Any]], at: tuple[float, float] = SEA
) -> list[Candidate]:
    footprints = parse_reply({"elements": elements})
    assert footprints is not None
    return candidates(footprints, *at)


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


def test_query_asks_for_buildings_with_their_geometry() -> None:
    query = build_query(-42.0, -123.5)
    assert query.startswith("[out:json][timeout:20]")
    assert 'way["building"](around:50,-42.000000,-123.500000);' in query
    assert 'relation["building"](around:50,-42.000000,-123.500000);' in query
    assert query.endswith("out geom;")


@pytest.mark.parametrize("north", [0.0, 90.0])
def test_north_is_where_north_points_clockwise_from_up(north: float) -> None:
    # With north at 90 it points right: a place due north is drawn right.
    ((x, z),) = turn([(0.0, 1.0)], north)
    assert (x, z) == pytest.approx((1.0, 0.0) if north else (0.0, -1.0))


def test_a_turned_house_is_squared_with_the_smallest_turn() -> None:
    # A house whose long walls run 30 degrees east of north.
    (found,) = _find([_way(_bearing(_box(6, 12), 30))])
    # North points 30 degrees anticlockwise from up, not 60 clockwise.
    assert found.north == pytest.approx(330, abs=0.01)
    assert found.squared
    assert sorted(found.points) == [
        pytest.approx(p, abs=0.002) for p in [[0, 0], [0, 12], [6, 0], [6, 12]]
    ]
    assert found.area_m2 == pytest.approx(72, abs=0.1)
    assert found.contains_point
    # North up, the picker's view, the far end of the house is to the right.
    top = min(found.map_points, key=lambda p: p[1])
    assert top[0] > 0


def test_the_anchor_is_the_plans_origin() -> None:
    corners = _bearing(_box(6, 12), 30)
    (found,) = _find([_way(corners)])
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
    (found,) = _find([_way(ring)])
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


def test_relation_parts_are_joined_and_courtyards_dropped() -> None:
    a, b, c, d = _places(_box(20, 16))
    hole = _box(4, 4)

    def member(role: str, *path: dict[str, float]) -> dict[str, Any]:
        return {"type": "way", "role": role, "geometry": list(path)}

    relation: dict[str, Any] = {
        "type": "relation",
        "tags": {"building": "house", "type": "multipolygon", "name": "Sea House"},
        "members": [
            member("outer", a, b),
            # Out of order and backwards.
            member("outer", a, d),
            member("outer", c, b),
            member("outer", c, d),
            member("inner", *_places([*hole, hole[0]])),
            {"type": "node", "role": "admin_centre"},
        ],
    }
    (found,) = _find([relation])
    assert len(found.points) == 4
    assert found.area_m2 == pytest.approx(320, abs=0.1)
    assert found.holes_dropped
    assert found.name == "Sea House"

    # A missing side leaves no building.
    relation["members"] = relation["members"][:3]
    assert _find([relation]) == []


def test_candidates_nearest_first_with_the_one_around_the_point_first() -> None:
    found = _find(
        [
            _way(_box(6, 6, east=30), tags={"addr:housenumber": "3"}),
            _way(_box(6, 6, east=5), tags={"addr:housenumber": "2"}),
            # Around the point, though its walls are further than number 2's.
            _way(_box(30, 30), tags={"addr:housenumber": "1"}),
        ]
    )
    assert [c.house_number for c in found] == ["1", "2", "3"]
    assert [c.contains_point for c in found] == [True, False, False]
    assert found[1].distance_m == pytest.approx(2)


def test_unusable_shapes_are_left_out() -> None:
    unclosed = _way(_box(6, 6))
    unclosed["geometry"] = unclosed["geometry"][:-1]
    bow = _way([(0, 0), (8, 8), (8, 0), (0, 6)])
    not_a_building = _way(_box(6, 6))
    not_a_building["tags"] = {"building": "no"}
    assert (
        _find(
            [
                unclosed,
                bow,
                not_a_building,
                _way(_box(2, 2)),
                _way(_box(150, 150)),
                _way(_box(6, 6, east=900)),
            ]
        )
        == []
    )


def test_the_far_side_of_the_earth_is_not_near() -> None:
    footprints = parse_reply({"elements": [_way(_box(8, 8), at=(0.0, 150.0))]})
    assert footprints
    assert candidates(footprints, 0.0, -30.0) == []


@pytest.mark.parametrize("reply", [None, 3, "x", [], {}, {"elements": {}}])
def test_not_an_overpass_reply(reply: object) -> None:
    assert parse_reply(reply) is None


def test_hostile_replies_never_raise() -> None:
    nan, huge = math.nan, 10**400
    good = _places([*_box(6, 6), _box(6, 6)[0]])
    bad_nodes: list[object] = [
        None,
        "x",
        {"lat": nan, "lon": 1},
        {"lat": huge, "lon": 1},
        {"lat": True, "lon": 1},
        {"lat": 1},
        {"lat": 91, "lon": 1},
    ]
    elements: list[object] = [
        None,
        4,
        {"type": "way", "tags": [], "geometry": good},
        {"type": "way", "tags": {"building": ["x"]}, "geometry": "x"},
        {"type": ["way"], "tags": {"building": "yes"}},
        {"type": "way", "tags": {"building": "yes"}, "geometry": good * 500},
        {"type": "relation", "tags": {"building": "yes"}, "members": [None, 3] * 999},
        {
            "type": "relation",
            "tags": {"building": "yes"},
            "members": [{"type": "way", "role": [], "geometry": [{}]}],
        },
        *(
            {"type": "way", "tags": {"building": "yes"}, "geometry": [*good, bad]}
            for bad in bad_nodes
        ),
    ]
    footprints = parse_reply({"elements": elements})
    assert footprints is not None
    # Only the building whose value is odd but whose way can't be read is out.
    assert candidates(footprints, *SEA) == []
    assert len(parse_reply({"elements": [_way(_box(6, 6))] * 100_000}) or []) == 500


def test_labels_are_bounded_and_printable() -> None:
    (found,) = _find(
        [
            _way(
                _box(6, 6),
                tags={"name": "A\x00\ud800" + "b" * 200, "addr:housenumber": 7},
            )
        ]
    )
    assert found.name == "A" + "b" * 63
    assert found.house_number is None
    assert json.dumps(found.name).encode()


def test_no_more_than_the_most_candidates() -> None:
    elements = [_way(_box(4, 4, east=i * 6)) for i in range(40)]
    assert len(_find(elements)) == osm_outline.MAX_CANDIDATES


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
    (found,) = _find([_way(_bearing(_box(6, 12), 30))])
    plan = set_outline_from(before, found)
    assert plan["floors"] == before["floors"]
    assert plan["settings"]["north"] == found.north
    assert plan["geo"] == {"lat": found.anchor[0], "lon": found.anchor[1]}
    assert clean_building(clean_building(plan)) == plan
    outline = plan["osm_outline"]
    assert (outline["source"], outline["starting_point"]) == ("OpenStreetMap", True)

    page = for_page(plan)
    assert page["osm_outline"]["attribution"] == OSM_ATTRIBUTION
    assert page["osm_outline"]["attribution_url"].startswith("https://")
    assert "geo" not in page
    assert str(found.anchor[0]) not in json.dumps(page)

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
