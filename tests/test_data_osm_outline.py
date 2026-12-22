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

from custom_components.area_occupancy.data.floor_plan import (
    MAX_ROOM_POINTS,
    OSM_ATTRIBUTION,
    clean_building,
    empty_building,
    for_page,
)
from custom_components.area_occupancy.data.osm_geometry import (
    Frame,
    contains_origin,
    simplify,
    square_north,
    turn,
)
from custom_components.area_occupancy.data.osm_outline import (
    Candidate,
    parse_reply,
    pick_building,
    remove_outline_from,
    request_params,
    set_outline_from,
)

# Mid-ocean.
SEA = (-42.0, -123.0)


def _ring(
    corners: list[tuple[float, float]], at: tuple[float, float] = SEA
) -> list[list[float]]:
    """Metres (east, north) of ``at`` as a closed GeoJSON ring."""
    frame = Frame(*at)
    return [list(reversed(frame.to_degrees(*c))) for c in [*corners, corners[0]]]


def _reply(
    *rings: list[list[float]], multi: bool = False, **more: Any
) -> dict[str, Any]:
    """A reverse reply for a house: its rings are a Polygon's, or one a part."""
    geometry: dict[str, Any] = (
        {"type": "MultiPolygon", "coordinates": [[r] for r in rings]}
        if multi
        else {"type": "Polygon", "coordinates": list(rings)}
    )
    return {
        "osm_type": "way",
        "category": "building",
        "type": "house",
        "name": "",
        "address": {"house_number": "7", "road": "Nowhere Road", "postcode": "ZZ1"},
        "extratags": None,
        "geojson": geometry,
        **more,
    }


def _way(
    corners: list[tuple[float, float]], at: tuple[float, float] = SEA
) -> dict[str, Any]:
    return _reply(_ring(corners, at))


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


def _one(reply: object, at: tuple[float, float] = SEA) -> Candidate | None:
    found = parse_reply(reply)
    assert found is not None
    return pick_building(found, *at)


def _find(reply: object) -> list[Candidate]:
    """The building as a list: of one, or of none."""
    building = _one(reply)
    return [] if building is None else [building]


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
    assert found.area_m2 == pytest.approx(72, abs=0.1)
    # North up, the picker's view, the far end of the house is to the right.
    frame = Frame(*SEA)
    east, _ = max((frame.to_metres(*p) for p in found.outline), key=lambda p: p[1])
    assert east > 0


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


@pytest.mark.parametrize(
    ("ring", "inside"),
    [
        (_box(4, 4), True),
        (_box(4, 4, east=10), False),
        (_box(4, 4, east=-10), False),
        (_box(4, 4, north=10), False),
        # A U opening upwards, the point in its mouth.
        (
            [(-3, -3), (3, -3), (3, 3), (2, 3), (2, -2), (-2, -2), (-2, 3), (-3, 3)],
            False,
        ),
    ],
)
def test_contains_origin(ring: list[tuple[float, float]], inside: bool) -> None:
    assert contains_origin(ring) is inside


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


def test_the_request_is_for_the_building_at_the_point_to_a_metre() -> None:
    assert request_params(-42.1234567, -123.5) == {
        "lat": "-42.12346",
        "lon": "-123.50000",
        "format": "jsonv2",
        "zoom": "18",
        "layer": "address",
        "polygon_geojson": "1",
        "extratags": "1",
        "addressdetails": "1",
    }


def test_a_house_is_taken_with_its_number_and_nothing_else_of_the_address() -> None:
    found = parse_reply(_way(_box(8, 6)))
    assert found is not None
    assert (found.house_number, found.name) == ("7", None)
    assert "Nowhere" not in repr(found)
    assert "ZZ1" not in repr(found)


@pytest.mark.parametrize(
    "more",
    [
        # An office in a building, as Downing Street comes back.
        {"category": "office", "extratags": {"building": "yes"}},
        {"category": "building", "extratags": {}},
    ],
)
def test_what_counts_as_a_building(more: dict[str, Any]) -> None:
    assert _find(_reply(_ring(_box(8, 6)), **more))


def _nowhere() -> dict[str, Any]:
    """Replies that hold no building to show."""
    line = {"type": "LineString", "coordinates": _ring(_box(8, 6))}
    point = {"type": "Point", "coordinates": [-123.0, -42.0]}
    pitch = _reply(_ring(_box(8, 6)), category="leisure", type="pitch")
    return {
        "open sea": {"error": "Unable to geocode"},
        "a street": {**_way(_box(8, 6)), "geojson": line},
        "a restaurant": {**_way(_box(8, 6)), "geojson": point},
        "a football pitch": pitch,
        "tagged as no building": {**pitch, "extratags": {"building": "no"}},
        "too small": _way(_box(2, 2)),
        "too large": _way(_box(150, 150)),
        "too far": _way(_box(6, 6, east=60)),
        "the far side of the Earth": _way(_box(8, 8), at=(42.0, 57.0)),
        "an unclosed ring": _reply(_ring(_box(8, 6))[:-1]),
        "a self-crossing one": _way([(0, 0), (20, 10), (20, 0), (0, 4)]),
        "no rings": _reply(),
    }


@pytest.mark.parametrize("kind", list(_nowhere()))
def test_what_is_not_a_house_is_nothing_found(kind: str) -> None:
    assert _find(_nowhere()[kind]) == []


@pytest.mark.parametrize(
    "reply",
    [None, 3, "x", [], {}, {"error": {"code": 500}}, {"geojson": "x"}],
)
def test_not_a_reverse_reply(reply: object) -> None:
    assert parse_reply(reply) is None


def test_of_several_parts_the_one_around_the_point_else_the_nearest() -> None:
    def parts(*boxes: list[tuple[float, float]]) -> dict[str, Any]:
        return _reply(*(_ring(b) for b in boxes), multi=True)

    near, around = _box(6, 6, east=8), _box(30, 30)
    (found,) = _find(parts(near, around))
    assert found.area_m2 == pytest.approx(900, abs=0.5)
    (found,) = _find(parts(_box(6, 6, east=30), _box(8, 8, east=12)))
    assert found.area_m2 == pytest.approx(64, abs=0.1)
    # One too small for a house is passed over.
    (found,) = _find(parts(_box(2, 2), near))
    assert found.area_m2 == pytest.approx(36, abs=0.1)


def test_within_reach_of_the_point() -> None:
    assert _find(_way(_box(4, 4, east=51.9)))
    assert _find(_way(_box(4, 4, east=52.1))) == []
    # Far walls, but the point is inside them.
    assert _find(_way(_box(60, 80, east=0)))


def test_courtyards_are_dropped_and_said() -> None:
    hole = _ring(_box(4, 4))
    (found,) = _find(_reply(_ring(_box(20, 16)), hole))
    assert (found.area_m2, found.holes_dropped) == (pytest.approx(320, abs=0.1), True)
    assert not _find(_way(_box(20, 16)))[0].holes_dropped


def test_labels_are_bounded_and_printable() -> None:
    (found,) = _find(
        _reply(
            _ring(_box(6, 6)),
            name="A\x00\ud800" + "b" * 200,
            address={"house_number": 7},
        )
    )
    assert found.name == "A" + "b" * 63
    assert found.house_number is None
    assert json.dumps(found.name).encode()
    (found,) = _find(_reply(_ring(_box(6, 6)), address={"house_name": "Sea House"}))
    assert found.name == "Sea House"


def test_a_ring_over_its_limit_is_dropped_not_cut() -> None:
    ring = _ring(_box(6, 6))
    # Cut at the limit and closed, it would still read as the building.
    assert _find(_reply([*[ring[0]] * 500, *ring[1:]])) == []
    assert _find(_reply(*[ring] * 101, multi=True)) == []


def test_hostile_replies_never_raise() -> None:
    nan, huge = math.nan, 10**400
    good = _ring(_box(6, 6))
    bad: list[object] = [
        None,
        "x",
        [],
        [1],
        [nan, 1],
        [huge, 1],
        [True, 1],
        [181, 1],
        [1, 91],
        {"lat": 1},
    ]
    geometries: list[object] = [
        {},
        {"type": ["Polygon"]},
        {"type": "Polygon"},
        {"type": "Polygon", "coordinates": "x"},
        {"type": "Polygon", "coordinates": [None]},
        {"type": "MultiPolygon", "coordinates": [None, 3, [[]]]},
        *({"type": "Polygon", "coordinates": [[*good, b, good[0]]]} for b in bad),
    ]
    for geometry in geometries:
        reply = {**_way(_box(6, 6)), "geojson": geometry, "address": [], "name": 3}
        assert _find(reply) == []
    for more in ({"extratags": "x", "category": ["building"]}, {"address": None}):
        _find({**_way(_box(6, 6)), **more})


def test_the_far_side_of_the_earth_is_not_near() -> None:
    # On the equator the other side projects onto the point itself.
    assert _one(_way(_box(8, 8), at=(0.0, 30.0)), at=(0.0, -150.0)) is None
