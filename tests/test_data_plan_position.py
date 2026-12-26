"""Where in a room a device is, from receiver distances (#1077)."""

from __future__ import annotations

import math

import pytest

from custom_components.area_occupancy.floor_plan.links import contains
from custom_components.area_occupancy.radio import position as plan_position
from custom_components.area_occupancy.radio.position import (
    HEIGHT_DIFFERENCE,
    Reading,
    estimate,
)

ROOM = [[0.0, 0.0], [6.0, 0.0], [6.0, 5.0], [0.0, 5.0]]
CORNERS = [(0.2, 0.2), (5.8, 0.2), (5.8, 4.8), (0.2, 4.8)]


def _readings(
    at: tuple[float, float], receivers=CORNERS, factor: float = 1.0, floor: str = "g"
) -> list[Reading]:
    """Exact distances to ``at``, each times ``factor``."""
    return [
        Reading(
            x, z, floor, factor * math.hypot(at[0] - x, at[1] - z, HEIGHT_DIFFERENCE)
        )
        for x, z in receivers
    ]


@pytest.mark.parametrize("at", [(1.0, 1.0), (5.0, 1.2), (4.5, 4.0)])
def test_good_distances_find_the_spot(at: tuple[float, float]) -> None:
    found = estimate(_readings(at), ROOM, "g")
    assert found is not None
    # Nearer than the room's middle by far, even with its doubt about them.
    assert math.dist((found.x, found.z), at) < 0.6 * math.dist((3, 2.5), at)
    assert math.dist((found.x, found.z), at) <= found.radius


def test_distances_all_too_long_move_it_little() -> None:
    found = estimate(_readings((1.0, 1.0), factor=1.6), ROOM, "g")
    assert found is not None
    assert math.dist((found.x, found.z), (1.0, 1.0)) < 1.5


def test_one_wild_distance_is_shrugged_off() -> None:
    readings = _readings((1.0, 1.0))
    readings[2] = Reading(5.8, 4.8, "g", 30.0)
    found = estimate(readings, ROOM, "g")
    assert found is not None
    assert math.dist((found.x, found.z), (1.0, 1.0)) < 1.2


@pytest.mark.parametrize(
    "readings",
    [
        _readings((1.0, 1.0), CORNERS[:2]),
        _readings((1.0, 1.0), [CORNERS[0], CORNERS[0], CORNERS[1]]),
        _readings((1.0, 1.0), floor="up"),
        [
            Reading(x, z, "g", d)
            for (x, z), d in zip(CORNERS, (0.0, -1.0, math.inf, math.nan), strict=True)
        ],
    ],
    ids=["two", "two places", "another floor", "no distance"],
)
def test_without_three_usable_receivers_there_is_no_answer(
    readings: list[Reading],
) -> None:
    assert estimate(readings, ROOM, "g") is None


def test_another_floor_changes_nothing() -> None:
    near = _readings((1.0, 1.0))
    assert estimate(near + _readings((5.0, 4.0), floor="up"), ROOM, "g") == estimate(
        near, ROOM, "g"
    )


def test_distances_that_say_nothing_give_no_answer() -> None:
    far = [Reading(x, z, "g", 15.0) for x, z in CORNERS]
    assert estimate(far, ROOM, "g") is None


def test_the_answer_stays_in_the_room(monkeypatch: pytest.MonkeyPatch) -> None:
    # A U with the device just off its notch's floor: the doubt's middle falls
    # in the notch. Answer however unsure, so there is a centre to check.
    outline: list[list[float]] = [
        [0, 0],
        [6, 0],
        [6, 5],
        [4, 5],
        [4, 1],
        [2, 1],
        [2, 5],
        [0, 5],
    ]
    monkeypatch.setattr(plan_position, "_NO_BETTER", math.inf)
    found = estimate(_readings((3.0, 1.15)), outline, "g")
    assert found is not None
    assert contains(outline, found.x, found.z)


def test_a_room_nowhere_near_the_distances_gets_no_circle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(plan_position, "_NO_BETTER", math.inf)
    outline = [[10, 10], [13, 10], [13, 13], [10, 13]]
    assert estimate(_readings((3.0, 4.0)), outline, "g") is None


def test_a_room_with_no_inside_gives_no_answer() -> None:
    assert estimate(_readings((1.0, 1.0)), [[0, 0], [4, 0], [2, 0]], "g") is None


def _outside_square(at: tuple[float, float]) -> list[Reading]:
    """Exact distances to ``at``, from receivers in a 4 x 4 m room's corners."""
    return _readings(at, [(0.2, 0.2), (3.8, 0.2), (3.8, 3.8), (0.2, 3.8)])


SMALL = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]


def test_distances_pointing_outside_the_room_give_no_circle() -> None:
    """A phone 0.8 m through the wall is not drawn inside it (#1077)."""
    assert estimate(_outside_square((-0.8, 2.0)), SMALL, "g") is None
    # Nor with every distance reading short as well: only their pattern counts.
    corners = [(0.2, 0.2), (3.8, 0.2), (3.8, 3.8), (0.2, 3.8)]
    assert estimate(_readings((-0.6, 2.0), corners, 0.8), SMALL, "g") is None
    # One just inside the wall still is.
    assert estimate(_outside_square((0.3, 2.0)), SMALL, "g") is not None


def test_a_circle_is_let_go_less_readily_than_it_is_started() -> None:
    readings = _outside_square((-0.8, 1.5))
    assert estimate(readings, SMALL, "g") is None
    assert estimate(readings, SMALL, "g", shown=True) is not None


def test_an_outline_with_very_many_corners_is_thinned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sizes: list[int] = []

    def spy(room: list[list[float]], x: float, z: float) -> bool:
        sizes.append(len(room))
        return contains(room, x, z)

    monkeypatch.setattr(plan_position, "contains", spy)
    around = [
        [3 + 3 * math.cos(i * math.tau / 2000), 3 + 3 * math.sin(i * math.tau / 2000)]
        for i in range(2000)
    ]
    estimate(_readings((2.0, 2.0)), around, "g")
    assert sizes and max(sizes) <= 64


def test_thinning_keeps_the_rooms_shape() -> None:
    """A long wall drawn in many short pieces: the far corner stays."""
    wall = [[0.2 * i, 0.0] for i in range(65)]
    thinned = plan_position._thinned([*wall, [6.4, 8.0]])  # noqa: SLF001
    assert thinned == [[0.0, 0.0], [12.8, 0.0], [6.4, 8.0]]


def test_a_very_large_room_still_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its grid has no point as close outside it as the check looks (#1077)."""
    monkeypatch.setattr(plan_position, "_NO_BETTER", math.inf)
    hall = [[0, 0], [120, 0], [120, 120], [0, 120]]
    assert estimate(_readings((3.0, 3.0)), hall, "g") is not None
