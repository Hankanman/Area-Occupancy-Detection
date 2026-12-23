"""Where in a room a device is, from receiver distances (#1077)."""

from __future__ import annotations

import math

import pytest

from custom_components.area_occupancy.data import plan_position
from custom_components.area_occupancy.data.plan_links import contains
from custom_components.area_occupancy.data.plan_position import (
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


@pytest.mark.parametrize(
    "outline",
    [
        # A U: the doubt's middle falls in its notch.
        [[0, 0], [6, 0], [6, 5], [4, 5], [4, 1], [2, 1], [2, 5], [0, 5]],
        # A room nowhere near the spot the distances point at.
        [[10, 10], [13, 10], [13, 13], [10, 13]],
    ],
    ids=["concave", "elsewhere"],
)
def test_the_answer_stays_in_the_room(
    outline: list[list[float]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Answer however unsure, so there is always a centre to check.
    monkeypatch.setattr(plan_position, "_NO_BETTER", math.inf)
    found = estimate(_readings((3.0, 4.0)), outline, "g")
    assert found is not None
    assert contains(outline, found.x, found.z)


def test_a_room_with_no_inside_gives_no_answer() -> None:
    assert estimate(_readings((1.0, 1.0)), [[0, 0], [4, 0], [2, 0]], "g") is None
