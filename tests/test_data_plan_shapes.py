"""Room outlines that aren't rectangles (#931): what makes one valid."""

from __future__ import annotations

import pytest

from custom_components.area_occupancy.floor_plan.shapes import outline_problem, overlaps


def rect(x0: float, z0: float, x1: float, z1: float) -> list[list[float]]:
    return [[x0, z0], [x1, z0], [x1, z1], [x0, z1]]


# An L: a 6 x 5 rectangle with its bottom-right 3 x 2 corner cut out.
ELL = [[0, 0], [6, 0], [6, 3], [3, 3], [3, 5], [0, 5]]
# A T: a 7 m bar along the top with a 3 m stem down the middle.
TEE = [[0, 0], [7, 0], [7, 2], [5, 2], [5, 6], [2, 6], [2, 2], [0, 2]]


@pytest.mark.parametrize("shape", [ELL, TEE, ELL[::-1], TEE[::-1], rect(0, 0, 4, 3)])
def test_l_and_t_shapes_are_fine_whichever_way_they_run(
    shape: list[list[float]],
) -> None:
    assert outline_problem(shape) is None


def test_a_straight_run_through_a_corner_is_fine() -> None:
    # A corner on a straight wall: where a door's wall was split, say.
    assert outline_problem([[0, 0], [2, 0], [4, 0], [4, 3], [0, 3]]) is None


@pytest.mark.parametrize(
    ("shape", "problem"),
    [
        ([[0, 0], [4, 0]], "at least three corners"),
        ([[0, 0], [4, 0], [4, 0], [0, 3]], "same place"),
        ([[0, 0], [4, 0], [4, 0.05], [4, 3], [0, 3]], "at least 10 cm"),
        # A bow tie: two walls cross.
        ([[0, 0], [4, 3], [4, 0], [0, 3]], "cross"),
        # A wall that comes back along itself.
        ([[0, 0], [4, 0], [2, 0], [2, 3]], "cross"),
        # A corner touching a far wall, pinching the room in two.
        ([[0, 0], [4, 0], [4, 3], [2, 0], [0, 3]], "cross"),
        # Flat: every corner on one line, so no floor at all.
        ([[0, 0], [2, 0], [4, 0]], "cross"),
    ],
)
def test_broken_outlines_are_named(shape: list[list[float]], problem: str) -> None:
    found = outline_problem(shape)
    assert found is not None
    assert problem in found


def test_rooms_may_share_a_wall_or_part_of_one() -> None:
    assert not overlaps(rect(0, 0, 4, 3), rect(4, 0, 8, 3))  # a whole wall
    assert not overlaps(rect(0, 0, 4, 3), rect(4, 1, 6, 2))  # part of one
    assert not overlaps(rect(0, 0, 4, 3), rect(4, 3, 6, 5))  # a corner
    # The L's missing corner, filled by another room.
    assert not overlaps(ELL, rect(3, 3, 6, 5))
    assert not overlaps(ELL[::-1], rect(3, 3, 6, 5)[::-1])


@pytest.mark.parametrize(
    "other",
    [
        rect(3, 0, 7, 3),  # half over the room
        rect(1, 1, 2, 2),  # inside it
        rect(-1, -1, 9, 9),  # all round it
        rect(0, 0, 4, 3),  # the same room again
        rect(2, 0, 6, 3),  # sharing the top and bottom walls' lines
        [[2, -1], [3, 4], [5, -1]],  # a wedge through it, no corner inside
    ],
)
def test_overlaps_are_found(other: list[list[float]]) -> None:
    assert overlaps(rect(0, 0, 4, 3), other)
    assert overlaps(other, rect(0, 0, 4, 3))


def test_overlap_is_exact_however_thin_or_whichever_way_round() -> None:
    # A sliver a millimetre wide at most: probing a fixed step in from each
    # wall can land outside it, so the test has to be exact (#980).
    sliver = [[0, 0], [5, 4.998], [2.501, 2.5]]
    assert outline_problem(sliver) is None
    assert overlaps(sliver, sliver)
    assert overlaps(sliver, sliver[::-1])
    assert overlaps(sliver, rect(2, 1, 3, 3))
    assert not overlaps(sliver, rect(3, 0, 5, 1))
    # The same room wound the other way, and a wall shared both ways round.
    room = rect(0, 0, 4, 3)
    assert overlaps(room, room[::-1])
    for one, two in [(room, rect(4, 0, 8, 3)), (room[::-1], rect(4, 0, 8, 3))]:
        assert not overlaps(one, two)
        assert not overlaps(one, two[::-1])


def test_an_overlap_names_the_other_room() -> None:
    problem = outline_problem(
        ELL, [("Hall", rect(6, 0, 8, 3)), ("Store", rect(4, 2, 5, 4))]
    )
    assert problem == "It overlaps Store"
    # The cut-out corner is free for another room.
    assert outline_problem(ELL, [("Store", rect(3.5, 3.5, 5, 5))]) is None


def test_millimetres_decide_not_floating_point() -> None:
    # 0.1 + 0.2 isn't 0.3 in floating point; to the millimetre it is.
    assert not overlaps(rect(0, 0, 0.1 + 0.2, 3), rect(0.3, 0, 1, 3))
    assert overlaps(rect(0, 0, 0.301, 3), rect(0.3, 0, 1, 3))
