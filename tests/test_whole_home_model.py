"""Tests for the whole-home model: its values, the model and the on/off rule."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from custom_components.area_occupancy.data.purpose import AreaPurpose
from custom_components.area_occupancy.whole_home.decision import (
    CLEAR_AFTER,
    ON_LEVEL,
    RoomDecision,
)
from custom_components.area_occupancy.whole_home.model import (
    Did,
    ModelPerson,
    ModelRoom,
    PersonReading,
    WholeHomeModel,
)
from custom_components.area_occupancy.whole_home.values import (
    CHANGED,
    DAY_PARTS,
    DIRECTIONS,
    NUMERIC_KINDS,
    PLACES,
    STEADY,
    StartingValues,
    load_starting_values,
    place_kind,
)
from homeassistant.util import dt as dt_util

NOW = datetime(2027, 1, 4, 12, tzinfo=dt_util.UTC)
MIDDAY = DAY_PARTS[12]
NIGHT = DAY_PARTS[2]


@pytest.fixture(name="values", scope="module")
def fixture_values() -> StartingValues:
    """The shipped starting values."""
    return load_starting_values()


def _home(
    values: StartingValues, people: int = 1, *, seed: int = 0, bedroom: int = 2
) -> WholeHomeModel:
    """A hall, a living room and a bedroom, with a motion sensor in each."""
    rooms = [
        ModelRoom(purpose, (("motion", values.sensor_odds("motion", purpose)),))
        for purpose in ("passageway", "social", "sleeping")
    ]
    return WholeHomeModel(
        values, rooms, [ModelPerson(frozenset({bedroom}))] * people, seed=seed
    )


QUIET = [[Did(0, STEADY)]] * 3


def _motion_in(room: int) -> list[list[Did | None]]:
    """Motion coming on in one room, nothing in the others."""
    return [[Did(0, CHANGED if i == room else STEADY)] for i in range(3)]


def test_every_purpose_has_odds(values: StartingValues) -> None:
    """Each purpose a room can have gets odds that add up, seen or not."""
    for purpose in AreaPurpose:
        assert values.room_changes(purpose).sum(axis=2) == pytest.approx(1)
        odds = values.sensor_odds("motion", purpose)
        assert odds is not None
        assert odds.sum(axis=2) == pytest.approx(1)
        assert (odds > 0).all()


def test_unknown_sensor_kind_has_no_odds(values: StartingValues) -> None:
    """A kind the invented houses don't have says nothing yet."""
    assert values.sensor_odds("sound_pressure", "social") is None


def test_place_kinds() -> None:
    """A room is its purpose to most people, and their own bedroom to one."""
    assert PLACES[place_kind("sleeping", own_bedroom=False)] == "sleeping"
    assert PLACES[place_kind("sleeping", own_bedroom=True)] == "own_bed"
    assert PLACES[place_kind("relaxing", own_bedroom=False)] == "social"
    assert PLACES[place_kind("garden", own_bedroom=False)] == "elsewhere"


def test_movement_adds_up(values: StartingValues) -> None:
    """Everyone is somewhere after each step."""
    kinds = np.array([0, 2, 5, 10, 11])
    places = np.array([*kinds, *kinds + len(PLACES)])
    for visitor in (False, True):
        odds = values.movement(places, visitor=visitor)
        assert odds.shape == (6, 10, 10)
        assert odds.sum(axis=2) == pytest.approx(1)
        assert (odds >= 0).all()


def test_one_person_is_followed(values: StartingValues) -> None:
    """Someone seen in the hall and then the living room has left the hall."""
    home = _home(values)
    at_home = [PersonReading(home=True)]
    for _ in range(20):
        home.step(QUIET, at_home, MIDDAY)
    home.step(_motion_in(0), at_home, MIDDAY)
    for _ in range(4):
        seen = home.step(_motion_in(1), at_home, MIDDAY)
    assert seen[1] > 0.9
    assert seen[0] < 0.2
    assert seen[2] < 0.2


def test_nobody_home_empties_the_rooms(values: StartingValues) -> None:
    """With everyone's phone away and no movement, no room is likely occupied."""
    home = _home(values, people=2)
    for _ in range(120):
        seen = home.step(QUIET, [PersonReading(home=False)] * 2, MIDDAY)
    assert (seen < 0.1).all()


def test_someone_asleep_stays_in_bed(values: StartingValues) -> None:
    """A sleep sensor keeps its owner's quiet bedroom on for hours.

    Never certain: a model that has only just started can't rule out that
    they're asleep in another room.
    """
    home = _home(values)
    home.step(_motion_in(2), [PersonReading(home=True)], NIGHT)
    for _ in range(600):
        seen = home.step(QUIET, [PersonReading(home=True, asleep=True)], NIGHT)
    assert seen[2] > ON_LEVEL
    assert (seen[:2] < ON_LEVEL).all()


def test_no_single_event_is_proof(values: StartingValues) -> None:
    """What never happened in the invented houses isn't impossible in a real one."""
    for purpose in AreaPurpose:
        kinds = tuple(
            (kind, odds)
            for kind in sorted({kind for kind, _ in values.sensors} - NUMERIC_KINDS)
            if (odds := values.sensor_odds(kind, purpose)) is not None
        )
        home = WholeHomeModel(values, [ModelRoom(purpose, kinds)], [ModelPerson()])
        for (kind, _), says in zip(kinds, home._log_odds[0], strict=True):  # noqa: SLF001
            assert says is not None
            most = np.exp(np.ptp(says, axis=1)).max()
            assert most < 31_000, (purpose, kind)


def test_same_seed_same_answer(values: StartingValues) -> None:
    """Two runs with one seed agree exactly, so a report can be replayed."""
    first, second = _home(values, seed=4), _home(values, seed=4)
    for step in range(30):
        did = _motion_in(step % 3)
        one = first.step(did, [PersonReading(home=True)], MIDDAY)
        two = second.step(did, [PersonReading(home=True)], MIDDAY)
        assert (one == two).all()


def test_no_answers_at_all(values: StartingValues) -> None:
    """Dead sensors, no odds, nobody set up: still a probability for each room."""
    rooms = [
        ModelRoom("social", (("motion", None), ("door", None))),
        ModelRoom("garden"),
    ]
    home = WholeHomeModel(values, rooms, [])
    for _ in range(50):
        seen = home.step([[None, Did(0, CHANGED)], []], [], MIDDAY)
    assert seen.shape == (2,)
    assert ((seen >= 0) & (seen <= 1)).all()


def test_a_long_contradiction_stays_finite(values: StartingValues) -> None:
    """A sensor that flaps all day while everyone is out can't break the sums."""
    home = _home(values, people=3)
    for step in range(3000):
        seen = home.step(
            _motion_in(step % 3), [PersonReading(home=False, asleep=False)] * 3, MIDDAY
        )
    assert np.isfinite(seen).all()


def test_a_reading_is_evidence(values: StartingValues) -> None:
    """A jump in power says the study is in use; a steady low reading doesn't."""
    odds = values.sensor_odds("power", "working")
    low_and_level, high_and_rising = 1, 4 * DIRECTIONS + 2
    seen = {}
    for symbol in (low_and_level, high_and_rising):
        home = WholeHomeModel(
            values,
            [ModelRoom("working", (("power", odds),)), ModelRoom("social")],
            [ModelPerson()],
        )
        for _ in range(10):
            seen[symbol] = home.step(
                [[Did(0, symbol)], []], [PersonReading(home=True)], MIDDAY
            )
    assert seen[high_and_rising][0] > seen[low_and_level][0] + 0.2


def test_a_bad_step_changes_nothing(values: StartingValues) -> None:
    """A step that can't be read is refused before any guess moves."""
    home, other = _home(values, seed=2), _home(values, seed=2)
    at_home = [PersonReading(home=True)]
    for model in (home, other):
        for step in range(20):
            model.step(_motion_in(step % 3), at_home, MIDDAY)
    with pytest.raises(ValueError):
        home.step(QUIET[:2], at_home, MIDDAY)
    with pytest.raises(IndexError):
        home.step([[Did(0, 9)]] * 3, at_home, MIDDAY)
    for step in range(20):
        did = _motion_in(step % 3)
        one, two = (model.step(did, at_home, MIDDAY) for model in (home, other))
        assert (one == two).all()


def _after(seconds: float) -> datetime:
    return NOW + timedelta(seconds=seconds)


def test_a_sensor_turns_its_room_on_at_once() -> None:
    """Motion is enough by itself, for a minute and then the wait."""
    room = RoomDecision()
    assert not room.update(0.0, NOW, None)
    assert room.update(0.0, NOW, NOW)
    assert room.update(0.0, _after(59), NOW)
    assert room.update(0.0, _after(179), NOW)
    assert not room.update(0.0, _after(180), NOW)


def test_a_sensor_that_is_on_holds_its_room() -> None:
    """However sure the model is, and then for the usual wait."""
    room = RoomDecision()
    assert room.update(0.0, NOW, NOW, sensor_on=True)
    assert room.update(0.0, _after(3600), NOW, sensor_on=True)
    assert room.sensed
    assert room.update(0.0, _after(3720), NOW)
    assert not room.sensed
    assert not room.update(0.0, _after(3721), NOW)


def test_a_room_clears_only_after_staying_low() -> None:
    """A dip doesn't clear a room; in between the levels nothing changes."""
    room = RoomDecision()
    assert not room.update(0.4, NOW, None)
    assert room.update(0.5, _after(10), None)
    assert room.update(0.06, _after(20), None)
    assert room.update(0.01, _after(30), None)
    assert room.update(0.06, _after(120), None)
    assert room.update(0.01, _after(240), None)
    assert not room.update(0.01, _after(250), None)
    assert not room.update(0.4, _after(260), None)


def test_a_passageway_needs_less() -> None:
    """The model is never sure of a hallway, so it turns on, and clears, at 10%."""
    hall = RoomDecision(passageway=True)
    assert hall.update(0.1, NOW, None)
    assert hall.update(0.09, _after(10), None)
    assert not hall.update(0.09, _after(130), None)


def test_a_clock_set_back_does_not_hold_a_room() -> None:
    """A time in the future is no reason to stay on."""
    room = RoomDecision()
    assert room.update(0.9, NOW, None)
    assert not room.update(0.0, NOW - CLEAR_AFTER, NOW)
