"""Tests for how the whole-home model reads the home, live and recorded."""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import Mock, patch

import pytest

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.config import PersonConfig
from custom_components.area_occupancy.whole_home.home import (
    HomeFollower,
    HomeLayout,
    LayoutPerson,
    LayoutRoom,
    _asleep,
    _people,
    _unseen,
)
from custom_components.area_occupancy.whole_home.model import Did
from custom_components.area_occupancy.whole_home.readings import (
    SensorReader,
    UsualRange,
    reader_for,
)
from custom_components.area_occupancy.whole_home.recorder import (
    async_read_states,
    replay,
    usual_ranges,
)
from custom_components.area_occupancy.whole_home.values import (
    BLIPPED,
    CHANGED,
    DIRECTIONS,
    STEADY,
    StartingValues,
    load_starting_values,
)
from homeassistant.core import HomeAssistant, State
from homeassistant.util import dt as dt_util

NOW = datetime(2027, 1, 4, 12, tzinfo=dt_util.UTC)
HALL, LOUNGE, BED = (
    f"binary_sensor.{room}_motion" for room in ("hall", "lounge", "bed")
)
ANA = "person.ana"
SLEEP = "sensor.ana_sleep_confidence"


@pytest.fixture(name="values", scope="module")
def fixture_values() -> StartingValues:
    """The shipped starting values."""
    return load_starting_values()


@pytest.fixture(name="layout")
def fixture_layout() -> HomeLayout:
    """A hall, a lounge and a bedroom, and Ana, who sleeps in the last."""
    return HomeLayout(
        (
            LayoutRoom("Hall", "passageway", ((HALL, "motion"),)),
            LayoutRoom("Lounge", "social", ((LOUNGE, "motion"),)),
            LayoutRoom("Bedroom", "sleeping", ((BED, "motion"),)),
        ),
        (LayoutPerson(frozenset({2}), ANA, (SLEEP,), 75),),
    )


def _took(reader: SensorReader, *states: str) -> Did | None:
    """What a reader makes of a step in which these states came."""
    for state in states:
        reader.saw(state)
    return reader.take()


def test_an_on_off_sensor() -> None:
    """Steady, changed, changed and back, and not known."""
    reader = reader_for("motion")
    assert _took(reader) is None
    assert _took(reader, "off") is None  # it was not known before
    assert _took(reader) == Did(0, STEADY)
    assert _took(reader, "on") == Did(0, CHANGED)
    assert _took(reader) == Did(1, STEADY)
    assert _took(reader, "off", "on") == Did(1, BLIPPED)
    assert _took(reader, "unavailable") is None
    assert _took(reader, "on") is None


@pytest.mark.parametrize(
    ("state", "on"),
    [("playing", 1), ("paused", 0), ("open", 1), ("closed", 0), ("unlocked", 1)],
)
def test_what_counts_as_on(state: str, on: int) -> None:
    """Each kind of sensor has its own word for on."""
    reader = reader_for("media")
    _took(reader, state)
    assert _took(reader) == Did(on, STEADY)


def test_a_button_is_pressed_when_its_state_moves() -> None:
    """Its first state is a press from before."""
    reader = reader_for("button")
    assert _took(reader, "2027-01-01T08:00:00+00:00") == Did(0, STEADY)
    assert _took(reader, "unavailable", "2027-01-01T08:00:00+00:00") == Did(0, STEADY)
    assert _took(reader, "2027-01-04T12:00:00+00:00") == Did(0, BLIPPED)
    assert _took(reader) == Did(0, STEADY)


def test_a_number_speaks_only_with_a_new_reading() -> None:
    """Its level in the usual range, and which way it went."""
    reader = reader_for("power", UsualRange(0, 100))
    assert _took(reader, "5") == Did(0, 0 * DIRECTIONS + 1)
    assert _took(reader) is None
    assert _took(reader, "5") is None
    assert _took(reader, "90") == Did(0, 4 * DIRECTIONS + 2)
    assert _took(reader, "88") == Did(0, 4 * DIRECTIONS + 1)
    assert _took(reader, "unknown", "nan", "inf") is None
    assert _took(reader, "20") == Did(0, 1 * DIRECTIONS + 0)
    # Without a usual range a reading can't be placed.
    assert _took(reader_for("power"), "5") is None


def test_usual_range() -> None:
    """The 5th to 95th percentile, from enough readings."""
    assert UsualRange.of([1.0] * 19) is None
    usual = UsualRange.of([float(n) for n in range(101)])
    assert usual == UsualRange(5, 95)
    assert usual.place(50) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("states", "asleep"),
    [
        ({}, None),
        ({SLEEP: "unavailable"}, None),
        ({SLEEP: "80"}, True),
        ({SLEEP: "20"}, False),
        ({SLEEP: "20", "binary_sensor.in_bed": "on"}, True),
        ({"binary_sensor.in_bed": "off"}, False),
    ],
)
def test_asleep(states: dict[str, str], asleep: bool | None) -> None:
    """Any sleep sensor that can be read may say so."""
    person = LayoutPerson(sleep=(SLEEP, "binary_sensor.in_bed"), asleep_at=75)
    assert _asleep(person, states) is asleep


def test_who_lives_here() -> None:
    """Those set up, then Home Assistant's, then one for each bedroom left."""
    ana = PersonConfig(ANA, [SLEEP], "bed_1", device_tracker="device_tracker.ana")
    ids = ["bed_1", "bed_2", "bed_3", "lounge"]
    purposes = ["sleeping"] * 3 + ["social"]

    def bedrooms(others: list[str]) -> list[set[int]]:
        people = _people([ana], others, ids, purposes)
        return [set(person.bedrooms) for person in people]

    assert bedrooms([]) == [{0}, {1}, {2}]
    # Bo may sleep anywhere, so one bedroom fewer needs someone.
    assert bedrooms([ANA, "person.bo"]) == [{0}, {0, 1, 2}, {1}]
    assert bedrooms(["person.bo", "person.cy", "person.di"]) == [{0}] + [{0, 1, 2}] * 3
    assert _people([ana], [], ids, purposes)[0].whereabouts == "device_tracker.ana"


def test_someone_whose_bedroom_is_not_set_up() -> None:
    """They sleep in the unseen one, not in somebody else's."""
    people = [
        PersonConfig(ANA, [SLEEP], "bed_1"),
        PersonConfig("person.bo", ["sensor.bo_sleep"], "loft"),
    ]
    found = _people(people, [], ["bed_1", "lounge"], ["sleeping", "social", "sleeping"])
    assert [set(person.bedrooms) for person in found] == [{0}, {2}]


def test_the_rooms_nobody_set_up() -> None:
    """Each kind every home has, unless it is there."""
    assert _unseen(["social"], bedroom=False) == [
        "sleeping",
        "food_prep",
        "bathroom",
        "passageway",
    ]
    whole = ["sleeping", "relaxing", "food_prep", "bathroom", "passageway"]
    assert _unseen(whole, bedroom=False) == []
    assert _unseen(whole, bedroom=True) == ["sleeping"]


def test_a_person_in_no_known_room_is_not_in_the_lounge(
    values: StartingValues, layout: HomeLayout
) -> None:
    """Someone home in a house where only the lounge is set up."""
    seen = []
    for unseen in ((), ("sleeping", "food_prep", "bathroom", "passageway")):
        only = HomeLayout(layout.rooms[1:2], (LayoutPerson(whereabouts=ANA),), unseen)
        follower = HomeFollower(only, values, {}, NOW)
        follower.saw(LOUNGE, "off", NOW)
        follower.saw(ANA, "home", NOW)
        for minute in range(1, 61):
            follower.advance(NOW + timedelta(minutes=minute))
        assert set(follower.probabilities) == {"Lounge"}
        seen.append(follower.probabilities["Lounge"])
    without, with_unseen = seen
    assert with_unseen < without / 2


def _walk(follower: HomeFollower) -> None:
    """Ana comes home, and goes through the hall to the lounge."""
    for entity_id, state in (
        (HALL, "off"),
        (LOUNGE, "off"),
        (BED, "off"),
        (ANA, "home"),
    ):
        follower.saw(entity_id, state, NOW)
    for minutes, entity_id, state in (
        (10, HALL, "on"),
        (10.5, LOUNGE, "on"),
        (11, HALL, "off"),
        (12, LOUNGE, "off"),
    ):
        follower.saw(entity_id, state, NOW + timedelta(minutes=minutes))


def test_someone_walks_through(values: StartingValues, layout: HomeLayout) -> None:
    """The room they stopped in stays occupied; the bedroom never was."""
    follower = HomeFollower(layout, values, {}, NOW)
    _walk(follower)
    # Asked once, long after: the steps between still count.
    occupied = follower.advance(NOW + timedelta(minutes=16))
    assert occupied["Lounge"]
    assert not occupied["Bedroom"]


def test_motion_turns_a_room_on_between_steps(
    values: StartingValues, layout: HomeLayout
) -> None:
    """A room doesn't wait for the next step to be occupied."""
    follower = HomeFollower(layout, values, {}, NOW)
    follower.saw(BED, "off", NOW)
    follower.saw(BED, "on", NOW + timedelta(seconds=5))
    assert follower.advance(NOW + timedelta(seconds=6))["Bedroom"]
    assert follower.probabilities == {}


def test_a_long_gap_is_not_made_up(values: StartingValues, layout: HomeLayout) -> None:
    """After a day's sleep the model takes minutes of steps, not thousands."""
    follower = HomeFollower(layout, values, {}, NOW)
    with patch.object(follower, "_step") as step:
        follower.advance(NOW + timedelta(days=1))
    assert step.call_count == 20


def test_replay_ends_where_living_it_did(
    values: StartingValues, layout: HomeLayout
) -> None:
    """The recorder's states give the answer the live ones gave."""
    start = NOW + timedelta(minutes=16) - timedelta(hours=12)
    states = {
        HALL: [(NOW - timedelta(days=2), "off")],
        LOUNGE: [(NOW - timedelta(days=2), "off")],
        BED: [(NOW - timedelta(days=2), "off")],
        ANA: [(NOW - timedelta(days=3), "not_home"), (NOW, "home")],
    }
    live = HomeFollower(layout, values, {}, start)
    for entity_id, entity_states in states.items():
        live.saw(entity_id, entity_states[0][1], start)
    live.saw(ANA, "home", NOW)
    for minutes, entity_id, state in (
        (10, HALL, "on"),
        (10.5, LOUNGE, "on"),
        (11, HALL, "off"),
        (12, LOUNGE, "off"),
    ):
        at = NOW + timedelta(minutes=minutes)
        states[entity_id].append((at, state))
        live.saw(entity_id, state, at)
    end = NOW + timedelta(minutes=16)
    occupied = live.advance(end)
    replayed = replay(layout, states, end, values)
    assert replayed.probabilities == live.probabilities
    assert replayed.advance(end) == occupied
    assert occupied["Lounge"]


def test_ranges_come_from_numeric_sensors_only() -> None:
    """A sensor with too few readings has none."""
    room = LayoutRoom(
        "Study",
        "working",
        (("sensor.power", "power"), ("sensor.new", "power"), (BED, "motion")),
    )
    states = {
        "sensor.power": [(NOW, str(n)) for n in range(101)] + [(NOW, "unknown")],
        "sensor.new": [(NOW, "5")],
        BED: [(NOW, "on")] * 50,
    }
    assert usual_ranges(HomeLayout((room,), ()), states) == {
        "sensor.power": UsualRange(5, 95)
    }


async def test_the_recorder_is_asked_for_every_state(
    hass: HomeAssistant, layout: HomeLayout
) -> None:
    """Buttons and numbers matter by every update, not only significant ones."""
    asked = Mock(return_value={HALL: [State(HALL, "on", last_updated=NOW)]})
    instance = Mock(async_add_executor_job=hass.async_add_executor_job)
    with (
        patch("homeassistant.helpers.recorder.get_instance", return_value=instance),
        patch(
            "homeassistant.components.recorder.history.get_significant_states", asked
        ),
    ):
        assert await async_read_states(hass, layout, NOW) == {HALL: [(NOW, "on")]}
        assert await async_read_states(hass, HomeLayout((), ()), NOW) == {}
    asked.assert_called_once()
    assert asked.call_args.args[3] == sorted([HALL, LOUNGE, BED, ANA, SLEEP])
    assert asked.call_args.kwargs == {"significant_changes_only": False}


def test_the_layout_is_what_aod_is_set_up_with(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """Every weighted sensor but sleep's, and the people who can be located."""
    hass.states.async_set(
        "person.bo", "home", {"device_trackers": ["device_tracker.b"]}
    )
    hass.states.async_set("person.account", "unknown", {"device_trackers": []})
    layout = HomeLayout.of(coordinator)
    assert [room.name for room in layout.rooms] == coordinator.get_area_names()
    area = next(iter(coordinator.areas.values()))
    read = dict(layout.rooms[0].sensors)
    assert read
    assert set(read) <= set(area.entities.entities)
    assert set(read.values()) & {"motion", "mmwave"}
    assert "person.bo" in layout.entity_ids()
    assert "person.account" not in layout.entity_ids()

    left_out = next(iter(read))
    area.entities.entities[left_out].type.weight = 0
    assert left_out not in dict(HomeLayout.of(coordinator).rooms[0].sensors)
