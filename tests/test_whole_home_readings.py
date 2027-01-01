"""Tests for how the whole-home model reads the home, live and recorded."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.config import PersonConfig
from custom_components.area_occupancy.data.entity_type import (
    NUMERIC_INPUT_TYPES,
    EntityType,
    InputType,
)
from custom_components.area_occupancy.data.purpose import AreaPurpose
from custom_components.area_occupancy.health.monitor import stuck_active_threshold
from custom_components.area_occupancy.whole_home.decision import ON_LEVEL
from custom_components.area_occupancy.whole_home.home import (
    HomeFollower,
    HomeLayout,
    LayoutPerson,
    LayoutRoom,
    LayoutSensor,
    _people,
    _sensor,
    _sleeps_unseen,
    _unseen,
    asleep,
)
from custom_components.area_occupancy.whole_home.learned import Learned
from custom_components.area_occupancy.whole_home.model import Did
from custom_components.area_occupancy.whole_home.readings import (
    SensorReader,
    UsualRange,
    reader_for,
)
from custom_components.area_occupancy.whole_home.recorder import replay, usual_ranges
from custom_components.area_occupancy.whole_home.values import (
    BLIPPED,
    CHANGED,
    DIRECTIONS,
    NUMERIC_KINDS,
    STEADY,
    StartingValues,
    load_starting_values,
)
from homeassistant.core import HomeAssistant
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
            LayoutRoom("Hall", "passageway", (LayoutSensor(HALL, "motion"),)),
            LayoutRoom("Lounge", "social", (LayoutSensor(LOUNGE, "motion"),)),
            LayoutRoom("Bedroom", "sleeping", (LayoutSensor(BED, "motion"),)),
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


def test_a_custom_sensor_says_what_on_is() -> None:
    """Its own states, not the usual ones."""
    reader = reader_for("custom_binary", on_states={"cooking"})
    _took(reader, "cooking")
    assert _took(reader) == Did(1, STEADY)
    assert _took(reader, "on") == Did(1, CHANGED)


def test_every_numeric_kind_is_read_as_a_number() -> None:
    """The model's list and AOD's are kept in two places."""
    assert {kind.value for kind in NUMERIC_INPUT_TYPES} == NUMERIC_KINDS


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
    ("states", "says"),
    [
        ({}, None),
        ({SLEEP: "unavailable"}, None),
        ({SLEEP: "80"}, True),
        ({SLEEP: "20"}, False),
        ({SLEEP: "20", "binary_sensor.in_bed": "on"}, True),
        ({"binary_sensor.in_bed": "off"}, False),
    ],
)
def test_asleep(states: dict[str, str], says: bool | None) -> None:
    """Any sleep sensor that can be read may say so."""
    person = LayoutPerson(sleep=(SLEEP, "binary_sensor.in_bed"), asleep_at=75)
    assert asleep(person, states) is says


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
    # Only one can share Ana's.
    assert bedrooms(["person.bo", "person.cy", "person.di"]) == [
        {0},
        {0, 1, 2},
        {1, 2},
        {1, 2},
    ]
    assert _people([ana], [], ids, purposes)[0].whereabouts == "device_tracker.ana"


def test_someone_whose_bedroom_is_not_set_up() -> None:
    """They sleep in the unseen one, not in somebody else's."""
    people = [
        PersonConfig(ANA, [SLEEP], "bed_1"),
        PersonConfig("person.bo", ["sensor.bo_sleep"], "loft"),
    ]
    found = _people(people, [], ["bed_1", "lounge"], ["sleeping", "social", "sleeping"])
    assert [set(person.bedrooms) for person in found] == [{0}, {2}]


def _sleepers(
    homes: list[str], others: list[str], ids: list[str], purposes: list[str]
) -> tuple[list[str], list[set[int]]]:
    """The unseen rooms, and where each person may sleep."""
    set_up = [
        PersonConfig(f"person.{index}", [SLEEP], home)
        for index, home in enumerate(homes)
    ]
    unseen = _unseen(purposes, bedroom=_sleeps_unseen(set_up, others, ids, purposes))
    people = _people(set_up, others, ids, [*purposes, *unseen])
    return unseen, [set(person.bedrooms) for person in people]


def test_nobody_joins_a_full_bedroom() -> None:
    """Only the one with a single sleeper has a place."""
    ids, purposes = ["bed_1", "bed_2", "lounge"], ["sleeping", "sleeping", "social"]
    homes, others = ["bed_1", "bed_1", "bed_2"], ["person.di", "person.ed"]
    unseen, sleep = _sleepers(homes, others, ids, purposes)
    assert unseen[0] == "sleeping"
    assert sleep == [{0}, {0}, {1}, {1, 3}, {3}]


#: A home with one bedroom set up, and a room of every other kind.
ONE_BEDROOM = ["sleeping", "social", "food_prep", "bathroom", "passageway"]
ONE_BEDROOM_IDS = ["bed_1", "lounge", "kitchen", "bath", "hall"]


@pytest.mark.parametrize(
    ("set_up", "others", "unseen", "sleep"),
    [
        # A couple, one of them set up: nobody needs another bedroom.
        (["bed_1"], ["person.bo"], [], [{0}, {0}]),
        # Four can't sleep in it: one may share, the rest are elsewhere.
        (
            ["bed_1"],
            ["person.bo", "person.cy", "person.di"],
            ["sleeping"],
            [{0}, {0, 5}, {5}, {5}],
        ),
        # Both who share it are set up, so nobody else sleeps there.
        (["bed_1", "bed_1"], ["person.cy"], ["sleeping"], [{0}, {0}, {5}]),
        # One says they sleep in a room that isn't set up, and so may others.
        (
            ["bed_1", "loft"],
            ["person.cy", "person.di"],
            ["sleeping"],
            [{0}, {5}, {0, 5}, {5}],
        ),
        # Nobody has said anything: two fit, and the rest are elsewhere.
        ([], ["person.bo", "person.cy"], [], [{0}, {0}]),
        (
            [],
            ["person.bo", "person.cy", "person.di"],
            ["sleeping"],
            [{0, 5}, {0, 5}, {5}],
        ),
        # Three who all say they share it do, and need no other.
        (["bed_1"] * 3, [], [], [{0}, {0}, {0}]),
        # Someone who sleeps in the lounge has no bedroom to share.
        (
            ["lounge", "bed_1"],
            ["person.cy", "person.di"],
            ["sleeping"],
            [{1}, {0}, {0, 5}, {5}],
        ),
    ],
)
def test_more_people_than_the_bedrooms_sleep(
    set_up: list[str], others: list[str], unseen: list[str], sleep: list[set[int]]
) -> None:
    """Those without a bedroom aren't all put in the only one (#1250)."""
    assert _sleepers(set_up, others, ONE_BEDROOM_IDS, ONE_BEDROOM) == (unseen, sleep)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("set_up", [True, False])
def test_an_empty_bedroom_clears_with_four_at_home(
    values: StartingValues, seed: int, set_up: bool
) -> None:
    """Someone leaves the only bedroom set up, and all four stay in (#1250)."""
    others = ["person.bo", "person.cy", "person.di"]
    ana = [PersonConfig(ANA, ["binary_sensor.ana_asleep"], "bed_1")]
    if not set_up:
        ana, others = [], [ANA, *others]
    unseen = _unseen(
        ONE_BEDROOM,
        bedroom=_sleeps_unseen(ana, others, ONE_BEDROOM_IDS, ONE_BEDROOM),
    )
    people = _people(ana, others, ONE_BEDROOM_IDS, [*ONE_BEDROOM, *unseen])
    rooms = [
        LayoutRoom(area, purpose, (LayoutSensor(f"binary_sensor.{area}", "motion"),))
        for area, purpose in zip(ONE_BEDROOM_IDS, ONE_BEDROOM, strict=True)
    ]
    start = NOW + timedelta(hours=4)
    follower = HomeFollower(
        HomeLayout(tuple(rooms), tuple(people), tuple(unseen)),
        values,
        Learned(),
        start,
        seed=seed,
    )
    for room in rooms:
        follower.saw(room.sensors[0].entity_id, "off", start)
    for person in people:
        follower.saw(person.whereabouts or "", "home", start)
    for minutes, area, state in (
        (20, "bed_1", "on"),
        (33, "hall", "on"),
        (33.5, "bed_1", "off"),
        (34, "hall", "off"),
    ):
        follower.saw(f"binary_sensor.{area}", state, start + timedelta(minutes=minutes))
    for minutes in range(40, 12 * 60, 5):
        occupied = follower.advance(start + timedelta(minutes=minutes))
    assert not occupied["bed_1"]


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
        follower = HomeFollower(only, values, Learned(), NOW)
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
    follower = HomeFollower(layout, values, Learned(), NOW)
    _walk(follower)
    # Asked once, long after: the steps between still count.
    occupied = follower.advance(NOW + timedelta(minutes=16))
    assert occupied["Lounge"]
    assert not occupied["Bedroom"]


def test_motion_turns_a_room_on_between_steps(
    values: StartingValues, layout: HomeLayout
) -> None:
    """A room doesn't wait for the next step to be occupied."""
    follower = HomeFollower(layout, values, Learned(), NOW)
    follower.saw(BED, "off", NOW)
    follower.saw(BED, "on", NOW + timedelta(seconds=5))
    assert follower.advance(NOW + timedelta(seconds=6))["Bedroom"]
    assert follower.probabilities == {}


DESK, RADAR = "binary_sensor.computer_in_use", "binary_sensor.study_radar"


@pytest.fixture(name="study")
def fixture_study(layout: HomeLayout) -> HomeLayout:
    """The home with a study: a radar, and a computer that is on while used."""
    sensors = (LayoutSensor(DESK, "mmwave"), LayoutSensor(RADAR, "mmwave"))
    return HomeLayout(
        (*layout.rooms, LayoutRoom("Study", "working", sensors)), layout.people
    )


@pytest.fixture(name="sure_nobody_is_home")
def fixture_sure_nobody_is_home() -> Iterator[None]:
    """A model that gives every room up, whatever the sensors do."""
    with patch.object(HomeFollower, "_step"):
        yield


def _sit_still(values: StartingValues, study: HomeLayout) -> HomeFollower:
    """Ana sits down at the computer, and the radar loses her after a minute."""
    follower = HomeFollower(study, values, Learned(), NOW)
    for entity_id in (DESK, RADAR):
        follower.saw(entity_id, "off", NOW)
        follower.saw(entity_id, "on", NOW + timedelta(minutes=1))
    follower.saw(ANA, "home", NOW + timedelta(minutes=1))
    follower.saw(RADAR, "off", NOW + timedelta(minutes=2))
    return follower


def _occupied(follower: HomeFollower, minutes: float) -> bool:
    """Whether the study is, that long in."""
    return follower.advance(NOW + timedelta(minutes=minutes))["Study"]


@pytest.mark.usefixtures("sure_nobody_is_home")
def test_one_sensor_going_off_does_not_clear_what_another_sees(
    values: StartingValues, study: HomeLayout
) -> None:
    """The room stays occupied while the computer is in use, and clears after."""
    follower = _sit_still(values, study)
    assert _occupied(follower, 60)
    assert follower.probability("Study") == ON_LEVEL
    follower.saw(DESK, "off", NOW + timedelta(minutes=60))
    assert _occupied(follower, 61)
    assert follower.probability("Study") == 0
    assert not _occupied(follower, 63)


def test_only_a_motion_sensor_says_someone_moves(
    values: StartingValues, study: HomeLayout
) -> None:
    """A presence sensor is on for someone sitting still as well (#1248)."""
    follower = HomeFollower(study, values, Learned(), NOW)
    for entity_id in (BED, RADAR):
        follower.saw(entity_id, "off", NOW)
        follower.saw(entity_id, "on", NOW + timedelta(seconds=5))
    follower.advance(NOW + timedelta(seconds=6))
    assert follower.moving("Bedroom")
    assert not follower.moving("Study")
    follower.saw(BED, "off", NOW + timedelta(seconds=10))
    assert follower.advance(NOW + timedelta(seconds=11))["Bedroom"]
    assert not follower.moving("Bedroom")
    # Nor one that has been on for too long to believe.
    follower.saw(BED, "on", NOW + timedelta(seconds=20))
    follower.advance(NOW + timedelta(days=3))
    assert not follower.moving("Bedroom")


@pytest.mark.usefixtures("sure_nobody_is_home")
@pytest.mark.parametrize("state", ["unavailable", "unknown"])
def test_a_sensor_that_dropped_out_holds_nothing(
    values: StartingValues, study: HomeLayout, state: str
) -> None:
    """It no longer says it's on."""
    follower = _sit_still(values, study)
    follower.saw(DESK, state, NOW + timedelta(minutes=10))
    assert not _occupied(follower, 15)


@pytest.mark.usefixtures("sure_nobody_is_home")
def test_a_stuck_sensor_lets_go(values: StartingValues, study: HomeLayout) -> None:
    """After as long as the health check allows one to be on."""
    follower = _sit_still(values, study)
    longest = stuck_active_threshold(InputType.MOTION, AreaPurpose.WORKING)
    assert longest is not None
    minutes = longest / timedelta(minutes=1)
    assert _occupied(follower, minutes)
    assert not _occupied(follower, minutes + 10)


@pytest.mark.usefixtures("sure_nobody_is_home")
@pytest.mark.parametrize(("hours", "held"), [(23, True), (25, False)])
def test_starting_again_does_not_free_a_stuck_sensor(
    values: StartingValues, study: HomeLayout, hours: int, held: bool
) -> None:
    """The model starts again every day, and has to know how long one was on.

    A restart in between writes the same state again.
    """
    began = NOW - timedelta(hours=hours)
    states = {
        DESK: [
            (began - timedelta(days=1), "on"),
            (began - timedelta(hours=1), "off"),
            (began, "on"),
            (began + timedelta(hours=2), "on"),
        ],
        RADAR: [(began, "off")],
        ANA: [(began, "home")],
    }
    assert _occupied(replay(study, states, NOW, values), 0) is held


@pytest.mark.usefixtures("sure_nobody_is_home")
@pytest.mark.parametrize(
    ("whereabouts", "away", "held"),
    [
        ("home", "off", True),
        ("unknown", "off", True),
        ("not_home", "off", False),
        ("Work", "off", False),
        ("home", "on", False),
    ],
)
def test_nothing_is_held_while_everyone_is_out(
    values: StartingValues, study: HomeLayout, whereabouts: str, away: str, held: bool
) -> None:
    """A computer left on doesn't keep an empty home's study occupied."""
    switch = "input_boolean.away"
    follower = _sit_still(values, HomeLayout(study.rooms, study.people, away=switch))
    assert _occupied(follower, 10)
    follower.saw(switch, away, NOW + timedelta(minutes=11))
    follower.saw(ANA, whereabouts, NOW + timedelta(minutes=11))
    assert _occupied(follower, 20) is held


@pytest.mark.usefixtures("sure_nobody_is_home")
def test_someone_without_a_phone_may_be_home(
    values: StartingValues, study: HomeLayout
) -> None:
    """A child set up in AOD has a person entity, which can't say."""
    child = LayoutPerson(whereabouts="person.bo")
    follower = _sit_still(values, HomeLayout(study.rooms, (*study.people, child)))
    follower.saw(ANA, "not_home", NOW + timedelta(minutes=11))
    follower.saw("person.bo", "unknown", NOW + timedelta(minutes=11))
    assert _occupied(follower, 20)


@pytest.mark.usefixtures("sure_nobody_is_home")
def test_a_home_nobody_can_be_located_in_is_not_empty(
    values: StartingValues, study: HomeLayout
) -> None:
    """Without phones nobody is known to be out."""
    follower = _sit_still(values, HomeLayout(study.rooms, (LayoutPerson(),)))
    assert _occupied(follower, 30)


def test_a_long_gap_is_not_made_up(values: StartingValues, layout: HomeLayout) -> None:
    """After a day's sleep the model takes minutes of steps, not thousands."""
    follower = HomeFollower(layout, values, Learned(), NOW)
    with patch.object(follower, "_step") as step:
        follower.advance(NOW + timedelta(days=1))
    assert step.call_count == 20


def test_replay_ends_where_living_it_did(
    values: StartingValues, layout: HomeLayout
) -> None:
    """An evening in the lounge, then hours asleep without a sound."""
    start = NOW - timedelta(hours=12)
    before = NOW - timedelta(days=2)
    states = {
        HALL: [(before, "off")],
        LOUNGE: [(before, "off")],
        BED: [(before, "off")],
        ANA: [(NOW - timedelta(days=3), "not_home"), (before, "home")],
        SLEEP: [(before, "0")],
    }
    for minutes, entity_id, state in (
        (5, LOUNGE, "on"),
        (6, LOUNGE, "off"),
        (60, LOUNGE, "on"),
        (61, HALL, "on"),
        (62, BED, "on"),
        (62, HALL, "off"),
        (63, LOUNGE, "off"),
        (64, BED, "off"),
        (90, SLEEP, "90"),
    ):
        states[entity_id].append((start + timedelta(minutes=minutes), state))
    live = HomeFollower(layout, values, Learned(), start)
    changes = sorted(
        (max(at, start), at, entity_id, state)
        for entity_id, entity_states in states.items()
        for at, state in entity_states
    )
    for tick in range(12 * 360 + 1):
        now = start + timedelta(seconds=10 * tick)
        while changes and changes[0][0] <= now:
            at, _, entity_id, state = changes.pop(0)
            live.saw(entity_id, state, at)
        occupied = live.advance(now)
    replayed = replay(layout, states, NOW, values)
    assert replayed.probabilities == live.probabilities
    assert replayed.advance(NOW) == occupied
    assert occupied == {"Hall": False, "Lounge": False, "Bedroom": True}


def test_a_clock_set_back_does_not_stop_the_model(
    values: StartingValues, layout: HomeLayout
) -> None:
    """It carries on from the new time, not an hour later."""
    follower = HomeFollower(layout, values, Learned(), NOW)
    follower.advance(NOW + timedelta(minutes=5))
    back = NOW - timedelta(hours=1)
    follower.advance(back)
    with patch.object(follower, "_step") as step:
        follower.advance(back + timedelta(minutes=5))
    assert step.call_count == 10


def test_an_appliance_that_says_what_it_does(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> None:
    """Its configured states are on too; standby is not."""
    area = next(iter(coordinator.areas.values()))
    entity = next(iter(area.entities.entities.values()))
    entity.type = EntityType(InputType.APPLIANCE, active_states=["running", "standby"])
    on_states = _sensor(coordinator, entity).on_states
    assert {"on", "running"} <= on_states
    assert "standby" not in on_states


def test_ranges_come_from_numeric_sensors_only() -> None:
    """A sensor with too few readings has none."""
    room = LayoutRoom(
        "Study",
        "working",
        (
            LayoutSensor("sensor.power", "power"),
            LayoutSensor("sensor.new", "power"),
            LayoutSensor(BED, "motion"),
        ),
    )
    states = {
        "sensor.power": [(NOW, str(n)) for n in range(101)] + [(NOW, "unknown")],
        "sensor.new": [(NOW, "5")],
        BED: [(NOW, "on")] * 50,
    }
    assert usual_ranges(HomeLayout((room,), ()), states) == {
        "sensor.power": UsualRange(5, 95)
    }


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
    read = {sensor.entity_id: sensor.kind for sensor in layout.rooms[0].sensors}
    assert read
    assert set(read) <= set(area.entities.entities)
    assert set(read.values()) & {"motion", "mmwave"}
    assert "person.bo" in layout.entity_ids()
    assert "person.account" not in layout.entity_ids()

    # More people than the bedroom sleeps, so there must be another (#1250).
    area.config.purpose = AreaPurpose.SLEEPING.value
    one_bedroom = HomeLayout.of(coordinator)
    assert [room.purpose for room in one_bedroom.rooms].count("sleeping") == 1
    assert "sleeping" not in one_bedroom.unseen
    for extra in range(2):
        hass.states.async_set(
            f"person.extra_{extra}", "home", {"device_trackers": ["device_tracker.e"]}
        )
    crowded = HomeLayout.of(coordinator)
    assert crowded.unseen.count("sleeping") == 1
    unseen = len(crowded.rooms) + crowded.unseen.index("sleeping")
    assert crowded.people[-1].bedrooms == {unseen}

    left_out = next(iter(read))
    area.entities.entities[left_out].type.weight = 0
    now_read = HomeLayout.of(coordinator).rooms[0].sensors
    assert left_out not in {sensor.entity_id for sensor in now_read}
