"""Tests for what the home teaches the whole-home model."""

from __future__ import annotations

from datetime import datetime, timedelta
import random
from typing import Any

import numpy as np
import pytest

from custom_components.area_occupancy.whole_home.home import (
    HomeFollower,
    HomeLayout,
    LayoutPerson,
    LayoutRoom,
    LayoutSensor,
)
from custom_components.area_occupancy.whole_home.learned import (
    STORE_KEY_PREFIX,
    Learned,
    LearnedSensor,
    LearnedStore,
)
from custom_components.area_occupancy.whole_home.learning import (
    _between,
    _codes,
    _Home,
    learn,
    symbols,
)
from custom_components.area_occupancy.whole_home.readings import UsualRange, reader_for
from custom_components.area_occupancy.whole_home.values import (
    CHANGED,
    STEP_SECONDS,
    StartingValues,
    load_starting_values,
)
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

NOW = datetime(2027, 1, 4, 12, tzinfo=dt_util.UTC)
STEP = timedelta(seconds=STEP_SECONDS)
MOTION, LAMP, FAN = "binary_sensor.motion", "switch.lamp", "switch.fan"
HALL = "binary_sensor.hall"
ANA, SLEEP = "person.ana", "sensor.ana_sleep"
type States = dict[str, list[tuple[datetime, str]]]


@pytest.fixture(name="values", scope="module")
def fixture_values() -> StartingValues:
    """The shipped starting values."""
    return load_starting_values()


@pytest.mark.parametrize("kind", ["motion", "button", "power"])
def test_days_are_read_as_they_would_be_live(kind: str) -> None:
    """Skipping the quiet steps gives what taking each one would."""
    chance = random.Random(kind)
    start, steps = NOW - timedelta(hours=2), 240
    words = {
        "motion": ["on", "off", "unavailable"],
        "button": ["a", "b", "unknown"],
        "power": ["1", "50", "99", "unknown"],
    }[kind]
    states = sorted(
        (
            start
            + timedelta(seconds=chance.choice([1, 30, 45]) * chance.randrange(-9, 240)),
            word,
        )
        for word in words * 20
    )
    usual = UsualRange(0, 100)
    reader, many = reader_for(kind, usual), symbols(kind)
    codes, waiting = [], list(states)
    for step in range(-1, steps):
        while waiting and waiting[0][0] <= start + STEP * (step + 1):
            reader.saw(waiting.pop(0)[1])
        did = reader.take()
        codes.append(2 * many if did is None else did.before * many + did.symbol)
    assert len(set(codes)) > 1
    read = _codes(reader_for(kind, usual), kind, states, start, steps)
    assert read.tolist() == codes[1:]


def _evenings(days: int) -> tuple[HomeLayout, States]:
    """A lounge used every evening: its lamp is on just then, its fan at random."""
    lounge = LayoutRoom(
        "Lounge",
        "social",
        (
            LayoutSensor(MOTION, "motion"),
            LayoutSensor(LAMP, "custom_binary"),
            LayoutSensor(FAN, "custom_binary"),
        ),
        beside=frozenset({"Hall"}),
    )
    hall = LayoutRoom("Hall", "passageway", (LayoutSensor(HALL, "motion"),))
    chance = random.Random(1)
    states: States = {MOTION: [], LAMP: [], FAN: [], HALL: []}
    begin = NOW - timedelta(days=days)
    for entity_id in states:
        states[entity_id].append((begin, "off"))
    for day in range(days):
        evening = begin + timedelta(days=day, hours=7)
        states[LAMP] += [(evening, "on"), (evening + timedelta(hours=4), "off")]
        for minute in range(0, 240, 3):
            at = evening + timedelta(minutes=minute, seconds=chance.randrange(60))
            states[MOTION] += [(at, "on"), (at + timedelta(seconds=40), "off")]
        for hour in range(0, 24, 2):
            at = begin + timedelta(days=day, hours=hour)
            states[FAN].append((at, chance.choice(["on", "off"])))
    return HomeLayout((lounge, hall), (LayoutPerson(),)), states


def test_a_lamp_teaches_the_model(values: StartingValues) -> None:
    """A lamp only on when someone is there comes to mean just that."""
    layout, states = _evenings(5)
    learned = learn(layout, states, NOW, values)
    assert learned.days == 5
    assert set(learned.sensors) == {"Lounge"}  # a passageway isn't learned
    lamp = learned.odds("Lounge", LAMP, "custom_binary")
    fan = learned.odds("Lounge", FAN, "custom_binary")
    assert lamp is not None
    assert fan is not None
    assert lamp.sum(axis=2) == pytest.approx(1)
    off, on = 0, 1
    empty, arrived = 0, 3
    # Coming on goes with an arrival, far more than for the fan.
    lamp_says = lamp[off, arrived, CHANGED] / lamp[off, empty, CHANGED]
    fan_says = fan[off, arrived, CHANGED] / fan[off, empty, CHANGED]
    assert lamp_says > 5 * fan_says
    assert lamp[on, empty, CHANGED] > 0


def test_the_model_uses_what_it_learned(values: StartingValues) -> None:
    """The lamp coming on fills the lounge, once it means something."""
    layout, states = _evenings(5)
    seen = {}
    for learned in (Learned(), learn(layout, states, NOW, values)):
        follower = HomeFollower(layout, values, learned, NOW)
        for entity_id in states:
            follower.saw(entity_id, "off", NOW)
        for minute in range(1, 30):
            follower.advance(NOW + timedelta(minutes=minute))
        follower.saw(LAMP, "on", NOW + timedelta(minutes=30))
        follower.advance(NOW + timedelta(minutes=31))
        seen[learned.days] = follower.probabilities["Lounge"]
    assert seen[5] > seen[0] + 0.1


def test_a_short_history_teaches_nothing(values: StartingValues) -> None:
    """Less than a day; but what numbers usually read is worked out."""
    room = LayoutRoom("Study", "working", (LayoutSensor("sensor.power", "power"),))
    states = {
        "sensor.power": [
            (NOW - timedelta(minutes=101 - n), str(float(n))) for n in range(101)
        ]
    }
    learned = learn(HomeLayout((room,), ()), states, NOW, values)
    assert learned == Learned(0, {"sensor.power": UsualRange(5, 95)}, {}, NOW)
    assert learn(HomeLayout((), ()), {}, NOW, values) == Learned(at=NOW)


def test_what_goes_on_around_a_room() -> None:
    """Someone home, daytime, movement next door, someone asleep elsewhere."""
    layout = HomeLayout(
        (
            LayoutRoom("Lounge", "social", (), frozenset({"Hall"})),
            LayoutRoom("Hall", "passageway", (LayoutSensor(HALL, "motion"),)),
            LayoutRoom("Bedroom", "sleeping", ()),
        ),
        (LayoutPerson(frozenset({2}), ANA, (SLEEP,), 75),),
    )
    start = NOW - timedelta(days=1)
    states: States = {
        ANA: [(start, "not_home"), (start + timedelta(hours=3), "home")],
        HALL: [(start, "off"), (start + timedelta(hours=4), "on")],
        SLEEP: [(start, "0"), (start + timedelta(hours=14), "90")],
    }
    home = _Home(layout, states, {}, start, 2880)
    lounge, hall, bedroom = home.surroundings()

    def at(hours: float) -> int:
        return round(hours * 120) + 1

    daytime = [
        int(6.5 <= local.hour + local.minute / 60 < 22.5) * 4
        for step in range(2880)
        for local in (dt_util.as_local(start + STEP * (step + 1)),)
    ]
    assert (lounge & 4).tolist() == daytime
    assert lounge[at(2)] & 8 == 0
    assert lounge[at(3)] & 8
    moved = np.flatnonzero(lounge & 2)
    assert moved.tolist() == [479, 480, 481]
    assert not (hall & 2).any()
    assert not lounge[at(13)] & 1
    assert lounge[at(15)] & 1
    assert not (bedroom & 1).any()
    # Her sleep sensor teaches her own bedroom, and is nobody's sensor.
    assert [[read.kind for read in reads] for reads in home.reads] == [
        [],
        ["motion"],
        ["owner_asleep"],
    ]


async def test_learned_survives_a_restart(
    hass: HomeAssistant, hass_storage: dict[str, Any], values: StartingValues
) -> None:
    """What is loaded is what was saved."""
    layout, states = _evenings(2)
    learned = learn(layout, states, NOW, values)
    store = LearnedStore(hass, "entry")
    assert await store.async_load() is None
    await store.async_save(learned)
    loaded = await LearnedStore(hass, "entry").async_load()
    assert loaded is not None
    assert loaded.days == 2
    assert loaded.at == NOW
    for entity_id, sensor in learned.sensors["Lounge"].items():
        odds = loaded.odds("Lounge", entity_id, sensor.kind)
        assert odds == pytest.approx(sensor.odds, rel=1e-4)
    assert loaded.odds("Lounge", MOTION, "mmwave") is None
    assert loaded.odds("Attic", MOTION, "motion") is None


@pytest.mark.parametrize(
    "broken",
    [
        {},
        {"days": 1, "ranges": {}, "sensors": {"A": {"b.c": {"kind": "door"}}}},
        {
            "days": 1,
            "ranges": {},
            "sensors": {"A": {"b.c": {"kind": "door", "odds": [0.5] * 3}}},
        },
        {
            "days": 1,
            "ranges": {},
            "sensors": {"A": {"b.c": {"kind": "door", "odds": [0.0] * 30}}},
        },
    ],
)
async def test_a_store_that_makes_no_sense(
    hass: HomeAssistant, hass_storage: dict[str, Any], broken: dict[str, Any]
) -> None:
    """It is left out, and the model starts from the shipped values."""
    key = f"{STORE_KEY_PREFIX}.entry"
    hass_storage[key] = {"version": 1, "minor_version": 1, "key": key, "data": broken}
    assert await LearnedStore(hass, "entry").async_load() is None


def test_ranges_are_saved_with_the_odds() -> None:
    """A numeric sensor's odds only fit the range they were learned with."""
    odds = np.full((2, 5, 15), 1 / 15)
    learned = Learned(
        3,
        {"sensor.power": UsualRange(1.5, 80)},
        {"Study": {"sensor.power": LearnedSensor("power", odds)}},
    )
    loaded = Learned.from_dict(learned.as_dict())
    assert loaded.ranges == learned.ranges


async def test_a_store_of_a_later_version(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    """After going back to an older AOD it starts afresh."""
    key = f"{STORE_KEY_PREFIX}.entry"
    hass_storage[key] = {"version": 9, "minor_version": 1, "key": key, "data": {}}
    assert await LearnedStore(hass, "entry").async_load() is None


@pytest.mark.parametrize(
    ("whereabouts", "may_be_home"),
    [
        ({ANA: "not_home"}, False),
        ({ANA: "home"}, True),
        ({ANA: "unknown"}, True),
        ({}, True),
        ({ANA: "not_home", "person.ben": "not_home"}, False),
        ({ANA: "not_home", "person.ben": "unavailable"}, True),
    ],
)
def test_someone_who_cannot_be_located_may_be_home(
    whereabouts: dict[str, str], may_be_home: bool
) -> None:
    """Only a home known to be empty reads empty."""
    people = [LayoutPerson(whereabouts=who) for who in whereabouts or (ANA,)]
    layout = HomeLayout(
        # And one who is only assumed to live here.
        (LayoutRoom("Lounge", "social", ()),),
        (*people, LayoutPerson()),
    )
    start = NOW - timedelta(days=1)
    states = {who: [(start, state)] for who, state in whereabouts.items()}
    (lounge,) = _Home(layout, states, {}, start, 2880).surroundings()
    assert (lounge & 8 == 8 * may_be_home).all()


async def test_daytime_follows_the_clocks(hass: HomeAssistant) -> None:
    """The day begins at the same local time after the clocks change."""
    await hass.config.async_set_time_zone("Europe/London")
    start = datetime(2027, 3, 27, tzinfo=dt_util.UTC)  # they change on the 28th
    layout = HomeLayout((LayoutRoom("Lounge", "social", ()),), ())
    (lounge,) = _Home(layout, {}, {}, start, 3 * 2880).surroundings()
    begins = np.flatnonzero(np.diff(lounge & 4) > 0) + 2
    assert [start + STEP * int(step) for step in begins] == [
        datetime(2027, 3, 27, 6, 30, tzinfo=dt_util.UTC),
        datetime(2027, 3, 28, 5, 30, tzinfo=dt_util.UTC),
        datetime(2027, 3, 29, 5, 30, tzinfo=dt_util.UTC),
    ]


def test_a_button_says_nothing_before_it_was_there() -> None:
    """One added yesterday wasn't left unpressed the days before."""
    codes = _codes(reader_for("button"), "button", [(NOW, "a")], NOW - 3 * STEP, 6)
    assert codes.tolist() == [6, 6, 0, 0, 0, 0]


def test_days_side_by_side_are_the_days_in_a_row() -> None:
    """Reading days at once gives what one long pass over them would."""
    chance = np.random.default_rng(1)
    days, steps = 3, 3 * 2880
    changes = np.array([[0.9, 0.08, 0.02], [0.1, 0.88, 0.02], [0.02, 0.08, 0.9]])
    weights = changes * chance.uniform(0.2, 1, (steps, 3, 3))
    before = np.full((steps, 3), 1 / 3)
    after = np.ones((steps, 3))
    for step in range(steps - 1):
        before[step + 1] = before[step] @ weights[step]
        before[step + 1] /= before[step + 1].sum()
    for step in range(steps - 1, 0, -1):
        after[step - 1] = weights[step] @ after[step]
        after[step - 1] /= after[step - 1].max()
    likely = before[:, :, None] * weights * after[:, None, :]
    likely /= likely.sum(axis=(1, 2), keepdims=True)
    assert _between(weights).shape == (days * 2880, 3, 3)
    assert _between(weights) == pytest.approx(likely, abs=1e-6)


def test_a_chatty_number_says_the_same_live_and_from_the_recorder() -> None:
    """A slow rise is a rise, however often it is reported."""
    steps, usual = 20, UsualRange(0, 100)
    start = NOW - steps * STEP
    every = [(start + timedelta(seconds=n + 1), str(n / 6)) for n in range(600)]
    kept = [every[n] for n in range(29, 600, 30)]
    codes = [
        _codes(reader_for("power", usual), "power", states, start, steps).tolist()
        for states in (every, kept)
    ]
    assert codes[0] == codes[1]
    up = 2
    assert {code % 3 for code in codes[0][1:]} == {up}
