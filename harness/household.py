"""A simulated household: who is home, where they are, and whether asleep.

The original generator gave every area its own occupancy chain shaped by an
hourly curve. Each room was believable on its own, but the house as a whole
was not: rooms filled and emptied independently, so the home was almost
never empty as a whole and never full as a whole, nobody walked from one room
to the next, and sleep looked the same as sitting still.

This module models the people instead. Each person has a day: when they
wake, when they leave and why (work, school, university, a shift, a night
out), when they come back, and when they go to bed. The time they spend at
home is spent moving between places, weighted by who they are and the time of
day, with a pass through the hallway between rooms. Some things happen
together: the school run, family dinner, a child's bath and story, a family
day out, a weekend away. Areas are then occupied by whoever is in them, and
sensors respond to how many people are there and whether they are awake.

Every decision is a pure function of ``(seed, person, date)``, so any window
of the timeline can be generated on its own and agree with any other: the
backfill, a snapshot's catch-up and the live simulation all see the same
household. A household day runs from 04:00 to 04:00 local time, an hour
when everyone is asleep or out.

Places are plain strings. A place that matches an area slug in the profile
feeds that area. A place the profile has no area for (a child's bedroom in
the five-area ``house``) is still at home, just unseen by any sensor, as
in a real house where not every room is covered.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from itertools import pairwise
import random
from zoneinfo import ZoneInfo

from astral import LocationInfo
from astral.sun import sun

#: Not at home.
OUT = "out"
#: At home, somewhere no profile area covers (garden, utility, landing).
ELSEWHERE = "elsewhere"

HALLWAY = "hallway"
KITCHEN = "kitchen"
LIVING_ROOM = "living_room"
BATHROOM = "bathroom"
STUDY = "study"
#: The parents' room. Named to match the ``house`` profile's single bedroom.
PARENTS_BEDROOM = "bedroom"

#: Stand-in for "this person's own bedroom" in the place weights.
OWN_ROOM = "own_room"

#: Local hour a household day starts (and the previous one ends).
DAY_START = 4.0
#: The same moment, as an hour of the day it ends.
DAY_END = DAY_START + 24.0

#: Shortest stay worth a segment, in hours (anything shorter merges away).
_MIN_STAY = 2.0 / 60.0

#: Template sensor that is on while the household has set vacation mode.
VACATION_SENSOR = "binary_sensor.vacation_mode"
#: Template sensor that is on while anyone is home.
ANYONE_HOME_SENSOR = "binary_sensor.anyone_home"

# School and university calendars, as (month, day) inclusive ranges. These
# are the shape of an English year rather than any one county's dates; they
# only need to put holidays roughly where a real family has them.
_SCHOOL_HOLIDAYS: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((10, 23), (10, 31)),  # October half term
    ((12, 20), (1, 3)),  # Christmas
    ((2, 13), (2, 21)),  # February half term
    ((4, 1), (4, 14)),  # Easter
    ((5, 25), (5, 31)),  # May half term
    ((7, 22), (9, 2)),  # Summer
)
_UNI_BREAKS: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((12, 13), (1, 11)),
    ((3, 22), (4, 19)),
    ((6, 8), (9, 27)),
)
#: Days that behave like a Sunday whatever the weekday.
_BANK_HOLIDAYS: frozenset[tuple[int, int]] = frozenset({(12, 25), (12, 26), (1, 1)})
#: No weekend away is planned across Christmas.
_NO_TRIPS = ((12, 18), (1, 4))


def _in_ranges(
    day: date, ranges: Iterable[tuple[tuple[int, int], tuple[int, int]]]
) -> bool:
    """Whether a date falls in any of a set of (month, day) ranges.

    A range whose end is before its start wraps over the new year.
    """
    key = (day.month, day.day)
    for first, last in ranges:
        if first <= last:
            if first <= key <= last:
                return True
        elif key >= first or key <= last:
            return True
    return False


@dataclass(frozen=True, slots=True)
class Segment:
    """A stretch of one person's time in one place.

    Attributes:
        start: Start, aware UTC.
        end: End, aware UTC.
        place: Where they were: ``OUT``, ``ELSEWHERE`` or a place name.
        asleep: Whether they were asleep (only ever at home).
        label: Why: ``"school"``, ``"work"``, ``"dinner"`` and so on, for
            the simulation's log.
    """

    start: datetime
    end: datetime
    place: str
    asleep: bool = False
    label: str = ""

    @property
    def home(self) -> bool:
        """Whether they were at home."""
        return self.place != OUT


@dataclass(frozen=True, slots=True)
class Person:
    """One member of the household.

    Attributes:
        slug: Identifier, used in entity ids.
        name: Display name.
        age: Age in years (descriptive; the role sets the behaviour).
        role: Which day plan they follow, a key of ``_PLANS``.
        bedroom: The place they sleep.
        phone: Whether they carry a phone that reports home and away (a
            device tracker behind their person entity). Without one their
            person entity stays ``unknown``.
        sleep_sensor: ``SLEEP_BINARY`` (a bed sensor or watch: on while
            asleep), ``SLEEP_CONFIDENCE`` (a phone sleep app: 0-100) or
            ``None``.
        dwell_minutes: Mean minutes per stay in each place, overriding
            ``_DWELL`` for this person.
    """

    slug: str
    name: str
    age: int
    role: str
    bedroom: str
    phone: bool = True
    sleep_sensor: str | None = None
    dwell_minutes: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Household:
    """The people who live in a profile's house.

    The plans are written for one family's shape (two working parents, a
    primary-school child, a secondary-school child and a student living at
    home), so the roles are fixed; names, bedrooms and dwell times are not.

    Attributes:
        name: Short description, for ``scripts/harness profiles``.
        people: Everyone who lives there.
        visitors: People who come and go but don't live there (a cleaner,
            grandparents, the children's friends). They occupy rooms and
            trip sensors like anyone, but have no phone on the household's
            trackers, no person entity and no sleep sensor, and the
            harness's own "who's home" counts only the residents.
        pet: An animal that lives there. It is never occupancy, but it
            trips sensors: a PIR as it wanders in, an mmWave now and then.
        places: The plans' generic places (``KITCHEN``, ``BATHROOM``,
            ``HALLWAY``...) mapped onto this house's rooms, for a house laid
            out differently from the family's: an open-plan kitchen and
            living room are one room, an en suite is the bathroom. Places
            not listed keep their names.
        doors: Pairs of places joined by a door or an opening. When given,
            walking between two rooms passes through the rooms on the
            shortest route between them (an en suite through the bedroom,
            upstairs through the hall and the landing). When empty, every
            walk between two rooms passes through ``HALLWAY``, as in the
            family's house.
    """

    name: str
    people: tuple[Person, ...]
    visitors: tuple[Person, ...] = ()
    pet: Person | None = None
    places: dict[str, str] = field(default_factory=dict)
    doors: tuple[tuple[str, str], ...] = ()

    def route(self, start: str, end: str) -> list[str]:
        """The rooms passed through walking from ``start`` to ``end``.

        Shortest path over ``doors``, ends excluded; empty when the rooms
        are joined directly or either isn't in the plan.
        """
        links: dict[str, set[str]] = {}
        for a, b in self.doors:
            links.setdefault(a, set()).add(b)
            links.setdefault(b, set()).add(a)
        if start not in links or end not in links:
            return []
        came: dict[str, str | None] = {start: None}
        queue = [start]
        while queue:
            here = queue.pop(0)
            if here == end:
                break
            for step in sorted(links[here]):
                if step not in came:
                    came[step] = here
                    queue.append(step)
        if end not in came:
            return []
        path: list[str] = []
        here = came[end]
        while here is not None and here != start:
            path.append(here)
            here = came[here]
        return path[::-1]

    def person(self, role: str) -> Person:
        """The person with a role."""
        for person in self.people:
            if person.role == role:
                return person
        raise KeyError(role)


# Roles. Each has a plan below and a row in the place weights.
OFFICE_PARENT = "office_parent"
SCHOOL_RUN_PARENT = "school_run_parent"
INFANT = "infant"
SECONDARY = "secondary"
STUDENT = "student"

#: The couple's roles: a nurse on a rotating rota of day and night shifts,
#: and a partner who works from home and walks the dog.
SHIFT_WORKER = "shift_worker"
HOME_WORKER = "home_worker"

#: Visitor roles, and the pets'.
CLEANER = "cleaner"
GUEST = "guest"
SECONDARY_FRIEND = "secondary_friend"
INFANT_FRIEND = "infant_friend"
PET = "pet"
DOG = "dog"

#: Sleep sensor kinds: on/off while asleep, or a 0-100 sleep confidence.
SLEEP_BINARY = "binary"
SLEEP_CONFIDENCE = "confidence"


# Both sleep sensor kinds the integration reads, and one person without a
# phone, whose person entity is "unknown" (sleep is then trusted alone).
FAMILY = Household(
    name="two adults, children of 5 and 11, and a 19-year-old student",
    people=(
        Person(
            "alex",
            "Alex",
            44,
            OFFICE_PARENT,
            PARENTS_BEDROOM,
            sleep_sensor=SLEEP_CONFIDENCE,
        ),
        Person(
            "sam",
            "Sam",
            42,
            SCHOOL_RUN_PARENT,
            PARENTS_BEDROOM,
            sleep_sensor=SLEEP_BINARY,
        ),
        Person(
            "mia",
            "Mia",
            5,
            INFANT,
            "small_bedroom",
            phone=False,
            sleep_sensor=SLEEP_BINARY,
        ),
        Person(
            "leo",
            "Leo",
            11,
            SECONDARY,
            "back_bedroom",
            sleep_sensor=SLEEP_BINARY,
        ),
        Person(
            "jordan",
            "Jordan",
            19,
            STUDENT,
            "loft_room",
            sleep_sensor=SLEEP_CONFIDENCE,
        ),
    ),
    visitors=(
        # Thursday mornings, while the house is otherwise empty: occupied,
        # with every phone saying nobody's home.
        Person("cleaner", "The cleaner", 50, CLEANER, "", phone=False),
        Person("grandma", "Grandma", 72, GUEST, "", phone=False),
        Person("grandad", "Grandad", 74, GUEST, "", phone=False),
        Person(
            "leos_friend",
            "Leo's friend",
            11,
            SECONDARY_FRIEND,
            "back_bedroom",
            phone=False,
        ),
        Person(
            "mias_friend",
            "Mia's friend",
            5,
            INFANT_FRIEND,
            "small_bedroom",
            phone=False,
        ),
    ),
    pet=Person("pepper", "Pepper the cat", 4, PET, PARENTS_BEDROOM, phone=False),
)


# The couple's house: two floors, laid out unlike the family's. Downstairs a
# hall, an open-plan kitchen and living room, and a WC; upstairs a landing,
# the bedroom with its en suite, an office and a guest room.
HALL = "hall"
LIVING_KITCHEN = "living_kitchen"
WC = "wc"
LANDING = "landing"
ENSUITE = "ensuite"
OFFICE = "office"
GUEST_ROOM = "guest_room"

COUPLE = Household(
    name="a nurse on rotating day and night shifts, a partner working from home, and a dog",
    people=(
        Person(
            "priya",
            "Priya",
            36,
            SHIFT_WORKER,
            PARENTS_BEDROOM,
            sleep_sensor=SLEEP_BINARY,
        ),
        Person("tom", "Tom", 39, HOME_WORKER, PARENTS_BEDROOM),
    ),
    visitors=(
        # The same cleaner's Thursday mornings, with Tom working upstairs.
        Person("cleaner", "The cleaner", 50, CLEANER, "", phone=False),
        # Friends round on some Sunday afternoons.
        Person("friend", "A friend", 38, GUEST, "", phone=False),
    ),
    # Sleeps in the kitchen, follows Tom up to the office, out on the walks.
    pet=Person("biscuit", "Biscuit the dog", 6, DOG, LIVING_KITCHEN, phone=False),
    places={
        HALLWAY: HALL,
        KITCHEN: LIVING_KITCHEN,
        LIVING_ROOM: LIVING_KITCHEN,
        BATHROOM: ENSUITE,
        STUDY: OFFICE,
        # The cleaner's round: the family's other rooms are the guest room
        # here, or nowhere a sensor sees.
        "small_bedroom": GUEST_ROOM,
        "back_bedroom": ELSEWHERE,
        "loft_room": ELSEWHERE,
    },
    doors=(
        (HALL, LIVING_KITCHEN),
        (HALL, WC),
        (HALL, LANDING),
        (LIVING_KITCHEN, ELSEWHERE),  # the garden, through the back door
        (LANDING, PARENTS_BEDROOM),
        (LANDING, OFFICE),
        (LANDING, GUEST_ROOM),
        (PARENTS_BEDROOM, ENSUITE),
    ),
)


# --- The shared day ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DayContext:
    """What the household as a whole is doing on one day.

    Everything two or more people do together is decided here, once, so
    they do it at the same time. Times are local hours of ``day``; past 24
    means after midnight.
    """

    day: date
    weekday: int
    weekend: bool
    school: bool
    uni: bool
    bank_holiday: bool
    #: ``"leave"`` (Friday), ``"away"`` (Saturday) or ``"return"`` (Sunday)
    #: on the household's weekend away, else ``None``.
    trip: str | None
    #: Whether the student goes on the weekend away (otherwise they stay).
    student_on_trip: bool
    school_leave: float
    collect_leave: float
    infant_home: float
    secondary_leave: float
    secondary_home: float
    dinner: float
    infant_sick: bool
    secondary_sick: bool
    infant_bath: bool
    #: Saturday morning football: the secondary child and the office parent.
    football: bool
    #: Sunday morning swimming: the infant and the office parent.
    swimming: bool
    #: A family afternoon out (Sunday) or a visit to grandparents (Saturday,
    #: Boxing Day), as ``(leave, back)``; the student comes if ``student_joins``.
    outing: tuple[float, float] | None
    student_joins_outing: bool
    #: A school-holiday day out with the school-run parent and the children.
    holiday_outing: tuple[float, float] | None
    secondary_on_holiday_outing: bool
    #: The parents' evening out, the student babysitting.
    date_night: bool
    #: The student's shift (``(start, end)``), and their night out.
    student_shift: tuple[float, float] | None
    student_night_out: bool
    student_stays_over: bool
    #: The student stayed over somewhere the night before.
    student_back_from_stay: bool
    #: Visits, as ``(arrive, leave)``: the cleaner (Thursday mornings), the
    #: grandparents (some Sunday afternoons), and the children's friends.
    cleaner: tuple[float, float] | None = None
    grandparents: tuple[float, float] | None = None
    #: When the infant's friend goes home (they arrive with the infant).
    infant_friend: float | None = None
    #: The secondary child's Saturday afternoon: ``"away"`` at a friend's,
    #: ``"host"`` with a friend over, or ``None``.
    secondary_social: str | None = None


def _week_trip(seed: int | str, day: date) -> tuple[bool, bool]:
    """Whether the household goes away the weekend of ``day``'s week.

    Returns:
        ``(going, student_comes)``. Decided per ISO week, so Friday,
        Saturday and Sunday agree.
    """
    year, week, _ = day.isocalendar()
    rng = random.Random(f"{seed}:trip:{year}-{week}")
    going = rng.random() < 1 / 6
    student_comes = rng.random() < 0.35
    friday = day - timedelta(days=day.weekday() - 4)
    if _in_ranges(friday, (_NO_TRIPS,)) or _in_ranges(
        friday + timedelta(days=2), (_NO_TRIPS,)
    ):
        going = False
    return going, student_comes


def _student_nights(seed: int | str, day: date) -> tuple[bool, bool]:
    """The student's night out and whether they stay over, for ``day``.

    Split from the rest of the day's draws so the next day can read
    whether they come home in the morning without generating this one.
    """
    rng = random.Random(f"{seed}:nights:{day.isoformat()}")
    chance = {4: 0.45, 5: 0.5}.get(day.weekday(), 0.04)
    out = rng.random() < chance
    stays = out and rng.random() < 0.3
    return out, stays


def day_context(seed: int | str, day: date) -> DayContext:
    """Decide what the household does together on one day."""
    rng = random.Random(f"{seed}:day:{day.isoformat()}")
    weekday = day.weekday()
    bank_holiday = (day.month, day.day) in _BANK_HOLIDAYS
    weekend = weekday >= 5 or bank_holiday
    school = not weekend and not _in_ranges(day, _SCHOOL_HOLIDAYS)
    uni = not weekend and not _in_ranges(day, _UNI_BREAKS)

    going, student_comes = _week_trip(seed, day)
    trip = {4: "leave", 5: "away", 6: "return"}.get(weekday) if going else None
    student_on_trip = trip is not None and student_comes

    infant_sick = school and rng.random() < 0.03
    secondary_sick = school and rng.random() < 0.03

    night_out, stays_over = _student_nights(seed, day)
    _, stayed_before = _student_nights(seed, day - timedelta(days=1))
    if student_on_trip:
        night_out = stays_over = False
    if trip in ("away", "return") and student_comes:
        stayed_before = False

    shift: tuple[float, float] | None = None
    if not student_on_trip and not bank_holiday:
        if weekday == 4 and rng.random() < 0.6:
            shift = (16.5, 22.25)
        elif weekday == 5 and rng.random() < 0.75:
            shift = (8.75, 17.25)
        elif weekday == 6 and rng.random() < 0.25:
            shift = (9.75, 16.25)
        elif not uni and weekday in (1, 3) and rng.random() < 0.6:
            shift = (9.5, 16.0)

    outing: tuple[float, float] | None = None
    joins = False
    if trip is None and not bank_holiday:
        if weekday == 6 and rng.random() < 0.35:
            outing = (12.75 + rng.gauss(0, 0.15), 17.5 + rng.gauss(0, 0.3))
        elif weekday == 5 and rng.random() < 0.15:
            outing = (14.5 + rng.gauss(0, 0.15), 18.5 + rng.gauss(0, 0.3))
    elif (day.month, day.day) == (12, 26):
        outing = (11.0, 19.0)
    if outing is not None:
        joins = rng.random() < 0.45 and (
            shift is None or shift[1] < outing[0] or shift[0] > outing[1]
        )

    holiday_outing: tuple[float, float] | None = None
    secondary_goes = False
    if not weekend and not school and weekday in (2, 4) and rng.random() < 0.35:
        holiday_outing = (10.0 + rng.gauss(0, 0.2), 15.5 + rng.gauss(0, 0.3))
        secondary_goes = rng.random() < 0.7

    date_night = (
        weekday == 5
        and trip is None
        and outing is None
        and not night_out
        and rng.random() < 0.2
    )

    # Visitors, decided after everything above so adding them didn't
    # reshuffle the family's own days.
    visits = random.Random(f"{seed}:visits:{day.isoformat()}")
    cleaner = (
        (10.0 + _g(visits, 10), 12.5 + _g(visits, 15))
        if weekday == 3 and not bank_holiday and visits.random() < 0.9
        else None
    )
    grandparents = (
        (12.5 + _g(visits, 15), 16.5 + _g(visits, 30))
        if weekday == 6 and trip is None and outing is None and visits.random() < 0.3
        else None
    )
    secondary_social = None
    if weekday == 5 and trip is None and outing is None:
        roll = visits.random()
        secondary_social = "away" if roll < 0.3 else "host" if roll < 0.55 else None
    # Comes home from school with the infant (arriving at ``infant_home``).
    infant_friend = (
        17.5 + _g(visits, 10)
        if weekday == 4
        and school
        and not infant_sick
        and trip is None
        and visits.random() < 0.25
        else None
    )

    return DayContext(
        day=day,
        weekday=weekday,
        weekend=weekend,
        school=school,
        uni=uni,
        bank_holiday=bank_holiday,
        trip=trip,
        student_on_trip=student_on_trip,
        school_leave=8.42 + rng.gauss(0, 0.03),
        collect_leave=15.05 + rng.gauss(0, 0.03),
        infant_home=15.58 + rng.gauss(0, 0.05),
        secondary_leave=7.92 + rng.gauss(0, 0.04),
        secondary_home=(17.25 if weekday == 2 else 15.83) + rng.gauss(0, 0.08),
        dinner=(18.0 if weekend else 17.85) + rng.gauss(0, 0.1),
        infant_sick=infant_sick,
        secondary_sick=secondary_sick,
        infant_bath=rng.random() < 0.6,
        # A term-time club: not in the holidays, not on a weekend away.
        football=weekday == 5
        and not bank_holiday
        and not _in_ranges(day, _SCHOOL_HOLIDAYS)
        and trip is None,
        swimming=weekday == 6 and trip is None and rng.random() < 0.8,
        outing=outing,
        student_joins_outing=joins,
        holiday_outing=holiday_outing,
        secondary_on_holiday_outing=secondary_goes,
        date_night=date_night,
        student_shift=shift,
        student_night_out=night_out,
        student_stays_over=stays_over,
        student_back_from_stay=stayed_before,
        cleaner=cleaner,
        grandparents=grandparents,
        infant_friend=infant_friend,
        secondary_social=secondary_social,
    )


# --- One person's plan ----------------------------------------------------


@dataclass(slots=True)
class _Out:
    """Time away from home, in local hours of the day."""

    start: float
    end: float
    label: str


@dataclass(slots=True)
class _Anchor:
    """A fixed stay at home: dinner, working from home, a bath."""

    start: float
    end: float
    place: str
    label: str


@dataclass(slots=True)
class _Plan:
    """One person's day before it is filled in."""

    wake: float
    bed: float
    outs: list[_Out] = field(default_factory=list)
    anchors: list[_Anchor] = field(default_factory=list)


def _g(rng: random.Random, minutes: float) -> float:
    """Gaussian jitter of ``minutes`` standard deviation, in hours."""
    return rng.gauss(0, minutes / 60.0)


def _family_outs(ctx: DayContext, *, student: bool = False) -> list[_Out]:
    """Outings the whole family goes on, for someone who goes on them."""
    outs: list[_Out] = []
    if ctx.trip == "leave":
        outs.append(_Out(17.5, DAY_END, "weekend away"))
    elif ctx.trip == "away":
        outs.append(_Out(DAY_START, DAY_END, "weekend away"))
    elif ctx.trip == "return":
        outs.append(_Out(DAY_START, 17.0, "weekend away"))
    if ctx.outing is not None and (not student or ctx.student_joins_outing):
        label = "family day out" if ctx.weekday == 6 else "visiting family"
        outs.append(_Out(*ctx.outing, label))
    return outs


def _office_parent(ctx: DayContext, rng: random.Random) -> _Plan:
    if ctx.weekend:
        plan = _Plan(wake=7.75 + _g(rng, 20), bed=23.25 + _g(rng, 20))
        if ctx.football:
            plan.outs.append(_Out(8.75, 11.6 + _g(rng, 5), "football"))
        if ctx.swimming:
            plan.outs.append(_Out(9.25, 10.9 + _g(rng, 5), "swimming"))
        if ctx.date_night:
            plan.outs.append(_Out(19.25, 23.0 + _g(rng, 15), "date night"))
    else:
        plan = _Plan(wake=6.5 + _g(rng, 8), bed=23.0 + _g(rng, 15))
        # Office three days a week; at home with a poorly child instead.
        if ctx.weekday in (0, 1, 3) and not ctx.secondary_sick:
            plan.outs.append(_Out(7.5 + _g(rng, 8), 18.2 + _g(rng, 18), "work"))
        else:
            # Working from home: the study, with lunch in the kitchen.
            plan.anchors += [
                _Anchor(8.75, 12.5 + _g(rng, 10), STUDY, "work"),
                _Anchor(12.5, 13.0 + _g(rng, 5), KITCHEN, "lunch"),
                _Anchor(13.0, 17.5 + _g(rng, 15), STUDY, "work"),
            ]
        if ctx.weekday == 1 and rng.random() < 0.6:
            plan.outs.append(_Out(19.5, 21.0 + _g(rng, 10), "gym"))
    plan.outs += _family_outs(ctx)
    return plan


def _school_run_parent(ctx: DayContext, rng: random.Random) -> _Plan:
    if ctx.weekend:
        plan = _Plan(wake=7.5 + _g(rng, 20), bed=23.0 + _g(rng, 20))
        if ctx.weekday == 5 and ctx.trip is None and rng.random() < 0.8:
            plan.outs.append(_Out(12.5, 14.0 + _g(rng, 10), "food shop"))
        if ctx.date_night:
            plan.outs.append(_Out(19.25, 23.0, "date night"))
    else:
        plan = _Plan(wake=6.75 + _g(rng, 8), bed=22.75 + _g(rng, 15))
        works = ctx.weekday in (0, 1, 3)
        if ctx.school and not ctx.infant_sick:
            if works:
                # School run, work, and the pick-up on the way home.
                plan.outs.append(_Out(ctx.school_leave, ctx.infant_home, "work"))
            else:
                plan.outs.append(
                    _Out(ctx.school_leave, 9.05 + _g(rng, 5), "school run")
                )
                if ctx.weekday == 4 and rng.random() < 0.6:
                    plan.outs.append(_Out(10.0, 11.5 + _g(rng, 10), "errands"))
                plan.outs.append(_Out(ctx.collect_leave, ctx.infant_home, "pick-up"))
        elif not ctx.school and works:
            # Holidays: the infant goes to the grandparents on work days.
            plan.outs.append(_Out(8.4, 15.6, "work"))
        elif ctx.holiday_outing is not None:
            plan.outs.append(_Out(*ctx.holiday_outing, "day out with the kids"))
        if ctx.weekday == 3 and rng.random() < 0.5:
            plan.outs.append(_Out(19.5, 21.75 + _g(rng, 10), "evening out"))
    plan.outs += _family_outs(ctx)
    return plan


def _infant(ctx: DayContext, rng: random.Random) -> _Plan:
    late = ctx.weekday in (4, 5)
    plan = _Plan(
        wake=(7.25 if ctx.weekend else 7.0) + _g(rng, 10),
        bed=(19.5 if late else 19.0) + _g(rng, 5),
    )
    if ctx.school and not ctx.infant_sick:
        plan.outs.append(_Out(ctx.school_leave, ctx.infant_home, "school"))
    elif not ctx.school and not ctx.weekend and ctx.weekday in (0, 1, 3):
        plan.outs.append(_Out(8.4, 15.6, "grandparents"))
    elif ctx.holiday_outing is not None:
        plan.outs.append(_Out(*ctx.holiday_outing, "day out"))
    if ctx.swimming:
        plan.outs.append(_Out(9.25, 10.9, "swimming"))
    if ctx.infant_bath:
        plan.anchors.append(_Anchor(plan.bed - 0.55, plan.bed - 0.25, BATHROOM, "bath"))
    plan.anchors.append(_Anchor(plan.bed - 0.25, plan.bed, OWN_ROOM, "story"))
    plan.outs += _family_outs(ctx)
    return plan


def _secondary(ctx: DayContext, rng: random.Random) -> _Plan:
    late = ctx.weekday in (4, 5)
    if ctx.weekend or not ctx.school:
        plan = _Plan(wake=8.5 + _g(rng, 30), bed=(21.5 if late else 21.0) + _g(rng, 10))
    else:
        plan = _Plan(wake=7.0 + _g(rng, 5), bed=(21.5 if late else 21.0) + _g(rng, 10))
    if ctx.school and not ctx.secondary_sick:
        plan.outs.append(_Out(ctx.secondary_leave, ctx.secondary_home, "school"))
    if ctx.football:
        plan.outs.append(_Out(8.75, 11.6, "football"))
    if ctx.holiday_outing is not None and ctx.secondary_on_holiday_outing:
        plan.outs.append(_Out(*ctx.holiday_outing, "day out"))
    elif ctx.secondary_social == "away" or (
        not ctx.school
        and not ctx.weekend
        and ctx.outing is None
        and ctx.trip is None
        and rng.random() < 0.3
    ):
        # Saturdays are decided with the household (a friend might come
        # here instead); holiday weekdays are the child's own.
        plan.outs.append(_Out(14.0, 17.5 + _g(rng, 20), "at a friend's"))
    plan.outs += _family_outs(ctx)
    return plan


#: Lectures per weekday in term: ``(first starts, last ends)``.
_LECTURES = {0: (10.0, 15.0), 1: (12.0, 17.0), 3: (9.0, 13.0)}


def _student(ctx: DayContext, rng: random.Random) -> _Plan:
    plan = _Plan(wake=10.25 + _g(rng, 35), bed=24.75 + _g(rng, 25))
    if ctx.student_back_from_stay:
        plan.outs.append(_Out(DAY_START, 11.5 + _g(rng, 60), "back from a friend's"))
        plan.wake = 11.0
    if ctx.uni and ctx.weekday in _LECTURES:
        first, last = _LECTURES[ctx.weekday]
        leave = first - 0.9 + _g(rng, 8)
        back = last + 0.8 + _g(rng, 15) + (2.0 if rng.random() < 0.3 else 0.0)
        plan.outs.append(_Out(leave, back, "uni"))
    elif ctx.uni and ctx.weekday == 2 and rng.random() < 0.4:
        plan.outs.append(_Out(11.0, 16.0 + _g(rng, 30), "library"))
    if ctx.student_shift is not None:
        plan.outs.append(_Out(*ctx.student_shift, "work"))
    if ctx.student_night_out and not ctx.date_night:
        start = (
            ctx.student_shift[1]
            if ctx.student_shift and ctx.weekday == 4
            else 20.0 + _g(rng, 20)
        )
        end = DAY_END if ctx.student_stays_over else 25.75 + _g(rng, 40)
        plan.outs.append(_Out(start, end, "night out"))
    if ctx.student_on_trip or (ctx.outing is not None and ctx.student_joins_outing):
        plan.outs += _family_outs(ctx, student=True)
    # A late snack.
    if rng.random() < 0.5:
        plan.anchors.append(_Anchor(23.4, 23.65, KITCHEN, "snack"))
    return plan


#: A nurse's shift, as local hours out of the house (commute included).
_DAY_SHIFT = (6.6, 20.1)
#: A night shift leaves in the evening and is home after the next morning's
#: handover; the household day turns over at 04:00 in between.
_NIGHT_LEAVE = 18.6
_NIGHT_HOME = 8.1


def _rota(seed: int | str, day: date) -> tuple[bool, bool]:
    """The shift worker's rota: ``(day shift today, night shift tonight)``.

    Weeks rotate through day shifts (four of the seven days), nights
    (three in a row) and a quieter week (two day shifts), decided per ISO
    week so every day of a week agrees.
    """
    year, week, _ = day.isocalendar()
    offset = random.Random(f"{seed}:rota").randrange(3)
    kind = ("days", "nights", "quiet")[(week + offset) % 3]
    rng = random.Random(f"{seed}:rota:{year}-{week}")
    weekday = day.weekday()
    if kind == "nights":
        first = rng.randrange(5)
        return False, first <= weekday < first + 3
    shifts = rng.sample(range(7), 4 if kind == "days" else 2)
    return weekday in shifts, False


def _walks(seed: int | str, day: date, weekend: bool) -> list[tuple[float, float]]:
    """The dog's two walks, shared by whoever walks it and the dog."""
    rng = random.Random(f"{seed}:walks:{day.isoformat()}")
    if weekend:
        morning = 8.6 + _g(rng, 15)
        evening = 16.5 + _g(rng, 20)
        return [
            (morning, morning + 0.8 + _g(rng, 8)),
            (evening, evening + 0.6 + _g(rng, 6)),
        ]
    morning = 7.2 + _g(rng, 6)
    evening = 17.7 + _g(rng, 10)
    return [
        (morning, morning + 0.5 + _g(rng, 5)),
        (evening, evening + 0.65 + _g(rng, 6)),
    ]


def _shift_worker(ctx: DayContext, rng: random.Random, seed: int | str) -> _Plan:
    day_shift, night_tonight = _rota(seed, ctx.day)
    _, night_before = _rota(seed, ctx.day - timedelta(days=1))
    # Never straight from a night onto a day shift (a run ending on Sunday,
    # the next week's rota starting Monday).
    day_shift = day_shift and not night_before
    if day_shift:
        plan = _Plan(wake=5.85 + _g(rng, 5), bed=22.25 + _g(rng, 15))
        plan.outs.append(
            _Out(_DAY_SHIFT[0] + _g(rng, 4), _DAY_SHIFT[1] + _g(rng, 10), "day shift")
        )
    else:
        plan = _Plan(wake=8.25 + _g(rng, 25), bed=23.25 + _g(rng, 20))
    if night_before:
        # Home after the night, asleep through most of the day.
        home = _NIGHT_HOME + _g(rng, 8)
        plan.outs.append(_Out(DAY_START, home, "night shift"))
        until = (14.75 if night_tonight else 13.0) + _g(rng, 20)
        plan.anchors.append(_Anchor(home + 0.45, until, OWN_ROOM, DAY_SLEEP))
    elif night_tonight:
        # The first night of a run: a nap in the afternoon beforehand.
        plan.anchors.append(
            _Anchor(14.0 + _g(rng, 15), 16.5 + _g(rng, 10), OWN_ROOM, DAY_SLEEP)
        )
    if night_tonight:
        plan.outs.append(_Out(_NIGHT_LEAVE + _g(rng, 4), DAY_END, "night shift"))
    elif (
        not day_shift
        and not night_before
        and ctx.weekday in (2, 5)
        and rng.random() < 0.6
    ):
        plan.outs.append(_Out(10.5, 12.5 + _g(rng, 15), "gym and errands"))
    if not day_shift and not night_tonight and not night_before:
        plan.outs += _family_outs(ctx)
    return plan


def _home_worker(ctx: DayContext, rng: random.Random, seed: int | str) -> _Plan:
    walks = [_Out(a, b, "dog walk") for a, b in _walks(seed, ctx.day, ctx.weekend)]
    if ctx.weekend:
        plan = _Plan(wake=8.1 + _g(rng, 15), bed=23.5 + _g(rng, 20))
        if ctx.weekday == 5 and ctx.trip is None and rng.random() < 0.7:
            plan.outs.append(_Out(11.0, 12.5 + _g(rng, 15), "food shop"))
    else:
        plan = _Plan(wake=6.9 + _g(rng, 6), bed=23.25 + _g(rng, 15))
        # Works from home every day: the office, lunch downstairs.
        plan.anchors += [
            _Anchor(8.6, 12.5 + _g(rng, 10), STUDY, "work"),
            _Anchor(12.5, 13.0 + _g(rng, 5), KITCHEN, "lunch"),
            _Anchor(13.0, 17.5 + _g(rng, 15), STUDY, "work"),
        ]
        if ctx.weekday in (1, 3) and rng.random() < 0.6:
            plan.outs.append(_Out(19.5, 21.0 + _g(rng, 10), "five-a-side"))
    plan.outs += walks
    plan.outs += _family_outs(ctx)
    return plan


#: An anchor spent asleep: the shift worker's day sleep after a night.
DAY_SLEEP = "day sleep"

_PLANS: dict[str, Callable[..., _Plan]] = {
    OFFICE_PARENT: _office_parent,
    SCHOOL_RUN_PARENT: _school_run_parent,
    INFANT: _infant,
    SECONDARY: _secondary,
    STUDENT: _student,
    SHIFT_WORKER: _shift_worker,
    HOME_WORKER: _home_worker,
}
#: Plans that also need the seed (for a rota or walks shared across days or
#: with the dog).
_SEEDED_PLANS = frozenset({SHIFT_WORKER, HOME_WORKER})

# --- Filling in time at home ------------------------------------------------

#: Where someone goes next while at home: role -> period -> place -> weight.
_WEIGHTS: dict[str, dict[str, dict[str, float]]] = {
    "parent": {
        "morning": {KITCHEN: 4, LIVING_ROOM: 2, OWN_ROOM: 1, BATHROOM: 1, ELSEWHERE: 1},
        "day": {
            LIVING_ROOM: 3,
            KITCHEN: 3,
            ELSEWHERE: 2,
            STUDY: 1,
            OWN_ROOM: 0.5,
            BATHROOM: 0.7,
        },
        "evening": {
            LIVING_ROOM: 5,
            KITCHEN: 3,
            ELSEWHERE: 1,
            OWN_ROOM: 0.5,
            BATHROOM: 0.7,
        },
        "late": {LIVING_ROOM: 5, KITCHEN: 1, OWN_ROOM: 1.5, BATHROOM: 0.7},
    },
    INFANT: {
        "morning": {LIVING_ROOM: 4, KITCHEN: 3, OWN_ROOM: 2},
        "day": {LIVING_ROOM: 4, OWN_ROOM: 3, KITCHEN: 2, ELSEWHERE: 1, BATHROOM: 0.4},
        "evening": {LIVING_ROOM: 4, KITCHEN: 2, OWN_ROOM: 2, BATHROOM: 0.5},
        "late": {OWN_ROOM: 1},
    },
    SECONDARY: {
        "morning": {KITCHEN: 3, OWN_ROOM: 3, LIVING_ROOM: 1, BATHROOM: 1},
        "day": {OWN_ROOM: 5, LIVING_ROOM: 3, KITCHEN: 2, BATHROOM: 0.6, ELSEWHERE: 0.5},
        "evening": {OWN_ROOM: 5, LIVING_ROOM: 3, KITCHEN: 2, BATHROOM: 0.6},
        "late": {OWN_ROOM: 6, BATHROOM: 0.5, KITCHEN: 0.5},
    },
    # The couple: the kitchen and living room are one open-plan room, so
    # their weights add up there; the downstairs WC in the day.
    "couple": {
        "morning": {KITCHEN: 3, LIVING_ROOM: 2, OWN_ROOM: 1, BATHROOM: 1, WC: 0.5},
        "day": {LIVING_ROOM: 3, KITCHEN: 2, ELSEWHERE: 1.5, WC: 0.8, OWN_ROOM: 0.5},
        "evening": {LIVING_ROOM: 5, KITCHEN: 2, WC: 0.5, BATHROOM: 0.5, OWN_ROOM: 0.5},
        "late": {LIVING_ROOM: 4, OWN_ROOM: 2, BATHROOM: 0.7, KITCHEN: 0.5},
    },
    STUDENT: {
        "morning": {OWN_ROOM: 5, KITCHEN: 2, BATHROOM: 0.7, LIVING_ROOM: 1},
        "day": {OWN_ROOM: 6, KITCHEN: 2, LIVING_ROOM: 1.5, BATHROOM: 0.7},
        "evening": {OWN_ROOM: 6, KITCHEN: 2, LIVING_ROOM: 2, BATHROOM: 0.7},
        "late": {OWN_ROOM: 8, KITCHEN: 1.5, BATHROOM: 0.6},
    },
}

#: Mean minutes per stay, by place; ``OWN_ROOM`` varies most by person.
_DWELL: dict[str, float] = {
    LIVING_ROOM: 40.0,
    KITCHEN: 14.0,
    BATHROOM: 7.0,
    STUDY: 50.0,
    ELSEWHERE: 15.0,
    OWN_ROOM: 20.0,
    HALLWAY: 2.0,
    WC: 4.0,
}
_OWN_ROOM_DWELL: dict[str, float] = {
    OFFICE_PARENT: 15.0,
    SCHOOL_RUN_PARENT: 15.0,
    INFANT: 30.0,
    SECONDARY: 60.0,
    STUDENT: 110.0,
    SECONDARY_FRIEND: 50.0,
    INFANT_FRIEND: 25.0,
    SHIFT_WORKER: 20.0,
    HOME_WORKER: 15.0,
}


def _all_day(weights: dict[str, float]) -> dict[str, dict[str, float]]:
    return dict.fromkeys(("morning", "day", "evening", "late"), weights)


# Visitors go where their visit takes them: a cleaner everywhere in turn,
# grandparents to the living room and kitchen, a friend to their friend's
# room ("own room" is the host's).
_WEIGHTS.update(
    {
        CLEANER: _all_day(
            {
                LIVING_ROOM: 2,
                KITCHEN: 2,
                BATHROOM: 1.5,
                PARENTS_BEDROOM: 1,
                "small_bedroom": 1,
                "back_bedroom": 1,
                "loft_room": 1,
                STUDY: 1,
            }
        ),
        GUEST: _all_day({LIVING_ROOM: 6, KITCHEN: 3, BATHROOM: 0.5, ELSEWHERE: 0.5}),
        SECONDARY_FRIEND: _all_day(
            {OWN_ROOM: 5, LIVING_ROOM: 3, KITCHEN: 1.5, BATHROOM: 0.3}
        ),
        INFANT_FRIEND: _all_day({OWN_ROOM: 4, LIVING_ROOM: 4, KITCHEN: 1}),
        # The cat: asleep on a bed or the sofa, the kitchen for food, out
        # in the garden.
        PET: {
            "morning": {KITCHEN: 2, LIVING_ROOM: 2, OWN_ROOM: 2, ELSEWHERE: 2},
            "day": {
                OWN_ROOM: 4,
                LIVING_ROOM: 3,
                "loft_room": 2,
                "small_bedroom": 1,
                ELSEWHERE: 2,
            },
            "evening": {LIVING_ROOM: 5, KITCHEN: 1, OWN_ROOM: 1, ELSEWHERE: 1},
            "late": {LIVING_ROOM: 3, OWN_ROOM: 3, "loft_room": 1, ELSEWHERE: 2},
        },
        # The dog: its bed in the kitchen, the sofa, by the front door, and
        # lying at Tom's feet in the office.
        DOG: {
            "morning": {OWN_ROOM: 3, HALLWAY: 1, ELSEWHERE: 1, PARENTS_BEDROOM: 0.5},
            "day": {OWN_ROOM: 3, STUDY: 2.5, HALLWAY: 1, ELSEWHERE: 1.5},
            "evening": {OWN_ROOM: 2, LIVING_ROOM: 3, HALLWAY: 0.5, ELSEWHERE: 0.5},
            "late": {OWN_ROOM: 5, LIVING_ROOM: 1, PARENTS_BEDROOM: 0.5},
        },
    }
)


def _period(hour: float) -> str:
    hour %= 24
    if DAY_START <= hour < 9:
        return "morning"
    if 9 <= hour < 17:
        return "day"
    if 17 <= hour < 21:
        return "evening"
    return "late"


def _weights_for(person: Person) -> dict[str, dict[str, float]]:
    if person.role in (OFFICE_PARENT, SCHOOL_RUN_PARENT):
        return _WEIGHTS["parent"]
    if person.role in (SHIFT_WORKER, HOME_WORKER):
        return _WEIGHTS["couple"]
    return _WEIGHTS[person.role]


def _resolve(person: Person, place: str) -> str:
    return person.bedroom if place == OWN_ROOM else place


def _dwell(person: Person, place: str) -> float:
    if place in person.dwell_minutes:
        return person.dwell_minutes[place]
    if person.role == CLEANER:
        return 20.0
    if person.role == PET:
        return 70.0
    if person.role == DOG:
        return 45.0
    if place in (OWN_ROOM, person.bedroom):
        return _OWN_ROOM_DWELL[person.role]
    return _DWELL.get(place, 15.0)


def _hops(
    person: Person,
    start: float,
    end: float,
    previous: str | None,
    rng: random.Random,
) -> list[tuple[float, float, str, str]]:
    """Fill ``[start, end)`` at home with stays in weighted places."""
    stays: list[tuple[float, float, str, str]] = []
    weights = _weights_for(person)
    moment = start
    current = previous
    while end - moment > 1e-9:
        table = {
            _resolve(person, place): weight
            for place, weight in weights[_period(moment)].items()
        }
        table.pop(current or "", None)
        if not table:
            table = {person.bedroom: 1.0}
        places = list(table)
        place = rng.choices(places, weights=[table[p] for p in places])[0]
        stay = max(rng.expovariate(60.0 / _dwell(person, place)), 3.0 / 60.0)
        finish = min(moment + stay, end)
        if end - finish < 3.0 / 60.0:
            finish = end
        stays.append((moment, finish, place, ""))
        moment = finish
        current = place
    return stays


def _subtract(
    start: float, end: float, outs: Sequence[_Out]
) -> list[tuple[float, float]]:
    """The parts of ``[start, end)`` not covered by any out."""
    pieces: list[tuple[float, float]] = []
    moment = start
    for out in outs:
        if out.end <= moment or out.start >= end:
            continue
        if out.start > moment:
            pieces.append((moment, out.start))
        moment = max(moment, out.end)
    if moment < end:
        pieces.append((moment, end))
    return [(a, b) for a, b in pieces if b - a > 1e-9]


def _merge_outs(outs: Iterable[_Out]) -> list[_Out]:
    """Sort outs, clip them to the day and merge any that overlap."""
    merged: list[_Out] = []
    for out in sorted(outs, key=lambda o: o.start):
        start, end = max(out.start, DAY_START), min(out.end, DAY_END)
        if end - start <= 1e-9:
            continue
        if merged and start <= merged[-1].end + 0.05:
            last = merged[-1]
            if end > last.end:
                # The longer reason names the merged stretch.
                label = (
                    last.label if last.end - last.start >= end - start else out.label
                )
                merged[-1] = _Out(last.start, end, label)
            continue
        merged.append(_Out(start, end, out.label))
    return merged


def _person_day(
    person: Person, ctx: DayContext, rng: random.Random, seed: int | str = 0
) -> list[tuple[float, float, str, bool, str]]:
    """One person's day as ``(start, end, place, asleep, label)`` in hours."""
    if person.role in _SEEDED_PLANS:
        plan = _PLANS[person.role](ctx, rng, seed)
    else:
        plan = _PLANS[person.role](ctx, rng)
    outs = _merge_outs(plan.outs)
    starts_out = bool(outs) and outs[0].start <= DAY_START + 1e-9
    ends_out = bool(outs) and outs[-1].end >= DAY_END - 1e-9

    wake = plan.wake
    bed = min(plan.bed, DAY_END - 0.25)
    # Up in time to get ready before an early start.
    for out in outs:
        if out.start > DAY_START + 1e-9 and out.start - 0.4 < wake:
            wake = max(DAY_START + 0.25, out.start - 0.4 - abs(_g(rng, 5)))
        break
    for out in outs:
        if out.end < DAY_END - 1e-9 and out.end + 0.25 > bed:
            bed = min(out.end + 0.25, DAY_END - 0.1)
    if starts_out:
        wake = outs[0].end
    wake = max(wake, DAY_START)

    timeline: list[tuple[float, float, str, bool, str]] = []
    if not starts_out:
        timeline += _sleep_block(person, DAY_START, wake, rng, early=True)
    timeline += [(out.start, out.end, OUT, False, out.label) for out in outs]

    awake_until = DAY_END if ends_out else bed
    for index, (start, end) in enumerate(_subtract(wake, awake_until, outs)):
        timeline += _home_stretch(
            person,
            start,
            end,
            rng,
            woke=index == 0 and not starts_out and abs(start - wake) < 1e-9,
            arrived=any(abs(out.end - start) < 1e-9 for out in outs),
            leaving=any(abs(out.start - end) < 1e-9 for out in outs),
            to_bed=not ends_out and abs(end - bed) < 1e-9,
            anchors=[*plan.anchors, *_shared_anchors(person, ctx)],
        )
    if not ends_out:
        timeline += _sleep_block(person, bed, DAY_END, rng, early=False)
    timeline.sort(key=lambda item: item[0])
    return timeline


def _shared_anchors(person: Person, ctx: DayContext) -> list[_Anchor]:
    """Anchors everyone at home keeps: dinner, and the cook before it.

    The school-run parent cooks on weekdays, the other at weekends; if
    the cook is out, the anchor falls away with them and the oven's
    forty minutes are spent with nobody watching it, as happens.
    """
    if person.role in (SHIFT_WORKER, HOME_WORKER):
        # No children's bedtime to fit around: later, and Tom cooks.
        dinner = ctx.dinner + 1.25
        anchors = [_Anchor(dinner, dinner + 0.6, KITCHEN, "dinner")]
        if person.role == HOME_WORKER:
            anchors.append(_Anchor(dinner - 0.67, dinner, KITCHEN, "cooking"))
        return anchors
    anchors = [_Anchor(ctx.dinner, ctx.dinner + 0.6, KITCHEN, "dinner")]
    cook = SCHOOL_RUN_PARENT if not ctx.weekend else OFFICE_PARENT
    if person.role == cook:
        anchors.append(_Anchor(ctx.dinner - 0.67, ctx.dinner, KITCHEN, "cooking"))
    return anchors


def _sleep_block(
    person: Person, start: float, end: float, rng: random.Random, *, early: bool
) -> list[tuple[float, float, str, bool, str]]:
    """Asleep from ``start`` to ``end``, with the odd night-time wander."""
    if end - start <= 1e-9:
        return []
    bed = person.bedroom
    if early and person.role == INFANT and end - start > 1.5 and rng.random() < 0.12:
        # Climbs into the parents' bed before dawn.
        move = max(start + 0.5, min(end - 0.5, 5.25 + _g(rng, 20)))
        return [
            (start, move, bed, True, "asleep"),
            (move, move + 0.02, PARENTS_BEDROOM, False, "into the parents' bed"),
            (move + 0.02, end, PARENTS_BEDROOM, True, "asleep"),
        ]
    adult = person.role in (OFFICE_PARENT, SCHOOL_RUN_PARENT, SHIFT_WORKER, HOME_WORKER)
    if not early and adult and end - start > 3.0 and rng.random() < 0.35:
        trip = start + rng.uniform(1.0, end - start - 1.0)
        length = rng.uniform(3, 6) / 60.0
        return [
            (start, trip, bed, True, "asleep"),
            (trip, trip + length, BATHROOM, False, "night-time loo"),
            (trip + length, end, bed, True, "asleep"),
        ]
    return [(start, end, bed, True, "asleep")]


def _home_stretch(
    person: Person,
    start: float,
    end: float,
    rng: random.Random,
    *,
    woke: bool,
    arrived: bool,
    leaving: bool,
    to_bed: bool,
    anchors: Sequence[_Anchor],
) -> list[tuple[float, float, str, bool, str]]:
    """Fill one stretch at home, awake, between two fixed points."""
    fixed: list[tuple[float, float, str, str]] = []
    head, tail = start, end
    if arrived:
        length = rng.uniform(1, 3) / 60.0
        fixed.append((head, head + length, HALLWAY, "home"))
        head += length
    if woke:
        shower = {STUDENT: 18.0, INFANT: 6.0, SECONDARY: 7.0}.get(person.role, 12.0)
        length = max(3.0, rng.gauss(shower, shower / 3)) / 60.0
        fixed.append((head, head + length, BATHROOM, "getting ready"))
        head += length
        breakfast = max(5.0, rng.gauss(14.0 if person.role == STUDENT else 18.0, 5))
        fixed.append((head, head + breakfast / 60.0, KITCHEN, "breakfast"))
        head += breakfast / 60.0
    if leaving:
        length = rng.uniform(1, 4) / 60.0
        fixed.append((tail - length, tail, HALLWAY, "heading out"))
        tail -= length
    if to_bed:
        settle = max(3.0, rng.gauss(15.0, 8.0)) / 60.0
        if person.role != INFANT:
            fixed.append((tail - settle, tail, person.bedroom, "winding down"))
            tail -= settle
            wash = max(2.0, rng.gauss(6.0, 2.0)) / 60.0
            fixed.append((tail - wash, tail, BATHROOM, "bedtime"))
            tail -= wash
    if tail - head <= 1e-9:
        # Too short for the routine: one stay, wherever they were heading.
        return [(start, end, HALLWAY if arrived or leaving else KITCHEN, False, "")]

    for anchor in sorted(anchors, key=lambda a: a.start):
        a, b = max(anchor.start, head), min(anchor.end, tail)
        if b - a < 5.0 / 60.0:
            continue
        if any(a < f_end and b > f_start for f_start, f_end, _, _ in fixed):
            continue
        fixed.append((a, b, _resolve(person, anchor.place), anchor.label))

    fixed.sort(key=lambda item: item[0])
    stays: list[tuple[float, float, str, str]] = []
    moment = start
    previous: str | None = None
    for f_start, f_end, place, label in fixed:
        if f_start - moment > 1e-9:
            stays += _hops(person, moment, f_start, previous, rng)
        stays.append((f_start, f_end, place, label))
        moment = f_end
        previous = place
    if end - moment > 1e-9:
        stays += _hops(person, moment, end, previous, rng)
    return [
        (a, b, place, label == DAY_SLEEP, label)
        for a, b, place, label in stays
        if b - a > 1e-9
    ]


# --- Putting days together --------------------------------------------------


def _at(day: date, hours: float, tz: ZoneInfo) -> datetime:
    """A local hour of ``day`` (past 24 is the next day) as aware UTC."""
    whole, rest = divmod(hours, 24.0)
    local = datetime.combine(day + timedelta(days=int(whole)), time(), tzinfo=tz)
    return (local + timedelta(seconds=round(rest * 3600))).astimezone(UTC)


def _escort(
    days: dict[str, list[Segment]], household: Household, ctx: DayContext
) -> None:
    """Put a grown-up with the infant for bath and story time."""
    try:
        infant = household.person(INFANT)
    except KeyError:
        return
    order = [
        p
        for role in (SCHOOL_RUN_PARENT, OFFICE_PARENT, STUDENT)
        for p in household.people
        if p.role == role
    ]
    for segment in days[infant.slug]:
        if segment.label not in ("bath", "story"):
            continue
        for carer in order:
            timeline = days[carer.slug]
            if all(
                s.home and not s.asleep
                for s in timeline
                if s.start < segment.end and s.end > segment.start
            ):
                days[carer.slug] = _overlay(
                    timeline,
                    Segment(
                        segment.start,
                        segment.end,
                        segment.place,
                        False,
                        f"{segment.label} time",
                    ),
                )
                break


def _overlay(timeline: list[Segment], patch: Segment) -> list[Segment]:
    """Replace whatever a timeline holds over ``patch``'s span with it."""
    result: list[Segment] = []
    for segment in timeline:
        if segment.end <= patch.start or segment.start >= patch.end:
            result.append(segment)
            continue
        if segment.start < patch.start:
            result.append(replace(segment, end=patch.start))
        if segment.end > patch.end:
            result.append(replace(segment, start=patch.end))
    result.append(patch)
    result.sort(key=lambda s: s.start)
    return result


def _visitor_day(
    person: Person, ctx: DayContext, rng: random.Random
) -> list[tuple[float, float, str, bool, str]]:
    """A visitor's day: away, except for their visit."""
    visit: tuple[float, float] | None = None
    if person.role == CLEANER:
        visit = ctx.cleaner
    elif person.role == GUEST:
        visit = ctx.grandparents
    elif person.role == SECONDARY_FRIEND and ctx.secondary_social == "host":
        visit = (14.0, 17.5)
    elif person.role == INFANT_FRIEND and ctx.infant_friend is not None:
        visit = (ctx.infant_home, ctx.infant_friend)
    if visit is None:
        return [(DAY_START, DAY_END, OUT, False, "")]
    arrive, leave = visit
    label = "cleaning" if person.role == CLEANER else "visiting"
    stays = _home_stretch(
        person,
        arrive,
        leave,
        rng,
        woke=False,
        arrived=True,
        leaving=True,
        to_bed=False,
        anchors=[],
    )
    return [
        (DAY_START, arrive, OUT, False, label),
        *stays,
        (leave, DAY_END, OUT, False, label),
    ]


def _pet_day(
    pet: Person, ctx: DayContext, rng: random.Random, seed: int | str = 0
) -> list[tuple[float, float, str, bool, str]]:
    """The cat's day: long naps, meals in the kitchen, the odd night out.

    Asleep for any stay of over twenty minutes, bar the first few minutes
    of it (settling, or stretching on the way in). A dog is in all night
    and out only on its walks (``_walks``, shared with whoever walks it).
    """
    meals = [
        (7.0 + _g(rng, 10), KITCHEN),
        (17.5 + _g(rng, 15), KITCHEN),
    ]
    walks: list[tuple[float, float]] = []
    if pet.role == DOG:
        out_late = out_early = False
        walks = _walks(seed, ctx.day, ctx.weekend)
        if ctx.trip is not None:
            # Goes on the weekend away with them.
            away = {
                "leave": (17.5, DAY_END),
                "away": (DAY_START, DAY_END),
                "return": (DAY_START, 17.0),
            }
            walks = [away[ctx.trip]]
        meals = [
            (at, place) for at, place in meals if not any(a <= at < b for a, b in walks)
        ]
    else:
        out_late = rng.random() < 0.5
        out_early = rng.random() < 0.5
    timeline: list[tuple[float, float, str, bool, str]] = []
    moment = DAY_START
    if out_early:
        back = 6.0 + _g(rng, 30)
        timeline.append((moment, back, OUT, False, "out"))
        moment = back
    until = 23.0 + _g(rng, 30) if out_late else DAY_END
    previous: str | None = None
    stops = sorted(
        [
            *((at, place) for at, place in meals),
            *((a, ("walk", b)) for a, b in walks),
            (until, None),
        ],
        key=lambda item: item[0],
    )
    for at, place in stops:
        if at <= moment:
            continue
        for a, b, where, _ in _hops(pet, moment, at, previous, rng):
            settle = min(b, a + 3.0 / 60.0)
            timeline.append((a, settle, where, False, ""))
            if b - a > 20.0 / 60.0:
                timeline.append((settle, b, where, True, "napping"))
            elif b > settle:
                timeline.append((settle, b, where, False, ""))
            previous = where
        if isinstance(place, tuple):  # out on a walk until place[1]
            back = min(place[1], until)
            timeline.append((at, back, OUT, False, "walk"))
            moment, previous = back, None
        elif place is not None:
            finish = min(at + 0.15, until)
            timeline.append((at, finish, place, False, "fed"))
            moment, previous = finish, place
        else:
            moment = at
    if out_late:
        timeline.append((moment, DAY_END, OUT, False, "out"))
    return [item for item in timeline if item[1] > item[0]]


def family_day(
    household: Household, seed: int | str, day: date, tz: ZoneInfo
) -> dict[str, list[Segment]]:
    """Everyone's timeline for one household day (04:00 to 04:00 local).

    The residents, any visitors, and the pet, keyed by slug.
    """
    ctx = day_context(seed, day)
    days: dict[str, list[Segment]] = {}

    def segments(
        plan: list[tuple[float, float, str, bool, str]],
    ) -> list[Segment]:
        return [
            Segment(_at(day, a, tz), _at(day, b, tz), place, asleep, label)
            for a, b, place, asleep, label in plan
            if _at(day, b, tz) > _at(day, a, tz)
        ]

    for person in household.people:
        rng = random.Random(f"{seed}:{person.slug}:{day.isoformat()}")
        days[person.slug] = segments(_person_day(person, ctx, rng, seed))
    _escort(days, household, ctx)
    for visitor in household.visitors:
        rng = random.Random(f"{seed}:{visitor.slug}:{day.isoformat()}")
        days[visitor.slug] = segments(_visitor_day(visitor, ctx, rng))
    if household.pet is not None:
        rng = random.Random(f"{seed}:{household.pet.slug}:{day.isoformat()}")
        days[household.pet.slug] = segments(_pet_day(household.pet, ctx, rng, seed))
    if household.places:
        days = {
            slug: [
                replace(s, place=household.places.get(s.place, s.place))
                for s in timeline
            ]
            for slug, timeline in days.items()
        }
    return days


def _with_transits(
    timeline: list[Segment],
    seed: int | str,
    slug: str,
    household: Household | None = None,
) -> list[Segment]:
    """Walk through the rooms between two rooms.

    The family's house: through the hallway. A house with ``doors``:
    through every room on the shortest route, each its own short walk.
    Each walk's length is seeded by its own moment, so a walk comes out
    the same whichever window it is generated in.
    """
    if household is not None and household.doors:
        return _with_routes(timeline, seed, slug, household)
    result: list[Segment] = []
    for segment in timeline:
        previous = result[-1] if result else None
        if (
            previous is not None
            and previous.home
            and segment.home
            and previous.place != segment.place
            and HALLWAY not in (previous.place, segment.place)
        ):
            rng = random.Random(f"{seed}:{slug}:walk:{segment.start.isoformat()}")
            walk = timedelta(seconds=rng.uniform(15, 50))
            if previous.end - previous.start > 3 * walk:
                result[-1] = replace(previous, end=previous.end - walk)
                result.append(Segment(previous.end - walk, previous.end, HALLWAY))
            elif segment.end - segment.start > 3 * walk:
                result.append(Segment(segment.start, segment.start + walk, HALLWAY))
                segment = replace(segment, start=segment.start + walk)
        result.append(segment)
    return result


def _with_routes(
    timeline: list[Segment], seed: int | str, slug: str, household: Household
) -> list[Segment]:
    """``_with_transits`` for a house with a room plan.

    Coming home or going out also crosses the house: from the entrance
    (where ``HALLWAY`` is mapped) to the room, or back.
    """
    entrance = household.places.get(HALLWAY, HALLWAY)
    result: list[Segment] = []
    for segment in timeline:
        previous = result[-1] if result else None
        if previous is None or previous.place == segment.place:
            result.append(segment)
            continue
        if previous.home and segment.home:
            rooms = household.route(previous.place, segment.place)
        elif segment.home and segment.place != entrance:
            rooms = [entrance, *household.route(entrance, segment.place)]
        elif previous.home and previous.place != entrance:
            rooms = [*household.route(previous.place, entrance), entrance]
        else:
            rooms = []
        if rooms:
            rng = random.Random(f"{seed}:{slug}:walk:{segment.start.isoformat()}")
            steps = [timedelta(seconds=rng.uniform(8, 25)) for _ in rooms]
            total = sum(steps, timedelta())
            moment: datetime | None = None
            if previous.home and previous.end - previous.start > 3 * total:
                moment = previous.end - total
                result[-1] = replace(previous, end=moment)
            elif segment.home and segment.end - segment.start > 3 * total:
                moment = segment.start
                segment = replace(segment, start=segment.start + total)
            # Otherwise both stays are too short to walk out of: no walk.
            if moment is not None:
                for room, step in zip(rooms, steps, strict=True):
                    result.append(Segment(moment, moment + step, room))
                    moment += step
        result.append(segment)
    return result


def _merged(timeline: Iterable[Segment]) -> list[Segment]:
    """Join neighbouring segments that are the same place, state and label.

    Labels must match even at home: cooking running straight into dinner
    stays two segments, so what keys on a label (an oven, a meal's
    smells) still finds each one.
    """
    result: list[Segment] = []
    for segment in timeline:
        if segment.end <= segment.start:
            continue
        if result and (
            result[-1].place == segment.place
            and result[-1].asleep == segment.asleep
            and result[-1].end == segment.start
            and result[-1].label == segment.label
        ):
            result[-1] = replace(result[-1], end=segment.end)
            continue
        result.append(segment)
    return result


def timelines(
    household: Household,
    *,
    start: datetime,
    end: datetime,
    time_zone: str,
    seed: int | str,
) -> dict[str, list[Segment]]:
    """Everyone's timeline over ``[start, end)``, covering it without gaps.

    Days are generated whole and clipped, and every day is a function of
    the seed and its date alone, so two windows that overlap agree on the
    overlap.
    """
    whole = _whole_days(household, start=start, end=end, time_zone=time_zone, seed=seed)
    pet = household.pet.slug if household.pet is not None else None
    return {
        slug: _clip(joined, start, end) for slug, joined in whole.items() if slug != pet
    }


def pet_timeline(
    household: Household,
    *,
    start: datetime,
    end: datetime,
    time_zone: str,
    seed: int | str,
) -> list[Segment]:
    """The pet's timeline over ``[start, end)`` (empty without a pet).

    Kept apart from :func:`timelines`, which is people: a cat is never
    occupancy, only something that trips sensors.
    """
    if household.pet is None:
        return []
    whole = _whole_days(household, start=start, end=end, time_zone=time_zone, seed=seed)
    return _clip(whole[household.pet.slug], start, end)


def _clip(timeline: list[Segment], start: datetime, end: datetime) -> list[Segment]:
    return _merged(
        replace(s, start=max(s.start, start), end=min(s.end, end))
        for s in timeline
        if s.end > start and s.start < end
    )


def _whole_days(
    household: Household,
    *,
    start: datetime,
    end: datetime,
    time_zone: str,
    seed: int | str,
) -> dict[str, list[Segment]]:
    """Everyone's timeline over the whole household days ``[start, end)`` touches.

    Unclipped, so what is worked out from it (a sleep tracker's lag, a
    phone's) doesn't depend on where a window happens to start.
    """
    tz = ZoneInfo(time_zone)
    first = (start.astimezone(tz) - timedelta(hours=DAY_START)).date()
    last = (end.astimezone(tz) - timedelta(hours=DAY_START)).date()
    result: dict[str, list[Segment]] = {}
    day = first
    while day <= last:
        for slug, segments in family_day(household, seed, day, tz).items():
            result.setdefault(slug, []).extend(segments)
        day += timedelta(days=1)
    return {
        slug: _with_transits(_merged(segments), seed, slug, household)
        for slug, segments in result.items()
    }


# --- What the household's own devices report --------------------------------

#: A sleep tracker sleeps through a wake shorter than this (a trip to the loo).
_SLEEP_BRIDGE = timedelta(minutes=12)
#: How often a sleep-confidence app reports.
_CONFIDENCE_EVERY = timedelta(minutes=10)


def _clip_states(
    events: Sequence[tuple[datetime, bool]],
    initial: bool,
    start: datetime,
    end: datetime,
) -> list[tuple[datetime, bool]]:
    """A state's value at ``start``, then its changes before ``end``."""
    state = initial
    for moment, value in events:
        if moment > start:
            break
        state = value
    result = [(start, state)]
    for moment, value in events:
        if start < moment < end and value != result[-1][1]:
            result.append((moment, value))
    return result


def sleep_reports(
    household: Household,
    *,
    start: datetime,
    end: datetime,
    time_zone: str,
    seed: int | str,
) -> dict[str, list[tuple[datetime, bool]]]:
    """What each person's sleep tracker says: asleep or not, and when it changes.

    A tracker is not the truth. It takes a while to decide someone has
    fallen asleep, notices waking a few minutes late, and sleeps straight
    through a short wake in the night: someone on their way to the loo is
    still "asleep" in bed. Only people with a sleep sensor are included.

    Returns:
        Per person, the state at ``start`` followed by each change.
    """
    whole = _whole_days(household, start=start, end=end, time_zone=time_zone, seed=seed)
    reports: dict[str, list[tuple[datetime, bool]]] = {}
    for person in household.people:
        if person.sleep_sensor is None:
            continue
        timeline = whole[person.slug]
        spans: list[tuple[datetime, datetime]] = []
        for segment in timeline:
            if not segment.asleep:
                continue
            if spans and segment.start - spans[-1][1] <= _SLEEP_BRIDGE:
                spans[-1] = (spans[-1][0], segment.end)
            else:
                spans.append((segment.start, segment.end))
        events: list[tuple[datetime, bool]] = []
        for a, b in spans:
            # Each lag is seeded by its own moment: a window starting in the
            # night sees a different start to the span, but the same wake.
            onset_rng = random.Random(f"{seed}:{person.slug}:onset:{a.isoformat()}")
            wake_rng = random.Random(f"{seed}:{person.slug}:wake:{b.isoformat()}")
            # Asleep since before the days generated: already detected.
            onset = (
                a
                if a == timeline[0].start
                else a + timedelta(minutes=onset_rng.uniform(5, 20))
            )
            woke = (
                b
                if b == timeline[-1].end
                else b + timedelta(minutes=wake_rng.uniform(0, 4))
            )
            if onset < woke:
                events += [(onset, True), (woke, False)]
        initial = bool(timeline) and timeline[0].asleep
        reports[person.slug] = _clip_states(events, initial, start, end)
    return reports


def sleep_confidence(
    reports: Sequence[tuple[datetime, bool]],
    *,
    end: datetime,
    seed: int | str,
    slug: str,
) -> list[tuple[datetime, int]]:
    """A sleep app's 0-100 readings from what the tracker decided.

    High while it says asleep, low otherwise, with noise; one reading every
    ten minutes on a fixed clock grid, and one at each change. Each reading
    is seeded by its own moment, so windows agree.
    """
    readings: list[tuple[datetime, int]] = []

    def reading(moment: datetime, asleep: bool) -> int:
        rng = random.Random(f"{seed}:{slug}:confidence:{moment.isoformat()}")
        value = rng.gauss(88, 6) if asleep else rng.gauss(18, 12)
        return int(min(100, max(0, round(value))))

    step = int(_CONFIDENCE_EVERY.total_seconds())
    for index, (moment, asleep) in enumerate(reports):
        until = reports[index + 1][0] if index + 1 < len(reports) else end
        readings.append((moment, reading(moment, asleep)))
        tick = datetime.fromtimestamp(
            (int(moment.timestamp()) // step + 1) * step, tz=UTC
        )
        while tick < until:
            readings.append((tick, reading(tick, asleep)))
            tick += _CONFIDENCE_EVERY
    return readings


def phone_reports(
    household: Household,
    *,
    start: datetime,
    end: datetime,
    time_zone: str,
    seed: int | str,
) -> dict[str, list[tuple[datetime, bool]]]:
    """What each person's phone says: home or not, and when it changes.

    A phone notices a departure a few minutes late (the geofence is wider
    than the house) and an arrival a minute or two late (it joins the
    Wi-Fi). A trip shorter than that is never noticed at all. Only people
    with a phone are included.

    Returns:
        Per person, ``True`` for home: the state at ``start``, then changes.
    """
    whole = _whole_days(household, start=start, end=end, time_zone=time_zone, seed=seed)
    reports: dict[str, list[tuple[datetime, bool]]] = {}
    for person in household.people:
        if not person.phone:
            continue
        timeline = whole[person.slug]
        events: list[tuple[datetime, bool]] = []
        for before, after in pairwise(timeline):
            if before.home == after.home:
                continue
            rng = random.Random(f"{seed}:{person.slug}:phone:{after.start.isoformat()}")
            lag = rng.uniform(2, 6) if before.home else rng.uniform(0, 2)
            moment = after.start + timedelta(minutes=lag)
            if events and moment <= events[-1][0]:
                # Back before the phone noticed they'd gone.
                events.pop()
                continue
            events.append((moment, after.home))
        initial = bool(timeline) and timeline[0].home
        reports[person.slug] = _clip_states(events, initial, start, end)
    return reports


# --- From people to areas ---------------------------------------------------


@dataclass(frozen=True, slots=True)
class Presence:
    """How many people were in an area, and how many of them asleep.

    Attributes:
        start: Start, aware UTC.
        end: End, aware UTC.
        awake: People there and awake.
        asleep: People there and asleep.
    """

    start: datetime
    end: datetime
    awake: int
    asleep: int


def area_presence(people: dict[str, list[Segment]], place: str) -> list[Presence]:
    """Stretches when anyone was in a place, with head counts."""
    events: list[tuple[datetime, int, int]] = []
    for timeline in people.values():
        for segment in timeline:
            if segment.place != place:
                continue
            awake, asleep = (0, 1) if segment.asleep else (1, 0)
            events.append((segment.start, awake, asleep))
            events.append((segment.end, -awake, -asleep))
    events.sort(key=lambda e: e[0])
    result: list[Presence] = []
    awake = asleep = 0
    index = 0
    while index < len(events):
        moment = events[index][0]
        while index < len(events) and events[index][0] == moment:
            awake += events[index][1]
            asleep += events[index][2]
            index += 1
        if index < len(events):
            following = events[index][0]
            if awake + asleep > 0 and following > moment:
                if (
                    result
                    and result[-1].end == moment
                    and (result[-1].awake, result[-1].asleep) == (awake, asleep)
                ):
                    result[-1] = replace(result[-1], end=following)
                else:
                    result.append(Presence(moment, following, awake, asleep))
    return result


def entries(people: dict[str, list[Segment]], place: str) -> list[datetime]:
    """Every moment someone walked into a place."""
    moments: list[datetime] = []
    for timeline in people.values():
        # Not the window's first segment: being there at the start isn't
        # walking in.
        for before, segment in pairwise(timeline):
            if segment.place == place and before.place != place:
                moments.append(segment.start)
    return sorted(moments)


def exits(people: dict[str, list[Segment]], place: str) -> list[datetime]:
    """Every moment someone walked out of a place."""
    moments: list[datetime] = []
    for timeline in people.values():
        for segment, after in pairwise(timeline):
            if segment.place == place and after.place != place:
                moments.append(segment.end)
    return sorted(moments)


def front_door(people: dict[str, list[Segment]]) -> list[datetime]:
    """Every moment someone left or came home."""
    moments: list[datetime] = []
    for timeline in people.values():
        for before, after in pairwise(timeline):
            if before.home != after.home:
                moments.append(after.start)
    return sorted(set(moments))


@dataclass(frozen=True, slots=True)
class Departure:
    """Someone leaving or coming home, for the simulation."""

    at: datetime
    person: Person
    home: bool
    label: str


def comings_and_goings(
    household: Household, people: dict[str, list[Segment]]
) -> list[Departure]:
    """Everyone's departures and arrivals, oldest first."""
    result: list[Departure] = []
    for person in household.people:
        for before, after in pairwise(people[person.slug]):
            if before.home and not after.home:
                result.append(Departure(after.start, person, False, after.label))
            elif not before.home and after.home:
                result.append(Departure(after.start, person, True, before.label))
    result.sort(key=lambda d: d.at)
    return result


def anyone_home(people: dict[str, list[Segment]]) -> list[tuple[datetime, datetime]]:
    """Stretches when at least one person was home."""
    return _union(people, lambda segment: segment.home)


def awake_at_home(
    people: dict[str, list[Segment]],
) -> list[tuple[datetime, datetime]]:
    """Stretches when at least one person was home and awake."""
    return _union(people, lambda segment: segment.home and not segment.asleep)


def phone_counts(
    household: Household, people: dict[str, list[Segment]], places: Iterable[str]
) -> list[tuple[datetime, int]]:
    """How many phones were within reach of an access point, as it changed.

    Phones go where their owners go (the five-year-old has none). An access
    point covers a set of places, as one downstairs and one upstairs do in
    a real house.

    Returns:
        ``(moment, count)`` at the window start and at every change.
    """
    covered = set(places)
    events: list[tuple[datetime, int]] = []
    start: datetime | None = None
    for person in household.people:
        if not person.phone:
            continue
        for segment in people[person.slug]:
            start = segment.start if start is None else min(start, segment.start)
            if segment.place in covered:
                events += [(segment.start, 1), (segment.end, -1)]
    if start is None:
        return []
    events.sort()
    counts = [(start, 0)]
    count = 0
    for moment, delta in events:
        count += delta
        if moment == counts[-1][0]:
            counts[-1] = (moment, count)
        elif count != counts[-1][1]:
            counts.append((moment, count))
    return counts


#: Where the harness's house is (central London), for sunrise and sunset.
LATITUDE = 51.5
LONGITUDE = -0.12


def sun_times(day: date, tz: ZoneInfo) -> tuple[datetime, datetime]:
    """Sunrise and sunset at the house on a local date, aware UTC."""
    observer = LocationInfo(latitude=LATITUDE, longitude=LONGITUDE).observer
    times = sun(observer, date=day, tzinfo=tz)
    return times["sunrise"].astimezone(UTC), times["sunset"].astimezone(UTC)


def is_dark(moment: datetime, tz: ZoneInfo) -> bool:
    """Whether it is dark outside at a moment (before sunrise or after sunset)."""
    rise, set_ = sun_times(moment.astimezone(tz).date(), tz)
    return moment < rise or moment >= set_


def blind_moves(
    people: dict[str, list[Segment]],
    place: str,
    *,
    bedroom: bool,
    start: datetime,
    end: datetime,
    tz: ZoneInfo,
) -> tuple[bool, list[tuple[datetime, bool]]]:
    """When a room's blinds are opened and closed.

    Someone opens them, so it happens the first time someone awake is in
    the room after the day's opening time, and they are closed the first
    time someone is in after its closing time. A bedroom's open once its
    sleepers are up (from 06:00) and close when someone goes up for the
    night (from 19:30, or sunset if later); anywhere else they follow the
    daylight. Nobody in all day, nobody moves them.

    Returns:
        Whether they are open at ``start``, then ``(moment, opened)`` for
        each move.
    """
    # Awake in the room, or waking in it: someone getting up opens the
    # blinds on their way out to the bathroom.
    awake = sorted(
        (segment.start, segment.end)
        if not segment.asleep
        else (segment.end, segment.end + timedelta(minutes=1))
        for timeline in people.values()
        for segment in timeline
        if segment.place == place
    )

    def first_in(after: datetime, before: datetime) -> datetime | None:
        for a, b in awake:
            if b > after and a < before:
                return max(a, after)
        return None

    moves: list[tuple[datetime, bool]] = []
    day = start.astimezone(tz).date()
    last = end.astimezone(tz).date()
    while day <= last:
        rise, set_ = sun_times(day, tz)
        local_midnight = datetime.combine(day, time(), tzinfo=tz).astimezone(UTC)
        six = local_midnight + timedelta(hours=6)
        open_after = six if bedroom else max(six, rise)
        close_after = (
            max(local_midnight + timedelta(hours=19.5), set_) if bedroom else set_
        )
        midnight = local_midnight + timedelta(days=1)
        # Nobody opens the blinds with under an hour of the day left.
        if (
            opened := first_in(open_after, close_after - timedelta(hours=1))
        ) is not None:
            moves.append((opened, True))
        if (closed := first_in(close_after, midnight)) is not None:
            moves.append((closed, False))
        day += timedelta(days=1)

    local = start.astimezone(tz)
    rise, set_ = sun_times(local.date(), tz)
    initially_open = rise <= start < set_ and local.hour >= 8
    return initially_open, [(m, o) for m, o in moves if start <= m < end]


def _union(
    people: dict[str, list[Segment]], keep: Callable[[Segment], bool]
) -> list[tuple[datetime, datetime]]:
    """Stretches when anyone's segment passes ``keep``."""
    events: list[tuple[datetime, int]] = []
    for timeline in people.values():
        for segment in timeline:
            if keep(segment):
                events.append((segment.start, 1))
                events.append((segment.end, -1))
    events.sort(key=lambda e: (e[0], e[1]))
    spans: list[tuple[datetime, datetime]] = []
    count = 0
    opened: datetime | None = None
    for moment, delta in events:
        count += delta
        if count > 0 and opened is None:
            opened = moment
        elif count == 0 and opened is not None:
            if moment > opened:
                if spans and spans[-1][1] == opened:
                    spans[-1] = (spans[-1][0], moment)
                else:
                    spans.append((opened, moment))
            opened = None
    return spans


def vacation_spans(
    household: Household,
    *,
    start: datetime,
    end: datetime,
    time_zone: str,
    seed: int | str,
) -> list[tuple[datetime, datetime]]:
    """When the household would set vacation mode: away for the weekend, all of them.

    Only weekends away the student comes on count; when they stay home the
    house is not empty, and the family leaves vacation mode off.
    """
    tz = ZoneInfo(time_zone)
    spans: list[tuple[datetime, datetime]] = []
    day = (start.astimezone(tz) - timedelta(hours=DAY_START)).date() - timedelta(days=3)
    last = (end.astimezone(tz) - timedelta(hours=DAY_START)).date()
    while day <= last:
        if day.weekday() == 4:
            going, student_comes = _week_trip(seed, day)
            if going and student_comes:
                leave = _at(day, 17.5, tz)
                back = _at(day + timedelta(days=2), 17.0, tz)
                if back > start and leave < end:
                    spans.append((max(leave, start), min(back, end)))
        day += timedelta(days=1)
    return spans
