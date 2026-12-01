"""Live simulation: drive a running instance's mock sensors in real time.

A seeded instance has a past but stands still: nothing moves unless someone
flips a knob. This module carries the same generator forward from now. Each
area's routine produces occupancy, each sensor follows it, and the resulting
changes are replayed against the instance's input helpers as they fall due,
so probabilities, decay, the Occupancy page and every learner move as they
would in a lived-in home.

``speed`` compresses the wait between changes for a quick look; the
routine still follows the clock the plan was generated against, so at high
speed the hours no longer match the time of day.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise
import random
import time
from zoneinfo import ZoneInfo

from homeassistant.util import dt as dt_util

from . import history, household
from .client import ApiError, Client
from .instance import Instance
from .mock_config import (
    ROOM_AWAY,
    ROOM_UNKNOWN,
    VACATION_KNOB,
    knob_entity,
    online_knob,
    person_knob,
    phone_knob,
    room_knob,
    sleep_knob,
)
from .profiles import (
    CHANNELS,
    FAULT_DROPOUTS,
    FAULT_OFFLINE,
    FAULT_SILENT,
    MODEL_BUTTON,
    Profile,
    entity_id,
)
from .score import TRUTH_FILE, TruthLog

#: The state a change gives an ``input_button`` helper: press it.
PRESS = "press"


@dataclass(frozen=True, slots=True)
class Change:
    """One knob change due at a moment.

    Attributes:
        at: When it falls due, aware UTC.
        knob: The input helper to move.
        state: The state to move it to.
        area: The area's name, for the log.
        occupancy: For an area's own occupancy change, whether it starts or
            ends a visit; ``None`` for a sensor change.
        note: A line for the log (someone leaving or coming home).
    """

    at: datetime
    knob: str
    state: str
    area: str
    occupancy: bool | None = None
    note: str | None = None


def _room_tracking(
    profile: Profile,
    people: dict[str, list[household.Segment]],
    *,
    start: datetime,
    seed: str,
) -> list[Change]:
    """Room trackers, as BLE area sensors report: late, coarse, a little noisy.

    A phone's area is updated 10-45 s after its owner moves, a stay of
    under half a minute is never noticed, a place with no area reads
    ``Unknown`` and away reads ``Away``, and now and then the signal
    bleeds and it reports the next room for a minute or two.
    """
    assert profile.household is not None
    names = {area.slug: area.name for area in profile.areas}
    neighbours = {
        area.slug: [names[slug] for slug in area.adjacent if slug in names]
        for area in profile.areas
    }
    changes: list[Change] = []
    for person in profile.household.people:
        if not person.phone:
            continue
        knob = room_knob(person)

        def label(segment: household.Segment) -> str:
            if not segment.home:
                return ROOM_AWAY
            return names.get(segment.place, ROOM_UNKNOWN)

        timeline = people[person.slug]
        last = label(timeline[0])
        changes.append(Change(start, knob, last, ""))
        for segment in timeline[1:]:
            if segment.end - segment.start < timedelta(seconds=30):
                continue
            here = label(segment)
            if here == last:
                continue
            rng = random.Random(f"{seed}:{person.slug}:ble:{segment.start.isoformat()}")
            seen = segment.start + timedelta(seconds=rng.uniform(10, 45))
            if seen >= segment.end:
                continue
            changes.append(Change(seen, knob, here, ""))
            last = here
            bleed = neighbours.get(segment.place)
            if bleed and rng.random() < 0.05:
                wrong_at = seen + timedelta(seconds=rng.uniform(60, 300))
                back_at = wrong_at + timedelta(seconds=rng.uniform(60, 180))
                if back_at < segment.end:
                    changes.append(Change(wrong_at, knob, rng.choice(bleed), ""))
                    changes.append(Change(back_at, knob, here, ""))
    return changes


def _household_changes(
    profile: Profile,
    *,
    start: datetime,
    end: datetime,
    time_zone: str,
    seed: str,
) -> list[Change]:
    """The household's presence switches, set at ``start`` and as people move."""
    people_home = profile.household
    assert people_home is not None
    people = household.timelines(
        people_home, start=start, end=end, time_zone=time_zone, seed=seed
    )
    changes: list[Change] = []
    for person in people_home.people:
        first = people[person.slug][0]
        changes.append(
            Change(start, person_knob(person), "on" if first.home else "off", "")
        )
    for move in household.comings_and_goings(people_home, people):
        verb = "comes home" if move.home else "leaves"
        reason = f" ({move.label})" if move.label else ""
        changes.append(
            Change(
                move.at,
                person_knob(move.person),
                "on" if move.home else "off",
                "",
                note=f"{move.person.name} {verb}{reason}",
            )
        )
    changes += _room_tracking(profile, people, start=start, seed=seed)
    # Visitors move no helper (no phone, no person entity): a log line only.
    for visitor in people_home.visitors:
        for before, after in pairwise(people[visitor.slug]):
            if before.home != after.home:
                verb = "arrives" if after.home else "leaves"
                changes.append(
                    Change(after.start, "", "", "", note=f"{visitor.name} {verb}")
                )
    window = {"start": start, "end": end, "time_zone": time_zone, "seed": seed}
    by_slug = {person.slug: person for person in people_home.people}
    for slug, states in household.phone_reports(people_home, **window).items():
        knob = phone_knob(by_slug[slug])
        changes += [
            Change(at, knob, "on" if home else "off", "") for at, home in states
        ]
    for slug, states in household.sleep_reports(people_home, **window).items():
        person = by_slug[slug]
        knob = sleep_knob(person)
        if person.sleep_sensor == household.SLEEP_CONFIDENCE:
            changes += [
                Change(at, knob, str(value), "")
                for at, value in household.sleep_confidence(
                    states, end=end, seed=seed, slug=slug
                )
            ]
        else:
            changes += [
                Change(at, knob, "on" if asleep else "off", "") for at, asleep in states
            ]
    spans = household.vacation_spans(
        people_home, start=start, end=end, time_zone=time_zone, seed=seed
    )
    on_at_start = any(a <= start < b for a, b in spans)
    changes.append(Change(start, VACATION_KNOB, "on" if on_at_start else "off", ""))
    for a, b in spans:
        if a > start:
            changes.append(
                Change(a, VACATION_KNOB, "on", "", note="vacation mode on: all away")
            )
        if b < end:
            changes.append(
                Change(b, VACATION_KNOB, "off", "", note="vacation mode off")
            )
    return changes


def plan(
    profile: Profile,
    *,
    start: datetime,
    hours: float,
    time_zone: str,
    seed: str,
    household_seed: str | None = None,
    truth: TruthLog | None = None,
) -> list[Change]:
    """Every change over the coming hours, in order.

    Args:
        profile: The instance's profile.
        start: Where the plan begins, aware UTC.
        hours: How far ahead to plan.
        time_zone: Instance time zone, for the routines.
        seed: Random seed; a fresh one per run keeps runs different.
        household_seed: Seed for the household's lives, ``seed`` by
            default; the same across consecutive windows so people carry
            on from one to the next.
        truth: Where to record each area's real occupancy over the plan,
            for ``harness score``.

    Returns:
        The changes, oldest first. The first change per sensor sets its
        state at ``start``, so the plan begins from a consistent house.
    """
    end = start + timedelta(hours=hours)
    lives = seed if household_seed is None else household_seed
    histories = history.generate(
        profile,
        days=0,
        time_zone=time_zone,
        seed=seed,
        start=start,
        end=end,
        household_seed=lives,
    )
    changes: list[Change] = []
    if profile.household is not None:
        changes += _household_changes(
            profile, start=start, end=end, time_zone=time_zone, seed=lives
        )
    if truth is not None:
        truth.window(start, end)
    for area in profile.areas:
        generated = histories[area.slug]
        if truth is not None:
            for run in generated.occupied:
                truth(area.name, run.start, run.end)
        # With a household the log follows people instead: rooms change
        # hands every few minutes, and who left the house says more.
        if profile.household is None:
            changes.extend(
                Change(run.start, "", "", area.name, occupancy=True)
                for run in generated.occupied
                if run.start > start
            )
            changes.extend(
                Change(run.end, "", "", area.name, occupancy=False)
                for run in generated.occupied
                if run.end < generated.end
            )
        by_entity = {sensor.entity_id: sensor for sensor in generated.sensors}
        for channel, count in area.channels.items():
            spec = CHANNELS[channel]
            for index in range(1, count + 1):
                fault = area.fault(channel, index)
                if fault in (FAULT_SILENT, FAULT_OFFLINE):
                    continue
                sensor = by_entity[entity_id(area, channel, index)]
                knob = knob_entity(area, channel, index)
                if fault == FAULT_DROPOUTS:
                    online = f"input_boolean.{online_knob(area, channel, index)}"
                    changes.append(Change(start, online, "on", area.name))
                    for a, b in sensor.offline:
                        changes.append(Change(a, online, "off", area.name))
                        if b < end:
                            changes.append(Change(b, online, "on", area.name))
                if spec.is_numeric:
                    changes.extend(
                        Change(at, knob, str(value), area.name)
                        for at, value in sensor.samples
                    )
                elif spec.model == MODEL_BUTTON:
                    # A button is pressed, not held: one press per press.
                    changes.extend(
                        Change(run.start, knob, PRESS, area.name)
                        for run in sensor.runs
                        if run.active and run.start > start
                    )
                else:
                    changes.extend(
                        Change(run.start, knob, state, area.name)
                        for run, state in zip(
                            sensor.runs, history.run_states(spec, sensor), strict=True
                        )
                    )
    changes.sort(key=lambda change: change.at)
    return changes


#: The helper that pauses the simulation: off (the default) simulates, on
#: leaves the sensors to whoever is moving them by hand.
PAUSE_SWITCH = "input_boolean.harness_pause_simulation"

#: Hours planned at a time; a run without an end plans one window after
#: another.
WINDOW_HOURS = 24.0

#: Seconds between looks at the pause switch.
PAUSE_CHECK_SECONDS = 10.0

#: Give up once Home Assistant has been unreachable this long, so a
#: companion doesn't outlive a crashed instance.
GIVE_UP_SECONDS = 300.0


def _windows(
    profile: Profile,
    *,
    start: datetime,
    hours: float | None,
    time_zone: str,
    seed: str,
    truth: TruthLog | None = None,
) -> Iterator[Change]:
    """The plan, a window at a time, for ``hours`` or without end."""
    window = 0
    while hours is None or window * WINDOW_HOURS < hours:
        offset = window * WINDOW_HOURS
        span = WINDOW_HOURS if hours is None else min(WINDOW_HOURS, hours - offset)
        yield from plan(
            profile,
            start=start + timedelta(hours=offset),
            hours=span,
            time_zone=time_zone,
            seed=f"{seed}:{window}",
            # One household for the whole run: tomorrow's window continues
            # today's people rather than inventing new ones.
            household_seed=seed,
            truth=truth,
        )
        window += 1


class _PauseSwitch:
    """Whether to simulate, read from the pause helper at most every few seconds."""

    def __init__(self, client: Client, clock: Callable[[], float]) -> None:
        self._client = client
        self._clock = clock
        self._checked = -PAUSE_CHECK_SECONDS
        self._on = True

    def simulating(self) -> bool:
        if self._clock() - self._checked >= PAUSE_CHECK_SECONDS:
            self._checked = self._clock()
            state = self._client.state(PAUSE_SWITCH)
            # No switch (an instance built before it existed): simulate.
            self._on = state is None or state.get("state") != "on"
        return self._on


def run(
    instance: Instance,
    *,
    hours: float | None,
    speed: float,
    seed: str | None = None,
    log: Callable[[str], None] = print,
    client: Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Replay the routine against a running instance until it ends or Ctrl-C.

    Args:
        instance: A running instance.
        hours: How many simulated hours to run for; ``None`` runs until
            stopped (the companion ``start`` launches).
        speed: How many simulated seconds pass per real second.
        seed: Random seed, a fresh one per run when omitted.
        log: Where progress lines go.
        client: An authenticated client, the instance's own by default.
        sleep: How to wait (tests pass a fake).
        clock: A monotonic clock (tests pass a fake).

    Returns:
        The number of changes applied.
    """
    # The truth only matches the clock at real time (at speed, changes land
    # before the times they were planned for), and only when this drives
    # the instance's own Home Assistant.
    truth = (
        TruthLog(instance.path / TRUTH_FILE) if speed == 1 and client is None else None
    )
    client = client or instance.client()
    tz = ZoneInfo(str(instance.meta["time_zone"]))
    start = dt_util.utcnow()
    seed = seed or start.isoformat()
    span = "until stopped" if hours is None else f"{hours:g} h"
    log(
        f"simulating {span} at {speed:g}x across {len(instance.profile.areas)} "
        f"areas; turning {PAUSE_SWITCH} on pauses it (Ctrl-C to stop)"
    )
    pause = _PauseSwitch(client, clock)
    applied = 0
    paused = False
    paused_at: datetime | None = None
    failing_since: float | None = None
    # Helpers whose last write failed, and since when (sim time): the
    # truth isn't what they show until a later write to them lands.
    failed: dict[str, datetime] = {}
    wall_start = clock()
    try:
        for change in _windows(
            instance.profile,
            start=start,
            hours=hours,
            time_zone=str(instance.meta["time_zone"]),
            seed=seed,
            truth=truth,
        ):
            due = (change.at - start).total_seconds() / speed
            wait = due - (clock() - wall_start)
            if wait > 0:
                sleep(wait)
            stamp = change.at.astimezone(tz).strftime("%H:%M")
            if change.note is not None:
                log(f"{stamp}  {change.note}")
            if change.occupancy is not None:
                verb = "someone arrives" if change.occupancy else "empty again"
                log(f"{stamp}  {change.area}: {verb}")
                continue
            if not change.knob:
                continue
            try:
                if not pause.simulating():
                    if not paused:
                        log(f"{stamp}  paused ({PAUSE_SWITCH} is on)")
                        paused_at = change.at
                    paused = True
                    continue
                if paused:
                    log(f"{stamp}  resumed")
                    paused = False
                    if truth is not None and paused_at is not None:
                        # Moved by hand meanwhile: not the truth's doing.
                        truth.gap(paused_at, change.at)
                client.set_state(change.knob, change.state)
                applied += 1
                failing_since = None
                since = failed.pop(change.knob, None)
                if truth is not None and since is not None:
                    truth.gap(since, change.at)
            except (ApiError, OSError) as err:
                log(f"could not set {change.knob}: {err}")
                failed.setdefault(change.knob, change.at)
                failing_since = failing_since if failing_since is not None else clock()
                if clock() - failing_since >= GIVE_UP_SECONDS:
                    log(
                        f"Home Assistant unreachable for {GIVE_UP_SECONDS:.0f}s; "
                        "stopping"
                    )
                    break
    except KeyboardInterrupt:
        log("stopped")
    finally:
        if truth is not None:
            # The plan ran ahead of the clock; what wasn't driven isn't truth.
            stopped = paused_at if paused else dt_util.utcnow()
            if failed:
                # A helper still wrong when playback ended: no truth since.
                stopped = min(stopped, *failed.values())
            truth.gap(stopped, stopped + timedelta(days=3650))
    log(f"applied {applied} sensor changes")
    return applied
