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

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
import time
from zoneinfo import ZoneInfo

from homeassistant.util import dt as dt_util

from . import history
from .client import ApiError, Client
from .instance import Instance
from .mock_config import knob_entity
from .profiles import CHANNELS, FAULT_OFFLINE, FAULT_SILENT, Profile, entity_id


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
    """

    at: datetime
    knob: str
    state: str
    area: str
    occupancy: bool | None = None


def plan(
    profile: Profile,
    *,
    start: datetime,
    hours: float,
    time_zone: str,
    seed: str,
) -> list[Change]:
    """Every change over the coming hours, in order.

    Args:
        profile: The instance's profile.
        start: Where the plan begins, aware UTC.
        hours: How far ahead to plan.
        time_zone: Instance time zone, for the routines.
        seed: Random seed; a fresh one per run keeps runs different.

    Returns:
        The changes, oldest first. The first change per sensor sets its
        state at ``start``, so the plan begins from a consistent house.
    """
    histories = history.generate(
        profile,
        days=0,
        time_zone=time_zone,
        seed=seed,
        start=start,
        end=start + timedelta(hours=hours),
    )
    changes: list[Change] = []
    for area in profile.areas:
        generated = histories[area.slug]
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
                if spec.is_numeric:
                    changes.extend(
                        Change(at, knob, str(value), area.name)
                        for at, value in sensor.samples
                    )
                else:
                    changes.extend(
                        Change(
                            run.start,
                            knob,
                            spec.active_states[0] if run.active else spec.idle_state,
                            area.name,
                        )
                        for run in sensor.runs
                    )
    changes.sort(key=lambda change: change.at)
    return changes


def run(
    instance: Instance,
    *,
    hours: float,
    speed: float,
    seed: str | None = None,
    log: Callable[[str], None] = print,
    client: Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Replay a plan against a running instance until it ends or Ctrl-C.

    Args:
        instance: A running instance.
        hours: How many simulated hours to run for.
        speed: How many simulated seconds pass per real second.
        seed: Random seed, a fresh one per run when omitted.
        log: Where progress lines go.
        client: An authenticated client, the instance's own by default.
        sleep: How to wait (tests pass a fake).

    Returns:
        The number of changes applied.
    """
    client = client or instance.client()
    tz = ZoneInfo(str(instance.meta["time_zone"]))
    start = dt_util.utcnow()
    seed = seed or start.isoformat()
    changes = plan(
        instance.profile,
        start=start,
        hours=hours,
        time_zone=str(instance.meta["time_zone"]),
        seed=seed,
    )
    sensors = sum(1 for change in changes if change.knob)
    log(
        f"simulating {hours:g} h at {speed:g}x: {sensors} sensor changes "
        f"across {len(instance.profile.areas)} areas (Ctrl-C to stop)"
    )
    applied = 0
    wall_start = time.monotonic()
    try:
        for change in changes:
            due = (change.at - start).total_seconds() / speed
            wait = due - (time.monotonic() - wall_start)
            if wait > 0:
                sleep(wait)
            if change.occupancy is not None:
                stamp = change.at.astimezone(tz).strftime("%H:%M")
                verb = "someone arrives" if change.occupancy else "empty again"
                log(f"{stamp}  {change.area}: {verb}")
                continue
            try:
                client.set_state(change.knob, change.state)
                applied += 1
            except ApiError as err:
                log(f"could not set {change.knob}: {err}")
    except KeyboardInterrupt:
        log("stopped")
    log(f"applied {applied} sensor changes")
    return applied
