#!/usr/bin/env python3
"""Measure the error of the in-room position estimate (#1077) on made-up homes.

Each trial is a new home: a grid of rooms, receivers in sockets and on
walls, and a phone that walks to a spot and stays a while. Every second each
receiver may hear it; the signal becomes a distance and is smoothed as
Bermuda 0.8.7 does at its defaults (rewritten here from its source). The
estimator then gets the last distances and Bermuda's room, taken to be
right (the best case). Seeds are fixed, so a run repeats exactly.

The noise is a model, not a measurement. Where each figure comes from:

- Bermuda's defaults (its ``const.py`` and ``calculate_data``): -55 dBm at
  1 m, attenuation 3, an update every 1.05 s, 20 samples in an average that
  leans to the shortest, readings implying a retreat over 3 m/s ignored, and
  a distance forgotten after 30 s of silence.
- Path loss exponent 2.0 to 3.5 per home: the range usually quoted for
  indoor radio with and without obstructions (Rappaport, *Wireless
  Communications*, table of path loss exponents).
- Shadowing per receiver, fixed for the spot, and fading per sample: the
  log-normal model; the sizes (ordinary 5 and 4 dB) are assumptions within
  the 3 to 14 dB Rappaport reports for buildings.
- Loss through the body (up to 8 dB, facing away) and per wall (about
  5 dB), transmit power and receiver calibration (4 and 3 dB), heights, how
  often a receiver hears, and slow receivers: assumptions.

Usage:
    python scripts/simulate_plan_position.py [--trials N] [--seed N]
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from custom_components.area_occupancy.data.plan_position import Reading, estimate

REF_POWER = -55.0
ATTENUATION = 3.0
UPDATE = 1.05
SAMPLES = 20
MAX_VELOCITY = 3.0
TIMEOUT = 30.0
# Weaker than this isn't received.
FLOOR_DBM = -95.0


@dataclass(frozen=True)
class Noise:
    """The sizes of what goes wrong, in dB."""

    shadow: float
    fading: float
    body: float
    wall: float


NOISE = {
    "low": Noise(shadow=2, fading=2, body=4, wall=3),
    "ordinary": Noise(shadow=5, fading=4, body=8, wall=5),
    "high": Noise(shadow=8, fading=6, body=12, wall=7),
}
ROOMS = {
    "small 3x3 m": (3.0, 3.0),
    "ordinary 4x4 m": (4.0, 4.0),
    "large 6x5 m": (6.0, 5.0),
}
COLUMNS, ROWS = 3, 2


class Receiver:
    """One receiver: where it is, how it errs, and Bermuda's state for it."""

    def __init__(self, rng: random.Random, x: float, z: float, noise: Noise) -> None:
        """A receiver at a spot, with its own faults drawn."""
        self.x, self.z = x, z
        self.height = rng.uniform(0.3, 2.2)
        self.offset = rng.gauss(0, 3) + rng.gauss(0, noise.shadow)
        # A quarter are slow to report (adapters, busy proxies).
        self.hears = 0.15 if rng.random() < 0.25 else 0.6
        self.distance: float | None = None
        self.raws: list[tuple[float, float]] = []
        self.window: list[float] = []
        self.raw = 0.0
        self.heard_at = -math.inf

    def update(self, now: float, rssi: float | None) -> None:
        """One update cycle, as Bermuda's ``calculate_data``."""
        if rssi is not None:
            self.raw = 10 ** ((REF_POWER - rssi) / (10 * ATTENUATION))
            self.raws = [(self.raw, now), *self.raws][:10]
            self.heard_at = now
        if self.distance is None:
            if rssi is not None:
                self.distance, self.window = self.raw, [self.raw]
            return
        if rssi is None and now - self.heard_at > TIMEOUT:
            self.distance, self.window = None, []
            return
        velocity = 0.0
        if len(self.raws) > 1:
            newest, when = self.raws[0]
            velocity = (newest - self.raws[1][0]) / (when - self.raws[1][1])
            if velocity >= 0:
                velocity = max(
                    [velocity] + [(newest - d) / (when - t) for d, t in self.raws[2:]]
                )
        kept = self.window[0] if velocity > MAX_VELOCITY and self.window else self.raw
        self.window = [kept, *self.window][:SAMPLES]
        lowest, total = self.raw, 0.0
        for value in self.window:
            lowest = min(lowest, value)
            total += lowest
        self.distance = min(total / len(self.window), self.raw)


@dataclass
class Trial:
    """One home's answer, its baselines and the truth."""

    truth: tuple[float, float]
    centre: tuple[float, float]
    nearest: tuple[float, float]
    found: tuple[float, float] | None
    radius: float | None


def _home(
    rng: random.Random,
    size: tuple[float, float],
    count: int,
    noise: Noise,
    same_room: bool,
) -> tuple[tuple[int, int], list[Receiver]]:
    """The phone's room and the receivers: one a room, at a wall."""
    width, depth = size
    rooms = [(i, j) for i in range(COLUMNS) for j in range(ROWS)]
    room = rng.choice(rooms)
    if same_room:
        corners = [(0.15, 0.15), (0.85, 0.85), (0.85, 0.15), (0.15, 0.85)]
        spots = [((room[0] + a) * width, (room[1] + b) * depth) for a, b in corners]
    else:
        others = rng.sample([r for r in rooms if r != room], len(rooms) - 1)
        spots = []
        for i, j in [room, *others]:
            along, side = rng.uniform(0.1, 0.9), rng.randrange(4)
            a, b = [(along, 0.03), (0.97, along), (along, 0.97), (0.03, along)][side]
            spots.append(((i + a) * width, (j + b) * depth))
    return room, [Receiver(rng, x, z, noise) for x, z in spots[:count]]


def trial(
    rng: random.Random,
    size: tuple[float, float],
    count: int,
    noise: Noise,
    same_room: bool = False,
) -> Trial:
    """Walk to a spot, stay, and estimate from what Bermuda then shows."""
    width, depth = size
    room, receivers = _home(rng, size, count, noise, same_room)
    exponent = rng.uniform(2.0, 3.5)
    power = REF_POWER + rng.gauss(0, 4)
    walls = [noise.wall * rng.uniform(0.6, 1.4) for _ in range(COLUMNS + ROWS)]

    def spot(i: int, j: int) -> tuple[float, float]:
        return (i + rng.uniform(0.05, 0.95)) * width, (
            j + rng.uniform(0.05, 0.95)
        ) * depth

    start = spot(rng.randrange(COLUMNS), rng.randrange(ROWS))
    truth = spot(*room)
    walk = math.dist(start, truth)  # at 1 m/s
    end = walk + rng.uniform(5, 90)
    heading = rng.uniform(0, math.tau)
    now = 0.0
    while now <= end:
        part = min(1.0, now / walk) if walk else 1.0
        x = start[0] + (truth[0] - start[0]) * part
        z = start[1] + (truth[1] - start[1]) * part
        for r in receivers:
            rssi = None
            if rng.random() < r.hears:
                flat = math.hypot(x - r.x, z - r.z)
                away = math.cos(math.atan2(r.z - z, r.x - x) - heading)
                crossed = sum(
                    walls[k]
                    for k in range(1, COLUMNS)
                    if (x - k * width) * (r.x - k * width) < 0
                ) + sum(
                    walls[COLUMNS + k]
                    for k in range(1, ROWS)
                    if (z - k * depth) * (r.z - k * depth) < 0
                )
                signal = (
                    power
                    - 10
                    * exponent
                    * math.log10(max(0.3, math.hypot(flat, r.height - 1.0)))
                    + r.offset
                    - noise.body * max(0.0, -away)
                    - crossed
                    + rng.gauss(0, noise.fading)
                )
                if signal > FLOOR_DBM:
                    rssi = round(signal)
            r.update(now, rssi)
        now += UPDATE
    heard = [r for r in receivers if r.distance is not None]
    outline = [
        (room[0] * width, room[1] * depth),
        ((room[0] + 1) * width, room[1] * depth),
        ((room[0] + 1) * width, (room[1] + 1) * depth),
        (room[0] * width, (room[1] + 1) * depth),
    ]
    centre = ((room[0] + 0.5) * width, (room[1] + 0.5) * depth)
    nearest = centre
    if heard:
        # Kept in the room, as Bermuda's room wins: the stronger baseline.
        r = min(heard, key=lambda r: r.distance or math.inf)
        nearest = (
            min(max(r.x, outline[0][0]), outline[2][0]),
            min(max(r.z, outline[0][1]), outline[2][1]),
        )
    found = estimate(
        [Reading(r.x, r.z, "f", r.distance) for r in heard if r.distance is not None],
        outline,
        "f",
    )
    return Trial(
        truth,
        centre,
        nearest,
        None if found is None else (found.x, found.z),
        None if found is None else found.radius,
    )


def _pair(errors: list[float]) -> str:
    """Median and 90th percentile."""
    if len(errors) < 2:
        return "-"
    return f"{statistics.median(errors):.2f} / {statistics.quantiles(errors, n=10)[-1]:.2f}"


def row(label: str, trials: list[Trial]) -> str:
    """One line of the table: metres, median / 90th percentile."""
    shown = [t for t in trials if t.found is not None]
    mine = [math.dist(t.truth, t.found) for t in shown if t.found]
    centre = [math.dist(t.truth, t.centre) for t in shown]
    nearest = [math.dist(t.truth, t.nearest) for t in shown]
    inside = sum(error <= (t.radius or 0) for error, t in zip(mine, shown, strict=True))
    closer = sum(a < b for a, b in zip(mine, centre, strict=True))
    radius = statistics.median([t.radius or 0 for t in shown]) if shown else 0
    return (
        f"| {label} | {len(shown) / len(trials):.0%} | {_pair(mine)} | {_pair(centre)} "
        f"| {_pair(nearest)} | {closer / max(1, len(shown)):.0%} | {inside / max(1, len(shown)):.0%} | {radius:.2f} |"
    )


def main() -> None:
    """Print the tables."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--trials", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=1077)
    args = parser.parse_args()
    cells = [
        (f"{count} receivers, {room}, {level} noise", size, count, NOISE[level], False)
        for count, room, level in [
            (3, "ordinary 4x4 m", "ordinary"),
            (4, "ordinary 4x4 m", "ordinary"),
            (6, "ordinary 4x4 m", "ordinary"),
            (4, "small 3x3 m", "ordinary"),
            (4, "large 6x5 m", "ordinary"),
            (4, "ordinary 4x4 m", "low"),
            (4, "ordinary 4x4 m", "high"),
        ]
        for size in [ROOMS[room]]
    ]
    cells.append(
        (
            "4 in the room's own corners, 4x4 m, ordinary noise",
            (4.0, 4.0),
            4,
            NOISE["ordinary"],
            True,
        )
    )
    print("Errors in metres, median / 90th percentile, over the trials with an answer.")
    print(
        "| Case | Answered | Estimate | Room centre | Nearest receiver | Beats centre | Truth in circle | Median radius |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for index, (label, size, count, noise, same_room) in enumerate(cells):
        rng = random.Random(args.seed * 100 + index)
        print(
            row(
                label,
                [trial(rng, size, count, noise, same_room) for _ in range(args.trials)],
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
