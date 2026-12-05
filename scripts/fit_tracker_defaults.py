#!/usr/bin/env python3
"""Fit the room tracker's shipped defaults from harness truth (#743).

The room tracker (``custom_components/area_occupancy/data/room_tracker.py``)
starts every home from defaults: transitions per room purpose group and
emissions per sensor kind. They come from here: each room of each given
harness instance is fitted against the truth the harness drove, with the
integration's own fitting code, and the fits are averaged per group and
per kind into ``room_tracker_defaults.json``.

``evaluate`` grades one instance the way a home would run: the defaults,
then the room's own daily fit on its hindsight empty labels, then the live
(causal) filter and the on/clear decision, against the truth and next to
the integration's recorded Occupancy Status. Fit on one set of instances
and evaluate on another to see whether the defaults carry over.

Usage:
    python scripts/fit_tracker_defaults.py fit INSTANCE [INSTANCE ...]
        [--output PATH] [--iterations N]
    python scripts/fit_tracker_defaults.py evaluate INSTANCE
        [--defaults PATH] [--on F] [--clear F]
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ruff: noqa: T201
from custom_components.area_occupancy.data import room_tracker as rt
from harness.score import read_states, status_entity
from harness.tracker_replay import RoomReplay, replay

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent.parent
    / "custom_components/area_occupancy/data/room_tracker_defaults.json"
)
#: EM rounds when fitting a room against its truth.
TRUTH_ITERATIONS = 10


def _truth_labels(room: RoomReplay) -> np.ndarray:
    labels = np.where(room.occupied == 1, 0, 1).astype(np.int8)
    labels[room.steps.observed == 0] = -1
    return labels


def fit_defaults(instances: list[Path], iterations: int) -> dict:
    """Fit every room against its truth and pool per group and kind.

    Pooled by how long each room spent in each state, not one room one
    vote: what a still person does is learned from rooms where people were
    still. A nearly-always-empty guest room says a lot about empty rooms
    and next to nothing about sleepers.
    """
    Weighted = tuple[np.ndarray, np.ndarray]  # (values, weight per state)
    transitions: dict[str, list[Weighted]] = {}
    emissions: dict[str, dict[str, list[Weighted]]] = {}
    all_kinds: dict[str, list[Weighted]] = {}
    for instance in instances:
        for room in replay(instance):
            if not room.channels:
                continue
            start = rt.TrackerParams(
                rt.initial_transitions(),
                [rt.initial_emissions() for _ in room.channels],
            )
            fitted, smoothed = rt.fit(
                start, room.steps, _truth_labels(room), iterations=iterations
            )
            # Steps spent in each state, by the fit's own (truth-clamped) view.
            mass = smoothed[room.steps.observed.astype(bool)].sum(axis=0)
            transitions.setdefault(room.group, []).append((fitted.transitions, mass))
            for kind, table in zip(room.kinds, fitted.emissions, strict=True):
                emissions.setdefault(room.group, {}).setdefault(kind, []).append(
                    (table, mass)
                )
                all_kinds.setdefault(kind, []).append((table, mass))
            print(
                f"  fitted {instance.name} / {room.name} ({room.group})",
                file=sys.stderr,
            )

    def pool_transitions(items: list[Weighted]) -> np.ndarray:
        # Each row (from-state) weighted by the time spent in that state.
        num = sum(m * w[None, :, None] for m, w in items)
        den = sum(w[None, :, None] for _, w in items)
        return num / np.maximum(den, 1e-12)

    def pool_emissions(items: list[Weighted]) -> np.ndarray:
        num = sum(t * w[:, None, None] for t, w in items)
        den = sum(w[:, None, None] for _, w in items)
        return num / np.maximum(den, 1e-12)

    groups = {}
    for group, items in transitions.items():
        groups[group] = {
            "transitions": pool_transitions(items).tolist(),
            # A kind a group has never had falls back to every group's.
            "emissions": {
                kind: pool_emissions(
                    emissions[group].get(kind, all_kinds[kind])
                ).tolist()
                for kind in all_kinds
            },
        }
    return {
        "fitted": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": [instance.name for instance in instances],
        "groups": groups,
    }


def _decide(p_occ: np.ndarray, on: float, clear: float) -> np.ndarray:
    """Occupied at ``on`` or above, until it falls below ``clear``."""
    out = np.zeros(p_occ.shape[0], dtype=np.int8)
    state = 0
    for t, p in enumerate(p_occ):
        state = 1 if p >= on else (0 if p < clear else state)
        out[t] = state
    return out


def _grade(
    pred: np.ndarray, truth: np.ndarray, covered: np.ndarray
) -> tuple[float, float, float, int]:
    """Accuracy, recall, phantom hours, false clears (a minute or longer)."""
    sel = covered.astype(bool)
    p, t = pred[sel], truth[sel]
    accuracy = float((p == t).mean())
    recall = float((p & t).sum() / max(t.sum(), 1))
    phantom = float((p & (1 - t)).sum()) * rt.STEP_SECONDS / 3600
    clears = run = 0
    for missed in (t == 1) & (p == 0):
        if missed:
            run += 1
        else:
            clears += run >= 6
            run = 0
    return accuracy, recall, phantom, clears


def evaluate(instance: Path, defaults: Path, on: float, clear: float) -> None:
    """Grade an instance as a home would run it (see the module docstring)."""
    if defaults != DEFAULT_OUTPUT:
        rt._DEFAULTS_FILE = defaults  # noqa: SLF001 -- offline grading only
        rt._load_defaults.cache_clear()  # noqa: SLF001
    recorder = instance / "home-assistant_v2.db"
    totals = {"live": [0.0, 0.0, 0], "tracker": [0.0, 0.0, 0]}
    rooms = replay(instance)
    print(f"{'area':16}{'':9}{'acc':>7}{'recall':>8}{'phantom h':>11}{'clears':>8}")
    for room in rooms:
        if not room.channels:
            continue
        pir = [i for i, kind in enumerate(room.kinds) if kind == rt.KIND_PIR]
        labels = rt.empty_labels(
            room.steps, pir, sleeping=room.group == rt.GROUP_SLEEPING
        )
        start = rt.default_params(room.group, room.kinds)
        fitted, _ = rt.fit(
            start,
            room.steps,
            labels,
            iterations=rt.FIT_ITERATIONS,
            prior=start,
            transition_prior=rt.ADAPT_TRANSITION_PRIOR,
            emission_prior=rt.ADAPT_EMISSION_PRIOR,
        )
        keys = rt.signal_series(room.steps).astype(int) * 2 + room.steps.night.astype(
            int
        )
        belief = rt.forward(fitted, rt._emission_matrix(fitted, room.steps), keys)  # noqa: SLF001
        tracker = _decide(rt.occupied_probability(belief), on, clear)
        slug = room.name.lower().replace(" ", "_")
        status = read_states(recorder, [status_entity(slug)]).get(
            status_entity(slug), ([], [])
        )[0]
        live = np.zeros(room.steps.length, dtype=np.int8)
        for a, b in status:
            lo = max(int((a - room.start).total_seconds() // rt.STEP_SECONDS), 0)
            hi = min(
                int((b - room.start).total_seconds() // rt.STEP_SECONDS),
                live.shape[0] - 1,
            )
            live[lo : hi + 1] = 1
        for label, pred in (("live", live), ("tracker", tracker)):
            accuracy, recall, phantom, clears = _grade(
                pred, room.occupied, room.steps.observed
            )
            totals[label][0] += accuracy
            totals[label][1] += phantom
            totals[label][2] += clears
            name = room.name if label == "live" else ""
            print(
                f"{name:16}{label:9}{accuracy:7.1%}{recall:8.1%}{phantom:11.1f}{clears:8d}"
            )
    n = sum(1 for room in rooms if room.channels)
    for label, (accuracy, phantom, clears) in totals.items():
        print(
            f"{label}: mean accuracy {accuracy / n:.1%}, phantom {phantom:.1f} h, false clears {clears}"
        )


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    fit_cmd = sub.add_parser("fit", help="fit the defaults from instances' truth")
    fit_cmd.add_argument("instances", nargs="+", type=Path)
    fit_cmd.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    fit_cmd.add_argument("--iterations", type=int, default=TRUTH_ITERATIONS)
    eval_cmd = sub.add_parser(
        "evaluate", help="grade an instance as a home would run it"
    )
    eval_cmd.add_argument("instance", type=Path)
    eval_cmd.add_argument("--defaults", type=Path, default=DEFAULT_OUTPUT)
    eval_cmd.add_argument("--on", type=float, default=0.5)
    eval_cmd.add_argument("--clear", type=float, default=0.05)
    args = parser.parse_args()
    if args.command == "fit":
        result = fit_defaults(args.instances, args.iterations)
        args.output.write_text(json.dumps(result, indent=1) + "\n")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        evaluate(args.instance, args.defaults, args.on, args.clear)


if __name__ == "__main__":
    main()
