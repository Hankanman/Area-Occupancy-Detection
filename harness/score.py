"""Score an instance's occupancy against the truth the harness drove it with.

The harness knows, to the second, when each area really was occupied: it
generated it. The integration only sees the sensors. So a lived-in instance
can be graded: how often each area's Occupancy Status agreed with the
truth, how often it cleared on someone still there, how long it held a
room after they left, and how long it took to notice someone arrive.

The truth is written as it is driven, to ``truth.jsonl`` in the instance:
by the backfill (the whole window it lives through) and by the live
simulation (each window it plans, in real time only, and minus any time it
was paused). The integration's side is read from the instance's recorder.
Only the time both cover is scored.

Run it with ``scripts/harness score --name <instance>``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sqlite3
import statistics
from typing import Any

#: Where an instance's truth is written.
TRUTH_FILE = "truth.jsonl"

#: An Occupancy Status off for less than this while someone is there is a
#: flicker, not a clear.
CLEAR_MIN_SECONDS = 60.0

Span = tuple[datetime, datetime]


class TruthLog:
    """Appends the truth to an instance's ``truth.jsonl`` as it is driven.

    Args:
        path: The truth file.
        reset: Start the file afresh (a new backfill) rather than append.
    """

    def __init__(self, path: Path, *, reset: bool = False) -> None:
        """Open the log."""
        self.path = path
        if reset and path.exists():
            path.unlink()

    def _write(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def window(self, start: datetime, end: datetime) -> None:
        """Record that the truth covers ``[start, end)``."""
        self._write({"window": [start.isoformat(), end.isoformat()]})

    def gap(self, start: datetime, end: datetime) -> None:
        """Record that ``[start, end)`` was not driven (paused)."""
        self._write({"gap": [start.isoformat(), end.isoformat()]})

    def __call__(self, area: str, start: datetime, end: datetime) -> None:
        """Record that ``area`` was occupied over ``[start, end)``."""
        self._write({"area": area, "span": [start.isoformat(), end.isoformat()]})


@dataclass(slots=True)
class Truth:
    """What the harness drove: the covered time, and each area's occupancy."""

    covered: list[Span]
    occupied: dict[str, list[Span]]


def _merge(spans: Iterable[Span]) -> list[Span]:
    merged: list[Span] = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _subtract(spans: Sequence[Span], holes: Sequence[Span]) -> list[Span]:
    result: list[Span] = []
    for a, b in spans:
        pieces = [(a, b)]
        for h_a, h_b in holes:
            next_pieces = []
            for p_a, p_b in pieces:
                if h_b <= p_a or h_a >= p_b:
                    next_pieces.append((p_a, p_b))
                    continue
                if h_a > p_a:
                    next_pieces.append((p_a, h_a))
                if h_b < p_b:
                    next_pieces.append((h_b, p_b))
            pieces = next_pieces
        result += pieces
    return _merge(result)


def _intersect(first: Sequence[Span], second: Sequence[Span]) -> list[Span]:
    result: list[Span] = []
    i = j = 0
    while i < len(first) and j < len(second):
        a = max(first[i][0], second[j][0])
        b = min(first[i][1], second[j][1])
        if b > a:
            result.append((a, b))
        if first[i][1] <= second[j][1]:
            i += 1
        else:
            j += 1
    return result


def _seconds(spans: Iterable[Span]) -> float:
    return sum((b - a).total_seconds() for a, b in spans)


def read_truth(path: Path) -> Truth:
    """Read an instance's truth file.

    Raises:
        FileNotFoundError: If the instance has none (built with
            ``--seed-db``, or never lived through backfill or simulation).
    """
    # In order: a window adds what it covers, a gap takes away what came
    # before it (a stopped simulation's undriven tail), and a later window
    # (the next run) adds time back.
    covered: list[Span] = []
    occupied: dict[str, list[Span]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if "window" in record:
            a, b = record["window"]
            covered = _merge(
                [*covered, (datetime.fromisoformat(a), datetime.fromisoformat(b))]
            )
        elif "gap" in record:
            a, b = record["gap"]
            hole = [(datetime.fromisoformat(a), datetime.fromisoformat(b))]
            covered = _subtract(covered, hole)
            # The plan's spans for the hole weren't driven either, so a
            # later window over the same time mustn't bring them back.
            occupied = {
                area: _subtract(_merge(spans), hole) for area, spans in occupied.items()
            }
        else:
            a, b = record["span"]
            occupied.setdefault(record["area"], []).append(
                (datetime.fromisoformat(a), datetime.fromisoformat(b))
            )
    return Truth(
        covered=covered,
        occupied={area: _merge(spans) for area, spans in occupied.items()},
    )


def read_states(
    recorder: Path, entity_ids: Iterable[str]
) -> dict[str, tuple[list[Span], list[Span]]]:
    """Each entity's ``on`` and known (not unavailable) stretches from the recorder.

    Returns:
        entity_id -> ``(on, known)``.
    """
    wanted = list(entity_ids)
    connection = sqlite3.connect(f"file:{recorder}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            f"""
            SELECT m.entity_id, s.state, s.last_updated_ts
            FROM states s JOIN states_meta m ON s.metadata_id = m.metadata_id
            WHERE m.entity_id IN ({",".join("?" * len(wanted))})
            ORDER BY m.entity_id, s.last_updated_ts
            """,  # noqa: S608 -- placeholders only
            wanted,
        ).fetchall()
    finally:
        connection.close()

    now = datetime.now(UTC)
    by_entity: dict[str, list[tuple[datetime, str]]] = {}
    for entity_id, state, stamp in rows:
        by_entity.setdefault(entity_id, []).append(
            (datetime.fromtimestamp(stamp, UTC), state)
        )
    result: dict[str, tuple[list[Span], list[Span]]] = {}
    for entity_id, changes in by_entity.items():
        on: list[Span] = []
        known: list[Span] = []
        for (at, state), following in zip(
            changes, [*changes[1:], (now, "")], strict=True
        ):
            until = following[0]
            if state not in ("unavailable", "unknown"):
                known.append((at, until))
            if state == "on":
                on.append((at, until))
        result[entity_id] = (_merge(on), _merge(known))
    return result


@dataclass(slots=True)
class AreaScore:
    """How an area's Occupancy Status did against the truth.

    Attributes:
        area: The area's name.
        hours: Hours scored.
        occupied_hours: Hours it was really occupied.
        accuracy: Share of the time it agreed with the truth.
        recall: Share of the occupied time it said occupied.
        precision: Share of the time it said occupied that someone was.
        false_clears: Times it cleared for a minute or more on someone
            still there.
        false_clears_per_day: The same, per day scored.
        phantom_hours: Hours it said occupied with nobody there, more than
            ten minutes after the last person left (the rest is clear lag).
        clear_lag_median: Median seconds it stayed on after someone left.
        clear_lag_p90: 90th percentile of the same.
        detect_lag_median: Median seconds to come on after someone arrived
            to an empty room.
    """

    area: str
    hours: float
    occupied_hours: float
    accuracy: float
    recall: float
    precision: float
    false_clears: int
    false_clears_per_day: float
    phantom_hours: float
    clear_lag_median: float | None
    clear_lag_p90: float | None
    detect_lag_median: float | None


def _lag(
    moment: datetime, spans: Sequence[Span], want_on: bool, limit: timedelta
) -> float | None:
    """Seconds from ``moment`` until the status is (or stops being) on."""
    for a, b in spans:
        if want_on:
            if b <= moment:
                continue
            if a <= moment:
                return 0.0
            return (a - moment).total_seconds() if a - moment <= limit else None
        if a <= moment < b:
            return (b - moment).total_seconds() if b - moment <= limit else None
    return None if want_on else 0.0


def score_area(
    area: str,
    truth: Sequence[Span],
    status: Sequence[Span],
    scored: Sequence[Span],
    *,
    min_visit_seconds: float = 0.0,
) -> AreaScore:
    """Grade one area over the scored time.

    Args:
        area: The area's name.
        truth: When it was really occupied.
        status: When its Occupancy Status was on.
        scored: The time to grade (covered by both sides).
        min_visit_seconds: Visits shorter than this (a walk through) are
            left out: their time is neither credited nor penalised, and
            they time no lag. What follows them is still scored, with the
            usual grace for clearing.
    """
    merged = _merge(truth)
    brief = [(a, b) for a, b in merged if (b - a).total_seconds() < min_visit_seconds]
    scored = _subtract(scored, brief)
    lag_zone = _merge((b, b + timedelta(minutes=10)) for _, b in merged)
    truth = _intersect(merged, scored)
    status = _intersect(_merge(status), scored)
    total = _seconds(scored)
    occupied = _seconds(truth)
    said = _seconds(status)
    both = _seconds(_intersect(truth, status))
    agree = both + (total - occupied - said + both)

    empty = _subtract(scored, truth)
    status_off = _subtract(scored, status)
    # Off while someone is there, having been on: a stretch that starts
    # with the visit is the status being slow to notice (detection lag).
    arrivals = {a for a, _ in truth}
    clears = [
        (a, b)
        for a, b in _intersect(truth, status_off)
        if a not in arrivals and (b - a).total_seconds() >= CLEAR_MIN_SECONDS
    ]
    phantom = _subtract(_intersect(status, empty), lag_zone)

    limit = timedelta(hours=2)
    clear_lags: list[float] = []
    for index, (_, b) in enumerate(truth):
        if not any(s_a <= b < s_b for s_a, s_b in scored):
            continue
        lag = _lag(b, status, want_on=False, limit=limit)
        back = truth[index + 1][0] if index + 1 < len(truth) else None
        # Someone back before it cleared: there was no clear to time.
        if lag is not None and (back is None or b + timedelta(seconds=lag) < back):
            clear_lags.append(lag)
    detect_lags = [
        lag
        for a, _ in truth
        if any(s_a < a < s_b for s_a, s_b in scored)
        and (lag := _lag(a, status, want_on=True, limit=limit)) is not None
    ]

    def quantile(values: list[float], q: float) -> float | None:
        if not values:
            return None
        values = sorted(values)
        return values[min(len(values) - 1, int(q * len(values)))]

    days = total / 86400 if total else 0.0
    return AreaScore(
        area=area,
        hours=round(total / 3600, 2),
        occupied_hours=round(occupied / 3600, 2),
        accuracy=round(agree / total, 4) if total else 0.0,
        recall=round(both / occupied, 4) if occupied else 0.0,
        precision=round(both / said, 4) if said else 0.0,
        false_clears=len(clears),
        false_clears_per_day=round(len(clears) / days, 2) if days else 0.0,
        phantom_hours=round(_seconds(phantom) / 3600, 2),
        clear_lag_median=statistics.median(clear_lags) if clear_lags else None,
        clear_lag_p90=quantile(clear_lags, 0.9),
        detect_lag_median=statistics.median(detect_lags) if detect_lags else None,
    )


def status_entity(area_slug: str) -> str:
    """The entity id of an area's Occupancy Status."""
    return f"binary_sensor.{area_slug}_occupancy_status"


def missing_history(config_dir: Path) -> timedelta | None:
    """How much of the truth's end the recorder holds nothing for, if any.

    Every area's probability sensor writes a row every few minutes, so a
    recorder whose newest row is well before the truth ends lost its last
    writes (a Home Assistant stop that timed out with rows still queued).
    Scoring would then hold each Occupancy Status at its last state for the
    lost stretch.

    Returns:
        The lost stretch when it is over an hour, else ``None``.
    """
    truth = read_truth(config_dir / TRUTH_FILE)
    recorder = config_dir / "home-assistant_v2.db"
    if not truth.covered or not recorder.is_file():
        return None
    connection = sqlite3.connect(f"file:{recorder}?mode=ro", uri=True)
    try:
        (newest,) = connection.execute(
            "SELECT MAX(last_updated_ts) FROM states"
        ).fetchone()
    finally:
        connection.close()
    if newest is None:
        return None
    lost = truth.covered[-1][1] - datetime.fromtimestamp(newest, UTC)
    return lost if lost > timedelta(hours=1) else None


def score_instance(
    config_dir: Path,
    areas: Sequence[tuple[str, str]],
    *,
    since: datetime | None = None,
    last_hours: float | None = None,
    min_visit_seconds: float = 0.0,
) -> list[AreaScore]:
    """Grade every area of an instance.

    Args:
        config_dir: The instance directory.
        areas: ``(slug, name)`` per area.
        since: Score only from here on.
        last_hours: Score only the last this-many hours of the truth (from
            where it ends, not from now: a ``--until`` build ended earlier).
        min_visit_seconds: Leave out visits shorter than this.

    Raises:
        FileNotFoundError: If it has no truth file or no recorder.
    """
    truth = read_truth(config_dir / TRUTH_FILE)
    if last_hours and truth.covered:
        since = truth.covered[-1][1] - timedelta(hours=last_hours)
    recorder = config_dir / "home-assistant_v2.db"
    if not recorder.is_file():
        raise FileNotFoundError(recorder)
    states = read_states(recorder, [status_entity(slug) for slug, _ in areas])
    scores: list[AreaScore] = []
    for slug, name in areas:
        on, known = states.get(status_entity(slug), ([], []))
        scored = _intersect(truth.covered, known)
        if since is not None:
            scored = _intersect(scored, [(since, datetime.max.replace(tzinfo=UTC))])
        scores.append(
            score_area(
                name,
                truth.occupied.get(name, []),
                on,
                scored,
                min_visit_seconds=min_visit_seconds,
            )
        )
    return scores


#: Silence lengths (seconds) at which the curve is graded against the truth.
SOJOURN_CHECKPOINTS = (30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1800.0, 3600.0)


@dataclass(slots=True)
class SojournAudit:
    """How the sojourn learner's fitted model compares with the truth.

    Each episode is a silence in the room. The truth says whether the room
    emptied during it (a departure) or someone was there throughout.

    Attributes:
        area: The area's name.
        eligible: Whether the learner would use its curve in this room.
        episodes: Episodes inside the truth window.
        departures: ... where the room really emptied.
        judged: Episodes the fit called departures (posterior over 0.5,
            knowing how the whole silence went).
        judged_right: ... that really were.
        departure_chance: The fitted chance a silence is a departure,
            without and with an onset signal.
        brier_learned: Mean squared error of the learned P(still here) at
            each checkpoint still inside a silence.
        brier_baseline: The same for the exponential ``2**(-s/half-life)``.
        checks: How many checkpoints went into the two scores.
    """

    area: str
    eligible: bool = False
    episodes: int = 0
    departures: int = 0
    judged: int = 0
    judged_right: int = 0
    departure_chance: tuple[float, float] | None = None
    brier_learned: float = 0.0
    brier_baseline: float = 0.0
    checks: int = 0

    @property
    def precision(self) -> float | None:
        """Share of judged departures that were real."""
        return self.judged_right / self.judged if self.judged else None

    @property
    def recall(self) -> float | None:
        """Share of real departures the fit judged as such."""
        return self.judged_right / self.departures if self.departures else None

    @property
    def learned_score(self) -> float | None:
        """Mean Brier score of the learned curve."""
        return self.brier_learned / self.checks if self.checks else None

    @property
    def baseline_score(self) -> float | None:
        """Mean Brier score of the exponential."""
        return self.brier_baseline / self.checks if self.checks else None


def audit_sojourn(
    config_dir: Path, areas: Sequence[tuple[str, str]]
) -> list[SojournAudit]:
    """Check each area's sojourn model against the truth.

    Reads the learner's stored episodes
    (``.storage/area_occupancy.sojourn_learner.*``) with the integration's
    own loader and fits them with its own code, so the audit grades exactly
    what the integration would use.

    Raises:
        FileNotFoundError: If the instance has no truth or no sojourn store.
    """
    from custom_components.area_occupancy.data.sojourn import (  # noqa: PLC0415
        SojournLearner,
        SojournState,
    )

    truth = read_truth(config_dir / TRUTH_FILE)
    pattern = "area_occupancy.sojourn_learner.*"
    stores = sorted((config_dir / ".storage").glob(pattern))
    if not stores:
        raise FileNotFoundError(config_dir / ".storage" / pattern)
    data = json.loads(stores[-1].read_text(encoding="utf-8"))["data"]
    audits: list[SojournAudit] = []
    for _, name in areas:
        state = SojournState.from_dict(data[name]) if name in data else SojournState()
        learner = SojournLearner(state)
        audit = SojournAudit(area=name, eligible=state.eligible)
        occupied = _intersect(truth.occupied.get(name, []), truth.covered)
        empty = _subtract(truth.covered, occupied)
        if state.episodes:
            fit = learner.fit_for()
            audit.departure_chance = fit.departure
        for episode in state.episodes:
            start, ended = episode.start, episode.end
            if not any(a <= start and ended <= b for a, b in truth.covered):
                continue
            departed = bool(_intersect(empty, [(start, ended)]))
            audit.episodes += 1
            audit.departures += departed
            fit = learner.fit_for(episode.context)
            if (
                fit.p_departed(
                    episode.silence_seconds, episode.signal, episode.censored
                )
                > 0.5
            ):
                audit.judged += 1
                audit.judged_right += departed
            stayed = 0.0 if departed else 1.0
            for check in SOJOURN_CHECKPOINTS:
                if check >= episode.silence_seconds:
                    break
                learned = learner.survival_at(
                    check,
                    signal=episode.signal,
                    context=episode.context,
                    baseline_half_life=episode.half_life_seconds,
                )
                half_life = episode.half_life_seconds
                baseline = 0.5 ** (check / half_life) if half_life > 0 else 0.5
                audit.brier_learned += (learned - stayed) ** 2
                audit.brier_baseline += (baseline - stayed) ** 2
                audit.checks += 1
        audits.append(audit)
    return audits


def format_audit(audits: Sequence[SojournAudit]) -> str:
    """A table of the sojourn model audit."""

    def pct(value: float | None) -> str:
        return "-" if value is None else f"{value:.0%}"

    def num(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}"

    header = (
        f"{'sojourn':<16}{'use':>5}{'silences':>10}{'left':>6}{'q none':>8}"
        f"{'q sig':>7}{'prec':>7}{'recall':>8}{'brier':>8}{'exp':>8}"
    )
    lines = [header, "-" * len(header)]
    for a in audits:
        q = a.departure_chance
        lines.append(
            f"{a.area:<16}{'yes' if a.eligible else 'no':>5}{a.episodes:>10}"
            f"{a.departures:>6}{num(q[0]) if q else '-':>8}"
            f"{num(q[1]) if q else '-':>7}{pct(a.precision):>7}"
            f"{pct(a.recall):>8}{num(a.learned_score):>8}{num(a.baseline_score):>8}"
        )
    return "\n".join(lines)


def format_scores(scores: Sequence[AreaScore]) -> str:
    """A table of scores, one row per area and a total."""

    def seconds(value: float | None) -> str:
        if value is None:
            return "-"
        return f"{value / 60:.1f}m" if value >= 60 else f"{value:.0f}s"

    header = (
        f"{'area':<16}{'hours':>7}{'occ h':>7}{'acc':>7}{'recall':>8}{'prec':>7}"
        f"{'clears/d':>9}{'phantom h':>10}{'clear lag':>10}{'p90':>8}{'detect':>8}"
    )
    lines = [header, "-" * len(header)]
    lines.extend(
        f"{s.area:<16}{s.hours:>7.1f}{s.occupied_hours:>7.1f}{s.accuracy:>7.1%}"
        f"{s.recall:>8.1%}{s.precision:>7.1%}{s.false_clears_per_day:>9.2f}"
        f"{s.phantom_hours:>10.2f}{seconds(s.clear_lag_median):>10}"
        f"{seconds(s.clear_lag_p90):>8}{seconds(s.detect_lag_median):>8}"
        for s in scores
    )
    hours = sum(s.hours for s in scores)
    if hours:
        weighted = sum(s.accuracy * s.hours for s in scores) / hours
        clears = sum(s.false_clears for s in scores)
        days = max(s.hours for s in scores) / 24
        lines.append("-" * len(header))
        lines.append(
            f"{'all areas':<16}{'':>7}{'':>7}{weighted:>7.1%}{'':>8}{'':>7}"
            f"{clears / days if days else 0:>9.2f}"
            f"{sum(s.phantom_hours for s in scores):>10.2f}"
        )
    return "\n".join(lines)


def scores_json(scores: Sequence[AreaScore]) -> str:
    """The scores as JSON, for comparing runs."""
    return json.dumps([asdict(s) for s in scores], indent=2)
