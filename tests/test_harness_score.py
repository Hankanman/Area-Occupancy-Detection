"""Tests for ``harness score``: grading occupancy against the harness's truth.

The numbers here are worked out by hand from small timelines, so a change
to how scoring counts shows up as a wrong number, not a vague drift.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import sqlite3

import pytest

from harness import score

T0 = datetime(2026, 11, 9, 8, 0, tzinfo=UTC)


def _at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def _span(a: float, b: float) -> tuple[datetime, datetime]:
    return (_at(a), _at(b))


class TestScoreArea:
    def test_a_perfect_status_scores_perfectly(self) -> None:
        truth = [_span(10, 40), _span(100, 130)]
        result = score.score_area("Kitchen", truth, truth, [_span(0, 240)])
        assert result.accuracy == 1.0
        assert result.recall == 1.0
        assert result.precision == 1.0
        assert result.false_clears == 0
        assert result.clear_lag_median == 0.0
        assert result.detect_lag_median == 0.0

    def test_lags_clears_and_phantoms_are_counted(self) -> None:
        # Truly occupied 10-70. The status comes on two minutes late, drops
        # out for five minutes mid-visit (a false clear), holds four minutes
        # after they leave, then comes on again by itself for twenty
        # minutes an hour later (a phantom).
        truth = [_span(10, 70)]
        status = [_span(12, 30), _span(35, 74), _span(130, 150)]
        result = score.score_area("Study", truth, status, [_span(0, 240)])

        assert result.hours == 4.0
        assert result.occupied_hours == 1.0
        # Wrong: 2 (late) + 5 (dropout) + 4 (clear lag) + 20 (phantom) = 31.
        assert result.accuracy == pytest.approx(1 - 31 / 240, abs=1e-4)
        assert result.recall == pytest.approx(53 / 60, abs=1e-4)
        assert result.precision == pytest.approx(53 / 77, abs=1e-4)
        assert result.false_clears == 1
        assert result.detect_lag_median == 120.0
        assert result.clear_lag_median == 240.0
        # The four minutes of clear lag are not phantom time.
        assert result.phantom_hours == pytest.approx(20 / 60, abs=0.01)

    def test_a_flicker_is_not_a_clear(self) -> None:
        truth = [_span(10, 70)]
        status = [_span(10, 30), _span(30.5, 70)]
        result = score.score_area("Hall", truth, status, [_span(0, 120)])
        assert result.false_clears == 0

    def test_a_return_before_it_cleared_times_no_clear(self) -> None:
        # Back after five minutes, while the status was still on.
        truth = [_span(10, 20), _span(25, 40)]
        status = [_span(10, 50)]
        result = score.score_area("Lounge", truth, status, [_span(0, 120)])
        assert result.clear_lag_median == 600.0  # only the second visit

    def test_brief_visits_can_be_left_out(self) -> None:
        """A 20 s walk through is neither a miss nor a hit with --min-visit 60.

        The status ignores the walk (0-20 s of 120 min would be a miss) and
        catches the real visit at 60-90 min. Left out, recall is the real
        visit's alone: 100%, and the 20 s no longer count as scored time.
        """
        truth = [(_at(0), _at(20 / 60)), _span(60, 90)]
        status = [_span(60, 90)]
        everything = score.score_area("Hall", truth, status, [_span(0, 120)])
        assert everything.recall < 1.0
        walks_out = score.score_area(
            "Hall", truth, status, [_span(0, 120)], min_visit_seconds=60
        )
        assert walks_out.recall == 1.0
        assert walks_out.hours == pytest.approx((120 - 20 / 60) / 60, abs=0.01)

    def test_only_the_scored_time_counts(self) -> None:
        truth = [_span(10, 40)]
        status: list[tuple[datetime, datetime]] = []
        result = score.score_area("Den", truth, status, [_span(20, 30)])
        assert result.hours == pytest.approx(10 / 60, abs=0.01)
        assert result.recall == 0.0


class TestTruth:
    def test_windows_gaps_and_later_runs(self, tmp_path) -> None:
        path = tmp_path / score.TRUTH_FILE
        log = score.TruthLog(path, reset=True)
        log.window(_at(0), _at(100))
        log("Kitchen", _at(10), _at(20))
        log.gap(_at(50), _at(10_000))  # the simulation stopped at 50
        log.window(_at(200), _at(300))  # a later run
        log("Kitchen", _at(210), _at(220))

        truth = score.read_truth(path)
        assert truth.covered == [_span(0, 50), _span(200, 300)]
        assert truth.occupied["Kitchen"] == [_span(10, 20), _span(210, 220)]

    def test_a_gap_drops_the_plans_spans_for_good(self, tmp_path) -> None:
        # Planned occupied 60-90, but the run stopped at 50; a later run over
        # 60-100 found the kitchen empty. The stale plan mustn't come back.
        path = tmp_path / score.TRUTH_FILE
        log = score.TruthLog(path, reset=True)
        log.window(_at(0), _at(100))
        log("Kitchen", _at(10), _at(20))
        log("Kitchen", _at(60), _at(90))
        log.gap(_at(50), _at(10_000))
        log.window(_at(60), _at(100))

        truth = score.read_truth(path)
        assert truth.covered == [_span(0, 50), _span(60, 100)]
        assert truth.occupied["Kitchen"] == [_span(10, 20)]

    def test_a_new_backfill_starts_afresh(self, tmp_path) -> None:
        path = tmp_path / score.TRUTH_FILE
        score.TruthLog(path).window(_at(0), _at(10))
        log = score.TruthLog(path, reset=True)
        log.window(_at(100), _at(110))
        assert score.read_truth(path).covered == [_span(100, 110)]


def _recorder(path, rows: list[tuple[str, str, datetime]]) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE states_meta (metadata_id INTEGER PRIMARY KEY, entity_id TEXT);
        CREATE TABLE states (
            state_id INTEGER PRIMARY KEY, metadata_id INTEGER, state TEXT,
            last_updated_ts REAL
        );
        """
    )
    ids: dict[str, int] = {}
    for entity_id, state, at in rows:
        if entity_id not in ids:
            ids[entity_id] = len(ids) + 1
            connection.execute(
                "INSERT INTO states_meta VALUES (?, ?)", (ids[entity_id], entity_id)
            )
        connection.execute(
            "INSERT INTO states (metadata_id, state, last_updated_ts) VALUES (?, ?, ?)",
            (ids[entity_id], state, at.timestamp()),
        )
    connection.commit()
    connection.close()


class TestInstance:
    def test_scores_an_instance_from_its_files(self, tmp_path) -> None:
        log = score.TruthLog(tmp_path / score.TRUTH_FILE, reset=True)
        log.window(_at(0), _at(120))
        log("Kitchen", _at(10), _at(40))
        log.gap(_at(120), _at(100_000))
        entity = score.status_entity("kitchen")
        _recorder(
            tmp_path / "home-assistant_v2.db",
            [
                (entity, "unavailable", _at(-5)),
                (entity, "off", _at(0)),
                (entity, "on", _at(11)),
                (entity, "off", _at(43)),
            ],
        )

        (result,) = score.score_instance(tmp_path, [("kitchen", "Kitchen")])

        assert result.hours == 2.0
        assert result.detect_lag_median == 60.0
        assert result.clear_lag_median == 180.0
        assert "Kitchen" in score.format_scores([result])

    def test_lost_recorder_writes_are_reported(self, tmp_path) -> None:
        """Truth to 10 h, newest recorder row at 2 h: 8 h lost."""
        log = score.TruthLog(tmp_path / score.TRUTH_FILE, reset=True)
        log.window(_at(0), _at(600))
        entity = score.status_entity("kitchen")
        db = tmp_path / "home-assistant_v2.db"
        _recorder(db, [(entity, "off", _at(0)), (entity, "on", _at(120))])
        assert score.missing_history(tmp_path) == timedelta(hours=8)

    def test_an_hour_or_less_is_not_lost(self, tmp_path) -> None:
        log = score.TruthLog(tmp_path / score.TRUTH_FILE, reset=True)
        log.window(_at(0), _at(600))
        entity = score.status_entity("kitchen")
        _recorder(tmp_path / "home-assistant_v2.db", [(entity, "off", _at(540))])
        assert score.missing_history(tmp_path) is None

    def test_no_truth_is_an_error(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            score.score_instance(tmp_path, [("kitchen", "Kitchen")])


class TestSojournAudit:
    def test_the_model_is_graded_against_the_truth(self, tmp_path) -> None:
        """Kitchen occupied 0-10 and 40-50 min.

        Two silences: 10 to 40 min (the room was empty: a departure) and
        45 to 46 min (someone was in throughout). The first is graded at
        the checkpoints 30 s .. 15 min (six), the second at 30 s (one).
        """
        log = score.TruthLog(tmp_path / score.TRUTH_FILE, reset=True)
        log.window(_at(0), _at(60))
        log("Kitchen", _at(0), _at(10))
        log("Kitchen", _at(40), _at(50))
        storage = tmp_path / ".storage"
        storage.mkdir(exist_ok=True)

        def episode(start: float, silence: float, signal: bool) -> dict:
            return {
                "start": _at(start).isoformat(),
                "silence_seconds": silence,
                "outcome": "resumed",
                "signal": signal,
                "context": "",
                "half_life_seconds": 300.0,
            }

        (storage / "area_occupancy.sojourn_learner.entry").write_text(
            json.dumps(
                {
                    "data": {
                        "Kitchen": {
                            "eligible": True,
                            "episodes": [
                                episode(10, 1800, True),
                                episode(45, 60, False),
                            ],
                        }
                    }
                }
            )
        )
        (audit,) = score.audit_sojourn(tmp_path, [("kitchen", "Kitchen")])
        assert audit.eligible
        assert (audit.episodes, audit.departures) == (2, 1)
        assert audit.checks == 7
        assert audit.departure_chance is not None
        assert audit.learned_score is not None
        assert audit.baseline_score is not None
        assert "Kitchen" in score.format_audit([audit])

    def test_no_store_is_an_error(self, tmp_path) -> None:
        log = score.TruthLog(tmp_path / score.TRUTH_FILE, reset=True)
        log.window(_at(0), _at(60))
        with pytest.raises(FileNotFoundError):
            score.audit_sojourn(tmp_path, [("kitchen", "Kitchen")])
