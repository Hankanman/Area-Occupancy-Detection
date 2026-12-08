"""Suggested tags (#788): AOD's own history, offered to be checked."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from custom_components.area_occupancy.data.suggestions import suggest_tags
from custom_components.area_occupancy.data.tags import Tag

T0 = datetime(2026, 12, 8, 18, 0, tzinfo=UTC)


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def spans(result):
    return [
        (
            round((s.start - T0).total_seconds() / 60),
            round((s.end - T0).total_seconds() / 60),
            s.occupied,
            s.activity,
        )
        for s in result
    ]


def test_runs_map_to_tags() -> None:
    occupied = [(at(0), False), (at(30), True), (at(150), False)]
    activity = [(at(0), "unoccupied"), (at(30), "idle"), (at(40), "watching_tv")]
    result = suggest_tags(occupied, activity, at(0), at(180))
    assert spans(result) == [
        (0, 30, False, None),
        (30, 40, True, None),  # idle: occupied, no activity
        (40, 150, True, "watching_tv"),
        (150, 180, False, None),
    ]


def test_slivers_merge_into_the_longer_neighbour() -> None:
    occupied = [(at(0), True)]
    # TV, a 2-minute idle blip, more TV: one run.
    activity = [(at(0), "watching_tv"), (at(60), "idle"), (at(62), "watching_tv")]
    result = suggest_tags(occupied, activity, at(0), at(120))
    assert spans(result) == [(0, 120, True, "watching_tv")]


def test_unknown_occupancy_suggests_nothing() -> None:
    occupied = [(at(0), True), (at(20), None), (at(40), False)]
    result = suggest_tags(occupied, [], at(0), at(60))
    assert spans(result) == [(0, 20, True, None), (40, 60, False, None)]


def test_real_tags_cover_suggestions() -> None:
    occupied = [(at(0), True)]
    tag = Tag("t", at(20), at(50), True)
    result = suggest_tags(occupied, [], at(0), at(60), tags=[tag])
    # 50-60 is a 10-minute leftover: kept. A sub-5-minute one would drop.
    assert spans(result) == [(0, 20, True, None), (50, 60, True, None)]
    tight = Tag("u", at(3), at(58), True)
    assert spans(suggest_tags(occupied, [], at(0), at(60), tags=[tight])) == []


def test_unknown_activities_and_confidence() -> None:
    occupied = [(at(0), True)]
    activity = [(at(0), "not_an_activity"), (at(30), "reading")]
    confidence = [(at(0), 20.0), (at(30), 80.0), (at(45), 40.0)]
    result = suggest_tags(occupied, activity, at(0), at(60), confidence=confidence)
    assert spans(result) == [(0, 30, True, None), (30, 60, True, "reading")]
    assert result[0].confidence is None  # no activity, no confidence
    assert result[1].confidence == 0.6  # (80*15 + 40*15) / 30 / 100
    assert result[1].as_dict()["activities"] == ["reading"]


def test_an_empty_window_suggests_nothing() -> None:
    assert suggest_tags([(at(0), True)], [], at(10), at(10)) == []
