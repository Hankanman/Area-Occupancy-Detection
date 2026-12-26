"""Suggested tags (#788): AOD's own history, offered to be checked."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from custom_components.area_occupancy.activity.suggestions import suggest_tags
from custom_components.area_occupancy.activity.tags import Tag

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
    # TV, a 90-second idle blip, more TV: one run.
    activity = [(at(0), "watching_tv"), (at(60), "idle"), (at(61.5), "watching_tv")]
    result = suggest_tags(occupied, activity, at(0), at(120))
    assert spans(result) == [(0, 120, True, "watching_tv")]


def test_a_short_visit_keeps_its_own_suggestion() -> None:
    """A visit of 100 seconds isn't folded into the clear around it (#1066)."""
    occupied = [
        (at(0), False),
        (at(20), True),
        (at(20) + timedelta(seconds=100), False),
    ]
    result = suggest_tags(occupied, [(at(0), "idle")], at(0), at(40))
    assert [s.occupied for s in result] == [False, True, False]
    assert result[1].end - result[1].start == timedelta(seconds=100)


def test_a_short_visit_with_two_activities_is_kept() -> None:
    """90 seconds, neither activity long enough alone: one occupied tag (#1066)."""
    occupied = [(at(0), False), (at(20), True), (at(21.5), False)]
    activity = [(at(0), "unoccupied"), (at(20), "idle"), (at(20.75), "watching_tv")]
    result = suggest_tags(occupied, activity, at(0), at(40))
    assert [(s.start, s.end, s.occupied) for s in result] == [
        (at(0), at(20), False),
        (at(20), at(21.5), True),
        (at(21.5), at(40), False),
    ]


def test_a_blip_of_occupancy_merges_either_way() -> None:
    blip = timedelta(seconds=20)
    for state in (True, False):
        occupied = [(at(0), state), (at(20), not state), (at(20) + blip, state)]
        result = suggest_tags(occupied, [], at(0), at(40))
        assert spans(result) == [(0, 40, state, None)]


def test_short_activities_never_turn_a_visit_into_clear() -> None:
    """Occupied for 5 minutes, no activity as long as 2 minutes (#1066)."""
    occupied = [(at(0), False), (at(20), True), (at(25), False)]
    activity = [
        (at(0), "unoccupied"),
        (at(20), "working"),
        (at(21.5), "watching_tv"),
        (at(23.4), "reading"),
        (at(25), "unoccupied"),
    ]
    result = suggest_tags(occupied, activity, at(0), at(60))
    assert [s.occupied for s in result] == [False, *[True] * (len(result) - 2), False]
    assert (result[1].start, result[-2].end) == (at(20), at(25))
    assert all(s.activity for s in result[1:-1])


def test_unknown_occupancy_suggests_nothing() -> None:
    occupied = [(at(0), True), (at(20), None), (at(40), False)]
    result = suggest_tags(occupied, [], at(0), at(60))
    assert spans(result) == [(0, 20, True, None), (40, 60, False, None)]


def test_real_tags_cover_suggestions() -> None:
    occupied = [(at(0), True)]
    tag = Tag("t", at(20), at(50), True)
    result = suggest_tags(occupied, [], at(0), at(60), tags=[tag])
    # 50-60 is a 10-minute leftover: kept. One under 30 seconds would drop.
    assert spans(result) == [(0, 20, True, None), (50, 60, True, None)]
    tight = Tag("u", at(0.4), at(59.6), True)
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
