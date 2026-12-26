"""Which suggestions are worth asking about (#788)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from custom_components.area_occupancy.activity.prompts import (
    MAX_PROMPTS,
    pick_prompts,
    prompt_worth,
)

T0 = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)


def _s(
    minutes: int,
    *,
    occupied: bool = True,
    activity: str | None = None,
    confidence: float | None = None,
    length: int = 30,
) -> dict[str, Any]:
    start = T0 + timedelta(minutes=minutes)
    return {
        "start": start.isoformat(),
        "end": (start + timedelta(minutes=length)).isoformat(),
        "occupied": occupied,
        "activities": [activity] if activity else [],
        "confidence": confidence,
    }


def test_the_less_sure_the_more_worth_asking() -> None:
    sure = _s(0, activity="watching_tv", confidence=0.9)
    unsure = _s(0, activity="watching_tv", confidence=0.3)
    assert prompt_worth(unsure) > prompt_worth(sure)
    # Unknown confidence is middling; unnamed occupied is worth a question.
    assert prompt_worth(_s(0, activity="reading")) == 0.5
    assert prompt_worth(_s(0)) > prompt_worth(_s(0, activity="reading"))


def test_a_confident_activity_is_not_asked_about() -> None:
    """Accepting it would only repeat what AOD said."""
    assert pick_prompts([_s(0, activity="watching_tv", confidence=0.9)]) == []


def test_a_short_stretch_is_not_asked_about() -> None:
    assert pick_prompts([_s(0, length=4), _s(60, occupied=False, length=4)]) == []
    assert len(pick_prompts([_s(0, length=5)])) == 1


def test_ranked_best_first_then_longer_then_newer() -> None:
    picks = pick_prompts(
        [
            _s(0, occupied=False),  # clear: 0.3
            _s(60, activity="reading", confidence=0.4),  # 0.6
            _s(120),  # unnamed: 0.6, same length as the one above, newer
            _s(180, activity="cooking", confidence=0.4, length=90),  # 0.6, longest
        ]
    )
    assert [p["start"] for p in picks] == [
        (T0 + timedelta(minutes=m)).isoformat() for m in (180, 120, 60, 0)
    ]
    assert picks[0]["worth"] == 0.6


def test_only_a_few_a_day() -> None:
    many = [_s(i * 40) for i in range(20)]
    assert len(pick_prompts(many)) == MAX_PROMPTS
    assert len(pick_prompts(many, limit=2)) == 2
    assert len(pick_prompts(many, limit=None)) == 20


def test_ranked_on_the_worth_it_returns() -> None:
    """1 - 0.7 is 0.30000000000000004: it mustn't outrank a clear 0.3 (#830 review).

    A longer clear run ties on the returned worth and wins on length, so
    re-ranking the results across areas agrees with the per-area cut.
    """
    cooking = [
        _s(i * 20, activity="cooking", confidence=0.7, length=10) for i in range(5)
    ]
    clear = _s(200, occupied=False, length=60)
    picks = pick_prompts([*cooking, clear])
    assert picks[0]["start"] == clear["start"]
    assert {p["worth"] for p in picks} == {0.3}
