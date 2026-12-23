"""Which suggested tags are worth asking about (#788).

AOD can suggest a tag for every stretch of the day, but asking about all of
them is a chore. A prompt is a suggestion ranked by how much an answer would
teach, so the household sees a few a day:

- an activity AOD isn't sure of (the less sure, the better to ask);
- occupied with no activity named ("what was this?");
- a clear stretch, which checks that nobody was really there.

An activity AOD is confident of isn't asked about: accepting it would only
repeat what it said (accepted tags carry no weight in learning). Nor is a
stretch shorter than ``MIN_LENGTH``: a hallway has dozens of those a day.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any, Final

# A prompt a day is a nudge, a list of twenty is a chore.
MAX_PROMPTS: Final = 5
# Below this the answer teaches too little to ask for.
MIN_WORTH: Final = 0.25
MIN_LENGTH: Final = timedelta(minutes=5)
# What an unsure answer is worth when AOD kept no confidence for the run.
_UNKNOWN_CONFIDENCE_WORTH: Final = 0.5
_UNNAMED_WORTH: Final = 0.6
_CLEAR_WORTH: Final = 0.3


def prompt_worth(suggestion: dict[str, Any]) -> float:
    """How much asking about ``suggestion`` (a ``Suggestion.as_dict()``) is worth, 0-1."""
    if not suggestion["occupied"]:
        return _CLEAR_WORTH
    if not suggestion["activities"]:
        return _UNNAMED_WORTH
    confidence = suggestion.get("confidence")
    if confidence is None:
        return _UNKNOWN_CONFIDENCE_WORTH
    return 1.0 - float(confidence)


def pick_prompts(
    suggestions: Iterable[dict[str, Any]], limit: int | None = MAX_PROMPTS
) -> list[dict[str, Any]]:
    """The ``limit`` suggestions most worth asking about (all, for None), best first.

    Ties go to the longer run, then the newer. Ranked on the worth as
    returned (rounded), so anyone re-ranking the results across areas
    orders them the same way.
    """
    ranked: list[tuple[float, float, datetime, dict[str, Any]]] = []
    for suggestion in suggestions:
        worth = round(prompt_worth(suggestion), 3)
        if worth < MIN_WORTH:
            continue
        start = datetime.fromisoformat(suggestion["start"])
        end = datetime.fromisoformat(suggestion["end"])
        if end - start < MIN_LENGTH:
            continue
        ranked.append((worth, (end - start).total_seconds(), start, suggestion))
    ranked.sort(key=lambda r: r[:3], reverse=True)
    return [{**r[3], "worth": r[0]} for r in ranked[:limit]]
