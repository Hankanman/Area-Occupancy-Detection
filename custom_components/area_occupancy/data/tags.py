"""Tags: the household's own account of a period in an area (#773).

A tag says whether an area was occupied over a stretch of time, and
optionally what was happening there. Tags are reference data: they are kept
apart from AOD's automatic state and never change it. Later steps score
accuracy against them and compare the room tracker with them.

Tags are kept in a Store of their own, by Home Assistant area id (it
survives a rename), bounded per area with the oldest dropped first. A tag
records no user: not everyone in a household uses Home Assistant, and it
keeps personal data out of diagnostics.

A tag runs from ``start`` to ``end``. A moment is a tag whose start and end
are the same; an open tag (``end`` is None) runs until it is ended, or until
the next tag in that area starts. Tags in one area don't overlap.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Final, cast
import uuid

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..const import TAGS_STORE_KEY, TAGS_STORE_VERSION
from .purpose import AreaPurpose

# Per area; past this the oldest tags are dropped.
MAX_TAGS_PER_AREA: Final = 1000
# Longest a single tag may run: a week covers a holiday away.
MAX_TAG_DURATION: Final = timedelta(days=7)
# How far ahead a tag may end ("guests until Sunday" is not a tag yet).
MAX_FUTURE: Final = timedelta(minutes=5)
MAX_NOTE_LENGTH: Final = 500
MAX_ACTIVITIES: Final = 10

# Where a tag came from (#788). "manual": the household tagged it.
# "accepted": a suggestion from AOD's own detection, taken unchanged.
# "corrected": a suggestion the household changed before keeping it.
# Accepting only confirms what AOD already said, so it is no independent
# evidence: scores count manual and corrected tags, accepted ones apart.
SOURCE_MANUAL: Final = "manual"
SOURCE_ACCEPTED: Final = "accepted"
SOURCE_CORRECTED: Final = "corrected"
TAG_SOURCES: Final = (SOURCE_MANUAL, SOURCE_ACCEPTED, SOURCE_CORRECTED)
EVIDENCE_SOURCES: Final = frozenset({SOURCE_MANUAL, SOURCE_CORRECTED})

_P = AreaPurpose
_INDOOR_LIVING: Final = frozenset(
    {_P.SOCIAL, _P.RELAXING, _P.WORKING, _P.EATING, _P.SLEEPING}
)
_OUTDOOR: Final = frozenset({_P.GARDEN, _P.DRIVEWAY})
_EVERYWHERE: Final = frozenset(_P)

# Every activity a tag may carry, with the purposes it is offered first for.
# Generic on purpose: many happen in more than one kind of room (a guest
# asleep in the lounge, a barbecue in the garden, working at the kitchen
# table). Any activity may be put on any area; the purposes only order the
# list the page offers.
ACTIVITIES: Final[dict[str, frozenset[AreaPurpose]]] = {
    # Rest
    "sleeping": frozenset({_P.SLEEPING, _P.RELAXING, _P.SOCIAL}),
    "napping": frozenset({_P.SLEEPING, _P.RELAXING, _P.SOCIAL, _P.GARDEN}),
    "relaxing": _INDOOR_LIVING | {_P.GARDEN},
    "reading": _INDOOR_LIVING | {_P.GARDEN, _P.BATHROOM},
    "watching_tv": frozenset({_P.RELAXING, _P.SOCIAL, _P.SLEEPING, _P.EATING}),
    "listening_to_music": _INDOOR_LIVING | {_P.FOOD_PREP, _P.GARDEN, _P.GARAGE},
    "gaming": frozenset({_P.RELAXING, _P.SOCIAL, _P.WORKING, _P.SLEEPING}),
    # Work and study
    "working": frozenset({_P.WORKING, _P.EATING, _P.RELAXING, _P.SLEEPING}),
    "studying": frozenset({_P.WORKING, _P.EATING, _P.SLEEPING, _P.RELAXING}),
    "call": _INDOOR_LIVING | {_P.GARDEN},
    # Food
    "cooking": frozenset({_P.FOOD_PREP, _P.GARDEN}),
    "barbecue": frozenset({_P.GARDEN, _P.DRIVEWAY}),
    "eating": frozenset({_P.EATING, _P.FOOD_PREP, _P.SOCIAL, _P.RELAXING, _P.GARDEN}),
    "washing_up": frozenset({_P.FOOD_PREP, _P.UTILITY}),
    # Personal care
    "showering": frozenset({_P.BATHROOM}),
    "bathing": frozenset({_P.BATHROOM}),
    "using_the_toilet": frozenset({_P.BATHROOM}),
    "getting_ready": frozenset({_P.BATHROOM, _P.SLEEPING, _P.PASSAGEWAY}),
    # People
    "guests": _INDOOR_LIVING | _OUTDOOR,
    "socialising": _INDOOR_LIVING | {_P.FOOD_PREP, _P.GARDEN},
    "playing": _INDOOR_LIVING | {_P.GARDEN},
    "childcare": _INDOOR_LIVING | {_P.BATHROOM, _P.GARDEN},
    "pets": _EVERYWHERE,
    # Activity
    "exercising": frozenset({_P.RELAXING, _P.GARAGE, _P.GARDEN, _P.WORKING}),
    "hobby": frozenset({_P.WORKING, _P.RELAXING, _P.GARAGE, _P.UTILITY}),
    "diy": frozenset({_P.GARAGE, _P.UTILITY, _P.GARDEN, _P.DRIVEWAY}),
    "gardening": frozenset({_P.GARDEN, _P.DRIVEWAY}),
    "car": frozenset({_P.GARAGE, _P.DRIVEWAY}),
    # Housework
    "cleaning": _EVERYWHERE,
    "tidying": _EVERYWHERE,
    "laundry": frozenset({_P.UTILITY, _P.BATHROOM, _P.SLEEPING, _P.FOOD_PREP}),
    "storage": frozenset({_P.UTILITY, _P.GARAGE, _P.PASSAGEWAY, _P.SLEEPING}),
    # Movement
    "passing_through": frozenset({_P.PASSAGEWAY, _P.DRIVEWAY, _P.GARDEN, _P.UTILITY}),
    "arriving_or_leaving": frozenset({_P.PASSAGEWAY, _P.DRIVEWAY, _P.GARAGE}),
    # Anything else, described in the note.
    "other": _EVERYWHERE,
}


def activities_for(purpose: str | None) -> list[dict[str, Any]]:
    """Every activity, those suited to ``purpose`` first.

    Each is ``{"id": ..., "suggested": bool}``; "other" is always last.
    """
    try:
        key = AreaPurpose(purpose) if purpose else None
    except ValueError:
        key = None
    items = [
        {"id": activity, "suggested": key is not None and key in purposes}
        for activity, purposes in ACTIVITIES.items()
        if activity != "other"
    ]
    items.sort(key=lambda item: not item["suggested"])  # stable: keeps the order
    items.append({"id": "other", "suggested": True})
    return items


class TagError(ValueError):
    """A tag that can't be kept, with a code for the page."""

    def __init__(self, code: str, message: str) -> None:
        """Keep the code beside the message."""
        super().__init__(message)
        self.code: str = code


@dataclass(slots=True)
class Tag:
    """One tagged period in one area."""

    tag_id: str
    start: datetime
    end: datetime | None
    occupied: bool
    activities: list[str] = field(default_factory=list)
    note: str = ""
    created: datetime = field(default_factory=dt_util.utcnow)
    updated: datetime = field(default_factory=dt_util.utcnow)
    source: str = SOURCE_MANUAL

    def ends(self, now: datetime) -> datetime:
        """When the tag ends; an open tag runs until now, for at most a week."""
        if self.end is not None:
            return self.end
        return min(max(now, self.start), self.start + MAX_TAG_DURATION)

    def as_dict(self) -> dict[str, Any]:
        """For the Store and the page."""
        return {
            "id": self.tag_id,
            "start": self.start.isoformat(),
            "end": self.end.isoformat() if self.end is not None else None,
            "occupied": self.occupied,
            "activities": list(self.activities),
            "note": self.note,
            "created": self.created.isoformat(),
            "updated": self.updated.isoformat(),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Tag | None:
        """A stored tag, or None if it isn't one (it is then dropped)."""
        if not isinstance(data, dict):
            return None
        raw = cast("dict[str, Any]", data)
        # "false" is truthy: anything but a real bool is a malformed tag.
        if not isinstance(raw.get("occupied"), bool):
            return None
        try:
            start = _parse(raw["start"])
            end = _parse(raw["end"]) if raw.get("end") is not None else None
            tag = cls(
                tag_id=str(raw["id"]),
                start=start,
                end=end,
                occupied=raw["occupied"],
                activities=[a for a in raw.get("activities", []) if a in ACTIVITIES],
                note=str(raw.get("note", ""))[:MAX_NOTE_LENGTH],
                created=_parse(raw.get("created", raw["start"])),
                updated=_parse(raw.get("updated", raw["start"])),
                # Tags from before #788 have no source: the household made them.
                source=(
                    raw["source"] if raw.get("source") in TAG_SOURCES else SOURCE_MANUAL
                ),
            )
        except KeyError, TypeError, ValueError:
            return None
        if end is not None and end < start:
            return None
        return tag


def _parse(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = dt_util.parse_datetime(str(value))
        if parsed is None:
            raise ValueError(f"Not a time: {value!r}")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt_util.get_default_time_zone())
    return dt_util.as_utc(parsed)


def _secs(when: datetime | None) -> datetime | None:
    return when.replace(microsecond=0) if when is not None else None


def _overlaps(a: Tag, b: Tag, now: datetime) -> bool:
    """Whether two tags share any time. Touching ends don't overlap.

    A moment overlaps a period it falls strictly inside; two moments overlap
    only at the same instant.
    """
    a_end, b_end = a.ends(now), b.ends(now)
    if a.start == a_end and b.start == b_end:
        return a.start == b.start
    if a.start == a_end:
        return b.start < a.start < b_end
    if b.start == b_end:
        return a.start < b.start < a_end
    return a.start < b_end and b.start < a_end


_DATA_KEY: Final = "area_occupancy_tag_store"


def tag_store(hass: HomeAssistant) -> TagStore:
    """The one tag store, made on first use."""
    store: TagStore | None = hass.data.get(_DATA_KEY)
    if store is None:
        store = TagStore(hass)
        hass.data[_DATA_KEY] = store
    return store


class TagStore:
    """Every area's tags, loaded once and saved on each change."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Set up the Store; nothing is read until the first use."""
        self._store: Store[dict[str, Any]] = Store(
            hass, TAGS_STORE_VERSION, TAGS_STORE_KEY
        )
        self._areas: dict[str, list[Tag]] | None = None
        self._lock: asyncio.Lock = asyncio.Lock()

    async def _load(self) -> dict[str, list[Tag]]:
        if self._areas is None:
            data = await self._store.async_load()
            raw = data.get("areas") if isinstance(data, dict) else None
            areas: dict[str, list[Tag]] = {}
            if isinstance(raw, dict):
                for area_id, items in cast("dict[Any, Any]", raw).items():
                    if not isinstance(area_id, str) or not isinstance(items, list):
                        continue
                    tags = [
                        t
                        for t in map(Tag.from_dict, cast("list[Any]", items))
                        if t is not None
                    ]
                    areas[area_id] = sorted(tags, key=lambda t: t.start)
            self._areas = areas
        return self._areas

    async def _save(self, areas: dict[str, list[Tag]]) -> None:
        await self._store.async_save(
            {
                "areas": {
                    area_id: [t.as_dict() for t in tags]
                    for area_id, tags in areas.items()
                    if tags
                }
            }
        )

    async def async_list(
        self,
        area_id: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[Tag]:
        """The area's tags that touch ``start``..``end``, oldest first."""
        now = dt_util.utcnow()
        start = _parse(start) if start is not None else None
        end = _parse(end) if end is not None else None
        # Under the lock: a first load racing a save could otherwise put the
        # older stored snapshot back over the saved tag.
        async with self._lock:
            tags = list((await self._load()).get(area_id, []))
        return [
            t
            for t in tags
            if (start is None or t.ends(now) >= start)
            and (end is None or t.start <= end)
        ]

    async def async_save(
        self,
        area_id: str,
        *,
        start: datetime,
        end: datetime | None,
        occupied: bool,
        activities: Iterable[str] = (),
        note: str = "",
        tag_id: str | None = None,
        source: str | None = None,
    ) -> Tag:
        """Add a tag, or replace the one with ``tag_id``.

        A new tag that starts after the area's open tag ends that one where
        the new one starts. Raises :class:`TagError` for a tag that can't be
        kept (unknown activity, end before start, too long, in the future,
        overlapping another tag, an unknown ``tag_id`` or ``source``).

        ``source`` defaults to "manual" for a new tag. A changed tag keeps
        its source unless one is given, except that changing an accepted
        suggestion's period, state or activities makes it "corrected".
        """
        if source is not None and source not in TAG_SOURCES:
            raise TagError("invalid_source", f"Unknown source: {source}")
        now = dt_util.utcnow()
        start, end = _parse(start), _parse(end) if end is not None else None
        acts = list(dict.fromkeys(activities))
        unknown = [a for a in acts if a not in ACTIVITIES]
        if unknown:
            raise TagError(
                "invalid_activity", f"Unknown activity: {', '.join(unknown)}"
            )
        if len(acts) > MAX_ACTIVITIES:
            raise TagError("invalid_activity", f"At most {MAX_ACTIVITIES} activities")
        if end is not None and end < start:
            raise TagError("invalid_period", "The end is before the start")
        if max(start, end or start) > now + MAX_FUTURE:
            raise TagError("invalid_period", "A tag can't be in the future")
        if (end or now) - start > MAX_TAG_DURATION:
            raise TagError("invalid_period", "A tag can run for at most 7 days")
        note = note.strip()
        if len(note) > MAX_NOTE_LENGTH:
            raise TagError(
                "invalid_note", f"A note has at most {MAX_NOTE_LENGTH} characters"
            )

        async with self._lock:
            areas = await self._load()
            tags = list(areas.get(area_id, []))
            previous: Tag | None = None
            if tag_id is not None:
                previous = next((t for t in tags if t.tag_id == tag_id), None)
                if previous is None:
                    raise TagError("not_found", f"No tag {tag_id} in this area")
                tags.remove(previous)
            if source is None:
                source = SOURCE_MANUAL if previous is None else previous.source
                if (
                    previous is not None
                    and source == SOURCE_ACCEPTED
                    and (
                        # To the second: the page sends milliseconds, so an
                        # untouched time can come back a few µs different.
                        (_secs(previous.start), _secs(previous.end), previous.occupied)
                        != (_secs(start), _secs(end), occupied)
                        or set(previous.activities) != set(acts)
                    )
                ):
                    source = SOURCE_CORRECTED
            tag = Tag(
                tag_id=tag_id or uuid.uuid4().hex,
                start=start,
                end=end,
                occupied=occupied,
                activities=acts,
                note=note,
                created=previous.created if previous else now,
                updated=now,
                source=source,
            )
            # A new tag ends the open one before it ("tag from now" is
            # ended by the next tag, as a bedtime then a morning would be).
            closed: list[tuple[Tag, datetime | None]] = []
            for other in tags:
                if other.end is None and other.start < tag.start:
                    closed.append((other, other.end))
                    other.end = min(tag.start, other.start + MAX_TAG_DURATION)
            clash = next((t for t in tags if _overlaps(t, tag, now)), None)
            if clash is None and tag.end is None:
                # An open tag runs until the area's next tag: none may follow it.
                clash = next((t for t in tags if t.start >= tag.start), None)
            if clash is None:
                # Nor may a tag run past the start of an open one it can't
                # close; one ending at or before it is earlier history.
                clash = next(
                    (
                        t
                        for t in tags
                        if t.end is None
                        and t.start >= tag.start
                        and (tag.end is None or tag.end > t.start)
                    ),
                    None,
                )
            if clash is not None:
                for other, old_end in closed:
                    other.end = old_end
                raise TagError(
                    "overlap",
                    f"Overlaps the tag from {clash.start.isoformat()}",
                )
            for other, _ in closed:
                other.updated = now
            tags.append(tag)
            tags.sort(key=lambda t: t.start)
            areas[area_id] = tags[-MAX_TAGS_PER_AREA:]
            await self._save(areas)
            return tag

    async def async_end(self, area_id: str, at: datetime | None = None) -> Tag | None:
        """End the area's open tag at ``at`` (now); None if none is open.

        Raises :class:`TagError` if the ended tag would overlap another.
        """
        now = dt_util.utcnow()
        at = _parse(at) if at is not None else now
        async with self._lock:
            areas = await self._load()
            tag = next((t for t in areas.get(area_id, []) if t.end is None), None)
            if tag is None:
                return None
            end = max(min(at, now, tag.start + MAX_TAG_DURATION), tag.start)
            ended = Tag(tag.tag_id, tag.start, end, tag.occupied)
            clash = next(
                (
                    t
                    for t in areas.get(area_id, [])
                    if t is not tag and _overlaps(t, ended, now)
                ),
                None,
            )
            if clash is not None:
                raise TagError(
                    "overlap", f"Overlaps the tag from {clash.start.isoformat()}"
                )
            tag.end = end
            tag.updated = now
            await self._save(areas)
            return tag

    async def async_delete(self, area_id: str, tag_id: str) -> bool:
        """Remove a tag; False if the area has no tag with that id."""
        async with self._lock:
            areas = await self._load()
            tags = areas.get(area_id, [])
            kept = [t for t in tags if t.tag_id != tag_id]
            if len(kept) == len(tags):
                return False
            areas[area_id] = kept
            await self._save(areas)
            return True


def score_tags(
    tags: Iterable[Tag],
    states: list[tuple[datetime, bool | None]],
    now: datetime,
) -> dict[str, Any] | None:
    """How often AOD agreed with the household's tags: "checked by you".

    ``states`` is AOD's occupied state for the area over the tags' span,
    oldest first: ``(when, True/False)``, or None while it was unknown
    (unavailable), which isn't scored. Periods are scored by time, moments
    by AOD's state at that instant. Returns None when nothing could be
    scored.
    """
    agreed = missed = false_on = 0.0
    moments = moments_agreed = 0
    scored_tags = 0
    for tag in tags:
        end = min(tag.ends(now), now)
        if tag.start == end:
            state = _state_at(states, tag.start)
            if state is None:
                continue
            moments += 1
            moments_agreed += int(state == tag.occupied)
            scored_tags += 1
            continue
        right = wrong = 0.0
        for from_, to, state in _segments(states, tag.start, end):
            seconds = (to - from_).total_seconds()
            if state is None:
                continue
            if state == tag.occupied:
                right += seconds
            else:
                wrong += seconds
        if right + wrong <= 0:
            continue
        scored_tags += 1
        agreed += right
        if tag.occupied:
            missed += wrong
        else:
            false_on += wrong
    checked = agreed + missed + false_on
    if scored_tags == 0:
        return None
    return {
        "tags": scored_tags,
        "checked_seconds": checked,
        "agreed_seconds": agreed,
        # Tagged occupied, AOD said clear; tagged clear, AOD said occupied.
        "false_off_seconds": missed,
        "false_on_seconds": false_on,
        "agreement": round(agreed / checked, 4) if checked > 0 else None,
        "moments": moments,
        "moments_agreed": moments_agreed,
    }


def score_tags_by_source(
    tags: Iterable[Tag],
    states: list[tuple[datetime, bool | None]],
    now: datetime,
) -> dict[str, Any] | None:
    """Score "checked by you", split by where each tag came from (#788).

    The score is over manual and corrected tags, the household's own word.
    Accepted suggestions only repeat what AOD said, so they are scored apart
    under ``"accepted"`` (None if there are none). Returns None when
    neither could be scored.
    """
    tags = list(tags)
    evidence = score_tags(
        [t for t in tags if t.source in EVIDENCE_SOURCES], states, now
    )
    accepted = score_tags([t for t in tags if t.source == SOURCE_ACCEPTED], states, now)
    if evidence is None and accepted is None:
        return None
    result = evidence or {
        "tags": 0,
        "checked_seconds": 0.0,
        "agreed_seconds": 0.0,
        "false_off_seconds": 0.0,
        "false_on_seconds": 0.0,
        "agreement": None,
        "moments": 0,
        "moments_agreed": 0,
    }
    result["accepted"] = accepted
    return result


def _state_at(
    states: list[tuple[datetime, bool | None]], when: datetime
) -> bool | None:
    current: bool | None = None
    for at, state in states:
        if at > when:
            break
        current = state
    return current


def _segments(
    states: list[tuple[datetime, bool | None]], start: datetime, end: datetime
) -> list[tuple[datetime, datetime, bool | None]]:
    """``start``..``end`` cut where the state changes, with each piece's state."""
    pieces: list[tuple[datetime, datetime, bool | None]] = []
    current = _state_at(states, start)
    at = start
    for when, state in states:
        if when <= start:
            continue
        if when >= end:
            break
        pieces.append((at, when, current))
        at, current = when, state
    pieces.append((at, end, current))
    return pieces
