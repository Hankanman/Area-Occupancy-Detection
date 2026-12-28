"""Detected activity learned from an area's tags (#788).

The rules in :mod:`.detection` are the starting point: every new install has
no tags, and an area keeps the rules until its tags say otherwise. Each
tagged minute of an occupied period is a sample: what the household said
was happening, and which of the area's sensors were active (read with the
entity's own ``evidence_for``, so a recorded state counts exactly as a live
one would).

Per activity, how often each sensor is active is smoothed towards a prior
(the sensor's pooled rate, nudged up for sensor types the activity's rule
uses), so a few tags can't swing it. A naive-Bayes posterior then compares
the activities that are *ready* against everything else tagged in the area.
An activity is ready after enough tagged time on enough days
(``MIN_TAGS``, ``MIN_MINUTES``, ``MIN_DAYS``). Below ``MIN_POSTERIOR`` the
model says nothing and the rules decide, so AOD can leave an activity
unknown rather than guess.

This never touches occupancy: the occupancy boost still comes from the
rules (see :meth:`Area._probability_from_base`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
import logging
import math
from typing import TYPE_CHECKING, Final

from homeassistant.components.recorder import get_instance, history
from homeassistant.core import HomeAssistant, State
from homeassistant.util import dt as dt_util

from ..const import UNREADABLE_STATES
from ..data.entity_type import InputType
from ..time_utils import value_at
from .detection import ACTIVITY_DEFINITIONS, ActivityId, activity_fits_purpose
from .tags import SOURCE_ACCEPTED, SOURCE_CORRECTED, SOURCE_MANUAL, Tag, tag_store

if TYPE_CHECKING:
    from ..area.area import Area
    from ..data.purpose import AreaPurpose

_LOGGER = logging.getLogger(__name__)

_MINUTE: Final = timedelta(minutes=1)
# Tags older than this aren't learned from: the household changes.
LEARN_DAYS: Final = 60
# At most this many tagged minutes per area per fit (about three weeks of
# continuous tagging), so a fit stays cheap however much is tagged.
MAX_SAMPLES: Final = 30_000

# Readiness: an activity is learned in an area after this much tagging.
MIN_TAGS: Final = 3
MIN_MINUTES: Final = 60.0
MIN_DAYS: Final = 2
# Pseudo-minutes of the prior in each likelihood: a few tags can't swing it.
PRIOR_MINUTES: Final = 30.0
# Below this the learned answer isn't trusted and the rules decide.
MIN_POSTERIOR: Final = 0.5
# How much a tagged minute counts, by where the tag came from (#790).
# Accepted suggestions repeat what the rules said; learning from them would
# only teach the rules back. Kept as a constant to be measured (Lime1887's
# 0.25-0.5 on #788) once there are tags to measure against.
SOURCE_WEIGHTS: Final[Mapping[str, float]] = {
    SOURCE_MANUAL: 1.0,
    SOURCE_CORRECTED: 1.0,
    SOURCE_ACCEPTED: 0.0,
}
# Prior rate for a sensor whose type the activity's rule uses.
_RULE_PRIOR: Final = 0.7
_CLAMP: Final = (0.02, 0.98)
# Activities that are never learned: too varied to have a sensor pattern.
_NOT_LEARNED: Final = frozenset({ActivityId.OTHER.value})


@dataclass(frozen=True, slots=True)
class Sample:
    """One tagged, occupied minute."""

    at: datetime
    activities: tuple[str, ...]  # empty: occupied, nothing in particular
    weight: float
    evidence: Mapping[str, bool]  # entity_id -> active (unknown left out)
    tag_id: str = ""


@dataclass(slots=True)
class _Stats:
    minutes: float = 0.0
    active: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    seen: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    tags: set[str] = field(default_factory=set)
    days: set[object] = field(default_factory=set)

    def add(self, sample: Sample) -> None:
        self.minutes += sample.weight
        self.tags.add(sample.tag_id)
        self.days.add(_local_day(sample.at))
        for entity_id, active in sample.evidence.items():
            self.seen[entity_id] += sample.weight
            if active:
                self.active[entity_id] += sample.weight


def _local_day(at: datetime) -> object:
    """The household's own calendar day, not UTC's."""
    return dt_util.as_local(at).date()


@dataclass(frozen=True, slots=True)
class LearnedActivity:
    """What the model says is happening."""

    activity_id: str
    confidence: float
    matching: list[str]


class ActivityModel:
    """One area's learned activities."""

    def __init__(
        self,
        samples: Iterable[Sample],
        entity_types: Mapping[str, InputType],
    ) -> None:
        """Fit from ``samples``; ``entity_types`` maps the area's entities."""
        self.entity_types: dict[str, InputType] = dict(entity_types)
        self._by_activity: dict[str, _Stats] = defaultdict(_Stats)
        self._pooled: _Stats = _Stats()
        self._samples: list[Sample] = []
        self._rest_cache: dict[frozenset[str], _Stats] = {}
        for sample in samples:
            if sample.weight <= 0:
                continue
            self._samples.append(sample)
            self._pooled.add(sample)
            for activity in sample.activities or ("",):
                self._by_activity[activity].add(sample)
        self.ready: frozenset[str] = frozenset(
            a
            for a, s in self._by_activity.items()
            if a
            and a not in _NOT_LEARNED
            and len(s.tags) >= MIN_TAGS
            and s.minutes >= MIN_MINUTES
            and len(s.days) >= MIN_DAYS
        )
        self._rule_types: dict[str, frozenset[InputType]] = {
            d.activity_id.value: frozenset(i.input_type for i in d.indicators)
            for d in ACTIVITY_DEFINITIONS
        }

    def summary(self) -> dict[str, object]:
        """For diagnostics: tagged minutes, tags and days per activity."""
        return {
            "ready": sorted(self.ready),
            "activities": {
                a or "occupied": {
                    "minutes": round(s.minutes, 1),
                    "tags": len(s.tags),
                    "days": len(s.days),
                }
                for a, s in sorted(self._by_activity.items())
            },
        }

    def _rest_for(self, candidates: frozenset[str]) -> _Stats:
        """Everything else: tagged minutes carrying none of ``candidates``.

        Each minute counts once however many activities it carries, and a
        minute tagged with a candidate is never evidence against it.
        """
        rest = self._rest_cache.get(candidates)
        if rest is None:
            rest = _Stats()
            for sample in self._samples:
                if not candidates.intersection(sample.activities):
                    rest.add(sample)
            self._rest_cache[candidates] = rest
        return rest

    def prepare(self, allowed: Iterable[str] | None) -> None:
        """Build "everything else" for the live candidates ahead of time.

        Called in the executor after a fit, so the first live prediction
        doesn't scan every sample on the event loop.
        """
        allowed = set(allowed) if allowed is not None else None
        _ = self._rest_for(
            frozenset(a for a in self.ready if allowed is None or a in allowed)
        )

    def _pooled_rate(self, entity_id: str) -> float:
        seen = self._pooled.seen.get(entity_id, 0.0)
        if seen <= 0:
            return 0.5
        return self._pooled.active.get(entity_id, 0.0) / seen

    def _rate(self, stats: _Stats, activity: str, entity_id: str) -> float:
        # "Everything else" starts uninformative: a pattern nobody tagged
        # should read as unknown, not as the least unlikely activity.
        prior = 0.5 if not activity else self._pooled_rate(entity_id)
        if self.entity_types.get(entity_id) in self._rule_types.get(activity, ()):
            prior = max(prior, _RULE_PRIOR)
        seen = stats.seen.get(entity_id, 0.0)
        rate = (stats.active.get(entity_id, 0.0) + PRIOR_MINUTES * prior) / (
            seen + PRIOR_MINUTES
        )
        return min(max(rate, _CLAMP[0]), _CLAMP[1])

    def predict(
        self, evidence: Mapping[str, bool], allowed: Iterable[str] | None = None
    ) -> LearnedActivity | None:
        """The learned activity for ``evidence``, or None to leave it to the rules.

        ``allowed``: activities that fit the area's purpose (None: any).
        """
        candidates = [a for a in self.ready if allowed is None or a in set(allowed)]
        if not candidates:
            return None
        classes: list[tuple[str, _Stats]] = [
            (a, self._by_activity[a]) for a in candidates
        ]
        # Ready activities that can't be named here still happened here:
        # their minutes count with everything else, against the candidates.
        rest = self._rest_for(frozenset(candidates))
        classes.append(("", rest))
        # "Everything else" weighs at least the prior's minutes, even when
        # every tagged activity here is learned.
        weight = {
            name: max(s.minutes, PRIOR_MINUTES) if not name else s.minutes
            for name, s in classes
        }
        total = sum(weight.values())
        scores: list[float] = []
        for name, stats in classes:
            score = math.log((weight[name] + 1.0) / (total + len(classes)))
            for entity_id, active in evidence.items():
                rate = self._rate(stats, name, entity_id)
                score += math.log(rate if active else 1.0 - rate)
            scores.append(score)
        top = max(scores)
        weights = [math.exp(s - top) for s in scores]
        norm = sum(weights)
        best = max(range(len(classes)), key=lambda i: weights[i])
        name, stats = classes[best]
        posterior = weights[best] / norm
        if not name or posterior < MIN_POSTERIOR:
            return None
        matching = sorted(
            entity_id
            for entity_id, active in evidence.items()
            if active
            and self._rate(stats, name, entity_id) > self._rate(rest, "", entity_id)
        )
        return LearnedActivity(name, round(posterior, 4), matching)


def samples_from_history(
    tags: Iterable[Tag],
    history: Mapping[str, list[tuple[datetime, str]]],
    evidence_for: Mapping[str, Callable[[str], bool | None]],
    now: datetime,
    since: datetime | None = None,
) -> list[Sample]:
    """One sample per minute of each occupied tag, from recorded states.

    ``history``: each entity's ``(when, state)``, oldest first, including the
    state in force at the earliest tag's start. ``evidence_for``: each
    entity's own reading of a state as active or not. Tags are clipped to
    start no earlier than ``since``. An unreadable state is no
    observation, as it is live, not a sensor seen inactive.
    """
    samples: list[Sample] = []
    # Newest first, so the cap keeps the most recent tagging.
    for tag in sorted(tags, key=lambda t: t.start, reverse=True):
        if len(samples) >= MAX_SAMPLES:
            break
        weight = SOURCE_WEIGHTS.get(tag.source, 0.0)
        if not tag.occupied or weight <= 0:
            continue
        at, end = tag.start, min(tag.ends(now), now)
        if since is not None:
            at = max(at, since)
        acts = tuple(a for a in tag.activities if a not in _NOT_LEARNED)
        while at < end and len(samples) < MAX_SAMPLES:
            evidence: dict[str, bool] = {}
            for entity_id, states in history.items():
                reader = evidence_for.get(entity_id)
                if reader is None:
                    continue
                state = value_at(states, at)
                if state is None or state in UNREADABLE_STATES:
                    continue
                active = reader(state)
                if active is not None:
                    evidence[entity_id] = active
            samples.append(Sample(at, acts, weight, evidence, tag.tag_id))
            at += _MINUTE
    return samples


async def async_fit_area(hass: HomeAssistant, area: Area) -> ActivityModel | None:
    """Fit the area's model from its tags and the recorder, or None.

    None (the rules alone) when the area has no tags to learn from or no
    activity is ready yet, which is every new install.
    """
    area_id = area.config.area_id
    if not area_id:
        return None
    now = dt_util.utcnow()
    cutoff = now - timedelta(days=LEARN_DAYS)
    all_tags = await tag_store(hass).async_list(area_id, start=cutoff)
    tags = [
        t
        for t in all_tags
        if t.occupied and t.activities and SOURCE_WEIGHTS.get(t.source, 0.0) > 0
    ]
    # Readiness needs MIN_TAGS of one activity: fewer tags can't make one.
    if len(tags) < MIN_TAGS:
        return None
    entities = {
        entity_id: entity
        for entity_id, entity in area.entities.entities.items()
        if entity.type.input_type != InputType.BUTTON
    }
    if not entities:
        return None
    start = max(min(t.start for t in all_tags), cutoff)
    raw = await get_instance(hass).async_add_executor_job(
        partial(
            history.get_significant_states,
            hass,
            start,
            now,
            list(entities),
            include_start_time_state=True,
            significant_changes_only=False,
            no_attributes=True,
        )
    )
    states = {
        entity_id: [
            (dt_util.as_utc(s.last_changed), s.state)
            for s in raw.get(entity_id, [])
            if isinstance(s, State)
        ]
        for entity_id in entities
    }
    readers = {entity_id: e.evidence_for for entity_id, e in entities.items()}
    samples = await hass.async_add_executor_job(
        samples_from_history, all_tags, states, readers, now, cutoff
    )
    model = await hass.async_add_executor_job(
        ActivityModel,
        samples,
        {entity_id: e.type.input_type for entity_id, e in entities.items()},
    )
    _LOGGER.debug("Activity model for %s: %s", area.area_name, model.summary())
    if not model.ready:
        return None
    await hass.async_add_executor_job(
        model.prepare, allowed_for(model.ready, area.purpose.purpose)
    )
    return model


def allowed_for(ready: Iterable[str], purpose: AreaPurpose) -> list[str]:
    """The ready activities that can happen in a room of this purpose."""
    return [a for a in ready if activity_fits_purpose(ActivityId(a), purpose)]


def leave_one_day_out(
    samples: list[Sample],
    entity_types: Mapping[str, InputType],
    rules: Mapping[datetime, str],
    allowed: Iterable[str] | None = None,
) -> dict[str, float | int]:
    """Law 1 measure: learned vs rules on held-out tagged days.

    Each tagged (local) day is held out in turn; a model fitted on the other
    days names each held-out minute that carries an activity. ``rules`` is
    what the rules said at each minute (the recorded Detected activity).
    ``allowed``: the activities that fit the area's purpose, as live. A
    minute is right when the named activity is one of those tagged. As
    live, a learned "nothing" falls back to the rules, and learning never
    overrides a minute the rules had as unoccupied.
    """
    allowed = list(allowed) if allowed is not None else None
    days = sorted({_local_day(s.at) for s in samples}, key=str)
    scored = rules_right = learned_right = 0
    for day in days:
        held = [s for s in samples if _local_day(s.at) == day and s.activities]
        if not held:
            continue
        model = ActivityModel(
            (s for s in samples if _local_day(s.at) != day), entity_types
        )
        for sample in held:
            rule = rules.get(sample.at, ActivityId.IDLE.value)
            learned = (
                None
                if rule == ActivityId.UNOCCUPIED.value
                else model.predict(sample.evidence, allowed)
            )
            named = learned.activity_id if learned else rule
            scored += 1
            rules_right += int(rule in sample.activities)
            learned_right += int(named in sample.activities)
    return {
        "minutes": scored,
        "days": len(days),
        "rules": round(rules_right / scored, 4) if scored else 0.0,
        "learned": round(learned_right / scored, 4) if scored else 0.0,
    }
