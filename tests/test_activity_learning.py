"""Detected activity learned from tags (#788)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from custom_components.area_occupancy.data.activity_learning import (
    MIN_POSTERIOR,
    ActivityModel,
    Sample,
    leave_one_day_out,
    samples_from_history,
)
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.data.tags import Tag

T0 = datetime(2026, 12, 1, 19, 0, tzinfo=UTC)
TYPES = {
    "media_player.tv": InputType.MEDIA,
    "light.lamp": InputType.APPLIANCE,
    "binary_sensor.motion": InputType.MOTION,
}


def minutes(day: int, start: int, n: int, act: str, ev: dict, tag: str, w=1.0):
    return [
        Sample(
            T0 + timedelta(days=day, minutes=start + i),
            (act,) if act else (),
            w,
            ev,
            tag,
        )
        for i in range(n)
    ]


TV = {"media_player.tv": True, "light.lamp": False, "binary_sensor.motion": False}
READ = {"media_player.tv": False, "light.lamp": True, "binary_sensor.motion": False}


def household(weight_reading: float = 1.0) -> list[Sample]:
    """Three evenings: TV then reading; clean, separable sensor patterns."""
    out: list[Sample] = []
    for d in range(3):
        out += minutes(d, 0, 40, "watching_tv", TV, f"tv{d}")
        out += minutes(d, 60, 40, "reading", READ, f"rd{d}", weight_reading)
    return out


def test_learns_separable_activities() -> None:
    model = ActivityModel(household(), TYPES)
    assert model.ready == {"watching_tv", "reading"}
    tv = model.predict(TV)
    read = model.predict(READ)
    assert tv is not None and tv.activity_id == "watching_tv"
    assert read is not None and read.activity_id == "reading"
    assert read.confidence >= MIN_POSTERIOR
    assert read.matching == ["light.lamp"]


def test_not_ready_until_enough_tags_minutes_and_days() -> None:
    # Two days only: not ready, however many minutes.
    two_days = [
        s for s in household() if s.at.date() != (T0 + timedelta(days=2)).date()
    ]
    assert ActivityModel(two_days, TYPES).ready == frozenset()
    # Three days but 15 minutes each: under an hour.
    short = [s for s in household() if (s.at - T0).seconds // 60 % 60 < 15]
    assert ActivityModel(short, TYPES).ready == frozenset()


def test_accepted_suggestions_teach_nothing() -> None:
    model = ActivityModel(household(weight_reading=0.0), TYPES)
    assert model.ready == {"watching_tv"}


def test_purpose_and_ambiguity_leave_it_to_the_rules() -> None:
    model = ActivityModel(household(), TYPES)
    # Reading doesn't fit here: only TV may be named, and lamp-on isn't TV.
    assert model.predict(READ, allowed=["watching_tv"]) is None
    # Nothing the model knows: neither pattern, so no confident answer.
    blank = {
        "media_player.tv": False,
        "light.lamp": False,
        "binary_sensor.motion": True,
    }
    assert model.predict(blank) is None


def test_other_is_never_learned() -> None:
    samples = []
    for d in range(3):
        samples += minutes(d, 0, 60, "other", TV, f"o{d}")
    assert ActivityModel(samples, TYPES).ready == frozenset()


def test_samples_from_history_reads_each_minute() -> None:
    tag = Tag("t", T0, T0 + timedelta(minutes=3), True, ["reading"])
    clear = Tag("c", T0 + timedelta(hours=1), T0 + timedelta(hours=2), False)
    history = {
        "light.lamp": [
            (T0 - timedelta(hours=1), "off"),
            (T0 + timedelta(minutes=2), "on"),
        ]
    }
    readers = {"light.lamp": lambda s: s == "on"}
    samples = samples_from_history(
        [tag, clear], history, readers, T0 + timedelta(days=1)
    )
    assert [s.evidence["light.lamp"] for s in sorted(samples, key=lambda s: s.at)] == [
        False,
        False,
        True,
    ]
    assert all(s.activities == ("reading",) for s in samples)


async def test_fit_area_from_tags_and_recorder(hass, coordinator) -> None:
    """The analysis step: no tags is the rules; tagged evenings teach reading."""
    from unittest.mock import Mock, patch  # noqa: PLC0415

    from custom_components.area_occupancy.data.activity_learning import async_fit_area  # noqa: PLC0415
    from custom_components.area_occupancy.data.tags import TagStore  # noqa: PLC0415
    from homeassistant.core import State  # noqa: PLC0415

    area = coordinator.areas[coordinator.get_area_names()[0]]
    lamp = Mock()
    lamp.type.input_type = InputType.APPLIANCE
    lamp.evidence_for = lambda s: s == "on"
    area.entities._entities = {"light.lamp": lamp}  # noqa: SLF001
    assert await async_fit_area(hass, area) is None  # nothing tagged

    now = datetime.now(UTC).replace(second=0, microsecond=0)
    store = TagStore(hass)
    history = {"light.lamp": []}
    for d in (3, 2, 1):
        start = now - timedelta(days=d)
        await store.async_save(
            area.config.area_id,
            start=start,
            end=start + timedelta(minutes=70),
            occupied=True,
            activities=["reading"],
        )
        await store.async_save(
            area.config.area_id,
            start=start + timedelta(minutes=80),
            end=start + timedelta(minutes=150),
            occupied=True,
        )
        history["light.lamp"] += [
            State("light.lamp", "on", last_changed=start),
            State("light.lamp", "off", last_changed=start + timedelta(minutes=75)),
        ]
    recorder = Mock()
    recorder.async_add_executor_job = hass.async_add_executor_job
    with (
        patch(
            "custom_components.area_occupancy.data.activity_learning.tag_store",
            return_value=store,
        ),
        patch(
            "custom_components.area_occupancy.data.activity_learning.get_instance",
            return_value=recorder,
        ),
        patch(
            "custom_components.area_occupancy.data.activity_learning.history.get_significant_states",
            return_value=history,
        ),
    ):
        model = await async_fit_area(hass, area)
    assert model is not None
    assert model.ready == {"reading"}
    learned = model.predict({"light.lamp": True})
    assert learned is not None and learned.activity_id == "reading"
    assert model.predict({"light.lamp": False}) is None


def test_leave_one_day_out_beats_rules_that_only_know_tv() -> None:
    samples = household()
    # The rules can name TV but not reading (no rule for it): idle there.
    rules = {
        s.at: ("watching_tv" if s.activities == ("watching_tv",) else "idle")
        for s in samples
    }
    # Three days: holding one out leaves two, under MIN_DAYS, so add a fourth.
    for s in minutes(3, 0, 40, "watching_tv", TV, "tv3") + minutes(
        3, 60, 40, "reading", READ, "rd3"
    ):
        samples.append(s)
        rules[s.at] = "watching_tv" if s.activities == ("watching_tv",) else "idle"
    result = leave_one_day_out(samples, TYPES, rules)
    assert result["rules"] == 0.5
    assert result["learned"] == 1.0
