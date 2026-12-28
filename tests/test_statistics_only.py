"""AOD runs on statistics and Stores (#721): what is kept, seeded and renamed."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta
import random
from typing import Any
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import pytest

from custom_components.area_occupancy.const import MAX_PRIOR, MIN_CORRELATION_SAMPLES
from custom_components.area_occupancy.coordinator import AreaOccupancyCoordinator
from custom_components.area_occupancy.data.entity import entity_signature
from custom_components.area_occupancy.data.entity_type import InputType
from custom_components.area_occupancy.learning import statistics_store
from custom_components.area_occupancy.learning.analysis import compute_zone_priors
from custom_components.area_occupancy.learning.away import AwayPrior, AwayPriorState
from custom_components.area_occupancy.learning.fusion import (
    FusionLearner,
    FusionState,
    FusionTick,
)
from custom_components.area_occupancy.learning.ground_truth import LiveLabeler
from custom_components.area_occupancy.learning.learned_state import (
    LearnedState,
    correlation_strength,
    entity_snapshot,
    restore_entity,
)
from custom_components.area_occupancy.learning.metrics import (
    AccuracyTally,
    TickSample,
    compute_accuracy_metrics,
)
from custom_components.area_occupancy.learning.occupancy_statistics import (
    HourAccumulator,
    HourTotals,
    priors_from_hours,
    utc,
)
from custom_components.area_occupancy.learning.prior_statistics import (
    zone_statistics_key,
    zone_statistics_keys,
)
from custom_components.area_occupancy.learning.recorder_seed import zone_hours
from custom_components.area_occupancy.learning.statistics_store import object_id
from custom_components.area_occupancy.service import async_purge_area_data
from custom_components.area_occupancy.tracker.door_hold import DoorHold, DoorHoldState
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util

# ruff: noqa: SLF001


def _a_learnable_binary_sensor(area: Any) -> str:
    for entity_id, entity in area.entities.entities.items():
        if (
            entity.type.input_type in (InputType.APPLIANCE, InputType.DOOR)
            and entity.type.active_states
        ):
            return entity_id
    pytest.skip("the test area has no learnable binary sensor")
    return ""


@pytest.mark.parametrize("error", [None, RuntimeError("broken")])
async def test_an_analysis_gives_up_on_the_recorder_once(
    coordinator: AreaOccupancyCoordinator, error: Exception | None
) -> None:
    """And nothing of that is left afterwards."""
    data = coordinator.hass.data
    seen: list[bool | None] = []

    async def analysis(*_args: object) -> None:
        seen.append(data.get(statistics_store._GAVE_UP))
        data[statistics_store._GAVE_UP] = True
        if error is not None:
            raise error

    async def sweep(*_args: object) -> None:
        seen.append(data.get(statistics_store._GAVE_UP))

    module = "custom_components.area_occupancy.coordinator"
    with (
        patch(f"{module}.run_full_analysis", analysis),
        patch(f"{module}.async_sweep_removed", sweep),
    ):
        await coordinator.run_analysis()
    assert seen == ([False, True] if error is None else [False])
    assert statistics_store._GAVE_UP not in data


# --- The learned-state Store ---


async def test_saved_state_round_trips(coordinator: AreaOccupancyCoordinator) -> None:
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    sensor = _a_learnable_binary_sensor(area)
    entity = area.entities.get_entity(sensor)
    entity.prob_given_true = 0.66
    entity.prob_given_false = 0.04
    entity.likelihood_source = "statistics"
    entity.analysis_error = "no_correlation"
    updated = entity.last_updated = dt_util.utcnow() - timedelta(hours=3)
    area.prior.apply_statistics(0.31, {(2, 14): 0.5}, {(2, 14): 4})
    coordinator.set_correlations(area_name, {sensor: 0.66})
    await coordinator.async_save_learned_state()

    restored = LearnedState(coordinator.hass, coordinator.entry_id)
    await restored.async_load()
    # Every field asserted below is changed first, so each restore shows.
    entity.prob_given_true = 0.1
    entity.prob_given_false = 0.3
    entity.likelihood_source = "none"
    entity.analysis_error = None
    entity.last_updated = None
    area.prior.clear_cache()
    area.prior.source = "none"
    assert restored.restore(area)
    assert entity.prob_given_false == pytest.approx(0.04)

    assert entity.prob_given_true == pytest.approx(0.66)
    assert entity.likelihood_source == "statistics"
    assert entity.analysis_error == "no_correlation"
    assert entity.last_updated == updated
    assert area.prior.global_prior == pytest.approx(0.31)
    assert area.prior.source == "statistics"
    assert area.prior._cached_time_priors[(2, 14)] == pytest.approx(0.5)
    assert area.prior._cached_time_prior_points[(2, 14)] == 4
    assert restored.correlations(area.statistics_key) == {sensor: 0.66}


def test_motion_keeps_its_configured_likelihoods(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    area = coordinator.get_area(coordinator.get_area_names()[0])
    motion = next(
        e
        for e in area.entities.entities.values()
        if e.type.input_type is InputType.MOTION
    )
    configured = motion.prob_given_true
    data = entity_snapshot(motion)
    data["prob_given_true"] = 0.2
    restore_entity(motion, data)
    assert motion.prob_given_true == configured


def test_a_changed_sensor_definition_is_not_restored(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Learned for other active states: it starts fresh, as a live edit does."""
    area = coordinator.get_area(coordinator.get_area_names()[0])
    entity = area.entities.get_entity(_a_learnable_binary_sensor(area))
    entity.prob_given_true = 0.66
    data = entity_snapshot(entity)
    entity.prob_given_true = 0.2

    changed = {**data, "definition": [*data["definition"][:1], ["off"], None]}
    restore_entity(entity, changed)
    assert entity.prob_given_true == pytest.approx(0.2)

    restore_entity(entity, data)
    assert entity.prob_given_true == pytest.approx(0.66)


async def test_a_purge_forgets_the_live_likelihoods_too(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Reset learning: the sensors forget, and the save can't bring it back."""
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    sensor = _a_learnable_binary_sensor(area)
    entity = area.entities.get_entity(sensor)
    default = entity.prob_given_true
    entity.prob_given_true = 0.93
    entity.likelihood_source = "statistics"
    coordinator.set_correlations(area_name, {sensor: 0.93})

    with patch.object(coordinator, "async_request_refresh", AsyncMock()):
        await async_purge_area_data(coordinator.hass, coordinator, area_name, area)

    fresh = area.entities.get_entity(sensor)
    assert fresh.prob_given_true == pytest.approx(default)
    assert fresh.likelihood_source == "none"
    assert coordinator.get_cached_correlations(area_name) == {}
    saved = coordinator.learned_state.areas[area.statistics_key]
    assert saved["entities"][sensor]["prob_given_true"] == pytest.approx(default)


def test_an_open_ended_active_range_round_trips(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    area = coordinator.get_area(coordinator.get_area_names()[0])
    entity = next(iter(area.entities.entities.values()))
    entity.learned_active_range = (420.0, float("inf"))
    data = entity_snapshot(entity)
    assert data["active_range"] == [420.0, None]
    entity.learned_active_range = None
    restore_entity(entity, data)
    assert entity.learned_active_range == (420.0, float("inf"))


@pytest.mark.parametrize(
    ("is_binary", "result", "expected"),
    [
        (True, {"prob_given_true": 0.7}, 0.7),
        (True, {"prob_given_true": None}, None),
        (True, {"prob_given_true": 0.0}, None),
        (
            False,
            {"correlation_coefficient": 0.5, "sample_count": MIN_CORRELATION_SAMPLES},
            0.5,
        ),
        (
            False,
            {
                "correlation_coefficient": 0.5,
                "sample_count": MIN_CORRELATION_SAMPLES - 1,
            },
            None,
        ),
        (False, {"correlation_coefficient": -0.4, "sample_count": 500}, None),
        (False, {"sample_count": 500, "analysis_error": "too_few_samples"}, None),
    ],
)
def test_correlation_strength(
    is_binary: bool, result: dict[str, Any], expected: float | None
) -> None:
    strength = correlation_strength(is_binary, result)
    if expected is None:
        assert strength is None
    else:
        assert strength == pytest.approx(expected)


# --- Zones ---


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_zone_statistics_equal_the_old_zone_prior(seed: int) -> None:
    """The zone's hours give the old union/intersection prior exactly."""
    rng = random.Random(seed)
    start = utc(2026, 11, 1)
    now = utc(2026, 11, 20, 13, 20)

    def spans(count: int, longest: int) -> list[tuple[datetime, datetime]]:
        out = []
        for _ in range(count):
            s = start + timedelta(seconds=rng.uniform(0, (now - start).total_seconds()))
            out.append((s, min(now, s + timedelta(minutes=rng.uniform(5, longest)))))
        return sorted(out)

    occupied = [spans(80, 120), spans(60, 90)]
    observed = [spans(40, 900), spans(40, 900)]
    away = spans(3, 600)

    old = compute_zone_priors(
        occupied, start, now, member_observed=observed, excluded=away
    )
    hours, current = zone_hours(occupied, observed, away, start, now)
    new = priors_from_hours(hours, start, now, current)

    assert old is not None
    assert new.global_prior == pytest.approx(old.global_prior, abs=1e-12)
    assert new.time_priors.keys() == old.time_priors.keys()
    for key, value in old.time_priors.items():
        assert new.time_priors[key] == pytest.approx(value, abs=1e-12), key
    assert new.data_points == old.data_points


def test_a_room_with_a_zone_like_id_never_shares_its_series() -> None:
    """A room named "Zone All Areas" has the id ``zone_all_areas``."""
    assert zone_statistics_key("all_areas", {"kitchen"}) == "zone_all_areas"
    stepped = zone_statistics_key("all_areas", {"zone_all_areas"})
    assert stepped.startswith("zone_all_areas_z")
    assert object_id(stepped, "occupied_time") != object_id(
        "zone_all_areas", "occupied_time"
    )


def test_two_zones_never_share_a_series() -> None:
    """Floor ``upper`` stepping aside can't land on floor ``upper_zone`` (#917, #961).

    Compared as the recorder's statistic ids, which collapse ``__``.
    """
    areas = {"zone_floor_upper"}
    zones = ["all_areas", "floor_upper", "floor_upper_zone"]
    keys = zone_statistics_keys(zones, areas)
    ids = {object_id(key, "occupied_time") for key in keys.values()}
    ids |= {object_id(area, "occupied_time") for area in areas}
    assert len(ids) == len(keys) + len(areas)
    assert keys["floor_upper_zone"] == "zone_floor_upper_zone"


def test_a_zones_key_doesnt_move_when_another_zone_comes_or_goes() -> None:
    """A floor gaining or losing members never takes another's series (#917)."""
    areas = {"zone_floor_upper"}
    alone = zone_statistics_keys(["floor_upper"], areas)
    together = zone_statistics_keys(["floor_upper", "floor_upper_zone"], areas)
    assert alone["floor_upper"] == together["floor_upper"]


# --- The seed's hand-over ---


def test_ticks_counted_while_the_seed_loads_are_kept() -> None:
    """Live time after the seed's cut-off is added to the seed's, once."""
    hour = utc(2026, 11, 20, 10)
    acc = HourAccumulator()
    acc.observe(
        hour + timedelta(minutes=5), occupied=True, observed=True, max_gap_seconds=900
    )
    acc.observe(
        hour + timedelta(minutes=10), occupied=True, observed=True, max_gap_seconds=900
    )
    before = acc.snapshot()  # 300 s live before the cut-off, which the seed covers
    acc.observe(
        hour + timedelta(minutes=12), occupied=True, observed=True, max_gap_seconds=900
    )
    seed = HourTotals(600.0, 600.0, 600.0, 600.0)

    assert acc.hand_over(hour, seed, before, {}) == {}
    # The seed's 600 s plus the 120 s counted after the cut-off.
    assert acc.current.observed == pytest.approx(720.0)
    assert acc.current.occupied == pytest.approx(720.0)


def test_an_hour_that_ends_while_the_seed_loads_is_written_whole() -> None:
    hour = utc(2026, 11, 20, 10)
    acc = HourAccumulator()
    acc.observe(
        hour + timedelta(minutes=58), occupied=True, observed=True, max_gap_seconds=900
    )
    before = acc.snapshot()
    rolled = acc.observe(
        hour + timedelta(minutes=61), occupied=True, observed=True, max_gap_seconds=900
    )
    seed = HourTotals(1800.0, 3480.0, 1800.0, 1800.0)

    done = acc.hand_over(hour, seed, before, rolled)
    # The two minutes to 11:00 counted live join the seed's 10:00 hour.
    assert done[hour].observed == pytest.approx(3600.0)
    assert acc.hour == hour + timedelta(hours=1)
    assert acc.current.observed == pytest.approx(60.0)


def test_a_window_start_inside_a_quarter_hour_zone_half_hour() -> None:
    """Kathmandu (+5:45), window from 00:15 UTC: all of 00:15-00:30 is 06:00 local."""
    previous = dt_util.get_default_time_zone()
    dt_util.set_default_time_zone(ZoneInfo("Asia/Kathmandu"))
    try:
        start = utc(2026, 11, 2, 0, 15)
        bucket = utc(2026, 11, 2)
        hours = {bucket: HourTotals(1800.0, 1800.0, 1800.0, 1800.0)}
        result = priors_from_hours(hours, start, utc(2026, 11, 2, 3))
        local = bucket.astimezone(ZoneInfo("Asia/Kathmandu"))
        day = local.weekday()
        # 05:45-06:00 local lies before the window: no time, no week.
        assert result.data_points.get((day, 5), 0) == 0
        assert result.data_points[(day, 6)] == 1
        # Fully occupied: at the slots' upper clamp.
        assert result.time_priors[(day, 6)] > 0.5
    finally:
        dt_util.set_default_time_zone(previous)


# --- The prior's slots ---


def test_a_fully_occupied_area_clamps_to_the_maximum() -> None:
    start = utc(2026, 11, 2)
    hours = {
        start + timedelta(hours=h): HourTotals(3600.0, 3600.0, 1800.0, 1800.0)
        for h in range(30)
    }
    result = priors_from_hours(hours, start, start + timedelta(hours=31))
    assert result.global_prior == MAX_PRIOR


def test_quarter_hour_zones_share_each_half_hour_between_two_slots() -> None:
    """Nepal (+5:45): each UTC half-hour is half in one local hour, half in the next.

    UTC 00:00-00:30 is 05:45-06:15 local: 15 minutes in hour 5, 15 in 6.
    """
    previous = dt_util.get_default_time_zone()
    dt_util.set_default_time_zone(ZoneInfo("Asia/Kathmandu"))
    try:
        start = utc(2026, 11, 2)
        # Occupied only in the first half of UTC 00:00 on each of 30 days.
        hours = {
            start + timedelta(days=d, hours=h): (
                HourTotals(1800.0, 3600.0, 1800.0, 1800.0)
                if h == 0
                else HourTotals(0.0, 3600.0, 0.0, 1800.0)
            )
            for d in range(2)
            for h in range(24)
        }
        result = priors_from_hours(hours, start, start + timedelta(days=2))
        # The second day: local 05:00 and 06:00 are both fully observed
        # (the first day's 05:00 starts at 05:45, when the window opens).
        tuesday = (start + timedelta(days=1)).astimezone(ZoneInfo("Asia/Kathmandu"))
        day = tuesday.weekday()
        # 900 s occupied of 3600 s observed in each of local 05:00 and 06:00.
        assert result.time_priors[(day, 5)] == pytest.approx(0.25)
        assert result.time_priors[(day, 6)] == pytest.approx(0.25)
    finally:
        dt_util.set_default_time_zone(previous)


# --- Following an entity id change ---


async def test_a_renamed_sensor_keeps_what_it_learned(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """HA regenerated the id: AOD follows, config included (#721)."""
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    old = _a_learnable_binary_sensor(area)
    new = f"{old}_renamed"
    entity = area.entities.get_entity(old)
    entity.prob_given_true = 0.71
    coordinator.set_correlations(area_name, {old: 0.71})

    with (
        patch.object(
            coordinator.sensor_statistics, "async_rename_entity", AsyncMock()
        ) as moved,
        patch.object(coordinator.source_entities, "rewrite_config") as rewrite,
        patch.object(coordinator, "async_save_stores", AsyncMock()),
    ):
        await coordinator.source_entities.async_rename(old, new)

    assert new in area.entities.entities
    assert old not in area.entities.entities
    assert area.entities.get_entity(new).prob_given_true == pytest.approx(0.71)
    assert area.entities.get_entity(new).entity_id == new
    assert coordinator.get_cached_correlations(area_name) == {new: 0.71}
    moved.assert_awaited_once_with(area_name, area.statistics_key, old, new)
    rewrite.assert_called_once_with(old, new)


async def test_a_renamed_sensor_keeps_its_learned_weight(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """And the room its scores (#1083); so do ignored warnings and holds (#1086)."""
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    old = _a_learnable_binary_sensor(area)
    new = f"{old}_renamed"
    state = FusionState(
        weights={old: 0.42},
        entity_samples={old: 900},
        signatures={old: entity_signature(area.entities.get_entity(old))},
        score_days={"2026-12-01": {}},
    )
    coordinator.fusion._learners[area_name] = FusionLearner(state)
    tick = FusionTick(dt_util.utcnow(), 0.0, {old: 1.0})
    hold = DoorHold(DoorHoldState(motion_active=[old]))
    coordinator.door_holds.holds[area_name] = hold
    issue = f"sensor_health_{old}_unavailable"
    coordinator.sensor_health_repairs._ignored_issue_ids.add(issue)
    area.health_monitor._unavailable_since[old] = tick.timestamp
    coordinator.fusion._ticks[area_name] = deque([tick])

    with (
        patch.object(coordinator.sensor_statistics, "async_rename_entity", AsyncMock()),
        patch.object(coordinator.source_entities, "rewrite_config"),
        patch.object(coordinator, "async_save_stores", AsyncMock()),
    ):
        await coordinator.source_entities.async_rename(old, new)
    _ = coordinator.fusion.apply(area_name)

    assert state.weights == {new: 0.42}
    assert state.entity_samples == {new: 900}
    assert state.score_days == {"2026-12-01": {}}
    assert tick.features == {new: 1.0}
    assert hold.state.motion_active == [new]
    assert area.health_monitor._unavailable_since == {new: tick.timestamp}
    assert coordinator.sensor_health_repairs.is_ignored(issue.replace(old, new))


async def test_learned_state_saved_under_the_old_id_is_found_for_the_new_one(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """A restart between the config and the Store saves loses nothing.

    The Store still has the old id, the config the new one: the registry
    entry, whose id survives renames, joins them up.
    """
    area_name = coordinator.get_area_names()[0]
    area = coordinator.get_area(area_name)
    old = _a_learnable_binary_sensor(area)
    domain, object_id = old.split(".", 1)
    registry = er.async_get(coordinator.hass)
    registry.async_get_or_create(
        domain, "test", f"uid-{object_id}", suggested_object_id=object_id
    )
    entity = area.entities.get_entity(old)
    entity.prob_given_true = 0.77
    coordinator.learned_state.capture(area, {})

    new = f"{old}_renamed"
    registry.async_update_entity(old, new_entity_id=new)
    assert area.entities.rename_entity(old, new)
    renamed = area.entities.get_entity(new)
    renamed.prob_given_true = 0.1

    assert coordinator.learned_state.restore(area)
    assert renamed.prob_given_true == pytest.approx(0.77)


def test_the_config_is_rewritten_with_the_new_id(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Every exact mention of the old id in the entry and subentries."""
    entry = coordinator.config_entry
    subentry = next(iter(entry.subentries.values()))
    old = next(iter(coordinator.source_entities.config_entity_ids()))
    with (
        patch.object(
            coordinator.hass.config_entries, "async_update_subentry"
        ) as update_subentry,
        patch.object(coordinator.hass.config_entries, "async_update_entry"),
    ):
        coordinator.source_entities.rewrite_config(old, "sensor.brand_new_id")

    rewritten = [
        call.kwargs["data"]
        for call in update_subentry.call_args_list
        if call.args[1] is subentry
    ]
    assert rewritten
    flat = str(rewritten[0])
    assert old not in flat.replace("sensor.brand_new_id", "")
    assert "sensor.brand_new_id" in flat


async def test_a_purge_forgets_the_other_stores_too(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Away prior, fusion and accuracy go, and aren't saved back (#1208)."""
    name = coordinator.get_area_names()[0]
    area = coordinator.get_area(name)
    sensor = _a_learnable_binary_sensor(area)
    now = dt_util.utcnow()
    coordinator.household._away_priors[name] = AwayPrior(
        AwayPriorState(away_seconds=1000.0)
    )
    coordinator.fusion._learners[name] = FusionLearner(
        FusionState(weights={sensor: 0.9}, entity_samples={sensor: 500}, samples=500)
    )
    coordinator.fusion._ticks[name] = deque(
        [FusionTick(timestamp=now, fixed_logit=0.0, features={}, truth=True)]
    )
    coordinator.accuracy.record(name, TickSample(now, 0.5, False, False))
    coordinator.accuracy.set_metrics(name, compute_accuracy_metrics([], []))
    coordinator.accuracy.add_tallies(name, {"2026-12-01": AccuracyTally()}, now)
    labeler = coordinator.ground_truth.labelers[name] = LiveLabeler()
    coordinator._stores_loaded = True
    await coordinator.async_save_stores()

    with patch.object(coordinator, "async_request_refresh", AsyncMock()):
        await async_purge_area_data(coordinator.hass, coordinator, name, area)

    assert coordinator.household.away_prior_for(name) is None
    assert coordinator.fusion.learner_for(name) is None
    assert coordinator.fusion.ticks_for(name) == []
    assert area.entities.get_entity(sensor).learned_fusion is None
    assert coordinator.accuracy.samples_for(name) == []
    assert coordinator.accuracy.metrics_for(name) is None
    assert coordinator.accuracy.days_for(name) == {}
    assert coordinator.accuracy.scored_until(name) is None
    for store in (
        coordinator.household._store,
        coordinator.fusion._store,
        coordinator.accuracy._store,
    ):
        assert area.statistics_key not in await store.async_load()
    # The labeller holds how the sensors behave, not what was learned.
    assert coordinator.ground_truth.labelers[name] is labeler


async def test_a_clock_that_was_ahead_does_not_stop_fusion_or_accuracy(
    coordinator: AreaOccupancyCoordinator,
) -> None:
    """Their persisted watermarks come back to now, as do live ones (#1208)."""
    name = coordinator.get_area_names()[0]
    area = coordinator.get_area(name)
    now = dt_util.utcnow()
    later = now + timedelta(days=30)
    with (
        patch.object(
            coordinator.fusion._store,
            "async_load",
            AsyncMock(
                return_value={name: FusionState(trained_through=later).to_dict()}
            ),
        ),
        patch.object(
            coordinator.accuracy._store,
            "async_load",
            AsyncMock(return_value={name: {"scored_until": later.isoformat()}}),
        ),
        patch.object(coordinator, "by_area_name", lambda data, _: data),
    ):
        await coordinator.fusion.async_restore({})
        await coordinator.accuracy.async_restore({})
    learner = coordinator.fusion.learner_for(name)
    assert learner.state.trained_through < later
    assert coordinator.accuracy.scored_until(name) < later

    # The clock is corrected while AOD runs.
    coordinator.fusion.record(name, area, later, truth=True, probability=0.5)
    coordinator.accuracy.record(name, TickSample(later, 0.5, False, False))
    learner.state.trained_through = later
    coordinator.accuracy.add_tallies(name, {}, later)
    coordinator.fusion.record(name, area, now, truth=True, probability=0.5)
    coordinator.accuracy.record(name, TickSample(now, 0.5, False, False))

    assert [t.timestamp for t in coordinator.fusion.ticks_for(name)] == [now]
    assert [s.timestamp for s in coordinator.accuracy.samples_for(name)] == [now]
    assert learner.state.trained_through == now
    assert coordinator.accuracy.scored_until(name) == now
