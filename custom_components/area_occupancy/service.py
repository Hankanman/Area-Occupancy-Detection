"""Service definitions for the Area Occupancy Detection integration."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import contextlib
from dataclasses import asdict
from datetime import datetime, timedelta
from functools import partial
import json
import logging
import time
from typing import TYPE_CHECKING, Any, cast

import probatio as vol

from homeassistant.components.recorder import get_instance, history
from homeassistant.core import HomeAssistant, ServiceCall, State, SupportsResponse
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.helpers import config_validation as cv
from homeassistant.util import dt as dt_util

from .activity.prompts import MAX_PROMPTS
from .activity.tags import (
    ACTIVITIES,
    MAX_ACTIVITIES,
    MAX_NOTE_LENGTH,
    TagError,
    tag_store,
)
from .config_helpers import (
    apply_purpose_based_decay_default,
    iter_area_subentries,
    validate_area_config,
)
from .const import (
    ALL_AREAS_IDENTIFIER,
    CONF_AREA_ID,
    CONF_AREAS,
    CONF_CLOSED_DOOR_HOLD,
    CONF_DECAY_ENABLED,
    CONF_DECAY_HALF_LIFE,
    CONF_MIN_PRIOR_OVERRIDE,
    CONF_PURPOSE,
    CONF_THRESHOLD,
    CONF_WASP_ENABLED,
    DEFAULT_PURPOSE,
    DEVICE_SW_VERSION,
    DOMAIN,
    ROOM_TRACKER_BACKFILL_DAYS,
    ROOM_TRACKER_BACKFILL_MAX_DAYS,
)
from .data.purpose import get_default_decay_half_life
from .floor_plan.api import GET_FLOOR_PLAN_SCHEMA, UnknownFloor, async_floor_plan
from .learning import statistics_store
from .learning.forecast import build_aggregate_time_priors, build_area_time_priors
from .learning.forecast_hours import floor_hour, hourly_forecast, next_hour
from .learning.house_context import HOUSE_STATISTICS_KEY, house_series
from .learning.prior import DEFAULT_SLOT_MINUTES, PRIOR_FACTOR
from .learning.training_export import Point, RawArea, RawSensor, build_export
from .panel.page import async_area_prompts, tagged_areas
from .time_utils import to_local
from .tracker.recorder_backfill import async_backfill_room_tracker
from .utils import get_coordinator

if TYPE_CHECKING:
    from .area.area import Area
    from .coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)

PURGE_AREA_HISTORY_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_AREA_ID): vol.All(str, vol.Length(min=1)),
    }
)

BACKFILL_ROOM_TRACKER_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_AREA_ID): vol.All(str, vol.Length(min=1)),
        vol.Optional("days", default=ROOM_TRACKER_BACKFILL_DAYS): vol.All(
            vol.Coerce(float), vol.Range(min=1, max=ROOM_TRACKER_BACKFILL_MAX_DAYS)
        ),
    }
)

EXPORT_TRAINING_DATA_SCHEMA = vol.Schema(
    {
        vol.Optional("days", default=ROOM_TRACKER_BACKFILL_DAYS): vol.All(
            vol.Coerce(float), vol.Range(min=1, max=ROOM_TRACKER_BACKFILL_MAX_DAYS)
        ),
    }
)

# Written to the Home Assistant config folder, where the household can read it.
TRAINING_EXPORT_FILE = "area_occupancy_training_export.json"

GET_TIME_PRIORS_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_AREA_ID): vol.All(str, vol.Length(min=1)),
    }
)

# The learned forecast repeats weekly, so a longer range would add nothing.
# Counted on the local calendar: a week can hold 169 hours.
GET_FORECAST_MAX_RANGE = timedelta(days=7)

GET_FORECAST_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_AREA_ID): vol.All(
            cv.ensure_list,
            [vol.All(str, vol.Length(min=1))],
            vol.Length(min=1),
        ),
        vol.Optional("start"): cv.datetime,
        vol.Optional("end"): cv.datetime,
    }
)

TAG_AREA_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_AREA_ID): vol.All(str, vol.Length(min=1)),
        vol.Required("occupied"): cv.boolean,
        vol.Optional("activities", default=list): vol.All(
            cv.ensure_list, [vol.In(list(ACTIVITIES))], vol.Length(max=MAX_ACTIVITIES)
        ),
        vol.Optional("note", default=""): vol.All(str, vol.Length(max=MAX_NOTE_LENGTH)),
        vol.Optional("start"): cv.datetime,
        vol.Optional("end"): cv.datetime,
    }
)

END_AREA_TAG_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_AREA_ID): vol.All(str, vol.Length(min=1)),
        vol.Optional("at"): cv.datetime,
    }
)

# The day's top moments to ask about, for a notification (#788).
DEFAULT_PROMPT_LIMIT = 2
GET_PROMPTS_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_AREA_ID): vol.All(str, vol.Length(min=1)),
        vol.Optional("limit", default=DEFAULT_PROMPT_LIMIT): vol.All(
            vol.Coerce(int), vol.Range(min=1, max=MAX_PROMPTS)
        ),
    }
)

# Per-area tunables the ``set_area_option`` service may change, mapped to the
# coercion applied before validation.
#
# Deliberately narrow. Structural configuration (which entities belong to the
# area, adjacency, the area id itself) stays in the UI: adjacency has to be
# mirrored onto neighbours, and silently reshaping an area from an automation
# is not something anyone asked for. Per-type weights are excluded because
# learned sensor fusion is intended to take them over -- exposing them now
# would publish an API that plan has to walk back.
SETTABLE_AREA_OPTIONS: dict[str, Any] = {
    CONF_THRESHOLD: vol.Coerce(float),
    CONF_DECAY_ENABLED: cv.boolean,
    CONF_DECAY_HALF_LIFE: vol.All(
        cv.time_period, lambda value: int(value.total_seconds())
    ),
    CONF_MIN_PRIOR_OVERRIDE: vol.Coerce(float),
    CONF_WASP_ENABLED: cv.boolean,
    CONF_CLOSED_DOOR_HOLD: cv.boolean,
}


def _require_at_least_one_option(data: dict[str, Any]) -> dict[str, Any]:
    """Reject a ``set_area_option`` call that would change nothing."""
    if not any(option in data for option in SETTABLE_AREA_OPTIONS):
        raise vol.Invalid(
            "Specify at least one option to set: "
            + ", ".join(sorted(SETTABLE_AREA_OPTIONS))
        )
    return data


SET_AREA_OPTION_SCHEMA = vol.Schema(
    vol.All(
        {
            vol.Required(CONF_AREA_ID): vol.All(str, vol.Length(min=1)),
            **{
                vol.Optional(option): coerce
                for option, coerce in SETTABLE_AREA_OPTIONS.items()
            },
        },
        _require_at_least_one_option,
    )
)


def _collect_entity_states(hass: HomeAssistant, area: Area) -> dict[str, str]:
    """Collect current states for all entities in an area.

    Args:
        hass: Home Assistant instance
        area: The area to collect entity states for

    Returns:
        Dictionary mapping entity_id to state (or "NOT_FOUND" if unavailable)
    """
    entity_states = {}
    for entity_id in area.entities.entities:
        state = hass.states.get(entity_id)
        if state:
            entity_states[entity_id] = state.state
        else:
            entity_states[entity_id] = "NOT_FOUND"
    return entity_states


def _collect_likelihood_data(area: Area) -> dict[str, dict[str, Any]]:
    """Collect likelihood data for all entities in an area.

    Args:
        area: The area to collect likelihood data for

    Returns:
        Dictionary mapping entity_id to likelihood data dict
    """
    likelihood_data = {}
    for entity_id, entity in area.entities.entities.items():
        # Get runtime likelihood values (uses Gaussian params if available, falls back to defaults)
        prob_given_true, prob_given_false = entity.get_likelihoods()

        # Prepare active_range for JSON serialization (only for numeric sensors)
        # Binary sensors shouldn't show active_range
        active_range_val = None
        if entity.active_range and not entity.active_states:
            # Only include active_range for numeric sensors (those without active_states)
            try:
                active_range_val = []
                # Ensure active_range is iterable (tuple or list)
                # Mock objects might report having active_range but fail iteration if not configured
                range_iter = entity.active_range
                if not isinstance(range_iter, (tuple, list)) and not hasattr(
                    range_iter, "__iter__"
                ):
                    # Fallback for unconfigured mocks
                    active_range_val = None
                else:
                    for val in range_iter:
                        # JSON doesn't support infinity, use None for open bounds
                        if val == float("inf") or val == float("-inf"):
                            active_range_val.append(None)
                        else:
                            active_range_val.append(val)
            except TypeError:
                # Handle case where iteration fails (e.g. non-iterable Mock)
                active_range_val = None

        raw_data: dict[str, Any] = {
            "type": entity.type.input_type.value,
            "weight": entity.type.weight,
            "prob_given_true": prob_given_true,  # Runtime calculated value
            "prob_given_false": prob_given_false,  # Runtime calculated value
            "active_states": entity.active_states,
            "active_range": active_range_val,
            "is_active": entity.active,
        }

        # Always include analysis data and errors (even if None) for visibility
        gaussian_params = getattr(entity, "learned_gaussian_params", None)
        analysis_data = asdict(gaussian_params) if gaussian_params else None
        analysis_error = getattr(entity, "analysis_error", None)
        correlation_type = getattr(entity, "correlation_type", None)

        raw_data["analysis_data"] = analysis_data
        raw_data["analysis_error"] = analysis_error
        raw_data["correlation_type"] = correlation_type

        # Filter out keys with None values, but keep analysis_data, analysis_error, and correlation_type
        # even if None so users can see which entities have been analyzed
        filtered_data = {
            k: v
            for k, v in raw_data.items()
            if k in ("analysis_data", "analysis_error", "correlation_type")
            or v is not None
        }
        likelihood_data[entity_id] = filtered_data
    return likelihood_data


def _build_analysis_data(
    hass: HomeAssistant, area: Area, area_name: str
) -> dict[str, Any]:
    """Build analysis data dictionary for an area.

    Args:
        hass: Home Assistant instance
        area: The area to build analysis data for
        area_name: The name of the area

    Returns:
        Dictionary containing analysis data for the area
    """
    entity_states = _collect_entity_states(hass, area)
    likelihood_data = _collect_likelihood_data(area)

    # Resolve half_life: use configured value, or derive from purpose if set to auto (0)
    half_life = area.config.decay.half_life
    if half_life == 0:
        half_life = get_default_decay_half_life(area.config.purpose)

    data = {
        "area_name": area_name,
        "purpose": area.purpose.name,
        "half_life": half_life,
        "current_probability": area.probability(),
        "current_occupied": area.occupied(),
        "current_threshold": area.threshold(),
        "current_prior": area.area_prior(),
        "global_prior": area.prior.global_prior,
        "time_prior": area.prior.time_prior,
        "prior_entity_ids": area.prior.sensor_ids,
        "total_entities": len(area.entities.entities),
        "entity_states": entity_states,
        "likelihoods": likelihood_data,
    }
    # Filter out keys with None values
    return {k: v for k, v in data.items() if v is not None}


async def _run_analysis(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    """Manually trigger an update of sensor likelihoods.

    Always runs analysis for all areas.
    """
    try:
        coordinator = get_coordinator(hass)

        _LOGGER.info("Running analysis for all areas")
        analysis_start_time = time.perf_counter()
        await coordinator.run_analysis()
        analysis_time_ms = (time.perf_counter() - analysis_start_time) * 1000

        # Aggregate data from all areas
        all_areas_data = {}
        for area_name_item in coordinator.get_area_names():
            area = coordinator.get_area(area_name_item)
            if area is None:
                continue
            all_areas_data[area_name_item] = _build_analysis_data(
                hass, area, area_name_item
            )

        return {
            "areas": all_areas_data,
            "update_timestamp": dt_util.utcnow().isoformat(),
            "analysis_time_ms": analysis_time_ms,
            "device_sw_version": DEVICE_SW_VERSION,
        }
    except Exception as err:
        error_msg = f"Failed to run analysis: {err}"
        _LOGGER.error(error_msg)
        raise HomeAssistantError(error_msg) from err


async def _export_config(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    """Export the complete integration configuration as YAML.

    The areas are read from their config subentries, which is where they have
    lived since CONF_VERSION 19; an entry that still carries the legacy list
    (one that has not been migrated yet) is read from that instead. The
    export is what users paste into bug reports, so it has
    to describe the whole instance either way.
    """
    try:
        coordinator = get_coordinator(hass)
        config_entry = coordinator.config_entry

        config = dict(config_entry.data) | dict(config_entry.options)
        areas = [area for _, area in iter_area_subentries(config_entry)] or config.get(
            CONF_AREAS
        )

        if areas:
            # Reorder area dicts so area_id comes first
            config[CONF_AREAS] = [
                {
                    CONF_AREA_ID: area.get(CONF_AREA_ID),
                    **{k: v for k, v in area.items() if k != CONF_AREA_ID},
                }
                for area in areas
            ]
    except Exception as err:
        error_msg = f"Failed to export config: {err}"
        _LOGGER.error(error_msg)
        raise HomeAssistantError(error_msg) from err
    else:
        return config


def _find_area_by_area_id(
    coordinator: Any, area_id: str
) -> tuple[str | None, Area | None]:
    """Look up an area by its Home Assistant area_id.

    Args:
        coordinator: AreaOccupancyCoordinator instance
        area_id: Home Assistant area_id stored on each area's config

    Returns:
        Tuple of (area_name, area) — both None when no match is found.
    """
    for area_name, area in coordinator.areas.items():
        if area.config.area_id == area_id:
            return area_name, area
    return None, None


async def async_purge_area_data(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    area_name: str,
    area: Area,
) -> dict[str, Any]:
    """Purge the learned history and in-memory state of one configured area.

    Deletes the area's long-term statistics (prior and sensors), its saved
    learned state and its transition counts, without removing the area
    from configuration. The area's in-memory prior is cleared and a
    coordinator refresh is requested so the UI immediately reflects the
    purge. The next analysis seeds the area again from the recorder's
    history (ten days by default).

    Shared by the public ``purge_area_history`` service and the options-flow
    "Reset learning" action — both want the same effect (data wiped, area
    config preserved). Caller is responsible for the area-id → name lookup
    and any user-facing validation messaging; this helper assumes the area
    exists in the coordinator.

    Returns the same result dict the service handler exposes:
    ``{"area_id", "area_name", "entities_deleted", "shell_repersisted",
    "purged_at"}``; ``entities_deleted`` counts the sensors whose learned
    history was cleared.
    """
    del hass  # Kept for the callers; everything goes through the coordinator.
    # Reset in-memory prior state so next calculation rebuilds cleanly.
    with contextlib.suppress(AttributeError):
        area.prior.clear_cache()
        area.prior.source = "none"
    entity_ids = list(area.entities.entities)
    coordinator.prior_statistics.remove(area_name, area.statistics_key)
    coordinator.sensor_statistics.remove(area_name, area.statistics_key, entity_ids)
    coordinator.transitions.shadow.forget_area(area_name)
    # Its house-wide context counts (#690) are learned history too.
    coordinator.household.context.forget_area(area_name)
    # Its room tracker's history and fitted values too (#743).
    coordinator.room_trackers.forget(area_name)
    # The live sensors forget too, or the next save would write their
    # learned likelihoods straight back into the learned state.
    area.entities.forget_learned()
    coordinator.forget_correlations(area_name)
    coordinator.learned_state.forget(area.statistics_key)
    # Saved now, so a crash before the next periodic save can't bring the
    # purged history back. The area is saved again as it now is: unlearned.
    try:
        await coordinator.async_save_stores()
    except Exception:
        _LOGGER.warning("Saving the Stores after purge failed", exc_info=True)

    try:
        await coordinator.transitions.async_load_snapshot()
    except Exception:
        _LOGGER.warning(
            "Rebuilding the adjacency snapshot after purge raised; continuing",
            exc_info=True,
        )

    try:
        await coordinator.async_request_refresh()
    except Exception:
        _LOGGER.warning(
            "async_request_refresh() after purge raised; continuing", exc_info=True
        )

    return {
        "area_id": area.config.area_id,
        "area_name": area_name,
        "entities_deleted": len(entity_ids),
        "shell_repersisted": True,
        "purged_at": dt_util.utcnow().isoformat(),
    }


async def _purge_area_history(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    """Service handler: purge learned history for a single configured area.

    Resolves the caller-supplied ``area_id`` and delegates to
    ``async_purge_area_data``. The service-call layer owns the user-facing
    validation messaging; the helper is kept ServiceCall-free so the
    options-flow "Reset learning" action can reuse it.
    """
    coordinator = get_coordinator(hass)
    area_id = call.data[CONF_AREA_ID]

    area_name, area = _find_area_by_area_id(coordinator, area_id)
    if area_name is None or area is None:
        known = sorted(
            a.config.area_id
            for a in coordinator.areas.values()
            if isinstance(a.config.area_id, str)
        )
        raise ServiceValidationError(
            f"No configured area found for area_id '{area_id}'. "
            f"Known area_ids: {', '.join(known) if known else '(none)'}"
        )

    _LOGGER.info(
        "Purging learned history for area '%s' (area_id=%s) on user request",
        area_name,
        area_id,
    )

    return await async_purge_area_data(hass, coordinator, area_name, area)


async def _backfill_room_tracker(
    hass: HomeAssistant, call: ServiceCall
) -> dict[str, Any]:
    """Service handler: rebuild room tracker history from the recorder (#743).

    One area with ``area_id``, else every area, one after another (each
    replay and fit runs in the executor). A failure in one area is reported
    in its result and doesn't stop the rest.
    """
    coordinator = get_coordinator(hass)
    if "recorder" not in hass.config.components:
        raise ServiceValidationError("The recorder isn't loaded: no history to replay")
    days = float(call.data["days"])
    area_id = call.data.get(CONF_AREA_ID)
    if area_id is not None:
        area_name, area = _find_area_by_area_id(coordinator, area_id)
        if area_name is None or area is None:
            known = sorted(
                a.config.area_id
                for a in coordinator.areas.values()
                if isinstance(a.config.area_id, str)
            )
            raise ServiceValidationError(
                f"No configured area found for area_id '{area_id}'. "
                f"Known area_ids: {', '.join(known) if known else '(none)'}"
            )
        names = [area_name]
    else:
        names = list(coordinator.areas)

    results: dict[str, Any] = {}
    for name in names:
        _LOGGER.info("Backfilling the room tracker for '%s' from %s days", name, days)
        try:
            results[name] = await async_backfill_room_tracker(coordinator, name, days)
        except Exception as err:
            _LOGGER.warning("Room tracker backfill failed for %s", name, exc_info=True)
            results[name] = {"backfilled": False, "reason": f"failed: {err}"}
    # Once the integration has stopped, a refresh would update after the
    # final save (#881).
    if not coordinator.stop_requested:
        with contextlib.suppress(Exception):
            await coordinator.async_request_refresh()
    return {"days": days, "areas": results}


def _on_off(state: str) -> bool | None:
    """A binary state as on, off or unknown."""
    return True if state == "on" else False if state == "off" else None


# States that say nothing about the sensor: an outage, not quiet time (#883).
_UNREADABLE = frozenset({"unknown", "unavailable", "", "none", "nan"})


def _state_points(rows: list[Any], parse: Callable[[str], bool | None]) -> list[Point]:
    """A recorder history list (State objects or minimal dicts) as points.

    An unreadable state is ``None`` (no observation), as on the live path,
    in the room tracker backfill and in activity learning. ``parse`` would
    call it inactive whenever the sensor has active states.
    """
    points: list[Point] = []
    for row in rows:
        if isinstance(row, State):
            when, value = row.last_changed, row.state
        elif isinstance(row, dict):
            minimal = cast(dict[str, Any], row)
            when = dt_util.parse_datetime(str(minimal.get("last_changed")))
            value = minimal.get("state")
        else:
            continue
        if when is None:
            continue
        text = str(value)
        reading = None if text.strip().lower() in _UNREADABLE else parse(text)
        points.append((dt_util.as_local(when), reading))
    return points


async def _export_training_data(
    hass: HomeAssistant, call: ServiceCall
) -> dict[str, Any]:
    """Service handler: write an anonymised training export (#690).

    Reads the recorder's history for every area's sensors and occupancy
    label, strips every name and date (see ``learning/training_export.py``) and
    writes one JSON file to the config folder for the household to check and
    attach to an issue. Nothing is sent anywhere.
    """
    coordinator = get_coordinator(hass)
    if "recorder" not in hass.config.components:
        raise ServiceValidationError("The recorder isn't loaded: no history to export")
    days = float(call.data["days"])
    end = dt_util.utcnow()
    start = end - timedelta(days=days)

    ids = sorted(
        {
            entity_id
            for a in coordinator.areas.values()
            for entity_id in a.entities.entities
        }
        | {
            a.occupancy_entity_id
            for a in coordinator.areas.values()
            if a.occupancy_entity_id
        }
    )
    rows = await get_instance(hass).async_add_executor_job(
        partial(
            history.get_significant_states,
            hass,
            start,
            end,
            ids,
            include_start_time_state=True,
            significant_changes_only=False,
            minimal_response=True,
            no_attributes=True,
        )
    )

    # The hourly series the recorder keeps in long-term statistics (#690).
    hour_floor = start.replace(minute=0, second=0, microsecond=0)
    house_hours = await statistics_store.async_read_series(
        hass, house_series(HOUSE_STATISTICS_KEY), hour_floor
    )
    raw_areas: list[RawArea] = []
    for name, area in coordinator.areas.items():
        area_hours = await statistics_store.async_read_hours(
            hass, area.statistics_key, hour_floor
        )
        sensors = [
            RawSensor(
                entity.type.input_type.value,
                _state_points(rows.get(entity_id, []), entity.evidence_for),
            )
            for entity_id, entity in area.entities.entities.items()
        ]
        occupied = _state_points(
            rows.get(area.occupancy_entity_id or "", []),
            _on_off,
        )
        counts = coordinator.household.context.counts_for(name)
        raw_areas.append(
            RawArea(
                purpose=str(area.config.purpose),
                threshold=area.threshold(),
                half_life=area.config.decay.half_life,
                sensors=sensors,
                occupied=occupied,
                accuracy=coordinator.accuracy.days_for(name),
                context=counts.cells if counts is not None else {},
                hours={
                    hour: (totals.occupied, totals.observed)
                    for hour, totals in area_hours.items()
                },
            )
        )

    document = build_export(
        raw_areas,
        dt_util.as_local(start),
        dt_util.as_local(end),
        {dt_util.as_local(hour): values for hour, values in house_hours.items()},
    )
    path = hass.config.path(TRAINING_EXPORT_FILE)
    text = json.dumps(document, indent=1)

    def _write() -> None:
        with open(path, "w", encoding="utf-8") as handle:  # noqa: PTH123
            _ = handle.write(text)

    await hass.async_add_executor_job(_write)
    return {
        "file": TRAINING_EXPORT_FILE,
        "areas": len(document["areas"]),
        "days": days,
        "bytes": len(text.encode()),
    }


async def _get_time_priors(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    """Return the learned weekly occupancy-prior forecast per area.

    The response includes every configured area plus the aggregate zones AOD
    derives from them — the "All Areas" device and one per HA floor — whose
    per-slot forecast is the clamped average of their member areas (mirroring
    ``AllAreas.area_prior()``). Aggregates are handy for air-based devices that
    condition a whole floor/home at once. With an ``area_id`` only the matching
    zone (real or aggregate) is returned, raising ``ServiceValidationError``
    when it is unknown. Time-prior caches are warmed off the event loop.
    """
    coordinator = get_coordinator(hass)
    area_id = call.data.get(CONF_AREA_ID)

    def _build_areas_data() -> dict[str, Any]:
        """Warm the caches and build every zone's forecast in one executor job.

        Cache load and forecast build must share the executor trip: the
        analysis pipeline can invalidate an area's time-prior cache between
        a separate warm-up and a later event-loop build, and the builders
        would then reload the cache on the event loop.
        """
        data: dict[str, Any] = {}
        for area_name, area in coordinator.areas.items():
            data[area_name] = build_area_time_priors(area, DEFAULT_SLOT_MINUTES)

        # Aggregate zones: "All Areas" + one per floor, from the union of
        # their rooms' history (#557). These reuse the per-area caches warmed just above.
        all_areas_zone = coordinator.get_all_areas()
        all_areas = build_aggregate_time_priors(
            all_areas_zone.areas(),
            DEFAULT_SLOT_MINUTES,
            ALL_AREAS_IDENTIFIER,
            "All Areas",
            prior_factor=PRIOR_FACTOR,
            empirical=all_areas_zone.empirical,
        )
        if all_areas is not None:
            data["All Areas"] = all_areas
        for floor_id, floor_agg in coordinator.get_floor_aggregators().items():
            floor_data = build_aggregate_time_priors(
                floor_agg.areas(),
                DEFAULT_SLOT_MINUTES,
                f"floor_{floor_id}",
                floor_agg.floor_name,
                prior_factor=PRIOR_FACTOR,
                empirical=floor_agg.empirical,
            )
            if floor_data is not None:
                data[floor_agg.floor_name] = floor_data
        return data

    areas_data = await hass.async_add_executor_job(_build_areas_data)

    if area_id is not None:
        filtered = {
            name: data
            for name, data in areas_data.items()
            if data.get("area_id") == area_id
        }
        if not filtered:
            known = sorted(
                str(data["area_id"])
                for data in areas_data.values()
                if isinstance(data.get("area_id"), str)
            )
            raise ServiceValidationError(
                f"No area found for area_id '{area_id}'. "
                f"Known area_ids: {', '.join(known) if known else '(none)'}"
            )
        areas_data = filtered

    return {
        "slot_minutes": DEFAULT_SLOT_MINUTES,
        "generated_at": dt_util.utcnow().isoformat(),
        "areas": areas_data,
    }


_FORECAST_OUT_OF_RANGE = "start or end is out of range"


def _forecast_range(
    given_start: datetime | None, given_end: datetime | None
) -> tuple[datetime, datetime]:
    """Return the UTC range a get_forecast call asks for.

    Raises:
        ServiceValidationError: If it is empty or longer than seven days.
        OverflowError: If it reaches past what a datetime can hold.
    """
    start = dt_util.as_utc(given_start) if given_start else next_hour()
    if given_end is None:
        # 24 entries, however far into its first hour the start is.
        return start, floor_hour(start) + timedelta(hours=24)
    end = dt_util.as_utc(given_end)
    if end <= start:
        raise ServiceValidationError("end must be later than start")
    # Wall-clock arithmetic on the local time: the same time a week on.
    if end > dt_util.as_utc(to_local(start) + GET_FORECAST_MAX_RANGE):
        raise ServiceValidationError(
            f"The range may be at most {GET_FORECAST_MAX_RANGE.days} days"
        )
    return start, end


async def _get_forecast(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    """Return the learned forecast of some areas, hour by hour (#695).

    The same numbers as the forecast sensor, and as ``slots_baseline`` of
    ``get_time_priors``. A time given without an offset is local time.
    """
    coordinator = get_coordinator(hass)
    try:
        start, end = _forecast_range(call.data.get("start"), call.data.get("end"))
    except OverflowError as err:
        raise ServiceValidationError(_FORECAST_OUT_OF_RANGE) from err

    areas: dict[str, dict[str, Any]] = {}
    for area_id in call.data[CONF_AREA_ID]:
        area_name, area = _find_area_by_area_id(coordinator, area_id)
        if area is None:
            known = sorted(
                area.config.area_id
                for area in coordinator.areas.values()
                if area.config.area_id
            )
            raise ServiceValidationError(
                f"No area found for area_id '{area_id}'. "
                f"Known area_ids: {', '.join(known) if known else '(none)'}"
            )
        try:
            forecast = hourly_forecast(area.prior, start, end)
        except OverflowError as err:
            raise ServiceValidationError(_FORECAST_OUT_OF_RANGE) from err
        areas[area_id] = {"name": area_name, "forecast": forecast}
    return {"slot_minutes": DEFAULT_SLOT_MINUTES, "areas": areas}


async def _get_floor_plan(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    """Return the floor plan document (#939).

    The caller's user decides whether the home's location may be given; an
    automation has none.
    """
    user_id = call.context.user_id
    try:
        return await async_floor_plan(
            hass,
            floor_id=call.data.get("floor_id"),
            include_geo=call.data["include_geo"],
            user=await hass.auth.async_get_user(user_id) if user_id else None,
        )
    except UnknownFloor as err:
        raise ServiceValidationError(str(err)) from err


async def _set_area_option(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    """Service handler: change one area's tunables from an automation.

    This is the single automatable write path into an area's configuration,
    and it goes through exactly the same steps the config flow does on save:
    merge the requested changes over the stored data, normalise the decay
    half-life against the area's purpose, validate, then persist. Sharing
    those steps is the point -- a writer that skipped the normalisation is
    how the half-life kept reverting to a purpose default in the past.
    """
    coordinator = get_coordinator(hass)
    area_id = call.data[CONF_AREA_ID]

    area_name, area = _find_area_by_area_id(coordinator, area_id)
    if area_name is None or area is None:
        known = sorted(
            a.config.area_id
            for a in coordinator.areas.values()
            if isinstance(a.config.area_id, str)
        )
        raise ServiceValidationError(
            f"No configured area found for area_id '{area_id}'. "
            f"Known area_ids: {', '.join(known) if known else '(none)'}"
        )

    requested = {
        option: call.data[option]
        for option in SETTABLE_AREA_OPTIONS
        if option in call.data
    }
    # Wasp in Box 2.0 (#705): wasp_enabled is the closed-door hold's switch
    # under its old name, kept so automations using it keep working.
    if CONF_WASP_ENABLED in requested:
        wasp = requested.pop(CONF_WASP_ENABLED)
        requested.setdefault(CONF_CLOSED_DOOR_HOLD, wasp)

    subentry_id = area.config.subentry_id
    subentry = (
        coordinator.config_entry.subentries.get(subentry_id) if subentry_id else None
    )
    if subentry is None:
        raise ServiceValidationError(
            f"Area '{area_name}' has no config subentry to update"
        )

    # Stored area data is flat (the config flow flattens its form sections
    # before saving), so the requested changes merge straight over it.
    candidate = {**dict(subentry.data), **requested}
    apply_purpose_based_decay_default(
        candidate, candidate.get(CONF_PURPOSE, DEFAULT_PURPOSE)
    )

    if errors := validate_area_config(candidate):
        raise ServiceValidationError(
            f"Invalid configuration for area '{area_name}': "
            + ", ".join(f"{field}={reason}" for field, reason in sorted(errors.items()))
        )

    # Persist only the keys this call touched, plus the normalised half-life
    # when it was one of them, so nothing else in the area is rewritten.
    changes = {option: candidate[option] for option in requested}

    _LOGGER.info(
        "Setting %s on area '%s' (area_id=%s) via service call",
        ", ".join(f"{key}={value}" for key, value in sorted(changes.items())),
        area_name,
        area_id,
    )
    await area.config.update_config(changes)

    return {
        "area_id": area_id,
        "area_name": area_name,
        "updated": changes,
    }


def _tag_area_id(hass: HomeAssistant, area_id: str) -> str:
    """The area id if it names an AOD area; otherwise a validation error."""
    _, area = _find_area_by_area_id(get_coordinator(hass), area_id)
    if area is None:
        raise ServiceValidationError(
            f"No configured area found for area_id '{area_id}'"
        )
    return area_id


async def _tag_area(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    """Tag a period in an area (#773): reference data, never the live state.

    With no start the tag starts now; with no end it stays open until
    ``end_area_tag`` or the area's next tag.
    """
    area_id = _tag_area_id(hass, call.data[CONF_AREA_ID])
    try:
        tag = await tag_store(hass).async_save(
            area_id,
            start=call.data.get("start") or dt_util.utcnow(),
            end=call.data.get("end"),
            occupied=call.data["occupied"],
            activities=call.data["activities"],
            note=call.data["note"],
        )
    except TagError as err:
        raise ServiceValidationError(str(err)) from err
    return tag.as_dict()


async def _end_area_tag(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    """End the area's open tag, now or at ``at``."""
    area_id = _tag_area_id(hass, call.data[CONF_AREA_ID])
    try:
        tag = await tag_store(hass).async_end(area_id, call.data.get("at"))
    except TagError as err:
        raise ServiceValidationError(str(err)) from err
    return {"ended": tag.as_dict() if tag is not None else None}


def _prompt_message(area_name: str, prompt: dict[str, Any]) -> str:
    """A prompt in one line, for a notification: "Kitchen, 18:10–18:40: was it cooking?"."""

    def clock(iso: str) -> str:
        when = dt_util.parse_datetime(iso) or dt_util.utcnow()
        return dt_util.as_local(when).strftime("%H:%M")

    when = f"{area_name}, {clock(prompt['start'])}–{clock(prompt['end'])}"
    if not prompt["occupied"]:
        return f"{when}: was it really empty?"
    if not prompt["activities"]:
        return f"{when}: someone was there; what were they doing?"
    names = " and ".join(a.replace("_", " ") for a in prompt["activities"])
    confidence = prompt.get("confidence")
    sure = (
        f" (AOD was {round(confidence * 100)}% sure)" if confidence is not None else ""
    )
    return f"{when}: was it {names}?{sure}"


async def _get_prompts(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    """The moments from the last day most worth checking, across areas (#788).

    For a notification: each comes with a one-line ``message``. Answering is
    on the Occupancy page's Area tab, where they are listed.
    """
    areas = tagged_areas(hass)
    if requested := call.data.get(CONF_AREA_ID):
        area_id = _tag_area_id(hass, requested)  # a validation error if not AOD's
        areas = [a for a in areas if a.config.area_id == area_id]
    found = await asyncio.gather(*(async_area_prompts(hass, a) for a in areas))
    prompts = [
        {
            "area_id": area.config.area_id,
            "area_name": area.area_name,
            **prompt,
            "message": _prompt_message(area.area_name, prompt),
        }
        for area, area_prompts in zip(areas, found, strict=True)
        for prompt in area_prompts
    ]

    def length(prompt: dict[str, Any]) -> float:
        start = dt_util.parse_datetime(prompt["start"])
        end = dt_util.parse_datetime(prompt["end"])
        return (end - start).total_seconds() if start and end else 0.0

    # Best first across areas; ties to the longer, then the newer.
    prompts.sort(key=lambda p: (p["worth"], length(p), p["start"]), reverse=True)
    return {"prompts": prompts[: call.data["limit"]]}


async def async_setup_services(hass: HomeAssistant) -> None:
    """Register custom services for area occupancy."""

    # Create async wrapper function to properly handle the service call
    async def handle_run_analysis(call: ServiceCall) -> dict[str, Any]:
        return await _run_analysis(hass, call)

    async def handle_export_config(call: ServiceCall) -> dict[str, Any]:
        return await _export_config(hass, call)

    async def handle_purge_area_history(call: ServiceCall) -> dict[str, Any]:
        return await _purge_area_history(hass, call)

    async def handle_backfill_room_tracker(call: ServiceCall) -> dict[str, Any]:
        return await _backfill_room_tracker(hass, call)

    async def handle_export_training_data(call: ServiceCall) -> dict[str, Any]:
        return await _export_training_data(hass, call)

    async def handle_get_time_priors(call: ServiceCall) -> dict[str, Any]:
        return await _get_time_priors(hass, call)

    async def handle_get_forecast(call: ServiceCall) -> dict[str, Any]:
        return await _get_forecast(hass, call)

    async def handle_get_floor_plan(call: ServiceCall) -> dict[str, Any]:
        return await _get_floor_plan(hass, call)

    async def handle_set_area_option(call: ServiceCall) -> dict[str, Any]:
        return await _set_area_option(hass, call)

    async def handle_tag_area(call: ServiceCall) -> dict[str, Any]:
        return await _tag_area(hass, call)

    async def handle_end_area_tag(call: ServiceCall) -> dict[str, Any]:
        return await _end_area_tag(hass, call)

    async def handle_get_prompts(call: ServiceCall) -> dict[str, Any]:
        return await _get_prompts(hass, call)

    # Register service with async wrapper function
    hass.services.async_register(
        DOMAIN,
        "run_analysis",
        handle_run_analysis,
        schema=None,
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(
        DOMAIN,
        "export_config",
        handle_export_config,
        schema=None,
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(
        DOMAIN,
        "purge_area_history",
        handle_purge_area_history,
        schema=PURGE_AREA_HISTORY_SCHEMA,
        supports_response=SupportsResponse.OPTIONAL,
    )

    hass.services.async_register(
        DOMAIN,
        "backfill_room_tracker",
        handle_backfill_room_tracker,
        schema=BACKFILL_ROOM_TRACKER_SCHEMA,
        supports_response=SupportsResponse.OPTIONAL,
    )

    hass.services.async_register(  # pyright: ignore[reportUnknownMemberType]
        DOMAIN,
        "export_training_data",
        handle_export_training_data,
        schema=EXPORT_TRAINING_DATA_SCHEMA,
        supports_response=SupportsResponse.OPTIONAL,
    )

    hass.services.async_register(
        DOMAIN,
        "get_time_priors",
        handle_get_time_priors,
        schema=GET_TIME_PRIORS_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(  # pyright: ignore[reportUnknownMemberType]
        DOMAIN,
        "get_forecast",
        handle_get_forecast,
        schema=GET_FORECAST_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(
        DOMAIN,
        "get_floor_plan",
        handle_get_floor_plan,
        schema=GET_FLOOR_PLAN_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )

    hass.services.async_register(  # pyright: ignore[reportUnknownMemberType]
        DOMAIN,
        "set_area_option",
        handle_set_area_option,
        schema=SET_AREA_OPTION_SCHEMA,
        supports_response=SupportsResponse.OPTIONAL,
    )

    hass.services.async_register(  # pyright: ignore[reportUnknownMemberType]
        DOMAIN,
        "tag_area",
        handle_tag_area,
        schema=TAG_AREA_SCHEMA,
        supports_response=SupportsResponse.OPTIONAL,
    )

    hass.services.async_register(  # pyright: ignore[reportUnknownMemberType]
        DOMAIN,
        "end_area_tag",
        handle_end_area_tag,
        schema=END_AREA_TAG_SCHEMA,
        supports_response=SupportsResponse.OPTIONAL,
    )

    hass.services.async_register(  # pyright: ignore[reportUnknownMemberType]
        DOMAIN,
        "get_prompts",
        handle_get_prompts,
        schema=GET_PROMPTS_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )


def async_unload_services(hass: HomeAssistant) -> None:
    """Remove the domain services.

    Called when the last config entry unloads; otherwise the handlers
    linger and raise once the coordinator is gone.
    """
    for service in (
        "run_analysis",
        "export_config",
        "purge_area_history",
        "backfill_room_tracker",
        "export_training_data",
        "get_time_priors",
        "get_forecast",
        "get_floor_plan",
        "set_area_option",
        "tag_area",
        "end_area_tag",
        "get_prompts",
    ):
        hass.services.async_remove(DOMAIN, service)
