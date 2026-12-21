"""The Occupancy page: a sidebar panel for what AOD knows (#712).

Registers a custom panel ("Occupancy" in the sidebar) and the websocket
commands the page reads. The page is plain ES modules in
``frontend/panel/`` (no build step), reusing Home Assistant's own elements
and theme variables. The page also reads AOD's entities live through ``hass``;
the commands carry what entities don't.

The panel exists while at least one config entry is loaded: it is added
with the first and removed with the last. The modules are served by a view,
which Home Assistant can't unregister, so that part is done once per start.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timedelta
from functools import partial
import json
import logging
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Final, cast, override

from aiohttp import web
import probatio as vol

from homeassistant.components import frontend, panel_custom, websocket_api
from homeassistant.components.recorder import get_instance, history

# Home Assistant types these two with probatio's ``All`` left generic, which
# the checker reads as partly unknown. That gap is upstream, so it is named
# once here rather than at every use.
from homeassistant.components.websocket_api import (
    async_register_command,  # pyright: ignore[reportUnknownVariableType]
    websocket_command,  # pyright: ignore[reportUnknownVariableType]
)
from homeassistant.core import HomeAssistant, State, callback
from homeassistant.helpers import (
    area_registry as ar,
    config_validation as cv,
    device_registry as dr,
    entity_registry as er,
    floor_registry as fr,
)
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.http import HomeAssistantView
from homeassistant.helpers.storage import STORAGE_DIR, Store
from homeassistant.helpers.typing import VolDictType
from homeassistant.loader import async_get_integration
from homeassistant.util import dt as dt_util

from .config_helpers import (
    DECAY_HALF_LIFE_MAX,
    DECAY_HALF_LIFE_MIN,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
)
from .const import (
    ACCURACY_SUMMARY_DAYS,
    ALL_AREAS_IDENTIFIER,
    CONF_CLOSED_DOOR_HOLD,
    CONF_DECAY_ENABLED,
    CONF_DECAY_HALF_LIFE,
    CONF_MIN_PRIOR_OVERRIDE,
    CONF_PURPOSE,
    CONF_THRESHOLD,
    CONF_WASP_ENABLED,
    DEFAULT_DECAY_ENABLED,
    DEFAULT_DECAY_HALF_LIFE,
    DEFAULT_MIN_PRIOR_OVERRIDE,
    DEFAULT_PURPOSE,
    DEFAULT_THRESHOLD,
    DOMAIN,
    FLOOR_PLAN_STORE_KEY,
    FLOOR_PLAN_STORE_VERSION,
    FRONTEND_DIR,
    FRONTEND_URL_BASE,
    SIGNAL_LOADED,
)
from .data.activity import ActivityId
from .data.entity_type import AnalysisStatus
from .data.floor_plan import (
    MAX_ROOM_POINTS,
    PlanContext,
    apply_rects,
    clean_building,
    clean_outline,
    for_page,
    migrate_v1,
    rects_of,
    set_outline,
)
from .data.forecast import build_area_time_priors
from .data.house_context import NEIGHBOUR_BIN_LABELS, parse_cell
from .data.metrics import (
    ACCURACY_MIN_CLASS_SECONDS,
    accuracy_summary,
    metrics_from_tally,
    pool_days,
    threshold_cost,
)
from .data.neonplan import NEONPLAN_STORE_KEY, NeonPlanRead, parse_neonplan
from .data.plan_links import (
    DISMISSED_KEY,
    SUGGESTION_KEY,
    DismissedFull,
    dismissed,
    neighbour_suggestions,
    with_dismissed,
)
from .data.plan_openings import (
    MAX_OPENING,
    OPENING_STYLES,
    OPENING_TYPES,
    remove_opening,
    set_opening,
)
from .data.prior import DEFAULT_SLOT_MINUTES
from .data.prompts import MAX_PROMPTS, pick_prompts
from .data.purpose import get_default_decay_half_life
from .data.room_tracker import ENGAGE_DAYS, STEP_SECONDS, STUCK_SHARE
from .data.suggestions import MAX_SUGGEST_WINDOW, suggest_tags
from .data.tags import (
    ACTIVITIES,
    MAX_ACTIVITIES,
    MAX_NOTE_LENGTH,
    OVERLAP_MODES,
    OVERLAP_REFUSE,
    TAG_SOURCES,
    Tag,
    TagError,
    activities_for,
    score_tags_by_source,
    tag_store,
)
from .diagnostics import area_snapshot
from .panel_discover import ws_area_create, ws_discover
from .panel_house import ws_house, ws_house_save
from .panel_setup import ws_area_setup, ws_area_setup_save
from .utils import clamp_probability, evidence_value, logit

if TYPE_CHECKING:
    from .area import Area
    from .coordinator import AreaOccupancyCoordinator

_LOGGER = logging.getLogger(__name__)

PANEL_URL_PATH: Final = "area-occupancy"
PANEL_COMPONENT: Final = "area-occupancy-panel"
PANEL_DIR: Final = "panel"
PANEL_ENTRY: Final = "area-occupancy-panel.js"
PANEL_TITLE: Final = "Occupancy"
# Registered by frontend/area-occupancy-icons.js (#860): a house with a person
# walking in it. Home Assistant's sidebar can only draw `mdi:` icons itself.
PANEL_ICON: Final = "aod:occupancy"
_STATIC_KEY: Final = f"{DOMAIN}_panel_static"
_COMMANDS_KEY: Final = f"{DOMAIN}_panel_commands"


async def async_register_panel(hass: HomeAssistant) -> None:
    """Add the Occupancy page to the sidebar (idempotent).

    A missing module is logged and skipped: the page is a companion and
    must never stop the integration loading.
    """
    if not hass.data.get(_COMMANDS_KEY):
        for command in (
            ws_overview,
            ws_area,
            ws_home,
            ws_accuracy,
            ws_health,
            ws_floor_plan,
            ws_floor_plan_save,
            ws_floor_plan_save_outline,
            ws_floor_plan_save_opening,
            ws_floor_plan_delete_opening,
            ws_floor_plan_dismiss,
            ws_tags,
            ws_prompts,
            ws_prompts_summary,
            ws_tags_save,
            ws_tags_delete,
            ws_area_setup,
            ws_area_setup_save,
            ws_house,
            ws_house_save,
            ws_discover,
            ws_area_create,
        ):
            async_register_command(hass, command)
        hass.data[_COMMANDS_KEY] = True

    if _panel_registered(hass):
        return

    panel_dir = Path(__file__).parent / FRONTEND_DIR / PANEL_DIR
    if not await hass.async_add_executor_job((panel_dir / PANEL_ENTRY).is_file):
        _LOGGER.warning(
            "Occupancy page not found in %s; the sidebar page is unavailable",
            panel_dir,
        )
        return
    base = f"{FRONTEND_URL_BASE}/{PANEL_DIR}"
    if not hass.data.get(_STATIC_KEY):
        # Every module in the directory: the entry module imports its siblings.
        hass.http.register_view(PanelFilesView(hass, base, panel_dir))
        hass.data[_STATIC_KEY] = True

    integration = await async_get_integration(hass, DOMAIN)
    await panel_custom.async_register_panel(
        hass,
        frontend_url_path=PANEL_URL_PATH,
        webcomponent_name=PANEL_COMPONENT,
        sidebar_title=PANEL_TITLE,
        sidebar_icon=PANEL_ICON,
        # The version is a folder, not a query, so the modules the entry
        # imports get new URLs too and each release loads all of its own.
        module_url=f"{base}/{integration.version}/{PANEL_ENTRY}",
        require_admin=False,
        # The app bar pads for the notch and home bar itself; HA's panel
        # host would pad again.
        handle_safe_area=True,
    )


@callback
def async_unregister_panel(hass: HomeAssistant) -> None:
    """Take the Occupancy page out of the sidebar (the last entry unloaded)."""
    if _panel_registered(hass):
        frontend.async_remove_panel(hass, PANEL_URL_PATH)


def _panel_registered(hass: HomeAssistant) -> bool:
    """Whether the Occupancy page is in the sidebar."""
    panels = hass.data.get(frontend.DATA_PANELS)
    return panels is not None and PANEL_URL_PATH in panels


# A module of the page: a plain file name, nothing that could leave the folder.
_PANEL_MODULE = re.compile(r"[a-z0-9][a-z0-9-]*\.js")


class PanelFilesView(HomeAssistantView):
    """The page's modules, under a folder named for the release.

    A tab left open across an upgrade keeps every module it has imported, by
    URL. With the version in the path, the new entry module's relative imports
    resolve to new URLs, so it is never paired with an old sibling (#845).
    The folder name is only a cache key; the files are the installed ones, so
    ``no-cache`` still makes the browser ask: an unchanged file is a 304.
    """

    requires_auth: bool = False  # like any frontend file: the data needs a login
    name: str | None = f"{DOMAIN}:panel_files"

    def __init__(self, hass: HomeAssistant, base: str, folder: Path) -> None:
        """Serve ``folder``'s modules under ``base``."""
        self.url: str = f"{base}/{{version}}/{{filename}}"
        self._hass: HomeAssistant = hass
        self._folder: Path = folder

    async def get(
        self, _request: web.Request, version: str, filename: str
    ) -> web.StreamResponse:
        """One module, or 404."""
        del version  # only there to give each release its own URLs
        path = self._folder / filename
        if not _PANEL_MODULE.fullmatch(filename) or not (
            await self._hass.async_add_executor_job(path.is_file)
        ):
            raise web.HTTPNotFound
        return web.FileResponse(
            path,
            headers={
                "Cache-Control": "no-cache",
                "Content-Type": "text/javascript; charset=utf-8",
            },
        )


# --- Data for the page ---


def area_overview(hass: HomeAssistant, area: Area) -> dict[str, Any]:
    """One area as the overview shows it: where it stands and why."""
    drivers: list[dict[str, Any]] = []
    for entity_id, entity in area.entities.entities.items():
        factor = evidence_value(entity)
        if factor <= 0:
            continue
        state = hass.states.get(entity_id)
        drivers.append(
            {
                "entity_id": entity_id,
                "name": state.name if state is not None else entity_id,
                "input_type": entity.type.input_type.value,
                "evidence": round(factor, 3),
                "decaying": factor < 1.0,
                "weight": round(entity.weight, 3),
            }
        )
    drivers.sort(key=lambda d: (-d["evidence"], -d["weight"]))
    hold = area.coordinator.door_hold_for(area.area_name)
    tracker = _tracker_status(area)
    detected = area.detected_activity()
    return {
        # What AOD thinks is happening (#803); None while the area is clear.
        "activity": (
            None
            if detected.activity_id == ActivityId.UNOCCUPIED
            else {
                "id": detected.activity_id.value,
                "confidence": round(detected.confidence, 3),
            }
        ),
        # How the probability is made: "tracker" (#743) or "decay".
        "method": "tracker" if tracker and tracker["in_use"] else "decay",
        "tracker": tracker,
        "area_name": area.area_name,
        "area_id": area.config.area_id,
        "purpose": str(area.config.purpose),
        # As of the latest refresh, which is when the overview is sent.
        "probability": round(area.tick_probability(), 4),
        "threshold": round(area.threshold(), 4),
        "occupied": area.tick_occupied(),
        "prior": round(area.area_prior(), 4),
        "decay": round(area.decay(), 4),
        "held": bool(hold is not None and hold.held),
        "occupancy_entity_id": area.occupancy_entity_id,
        "drivers": drivers,
    }


def _tracker_status(area: Area) -> dict[str, Any] | None:
    """The area's room tracker (#743) at a glance, or None without one.

    ``holding``: in use, occupied and below the switch-on level, so kept on
    by the clear level (the band between the two).
    """
    coordinator = area.coordinator
    name = area.area_name
    tracker = coordinator.room_tracker_for(name)
    if tracker is None:
        return None
    in_use = area.room_tracker() is not None
    on = coordinator.on_threshold(name, area)
    clear = coordinator.clear_threshold(name)
    state = tracker.state
    return {
        "in_use": in_use,
        "engaged": state.engaged,
        "reason": state.reason,
        "history_days": round(state.history.observed_steps * STEP_SECONDS / 86400, 2),
        "engage_days": ENGAGE_DAYS,
        "on_threshold": round(on, 4),
        "clear_threshold": round(clear, 4),
        "holding": bool(
            in_use and area.tick_occupied() and area.tick_probability() < on
        ),
        # What it thinks the room is doing now: the floor plan's colours.
        # Only the belief: the full summary reads the state twice and runs
        # in the executor here, where configure() could swap it between.
        "belief": tracker.belief_summary(),
    }


def _tracker_detail(area: Area) -> dict[str, Any] | None:
    """Everything the area tab's room tracker card shows, or None."""
    tracker = area.coordinator.room_tracker_for(area.area_name)
    status = _tracker_status(area)
    if tracker is None or status is None:
        return None
    return {
        **tracker.summary(),
        **status,
        # The stuck-on test: the share of long silences it must let go of.
        "stuck_share": STUCK_SHARE,
        "stuck_days": tracker.state.stuck_days,
    }


def _learned_weight(entity: Any) -> float | None:
    """The weight learned fusion (#501) gives a sensor, on the config scale.

    None while its area's gate is closed or it isn't learned yet. The live
    weights carry information gain; scaling the configured weight by the
    learned-to-configured ratio puts it beside the weight the user set.
    """
    if getattr(entity, "learned_fusion", None) is None:
        return None
    configured = entity.configured_weight
    if configured <= 0:
        return None
    return round(entity.weight * entity.effective_weight / configured, 3)


def _sensor_detail(hass: HomeAssistant, entity: Any) -> dict[str, Any]:
    """One sensor as the area tab shows it: what it reads and what was learned."""
    state = hass.states.get(entity.entity_id)
    gaussian = entity.learned_gaussian_params
    factor = evidence_value(entity)
    return {
        "entity_id": entity.entity_id,
        "name": state.name if state is not None else entity.entity_id,
        "input_type": entity.type.input_type.value,
        "weight": round(entity.weight, 3),
        "learned_weight": _learned_weight(entity),
        "evidence": round(factor, 3),
        "active": factor >= 1.0,
        "decaying": 0.0 < factor < 1.0,
        "available": bool(entity.available),
        "prob_given_true": round(entity.prob_given_true, 4),
        "prob_given_false": round(entity.prob_given_false, 4),
        "analysis_error": entity.analysis_error,
        "likelihood_source": getattr(entity, "likelihood_source", None),
        # What counts as active, so the timeline can shade a sensor's
        # history the way AOD reads it (one of the two is set).
        "active_states": list(entity.type.active_states or []) or None,
        "active_range": (
            list(entity.type.active_range)
            if entity.type.active_range is not None
            else None
        ),
        "gaussian": (
            {
                "mean_occupied": round(gaussian.mean_occupied, 3),
                "std_occupied": round(gaussian.std_occupied, 3),
                "mean_unoccupied": round(gaussian.mean_unoccupied, 3),
                "std_unoccupied": round(gaussian.std_unoccupied, 3),
            }
            if gaussian is not None
            else None
        ),
    }


def _probability_entity_id(hass: HomeAssistant, area: Area) -> str | None:
    """The area's occupancy probability sensor, found beside its binary sensor.

    Both live on the area's device; the probability sensor is the one with
    the ``occupancy_probability`` translation key.
    """
    if area.occupancy_entity_id is None:
        return None
    occupancy = er.async_get(hass).async_get(area.occupancy_entity_id)
    if occupancy is None or occupancy.device_id is None:
        return None
    return _device_entity(hass, occupancy.device_id, "sensor", "occupancy_probability")


def _device_entity(
    hass: HomeAssistant, device_id: str, domain: str, translation_key: str
) -> str | None:
    """The entity of ours on a device with this domain and translation key."""
    registry = er.async_get(hass)
    return next(
        (
            entry.entity_id
            for entry in er.async_entries_for_device(registry, device_id)
            if entry.domain == domain
            and entry.platform == DOMAIN
            and entry.translation_key == translation_key
        ),
        None,
    )


def home(hass: HomeAssistant, coordinator: AreaOccupancyCoordinator) -> dict[str, Any]:
    """The whole home for the overview's timeline: its entities and its areas'.

    The home's probability is the highest of its areas' and it is occupied
    when any area is (the "All Areas" device), so it has no threshold of
    its own. Areas left out of All Areas are left out here too.
    """
    all_areas = coordinator.get_all_areas()
    device = dr.async_get(hass).async_get_device_by_identifier(
        (DOMAIN, ALL_AREAS_IDENTIFIER), coordinator.entry_id
    )
    probability = occupancy = None
    if device is not None:
        probability = _device_entity(hass, device.id, "sensor", "occupancy_probability")
        occupancy = _device_entity(hass, device.id, "binary_sensor", "occupancy_status")
    return {
        "probability_entity_id": probability,
        "occupancy_entity_id": occupancy,
        "areas": [
            {
                "area_name": area.area_name,
                "occupancy_entity_id": area.occupancy_entity_id,
                "probability_entity_id": _probability_entity_id(hass, area),
                "threshold": round(area.threshold(), 4),
            }
            for area in all_areas.areas()
        ],
    }


def area_detail(hass: HomeAssistant, area: Area) -> dict[str, Any]:
    """Everything the area tab shows for one area.

    Blocking (the weekly matrix may load the time-prior cache), so call it
    in the executor.
    """
    weekly = build_area_time_priors(area, DEFAULT_SLOT_MINUTES)
    coordinator = area.coordinator
    sensors = sorted(
        (_sensor_detail(hass, e) for e in area.entities.entities.values()),
        key=lambda s: (-s["evidence"], s["input_type"], s["name"]),
    )
    return {
        **area_overview(hass, area),
        "half_life": area.config.decay.half_life,
        "decay_enabled": area.config.decay.enabled,
        "settings": _area_settings(area),
        "weekly": {
            "slots": weekly["slots_baseline"],
            "data_points": weekly["data_points"],
            "current_slot": weekly["current_slot"],
            "slot_minutes": weekly["slot_minutes"],
        },
        "sensors": sensors,
        "adjacency": {
            # Configured by area id; shown by name where the area is loaded.
            "neighbours": [
                next(
                    (
                        name
                        for name, other in coordinator.areas.items()
                        if other.config.area_id == neighbour
                    ),
                    neighbour,
                )
                for neighbour in area.config.adjacent_areas
            ],
        },
        # House-wide context (#690): how much the rest of the house shifts
        # this area's prior right now, as a change in the odds.
        "context": _context_detail(area),
    }


def _area_settings(area: Area) -> dict[str, Any] | None:
    """What the settings sheet edits (#712), as stored, or None without it.

    Stored values rather than the running ones: they are what a save writes
    over (a half-life of 0 stays 0 here and means the purpose's).
    """
    entry = area.coordinator.config_entry
    subentry = entry.subentries.get(area.config.subentry_id or "")
    if subentry is None:
        return None
    data = subentry.data
    purpose = data.get(CONF_PURPOSE, DEFAULT_PURPOSE)
    return {
        "threshold": data.get(CONF_THRESHOLD, DEFAULT_THRESHOLD),
        "decay_enabled": data.get(CONF_DECAY_ENABLED, DEFAULT_DECAY_ENABLED),
        "decay_half_life": data.get(CONF_DECAY_HALF_LIFE, DEFAULT_DECAY_HALF_LIFE),
        "min_prior_override": data.get(
            CONF_MIN_PRIOR_OVERRIDE, DEFAULT_MIN_PRIOR_OVERRIDE
        ),
        "closed_door_hold": bool(
            data.get(CONF_CLOSED_DOOR_HOLD, data.get(CONF_WASP_ENABLED, False))
        ),
        "purpose_half_life": get_default_decay_half_life(purpose),
        "limits": {
            "threshold": [THRESHOLD_MIN, THRESHOLD_MAX],
            "half_life": [DECAY_HALF_LIFE_MIN, DECAY_HALF_LIFE_MAX],
        },
    }


def _context_detail(area: Area) -> dict[str, Any]:
    """The area's current context cell and the odds change actually applied.

    The applied change, not the raw cell shift: none while the house reads
    away (the away prior applies instead), and a raise stopped short of the
    threshold, as ``prior_in_force`` applies them.
    """
    coordinator = area.coordinator
    counts = coordinator.house_context.counts_for(area.area_name)
    cell = counts.last_cell if counts is not None else None
    parsed = parse_cell(cell) if cell else None
    odds = 1.0
    if not coordinator.household_away():
        home = clamp_probability(area.prior.value)
        applied = clamp_probability(area.area_prior())
        odds = math.exp(logit(applied) - logit(home))
    return {
        "odds": round(odds, 3),
        "home": parsed[0] if parsed else None,
        "others_occupied": parsed[1] if parsed else None,
        "neighbour_since": NEIGHBOUR_BIN_LABELS[parsed[2]] if parsed else None,
    }


def overview(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> dict[str, Any]:
    """Every area's overview, in the order they were configured."""
    return {"areas": [area_overview(hass, area) for area in coordinator.areas.values()]}


def area_accuracy(area: Area) -> dict[str, Any]:
    """An area's accuracy: the last month pooled, and each stored day.

    From the persisted daily tallies (#499, shadow), scored against the
    live ground truth. Nothing acts on these figures yet.
    """
    days = area.coordinator.accuracy_days_for(area.area_name)
    first_day = (
        dt_util.now().date() - timedelta(days=ACCURACY_SUMMARY_DAYS - 1)
    ).isoformat()
    recent, pooled = pool_days(days, first_day)
    month = metrics_from_tally(pooled, min_class_seconds=ACCURACY_MIN_CLASS_SECONDS)
    summary = accuracy_summary(month)
    # Offered only when it would have done strictly better than the current
    # threshold: ties resolve to the lowest candidate, which would otherwise
    # be offered as a "fix" that changes nothing (#824).
    suggested = summary["suggested_threshold"]
    # The current threshold's least possible cost: one inside a populated bin
    # can't be scored exactly from the bins, so it gets the benefit of the
    # doubt (#824 review). Suggestions are bin edges, so theirs is exact.
    current_cost = threshold_cost(month, area.threshold(), best_case=True)
    suggested_cost = threshold_cost(month, suggested) if suggested is not None else None
    improves = (
        suggested_cost is not None
        and current_cost is not None
        and suggested_cost < current_cost - 1e-9
    )
    return {
        "area_name": area.area_name,
        "area_id": area.config.area_id,
        "threshold": round(area.threshold(), 4),
        "summary_days": ACCURACY_SUMMARY_DAYS,
        "last_month": {
            # Days with scored time: a day stored with only fading
            # observations has a tally but nothing scored (#824 review). It
            # stays in "days" below, for the history chart.
            "days": sum(
                1
                for day in recent
                if (t := days[day]).true_on + t.true_off + t.false_on + t.false_off > 0
            ),
            "agreement": summary["agreement"],
            "false_on_rate": summary["false_on_rate"],
            "false_off_rate": summary["false_off_rate"],
            "calibration_error": summary["expected_calibration_error"],
            "suggested_threshold": suggested,
            "suggestion_improves": improves,
            "false_on_seconds": pooled.false_on,
            "false_off_seconds": pooled.false_off,
        },
        # Each day in exact seconds, unrounded: the page's label, its chart
        # segment and right_all_day all come from the same number, so any
        # error at all -- even part of a second between two close ticks --
        # shows as one.
        "days": [
            {
                "date": day,
                "false_on_seconds": tally.false_on,
                "false_off_seconds": tally.false_off,
                "scored_seconds": (
                    tally.true_on + tally.true_off + tally.false_on + tally.false_off
                ),
                "right_all_day": tally.false_on == 0 and tally.false_off == 0,
            }
            for day, tally in days.items()
        ],
    }


def accuracy(coordinator: AreaOccupancyCoordinator) -> dict[str, Any]:
    """Every area's accuracy, for the accuracy tab.

    ``today`` is Home Assistant's local date, which the daily tallies are
    keyed by (the browser's may differ).
    """
    return {
        "today": dt_util.now().date().isoformat(),
        "areas": [area_accuracy(area) for area in coordinator.areas.values()],
    }


def area_health(hass: HomeAssistant, area: Area) -> dict[str, Any]:
    """An area's health: open issues (as the repairs raise them) and learning."""
    monitor = area.health_monitor
    issues: list[dict[str, Any]] = []
    for issue in monitor.issues:
        state = hass.states.get(issue.entity_id) if issue.entity_id else None
        issues.append(
            {
                "entity_id": issue.entity_id,
                "name": state.name if state is not None else issue.entity_id,
                "issue_type": issue.issue_type.value,
                "input_type": (
                    issue.input_type.value if issue.input_type is not None else None
                ),
                "since": issue.since.isoformat(),
                "duration_hours": round(issue.duration_hours, 1),
                "details": issue.details,
                "suggested_threshold": issue.suggested_threshold,
            }
        )
    # Motion and sleep sensors are the ground truth, not learned.
    entities = [
        e
        for e in area.entities.entities.values()
        if e.analysis_error != AnalysisStatus.MOTION_EXCLUDED
    ]
    return {
        "area_name": area.area_name,
        "area_id": area.config.area_id,
        "threshold": round(area.threshold(), 4),
        "last_check": monitor.last_check.isoformat() if monitor.last_check else None,
        "checked": monitor.checked_count,
        "issues": issues,
        "learning": {
            "prior_source": area.prior.source,
            "learnable": len(entities),
            "from_statistics": sum(
                1 for e in entities if e.likelihood_source == "statistics"
            ),
            # Learned by either route: the statistics runtime or an analysis.
            "learned": sum(
                1
                for e in entities
                if e.likelihood_source == "statistics"
                or e.analysis_error == AnalysisStatus.ANALYZED
            ),
            "not_learned": sum(
                1
                for e in entities
                if e.analysis_error not in (None, AnalysisStatus.ANALYZED)
            ),
        },
    }


def health(
    hass: HomeAssistant, coordinator: AreaOccupancyCoordinator
) -> dict[str, Any]:
    """Every area's health, for the health tab."""
    return {
        "enabled": coordinator.integration_config.health_enabled,
        "areas": [area_health(hass, area) for area in coordinator.areas.values()],
    }


_OVERVIEW_SCHEMA: VolDictType = {vol.Required("type"): f"{DOMAIN}/overview"}


@websocket_command(_OVERVIEW_SCHEMA)
@callback
def ws_overview(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Subscribe to the overview: one now, then one on every refresh."""
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return

    current: AreaOccupancyCoordinator = coordinator

    @callback
    def _send() -> None:
        payload: dict[str, Any]
        try:
            payload = overview(hass, current)
        except Exception as err:  # noqa: BLE001 - the page must not take the socket down
            _LOGGER.debug("Overview failed: %s", err)
            payload = {"areas": [], "error": str(err)}
        connection.send_message(websocket_api.event_message(msg["id"], payload))

    detach: Callable[[], None] = current.async_add_listener(_send)

    @callback
    def _follow_reload() -> None:
        """A reload made a new coordinator: listen to that one."""
        nonlocal current, detach
        if (new := hass.data.get(DOMAIN)) is None or new is current:
            return
        detach()
        current = new
        detach = new.async_add_listener(_send)
        _send()

    stop_following = async_dispatcher_connect(hass, SIGNAL_LOADED, _follow_reload)

    @callback
    def _unsubscribe() -> None:
        stop_following()
        detach()

    connection.subscriptions[msg["id"]] = _unsubscribe
    connection.send_result(msg["id"])
    _send()


_AREA_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/area",
    vol.Required("area_name"): str,
}


@websocket_command(_AREA_SCHEMA)
@websocket_api.async_response
async def ws_area(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """One area in detail, for the area tab."""
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    area = coordinator.areas.get(msg["area_name"])
    if area is None:
        connection.send_error(
            msg["id"], "not_found", f"No area named '{msg['area_name']}'"
        )
        return
    result = await hass.async_add_executor_job(area_detail, hass, area)
    # On the event loop: the tracker's summary reads its state twice, and
    # configure() replaces that state on the loop, so it can't land between.
    result["tracker_detail"] = _tracker_detail(area)
    # The registry is read on the event loop, not in the executor job.
    result["probability_entity_id"] = _probability_entity_id(hass, area)
    # Everything the diagnostics hold for the area, for the page's
    # drill-down sections; on the loop, as the diagnostics build it.
    # The full snapshot is the diagnostics download, which HA keeps to
    # admins (it carries error text and every entity id); the page is open
    # to every user, so only admins get it.
    if connection.user.is_admin:
        result["details"] = area_snapshot(coordinator, area.area_name, area)
    connection.send_result(msg["id"], result)


_HOME_SCHEMA: VolDictType = {vol.Required("type"): f"{DOMAIN}/home"}


@websocket_command(_HOME_SCHEMA)
@callback
def ws_home(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """The whole home's entities and its areas', for the overview's timeline."""
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    connection.send_result(msg["id"], home(hass, coordinator))


_ACCURACY_SCHEMA: VolDictType = {vol.Required("type"): f"{DOMAIN}/accuracy"}


@websocket_command(_ACCURACY_SCHEMA)
@websocket_api.async_response
async def ws_accuracy(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Every area's accuracy, for the accuracy tab."""
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    result = accuracy(coordinator)
    by_name = {a["area_name"]: a for a in result["areas"]}
    for area in coordinator.areas.values():
        row = by_name.get(area.area_name)
        if row is None:
            continue
        # One area's recorder read failing mustn't lose the others (#888).
        try:
            row["checked_by_you"] = await checked_by_you(hass, area)
        except Exception as err:  # noqa: BLE001 - one area, not the page
            _LOGGER.debug("Accuracy check failed for %s: %s", area.area_name, err)
            row["checked_by_you"] = None
    connection.send_result(msg["id"], result)


async def checked_by_you(hass: HomeAssistant, area: Area) -> dict[str, Any] | None:
    """The area's last month scored against its tags (#773), or None.

    AOD's own occupied state, read back from the recorder, against what the
    household tagged. Beside the sensor-scored figures, which can't see what
    the sensors miss.
    """
    area_id = area.config.area_id
    entity_id = area.occupancy_entity_id
    if not area_id or area_id == ALL_AREAS_IDENTIFIER or entity_id is None:
        return None
    now = dt_util.utcnow()
    tags = await tag_store(hass).async_list(
        area_id, start=now - timedelta(days=ACCURACY_SUMMARY_DAYS)
    )
    if not tags:
        return None
    start = min(t.start for t in tags)
    changes = await get_instance(hass).async_add_executor_job(
        partial(
            history.state_changes_during_period,
            hass,
            start,
            now,
            entity_id,
            include_start_time_state=True,
        )
    )
    states = [
        (
            dt_util.as_utc(s.last_changed),
            True if s.state == "on" else False if s.state == "off" else None,
        )
        for s in changes.get(entity_id, [])
    ]
    return score_tags_by_source(tags, states, now)


_HEALTH_SCHEMA: VolDictType = {vol.Required("type"): f"{DOMAIN}/health"}


@websocket_command(_HEALTH_SCHEMA)
@callback
def ws_health(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Every area's health, for the health tab."""
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    connection.send_result(msg["id"], health(hass, coordinator))


# --- Floor plan ---
#
# AOD knows which areas are next to each other, not their shapes, so the
# page lays the plan out itself (a schematic, one per HA floor). Where the
# user moved rooms is the page's own layout, kept in a Store: it is never
# area config. The Store holds the plan in NeonPlan 3D's building format
# (#929); until the editor works in polygons (#930, #931) the page still
# reads and writes rectangles, turned to and from the building here.

_FLOOR_PLAN_DATA: Final = f"{DOMAIN}_floor_plan_store"
# The page's rectangles are in centimetres, as they would be measured: up to
# 200 m, generous, but a bound on what a client can store.
_PLAN_LIMIT_CM: Final = 20000


def _plan_context(hass: HomeAssistant) -> PlanContext:
    """The registries' areas and floors, to place a room on its floor."""
    areas = {
        area.id: (area.name, area.floor_id)
        for area in ar.async_get(hass).areas.values()
    }
    floors = {
        floor.floor_id: (floor.name, floor.level)
        for floor in fr.async_get(hass).async_list_floors()
    }
    return PlanContext(areas, floors, hass.config.location_name or "Home")


class _FloorPlanStore(Store[dict[str, Any]]):
    """The plan's Store, which moves a version 1 plan to the building format."""

    @override
    async def _async_migrate_func(  # type: ignore[override]
        self, old_major_version: int, old_minor_version: int, old_data: Any
    ) -> dict[str, Any]:
        if old_major_version == 1:
            return migrate_v1(old_data, _plan_context(self.hass))
        return clean_building(old_data)


def _floor_plan_store(hass: HomeAssistant) -> Store[dict[str, Any]]:
    store: Store[dict[str, Any]] | None = hass.data.get(_FLOOR_PLAN_DATA)
    if store is None:
        store = _FloorPlanStore(hass, FLOOR_PLAN_STORE_VERSION, FLOOR_PLAN_STORE_KEY)
        hass.data[_FLOOR_PLAN_DATA] = store
    return store


async def _load_building(hass: HomeAssistant) -> dict[str, Any]:
    return clean_building(await _floor_plan_store(hass).async_load())


_FLOOR_PLAN_LOCK: Final = f"{DOMAIN}_floor_plan_lock"


def _floor_plan_lock(hass: HomeAssistant) -> asyncio.Lock:
    """One change to AOD's plan Store at a time.

    Each loads the whole plan, changes its part and saves the whole, so two
    at once would lose one.
    """
    lock: asyncio.Lock | None = hass.data.get(_FLOOR_PLAN_LOCK)
    if lock is None:
        lock = asyncio.Lock()
        hass.data[_FLOOR_PLAN_LOCK] = lock
    return lock


# NeonPlan 3D's plan, when it has one, is the plan's source (#965): read
# straight from its Store file, never through HA's Store (which would try
# to migrate it) and never written. Cached on the file's modification time,
# so an edit in NeonPlan shows on the page's next fetch.
_NEONPLAN_CACHE: Final = f"{DOMAIN}_neonplan_cache"
_MALFORMED: Final = object()


def _neonplan_mtime(path: Path) -> float | None:
    """The file's modification time, or None without one (executor)."""
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _read_neonplan_file(path: Path) -> tuple[float | None, object]:
    """The file's modification time and its parsed JSON (executor).

    No file is ``(None, None)``; a file that isn't JSON, or is JSON ``null``,
    is ``_MALFORMED``.
    """
    try:
        mtime = path.stat().st_mtime
        raw: object = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None, None
    except OSError, ValueError:
        return None, _MALFORMED
    return mtime, _MALFORMED if raw is None else raw


async def _neonplan(hass: HomeAssistant) -> NeonPlanRead:
    path = Path(hass.config.path(STORAGE_DIR, NEONPLAN_STORE_KEY))
    cached: tuple[float, NeonPlanRead] | None = hass.data.get(_NEONPLAN_CACHE)
    mtime = await hass.async_add_executor_job(_neonplan_mtime, path)
    if cached is not None and mtime is not None and cached[0] == mtime:
        return cached[1]
    mtime, raw = await hass.async_add_executor_job(_read_neonplan_file, path)
    read = (
        NeonPlanRead(None, reason="malformed")
        if raw is _MALFORMED
        else parse_neonplan(raw)
    )
    if mtime is not None:
        hass.data[_NEONPLAN_CACHE] = (mtime, read)
    else:
        _ = hass.data.pop(_NEONPLAN_CACHE, None)
    return read


def _saved_rooms(data: Any) -> dict[str, list[int]]:
    """The stored room rectangles, keeping only well-formed ones.

    Each is ``[x, y, width, depth]`` in centimetres, from the plan's top
    left (width and depth at least 1). Anything else, including the tile
    cells an earlier version kept under ``positions``, is dropped, so that
    plan is laid out afresh.
    """
    raw: object = (
        cast("dict[str, object]", data).get("rooms") if isinstance(data, dict) else None
    )
    if not isinstance(raw, dict):
        return {}
    rooms: dict[str, list[int]] = {}
    for area_id, rect in cast("dict[object, object]", raw).items():
        if not isinstance(area_id, str) or not isinstance(rect, list):
            continue
        values = cast("list[object]", rect)
        # bool is an int to Python, never a measurement.
        ints = [
            v
            for v in values
            if isinstance(v, int)
            and not isinstance(v, bool)
            and 0 <= v <= _PLAN_LIMIT_CM
        ]
        if len(values) == len(ints) == 4 and ints[2] >= 1 and ints[3] >= 1:
            rooms[area_id] = ints
    return rooms


def _saved_measured(data: Any, rooms: dict[str, list[int]]) -> list[str]:
    """The rooms whose size was measured (typed in), not estimated.

    Only rooms with a stored rectangle: a measurement is of one.
    """
    raw: object = (
        cast("dict[str, object]", data).get("measured")
        if isinstance(data, dict)
        else None
    )
    if not isinstance(raw, list):
        return []
    return sorted(
        {v for v in cast("list[object]", raw) if isinstance(v, str) and v in rooms}
    )


def floor_plan(
    hass: HomeAssistant,
    coordinator: AreaOccupancyCoordinator,
    rooms: dict[str, list[int]],
    measured: list[str] | None = None,
) -> dict[str, Any]:
    """The areas, their floors and neighbours, and where the user put them.

    Neighbours are kept only when both ends are AOD areas, so every edge
    joins two rooms the plan draws. Areas on no floor share one plan.
    """
    area_reg = ar.async_get(hass)
    floor_reg = fr.async_get(hass)
    areas: list[dict[str, Any]] = []
    for name, area in coordinator.areas.items():
        area_id = area.config.area_id
        if not area_id or area_id == ALL_AREAS_IDENTIFIER:
            continue
        entry = area_reg.async_get_area(area_id)
        areas.append(
            {
                "area_id": area_id,
                "area_name": name,
                "floor_id": entry.floor_id if entry else None,
                "icon": entry.icon if entry else None,
                # Garden and driveway are outdoors on the plan.
                "purpose": str(area.config.purpose),
                "neighbours": list(area.config.adjacent_areas),
            }
        )
    known = {a["area_id"] for a in areas}
    for a in areas:
        a["neighbours"] = sorted({n for n in a["neighbours"] if n in known})
    floor_ids = {a["floor_id"] for a in areas if a["floor_id"]}
    # Highest level first, as a building reads top-down.
    listed = sorted(
        (f for f in floor_reg.async_list_floors() if f.floor_id in floor_ids),
        key=lambda f: (-(f.level or 0), f.name),
    )
    floors = [
        {
            "floor_id": floor.floor_id,
            "name": floor.name,
            "level": floor.level,
            "icon": floor.icon,
        }
        for floor in listed
    ]
    return {
        "floors": floors,
        "areas": areas,
        "rooms": {k: v for k, v in rooms.items() if k in known},
        "measured": [k for k in measured or [] if k in known],
    }


_FLOOR_PLAN_SCHEMA: VolDictType = {vol.Required("type"): f"{DOMAIN}/floor_plan"}


@websocket_command(_FLOOR_PLAN_SCHEMA)
@websocket_api.async_response
async def ws_floor_plan(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """The floor plan's rooms, floors, neighbours and saved rectangles.

    ``building`` is the plan itself, without the home's location: NeonPlan
    3D's when it holds one (``source`` "neonplan", read-only, with its
    ``revision``), else AOD's own (``source`` "aod"). ``rooms`` and
    ``measured`` are AOD's plan as rectangles for the page's editor, empty
    while NeonPlan is the source. ``neonplan_reason`` says why NeonPlan's
    plan isn't used, when there is a file it couldn't use.
    ``neighbour_suggestions`` are where the plan's doors and the areas'
    configured neighbours disagree (#934), less those dismissed.
    """
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    neon = await _neonplan(hass)
    building = await _load_building(hass)
    # Dismissed suggestions are AOD's, kept in its own plan Store even
    # while NeonPlan's plan is the one drawn.
    skip = dismissed(building)
    neighbours = {
        area.config.area_id: area.config.adjacent_areas
        for area in coordinator.areas.values()
        if area.config.area_id and area.config.area_id != ALL_AREAS_IDENTIFIER
    }
    if neon.building is not None:
        result = floor_plan(hass, coordinator, {}, [])
        result["building"] = for_page(neon.building)
        result["source"] = "neonplan"
        result["revision"] = neon.revision
        result["neighbour_suggestions"] = neighbour_suggestions(
            neon.building, neighbours, skip
        )
        connection.send_result(msg["id"], result)
        return
    rects, marked = rects_of(building)
    # Only rectangles the editor can hold: an imported room far from the
    # origin waits for the polygon editor (#931).
    rooms = _saved_rooms({"rooms": rects})
    measured = _saved_measured({"measured": marked}, rooms)
    result = floor_plan(hass, coordinator, rooms, measured)
    result["building"] = for_page(building)
    result["source"] = "aod"
    result["neighbour_suggestions"] = neighbour_suggestions(building, neighbours, skip)
    if neon.reason not in (None, "missing"):
        result["neonplan_reason"] = neon.reason
    connection.send_result(msg["id"], result)


_RECT_CM = vol.All(
    [vol.All(int, vol.Range(min=0, max=_PLAN_LIMIT_CM))], vol.Length(min=4, max=4)
)
_FLOOR_PLAN_SAVE_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/save",
    # Every room's rectangle, replacing the stored ones; {} resets to the
    # automatic layout.
    vol.Required("rooms"): vol.All({str: _RECT_CM}, vol.Length(max=500)),
    # The rooms among them whose size was measured, not estimated.
    vol.Optional("measured", default=list): vol.All([str], vol.Length(max=500)),
}


@websocket_command(_FLOOR_PLAN_SAVE_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_save(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Keep where the user put the rooms (admins: it is everyone's plan)."""
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        # Mid-reload: without the areas, a save can't tell its rooms from
        # an import's, so it fails rather than reporting a save it skipped.
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    if (await _neonplan(hass)).building is not None:
        # NeonPlan's plan is the source: it is edited there, never here.
        connection.send_error(
            msg["id"], "read_only", "The floor plan comes from NeonPlan 3D"
        )
        return
    rooms = _saved_rooms({"rooms": msg["rooms"]})
    if len(rooms) != len(msg["rooms"]):
        # A rectangle the plan can't keep (zero size, say) fails the whole
        # save rather than quietly dropping that room's place.
        bad = sorted(set(msg["rooms"]) - set(rooms))
        connection.send_error(
            msg["id"], "invalid_format", f"Not a room rectangle: {', '.join(bad)}"
        )
        return
    measured = _saved_measured({"measured": msg["measured"]}, rooms)
    # The editor shows AOD's areas only: rooms of other areas (from an
    # import) are not its to remove.
    shown = {a.config.area_id for a in coordinator.areas.values() if a.config.area_id}
    async with _floor_plan_lock(hass):
        building = apply_rects(
            await _load_building(hass), rooms, measured, _plan_context(hass), shown
        )
        await _floor_plan_store(hass).async_save(building)
    connection.send_result(msg["id"], {"rooms": rooms, "measured": measured})


async def _own_plan(
    hass: HomeAssistant, connection: websocket_api.ActiveConnection, msg: dict[str, Any]
) -> AreaOccupancyCoordinator | None:
    """The coordinator when AOD's own plan is the one drawn, so can be edited.

    None after sending the error: AOD isn't loaded, or the plan is NeonPlan's.
    """
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return None
    if (await _neonplan(hass)).building is not None:
        connection.send_error(
            msg["id"], "read_only", "The floor plan comes from NeonPlan 3D"
        )
        return None
    return coordinator


_FLOOR_PLAN_OUTLINE_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/save_outline",
    vol.Required("area_id"): str,
    # Corners in metres (x right, z down), in order round the room.
    vol.Required("points"): vol.All(
        [vol.All([vol.Coerce(float)], vol.Length(min=2, max=2))],
        vol.Length(min=3, max=MAX_ROOM_POINTS),
    ),
    # Whether its walls' lengths were measured, not estimated.
    vol.Optional("measured", default=False): bool,
}


@websocket_command(_FLOOR_PLAN_OUTLINE_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_save_outline(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Give one area's room any outline (#931), checked first.

    The outline must be a simple polygon, overlapping no other room on its
    floor; otherwise nothing is saved and the reply says what's wrong.
    """
    coordinator = await _own_plan(hass, connection, msg)
    if coordinator is None:
        return
    shown = {a.config.area_id for a in coordinator.areas.values() if a.config.area_id}
    if msg["area_id"] not in shown:
        connection.send_error(msg["id"], "not_found", "No such area")
        return
    points = clean_outline(msg["points"])
    if points is None:
        connection.send_error(
            msg["id"], "invalid_format", "The corners must lie within 1 km"
        )
        return
    async with _floor_plan_lock(hass):
        building, problem = set_outline(
            await _load_building(hass),
            msg["area_id"],
            points,
            msg["measured"],
            _plan_context(hass),
        )
        if problem is None:
            await _floor_plan_store(hass).async_save(building)
    if problem is not None:
        connection.send_error(msg["id"], "invalid_format", problem)
        return
    connection.send_result(msg["id"], {"area_id": msg["area_id"], "points": points})


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise vol.Invalid("must be a finite number")
    return value


_FLOOR_PLAN_OPENING_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/save_opening",
    # NeonPlan's fields. Without an id it is a new one, and needs its room,
    # edge, offset, width and type (set_opening checks); with one, fields
    # left out stay as they were.
    vol.Required("opening"): {
        vol.Optional("id"): vol.All(str, vol.Length(min=1, max=255)),
        vol.Optional("room_id"): str,
        # The wall, from the outline's corner of this number to the next.
        vol.Optional("edge"): vol.All(int, vol.Range(min=0, max=MAX_ROOM_POINTS)),
        # Its middle, in metres along the wall.
        vol.Optional("offset"): vol.All(vol.Coerce(float), _finite),
        vol.Optional("width"): vol.All(
            vol.Coerce(float), _finite, vol.Range(max=MAX_OPENING)
        ),
        vol.Optional("type"): vol.In(OPENING_TYPES),
        vol.Optional("hinge"): vol.In(("left", "right")),
        vol.Optional("swing"): vol.In(("in", "out")),
        vol.Optional("leaves"): vol.In((1, 2)),
        vol.Optional("style"): vol.Any(None, vol.In(OPENING_STYLES)),
        # The sensor that says whether it's open; null for none.
        vol.Optional("contact"): vol.Any(
            None, cv.entity_domain(["binary_sensor", "cover"])
        ),
    },
}


@websocket_command(_FLOOR_PLAN_OPENING_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_save_opening(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Place a door or window on a room's wall, or change one (#933).

    It must fit its wall and overlap no other there; otherwise nothing is
    saved and the reply says what's wrong.
    """
    if await _own_plan(hass, connection, msg) is None:
        return
    async with _floor_plan_lock(hass):
        building, opening, problem = set_opening(
            await _load_building(hass), msg["opening"]
        )
        if problem is None:
            await _floor_plan_store(hass).async_save(building)
    if problem is not None:
        connection.send_error(msg["id"], "invalid_format", problem)
        return
    connection.send_result(msg["id"], {"opening": opening})


_FLOOR_PLAN_DELETE_OPENING_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/delete_opening",
    vol.Required("opening_id"): str,
}


@websocket_command(_FLOOR_PLAN_DELETE_OPENING_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_delete_opening(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Take a door or window off AOD's own plan (#933)."""
    if await _own_plan(hass, connection, msg) is None:
        return
    async with _floor_plan_lock(hass):
        building = remove_opening(await _load_building(hass), msg["opening_id"])
        if building is not None:
            await _floor_plan_store(hass).async_save(building)
    if building is None:
        connection.send_error(msg["id"], "not_found", "No such door or window")
        return
    connection.send_result(msg["id"], {"opening_id": msg["opening_id"]})


_FLOOR_PLAN_DISMISS_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/floor_plan/dismiss_suggestion",
    # A suggestion's ``key``, as the floor_plan reply gives it.
    vol.Required("key"): vol.All(str, vol.Match(SUGGESTION_KEY)),
}


@websocket_command(_FLOOR_PLAN_DISMISS_SCHEMA)
@websocket_api.require_admin
@websocket_api.async_response
async def ws_floor_plan_dismiss(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Stop offering one neighbour suggestion (admins: it is about config).

    Kept in AOD's own plan Store, so it holds while NeonPlan's plan is the
    one drawn; NeonPlan's file is never written.
    """
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    # Dismissals of areas AOD no longer has are let go; mid-reload, with no
    # areas to tell, none is.
    known = (
        {a.config.area_id for a in coordinator.areas.values() if a.config.area_id}
        if coordinator is not None
        else None
    )
    async with _floor_plan_lock(hass):
        try:
            building = with_dismissed(await _load_building(hass), msg["key"], known)
        except DismissedFull:
            connection.send_error(
                msg["id"], "full", "Too many dismissed suggestions to keep another"
            )
            return
        await _floor_plan_store(hass).async_save(building)
    connection.send_result(msg["id"], {"dismissed": building[DISMISSED_KEY]})


# --- Tags (#773): the household's account of a period in an area ---
# Open to every logged-in user, saving and deleting alike: it is their
# household, and a tag records no user to own it.


def _tag_area(
    hass: HomeAssistant, connection: websocket_api.ActiveConnection, msg: dict[str, Any]
) -> Area | None:
    """The AOD area the message names, or None after sending the error."""
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return None
    area = next(
        (
            a
            for a in coordinator.areas.values()
            if a.config.area_id == msg["area_id"]
            and msg["area_id"] != ALL_AREAS_IDENTIFIER
        ),
        None,
    )
    if area is None:
        connection.send_error(
            msg["id"], "not_found", f"No area with id '{msg['area_id']}'"
        )
    return area


_TAGS_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/tags",
    vol.Required("area_id"): str,
    vol.Optional("start"): cv.datetime,
    vol.Optional("end"): cv.datetime,
    # Also suggest tags from AOD's own history over start..end (#788).
    vol.Optional("suggest", default=False): bool,
}


@websocket_command(_TAGS_SCHEMA)
@websocket_api.async_response
async def ws_tags(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """The area's tags in a period, and the activities a tag may carry."""
    area = _tag_area(hass, connection, msg)
    if area is None:
        return
    tags = await tag_store(hass).async_list(
        msg["area_id"], msg.get("start"), msg.get("end")
    )
    suggestions: list[dict[str, Any]] = []
    if msg.get("suggest") and msg.get("start") and msg.get("end"):
        suggestions = await _suggestions(hass, area, msg["start"], msg["end"], tags)
    connection.send_result(
        msg["id"],
        {
            "tags": [t.as_dict() for t in tags],
            "activities": activities_for(str(area.config.purpose)),
            "suggestions": suggestions,
        },
    )


async def _suggestions(
    hass: HomeAssistant, area: Area, start: datetime, end: datetime, tags: list[Tag]
) -> list[dict[str, Any]]:
    """Suggested tags (#788) from the area's recorded state and activity."""
    occ_id = area.occupancy_entity_id
    if occ_id is None:
        return []
    registry = er.async_get(hass)
    occ_entry = registry.async_get(occ_id)
    by_key: dict[str, str] = {}
    if occ_entry is not None and occ_entry.device_id:
        by_key = {
            e.translation_key: e.entity_id
            for e in er.async_entries_for_device(registry, occ_entry.device_id)
            if e.translation_key in ("detected_activity", "activity_confidence")
        }
    ids = [occ_id, *by_key.values()]
    start, end = dt_util.as_utc(start), min(dt_util.as_utc(end), dt_util.utcnow())
    # The timeline shows at most a day: a wider ask is cut to the latest part.
    start = max(start, end - MAX_SUGGEST_WINDOW)
    if end <= start:
        return []
    history_by_id = await get_instance(hass).async_add_executor_job(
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

    def series(entity_id: str | None, parse: Callable[[str], Any]) -> list[Any]:
        if entity_id is None:
            return []
        return [
            (dt_util.as_utc(s.last_changed), parse(s.state))
            for s in history_by_id.get(entity_id, [])
            if isinstance(s, State)
        ] + [
            (dt_util.parse_datetime(s["last_changed"]), parse(s["state"]))
            for s in history_by_id.get(entity_id, [])
            if isinstance(s, dict)
        ]

    def as_float(value: str) -> float | None:
        try:
            return float(value)
        except ValueError:
            return None

    occupied = sorted(
        series(occ_id, lambda v: True if v == "on" else False if v == "off" else None),
        key=lambda p: p[0],
    )
    activity = sorted(
        series(by_key.get("detected_activity"), lambda v: v), key=lambda p: p[0]
    )
    confidence = sorted(
        series(by_key.get("activity_confidence"), as_float), key=lambda p: p[0]
    )
    built = await hass.async_add_executor_job(
        partial(
            suggest_tags,
            occupied,
            activity,
            start,
            end,
            tags=tags,
            confidence=confidence or None,
        )
    )
    return [s.as_dict() for s in built]


_PROMPTS_WINDOW: Final = timedelta(hours=24)


@websocket_command(
    {vol.Required("type"): f"{DOMAIN}/prompts", vol.Required("area_id"): str}
)
@websocket_api.async_response
async def ws_prompts(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """A few moments from the last day worth asking the household about (#788)."""
    area = _tag_area(hass, connection, msg)
    if area is None:
        return
    connection.send_result(
        msg["id"],
        {
            "prompts": await async_area_prompts(hass, area),
            "activities": activities_for(str(area.config.purpose)),
        },
    )


async def async_area_prompts(
    hass: HomeAssistant, area: Area, limit: int | None = MAX_PROMPTS
) -> list[dict[str, Any]]:
    """The moments in the area's last day most worth asking about, best first.

    Tagged stretches are already cut out. Shared by the Area tab's list, the
    overview's count and the ``get_prompts`` action (#788).
    """
    area_id = area.config.area_id
    if not area_id:
        return []
    end = dt_util.utcnow()
    start = end - _PROMPTS_WINDOW
    tags = await tag_store(hass).async_list(area_id, start, end)
    return pick_prompts(await _suggestions(hass, area, start, end, tags), limit)


def tagged_areas(hass: HomeAssistant) -> list[Area]:
    """Every configured area that can be tagged (not the All Areas aggregate)."""
    coordinator: AreaOccupancyCoordinator | None = hass.data.get(DOMAIN)
    if coordinator is None:
        return []
    return [
        a
        for a in coordinator.areas.values()
        if a.config.area_id and a.config.area_id != ALL_AREAS_IDENTIFIER
    ]


@websocket_command({vol.Required("type"): f"{DOMAIN}/prompts/summary"})
@websocket_api.async_response
async def ws_prompts_summary(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """How many moments each area has to check, for the overview (#788)."""
    if hass.data.get(DOMAIN) is None:
        connection.send_error(msg["id"], "not_loaded", "Area Occupancy is not loaded")
        return
    areas = tagged_areas(hass)
    # Every eligible moment counts, not just the five the list shows.
    found = await asyncio.gather(
        *(async_area_prompts(hass, a, limit=None) for a in areas),
        return_exceptions=True,
    )
    # One area failing leaves that area out, not every area (#888).
    for area, prompts in zip(areas, found, strict=True):
        if isinstance(prompts, BaseException):
            _LOGGER.debug("Prompts failed for %s: %s", area.area_name, prompts)
    connection.send_result(
        msg["id"],
        {
            "areas": [
                {
                    "area_id": area.config.area_id,
                    "area_name": area.area_name,
                    "count": len(prompts),
                }
                for area, prompts in zip(areas, found, strict=True)
                if prompts and not isinstance(prompts, BaseException)
            ]
        },
    )


_TAGS_SAVE_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/tags/save",
    vol.Required("area_id"): str,
    # Leave out to add a tag; give it to change that one.
    vol.Optional("tag_id"): str,
    vol.Required("start"): cv.datetime,
    # None leaves the tag open until it is ended or the next one starts.
    vol.Optional("end", default=None): vol.Any(None, cv.datetime),
    vol.Required("occupied"): bool,
    vol.Optional("activities", default=list): vol.All(
        [vol.In(list(ACTIVITIES))], vol.Length(max=MAX_ACTIVITIES)
    ),
    vol.Optional("note", default=""): vol.All(str, vol.Length(max=MAX_NOTE_LENGTH)),
    # Leave out for the household's own tag (or to keep a changed tag's);
    # "accepted"/"corrected" when the tag comes from a suggestion (#788).
    vol.Optional("source"): vol.In(TAG_SOURCES),
    # What to do with closed tags it overlaps: refuse (default), replace
    # them where it covers them, or combine their activities (#788).
    vol.Optional("overlap", default=OVERLAP_REFUSE): vol.In(OVERLAP_MODES),
}


@websocket_command(_TAGS_SAVE_SCHEMA)
@websocket_api.async_response
async def ws_tags_save(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Add or change a tag."""
    if _tag_area(hass, connection, msg) is None:
        return
    try:
        tag = await tag_store(hass).async_save(
            msg["area_id"],
            start=msg["start"],
            end=msg["end"],
            occupied=msg["occupied"],
            activities=msg["activities"],
            note=msg["note"],
            tag_id=msg.get("tag_id"),
            source=msg.get("source"),
            overlap=msg["overlap"],
        )
    except TagError as err:
        connection.send_error(msg["id"], err.code, str(err))
        return
    connection.send_result(msg["id"], tag.as_dict())


_TAGS_DELETE_SCHEMA: VolDictType = {
    vol.Required("type"): f"{DOMAIN}/tags/delete",
    vol.Required("area_id"): str,
    vol.Required("tag_id"): str,
}


@websocket_command(_TAGS_DELETE_SCHEMA)
@websocket_api.async_response
async def ws_tags_delete(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Remove a tag."""
    if _tag_area(hass, connection, msg) is None:
        return
    if not await tag_store(hass).async_delete(msg["area_id"], msg["tag_id"]):
        connection.send_error(msg["id"], "not_found", f"No tag {msg['tag_id']}")
        return
    connection.send_result(msg["id"])
