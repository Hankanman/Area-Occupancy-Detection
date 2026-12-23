"""What AOD has learned, kept between restarts in a Store (#721).

The hourly analysis computes each area's prior and each sensor's
likelihoods from long-term statistics. Between restarts, until the first
analysis has run again, the last values are restored from here, as the old
database's saved rows were. So are each sensor's decay and evidence, so a
restart doesn't drop an area that was fading out.

Keyed by the area's statistics key (its Home Assistant area id), which
survives renaming the area. The first start after the upgrade fills it
from the old database (:mod:`..database_seed`); ``migrated`` records that
the old database is no longer needed.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import logging
import math
from typing import TYPE_CHECKING, Any, Final, cast

from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..const import DOMAIN, MIN_CORRELATION_SAMPLES
from ..time_utils import to_utc
from .entity_type import CorrelationType, InputType
from .types import GaussianParams

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from ..area.area import Area
    from .entity import Entity
    from .prior import Prior

_LOGGER = logging.getLogger(__name__)

STORE_VERSION: Final = 1
STORE_KEY_PREFIX: Final = f"{DOMAIN}.learned_state"

# Their likelihoods are configured, never learned (as the database restored).
_CONFIGURED_LIKELIHOODS: Final = (InputType.MOTION, InputType.SLEEP)


def _when(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return to_utc(value)
    if isinstance(value, str):
        parsed = dt_util.parse_datetime(value)
        return to_utc(parsed) if parsed is not None else None
    return None


def _iso(value: datetime | None) -> str | None:
    return to_utc(value).isoformat() if value is not None else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _items(value: object, length: int) -> list[object] | None:
    """``value`` if it is a list of ``length`` items, else None."""
    if not isinstance(value, list):
        return None
    items = cast("list[object]", value)
    return items if len(items) == length else None


def _bound(value: float) -> float | None:
    """A range bound for JSON: an open end (±inf) is stored as None."""
    return value if math.isfinite(value) else None


def correlation_strength(
    is_binary: bool, result: Mapping[str, Any] | None
) -> float | None:
    """The live correlation multiplier a sensor's learned result gives.

    The database's rule (``db.correlation.get_entity_correlations``): a
    binary sensor's strength is its P(active | occupied); a numeric
    sensor's is its Pearson coefficient, when positive and from at least
    ``MIN_CORRELATION_SAMPLES`` samples. Anything else has no multiplier.
    """
    if not result:
        return None
    if is_binary:
        value = _number(result.get("prob_given_true"))
        return min(1.0, max(0.0, value)) if value is not None and value > 0 else None
    coefficient = _number(result.get("correlation_coefficient"))
    samples = _number(result.get("sample_count")) or 0.0
    if coefficient is None or coefficient <= 0 or samples < MIN_CORRELATION_SAMPLES:
        return None
    return min(1.0, coefficient)


# --- Entities ---


def _definition(entity: Entity) -> list[Any]:
    """What a sensor's learned state means, JSON-safe.

    Its input type, active states and active range: the comparison
    ``refresh_from_config`` makes.
    """
    entity_type = entity.type
    states = entity_type.active_states
    active_range = entity_type.active_range
    return [
        str(entity_type.input_type),
        sorted(str(s) for s in states) if states is not None else None,
        [_bound(active_range[0]), _bound(active_range[1])]
        if active_range is not None
        else None,
    ]


def entity_snapshot(entity: Entity) -> dict[str, Any]:
    """An entity's learned and decay state, JSON-safe."""
    params = entity.learned_gaussian_params
    active_range = entity.learned_active_range
    evidence = entity.previous_evidence
    if evidence is None:
        evidence = entity.evidence
    return {
        "definition": _definition(entity),
        "prob_given_true": _number(entity.prob_given_true),
        "prob_given_false": _number(entity.prob_given_false),
        "gaussian": [
            params.mean_occupied,
            params.std_occupied,
            params.mean_unoccupied,
            params.std_unoccupied,
        ]
        if params is not None
        else None,
        "active_range": [_bound(active_range[0]), _bound(active_range[1])]
        if active_range is not None
        else None,
        "analysis_error": entity.analysis_error,
        "correlation_type": entity.correlation_type,
        "correlation_coefficient": _number(entity.correlation_coefficient),
        "likelihood_source": entity.likelihood_source,
        "is_decaying": entity.decay.is_decaying,
        "decay_start": _iso(entity.decay.decay_start),
        "last_updated": _iso(entity.last_updated),
        "evidence": bool(evidence) if evidence is not None else False,
    }


def restore_entity(entity: Entity, data: Mapping[str, Any]) -> None:
    """Put an entity's saved state back (the database's ``load_data`` rule).

    Motion and sleep sensors keep their configured likelihoods. The weight
    is never restored: it is configuration, and the area's config is the
    only place it is set.

    A sensor whose definition changed since it was saved (its input type,
    active states or range, edited while Home Assistant was down or before
    the next save) starts fresh, as ``refresh_from_config`` does live: what
    it learned meant something else.
    """
    saved_definition = data.get("definition")
    if saved_definition is not None and saved_definition != _definition(entity):
        return
    if "is_decaying" in data:
        entity.update_decay(_when(data.get("decay_start")), bool(data["is_decaying"]))
    if "last_updated" in data:
        entity.last_updated = _when(data.get("last_updated"))
    if "evidence" in data:
        entity.previous_evidence = bool(data["evidence"])
    if entity.type.input_type in _CONFIGURED_LIKELIHOODS:
        return
    p_true = _number(data.get("prob_given_true"))
    p_false = _number(data.get("prob_given_false"))
    if p_true is not None:
        entity.prob_given_true = p_true
    if p_false is not None:
        entity.prob_given_false = p_false
    if "analysis_error" in data:
        entity.analysis_error = data.get("analysis_error")
    if "correlation_type" in data:
        entity.correlation_type = data.get("correlation_type")
    if "correlation_coefficient" in data:
        entity.correlation_coefficient = _number(data.get("correlation_coefficient"))
    gaussian = _items(data.get("gaussian"), 4)
    if gaussian is not None:
        values = [_number(v) for v in gaussian]
        numbers = [v for v in values if v is not None]
        entity.learned_gaussian_params = (
            GaussianParams(*numbers) if len(numbers) == 4 else None
        )
    elif "gaussian" in data:
        entity.learned_gaussian_params = None
    active_range = _items(data.get("active_range"), 2)
    if active_range is not None:
        low = _number(active_range[0])
        high = _number(active_range[1])
        entity.learned_active_range = (
            low if low is not None else float("-inf"),
            high if high is not None else float("inf"),
        )
    elif "active_range" in data:
        entity.learned_active_range = None
    source = data.get("likelihood_source")
    if isinstance(source, str):
        entity.likelihood_source = source


def restore_entity_from_database(
    entity: Entity,
    row: Mapping[str, Any],
    correlation: Mapping[str, Any] | None,
) -> None:
    """Put back what the old database saved for a sensor (the upgrade).

    Mirrors ``db.operations._update_existing_entity``, except the weight
    (configuration wins; the database kept whatever weight the sensor had
    when its row was first written, so a weight changed since never took).
    """
    entity.update_decay(row.get("decay_start"), bool(row.get("is_decaying")))
    entity.last_updated = row.get("last_updated")
    entity.previous_evidence = row.get("evidence")
    if entity.type.input_type in _CONFIGURED_LIKELIHOODS:
        return
    entity.likelihood_source = "database"
    if correlation:
        if correlation.get("correlation_type") == CorrelationType.BINARY_LIKELIHOOD:
            entity.update_binary_likelihoods(
                {
                    "prob_given_true": correlation.get("mean_value_when_occupied"),
                    "prob_given_false": correlation.get("mean_value_when_unoccupied"),
                    "analysis_error": correlation.get("analysis_error"),
                    "correlation_type": correlation.get("correlation_type"),
                }
            )
        else:
            entity.update_correlation(dict(correlation))
        return
    if row.get("prob_given_true") is not None:
        entity.prob_given_true = row["prob_given_true"]
    if row.get("prob_given_false") is not None:
        entity.prob_given_false = row["prob_given_false"]


def database_correlations(
    entities: Mapping[str, Entity], correlations: Mapping[str, Mapping[str, Any]]
) -> dict[str, float]:
    """The correlation multipliers the old database's rows give (the upgrade)."""
    result: dict[str, float] = {}
    for entity_id, row in correlations.items():
        if row.get("correlation_type") == CorrelationType.BINARY_LIKELIHOOD:
            strength = correlation_strength(
                True, {"prob_given_true": row.get("mean_value_when_occupied")}
            )
        else:
            strength = correlation_strength(False, row)
        if strength is not None and (entity_id in entities or not entities):
            result[entity_id] = strength
    return result


# --- Priors ---


def prior_snapshot(prior: Prior) -> dict[str, Any]:
    """An area's live prior, JSON-safe."""
    slots, points = prior.learned_slots()
    return {
        "global_prior": _number(prior.global_prior),
        "calculated_at": _iso(prior.last_calculation_at),
        "source": prior.source,
        "time_priors": [
            [day, hour, value, points.get((day, hour), 0)]
            for (day, hour), value in sorted(slots.items())
        ],
    }


def restore_prior(prior: Prior, data: Mapping[str, Any]) -> None:
    """Put an area's saved prior back."""
    value = _number(data.get("global_prior"))
    if value is not None:
        prior.set_global_prior(value, calculation_date=_when(data.get("calculated_at")))
    source = data.get("source")
    if isinstance(source, str):
        prior.source = source
    rows = data.get("time_priors")
    if isinstance(rows, list):
        slots: dict[tuple[int, int], tuple[float, int]] = {}
        for row in cast("list[object]", rows):
            cells = _items(row, 4)
            if cells is None:
                continue
            day, hour, slot_value, weeks = cells
            number = _number(slot_value)
            if isinstance(day, int) and isinstance(hour, int) and number is not None:
                slots[(day, hour)] = (
                    number,
                    int(weeks) if isinstance(weeks, int) else 0,
                )
        _ = prior.publish_time_priors(slots)


# --- The Store ---


class LearnedState:
    """Every area's learned state, for one config entry."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        """Set up the Store; nothing is read until :meth:`async_load`."""
        self._hass: HomeAssistant = hass
        self._store: Store[dict[str, Any]] = Store(
            hass, STORE_VERSION, f"{STORE_KEY_PREFIX}.{entry_id}"
        )
        self.migrated: bool = False
        # The old database couldn't be read before areas were seeded without
        # it. ``migrated`` can be set all the same: only this says that the
        # file still holds history that was never used.
        self.not_imported: bool = False
        # statistics key -> saved area
        self.areas: dict[str, dict[str, Any]] = {}
        # Statistics keys of the areas forgotten before the upgrade finished:
        # what the old database holds of them is never read again.
        self.forgotten: set[str] = set()
        # statistics key -> name when Stores were still keyed by name (#1052).
        # Set once and never updated, so a Store that couldn't be rewritten
        # is matched however often areas are renamed afterwards.
        self.legacy_names: dict[str, str] = {}
        self.loaded: bool = False

    async def async_load(self) -> None:
        """Read the Store."""
        stored = await self._store.async_load() or {}
        self.migrated = stored.get("migrated") is True
        self.not_imported = stored.get("not_imported") is True
        areas = stored.get("areas")
        self.areas = (
            {
                str(k): cast("dict[str, Any]", v)
                for k, v in cast("dict[object, object]", areas).items()
                if isinstance(v, dict)
            }
            if isinstance(areas, dict)
            else {}
        )
        legacy = stored.get("legacy_names")
        self.legacy_names = (
            {str(k): str(v) for k, v in cast("dict[object, object]", legacy).items()}
            if isinstance(legacy, dict)
            else {}
        )
        forgotten = stored.get("forgotten")
        self.forgotten = (
            {str(key) for key in cast("list[object]", forgotten)}
            if isinstance(forgotten, list)
            else set()
        )
        self.loaded = bool(stored)

    async def async_save(self) -> None:
        """Write the Store."""
        await self._store.async_save(
            {
                "migrated": self.migrated,
                "not_imported": self.not_imported,
                "areas": self.areas,
                "legacy_names": self.legacy_names,
                "forgotten": [] if self.migrated else sorted(self.forgotten),
            }
        )

    async def async_remove(self) -> None:
        """Delete the Store (the entry was removed)."""
        await self._store.async_remove()

    def created_at(self, key: str) -> datetime | None:
        """When AOD first saw an area."""
        return _when(self.areas.get(key, {}).get("created_at"))

    def correlations(self, key: str) -> dict[str, float]:
        """An area's saved correlation multipliers."""
        saved = self.areas.get(key, {}).get("correlations")
        if not isinstance(saved, dict):
            return {}
        numbers = {
            str(k): _number(v) for k, v in cast("dict[object, object]", saved).items()
        }
        return {k: v for k, v in numbers.items() if v is not None}

    def restore(self, area: Area) -> bool:
        """Put an area's saved state back; whether there was any."""
        saved = self.areas.get(area.statistics_key)
        if saved is None:
            return False
        prior = saved.get("prior")
        if isinstance(prior, dict):
            restore_prior(area.prior, cast("dict[str, Any]", prior))
        entities = saved.get("entities")
        if isinstance(entities, dict):
            for entity_id, data in cast("dict[str, object]", entities).items():
                entity = area.entities.entities.get(entity_id)
                if entity is None:
                    entity = area.entities.entities.get(
                        self._renamed_to(saved, entity_id) or ""
                    )
                if entity is not None and isinstance(data, dict):
                    restore_entity(entity, cast("dict[str, Any]", data))
        return True

    def _renamed_to(self, saved: Mapping[str, Any], entity_id: str) -> str | None:
        """The entity id a saved sensor has now, by its registry entry.

        A rename saved here under one id while the config was saved under
        the other (a restart in between: both are written on a delay)
        still finds its learned state: the registry entry's id survives
        renames.
        """
        registry_ids = saved.get("registry_ids")
        if not isinstance(registry_ids, dict):
            return None
        registry_id = cast("dict[str, object]", registry_ids).get(entity_id)
        if not isinstance(registry_id, str):
            return None
        entry = er.async_get(self._hass).async_get(registry_id)
        return entry.entity_id if entry is not None else None

    def capture(
        self,
        area: Area,
        correlations: Mapping[str, float],
        *,
        created_at: datetime | None = None,
    ) -> None:
        """Record an area's live state."""
        saved = self.areas.setdefault(area.statistics_key, {})
        if "created_at" not in saved or created_at is not None:
            saved["created_at"] = _iso(created_at or dt_util.utcnow())
        saved["name"] = area.area_name
        saved["entity_ids"] = sorted(area.entities.entities)
        saved["prior"] = prior_snapshot(area.prior)
        saved["entities"] = {
            entity_id: entity_snapshot(entity)
            for entity_id, entity in area.entities.entities.items()
        }
        registry = er.async_get(self._hass)
        saved["registry_ids"] = {
            entity_id: entry.id
            for entity_id in area.entities.entities
            if (entry := registry.async_get(entity_id)) is not None
        }
        saved["correlations"] = dict(correlations)

    def forget(self, key: str) -> None:
        """Drop an area (removed or purged)."""
        _ = self.areas.pop(key, None)
        if not self.migrated:
            self.forgotten.add(key)

    def rename_entity(self, old: str, new: str) -> None:
        """Move a sensor's saved state to its new entity id."""
        for saved in self.areas.values():
            for field_name in ("entities", "correlations", "registry_ids"):
                mapping = saved.get(field_name)
                if isinstance(mapping, dict):
                    keyed = cast("dict[str, object]", mapping)
                    if old in keyed:
                        keyed[new] = keyed.pop(old)
            ids = saved.get("entity_ids")
            if isinstance(ids, list):
                listed = [i for i in cast("list[object]", ids) if isinstance(i, str)]
                if old in listed:
                    saved["entity_ids"] = sorted(
                        {*(i for i in listed if i != old), new}
                    )
