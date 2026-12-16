"""``new --seed-db``: generated history written straight into AOD's database.

The quick way to a trained-looking instance: no backfill, just the rows the
recorder sync would have filled, so everything downstream (occupied
intervals, priors, correlations, transitions) runs on them unchanged. Only
the integration's own inputs exist this way -- whatever it works out live
(accuracy, the shadow learners, health, its statistics) starts empty, and
there is no truth to ``score`` against.

The database is created from the integration's own schema and stamped with
``DB_SCHEMA_VERSION``, so the integration adopts it on startup instead of
deciding the schema is stale and recreating it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from harness.history import SLOTS_PER_DAY, AreaHistory, run_states
from harness.plugins import aod
from harness.profiles import CHANNELS, FAULT_SILENT, Profile
import sqlalchemy as sa

from custom_components.area_occupancy.const import DB_NAME, DB_SCHEMA_VERSION
from custom_components.area_occupancy.data.entity_type import DEFAULT_TYPES, InputType
from custom_components.area_occupancy.db.schema import (
    Areas,
    Base,
    Entities,
    GlobalPriors,
    Intervals,
    Metadata,
    NumericSamples,
    Priors,
)
from custom_components.area_occupancy.time_utils import to_db_utc
from homeassistant.util import dt as dt_util

#: The integration input type each mock sensor channel is. Presence sensors
#: that cover only part of a stay (a PC in use at a desk, a bed pad, seat
#: pressure sensors) are configured as motion sensors, as a user would
#: (``harness.plugins.aod.SECTIONS``), so they seed as MOTION too.
INPUT_TYPES: dict[str, InputType] = {
    "motion": InputType.MOTION,
    "mmwave": InputType.MOTION,
    "mmwave_steady": InputType.MOTION,
    "mmwave_slow": InputType.MOTION,
    "desk": InputType.MOTION,
    "bed_pad": InputType.MOTION,
    "sofa": InputType.MOTION,
    "chair": InputType.MOTION,
    "toilet_seat": InputType.MOTION,
    "media": InputType.MEDIA,
    "appliance": InputType.APPLIANCE,
    "door": InputType.DOOR,
    "window": InputType.WINDOW,
    "custom_binary": InputType.CUSTOM_BINARY,
    "custom_numeric": InputType.CUSTOM_NUMERIC,
    "temperature": InputType.TEMPERATURE,
    "humidity": InputType.HUMIDITY,
    "illuminance": InputType.ILLUMINANCE,
    "co2": InputType.CO2,
    "lock": InputType.LOCK,
    "cover": InputType.COVER,
    "button": InputType.BUTTON,
    "power": InputType.POWER,
    "wifi_clients": InputType.WIFI_CLIENTS,
}


def _chunked(
    rows: list[dict[str, Any]], size: int = 5000
) -> Iterator[list[dict[str, Any]]]:
    """Split rows into batches for executemany inserts.

    Args:
        rows: Rows to split.
        size: Maximum batch size.

    Yields:
        Successive batches.
    """
    for index in range(0, len(rows), size):
        yield rows[index : index + size]


def write(
    config_dir: Path,
    profile: Profile,
    histories: Mapping[str, AreaHistory],
    *,
    entry_id: str,
    with_priors: bool = True,
) -> dict[str, int]:
    """Write generated history into the integration's database.

    Args:
        config_dir: The instance's configuration directory.
        profile: The profile being seeded.
        histories: Generated history, keyed by area slug.
        entry_id: The config entry id the rows belong to.
        with_priors: Also write the priors the generated history implies, so
            an instance looks trained without waiting for an analysis run.
            The pipeline recomputes them from the same intervals.

    Returns:
        Row counts per table, for reporting.
    """
    db_path = config_dir / ".storage" / DB_NAME
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = sa.create_engine(f"sqlite:///{db_path}")

    now = to_db_utc(dt_util.utcnow())
    counts: dict[str, int] = {}

    try:
        Base.metadata.create_all(engine)

        area_rows: list[dict[str, Any]] = []
        entity_rows: list[dict[str, Any]] = []
        interval_rows: list[dict[str, Any]] = []
        sample_rows: list[dict[str, Any]] = []
        prior_rows: list[dict[str, Any]] = []
        global_prior_rows: list[dict[str, Any]] = []

        for area in profile.areas:
            history = histories[area.slug]
            area_rows.append(
                {
                    "entry_id": entry_id,
                    "area_name": history.area_name,
                    "area_id": area.slug,
                    "purpose": area.purpose,
                    # Stored as a fraction, matching AreaConfig.threshold.
                    "threshold": aod.THRESHOLD / 100.0,
                    "adjacent_areas": [
                        slug
                        for slug in area.adjacent
                        if slug in {other.slug for other in profile.areas}
                    ],
                    "created_at": now,
                    "updated_at": now,
                }
            )

            for sensor in history.sensors:
                spec = CHANNELS[sensor.channel]
                input_type = INPUT_TYPES[sensor.channel]
                defaults = DEFAULT_TYPES[input_type]
                entity_rows.append(
                    {
                        "entry_id": entry_id,
                        "area_name": history.area_name,
                        "entity_id": sensor.entity_id,
                        "entity_type": input_type.value,
                        "weight": float(defaults["weight"]),
                        # The correlation the history was actually generated
                        # with, which is what analysis should rediscover.
                        "prob_given_true": (
                            sensor.observed_prob_given_true
                            if not spec.is_numeric
                            else float(defaults["prob_given_true"])
                        ),
                        "prob_given_false": (
                            sensor.observed_prob_given_false
                            if not spec.is_numeric
                            else float(defaults["prob_given_false"])
                        ),
                        "is_shared": False,
                        "shared_with_areas": None,
                        # A silent sensor last changed when monitoring
                        # began, so it reads as never triggered.
                        "last_updated": (
                            to_db_utc(history.start)
                            if sensor.fault == FAULT_SILENT
                            else now
                        ),
                        "created_at": now,
                        "is_decaying": False,
                        "decay_start": None,
                        "evidence": False,
                    }
                )

                interval_rows.extend(
                    {
                        "entry_id": entry_id,
                        "area_name": history.area_name,
                        "entity_id": sensor.entity_id,
                        "state": state,
                        "start_time": to_db_utc(run.start),
                        "end_time": to_db_utc(run.end),
                        "duration_seconds": run.seconds,
                        "aggregation_level": "raw",
                        "created_at": now,
                    }
                    for run, state in zip(
                        sensor.runs, run_states(spec, sensor), strict=True
                    )
                )

                for timestamp, value in sensor.samples:
                    sample_rows.append(
                        {
                            "entry_id": entry_id,
                            "area_name": history.area_name,
                            "entity_id": sensor.entity_id,
                            "timestamp": to_db_utc(timestamp),
                            "value": value,
                            "unit_of_measurement": spec.unit,
                            "state": str(value),
                            "created_at": now,
                        }
                    )

            if not with_priors:
                continue

            global_prior_rows.append(
                {
                    "entry_id": entry_id,
                    "area_name": history.area_name,
                    "prior_value": history.global_prior,
                    "calculation_date": now,
                    "data_period_start": to_db_utc(history.start),
                    "data_period_end": to_db_utc(history.end),
                    "total_occupied_seconds": history.occupied_seconds,
                    "total_period_seconds": history.total_seconds,
                    "interval_count": len(history.occupied),
                    "confidence": 0.9,
                    "calculation_method": "harness_seed",
                    "underlying_data_hash": None,
                    "created_at": now,
                    "updated_at": now,
                }
            )
            for weekday in range(7):
                for slot in range(SLOTS_PER_DAY):
                    total = history.slot_total_seconds.get((weekday, slot), 0.0)
                    if total <= 0:
                        continue
                    occupied = history.slot_occupied_seconds.get((weekday, slot), 0.0)
                    prior_rows.append(
                        {
                            "entry_id": entry_id,
                            "area_name": history.area_name,
                            "day_of_week": weekday,
                            "time_slot": slot,
                            "prior_value": occupied / total,
                            "data_points": int(total // 60),
                            "confidence": 0.9,
                            "last_calculation_date": now,
                            "sample_period_start": to_db_utc(history.start),
                            "sample_period_end": to_db_utc(history.end),
                            "calculation_method": "harness_seed",
                            "last_updated": now,
                        }
                    )

        with engine.begin() as connection:
            connection.execute(sa.delete(Metadata).where(Metadata.key == "db_version"))
            connection.execute(
                sa.insert(Metadata),
                [{"key": "db_version", "value": str(DB_SCHEMA_VERSION)}],
            )
            for table, rows in (
                (Areas, area_rows),
                (Entities, entity_rows),
                (Intervals, interval_rows),
                (NumericSamples, sample_rows),
                (Priors, prior_rows),
                (GlobalPriors, global_prior_rows),
            ):
                counts[table.__tablename__] = len(rows)
                for batch in _chunked(rows):
                    connection.execute(sa.insert(table), batch)
    finally:
        engine.dispose()

    return counts
