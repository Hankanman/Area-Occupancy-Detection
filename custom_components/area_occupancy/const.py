"""Constants and types for the Area Occupancy Detection integration."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Final, TypedDict

from homeassistant.components.lock import LockState
from homeassistant.const import (
    STATE_BUFFERING,
    STATE_CLOSED,
    STATE_CLOSING,
    STATE_IDLE,
    STATE_OFF,
    STATE_ON,
    STATE_OPEN,
    STATE_OPENING,
    STATE_PAUSED,
    STATE_PLAYING,
    STATE_STANDBY,
    Platform,
)

_LOGGER = logging.getLogger(__name__)

DOMAIN: Final = "area_occupancy"
PLATFORMS = [Platform.BINARY_SENSOR, Platform.NUMBER, Platform.SENSOR]

# Bundled Lovelace card, served by the integration itself (see async_setup).
# The URL carries the integration version as a cache-busting query string, so
# every release is a new cache key despite the long-lived cache headers.
FRONTEND_DIR: Final = "frontend"
FRONTEND_URL_BASE: Final = f"/{DOMAIN}/frontend"

# Sent once an entry is set up, so open pages follow a reload.
SIGNAL_LOADED: Final = f"{DOMAIN}_loaded"
# Sent when AOD's floor plan is saved, so open pages fetch it again (#937).
SIGNAL_PLAN_SAVED: Final = f"{DOMAIN}_plan_saved"
TIME_PRIORS_CARD_FILENAME: Final = "area-occupancy-time-priors-card.js"
# Registers the `aod` icon set the sidebar entry uses (#860).
ICONS_FILENAME: Final = "area-occupancy-icons.js"
FRONTEND_REGISTERED_KEY: Final = f"{DOMAIN}_frontend_registered"

# Device information
DEVICE_MANUFACTURER: Final = "Hankanman"
DEVICE_MODEL: Final = "Area Occupancy Detector"
DEVICE_SW_VERSION: Final = "2027.1.1-pre1"
# Oldest Home Assistant this release runs on; keep in step with hacs.json.
# The Marketplace enforces that file, but a manual install doesn't, so the
# package checks it on import (_ha_version.py) and the migration checks too.
MIN_HA_VERSION: Final = "2026.11.0"
# Config entry format. v19 moves each area out of the legacy CONF_AREAS list
# into its own config subentry (see migrations.py). Bumping this no longer
# costs anyone their learned history -- that is what DB_SCHEMA_VERSION below
# is for.
CONF_VERSION: Final = 21
CONF_VERSION_MINOR: Final = 0
# Version stamp of the SQLite schema, stored in the ``metadata`` table as
# ``db_version``. Deliberately independent of ``CONF_VERSION`` (the config
# entry format version): a config-entry migration must never cost users their
# learned history. Bump this ONLY for an incompatible SQLite schema change --
# ``db/maintenance.py::_ensure_schema_up_to_date`` deletes and recreates the
# whole database on mismatch.
#
# 18 -> 19: widened the aggregation/interval/numeric-sample unique constraints
# and grouping keys to include entry_id (#533) -- two config entries sharing a
# physical entity_id no longer collide. A genuine constraint change, not
# additive, so it does need the destructive recreate; an in-place ALTER isn't
# possible since the old constraint is narrower than the new one. This bump
# used to ride on CONF_VERSION, which is why decoupling the two mattered:
# without it this schema change would have silently not applied.
DB_SCHEMA_VERSION: Final = 19
HA_RECORDER_DAYS: Final = 10  # days

# Multi-area architecture constants
# Subentry type for a configured area. Since CONF_VERSION 19 each area is a
# config subentry of the single entry rather than an item in the CONF_AREAS
# list, which gives the integration page a native per-area list with its own
# reconfigure and delete. CONF_AREAS remains defined only so the v18 migration
# can read the old shape.
SUBENTRY_TYPE_AREA: Final = "area"

CONF_AREAS: Final = "areas"  # Legacy (<= v18) key holding the list of areas
ALL_AREAS_IDENTIFIER: Final = (
    "all_areas"  # Identifier for "All Areas" aggregation device
)

# Config flow action constants
CONF_ACTION_ADD_AREA: Final = "add_area"
CONF_ACTION_GLOBAL_SETTINGS: Final = "global_settings"
CONF_ACTION_MANAGE_PEOPLE: Final = "manage_people"
CONF_OPTION_PREFIX_AREA: Final = "area_"

# Configuration constants
# CONF_NAME removed - use CONF_AREA_ID instead
CONF_AREA_ID: Final = "area_id"
CONF_PURPOSE: Final = "purpose"
CONF_ADJACENT_AREAS: Final = (
    "adjacent_areas"  # JSON list of adjacent area_ids; consumed by AreaRelationships
)
CONF_MOTION_SENSORS: Final = "motion_sensors"
# Motion sensors whose coverage the room tracker should take as given,
# overriding what it learns (#767): partial covers a bed, a chair or a desk
# (its "off" isn't evidence the room is empty); whole room covers it all.
# Optional; absent means learned, so no migration is needed.
CONF_PARTIAL_COVERAGE_SENSORS: Final = "partial_coverage_sensors"
CONF_WHOLE_ROOM_SENSORS: Final = "whole_room_sensors"
CONF_MOTION_PROB_GIVEN_TRUE: Final = "motion_prob_given_true"
CONF_MOTION_PROB_GIVEN_FALSE: Final = "motion_prob_given_false"
CONF_MEDIA_DEVICES: Final = "media_devices"
CONF_APPLIANCES: Final = "appliances"
CONF_BUTTON_SENSORS: Final = "button_sensors"
CONF_BUTTON_PULSE_DURATION: Final = "button_pulse_duration"
CONF_ILLUMINANCE_SENSORS: Final = "illuminance_sensors"
CONF_HUMIDITY_SENSORS: Final = "humidity_sensors"
CONF_TEMPERATURE_SENSORS: Final = "temperature_sensors"
CONF_CO2_SENSORS: Final = "co2_sensors"
CONF_CO_SENSORS: Final = "co_sensors"
CONF_SOUND_PRESSURE_SENSORS: Final = "sound_pressure_sensors"
CONF_PRESSURE_SENSORS: Final = "pressure_sensors"
CONF_AIR_QUALITY_SENSORS: Final = "air_quality_sensors"
CONF_VOC_SENSORS: Final = "voc_sensors"
CONF_PM25_SENSORS: Final = "pm25_sensors"
CONF_PM10_SENSORS: Final = "pm10_sensors"
CONF_POWER_SENSORS: Final = "power_sensors"
CONF_WIFI_CLIENTS_SENSORS: Final = "wifi_clients_sensors"
CONF_DOOR_SENSORS: Final = "door_sensors"
CONF_DOOR_ACTIVE_STATE: Final = "door_active_state"
CONF_LOCK_SENSORS: Final = "lock_sensors"
CONF_LOCK_ACTIVE_STATE: Final = "lock_active_state"
CONF_WINDOW_SENSORS: Final = "window_sensors"
CONF_WINDOW_ACTIVE_STATE: Final = "window_active_state"
CONF_COVER_SENSORS: Final = "cover_sensors"
CONF_COVER_ACTIVE_STATES: Final = "cover_active_states"
CONF_APPLIANCE_ACTIVE_STATES: Final = "appliance_active_states"
# Custom entities (#531): unlike every other sensor type, these have no
# domain/device_class filter at all — the whole point is supporting
# entities today's typed sections reject (e.g. an MQTT/HASS.Agent sensor).
CONF_CUSTOM_BINARY_SENSORS: Final = "custom_binary_sensors"
CONF_CUSTOM_BINARY_ACTIVE_STATES: Final = "custom_binary_active_states"
CONF_CUSTOM_NUMERIC_SENSORS: Final = "custom_numeric_sensors"
CONF_CUSTOM_NUMERIC_ACTIVE_MIN: Final = "custom_numeric_active_min"
CONF_CUSTOM_NUMERIC_ACTIVE_MAX: Final = "custom_numeric_active_max"
CONF_THRESHOLD: Final = "threshold"
CONF_DECAY_ENABLED: Final = "decay_enabled"
CONF_DECAY_HALF_LIFE: Final = "decay_half_life"
CONF_MEDIA_ACTIVE_STATES: Final = "media_active_states"
CONF_MOTION_TIMEOUT: Final = "motion_timeout"
CONF_MIN_PRIOR_OVERRIDE: Final = "min_prior_override"
CONF_EXCLUDE_FROM_ALL_AREAS: Final = "exclude_from_all_areas"
# A room with one way in stays occupied while its door is shut (#558).
CONF_CLOSED_DOOR_HOLD: Final = "closed_door_hold"
CONF_SLEEP_START: Final = "sleep_start"
CONF_SLEEP_END: Final = "sleep_end"
CONF_HEALTH_ENABLED: Final = "health_enabled"
# Optional boolean entity that is on while the household is away (#485). Set,
# it replaces person tracking and ``zone.home`` as the source for away mode.
CONF_AWAY_MODE_ENTITY: Final = "away_mode_entity"

# People configuration constants
CONF_PEOPLE: Final = "people"
CONF_PERSON_ENTITY: Final = "person_entity"
CONF_PERSON_SLEEP_SENSOR: Final = "sleep_confidence_sensor"
CONF_PERSON_SLEEP_SENSORS: Final = "sleep_sensors"
CONF_PERSON_SLEEP_AREA: Final = "sleep_area_id"
CONF_PERSON_CONFIDENCE_THRESHOLD: Final = "confidence_threshold"
CONF_PERSON_DEVICE_TRACKER: Final = "device_tracker"


# Configured Weights
CONF_WEIGHT_SLEEP: Final = "weight_sleep"
CONF_WEIGHT_MOTION: Final = "weight_motion"
CONF_WEIGHT_MEDIA: Final = "weight_media"
CONF_WEIGHT_APPLIANCE: Final = "weight_appliance"
CONF_WEIGHT_BUTTON: Final = "weight_button"
CONF_WEIGHT_DOOR: Final = "weight_door"
CONF_WEIGHT_LOCK: Final = "weight_lock"
CONF_WEIGHT_WINDOW: Final = "weight_window"
CONF_WEIGHT_COVER: Final = "weight_cover"
CONF_WEIGHT_ENVIRONMENTAL: Final = "weight_environmental"
CONF_WEIGHT_POWER: Final = "weight_power"
CONF_WEIGHT_WIFI_CLIENTS: Final = "weight_wifi_clients"
CONF_WEIGHT_CUSTOM_BINARY: Final = "weight_custom_binary"
CONF_WEIGHT_CUSTOM_NUMERIC: Final = "weight_custom_numeric"

# Default values
DEFAULT_THRESHOLD: Final = 50.0
DEFAULT_PURPOSE: Final = "social"  # Default area purpose
DEFAULT_DECAY_ENABLED: Final = True
DEFAULT_DECAY_HALF_LIFE: Final = 0  # 0 means "use purpose value"
DEFAULT_DOOR_ACTIVE_STATE: Final = STATE_OPEN
DEFAULT_LOCK_ACTIVE_STATE: Final = LockState.UNLOCKED
DEFAULT_WINDOW_ACTIVE_STATE: Final = STATE_OPEN
DEFAULT_MEDIA_ACTIVE_STATES: Final[list[str]] = [STATE_PLAYING, STATE_PAUSED]
DEFAULT_APPLIANCE_ACTIVE_STATES: Final[list[str]] = [STATE_ON, STATE_STANDBY]
DEFAULT_COVER_ACTIVE_STATES: Final[list[str]] = [STATE_OPENING, STATE_CLOSING]
DEFAULT_CUSTOM_BINARY_ACTIVE_STATES: Final[list[str]] = [STATE_ON]
DEFAULT_CUSTOM_NUMERIC_ACTIVE_MIN: Final = 1.0
DEFAULT_CUSTOM_NUMERIC_ACTIVE_MAX: Final = 1000000.0
DEFAULT_NAME: Final = "Area Occupancy"
# 90 s bridges the gaps between a PIR's pulses during one visit (live PIR
# medians 65-112 s); 300 s mostly added phantom time after people left.
DEFAULT_MOTION_TIMEOUT: Final = 90
# Half-life of a presence sensor's (mmWave's) evidence once it turns off:
# it held "on" while someone was there, so off is the room emptying (#697).
# First-pass value, chosen and measured on the dev harness only (bathroom
# clear lag 18 -> 10 min, no lost recall); retune from real homes.
PRESENCE_RELEASE_HALF_LIFE: Final = 60.0
# The default before CONF_VERSION 20, migrated to the new one (#604).
LEGACY_DEFAULT_MOTION_TIMEOUT: Final = 300
DEFAULT_MOTION_PROB_GIVEN_TRUE: Final = 0.95  # Matches DEFAULT_TYPES[InputType.MOTION]
DEFAULT_MOTION_PROB_GIVEN_FALSE: Final = (
    0.005  # Matches DEFAULT_TYPES[InputType.MOTION]
)
DEFAULT_MIN_PRIOR_OVERRIDE: Final = 0.0  # 0.0 = disabled by default
DEFAULT_EXCLUDE_FROM_ALL_AREAS: Final = False
DEFAULT_SLEEP_START: Final = "23:00:00"
DEFAULT_SLEEP_END: Final = "07:00:00"
DEFAULT_HEALTH_ENABLED: Final = True
SENSOR_HEALTH_IGNORE_STORE_KEY: Final = f"{DOMAIN}.sensor_health_ignores"
SENSOR_HEALTH_IGNORE_STORE_VERSION: Final = 1
DEFAULT_SLEEP_CONFIDENCE_THRESHOLD: Final = 75
SLEEP_PRESENCE_HALF_LIFE: Final = (
    7200  # 2 hour half-life for sleep (persistent presence)
)

# Database recovery defaults
DEFAULT_ENABLE_AUTO_RECOVERY: Final = True
DEFAULT_MAX_RECOVERY_ATTEMPTS: Final = 3
DEFAULT_ENABLE_PERIODIC_BACKUPS: Final = True
DEFAULT_BACKUP_INTERVAL_HOURS: Final = 24

# Default weights. These are authoritative: config Weights always pass
# them as config_weight, so the "weight" values in DEFAULT_TYPES
# (data/entity_type.py) are fallback-only and effectively shadowed.
# Media intentionally differs there (0.85) — do not "align" either value
# without a deliberate, tested decision.
DEFAULT_WEIGHT_MOTION: Final = 1.0  # Full weight for ground truth sensors
DEFAULT_WEIGHT_MEDIA: Final = 0.7
DEFAULT_WEIGHT_APPLIANCE: Final = 0.4
DEFAULT_WEIGHT_BUTTON: Final = 0.7
DEFAULT_BUTTON_PULSE_DURATION: Final = 5
DEFAULT_WEIGHT_DOOR: Final = 0.3
DEFAULT_WEIGHT_LOCK: Final = 0.3
DEFAULT_WEIGHT_WINDOW: Final = 0.2
DEFAULT_WEIGHT_COVER: Final = (
    0.5  # Covers (blinds/shades) being operated is strong activity signal
)
DEFAULT_WEIGHT_ENVIRONMENTAL: Final = 0.1
DEFAULT_WEIGHT_POWER: Final = 0.3
DEFAULT_WEIGHT_WIFI_CLIENTS: Final = (
    0.35  # Matches DEFAULT_TYPES[InputType.WIFI_CLIENTS]
)
DEFAULT_WEIGHT_CUSTOM_BINARY: Final = (
    0.4  # Matches DEFAULT_TYPES[InputType.CUSTOM_BINARY]
)
DEFAULT_WEIGHT_CUSTOM_NUMERIC: Final = (
    0.3  # Matches DEFAULT_TYPES[InputType.CUSTOM_NUMERIC]
)

# Activity occupancy boost constants (logit-space magnitudes)
ACTIVITY_BOOST_HIGH: Final[float] = 1.5  # Showering, bathing, sleeping
ACTIVITY_BOOST_STRONG: Final[float] = 1.2  # Watching TV
ACTIVITY_BOOST_MODERATE: Final[float] = 1.0  # Cooking, working
ACTIVITY_BOOST_MILD: Final[float] = 0.8  # Listening to music, eating
# The boost fades in over this many logits above the occupancy threshold, so it
# is zero at the threshold and full strength from here up. Without the fade the
# boost vanished all at once when the sensor-only probability crossed the
# threshold (a 26 point drop in one step on a live Bathroom).
ACTIVITY_BOOST_FADE_LOGIT: Final[float] = 1.0

# Safety bounds
MIN_PROBABILITY: Final = 0.01
MAX_PROBABILITY: Final = 0.99
# How much of the environmental channel's logit is added to presence's
# (utils.combined_probability): environmental readings support, never drive.
ENVIRONMENTAL_DAMPING: Final = 0.2

# Lowest probability a single fully active ground-truth sensor (motion, sleep)
# at full weight implies, whatever the area's prior. The fixed logit
# contribution (prob_given_true x strength_multiplier = 2.85 for default
# motion) cannot overcome a prior below ~5.5%, so realistic learned priors
# (a kitchen occupied 2% of the day) left motion unable to reach the
# threshold at all. The floor is applied in logit space, so decay still
# fades it smoothly; areas whose prior already clears it are unchanged.
GROUND_TRUTH_ACTIVE_FLOOR: Final[float] = 0.75

# How long, in half-lives of the sensor's decay, one ground-truth sensor at
# full weight holds its area above the occupancy threshold after it goes
# quiet, whatever the prior. The 75% floor alone crossed a 50% threshold after
# a third of a half-life in a 2.5%-prior bathroom (~170 s of a 450 s half-life),
# so the purpose half-life said nothing about how long a shower stays lit.
# One half-life makes it the hold time: rooms that already hold longer, as a
# 30%-prior room does (~1.75 half-lives), are unchanged.
GROUND_TRUTH_HOLD_HALF_LIVES: Final[float] = 1.0

# 2026.11.1's repair announcing Wasp in Box's removal. Wasp in Box 2.0
# (#705) made it an upgrade instead, so setup clears any left behind.
WASP_IN_BOX_DEPRECATION_ISSUE: Final = "wasp_in_box_deprecated"
# Home Assistant's Home zone: its state counts the person entities at home
# (#485, inactivity alerts pause while it is 0).
HOME_ZONE_ENTITY_ID: Final = "zone.home"
# Domains the away-mode entity can come from: anything with an on/off state
# that a person flips (a vacation toggle) or a template derives.
AWAY_MODE_ENTITY_DOMAINS: Final[tuple[str, ...]] = (
    "input_boolean",
    "binary_sensor",
    "switch",
)

MIN_PRIOR: Final[float] = 0.01
MAX_PRIOR: Final[float] = 0.99
MIN_WEIGHT: Final[float] = 0.01
MAX_WEIGHT: Final[float] = 0.99

# Margin kept between a prior *floor* (purpose min_prior, min_prior_override)
# and the area's occupancy threshold. Floors alone must not be able to
# hold an area above the threshold with no active evidence — see issue #435.
PRIOR_FLOOR_THRESHOLD_MARGIN: Final[float] = 0.01

# The away prior an area starts from while the house is away (#584), before
# it has learned its own (data/away.py). With it, one active motion sensor
# (its hold floor scales with the prior) still reads ~99%; a TV left
# playing reads ~3%.
AWAY_PRIOR: Final[float] = 0.01

# Time Prior Bounds
TIME_PRIOR_MIN_BOUND: Final[float] = 0.03
TIME_PRIOR_MAX_BOUND: Final[float] = 0.9

# Weeks of the area's global prior mixed into every weekly slot before it is
# used. A slot with one week of history is one afternoon, and on its own it
# lands on a bound (0.9 or 0.03) and swings the live prior across the
# threshold; with two pseudo-weeks it moves a third of the way, and after
# eight weeks the slot's own data carries 80% of the weight.
TIME_PRIOR_PSEUDO_WEEKS: Final[float] = 2.0

# Minimum observation span (wall-clock time since the earliest ground-truth
# data point for an area's *current* motion/sleep/media sensors — occupied
# or not) required before the global prior is trusted. Below this span the
# occupied/elapsed ratio is dominated by sampling noise (e.g. a single short
# occupied interval minutes after a sensor swap or "Reset learning" computes
# occupied/elapsed ~= 1.0, which clamps to MAX_PRIOR every time — issue
# #520 Bug B). 25h mirrors ``PRIOR_RECALCULATION_STALE_THRESHOLD`` in data/health.py: both
# describe "one full day plus buffer for a missed hourly analysis cycle" for
# data fed by the same occupied-intervals pipeline, so reusing the value
# keeps the two thresholds conceptually aligned instead of introducing an
# unrelated second magic number.
PRIOR_WARMUP_MIN_SPAN_HOURS: Final[float] = 25.0

# Adjacent-areas / transition learning tunables (Phase 3 of feat/adjacent-areas).
# First-pass values; tune from real data once Phase 3 is collecting transitions.

# Max gap between an area's interval ending and the next area's starting
# to count as a transition between them.
ADJACENCY_TRANSITION_WINDOW_S: Final[int] = 60

# Half-life for exponential recency decay applied to transition counts
# each pipeline run (so the model adapts to changing household patterns).
ADJACENCY_RECENCY_HALF_LIFE_DAYS: Final[int] = 30

# How far back to look for the recent-history slots used to build the
# two-step trajectory feeding the Bayesian boost.
ADJACENCY_TRAJECTORY_WINDOW_S: Final[int] = 300

# Smoothing fallback thresholds for the per-chain, per-time-bucket lookup.
# Higher levels require more observations before they are trusted.
ADJACENCY_N_SPECIFIC: Final[int] = 5  # specific 2-hop chain at exact hour-of-week
ADJACENCY_N_HOUR: Final[int] = 20  # day-collapsed (just hour-of-day)
ADJACENCY_N_CHAIN: Final[int] = 50  # chain un-bucketed
ADJACENCY_N_PAIR: Final[int] = 20  # 1-hop pair un-bucketed

# Default prior probabilities
# (Per-type probabilities/priors live in data/entity_type.py DEFAULT_TYPES.)
DEFAULT_TIME_PRIOR: Final[float] = 0.5

# Helper constants
ROUNDING_PRECISION: Final = 2
CONF_SENSOR_PRECISION: Final = "sensor_precision"
DEFAULT_SENSOR_PRECISION: Final = ROUNDING_PRECISION

# Performance optimization constants
DEFAULT_LOOKBACK_DAYS: Final = 60  # Days of interval data to load for analysis
# Gaps in a motion sensor's recorded history shorter than this still count
# as observed when learning priors (#574): restarts and dropped sub-5 s rows
# leave seconds-to-minutes gaps that aren't outages.
OBSERVED_GAP_TOLERANCE_SECONDS: Final = 600
DEFAULT_CACHE_TTL_SECONDS: Final = 3600  # Cache TTL for occupied intervals (1 hour)
RETENTION_DAYS: Final = 365  # Days to retain interval data before pruning

# Database interval filtering
MIN_INTERVAL_SECONDS: Final = 5  # Exclude intervals shorter than 5 seconds
MAX_INTERVAL_SECONDS: Final = (
    46800  # Exclude intervals longer than 13 hours (13 * 3600)
)

# Database retention and aggregation constants
# Raw data retention (before aggregation)
RETENTION_RAW_INTERVALS_DAYS: Final = 28  # Days to keep raw intervals
RETENTION_RAW_NUMERIC_SAMPLES_DAYS: Final = 7  # Days to keep raw numeric samples

# Aggregation retention periods
RETENTION_DAILY_AGGREGATES_DAYS: Final = 28  # Days to keep daily aggregates
RETENTION_WEEKLY_AGGREGATES_DAYS: Final = 56  # Days to keep weekly aggregates
RETENTION_MONTHLY_AGGREGATES_YEARS: Final = (
    5  # Years to keep monthly aggregates (indefinite for trends)
)
RETENTION_HOURLY_NUMERIC_DAYS: Final = 30  # Days to keep hourly numeric aggregates
RETENTION_WEEKLY_NUMERIC_YEARS: Final = (
    3  # Years to keep weekly numeric aggregates for seasonal analysis
)

# ────────────────────────────────────── Database Constants ───────────────────────────

# Database filename
DB_NAME: Final = "area_occupancy.db"
# The throwaway copy the upgrade seeds the statistics from, beside it in .storage
# (database_seed, #721).
SEED_DB_NAME: Final = "area_occupancy.seed.db"

# States to exclude from intervals
INVALID_STATES: Final = {"unknown", "unavailable", None, "", "NaN"}

# Database default values
DEFAULT_AREA_PRIOR: Final = 0.15
DEFAULT_ENTITY_WEIGHT: Final = 0.85
DEFAULT_ENTITY_PROB_GIVEN_TRUE: Final = 0.8
DEFAULT_ENTITY_PROB_GIVEN_FALSE: Final = 0.05

# Aggregation period types
AGGREGATION_PERIOD_HOURLY: Final = "hourly"
AGGREGATION_PERIOD_DAILY: Final = "daily"
AGGREGATION_PERIOD_WEEKLY: Final = "weekly"
AGGREGATION_PERIOD_MONTHLY: Final = "monthly"
AGGREGATION_PERIOD_YEARLY: Final = "yearly"
AGGREGATION_LEVEL_RAW: Final = "raw"

# Correlation analysis constants
# Minimum samples needed for reliable correlation
# --- Trust score (#499, shadow mode) ---
# Rolling tick-buffer depth per area: 8640 = ~24h *if* ticks landed
# exactly on the 10s decay cadence. In practice evidence-triggered
# refreshes add extra ticks between decay ticks, so busy areas cover
# less than 24h of wall-clock time; see metrics.py's time-weighting for
# why that no longer biases the accuracy stats computed from it.
ACCURACY_TICK_BUFFER_MAXLEN: Final = 8640
# Hours of tick history scored against ground truth each analysis cycle.
ACCURACY_WINDOW_HOURS: Final = 24

# Longest gap between two ticks that the per-tick learners still credit
# to the earlier tick's state. Ticks come every DECAY_INTERVAL seconds, so
# a longer gap means Home Assistant was stopped or stalled, and nothing is
# known about that time.
MAX_TICK_GAP_SECONDS: Final = 60.0

# --- Stores retired in 2026.12.1 (#745) ---
# The online prior (#500) and the shadow likelihoods (#603) duplicated what
# the statistics learn live. The shadow fusion learner's weights were learned
# on the wrong model (#501) and start again under a new key. The sojourn
# learner, presence continuity (#558) and the showering stretch (#676) were
# superseded by the room tracker (#743), which holds a still person, a shut
# door and a shower by modelling the room. Their Stores are deleted at
# startup and on entry removal: (version, key prefix).
RETIRED_STORES: Final[tuple[tuple[int, str], ...]] = (
    (2, f"{DOMAIN}.online_prior"),
    (1, f"{DOMAIN}.likelihood_shadow"),
    (1, f"{DOMAIN}.fusion"),
    (1, f"{DOMAIN}.sojourn"),
    (1, f"{DOMAIN}.sojourn_learner"),
    (1, f"{DOMAIN}.continuity"),
    (1, f"{DOMAIN}.shower_shadow"),
)

# --- Accuracy history (#499, shadow mode) ---
# The tick window is in memory and restarts with Home Assistant, so each
# hour's ticks are folded into a per-day tally of seconds that is persisted
# and can be pooled over a month. v2 (2026.11.1-pre3): tallies replace the daily rate snapshots.
ACCURACY_STORE_VERSION: Final = 2
ACCURACY_STORE_KEY_PREFIX: Final = f"{DOMAIN}.accuracy"
ACCURACY_HISTORY_DAYS: Final = 90
# Days pooled into the headline accuracy figure in diagnostics.
ACCURACY_SUMMARY_DAYS: Final = 30

# --- Live ground truth (#603): the label every learner trains against ---
GROUND_TRUTH_STORE_VERSION: Final = 1
GROUND_TRUTH_STORE_KEY_PREFIX: Final = f"{DOMAIN}.ground_truth"

# --- Area devices placed in their Home Assistant area (#966) ---
DEVICE_AREA_STORE_VERSION: Final = 1
DEVICE_AREA_STORE_KEY_PREFIX: Final = f"{DOMAIN}.device_areas"

# --- Closed-door hold (#558) ---
DOOR_HOLD_STORE_VERSION: Final = 1
DOOR_HOLD_STORE_KEY_PREFIX: Final = f"{DOMAIN}.door_hold"

# --- Shadow area transitions without the database (#603) ---
TRANSITION_SHADOW_STORE_VERSION: Final = 1
TRANSITION_SHADOW_STORE_KEY_PREFIX: Final = f"{DOMAIN}.transition_shadow"
# Largest gap in any next-room share that counts as agreeing.
TRANSITION_DIFF_TOLERANCE: Final = 0.1

# --- The Occupancy page's floor plan ---
# The home's plan in NeonPlan 3D's building format (#929, data/floor_plan.py):
# the page's own layout, not area config (no options flow reads it).
# Version 1 kept a rectangle in centimetres per area.
FLOOR_PLAN_STORE_VERSION: Final = 2
FLOOR_PLAN_STORE_KEY: Final = f"{DOMAIN}.floor_plan"

# --- Tags: the household's account of a period in an area (#773) ---
# Reference data for scoring; never area config and never the live state.
TAGS_STORE_VERSION: Final = 1
TAGS_STORE_KEY: Final = f"{DOMAIN}.tags"

# --- The room tracker (#743, data/room_tracker.py) ---
# Each area's tracker: its recent steps and its own fitted values.
ROOM_TRACKER_STORE_VERSION: Final = 1
ROOM_TRACKER_STORE_KEY_PREFIX: Final = f"{DOMAIN}.room_tracker"
# Its history is the largest thing the integration keeps, so it is written
# at most this often (and at shutdown), not on every periodic save.
ROOM_TRACKER_SAVE_INTERVAL_SECONDS: Final = 3600.0
# Each area refits its own values this often, one area at a time.
ROOM_TRACKER_ADAPT_INTERVAL_SECONDS: Final = 86400.0
# An engaged area stays occupied until its probability falls below this
# (it switches on at the threshold): the clear level until the learned
# threshold (#499) has learned the area's own. 0.03 rather than 0.05: on the
# harness it cut false clears by about a quarter (kitchens most, where
# someone stands still while the next room is busy) for about 1 point of
# accuracy, keeping every household ahead of decay on all three measures.
ROOM_TRACKER_CLEAR_DEFAULT: Final = 0.03
#: Days of recorder history the backfill service replays by default (the
#: recorder's own default keep), and the most it will (the tracker's).
ROOM_TRACKER_BACKFILL_DAYS: Final = 10
ROOM_TRACKER_BACKFILL_MAX_DAYS: Final = 14

# --- Away mode lowering occupancy (#584) ---
# Each area's learned away prior. The key keeps its shadow-era name so the
# away time recorded in shadow mode carries over.
AWAY_STORE_VERSION: Final = 1
AWAY_STORE_KEY_PREFIX: Final = f"{DOMAIN}.away_shadow"
# People moving about end "away" until this long after the last motion:
# phones notice an arrival late, and guests have no phone at all.
AWAY_MOTION_GRACE_SECONDS: Final = 1800.0
# Motion in two different areas within this long counts as people moving
# about: someone arriving crosses the hall into a room, a cat mostly
# settles in one place.
AWAY_MOTION_PAIR_SECONDS: Final = 300.0
# How much away time the fixed AWAY_PRIOR counts for when it's blended
# with an area's learned away prior: a day, so a single outing barely
# moves it and a few weeks of outings decide it.
AWAY_PRIOR_PSEUDO_SECONDS: Final = 86400.0

# --- House-wide context (#690) ---
# All three are chosen on the harness's family profile (14 days, false
# sources); none is validated on a real home's recorder yet. The 2026.12.1
# pre-release soak is that field check.
#
# How much observed time the area's overall share counts for when a cell's
# share is blended with it: twelve hours, so a context moves the prior far
# only once the area has spent many hours in it. Harness: four hours let
# bedroom contexts with mislabelled sleepers swing too hard.
CONTEXT_PSEUDO_SECONDS: Final = 43200.0
# Counted time an area needs before context adjusts its prior at all: a
# day, so a new install (or a new area) reads exactly as without it. A
# design choice for cold start rather than a tuned value.
CONTEXT_MIN_OBSERVED_SECONDS: Final = 86400.0
# Largest logit offset context can give a prior (about a 2.7× change in
# the odds), however lopsided a cell's history. Harness: ±2 let a bedroom's
# night context hold it occupied. A raise is also stopped short of the
# area's threshold (coordinator.prior_in_force).
CONTEXT_MAX_LOGIT: Final = 1.0

# --- Learned sensor fusion (#501) ---
# Per-entry learned-weight state. A new key in 2026.12.1: the shadow
# learner's Store ({DOMAIN}.fusion, retired above) trained against the
# prior alone, without motion, so its weights don't carry over.
FUSION_STORE_VERSION: Final = 1
FUSION_STORE_KEY_PREFIX: Final = f"{DOMAIN}.learned_fusion"
# One gradient pass per hourly analysis cycle over a ~24h tick window;
# the small rate + L2 anchor keep a day's batch from swinging a weight
# far from its configured value without sustained evidence.
FUSION_LEARNING_RATE: Final = 0.05
FUSION_L2: Final = 0.01
# Ticks observed for an area before learned weights are reported or scored
# (~3h at the 10s cadence).
FUSION_MIN_SAMPLES: Final = 1000
# Ticks of evidence at which a sensor's weight sits halfway between its
# configured and learned values: a day of the sensor being active. Its
# weight is configured + n/(n + this) × (learned − configured).
FUSION_SHRINK_SAMPLES: Final = 8640
# The gate: an area uses its learned weights only while its latest days of
# out-of-sample scoring say they do no worse than the configured weights.
# Days pooled, and the scored time needed before it can open.
FUSION_GATE_DAYS: Final = 14
FUSION_GATE_MIN_SECONDS: Final = 7 * 86400.0
# How much worse the learned weights' calibration error may be while they
# match or beat the configured weights' agreement.
FUSION_GATE_ECE_TOLERANCE: Final = 0.01

MIN_CORRELATION_SAMPLES: Final = 50
# Minimum confidence for correlation to be considered significant
CORRELATION_CONFIDENCE_THRESHOLD: Final = 0.7
# Strong correlation threshold (absolute value)
CORRELATION_STRONG_THRESHOLD: Final = 0.7
# Moderate correlation threshold (absolute value)
CORRELATION_MODERATE_THRESHOLD: Final = 0.4
# Weak correlation threshold (absolute value)
CORRELATION_WEAK_THRESHOLD: Final = 0.15

# Global prior retention
# Number of historical global prior calculations to keep
GLOBAL_PRIOR_HISTORY_COUNT: Final = 15

# Correlation retention
# Number of months of correlation history to keep per sensor
CORRELATION_MONTHS_TO_KEEP: Final = 24

# Coordinator timer intervals
DECAY_INTERVAL: Final = 10  # seconds
ANALYSIS_INTERVAL: Final = 3600  # seconds (1 hour)
SAVE_INTERVAL: Final = 600  # seconds (10 minutes) - periodic database save interval


########################################################
# Virtual sensor constants
########################################################

# Entity naming
NAME_WASP_IN_BOX: Final = "Wasp in Box"
NAME_SLEEP_PRESENCE: Final = "Sleeping"

# Configuration keys. Wasp in Box 2.0 (#705): ``closed_door_hold`` is the
# switch (shown as Wasp in Box) and ``wasp_max_duration`` the hold's limit.
# ``wasp_enabled`` survives only as the set_area_option alias and as the
# value the v21 migration copies; the retired keys are dropped by it.
CONF_WASP_ENABLED: Final = "wasp_enabled"
CONF_WASP_MAX_DURATION: Final = "wasp_max_duration"
RETIRED_WASP_KEYS: Final[tuple[str, ...]] = (
    "wasp_motion_timeout",
    "wasp_weight",
    "wasp_verification_delay",
)

# Default values
DEFAULT_WASP_MAX_DURATION: Final = 3600  # 1 hour in seconds

# Attributes
ATTR_DOOR_STATE: Final = "door_state"
ATTR_HELD_SINCE: Final = "held_since"
ATTR_MOTION_STATE: Final = "motion_state"
ATTR_LAST_MOTION_TIME: Final = "last_motion_time"
ATTR_LAST_DOOR_TIME: Final = "last_door_time"
ATTR_MOTION_TIMEOUT: Final = "motion_timeout"
ATTR_WASP_MAX_DURATION: Final = "wasp_max_duration"
ATTR_LAST_OCCUPIED_TIME: Final = "last_occupied_time"
ATTR_OCCUPIED_SINCE: Final = "occupied_since"
ATTR_VACANT_SINCE: Final = "vacant_since"
ATTR_MAX_DURATION: Final = "max_duration"
ATTR_VERIFICATION_DELAY: Final = "verification_delay"
ATTR_VERIFICATION_PENDING: Final = "verification_pending"

# Sleep Presence attributes
ATTR_SLEEP_CONFIDENCE: Final = "sleep_confidence"
ATTR_SLEEP_SENSORS: Final = "sleep_sensors"
ATTR_PERSON_STATE: Final = "person_state"
ATTR_SLEEP_THRESHOLD: Final = "sleep_threshold"
ATTR_PEOPLE_SLEEPING: Final = "people_sleeping"
ATTR_PEOPLE_DETAILS: Final = "people"
ATTR_PERSON_NAME: Final = "name"
ATTR_PERSON_SLEEPING: Final = "sleeping"


# ────────────────────────────────────── State Mapping ───────────────────────────


@dataclass
class StateOption:
    """Represents a state option with its value and friendly name."""

    value: str
    name: str
    icon: str | None = None


class PlatformStates(TypedDict):
    """Type for platform states configuration."""

    options: list[StateOption]
    default: str


# Door states configuration
# Includes transitional states for garage doors and motorized covers
DOOR_STATES: Final[PlatformStates] = {
    "options": [
        StateOption(STATE_OPEN, "Open", "mdi:door-open"),
        StateOption(STATE_OPENING, "Opening", "mdi:door-open"),
        StateOption(STATE_CLOSED, "Closed", "mdi:door"),
        StateOption(STATE_CLOSING, "Closing", "mdi:door"),
    ],
    "default": STATE_OPEN,
}

# Lock states configuration
# All states from homeassistant.components.lock.LockState. Transitional
# locking/unlocking states are omitted (too fleeting to be useful as a
# configured active state); jammed and open are kept as operationally
# meaningful.
LOCK_STATES: Final[PlatformStates] = {
    "options": [
        StateOption(LockState.UNLOCKED, "Unlocked", "mdi:lock-open-variant"),
        StateOption(LockState.LOCKED, "Locked", "mdi:lock"),
        StateOption(LockState.OPEN, "Open", "mdi:lock-open"),
        StateOption(LockState.JAMMED, "Jammed", "mdi:lock-alert"),
    ],
    "default": LockState.UNLOCKED,
}

# Window states configuration
# Includes transitional states for motorized blinds/shades
WINDOW_STATES: Final[PlatformStates] = {
    "options": [
        StateOption(STATE_OPEN, "Open", "mdi:window-open"),
        StateOption(STATE_OPENING, "Opening", "mdi:window-open"),
        StateOption(STATE_CLOSED, "Closed", "mdi:window-closed"),
        StateOption(STATE_CLOSING, "Closing", "mdi:window-closed"),
    ],
    "default": STATE_OPEN,
}

# Media player states configuration
# All states from homeassistant.components.media_player.MediaPlayerState
MEDIA_STATES: Final[PlatformStates] = {
    "options": [
        StateOption(STATE_PLAYING, "Playing", "mdi:play"),
        StateOption(STATE_PAUSED, "Paused", "mdi:pause"),
        StateOption(STATE_BUFFERING, "Buffering", "mdi:timer-sand"),
        StateOption(STATE_IDLE, "Idle", "mdi:sleep"),
        StateOption(STATE_STANDBY, "Standby", "mdi:power-sleep"),
        StateOption(STATE_ON, "On", "mdi:power"),
        StateOption(STATE_OFF, "Off", "mdi:power-off"),
    ],
    "default": STATE_PLAYING,
}

# Appliance states configuration
APPLIANCE_STATES: Final[PlatformStates] = {
    "options": [
        StateOption(STATE_ON, "On", "mdi:power"),
        StateOption(STATE_OFF, "Off", "mdi:power-off"),
        StateOption(STATE_STANDBY, "Standby", "mdi:power-sleep"),
    ],
    "default": STATE_ON,
}

# Custom binary sensor states configuration. Starting suggestions only —
# the selector allows custom_value, since a custom entity's actual states
# (e.g. an MQTT/HASS.Agent sensor) are unknown ahead of time (#531).
CUSTOM_STATES: Final[PlatformStates] = {
    "options": [
        StateOption(STATE_ON, "On", "mdi:power"),
        StateOption(STATE_OFF, "Off", "mdi:power-off"),
    ],
    "default": STATE_ON,
}

# Cover states configuration (blinds, shades, garage doors, shutters)
# All states from homeassistant.components.cover.CoverState
COVER_STATES: Final[PlatformStates] = {
    "options": [
        StateOption(STATE_OPENING, "Opening", "mdi:blinds-open"),
        StateOption(STATE_CLOSING, "Closing", "mdi:blinds"),
        StateOption(STATE_OPEN, "Open", "mdi:blinds-open"),
        StateOption(STATE_CLOSED, "Closed", "mdi:blinds"),
    ],
    "default": STATE_OPENING,
}

# Motion sensor states configuration
MOTION_STATES: Final[PlatformStates] = {
    "options": [
        StateOption(STATE_ON, "Active", "mdi:motion-sensor"),
        StateOption(STATE_OFF, "Inactive", "mdi:motion-sensor-off"),
    ],
    "default": STATE_ON,
}


def get_state_options(platform_type: str) -> PlatformStates:
    """Get state options for a given platform type."""
    platform_map = {
        "door": DOOR_STATES,
        "lock": LOCK_STATES,
        "window": WINDOW_STATES,
        "cover": COVER_STATES,
        "media": MEDIA_STATES,
        "appliance": APPLIANCE_STATES,
        "motion": MOTION_STATES,
        "custom": CUSTOM_STATES,
    }
    return platform_map.get(platform_type, MOTION_STATES)


def get_state_icon(platform_type: str, state: str) -> str | None:
    """Get the icon for a state in a given platform type."""
    states = get_state_options(platform_type)
    for option in states["options"]:
        if option.value == state:
            return option.icon
    return None


def get_default_state(platform_type: str) -> str:
    """Get the default state for a given platform type."""
    states = get_state_options(platform_type)
    return states["default"]


# Sensor type string -> InputType mapping (alphabetized).
# Lazy-loaded to avoid circular imports with data.entity_type.
_sensor_type_mapping: dict[str, Any] | None = None


def get_sensor_type_mapping() -> dict[str, Any]:
    """Get sensor type mapping, building lazily to avoid circular imports."""
    global _sensor_type_mapping  # noqa: PLW0603
    if _sensor_type_mapping is None:
        from .data.entity_type import InputType  # noqa: PLC0415

        _sensor_type_mapping = {
            "air_quality": InputType.AIR_QUALITY,
            "appliance": InputType.APPLIANCE,
            "button": InputType.BUTTON,
            "co": InputType.CO,
            "co2": InputType.CO2,
            "cover": InputType.COVER,
            "custom_binary": InputType.CUSTOM_BINARY,
            "custom_numeric": InputType.CUSTOM_NUMERIC,
            "door": InputType.DOOR,
            "humidity": InputType.HUMIDITY,
            "illuminance": InputType.ILLUMINANCE,
            "lock": InputType.LOCK,
            "media": InputType.MEDIA,
            "motion": InputType.MOTION,
            "pm10": InputType.PM10,
            "pm25": InputType.PM25,
            "power": InputType.POWER,
            "pressure": InputType.PRESSURE,
            "sleep": InputType.SLEEP,
            "sound_pressure": InputType.SOUND_PRESSURE,
            "temperature": InputType.TEMPERATURE,
            "voc": InputType.VOC,
            "wifi_clients": InputType.WIFI_CLIENTS,
            "window": InputType.WINDOW,
        }
    return _sensor_type_mapping


# Fields that use DurationSelector and need conversion.
DURATION_FIELDS: Final[set[str]] = {
    CONF_DECAY_HALF_LIFE,
    CONF_MOTION_TIMEOUT,
    CONF_WASP_MAX_DURATION,
    CONF_BUTTON_PULSE_DURATION,
}
