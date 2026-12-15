# Database Schema Documentation

!!! warning "Legacy since 2026.12.1"
    AOD no longer writes or analyses this database. It is read once, from a
    copy, to seed the statistics on the upgrade, and is left on disk as it
    was until a later release removes it. See
    [Where learning is kept](learning-storage.md). This page describes the
    schema the seed reads.

## Overview

Up to 2026.11, Area Occupancy Detection kept its sensor data, occupancy intervals, priors and analytical data in this SQLite database. Since 2026.12.1 it is legacy storage: AOD learns from Home Assistant's long-term statistics and keeps its learned state in Stores, and reads this database only from a copy, once, to seed them on the upgrade. The schema below is what that seed reads. The database supported a single integration instance with multiple areas.

**Database Version:** 5
**Database File:** `area_occupancy.db` (stored in `.storage/` directory)

## Architecture Principles

1. **Single Integration, Multiple Areas**: All areas share the same `entry_id`, but each area has a unique `area_name` as its primary identifier.
2. **Tiered Aggregation**: Raw data is kept for a short period, then aggregated into daily, weekly, and monthly summaries to prevent database bloat.
3. **Long-term Retention**: Aggregated data is retained for years to enable seasonal trend analysis.
4. **Cross-Area Support**: Relationships between areas and shared sensors are tracked for advanced probability calculations.

## Core Tables

### `areas`

Stores area configuration and metadata.

| Column           | Type        | Description                                    |
| ---------------- | ----------- | ---------------------------------------------- |
| `entry_id`       | String      | Integration entry ID (same for all areas)      |
| `area_name`      | String (PK) | Unique area identifier                         |
| `area_id`        | String      | Home Assistant area ID                         |
| `purpose`        | String      | Area purpose (e.g., "social", "work", "sleep") |
| `threshold`      | Float       | Occupancy probability threshold (0.0-1.0)      |
| `adjacent_areas` | JSON        | Array of adjacent area names                   |
| `created_at`     | DateTime    | Creation timestamp                             |
| `updated_at`     | DateTime    | Last update timestamp                          |

**Indexes:**

- Primary key on `area_name`
- Index on `entry_id`

**Relationships:**

- One-to-many with `entities`
- One-to-many with `priors`

### `entities`

Stores entity (sensor) configuration and learned probability parameters.

| Column              | Type            | Description                                    |
| ------------------- | --------------- | ---------------------------------------------- |
| `entry_id`          | String          | Integration entry ID                           |
| `area_name`         | String (PK, FK) | Area this entity belongs to                    |
| `entity_id`         | String (PK)     | Home Assistant entity ID                       |
| `entity_type`       | String          | Type (motion, media, appliance, etc.)          |
| `weight`            | Float           | Sensor weight (0.0-1.0)                        |
| `prob_given_true`   | Float           | P(entity active \| area occupied)              |
| `prob_given_false`  | Float           | P(entity active \| area unoccupied)            |
| `is_shared`         | Boolean         | Whether entity is shared across areas          |
| `shared_with_areas` | JSON            | Array of area names this entity is shared with |
| `last_updated`      | DateTime        | Last update timestamp                          |
| `created_at`        | DateTime        | Creation timestamp                             |
| `is_decaying`       | Boolean         | Whether probability is currently decaying      |
| `decay_start`       | DateTime        | When decay started                             |
| `evidence`          | Boolean         | Current evidence state                         |

**Indexes:**

- Composite primary key on `(area_name, entity_id)`
- Indexes on `entry_id`, `area_name`, `entity_type`, `is_shared`
- Composite index on `(entry_id, area_name, entity_type)`

**Relationships:**

- Many-to-one with `areas`
- One-to-many with `intervals`

### `intervals`

Stores state change intervals for all sensors.

| Column              | Type         | Description                                            |
| ------------------- | ------------ | ------------------------------------------------------ |
| `id`                | Integer (PK) | Auto-increment primary key                             |
| `entry_id`          | String       | Integration entry ID                                   |
| `area_name`         | String       | Area this interval belongs to                          |
| `entity_id`         | String (FK)  | Entity ID                                              |
| `state`             | String       | Sensor state (e.g., "on", "off")                       |
| `start_time`        | DateTime     | Interval start time                                    |
| `end_time`          | DateTime     | Interval end time                                      |
| `duration_seconds`  | Float        | Interval duration                                      |
| `aggregation_level` | String       | Aggregation level: "raw", "daily", "weekly", "monthly" |
| `created_at`        | DateTime     | Creation timestamp                                     |

**Indexes:**

- Primary key on `id`
- Unique constraint on `(entity_id, start_time, end_time, aggregation_level)`
- Indexes on `entry_id`, `area_name`, `entity_id`, `start_time`, `end_time`, `aggregation_level`
- Composite indexes for common query patterns

**Relationships:**

- Many-to-one with `entities`

**Retention Policy:**

- Raw intervals: 28 days
- Daily aggregates: 28 days (then rolled into weekly)
- Weekly aggregates: 56 days (then rolled into monthly)
- Monthly aggregates: 5 years

### `priors`

Stores time-slot priors (day of week × time slot). These are calculated from historical motion sensor data during the analysis cycle and provide time-of-day and day-of-week specific occupancy probabilities.

**Purpose**: Provides time-of-day and day-of-week specific occupancy probabilities. Each area has 168 time slots (7 days × 24 hours), allowing the system to learn patterns like "living room is usually occupied on weekdays at 7 PM" or "bedroom is rarely occupied on weekdays at 2 PM".

| Column                  | Type            | Description                                                                 |
| ----------------------- | --------------- | --------------------------------------------------------------------------- |
| `entry_id`              | String          | Integration entry ID (same for all priors in the integration)               |
| `area_name`             | String (PK, FK) | Area name (foreign key to `areas.area_name`)                                |
| `day_of_week`           | Integer (PK)    | Day of week (0=Monday, 1=Tuesday, ..., 6=Sunday)                            |
| `time_slot`             | Integer (PK)    | Time slot index (0=00:00-01:00, 1=01:00-02:00, ..., 23=23:00-24:00)         |
| `prior_value`           | Float           | Prior probability for this slot (0.0-1.0), clamped to [0.1, 0.9] at runtime |
| `data_points`           | Integer         | Number of data points (weeks) used in calculation                           |
| `confidence`            | Float           | Confidence in the calculation (0.0-1.0, nullable)                           |
| `last_calculation_date` | DateTime        | When prior was last calculated (nullable)                                   |
| `sample_period_start`   | DateTime        | Start of data period used for calculation (nullable)                        |
| `sample_period_end`     | DateTime        | End of data period used for calculation (nullable)                          |
| `calculation_method`    | String          | Method used (e.g., "interval_analysis", nullable)                           |
| `last_updated`          | DateTime        | Last update timestamp                                                       |

**Primary Key**: Composite of `(area_name, day_of_week, time_slot)`

- Ensures one prior value per area per time slot
- Allows efficient lookup by area and time slot

**Indexes:**

- `idx_priors_entry` on `entry_id`: Fast filtering by integration entry
- `idx_priors_area` on `area_name`: Fast filtering by area
- `idx_priors_entry_area` on `(entry_id, area_name)`: Composite index for area-based queries
- `idx_priors_day_slot` on `(day_of_week, time_slot)`: Fast lookup by time slot pattern
- `idx_priors_last_updated` on `last_updated`: For tracking when priors were last recalculated

**Relationships:**

- Many-to-one with `areas` table via `area_name` foreign key

**Data Model**:

- Each area has 168 records (7 days × 24 hours)
- Records are created/updated during analysis cycles
- Missing records default to 0.5 (neutral prior) at runtime

**Retrieval**:

- Queried via `queries.py:get_time_prior()` function
- Filtered by `entry_id`, `area_name`, `day_of_week`, `time_slot`
- Returns `prior_value` or default (0.5) if not found
- Values are clamped to [0.1, 0.9] range at retrieval time

**Current Status**:

- Schema exists and is fully defined
- Retrieval mechanism is implemented
- Calculation and storage logic is **fully implemented**
- Time priors are calculated during the analysis cycle and stored automatically
- See [Time Prior Flow](time-prior-flow.md) for complete implementation details

## New Tables for Advanced Features

### `interval_aggregates`

Stores aggregated interval statistics for efficient querying.

| Column                   | Type         | Description                                    |
| ------------------------ | ------------ | ---------------------------------------------- |
| `id`                     | Integer (PK) | Auto-increment primary key                     |
| `entry_id`               | String       | Integration entry ID                           |
| `area_name`              | String       | Area name                                      |
| `entity_id`              | String (FK)  | Entity ID                                      |
| `aggregation_period`     | String       | Period: "daily", "weekly", "monthly", "yearly" |
| `period_start`           | DateTime     | Period start time                              |
| `period_end`             | DateTime     | Period end time                                |
| `state`                  | String       | Sensor state                                   |
| `interval_count`         | Integer      | Number of intervals in period                  |
| `total_duration_seconds` | Float        | Total duration of all intervals                |
| `min_duration_seconds`   | Float        | Minimum interval duration                      |
| `max_duration_seconds`   | Float        | Maximum interval duration                      |
| `avg_duration_seconds`   | Float        | Average interval duration                      |
| `first_occurrence`       | DateTime     | First interval start in period                 |
| `last_occurrence`        | DateTime     | Last interval end in period                    |
| `created_at`             | DateTime     | Creation timestamp                             |

**Indexes:**

- Unique constraint on `(entity_id, aggregation_period, period_start, state)`
- Composite indexes for area-based and entity-based queries

**Purpose:** Enables fast queries for prior calculations and trend analysis without scanning raw intervals.

### `occupied_intervals_cache`

Stores precomputed occupied intervals for fast prior calculations.

| Column             | Type         | Description                        |
| ------------------ | ------------ | ---------------------------------- |
| `id`               | Integer (PK) | Auto-increment primary key         |
| `entry_id`         | String       | Integration entry ID               |
| `area_name`        | String       | Area name                          |
| `start_time`       | DateTime     | Interval start time                |
| `end_time`         | DateTime     | Interval end time                  |
| `duration_seconds` | Float        | Interval duration                  |
| `calculation_date` | DateTime     | When interval was calculated       |
| `data_source`      | String       | Source: "motion_sensors", "merged" |
| `created_at`       | DateTime     | Creation timestamp                 |

**Indexes:**

- Unique constraint on `(area_name, start_time, end_time)`
- Composite indexes for time-range queries

**Purpose:** Precomputed occupied intervals eliminate the need to recalculate from raw sensor data for each prior calculation.

### `global_priors`

Stores global prior values with calculation metadata and history. **This is the only source of truth for global priors** - the `areas` table no longer contains an `area_prior` field.

**Purpose:** Stores the global prior for each area with full history and metadata. The global prior represents the overall occupancy probability for an area, calculated from historical motion sensor data. It serves as the baseline for the probability calculation.

**Calculation Method:** The global prior is calculated as the ratio of total occupied time to total period duration:

```python
global_prior = total_occupied_seconds / total_period_seconds
```

The period is determined from actual data availability (first interval start to last interval end or current time), not a fixed lookback window. Values are clamped to the range `[0.01, 0.99]` to prevent extreme values.

**Relationship to Time Priors:** The global prior is combined with time priors (stored in `priors` table) to create a more accurate baseline probability. See [Global Prior Flow](global-prior-flow.md) for complete details.

| Column                   | Type            | Description                                |
| ------------------------ | --------------- | ------------------------------------------ |
| `id`                     | Integer (PK)    | Auto-increment primary key                 |
| `entry_id`               | String          | Integration entry ID                       |
| `area_name`              | String (Unique) | Area name                                  |
| `prior_value`            | Float           | Global prior probability (0.01-0.99)       |
| `calculation_date`       | DateTime        | When prior was calculated                  |
| `data_period_start`      | DateTime        | Start of data period used                  |
| `data_period_end`        | DateTime        | End of data period used                    |
| `total_occupied_seconds` | Float           | Total occupied time in period              |
| `total_period_seconds`   | Float           | Total period duration                      |
| `interval_count`         | Integer         | Number of intervals used                   |
| `confidence`             | Float           | Confidence in calculation (0.0-1.0)        |
| `calculation_method`     | String          | Method used (default: "interval_analysis") |
| `underlying_data_hash`   | String          | Hash of underlying data (for validation)   |
| `created_at`             | DateTime        | Creation timestamp                         |
| `updated_at`             | DateTime        | Last update timestamp                      |

**Indexes:**

- Unique constraint on `area_name` (ensures one global prior per area)
- Index on `calculation_date` (for history tracking and pruning)

**Retrieval:**

- Queried via `queries.py:get_global_prior()` function
- Filtered by `area_name`
- Returns dictionary with prior metadata, or `None` if not found
- Loaded during `load_data()` operation on integration startup

**Storage:**

- Saved via `operations.py:save_global_prior()` function
- Called after global prior calculation in `PriorAnalyzer.calculate_and_update_prior()`
- Updates existing record or creates new one
- Prunes old history (keeps last 15 calculations per area)

**Retention:** Last 15 calculations per area are retained. Older calculations are automatically pruned when new ones are saved.

**See Also:**

- [Global Prior Flow](global-prior-flow.md) - Complete calculation and data flow documentation
- [Time Prior Flow](time-prior-flow.md) - Time-of-day specific priors

### `numeric_samples`

Stores raw numeric sensor samples for correlation analysis.

| Column                | Type         | Description                |
| --------------------- | ------------ | -------------------------- |
| `id`                  | Integer (PK) | Auto-increment primary key |
| `entry_id`            | String       | Integration entry ID       |
| `area_name`           | String       | Area name                  |
| `entity_id`           | String (FK)  | Entity ID                  |
| `timestamp`           | DateTime     | Sample timestamp           |
| `value`               | Float        | Numeric value              |
| `unit_of_measurement` | String       | Unit (e.g., "°C", "%")     |
| `state`               | String       | Associated state (if any)  |
| `created_at`          | DateTime     | Creation timestamp         |

**Indexes:**

- Unique constraint on `(entity_id, timestamp)`
- Composite indexes for time-range queries

**Retention:** 14 days of raw samples.

**Purpose:** Raw samples are used to calculate correlations with occupancy and then aggregated.

### `numeric_aggregates`

Stores aggregated numeric sensor data for trend analysis.

| Column               | Type         | Description                                              |
| -------------------- | ------------ | -------------------------------------------------------- |
| `id`                 | Integer (PK) | Auto-increment primary key                               |
| `entry_id`           | String       | Integration entry ID                                     |
| `area_name`          | String       | Area name                                                |
| `entity_id`          | String (FK)  | Entity ID                                                |
| `aggregation_period` | String       | Period: "hourly", "daily", "weekly", "monthly", "yearly" |
| `period_start`       | DateTime     | Period start time                                        |
| `period_end`         | DateTime     | Period end time                                          |
| `min_value`          | Float        | Minimum value in period                                  |
| `max_value`          | Float        | Maximum value in period                                  |
| `avg_value`          | Float        | Average value in period                                  |
| `median_value`       | Float        | Median value in period                                   |
| `sample_count`       | Integer      | Number of samples in period                              |
| `first_value`        | Float        | First value in period                                    |
| `last_value`         | Float        | Last value in period                                     |
| `std_deviation`      | Float        | Standard deviation                                       |
| `created_at`         | DateTime     | Creation timestamp                                       |

**Indexes:**

- Unique constraint on `(entity_id, aggregation_period, period_start)`
- Composite indexes for area-based and entity-based queries

**Retention:**

- Hourly aggregates: 30 days
- Weekly aggregates: 3 years (for seasonal analysis)

**Purpose:** Enables trend analysis across seasons (e.g., temperature differences between winter and summer).

### `correlations`

Stores calculated correlations between numeric sensor values and occupancy, as well as binary likelihood analysis results for binary sensors.

| Column                       | Type         | Description                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ---------------------------- | ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `id`                         | Integer (PK) | Auto-increment primary key                                                                                                                                                                                                                                                                                                                                                                                                              |
| `entry_id`                   | String       | Integration entry ID                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `area_name`                  | String       | Area name                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `entity_id`                  | String (FK)  | Entity ID                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `input_type`                 | String       | Input type identifier. **Numeric types:** "temperature", "humidity", "illuminance", "co2", "sound_pressure", "pressure" (atmospheric), "air_quality", "voc", "pm25", "pm10", "power", "environmental". **Binary types:** "motion", "media", "appliance", "door", "window". **Other:** "unknown". Binary types are flagged with `correlation_type="binary_likelihood"` and use interval-overlap analysis instead of Pearson correlation. |
| `correlation_coefficient`    | Float        | Pearson correlation (-1.0 to 1.0). `None` for binary sensors                                                                                                                                                                                                                                                                                                                                                                            |
| `correlation_type`           | String       | Type: "strong_positive", "strong_negative", "none", or "binary_likelihood"                                                                                                                                                                                                                                                                                                                                                              |
| `analysis_period_start`      | DateTime     | Start of analysis period                                                                                                                                                                                                                                                                                                                                                                                                                |
| `analysis_period_end`        | DateTime     | End of analysis period                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `sample_count`               | Integer      | Number of samples used                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `confidence`                 | Float        | Confidence in correlation (0.0-1.0). `None` for binary sensors                                                                                                                                                                                                                                                                                                                                                                          |
| `mean_value_when_occupied`   | Float        | For numeric sensors: mean value when occupied. For binary sensors: `prob_given_true`                                                                                                                                                                                                                                                                                                                                                    |
| `mean_value_when_unoccupied` | Float        | For numeric sensors: mean value when unoccupied. For binary sensors: `prob_given_false`                                                                                                                                                                                                                                                                                                                                                 |
| `std_dev_when_occupied`      | Float        | Standard deviation when occupied. `None` for binary sensors                                                                                                                                                                                                                                                                                                                                                                             |
| `std_dev_when_unoccupied`    | Float        | Standard deviation when unoccupied. `None` for binary sensors                                                                                                                                                                                                                                                                                                                                                                           |
| `threshold_active`           | Float        | Threshold for active state. `None` for binary sensors                                                                                                                                                                                                                                                                                                                                                                                   |
| `threshold_inactive`         | Float        | Threshold for inactive state. `None` for binary sensors                                                                                                                                                                                                                                                                                                                                                                                 |
| `analysis_error`             | String       | Reason why analysis failed (e.g., "no_correlation", "too_few_samples", "no_occupied_intervals") or `None` if successful. Applies to both numeric correlations and binary likelihoods                                                                                                                                                                                                                                                    |
| `calculation_date`           | DateTime     | When correlation was calculated                                                                                                                                                                                                                                                                                                                                                                                                         |
| `created_at`                 | DateTime     | Creation timestamp                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `updated_at`                 | DateTime     | Last update timestamp                                                                                                                                                                                                                                                                                                                                                                                                                   |

**Binary Likelihood Calculation Methodology:**

For binary sensors (identified by `correlation_type="binary_likelihood"`), the `mean_value_when_occupied` and `mean_value_when_unoccupied` columns store probability values calculated using an interval-overlap method. This method measures the proportion of time a sensor is active during occupied and unoccupied periods.

**Calculation Method:**

The binary likelihood calculation uses interval overlap to determine:

- `mean_value_when_occupied`: Probability that the sensor is active given the area is occupied
- `mean_value_when_unoccupied`: Probability that the sensor is active given the area is unoccupied

**Formulas:**

```text
mean_value_when_occupied = time_active_during_occupied / total_occupied_time
mean_value_when_unoccupied = time_active_during_unoccupied / total_unoccupied_time
```

**Interval-Overlap Algorithm:**

1. For each active interval of the binary sensor (where the sensor state matches one of its `active_states`):

   - Calculate the overlap duration with all occupied intervals
   - Calculate the overlap duration with unoccupied periods (remainder of the interval after occupied overlap)

2. Accumulate durations:

   - `time_active_during_occupied`: Sum of all overlap durations between active sensor intervals and occupied intervals
   - `time_active_during_unoccupied`: Sum of all overlap durations between active sensor intervals and unoccupied periods
   - `total_occupied_time`: Total duration of all occupied intervals in the analysis period
   - `total_unoccupied_time`: Total duration of all unoccupied periods in the analysis period

3. Calculate probabilities by dividing accumulated active durations by total occupied/unoccupied time

4. Clamp probabilities to the range [0.05, 0.95] to avoid extreme "black hole" values that could skew the probability calculation

**Supported Binary Sensor Types:**

Binary likelihood analysis is performed for sensors with binary states, including:

- **Motion sensors** (`input_type="motion"`): Detects movement in the area
- **Door/window sensors** (`input_type="door"`, `input_type="window"`): Detects door or window open/closed states
- **Occupancy sensors** (`input_type="occupancy"`): Binary occupancy detection devices
- **Media devices** (`input_type="media"`): Media players with active/inactive states (playing, paused, standby)
- **Appliances** (`input_type="appliance"`): Binary appliance on/off states
- Other binary sensors with defined `active_states` (e.g., `["on"]`, `["playing"]`, `["open"]`)

**Indexes:**

- Unique constraint on `(area_name, entity_id, analysis_period_start)`
- Composite indexes for querying by correlation type and confidence

**Retention:** Last 24 months (one per month). Correlations are pruned monthly, keeping one record per month for the last 24 months.

**Purpose:**

- **Numeric Sensors**: Identifies which numeric sensors (temperature, humidity, illuminance, CO2, sound pressure, atmospheric pressure, air quality, VOC, PM2.5, PM10, power, etc.) correlate with occupancy, enabling them to be used as occupancy indicators.
- **Binary Sensors**: Stores duration-based probability analysis results (`prob_given_true` and `prob_given_false`) calculated from interval overlaps with occupied/unoccupied periods.

**Note:** Both numeric correlation results and binary likelihood results are stored in this table, distinguished by the `correlation_type` field. Binary sensors use `correlation_type="binary_likelihood"` and store their probabilities in the `mean_value_when_occupied` and `mean_value_when_unoccupied` fields.

### `entity_statistics`

Stores per-entity operational and probability statistics.

| Column            | Type         | Description                                         |
| ----------------- | ------------ | --------------------------------------------------- |
| `id`              | Integer (PK) | Auto-increment primary key                          |
| `entry_id`        | String       | Integration entry ID                                |
| `area_name`       | String       | Area name                                           |
| `entity_id`       | String (FK)  | Entity ID                                           |
| `statistic_type`  | String       | Type: "operational" or "bayesian"                   |
| `statistic_name`  | String       | Name (e.g., "total_activations", "prob_given_true") |
| `statistic_value` | Float        | Statistic value                                     |
| `period_start`    | DateTime     | Period start time                                   |
| `period_end`      | DateTime     | Period end time                                     |
| `updated_at`      | DateTime     | Last update timestamp                               |

**Indexes:**

- Unique constraint on `(entity_id, statistic_type, statistic_name, period_start)`
- Composite indexes for area-based and entity-based queries

**Purpose:** Tracks operational statistics (counts, durations, frequencies) and probability parameters (probabilities, weights) over time. The `"bayesian"` statistic type is a stored value kept for compatibility.

### `area_relationships`

Defines and tracks relationships between areas.

| Column              | Type         | Description                                              |
| ------------------- | ------------ | -------------------------------------------------------- |
| `id`                | Integer (PK) | Auto-increment primary key                               |
| `entry_id`          | String       | Integration entry ID                                     |
| `area_name`         | String       | Source area name                                         |
| `related_area_name` | String       | Related/adjacent area name                               |
| `relationship_type` | String       | Type: "adjacent", "shared_wall", "shared_entrance", etc. |
| `influence_weight`  | Float        | Influence weight (0.0-1.0)                               |
| `distance`          | Float        | Physical distance (if applicable)                        |
| `created_at`        | DateTime     | Creation timestamp                                       |
| `updated_at`        | DateTime     | Last update timestamp                                    |

**Indexes:**

- Unique constraint on `(area_name, related_area_name)`
- Indexes for bidirectional queries

**Purpose:** Tracks which areas are adjacent or related, enabling cross-area probability adjustments. The `influence_weight` determines how much one area's occupancy affects another's probability.

### `cross_area_stats`

Stores aggregated statistics that span multiple areas.

| Column               | Type         | Description                                               |
| -------------------- | ------------ | --------------------------------------------------------- |
| `id`                 | Integer (PK) | Auto-increment primary key                                |
| `entry_id`           | String       | Integration entry ID                                      |
| `statistic_type`     | String       | Type (e.g., "combined_occupancy", "shared_sensor_active") |
| `statistic_name`     | String       | Statistic name                                            |
| `involved_areas`     | JSON         | Array of area names involved                              |
| `aggregation_period` | String       | Period: "hourly", "daily", "weekly", "monthly"            |
| `period_start`       | DateTime     | Period start time                                         |
| `period_end`         | DateTime     | Period end time                                           |
| `statistic_value`    | Float        | Statistic value                                           |
| `extra_metadata`     | JSON         | Additional metadata                                       |
| `created_at`         | DateTime     | Creation timestamp                                        |

**Indexes:**

- Unique constraint on `(statistic_type, statistic_name, aggregation_period, period_start)`
- Composite indexes for type and period queries

**Purpose:** Enables analysis of patterns across multiple areas, such as combined occupancy or shared sensor activity.

### `metadata`

Stores database metadata (version, last prune time, etc.).

| Column  | Type        | Description    |
| ------- | ----------- | -------------- |
| `key`   | String (PK) | Metadata key   |
| `value` | String      | Metadata value |

**Common Keys:**

- `db_version`: SQLite schema version stamp (`DB_SCHEMA_VERSION` in `const.py`). Independent of the config-entry `CONF_VERSION`; a mismatch deletes and recreates the database, so it only moves for incompatible schema changes.
- `last_prune_time`: Timestamp of last interval prune operation

## Data Flow

### Interval Processing

1. **Raw Intervals**: State changes from Home Assistant recorder are converted to intervals and stored in `intervals` table with `aggregation_level="raw"`.
2. **Aggregation**: Periodically, raw intervals are aggregated:
   - Raw → Daily: After 28 days (`RETENTION_RAW_INTERVALS_DAYS`)
   - Daily → Weekly: After 28 days (`RETENTION_DAILY_AGGREGATES_DAYS`)
   - Weekly → Monthly: After 56 days (`RETENTION_WEEKLY_AGGREGATES_DAYS`)
   - Monthly aggregates are retained for 5 years (effectively indefinite for trends)
3. **Occupied Intervals Cache**: Raw intervals are processed to create precomputed occupied intervals stored in `occupied_intervals_cache`.

### Prior Calculation

1. **Time-Slot Priors**: Calculated from `occupied_intervals_cache` and stored in `priors` table.
2. **Global Priors**: Calculated from total occupied time and stored in `global_priors` table with full metadata.

### Correlation Analysis

1. **Numeric Samples**: Raw numeric sensor values are stored in `numeric_samples`.
2. **Aggregation**: Samples are aggregated into `numeric_aggregates` for trend analysis.
3. **Correlation**: Samples are correlated with occupancy intervals to calculate correlations stored in `correlations`.

## Retention Policies

| Data Type                   | Retention Period               | Aggregation      |
| --------------------------- | ------------------------------ | ---------------- |
| Raw intervals               | 28 days                        | None             |
| Raw numeric samples         | 7 days                         | None             |
| Daily interval aggregates   | 28 days                        | From raw         |
| Weekly interval aggregates  | 56 days                        | From daily       |
| Monthly interval aggregates | 5 years                        | From weekly      |
| Hourly numeric aggregates   | 30 days                        | From raw samples |
| Weekly numeric aggregates   | 3 years                        | From hourly      |
| Global priors               | Last 15 calculations           | N/A              |
| Numeric correlations        | Last 24 months (one per month) | N/A              |

## Indexes and Performance

The database uses extensive indexing to optimize common query patterns:

- **Time-range queries**: Indexes on `start_time`, `end_time`, `timestamp`
- **Area-based queries**: Indexes on `area_name` in all relevant tables
- **Entity-based queries**: Indexes on `entity_id` in all relevant tables
- **Composite indexes**: Optimize multi-column queries (e.g., area + time range)

## Migration Strategy

When the database schema version changes:

1. Database version is checked on startup
2. If version mismatch detected, database is deleted and recreated with new schema
3. All previous data is cleared (no migration scripts for major version changes)

This approach is used for DB_VERSION 5+ due to the fundamental architectural change from multiple integrations to a single integration with multiple areas.
