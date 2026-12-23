# Where learning is kept

Since 2026.12.1, AOD keeps everything it learns in Home Assistant's own
storage: **long-term statistics** for the history, and **Stores** (JSON files
in `.storage`) for live state. It no longer writes or analyses its own
SQLite database, `area_occupancy.db`. That file is used once, to seed the
statistics on the upgrade, and is then left as it was until a later release
removes it (#500, #721).

## Long-term statistics

Each series is an external statistic with a running sum, one row per UTC
hour. The recorder keeps them indefinitely; you can see them in
**Developer tools → Statistics**, under ids starting `area_occupancy:`.

| Series | Per | What it counts |
|---|---|---|
| `<area>_occupied_time`, `<area>_observed_time` (and `_first_half`) | area | The prior's inputs: occupied and watched seconds, away time left out |
| `<area>_occupied_time_with_away` | area | The likelihoods' occupied seconds |
| `<area>_<sensor>_active_occupied`, `_active_empty`, `_reported` | binary sensor | Seconds active while occupied, while empty, and reporting at all |
| `<area>_<sensor>_occupied_count`, `_sum`, `_squares` (and `empty_`) | numeric sensor | Samples by occupancy, for the Gaussian likelihoods |
| `zone_all_areas_…`, `zone_floor_<floor>_…` | zone | Anyone in the zone, while every member room is watched |

The hourly analysis reads the learning window back (60 days for the prior,
30 for the likelihoods) and computes the same figures the database used to.
Weekly slots are built from half-hours. In time zones a quarter-hour off a
half-hour (Nepal, the Chatham Islands) each half-hour straddles two local
hours and is shared between them equally.

## Stores

| Store | What it holds |
|---|---|
| `area_occupancy.learned_state.<entry>` | Per area (by area id): the prior and its weekly slots, each sensor's learned likelihoods, decay and evidence, and the correlation multipliers. Restored at startup until the first analysis runs. `migrated` records that the old database is no longer needed. |
| `area_occupancy.prior_statistics.<entry>`, `…sensor_statistics…`, `…zone_statistics…` | The hour in progress for each series, and which areas and sensors have been seeded |
| `area_occupancy.transition_shadow.<entry>` | The learned area-to-area transition counts (for sojourn and prediction) |
| `area_occupancy.house_context.<entry>` | Each area's observed and occupied time per house-wide context cell (#690), keyed by area id; recent neighbour occupancy; the house's hour in progress and any completed hours the recorder hasn't taken yet |
| `area_occupancy.learned_fusion.<entry>` | Per area: each sensor's learned weight and sample count (#501), and the daily scores of configured against learned weights that decide whether the area uses them. Replaces the shadow learner's `area_occupancy.fusion`, which is deleted at startup. |

The Stores are saved every ten minutes, when Home Assistant stops, and at
the end of every analysis.

## Seeding

Every series starts from a seed: the history so far, counted with the
arithmetic the old database used. Where that history comes from depends on
when the seed is needed.

- **The upgrade.** At startup, `area_occupancy.db` and its write-ahead log
  are copied file by file to `area_occupancy.seed.db`, which is deleted once
  the analysis that used it is done; the original is never opened. The saved
  state (the last prior, weekly slots, each sensor's likelihoods, decay and
  evidence) is read from the copy and restored, as the old startup did. At
  the first analysis the copy is caught up from the recorder, as the old
  hourly sync did, and every area, sensor, zone and the transitions are
  seeded from it. Once all are seeded, `migrated` is set and the old file
  is never read again.
- **Afterwards.** A new install, an area or sensor added later, or an area
  whose history was purged seeds straight from the recorder's history (ten
  days by default; the last seven for numeric sensors), with no database.
  Each area's motion, media and sleep sensors are read first, once per
  analysis, and turned into the times the room was occupied and watched. The
  sensors being seeded are then read one at a time and counted against those
  times. All of it runs in the recorder's own executor. If a read fails,
  nothing is marked as seeded and the next analysis starts over.

  Two things differ from the old database's own history. It kept at most 13
  hours of any stretch in an active state; now only the sensors that tell
  occupancy have a limit, as in live counting, so a door left open for two
  days counts for two days. And a sensor in two areas counts in both, not
  just the last one.

A sensor added to an area that is already seeded is seeded on its own: its
hours aren't written until then, and it keeps its last (or default)
likelihoods meanwhile.

## Following entity id changes

Home Assistant can regenerate entity ids when an area or device is renamed,
and the recorder moves a renamed sensor's state history to its new id. AOD
follows the change too: the sensor's statistics are copied to the new ids
(the recorder's own rename only covers statistics recorded from entities),
its learned and live state move with it, and the config is rewritten with
the new id. Without this, a renamed sensor read as unavailable until it was
picked again, and then learned from scratch.

## What changed from the database

By design, and in the 2026.12.1 release notes:

- **History after a config change stays as recorded.** The database
  recomputed all 60 days when the motion sensors or timeout changed;
  statistics keep each hour as it was counted.
- **Downtime isn't counted.** The database counted a sensor's last state
  through Home Assistant downtime.
- **No restart samples.** The database added a duplicate numeric sample at
  every start.
- **The configured weight is used.** The database restored the weight a
  sensor had when its row was first saved, so a weight changed since never
  took effect.
- **The online-prior and likelihood shadows are gone.** They were
  cross-checks for the switch to statistics. Statistics are now the only
  source, so 2026.12.1 removes both and deletes their Stores.

## Rollback

Going back to 2026.11.x is safe: the old file is still there, and the old
code catches it up from the recorder on its first analysis (within the
recorder's history, ten days by default).
