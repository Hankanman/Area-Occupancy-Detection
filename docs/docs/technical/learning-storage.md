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
| `area_occupancy.prior_statistics.<entry>`, `…sensor_statistics…`, `…zone_statistics…` | The hour in progress for each series, completed hours the recorder hasn't been seen to hold yet, the newest row seen in each series, and which areas and sensors have been seeded (or were part way through it) |
| `area_occupancy.transition_shadow.<entry>` | The learned area-to-area transition counts (for sojourn and prediction) |
| `area_occupancy.house_context.<entry>` | Each area's observed and occupied time per house-wide context cell (#690), keyed by area id; recent neighbour occupancy; the house's hour in progress and any completed hours the recorder hasn't taken yet |
| `area_occupancy.learned_fusion.<entry>` | Per area: each sensor's learned weight and sample count (#501), and the daily scores of configured against learned weights that decide whether the area uses them. Replaces the shadow learner's `area_occupancy.fusion`, which is deleted at startup. |

The Stores are saved every ten minutes, when Home Assistant stops, and at
the end of every analysis.

## Seeding

Every series starts from a seed: the history so far, computed exactly as the
old database computed it, so the values from statistics equal the
database's at the moment they take over. Seeds are computed in a
**throwaway database**, `area_occupancy.seed.db`, which is deleted once the
analysis that used it is done.

- **The upgrade.** At startup, `area_occupancy.db` and its write-ahead log
  are copied file by file; the original is never opened. The saved state
  (the last prior, weekly slots, each sensor's likelihoods, decay and
  evidence) is read from the copy and restored, as the old startup did. At
  the first analysis the copy is caught up from the recorder, as the old
  hourly sync did, and every area, sensor, zone and the transitions are
  seeded from it. Once all are seeded, `migrated` is set and the old file
  is never read again.
  If the copy can't be made or read, learning starts from the recorder and
  the next start tries again. Until `migrated` is set, `learned_state` also
  keeps the ids of the areas purged or removed (`forgotten`): what the old
  database holds of them is deleted from every copy before it is read.
- **Afterwards.** A new install, an area or sensor added later, or an area
  whose history was purged seeds from an empty throwaway database filled
  from the recorder's history (ten days by default), as the old database
  backfilled a sensor it hadn't seen.

A sensor added to an area that is already seeded is seeded on its own: its
hours aren't written until then, and it keeps its last (or default)
likelihoods meanwhile. If that shows the area occupied before the area's own
occupied time begins, all of its sensors are seeded again, once: 2026.12.1 to
2026.12.3 only began to count occupied time when an area was added, and took
its sensors' earlier activity for an empty room's.

## Interruptions

A completed hour is sent to the recorder at once, and also kept until the
next hourly analysis has seen it there. The analysis reads the newest rows
of every series back, writes any hour that is missing or doesn't add up,
and then checks what it wrote. This one check covers most of what can go
wrong (#1051):

- **Statistics cleared or lost**, in Developer tools or with the recorder's
  database. An hour's value is read from its row's `state`, never from the
  change in the running sum, so an old total can't land in one hour. A
  series that had rows and has none is noticed at the next analysis: the
  area (or, for a sensor's series, just that sensor) is seeded again from
  the recorder's history, and one warning in the log names it. An area that
  never had any rows isn't.
- **Purging an area.** The area is marked as unfinished, so its next seed
  replaces whatever rows are there, even if the clearing never ran.
- **A stop during a seed.** A seed is marked as unfinished before it is
  written, and as done only once its last rows are seen in the recorder. One
  cut short is cleared and written again, whole. Areas seeded by an earlier
  release have no mark, and count as done if they have rows.
- **A wrong clock.** After a step back larger than the gap allowed between
  two updates, counting starts afresh from the new time instead of waiting
  for the old one to come round. Rows written under the wrong time are left
  alone, and replaced if that hour comes.
- **A failed or slow write.** The hour is written again at the next
  analysis. Every wait for the recorder has a limit, longer for a large
  seed. After one runs out, the rest of that analysis doesn't wait, so a
  blocked recorder holds it up once, not for every area.
- **A restart around the hour.** The completed hour is in the Store, so it
  isn't lost.

Up to ten minutes of counting can still be lost in a crash, as the Stores
are saved that often. And a seed made in the minutes a clock is wrong by days
misses the part of the recorder's history it can't reach from there; live
counting fills in from then on.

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

Going back to an earlier 2026.12 release is safe too: the statistics are the
same, and it ignores what the Stores have gained since. Hours completed but
not yet in the recorder are lost.
