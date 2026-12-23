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
the end of every analysis. The accuracy history, ground-truth labellers,
room trackers, closed-door holds, away priors, learned fusion weights and
transition counts have Stores of their own too.

## Renaming an area

Everything learned is kept by **area id**, so renaming an area in Home
Assistant keeps it, including two areas swapping names.

2026.12.x and earlier kept some Stores (the list above, after the accuracy
history) by area name. They are carried over at the first start: the learned
state records the name each area had when it was last saved, so this also
works for a rename made while Home Assistant was off, or one not yet
followed by a restart. It can't recover what an earlier release had already
dropped, that is, after a rename followed by a restart on 2026.12.x.

Going back to 2026.12.x is safe but loses that learning: it reads those
Stores by name, finds nothing under ids, and starts the accuracy history,
fusion weights, away priors, room trackers and area transitions afresh (the
transitions aren't seeded again). Statistics are unaffected.

## Removing areas, sensors and AOD

What is still wanted is decided from the saved configuration, never from
live state, so an unavailable sensor, a disabled entry or a failed setup
deletes nothing. Nor does anything go while a configured area is missing
from Home Assistant's area registry.

- **A sensor or area removed**, or a floor zone left with no configured
  area: after each analysis, statistics nothing configured uses (those
  left by earlier releases included) are marked, and deleted once they have
  stayed unused for **seven days**. A removed area's tags and area
  transitions go with them.
- **Added back within the seven days**, a sensor carries on from its
  history, and so does an area's prior, likelihoods, tags and transitions.
  A removed area's other learning (fusion weights, accuracy history, away
  prior, house context, room tracker) is dropped straight away: the room
  tracker is rebuilt from the recorder's history, the rest starts again.
- **After seven days**, adding it back seeds it from the recorder's history
  (ten days by default).
- **Deleting the Home Assistant area itself** removes the area from AOD and
  its statistics at the next start.
- **Removing AOD** deletes, at once, every statistic it wrote, its Stores,
  tags and floor plan. Pictures uploaded under the floor plan are left in
  your media folder.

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
- **Afterwards.** A new install, an area or sensor added later, or an area
  whose history was purged seeds from an empty throwaway database filled
  from the recorder's history (ten days by default), as the old database
  backfilled a sensor it hadn't seen.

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
