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
  area: after each analysis, statistics that neither the configuration nor a
  running area uses (those left by earlier releases included) are marked
  with the day. They are deleted once they have been seen unused on more
  than **seven separate days**, so a clock that jumps can't delete anything
  early. Days when AOD isn't running don't count. A removed area's area
  transitions go with them.
- **Added back before then**, a sensor carries on from its history, and so
  does an area's prior, likelihoods and transitions. A removed area's other
  learning (fusion weights, accuracy history, away prior, house context,
  room tracker) is dropped straight away: the room tracker is rebuilt from
  the recorder's history, the rest starts again.
- **After that**, adding it back seeds it from the recorder's history (ten
  days by default).
- **Deleting the Home Assistant area itself** removes the area from AOD and
  its statistics at the next start.
- **Removing AOD** deletes, at once, every statistic it wrote and its
  learned Stores.

**Your tags and floor plan are never deleted**, not when an area is removed
nor when AOD is, since removing and adding an integration again is a common
way to fix a problem. To get rid of them, stop Home Assistant and delete
`.storage/area_occupancy.tags` and `.storage/area_occupancy.floor_plan` from
your configuration folder. Pictures uploaded under the floor plan are in the
`area_occupancy/floor_plans` folder of your media folder.
