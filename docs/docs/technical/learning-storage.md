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
the end of every analysis. The accuracy history, ground-truth labellers,
room trackers, closed-door holds, away priors, learned fusion weights and
transition counts have Stores of their own too.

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
  If the copy can't be made or read, learning starts from the recorder and
  the next start tries again, for the areas not seeded by then: the others
  keep what they have learned since. `not_imported` stays set if there are
  any, as the old file then holds history that was never used. Until `migrated` is set, `learned_state` also
  keeps the ids of the areas purged or removed (`forgotten`): what the old
  database holds of them is deleted from every copy before it is read.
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
counting fills in from then on. Seeding an area's sensors again starts from
the recorder's history, so it can shorten, say, 60 days of theirs to ten. That
happens if a room that had long been empty was first used while AOD was off, and a
sensor is then added to it.

## Renaming an area

Everything learned is kept by **area id**, so renaming an area in Home
Assistant keeps it, including two areas swapping names.

2026.12.x and earlier kept some Stores (the list above, after the accuracy
history) by area name. They are carried over at the first start: the learned
state records the name each area had when it was last saved, so this also
works for a rename made while Home Assistant was off, or one not yet
followed by a restart. Those names are kept, so a Store that couldn't be
rewritten at the time is still matched at a later start. It can't recover what an earlier release had already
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
  early. After more than three days without a sighting (AOD not running, or
  its analyses failing) the count starts again. A removed area's area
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
