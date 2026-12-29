# Where learning is kept

Since 2026.12.1, AOD keeps everything it learns in Home Assistant's own
storage: **long-term statistics** for the history, and **Stores** (JSON files
in `.storage`) for live state. Earlier versions learned in a SQLite database
of their own, `area_occupancy.db`. Nothing reads it since 2027.1.1 (see
[The old database](#the-old-database)).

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
30 for the likelihoods) and computes the priors and likelihoods
from it. Weekly slots are built from half-hours. In time zones a quarter-hour off a
half-hour (Nepal, the Chatham Islands) each half-hour straddles two local
hours and is shared between them equally.

## Stores

| Store | What it holds |
|---|---|
| `area_occupancy.learned_state.<entry>` | Per area (by area id): the prior and its weekly slots, each sensor's learned likelihoods, decay and evidence, and the correlation multipliers. Restored at startup until the first analysis runs. `migrated` is always `true`: it stops 2026.12 importing the old database if you go back to it. |
| `area_occupancy.prior_statistics.<entry>`, `…sensor_statistics…`, `…zone_statistics…` | The hour in progress for each series, completed hours the recorder hasn't been seen to hold yet, the newest row seen in each series, and which areas and sensors have been seeded (or were part way through it) |
| `area_occupancy.transition_shadow.<entry>` | The learned area-to-area transition counts (for sojourn and prediction) |
| `area_occupancy.house_context.<entry>` | Each area's observed and occupied time per house-wide context cell (#690), keyed by area id; recent neighbour occupancy; the house's hour in progress and any completed hours the recorder hasn't taken yet |
| `area_occupancy.learned_fusion.<entry>` | Per area: each sensor's learned weight and sample count (#501), and the daily scores of configured against learned weights that decide whether the area uses them. Replaces the shadow learner's `area_occupancy.fusion`, which is deleted at startup. |
| `area_occupancy.whole_home.<entry>` | What the experimental whole-home model learned (#1235): per room and sensor, the odds of what it does while the room is empty, in use, entered or left; and what each numeric sensor usually reads. Only while that model is switched on |

The Stores are saved every ten minutes, when Home Assistant stops, and at
the end of every analysis. The accuracy history, ground-truth labellers,
room trackers, closed-door holds, away priors, learned fusion weights and
transition counts have Stores of their own too.

## Seeding

Every series starts from a seed: the history so far, straight from the
recorder (ten days by default; the last seven for numeric sensors). That goes
for a new install, an area or sensor added later, and an area whose history was
purged. Each area's motion, media and sleep sensors are read first, once per
analysis, and turned into the times the room was occupied and watched. The
sensors being seeded are then read one at a time and counted against those
times. All of it runs in the recorder's own executor. If a read fails, nothing
is marked as seeded and the next analysis starts over.

Only the sensors that tell occupancy have a limit on how long one active
stretch may count, as in live counting, so a door left open for two days
counts for two days. A sensor in two areas counts in both.

Area transitions are seeded once as well, unless the counts made live already
hold more than the recorder's history does.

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
fusion weights, away priors, room trackers and area transitions afresh.
Statistics are unaffected. The area transitions are kept in the file meanwhile,
and count again, with any learned since, once you update again.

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
- **Removing AOD** deletes, at once, every statistic it wrote, its
  learned Stores and the [old database](#the-old-database).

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

## The old database

Up to 2026.11, AOD learned in `.storage/area_occupancy.db`. 2026.12 carried
that over to the statistics and Stores, and was the only version that could.

**AOD never deletes the file while it is installed**, since it can't tell a
file that was carried over from one that wasn't. Only removing AOD deletes it,
with its `-wal`, `-shm` and `.backup` files. Once your areas have learned what
they should on 2026.12 or later, you can delete them yourself. The copy that
2026.12 worked from, `area_occupancy.seed.db`, is deleted at the next start if
a crash left it behind.

- **From 2026.12**, everything in the statistics and Stores carries on. If the
  upgrade to 2026.12 hadn't finished, the areas and sensors it hadn't reached
  are seeded from the recorder.
- **Straight from 2026.11 or earlier**, your areas and settings are kept, and
  learning starts again from the recorder's history. The log says so once. To
  keep the old learning instead, restore a backup made before the update,
  install 2026.12.3, leave it running for a few hours, then update again.
- **If the Stores are lost but the statistics aren't**, the next analysis
  learns the priors and likelihoods from the statistics again.

## Rollback

Going back to 2026.12 is safe, and keeps the priors, the likelihoods and every
statistic. What its Stores keep by area name starts afresh (see
[Renaming an area](#renaming-an-area)). It doesn't import the old database again, not even
in a home that came straight from 2026.11: for that, restore a backup as above.
Hours completed but not yet in the recorder are lost.

The **Floor plan** tab doesn't load on 2026.12 once the plan has been saved by
this version, as its file has a newer format. The rest of the page works, and
the plan is back when you update again. Don't delete the file.

Going back to 2026.11 or earlier isn't possible by installing it over this
version: the settings are saved in a newer format, which Home Assistant
refuses to load there. Restore a backup made before the update instead. It
brings back the settings and the old database together.
