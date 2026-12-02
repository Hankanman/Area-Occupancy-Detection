# Test Harness

`scripts/harness` builds throwaway Home Assistant instances for testing the
integration against a real Home Assistant, rather than against the mocks a
unit test provides.

Each instance is one directory under `instances/` (gitignored) containing a
generated `configuration.yaml`, a seeded `.storage`, a seeded
`area_occupancy.db`, the logs, and a `harness.json` recording how it was
built. Destroying an instance is a single recursive delete, so there is no
state to clean up by hand and nothing shared with the repo's own `config/`
development instance.

## Why it exists

Unit tests cover the calculation and the configuration handling, and
`scripts/develop` gives one hand-configured instance to click through. Between
those two sits a class of failure neither reaches:

- a selector schema Home Assistant core rejects at render time, so the form
  returns HTTP 400 and the user sees nothing
- a menu step id with no matching `async_step_*` handler behind it
- an entity that ends up filed under the wrong config subentry, or none
- a migration that runs but does not persist
- a learned value that comes out pinned at a probability bound

All of those need a real instance, real storage and the real frontend API.

## Quick start

```bash
# Build a five-area instance, live two weeks of history through Home
# Assistant (minutes), and start it
scripts/harness new

# The same in seconds, with the history written straight into the database
scripts/harness new --seed-db

# Same, but seeded as a pre-subentry (v18) entry so startup runs the
# real migration
scripts/harness new --name upgrade --entry-version 18

# Build, run every check, report, and delete it again
scripts/harness verify

# What can be built
scripts/harness profiles
```

`new` and `start` print the instance's URL, its login and a bearer token.
The instance listens on a free port, so several can run at once.

## Commands

| Command | What it does |
| --- | --- |
| `new` | Create an instance, [backfill](#backfill) its history through Home Assistant, and start it. `--seed-db` to write the history straight into the database instead (fast), `--no-start` to only build it, `--detach` to leave it running in the background. |
| `start` | Start an existing instance. |
| `stop` | Stop it, waiting for a clean shutdown. |
| `simulate` | Drive a running instance's sensors in real time, following each area's routine. `--hours` (default 24), `--speed` (simulated seconds per real second, default 1), `--seed`. See [Live simulation](#live-simulation). |
| `score` | Grade each area's Occupancy Status against the truth the harness drove it with: accuracy, recall, precision, false clears, phantom time, clear and detection lag. `--hours` for the last N hours only, `--json`. See [Scoring](#scoring). |
| `snapshot` | Save an instance's lived history as one file in `instances/snapshots/` (`--label`, default the instance's name). Stops it for the copy and starts it again. See [Snapshots](#snapshots). |
| `restore` | Restore a snapshot into an instance, backfill the time since it last lived, and start it. `--force` to replace, `--port`, `--no-catch-up`, `--no-start`, `--detach`. |
| `snapshots` | List the saved snapshots. |
| `info` | Print what an instance is and whether it is running. |
| `destroy` | Stop and delete it. |
| `profiles` | List the available profiles. |
| `verify` | Build an instance, run every check, print a report, delete it. `--keep` to keep it, `--reuse` to check an existing one. |
| `shots` | Capture the documentation screenshots from a running instance into `docs/docs/images/`. |
| `upgrade-base` | Build a lived-in instance on a released version (`--from <tag>`) and snapshot it. See [Upgrade testing](#upgrade-testing). |
| `upgrade` | Restore that snapshot, swap in another ref (`--to next`, `--to working`), and report what the upgrade changed. |

Build options (`new` and `verify`): `--profile`, `--entry-version`, `--days`,
`--seed`, `--time-zone`, `--port`, `--no-frontend`, `--no-priors`, `--force`.

## Profiles

A profile declares which areas exist, which mock sensors each has, and how
those sensors behave relative to occupancy. It is the single source of truth
for an instance: the generated YAML, the seeded config entry and the
synthesised history are all derived from it, so adding a channel to a profile
adds it in all three places.

| Profile | Contents |
| --- | --- |
| `minimal` | One social area, motion only. Fastest to boot. |
| `single` | One area with every channel. For sensor-group and preview work. |
| `house` | Five adjacent areas covering every purpose, lived in by the [household](#the-household). The default. |
| `showcase` | The house with misbehaving sensors, for the Occupancy page (see [Faults](#faults)): one never fires, one is offline (turn on `input_boolean.mock_bedroom_window_1_online` to bring it back), one drops out, one sticks on and one flaps. Pair with `--days 30` and `simulate`. |
| `family` | Nine areas, one for every room the household uses (the three children's bedrooms and the study as well), with away mode pointed at the household's vacation switch. |

Profiles live in `harness/profiles.py`. Adding one is a `Profile` entry in
`PROFILES`; adding a sensor class is a `ChannelSpec` in `CHANNELS`; a
misbehaving sensor is a `Fault` on its area (`silent` or `offline`). Faults
live in their own profile so `house` stays the clean baseline that `verify`
and the upgrade tests compare against.

### The household

`house`, `showcase` and `family` are lived in by a family of five
(`harness/household.py`): two working parents, a five-year-old at primary
school, an eleven-year-old at secondary school, and a nineteen-year-old at
university with a part-time job. The harness models the people, not the rooms:

- **Their days.** One parent commutes three days a week and works from home
  in the study on the other two. The other does the school run, works school
  hours three days a week and collects the five-year-old on the way home.
  The eleven-year-old takes the bus, with football club on Wednesdays and
  Saturday mornings. The student's lectures move around the week; they work
  Friday-evening and Saturday shifts, go out on Friday and Saturday nights,
  and sometimes stay over at a friend's.
- **Things done together.** The school run, family dinner, the
  five-year-old's bath and story (with whichever grown-up is in), a
  Sunday afternoon out, a visit to the grandparents, the parents' night out
  with the student babysitting.
- **The calendar.** English school terms and half terms, university terms,
  Christmas and Boxing Day, the odd sick day, and a weekend away about
  one week in six, which the student joins about a third of the time.
- **The house empty.** Most Monday, Tuesday and Thursday daytimes, whenever the
  family goes out together, and a weekend away. On a weekend away vacation
  mode goes on only when everyone has gone. If the student stays behind, it
  stays off, and the house can still end up empty overnight if they stay out.
- **Time at home.** Between fixed points (getting up, breakfast, dinner,
  bed) people move between rooms weighted by who they are and the time of
  day, through the hallway. The student lives in the loft room, the
  eleven-year-old in their bedroom; the five-year-old sometimes climbs into
  the parents' bed before dawn, and the parents get up in the night.

- **Visitors.** A cleaner on Thursday mornings, while the house is
  otherwise empty; grandparents some Sunday afternoons; the children's
  friends. They occupy rooms and trip sensors like anyone, but have no
  phone on the household's trackers, no person entity and no sleep sensor,
  so a cleaner is a house full of evidence with every phone saying nobody's
  home (#735).
- **A cat.** Asleep on a bed or the sofa most of the day, in the kitchen at
  feeding times, out some nights. It is never occupancy, but a PIR catches it
  walking in and while it prowls, and an mmWave sometimes sees it.

An area is occupied by whoever's place matches its slug. A room the profile
has no area for (the children's rooms in `house`) is still home, just
unseen, as in a real house where not every room has a sensor.

### What the sensors do

Sensors respond to what the people in their area are doing, as the hardware
would:

- **Doors** rest where a household leaves them, which matters because open
  counts as evidence: the bathroom door is shut while someone's in and open
  otherwise, bedroom doors are shut while someone sleeps (and some days left
  shut), the study door is shut for calls, and the front door is shut except
  at comings and goings. A shut door opens for a moment as anyone passes.
- **Appliances** are what they are: a kettle at breakfast, the oven for the
  forty minutes the cook spends before dinner, a dishwasher that runs on
  for two hours after dinner (often in an empty kitchen), a lamp while
  someone's up after dark, a console or monitor while someone's at it.
- **Media** follows visits, likelier in the evening, paused for a quick trip
  out, now and then left playing to an empty room, sometimes fallen asleep
  to in a bedroom.
- **The front door lock** is unlocked while someone's up in the day, locked
  overnight and whenever the house empties, and unlocked for a moment at
  every coming and going.
- **Blinds** open once someone's up (or with the daylight, downstairs) and
  close when someone goes up for the night, or at dusk. Moving takes twenty
  seconds, which is all the integration counts.
- **A light switch button** (an `event` entity) is pressed on walking into a
  dark room whose light is off.
- **Power** is a smart plug under a desk: about 110 W while the PC is in use,
  2.5 W on standby, reported as it changes.
- **Wi-Fi clients** count the phones within reach of an access point (one
  downstairs, one in the loft).
- **The environment** is physics, a minute at a time (`harness/environment.py`):
  CO2 breathed into the room's volume and cleared by air changes (a shut
  bedroom with two sleepers passes 2000 ppm), temperature led by the heating
  schedule and the weather, humidity spiking with a shower and decaying over
  half an hour, and light from the sun's height, the day's cloud and the
  blinds, plus the room light.

### Motion: PIR and mmWave

### Motion: PIR and mmWave

The two kinds of motion sensor behave differently, and the integration
treats them differently: it gives the motion timeout only to sensors whose
"on" stretches are short (a median under 120 s), and treats the rest as
presence sensors. The harness models each as the hardware behaves:

- **PIR** (`motion`): people in a room alternate between moving about and
  sitting still, busier with more people awake, almost still when asleep.
  While someone moves, the PIR is triggered at random. Like most Zigbee
  PIRs, each detection holds it on for 45 s, then it is blind for 15 s. It
  also fires as someone walks in. Its "on" stretches are all 45 s, and it
  catches someone in the room only a third of the time (5-9% in a
  bedroom at night), which is the gap the motion timeout bridges.
- **mmWave** (`mmwave`, device class `occupancy`): on for as long as anyone
  is in the room, sitting still or asleep, and clears 30 s after they go.
  It has the odd phantom detection in an empty room (a fan, a curtain) and
  the odd dropout on a sleeper.
- **mmWave with a long unoccupied delay** (`mmwave_slow`): the same, holding
  the room for ten minutes after it empties, as users set to stop lights
  going off on them (#697).

mmWave is where real homes put it: the living room (alongside its PIRs),
the bathroom (where a shower screen blinds the PIR, #676), the parents'
bedroom (sleepers, #734) and, slow, the study. The children's rooms have
PIRs only. `tests/test_harness_household.py` holds every motion sensor to
the integration's own PIR-or-presence rule.

The living room's first PIR and its mmWave are one device, a multisensor,
which the integration counts once.

Every decision is a function of the seed and the date alone, so any window of
the timeline agrees with any other. That keeps the backfill, a snapshot's
catch-up and each day of the live simulation continuous.

The household also gets the devices a real family has:

| Entity | Over | What it says |
| --- | --- | --- |
| `person.<name>` | their phone's tracker | Home Assistant's own person. The five-year-old has no phone, so theirs stays `unknown`. |
| `device_tracker.<name>_phone` (template) | `input_boolean.mock_person_<name>_phone_home` | Home or away, a few minutes late: a departure is noticed 2-6 minutes after it happens, an arrival 0-2 minutes after, and a trip shorter than that not at all. |
| `binary_sensor.<name>_asleep` (template) | `input_boolean.mock_person_<name>_asleep` | A bed sensor or watch: on 5-20 minutes after they fall asleep, off a few minutes after they wake, and still on through a short wake in the night, so someone on their way to the loo is still "asleep" in bed. Sam, Mia and Leo. |
| `sensor.<name>_sleep_confidence` (template) | `input_number.mock_person_<name>_sleep_confidence` | A phone sleep app: the same view, as a 0-100 reading every ten minutes. Alex and Jordan. |
| `binary_sensor.<name>_home` | `input_boolean.mock_person_<name>_home` | Where they really are: the harness's own ground truth, for comparison. |
| `binary_sensor.anyone_home` | the above | Whether anyone really is. |
| `binary_sensor.vacation_mode` | `input_boolean.mock_household_vacation` | The switch the family flips for a weekend away. |
| `sensor.<name>_area` (template) | `input_select.mock_person_<name>_area` | Which area their phone is in, as Bermuda's BLE sensors give it (#503): 10-45 s late, blind to stays under half a minute, `Unknown` somewhere with no area, `Away` out, and now and then the room next door for a minute. Not read by the integration yet. |

The entry's people option sets everyone up for sleep detection whose
bedroom the profile has an area for, with their person entity and sleep
sensor: Alex and Sam in `house` and `showcase`, all five in `family`. That
covers both sleep sensor kinds, and Mia's `unknown` person exercises the
path where presence can't be told and the sleep sensor is trusted alone.
`family` also points away mode at `binary_sensor.vacation_mode`.

## What gets seeded

### Mock devices

Every configured sensor is a real entity on a real device, provided by the
harness's own integration, `harness_devices` (`harness/integration/`, never
shipped). Each device sits in its area, and sensors can share one (the
living room's multisensor). Each entity mirrors an `input_*` helper: moving
the helper moves what the integration sees, which is how an instance is
driven by hand or from a script:

```yaml
input_boolean.mock_living_room_motion_1   ->   binary_sensor.living_room_motion_1
input_select.mock_living_room_media_1     ->   media_player.living_room_media_1
input_number.mock_living_room_co2_1       ->   sensor.living_room_co2_1
input_select.mock_hallway_lock_1          ->   lock.hallway_lock_1
input_select.mock_living_room_cover_1     ->   cover.living_room_cover_1
input_button.mock_hallway_button_1        ->   event.hallway_button_1
```

The integration's devices and entities are its config entry's data, written
by the harness from the profile (`mock_config.device_spec`). Templates did this
job until devices mattered: a template entity can't belong to a device, so a
combined sensor, an `event` button, a lock or a cover couldn't be built. The
household's own sensors (presence, phones, sleep, room trackers) are still
templates, because they describe people, not devices in rooms.

An instance's `custom_components/` holds a link to each integration: this
checkout's `area_occupancy` (or, for the upgrade test, a release's copy) and
`harness_devices`. The backfill runs Home Assistant in its own process,
where the harness has already imported the repo's `custom_components`, so
it puts the instance's directory first and drops what was imported. Without
that, the mock devices never load, and an instance on another release
would run the working tree.

Areas are on floors (ground, first, loft), so the integration's floor
sensors are built too.

### Faults

`showcase` has sensors that misbehave, as real ones do:

| Fault | What it does | Where |
| --- | --- | --- |
| `silent` | Never fires; seeded idle all along. | hallway door 2 |
| `offline` | Unavailable from the start; turn on its `_online` helper to bring it back. | bedroom window |
| `dropouts` | Drops off the network for half a minute to ten minutes, a couple of times a day. | kitchen motion 2 (and in `family`) |
| `stuck` | Sticks on for hours every few days. | living room appliance 2; in `family`, the kitchen dishwasher (appliance 3) |
| `flapping` | Bursts of on/off every few seconds for a few minutes, a couple of times a day. | bathroom door |
| `timer` | Also comes on by itself 09:30–11:00 and 13:30–15:00 every day, whoever is home: a TV on a timer, for away mode to see through. | `family` only: living room media |

A fault draws from its own random stream, so faulting a sensor leaves every
other sensor's history as it was.

Only the components the harness needs are configured -- no `default_config`
-- so an instance boots in seconds and its log is not buried in
missing-dependency errors for integrations nobody is testing.

### The config entry

Written straight into `.storage/core.config_entries` before Home Assistant
starts, along with one Home Assistant area per profile area. This is the only
way to get a **historical** entry version: the config flow can only ever
create an entry at the current `CONF_VERSION`, so testing the v18 to v19
migration means fabricating a v18-shaped entry whose areas are still in the
legacy `areas` list.

```bash
scripts/harness new --entry-version 18   # areas in the legacy list
scripts/harness new --entry-version 19   # one config subentry per area
```

Only the keys a profile actually decides are written. Everything else is left
absent so the integration's own defaults apply -- which is both closer to a
hand-configured entry and a standing test that those defaults hold.

### Learned history

An instance with no history is only half an instance: priors sit at the
default and nothing that depends on learning can be looked at. `--days N`
gives it N days of past, in one of two ways:

- **Backfill** (`new`'s default): the harness only decides when each mock
  sensor's helper changes. Home Assistant and the integration do everything
  else with their real code, on a fast clock. See [Backfill](#backfill).
- **Database seeding** (`new --seed-db`, and always for `verify` and the
  upgrade tests): the history is written straight into the integration's
  SQLite database. Seconds instead of minutes, but only the inputs exist:
  accuracy, the shadow learners and health start empty, and Home
  Assistant's own history and statistics have nothing in them.

Both start from the same generated history. With a household, occupancy
comes from the people (see [The household](#the-household)). Without one
(`minimal`, `single`), it is generated per area as a two-state Markov chain:
the rate out of "occupied" comes from the profile's `mean_visit_minutes`,
and the rate into it is solved so the stationary occupancy matches the
hourly routine. Visits therefore have realistic dwell times while the day
still adds up to the routine asked for. Either way, every sensor is then a
second chain conditioned on that occupancy, with its own dwell time, so a
motion sensor stays on for a couple of minutes rather than flickering every
slot.

The household's devices (phones, sleep sensors, vacation mode) are not part
of a `--seed-db` history: they have no recorder history, and the
integration's sleep sensors have no intervals, so sleep and away mode only
learn from what happens after start. Backfill moves them along with
everything else, so use it (the default) whenever sleep matters.

Because a sensor with a dwell time cannot track occupancy exactly, the
realised correlation always drifts from the profile's declared
`p_active_occupied` / `p_active_empty`. The generator measures what it
actually produced and seeds *that* as each entity's likelihood, so the
database is internally consistent with its own intervals.

With `--seed-db`, rows go into the integration's old SQLite database -- the
same `intervals` table the old recorder sync filled. Since 2026.12.1 the
integration only reads that database to seed its statistics on the
upgrade (see [Where learning is kept](learning-storage.md)), so a seeded
instance starts exactly like an upgraded install: the first start copies
the file, restores its saved state, and the first analysis seeds every
series from the copy. The file itself is never written. The database is
stamped with `DB_SCHEMA_VERSION`, so the copy is adopted rather than judged
stale and recreated.

`--no-priors` (database seeding only) seeds the intervals but not the priors
they imply, which is the state a real install is in before its first
analysis run.

## Backfill

Backfill lives an instance's past through its own Home Assistant before the
first real start (`harness/backfill.py`, run in its own process):

1. Boot Home Assistant from the instance directory (its configuration,
   recorder and the integration) on a clock set `--days` in the past.
2. Switch each mock sensor's helper through Home Assistant's own services
   when the generated plan says, and move the clock from one due timer to
   the next in between, so the integration's refresh and decay timers, its
   hourly analysis, the recorder's statistics and the daily accuracy all
   run as if the time had passed.
3. Catch up to the present, stop cleanly so everything is saved, and start
   the instance normally on top of it.

The harness writes nothing but helper states. Everything the integration
holds -- its database, priors and likelihoods, long-term statistics,
accuracy, shadow learners, health -- and Home Assistant's own history and
statistics come from the real code reacting to those helpers. A fresh
install's first hours are in there too: the first analyses find nothing to
learn from yet, exactly as they would.

The clock is freezegun with `tick=True` (Home Assistant's own test tooling
uses freezegun the same way), which moves wall time and the event loop's
monotonic clock together. Fast interval timers (the recorder's one-second
commit) are not stopped at one by one; they run whenever the clock passes
them. The integration's debug logging is turned down to warnings for the
backfill only.

Home Assistant's log for the backfill is the instance's
`home-assistant.log`; the terminal shows progress. The recorder keeps a week
longer than `--days`, so the first night's purge leaves it all.

The backfill process imports the integration from the checkout it runs in
(`python -m harness.backfill` puts that directory first on the import
path), not through the instance's `custom_components` link. The two are the
same code in normal use. To backfill another branch's code, run it from a
directory where `custom_components` is that branch's and `harness` is this
one's, for example two symlinks in a scratch directory.

On the five-room house, a young instance's simulated day takes about 80
seconds, but days get slower as history grows: the integration's hourly
analysis reads more of it, among other things. A week takes about 15 minutes
and a month about three hours, which is what snapshots are for.

## Snapshots

A long backfill is worth keeping. A snapshot is one zstd-compressed tar of
the whole stopped instance: its configuration, `.storage` (the
integration's database and stores, Home Assistant's registries and auth)
and the recorder's database. A month of the house is about 250 MB. Logs,
lock files and the `custom_components` link are left out: restoring
recreates the link against the current checkout, so a restored instance
runs today's code and a snapshot can be copied between machines.

```bash
scripts/harness snapshot --name lived --label showcase-month   # ~10 s
scripts/harness snapshots                                      # what's saved
scripts/harness restore showcase-month --name showcase --detach
```

Restoring unpacks the snapshot, then backfills only the gap from when its
house last lived up to now, so a snapshot from weeks ago comes back
current; `--no-catch-up` restores it exactly as saved. "Last lived" is read
from the recorder's latest state, so a snapshot of an instance that sat
stopped catches up from the right place. If the snapshot's port is taken
(the instance it came from is still running), a free one is picked.

The backfill module itself also takes `--since` and `--until`. `--until`
ahead of now runs a throwaway copy into the future, which is how to look
at a late-history day without waiting for one:

```bash
scripts/harness restore showcase-month --name prof --no-catch-up --no-start
python -m cProfile -o day.prof -m harness.backfill instances/prof 1 \
    --since <lived until> --until <a day later>
scripts/harness destroy --name prof
```

## Live simulation

A running instance keeps living. `new`, `start` and `restore` launch the
simulation alongside it: a companion process that carries the same
generator forward from now and does one thing, moving the mock sensors'
`input_*` helpers as each change falls due, as a person flipping them by
hand would. Everything else -- probabilities, decay, Wasp in Box, ground
truth, accuracy scoring, health, the learners, the Occupancy page -- is the
integration's real maths reacting to those sensors.

- It plans a day at a time and runs until the instance stops (`stop` ends
  it first). Its log is the instance's `simulator.log`.
- Turning `input_boolean.harness_pause_simulation` on in Home Assistant
  pauses it, to move the sensors by hand; off resumes. A pause survives
  restarts.
- `--no-simulate` starts an instance without it. `verify` and the upgrade
  tests never run it: they drive the sensors themselves.
- It gives up if Home Assistant has been unreachable for five minutes.

`simulate` runs the same replay in the foreground, for a set time or at
speed. It refuses while a companion runs (they would fight over the same
helpers), so start the instance with `--no-simulate` for that:

```bash
scripts/harness new --name showcase --profile showcase --days 30 --detach   # simulating
scripts/harness start --name showcase --no-simulate --detach
scripts/harness simulate --name showcase --speed 30   # 30x, for a quick look
```

Each run uses a fresh seed (or `--seed` to repeat one) and stops cleanly on
Ctrl-C. Faulty sensors are left alone. With a household it logs people
leaving and coming home, and why (`07:55  Leo leaves (school)`), and vacation
mode going on and off. Without one it logs each area's visits starting and
ending. Either way, only the sensors and the household's devices reach the
integration.

`--speed` only packs the sensor changes closer together. Home Assistant's
clock is not sped up, so decay, the hourly analysis and the daily accuracy
still run in real time: at 30x the house is simply very busy. Use real time
to judge behaviour; use speed to see the page move.

## Scoring

The harness knows, to the second, when each area really was occupied: it
generated it. `score` grades the integration against that:

```bash
scripts/harness score --name family             # everything it has lived
scripts/harness score --name family --hours 24  # the last day
scripts/harness score --name family --json      # to compare two runs
scripts/harness score --name family --min-visit 60  # leave out walks through
scripts/harness score --name family --sojourn   # grade the sojourn model
```

`--hours` counts back from where the truth ends (not from now, which matters
for a `--until` build). `--sojourn` fits each area's stored sojourn episodes
with the integration's own code and grades the result against the truth
(#743):

| Column | Meaning |
| --- | --- |
| `use` | Whether the learned curve will be used in this room (`eligible`). |
| `silences` / `left` | Episodes in the truth window, and how many of them the room really emptied in. |
| `q none` / `q sig` | The fitted chance a silence is a departure, without and with a door or neighbour signal. |
| `prec` / `recall` | Silences the fit judged departures (knowing how each ended) that really were, and real departures it judged as such. |
| `brier` / `exp` | Mean squared error of P(still here) at checkpoints from 30 s to an hour into each silence: the learned curve, and the exponential decay it replaces. Lower is better. |

| Column | Meaning |
| --- | --- |
| `acc` | Share of the time Occupancy Status agreed with the truth. |
| `recall` | Share of the occupied time it said occupied. |
| `prec` | Share of the time it said occupied that someone was. |
| `clears/d` | Times a day it cleared for a minute or more on someone still there. |
| `phantom h` | Hours it said occupied with nobody there, more than ten minutes after the last person left (the rest is clear lag). |
| `clear lag`, `p90` | Median and 90th percentile time it stayed on after someone left. |
| `detect` | Median time to come on after someone walked into an empty room. |

To compare two versions of the integration (an A/B), build each with the
same `--seed` and the same `--until`, so they live identical histories; then
score both. Without `--until` each build's window starts a little later and its
sensors differ, which puts ±5–10 points of noise into single rooms:

```bash
scripts/harness new --name ab --profile family --days 7 --seed 4242 \
  --until 2026-11-30T12:00:00+00:00 --no-start   # in each worktree
scripts/harness score --name ab
```

The truth is written as it is driven, to the instance's `truth.jsonl`: by the
backfill, and by the real-time simulation (each window it plans, minus any
time paused or after it stopped; not at `--speed`, where the clock no longer
matches). The integration's side comes from the recorder. Only time both
cover is scored, so a `--seed-db` instance has nothing to score.

## Verification

`scripts/harness verify` builds an instance, runs every check and prints a
report. Nothing raises on a failure, so one run reports every problem rather
than only the first, and the exit code is non-zero if any check failed.

| Check | What it holds the integration to |
| --- | --- |
| `entry_loaded` | The seeded entry set up without error. |
| `migration` | A legacy-seeded entry reached the current version, dropped the legacy key, and has one subentry per area. |
| `mock_sensors` | Every entity the config points at exists. |
| `entities` | Every area exposes its entities and none are unavailable. |
| `sensor_response` | Turning a motion sensor on raises that area's probability. |
| `options_flow` | Every reachable options-flow step renders. |
| `subentry_flow` | Every reachable step of an area's reconfigure flow renders. |
| `export_config` | The `export_config` service returns every area with its configured sensors. |
| `analysis` | `run_analysis` completes and derives a prior for every area that is not pinned at a bound. |
| `subentry_linkage` | Each area's entities are filed under that area's subentry, and the aggregates are not. |
| `transitions` | Adjacency rows name real areas (not Home Assistant area ids), and the analysis learned transitions from the seeded history. |

The flow checks walk the menu graph breadth-first, starting a fresh flow for
each path -- a flow is a state machine, so stepping into one spoke rules out
its siblings. Only menu navigation is ever submitted, never form data, so the
walk cannot change the instance's configuration.

## Upgrade testing

`--entry-version 18` tests one thing: that the current code migrates an entry
the *harness* fabricated in the old shape. It cannot catch the upgrade bugs
that matter most, the ones in state a previous release actually wrote: the
config entry its config flow produced, its persisted stores, its database,
and the entity registry after a user has renamed and enabled things. Before
every release, run the real thing:

```bash
# Once per base release: install 2026.8.1's code, let it live a little
scripts/harness upgrade-base --from 2026.8.1

# Then as often as needed: restore that baseline, upgrade, diff
scripts/harness upgrade --to next
scripts/harness upgrade --to working       # the working tree, symlinked
```

`upgrade-base` builds `instances/upgrade` like this:

1. Installs the `--from` ref's integration as a real copy of
   `git archive <ref>`, not the usual symlink to the working tree.
2. Boots once to onboard (`dev` / `devpassword`) and create the recorder
   schema, then backfills the profile's synthetic history into the
   **recorder** rather than the integration's database, so the old code
   imports and learns it itself. Two floors are added so floor sensors exist.
3. Adds the integration through that version's **real config flow**. Each
   form's schema comes back from Home Assistant, and every field the
   profile's area config has a value for is filled in (inside collapsible
   sections too). A few hand-set values are layered on top so the migration
   has to carry them: a custom decay half-life and threshold, a custom motion
   timeout, an area excluded from "All Areas", an inverted door, a minimum
   prior override and wasp-in-box. Config keys the old flow has no field for
   are listed and skipped.
4. Adds a person with sleep detection through the options flow.
5. Makes the changes a user would: enables two areas' diagnostic entities,
   renames and re-ids the "All Areas" occupancy sensor, and moves a threshold slider.
6. Walks the house live (motion on, area by area) so the trajectory tracker,
   statistics and shadow learners have real ticks, then runs the analysis.
7. Captures everything below as `captures/baseline.json` and snapshots the
   stopped instance to `instances/upgrade@baseline`.

`upgrade` restores `instances/upgrade@baseline` (skip with `--no-restore`),
swaps in the `--to` ref, boots it, lets it run for `--settle` seconds, runs
the analysis, captures again, and writes
`captures/baseline--<ref>.md`. It compares:

| Area | Flagged when |
| --- | --- |
| Config entry | An area's stored value changed or disappeared (including areas moving into subentries), or the people config changed. |
| Entity registry | An entity lost its registry entry, or its entity id, name, or enabled/hidden state changed. Keyed by unique id; a unique-id change is reported as a re-key. |
| Entity states | An entity that had a state became `unavailable`/`unknown`. |
| Services | A service disappeared. |
| Persisted stores | A store vanished or lost a non-empty field (fusion, accuracy). Stores the integration deletes on purpose (`RETIRED_STORES`: the online prior, the shadow likelihoods and the shadow fusion weights, from 2026.12.1) are listed as retired, not flagged. |
| Integration database | Never flagged. Row counts, metadata and priors are reported so a deliberate `DB_SCHEMA_VERSION` reset is visible. |
| Diagnostics | The download fails. |
| Log | Any `ERROR`, or any `WARNING` from the integration, since the upgraded boot. |

Additions are reported but never flagged: new entities, stores and config
keys are what an upgrade is for. When the target writes the working tree's
`CONF_VERSION`, the standard [checks](#verification) run afterwards too
(`--no-checks` skips them), so the `migration` and `subentry_linkage` checks
hold a real old entry to the same bar as a fabricated one. They encode the
working tree's expectations, so they are skipped for any other target.

`scripts/harness upgrade --to <the base's own tag>` is the null test: it
should report no red flags, which is what shows the diff does not cry wolf. The exit code is non-zero on any red flag or failed check,
and the upgraded instance is left running to poke at.

The config-flow driver speaks the 2026.7-2026.8 single-entry wizard (an
area wizard, then an `add_area` / `finish_setup` menu). Once a release using
subentries becomes the base, `run_config_flow` in `harness/upgrade.py` needs
a subentry-flow branch.

## Three things worth knowing

**A pinned port has to be the *confirmed* HTTP config.** Since 2026.9 the
HTTP configuration is a user-managed store holding a confirmed `stable`
config and an unconfirmed `pending` one. A port arriving any other way -- in
YAML, or as a changed built-in default -- is staged as a pending *trial*, and
if nothing promotes it within five minutes Home Assistant reverts to stable
and restarts itself to do it. An instance whose port came from YAML therefore
died five minutes in, and the next start looked for a port nothing was
listening on. The harness seeds the port into `stable` with no pending
config, and marks the YAML migration done so a stray `http:` block cannot
restage it.

**Home Assistant defers writes while it is starting.** Stores and registries
are not flushed until it reaches `RUNNING`, so reading `.storage` before then
shows pre-startup state -- a migration that ran looks like one that never
happened. The harness waits for `RUNNING` before any check reads from disk,
and `stop` waits for a clean shutdown rather than killing the process.

**Entity ids are not stable across Home Assistant versions.** Since 2026.9
core builds them from area name, device name and entity name, so an area
device named after its area produces
`sensor.living_room_living_room_occupancy_probability`. The checks match on
friendly name instead, which stayed stable.

## Documentation screenshots

Screenshots rot: the config flow changes, the pictures do not, and a reader
following a walkthrough goes looking for a button that moved two releases ago.
`scripts/harness shots` re-takes them from a seeded instance, so refreshing the
whole set after a UI change is one command:

```bash
scripts/harness new --name shots --profile house --days 14 --detach
scripts/harness shots --name shots
scripts/harness destroy --name shots
```

It needs Playwright, which is an optional extra (`uv sync --extra shots`);
everything else in the harness works without it. The shot list lives in
`harness/screenshots.py` — each entry is the clicks to reach a screen and the
element to crop to. `--only <name>` re-takes a single one.

Because the shots come from a seeded instance, they show a populated
installation rather than an empty one: five areas with their devices and
entities, learned values in the summaries, and a live preview with a real
number in it.

## Adding a check

Checks live in `harness/verify.py` and return a `Result`. A live check takes
the instance and a client and is added to `LIVE_CHECKS`. A stopped check takes
only the instance, runs after shutdown (for anything that reads `.storage`),
and is added to `STOPPED_CHECKS`.

The client in `harness/client.py` is a small stdlib-only REST wrapper with
helpers for states, services, config entries and the three flow managers, so
a check usually needs no HTTP of its own.
