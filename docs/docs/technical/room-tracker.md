# Room Tracker: the Sojourn Model

The [room tracker](../features/room-tracker.md) replaces an area's
half-life decay with a learned model of the room (#743, #734). This page
is for those who want the detail. The code is
`custom_components/area_occupancy/tracker/`: `room_tracker.py` (the live
tracker), `model.py` (states, parameters, signal and filtering), `history.py`
and `state.py` (what is kept), `thresholds.py` (the clear level) and `fit.py`
(the daily fit).

## Why not decay?

Decay answers "how long has the room been quiet?" with one fixed
exponential per room: after a few half-lives, it clears. That treats every
silence the same. A sleeper's silent night, someone reading and an empty
room all fade on the same curve, so either sleepers get cleared or empty
rooms are held for ages. How long people stay (their *sojourn*) and whether
they've left are different questions, and the evidence for each is
different.

The first sojourn model (2026.12.1 development) learned a survival curve
per room, P(still occupied | silent for *s*), as a two-cause mixture of
stays and departures. It beat decay where sensors see still people, but
not with motion-only sensors, where a sleeping child and an empty room
produce the same silences. What tells them apart is the room's history:
did anyone come in, did anyone leave? So the model became a tracker of the
room's state.

## The model

A hidden Markov model per room, stepped every 10 s (the coordinator's
tick). Steps sit on a clock counted from the start of the room's history,
so it keeps wall-clock time. A refresh between ticks (a sensor changing)
redoes the step in progress with the latest states, so an arrival counts on
the refresh it triggers. A PIR on at any moment of a step counts as on for it,
however short the pulse: a few seconds of motion between two ticks, or one
that ends before the next look, is still someone moving (#841). A presence
sensor or media player keeps its latest state. Each step spans 5 s either side
of its tick, and a backfill from the recorder reads it the same way. Steps missed while Home Assistant was busy or off
are recorded as gaps, with no evidence, and the belief carries on across
them. The step after a gap of over a minute, or the first after a restart,
counts as a door opening: someone may have come or gone unseen.

**States:** `active` (someone there, moving), `still` (someone there,
quiet), `empty`, `phantom` (empty, but a sensor fires anyway).
P(occupied) = P(active) + P(still).

**Observations:** each motion sensor and media player is a channel *c*,
with a learned P(on<sub>t</sub> | state, night, on<sub>t−1</sub>). The
dependence on the previous step models bursts: activity comes in runs, so
how readily a quiet channel turns on is what separates the states. Kinds:
PIR, presence (a motion sensor that holds "on" while someone is there, such
as mmWave, a pressure pad or a PC "in use") and media.

**Telling PIR from presence (#896):** read from what the device is first,
not from how long the sensor stays on (an mmWave with short zones looks like
a PIR, a PIR with a long timeout like an mmWave). `tracker/sensor_kind.py`
checks, in order: the sensor's own identity where the integration encodes
it (Tuya's `presence_state` category, Zigbee2MQTT's `presence` property);
the device's other entities (radar settings and readings such as target
distance, fading time, motionless detection or still energy mean mmWave; a
PIR delay such as occupied-to-unoccupied delay or occupancy timeout means
PIR; a pressure or FSR reading means a pad). For a sensor on a sub-device
(a child device, or one linked to a main device of the same make and model,
as ESPHome does for each zone of a multi-zone mmWave), the main device's
entities count too (#945). On a radar, a `motion` class entity beside an
`occupancy` or `presence` binary sensor is the radar's movement output and
reads as a PIR (#926); a lone one stays presence. Next comes a table of
Zigbee models
generated from Zigbee2MQTT's device database
(`scripts/generate_sensor_models.py`); the sensor's own name from its
integration; a `motion` device class (PIR) or `presence` one (presence); and,
for a template or helper with no
device, words in its entity id (presence, occupied, in use, bed, desk...).
Where none of these says anything, the sensor counts as a PIR unless it
behaves like a presence sensor (below). `device_class` alone can't decide:
Zigbee2MQTT, ZHA and Tuya report both kinds as `occupancy`. Diagnostics list
each motion sensor's kind and the rule that decided it under `sensor_kinds`.
The same kind sets the motion timeout and the release speed in the
probability.

**Sensors nothing identifies (#1055):** such a sensor is taken for a presence
sensor once at least a tenth of its last 50 activations lasted over 30
minutes. No PIR's hold time explains that.

- It needs 20 finished activations first. Until then it is a PIR, and one
  long stretch alone (a lost "off") is never enough.
- It goes back to being a PIR only when fewer than a twentieth are that long,
  so a sensor near the line doesn't switch back and forth.
- An activation counts when it ends, including when the sensor becomes
  unavailable or unknown, with the length seen up to then. One that was
  running while Home Assistant or AOD restarted isn't counted live, as its
  real length isn't known, and nor is one that resumes within ten minutes of it.
- The activations are kept across restarts. A new install reads them from the
  recorder, so the starting history and live tracking agree.

A radar in a room where visits are mostly short, such as a bathroom or a
hall, may never reach a tenth and stays a PIR. Naming it as a presence sensor
in its integration, where you can, settles it.

When a sensor's kind changes, nothing is learned again from scratch: hours
already counted age out of the 60-day window, and the room tracker keeps its
history and refits.

**Partial coverage (#767):** a presence channel may see only part of the
room: a bed or chair sensor. Its "off" then says nothing about the room,
only that nobody is in the bed, so for such a channel an "off" step
contributes a factor of 1 in every state; its "on" still counts. Without
this, two bed sensors reading off (P(off | active) ≈ 0.0006 each in a
sleeping room) veto any arrival the PIR sees: a real bedroom stayed at the
1% floor through a daytime visit. At each daily fit a presence channel is judged against
the room's PIR onsets: on at fewer than half of them (and at least 30
onsets seen) it is partial; between 35% and 65% it keeps its last answer.
The area's "covers part of the room" and "covers the whole room" lists
override what is learned; both are empty by default.

**A silent presence sensor never vetoes a PIR (#798):** whatever its
coverage, a presence channel reading "off" contributes a factor of 1 in
every state at any step where a PIR in the room is on. Someone moving about
the room isn't at the desk or in the bed, and a presence sensor that is on
at about 70% of the room's PIR onsets (a PC in use, in one home) would
otherwise explain a lone motion onset away as a fault: that home's study
switched on for 6 of 13 lone onsets. The learned share line stays at 50%: a
wider one made such a channel partial but left the room occupied for about
9 h a week with every sensor quiet.

**A quiet PIR never clears someone sitting still (#850):** a PIR channel
reading "off" contributes a factor of 1 in every state at any step where
another channel of the room has stayed on (on at that step and the one
before), live and in the fit alike. Someone still under a mmWave, or in
front of the TV, doesn't set the PIR off. With the shipped values a minute of
that silence read as the room emptying, and the room cleared 6–13 minutes
after they sat down. The cost: a sensor stuck on holds the room until it
goes off or the health check flags it stuck.

**Nor does a quiet presence sensor beside a held one (#945):** the same
rule covers a presence channel. A mmWave that loses someone sitting at a
desk drops out many times a day while the PC they're using stays in use.
Once fitted, a presence sensor held on is nearly as likely in an empty room
as an occupied one, so it added little back, while each dropout was strong
evidence of empty: one study's fit took the room to 0.05 % within minutes
of each dropout, about 25 flips in 6 hours. Media channels are not covered:
a TV going off is still evidence.

**A sensor staying on never favours empty (#850):** for every motion and
presence channel, P(on | active or still, previous on) is raised to at least
P(on | empty, previous on), by day and by night, in the fit and in a stored
fit read back. The shipped "other" group had learned the opposite at night
(0.76 occupied against 0.93 empty), so a held presence sensor cleared a room
in its sleep window. Media players keep their learned values.

**A player supports occupancy but doesn't start it (#1106):** a speaker
waking in a room empty for hours filled it to 99%, and once held on it also
silenced the quiet PIR beside it (#850), so nothing argued for empty. In a
room with a motion or presence sensor, a media channel now counts only once
one of those has been on, from 10 minutes before the player came on or at any
time since (`tracker/media_support.py`). Until then its "on" is recorded as
unreadable, not off: a factor of 1 in every state, nothing learned from it,
and no excuse for a quiet PIR.

- **Paused** counts for 15 minutes from the change into paused (Home
  Assistant's `last_changed`, so a volume or metadata update doesn't restart
  it) and then stops, whatever the PIR sees: otherwise a walk past a paused
  player would hold the room again. Playing again counts under the rule above.
- **Behind a shut door** someone seen longer ago counts too: with the
  closed-door hold on (the setting that says the room has one way in), every
  door readable and shut, and motion that *started* since it shut, no one can
  have left. The player must come on within the hold's maximum duration of the
  last such motion. A PIR still on as the door shuts doesn't count: it is as
  likely trailing off after someone who left. An unreadable door counts as
  opened. It reads the door and motion observations, not the hold's state or
  the belief, so a player can't support itself.
- **A gap of up to 60 s** (the next episode) doesn't need someone seen again.
- **Adjacent rooms** follow the same rule. A player waking next door is no one
  walking between the rooms, and as an edge it could pass for a departure.
- **The closed-door hold** ignores a player that doesn't count, and so does
  the weighted sum of an area on decay: at the default weights one player
  takes a prior of 30% over a 50% threshold.
- **No motion sensor**, or none readable for 10 minutes: players count as they
  always did.
- **After a restart**, or a reload when a setting is saved, a room saved as
  occupied (its last decision, and the saved belief still over the clear
  level) counts as someone seen at its last recorded step, so a film goes on
  counting, in an area on decay too. The player must come back within 10
  minutes of that step: after a longer outage, or a crash that lost the last
  hourly save, it counts for nothing until the sensors see someone. So does a
  player that was on without counting before the restart, and any player in a
  room saved as empty. The belief is read once, at the start, and motion seen
  behind a shut door isn't remembered.

The rule is applied where a look is taken, live and in a backfill, so the
history holds its result and the daily fit sees what the live step saw. Steps
recorded before it keep their media readings and age out within 14 days.

**Media while away (#831):** while the household reads away (see
[household away](../getting-started/configuration.md): the away-mode entity,
or every tracked person away with no motion override), the tracker reads
every media channel as off, as if it had stopped. A speaker left playing
otherwise held an empty room at 99%. The room isn't counted as quiet while a
player is held off, so the player reading on again when away ends isn't
taken as an arrival. A backfill applies the same rule, from the recorded
people, away-mode entity and motion.

**The signal:** a door of the room opened, or an adjacent room's sensors
came on, within the last 120 s; or the room went quiet within the last
180 s with such an edge from 120 s before that until now. It counts only
if the room's own sensors were active within the last 120 s (the *gate*):
leaving means moving to the door. Transitions are keyed by (signal, night).

**Arrivals nothing else shows (#777, #1070):** without a signal, a motion
sensor coming on is mostly explained as a phantom. In two cases the room's own
motion sensors coming on after 60 s of quiet count as such an edge too:

- the room has no door sensor, so nothing else can say someone came in;
- the room is a passageway with a door sensor, and an adjacent room is active
  at that moment. A hallway's sensor is often on the front door, while most
  people walk in from a room whose sensors were already on, so nothing newly
  comes on. This needs the hallway's adjacent areas to be set.

In any other room with a door sensor, motion with neither the door nor a
neighbour behind it stays suspect. The edge is stored in the history, so the
daily fit and the live step see the same one. A backfill applies the same rule
to the raw history, but reads neighbours once per step, so it can differ where
a neighbour goes quiet within seconds of the arrival, or is stuck on. Steps recorded before #1070 keep the edges they were saved with and age
out within 14 days.

A pet or a flickering motion sensor counts as an arrival too, for as long as
the rule applies: always in a room with no door sensor, and in a passageway
while an adjacent room is active (a television left on is enough). In simulated
homes, a false pulse every 15 to 60 minutes added roughly 20 to 90 minutes a
day of false occupancy.

This makes the arrival more likely, not certain. A hallway is often empty
again within seconds, so with a high threshold (90%) it may still not switch
on, especially where its motion sensor resets quickly.

**Structural constraints** (fixed in the fit):

- nobody arrives already still: P(empty → still), P(phantom → still) ≈ 0;
- a phantom is never a person and a person is never a phantom:
  P(active → phantom), P(still → phantom) ≈ 0, and P(phantom → active)
  without a signal is as rare as an arrival without one;
- a signal can't make an arrival or a departure less likely than without.

The quiet (no-signal) departure and arrival rates are learned, from small
starting values, so a home where people often slip out unseen learns that.

## Where the numbers come from

**Shipped defaults.** `scripts/fit_tracker_defaults.py` fits every room of
the development harness's households against the truth the harness drove
(expectation-maximisation with the truth clamping the state), then
averages transitions per purpose group (sleeping, passageway, bathroom,
other) and
emissions per sensor kind into `room_tracker_defaults.json`.

**Each home adapts them** daily (one area at a time, in an executor, off
the refresh path) by MAP expectation-maximisation over its last 14 days,
pulled towards the defaults with 2,000 pseudo-steps per row and per
emission cell. 8 rounds the first time, then 2 a day from yesterday's
values.

There are no labels in a real home, so the fit is clamped only where the
room is known to be empty from hindsight:

1. between a visit that ended with an edge and one that began with one
   (visits are clusters of PIR runs, split at a way in), after 5 minutes;
2. every channel silent for 3 hours (16 in a sleeping room: a sleeper is
   still for a night, never that long), trimmed by 30 minutes at each end;
3. carried on from such a silence through any activity with no way in (no
   door, no neighbour activity in the 120 s before it), until something
   starts with one.

On both harness households these were right 95-100% of the time. The
occupied side can't be labelled reliably from sensors (every rule tried
mislabelled either sleepers or phantoms), so it is left to the model.

## Engagement

An area uses its tracker once it has seen 7 days (time Home Assistant was
off doesn't count), unless it is **stuck on**: deciding as it does live
(on at the threshold, held until below the clear level), it holds the room
through more than half of the past week's long silences (every channel
quiet for 3 hours; in a sleeping room, 16 if the silence touches the sleep
window; a silence still going on counts once it is that long). Those
silences are mostly real emptiness (79-100% on the harness), so a working
tracker sits well under half and a stuck one near all of it.

A lived-in bedroom never goes 16 hours quiet, so until #767 sleeping rooms
counted only nights-long silences and in practice were never checked (11 of
12 bedrooms across the harness households had none). Daytime silences of 3
hours wholly outside the sleep window are 90-100% truly empty in those
bedrooms, and the shipped defaults let go of the room through 86-100% of
them, well clear of the stuck line. The check reruns with each daily fit. A room that is not yet
engaged waits for one clean check; an engaged room goes back to decay only
after two stuck checks in a row (`STUCK_DAYS_TO_DISENGAGE`), so one odd day
doesn't flip it. Areas with decay turned off never engage.

The week can come from the recorder instead: the `backfill_room_tracker`
service replays the room's recorded states through the same live step, one
10 s step at a time, and fits the result at once
(`tracker/recorder_backfill.py`, with the replay in `tracker/backfill.py`).

An earlier design asked for 95% agreement with the hindsight empty labels.
In some rooms those labels are only 74-87% right (two people sharing a
bedroom, one leaving while the other sleeps), so even a perfect tracker
failed it, and it kept exactly the bedrooms with the biggest gains on
decay.

## In the probability

For an engaged area, the tracker's channels leave the weighted evidence sum
(no per-sensor fades, no hold floors), and the tracker stands in for them
and for the prior:

$$
z = \operatorname{logit}(P_\text{tracker}) + \big(z_\text{others} - \operatorname{logit}(\text{prior})\big)
$$

where *z*<sub>others</sub> is the usual evidence logit of the area's other
presence sensors (appliances, doors, windows, covers, power, Wi-Fi, sleep)
against the prior in force. An active sleep sensor keeps its floor: the
area reads at least what the active sleep sensors alone would give it. A
sleep sensor that is off and fading counts only inside the sleep window (always,
if none is set) or while the people's own sleep sensors still read asleep, for
someone lying in too still for the room's sensors, and never while the
household is away (#1135). Its strength, a hold of
2(logit(threshold) − logit(prior)), grows as the prior falls, and the prior is
taken out again here: when away mode lowered it, an empty bedroom went from 6%
to 99%. By day the two-hour half-life kept a room above its clear level for
hours after someone got up. Media
players can count in any state configured active (playing and paused by
default), under the rule above. Environmental evidence and the activity boost apply on top as
before. The closed-door floor (#866) applies only once the hold is
*confirmed*: by motion starting, or a presence sensor on, after the door
shut behind someone. Arriving and shutting the door isn't enough: people
often shut it on the way out, after using the room with it open, and on one
home 25 of 52 such holds ran to the hour's cap with the room empty. Without
confirmation the tracker decides alone, as a shut door is already in it.
Confirmed, the floor sits at the switch-on level the area uses (a learned
level may sit above the slider). It doesn't last for ever: like any hold it
ends when a door opens, and after the
[maximum duration](../features/wasp-in-box.md) without motion (1 hour by
default) it fades out, even with the door still shut. On the harness, someone still behind the
door after a short blip lost the room for 30 minutes without the floor and
0 with it; shutting the door on the way out cost 10.5 false minutes against
12.0 before.

**The decision** has hysteresis: occupied at the switch-on level, then held
until the probability falls below the clear level. On the harness this
trade (switch on at the threshold, clear low) is what brought false clears
below decay's while keeping most of the phantom-hour reduction.

**Where an empty room settles** (#1124). With every sensor off, the belief
doesn't go to 0: someone may always have come in unseen (at least
`ARRIVAL_FLOOR`, 0.001 per step), and the sensors' silence argues against it
only as strongly as they usually notice someone. A room whose sensor has
learned to be hard to trigger settled above 3% and stayed occupied until its
night values took over. `resting_probability` works that level out from the
room's values (the leading eigenvector of a quiet step), and the clear level is
the larger of 3% and 1.5 times it. It stays at 3% when that would be above 15%,
as the tracker then can't tell someone still from nobody, and in a sleeping
room during the sleep window. Rooms that settle below 2% are unaffected, which
was every tracker learned in our test homes outside sleeping rooms at night.

## The learned threshold (#499): not yet

The switch-on level is the slider and the clear level 3%. It was 5% until
the release gate: at 3% false clears fell by about a quarter (most in
kitchens, where someone stands still while the next room is busy) for
about 1 point of accuracy and a little more phantom time, still ahead of
decay on all three in every household. Learning both
per room is built (`learn_levels`) but not applied. It scored candidate
levels against the tracker's own hindsight (smoothed) belief, and that
can't see a false clear: wherever the tracker wrongly lets someone go, its
hindsight agrees, so clearing early looked free. On the harness the clear
level climbed to the top of its range (0.19) in most rooms and doubled
false clears in bathrooms and kitchens. It needs a label that sees false
clears before it can ship.

## Evidence

Defaults fitted on both households' seed-1234 recordings, graded on their
held-out seed-999 recordings on [the harness](dev-harness.md); accuracy,
phantom hours and false clears of a minute or longer over 14 days:

| Home | Decay | Room tracker |
|---|---|---|
| Family of five, no sleep sensors | 77.0%, 395 h, 237 | 88.7%, 191 h, 201 |
| Couple, rotating shifts, a dog | 88.3%, 232 h, 112 | 93.3%, 151 h, 89 |

The defaults are pooled by time spent in each state, not one room one
vote: averaged per room, the couple's nearly-always-empty guest room
pulled the sleeping defaults towards "empty" and sleepers cleared (false
clears 265 and 132 on the same two recordings).

These are model-only figures: one fit over the whole recording (not the
daily fits in time order), then the causal filter and decision, scored on
that same recording next to the instance's recorded Occupancy Status. That
status is a decay baseline only if the recording was made with decay (an
instance built before the tracker, or whose rooms never engaged). The
harness gate (in the pull request) is the test of live behaviour. Grade an
instance yourself:

```
python scripts/fit_tracker_defaults.py evaluate instances/<name>
```

## Storage

`.storage/area_occupancy.room_tracker.<entry>`: per area, its channels and
kinds, the last 14 days of steps (run-length encoded: channel bits, edge,
neighbour activity), its fitted values, its engagement state and its
belief, so a restart carries on where it left off. Written at most hourly
and at shutdown. Changing an area's motion or media sensors, or resetting
its learning, starts its tracker over.
