# Room Tracker: the Sojourn Model

The [room tracker](../features/room-tracker.md) replaces an area's
half-life decay with a learned model of the room (#743, #734). This page
is for those who want the detail. The code is
`custom_components/area_occupancy/data/room_tracker.py`.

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
tick).

**States:** `active` (someone there, moving), `still` (someone there,
quiet), `empty`, `phantom` (empty, but a sensor fires anyway).
P(occupied) = P(active) + P(still).

**Observations:** each motion sensor and media player is a channel *c*,
with a learned P(on<sub>t</sub> | state, night, on<sub>t−1</sub>). The
dependence on the previous step models bursts: activity comes in runs, so
how readily a quiet channel turns on is what separates the states. Kinds:
PIR, presence (a motion sensor the ground-truth labeller finds holds "on"
while someone is there, such as mmWave) and media.

**The signal:** a door of the room opened, or an adjacent room's sensors
came on, within the last 120 s; or the room went quiet within the last
180 s with such an edge from 120 s before that until now. It counts only
if the room's own sensors were active within the last 120 s (the *gate*):
leaving means moving to the door. Transitions are keyed by (signal, night).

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
averages transitions per purpose group (sleeping, passageway, other) and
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

An area uses its tracker once it has 7 days of history, unless it is
**stuck on**: its causal output calls the room occupied through more than
half of the past week's long silences (every channel quiet for 3 hours, 16
in a sleeping room). Those silences are mostly real emptiness (79-100% on
the harness), so a working tracker sits well under half and a stuck one
near all of it. The check reruns with each daily fit, so an area that gets
stuck goes back to decay. Areas with decay turned off never engage.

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
against the prior in force. Environmental evidence and the activity boost
apply on top as before. The closed-door floor is skipped: a shut door is
already in the tracker.

**The decision** has hysteresis: occupied at the switch-on level, then held
until the probability falls below the clear level. On the harness this
trade (switch on at the threshold, clear low) is what brought false clears
below decay's while keeping most of the phantom-hour reduction.

## The learned threshold (#499)

The switch-on level starts at the slider and the clear level at 5%. Once a
room has 14 days of history with at least 12 hours each of occupied and
empty (by its hindsight belief), each daily fit scores every pair of
levels, switch-on within ±0.15 of the slider in 0.01 steps and clear from
0.01 to 0.20, by replaying the tracker's own causal output over the
fortnight against its smoothed (forward-backward) belief, occupied above
50%. The cost is the minutes held with nobody there plus 30 minutes for
every false clear of a minute or longer. Each level then moves at most 0.02
towards the cheapest pair. Moving the slider re-bounds the switch-on level
but doesn't reset it. The levels apply only while the area is on its
tracker; areas on decay keep the slider.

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

Grade an instance yourself:

```
python scripts/fit_tracker_defaults.py evaluate instances/<name>
```

## Storage

`.storage/area_occupancy.room_tracker.<entry>`: per area, its channels and
kinds, the last 14 days of steps (run-length encoded: channel bits, edge,
neighbour activity), its fitted values and its engagement state. Written
at most hourly and at shutdown. Changing an area's motion or media sensors
starts its tracker over.
