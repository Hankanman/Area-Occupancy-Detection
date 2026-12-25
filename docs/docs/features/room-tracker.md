# The Room Tracker

Your sensors tell the integration when someone **moves**, not whether
anyone is **there**. Someone reading, watching a film, asleep or in the
shower goes quiet while still in the room, and a TV on a timer or a stray
motion trigger makes an empty room look busy. The room tracker deals with
both, the way a person would: it keeps track of the room itself.

## What it does

- **Someone came in, so the room is probably still occupied** until there
  are signs they've left. Sitting still, reading or sleeping doesn't clear
  the room. It's an estimate, not a promise: people do sometimes slip out
  unseen, and each room learns how often that happens.
- **People leave through a door or into another room.** The tracker watches
  for a door opening or a neighbouring room lighting up just as this room
  goes quiet. Someone walking past outside while you sit still doesn't
  count: leaving means moving to the door.
- **A sleeper is a sleeper.** A quiet night after someone went to bed holds
  the room, even in a bedroom with only a motion sensor.
- **Phantoms are phantoms.** A sensor going off in an empty room (a pet, a
  curtain in front of a presence sensor, a TV on a timer) with no way in
  isn't taken for a person.
- **Each room learns its own sensors.** It learns which ones hold someone
  sitting still (presence/mmWave sensors usually do, motion sensors don't)
  and which run on with nobody there.

## Do I need to set anything up?

No. It uses the sensors and settings you already have: your motion
sensors, media players and door sensors, your areas' **purpose**, and the
**adjacent areas** you've set. Adjacent areas matter: they're how it sees
people come and go, so set them if you haven't.

## Media players

A speaker or TV can come on with nobody in the room, so a media player
supports occupancy but doesn't start it:

- **It counts once someone has been seen.** The room's own motion or presence
  sensors must have seen someone in the 10 minutes before the player came on,
  or at any time since. Someone watching a film they walked in for stays
  occupied all evening, however still they sit.
- **Behind a shut door it counts for longer.** With
  [Wasp in Box](wasp-in-box.md) on (the room has one way in), someone who has
  moved about since the door shut can't have left while it stays shut. A
  player that comes on counts for as long after that as Wasp in Box would hold
  the room (its maximum duration, an hour by default).
- **Until then it says nothing**, either way.
- **A restart doesn't interrupt it.** If the room was occupied when Home
  Assistant restarted or you saved a setting, a player that is on again within
  10 minutes goes on counting.
- **Paused counts for 15 minutes** (people pause to take a call), then says
  nothing until it plays again.
- **A room with no motion or presence sensor** has nothing else to go by, so
  its players always count.

The cost: in a room without Wasp in Box, if you've kept still for over 10
minutes and then put the TV on from the sofa, the TV counts only when a sensor
next sees you move. A presence (mmWave) sensor avoids that.

The same rule applies in rooms still on decay, and to
[Wasp in Box](wasp-in-box.md).

## When does it start?

A room starts on the familiar [decay](decay.md) and moves to the room
tracker by itself once it has learned enough:

1. For the first **7 days** the room uses decay while the tracker watches
   and learns how your room and sensors behave.
2. After that week the room switches over, and refits what it has learned
   every day.
3. Each day it also checks it isn't stuck: if it kept the room occupied
   through hours when every sensor was silent on two days running, it goes
   back to decay on its own until it stops doing that.

A room with **decay turned off** keeps working as before: turning decay
off asks for a room not to be held, and the tracker respects that.

You can see where each room is in the [diagnostics](../technical/diagnostics.md),
under `room_tracker`: whether it's in use, and if not, why (for example
"collecting history (3.2 of 7 days)").

## Switching on and off

An area on the room tracker turns **on** at your occupancy threshold, as
before, and turns **off** only when the tracker is quite sure the room is
empty (below 3%), rather than the moment the probability dips under the
threshold. That's what stops a still person being cleared. The diagnostics
show both levels under `room_tracker`, as `on_threshold` and
`clear_threshold`. Learning these per room is planned (#499).

Some motion sensors rarely notice someone after a quiet spell, for example a
battery sensor with a long pause between triggers. Their silence says less, so
an empty room's probability can settle near 3% or higher and never go lower. A
room that settles at 2% or more turns off a little above that level, up to 15%. Bedrooms keep
3% during sleep hours, when someone asleep is as quiet as an empty room.

## Your other sensors

Appliances, doors, windows, environmental sensors and sleep sensors still
count as before, on top of what the tracker says, and an active sleep
sensor still holds the room on its own. Once a sleep sensor turns off, its
fading signal counts only during your sleep hours or while someone's own
sleep sensors still say they're asleep, and never while everyone is away. The **closed-door hold** (Wasp in
Box) works on a room on the tracker too, once something moves (or a
presence sensor is on) after the door shut behind someone. Then the room
stays occupied while the door stays shut, even if they sit still. Just
shutting the door isn't enough, because people often shut it on their way
out.

## How well does it work?

On the development harness's simulated homes, against the known truth.
The starting values were fitted on one recording of each home and graded
on a second, separate recording (a different random seed), so these are
held-out recordings of the same two homes, not homes it has never seen:

| Home | | Accuracy | Phantom hours | False clears |
|---|---|---|---|---|
| A family of five, no sleep sensors | Decay | 77% | 395 | 237 |
| | Room tracker | **89%** | **191** | **201** |
| A couple, shift work, a dog | Decay | 88% | 232 | 112 |
| | Room tracker | **93%** | **151** | **89** |

These are simulations. Real homes will differ; the pre-release is how we
find out.

For how it works underneath, see the
[technical page](../technical/room-tracker.md).
