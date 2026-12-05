# The Room Tracker

Your sensors tell the integration when someone **moves**, not whether
anyone is **there**. Someone reading, watching a film, asleep or in the
shower goes quiet while still in the room, and a TV on a timer or a stray
motion trigger makes an empty room look busy. The room tracker deals with
both, the way a person would: it keeps track of the room itself.

## What it does

- **Someone came in, so the room is occupied** until they're seen leaving.
  Sitting still, reading or sleeping doesn't clear the room.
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

## When does it start?

A room starts on the familiar [decay](decay.md) and moves to the room
tracker by itself once it has learned enough:

1. For the first **7 days** the room uses decay while the tracker watches
   and learns how your room and sensors behave.
2. After that week the room switches over, and refits what it has learned
   every day.
3. Each day it also checks it isn't stuck: if it kept the room occupied
   through hours when every sensor was silent, it goes back to decay on its
   own until it stops doing that.

A room with **decay turned off** keeps working as before: turning decay
off asks for a room not to be held, and the tracker respects that.

You can see where each room is in the [diagnostics](../technical/diagnostics.md),
under `room_tracker`: whether it's in use, and if not, why (for example
"collecting history (3.2 of 7 days)").

## Switching on and off

An area on the room tracker turns **on** at your occupancy threshold, as
before, and turns **off** only when the tracker is quite sure the room is
empty (below 5% to start with), rather than the moment the probability
dips under the threshold. That's what stops a still person being cleared.

After **two weeks** of history the room also learns both levels for
itself, from how its own days went: the switch-on level stays within 15
points of your threshold slider, and each level moves at most 2 points a
day. It weighs a light switching off on someone as worse than one left on
for a while. Moving the slider doesn't throw away what it has learned; it
just moves the range it learns within. The diagnostics show both levels
under `room_tracker`, as `on_threshold` and `clear_threshold`.

## Your other sensors

Appliances, doors, windows, environmental sensors and sleep sensors still
count exactly as before, on top of what the tracker says. The **closed-door
hold** (Wasp in Box) isn't needed for a room on the tracker, because a shut
door already means nobody can have left; the setting stays and still works
for rooms on decay.

## How well does it work?

On the development harness's simulated homes, against the known truth,
with nothing tuned to either home:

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
