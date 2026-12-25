---
description: Keep a room with one way in occupied while its door stays closed
---

# Wasp in Box

A wasp in a box stays in the box until someone opens the lid. Wasp in Box applies the same idea to a room with one way in, such as a bathroom, a WC or a walk-in wardrobe: once someone is inside with the door shut, they can't have left until the door opens, even if the motion sensor loses them while they keep still.

## Turning it on

Wasp in Box is an area setting, in the area's **Detection behaviour** page under **Wasp in Box**. You can also set it from an automation with the [`set_area_option`](services.md) service (`wasp_enabled`). New bathroom areas have it on by default.

It needs at least one door sensor in the area.

| Setting | What it does | Default |
| --- | --- | --- |
| **Enable Wasp in Box** | Keep the area occupied while its doors stay closed after someone arrives. | On for bathrooms, off otherwise |
| **Maximum duration** | How long the area stays held after the last motion, if no door opens, before it fades out. It ends a hold that was wrong. 0 means no limit. | 1 hour |

## How it works

While Wasp in Box is on:

- **When it holds.** The area is **held** when the door closes after motion started *while it was open*: someone came in and shut it behind them. It's also held while a stronger signal confirms someone is there: an mmWave presence sensor, or an active media player, appliance, power, Wi-Fi client, button or custom sensor. Motion while the door is already shut holds it too. In an area with a motion or presence sensor, a media player confirms a hold only if those sensors have seen someone, from 10 minutes before it came on, or moving behind the door since it shut; a speaker waking in an empty room doesn't start one ([more](room-tracker.md#media-players)).
- **When it doesn't.** It is **not** held when the motion sensor was already on before the door opened and is simply still on after it shuts. That looks the same as someone leaving and the sensor trailing off over its off-delay, and a closed door says nothing about who is behind it. In that case the hold arms only if:
  - the sensor goes quiet and then fires again, meaning someone is moving about inside,
  - a motion sensor [stays on longer than its clear time](#a-door-that-opens-again) after the door shuts, or
  - a stronger signal confirms someone is there.

  The cost is that someone who opens the door from inside, shuts it again and then keeps still is no longer held. A motion sensor that can see stationary people (mmWave) avoids that.
- **How strongly it holds.** While held, the area's probability is kept at **75%** at least, or just above its threshold if that's higher, so it reads as occupied even when motion loses someone keeping still. The sensors' own evidence still counts on top.
- **Any door opening releases the hold** straight away.
- **A door reading unknown or unavailable** neither starts a hold nor releases one. A hold already on carries on until it expires, and a new one waits until the door reads closed again.
- **How long it lasts.** The hold lasts up to the **maximum duration** after the last motion seen behind the closed door. It then fades towards the area's prior over the area's decay half-life, rather than dropping at once.
- **Restarts.** A hold survives a Home Assistant restart.

**Arrivals.** Motion that began while the door was open counts as an arrival if the door closes within the area's **motion timeout** (90 seconds by default).

### A door that opens again

Someone comes in and the door shuts. Then a pet pushes it open, or they hold it for someone else, and it shuts again. Opening the door releases the hold, and at the second close the motion sensor is often still on.

A motion sensor turns off a set time after it last saw movement. This is its **clear time**. Someone who has left can't keep a sensor inside the room on for longer than that. So if a sensor stays on for its clear time plus 5 seconds after the door shuts, someone is moving inside, and the area is held. This also confirms the hold.

The clear time is learned for each sensor. There is nothing to set.

- It comes from the sensor's last 50 "on" periods, over the past 7 days of Home Assistant's recorder history. It is taken from the shortest ones, which are single detections.
- At least 20 are needed. Until then, the hold behaves as described above.
- It is updated each hour with the rest of the learning. After a restart, it is ready once the first update has run.
- Only a sensor with one clear time is timed. **Groups, templates** and other sensors worked out from other entities (Bayesian, threshold, trend, Magic Areas) aren't, and nor are camera motion sensors or sensors no integration provides (set by a script or the API). Add the PIRs themselves to the area to have them timed. A group made inside a Zigbee or Hue bridge looks like an ordinary sensor, so AOD does time it: add its members instead if they stay on for different lengths of time.
- A sensor that stays on for minutes has a long clear time, so this rarely applies to it.
- After a Home Assistant restart, it waits for the door to open and shut again.

If you make a sensor's clear time longer on the device, AOD takes a while to catch up: about 5 "on" periods and the next hourly update. Until then the hold could start after someone has left.

Motion sensors can't tell a pet from a person. A pet left inside a shut room can hold it.

**Environmental sensors.** Humidity, temperature and other environmental readings don't confirm a hold. They lag, so they can't tell someone leaving a steamy room from someone staying in it.

**Room tracker.** The hold applies to an area on the [room tracker](room-tracker.md) as well. The tracker only hears a door when it opens, so once it has decided the room emptied, someone keeping still behind the shut door can't bring it back on its own. The hold only floors a tracker area once it is **confirmed**: motion started behind the shut door (by any of the area's motion sensors, even while another is already on), a sensor [stayed on past its clear time](#a-door-that-opens-again), or a stronger signal such as an mmWave presence sensor or media said someone is there. A hold armed only by an arrival (motion that began while the door was open, then the door shut) isn't confirmed, because someone shutting the door on their way out looks the same. Once confirmed, the area's probability stays above the level it switches on at for as long as the hold lasts. Confirmation isn't kept across a restart, since the door may have opened and shut while Home Assistant was down: after a restart the hold needs fresh motion or presence to floor a tracker area again. The Wasp in Box sensor reports the hold from the moment it arms, before it is confirmed.

**Learning.** Held time is never learned as real occupancy. The hold floors the probability; it isn't an input to it.

## The Wasp in Box sensor

Each area with Wasp in Box on has a `binary_sensor.<area>_wasp_in_box` (device class *occupancy*). It is **on while the area is held** and off otherwise, including while a hold fades out.

| Attribute | Meaning |
| --- | --- |
| `held_since` | When the current hold began, or empty when not held. Motion behind the closed door renews the hold, not this time. A hold already running when you upgraded from 2026.11 has no recorded start, so this stays empty until the next hold begins. |
| `door_state` | `on` (open) or `off` (closed): the area's doors as the hold last saw them, as the sensor has always reported. Any open door counts as open. |
| `max_duration` | The area's maximum duration, in seconds. |

The area's **Occupancy Status** sensor already includes the hold. Use the Wasp in Box sensor when you want to know *why* a room reads occupied, or to act only on a closed-door hold.

## What changed in 2026.12.1

2026.11.1 called Wasp in Box deprecated and said it would be removed in this release. It hasn't been. Instead, the closed-door hold that 2026.11.1 added beside it **has become Wasp in Box**: the same name, the same sensor and entity ID, and the same main settings, with better logic underneath. Automations that use the sensor keep working.

What happens on upgrade:

- **The switch.** The hold and Wasp in Box were two switches; now there is one, shown as **Wasp in Box**. An area that never set the hold takes its old Wasp in Box setting. An area that did keeps its choice, so an area with Wasp in Box on but the hold turned off ends up with Wasp in Box off, and a warning in the log names it.
- **Settings.** The **maximum duration** carries over unchanged. These settings are gone:
  - **motion timeout:** the area's own motion timeout is used
  - **weight:** the hold is a floor, not a weighted input
  - **verification delay**
- **The sensor** is driven by the hold. It reports `held_since`, `door_state` (still `on`/`off`) and `max_duration`. The old `motion_state`, `last_motion_time`, `last_door_time` and verification attributes are gone.
- **The repair** that 2026.11.1 raised about the removal is cleared.

**Why the old sensor went.** It was a separate state machine bolted onto the probability model, fed back as a motion sensor. Two things went wrong:
- **It inflated priors.** Every held hour was learned as real occupancy, which inflated those areas' learned priors.
- **It couldn't hold a quiet room.** At its 0.8 weight it held a 3% bathroom at about 54%, under a 55% threshold.

The hold lives in the model, keeps a held room at 75% or more, and never counts as ground truth.
