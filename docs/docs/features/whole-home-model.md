# The Whole-Home Model (Experimental)

Normally each room is judged by itself: its own sensors, its own history. The
whole-home model looks at the home as one. It keeps track of the **people** in
it, and works out which rooms they're in from everything your sensors do.

It's experimental, and off unless you turn it on.

## What's different

- **People are followed from room to room.** Someone seen leaving the kitchen
  has to be somewhere else, and someone who was in the study and hasn't been
  seen since is probably still there.
- **Every sensor counts for what it's worth.** A kettle, a light, a door or a
  rise in humidity can place someone, not just motion. The model learns from
  your own history what each sensor does when somebody is in the room.
- **Motion still turns a room on at once.** A motion or presence sensor coming
  on shows the room occupied straight away, and the room stays occupied for as
  long as one of them is on. The exceptions are a sensor that has been on so long
  that it must be stuck (8 hours; 24 in an office, 32 in a media room, 48 in a
  bedroom), and a home whose people are all known to be out.
- **A room clears two minutes after** the model thinks everyone has left it.

## Turning it on

1. Open **Occupancy** in the sidebar, then **People and house settings**.
2. Add everyone who lives there under **People**, if you haven't: where they
   sleep, and their sleep sensors and phone if they have them.
3. Tick **Whole-home model** under **Experimental**, and save.

It reads your recent history first, which takes up to a minute or so on a small
machine. The usual calculation decides until then, and the Overview says which
of the two it is.

!!! tip "Add the people"
    The model needs to know who sleeps where, so add everyone, with or without a
    sleep sensor. Without that it assumes one
    person for each bedroom, which works, but not as well.

    It also counts Home Assistant's other people who have a device to locate
    them by. As nobody has said where they sleep, it guesses, allowing for two
    people to a bedroom. Anyone left over sleeps in a room that isn't set up in
    AOD.

Turn it off the same way. The usual calculation never stopped running or
learning, so your rooms go straight back to it.

## What to expect

We tested it on ten simulated homes drawn from real floor plans, with three
weeks of ordinary life in each. Your home will be messier than these.

| Average of ten homes | Usual calculation | Whole-home model |
|---|---|---|
| Right | 88% | 92% |
| Occupied time shown as occupied | 93% | 96% |
| Empty time shown as occupied | 13% | 8% |
| Times a day a room cleared with someone in it | 5 | 11 |

So rooms empty sooner and more reliably, but it more often clears a room
that someone is sitting still in. The figures above are from before the model was
changed to do that less; it now typically clears a room about two minutes later. If an automation switches things off when a
room clears, watch that one first.

## What changes while it's on

| | |
|---|---|
| **Your entities** | The same ones, with the same names. They show the model's answer. |
| **Threshold** | Not used. A room turns on at 50% and stays on until it falls below 5% (10% for both in passageways). |
| **Sensor weights** | Not used, except that a weight of 0 still leaves a sensor out. |
| **[Wasp in Box](wasp-in-box.md)** | Still holds a room once someone has been seen behind the closed door. |
| **Away mode** | If you've set an away entity, everyone counts as out while it's on. |
| **[Activities](activity-detection.md)** | Still shown, but they don't raise the probability. |
| **Tags and corrections** | Still teach the usual calculation, not the model. |
| **Accuracy** | The Accuracy tab still scores the usual calculation. |
| **Motion sensor** | Each area still needs one. |

## If something goes wrong

If the model fails, your rooms go back to the usual calculation at once, the
Overview says so, and the log has the reason. It tries again a day later, or
when Home Assistant restarts.

If a room behaves oddly, [diagnostics](../technical/diagnostics.md) show, per
area, how long the model and the usual calculation disagreed. Please attach them to
[an issue](https://github.com/Hankanman/Area-Occupancy-Detection/issues), and
say what really happened.

## How it works

Every 30 seconds the model holds 1,500 guesses at where everyone is, including one
possible visitor. Each guess moves on the way people do, given the kind of
room, the time of day and which rooms adjoin, and is then scored against what
the sensors did: a guess with someone in the kitchen gains when the kettle goes
on. A room's probability is the share of guesses that have somebody in it.

It starts from values learned in simulated homes, so there's no waiting period.
Once a day it adjusts them to your sensors from up to 14 days of your own
history. Everything runs on your Home Assistant, and nothing leaves it.
