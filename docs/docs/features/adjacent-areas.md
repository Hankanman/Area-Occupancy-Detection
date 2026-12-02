---
description: Let the rest of the house, and each room's neighbours, shape its occupancy
---

# Adjacent Areas and House Context

Whether a room is occupied depends on the rest of the house: whether anyone is home, how many other rooms are occupied, and how recently a room next door was. From 2026.12.1 each room learns how much these matter **from its own history**, and adjusts its baseline (its prior) accordingly. This is the room's *house context*.

Adjacency, the rooms you mark as physically connected, is one of the things house context looks at: how long ago a neighbouring room was last occupied.

!!! info "Replaces the adjacency boost"
    Before 2026.12.1, adjacent rooms nudged each other through a fixed "boost" and a "decay slowdown" with hand-picked strengths. House context learns the same kind of effect from what actually happens in your home, room by room, so those are gone.

## Configuring adjacency

Adjacency is configured per area, in the area's options:

1. Open the area you want to configure and find the **Adjacent Areas** field on the basics step.
2. Select the other configured areas that are physically connected to this one.

!!! info "Configuration is symmetric"
    You only need to set this from one side. Adding Bedroom as adjacent to Hall automatically adds Hall as adjacent to Bedroom too — the integration writes both directions when you save. You can also edit it from either area and the result is the same.

There's no strength or weight to set, by design: how much a neighbour matters is learned.

## What each room learns

Every room keeps a running tally of how often it was occupied in each *context*, made of three things:

- **Anyone home**: someone home (by the phones, or people moving about), the house away (see [away mode](../getting-started/configuration.md)), or unknown (nobody tracked).
- **Other rooms occupied right now**: none, one, two, or three or more.
- **How long since a neighbouring room was occupied**: under a minute, 1 to 3 minutes, 3 to 10 minutes, or longer (or never). These are bands rather than one fixed window, so each room learns which spans matter for it: a hallway might matter for a minute, a kitchen-diner for ten.

When the room is in a context it has spent real time in, its baseline moves towards how often it was occupied in that context. A context it has rarely seen moves it hardly at all. The shift is bounded, and a room with less than a day of history isn't shifted at all, so a new install or a new room behaves exactly as without it.

### Example: an empty house with the TV on

Everyone has left for the day except the cat. In the living room, the context "nobody home, no other rooms occupied, no neighbour for over ten minutes" has, over the weeks, almost never coincided with someone actually being there. So that context lowers the living room's baseline, and a TV coming on by itself on a timer doesn't read as someone watching. Someone walking in shows at once: their motion is evidence, and the context changes too (another room was just occupied).

## Observing it

The [Diagnostics export](../technical/diagnostics.md) includes a `house_context` block under each area's `current` section:

- `current_cell`: the context the room is in now (`home|others|neighbour`)
- `current_factor`: how much that context shifts the room's baseline, in logit terms (0 is no shift)
- `cells`: for every context the room has been in, the hours observed, the hours occupied, the occupied share and its shift
- `by_factor`: the same, one factor at a time

The Occupancy page's area view shows the shift as a change in the odds, under **House context**, whenever it is noticeable.

## FAQ

**Does this work immediately after I configure two areas as adjacent?**
The neighbour bands need history like everything else. The room needs a day of counted time before context shifts it at all, and each context needs a few hours of its own before it shifts the room much.

**Can I control how strongly one area influences another?**
No. It's learned from your home's history, room by room.

**Do I need to configure adjacency in both directions?**
No — configuring it on either area applies it to both, automatically.

**What if I don't configure any adjacent areas?**
House context still uses whether anyone is home and how many other rooms are occupied. Only the neighbour bands need adjacency; without it, every room is always in the "longer or never" band.

**Will this work for areas that aren't physically adjacent?**
It's meant for physically connected rooms. Marking unrelated rooms as adjacent just makes the neighbour bands less informative, and the room learns that they matter little.
