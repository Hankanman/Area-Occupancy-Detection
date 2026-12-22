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

### Example: the loft while everyone's downstairs

It's a weekday evening and the family is downstairs: the living room and kitchen are occupied, and nobody has been on the landing for over ten minutes. Over the weeks, the loft has almost never been occupied in that context. So it lowers the loft's baseline, and weak evidence (a computer left drawing power) counts for less. Strong evidence still wins: a media player that is playing or paused counts as presence and can keep the loft occupied. Someone going upstairs shows at once: their motion is evidence, and the context changes too (the landing was just occupied).

When everyone has gone out, house context steps aside: [away mode](../getting-started/configuration.md) lowers every room to its away prior instead.

## Observing it

The [Diagnostics export](../technical/diagnostics.md) includes a `house_context` block under each area's `current` section:

- `current_cell`: the context the room is in now (`home|others|neighbour`)
- `current_factor`: how much that context shifts the room's baseline, in logit terms (0 is no shift)
- `cells`: for every context the room has been in, the hours observed, the hours occupied, the occupied share and its shift
- `by_factor`: the same, one factor at a time

The Occupancy page's area view shows the shift as a change in the odds, under **House context**, whenever it is noticeable.

### The Floor plan tab

If you've drawn your home in [NeonPlan 3D](https://github.com/Mastershort/neonplan3d), the page's **Floor plan** tab draws that plan as it is: each room's outline, its walls, doors and windows, one plan per floor, to scale. Rooms of your areas are coloured by who's in them now. A door or window linked to a contact sensor in NeonPlan shows open or shut, and selecting it opens the sensor. Area Occupancy only reads NeonPlan's plan, never changes it, and shows any change you make there the next time you open the tab.

The plan can also show [where your devices are](floor-plan.md).

#### Doors and neighbours

The plan's doors show which rooms people walk between. Where they disagree with the neighbours set in your areas, an admin sees a **Doors and neighbours** card under the plan:

- **A door joins two areas that aren't neighbours.** **Make neighbours** sets them as neighbours, on both sides.
- **Two neighbours on the same floor have no door between them on the plan.** Usually the plan is missing a door or an opening; add it and the suggestion goes. This is only asked once every indoor area on that floor with a neighbour there has a door into an indoor room outside that area, so a plan you're still drawing isn't questioned. If they really aren't neighbours, **Not neighbours** clears it on both sides.

Nothing changes until you choose. **Dismiss** stops a suggestion being offered again. Neighbours on different floors, joined by the stairs, are never questioned.

#### Without a drawn plan

Without NeonPlan, the tab sketches the home from these neighbours and each area's purpose, one plan per Home Assistant floor. Each room starts at the size a room of its kind usually is, every pair of neighbours shares a wall with a door in it (a room added after the plan was saved goes in a row below it, joined to its neighbours by a dashed line until it's arranged), gardens go behind the house and driveways in front, and the stairs line up between floors. Each room is coloured by what decides it now, and a dot runs between neighbours when someone moves from one into the other.

An admin can choose **Arrange rooms** to turn the sketch into the real plan:

- **Drag a wall** to resize the rooms either side of it; the house stays in one piece, and anything outside an outer wall moves with it.
- **Select a room** to type in its measured width and depth. Its neighbours give way, and the room is marked as measured (a ruler beside its size): walls and swaps then go round it.
- **Drag one room onto another**, or use the arrow keys, to swap them.

A change that would leave two neighbours without a wall for their door is refused, with the reason. The plan is saved for everyone, in centimetres; it is not part of any area's settings. **Auto arrange** forgets it, measurements included, and sketches the plan again.

#### Room shapes

Not every room is a rectangle. An admin can choose **Edit plan** to give a room any outline: an L, a T, a bay, a sloping wall. The sketch is saved first, so every room on it can be reshaped, and while you edit, the plan is drawn to scale. Once the plan holds something the sketch can't show (a room that isn't a rectangle, a door or window, an outdoor room, a room that isn't one of your areas, or an area you've removed), the tab draws the plan as it is, as it does a NeonPlan one.

- **Drag a room** to move it. Its walls line up with the rooms around it; hold **Shift** to place it freely, in 1 cm steps. It turns red while it's over another room, where it can't be left. By touch, select it first. Its doors and windows go with it.
- **Select a room** to show its corners and the length of each wall.
- **Drag a corner** to move it. Walls stay square to the plan and line up with the rooms next to them; hold **Shift** to move the corner on its own, in 1 cm steps.
- **Drag a wall** to move it straight out or in. Drag part of a straight wall, between two corners you've added, to make a bay or a recess.
- **Double-click a wall** to add a corner there, or **double-click a corner** to remove it.
- **Make an L** cuts a corner out of a rectangular room.
- **Select a wall** to type its measured length. The room is then marked as measured.
- With the keyboard, Tab reaches each corner and wall: Enter selects it, the arrow keys move it, or a selected room, 5 cm (1 cm with Shift), Delete removes a corner, and Escape lets the room go.

Each change is checked and saved for everyone straight away. One that would make walls cross, or overlap another room, is refused with the reason, and the room goes back as it was.

#### Tracing a picture of your plan

If you have a plan of your home (an estate agent's drawing, a scan, a photo of a sketch or a screenshot), put it under a floor and draw the rooms over it. In **Edit plan**, choose **Picture** beside the floor's name, then pick a PNG, JPEG or WebP file. A floor with no rooms on the plan yet is listed under the plan, so you can start by tracing. **A PDF can't be used as it is:** take a screenshot of the page and choose that. SVG isn't accepted, as it can hold scripts.

1. **Set scale:** press the two ends of a wall you have measured, on the picture, and type its length. Drag either point to adjust it. The longer the wall, the more accurate the result.
2. **Straighten:** press two points along a wall that should be straight, then **Make level** or **Make upright**. You can also type the rotation in degrees.
3. **Move** the picture by dragging it until it sits where you want it.
4. Drag, shape and add rooms over it. The rooms let the picture show through.

**Opacity** fades the picture, **Hide** takes it out of view without removing it, **Replace** swaps the file and **Remove…** takes it off the plan, asking first. With the keyboard: on the picture, Enter adds a point; the arrow keys move a point or the picture, more finely with **Shift**; Escape steps back.

A photo taken at an angle won't scale evenly: AOD can't yet straighten one by its corners, so photograph the plan square on, or use a scan.

**Where the picture goes.** Your browser shrinks it to at most 4096 pixels a side and saves it afresh, which also drops what a photo records about itself, such as where it was taken. Home Assistant keeps it in its local media library, under `area_occupancy/floor_plans/`. It can only be fetched by someone signed in, but **every signed-in user can browse the media library**, the picture included. The Floor plan tab only shows it to administrators, but that doesn't keep it from other users of your Home Assistant. The server checks what kind of file it is from its first bytes; it doesn't open the picture to check the rest. Removing or replacing it deletes the file; a file you put in that folder yourself is never deleted. Home Assistant backups include it only if you back up media.

While a picture is showing, administrators see the plan drawn as it is rather than the sketch. Pictures are for AOD's own plan, not one from NeonPlan 3D.

#### Drawing a room by its corners

While the plan is edited, **Draw a room** beside a floor's name lets you trace a room, over a picture or without one. Press each corner in turn: a line follows the pointer and shows the wall's length. Walls stay square to the one before, and corners line up with walls and corners already there; hold **Shift** for any angle. Press the first corner, double-click or press Enter to finish; if the closing wall is then slightly off square, the last corner slides along its wall (up to half a metre, never one placed with Shift or put against another room's wall, and never so as to cross a wall or a room), and otherwise you're told the last wall is slanted. **Backspace** takes back the last corner and **Escape** stops.

Then say what it is: an area that has no room yet, or a name for a room without an area. An area whose room on that floor isn't measured yet can be picked too; the outline you drew replaces it. Its doors and windows move with its walls; placed devices stay where they are, and you're told how many will be outside. If the outline overlaps another room, or can't be kept for another reason, your corners stay and the page says why.

By touch, each tap is a corner and swiping still scrolls. With the keyboard, move the crosshair with the arrow keys (finer with Shift) and press Enter to place a corner; Enter again on the last corner, or on the first, finishes.

#### Gardens, garages and rooms without sensors

The plan can hold more than the areas Area Occupancy tracks. While editing, **Add to the plan** under it offers:

- your Area Occupancy areas that aren't on it;
- **Other areas**: any other Home Assistant area, such as a hallway with no sensors or the garden;
- **Another room**: just a name and a floor, for a cupboard or a garage that isn't an area.

A tracked area whose purpose is garden or driveway arrives marked as outdoors; rooms already saved from the sketch are left as they are, so switch **Outdoor** on for them. Each arrives as a 3 m square to the right of the rooms on its floor; drag it into place and shape it like any other. An area with no floor in Home Assistant goes on the floor chosen beside the list, the ground floor unless you change it. Adding a room never changes which areas Area Occupancy tracks, and a room of an area it doesn't track is drawn plain, with no occupancy.

A selected room has these controls:

- **Outdoor:** for a garden, drive or terrace. It's drawn in a quiet green with no walls, and the house is drawn over it. Doors and windows already on its walls are kept and still drawn. A tracked area still shows its occupancy. Rooms can't overlap, so a garden that goes all round a house is more than one room.
- **Name** and **Rename:** for a room that is no area (an area's room takes the area's name).
- **Remove from plan:** takes the room off, after saying how many doors and windows go with it. The area itself, and whether it's tracked, don't change.
- **Re-sketch this floor**, beside a floor's name: puts its rooms back to the automatic sketch, after saying which doors, windows and measurements you'd lose. The sketch is put where the other floors say it lies, so one stray room comes back to the house. A device placed in one of those rooms moves with it, keeping its place within the room. Rooms that aren't tracked and other floors stay as they are. If something is added to lose while you're deciding, nothing changes and you're asked again. It can't be undone.

After removing a tracked area, the tab keeps showing the plan as drawn, since the sketch shows every area. **Back to the sketch**, under the plan, returns to it, with your arrangement, and shows the area again. It's offered when nothing else on the plan needs the drawn view.

A detached garage or shed is simply a room apart from the house, on the same floor.

#### Doors and windows

While editing the plan, an admin can also put doors and windows on the walls:

- **Add one:** select a room, then one of its walls, and choose **Add door**, **Add opening** (a gap with no door), **Add window** or **Add garage door**. It goes as near the middle of the wall as there's room for.
- **Move it:** drag it along its wall, or focus it and use the arrow keys (5 cm, or 1 cm when you hold **Shift** while dragging or pressing). To put it on another wall, delete it and add it there.
- **Change it:** select it to set its type, width, hinge side, which way it opens, and single or double doors.
- **Link a sensor:** choose the door's or window's sensor, or a garage door's cover, and the plan shows it open or shut. Sensors in the same area are listed first. Outside the editor, select the door to see the sensor's details.
- **Delete it** with its button, or the Delete key.

A door that would overlap another on the same wall, or is wider than its wall, is refused with the reason. When you reshape a room its doors and windows stay on their walls, sensors included. If a door led to a room that no longer shares the wall, it is kept and you're told.

Doors also drive the neighbour suggestions under the plan: a door between two areas that aren't neighbours offers to make them so.

While NeonPlan's plan is the one drawn, shapes, doors and windows are edited in NeonPlan.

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
