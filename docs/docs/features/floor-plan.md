---
description: Draw your home on the Occupancy page, put your devices on it and see who is where
---

# The Floor Plan

The **Floor plan** tab shows your home, one floor at a time, with each room coloured by who is in it now. You can shape the rooms, add doors and windows, put your devices where they really are and use them from there.

The plan doesn't change any probability. The one thing it can change is which rooms are [neighbours](adjacent-areas.md), and only when you press a button.

!!! info "Coming in 2027.1.1"
    The Floor plan tab arrives in Area Occupancy Detection 2027.1.1.

## Where to find it

Open **Occupancy** in the Home Assistant sidebar and choose the **Floor plan** tab. It is always there.

Everyone signed in can look at the plan, open a room and use the devices on it. Only administrators can change the plan or place devices.

## The screen

On a wide screen the whole floor is fitted to the space below the tabs, with no page scrolling. One row of buttons stands above the plan, with **Done** first while you are in a mode. Everything else is in a column on its right: the key, the rooms not on the plan, the settings of whatever you have selected, the device list, a picture's controls, the drawing panel and every question that wants an answer. A long column scrolls by itself. The plan stays the same size and in the same place while you change floors or modes. It changes only when the plan itself does, for instance when a room is moved past its edge or a picture is added, and while you [draw a room](#drawing-a-room-by-its-corners), when it draws back to leave 3 m round the house to draw in.

Room names and their state are never drawn under 14 and 12 pixels. Where a room is too small for both, the state goes first, then the name is shortened. A name moves to stay clear of device icons; where it can't, an icon may be drawn a little to one side within its own room, except while you are placing devices. Its saved position doesn't change. A name with no free place at all is drawn over the icons, and pressing it still presses the icon underneath. On a touch screen, buttons, room corners and doors have a larger area to press than they look. Where two corners' areas overlap, the nearer corner is picked.

## Floors

With more than one floor, buttons beside the plan switch between them, highest at the top; on a narrow screen they are in a row above it. Each shows a figure while someone is on that floor. Arrow keys, Home and End move between them.

Every floor is drawn at the same size and position, so stairs and outer walls stay put as you switch. The frame takes in every floor, so a large garden makes the house smaller on all of them. The page opens on the floor you last looked at in that browser, and on the ground floor the first time.

## Four ways to start

### 1. The automatic sketch

You don't have to do anything. The tab sketches your home from each area's Home Assistant floor, its purpose and its [neighbours](adjacent-areas.md#configuring-adjacency).

![The automatic sketch of a three-floor home, showing its ground floor, with a button for each floor](../images/floor-plan-sketch.png)

- Each room starts at the usual size for its kind. The sizes are not measurements.
- Neighbours share a wall with a door in it. Stairs line up from one floor to the next.
- Gardens go behind the house and driveways in front.
- A dot runs between neighbours when someone moves from one into the other.
- Without any neighbours set, the rooms stand apart.

Choose **Arrange rooms** to correct it:

- **Drag a wall** to resize the rooms either side of it. The house stays in one piece.
- **Select a room**, type its **Width (m)** and **Depth (m)** and press **Set as measured**. A measured room gets a ruler beside its size and keeps that size.
- **Drag one room onto another**, or use the arrow keys, to swap them.

A change that would leave two neighbours without a wall for their door is refused, with the reason. A room you add to AOD after saving the sketch goes in a row below, joined to its neighbours by a dashed line until you arrange it. The arrangement is saved for everyone, in centimetres; it is not part of any area's settings.

!!! warning "Auto arrange doesn't ask first"
    **Auto arrange** forgets your arrangement, measurements included, and sketches the home again.

### 2. A picture of your plan

If you have a drawing of your home (an estate agent's plan, a scan, a photo of a sketch or a screenshot), put it under a floor and draw the rooms over it.

1. Choose **Edit plan**.
2. Choose the floor the picture shows, then press **Picture** above the plan. The picture's controls open in the column on the right.
3. Press **Choose a picture** and pick a PNG, JPEG or WebP file. A PDF can't be used: take a screenshot of the page instead. SVG isn't accepted, as it can hold scripts.
4. Press **Set scale**, then press the two ends of a wall you have measured. Type its **Length (m)** and press **Set scale**. A longer wall gives a more accurate result.
5. If it is crooked, press **Straighten**, then two points along a wall, then **Make level** or **Make upright**. You can also type the **Rotation (°)**.
6. Press **Move** and drag the picture until its walls line up with your rooms.
7. [Draw your rooms](#drawing-a-room-by-its-corners) over it, corner by corner, or drag and shape the ones already there.

![Setting the scale of a picture by marking a measured wall](../images/floor-plan-picture.png)

**Opacity** fades the picture, **Hide** takes it out of view, **Replace** swaps the file and **Remove…** takes it off the plan, asking first. With the keyboard: Enter adds a point, the arrow keys move a point or the picture (more finely with **Shift**) and Escape steps back.

A floor with no rooms on the plan yet is listed beside the plan, so you can start by tracing. A photo taken at an angle won't scale evenly, and AOD can't straighten it by its corners: photograph the plan square on, or use a scan.

Read [what's private](#whats-private) before you upload one. While a picture is showing, administrators see the plan as it is rather than the sketch. Pictures are for AOD's own plan, not one from NeonPlan 3D or NextFloor.

### 3. Your plan from NextFloor or NeonPlan 3D

If you haven't drawn your home yet, we recommend [NextFloor](https://github.com/therealMRBK/NextFloor): it is free and open source, sensor models included. [NeonPlan 3D](https://github.com/Mastershort/neonplan3d), which it grew out of, works too.

Once you have drawn your home in either on the same Home Assistant, and given its rooms their areas, there is nothing to set up. The tab draws that plan as it is: rooms, walls, doors, windows and the devices you placed there, to scale.

#### Models linked to an entity

A sensor put on the plan as a model rather than as a device shows too, **once you pick its entity in the tool**. AOD has a free [sensor pack](https://github.com/Hankanman/Area-Occupancy-Detection/tree/main/extras/nextfloor) for NextFloor: motion, presence, contact and pressure sensors, Bluetooth proxies and more. In NextFloor these settings of a model are read:

- **State from** (and **Second state**): motion, presence, contact and pressure sensors are linked here.
- **Device temperature**: a thermometer's sensor, on a model 30 cm or less wide and deep. A fridge's or a 3D printer's temperature reads its inside, not the room, and **Freezer temperature** is never read.
- The model's main entity field (**Light or switch**, **TV**, **Device** and so on).

A field left on *Automatic* is not seen: the tool guesses an entity but saves nothing. *No entity* is left out as well.

- **What shows:** motion, occupancy, presence, vibration, sound, door, window and opening sensors, cameras, lights, media players, environment sensors (temperature, humidity, illuminance, air quality, pressure), and anything on a Bluetooth proxy. A fridge linked to its plug or a car to its charger stays furniture. A model from AOD's own sensor pack shows whatever you link it to.
- **One per device:** a model linked to several entities of one device (a multisensor's motion and temperature) shows one: a camera first, then motion or presence, then door or window, then environment. Links to different devices show each, on the same spot.
- **One each:** an entity that is also placed as a device is shown where the device is. Several models of one entity (a row of spotlights on one light) show once, at the first.
- **Which way it faces:** taken from the model only if it is small (30 cm or less wide and deep) and not one that hangs from the ceiling, so a bed or a sofa with an occupancy sensor has no heading. As with devices, a turn of 0 reads as unknown, so a sensor facing straight down the plan has no coverage cone.
- **Height:** only if you set the model's own height above the floor (**Height above the floor (m)**).

A NextFloor *layer* without rooms (all the trees, say) isn't shown as a floor. Its devices appear on the floor with the same Home Assistant floor or, if the layer names none, the same elevation. Where no single floor matches, they are left out: give the layer that floor in NextFloor.

Outdoor areas are coloured by what that plan says they are: green for a lawn, grey for a driveway, cream for a terrace, path or balcony, brown for a flowerbed and blue for a pool. Each shows the name you gave it there, so a patio and a flowerbed that share your Garden area can be told apart. Outdoor areas without a Home Assistant area aren't drawn.

AOD reads that plan and **never changes it**. Change it where you drew it, and the tab shows the change the next time you open it. While it is shown there is no **Edit plan** or **Place devices**. If both have a plan, NextFloor's is shown.

The other tool's plan is used only while its integration is set up and not disabled. Once neither NeonPlan nor NextFloor is set up with a plan, the tab goes back to AOD's own plan (or the sketch), which you can edit, even though a removed tool's saved file is still there. Add the tool again and its plan is shown again; the one you drew in AOD is kept. Nothing is copied from one to the other.

### 4. Your house's outline from OpenStreetMap

[OpenStreetMap](https://www.openstreetmap.org/copyright) often has the shape of your house. AOD can put it on the plan as a guide to draw your rooms inside.

1. Choose **Edit plan**.
2. Press **Use my house's outline**.
3. Read what is sent, then press **Agree and show the map**. Nothing is asked for before this.
4. The building at your home position is outlined. If it isn't your house, click the right one on the map. With the keyboard: arrows move, plus and minus zoom, and Enter picks the building at the centre.
5. Press **Use this outline**.

The outline shows on every floor, in the same place. It's centred on your rooms at first, so line it up:

- In **Edit plan**, drag its dashed line. Its walls line up with the walls of the rooms on that floor; hold **Shift** to move it freely. **Escape** during a drag puts it back.
- If rooms cover the line, press **Move the outline**: now a drag anywhere on the plan moves it. The arrow keys move it 5 cm, or 1 cm with **Shift**.
- If it's a quarter turn out from how you drew your rooms, press **Turn** there.
- Press **Done moving**, or Escape.

Only the outline moves, never your rooms, doors or devices. **Remove the outline** takes it off again.

Rooms line up with the outline too. On any floor, a room you [draw by its corners](#drawing-a-room-by-its-corners) or move, and a corner or wall you drag, goes onto its walls when within 10 cm, as it would onto another room's. A wall of the outline only counts beside it, not across the rest of the plan. The nearer of the two wins and a tie goes to the room, but a room you're drawing keeps itself square first. Hold **Shift** to ignore the outline. Where the outline's walls run at an angle, rooms line up only with its corners, from close by. It's only a guide: a room may cross it, as an outline from the map is often a little off and doesn't show how thick the walls are.

- **New homes are often not on the map yet.** Draw your rooms without it, or trace them from a [picture](#2-a-picture-of-your-plan).
- A terrace or a block may be drawn on the map as one building, and then the outline is the whole of it.
- If Home Assistant's home position was never set, the map opens far out and links to the setting.
- The outline and the map are **© OpenStreetMap contributors**, under its [licence](https://www.openstreetmap.org/copyright).

## Shaping rooms

Choose **Edit plan**. The sketch is saved first, so every room on it can be reshaped. Each change is checked and saved for everyone straight away. **There is no undo.**

The doors in the sketch come with you, as [assumed doors](#assumed-doors).

!!! info "When the sketch gives way to your plan"
    Once your plan holds something the sketch can't show (a door or window of your own, an outdoor room, a room that isn't a rectangle, a room that isn't one of your areas, a picture, a removed area or a placed device), the tab draws the plan **as it is**. The room sizes, probability bars and **Arrange rooms** of the sketch are no longer shown.

- **Drag a room** to move it. Its walls line up with the rooms around it; hold **Shift** to place it freely. It turns red over another room, where it can't be left. By touch, select it first. Its doors and windows go with it.
- **Select a room** to see its corners and the length of each wall.
- **Drag a corner** or a **wall**. Walls stay square; hold **Shift** to move a corner on its own.
- **Double-click a wall** to add a corner, or a corner to remove it.
- **Make an L** cuts a corner out of a rectangular room.
- **Select a wall** and type its measured length. The room is then marked as measured.
- With the keyboard, Tab reaches each corner and wall: Enter selects, the arrow keys move 5 cm (1 cm with Shift), Delete removes a corner and Escape lets go.

A change that would make walls cross, or overlap another room, is refused with the reason.

While you edit, the walls of the floor below show as thin, faint lines, so you can line yours up with them. The floor below is the next one down that has rooms; gardens and other open ground are left out, and the lowest floor has nothing under it. The lines are only a picture: rooms don't snap to them and they can't be selected.

### Drawing a room by its corners

While editing, **Draw a room** above the plan lets you trace a room on the floor shown, over a picture or without one.

The plan shrinks while you draw, so there is 3 m round the house to draw in, and returns to size when you finish or stop.

1. Press each corner in turn. A line follows the pointer and shows the wall's length. Walls stay square to the one before, and corners line up with the walls and corners already there; hold **Shift** for any angle.
2. Finish by pressing the first corner again, double-clicking or pressing Enter. If the closing wall is slightly off square, the last corner slides up to half a metre to square it, unless you placed it with Shift or against another room's wall. If it's still slanted, you're told.
3. Say what the room is: an area that has no room yet, or a name for a room that isn't an area.

You can also pick an area whose room on that floor isn't measured yet: your outline replaces it. Its doors and windows move with its walls. Placed devices stay where they are, and you're told how many will be outside.

**Backspace** takes back the last corner and **Escape** stops. If the outline can't be kept, because it overlaps another room for instance, your corners stay and the page says why. By touch, each tap is a corner and swiping still scrolls. With the keyboard, the arrow keys move the crosshair (finer with Shift) and Enter places a corner; Enter again on the last corner finishes.

### Rooms without sensors, gardens and garages

While editing, the column beside the plan offers:

- your AOD areas that aren't on the plan (**Add to the plan**);
- **Other areas**: any other Home Assistant area, such as a utility room or the garden;
- **Another room**: a name and a floor, then **Add room**, for a cupboard or a garage that isn't an area.

Each arrives as a 3 m square to the right of the rooms on its floor. Drag it into place and shape it. An area with no floor in Home Assistant goes on the floor chosen beside the list. Adding a room never changes which areas AOD tracks, and a room of an area it doesn't track is drawn plain grey.

A selected room has these controls:

- **Outdoor:** for a garden, drive or terrace. It is drawn green with no walls, and the house is drawn over it. Doors and windows already on its walls are kept and still drawn, and a tracked area still shows its occupancy. A tracked area whose purpose is garden or driveway arrives marked as outdoors; a room already saved from the sketch doesn't, so switch it on. Rooms can't overlap, so a garden all round a house is more than one room.
- **Name** and **Rename:** for a room that is no area.
- **Remove from plan:** takes the room off, after saying how many doors and windows go with it. The area and its tracking don't change.

A detached garage or shed is simply a room apart from the house, on the same floor.

After removing a tracked area, **Back to the sketch** returns to the sketch, with your arrangement, and shows every area again. It is offered when nothing else on the plan needs the drawn view.

### Re-sketching a floor

**Re-sketch this floor**, above the plan, puts the shown floor's tracked rooms back to the automatic sketch. It first says what you will lose:

- their shapes and places;
- their doors and windows, with the sensors linked to them;
- their measurements.

Neighbouring rooms get [assumed doors](#assumed-doors) again, except where you deleted one. Placed devices in those rooms move with them. Untracked rooms and other floors stay as they are. The sketch is put where the other floors say it lies, so one stray room comes back to the house. If there is more to lose by the time you confirm, nothing changes and you're asked again. **It can't be undone.**

## Doors and windows

While editing:

- **Add one:** select a room, then one of its walls, and choose **Add door**, **Add opening** (a gap with no door), **Add window** or **Add garage door**. It goes as near the middle of the wall as there is room for. On a wall two rooms share, add it once.
- **Move it:** drag it along its wall, or use the arrow keys (5 cm, or 1 cm with **Shift**). To put it on another wall, delete it and add it there.
- **Change it:** select it to set its **Type**, width (type it, then **Set width**), how many doors, the hinge side and which way it opens.
- **Link a sensor:** pick it under **Sensor**: a door or window sensor, or a garage door's cover. Sensors in the same area are listed first.
- **Delete it** with **Delete**, or the Delete key.

A door that would overlap another, or is wider than its wall, is refused. When you reshape a room, its doors and windows stay on their walls, sensors included. If a door led to a room that no longer shares the wall, it is kept and you're told.

A door with a sensor follows it live:

| A door looks | It means |
|---|---|
| Swung open, thick orange, the swing filled in | Open |
| Closed: a solid bar in the wall, no swing | Shut |
| Swung open, thin grey, a dashed swing (as on an architect's drawing) | No sensor, or the sensor is unavailable or unknown |

A window works the same way: a thick bar when shut, two casements ajar when open, and a thin pane with no reading. A garage door is a solid bar when shut, shows its panel overhead when open, and is a dashed line with no reading. Outside the editor, select a door or window with a sensor to see the sensor's details.

While NeonPlan's or NextFloor's plan is shown, edit doors and windows there.

### Assumed doors

The sketch puts a door between neighbouring rooms. Choosing **Edit plan** or **Place devices** saves those doors with the rooms, each in the same place, as an **assumed door**: drawn dashed, and listed in the key. It is a guess from your neighbour settings, not something AOD knows about your home. Changing a neighbour setting later doesn't change the assumed doors on a plan you've drawn.

- **Keep this door**, or move or change it in any way, and it becomes a door of your own. Moving or reshaping a room doesn't.
- **Delete** it and it stays deleted: no door is assumed between those two areas again, in the sketch or the plan, until you press **Auto arrange**.
- An assumed door goes if its two rooms no longer meet at it, or if you put a door or window of your own between them.
- Where you have already put a door or window between two rooms, none is assumed.
- Assumed doors are ignored by [neighbour suggestions](#neighbour-suggestions).
- With nothing else added, **Done** returns to the sketch.

A plan you were already drawing before this gains no assumed doors.

### Neighbour suggestions

Where the doors on the plan disagree with the neighbours set in your areas, an administrator sees a **Doors and neighbours** card beside the plan:

- **A door joins two areas that aren't neighbours.** **Make neighbours** sets them as neighbours, on both sides.
- **Two neighbours on the same floor have no door between them.** Usually the plan is missing a door or an opening: add it (in NeonPlan or NextFloor, if that's your plan) and the suggestion goes. If they really aren't neighbours, **Not neighbours** clears it on both sides.

A missing door is only asked about once every indoor area on that floor with a neighbour there has a door into an indoor room outside that area, so a plan you're still drawing isn't questioned. A door, an opening or a garage door counts, but an [assumed door](#assumed-doors) doesn't. Doors to the outside and windows don't, even where the garden is drawn as a room. There is also nothing to ask until at least one door on the floor joins two of your AOD areas.

Nothing changes until you choose. **Dismiss** stops a suggestion being offered again. Neighbours on different floors are never questioned. A door into a room AOD doesn't track, such as a landing, joins nothing, but two neighbours with doors into the same one are never questioned: people do walk between them. A hallway drawn as several rooms counts as one when doors join them, or when they share a Home Assistant area.

### When an area moves to another floor

A room stays on the floor it was drawn on. If you then put its area on another floor in Home Assistant, an administrator sees the difference beside the plan, with two choices:

- **Move room** puts it on its area's floor, with its own doors and windows and the devices in it ([assumed doors](#assumed-doors) go). It keeps its shape and position. If another room is already there, it goes beside the other rooms, for you to drag into place in **Edit plan**.
- **Dismiss** leaves it where it is, and doesn't ask again unless the area moves to yet another floor.

An area with rooms on several floors, such as a stairwell, isn't asked about. The automatic sketch needs none of this: it always follows Home Assistant's floors.

## Placing devices

Choose **Place devices**. The devices not yet on the plan are listed beside it (below it on a narrow screen), grouped by area and kind, with **Search** and a kind filter.

- **Drag** a device from the list onto the plan. By touch, drag it by the handle at the end of its row.
- Or **select** it, then press the plan where it is.
- Or select it, choose a **Room** and press **Place in room**. This works with the keyboard alone.

Areas with a room on the plan are listed first. Dragging near the top or bottom of the screen scrolls the page.

On a narrow screen the list is in a sheet instead: press **Devices to place** at the bottom of the screen. Choosing a device closes the sheet and leaves a bar naming it, so the plan is clear for you to press; the bar also has **Room**, **Place in room** and **Cancel**. Nothing is dragged from the sheet. **Close**, Escape, a press outside it or a swipe down closes it.

To move a device, drag it, or focus it and use the arrow keys (5 cm, or 1 cm with **Shift**). Press Delete, or **Remove from the plan**, to take it off. Enter picks a device, and Enter again goes to its settings; Escape lets it go. A device dragged off the plan goes back where it was. To move one to another floor, select it and choose its **Floor**: it keeps the same position.

![Placing devices: the list, the selected device's settings and what each motion sensor can see](../images/floor-plan-placing.png)

### Auto-place

**Auto-place** puts each listed device into its area's room, spread out. The button says how many it will place (1,000 at most in one go), and the search and kind filter limit it. Devices whose area has no room on the plan stay in the list. So does a device with one of its entities already placed by hand.

These positions are **guesses**. Auto-place doesn't know which wall your sensor is on. A guess has a dashed outline, and anything reading the plan is told it is one. **Place in room** is a guess too. Move the device to where it is, or select it and press **It's right**.

**Remove N guesses** takes off every guess you haven't touched, without asking first. A guess you have moved, confirmed or given any setting stays. So does anything another administrator has done since.

### Height, heading, field of view and range

Select a device to set:

| Setting | Meaning |
|---|---|
| **Kind** | What it is. AOD assumes one until you choose. |
| **Height (m)** | Above its room's floor. **Use the usual** fills in a usual height for its kind. (Motion 2.2 m, lights at the ceiling, presence and environment sensors 1.5 m.) |
| **Heading (°)** | Which way it faces: 0 is down the plan, 90 left, 180 up, 270 right. |
| **Field of view (°)**, **Range (m)** | What it can see. Shown as "assumed" until you type your own. |

Only what you say is saved: a height or heading left empty stays unknown. Empty a box to forget it. Numbers take a point or a comma (1.5 or 1,5); anything else is refused and the saved value kept. You can also drag the round handles round a selected sensor to set its heading, field of view and range, or focus one and use the arrow keys. The arrows move 5° or 25 cm (1° or 5 cm with **Shift**); **Home** and **End** give the smallest and largest. A device with no heading has a heading handle only: drag it, or press the arrow pointing the way the sensor faces. **Escape** cancels a drag.

Devices are placed on AOD's own plan only. For a NeonPlan or NextFloor plan, place them there.

### Bluetooth receivers

With [Bermuda](../getting-started/works-well-with.md#bermuda) set up, **Place devices** names the Bluetooth receivers it uses that aren't on the plan yet. Choose a name to place that device as any other. A placed receiver is marked when its Home Assistant area differs from the room it's drawn in, or when it has no area: Bermuda goes by the area, and can't tell a room from a receiver without one. AOD never changes an area; **Open its device page** takes you to where you can. On a NeonPlan or NextFloor plan, administrators see the same notes beside the plan.

Three or more on a floor also give [a rough position](#roughly-where-in-the-room) for carried devices.

A receiver is named only when Home Assistant's Bluetooth integration has exactly one device for the address Bermuda's distance sensors carry, so some may be left out, and none are known until Bermuda tracks a device.

## Using the plan

### Colours

| A room looks | It means |
|---|---|
| Strong amber | Someone moving |
| Pale amber | Someone still, or occupied |
| White | Empty |
| Striped | Motion it doesn't trust (not with the [whole-home model](whole-home-model.md)) |
| Dashed edge | Staying occupied: held on while the evidence is weak |
| Grey | A room AOD doesn't track |
| Green | Outdoors (see below for a NeonPlan or NextFloor plan) |

Each room also shows its probability. Select a room to open its **Area** tab.

A device's icon shows its live state in Home Assistant's colours: a light takes its own colour, motion pulses, an unavailable device is faded and an environment sensor shows its reading. A removed device shows as a question mark and a disabled one as an unplugged plug; both stay on the plan until you remove them.

### Carried devices

Devices ticked under [Carried devices](../getting-started/works-well-with.md#bermuda) show in the room [Bermuda](https://github.com/agittins/bermuda) puts them in, named after their owner when exactly one person uses them and that person has no other ticked device, else by the device's name. Bermuda names the room, so they sit together in a row under the room's name; with receivers placed on the plan, you can also see [roughly where in it](#roughly-where-in-the-room). They move as soon as the device's **Area** sensor does. Tap one for that sensor's details; where they don't all fit, **+2** (or however many) lists them all. A device Bermuda can't place is listed beside the plan as **Not found**, and one in a room the plan doesn't have as **Not on the plan**. They show on the drawn plan, not on the automatic sketch or while you edit rooms or place devices.

### Roughly where in the room

A soft shaded circle shows roughly where in its room a carried phone or tag is. It surrounds the device's marker, or a dashed line joins the two. Where a room has two circles, each carries its device's name if there is clear floor for it, and otherwise a line says which marker it belongs to. The circle is as big as the doubt: in simulation, the device is inside it about two times in three. It is never an exact spot, and it is often well out. Nothing else reads it: it doesn't affect occupancy, isn't recorded and isn't learnt from.

To set it up:

1. Set up [carried devices](../getting-started/works-well-with.md#bermuda).
2. Place at least three of Bermuda's [receivers](#bluetooth-receivers) on the same floor of the plan, where they really are. On a NeonPlan or NextFloor plan, place them in that tool.
3. Turn on each carried device's **Distance to** sensors for those receivers, which Bermuda leaves off. The [Bermuda guide](../getting-started/works-well-with.md#bermuda) does it when you tick a device, and a repair offers it if they are off later. AOD never turns them on without asking, and leaves alone any you turned off yourself. **Place devices** also names them for administrators (on a NeonPlan or NextFloor plan, beside the plan), with a link to the device's page.

There is no circle, and the marker is as before, when:

- fewer than three placed receivers on the room's floor have a distance from the last minute;
- the distances don't narrow it down much more than "somewhere in this room";
- the pattern between the distances (whichever is longer than which, and by what share) fits a spot more than a quarter of a metre outside the room better than any inside it. Distances that all read long or short together don't count against the room;
- the area has more than one room on the plan;
- its marker is folded into **+2**, or you are editing rooms or placing devices.

So that it doesn't come and go as the distances wobble, a circle is kept more readily than it is started, and stays for up to 30 seconds after the distances last supported it. That means one can still be shown for half a minute after the fresh distances stop. It goes at once when Bermuda's room changes.

The circle only says where in **Bermuda's room** the device may be, not whether it's in that room. While Bermuda still names a room someone has just left, the circle usually stays there with the marker.

Bermuda's room always wins: the circle is only ever looked for inside it. A device just the other side of a wall can still be given one. You see a circle only if you can see the device's **Area** sensor.

#### How far out it is

These figures come from simulated homes with made-up noise in the distances, **not from a real home**. Much of the noise is assumed, so yours could do better or worse. Errors are in metres, given as median / 90th percentile (half of the answers are closer than the first; nine in ten are closer than the second). The room's centre and the nearest receiver are what you'd get by guessing either instead. The figures are for a circle worked out afresh: one that is being kept, or has not yet caught up with a move, can be further out. For a simulated phone lying still in a 4 × 4 m room, counting the kept circles raised the typical error from 0.90–1.03 m to about 1.05 m with receivers spread about, and left it about the same with four in the corners.

| Receivers, room | Gives an answer | Circle's centre | Room's centre | Nearest receiver |
|---|---|---|---|---|
| 3, 4 × 4 m | 25% | 1.11 / 2.01 | 1.49 / 2.02 | 1.58 / 3.00 |
| 4, 4 × 4 m | 30% | 1.05 / 2.14 | 1.46 / 1.97 | 1.53 / 3.16 |
| 6, 4 × 4 m | 41% | 1.04 / 1.91 | 1.39 / 1.97 | 1.66 / 3.12 |
| 4, 6 × 5 m | 32% | 1.51 / 2.93 | 1.94 / 2.73 | 2.33 / 4.50 |
| 4 in the room's corners, 4 × 4 m | 60% | 0.94 / 1.53 | 1.51 / 2.04 | 1.03 / 2.19 |

**A circle is shown more often than the "gives an answer" column says**, because it is kept for up to 30 seconds: for a simulated phone lying still in a 4 × 4 m room it was on screen 43–82% of the time, against 21–56% without keeping.

With receivers spread through a home as usual, a fresh answer is mostly not to be had. When there is one, its centre is typically about 1 m out: about 0.4 m better than guessing the room's centre, though the bad cases are no better, and about a third of answers are worse than the centre. Only several receivers in the same room clearly help. `scripts/simulate_plan_position.py` reproduces the table; how often a kept circle shows was measured separately.

### Tap and hold

![Holding a media player shows its entities beside it](../images/floor-plan-hold.png)

**Tap** an icon (or press Enter) for the device's usual action. **Hold** it (or right-click, or press **Shift+Enter** or the menu key) to see all its entities beside it, with their states. You can work switches, lights, fans and media players there, and open anything else for its details. Settings and diagnostic entities are listed separately. Escape, a press outside, tabbing past either end or scrolling the icon out of sight closes it. On a narrow screen they open in a sheet at the bottom of the screen; its close button, Escape, a press outside it or a swipe down closes it. A press that drifts, scrolls or lasts half a second is never a tap.

A tap switches something only when Home Assistant leaves no doubt what the device is:

- A light, switch, fan, humidifier or toggle helper is turned on or off. A media player is played or paused.
- A device with a light as its main feature toggles that light. (If you set its **Kind** to something other than Light, it doesn't.)
- With a mix of a light and a switch, fan, humidifier or media player, choosing **Kind** Light or Media toggles the light or plays the player.
- With several kinds of thing to switch and no light, the media player comes first, then a fan, a humidifier and a switch.
- A single entity placed on the plan follows the same rules; one hidden in Home Assistant only opens its details.
- A device with several equal things (a two-gang switch), or a light beside a switch or fan, shows them all so you can choose.

**A tap on Automatic never switches:**

- a device that has anything like a lock, cover, garage door, valve, alarm panel, siren, vacuum, thermostat, water heater or camera, even if that part is disabled or hidden;
- a device with a door, garage door, opening, window, lock, gas, smoke, carbon monoxide, moisture, safety, heat or running sensor, on itself or on the device it is connected through;
- a motion, presence, door, window, camera or environment device (its light is only an indicator);
- a settings or diagnostic entity, or a hidden or disabled one;
- a device that is unavailable, removed or disabled.

It opens the details, or the device's entities, instead.

!!! danger "A plain switch does toggle"
    AOD can't tell what a relay is wired to. If Home Assistant shows it only as an ordinary switch, with no lock, cover or sensor beside it, **a tap will switch it**, even if it runs an oven, heater, pump, valve, siren or garage door.

    To stop that, either select the device under **Place devices** and set **A tap** to **Shows details**, or use Home Assistant's **Change device type of a switch** helper to make it a lock, cover, valve or siren.

**A tap** can be **Automatic**, **Shows details**, or one of the device's lights, switches, fans, humidifiers, toggle helpers or media players. An entity you choose is worked even if the device has a lock or a door sensor, because you have said so; the hint under the box says why Automatic doesn't. Locks, covers, valves and alarms can't be chosen. If the chosen entity later goes, a tap shows details until you choose again. The choice is for AOD's own plan only.

Home Assistant still decides what each user may do. It says so when it refuses. An open page takes another administrator's change to the plan within seconds, and fetches it again when you come back to it.

## Coverage

**Show coverage** draws what motion sensors, presence sensors and cameras can see. It is on while you place devices and off otherwise.

![Coverage: dashed edges are assumed, solid edges are yours, and a thick edge is an active sensor](../images/floor-plan-coverage.png)

| Edge | Meaning |
|---|---|
| Dashed | The field of view or range is assumed |
| Solid | You have set both |
| Thick | The sensor is detecting now (it pulses unless you ask for less motion) |
| Grey | The sensor is unavailable or unknown |

A device with **no heading has no cone**, as nobody has said which way it faces (one that sees all round, 360°, needs none). Walls block the view, whatever their height. A door counts as open even when it is shut, and only a camera sees through a window. On a NeonPlan or NextFloor plan, its free-standing walls block too (they aren't drawn here).

**Coverage is a picture only. It doesn't affect occupancy in any way.** It helps you check where your sensors point.

## Zooming

| To                  | Touch                                   | Mouse and keyboard                    |
| ------------------- | --------------------------------------- | ------------------------------------- |
| Zoom                | Pinch, or the **+** and **−** buttons   | Scroll, or the **+** and **−** buttons (or keys, with the focus on the plan) |
| Zoom in on a spot   | Double-tap an empty part of the plan    |                                       |
| Move about          | Drag with one finger                    | Drag, or scroll sideways              |
| See the whole plan  | The button under **−**, or double-tap   | The button under **−**, or **0**      |

Unzoomed, a finger on the plan scrolls the page as usual. On a phone the plan's space grows as you zoom, as far as the bottom of the screen; the spot between your fingers stays put while you pinch, and when you let go the plan slides up to fill any space left under it. Drag to see the rest. The zoom and the place you're looking at stay as you change floors or modes, and are forgotten when you leave the tab.

## On a phone

![The floor plan on a phone](../images/floor-plan-phone.png){ width="300" }

The floor buttons are above the plan, and what stands in the right-hand column on a wide screen is under it, with the selected thing's controls kept at the bottom of the screen. Selecting a room scrolls it clear of them. The whole floor shows at once, however large the garden: it is drawn small enough to fit both the width and the height of the screen. With little room a name is shortened or left out (the colour still says who's there), device icons shrink and readings are hidden. All of it comes back as you [zoom in](#zooming).

## What's private

- A picture of your plan is kept in Home Assistant's media library, under `area_occupancy/floor_plans/`. The tab shows it to administrators only, but **any signed-in user can browse the media library and open it**. It can't be fetched without signing in.
- Your browser shrinks the picture to at most 4096 pixels a side and saves it afresh, which drops what a photo records about itself, such as where it was taken. The server checks what kind of file it is from its first bytes; it doesn't open the picture to check the rest.
- Removing or replacing the picture deletes the file. A file you put in that folder yourself is never deleted. Home Assistant backups include it only if you back up media.
- The floor plan sends nothing outside your Home Assistant, with one exception you have to agree to each time: [the house outline](#4-your-houses-outline-from-openstreetmap). Its map comes from OpenStreetMap's servers, asked by your Home Assistant server and not your browser. It opens on your home, so they learn where that is to within a few houses, and your home's internet address. [What is sent, in full](../technical/floor-plan-format.md#finding-your-house-what-is-sent).

## Limits

- No undo. **Auto arrange**, **Re-sketch this floor**, **Remove N guesses** and deleting a door can't be taken back.
- A PDF or SVG can't be used as a picture, and a photo can't be straightened by its corners.
- Walls are flat: coverage takes no account of their height or of furniture.
- Auto-place only knows a device's room, not its wall.
- A tap can't tell what a plain switch is wired to (see [above](#tap-and-hold)).
- A NeonPlan or NextFloor plan is read only.

How the plan is stored is described in the [Floor Plan Format](../technical/floor-plan-format.md).
