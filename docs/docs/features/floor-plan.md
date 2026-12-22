# Devices on the Floor Plan

The Occupancy page's **Floor plan** tab can show where your devices are: motion sensors, contacts, cameras, lights, speakers, Bluetooth proxies and the rest. Each is an icon where it sits in your home, taken from the device's main entity, or from its kind when it has none. Drawing the plan itself is described under [The Floor plan tab](adjacent-areas.md#the-floor-plan-tab).

A device that has been removed from Home Assistant shows as a question mark, and a disabled one as an unplugged plug. Neither is taken off the plan until you do it.

## Using devices

Outside **Edit plan** and **Place devices**, each icon shows its device's live state in Home Assistant's state colours: a light takes its own colour, motion pulses, an unavailable device is faded and an environment sensor shows its reading. Anyone who can open the page can use them, on a NeonPlan plan too; Home Assistant decides what each user may do, and says so when it refuses.

**Tap** an icon (or press Enter) for the device's default action. A tap switches something only when Home Assistant's registry leaves no doubt what it is; otherwise it opens details or the dialog, and you switch it from there. The first row that fits decides:

| The device | A tap |
|---|---|
| Removed or disabled, or with nothing to show | Opens the dialog |
| Has anything other than lights, switches, fans, humidifiers, toggle helpers, media players, sensors, buttons, numbers, selects, events, updates, texts, times, dates, trackers, images, scenes, remotes and notifiers: a lock, cover, valve, alarm panel, siren, vacuum, thermostat, water heater, camera or anything else, even disabled or hidden | Opens details |
| Has a binary sensor for a garage door, door, opening, window, lock, gas, smoke, carbon monoxide, moisture, safety, heat or running, on it or on the device it is connected through, even disabled or hidden | Opens details |
| Is of a sensing kind: motion, presence, door, window, camera or environment | Opens details |
| Has a light that is its main feature (Home Assistant gives that entity no name of its own), and you haven't chosen another **Kind** | Toggles that light, whatever is beside it |
| Has a light together with a switch, fan, humidifier or media player (an indicator may be either), and you haven't chosen its **Kind** | Opens the dialog |
| Has such a mix, and you chose Light or Media | Toggles the light, or plays or pauses the player. Any other Kind opens the dialog |
| Has two or more equal switches, lights, fans or players (a two-gang switch) | Opens the dialog |
| A light, switch, fan, humidifier or toggle helper (`input_boolean`) | Turns it on or off |
| A media player that can play or pause | Plays or pauses |
| Anything else, or unavailable | Opens details |

Configuration and diagnostic entities, and hidden and disabled ones, are never what a tap switches, so a smart plug with power sensors toggles the plug. With more than one kind of thing to switch (and no light), a media player comes before a fan, then a humidifier, then a switch. A single entity placed on the plan follows the same rules, and one hidden in Home Assistant only opens details.

**What AOD can't tell apart:** a relay that Home Assistant shows only as an ordinary switch, with no lock, cover or contact sensor beside it, **will toggle** on a tap, whatever is wired to it: an oven, a heater, a valve, a siren or a garage door. If that matters, use Home Assistant's **Change device type of a switch** helper to make it a lock, cover, valve or siren, which a tap never works.

An open page takes another admin's change to the plan within seconds, and fetches it again when you come back to it.

**Hold** an icon (touch and hold, or press and hold the mouse), right-click it, or press **Shift+Enter** or the menu key, to open all of the device's entities beside it, with their states. Switches, lights, fans and media players can be worked there; select a row for anything else. Configuration and diagnostic entities are listed separately. Escape, a press outside, tabbing past either end or scrolling its icon out of sight closes it. A press that drifts, scrolls or lasts half a second is never a tap.

**Choose what a tap does.** While placing devices, an admin can select a device and set **A tap** to **Automatic** (the table above), **Shows details**, or one of its lights, switches, fans, humidifiers, toggle helpers or media players. A chosen entity is worked even if the device has a lock or a door sensor, because you have said so; the hint under the choice says why Automatic doesn't. Locks, covers, valves and alarms can't be chosen. If the chosen entity is later removed, disabled, hidden or moved to another device, a tap shows its details, or all its entities where there is no one to show (a two-gang switch), until you choose again. The choice is kept on AOD's own plan only.

## Placing devices

An admin can choose **Place devices** under the plan. A list of the devices not yet on it appears beside the plan (below it on a phone), grouped by area and then by kind, with a search box and a kind filter. Areas with a room on the plan come first.

There are three ways to place one:

- **Drag it** from the list onto the plan. By touch, drag it by the handle at the end of its row; held near the top or bottom of the screen, the page scrolls.
- **Select it**, then press the plan where it is.
- **Select it**, choose a room, and press **Place in room**. It goes to the clearest spot in the room, clear of the room's name. This works with the keyboard alone.

To move a device, drag it, or focus it and use the arrow keys (5 cm, or 1 cm with **Shift**). Press Enter on it to pick it, and again to go to its settings. Dragged off every floor, it goes back where it was. Press Delete to take it off the plan, and Escape to let it go, or to stop placing.

Placing your first device can change how the tab looks: a sketched home is then drawn as the plan is, so that positions have rooms that stay put.

## Auto-place

Once devices have areas in Home Assistant, **Auto-place** puts each one that's in the list into its area's room, spread out and, where there's room, off the room's name. The button says how many it will place (1,000 at most in one go), and the search and kind filter limit it to what they show. Devices whose area has no room on the plan stay in the list, as does one with an entity already placed by hand.

These positions are guesses, and are kept as guesses: their icons have a dashed outline, and anything reading the plan sees them marked. **Place in room** chooses a spot for you too, so it's marked the same way. Move a device to where it is, or select it and choose **It's right**.

**Remove guesses** takes off the plan every guess that's still untouched. One you have moved, confirmed, or given a height, kind, heading, field of view, range or tap stays, and so does anything another admin has done since.

## What you can say about a device

Select a device on the plan to set:

| Field | Meaning |
|---|---|
| **Kind** | What it is. Area Occupancy assumes one from the device's entities until you choose. |
| **Height** | Above its room's floor, in metres. |
| **Heading** | Which way it faces, for motion and presence sensors and cameras: 0 is down the plan, 90 left. |
| **Field of view**, **Range** | What it can see. |

Only what you say is saved. A height or heading you leave empty stays unknown, for Area Occupancy and for anything else that reads the plan. The usual height for a kind (motion 2.2 m, lights at the ceiling, presence and environment sensors 1.5 m) is offered as a button, and an assumed field of view or range shows as assumed until you type your own. Numbers take a point or a comma (1.5 or 1,5); anything else is refused and the saved value kept. Empty a field to forget it.

Devices are placed on Area Occupancy's own plan only. A plan drawn in NeonPlan 3D is read, never written: place its devices there.

## Sensor coverage

The plan can show what motion sensors, presence sensors and cameras can see: a cone from each, stopped by walls. **Show coverage** (under the plan) turns it on and off. It starts on while you're placing devices and off otherwise, and your choice lasts until you leave the page.

- While its sensor is on, a cone's edge is thick, and pulses unless you've asked for less motion (a camera: its motion sensor, or else while it records or streams). Cones are outlines only, so the room's own colour still says whether someone is there. One whose sensor is unavailable or unknown is drawn as a grey outline.
- A device with no heading has no cone, as nobody has said which way it faces. One that sees all round (360°) needs none.
- A dashed edge means the field of view or range is assumed, until you say yours.
- The plan is taken as flat: a wall of any height blocks. A door counts as open whether or not it's shut, and a window lets only a camera see through. In a plan from NeonPlan 3D, its free-standing walls block too (they aren't drawn here).

While placing, select a device to turn it and size its cone on the plan: drag the round handles for heading, field of view (on the cone's edge) and range, or focus one and use the arrow keys (5° or 25 cm; with **Shift**, 1° or 5 cm; **Home** and **End** give the narrowest and widest, or shortest and longest). A device with no heading has a heading handle alone: drag it, or press the arrow that points the way the sensor faces. **Escape** cancels a drag.

**Cones don't affect occupancy in any way.** They are a picture to help you check where your sensors point; no probability uses them.

How placements are stored is described in the [Floor Plan Format](../technical/floor-plan-format.md#devices).
