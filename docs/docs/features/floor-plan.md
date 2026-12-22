# Devices on the Floor Plan

The Occupancy page's **Floor plan** tab can show where your devices are: motion sensors, contacts, cameras, lights, speakers, Bluetooth proxies and the rest. Each is an icon where it sits in your home, taken from the device's main entity, or from its kind when it has none. Drawing the plan itself is described under [The Floor plan tab](adjacent-areas.md#the-floor-plan-tab).

A device that has been removed from Home Assistant shows as a question mark, and a disabled one as an unplugged plug. Neither is taken off the plan until you do it.

## Using devices

Outside **Edit plan** and **Place devices**, each icon shows its device's live state in Home Assistant's state colours: a light takes its own colour, motion pulses, an unavailable device is faded and an environment sensor shows its reading. Anyone who can open the page can use them, on a NeonPlan plan too; Home Assistant decides what each user may do, and says so when it refuses.

**Tap** an icon (or press Enter) for the device's default action. Only these act:

| The device's entity | A tap |
|---|---|
| Light, switch, fan, humidifier, toggle helper (`input_boolean`) | Turns it on or off |
| Media player that can play or pause | Plays or pauses |
| Anything else: sensors, locks, covers (garage doors, gates, blinds), alarm panels, valves, sirens, vacuums, buttons, scripts, anything unavailable | Opens Home Assistant's details for it |

The default is worked out from the device's main entities, never its configuration, diagnostic, hidden or disabled ones, so a smart plug with power sensors toggles the plug. Three rules keep it predictable:

- A device with two or more equal switches or lights (a two-gang switch) has no single default: a tap opens the dialog.
- A device that is also something a tap never works (a lock, a cover, a thermostat) opens that thing's details, not a switch beside it.
- A device of a sensing kind (motion, presence, door, window, camera, environment) opens its sensor, not a light or switch such as an indicator LED. If it's really a light or a switch, change its **Kind** under Place devices.

**Hold** an icon (touch and hold, or press and hold the mouse), right-click it, or press **Shift+Enter** or the menu key, to open all of the device's entities beside it, with their states. Switches, lights, fans and media players can be worked there; select a row for anything else. Configuration and diagnostic entities are listed separately. Escape or a press outside closes it.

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

**Remove guesses** takes off the plan every guess that's still untouched. One you have moved, confirmed, or given a height, kind, heading, field of view or range stays, and so does anything another admin has done since.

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

How placements are stored is described in the [Floor Plan Format](../technical/floor-plan-format.md#devices).
