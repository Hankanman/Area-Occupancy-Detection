# Devices on the Floor Plan

The Occupancy page's **Floor plan** tab can show where your devices are: motion sensors, contacts, cameras, lights, speakers, Bluetooth proxies and the rest. Each is an icon where it sits in your home, taken from the device's main entity, or from its kind when it has none. Drawing the plan itself is described under [The Floor plan tab](adjacent-areas.md#the-floor-plan-tab).

A device that has been removed from Home Assistant shows as a question mark, and a disabled one as an unplugged plug. Neither is taken off the plan until you do it.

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
