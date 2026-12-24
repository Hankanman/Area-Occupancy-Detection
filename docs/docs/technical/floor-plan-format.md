# Floor Plan Format

This page is for people reading the data. To draw and use a plan, see the [Floor Plan guide](../features/floor-plan.md).

AOD keeps the home's floor plan in the same layout as [NeonPlan 3D](https://github.com/Mastershort/neonplan3d), the most-used floor plan for Home Assistant, and its free fork [NextFloor](https://github.com/therealMRBK/NextFloor). It uses a subset of NeonPlan's building format, with the same names and conventions:

- **A plan drawn in NeonPlan or NextFloor** is used as it is, with nothing to convert (#965).
- **The format is proven** in thousands of homes.
- **Other floor plans** have one well-documented layout to read.

The format is data only: AOD uses no NeonPlan code.

Other integrations, cards and scripts should read the plan through the [Floor Plan API](floor-plan-api.md), a versioned contract, rather than from these files.

AOD's own plan is kept in `.storage/area_occupancy.floor_plan`, Store version 2.

## Where the plan comes from

When NeonPlan 3D, or its fork [NextFloor](https://github.com/therealMRBK/NextFloor), is set up on the same Home Assistant and holds a plan, **that plan is AOD's floor plan**, live and read-only. AOD reads `.storage/neonplan3d.building` or `.storage/nextfloor.building` directly and never writes to it, so there's no copy to fall out of date. Edit the plan there, and the Occupancy page shows the change the next time it loads the plan.

- A tool is set up when its integration has a config entry you haven't disabled. One that is still starting, or failing and retrying, counts. A file left behind by a removed integration doesn't.
- Its plan is used when the file has versions AOD knows (Store version 1, any minor version; building version 1) and at least one room.
- With a usable plan in each, NextFloor's is used.
- Otherwise AOD uses its own plan. The page is told why when a set-up tool's file exists but can't be used (`malformed`, `unknown_version` or `empty`).
- While another tool's plan is the source, AOD's own editor doesn't save: the plan is edited in that tool. AOD's own plan is kept as it was.
- All of them go through the same cleaning, so a damaged room is dropped rather than failing the page, and the home's location is never sent to it.

A model in a floor's `furniture` is read as a placement of each entity id in its `entity`, `state_entity`, `state_entity2` and, on a model at most 0.3 m in `w` and `d`, `temp_entity` (#1110); never `temp_entity2`, a freezer's, nor `power` or the other links. A null (automatic) or `"none"` link is not read. `x`, `z`, `y` come from the model (`y` from `mount_y`, else unknown), and `rotation` only for a model of that size whose `type` (after the last `:`) doesn't say `ceiling`. A placement of the same entity on any floor wins. The page and the public document list a link whose entity is a camera, light or media player, a binary sensor of class motion, occupancy, presence, moving, door, garage door, window, opening, vibration or sound, a sensor of an environment class, or on a Bluetooth receiver's device; any link of a model of type `pack:aod.sensors:…` is listed. Of one model's links to one device one is listed (motion or presence, then door or window, then environment, then the rest), and an entity is listed at the first model that lists it. The fields are NextFloor's; NeonPlan's plan is read the same way, though that it names them so is unconfirmed.

NextFloor's plan differs in a few places. It has no `contact_invert`, so any left in the file is ignored. A layer with no room (all the trees, say) isn't shown as a floor; its devices go to the one floor with the same `ha_floor` (or, if it names none, the same `elevation`), and are left out if there is no such floor. A device marked *outside* belongs to no room. Its staircase keeps its shape in `stair.shape`. A wall split into parts with a thickness each doesn't matter to AOD, which doesn't use wall thicknesses per wall.

## Conventions

| | |
|---|---|
| **Units** | Metres, rounded to the millimetre (3 decimals) every time the plan is saved, so repeated saves never drift. |
| **Axes** | One frame for the whole home. **x** runs to the right, **z** runs down the plan (from the top of the drawing to the bottom), and **y** is up. Floors stack on the same x and z. |
| **Angles** | Degrees clockwise on the plan. A `rotation` of 0 faces down the plan (+z), and 90 faces left. |
| **North** | `settings.north` is where north points on the plan, in degrees clockwise from up. 0 means the top of the plan is north. |
| **Room outlines** | `points` are the corners in order, as drawn. A rectangle is four corners. The first corner is not repeated at the end. Outlines along the middle of the walls let neighbouring rooms share an edge, which is what NeonPlan's own import assumes by default. A plan drawn in NeonPlan's editor may instead trace a room's inside faces, leaving a wall's thickness between neighbours, so code that compares rooms must allow for either. |

A device's compass bearing is `rotation + 180 − north`: `rotation` is measured from "down the plan", and north is measured from up.

## The building

```json
{
  "version": 1,
  "settings": { "north": 0.0, "wall_exterior": 0.24, "wall_interior": 0.12, "grid": 0.05 },
  "floors": [
    {
      "id": "ground",
      "name": "Ground Floor",
      "elevation": 0.0,
      "height": 2.5,
      "ha_floor": "ground",
      "rooms": [
        {
          "id": "lounge",
          "name": "Lounge",
          "area_id": "lounge",
          "points": [[0.0, 0.0], [4.2, 0.0], [4.2, 3.8], [0.0, 3.8]],
          "measured": true
        }
      ],
      "openings": [],
      "placements": []
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `floors[]` | Lowest first (at the same height, the floor for areas on no HA floor comes last). `elevation` is the floor's height above the ground floor (a cellar is negative). `height` is the storey height (default 2.5 m). `ha_floor` is the Home Assistant floor it stands for, or `null`. Areas on no HA floor share a floor with the id `aod-home`, named after the home (a hyphen, so no HA floor id can match it). |
| `rooms[]` | `id`, `name`, `area_id` (the Home Assistant area, or `null` for a room that is none), `points`, and `outdoor` (`true`, or absent). See [Rooms](#rooms). |
| `openings[]` | Doors and windows on walls, in NeonPlan's fields (`room_id`, `edge`, `offset`, `width`, `type`, …). See [Doors and windows](#doors-and-windows). |
| `placements[]` | Devices on the plan, in NeonPlan's fields (`entity_id`, `x`, `z`, `y`, `rotation`, `fov`, `reach`) and AOD's. See [Devices](#devices). |

## AOD's own fields

NeonPlan allows extra keys on every item, so AOD's additions live alongside NeonPlan's fields:

- **`measured`** on a room: its size was typed in, not estimated.
- **`outdoor`** on a room: it is outside, such as a garden or a drive (NeonPlan's name for the same, see [Rooms](#rooms)).
- **`dismissed_neighbours`** on the building: neighbour suggestions the user dismissed (see below).
- **`decided_doors`** on the building: pairs of area ids whose assumed door a person has kept, changed or deleted. No door is assumed between them again until the plan is sketched afresh (**Auto arrange** clears the list; re-sketching a floor frees the pair of a kept door it throws away). The `floor_plan` reply includes it when it isn't empty, so the sketch draws no door there.
- **`removed_areas`** on the building: AOD areas whose last room has been taken off the plan. An area is listed only while it has no room: saving one for it drops it, and **Auto arrange** (saving an empty plan) or `forget_removed` on `floor_plan/save` clears the list. An area AOD didn't track when its room was removed is never listed. The list isn't sent to the page; the `floor_plan` reply says `areas_removed: true` while one of AOD's areas is listed, and the tab then draws the plan itself rather than its sketch, which would show the area again.
- **`plan_image`** on a floor: a picture of the real plan under it (see [Floor pictures](#floor-pictures)).
- **`osm_outline`** on the building: the house's outline from OpenStreetMap (see [House outline](#house-outline-from-openstreetmap)).
- **`geo`** on the building: an optional anchor `{lat, lon}` for the origin. It's the home's location, so it is never sent to the page or included in exports or diagnostics. The page gets an allowlist of the plan: floors, rooms (id, name, area, outline, measured, outdoor), openings by their drawing fields, each floor's `plan_image` (to administrators only), the OpenStreetMap outline with its attribution, and the settings north, wall sizes, grid and units. Placements are sent once, as their own list (see [Devices](#devices)). Anything else, a NeonPlan plan's surroundings, presence and energy included, stays in Home Assistant.

Fields AOD doesn't use (furniture, styles, roofs) are kept through AOD's saves.

## Floor pictures

A floor may hold one picture to trace over:

```json
"plan_image": {
  "media_content_id": "media-source://media_source/local/area_occupancy/floor_plans/plan-0f8e…c2.png",
  "x": -1.117,
  "z": -0.162,
  "scale": 0.007302881,
  "rotation": 356.3,
  "opacity": 0.5
}
```

| Field | Meaning |
|---|---|
| `media_content_id` | The file in Home Assistant's local media library. Attach it, or resolve it to a signed address, as any media. |
| `x`, `z` | Where the picture's top-left corner is, in the plan's metres. |
| `scale` | Metres to one of the picture's pixels. |
| `rotation` | Degrees clockwise about that top-left corner. |
| `opacity` | 0.05 to 1. |
| `hidden` | `true`, or absent. |

So the pixel `(u, v)` is at `(x, z)` plus `(u·scale, v·scale)` turned by `rotation`.

The file is in the media library, so **any signed-in user can find and fetch it there**; only the Floor plan tab is limited to administrators. It is left out of the [public plan document](floor-plan-api.md). The page sends it, and the websocket commands change it, for administrators only:

- `POST /api/area_occupancy/floor_plan/image?floor_id=…&x=…&z=…&scale=…`, with the file's bytes as the body: PNG, JPEG or WebP, judged by its first bytes (the server doesn't decode it), at most 10 MB. `floor_id` is a floor of the plan, a Home Assistant floor or `aod-home`; one with no room yet is added. It is written under a random name and put on the floor, and the picture it replaces is deleted. AOD uses this rather than Home Assistant's media upload, which takes the client's word for a file's type and writes over a file of the same name.
- `area_occupancy/floor_plan/set_image` with `floor_id` and any of `x`, `z`, `scale`, `rotation`, `opacity`, `hidden`.
- Both commands take the `media_content_id` the change was made on, and answer `replaced` if the floor's picture is no longer that one.
- `area_occupancy/floor_plan/remove_image` with `floor_id`. The reply's `deleted` says whether the file went: only one AOD uploaded, that no other floor uses.

No file is deleted until the plan without it is on disk: if the save fails, the upload answers 500 and the commands `save_failed`, and nothing changes.

## Rooms

A room on the plan needn't be an area AOD tracks:

- **Any Home Assistant area** can have a room, such as a hallway with no sensors.
- **A room of no area** (`area_id: null`) has just a name and a floor, such as a cupboard.
- **Outdoor rooms** (`outdoor: true`) are gardens, drives and the like.
- **Outbuildings**, such as a detached garage or shed, are simply rooms apart from the house on the same floor. There is no grouping into buildings.

A room's `name` in the `floor_plan` reply is Home Assistant's current name of its area, for any room tied to an area that still exists; the stored plan keeps the name it was saved with. `floor_plan/save_outline` with `add: true` is refused for an area that already has a room.

Putting an area on the plan never adds it to AOD's config, and a room of an area AOD doesn't track has no occupancy and no activity. The rules for [outlines](#room-outlines) apply to every room, so outdoor rooms sit around the house, not over it: a garden on all sides of a house is more than one room.

A room can be taken off the plan. The doors and windows on its walls go with it, and the reply lists them. Placed devices sit on the floor rather than in a room, so they stay. The area and its AOD config are untouched; an AOD area without a room is offered as not on the plan.

NeonPlan and NextFloor keep outdoor surfaces (lawns, terraces, drives and so on) apart from rooms, in a floor's `outdoor` list. As they do themselves, AOD reads each one that has a Home Assistant area, other than a hedge, fence or pergola, as that area's room, flagged `outdoor`. They come first among the floor's rooms, so the house is drawn over a garden that surrounds it.

## Room outlines

A room in AOD's own plan can have any outline, an L or a T for example, not only a rectangle. Before an outline is kept, AOD checks that:

- it has at least three corners, no two in the same place;
- every wall is at least 10 cm long;
- no wall crosses or touches another, apart from neighbouring walls meeting at their corner (this also rules out a room with no floor area);
- it doesn't overlap another room on the same floor. Sharing a wall, part of one, or a corner is fine.

The check works to the millimetre in exact arithmetic, so a shared wall is never mistaken for a sliver of overlap. An outline that fails isn't saved, and the reason is given. While NeonPlan's or NextFloor's plan is the one drawn, outlines are edited there, not here.

## Doors and windows

An opening sits on one room's wall:

| Field | Meaning |
|---|---|
| `room_id`, `edge` | The room, and which of its walls: from corner number `edge` to the next. A wall two rooms share is an edge of each; the opening belongs to one of them. |
| `offset`, `width` | Its middle's distance along the wall from corner `edge`, and its width. |
| `type` | `door`, `window` or `garage`. A gap with no door is a `door` with the `style` `passage`. |
| `hinge`, `swing`, `leaves` | `left` or `right` as seen from the room, `in` to the room or `out` of it, and 1 or 2. |
| `contact` | The `binary_sensor` or `cover` that says whether it's open, or `null`. |
| `sill`, `height` | The height of its bottom above the floor, and its own. NeonPlan needs both; AOD fills in usual sizes. |

Before AOD keeps an opening in its own plan, it checks that the opening is at least 30 cm wide, fits on its wall, and doesn't overlap another on that wall, from either side. One that reaches past the end of its wall is moved along to fit.

### Assumed doors

As the page leaves the automatic sketch for the drawn plan (**Edit plan** or **Place devices**), it sends the doors the sketch showed with its rooms (`doors` on `area_occupancy/floor_plan/save`). Each is kept as an ordinary door with `"assumed": true`, and `between`, the two area ids it was made for. One is left out if the plan already has an opening of its own between those two rooms, if the pair is in `decided_doors`, or if it fails the checks above.

Any change to it through `floor_plan/save_opening`, even one naming only its `id` (**Keep this door**), removes `assumed`; `between` stays. Moving or reshaping a room keeps it assumed while it still leads between those two areas; otherwise, or if an opening of its own joins the same two rooms, it is dropped. A `floor_plan/save` with `doors` (even an empty list) replaces all assumed doors with those; one without keeps those that still fit. `floor_plan/resketch_floor` takes `doors` for the rooms it sketches.

Assumed doors play no part in neighbour suggestions, and alone don't stop the tab showing the sketch.

When a room is reshaped, its openings go with it. Where the wall still passes an opening's place, the opening stays put; if the room moved, it keeps its distance along the wall. If corners were added or removed, it goes to the wall facing the same way that it is in front of. An opening is never dropped, even when its wall becomes too short for it, so a reshape can't lose a door and its sensor.

## Devices

A placement puts a device, or one of its entities, on a floor:

| Field | Meaning |
|---|---|
| `x`, `z` | Where it is on the plan, in metres. It may be outside every room. |
| `y` | Its height above that floor, or `null` when unknown. |
| `entity_id` | NeonPlan's field: the one entity placed. Without it, the whole device is. |
| `rotation` | Its heading, in degrees clockwise, 0 down the plan. |
| `fov`, `reach` | Its field of view (10 to 360 degrees) and range (0.5 to 50 m). |
| `id` | AOD's own: the placement's id. |
| `device_id` | AOD's own: the Home Assistant device. |
| `entity_uid` | AOD's own: the entity's registry id, so a renamed entity is still found. A save brings the stored `entity_id` up to date. |
| `kind` | AOD's own: what the user says it is. |
| `tap`, `tap_uid` | AOD's own: what a tap does, when the user has said. `"info"` shows the device's details, or all its entities; otherwise an `entity_id` of the placed device (a light, switch, fan, humidifier, toggle helper or media player), with its registry id in `tap_uid` so a rename is followed. Absent is automatic. Not part of the public document. |
| `estimated` | AOD's own: `true` while the position is the page's guess (auto-place). Absent once the device is moved or the position confirmed. Read it as "somewhere in this room". |

The page's reads give `tap` as it can be used now: `"info"` with `tap_lost: true` once its entity is removed, disabled, hidden or moved. They also carry `made_of`, never stored: every entity of the placement's device as `[domain, device class, entity category]`, disabled ones included, so that a tap never switches something beside a disabled lock or cover, with the binary sensors of the device it is connected through. They carry `main_light` too: the light without a name of its own, if the device has one. The switch that "Change device type of a switch" (`switch_as_x`) hides is left out.

`rotation`, `fov`, `reach` and `kind` are stored only when the user sets them. A position is where the user put the device, unless `estimated` says otherwise; reads report `estimated` on every placement. When AOD reads a placement it works out the kind, and assumes a field of view and range for kinds that sense in a direction: motion 110 degrees and 7 m, presence 120 degrees and 6 m, camera 90 degrees and 10 m. Assumed values are marked (`kind_default`, `fov_default`, `reach_default`). A heading is never assumed. NeonPlan writes a `rotation` of 0 for a device nobody turned, so in its plan 0 reads as unknown.

A device has at most one placement, and so does an entity; a device and one of its entities can both be placed. AOD's own devices, services, Zigbee2MQTT groups and disabled devices can't be newly placed. When a placed device or entity is deleted from Home Assistant, the placement is kept and read as `orphaned` until you move it to another device or delete it. An entity is looked for by its registry id and then by its `entity_id`, so if another entity has taken over the id (a sensor swapped for new hardware under the same name), the placement follows it, as your automations do, and isn't orphaned.

NeonPlan's and NextFloor's placements have no `id`, so one is made from the floor and entity when read (`neonplan:ground:light.hall` or `nextfloor:ground:light.hall`, numbered if repeated) and never written to their files.

Identifiers, addresses and serial numbers aren't sent as fields. Names, makers and models are cleaned of the device's own identifiers (those with a digit), connections and serial number, and of anything that looks like an address. That is best effort: a name is free text, and `entity_id` is sent as it is.

A placement belongs to its floor, not to a room. A room moved as a whole takes the devices in it along, because that corrects where the room was drawn; one on a wall between rooms goes when they all move the same way. A room reshaped or removed leaves them where they are, so no edit ever loses one; one left outside every room is read with no room. Sketching a floor afresh is the exception: what was in a room keeps its place within the new outline.

### Kinds and radios

Kinds are an open list: a kind AOD doesn't know is kept as stored. The suggestion comes from the device's enabled entities, leaving out diagnostic and configuration ones. The first rule that fits wins:

| Kind | When the device has |
|---|---|
| `camera` | a camera |
| `door` | a door, garage door or gate sensor or cover, and nothing that switches, plays or heats |
| `window` | a window sensor or cover, on the same condition |
| `presence` | a motion, occupancy or presence sensor that is a presence sensor, such as an mmWave radar (judged as the room tracker judges it, from the integration and model, not the class) |
| `motion` | any other motion, occupancy or presence sensor (a PIR), or a moving sensor |
| `media` | a media player |
| `light` | a light |
| `environment` | a thermostat, or a temperature, humidity, light level or air quality sensor and no switch, fan, cover, lock or vacuum |
| `bluetooth_proxy` | none of the above, a Bluetooth scanner, and no switch or cover |
| `zigbee` | none of the above, and it is the ZHA coordinator or Zigbee2MQTT bridge |
| `other` | anything else, including phones and cars (anything with a device tracker) |

`zwave`, `thread` and `wifi_access_point` are only ever set by the user.

A device's radios are listed apart from its kind, as it can have several:

| Radio | How it is known |
|---|---|
| `bluetooth_proxy` | Home Assistant's Bluetooth integration scans from it (a local adapter, or an ESPHome or Shelly proxy) |
| `bluetooth` | it has a Bluetooth address and isn't a scanner |
| `zigbee` | a ZHA device, or a Zigbee2MQTT one |
| `zwave` | a Z-Wave JS device |
| `thread` | a Matter device with Thread diagnostic entities |
| `wifi_access_point` | the user set that kind: Home Assistant doesn't say which devices are access points |

## Neighbours from doors

The plan's doors say which areas people can walk between. A door or garage door on a room's edge (NeonPlan's doorless passage counts as a door) joins that room to the room just beyond the wall. The two areas count as neighbours on the plan when both are AOD areas and the far room is within the outside wall's thickness. Windows join nothing, and nor does a wall with no opening, however long it is. Where rooms lie over each other (a NeonPlan garden under the house), an indoor room is preferred.

Only direct doors count. A door from an AOD area into a room AOD doesn't track (a hallway, say) joins nothing, so two AOD areas on either side of that hallway aren't suggested as neighbours. A floor whose doors all lead to such rooms has no doors between AOD areas, so raises no questions. Two configured neighbours with doors into the same untracked hallway are never questioned: people do walk between them. A hallway drawn as several rooms counts as one when doors join them, or when they share a Home Assistant area.

AOD compares these with each area's configured neighbours and offers the differences as suggestions:

- **Add:** a door joins two areas that aren't neighbours.
- **No door:** two neighbours sit on one floor of the plan, and no door joins them. The plan may be missing a door, or they may not really be neighbours. Neighbours on different floors are never questioned, as stairs aren't drawn as doors. It is asked only once some door on the floor joins two areas, and every indoor area there with a neighbour on that floor has a door into another indoor room that isn't part of the same area. Until then the doors are still being drawn. Windows and doors to the outside don't count, even where the garden is drawn as a room.

Nothing changes until you choose to apply a suggestion, which saves through the area's own settings and keeps neighbours mutual. A dismissed suggestion is remembered in AOD's own plan file, under `dismissed_neighbours`, and isn't offered again. This holds even while NeonPlan's plan is the one drawn.

## House outline from OpenStreetMap

An administrator can ask AOD to find the house on [OpenStreetMap](https://www.openstreetmap.org/copyright), as a starting point for drawing the plan. AOD's own plan keeps the one chosen:

```json
"osm_outline": {
  "points": [[0.0, 0.0], [8.4, 0.0], [8.4, 6.2], [0.0, 6.2]],
  "source": "OpenStreetMap",
  "starting_point": true,
  "north": 330.0,
  "squared": true,
  "holes_dropped": false
}
```

| Field | Meaning |
|---|---|
| `points` | The outer walls, in the plan's metres, centred on the rooms indoors on the lowest floor that has any, else with the top left of the outline's bounding box at the plan's origin. `geo` is where the origin is. |
| `north` | The `settings.north` the outline was drawn with. `settings.north` is 0 when nobody set it; this one is known. |
| `squared` | The walls have one clear direction, and `north` turns them square to the page, by no more than 45 degrees either way. Without one (a round building) the outline is drawn north up. |
| `holes_dropped` | The building has courtyards, which aren't kept. |

- Every corner of OpenStreetMap's outline is within 10 cm of the kept wall: only corners on a straight wall and tiny jogs are dropped.
- The shapes are the `buildings` layer of OpenStreetMap's vector map tiles, read by the page. Semis and terraced houses are mostly separate shapes; their corners are on a grid of about 0.4 m at 52° north.
- A building under 10 m² or over 5,000 m², self-crossing, or with a wall under 10 cm can't be used.
- **Known limit:** two semis whose shared wall lies exactly on the edge between two of the vector tiles are read as one building.
- **New homes are often not on the map yet.** Then there is no outline to use: draw your rooms, or trace them from a [picture](#floor-pictures).
- Accepting an outline sets `osm_outline`, `settings.north` and `geo`. No room, opening or placement moves. Removing it takes the outline and `geo` off again and puts `north` back to what it was before (kept as `north_before` in the outline), unless it has been changed since.
- The page draws the outline on every floor, at the same place.
- **Moving it:** the outline can be shifted and turned by quarter turns about the middle of its box, to line it up with rooms already drawn. The page sends `area_occupancy/floor_plan/osm_move` (administrators only) with `points` (the outline as it was seen), `dx` and `dz` (metres) and `turns` (0 to 3, clockwise). The outline's `north`, `settings.north` (unless changed by hand since) and `geo` follow, so every corner stays at the same place on Earth, and Remove still restores `north_before`. Rooms, openings and placements don't move. A move made from an outline that has since changed is refused.
- The outline is attributed wherever it is sent: **© OpenStreetMap contributors**, with [its licence](https://www.openstreetmap.org/copyright). Anything that draws it must show both. OpenStreetMap data is under the [Open Database Licence](https://opendatacommons.org/licenses/odbl/).
- It isn't part of the [Floor Plan API](floor-plan-api.md) document. Like any plan there, `geo` is given only once the plan has a floor.
- While NeonPlan's or NextFloor's plan is the one drawn, nothing can be looked up or accepted, and nothing is sent. An outline AOD kept before can still be removed.

### Finding your house: what is sent

Nothing is asked of anyone until an administrator agrees. Then the page shows a map, through Home Assistant's own map tile service (`map_tiles`).

| | |
|---|---|
| **What is asked for** | Map tiles of the area on screen: pictures from `tile.openstreetmap.org` and building shapes from `vector.openstreetmap.org`. |
| **By whom** | Your Home Assistant server, never your browser. |
| **What OpenStreetMap learns** | Which part of the map is shown. It opens on your home, so that shows them where your home is to within a few houses (the most detailed picture is about 47 m across at 52° north). Clicking while zoomed out moves the map to the house clicked, which shows them that too. They also see your home's internet address. Both servers are run by the OpenStreetMap Foundation, which has its [own privacy policy](https://osmfoundation.org/wiki/Privacy_Policy). |
| **What is kept** | Only if you use a building: its outline, north and the anchor, in AOD's plan file in Home Assistant (and so in its backups). While NeonPlan's or NextFloor's plan is the one drawn, the page tells an administrator that AOD still holds an outline, without where, so it can be removed. |

Saving sends the chosen corners and their place from the page to your Home Assistant, which works out north, the size and the anchor itself. AOD never writes them to its logs or diagnostics. Home Assistant's own debug logging of `websocket_api`, if you turn it on, records every command from the page, this one included.

## Version 1

2026.12.x kept one rectangle per area, `[x, y, width, depth]` in centimetres, and a `measured` list. On the first load after upgrading:

- each rectangle becomes four corners in metres, with no flip, because v1's y already ran down the plan;
- each room goes on its area's HA floor, with `elevation` = the floor's level × 2.5 m;
- `measured` moves onto the rooms.

The Floor plan tab's editor still works in rectangles until the polygon editor arrives (#930, #931). The websocket API turns the building into rectangles for it and back again. The editor holds the first room of each AOD area (floors lowest first), when its outline is a rectangle square to the plan and on it. Any other outline, such as an L-shaped room from NeonPlan, and any outdoor room, is left to the shape editor, so a reset can't flatten or delete it. Its saves change only those rooms: a room whose rectangle it didn't move keeps its own outline, and every other room (unlinked, linked to an area AOD doesn't track, an area's second room, a non-rectangle, or one off the plan's top left) stays as it is.
