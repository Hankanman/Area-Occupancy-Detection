# Floor Plan Format

AOD keeps the home's floor plan in the same layout as [NeonPlan 3D](https://github.com/Mastershort/neonplan3d), the most-used floor plan for Home Assistant. It uses a subset of NeonPlan's building format, with the same names and conventions:

- **A plan drawn in NeonPlan** is used as it is, with nothing to convert (#965).
- **The format is proven** in thousands of homes.
- **Other floor plans** have one well-documented layout to read.

The format is data only: AOD uses no NeonPlan code.

AOD's own plan is kept in `.storage/area_occupancy.floor_plan`, Store version 2.

## Where the plan comes from

When NeonPlan 3D holds a plan on the same Home Assistant, **that plan is AOD's floor plan**, live and read-only. AOD reads `.storage/neonplan3d.building` directly and never writes to it, so there's no copy to fall out of date. Edit the plan in NeonPlan, and the Occupancy page shows the change the next time it loads the plan.

- NeonPlan's plan is used when its file has versions AOD knows (Store version 1, any minor version; building version 1) and at least one room.
- Otherwise AOD uses its own plan. The page is told why when NeonPlan's file exists but can't be used (`malformed`, `unknown_version` or `empty`).
- While NeonPlan is the source, AOD's own editor doesn't save: the plan is edited in NeonPlan.
- Both plans go through the same cleaning, so a damaged room is dropped rather than failing the page, and the home's location is never sent to it.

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
| `placements[]` | Devices on the plan, in NeonPlan's fields (`entity_id`, `x`, `z`, `y`, `rotation`, `fov`, `reach`). Coming in #935. |

## AOD's own fields

NeonPlan allows extra keys on every item, so AOD's additions live alongside NeonPlan's fields:

- **`measured`** on a room: its size was typed in, not estimated.
- **`outdoor`** on a room: it is outside, such as a garden or a drive (NeonPlan's name for the same, see [Rooms](#rooms)).
- **`dismissed_neighbours`** on the building: neighbour suggestions the user dismissed (see below).
- **`geo`** on the building: an optional anchor `{lat, lon}` for the origin. It's the home's location, so it is never sent to the page or included in exports or diagnostics. The page gets an allowlist of the plan: floors, rooms (id, name, area, outline, measured, outdoor), openings and placements by their drawing fields, and the settings north, wall sizes, grid and units. Anything else, a NeonPlan plan's surroundings, presence and energy included, stays in Home Assistant.

Fields AOD doesn't use (furniture, styles, roofs) are kept through AOD's saves.

## Rooms

A room on the plan needn't be an area AOD tracks:

- **Any Home Assistant area** can have a room, such as a hallway with no sensors.
- **A room of no area** (`area_id: null`) has just a name and a floor, such as a cupboard.
- **Outdoor rooms** (`outdoor: true`) are gardens, drives and the like.
- **Outbuildings**, such as a detached garage or shed, are simply rooms apart from the house on the same floor. There is no grouping into buildings.

Putting an area on the plan never adds it to AOD's config, and a room of an area AOD doesn't track has no occupancy and no activity. The rules for [outlines](#room-outlines) apply to every room, so outdoor rooms sit around the house, not over it: a garden on all sides of a house is more than one room.

A room can be taken off the plan. The doors and windows on its walls go with it, and the reply lists them. Placed devices sit on the floor rather than in a room, so they stay. The area and its AOD config are untouched; an AOD area without a room is offered as not on the plan.

NeonPlan keeps outdoor surfaces (lawns, terraces, drives and so on) apart from its rooms, in a floor's `outdoor` list. As NeonPlan itself does, AOD reads each one that has a Home Assistant area, other than a hedge, fence or pergola, as that area's room, flagged `outdoor`. They come first among the floor's rooms, so the house is drawn over a garden that surrounds it.

## Room outlines

A room in AOD's own plan can have any outline, an L or a T for example, not only a rectangle. Before an outline is kept, AOD checks that:

- it has at least three corners, no two in the same place;
- every wall is at least 10 cm long;
- no wall crosses or touches another, apart from neighbouring walls meeting at their corner (this also rules out a room with no floor area);
- it doesn't overlap another room on the same floor. Sharing a wall, part of one, or a corner is fine.

The check works to the millimetre in exact arithmetic, so a shared wall is never mistaken for a sliver of overlap. An outline that fails isn't saved, and the reason is given. While NeonPlan's plan is the one drawn, outlines are edited in NeonPlan, not here.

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

When a room is reshaped, its openings go with it. Where the wall still passes an opening's place, the opening stays put; if the room moved, it keeps its distance along the wall. If corners were added or removed, it goes to the wall facing the same way that it is in front of. An opening is never dropped, even when its wall becomes too short for it, so a reshape can't lose a door and its sensor.

## Neighbours from doors

The plan's doors say which areas people can walk between. A door or garage door on a room's edge (NeonPlan's doorless passage counts as a door) joins that room to the room just beyond the wall. The two areas count as neighbours on the plan when both are AOD areas and the far room is within the outside wall's thickness. Windows join nothing, and nor does a wall with no opening, however long it is. Where rooms lie over each other (a NeonPlan garden under the house), an indoor room is preferred.

Only direct doors count. A door from an AOD area into a room AOD doesn't track (a hallway, say) joins nothing, so two AOD areas on either side of that hallway aren't suggested as neighbours. A floor whose doors all lead to such rooms has no doors between AOD areas, so raises no questions. Where a floor does have one, two configured neighbours that only connect through the hallway are offered as **No door**, which can be dismissed.

AOD compares these with each area's configured neighbours and offers the differences as suggestions:

- **Add:** a door joins two areas that aren't neighbours.
- **No door:** two neighbours sit on one floor of the plan, and no door joins them. The plan may be missing a door, or they may not really be neighbours. Neighbours on different floors are never questioned, as stairs aren't drawn as doors. A floor with no doors drawn raises no questions either.

Nothing changes until you choose to apply a suggestion, which saves through the area's own settings and keeps neighbours mutual. A dismissed suggestion is remembered in AOD's own plan file, under `dismissed_neighbours`, and isn't offered again. This holds even while NeonPlan's plan is the one drawn.

## Version 1

2026.12.x kept one rectangle per area, `[x, y, width, depth]` in centimetres, and a `measured` list. On the first load after upgrading:

- each rectangle becomes four corners in metres, with no flip, because v1's y already ran down the plan;
- each room goes on its area's HA floor, with `elevation` = the floor's level × 2.5 m;
- `measured` moves onto the rooms.

The Floor plan tab's editor still works in rectangles until the polygon editor arrives (#930, #931). The websocket API turns the building into rectangles for it and back again. The editor holds the first room of each AOD area (floors lowest first), when its outline is a rectangle square to the plan and on it. Any other outline, such as an L-shaped room from NeonPlan, and any outdoor room, waits for the polygon editor, so a reset can't flatten or delete it. Its saves change only those rooms: a room whose rectangle it didn't move keeps its own outline, and every other room (unlinked, linked to an area AOD doesn't track, an area's second room, a non-rectangle, or one off the plan's top left) stays as it is.
