# Floor Plan API

Other integrations, cards, scripts and templates can read the home's floor plan: floors, rooms, doors and windows, placed devices and stairs. It is **read-only** and **versioned**, so what you build on it keeps working when AOD's internals change.

Read it here rather than from the files in `.storage`. [Those](floor-plan-format.md) are the plan as it is kept, and may change.

## Two ways to ask

Both give the same document.

**The action** `area_occupancy.get_floor_plan` returns it as response data:

```yaml
action: area_occupancy.get_floor_plan
data:
  floor_id: ground_floor # optional
  include_geo: false # optional
response_variable: plan
```

**The websocket command** `area_occupancy/floor_plan/get`, for cards and other frontends:

```js
const plan = await hass.callWS({ type: "area_occupancy/floor_plan/get" });
```

| Field | Meaning |
|---|---|
| `floor_id` | Only this floor: an id from the plan's `floors`, or a Home Assistant floor id. |
| `include_geo` | Add the home's location. See [Location and privacy](#location-and-privacy). |

Any signed-in user can read the plan.

The plan is AOD's own, or [NeonPlan 3D's or NextFloor's](floor-plan-format.md#where-the-plan-comes-from) while that tool is set up and has one; `source` says which. Ask again to see changes. While another tool is the source, `revision` changes when the plan is edited there.

## When there is nothing to give

| Case | Answer |
|---|---|
| Nobody has drawn a plan | A normal reply with `source: "none"`, empty lists, and `stairs` and `north` `null`. A `floor_id` is ignored. |
| No such floor on the plan | The action fails with a validation error naming the plan's floors; the command returns the error `not_found`. |
| Area Occupancy isn't loaded | The action fails with a validation error, or doesn't exist if the integration is disabled; the command returns the error `not_loaded`. |

## Conventions

- Lengths are in metres, areas in square metres, angles in degrees.
- One frame for the whole home: **x** runs right, **z** runs down the plan, **y** is up. Floors stack on the same x and z.
- Angles are clockwise on the plan. A `rotation` of 0 faces down the plan (+z), 90 faces left. A compass bearing is `rotation + 180 − north`.
- **`null` means unknown, or that there is none.** It is never filled in with a guess. The tables say which fields can be `null`.
- **Open lists** can gain values within a version: `openings[].type` and `style`, `stairs[].shape`, `placements[].kind` and `radios`, `source`, `geo_status`, `neonplan_problem` and `nextfloor_problem`. Accept values you don't know.
- **A field ending `_assumed`** says whether the value beside it is a default rather than something anyone set.
- Ids are strings to compare, not to parse.

## The document

| Field | Meaning |
|---|---|
| `schema_version` | `2`, this document's own version. See [Versioning](#versioning). |
| `source` | `"aod"`, `"neonplan"`, `"nextfloor"` or `"none"`. |
| `revision` | The other tool's revision number, or `null`. |
| `neonplan_problem` | Why the file of a set-up NeonPlan 3D isn't the source: `"malformed"`, `"unknown_version"` or `"empty"`. Otherwise `null`. |
| `nextfloor_problem` | The same for NextFloor. |
| `units` | `{"length": "m", "area": "m2", "angle": "degrees"}` |
| `axes` | A sentence each for `x`, `z`, `y`, `rotation` and `north`, so the document explains itself. |
| `north` | Where north points, clockwise from the top of the plan. `null` without a plan. |
| `north_assumed` | `true` when `north` is 0, which is also what an unset plan holds. |
| `geo` | `{"lat": …, "lon": …}` of the plan's origin, or `null`. |
| `geo_status` | `"included"`, or why `geo` is `null`: `"not_requested"`, `"no_user"`, `"not_admin"` or `"not_set"`. |
| `floors`, `rooms`, `openings`, `placements` | Lists, below. Each entry of the last three carries its `floor_id`. |
| `stairs` | A list, or `null` when the plan has nowhere to draw them. |

### `floors[]`

Lowest first. Only `ha_floor_id` can be `null`.

| Field | Meaning |
|---|---|
| `id`, `name` | The plan's floor. |
| `ha_floor_id` | The Home Assistant floor it stands for, or `null`. |
| `elevation` | Height of its floor level above the ground floor's; negative below. |
| `elevation_assumed` | `true` in AOD's own plan, which works it out from the HA floor's level × 2.5 m, and when NeonPlan's or NextFloor's file has none that can be used. |
| `height` | Storey height. |
| `height_assumed` | `true` when it is the default, 2.5 m. |

### `rooms[]`

Only `area_id` can be `null`.

| Field | Meaning |
|---|---|
| `id`, `floor_id`, `name` | The room. |
| `area_id` | Its Home Assistant area, or `null` for a room that is none. Several rooms can share one. |
| `outline` | Corners `[x, z]` in order; the first isn't repeated. Along the middle of the walls, or, in some NeonPlan and NextFloor plans, their inside faces. |
| `area_m2` | The area inside `outline`, in square metres. |
| `measured` | `true` when its size was typed in as measured. `false` means only that nobody said so. |
| `outdoor` | Present and `true` for an outdoor room; otherwise absent. |

### `openings[]`

Doors and windows.

| Field | Meaning |
|---|---|
| `id`, `floor_id` | The opening. `id` can be `null`. |
| `type` | `door`, `window` or `garage`, or `null`. An open list. |
| `style` | NeonPlan's or NextFloor's look, or `null`. `passage` is a gap with no door in it. An open list. |
| `x`, `z` | Its middle on the plan. |
| `ends` | Its two ends, `[[x, z], [x, z]]`. |
| `width` | Its width, no more than its wall's. |
| `sill`, `height` | The height of its bottom above the floor, and its own. Each can be `null`. |
| `vertical_assumed` | `true` in AOD's own plan, which fills in usual sizes for `sill` and `height`. |
| `assumed` | `true` for a door AOD guessed from the areas' neighbour settings, which nobody has kept or changed. It says nothing about the real home, so don't infer neighbours from it. |
| `sides` | Two of `{"room_id", "area_id"}`: the room whose wall it is on, then the room beyond. Any of the four can be `null`: both in the second when no room is drawn there, which is often outdoors but need not be. A door in a free-standing partition has the same room on both sides. |
| `contact_entity_id` | The entity that says whether it is open, or `null` when the plan names none. NeonPlan or NextFloor may then pick one from the area for itself, which this document doesn't see. It may be a window handle sensor, whose states are more than on and off. |
| `contact_inverted` | `true` when the contacts report the other way round (on means closed). |
| `second_contact_entity_id` | The second leaf's contact on a two-leaf door or window, or `null`. |
| `cover_entity_id` | NeonPlan's or NextFloor's cover: the blind or shutter on a door or window, or a garage door's own motor. Or `null`. It is not a contact. |

`x`, `z`, `ends` and `width` are `null` together when the plan doesn't say enough to place it.

### `placements[]`

Devices on the plan. A device and one of its entities can both be placed.

| Field | Meaning |
|---|---|
| `id`, `floor_id` | The placement. `id` can be `null`. NeonPlan's and NextFloor's placements have none of their own, so theirs is made from the floor and entity, and **can change when the entity is renamed**. |
| `room_id`, `area_id` | The room it is in on the plan, and that room's area. `null` outside every room, or on a wall between two; `area_id` also for a room of no area. |
| `ha_area_id` | The area Home Assistant gives it, which may differ, or `null`. |
| `device_id`, `entity_id` | The Home Assistant device, and the entity when one entity is placed. Either can be `null`: `entity_id` for a whole device, `device_id` for an entity without one. |
| `name` | The device's name, or the placed entity's as Home Assistant shows it, with addresses and serial numbers removed. Can be `null`. |
| `kind` | What it is, or `null`. **The list is open: accept kinds you don't know.** Today: `camera`, `door`, `window`, `presence`, `motion`, `media`, `light`, `environment`, `bluetooth_proxy`, `zigbee`, `zwave`, `thread`, `wifi_access_point`, `other`, and any the user typed. |
| `kind_assumed` | `true` when `kind` was worked out from its entities, not chosen by the user. |
| `radios` | What it can do by radio, whatever its `kind`: any of `bluetooth_proxy`, `bluetooth`, `zigbee`, `zwave`, `thread`, `wifi_access_point`. Also open. Empty means none known. **To find Bluetooth scanners, look here, not at `kind`.** |
| `x`, `z` | Where it is. Never `null`. |
| `position_assumed` | `true` when auto-place guessed where it is and nobody has moved it or said it's right. |
| `y` | Its height above its floor, or `null`. |
| `rotation` | Its heading, from 0 up to 360, or `null`. Never assumed. |
| `fov`, `reach` | Field of view in degrees and range in metres, or `null`. |
| `fov_assumed`, `reach_assumed` | `true` for the usual value of its kind. |
| `orphaned` | `true` when the device or entity is no longer in Home Assistant. |
| `disabled` | `true` when it is disabled. |

### `stairs[]`

NeonPlan and NextFloor draw stairs as furniture, and AOD reads their built-in staircases: NeonPlan's two (shape `straight` or `u`), and NextFloor's one, whose shape is `straight`, `quarter`, `l`, `half`, `u`, `spiral` or `three_quarter` (`straight` when the plan says nothing else). Stairs built from other furniture, or from a furniture pack, aren't listed, so an empty list doesn't mean a home has none. AOD's own plan can't draw stairs yet, so it gives `null`. Which of the two you get is decided by the whole plan, whatever `floor_id` asks for.

| Field | Meaning |
|---|---|
| `id`, `floor_id` | The staircase, on the floor it starts from. |
| `shape` | One of the shapes above. An open list. |
| `x`, `z` | Its middle. |
| `y` | Its bottom above the floor. |
| `rotation` | From 0 up to 360, or `null`. |
| `width`, `depth` | Across and along the plan before turning by `rotation`. Either can be `null`. |
| `height` | As stored, or `null`. NeonPlan and NextFloor draw built-in stairs up to the next floor. |
| `outline` | The four corners of its `width` × `depth` rectangle, or `null` without `rotation`, `width` and `depth`. For a turning or spiral stair that is the bounding rectangle, not its shape. |

`id` can be `null` too.

Which way they climb isn't listed. It follows from how the drawing tool builds the shape from its own settings and `rotation`, which this document doesn't reproduce. It may be added.

## Walls

The document doesn't list walls. NeonPlan's and NextFloor's per-edge wall heights (0 for no wall) and its free-standing walls aren't in it, so an open-plan edge between two rooms can't be told from a solid one yet. Walls may be added.

## Location and privacy

`geo` is where the home is. It is given only when **all** of these hold:

- `include_geo: true` is asked for;
- the request is from a signed-in user who is an administrator;
- AOD's own plan is the source and has an anchor.

An **automation has no user**, and nor does a script it runs, so they never get it (`geo_status: "no_user"`). A script an administrator starts by hand does, and the location then stays in that script's trace. Nothing in AOD sets the anchor yet, so expect `not_set`.

The document holds no MAC addresses, serial numbers or other hardware identifiers as fields, and **device and entity names** (`placements[].name`) are cleaned of them. That is best effort. Floor and room names are given as typed, and entity ids as they are, though some integrations put an address in one. Nothing else of NeonPlan's or NextFloor's file is passed on: no surroundings, presence, energy or furniture beyond stairs.

## Versioning

`schema_version` is `2`. It is this document's version, and moves on its own, not with how the [plan is stored](floor-plan-format.md).

**Within version 2**, these can happen, and your code should allow for them:

- new fields, anywhere;
- new values in an [open list](#conventions);
- a `null` becoming known, or an assumed value becoming a real one;
- NeonPlan's and NextFloor's outdoor areas appearing as rooms.

**These won't**, without the version changing:

- a field removed or renamed, or its type or meaning changed;
- different units, axes or angle direction;
- anything more private added to what a non-administrator can read.

Ignore fields you don't know, and check `schema_version` before relying on the rest.

## Example: Bluetooth proxies and where they are

What a positioning tool needs from the plan: each Bluetooth scanner, in metres, with its height.

1. Go to **Settings → Automations & scenes → Scripts → Create script**, and choose **Edit in YAML** from the ⋮ menu.
2. Replace what is there with this and save. Keep the name and ID it offers, which make it `script.list_bluetooth_proxies`.
3. Run it from **Developer tools → Actions**.

```yaml
alias: List Bluetooth proxies
sequence:
  - action: area_occupancy.get_floor_plan
    response_variable: plan
  - variables:
      result: >
        {% set found = namespace(proxies=[]) %}
        {% for p in plan.placements if 'bluetooth_proxy' in p.radios %}
          {% set floor = plan.floors | selectattr('id', 'eq', p.floor_id) | first %}
          {% set found.proxies = found.proxies + [{
            'name': p.name,
            'floor': floor.name,
            'area_id': p.area_id,
            'x': p.x,
            'z': p.z,
            'height_above_floor': p.y,
            'height_above_ground':
              none if p.y is none else (floor.elevation + p.y) | round(3),
            'elevation_assumed': floor.elevation_assumed,
          }] %}
        {% endfor %}
        {{ {'proxies': found.proxies} }}
  - stop: Done
    response_variable: result
```

The reply:

```yaml
proxies:
  - name: Hall proxy
    floor: Ground floor
    area_id: hall
    x: 0.1
    z: 0.5
    height_above_floor: 1.2
    height_above_ground: 1.2
    elevation_assumed: true
```

A proxy is only listed once it has been placed on the plan.
