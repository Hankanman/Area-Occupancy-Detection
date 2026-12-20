// Homes for the floor plan's layout tests: each floor's areas as the
// floor_plan command gives them (area_id, area_name, purpose, neighbours).
// Neighbours on another floor are the stairs.

const room = (area_id, purpose, neighbours, area_name = area_id) => ({ area_id, area_name, purpose, neighbours });

/** A detached family house: central hall, garden behind, garage off the drive. */
export const DETACHED = [
  {
    floor_id: "first",
    level: 1,
    rooms: [
      room("landing", "passageway", ["hallway", "main_bedroom", "bedroom_2", "bedroom_3", "bathroom"]),
      room("main_bedroom", "sleeping", ["landing", "ensuite"]),
      room("ensuite", "bathroom", ["main_bedroom"]),
      room("bedroom_2", "sleeping", ["landing"]),
      room("bedroom_3", "sleeping", ["landing"]),
      room("bathroom", "bathroom", ["landing"]),
    ],
  },
  {
    floor_id: "ground",
    level: 0,
    rooms: [
      room("hallway", "passageway", ["living_room", "kitchen", "wc", "driveway", "landing"]),
      room("living_room", "social", ["hallway", "dining_room"]),
      room("dining_room", "eating", ["living_room", "kitchen"]),
      room("kitchen", "food_prep", ["hallway", "dining_room", "utility", "garden"]),
      room("utility", "utility", ["kitchen"]),
      room("wc", "bathroom", ["hallway"], "WC"),
      room("driveway", "driveway", ["hallway", "garage"]),
      room("garage", "garage", ["driveway"]),
      room("garden", "garden", ["kitchen", "annex"]),
      room("annex", "sleeping", ["garden"]),
    ],
  },
];

/** A one-bedroom flat: one floor, no garden or driveway. */
export const FLAT = [
  {
    floor_id: "flat",
    level: 3,
    rooms: [
      room("hall", "passageway", ["lounge", "kitchen", "bedroom", "bathroom"]),
      room("lounge", "social", ["hall", "kitchen"]),
      room("kitchen", "food_prep", ["hall", "lounge"]),
      room("bedroom", "sleeping", ["hall"]),
      room("bathroom", "bathroom", ["hall"]),
    ],
  },
];

/** A bungalow: everything on one floor, the bedrooms off the hall. */
export const BUNGALOW = [
  {
    floor_id: "ground",
    level: 0,
    rooms: [
      room("hall", "passageway", ["lounge", "kitchen", "bedroom_1", "bedroom_2", "bathroom", "driveway"]),
      room("lounge", "social", ["hall", "kitchen"]),
      room("kitchen", "food_prep", ["hall", "lounge", "garden"]),
      room("bedroom_1", "sleeping", ["hall", "ensuite"]),
      room("ensuite", "bathroom", ["bedroom_1"]),
      room("bedroom_2", "sleeping", ["hall"]),
      room("bathroom", "bathroom", ["hall"]),
      room("garden", "garden", ["kitchen"]),
      room("driveway", "driveway", ["hall"]),
    ],
  },
];

/** A two-up two-down terrace: a narrow house, the hall down one side. */
export const TERRACE = [
  {
    floor_id: "upstairs",
    level: 1,
    rooms: [
      room("landing", "passageway", ["hall", "front_bedroom", "back_bedroom", "bathroom"]),
      room("front_bedroom", "sleeping", ["landing"]),
      room("back_bedroom", "sleeping", ["landing"]),
      room("bathroom", "bathroom", ["landing"]),
    ],
  },
  {
    floor_id: "downstairs",
    level: 0,
    rooms: [
      room("hall", "passageway", ["front_room", "kitchen", "street", "landing"]),
      room("front_room", "social", ["hall", "kitchen"]),
      room("kitchen", "food_prep", ["hall", "front_room", "yard"]),
      room("yard", "garden", ["kitchen"]),
      room("street", "driveway", ["hall"]),
    ],
  },
];

/** A three-storey town house: integral garage, living room on the first floor. */
export const TOWNHOUSE = [
  {
    floor_id: "second",
    level: 2,
    rooms: [
      room("top_landing", "passageway", ["landing", "main_bedroom", "bedroom", "shower_room"]),
      room("main_bedroom", "sleeping", ["top_landing"]),
      room("bedroom", "sleeping", ["top_landing"]),
      room("shower_room", "bathroom", ["top_landing"]),
    ],
  },
  {
    floor_id: "first",
    level: 1,
    rooms: [
      room("landing", "passageway", ["hall", "top_landing", "living_room", "study", "bathroom"]),
      room("living_room", "social", ["landing"]),
      room("study", "working", ["landing"]),
      room("bathroom", "bathroom", ["landing"]),
    ],
  },
  {
    floor_id: "ground",
    level: 0,
    rooms: [
      room("hall", "passageway", ["landing", "garage", "kitchen", "wc", "driveway"]),
      room("garage", "garage", ["hall", "driveway"]),
      room("kitchen", "food_prep", ["hall", "garden"]),
      room("wc", "bathroom", ["hall"], "WC"),
      room("garden", "garden", ["kitchen"]),
      room("driveway", "driveway", ["hall", "garage"]),
    ],
  },
];

/** Open plan downstairs: one big kitchen-living room, a WC and utility. */
export const OPEN_PLAN = [
  {
    floor_id: "first",
    level: 1,
    rooms: [
      room("landing", "passageway", ["hall", "bedroom_1", "bedroom_2", "bedroom_3", "bathroom"]),
      room("bedroom_1", "sleeping", ["landing"]),
      room("bedroom_2", "sleeping", ["landing"]),
      room("bedroom_3", "sleeping", ["landing"]),
      room("bathroom", "bathroom", ["landing"]),
    ],
  },
  {
    floor_id: "ground",
    level: 0,
    rooms: [
      room("hall", "passageway", ["kitchen_living", "wc", "driveway", "landing"]),
      room("kitchen_living", "social", ["hall", "utility", "garden"], "Kitchen / living"),
      room("utility", "utility", ["kitchen_living"]),
      room("wc", "bathroom", ["hall"], "WC"),
      room("garden", "garden", ["kitchen_living"]),
      room("driveway", "driveway", ["hall"]),
    ],
  },
];

/** The detached house as a new install sees it: every area left "social". */
export const NO_PURPOSES = DETACHED.map((f) => ({
  ...f,
  rooms: f.rooms.map((r) => ({ ...r, purpose: "social" })),
}));

export const HOMES = { DETACHED, FLAT, BUNGALOW, TERRACE, TOWNHOUSE, OPEN_PLAN, NO_PURPOSES };
