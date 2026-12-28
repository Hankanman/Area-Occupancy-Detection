# Installation

## Marketplace

Area Occupancy Detection needs **Home Assistant 2026.11 or newer**, which has HACS built in as the **Marketplace**.

[![Open your Home Assistant instance and open a repository inside the Home Assistant Community Store.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=Hankanman&repository=Area-Occupancy-Detection&category=integration)

1. Select the button above, or go to **Settings** > **Marketplace**, search for "Area Occupancy Detection" and install it.
2. If a repair asks you to restart Home Assistant, accept it.

If you already had it installed through HACS, there's nothing to do: the Marketplace takes it over on the first start after upgrading and keeps it updated.

## Initial Setup

1. Go to **Settings** > **Devices & Services** > **Integrations** > **+ Add Integration**.
2. Search for **Area Occupancy Detection** and select it.
3. **Configure Area Name:**
   - Select a Home Assistant area for this occupancy detection. The area name will be automatically used for the device and entities.
   - You may need to create the area in Home Assistant first if it doesn't exist.
4. **Configure Area Purpose:**
   - Choose the purpose of the area. This sets a sensible default for the decay half-life used when probability decreases. The purpose selection affects how quickly the system "forgets" about occupancy after activity stops.
5. **Configure Sensors:**
   - Select the sensors that will be used to detect occupancy.
   - You will need to select at least one motion/presence sensor for the integration to work.
   - You can then add sensors of many different types to the area to improve the accuracy of the occupancy detection.
6. **Finish:** once the area is saved you're back at a menu. Add more areas there, or choose **Finish Setup**. Nothing is created until you do.

## Configuration

When you first create the integration you will be taken straight to configuring the first area.

Each area is a **config subentry**, so after that first area everything lives on the
integration's own page: **Settings** → **Devices & Services** → **Area Occupancy Detection**.
Every area appears there as its own group with its device and entities beneath it.

![The integration page, one group per area](../images/config_integration_page.png)

There is detailed documentation on the configuration options here: [Configuration](configuration.md).

### Before You Start

For an ideal setup you will need to perform these steps in Home Assistant before setting up the integration:

- Set up Home Assistant Areas, [see here to set up areas](https://www.home-assistant.io/docs/organizing/areas/)
- Set up Home Assistant Floors, [see here to set up floors](https://www.home-assistant.io/docs/organizing/floors/)
- Set up Home Assistant People, [see here to set up people](https://www.home-assistant.io/integrations/person/)

Almost every option in the config is optional, sensible defaults are available for eveything. The minimum configuration for an area is:

- A Home Assistant Area. Must exist in Home Assistant first, [see here to set up areas](https://www.home-assistant.io/docs/organizing/areas/)
- A Purpose. What the room is used for, [see more about purposes here](../features/purpose.md)
- 1 Motion sensor. A physical device in the area like PIR, mmWave

The integration will work with just these configured. Everything else can be added as you get new devices. However the more you add in, the more accurate the predictions will be.

### Adding an Area

Press **Add an area** at the top of the integration page. The first step asks for the Home
Assistant area and its [purpose](../features/purpose.md); the purpose sets a sensible default
for how quickly probability decays once activity stops.

![Adding an area](../images/config_add_area.png)

The next steps ask for the motion sensors in that area, then any other sensors you have. On
first setup just add the sensors you own and leave the weights and states at their defaults —
everything after the motion step is optional.

### Editing an Area

Press the **gear icon** on an area to open its menu. Each entry summarises what it currently
holds, so you can see the whole area at a glance and open only the page you want to change.

![An area's edit menu](../images/config_area_menu.png)

The sensor, motion and behaviour pages show a **live preview**: the probability the area would
read right now with the values you are editing, and whether that crosses the threshold.
Where the area's room tracker is running, the preview does not include it and can differ from the
live figure.

![Detection behaviour with its live preview](../images/config_area_behaviour.png)

Additional sensors are grouped, one page per kind, so you are never scrolling past sections
that do not apply to the room.

![The additional sensors menu](../images/config_area_sensors_menu.png)

### Global Settings and People

The **Configure** button holds the settings that are not per-area — the household sleep
schedule, sensor health reporting, state precision, and people.

![The Configure dialog](../images/config_options_menu.png)

![Global settings](../images/config_global_settings.png)

### Manage People

The **Manage People** option lets you add and configure people associated with your home. They must be set up as people in Home Assistant first so they can be selected in the people picker. Choosing entities for sleep confidence and device tracking (from HA Companion app for example) allows AOD to track sleep for a given area. Choosing an area for a person essentially defines their bedroom.

![Manage People](../images/config_manage_people.png)

![Manage Person](../images/config_manage_person.png)

## Removing the Integration

1. Go to **Settings** > **Devices & Services** > **Area Occupancy Detection**.
2. Open the ⋮ menu beside the entry, select **Delete** and confirm. AOD's devices, entities and Occupancy page go, and so does everything it has learned.
3. To remove the code too, go to **Settings** > **Marketplace** > **Area Occupancy Detection**, open the ⋮ menu, select **Remove**, then restart Home Assistant.

Your own automations, dashboards and blueprints aren't changed, so remove what used AOD's entities yourself.

Your tags and floor plan are kept in case you add AOD again. [Where learning is kept](../technical/learning-storage.md#removing-areas-sensors-and-aod) says how to delete them.

## Getting Help

If you encounter issues:

1. Search [GitHub Issues](https://github.com/Hankanman/Area-Occupancy-Detection/issues)
2. Join the [Discussion](https://github.com/Hankanman/Area-Occupancy-Detection/discussions)
