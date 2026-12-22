# Area Occupancy Detection for Home Assistant

![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/Hankanman/Area-Occupancy-Detection/validate.yml?style=for-the-badge&branch=main)
![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/Hankanman/Area-Occupancy-Detection/test.yml?style=for-the-badge&branch=main&label=tests)
![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/Hankanman/Area-Occupancy-Detection/docs.yml?style=for-the-badge&branch=main&label=docs)

[![version](https://shields.io/github/v/release/Hankanman/Area-Occupancy-Detection?style=for-the-badge)](https://github.com/Hankanman/Area-Occupancy-Detection/releases)
[![Installs](https://img.shields.io/badge/dynamic/json?style=for-the-badge&color=41BDF5&logo=home-assistant&label=installs&cacheSeconds=15600&url=https://analytics.home-assistant.io/custom_integrations.json&query=$.area_occupancy.total)](https://analytics.home-assistant.io/custom_integrations.json)
![GitHub Repo stars](https://img.shields.io/github/stars/Hankanman/Area-Occupancy-Detection?style=for-the-badge)

![GitHub Sponsors](https://img.shields.io/github/sponsors/Hankanman?style=for-the-badge)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-ff813f?style=for-the-badge&logo=buy-me-a-coffee&logoColor=white)](https://buymeacoffee.com/sebburrell)

Have you ever had your lights turn off while you're still in the room? Or watched your smart home mark you as "away" while you're sitting perfectly still, watching TV? These frustrating experiences happen because most occupancy detection relies on simple motion sensors that can't understand context.

**Area Occupancy Detection** solves these real-world problems by thinking more intelligently about what "occupied" really means. Instead of just checking if motion was detected, it combines multiple clues, learns from your patterns, and calculates the probability that someone is actually there.

**Replace Dozens of Templates and Groups** it provides the intelligent occupancy information you need to create reliable automations. AOD creates sensors that your automations can use to control lights, heating, and other devices. Without AOD this means setting up lots of groups, template sensors and jinja logic, with AOD you just give it all the entities and it creates reliable entities for you.

![The Occupancy page: a card for each area and a timeline of the whole home](docs/docs/images/occupancy-panel.png)

## The Quick Answer

**Here's why AOD is different:**

| HA                                             | AOD                                                                                                                                           |
| ---------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Motion On. Occupied. Motion Off. Not occupied. | Checks motion, TV, doors, appliances, history, time of day... 75% confident someone is there.                                                 |
| No Learning                                    | Learns from your history automatically. Gets smarter over time. Knows you're usually in the kitchen Sunday mornings.                          |
| One sensor fails → wrong answer.               | Combines multiple sensors intelligently. If motion misses you, TV being on maintains occupancy probability → your automations keep lights on. |
| Needs automation timeouts to keep lights on    | Motion stops → the room tracker keeps the room occupied until someone leaves through a door or into another room → your automations keep lights on while you sit still. |
| No Native Activity Detection                   | Activity detection (what's happening), sleep presence tracking, a closed-door hold for rooms with one way in, whole-home aggregation, purpose-based defaults. |
| Configured in YAML and the options flow        | An **Occupancy** page in the sidebar: timelines for every room, set-up and editing, tags, accuracy and sensor health. |

## Creating Automations with AOD

Here's how AOD fits into your automation workflow:

### The Workflow

1. **AOD analyzes your sensors** → Motion, TV, doors, appliances, learned patterns
2. **AOD calculates probability** → Starts from what's usual for this room at this hour, then adds each active sensor's weighted evidence
3. **AOD creates occupancy sensors** → Binary occupancy status and probability sensors
4. **Your automations use these sensors** → Trigger actions based on occupancy state or probability
5. **AOD learns and adapts** → Gets smarter over time, improving your automations automatically

### What AOD Provides

AOD creates sensors that your automations can use:

- **Occupancy Status**: Binary sensor (`on` = occupied, `off` = clear) - use this in most automations
- **Occupancy Probability**: Percentage (1-99%) - use this for conditional or gradual actions
- **Detected Activity**: What's happening in the room (showering, cooking, watching TV, sleeping, etc.) - use for context-aware automations
- **Sleeping**: Whether people are sleeping in the area - use for overnight occupancy
- **Presence Confidence / Environmental Confidence**: Split view of what's driving the probability
- **Prior Probability**: Baseline from learned patterns - useful for monitoring and debugging
- **Threshold**: Adjustable setting - fine-tune without reconfiguration

![Probability Cards](docs/docs/images/exposed_sensors.png)

### The Occupancy Page

AOD adds an **Occupancy** page to the Home Assistant sidebar:

- **Timelines:** a timeline for each room and for the whole home, showing occupancy, the detected activity and the sensors behind them.
- **Setting up and editing:** auto setup proposes areas and sensors one room at a time. Each area's sensors, purpose, neighbours and settings can be changed from the page.
- **Tags:** drag across a timeline to tag when a room was occupied and what was going on. AOD suggests tags from its own history and learns each area's activities from them.
- **Accuracy and health:** how well each area does against your tags, and which sensors need attention.

It uses Home Assistant's own components and styles, so your theme applies.

### Forecast Card

AOD includes a dashboard card that shows each area's learned week: how likely the room is to be occupied for every hour of every day. Drag the comfort threshold to see the hours the room is habitually in use, the hours a predictive automation such as pre-heating would act on. The card is loaded on every dashboard automatically: add **Area Occupancy — Time Priors Heatmap** from the card picker. See the [card documentation](https://hankanman.github.io/Area-Occupancy-Detection/features/time-priors-card/).

![Forecast card](docs/docs/images/forecast_card.png)

### How You Use It

You create automations that respond to AOD's sensors. For example:

- **Turn lights on** when occupancy status turns `on`
- **Turn lights off** when occupancy status turns `off`
- **Adjust heating** based on occupancy probability
- **Dim lights gradually** as probability decreases

The key difference: AOD provides intelligent occupancy data. You decide what actions to take based on that data.

## Documentation

AOD is extensively documented [here](https://hankanman.github.io/Area-Occupancy-Detection/).

## Features

- **Probabilistic Occupancy Detection**: Each area starts from a learned baseline for the current hour and day of the week. Every active sensor then adds weighted evidence in log-odds (a logistic model), and the result is the occupancy probability.
- **Room Tracker**: Each room learns from its own history whether someone came in, is sitting still, has left, or a sensor fired with nobody there. It keeps the room occupied until someone leaves through a door or into a neighbouring room, instead of counting down a timer. It also learns the room's own levels for turning on and clearing. A room moves onto the tracker by itself once it has learned enough, usually after about a week, and can backfill that history from the recorder. See the [room tracker documentation](https://hankanman.github.io/Area-Occupancy-Detection/features/room-tracker/).
- **Dual-Model Approach**: Separates presence indicators (motion, media, appliances, buttons, doors, locks, windows, covers, power, Wi-Fi clients, sleep) from environmental support (temperature, humidity, CO2, etc.). Presence sets the probability; environmental readings can only add support, damped to 20% influence.
- **Multiple Sensor Support**:
  - **Motion/Occupancy Sensors**: The primary input. Motion, media playing and sleep are the ground truth AOD learns from.
  - **Media Devices**: TV, media players, and similar devices as activity indicators.
  - **Appliances**: Switches or sensors representing devices like fans, PCs, or other appliances.
  - **Buttons**: A button press counts as presence for a short, adjustable time (5 seconds to 10 minutes).
  - **Doors, Windows and Locks**: Entry/exit and ventilation patterns.
  - **Cover Sensors**: Blinds, shades, shutters, and garage doors being operated.
  - **Power Sensors**: Power consumption as an activity indicator.
  - **Wi-Fi Clients**: The number of devices connected to an access point or network, such as UniFi's connected-clients sensors.
  - **Environmental Sensors**: Temperature, humidity, illuminance, CO2, CO, sound pressure, atmospheric pressure, air quality, VOC, PM2.5, and PM10 sensors contribute subtle occupancy clues.
- **Custom Sensors**: Add any entity from any integration, binary or numeric, including `input_boolean` helpers, with no domain or device-class filter — for anything the built-in sensor types cannot express.
- **Sensor Type Detection**: Works out from each device whether a sensor is a PIR, a presence sensor (mmWave) or a media player. It handles combined radar devices and Home Assistant's sub-devices, so each sensor is treated the way it behaves.
- **Activity Detection**: Identifies what is happening in a room (showering, bathing, cooking, eating, watching TV, listening to music, working, sleeping) — constrained by room purpose so "showering" only appears in bathrooms. Tags on the Occupancy page teach each area its own activities.
- **Sleep Presence Detection**: Detects when people are sleeping using Home Assistant Person entities and sleep sensors, such as the Companion App's sleep confidence, Sleep Focus or an in-bed sensor, keeping bedrooms occupied overnight. Outside the sleep window it also needs the room's other sensors to say someone is there, so a phone left untouched at midday doesn't count as a nap.
- **Probability-Based Output**: Provides an occupancy probability (1-99%) and a binary occupancy status based on a configurable threshold.
- **Time-Based Priors**: Learns occupancy patterns by **day of week** and **time of day**, shown on the forecast card.
- **Learned Sensor Weights**: Learns from your own history how much each sensor should count and how reliable it is, behind a per-area quality check, improving accuracy as it gathers data.
- **House-Wide Context**: Each room learns how its occupancy depends on the rest of the home (whether anyone is home, how many other rooms are occupied, how recently a neighbouring room was) and adjusts its baseline to match.
- **Probability Decay**: Gradually reduces occupancy probability when no new activity occurs, with purpose-based defaults. It's what a room uses until the room tracker has learned it, and what it falls back to.
- **Wasp in Box (closed-door hold)**: For a room with one way in, keeps it occupied while the door stays shut after motion.
- **Adjacent Areas**: Mark which rooms are physically connected. The room tracker uses it to see people leaving into a neighbouring room, and house context learns how much a neighbour's activity matters.
- **All Areas Aggregation**: Automatically creates aggregated entities across all configured areas for whole-home occupancy detection.
- **Real-Time Threshold Adjustment**: Modify the occupancy threshold without reconfiguration.
- **Weighted Sensor Contributions**: Fine-tune how much each sensor type influences the final probability.
- **Purpose-Based Defaults**: Selecting a room purpose (12 options, from Passageway to Sleeping) automatically sets sensible decay timing.
- **Sensor Health**: Flags sensors that are unavailable, stuck or never trigger, as repairs you can act on.
- **No Separate Database**: Learning runs on Home Assistant's long-term statistics and its own storage, so there is no extra database file to manage.
- **Training Data Export**: An action writes an anonymised history file to your config folder, which you can choose to share to help improve AOD. Nothing is sent anywhere. See [sharing your data](https://hankanman.github.io/Area-Occupancy-Detection/features/sharing-data/).
- **Translations**: English, Dutch, French, German and Turkish.

## Planned Features

What's planned for each release is on the [public roadmap](https://github.com/users/Hankanman/projects/5).

- **Floor Plan** (2027.1.1): Draw or trace your home's floor plan and place your devices on it, with each sensor's coverage shown and occupancy drawn room by room.
- **Room Tracker Improvements** (2027.1.1): Learning when a room is empty from doors and neighbouring rooms, not just from silence, and keeping unavailable sensors apart from ones that are off.
- **Location Aware**: Leveraging BLE, WiFi, GPS.
- **Weather-Aware**: Integrate weather data into priors (cold and rainy → more likely to be indoors).
- **Occupancy Zone Hierarchies**:
  - **Parent-Child Area Relationships**: Hierarchical zones (floor → room) whose occupancy aggregates and cascades — beyond the peer-to-peer influence that [Adjacent Areas](https://hankanman.github.io/Area-Occupancy-Detection/features/adjacent-areas/) now provides.
  - **Multi-Room Tracking**: Track movement across rooms for more continuous occupancy detection.

## Installation

### Marketplace

Area Occupancy Detection needs **Home Assistant 2026.11 or newer**, which has HACS built in as the **Marketplace**.

[![Open your Home Assistant instance and open a repository inside the Home Assistant Community Store.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=Hankanman&repository=Area-Occupancy-Detection&category=integration)

1. Select the button above, or go to **Settings** > **Marketplace**, search for "Area Occupancy Detection" and install it.
2. If a repair asks you to restart Home Assistant, accept it.

If you already had it installed through HACS, there's nothing to do: the Marketplace takes it over on the first start after upgrading and keeps it updated.

When you first create the integration you will be taken straight to configuring the first area.

To add more areas later, open **Settings** > **Devices & services** > **Area Occupancy Detection** and select **Add an area**. Each area has its own gear icon for editing it.

There is detailed documentation on the configuration options here: [Configuration](https://hankanman.github.io/Area-Occupancy-Detection/getting-started/configuration/).

For an ideal setup you will need to perform these steps in Home Assistant before setting up the integration:

- Set up Home Assistant Areas, [see here to set up areas](https://www.home-assistant.io/docs/organizing/areas/)
- Set up Home Assistant Floors, [see here to set up floors](https://www.home-assistant.io/docs/organizing/floors/)
- Set up Home Assistant People, [see here to set up people](https://www.home-assistant.io/integrations/person/)

Almost every option in the config is optional, sensible defaults are available for everything. The minimum configuration for an area is:

- A Home Assistant Area. Must exist in Home Assistant first, [see here to set up areas](https://www.home-assistant.io/docs/organizing/areas/)
- A Purpose. What the room is used for, [see more about purposes here](https://hankanman.github.io/Area-Occupancy-Detection/features/purpose/)
- 1 Motion sensor. A physical device in the area like PIR, mmWave

The integration will work with just these configured. Everything else can be added as you get new devices. However the more you add in, the more accurate the predictions will be.

## Entities Created

The integration creates entities for each configured area. An "All Areas" aggregation device is also created automatically. See the [Entities documentation](https://hankanman.github.io/Area-Occupancy-Detection/features/entities/) for full details.

## Debugging

Enable debug logging in `configuration.yaml`:

```yaml
logger:
  default: info
  logs:
    custom_components.area_occupancy: debug
```

Key things to check in the logs:

- Sensor state changes.
- Probability calculations.
- Prior probability updates (including time-based priors).
- Decay calculations.
- Room tracker fits and engagement.

The Occupancy page also shows each area's room tracker (on the Area tab) and sensor health, which is often quicker than the logs.

## Support & Feedback

- **Issues**: [GitHub Issues][issues]
- **Discussions**: [Community Discussion][community]
- **Releases & Changelog**: [GitHub Releases][releases]

If you enjoy the integration, please consider buying me a coffee!

[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-ff813f?style=for-the-badge&logo=buy-me-a-coffee&logoColor=white)](https://buymeacoffee.com/sebburrell)

[issues]: https://github.com/Hankanman/Area-Occupancy-Detection/issues
[community]: https://github.com/Hankanman/Area-Occupancy-Detection/discussions
[releases]: https://github.com/Hankanman/Area-Occupancy-Detection/releases
