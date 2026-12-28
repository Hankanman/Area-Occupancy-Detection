# Works Well With

How to pair Area Occupancy Detection (AOD) with other things you may already run. Some **feed** AOD (they are its sensors), some **use** AOD (they act on its answer). Read [the two traps](#two-traps-to-avoid) before wiring anything up.

The entity IDs below are examples. Yours depend on your area, device and profile names, so pick entities from the list in Home Assistant, or look them up under **Settings** > **Devices & services** > **Entities**.

| You have | Direction | What you get |
| --- | --- | --- |
| [Frigate](#frigate) | Into AOD | Camera person detection |
| [mmWave sensors](#mmwave-presence-sensors) | Into AOD | Notices people sitting still |
| [Bermuda](#bermuda) | Into AOD | The room a carried phone or tag is in, as extra evidence |
| [Sleep as Android](#sleep-as-android), [Eight Sleep](#eight-sleep) | Into AOD | Sleep presence |
| [Adaptive Lighting](#adaptive-lighting) | Uses AOD | Sleep lighting, no adapting in empty rooms |
| [Alarmo](#alarmo) | Uses AOD | Arm or remind when the house is empty |
| [Versatile Thermostat, Better Thermostat](#thermostats) | Uses AOD | Heat the rooms that are in use |
| [Scheduler](#scheduler) | Uses AOD | Schedules that skip empty rooms |
| [Magic Areas](#magic-areas) | Uses AOD | Lights, climate and media that follow AOD's answer |
| [Presence Simulation](#presence-simulation) | Alongside AOD | An empty house that looks lived in |
| [NextFloor](#nextfloor-or-neonplan-3d) or NeonPlan 3D | Into AOD's page | Your floor plan with live occupancy |

Sensors are added under **Settings** > **Devices & services** > **Area Occupancy Detection** > **Configure** > **Manage Areas**. Sleep sensors go under **Manage People** instead.

## Two traps to avoid

### Feedback loops

Never let AOD's own answer, or something AOD causes, come back in as evidence.

- **A copy of AOD's sensor.** Say a template, group or another integration has a room sensor that turns on when AOD's does, and you add it to that room's motion sensors. AOD turns on, the copy turns on, and the copy then tells AOD someone is there. The room can stay occupied for as long as they feed each other. AOD leaves its own sensors out of its motion and custom sensor lists. [Sensor health](../features/sensor-health.md) warns you about a copy made with a group, a helper from Home Assistant's settings or Magic Areas, but it can't recognise a template in YAML or another integration's own logic.
- **A light AOD switches.** Lights can be chosen under **Appliances**. If your automation turns the hall light on because the hall is occupied, and that light is also a hall appliance, the light now counts as a sign of someone being there. When the person leaves, the light helps keep the room occupied, which keeps the light on.
- **A TV that plays by itself.** AOD learns your habits from motion sensors, media players and sleep. A TV that a presence simulation or a timer plays counts only if the room's motion or presence sensor sees someone, shortly before it comes on or while it plays. In a room without one, AOD learns it as time you were there.
- **Readings your automations change.** Lights raise illuminance and heating raises temperature. Both are weak signals in AOD, but if a room clears late, check whether you've given AOD a reading that your own automation drives.

### Counting the same thing twice

- **Two sensors for one detection.** Adding Frigate's person occupancy sensor *and* its person count sensor for the same zone tells AOD the same thing twice, so it ends up more certain than the camera justifies. Pick one.
- **Raw sensors beside AOD.** An automation that runs on "hall motion **or** hall occupancy" ignores AOD's threshold and hold: the raw motion sensor decides on its own again. Give consumers AOD's sensor *instead of* the motion sensors. Magic Areas, for example, counts motion, occupancy and presence sensors and media players [by default](https://github.com/jseidl/hass-magic_areas/blob/main/custom_components/magic_areas/const.py), so AOD's sensor would sit beside the raw ones, and any one of them can mark the area occupied.

## Inputs to AOD

### Frigate

**Adds:** a camera that sees a person, including one who isn't moving enough for a PIR. **Direction:** Frigate to AOD.

You need the [Frigate integration](https://docs.frigate.video/integrations/home-assistant/), which needs MQTT for many of its entities.

1. In Frigate, draw a [zone](https://docs.frigate.video/configuration/zones/) for each room a camera sees, and name it after the Home Assistant area.
2. In AOD, add the zone's person occupancy sensor (something like `binary_sensor.office_person_occupancy`) to that area's **Motion/Presence Sensors**.

Frigate creates [occupancy sensors and object count sensors](https://github.com/blakeblackshear/frigate-hass-integration) for cameras and zones. Use the **person occupancy** one. It is on while Frigate counts at least one person, moving or not. Don't use the camera's **Motion** sensor: that is Frigate's motion detection, not a person.

Pitfalls:

- A zone can't have the same name as a camera.
- A person is in a zone when the [bottom centre of their box](https://docs.frigate.video/configuration/zones/) is inside it, so draw zones on the floor, not on the wall behind.
- Use the zone or the whole camera, not both.
- AOD learns from motion sensors. If Frigate often takes a coat or a pet for a person, AOD learns that too, so fix it in Frigate first.

### mmWave presence sensors

**Adds:** presence while someone sits or lies still. **Direction:** sensor to AOD.

Add the sensor's presence or occupancy entity to the area's **Motion/Presence Sensors**.

| Device | Entity to add |
| --- | --- |
| LD2410 through [ESPHome](https://esphome.io/components/sensor/ld2410/) | The `has_target` sensor (moving or still) |
| LD2410 through the [LD2410 BLE integration](https://www.home-assistant.io/integrations/ld2410_ble/) | **Occupancy detected** |
| [Apollo MSR-2](https://github.com/ApolloAutomation/MSR-2/blob/main/Integrations/ESPHome/Core.yaml) | **Radar Target**, or a **Radar Zone Occupancy** sensor |
| Aqara FP2 through [HomeKit Device](https://www.home-assistant.io/integrations/homekit_controller/) ([Aqara's page](https://www.aqara.com/en/product/presence-sensor-fp2/)) | The presence sensor for the room or zone |

Pitfalls:

- Add one presence entity for what one radar sees. The moving, still and combined entities are the same detection.
- If it picks up things outside the room, limit its range in the device's own settings.
- With a zoned sensor, add each zone to the area it covers, not every zone to one area.

### Bermuda

**Adds:** which room a phone, watch or tag is in, as extra evidence that somebody is there. **Direction:** [Bermuda](https://github.com/agittins/bermuda) to AOD.

Once Bermuda is installed, administrators can follow a step-by-step guide: press **Set up Bermuda** at the bottom of the **Occupancy** page's **Overview** tab. The **Floor plan** tab has the same button until you've ticked a device, and beside its notes about receivers, whichever tool your plan comes from. The guide shows one step at a time and what is left to do, and opens at the first unfinished step when you come back:

1. **Bermuda:** installed, added and running, with a link to the page that fixes it.
2. **Bluetooth proxies:** the proxies found, with their areas. A proxy without an area can't name a room. Rooms without a proxy are normal.
3. **Devices:** what Bermuda follows. **Choose devices** lists what Bermuda offers; tick and save without leaving the guide. It goes through Bermuda's own settings, and Bermuda restarts, so new devices take up to a minute to appear. If that doesn't work, the guide links to Bermuda's page instead. [Finding your device](#finding-your-device) says what the list shows.
4. **People:** tick the devices people carry. Once three proxies of one floor are placed, leaving **Also turn on their distance sensors** ticked does step 6 for you.
5. **Placement** (optional): put at least three proxies of one floor on the floor plan, or in NextFloor or NeonPlan if your plan comes from there. In NextFloor, a proxy model from AOD's [sensor pack](https://github.com/Hankanman/Area-Occupancy-Detection/tree/main/extras/nextfloor) counts once you pick any sensor or switch of the proxy itself under **State from**, such as its status or Wi-Fi signal.
6. **Distance sensors** (optional): which **Distance to** sensors are off, and a button that turns on the ones named. A sensor you turned off yourself stays off. Home Assistant reloads Bermuda about 30 seconds later. If any are still off when they could be used, the **Health** tab and Home Assistant's **Repairs** say so, and the repair turns them on for you, or ignores that they are off if you don't want them.
7. **Walk test** (optional): carry a ticked device from room to room, with the screen on, and watch which room Bermuda gives it and for how long. Visits too short for AOD to count are marked brief. Nothing is saved, so you can run it whenever you like.

**Placement** and **Distance sensors** only add [roughly where in the room](../features/floor-plan.md#roughly-where-in-the-room) a device is. Press **Check again** after changing something elsewhere.

#### Finding your device

A home can have hundreds of Bluetooth devices, many of them your neighbours'. The list puts the likely ones first:

1. What you have already chosen.
2. Phones running the Home Assistant Android app, by name. A phone is listed even before a proxy hears it.
3. Devices Home Assistant already has, with their area.
4. Devices that are probably one of those, with the reason.
5. The rest, under the proxy that hears each best, strongest first.

Each row says how strong the signal is and when it was last heard. The signal updates while the list is open. Rows only change places when you press **Check again** or change the sort.

Not sure which row is yours? Press **Which one is this?**

1. Take the device at least 3 metres from every proxy and press **Start**.
2. After a few seconds you're asked to hold it right next to a proxy. Keep it there for up to half a minute.
3. The devices whose signal rose most are shown, the likeliest first. Tick yours, then press **Save and next**, or go back to the list for more.

Anything else you carry comes closer too, so put your other Bluetooth devices down first. A device that keeps changing its address is shown only when nothing else came closer. If nothing shows, the device may not be sending: see below. You can also sort the list by **Strongest signal** or **Last heard**.

A device you've just ticked gets a box for its name. Bermuda takes up to a minute to add a new device, and it's named then, so keep the page open. A phone starts with its own name, and a name you gave a device before is only replaced if you type a new one. To name a device Bermuda already follows, press **Rename** beside it in the **Devices** step. If you don't know which one it is, find it with **Which one is this?**, which has a box for its name too. The name is the device's name in Home Assistant; entity ids stay as they are.

Weak devices and those not heard lately are hidden behind **Show more**. So are devices that keep changing their address, counted by maker, because ticking one won't last. Searching finds everything, and hides whatever doesn't match, ticked or not. Without a search, a ticked device stays in view.

**Probably** and **Could be** are guesses. A name alone counts only when a proxy hears the device reasonably well. A neighbour's device can have the same name as yours, and a visitor's phone can be the same make as your speaker. Check before you tick. A maker is a guess too where the row says **Maybe**, and a "chip" is only the maker of the radio inside.

Your phone or watch isn't listed?

- **Android phone:** turn on the **BLE transmitter** sensor in the Home Assistant app. If its **Transmitting power** is ultra low or low, a higher setting helps proxies hear it, but uses more battery.
- **iPhone or watch:** set it up with Home Assistant's **Private BLE Device**. Bermuda picks it up by itself. The iOS app has no transmitter sensor that we know of.

Bermuda gives the choices. Home Assistant's own Bluetooth integration adds their details, which are only read while the list is on screen, only for administrators, and nothing is stored or sent online.

Or do it by hand:

1. Set up Bermuda, so that each device you track has an **Area** sensor.
2. On the **Occupancy** page in the sidebar, open **People and house settings** and tick the devices people carry under **Carried devices**. Save.

Each room then gets a [Carried devices](../features/entities.md#primary-entities) sensor, which AOD uses as evidence for that room:

- It turns on once Bermuda has kept a ticked device in the room for 10 seconds, so a device passing through, or flipping between two rooms, doesn't count. It turns off as soon as the device leaves, and the evidence fades as other sensors' does.
- It counts for as much as a custom sensor (weight 0.40), far less than motion, and doesn't teach AOD when the room is in use.
- It is never evidence that a room is empty. When it is off, or unavailable because Bermuda is, it adds nothing.

The [floor plan](../features/floor-plan.md#carried-devices) also shows each ticked device in the room it's in. With receivers placed on the plan, it can show [roughly where in the room](../features/floor-plan.md#roughly-where-in-the-room) too.

The floor plan also points out [receivers](../features/floor-plan.md#bluetooth-receivers) that aren't on it, or whose area doesn't match where they're drawn.

**A phone isn't a person.** It stays on the desk when its owner leaves. Tick only what people carry: a tag on keys, a pet or a suitcase says nothing about whether somebody is in the room.

**Who is probably there.** Where a ticked device's tracker is one of a [person](https://www.home-assistant.io/integrations/person/)'s trackers, the sensor's `people_here` attribute names them while the room is occupied, and the Occupancy page says "Probably Alex". It means probably, not certainly: it follows the device, not the person. People without a tracked device are never named or guessed, so an empty list doesn't mean nobody is there. It doesn't change the occupancy probability. For example, to light a desk lamp when Alex is probably in the office:

```yaml
triggers:
  - trigger: template
    value_template: >
      {{ 'person.alex' in (state_attr('binary_sensor.office_carried_devices', 'people_here') or []) }}
actions:
  - action: light.turn_on
    target:
      entity_id: light.desk_lamp
```

On versions without **Carried devices**, add the device's Area sensor to a room's **Custom Binary Sensors**, with the room's name as its active state. If you still do that, AOD leaves that device out of that room's Carried devices sensor, so it isn't counted twice.

### Sleep as Android

**Adds:** [sleep presence](../features/sleep-presence.md). **Direction:** phone to AOD.

The [Sleep as Android integration](https://www.home-assistant.io/integrations/sleep_as_android/) reports **events**, and AOD's sleep sensors must be a `sensor` or `binary_sensor`. A template in `configuration.yaml` turns the sleep tracking events into one:

```yaml
template:
  - triggers:
      - trigger: state
        entity_id: event.sleep_as_android_sleep_tracking
        not_from: unavailable
        not_to: unavailable
    binary_sensor:
      - name: "Alex sleep tracking"
        unique_id: alex_sleep_tracking
        state: >-
          {{ trigger.to_state.attributes.event_type in ['started', 'resumed'] }}
```

Then pick `binary_sensor.alex_sleep_tracking` as a sleep sensor under **Manage People**.

Pitfalls:

- The app doesn't resend an event that Home Assistant missed, so away from home you need [remote access](https://www.home-assistant.io/integrations/sleep_as_android/). A missed "stopped" leaves the sensor on until the next event.
- Tracking being on isn't proof of sleep. Start it when you go to bed, not before.

### Eight Sleep

**Adds:** [sleep presence](../features/sleep-presence.md). **Direction:** bed to AOD.

With the [Eight Sleep integration](https://github.com/lukas-clarke/eight_sleep) (a custom repository), pick your side's **Bed Presence** sensor as a sleep sensor under **Manage People**.

Pitfalls:

- The integration's own documentation says bed presence is worked out after the fact and is **neither reliable nor real-time**. Expect late starts and ends, and add a second sleep sensor, such as your phone, if you can.
- Don't pick a score, a duration or the sleep stage. AOD reads a numeric sleep sensor as a confidence from 0 to 100, so a fitness score of 80 would read as "asleep" all day.

## Consumers of AOD

Writing a template or another integration on top of AOD? See [For integrations and templates](../technical/for-integrations.md) for what you can rely on.

### Adaptive Lighting

**Adds:** sleep lighting when you're asleep, and no adapting in empty rooms. **Direction:** AOD to [Adaptive Lighting](https://github.com/basnijholt/adaptive-lighting).

Each profile has a main switch and a sleep mode switch. This drives sleep mode from AOD's [sleeping sensor](../features/sleep-presence.md), which exists only for areas with people assigned:

```yaml
alias: Bedroom sleep lighting follows AOD
triggers:
  - trigger: state
    entity_id: binary_sensor.bedroom_sleeping
    to: ["on", "off"]
actions:
  - action: "switch.turn_{{ trigger.to_state.state }}"
    target:
      entity_id: switch.adaptive_lighting_bedroom_sleep_mode
```

And this pauses adapting while a room is empty:

```yaml
alias: Living room adapts only when occupied
triggers:
  - trigger: state
    entity_id: binary_sensor.living_room_occupancy_status
    to: ["on", "off"]
actions:
  - action: "switch.turn_{{ trigger.to_state.state }}"
    target:
      entity_id: switch.adaptive_lighting_living_room
```

Pitfalls:

- Turning the main switch off stops adapting. It doesn't turn the lights off.
- Older profiles may name the switch `switch.adaptive_lighting_sleep_mode_bedroom`.
- Don't add the adapted lights to the room's appliances (see [feedback loops](#feedback-loops)).

### Alarmo

**Adds:** arming, or a reminder to arm, when nobody is home. **Direction:** AOD to [Alarmo](https://github.com/nielsfaber/alarmo).

The [All Areas](../features/entities.md#all-areas-aggregation-device) occupancy sensor is on if any included area is occupied. This arms away once every room has been clear for ten minutes and Home Assistant's [home zone](https://www.home-assistant.io/integrations/zone/) has nobody in it:

```yaml
alias: Arm Alarmo when the house is empty
triggers:
  - trigger: state
    entity_id: binary_sensor.all_areas_occupancy_status
    to: "off"
    for: "00:10:00"
  - trigger: state
    entity_id: zone.home
    to: "0"
    for: "00:10:00"
conditions:
  - condition: state
    entity_id: binary_sensor.all_areas_occupancy_status
    state: "off"
  - condition: state
    entity_id: zone.home
    state: "0"
  - condition: state
    entity_id: alarm_control_panel.alarmo
    state: disarmed
actions:
  - action: alarmo.arm
    data:
      entity_id: alarm_control_panel.alarmo
      mode: away
```

If your alarm asks for a code to arm, add `code:` under `data:`. Prefer to decide yourself? Replace the `alarmo.arm` action with a notification.

At night, ask rather than arm:

```yaml
alias: Suggest arming at night
triggers:
  - trigger: time
    at: "23:30:00"
conditions:
  - condition: state
    entity_id: alarm_control_panel.alarmo
    state: disarmed
actions:
  - action: notify.mobile_app_my_phone
    data:
      message: "The alarm is off. Arm it in home or night mode?"
```

Pitfalls:

- Try it with notifications for a week before letting it arm.
- Areas with **Exclude from All Areas** on, and rooms you haven't set up, aren't part of the check.
- AOD decides whether a room is *in use*, using habit as well as sensors. It isn't an intruder detector: keep your door and motion sensors as Alarmo's sensors.

### Thermostats

**Adds:** comfort temperature for rooms in use. **Direction:** AOD to the thermostat.

#### Versatile Thermostat

[Versatile Thermostat](https://github.com/jmcollin78/versatile_thermostat) has two separate features for this:

| Feature | Give it |
| --- | --- |
| [Motion detection](https://github.com/jmcollin78/versatile_thermostat/blob/main/documentation/en/feature-motion.md) (this room) | The room's AOD occupancy sensor |
| [Presence](https://github.com/jmcollin78/versatile_thermostat/blob/main/documentation/en/feature-presence.md) (the whole home) | The All Areas occupancy sensor |

For motion detection, also choose the presets for motion and no motion, and set the thermostat to its **Activity** preset.

#### Better Thermostat

[Better Thermostat](https://github.com/KartoffelToby/better_thermostat) ships an [away preset blueprint](https://github.com/KartoffelToby/better_thermostat/blob/master/blueprints/presence_away_preset.yaml) that accepts binary sensors. Import it, choose a room's thermostat and that room's AOD occupancy sensor, and enable the **Away** preset in Better Thermostat. Make one automation per room.

Pitfalls for both:

- AOD already holds a room occupied after movement stops. A long delay in the thermostat or blueprint adds to that hold.
- Heating is slow. A room that warms up only once you're in it feels cold. To heat ahead of your habits, use [`area_occupancy.get_time_priors`](../features/services.md#area_occupancyget_time_priors), which has a pre-heating example.

### Scheduler

**Adds:** timed actions that only run if a room is in use. **Direction:** AOD to [Scheduler](https://github.com/nielsfaber/scheduler-component).

Add the occupancy sensor as a condition. From **Developer tools** > **Actions**:

```yaml
action: scheduler.add
data:
  name: Office heating, mornings
  weekdays: [workday]
  timeslots:
    - start: "08:00"
      conditions:
        - entity_id: binary_sensor.office_occupancy_status
          value: "on"
          match_type: is
      actions:
        - entity_id: climate.office
          service: climate.set_temperature
          service_data:
            temperature: 21
```

Pitfalls:

- A condition is [checked when the time arrives](https://github.com/nielsfaber/scheduler-card#conditions). If the room is empty at 08:00, the action is skipped. The component's [`track_conditions`](https://github.com/nielsfaber/scheduler-component#timeslot) option runs it once the condition becomes true.
- To pick the sensor in the Scheduler card's condition editor, you may first have to [list its states in the card's settings](https://github.com/nielsfaber/scheduler-card#conditions).

### Magic Areas

**Adds:** lights, climate and media that act on AOD's answer. **Direction:** AOD to [Magic Areas](https://github.com/jseidl/magic-areas).

AOD decides whether the room is in use, and Magic Areas decides what to do about it. Magic Areas marks an area occupied when **any** of its presence sensors is on, so AOD has to replace the room's sensors there, not join them.

In the area's Magic Areas options:

1. Make sure it has AOD's occupancy sensor (something like `binary_sensor.office_occupancy_status`). Magic Areas finds it by itself if AOD's device is in the Home Assistant area. If it isn't, add the sensor to **Include entities to this area**.
2. Add the room's own motion, occupancy and presence sensors to **Exclude entities from being analyzed**, and take them out of **Include entities to this area** if they're there. Magic Areas then ignores them completely; AOD still uses them.
3. Take `media_player` out of **Platforms to be used for presence sensing**. Otherwise a playing media player marks the area occupied by itself, whatever AOD says. If you want media to count, add the player to AOD instead.
4. Set **Clear timeout** to `0`. AOD already holds the room after movement stops, and a timeout adds to that hold.
5. For bedrooms, choose AOD's [sleeping sensor](../features/sleep-presence.md) as the **Sleep state entity**.

Pitfalls:

- **Never add a Magic Areas presence sensor to AOD.** It turns on when AOD's does, which is a [feedback loop](#feedback-loops). AOD never suggests one, and raises a repair if one that follows AOD's sensor is added.
- Don't put AOD's sensor under **Keep-only entities**. Those only count once the room is already occupied, so it could never turn the room on.
- From AOD 2027.1.1, a device that has no area is put in the area it stands for, so Magic Areas may start counting AOD's sensor beside your raw ones after the upgrade. Follow step 2, or exclude AOD's sensor there.

### Presence Simulation

**Adds:** lights that go on and off while you're away. **Direction:** alongside AOD.

There are two ways to do it:

| | [Presence Simulation](https://github.com/slashback100/presence_simulation) | [AOD's blueprint](https://github.com/Hankanman/Area-Occupancy-Detection/blob/main/blueprints/README.md#presence-simulation-empty-house-lights) (from 2027.1.1) |
| --- | --- | --- |
| What it plays | What your devices did a set number of days ago | The weekly pattern AOD has learned for each room |
| Controls | Lights, covers, media players and anything that turns on and off | Lights |
| Needs | Recorder history for at least that many days | About two weeks of learning |

[Import AOD's blueprint](https://my.home-assistant.io/redirect/blueprint_import/?blueprint_url=https%3A%2F%2Fgithub.com%2FHankanman%2FArea-Occupancy-Detection%2Fblob%2Fmain%2Fblueprints%2Fpresence_simulation.yaml) into your Home Assistant, then follow [its set-up steps](https://github.com/Hankanman/Area-Occupancy-Detection/blob/main/blueprints/README.md#presence-simulation-empty-house-lights).

With either, tell AOD you're away so the simulation doesn't count as time you were home. Choose an entity that is on while you're away as AOD's [**Away Mode Entity**](configuration.md). An `input_boolean` holiday switch that also starts the simulation works well. While it's on, that time is left out of what AOD learns about when each room is used. AOD still learns from it how far to trust each sensor and how people move between rooms.

Pitfalls:

- Without it, a **media player** that the simulation plays is learned as time in the room if the room has no motion or presence sensor. Lights aren't, unless they set off a motion sensor.
- A simulated light that is also one of the room's **Appliances** raises that room's probability, so the room may read as occupied while you're away. Don't let heating or an alarm depend on that room alone.

## NextFloor or NeonPlan 3D

!!! info "Coming in 2027.1.1"
    The Floor plan tab arrives in Area Occupancy Detection 2027.1.1.

**Adds:** your own floor plan on AOD's Occupancy page. **Direction:** [NextFloor](https://github.com/therealMRBK/NextFloor) or [NeonPlan 3D](https://github.com/Mastershort/neonplan3d) to AOD, read-only.

We recommend **NextFloor**: it is free and open source, and that includes placing models of your sensors. NeonPlan 3D, which it grew out of, works the same way. With a plan in each, NextFloor's is shown.

There is nothing to set up in AOD. Draw your home in NextFloor or NeonPlan, give each room its Home Assistant area, and open the page's [Floor plan tab](../features/floor-plan.md). AOD draws the plan as it is now and colours the rooms of your areas by who's in them. It never changes the plan.

The plan doesn't change any probability. The tab may suggest making two rooms neighbours from their doors, and nothing happens until you choose to.
