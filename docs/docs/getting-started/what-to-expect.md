# What to Expect

How quickly AOD reacts, how long it takes to learn, and what it can't do.

## Data updates

AOD reads your sensors through Home Assistant. It never polls a device, and working out which rooms are in use needs no cloud service.

| What | When |
| --- | --- |
| A sensor changes | The room's probability is worked out again at once. How soon AOD hears about it depends on the sensor. |
| Nothing changes | Every 10 seconds, so a room fades after the last activity. |
| Learning | Every hour, and first about 5 minutes after Home Assistant has started. The [`run_analysis`](../features/services.md) action runs it now. |
| Saving what was learned | At least every 10 minutes, and when Home Assistant stops. |

A sensor that only reports every few minutes makes a room react that much later. For lights, use a motion or presence sensor that reports straight away.

### How long it takes to learn

| From | What you get |
| --- | --- |
| The first minute | Every room works, from general values for each kind of sensor. |
| The first analysis | What your recorder's history can teach: about 10 days with Home Assistant's default settings. |
| 7 days | The [room tracker](../features/room-tracker.md) takes over from the plain fade in rooms it has seen enough of. |
| The first few weeks | The room's usual times, and how much each sensor really says about it. |

## Known limitations

- **A room needs a motion or presence sensor.** AOD learns the other sensors by comparing them with it, so a room with only a door or temperature sensor can't be set up.
- **It can't count people.** A room is occupied or clear, however many are in it.
- **A pet can look like a person.** Motion sensors see both. A sensor with pet immunity, or one placed higher, helps more than any setting.
- **Someone still can be missed.** If no sensor sees them, AOD goes by how the room is normally used. A presence (mmWave) sensor, a TV or a chair sensor makes the difference.
- **It learns your motion sensors' mistakes.** One that often triggers for nobody teaches AOD that the room is in use. [Tagging](../features/activity-detection.md) and the Accuracy tab show where that happens.
- **A sensor needs a unique ID** to be picked, so that AOD can follow it when it's renamed. See [Sensor not in the list?](configuration.md)
- **It isn't a safety or security system.** The result is a probability. Don't let it alone switch on a heater or an oven, or decide that nobody is home.
- **One set-up for each Home Assistant.** Add every room to the same one.
