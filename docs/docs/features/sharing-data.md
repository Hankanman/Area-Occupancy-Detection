# Sharing your data

AOD learns from your home, and a model that learns from one home is only as good as that home. If you want to help train it on more, you can share an **anonymised export**. It is opt-in and by hand: nothing is ever sent anywhere automatically, and AOD has no server to send it to.

## What AOD keeps for this

Everything below is already kept for AOD's own learning. The export reads it; it doesn't start a new collection.

| What | Where | How long |
|---|---|---|
| Running counts of how often each area is occupied in each house-wide context (anyone home, how many other rooms are occupied, how recently a neighbour was) | Home Assistant's `.storage` folder, with AOD's other learning | Always; a few kilobytes |
| Hourly series: each area's occupied and observed seconds, and the house's anyone-home and rooms-occupied seconds | Home Assistant's long-term statistics, as `area_occupancy:` series | Not purged by the recorder |
| Each sensor's changes of state and AOD's own occupied label | The recorder's history | The recorder's purge window (10 days by default) |
| Daily accuracy seconds per area | Home Assistant's `.storage` folder | About a month |

None of this uses new tables in your database, and AOD never writes the hourly series to the states table or to short-term statistics. The house-wide series add four rows an hour, about 35,000 a year, which is a few megabytes in the recorder (measured as row counts on the maintainer's home; the size is an estimate).

## Making an export

Call the `area_occupancy.export_training_data` service (Developer tools, Actions). It takes an optional `days` (1 to 14, default 10; the recorder only has what its purge window keeps). It writes `area_occupancy_training_export.json` to your Home Assistant config folder and replies with the file name, the number of areas and its size.

```yaml
action: area_occupancy.export_training_data
data:
  days: 10
```

## What is in the file, and what is not

Open it in any text editor before you share it. The file holds, for each area:

- its purpose, threshold and decay half-life;
- when each of its sensors was active, as AOD reads them;
- when AOD labelled the area occupied;
- the hourly series, the daily accuracy seconds and the context counts.

What it does **not** hold:

- **No names.** Areas become their purpose and a number (`sleeping_1`) and sensors their type and a number (`motion_2`). Entity ids, device names and area names never reach the file.
- **No dates.** Every time is whole seconds from the Monday at 00:00 (local time) of the first week in the file. The day of the week and the time of day survive, because routines depend on them; the calendar date and year don't.

A test checks this on every change: it exports a home with known names and entity ids and fails if any of them, or a date, appears in the file.

## Sharing it

Attach the file to an issue on the project's GitHub page, or send it to the maintainer. It's your choice each time, and you can delete the file whenever you like.

If you would rather not share, you lose nothing: AOD works the same either way.
