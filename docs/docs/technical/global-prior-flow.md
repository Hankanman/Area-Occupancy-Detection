# Global Prior Calculation Flow

The global prior is how often an area has been occupied overall, for example
"this room is occupied 30% of the time". It is learned from the area's own
history and combined with the [time prior](time-prior-flow.md) for the current
hour of the week to give the baseline the sensors' evidence starts from.

## The formula

```text
global_prior = clamp(occupied_seconds / observed_seconds, 0.01, 0.99)
```

Both are summed over the last 60 days, the hour in progress included:

- **Occupied**: the area's live ground-truth label
  (`learning/ground_truth.py`) was on. It comes from the motion, media and sleep
  sensors, with the area's motion timeout added to PIR-style motion sensors. A
  media player counts only while the motion sensors back it, by the same rule as
  [live](room-tracker.md) (#1201).
- **Observed**: a motion sensor was reporting (gaps under
  `OBSERVED_GAP_TOLERANCE_SECONDS`, 600 s, are bridged) or the area was
  occupied, minus the time the away-mode entity was on. An outage counts as
  neither occupied nor empty (#574).

Time after the last visit is known to be empty, so it stays in the
denominator (#483).

Nothing is learned until the window holds `PRIOR_WARMUP_MIN_SPAN_HOURS` (25)
hours of observed time. The clamp keeps `logit()` defined, and an extreme
prior from outweighing every sensor.

## Where it happens

```mermaid
sequenceDiagram
    participant Tick as Every tick
    participant Stats as PriorStatistics
    participant Rec as Long-term statistics
    participant Analysis as Hourly analysis
    participant Prior as Prior
    participant Store as learned_state Store

    Tick->>Stats: observe(occupied, observed)
    Stats->>Rec: each completed hour
    Analysis->>Stats: async_prepare() (seed, check the rows)
    Analysis->>Stats: async_priors()
    Stats->>Rec: read 60 days
    Rec-->>Stats: hourly totals
    Stats-->>Analysis: priors_from_hours()
    Analysis->>Prior: apply_statistics()
    Analysis->>Store: async_save_learned_state()
    Note over Store,Prior: At startup the Store restores the last prior
```

| Step | Code |
| --- | --- |
| Count each tick into the hour in progress | `learning/prior_statistics.py`, `HourAccumulator` in `learning/occupancy_statistics.py` |
| Seed a new area from the recorder's history | `learning/recorder_seed.py` |
| Compute the prior and the weekly slots | `priors_from_hours()` in `learning/occupancy_statistics.py` |
| Publish them | `Prior.apply_statistics()` in `learning/prior.py` |
| Keep them over a restart | `learning/learned_state.py` |

The analysis runs every hour, and when the `run_analysis` service is called.
If reading the statistics fails, the area keeps its last prior. See
[Where learning is kept](learning-storage.md) for the series and Stores.

## Before anything is learned

`Prior.value` uses `DEFAULT_AREA_PRIOR` (0.15), capped just below the area's
threshold. `MIN_PRIOR` (0.01) would not mean "no information" but "almost
certainly empty": from 0.01 a single active motion sensor only reaches about
14%, so a new area could never read as occupied until its first analysis. From
0.15 the same sensor reaches about 74%.

## Use in the probability

`Prior.value` combines the global prior with the current hour's time prior
(`combine_priors()`, in logit space), raises the result to the purpose's floor
or `min_prior_override` if either is higher, and caps it just below the area's
threshold: a prior alone, with nothing active, never makes an area occupied
(#435). `Area.presence_probability` starts from that value, and each sensor
then shifts it in logit space. See
[Probability Calculation Deep Dive](bayesian-calculation.md).

## Troubleshooting

**`global_prior` shows as `None`** in the probability sensor's attributes:

- the area has less than 25 hours of observed time, which a new install
  passes in about a day (or at once, if the recorder already holds that much
  history);
- it has no motion sensor, or none that has reported;
- the analysis is failing. Look for `Step 2: recalculate_priors FAILED` in the
  log.

The [diagnostics export](diagnostics.md) shows each area's prior, when it was
calculated, and whether its statistics have been seeded.

## Related Documentation

- [Time Prior Flow](time-prior-flow.md) - Time-of-day specific priors
- [Where learning is kept](learning-storage.md) - Statistics and Stores
- [Data Flow](data-flow.md) - Overall data flow through system
- [Prior Learning](../features/prior-learning.md) - User-facing prior learning documentation
- [Probability Calculation](bayesian-calculation.md) - How priors are used in calculations
