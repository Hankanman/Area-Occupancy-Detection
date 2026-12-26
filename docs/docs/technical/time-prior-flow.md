# Time Prior Flow

A time prior is how often an area has been occupied at one hour of the week,
for example "Mondays from 09:00 to 10:00". There are 168 of them per area
(24 hours × 7 days, Monday first, in Home Assistant's local time). The one
for the current hour is combined with the [global prior](global-prior-flow.md)
to give the baseline the sensors' evidence starts from.

## Calculation

The hourly analysis computes the slots and the global prior together, in
`priors_from_hours()` (`learning/occupancy_statistics.py`), from the same hourly
occupied and observed seconds in long-term statistics:

```text
time_prior[day, hour] = clamp(occupied_seconds / observed_seconds, 0.03, 0.9)
```

- **Built from half-hours.** Statistics are kept per UTC hour, with the first
  half-hour of each kept as well, so each half-hour is counted in the local
  hour it falls in. That is exact in every time zone a whole number of
  half-hours from UTC, and over clock changes. Elsewhere (Nepal, the Chatham
  Islands) a half-hour is shared between the two local hours it straddles.
- **Completed hours only.** The hour in progress is the live present, not
  history: counting it would let an occupied hour rewrite its own slot.
- **Observed time only** (#574). Time when no motion sensor was reporting, or
  when the away-mode entity was on (a holiday), counts as neither occupied nor
  empty. Everyday outings stay in: away mode lowers the prior in force while
  the house is away (#584) rather than reshaping what is learned. Floors and
  All Areas count a moment as observed only while every member room was.
- **A slot seen but never occupied** gets the lower bound (0.03). A slot never
  observed is left unlearned.
- **Data points** are the number of distinct weeks behind a slot.

The bounds are `TIME_PRIOR_MIN_BOUND` and `TIME_PRIOR_MAX_BOUND`.

## Storage and retrieval

The analysis hands the slots to `Prior.apply_statistics()`, which publishes
them to an in-memory cache of all 168. The learned ones are also saved in the
learned-state Store, which fills the cache at startup until the first analysis
has run. See [Where learning is kept](learning-storage.md).

`Prior.time_prior` only looks up the current day and hour in that cache, so
the probability calculation never waits for a read. The cache has no expiry:
it changes when an analysis publishes new slots, and is cleared when the area
is purged or removed.

### Unlearned slots

An unlearned slot has no probability, but the lookup has to return one. A flat
0.5 would be neutral only in isolation: against a typical small global prior it
is *higher* than every genuinely quiet slot, so "never observed" would outrank
"observed to be empty". On a 13-area installation, areas with a global prior of
0.01 to 0.04 read a live prior three times higher from unlearned slots alone.

So they hold the area's own global prior (`Prior.unlearned_slot_prior`),
clamped to [0.03, 0.9]. Within that band `combine_priors()` maps it back to
itself, so the slot adds no tilt either way; a global prior below 0.03 gets
the bound instead, a small upward tilt. `DEFAULT_TIME_PRIOR` (0.5) is used only
before any global prior exists. Their data points are `0`, so consumers can
show them as *no data*: the `get_time_priors` service returns the count, and
the Lovelace card hatches those cells.

## Use in the probability

### Thin slots are shrunk toward the global prior

Before a slot is combined, it is mixed with `TIME_PRIOR_PSEUDO_WEEKS` (2)
weeks of the area's global prior, weighted by the weeks of data behind it
(`forecast.shrink_slot_prior`):

```
slot_used = (weeks × slot + 2 × global_prior) / (weeks + 2)
```

A slot with one week of history is one afternoon and lands on a bound; on
its own it could carry the live prior across the threshold with no sensor
active. One week at 0.9 against a 0.228 global becomes 0.452, and the
combined prior 0.308 instead of 0.537. After eight weeks the slot's own
data carries 80% of the weight. Unlearned slots (0 weeks) already hold the
neutral fallback and are used unchanged. The same shrinkage applies to the
live prior, `prior_for`, and the floor / All Areas zone priors;
`slots_raw` in the forecast service still reports the stored value.

### Prior Combination

**Location**: `utils.py:combine_priors()`

**Method**: Weighted averaging in logit space

**Default Weight**: `time_weight=0.4` (40% time prior, 60% global prior)

!!! warning "The blend compresses the dynamic range"
    Because the global prior keeps 60% of the weight, the combined value can
    never move far from it. With `global_prior = 0.15`, a slot spanning the full
    `[0.03, 0.9]` time-prior range only produces `0.081 … 0.460` — so an area
    whose global prior is below ~0.19 can never reach a 50% threshold at any
    hour of the week. See [Occupancy Forecast](occupancy-forecast.md#dynamic-range)
    for the derivation and for the raw values that avoid this compression.

**Process**:

1. Handle edge cases (time_weight == 0.0 or 1.0)
2. Handle extreme values (0.0 or 1.0) by converting to MIN/MAX_PROBABILITY
3. Convert both priors to logit space: `logit(p) = log(p / (1-p))`
4. Calculate weighted average: `combined_logit = area_weight * area_logit + time_weight * time_logit`
   - `area_weight = 1.0 - time_weight`
5. Convert back to probability: `combined_prior = 1 / (1 + exp(-combined_logit))`
6. Clamp to valid range [MIN_PROBABILITY, MAX_PROBABILITY]

**Why Logit Space?**

- Logit space provides better interpolation for probabilities
- Prevents issues with extreme values
- More mathematically principled than linear interpolation

**Example**:

```python
area_prior = 0.3  # 30% occupancy overall
time_prior = 0.7  # 70% occupancy for this time slot
time_weight = 0.4  # 40% weight to time prior

# Convert to logit space
area_logit = log(0.3 / 0.7) ≈ -0.847
time_logit = log(0.7 / 0.3) ≈ 0.847

# Weighted average
combined_logit = 0.6 * (-0.847) + 0.4 * 0.847 ≈ -0.169

# Convert back
combined_prior = 1 / (1 + exp(0.169)) ≈ 0.458
```

### In `Prior.value`

`Prior.value` combines the two priors, raises the result to the purpose's
floor or `min_prior_override` if either is higher, and caps it just below the
area's threshold, so a prior alone never makes an area occupied (#435).

## Related Documentation

- [Global Prior Flow](global-prior-flow.md) - The overall occupancy rate
- [Where learning is kept](learning-storage.md) - Statistics and Stores
- [Prior Learning](../features/prior-learning.md) - User-facing prior learning documentation
- [Data Flow](data-flow.md) - Overall data flow diagrams
- [Probability Calculation](bayesian-calculation.md) - How priors are used in calculations
