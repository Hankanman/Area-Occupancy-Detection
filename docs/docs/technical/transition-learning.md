# Transition Learning

Technical reference for the adjacent-areas feature (discussion [#431](https://github.com/Hankanman/Area-Occupancy-Detection/discussions/431), PR [#454](https://github.com/Hankanman/Area-Occupancy-Detection/pull/454)). Covers how transitions between adjacent areas are detected, stored, and looked up, and how the result feeds into the probability and decay calculations. For the user-facing behaviour, see [Adjacent Areas](../features/adjacent-areas.md).

## Storage

The counts are a nested mapping, saved in the
`area_occupancy.transition_shadow.<entry>` Store (see
[Where learning is kept](learning-storage.md)):

```
"from_area|mid_area" -> hour_of_week -> to_area -> count
```

- **`from_area` is the oldest hop, `to_area` is the prediction target.** For a chain `W → X → Y` the key is `W|X`: "given we came from `W` via `X`, how often did we end up in `Y`?"
- **An empty `mid_area` is a 1-hop chain.** A direct `X → Y` transition is kept under `X|`.
- **`count` is a float**, because it decays with time (see below).

Only chains where every link is a currently-configured adjacent pair are recorded — transitions through rooms that aren't configured as adjacent in this household are never counted, keeping the counts sparse and relevant to this installation's actual layout.

## Detection

Transitions are counted as they happen, on every coordinator tick. The coordinator labels each area's ground truth and passes the labels to `TransitionShadow.observe` (`learning/transitions.py`), together with the areas' configured neighbours (`AreaOccupancyCoordinator.adjacency_index()`). An area's label going on is a start, and going off an end:

- A 1-hop transition `X → Y` is counted when `Y` starts within **`ADJACENCY_TRANSITION_WINDOW_S` (60s)** of `X` ending, and `Y` is one of `X`'s configured neighbours.
- A 2-hop transition `W → X → Y` is counted as well when `W` ended no more than **`ADJACENCY_TRAJECTORY_WINDOW_S` (300s)** before `X` did, and `W → X` is itself an adjacent pair.

At the first analysis the counts are seeded, once, by running the same detector over the recorder's history (`learning/recorder_seed.py`). If the live counts already hold more than that, they are kept instead.

### Hour-of-week bucketing

Chains are bucketed into 168 buckets — `weekday × 24 + hour` (0–167) — computed from the local timezone, mirroring the scheme used for time priors. This lets "morning study → hall → bathroom" learn separately from "evening study → hall → bedroom" without needing separate tables.

### Recency decay

Before anything new is counted, every existing count is multiplied by:

```
factor = 0.5 ^ (hours_since_last_time / (24 × ADJACENCY_RECENCY_HALF_LIFE_DAYS))
```

With the default half-life of **30 days**, a count roughly halves every month it isn't reinforced by new observations — so the model gradually forgets old patterns and adapts to a changing household routine.

## Lookup: six-level smoothing fallback

`AdjacencySnapshot.lookup()` in `learning/adjacency.py` answers `P(to_area | from_area, mid_area, hour_of_week)`. Sparse data is the norm — most chain/hour combinations won't have enough observations to trust — so the lookup progressively widens its scope until a level has enough total observations, walking through:

| Level | Scope | Threshold constant | Value |
|---|---|---|---|
| 1. `2hop_hour_of_week` | Specific 2-hop chain, exact hour-of-week | `ADJACENCY_N_SPECIFIC` | 5 |
| 2. `2hop_hour_of_day` | Specific 2-hop chain, hour-of-day (weekdays collapsed) | `ADJACENCY_N_HOUR` | 20 |
| 3. `2hop_unbucketed` | Specific 2-hop chain, all hours pooled | `ADJACENCY_N_CHAIN` | 50 |
| 4. `1hop_hour_of_week` | Equivalent 1-hop chain, exact hour-of-week | `ADJACENCY_N_SPECIFIC` | 5 |
| 5. `1hop_unbucketed` | Equivalent 1-hop chain, all hours pooled | `ADJACENCY_N_PAIR` | 20 |
| 6. `static_default` | No sufficient data at any level | — | `DEFAULT_INFLUENCE_WEIGHTS["adjacent"]` (0.3) |

The threshold is checked against the **total** observations at that level (all destinations from the same source), not just the observed count for the specific `to_area` — once a level is trusted, an unobserved destination there is treated as a genuine zero rather than "no data yet". Callers that don't yet have a 2-hop trajectory pass `mid_area=""`, which skips straight to level 4.

Each `TransitionLookupResult` carries the `probability`, the `level` that supplied it, and the `observed`/`total` counts — surfaced directly in diagnostics so you can see which fallback fired for any given prediction.

The lookup reads a snapshot of the counts in memory. The coordinator rebuilds it at setup, after an options change or area purge, and during each hourly analysis just before its refresh step.

## Runtime: no longer a boost

Until 2026.12.1 two consumers read that lookup every tick: an adjacency **boost** that nudged the area just entered, and a **decay modifier** that slowed a room's decay while its usual exits stayed quiet, both with hand-picked gains. [House context](../features/adjacent-areas.md) (#690) replaced them: each room learns, from its own history, how much a neighbour occupied under a minute, 1–3, 3–10 or over 10 minutes ago shifts its prior, alongside whether anyone is home and how many other rooms are occupied.

Transitions are still learned, for the learners that read the household's moves (sojourn, prediction). A shared `TrajectoryTracker` (`learning/trajectory.py`) keeps a rolling deque of recent departures household-wide and hands back a `Trajectory(prev_area, prev_prev_area, hour_of_week, prev_end_time)` for any target area.

A departure is an area's ground-truth sensors (motion, media, sleep) going quiet: the same event transitions are learned from. The coordinator records departures at the start of each `update()`. An area's probability dropping below its threshold is **not** a departure. That happens minutes after the sensors go quiet, as the decay tail runs out, and treating it as one made every fading area in an empty house look like someone moving on to its neighbours. An area that ends again while it is already the newest entry refreshes that entry's time, as the detector does.

All constants live in `const.py` and are not currently exposed in the UI — see the [Adjacent Areas FAQ](../features/adjacent-areas.md#faq).

| Constant | Value | Meaning |
|---|---|---|
| `ADJACENCY_TRANSITION_WINDOW_S` | 60 | Max gap between one area ending and the next starting to count as a transition |
| `ADJACENCY_TRAJECTORY_WINDOW_S` | 300 | How far back the rolling trajectory window looks for recent-history slots |
| `ADJACENCY_RECENCY_HALF_LIFE_DAYS` | 30 | Half-life for exponential decay of transition counts |
| `ADJACENCY_N_SPECIFIC` | 5 | Trust threshold for the 2-hop/1-hop exact-hour levels |
| `ADJACENCY_N_HOUR` | 20 | Trust threshold for the 2-hop hour-of-day level |
| `ADJACENCY_N_CHAIN` | 50 | Trust threshold for the 2-hop unbucketed level |
| `ADJACENCY_N_PAIR` | 20 | Trust threshold for the 1-hop unbucketed level |

## Diagnostics

The [diagnostics export](diagnostics.md) reports the learned transitions' state at the top level (`transitions`: seeded, chain count). What neighbours do to each room's probability now shows in its `house_context` block.

## Out of scope

- Trajectories longer than 2 hops.
- `relationship_type` values other than `"adjacent"` (nothing sets any other yet).
