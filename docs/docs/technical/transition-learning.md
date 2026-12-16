# Transition Learning

!!! warning "Since 2026.12.1"
    Transitions are counted live from each area's ground-truth label (the
    rule below) and kept in a Store; the database's counts only seed them
    on the upgrade. The adjacency index comes from the areas' configured
    neighbours, resolved to area names. See
    [Where learning is kept](learning-storage.md).

Technical reference for the adjacent-areas feature (discussion [#431](https://github.com/Hankanman/Area-Occupancy-Detection/discussions/431), PR [#454](https://github.com/Hankanman/Area-Occupancy-Detection/pull/454)). Covers how transitions between adjacent areas are detected, stored, and looked up, and how the result feeds into the probability and decay calculations. For the user-facing behaviour, see [Adjacent Areas](../features/adjacent-areas.md).

## Storage: the `AreaTransitions` table

Each row records how many times a chain of areas was observed, bucketed by time of day:

```
(entry_id, from_area, mid_area, to_area, hour_of_week, count, updated_at)
```

- **`from_area` is the oldest hop, `to_area` is the prediction target.** For a chain `W → X → Y`, the row is stored with `from_area=W`, `mid_area=X`, `to_area=Y` — i.e. the row answers "given we came from `from_area` via `mid_area`, what's the probability of ending up at `to_area`?"
- **`mid_area=""` is the 1-hop sentinel.** A direct `X → Y` transition (no known second hop) is stored as `from_area=X, mid_area="", to_area=Y`. An empty string is used instead of `NULL` because `NULL` doesn't participate in SQL uniqueness the same way `NULL != NULL` — the sentinel keeps the unique constraint on `(entry_id, from_area, mid_area, to_area, hour_of_week)` actually enforcing per-chain uniqueness.
- **`count` is a float**, not an integer, because it's exponentially decayed in place each learning cycle (see below) rather than only ever incremented.

Only chains where every link is a currently-configured adjacent pair are recorded — transitions through rooms that aren't configured as adjacent in this household are never counted, keeping the table sparse and relevant to this installation's actual layout.

## Detection

### Live detection (since 2026.12.1)

Transitions are counted as they happen, on every coordinator tick. `AreaOccupancyCoordinator._record_shadow_tick` labels each area's ground truth and passes the latest labels to `TransitionShadow.observe` (`data/transition_shadow.py`), together with the adjacency index from `AreaOccupancyCoordinator.adjacency_index()` (the areas' configured neighbours, resolved to area names). `observe` applies the same windows, chain rules, hour-of-week buckets and recency half-life as the procedure below, decaying the counts continuously by the time since it last ran. The counts are saved in the `area_occupancy.transition_shadow.<entry>` Store, and `AreaOccupancyCoordinator.async_load_adjacency_snapshot` builds the lookup snapshot from them.

### Legacy database detection (the upgrade seed only)

Up to 2026.11, detection ran once per hourly analysis cycle in `db/transitions.py`, as its own pipeline step. It no longer runs at runtime. On the upgrade, the seed copy of the old database is caught up with it once (`record_transitions_for_entry`), and its counts seed the live counts above. The steps it takes:

1. **Read the adjacency index** — `build_adjacency_index()` reads `AreaRelationships` rows with `relationship_type == "adjacent"` into `{area: {neighbour, ...}}`.
2. **Collect interval boundaries** since the last watermark — every configured area's occupied intervals contribute a start and an end event; only events whose end lands after the watermark are new.
3. **Walk the timeline** (`_detect_transitions`) maintaining a small rolling deque of recent area-end events pruned by the trajectory window:
   - A 1-hop transition `(X, "", Y, hour)` is emitted when area `X` ended and area `Y` started within **`ADJACENCY_TRANSITION_WINDOW_S` (60s)** of each other, and `Y` is in `X`'s configured adjacents.
   - A 2-hop transition `(W, X, Y, hour)` is additionally emitted when the prior `W → X` end-to-end gap also fits within **`ADJACENCY_TRAJECTORY_WINDOW_S` (300s)** and `W → X` is itself an adjacent pair.
   - `hour` is the hour-of-week bucket (below) of the event that completed the chain.
4. **Apply recency decay**, then **upsert the new counts**, then **advance the watermark** — all three in one DB transaction, so a mid-write failure rolls back cleanly and the next cycle retries the same window rather than double-counting.

### Hour-of-week bucketing

Chains are bucketed into 168 buckets — `weekday × 24 + hour` (0–167) — computed from the local timezone, mirroring the scheme used for time priors. This lets "morning study → hall → bathroom" learn separately from "evening study → hall → bedroom" without needing separate tables.

### Recency decay

Before each cycle's new observations are added, every existing count for the entry is multiplied by:

```
factor = 0.5 ^ (hours_since_last_run / (24 × ADJACENCY_RECENCY_HALF_LIFE_DAYS))
```

With the default half-life of **30 days**, a count roughly halves every month it isn't reinforced by new observations — so the model gradually forgets old patterns and adapts to a changing household routine.

## Lookup: six-level smoothing fallback

`AdjacencySnapshot.lookup()` in `db/transitions.py` answers `P(to_area | from_area, mid_area, hour_of_week)`. Sparse data is the norm — most chain/hour combinations won't have enough observations to trust — so the lookup progressively widens its scope until a level has enough total observations, walking through:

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

The lookup reads an in-memory copy of the entry's `AreaRelationships` and `AreaTransitions` rows (`load_adjacency_snapshot()`), not SQLite. The coordinator reloads that snapshot in the executor at setup, after an options change or area purge, and during each hourly analysis just before its refresh step. The per-tick lookups below therefore never touch the database, which keeps a sensor state change from waiting on SQLite before occupancy updates.

## Runtime: no longer a boost

Until 2026.12.1 two consumers read that lookup every tick: an adjacency **boost** that nudged the area just entered, and a **decay modifier** that slowed a room's decay while its usual exits stayed quiet, both with hand-picked gains. [House context](../features/adjacent-areas.md) (#690) replaced them: each room learns, from its own history, how much a neighbour occupied under a minute, 1–3, 3–10 or over 10 minutes ago shifts its prior, alongside whether anyone is home and how many other rooms are occupied.

Transitions are still learned, for the learners that read the household's moves (sojourn, prediction). A shared `TrajectoryTracker` (`data/trajectory.py`) keeps a rolling deque of recent departures household-wide and hands back a `Trajectory(prev_area, prev_prev_area, hour_of_week, prev_end_time)` for any target area.

A departure is an area's ground-truth sensors (motion, media, sleep) going quiet: the same event `_detect_transitions` learns from, since the occupied intervals it walks end when those sensors do. The coordinator records departures at the start of each `update()`. An area's probability dropping below its threshold is **not** a departure. That happens minutes after the sensors go quiet, as the decay tail runs out, and treating it as one made every fading area in an empty house look like someone moving on to its neighbours. An area that ends again while it is already the newest entry refreshes that entry's time, as `_detect_transitions` does.

All constants live in `const.py` and are not currently exposed in the UI — see the [Adjacent Areas FAQ](../features/adjacent-areas.md#faq).

| Constant | Value | Meaning |
|---|---|---|
| `ADJACENCY_TRANSITION_WINDOW_S` | 60 | Max gap between one area ending and the next starting to count as a transition |
| `ADJACENCY_TRAJECTORY_WINDOW_S` | 300 | How far back the rolling trajectory window looks for recent-history slots |
| `ADJACENCY_RECENCY_HALF_LIFE_DAYS` | 30 | Half-life for exponential decay of transition counts each learning cycle |
| `ADJACENCY_N_SPECIFIC` | 5 | Trust threshold for the 2-hop/1-hop exact-hour levels |
| `ADJACENCY_N_HOUR` | 20 | Trust threshold for the 2-hop hour-of-day level |
| `ADJACENCY_N_CHAIN` | 50 | Trust threshold for the 2-hop unbucketed level |
| `ADJACENCY_N_PAIR` | 20 | Trust threshold for the 1-hop unbucketed level |

## Diagnostics

The [diagnostics export](diagnostics.md) reports the learned transitions' state at the top level (`transitions`: seeded, chain count). What neighbours do to each room's probability now shows in its `house_context` block.

## Out of scope

- Trajectories longer than 2 hops.
- `relationship_type` values other than `"adjacent"` (the schema supports them; nothing populates them yet).
