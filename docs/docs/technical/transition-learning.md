# Transition Learning

Technical reference for the adjacent-areas feature (discussion [#431](https://github.com/Hankanman/Area-Occupancy-Detection/discussions/431), PR [#454](https://github.com/Hankanman/Area-Occupancy-Detection/pull/454)). Covers how transitions between adjacent areas are detected and stored. For the user-facing behaviour, see [Adjacent Areas](../features/adjacent-areas.md).

## Storage

The counts are a nested mapping, saved in the
`area_occupancy.transition_shadow.<entry>` Store (see
[Where learning is kept](learning-storage.md)):

```
"from_area|mid_area" -> hour_of_week -> to_area -> count
```

- **`from_area` is the oldest hop, `to_area` is where the move ended.** For a chain `W → X → Y` the key is `W|X`: "given we came from `W` via `X`, how often did we end up in `Y`?"
- **An empty `mid_area` is a 1-hop chain.** A direct `X → Y` transition is kept under `X|`.
- **`count` is a float**, because it decays with time (see below).

Only chains where every link is a currently-configured adjacent pair are recorded — transitions through rooms that aren't configured as adjacent in this household are never counted, keeping the counts sparse and relevant to this installation's actual layout.

## Detection

Transitions are counted as they happen, on every coordinator tick. The coordinator labels each area's ground truth and passes the labels to `TransitionShadow.observe` (`learning/transitions.py`), together with the areas' configured neighbours (`AreaTransitions.adjacency_index()`). An area's label going on is a start, and going off an end:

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

## Not read by the probability

The counts don't change any room's probability or decay. Until 2026.12.1 an adjacency boost and a decay modifier read them, both with hand-picked gains; [house context](../features/adjacent-areas.md) (#690) replaced them, learning from each room's own history how much a recently occupied neighbour shifts its prior. The counts are still learned and kept.

All constants live in `const.py` and are not currently exposed in the UI — see the [Adjacent Areas FAQ](../features/adjacent-areas.md#faq).

| Constant | Value | Meaning |
|---|---|---|
| `ADJACENCY_TRANSITION_WINDOW_S` | 60 | Max gap between one area ending and the next starting to count as a transition |
| `ADJACENCY_TRAJECTORY_WINDOW_S` | 300 | Longest gap between the two ends of a 2-hop transition |
| `ADJACENCY_RECENCY_HALF_LIFE_DAYS` | 30 | Half-life for exponential decay of transition counts |

## Diagnostics

The [diagnostics export](diagnostics.md) reports the learned transitions' state at the top level (`transitions`: seeded, chain count). What neighbours do to each room's probability now shows in its `house_context` block.

## Out of scope

- Trajectories longer than 2 hops.
- `relationship_type` values other than `"adjacent"` (nothing sets any other yet).
