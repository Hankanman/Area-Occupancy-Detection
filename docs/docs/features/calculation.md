# Probability Calculation

This integration calculates the probability of an area being occupied from a learned prior and the current states of configured sensors, using a weighted logistic model in log-odds space.

## Core Concept

Instead of a simple binary "motion detected = occupied" logic, this integration calculates a probability score (0% to 100%) representing the confidence that the area is occupied.

## Calculation Steps

### 1. Collect Evidence

Each configured entity reports whether it currently provides evidence of occupancy. Entities that are decaying after recent activity are also treated as evidence.

The evidence collection process:

- Retrieves current state from Home Assistant
- Determines if state indicates activity (based on `active_states` or `active_range`)
- Considers decay: if entity was recently active, decay may still provide evidence
- Returns `True` (active), `False` (inactive), or `None` (unavailable)

When evidence transitions from active to inactive, decay starts automatically.

### 2. Determine Priors

The integration combines the area prior (learned from history) with a time-based prior to form a baseline probability using a weighted average in logit space.

The prior combination process:

1. Gets the global prior (learned from historical sensor data)
2. Gets time-based prior for current day-of-week and time-slot
3. Converts both to logit space: `logit(p) = log(p / (1-p))`
4. Combines using weighted average: `combined_logit = area_weight * area_logit + time_weight * time_logit`
5. Converts back to probability: `combined_prior = 1 / (1 + exp(-combined_logit))`
6. Applies prior factor (1.05) to slightly increase baseline
7. Caps the result just under the area's threshold (threshold − 0.01), so a prior alone, with no sensor active, never makes the area occupied
7. Clamps to valid range [MIN_PROBABILITY, MAX_PROBABILITY]

The default time weight is 0.2, meaning 20% of the prior comes from time-based patterns and 80% from the global area prior.

### 3. Combine Evidence in Logit Space

Rather than multiplying per-entity likelihood ratios with Bayes' theorem, the integration builds one running total in **logit (log-odds) space**, starting from the prior and adding one weighted term per entity:

```
z = logit(prior)
for each entity with weight > 0:
    evidence = 1.0 if active
             else entity.decay_factor if decaying
             else 0.0   # inactive contributes nothing, not negative evidence
    strength = entity.prob_given_true * entity.type.strength_multiplier
    z += entity.effective_weight * evidence * correlation * strength

probability = sigmoid(z) = 1 / (1 + exp(-z))
```

Where `correlation` is a learned 0.0-1.0 multiplier from the correlation-analysis pipeline (defaults to `1.0` until enough data exists), and `strength_multiplier` is a per-`InputType` constant (`3.0` for motion, `2.0` for most other types) that gives ground-truth-quality sensors a stronger say.

An **inactive** entity contributes exactly `0.0` — it drops out of the sum entirely rather than pushing the probability down. This is a deliberate difference from a classic Bayesian likelihood-ratio update, where an inactive sensor that's usually active when occupied would actively count *against* occupancy.

A **decaying** entity's evidence value is the decay factor itself (`1.0` fresh, fading toward `0.0`), so its whole contribution shrinks smoothly toward zero as decay progresses — see [Decay Interpolation](#decay-interpolation) below.

#### Motion and sleep: floor and hold

A motion or sleep sensor's `strength` depends on the prior, because a fixed strength can't lift a room that is rarely occupied. While the sensor is active, or still inside its motion timeout, it has a lower limit:

```
hold = (logit(threshold) - logit(prior)) * 2 ** 1            # above threshold for one half-life

strength = max(prob_given_true * strength_multiplier,
               logit(0.75) - logit(prior),                   # floor: at least 75% while active
               hold)
```

Once it decays (evidence between 0 and 1), its strength is the hold alone:

```
strength = hold
```

- **Floor:** while active, one such sensor at full weight reads at least 75%.
- **Motion timeout:** a PIR-style motion sensor ([how AOD tells](../technical/room-tracker.md)) keeps counting in full for the area's motion timeout (default 90 s) after it turns off. Only then does it start to decay. Sensors that hold "on" while someone is there, such as most mmWave sensors, start decaying at once, and quickly: their evidence halves every 60 s (or the area's half-life, if that is shorter). A presence sensor turning off is itself the room emptying, so its last reading shouldn't hold the room for the full half-life.
- **Hold:** once it decays, its strength is exactly the hold, and decay halves it every half-life, so the area stays at or above its threshold for **one half-life** of the area's purpose and then releases, whatever its prior. A 2.5%-prior bathroom with a 450 s half-life stays occupied for 450 s after decay starts, rather than the ~170 s the floor alone gave. A 42%-prior bedroom (threshold 50%) also releases after one half-life, where fading from motion's fixed 2.85 took 3.1 half-lives (about 48 minutes).

So a room releases at **motion timeout + one half-life** after the last PIR detection: a hallway with a 45 s half-life after about 2¼ minutes.

- **One device counts once:** a combined sensor often exposes two entities for the same detection, such as a PIR "motion" and an mmWave "occupancy" entity on one device. Motion and sleep entities that share a device count once, at the stronger of the two, so the room still releases after one half-life rather than two. Sensors on separate devices each add their own contribution.

Both limits apply at full *configured* weight: the sensor's information gain (how far its `prob_given_false` sits below `prob_given_true`), which otherwise also scales `effective_weight`, is divided back out, so a noisier motion sensor still holds for the full half-life. A lower configured weight still scales all of this down.

### 4. Final Probability

`z` is passed through the sigmoid function and clamped to `[MIN_PROBABILITY, MAX_PROBABILITY]`:

```
probability = clamp(sigmoid(z))
```

Because contributions are summed additively before a single sigmoid call, there's no separate "occupied" vs. "not occupied" running total to normalize between — the sigmoid's output is already a valid probability in `(0, 1)`.

## Dual-Model Approach: Presence + Environmental

The integration splits sensor evidence into two independent models before combining them:

### Presence Confidence

Filters to **presence-related sensor types** — motion, media, appliance, door, window, cover, power, and sleep — and calculates a probability using the sigmoid model. This represents the "hard evidence" of someone being in the area.

A media player is left out while it says nothing about anyone being there: on by itself in an area whose motion and presence sensors have seen no one, or paused for over 15 minutes ([more](room-tracker.md#media-players)).

The result is exposed as the **Presence Confidence** diagnostic sensor.

### Environmental Confidence

Filters to **environmental sensor types** (temperature, humidity, illuminance, CO2, etc.) and calculates a 0-1 confidence score. A value of **50% is neutral** (no environmental influence), values above 50% support occupancy, and values below 50% oppose it.

The result is exposed as the **Environmental Confidence** diagnostic sensor.

### Combined Probability (Occupancy Probability)

Environmental data is applied as an **additive update** to the presence estimate in **logit space**, damped to 20% of its own contribution:

```text
z_combined = logit(presence) + 0.2 × logit(environmental)
probability = sigmoid(z_combined)
```

Presence indicators set the level; environmental data nudges it. Because environmental contributions are non-negative by construction (a sensor is either inside its active range or contributes nothing), environmental confidence never falls below 50% in practice, so environmental data can only raise the probability or leave it unchanged.

An earlier version of this formula averaged the two channels (`0.8 × logit(presence) + 0.2 × logit(environmental)`). Averaging pulls the result toward whichever channel is less confident, and the environmental channel is structurally low-confidence, so adding a *supporting* environmental sensor could lower the probability — one active motion sensor gave 94.5%, and adding a CO2 sensor reading a normal 450 ppm dropped it to 90.8%. The additive form removes that.

## Output

The result of this calculation is shown by the **Occupancy Probability** sensor, which displays the calculated probability as a percentage (0% to 100%).

The **Occupancy Status** binary sensor compares this probability to the configured **Occupancy Threshold** to determine its `on` or `off` state. When the probability equals or exceeds the threshold, the status sensor turns `on`.

## Mathematical Foundation

The calculation combines a learned prior with sensor evidence in **logit (log-odds) space**: each entity adds one weighted, additive term to a running sum, and a single `sigmoid()` call converts that sum back to a probability at the end. This is not classic Bayes'-theorem likelihood-ratio multiplication — see [Probability Calculation Deep Dive](../technical/bayesian-calculation.md) for the full formula, derivation, and a worked example.

## Entity Weight Application

Each entity type has a configured weight (0.0-1.0, `effective_weight` after adjustment for learned information gain) that scales how much its evidence contributes to the running logit-space sum.

- Weight 1.0: Full contribution
- Weight 0.5: Half contribution
- Weight 0.0: No contribution (entity is excluded from calculation)

Default weights by entity type:

- Motion sensors: 1.00 (highest reliability, ground truth)
- Sleep: 0.90 (very high reliability)
- Wasp in Box: 0.80 (high reliability)
- Media players: 0.70 (high reliability)
- Wi-Fi client count: 0.35 (moderate reliability)
- Cover sensors: 0.50 (moderate reliability)
- Appliances: 0.40 (moderate reliability)
- Door sensors: 0.30 (lower reliability)
- Lock: 0.30 (lower reliability)
- Power sensors: 0.30 (lower reliability)
- Window sensors: 0.20 (low reliability)
- Environmental sensors: 0.10 (very low reliability) - includes temperature, humidity, illuminance, CO2, sound pressure, atmospheric pressure, air quality, VOC, PM2.5, and PM10 sensors

### Learned weights

From 2026.12.1, each area also learns how much each of its sensors is really worth, from its own history. The configured weights above are where it starts.

- **What it learns from.** Each sensor's weight is fitted against the same ground truth the accuracy figures use (motion, media and sleep). It learns only what the sensor adds to everything else: a door that always opens while motion is already on adds little, while a computer in a room the motion sensor can't see adds a lot.
- **Motion and sleep keep their configured weights**, because the ground truth is made from them. Media is part of the ground truth too but is still learned; the check below decides whether its learned weight helps.
- **Gradually.** A sensor's weight moves from its configured value towards the learned one as it gathers evidence: halfway after about a day of the sensor being active, most of the way after a couple of weeks.
- **Only where it helps.** Every hour, before learning from the new data, the area scores that data twice: once with the configured weights and once with the learned ones. The area uses its learned weights only while the last two weeks of these scores say they are right at least as often as the configured weights, with a calibration error at most 0.01 worse. A new install, or an area with less than a week of scores, uses the configured weights exactly. If the learned weights stop helping (a sensor moved, say), the area goes back to the configured weights by itself.
- **Not while the room tracker is in use.** A room whose [room tracker](../technical/room-tracker.md) decides its probability uses the configured weights. In simulated homes, learned weights on top of the tracker didn't help, and sometimes kept a room occupied for longer. The room goes on learning, and uses what it has learned if the tracker stops being used.
- **Never negative, never above 0.99.** A sensor can learn that it counts for nothing, but not that it counts against occupancy.

Changing a sensor's configured weight still counts: the learned weight is a shift from it, so the slider moves the result as before. Changing a sensor's active states makes it start learning again.

The Occupancy page's sensor list shows a learned weight next to the configured one while it applies. The [diagnostics export](../technical/diagnostics.md) has the full detail under `fusion`.

## Decay Interpolation

When [Probability Decay](../features/decay.md) is active, a decaying entity's evidence value is the decay factor itself (`1.0` fresh, fading toward `0.0`), so its whole logit-space contribution shrinks smoothly toward zero as decay progresses — not an interpolation of the likelihood toward a neutral value. For the mathematical formula, see [Probability Calculation Deep Dive](../technical/bayesian-calculation.md#decay-interpolation).

## Edge Case Handling

The calculation handles several edge cases to ensure robust operation:

- **Unavailable Entities**: Entities with unavailable states are skipped unless they're decaying
- **Zero Weight Entities**: Entities with zero weight are excluded from the calculation
- **No Entities**: If no entities are available, the calculation returns the prior probability
- **Numerical Stability**: The system uses various techniques to prevent numerical overflow and underflow

For detailed technical information about edge case handling, see [Probability Calculation Deep Dive](../technical/bayesian-calculation.md#numerical-stability-techniques).

## Example Calculation

Consider an area with:

- Prior: 0.3 (30% baseline occupancy)
- Motion sensor: Active, weight 1.0, `prob_given_true=0.95`, `strength_multiplier=3.0`
- Media player: Inactive (not decaying), weight 0.7, `prob_given_true=0.65`, `strength_multiplier=2.0`
- Door sensor: Active, weight 0.3, `prob_given_true=0.2`, `strength_multiplier=2.0`

Assume no learned correlations yet (multiplier `1.0` for all).

Step 1: Initialize from the prior

```
z = logit(0.3) = ln(0.3 / 0.7) ≈ -0.8473
```

Step 2: Motion sensor (active)

```
1.0 * 1.0 * 1.0 * (0.95 * 3.0) = 2.85
z ≈ 2.0027
```

Step 3: Media player (inactive, not decaying → evidence = 0)

```
0.7 * 0.0 * 1.0 * (0.65 * 2.0) = 0
z ≈ 2.0027 (unchanged) — the inactive sensor drops out entirely, it does not count against occupancy
```

Step 4: Door sensor (active)

```
0.3 * 1.0 * 1.0 * (0.2 * 2.0) = 0.12
z ≈ 2.1227
```

Step 5: Sigmoid

```
probability = sigmoid(2.1227) ≈ 0.8931 (89.3%)
```

The active, high-reliability motion sensor dominates (`+2.85` in logit space, vs. the door's `+0.12`), pulling the result from the 30% prior up to ~89%. The inactive media player contributes nothing to the result, rather than pulling it down.

## See Also

- [Complete Calculation Flow](../technical/calculation-flow.md) - End-to-end process explanation
- [Probability Calculation Deep Dive](../technical/bayesian-calculation.md) - Detailed mathematical explanation
- [Prior Learning](../features/prior-learning.md) - How priors are learned from history
- [Likelihood Learning](../features/likelihood.md) - How likelihoods are learned
- [Decay Feature](../features/decay.md) - Decay mechanism overview
- [Entity Evidence Collection](../technical/entity-evidence.md) - How evidence is determined
