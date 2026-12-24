# Complete Calculation Flow

This document provides a comprehensive end-to-end explanation of how area occupancy probability is calculated, from initial setup through real-time updates.

## Overview

The area occupancy calculation process operates in two main phases:

1. **Initialization & Learning Phase**: Sets up the system, loads historical data, and learns prior probabilities and likelihoods from sensor history
2. **Real-Time Calculation Phase**: Continuously monitors sensor states and calculates current occupancy probability with a weighted logistic model in log-odds space

## Phase 1: Initialization & Learning

### Coordinator Setup

The process begins when Home Assistant loads the integration. The system initializes all areas and their components.

Key steps:

1. Load areas from configuration
2. Validate at least one area exists
3. Initialize each area's components
4. Restore what was learned from the Stores
5. Track entity state changes
6. Start periodic timers (decay, save, analysis)

### Area Initialization

Each area is initialized with its configuration and components.

Components created:

- **Config**: Area-specific configuration (sensors, thresholds, weights)
- **EntityManager**: Manages all sensor entities for the area
- **Prior**: Handles prior probability calculations and caching
- **Purpose**: Manages area purpose and decay settings

### Restoring What Was Learned

AOD's Stores hold the results of the last analysis, so an area carries on
after a restart as it was:

- Global priors for each area
- Time-based priors (day of week × time slot)
- Entity likelihoods (`P(Active|Occupied)` and `P(Active|Not Occupied)`)
- Each entity's decay and evidence

The history they are computed from is in Home Assistant's long-term
statistics. See [Where learning is kept](learning-storage.md).

### Prior Analysis

The system learns baseline occupancy probabilities from historical sensor data. This includes calculating both global priors (overall occupancy rate) and time-based priors (occupancy probability for each day-of-week and time-slot combination).

See [Prior Learning](../features/prior-learning.md) for detailed explanation of how priors are calculated and used.

### Likelihood Analysis

The system learns how reliable each sensor is as evidence of occupancy by analyzing sensor activity relative to occupied intervals determined from motion sensors.

See [Likelihood Calculation](likelihood-calculation.md) for detailed explanation of how likelihoods are learned for different sensor types.

## Phase 2: Real-Time Calculation

### Entity State Change Detection

When any monitored sensor changes state, the system detects the change and triggers recalculation.

Flow:

1. Home Assistant fires state change event
2. System receives the state change event
3. Finds which area(s) contain the changed entity
4. Checks if entity has new evidence
5. If evidence changed, triggers probability recalculation

### Evidence Collection

Each entity determines its current evidence state (active/inactive/unavailable) by checking its current state against configured active criteria. Entities that are decaying from recent activity may still provide evidence.

See [Entity Evidence Collection](entity-evidence.md) for detailed explanation of how evidence is collected and integrated with decay.

### Decay Calculation

When evidence transitions from active to inactive, decay gradually reduces its influence.

Process:

1. Decay starts when evidence transitions from active to inactive
2. Decay factor calculated using exponential decay: `0.5^(age/half_life)`
3. Decay stops when:
   - Evidence becomes active again
   - Decay factor drops below 5% (practical zero)

See [Decay Feature](../features/decay.md) for user-facing documentation.

### Prior Combination

The system combines the global prior with the time-based prior for the current time slot.

Process:

1. Gets the global prior (learned from history)
2. Gets time-based prior for current day-of-week and time-slot
3. Combines using weighted average in logit space
4. Applies prior factor (1.05) to slightly increase baseline probability
5. Clamps to valid range [MIN_PROBABILITY, MAX_PROBABILITY]

The combination uses logit space for better interpolation:

- Converts probabilities to logits: `logit(p) = log(p / (1-p))`
- Weighted combination: `combined_logit = area_weight * area_logit + time_weight * time_logit`
- Converts back: `combined_prior = 1 / (1 + exp(-combined_logit))`

### Sigmoid/Logit Probability Calculation

The core calculation combines all entity evidence with the prior in **logit (log-odds) space** via `sigmoid_probability()` — not classic Bayes'-theorem likelihood-ratio inference.

Process:

1. **Entity Filtering**: Skips entities with zero weight
2. **Prior Clamping**: Ensures prior is in valid range, then converted to a logit-space bias (`z = logit(prior)`)
3. **Entity Processing**: For each remaining entity:
   - Determines evidence: `1.0` if active, `entity.decay_factor` if decaying, `0.0` if inactive (inactive entities contribute nothing — they don't count against occupancy)
   - Looks up learned correlation strength (defaults to `1.0`)
   - Computes a strength factor: `prob_given_true × strength_multiplier` (a per-type constant, `3.0` for motion)
   - Adds `effective_weight × evidence × correlation × strength` to the running sum `z`
4. **Sigmoid**: `probability = clamp(sigmoid(z))` — one pass, no separate normalization step

See [Probability Calculation Deep Dive](bayesian-calculation.md) for the full formula, derivation, and a worked example.

### Final Probability Output

The calculated probability is exposed through Home Assistant sensors.

Outputs:

- **Occupancy Probability Sensor**: Shows the calculated probability (0.0-1.0)
- **Occupancy Status Binary Sensor**: `on` if probability >= threshold, `off` otherwise
- **Prior Probability Sensor**: Shows the learned prior, before house context or the away prior
- **Evidence Sensor**: Shows which entities are providing evidence
- **Decay Sensor**: Shows decay status

## Complete Flow Diagram

See [Data Flow Diagrams](data-flow.md) for visual representations of these processes.

## Key Concepts

### Logit-Space Calculation

Probability contributions are combined additively in logit (log-odds) space for numerical stability and to avoid renormalization — one `sigmoid()` call converts the accumulated sum back to a probability at the end.

### Decay Interpolation

When an entity is decaying, its evidence value is the decay factor itself (`1.0` fresh, fading toward `0.0`), so its whole logit-space contribution shrinks smoothly toward zero as decay progresses. This gradually reduces the influence of stale evidence.

### Entity Weights

Each entity type has a configured weight (0.0-1.0) that determines how much its evidence contributes to the final probability. Higher weights mean stronger influence.

### Prior Factor

The prior is multiplied by 1.05 before use, slightly increasing the baseline probability. This helps prevent the system from being too conservative.

## See Also

- [Prior Calculation Deep Dive](../features/prior-learning.md) - Detailed prior learning process
- [Likelihood Calculation Deep Dive](likelihood-calculation.md) - Detailed likelihood learning process
- [Entity Evidence Collection](entity-evidence.md) - How evidence is determined
- [Probability Calculation Deep Dive](bayesian-calculation.md) - Mathematical details
- [Data Flow Diagrams](data-flow.md) - Visual flow diagrams
- [Calculation Feature](../features/calculation.md) - User-facing documentation
- [Prior Learning Feature](../features/prior-learning.md) - Prior learning overview
- [Decay Feature](../features/decay.md) - Decay mechanism overview
