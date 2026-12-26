# Sensor Correlation Analysis Chain

This document provides a comprehensive breakdown of the sensor analysis chain, from data collection through likelihood calculation. It details how numeric sensors use correlation analysis with Gaussian PDFs, while binary sensors use duration-based static probability calculation.

## Table of Contents

1. [Complete Flow Overview](#complete-flow-overview)
2. [Phase-by-Phase Breakdown](#phase-by-phase-breakdown)
3. [Key Operations Reference](#key-operations-reference)
4. [Unified Architecture](#unified-architecture)

## Complete Flow Overview

The analysis chain consists of four main phases:

1. **Data Collection** (Continuous) - Each tick adds to the hour in progress; completed hours go to long-term statistics
2. **Hourly Analysis Cycle** (Scheduled) - Periodic analysis runs every hour
3. **Sensor Analysis** (Within Analysis Cycle) - Analyses sensors using appropriate method:
   - **Numeric Sensors**: Correlation analysis with Gaussian PDFs
   - **Binary Sensors**: Duration-based static probability calculation
4. **Likelihood Calculation** (Runtime) - Retrieves likelihoods using appropriate method based on sensor type

```mermaid
flowchart TD
    Start([Hourly Timer Fires]) --> SensorHealth[Sensor Health Check]
    SensorHealth --> Prior[Priors for Areas and Zones]
    Prior --> CorrAnalysis[Likelihoods]
    CorrAnalysis --> Transitions[Transition Seeding, Once]
    Transitions --> Shadow[Accuracy Metrics]
    Shadow --> Activities[Activity Learning]
    Activities --> Pipeline[Pipeline Health Check]
    Pipeline --> Refresh[Refresh Coordinator]
    Refresh --> Save[Save the Learned State]
    Save --> End([Complete])

    CorrAnalysis --> SensorDetail[For Each Sensor]
    SensorDetail --> CheckType{Is Binary?}

    CheckType -- Yes --> BinaryAnalysis[Binary Likelihood Analysis]
    CheckType -- No --> NumericAnalysis[Numeric Correlation Analysis]

    BinaryAnalysis --> SumBinary[Sum 30 Days of Active Seconds]
    SumBinary --> CalcProbs[Calculate Static Probabilities]
    CalcProbs --> UpdateBinary[Update Entity with Static Probs]

    NumericAnalysis --> SumNumeric[Sum 30 Days of Counts, Sums and Squares]
    SumNumeric --> CalcCorr[Calculate Pearson Correlation]
    CalcCorr --> CalcStats[Calculate Mean/Std]
    CalcStats --> UpdateNumeric[Update Entity with Gaussian Params]

    UpdateBinary --> Runtime[Runtime Likelihood Calculation]
    UpdateNumeric --> Runtime
    Runtime --> GetState[Get Current Sensor State]
    GetState --> CheckType2{Is Binary?}
    CheckType2 -- Yes --> UseStatic[Use Static Probabilities]
    CheckType2 -- No --> CalcGaussian[Calculate Gaussian Densities]
    UseStatic --> Prob[Use in Probability Calculation]
    CalcGaussian --> Prob
```

## Phase-by-Phase Breakdown

### Phase 1: Data Collection (Continuous)

On every coordinator tick, `learning/sensor_statistics.py` credits the time since
the last one to the hour in progress, split by whether the area was occupied:

- **Binary sensors**: seconds active while occupied, seconds active while
  empty, and seconds reporting at all.
- **Numeric sensors**: the count, sum and sum of squares of the samples (one
  per value change), while occupied and while empty.

Occupied is the area's live ground-truth label (motion, media and sleep), time
away included. Each completed hour is written to long-term statistics. A
sensor seen for the first time is seeded from the recorder's history. See
[Where learning is kept](learning-storage.md).

---

### Phase 2: Hourly Analysis Cycle (Scheduled)

`run_full_analysis()` in `learning/analysis.py` runs every hour, and when the
`run_analysis` service is called:

| Step | What it does |
| --- | --- |
| 1. `sensor_health_check` | Per-sensor anomalies, raised as repair issues |
| 2. `recalculate_priors` | [Global](global-prior-flow.md) and [time](time-prior-flow.md) priors for every area and zone |
| 3. `learn_likelihoods` | Every learnable sensor's likelihoods (Phase 3) |
| 4. `seed_transitions` | Once: [area transitions](transition-learning.md) from the recorder's history |
| 5. `shadow_metrics` | Accuracy against the ground truth, and learned fusion weights |
| 6. `learn_activities` | Fits the detected-activity model |
| 7. `pipeline_health_check` | Per-area anomalies, raised as repair issues |
| 8. `refresh_coordinator` | Recalculates every area's probability |
| 9. `save_learned_state` | Saves the results to the learned-state Store |

A step that fails is logged and the rest still run. The analysis is then tried
again after 15 minutes instead of an hour.

---

### Phase 3: Likelihoods (Step 3)

Every sensor that can be learned is analysed over the last 30 days, or since
its history begins if that is later. Motion and sleep sensors are left out, as
they decide what counts as occupied.

#### Binary Sensors

`binary_likelihood()` in `learning/likelihood_statistics.py`:

- `prob_given_true = seconds active while occupied / occupied seconds`
- `prob_given_false = seconds active while empty / empty seconds`

Both are clamped between 0.05 and 0.95.

#### Numeric Sensors

`numeric_likelihood()` in the same file works out, from the sums, each
class's mean and standard deviation and the Pearson correlation of the value
with occupancy. It needs at least 50 samples (`MIN_CORRELATION_SAMPLES`).

#### Results

The entity gets its probabilities or Gaussian parameters at once, and the
learned-state Store keeps them for the next start. If a sensor couldn't be
learned, `analysis_error` says why and it uses its type's defaults.

---

### Phase 4: Likelihood Calculation (Runtime)

This phase occurs at runtime whenever the probability calculation needs likelihood values.

#### Step 4.1: Get Likelihoods

**What Happens**:

1. **Check Sensor Type**:

   - **Binary Sensors** (media, appliances, doors, windows):

     - If analysis has been run: Returns stored `prob_given_true` and `prob_given_false`.
     - If not analyzed: Returns `EntityType` default probabilities.

   - **Numeric Sensors**:
     - Gets current sensor state value.
     - If state is unavailable: Uses representative value (average of occupied/unoccupied means).
     - Calculates Gaussian densities using learned parameters.

2. **Calculate Probabilities**:

   - **Binary Sensors**: Returns static probabilities directly.
   - **Numeric Sensors**: Calculates $P(value | Occupied)$ and $P(value | Unoccupied)$ using Gaussian PDF.

3. **Return Probabilities**:
   - Returns the two probabilities, which set the sensor's strength and information gain.

## Key Operations Reference

This section provides a quick reference to the key operations in the analysis chain.

### Data Collection Operations

- **Hourly totals**: Adds each tick to the hour in progress and writes completed hours to long-term statistics

### Analysis Operations

- **Full Analysis Orchestration**: Orchestrates the complete analysis chain for all areas
- **Correlation Analysis**: Main correlation analysis entry point for all sensors
- **Entity Identification**: Identifies entities eligible for correlation analysis
- **Binary Likelihood Calculation**: Calculates duration-based probabilities for binary sensors
- **Numeric Correlation Calculation**: Calculates Pearson correlation and Gaussian parameters for numeric sensors

### Runtime Operations

- **Likelihood Retrieval**: Retrieves likelihood values for the probability calculation at runtime based on current sensor state

## Unified Architecture

The analysis chain follows a unified architecture that separates concerns by sensor type while maintaining a consistent data flow:

### Data Flow Architecture

1. **Continuous Data Collection**: Raw sensor data is counted live into hourly totals in long-term statistics
2. **Scheduled Analysis**: Hourly analysis cycle processes collected data through multiple stages
3. **Type-Specific Analysis**: Sensors are routed to appropriate analysis methods based on their type
4. **Runtime Calculation**: Learned parameters are used for real-time likelihood calculation

### Analysis Method Architecture

The system uses a **dual-path architecture** for sensor analysis:

- **Binary Path**: Duration-based static probability calculation
  - Suitable for: media, appliances, doors, windows
  - Output: Static `prob_given_true` and `prob_given_false` values

- **Numeric Path**: Correlation analysis with Gaussian PDFs
  - Suitable for: temperature, humidity, illuminance, CO2, sound pressure, etc.
  - Output: Gaussian parameters (mean, std_dev) for occupied/unoccupied states

### Component Architecture

The architecture consists of four main layers:

1. **Statistics Layer**: Counts the hourly totals, and writes and reads long-term statistics
2. **Analysis Layer**: Orchestrates analysis cycles and prior calculations
3. **Entity Layer**: Manages entity state and runtime likelihood calculation
4. **Coordinator Layer**: Coordinates all components and schedules analysis

### Architecture Overview

The system uses different analysis methods optimized for each sensor type:

### Key Design Decisions

1. **Numeric Sensors**: Use correlation analysis with Gaussian PDFs for dynamic, continuous likelihood calculation.
2. **Binary Sensors**: Use duration-based analysis for simple, reliable static probabilities.
3. **Motion Sensors**: Use configured static probabilities (not analyzed).

### Benefits

- **Appropriate Methods**: Each sensor type uses the analysis method best suited to its data characteristics.
- **Dynamic Likelihoods (Numeric)**: Continuous values benefit from Gaussian PDF calculation.
- **Simple Reliability (Binary)**: Binary states benefit from straightforward duration-based probabilities.
- **Maintainability**: Clear separation of concerns between analysis methods.
- **Flexibility**: Easy to add new sensor types or analysis methods in the future.
