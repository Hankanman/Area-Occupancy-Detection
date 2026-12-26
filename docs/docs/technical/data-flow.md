# Data Flow Diagrams

This document provides visual flow diagrams showing how data moves through the area occupancy calculation system.

## Initialization Flow

The initialization sequence diagram shows how the system sets up when Home Assistant starts:

```mermaid
sequenceDiagram
    participant HA as Home Assistant
    participant Coord as Coordinator
    participant Area as Area
    participant Store as Stores
    participant Prior as Prior
    participant Entities as EntityManager
    participant Analysis as Analysis

    HA->>Coord: async_config_entry_first_refresh()
    Coord->>Coord: setup()
    Coord->>Area: Load areas from config
    Area->>Area: Initialize components
    Coord->>Store: Load every Store
    Store->>Prior: Restore priors and weekly slots
    Store->>Entities: Restore likelihoods, decay and evidence
    Prior-->>Coord: Priors restored
    Entities-->>Coord: Entities restored
    Coord->>Coord: source_entities.async_track()
    Coord->>Coord: Start timers (decay, save, analysis)
    Coord-->>HA: Setup complete
```

## Learning Phase Flow

The learning phase flowchart shows how priors and likelihoods are learned from historical data:

```mermaid
flowchart TD
    Start([Analysis Timer Fires]) --> Prepare[Seed New Areas from the Recorder]
    Prepare --> ReadPrior[Read 60 Days of Hourly Totals]
    ReadPrior --> CalcGlobal[Calculate Global Prior]
    CalcGlobal --> CalcTime[Calculate Time Prior per Slot]
    CalcTime --> SetMemory[Set in Prior Object]

    SetMemory --> SeedSensors[Seed New Sensors from the Recorder]
    SeedSensors --> ReadSensors[Read 30 Days of Sensor Totals]
    ReadSensors --> ForEach[For Each Entity]
    ForEach --> CalcLikelihood[Calculate Likelihoods]
    CalcLikelihood --> UpdateEntity[Update the Entity]
    UpdateEntity --> MoreEntities{More Entities?}
    MoreEntities -->|Yes| ForEach
    MoreEntities -->|No| Refresh[Refresh Coordinator]
    Refresh --> Save[Save the Learned State]
    Save --> End([Analysis Complete])
```

## Real-Time Update Flow

The real-time update sequence diagram shows what happens when a sensor state changes:

```mermaid
sequenceDiagram
    participant Sensor as Sensor Entity
    participant HA as Home Assistant
    participant Coord as Coordinator
    participant Entity as Entity Object
    participant Area as Area
    participant Prior as Prior
    participant Calc as Sigmoid Calc
    participant Output as Output Sensors

    Sensor->>HA: State Change Event
    HA->>Coord: State Change Callback
    Coord->>Entity: has_new_evidence()
    Entity->>HA: Get Current State
    HA-->>Entity: State Value
    Entity->>Entity: Determine Evidence
    Entity->>Entity: Check Decay Transition

    alt Evidence Changed
        Entity->>Entity: Update Decay State
        Entity-->>Coord: Transition Detected
        Coord->>Coord: async_refresh()
        Coord->>Area: probability()
        Area->>Prior: value (get combined prior)
        Prior->>Prior: Get Global Prior
        Prior->>Prior: Get Time Prior
        Prior->>Prior: combine_priors()
        Prior-->>Area: Combined Prior
        Area->>Calc: presence_probability() / environmental_confidence()
        Calc->>Entity: Get Evidence & Likelihoods
        Entity-->>Calc: Evidence Data
        Calc->>Calc: Combine in Logit Space (sigmoid_probability)
        Calc-->>Area: Final Probability
        Area->>Output: Update Probability Sensor
        Area->>Output: Update Status Binary
        Area->>Output: Update Other Sensors
    end
```

## Entity State Change to Probability Update Flow

This flowchart shows the detailed flow from entity state change to final probability:

```mermaid
flowchart TD
    Start([Entity State Changes]) --> GetState[Get State from HA]
    GetState --> CheckAvailable{State Available?}
    CheckAvailable -->|No| Skip[Skip Entity]
    CheckAvailable -->|Yes| CheckActive{State Active?}

    CheckActive -->|Yes| EvidenceTrue[Evidence = True]
    CheckActive -->|No| EvidenceFalse[Evidence = False]

    EvidenceTrue --> CheckPrevious{Previous Evidence?}
    EvidenceFalse --> CheckPrevious

    CheckPrevious -->|Was False| Transition[Transition Detected]
    CheckPrevious -->|Was True| NoTransition[No Transition]
    CheckPrevious -->|Was None| NoTransition

    Transition --> CheckDirection{Which Direction?}
    CheckDirection -->|False→True| StopDecay[Stop Decay]
    CheckDirection -->|True→False| StartDecay[Start Decay]

    StopDecay --> UpdatePrevious[Update Previous Evidence]
    StartDecay --> UpdatePrevious
    NoTransition --> UpdatePrevious

    UpdatePrevious --> GetPrior[Get Combined Prior]
    GetPrior --> GetGlobal[Get Global Prior]
    GetPrior --> GetTime[Get Time Prior]
    GetGlobal --> Combine[Combine in Logit Space]
    GetTime --> Combine

    Combine --> InitLog[Initialize Log Probabilities]
    InitLog --> FilterEntities[Filter Entities]
    FilterEntities --> ForEach[For Each Entity]

    ForEach --> GetEvidence[Get Effective Evidence]
    GetEvidence --> CheckDecay{Is Decaying?}
    CheckDecay -->|Yes| Interpolate[Interpolate Likelihoods]
    CheckDecay -->|No| UseLearned[Use Learned Likelihoods]

    Interpolate --> Weight[Apply Entity Weight]
    UseLearned --> Weight
    Weight --> Accumulate[Accumulate Log Contributions]
    Accumulate --> More{More Entities?}
    More -->|Yes| ForEach
    More -->|No| Normalize[Normalize to Probability]

    Normalize --> Clamp[Clamp to Valid Range]
    Clamp --> UpdateOutput[Update Output Sensors]
    UpdateOutput --> End([Complete])

    Skip --> End
```

## Component Interaction Diagram

This graph shows how the main components interact:

```mermaid
graph TB
    subgraph "Home Assistant"
        HA[Home Assistant Core]
        States[State Registry]
        Recorder[Recorder History]
        LTS[(Long-Term Statistics)]
    end

    subgraph "Area Occupancy Integration"
        Coord[AreaOccupancyCoordinator]

        subgraph "Area Components"
            Area[Area]
            Config[AreaConfig]
            Prior[Prior]
            Entities[EntityManager]
            Purpose[Purpose]
        end

        subgraph "Analysis"
            PriorAnalysis[Prior Analysis]
            LikelihoodAnalysis[Likelihood Analysis]
        end

        subgraph "Learning"
            Hourly[Hourly Totals]
            Stores[(Stores)]
        end

        subgraph "Calculation"
            Utils[Sigmoid/Logit Utils]
            Decay[Decay Model]
        end

        subgraph "Output"
            Sensors[HA Sensors]
            Binary[Binary Sensors]
        end
    end

    HA -->|State Changes| Coord
    States -->|Get State| Entities
    Recorder -->|Seeds| Hourly
    Hourly <-->|Completed Hours| LTS

    Coord -->|Manages| Area
    Area -->|Contains| Config
    Area -->|Contains| Prior
    Area -->|Contains| Entities
    Area -->|Contains| Purpose

    Coord -->|Orchestrates| PriorAnalysis
    Coord -->|Orchestrates| LikelihoodAnalysis
    Coord -->|Counts Each Tick| Hourly
    PriorAnalysis -->|Reads| Hourly
    LikelihoodAnalysis -->|Reads| Hourly
    PriorAnalysis -->|Updates| Prior
    LikelihoodAnalysis -->|Updates| Entities
    Stores <-->|Saved and Restored| Prior
    Stores <-->|Saved and Restored| Entities
    Entities -->|Manages| Decay

    Area -->|Calls| Utils
    Utils -->|Uses| Prior
    Utils -->|Uses| Entities
    Entities -->|Uses| Decay

    Coord -->|Updates| Sensors
    Area -->|Provides Data| Binary
```

## Learned Data Flow

This diagram shows where what is learned is kept. See
[Where learning is kept](learning-storage.md).

```mermaid
flowchart LR
    Tick[Every Tick] -->|Adds to| Hour[Hour in Progress]
    Recorder[Recorder History] -->|Seeds, Once| LTS
    Hour -->|When Complete| LTS[(Long-Term Statistics)]
    Hour <-->|Every 10 Minutes| Stores[(Stores)]
    LTS -->|Hourly Analysis| Results[Priors and Likelihoods]
    Results -->|Used by| Area[Area]
    Results -->|Saved| Stores
    Stores -->|Restored at Startup| Results
```

## Decay Flow

This flowchart shows how decay is managed:

```mermaid
flowchart TD
    Start([Entity State Check]) --> GetEvidence[Get Current Evidence]
    GetEvidence --> Compare{Compare with Previous}
    Compare -->|Same| NoChange[No Change]
    Compare -->|Different| Transition[Transition Detected]

    NoChange --> End([Continue])

    Transition --> CheckDirection{Which Direction?}
    CheckDirection -->|False → True| Active[Evidence Active]
    CheckDirection -->|True → False| Inactive[Evidence Inactive]

    Active --> StopDecay[Stop Decay if Active]
    StopDecay --> UpdatePrev[Update Previous Evidence]
    UpdatePrev --> End

    Inactive --> StartDecay[Start Decay]
    StartDecay --> SetStart[Set Decay Start Time]
    SetStart --> UpdatePrev

    UpdatePrev --> CalcDecay[Calculate Decay Factor]
    CalcDecay --> Formula[decay_factor = 0.5^age/half_life]
    Formula --> CheckExpired{Decay < 5%?}
    CheckExpired -->|Yes| Expire[Stop Decay]
    CheckExpired -->|No| ContinueDecay[Continue Decay]

    Expire --> End
    ContinueDecay --> UseDecay[Use Decay in Calculation]
    UseDecay --> Interpolate[Interpolate Likelihoods]
    Interpolate --> End
```

## See Also

- [Complete Calculation Flow](calculation-flow.md) - Detailed text explanation
- [Prior Calculation Deep Dive](../features/prior-learning.md) - Prior learning details
- [Global Prior Flow](global-prior-flow.md) - Complete global prior calculation flow
- [Time Prior Flow](time-prior-flow.md) - Complete time prior feature documentation
- [Likelihood Calculation Deep Dive](likelihood-calculation.md) - Likelihood learning details
- [Probability Calculation Deep Dive](bayesian-calculation.md) - Calculation details
- [Entity Evidence Collection](entity-evidence.md) - Evidence collection details
