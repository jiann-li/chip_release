# Stride-Based Observation Features

This document details the "Stride" family of observation features implemented in `chip/env/tasks/mdp/observations/stride_features.py`.

## Overview

Stride features provide **temporally consistent** observations by implementing a **Sample-and-Hold (Zero-Order Hold)** mechanism. Instead of updating at every simulation step ($t$), these features "stride" through time—sampling the source data only every $K$ steps (the `stride`) and holding that value constant until the next update interval.

### Conceptual Nature
While named "Stride" for brevity, these features are best understood as **Low-Frequency Sensors** or **Slow-Update Commands**.

*   **Sample-and-Hold:** At $t=0$, the state is sampled and stored. For all steps $t \in [1, K-1]$, the feature returns that stored value regardless of how the environment has changed.
*   **Variable Delay (Temporal Quantization):** This creates a "sawtooth" delay pattern. Immediately after an update, the information is fresh (0-step delay). Just before the next update, the information is "stale" (up to $K-1$ steps of delay).

### Why use Stride Features?
1.  **Temporal Stability:** In high-frequency control (e.g., 50Hz or 100Hz), target signals that jitter every frame can confuse the policy or cause chattering. Holding the target constant for 100-200ms allows the agent to commit to a short-term plan.
2.  **Hierarchical Control:** These are often used in Hierarchical RL (HRL) where a "High-Level" planner runs at a slower frequency (e.g., 5Hz) and sends commands to a "Low-Level" controller running at high frequency (e.g., 50Hz). The stride feature mimics this "sample-and-hold" command structure.
3.  **Simulating Latency:** It can be used to simulate the update rate of real-world perception systems (like a 10Hz camera feed or a 5Hz object detector) within a 100Hz simulation.

### The Mechanism

Internal logic for all stride features:
```mermaid
graph TD
    A[Sim Step t] --> B{Step % Stride == 0?}
    B -- Yes --> C[Compute New Feature]
    C --> D[Update Cache]
    D --> E[Return Cached Value]
    B -- No --> E
```

## Feature Types

### 1. `StrideFutureFeature` (Robot Motion)
*   **What:** The robot's own future trajectory (from the reference motion).
*   **Equivalent to:** Standard `future` observation but strided.
*   **Content:** Reference position/rotation for the robot's root + reference joint positions/velocities.
*   **Use Case:** Tracking tasks where the reference motion shouldn't shift "mid-step".

### 2. `StrideObjectFutureFeature` (Object Motion)
*   **What:** The future trajectory of an object (e.g., a box being carried) from the reference motion.
*   **Equivalent to:** `object_future`.
*   **Use Case:** Object manipulation tracking.

### 3. `StridePropFeature` (Proprioception)
*   **What:** The robot's own body state (joint positions, velocities).
*   **Use Case:** Simulating a low-bandwidth sensor or a delayed perception update.

### 4. `StrideObjectStateFeature` (Object State)
*   **What:** The current *actual* state of an object in the scene (relative to the robot).
*   **Use Case:** Interaction tasks where the perception system (e.g., vision) might run slower than the motor controller.

## Configuration

All stride features share a common configuration pattern.

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `stride` | int | 10 | The update interval. Feature updates every `stride` steps. |
| `future_frame_offsets` | list[int] | `[0]` | **(Future Features Only)** List of time steps to look ahead (e.g. `[0, 5, 10]`). |
| `privileged` | bool | `False` | **(Future Features Only)** If True, includes extra info like velocities. |
| `object_name` | str | `"cube"` | **(Object Features Only)** Name of the object to track. |

## Aggregation

Classes prefixed with `Aggregate...` (e.g., `AggregateStrideObjectFutureFeature`) work exactly like their singular counterparts but operate on a **list of potential objects**.
*   They sum the feature vectors of all listed objects.
*   Typically used in multi-object environments where only one object is active at a time (controlled by `validity_mask`).

## Class Diagram

```mermaid
classDiagram
    class ObservationFeature {
        <<Base>>
    }
    class StrideFutureFeature {
        +stride: int
        +_compute_feature()
    }
    class StrideObjectFutureFeature {
        +object_name: str
        +stride: int
    }
    class StridePropFeature {
        +stride: int
    }
    class StrideObjectStateFeature {
        +object_name: str
        +stride: int
    }

    ObservationFeature <|-- StrideFutureFeature
    ObservationFeature <|-- StrideObjectFutureFeature
    ObservationFeature <|-- StridePropFeature
    ObservationFeature <|-- StrideObjectStateFeature
```
