# Target Location Observation Features

This document details the observation features designed for tracking target locations, as implemented in `chip/env/tasks/mdp/observations/target_features.py`.

## Overview

Target features provide the RL agent with the relative position and orientation of a goal. This goal can be a static point defined by the task (e.g., "Go to (X, Y)") or a dynamic object extracted from a reference motion (e.g., "Pick up the box at frame T").

All target features are computed in the **Robot's Local Heading Frame**, ensuring the policy learns behavior that is invariant to the robot's global position and yaw.

## Feature Types

### 1. `TargetLocationFeature` (Task-Based)
*   **Source:** Reads directly from `task.target_pos_w` and `task.target_quat_w` buffers.
*   **Use Case:** Navigation tasks, Reaching tasks where the goal is procedurally generated or fixed.
*   **Logic:**
    1.  Finds the active task instance.
    2.  Reads the world-frame target.
    3.  Transforms it to the robot's local frame.

### 2. `MotionTargetLocationFeature` (Motion-Based)
*   **Source:** Extracts the target from the **Reference Motion** library via `env.command`.
*   **Use Case:** Tracking specific keyframes in a motion (e.g., catching a ball at the exact moment the mocap actor did).
*   **Lookahead Logic:** Unlike waypoints which sample fixed intervals, this feature looks for a specific "event" or target frame in the future (defined by `lookahead_offset_range`).

### 3. `MotionObjectTargetLocationFeature` (Object-Specific)
*   **Source:** Same as above, but targets a specific object (e.g., "box") instead of the motion's root.
*   **Use Case:** Object manipulation where the object's position is dictated by the motion file.

### 4. `AggregateMotionObjectTargetLocationFeature`
*   **Source:** A list of potential objects.
*   **Use Case:** Multi-object scenes where only one object is active at a time (e.g., a scene with a chair, a table, and a box). It sums the features of the active object.

## Coordinate Transformation

The transformation logic is identical to Waypoints:
$$ P_{local} = R_{yaw}^{-1} (P_{target} - P_{robot}) $$

*   **Z-Axis Handling:** If `include_z` is False, the Z-component is zeroed out (projected to the ground).
*   **Clipping:** If `max_obs_distance` is set, targets further away are clamped to this radius to prevent extreme values from destabilizing the network.

## Configuration Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `include_z` | bool | False | Include height (z-axis) in position. |
| `include_orientation` | bool | False | Include rotation info. |
| `rotation_repr` | str | "tan_norm" | Rotation format (e.g., "quat", "yaw", "tan_norm"). |
| `include_time_phase` | bool | False | Adds a normalized 0-1 scalar indicating time-to-target. |
| `scale` | float | 1.0 | Scaling factor for position. |
| `max_obs_distance` | float | -1.0 | Clip targets beyond this distance (meters). -1 disables it. |
| `lookahead_offset_range` | tuple | (1, -1) | **(Motion-Only)** Frame range to sample target. |
| `object_name` | str | "object" | **(Object-Only)** Name of the object to track. |
| `object_names` | list | [] | **(Aggregate-Only)** List of objects to check. |

## Visualizers
*   **Task/Motion Targets:** Green Sphere
*   **Object Targets:** Orange Sphere

## Class Diagram

```mermaid
classDiagram
    class ObservationFeature {
        <<Base>>
    }
    class TargetLocationFeature {
        +compute_feature()
        -_get_task()
    }
    class MotionTargetLocationFeature {
        +lookahead_offset_range
    }
    class MotionObjectTargetLocationFeature {
        +object_name
    }
    class AggregateMotionObjectTargetLocationFeature {
        +object_names
    }

    ObservationFeature <|-- TargetLocationFeature
    TargetLocationFeature <|-- MotionTargetLocationFeature
    MotionTargetLocationFeature <|-- MotionObjectTargetLocationFeature
    MotionObjectTargetLocationFeature <|-- AggregateMotionObjectTargetLocationFeature
```
