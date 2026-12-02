# Waypoint-Based Observation Features

This document details the design and implementation of waypoint-based observation features found in `chip/env/tasks/mdp/observations/waypoint_features.py`.

## Overview

Waypoint features allow the RL agent to "preview" the future trajectory of a reference motion. Instead of just knowing where it should be *now*, the agent receives a sequence of target positions (waypoints) sampled at fixed time intervals into the future. This enables the agent to anticipate turns, velocity changes, or object movements.

These features are critical for tracking tasks where the agent must reproduce a recorded motion or interact with moving objects.

## Core Concepts

### 1. The Timeline
The system samples the reference motion at `t_now + i * dt`, where `i` is the waypoint index and `dt` is the `waypoint_time_interval`.

```mermaid
timeline
    title Waypoint Sampling
    Current Step : Robot State (Anchor)
    + 0.2s : Waypoint 1
    + 0.4s : Waypoint 2
    + 0.6s : Waypoint 3
    + 0.8s : Waypoint 4
    + 1.0s : Waypoint 5
```

### 2. Coordinate Transformations
Raw data from the motion library is in the **World Frame**. However, the policy needs observations that are invariant to the robot's absolute position and heading. Therefore, all waypoints are transformed into the **Local Heading Frame**.

**Transformation Steps:**
1.  **World Frame ($W$):** The absolute coordinate system of the simulation.
2.  **Anchor ($A$):** The robot's current root position.
3.  **Heading Frame ($H$):** A frame centered at the Anchor, but rotated to align with the robot's current Yaw (facing direction).

**The Calculation:**
$$ P_{local} = R_{yaw}^{-1} (P_{target} - P_{robot}) $$

Where:
*   $P_{target}$ is the future waypoint position in World Frame.
*   $P_{robot}$ is the current robot position in World Frame.
*   $R_{yaw}$ is the rotation matrix corresponding to the robot's current heading.

#### Visual Illustration (Top-Down View)

```text
      (World North)
            ^
            |
            |      WP2 (Future)
            |     /
            |    /
            |   WP1 (Near Future)
            |  /
(Heading)   | /
      \     |/
       \    O  <-- Robot (Anchor)
        \   |
         \  |
          \ |
           \|
```

In the **Local Heading Frame** (what the neural network sees), the Robot is always at (0,0) facing forward (+X). The waypoints are relative to this:

```text
    (Local Forward +X)
            ^
            |   WP1   WP2
            |    \    /
            |     \  /
            |      \/
      <-----+------O------+-----> (Local Right -Y)
            |    Robot
            |
```

## Implementation Details

### `MotionWaypointsFeature`
*   **Target:** The robot's own future body position (usually the pelvis/root).
*   **Use Case:** Locomotion tracking (walking, running, turning).
*   **Output:** A flat vector of size `num_waypoints * (pos_dim + rot_dim)`.
*   **Visuals:** Green Spheres.

### `MotionObjectWaypointsFeature`
*   **Target:** A specific object defined in the motion (e.g., "box", "trashcan").
*   **Use Case:** Manipulation tasks where the object moves (e.g., carrying a box).
*   **Logic:** Looks up the object's root position in the motion file instead of the robot's body.
*   **Visuals:** Orange Spheres.

### `AggregateMotionObjectWaypointsFeature`
*   **Target:** One of several possible objects.
*   **Use Case:** Multi-object environments where the scene might contain a chair OR a table.
*   **Logic:**
    1.  Iterates through a list of potential `object_names`.
    2.  Checks the `object_mask` in the motion data to see which object is currently valid/active.
    3.  Sums the features (assuming only one object is valid at a time).
    4.  Accumulates a validity mask.

## Data Augmentation

To improve model robustness, especially against poorly planned test-time trajectories where velocities might not match the reference motion, the system supports **Temporal Jittering**.

### Temporal Jittering
When enabled, the sampling offsets for future waypoints are perturbed by Gaussian noise during training. Instead of a fixed timeline, the agent sees waypoints that are slightly "early" or "late" relative to their nominal time.

*   **Goal:** Forces the agent to learn the geometric shape and intent of the path rather than over-fitting to a strict "reference clock."
*   **Effect:** Improves the agent's ability to follow trajectories even if its current velocity is significantly higher or lower than the original motion's speed.

```mermaid
timeline
    title Jittered Waypoint Sampling
    Current Step : Robot State
    + 0.2s ± noise : Waypoint 1 (Jittered)
    + 0.4s ± noise : Waypoint 2 (Jittered)
    + 0.6s ± noise : Waypoint 3 (Jittered)
```

## Configuration Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `num_waypoints` | int | 5 | How many future points to sample. |
| `waypoint_time_interval` | float | 0.2 | Time (in seconds) between waypoints. |
| `include_z` | bool | False | If True, includes height (z-axis) in position. |
| `include_orientation` | bool | False | If True, includes rotation info (quaternion/euler). |
| `use_robot_frame` | bool | True | If True, relative to Robot. If False, relative to Motion Anchor (rare). |
| `rotation_repr` | str | "yaw" | Format for orientation ("quat", "yaw", "rotvec"). |
| `scale` | float | 1.0 | Scaling factor applied to the final position vector. |
| `enable_temporal_aug` | bool | False | Enables time jittering during training. |
| `time_noise_std` | float | 0.1 | Std dev of noise (in seconds) added to waypoint times. |

## Class Diagram

```mermaid
classDiagram
    class ObservationFeature {
        <<Base>>
    }
    class MotionWaypointsFeature {
        +compute_feature()
        +visualize()
    }
    class MotionObjectWaypointsFeature {
        +object_name: str
    }
    class AggregateMotionObjectWaypointsFeature {
        +object_names: list[str]
        +compute_feature()
    }

    ObservationFeature <|-- MotionWaypointsFeature
    MotionWaypointsFeature <|-- MotionObjectWaypointsFeature
    MotionObjectWaypointsFeature <|-- AggregateMotionObjectWaypointsFeature
```
