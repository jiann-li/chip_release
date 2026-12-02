# Motion Command System

The `MotionCommand` system is the engine that drives reference-motion-based tasks. It loads motion data (MoCap or animation) and provides the "reference state" that the robot tries to track or imitate.

## Core Components

### 1. `MotionLoader`
Responsible for parsing motion files (`.hdf5` or `.json`) into a unified tensor format on the GPU.
*   **Parallel Loading:** Uses multi-threading to load massive datasets quickly.
*   **Key Mapping:** Maps motion data channels to the robot's specific joint/body order.
*   **Interpolation:** Provides methods to query state at arbitrary timestamps (continuous time) via linear/slerp interpolation.

### 2. `MotionCommand`
The runtime component attached to the environment.
*   **State Tracking:** Maintains the current `time_step` (frame index) for each environment.
*   **Resampling:** Handles logic for resetting episodes (e.g., when a motion ends).
*   **Metrics:** Computes tracking errors (pose error, velocity error) for reward calculation.

## Sampling Strategies (`MotionSampleType`)

When an episode resets, `MotionCommand` decides where in the motion clip to start:

1.  **`Start`**: Always start at frame 0. Good for "do the whole motion" tasks.
2.  **`Uniform`**: Start at a random frame $t \in [0, T]$. Good for general tracking robustness.
3.  **`Weighted`**: Start at specific keyframes defined in the dataset (e.g., foot contacts).
4.  **`Adaptive`** (Advanced): Tracks which parts of the motion are "hard" (high failure rate) and samples them more frequently. This implements a form of **Curriculum Learning** automatically.

## Integration with Environment

The environment accesses motion data via `env.command`:

```python
# Get reference state for the current timestep
ref_pos = env.command.root_pos_w
ref_vel = env.command.root_lin_vel_w

# Get future state (for observation)
future_state = env.command.get_future_state("robot", offsets=[5, 10, 20])
```

## Motion Data Format

The system expects structured data containing:
*   **Root State:** Position, Orientation, Linear Vel, Angular Vel.
*   **Joint State:** Joint positions (q) and velocities (dq).
*   **Body Bodies:** World positions/rotations for key links (hands, feet, head).
*   **Objects:** (Optional) Trajectories for interacted objects (box, chair).

See the [motion data format](motion_data_format.md) or `MotionLoader` code for schema details.
