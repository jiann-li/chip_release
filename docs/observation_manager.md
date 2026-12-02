# Observation Manager

The `ObservationManager` is a modular system for defining and computing observations in the `chip` framework. It decouples feature extraction from the environment's step logic, allowing for flexible composition of observations and advanced techniques like feature masking.

## Architecture

The system consists of three main components:

1.  **`ObservationManager`**: The orchestrator. It holds a list of features, computes them at each step, applies masking, and returns a dictionary of tensors.
2.  **`ObservationFeature`**: An abstract base class for individual data sources (e.g., `MotionVelocityFeature`, `PropKeyframesFeature`). Each feature implements `compute()`.
3.  **`ObservationManagerCfg`**: Configuration object defining which features to enable and how to handle masking.

```mermaid
classDiagram
    class UnitreeG1Env {
        +ObservationManager obs_manager
        +step()
    }

    class ObservationManager {
        +list[ObservationFeature] features
        +compute() -> dict
        +reset(env_ids)
    }

    class ObservationFeature {
        <<Abstract>>
        +compute() -> Tensor
        +get_dim() -> int
    }

    UnitreeG1Env --> ObservationManager
    ObservationManager o-- ObservationFeature
    ObservationFeature <|-- PropKeyframesFeature
    ObservationFeature <|-- MotionWaypointsFeature
    ObservationFeature <|-- SceneHeightmapFeature
```

## Feature Library

The framework provides a rich library of reusable features:

### Proprioception
*   **`PropKeyframesFeature`**: Buffer of past robot states (joints, velocities) at key frames (e.g., t, t-10, t-50).
*   **`StridePropFeature`**: Proprioception updated at a lower frequency (sample-and-hold).

### Motion Tracking
*   **`MotionWaypointsFeature`**: Future trajectory points relative to the robot.
*   **`MotionVelocityFeature`**: Reference linear/angular velocity.
*   **`StrideFutureFeature`**: Future robot pose from reference motion (low-frequency).

### Environment & Objects
*   **`SceneHeightmapFeature`**: Local terrain heightmap around the robot.
*   **`ObjectStateFeature`**: Pose of an object relative to the robot.
*   **`ObjectBPSFeature`**: Basis Point Set distances to object surfaces.
*   **`TargetLocationFeature`**: Goal position for navigation or reaching.

## Feature Masking

The `ObservationManager` supports robust training via feature masking (dropout). This forces the policy to not rely on any single sensor.

### Masking Strategies (`MaskingStrategy`)

1.  **`NONE`**: No random masking.
2.  **`INDEPENDENT`**: Each feature is masked independently with probability `feature_cfg.mask_prob`.
3.  **`CARDINALITY_UNIFORM`**:
    *   For each environment step, sample a number $k$ from $U[0, max\_masked]$.
    *   Randomly select $k$ features to mask out (zero).
    *   This is powerful for training policies resilient to variable sensor availability.

## Configuration Example

```python
# In UnitreeG1EnvCfg
observation_manager = ObservationManagerCfg(
    features=[
        PropKeyframesFeatureCfg(
            name="prop_keyframes",
            key_frames=[0, 1, 2],
            mask_prob=0.0
        ),
        MotionWaypointsFeatureCfg(
            name="waypoints",
            num_waypoints=5,
            mask_prob=0.1  # 10% dropout
        ),
    ],
    masking_strategy=MaskingStrategy.INDEPENDENT
)
```
