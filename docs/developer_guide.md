# Developer guide

[Project README](../README.md)

To change an existing task, start with its Gymnasium ID. For example, the entry for `Unitree-G1-SceneNavigation-v0` points to the environment class, the navigation configuration, and the available RL-Games agent configurations. [Unitree G1 task registry](../chip/env/tasks/unitree_g1/__init__.py)

## Repository structure

| Path | What to change here |
| --- | --- |
| [chip/env/tasks/unitree_g1/](../chip/env/tasks/unitree_g1/) | G1 environment classes and task configurations. The `agents/` directory holds the RL-Games agent configurations. |
| [chip/env/tasks/mdp/tasks/](../chip/env/tasks/mdp/tasks/) | Task behavior, including resets, rewards, and success conditions. |
| [chip/env/tasks/mdp/observations/](../chip/env/tasks/mdp/observations/) | Observation features and how the environment assembles them. |
| [chip/learning/](../chip/learning/) | RL-Games agents, policy models, and network layers. |
| [chip/data/](../chip/data/) | Robot and object assets, [reference motions](motion_data_format.md), and [scene occupancy grids](scene_voxel_format.md). |
| [scripts/rl_games/run.py](../scripts/rl_games/run.py) | Shared training and evaluation entry point. |

## Environment

The environment layer handles the physics simulation and robot state. Tracking tasks use the [motion command system](motion_commands.md) to load and sample reference motions.

*   **`UnitreeG1Env`** (`chip/env/tasks/unitree_g1/unitree_g1_base_env.py`): The base environment class inheriting from `DirectRLEnv`. It manages the robot articulation, physics steps, and integrates the various managers.
*   **[`SceneManager`](scene_manager.md)** (`chip/env/tasks/mdp/scene.py`): Handles non-robot entities like terrain, obstacles, and interactive objects (cubes, boxes). It manages object resets and state retrieval.

## Observations

Observations are not hard-coded into the environment step. Instead, they are managed dynamically by the `ObservationManager`. This allows for flexible configuration of what the agent "sees" without changing environment code.

*   **[`ObservationManager`](observation_manager.md)** (`chip/env/tasks/mdp/observations/observation_manager.py`): The central hub that collects data from `ObservationFeatures`.
*   **`ObservationFeature`**: An abstract base class for individual data sources. Examples include:
    *   **Proprioception:** `PropKeyframesFeature`, `StridePropFeature`.
    *   **Motion Tracking:** [`MotionWaypointsFeature`](waypoint_features.md), [`StrideFutureFeature`](stride_features.md).
    *   **Environment:** `SceneHeightmapFeature`, `ObjectBPSFeature` (Basis Point Set).
    *   **Task Goals:** [`TargetLocationFeature`](target_features.md).

**Key Concept: Masking**
The `ObservationManager` supports advanced masking strategies (e.g., `cardinality_uniform`, `independent`) to randomly hide features during training. This forces the policy to be robust to sensor failures and missing information.

## Tasks

*   The [task manager](task_manager.md) selects the active task for each environment and collects its rewards, observations, and termination flags.
*   Individual tasks implement reset, reward, and termination logic through [BaseTask](../chip/env/tasks/mdp/tasks/base_task.py).

## Learning and models

*   [BatchPpoAgent](../chip/learning/batch_ppo_agent.py) implements PPO for parallel Isaac Lab environments.
*   To add a policy network, register its builder under the name used in the agent configuration. [Model and network registry](../chip/learning/model/__init__.py)
