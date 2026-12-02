# Task Manager

The `TaskManager` orchestrates multi-task reinforcement learning within the `UnitreeG1Env` framework. It handles the lifecycle of multiple sub-tasks, including instantiation, sampling, reset logic, and aggregation of observations, rewards, and terminations.

## Core Responsibilities

1.  **Task Instantiation:** Creates task instances from a list of configuration objects.
2.  **Task Sampling:** Assigns a specific task to each environment instance at reset time.
3.  **Active Mask Management:** Tracks which environments are running which task using `active_mask`.
4.  **Reset Delegation:** Calls `reset()` on specific tasks for the environments assigned to them.
5.  **Observation Aggregation:** Merges observations from all tasks into a unified observation space.
6.  **Reward & Termination Aggregation:** Combines reward signals and done flags from the active tasks.

## Architecture

```mermaid
classDiagram
    class UnitreeG1Env {
        +TaskManager task_manager
        +step()
        +reset()
    }

    class TaskManager {
        +list[BaseTask] tasks
        +Tensor task_ids
        +reset(env_ids)
        +get_observations()
        +get_rewards()
    }

    class BaseTask {
        +active_mask
        +reset(env_ids)
        +compute(dt)
        +get_observations()
        +get_rewards()
    }

    UnitreeG1Env --> TaskManager
    TaskManager o-- BaseTask
    BaseTask <|-- SceneNavigationTask
    BaseTask <|-- SceneMoveObjectTask
```

## Task Lifecycle

### 1. Initialization
The `TaskManager` is initialized with a `TaskManagerCfg` containing a list of `task_cfgs`. It uses a registry system to find the corresponding Task Class for each config type.

### 2. Reset
When `env.reset(env_ids)` is called:
1.  **Sample Tasks:** The manager decides which task each environment in `env_ids` will run next. Sampling can be `uniform` or `weighted` (based on `cfg.weight`).
2.  **Update Masks:** It updates the `active_mask` boolean tensor for every task.
3.  **Delegate Reset:** It iterates through all tasks and calls `task.reset(subset_env_ids)` only for the environments assigned to that task.

### 3. Step (Update)
During the physics step:
1.  `TaskManager.update(dt)` calls `task.compute(dt)` for all tasks.
2.  Tasks update their internal state (e.g., success timers, sub-goals).

### 4. Observations & Rewards
*   **Observations:** `TaskManager.get_observations()` collects dicts from all tasks. If tasks share observation keys (e.g., `target_pos`), the manager merges them using the `active_mask` (i.e., only the active task's value is written). It also appends a one-hot `task_id` vector.
*   **Rewards:** `TaskManager.get_rewards()` sums up rewards from all tasks. Since inactive tasks return 0 reward (due to masking), the result is the reward of the active task.

## Configuration

The `TaskManagerCfg` controls the multi-task behavior.

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `task_cfgs` | `list[BaseTaskCfg]` | `[]` | List of configurations for the sub-tasks to run. |
| `sampling_strategy` | `str` | `"weighted"` | Strategy for picking tasks: `"uniform"` or `"weighted"`. |
| `include_task_id` | `bool` | `True` | Whether to add a one-hot `task_id` vector to observations. |

### Example Usage

```python
# In UnitreeG1MultitaskEnvCfg
task_manager = TaskManagerCfg(
    task_cfgs=[
        SceneNavigationTaskCfg(weight=1.0),
        SceneMoveObjectTaskCfg(object_name="cube", weight=0.5),
    ],
    sampling_strategy="weighted",
    include_task_id=True,
)
```
