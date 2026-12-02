"""Task Manager for multi-task reinforcement learning.

This module provides the TaskManager class that orchestrates multiple tasks,
handling task assignment, sampling, and aggregation of observations/rewards.

Responsibilities:
1. Task instantiation: Create tasks from configurations
2. Task sampling: Decide which task each env runs at reset
3. Active mask management: Track which envs run which task
4. Reset delegation: Reset tasks and coordinate with env for robot/scene reset
5. Observation aggregation: Collect observations from active tasks
6. Reward/termination aggregation: Combine signals from active tasks

Observation Flow:
1. Each task computes its own observations via get_observations()
2. TaskManager aggregates observations from all tasks
3. Only active task's observations are non-zero (masked internally)
4. TaskManager adds task_id one-hot encoding
"""

from dataclasses import field
from typing import TYPE_CHECKING, Type

import torch
import torch.nn.functional as F
from isaaclab.utils import configclass

from chip.env.tasks.mdp.tasks.base_task import BaseTask, BaseTaskCfg

if TYPE_CHECKING:
    from isaaclab.envs import DirectRLEnv


# =============================================================================
# Task Registry
# =============================================================================

# Global registry mapping config types to task classes
_TASK_REGISTRY: dict[Type[BaseTaskCfg], Type[BaseTask]] = {}


def register_task(cfg_class: Type[BaseTaskCfg], task_class: Type[BaseTask]) -> None:
    """Register a task class for a config type.

    Args:
        cfg_class: The configuration class.
        task_class: The task class to instantiate.
    """
    _TASK_REGISTRY[cfg_class] = task_class


def get_task_class(cfg: BaseTaskCfg) -> Type[BaseTask] | None:
    """Get the task class for a config.

    Args:
        cfg: The task configuration.

    Returns:
        The task class, or None if not found.
    """
    return _TASK_REGISTRY.get(type(cfg))


# =============================================================================
# Task Manager Configuration
# =============================================================================


@configclass
class TaskManagerCfg:
    """Configuration for the TaskManager."""

    task_cfgs: list[BaseTaskCfg] = field(default_factory=list)
    """List of task configurations. Tasks will be instantiated from these."""

    sampling_strategy: str = "weighted"
    """Task sampling strategy: 'uniform' or 'weighted'."""

    include_task_id: bool = True
    """Whether to include task ID one-hot in observations."""


# =============================================================================
# Task Manager
# =============================================================================


class TaskManager:
    """Manages multiple tasks for multi-task RL.

    Each environment runs exactly one task at a time. The TaskManager:
    - Instantiates tasks from configurations
    - Samples which task each env runs at reset
    - Maintains active_mask for each task (which envs are running it)
    - Resets tasks and coordinates robot/scene reset with env
    - Aggregates observations from active tasks
    - Aggregates rewards, terminations from all tasks

    Observation Architecture:
    - Each task computes its own observations via get_observations()
    - Tasks mask observations internally based on active_mask
    - TaskManager merges observations from all tasks

    Task Registration:
    - Use register_task() to register task classes before creating TaskManager
    - Tasks are instantiated based on config type matching
    """

    def __init__(self, cfg: TaskManagerCfg, env: "DirectRLEnv"):
        self.cfg = cfg
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs

        # Task registry
        self.tasks: list[BaseTask] = []
        self._task_registry: dict[str, BaseTask] = {}
        self._task_weights: list[float] = []
        self.num_tasks = 0

        # Task assignment: which task each env is running
        self._task_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Instantiate tasks from configurations
        self._instantiate_tasks()

    def _instantiate_tasks(self) -> None:
        """Instantiate tasks from configurations."""
        for task_cfg in self.cfg.task_cfgs:
            if not task_cfg.enabled:
                print(f"[TaskManager] Skipping disabled task: {task_cfg.task_name}")
                continue

            # Look up task class from registry
            task_class = get_task_class(task_cfg)
            if task_class is None:
                raise ValueError(
                    f"No task class registered for config type {type(task_cfg).__name__}. "
                    f"Use register_task() to register it."
                )

            # Instantiate task
            task = task_class(task_cfg, self.env)
            self.tasks.append(task)
            self._task_registry[task.task_name] = task
            self._task_weights.append(task_cfg.weight)

        self.num_tasks = len(self.tasks)

        if self.num_tasks == 0:
            raise ValueError("No tasks were instantiated. Check task_cfgs and registrations.")

        # Normalize weights for sampling
        total_weight = sum(self._task_weights)
        self._task_weights_normalized = torch.tensor(
            [w / total_weight for w in self._task_weights],
            dtype=torch.float,
            device=self.device,
        )

        print(f"[TaskManager] Instantiated {self.num_tasks} tasks:")
        for task in self.tasks:
            print(f"  - {task.task_name} (weight={task.cfg.weight:.2f})")

    # =========================================================================
    # Reset
    # =========================================================================

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset tasks for specified environments.

        Flow:
        1. Sample which task each env will run
        2. Update active masks for all tasks
        3. Reset all tasks (each task resets its internal state)

        Note: Robot/scene reset is handled by the environment, not here.
        The active task info can be used by env to decide reset behavior.
        """
        if len(env_ids) == 0:
            return

        # 1. Sample which task each env runs
        self._sample_tasks(env_ids)

        # 2. Update active masks
        self._update_active_masks(env_ids)

        # 3. Reset all tasks - each resets its internal state
        for task in self.tasks:
            # Only reset for envs where this task is active
            task.reset(env_ids[task.active_mask[env_ids]])

    def _sample_tasks(self, env_ids: torch.Tensor) -> None:
        """Sample tasks for specified environments."""
        num_samples = len(env_ids)

        if self.cfg.sampling_strategy == "uniform":
            sampled_tasks = torch.randint(0, self.num_tasks, (num_samples,), device=self.device)
        else:  # weighted (default)
            sampled_tasks = torch.multinomial(
                self._task_weights_normalized,
                num_samples,
                replacement=True,
            )

        self._task_ids[env_ids] = sampled_tasks

    def _update_active_masks(self, env_ids: torch.Tensor) -> None:
        """Update active masks for all tasks."""
        for i, task in enumerate(self.tasks):
            task.active_mask[env_ids] = self._task_ids[env_ids] == i

    def get_active_task(self, env_id: int) -> BaseTask:
        """Get the active task for a specific environment."""
        task_idx = self._task_ids[env_id].item()
        return self.tasks[task_idx]

    def get_active_task_ids(self) -> torch.Tensor:
        """Get task indices for all environments."""
        return self._task_ids

    # =========================================================================
    # Update
    # =========================================================================

    def update(self, dt: float) -> None:
        """Update all tasks after physics step.

        Each task's compute() updates its internal state.
        Tasks filter by their own active_mask internally.
        """
        for task in self.tasks:
            task.compute(dt)

    # =========================================================================
    # Observations
    # =========================================================================

    def get_observations(self) -> dict[str, torch.Tensor]:
        """Get observations from all tasks with visibility masking.

        Flow:
        1. Add task_id one-hot encoding
        2. Collect observations from each task
        3. Merge observations (tasks mask internally by active_mask)

        Returns:
            Dict with:
            - task_id: one-hot encoding [num_envs, num_tasks]
            - {task_name}_obs_mask: mask for each task [num_envs, 1]
            - task observations merged from all tasks (masked by active task)
        """
        obs = {}

        # Task ID one-hot encoding (always visible to all)
        if self.cfg.include_task_id and self.num_tasks > 0:
            obs["task_id"] = F.one_hot(self._task_ids, self.num_tasks).float()

        # Collect observations from each task
        for task in self.tasks:
            task_obs = task.get_observations()
            active_mask = task.active_mask

            # Merge observations - tasks already mask by active_mask
            for name, value in task_obs.items():
                if name in obs:
                    # Merge: overwrite active task's values (inactive tasks return zeros)
                    obs[name][active_mask] = value[active_mask]
                else:
                    obs[name] = value

        return obs

    # =========================================================================
    # Rewards
    # =========================================================================

    def get_rewards(self, dt: float | None = None) -> dict[str, torch.Tensor]:
        """Get aggregated rewards from all tasks.

        Args:
            dt: Time step duration for reward scaling. If None, uses env.step_dt.

        Each task's get_rewards() already masks by active_mask.
        """
        rewards = {}
        for task in self.tasks:
            rewards.update(task.get_rewards(dt=dt))
        return rewards

    # =========================================================================
    # Terminations
    # =========================================================================

    def get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get aggregated termination signals.

        Returns:
            Tuple of (terminated, truncated) boolean tensors.
            OR of all tasks' signals (each task already masks by active_mask).
        """
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        for task in self.tasks:
            task_terminated, task_truncated = task.get_terminations()
            terminated |= task_terminated
            truncated |= task_truncated

        return terminated, truncated

    def get_success(self) -> torch.Tensor:
        """Get aggregated success signals."""
        success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for task in self.tasks:
            success |= task.get_success()
        return success

    def get_timeouts(self) -> torch.Tensor:
        """Get aggregated pure timeout signals."""
        timeout = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for task in self.tasks:
            timeout |= task.get_timeout()
        return timeout

    # =========================================================================
    # Metrics
    # =========================================================================

    def get_metrics(self, env_ids: torch.Tensor | None = None) -> dict[str, float]:
        """Get metrics from all tasks.

        Args:
            env_ids: Optional environment indices to compute metrics for.
                     If None, computes metrics across all active environments.
                     If provided, computes episode-level metrics only for those envs,
                     properly filtered by which task each env was running.

        Returns:
            Dictionary of metric values.
        """
        metrics = {}

        # Task distribution
        for i, task in enumerate(self.tasks):
            ratio = (self._task_ids == i).float().mean().item()
            metrics[f"task_manager/{task.task_name}_ratio"] = ratio

        if env_ids is not None:
            # Episode-level metrics: only for specified env_ids, filtered by task
            for i, task in enumerate(self.tasks):
                # Filter to envs that were running THIS task
                task_mask = self._task_ids[env_ids] == i
                if task_mask.any():
                    task_env_ids = env_ids[task_mask]
                    metrics.update(task.get_metrics(env_ids=task_env_ids))
        else:
            # Task-specific metrics
            for task in self.tasks:
                metrics.update(task.get_metrics())

        return metrics

    def get_episode_success_counts(self, env_ids: torch.Tensor) -> dict[str, tuple[int, int]]:
        """Collect success counts only from episodes assigned to each task."""
        metrics = {}
        for i, task in enumerate(self.tasks):
            task_env_ids = env_ids[self._task_ids[env_ids] == i]
            if len(task_env_ids) > 0:
                metrics.update(task.get_episode_success_counts(task_env_ids))
        return metrics

    # =========================================================================
    # Utilities
    # =========================================================================

    def get_task(self, task_name: str) -> BaseTask | None:
        """Get a task by name."""
        return self._task_registry.get(task_name)

    def get_current_task_ids(self) -> torch.Tensor:
        """Get current task IDs for all environments."""
        return self._task_ids

    # =========================================================================
    # Visualization
    # =========================================================================

    def setup_visualizers(self) -> None:
        """Setup visualizers for all tasks that support it."""
        for task in self.tasks:
            task.setup_visualizer()

    def visualize(self) -> None:
        """Update visualizations for all tasks that support it."""
        for task in self.tasks:
            task.visualize()

    def set_visibility(self, visible: bool) -> None:
        """Set visibility for all task visualizers."""
        for task in self.tasks:
            task.set_visibility(visible)
