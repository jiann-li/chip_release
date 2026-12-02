"""Multi-task environment for Unitree G1.

This environment supports training a generalist policy across
multiple tasks (e.g., tracking, locomotion, manipulation).

Architecture:
- Env owns: robot, scene_manager (simulation resources)
- Env owns: task_manager (orchestrates tasks, instantiates from configs)
- Tasks compute: their own observations, rewards, terminations
- TaskManager aggregates: observations, rewards, terminations from tasks

Step Flow:
1. _pre_physics_step: process actions
2. physics simulation
3. _post_physics_step: update task states via task_manager.update()
4. _get_observations: base obs + task obs from task_manager
5. _get_rewards: aggregate from task_manager
6. _get_dones: base + task terminations
"""

from collections import OrderedDict

import torch

# Import tasks module to trigger registration
import chip.env.tasks.mdp.tasks  # noqa: F401
from chip.env.tasks.mdp.commands import MotionCommand, MotionLoader
from chip.env.tasks.mdp.task_manager import TaskManager

from .unitree_g1_base_env import UnitreeG1Env
from .unitree_g1_multitask_cfg import UnitreeG1MultitaskEnvCfg


class UnitreeG1MultitaskEnv(UnitreeG1Env):
    """Multi-task environment for Unitree G1 humanoid robot.

    This environment extends UnitreeG1Env to enable training a single policy
    across multiple tasks defined in task_manager.task_cfgs.

    Inherits from UnitreeG1Env:
    - Robot setup and indices (_pelvis_ids, _torso_ids, _feet_ids, etc.)
    - Scene management (scene_manager)
    - Observation history buffers (prop_states_buf, obj_states_buf)
    - Physical parameter tracking (physical_params)
    - Base observation computation (_get_observations returns prop, priv, object_state)
    - Action processing (_pre_physics_step, _apply_action)

    Key Design:
    - TaskManager instantiates tasks from task_cfgs in configuration
    - Each task computes its own observations, rewards, terminations
    - TaskManager aggregates signals from all tasks
    - Active task is sampled per-env at reset
    """

    cfg: UnitreeG1MultitaskEnvCfg

    def __init__(self, cfg: UnitreeG1MultitaskEnvCfg, render_mode: str | None = None, **kwargs):
        # Initialize base class (sets up robot, scene_manager, buffers, etc.)
        super().__init__(cfg, render_mode, **kwargs)

        # Initialize motion command if configured
        if cfg.motion_command is not None:
            motion = MotionLoader(
                self.step_dt,
                sim_quat_order="wxyz",
                sim_joint_order={"robot": cfg.motion_command.joint_names},
                sim_body_order={"robot": cfg.motion_command.body_names},
                motion_files=cfg.motion_command.motion_files,
                motion_weights=cfg.motion_command.motion_weights,
                motion_include_keys=cfg.motion_command.motion_include_keys,
                motion_exclude_keys=cfg.motion_command.motion_exclude_keys,
                motion_extend_time=cfg.motion_command.motion_extend_time,
                movable_object_names=list(self.scene_manager.movable_objects.keys()),
                num_experts=cfg.motion_command.num_experts,
                expert_mapping=cfg.motion_command.expert_mapping,
                device=self.device,
            )
            self.motion_command = MotionCommand(cfg.motion_command, motion, self)
        else:
            self.motion_command = None

        # Task manager - instantiates tasks from cfg.task_manager.task_cfgs
        self.task_manager = TaskManager(cfg.task_manager, self)

        # Initialize observation manager now that motion commands are available
        if self.observation_manager is not None:
            self.observation_manager.initialize()

        # Task tracking
        self._task_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Episode statistics for multi-task logging
        self._episode_rewards: dict[str, torch.Tensor] = {}
        self._episode_terminations: dict[str, torch.Tensor] = {}
        self._episode_lengths = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.set_debug_vis(self.cfg.visualize)

    def _post_physics_step(self):
        """Update task states after physics simulation."""
        super()._post_physics_step()

        # Update task manager state (calls task.compute() for all tasks)
        self.task_manager.update(dt=self.step_dt)

    def _get_observations(self) -> OrderedDict[str, torch.Tensor]:
        """Get observations for policy.

        Flow:
        1. Get base observations from parent (prop, priv, object_state, etc.)
        2. Get task observations via task_manager.get_observations()
        3. Merge into single observation dict

        Note: task_manager.update() is called in _post_physics_step, not here.
        """
        # Get base observations from parent (prop, priv, object_state, object_obs, object_mask)
        observations = super()._get_observations()

        # Get task observations (includes task_id, task-specific obs with masks)
        task_obs = self.task_manager.get_observations()

        # Merge task observations into main dict
        observations.update(task_obs)

        return observations

    def _get_rewards(self) -> torch.Tensor:
        """Compute rewards from task manager."""
        rewards = self.task_manager.get_rewards(dt=self.step_dt)

        # Sum all reward components and accumulate for logging
        total_reward = torch.zeros(self.num_envs, device=self.device)
        for name, reward in rewards.items():
            total_reward += reward
            # Accumulate per-reward-component for episode logging
            if name not in self._episode_rewards:
                self._episode_rewards[name] = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            self._episode_rewards[name] += reward

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get termination and truncation signals."""
        # DirectRLEnv reuses extras between steps. A step without a reset must not
        # expose the previous step's completed episodes to the observer again.
        self.extras.pop("episode_success_counts", None)
        # Get base termination (timeout from DirectRLEnv)
        base_terminate, base_timeout = super()._get_dones()

        # Get task-specific termination
        task_terminated, task_truncated = self.task_manager.get_dones()

        # Combine signals
        terminated = base_terminate | task_terminated
        truncated = base_timeout | task_truncated

        # Track success
        self._task_success = self.task_manager.get_success()
        task_timeout = self.task_manager.get_timeouts()
        pure_timeout = base_timeout | task_timeout

        # Log termination reasons
        self._episode_terminations["time_out"] = pure_timeout
        self._episode_terminations["task_terminated"] = task_terminated
        self._episode_terminations["task_truncated"] = task_truncated
        self._episode_terminations["task_timeout"] = task_timeout
        self._episode_terminations["task_success_truncated"] = task_truncated & self._task_success

        # Log per-task terminations
        for task in self.task_manager.tasks:
            task_term, task_trunc = task.get_terminations()
            self._episode_terminations[f"{task.task_name}_terminated"] = task_term
            self._episode_terminations[f"{task.task_name}_success"] = task.success
            self._episode_terminations[f"{task.task_name}_failure"] = task.failure
            self._episode_terminations[f"{task.task_name}_timeout"] = task.get_timeout()

        return terminated, truncated

    def _reset_idx(self, env_ids: torch.Tensor | None):
        """Reset specified environments.

        Flow:
        1. Log episode metrics for resetting envs
        2. Base class resets robot/scene to defaults and buffers
        3. TaskManager samples tasks and resets all tasks
        4. Reset episode tracking buffers
        """
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES

        if len(env_ids) == 0:
            return

        # Log episode metrics before reset
        self._log_episode_metrics(env_ids)

        # Base class resets robot/scene and buffers
        super()._reset_idx(env_ids)

        # Task manager: sample tasks and reset task states
        self.task_manager.reset(env_ids)

        # Reset episode tracking buffers
        self._task_success[env_ids] = False
        self._episode_lengths[env_ids] = 0
        for key in self._episode_rewards:
            self._episode_rewards[key][env_ids] = 0.0

    def _log_episode_metrics(self, env_ids: torch.Tensor):
        """Log episode metrics for environments being reset."""
        if len(env_ids) == 0:
            return

        extras = {}

        # 1. Termination counts (how many envs terminated for each reason)
        for key, value in self._episode_terminations.items():
            if value.numel() > 0:
                extras[f"Episode_Termination/{key}"] = torch.count_nonzero(value[env_ids]).item()

        # 2. Episode rewards (normalized by max episode length)
        for key, value in self._episode_rewards.items():
            if value.numel() > 0:
                episodic_sum_avg = torch.mean(value[env_ids]).item()
                extras[f"Episode_Reward/{key}"] = episodic_sum_avg / self.max_episode_length_s

        # 3. Task manager metrics (episode-level: only for env_ids, filtered by task)
        task_metrics = self.task_manager.get_metrics(env_ids=env_ids)
        for key, value in task_metrics.items():
            extras[f"Metrics/{key}"] = value

        # 4. Task distribution at reset
        task_ids = self.task_manager.get_current_task_ids()
        for i, task in enumerate(self.task_manager.tasks):
            task_count = torch.count_nonzero(task_ids[env_ids] == i).item()
            extras[f"Metrics/task_distribution/{task.task_name}"] = task_count / len(env_ids)

        # Initial and explicit resets must not count as completed episodes.
        completed_ids = env_ids[self.reset_buf[env_ids] & (self.episode_length_buf[env_ids] > 0)]
        self.extras["episode_success_counts"] = {
            f"Metrics/{name}": counts
            for name, counts in self.task_manager.get_episode_success_counts(completed_ids).items()
        }
        self.extras["log"] = extras

    def _get_extras(self) -> dict:
        """Get extra info for logging.

        Note: Main logging happens in _log_episode_metrics() during reset.
        This method provides per-step extras if needed.
        """
        return self.extras.get("log", {})

    def _set_debug_vis_impl(self, debug_vis: bool):
        if self.observation_manager is not None:
            self.observation_manager.set_debug_vis(debug_vis)

        # Initialize visualizers if needed
        if debug_vis:
            self.task_manager.setup_visualizers()
            self.task_manager.set_visibility(debug_vis)

        # Scene manager visualization
        if hasattr(self, "scene_manager") and self.scene_manager is not None:
            self.scene_manager.set_debug_vis(debug_vis)

    def _debug_vis_callback(self, event):
        if self.observation_manager is not None:
            self.observation_manager.visualize()

        # Visualize tasks
        self.task_manager.visualize()

        # Visualize scene manager
        if hasattr(self, "scene_manager") and self.scene_manager is not None:
            self.scene_manager.visualize()
