from collections import OrderedDict
from dataclasses import MISSING, field
from enum import Enum

import torch
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass

from chip.env.tasks.mdp.observations import ObservationManager, ObservationManagerCfg
from chip.env.tasks.mdp.scene import SceneManager


class CompositionMode(Enum):
    """Mode for composing multiple tasks."""

    SEQUENTIAL = "sequential"
    """Tasks execute one after another (chained long-horizon task)."""

    PARALLEL = "parallel"
    """Tasks execute simultaneously (multi-objective task)."""


class ParallelSuccessCondition(Enum):
    """Success condition for parallel composition."""

    ALL = "all"
    """All subtasks must succeed for composite success (AND)."""

    ANY = "any"
    """Any subtask success triggers composite success (OR)."""


@configclass
class BaseTaskCfg:
    """Base configuration for a task."""

    task_name: str = ""
    """Human-readable name for logging/debugging."""

    weight: float = 1.0
    """Weight for multi-task sampling/reward weighting."""

    enabled: bool = True
    """Whether this task is enabled."""

    task_episode_length: float = MISSING
    """Episode length for this task."""

    """ Task specific configurations """

    observation_space: dict[str, int | list[int]] = field(default_factory=dict)
    """Observation space dictionary for this task. Maps observation names to scalar dimensions or tensor shapes."""

    include_observation_mask: bool = True
    """Whether to include observation masks for multi-task learning.

    When True, a single mask tensor `{task_name}_obs_mask` of shape [num_envs, 1]
    is added to indicate whether this task's observations are valid.
    """

    rewards_weights: OrderedDict[str, float] = field(default_factory=OrderedDict)

    max_distance_improvement: float = 1.0
    """Maximum absolute per-step distance improvement reward before weighting."""

    max_energy_cost: float = 500.0
    """Maximum mechanical power penalty used for reward computation."""

    movable_objects: list[str] = field(default_factory=list)

    visualizer_cfg: VisualizationMarkersCfg | None = None

    observation_manager: ObservationManagerCfg | None = None
    """Optional ObservationManager configuration for generic observation features.

    When set, the task will use ObservationManager to compute observations from
    configured features. This allows reusing observation features across tasks.
    """

    def get_aggregated_observation_space(self) -> dict[str, int | list[int]]:
        """Get aggregated observation space for this task.

        For BaseTaskCfg, returns observation_space merged with observation_manager features.
        CompositeTaskCfg overrides this to include subtask observations.

        Returns:
            Dictionary mapping observation names to dimensions.
        """
        obs_space = dict(self.observation_space)

        # Add observation_manager features if configured
        if self.observation_manager is not None:
            for feature_cfg in self.observation_manager.features:
                if feature_cfg.enabled:
                    obs_space[feature_cfg.name] = feature_cfg.get_dim()

        return obs_space


@configclass
class CompositeTaskCfg(BaseTaskCfg):
    """Configuration for composite tasks."""

    mode: CompositionMode = CompositionMode.SEQUENTIAL
    """Composition mode: SEQUENTIAL (chained) or PARALLEL (simultaneous)."""

    subtask_weights: list[float] | None = None
    """Weights for each subtask's rewards. If None, uses equal weights.
    Only used in PARALLEL mode."""

    success_condition: ParallelSuccessCondition = ParallelSuccessCondition.ALL
    """Success condition for PARALLEL mode: ALL (AND) or ANY (OR).
    In SEQUENTIAL mode, success requires completing all subtasks in order."""

    include_phase_obs: bool = True
    """Whether to include subtask index as observation (SEQUENTIAL mode only)."""

    randomize_initial_step: bool = True
    """Whether to randomize the composite task step counter at reset to desynchronize episode endings."""

    initial_step_fraction_range: tuple[float, float] = (0.0, 1.0)
    """Range [min, max] for randomized initial composite step count as a fraction of episode length."""

    max_randomized_resets: int = 5
    """Maximum number of resets to randomize per environment. 0 means unlimited."""

    def get_subtask_cfgs(self) -> list["BaseTaskCfg"]:
        """Get list of subtask configurations.

        Override this method in subclasses to return the subtask configs.
        This is used for aggregating observation spaces.

        Returns:
            List of subtask configurations.
        """
        return []

    def get_aggregated_observation_space(self) -> dict[str, int | list[int]]:
        """Get aggregated observation space from this task and all subtasks.

        Recursively collects observation spaces from subtasks (for CompositeTaskCfg).
        Merges overlapping keys by taking the maximum dimension.

        Returns:
            Dictionary mapping observation names to dimensions.
        """
        obs_space = dict(self.observation_space)

        # Add phase observation if enabled (SEQUENTIAL mode)
        if self.mode == CompositionMode.SEQUENTIAL and self.include_phase_obs:
            obs_space["subtask_idx"] = 1

        # Recursively collect from subtasks
        for subtask_cfg in self.get_subtask_cfgs():
            if subtask_cfg is None:
                continue

            # Get subtask's observation space (recursively if it's also a CompositeTaskCfg)
            if hasattr(subtask_cfg, "get_aggregated_observation_space"):
                subtask_obs = subtask_cfg.get_aggregated_observation_space()
            else:
                subtask_obs = dict(subtask_cfg.observation_space)

            # Merge into our observation space
            for obs_name, obs_dim in subtask_obs.items():
                if obs_name in obs_space:
                    # Take maximum dimension if conflict
                    if obs_space[obs_name] != obs_dim:
                        existing_dim = obs_space[obs_name]
                        if isinstance(existing_dim, int) and isinstance(obs_dim, int):
                            obs_space[obs_name] = max(existing_dim, obs_dim)
                        else:
                            raise ValueError(
                                f"Observation {obs_name!r} has incompatible shapes: {existing_dim!r} and {obs_dim!r}."
                            )
                else:
                    obs_space[obs_name] = obs_dim

        return obs_space


class BaseTask:
    def __init__(self, cfg: BaseTaskCfg, env: "DirectRLEnv"):
        """Initialize the task.

        Args:
            cfg: Task configuration.
            env: Reference to the environment.
        """
        self.cfg = cfg
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        self.robot: Articulation = env.robot
        self.scene_manager: SceneManager = env.scene_manager

        # Task state buffers
        self._active_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._success_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._failure_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._progress_buf = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self._step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Metrics for logging
        self._metrics: dict[str, torch.Tensor] = {}

        # Initialize observation manager if configured (lazy init - features created later)
        if cfg.observation_manager is not None:
            self._observation_manager = ObservationManager(cfg.observation_manager, env, owner_task=self)
        else:
            self._observation_manager = None

    @property
    def task_name(self) -> str:
        """Return the task name."""
        return self.cfg.task_name

    @property
    def active_mask(self) -> torch.Tensor:
        """Return mask of environments where this task is active."""
        return self._active_mask

    @active_mask.setter
    def active_mask(self, value: torch.Tensor):
        """Set the active mask."""
        self._active_mask = value

    @property
    def progress(self) -> torch.Tensor:
        """Return progress buffer (0-1 range)."""
        return self._progress_buf

    @property
    def success(self) -> torch.Tensor:
        """Return success buffer."""
        return self._success_buf & self._active_mask

    @property
    def failure(self) -> torch.Tensor:
        """Return failure buffer."""
        return self._failure_buf & self._active_mask

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset task state for specified environments.

        Args:
            env_ids: Indices of environments to reset.
            reset_robot_scene: If True, also reset robot and scene (only for active task).
        """
        if len(env_ids) == 0:
            return

        self._success_buf[env_ids] = False
        self._failure_buf[env_ids] = False
        self._progress_buf[env_ids] = 0.0
        self._step_count[env_ids] = 0

        if self._observation_manager is not None:
            if not self._observation_manager._initialized:
                self._observation_manager.initialize()
            self._observation_manager.reset(env_ids)

        self._reset_impl(env_ids)
        self._reset_robot(env_ids)
        if self.scene_manager is not None:
            self._reset_scene(env_ids)

    def reset_internal(self, env_ids: torch.Tensor) -> None:
        """Reset only internal task state, skipping robot and scene reset.

        This is useful for sequential tasks where subsequent tasks should not
        reset the robot pose or object state established by previous tasks.
        """
        if len(env_ids) == 0:
            return

        self._success_buf[env_ids] = False
        self._failure_buf[env_ids] = False
        self._progress_buf[env_ids] = 0.0
        self._step_count[env_ids] = 0

        if self._observation_manager is not None:
            if not self._observation_manager._initialized:
                self._observation_manager.initialize()
            self._observation_manager.reset(env_ids)

        # Call task-specific reset (internal state only)
        self._reset_impl(env_ids)

    def inherit_state(self, predecessor: "BaseTask", env_ids: torch.Tensor) -> None:
        """Inherit state from a predecessor task.

        Override this method to copy relevant state (e.g., targets, object info)
        from the previous task in a sequence.

        Args:
            predecessor: The task instance that executed before this one.
            env_ids: Indices of environments to update.
        """
        pass

    def _reset_robot(self, env_ids):
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]
        root_state = self.robot.data.default_root_state[env_ids]
        root_state[:, :3] += self.env.terrain.env_origins[env_ids]

        self.robot.write_root_state_to_sim(root_state, env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

    def _reset_scene(self, env_ids):
        self.scene_manager.reset_scene(env_ids, visible_objects=self.cfg.movable_objects)

    def _reset_impl(self, env_ids: torch.Tensor) -> None:
        """Task-specific internal state reset implementation.

        Override this method to reset task-specific internal state
        (e.g., target velocities, goal positions, error buffers).

        Note: Robot and scene reset is handled by _reset_robot() and _reset_scene().

        Args:
            env_ids: Indices of environments to reset.
        """
        pass

    def compute(self, dt: float = 0.0) -> None:
        """Update task state after physics step.

        Args:
            dt: Time step duration.
        """
        active_ids = torch.where(self._active_mask)[0]

        # Increment step counter
        self._step_count[active_ids] += 1

        # Update progress
        self._progress_buf = self._step_count.float() / max(self.cfg.task_episode_length / dt, 1.0)

        # Call task-specific compute
        self._compute_impl(dt, active_ids)

    def _compute_impl(self, dt: float, active_ids: torch.Tensor) -> None:
        """Task-specific compute implementation.

        Override this method to update task state each step
        (e.g., compute tracking errors, check success conditions).

        Args:
            dt: Time step duration.
            active_ids: Indices of active environments.
        """
        pass

    def get_observations(self) -> dict[str, torch.Tensor]:
        """Get task observations with optional mask.

        Returns:
            Dictionary of observation tensors keyed by observation name.
            If include_observation_mask is True, also includes '{task_name}_obs_mask'.
        """
        # Get task-specific observations
        obs = self._get_observations_impl()

        masks = {}
        # Mask observations for inactive environments
        for name in obs:
            if not name.endswith("_mask"):
                active_mask = self._active_mask.view((self.num_envs,) + (1,) * (obs[name].ndim - 1))
                obs[name] = obs[name] * active_mask
                # Add observation mask if enabled
                if f"{name}_mask" not in obs and self.cfg.include_observation_mask:
                    masks[f"{name}_mask"] = self._active_mask.unsqueeze(-1)
                elif f"{name}_mask" in obs:
                    obs[f"{name}_mask"] *= self._active_mask.unsqueeze(-1)
        obs.update(masks)

        return obs

    def _get_observations_impl(self) -> dict[str, torch.Tensor]:
        """Task-specific observation computation.

        By default, uses ObservationManager if configured. Override this method
        to compute task-specific observations or extend the base implementation.

        Returns:
            Dictionary of observation tensors.
        """
        if self._observation_manager is not None:
            # Lazy initialization - create features on first call
            if not self._observation_manager._initialized:
                self._observation_manager.initialize()
            return self._observation_manager.compute()
        return {}

    def get_rewards(self, dt: float | None = None) -> dict[str, torch.Tensor]:
        """Get task rewards.

        Args:
            dt: Time step duration for reward scaling. If None, uses env.step_dt.

        Returns:
            Dictionary of reward tensors keyed by reward name.
        """
        rewards = {}

        # Get step_dt for reward scaling (consistent with UnitreeG1TrackingV0Env)
        step_dt = dt if dt is not None else getattr(self.env, "step_dt", 1.0)

        # Get task-specific rewards (can override/extend composer rewards)
        task_rewards = self._get_rewards_impl()

        # Apply reward weights, step_dt scaling, and task prefix
        for name, reward in task_rewards.items():
            weight = self.cfg.rewards_weights.get(name, 1.0)
            rewards[f"{self.task_name}/{name}"] = reward * weight * step_dt * self._active_mask

        return rewards

    def _get_rewards_impl(self) -> dict[str, torch.Tensor]:
        """Task-specific reward computation.

        Override this method to add custom rewards beyond those
        from the reward composer.

        Returns:
            Dictionary of reward tensors.
        """
        return {}

    # =========================================================================
    # Common Penalty Rewards (available to all tasks)
    # =========================================================================

    def _compute_action_rate_l2(self, max_penalty: float = 50.0) -> torch.Tensor:
        """Compute action rate L2 penalty.

        Args:
            max_penalty: Maximum penalty value to clamp to (prevents reward explosion).

        Returns:
            Action rate L2 penalty for each environment, bounded to [0, max_penalty].
        """
        if hasattr(self.env, "_actions") and hasattr(self.env, "_previous_actions"):
            action_diff = self.env._actions - self.env._previous_actions
            penalty = torch.sum(action_diff**2, dim=-1)
            return torch.clamp(penalty, min=0.0, max=max_penalty)
        return torch.zeros(self.num_envs, device=self.device)

    def _clamp_distance_improvement(
        self, distance_improvement: torch.Tensor, min_value: float | None = None
    ) -> torch.Tensor:
        """Clamp per-step distance improvement to avoid reward spikes.

        Args:
            distance_improvement: Distance delta reward tensor.
            min_value: Optional lower bound. When omitted, uses symmetric clamping
                to ``[-max_distance_improvement, max_distance_improvement]``.

        Returns:
            Clamped distance improvement tensor.
        """
        max_improvement = self.cfg.max_distance_improvement
        min_clamp = -max_improvement if min_value is None else min_value
        return torch.clamp(distance_improvement, min=min_clamp, max=max_improvement)

    def _compute_joint_limit_penalty(self, margin: float = 0.1) -> torch.Tensor:
        """Compute joint limit penalty.

        Args:
            margin: Safety margin from joint limits (radians).

        Returns:
            Joint limit penalty for each environment.
        """
        joint_pos = self.robot.data.joint_pos
        joint_limits_low = self.robot.data.soft_joint_pos_limits[..., 0]
        joint_limits_high = self.robot.data.soft_joint_pos_limits[..., 1]

        # Penalty for being close to limits
        # Clamp violations to prevent extreme values from simulation instability (e.g., joint explosion)
        low_violation = torch.clamp(joint_limits_low + margin - joint_pos, min=0.0, max=1.0)
        high_violation = torch.clamp(joint_pos - joint_limits_high + margin, min=0.0, max=1.0)
        return torch.sum(low_violation**2 + high_violation**2, dim=-1)

    def _compute_undesired_contacts(self, force_threshold: float = 1.0) -> torch.Tensor:
        """Compute undesired contacts penalty.

        Args:
            force_threshold: Force threshold for detecting contact (N).

        Returns:
            Undesired contacts penalty (1.0 if contact, 0.0 otherwise).
        """
        if hasattr(self.env, "contact_sensor") and hasattr(self.env, "_noncontact_ids"):
            contact_forces = self.env.contact_sensor.data.net_forces_w_history
            noncontact_forces = contact_forces[:, :, self.env._noncontact_ids, :]
            return (torch.norm(noncontact_forces, dim=-1).max(dim=-1)[0].max(dim=-1)[0] > force_threshold).float()
        return torch.zeros(self.num_envs, device=self.device)

    def _compute_energy_cost(self) -> torch.Tensor:
        """Compute energy cost penalty as mechanical power.

        Returns:
            Energy cost penalty: sum of |torque * joint_velocity| across all joints.
            Units: Watts (N·m/s). Accurately captures work done regardless of motion direction.
        """
        torques = self.robot.data.applied_torque  # (N, num_joints)
        joint_vel = self.robot.data.joint_vel  # (N, num_joints)
        energy_cost = torch.sum(torch.abs(torques * joint_vel), dim=1)
        return torch.clamp(energy_cost, min=0.0, max=self.cfg.max_energy_cost)

    def _get_common_penalties(self) -> dict[str, torch.Tensor]:
        """Get all common penalty rewards.

        Convenience method to get action_rate_l2, joint_limit, and undesired_contacts
        penalties in one call. Tasks can merge this into their rewards dict.

        Returns:
            Dictionary with common penalty rewards.
        """
        return {
            "action_rate_l2": self._compute_action_rate_l2(),
            "joint_limit": self._compute_joint_limit_penalty(),
            "undesired_contacts": self._compute_undesired_contacts(),
            "energy_cost": self._compute_energy_cost(),
        }

    def get_terminations(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get termination signals.

        Returns:
            Tuple of (terminated, truncated) boolean tensors.
            - terminated: True if task failed (e.g., robot fell, object dropped)
                          OR task succeeded (episode complete)
            - truncated: True if task timed out
        """
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Check timeout from step count
        timeout = self._step_count >= (self.cfg.task_episode_length / self.env.step_dt)
        truncated = truncated | timeout

        # Include failure as termination (robot fell, object dropped, etc.)
        terminated = terminated | self._failure_buf

        # Include success as timeout (task completed successfully)
        truncated = truncated | self._success_buf

        # Mask for inactive environments
        terminated = terminated & self._active_mask
        truncated = truncated & self._active_mask

        return terminated, truncated

    def get_success(self) -> torch.Tensor:
        """Get success signals.

        Returns:
            Boolean tensor indicating success for each environment.
        """
        return self._success_buf & self._active_mask

    def get_timeout(self) -> torch.Tensor:
        """Get pure timeout signals.

        Returns:
            Boolean tensor indicating environments that timed out without also
            being marked as success or failure.
        """
        timeout = self._step_count >= (self.cfg.task_episode_length / self.env.step_dt)
        timeout &= ~(self._success_buf | self._failure_buf)
        return timeout & self._active_mask

    def get_metrics(self, env_ids: torch.Tensor | None = None) -> dict[str, float]:
        """Get task metrics for logging.

        Args:
            env_ids: Optional environment indices to compute metrics for.
                     If None, computes metrics across all active environments.
                     If provided, computes episode-level metrics only for those envs.

        Returns:
            Dictionary of metric values.
        """
        if env_ids is not None:
            # Episode-level metrics: only for specified env_ids that are active for this task
            if len(env_ids) == 0:
                return {}
            metrics = {
                f"{self.task_name}/success_rate": (self._success_buf[env_ids] & ~self._failure_buf[env_ids])
                .float()
                .mean()
                .item(),
                f"{self.task_name}/failure_rate": self._failure_buf[env_ids].float().mean().item(),
            }
            # Add task-specific metrics
            for name, value in self._metrics.items():
                if isinstance(value, torch.Tensor):
                    metrics[f"{self.task_name}/{name}"] = value[env_ids].mean().item()
                else:
                    metrics[f"{self.task_name}/{name}"] = value
        else:
            # Instantaneous metrics: across all active environments
            active_count = self._active_mask.sum().item()
            if active_count == 0:
                return {}
            metrics = {
                f"{self.task_name}/progress": self._progress_buf[self._active_mask].mean().item(),
            }
            # Add task-specific metrics
            for name, value in self._metrics.items():
                if isinstance(value, torch.Tensor):
                    metrics[f"{self.task_name}/{name}"] = value[self._active_mask].mean().item()
                else:
                    metrics[f"{self.task_name}/{name}"] = value

        return metrics

    def get_episode_success_counts(self, env_ids: torch.Tensor) -> dict[str, tuple[int, int]]:
        """Return success numerators and denominators for completed episodes."""
        count = len(env_ids)
        if count == 0:
            return {}
        success_count = torch.count_nonzero(self._success_buf[env_ids] & ~self._failure_buf[env_ids]).item()
        return {f"{self.task_name}/success_rate": (success_count, count)}

    def setup_visualizer(self) -> None:
        """Setup visualizer for the task."""
        if self.cfg.visualizer_cfg is None:
            self.visualizer = None
        else:
            self.visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
            self.visualizer.set_visibility(True)

        # Setup observation manager visualizers
        if self._observation_manager is not None:
            # Lazy initialization - create features on first call
            if not self._observation_manager._initialized:
                self._observation_manager.initialize()
            self._observation_manager.set_debug_vis(True)

    def visualize(self) -> None:
        """Update visualizations for the task.

        Override this method to update any visualization markers.
        """
        # Visualize observation manager features
        if self._observation_manager is not None and self._observation_manager._initialized:
            self._observation_manager.visualize()

    def set_visibility(self, visible: bool) -> None:
        """Set visibility of target visualizer."""
        if self.visualizer is not None:
            self.visualizer.set_visibility(visible)
        # Set observation manager visibility
        if self._observation_manager is not None:
            self._observation_manager.set_debug_vis(visible)


class CompositeTask(BaseTask):
    """A task composed of multiple subtasks.

    Supports two composition modes:
    - SEQUENTIAL: Tasks execute one after another (chained long-horizon task)
    - PARALLEL: Tasks execute simultaneously (multi-objective task)

    Sequential Mode:
        - Subtask index advances on success
        - Only current subtask is active per environment
        - Composite success = last subtask success
        - Use case: Pick → Place, Approach → Grasp → Lift

    Parallel Mode:
        - All subtasks are active simultaneously
        - All observations are concatenated (not masked)
        - Rewards aggregated with configurable weights
        - Success condition: ALL (AND) or ANY (OR)
        - Use case: Walk + Carry Object, Balance + Reach Target
    """

    cfg: CompositeTaskCfg

    def __init__(
        self,
        cfg: CompositeTaskCfg,
        env: "DirectRLEnv",
        subtasks: list[BaseTask],
    ):
        """Initialize composite task.

        Args:
            cfg: Composite task configuration.
            env: Reference to the environment.
            subtasks: List of subtasks to compose.
        """
        super().__init__(cfg, env)

        self.subtasks = subtasks
        self.num_subtasks = len(subtasks)
        self.mode = cfg.mode

        # Subtask weights for reward aggregation (parallel mode)
        if cfg.subtask_weights is not None:
            assert len(cfg.subtask_weights) == self.num_subtasks, (
                f"subtask_weights length ({len(cfg.subtask_weights)}) must match "
                f"number of subtasks ({self.num_subtasks})"
            )
            self._subtask_weights = torch.tensor(cfg.subtask_weights, device=self.device)
        else:
            # Equal weights
            self._subtask_weights = torch.ones(self.num_subtasks, device=self.device) / self.num_subtasks

        # Current subtask index for each environment (sequential mode only)
        self._current_subtask_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Track which phase was just completed this step (for sparse bonus rewards)
        # -1 means no phase completed this step, 0 = first subtask completed, etc.
        self._phase_just_completed = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)

        # Subtask success tracking (parallel mode)
        self._subtask_success = torch.zeros(self.num_envs, self.num_subtasks, dtype=torch.bool, device=self.device)

        # Counter for composite resets per environment (for initial step randomization)
        self._reset_counts = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def get_observations(self) -> dict[str, torch.Tensor]:
        """Get composite task observations.

        All subtasks contribute observations (summed for overlapping keys).
        CompositeTask's active_mask is applied to final values.
        """
        obs = self._get_observations_impl()

        # Apply CompositeTask's active_mask and generate masks
        masks = {}
        for name in obs:
            if not name.endswith("_mask"):
                active_mask = self._active_mask.view((self.num_envs,) + (1,) * (obs[name].ndim - 1))
                obs[name] = obs[name] * active_mask
                if f"{name}_mask" not in obs and self.cfg.include_observation_mask:
                    masks[f"{name}_mask"] = self._active_mask.unsqueeze(-1)
                elif f"{name}_mask" in obs:
                    obs[f"{name}_mask"] *= self._active_mask.unsqueeze(-1)
        obs.update(masks)

        return obs

    def _reset_impl(self, env_ids: torch.Tensor, *, inherit_subtask_state: bool = True) -> None:
        """Reset composite task internal state.

        Called by:
        - reset(): before robot/scene reset
        - reset_internal(): when this composite is a subtask of another composite

        Resets subtask indices, success tracking, and all subtasks' internal state.
        Successor tasks can defer inheritance until their phase becomes active.
        Does NOT reset robot/scene (that's handled by reset() at composite level).
        """
        self._reset_counts[env_ids] += 1

        if self.cfg.randomize_initial_step:
            limit = self.cfg.max_randomized_resets
            should_randomize = torch.ones_like(env_ids, dtype=torch.bool)
            if limit > 0:
                should_randomize = self._reset_counts[env_ids] <= limit

            if torch.any(should_randomize):
                randomize_ids = env_ids[should_randomize]
                max_steps = self.cfg.task_episode_length / self.env.step_dt
                frac_min, frac_max = self.cfg.initial_step_fraction_range
                fractions = torch.empty(len(randomize_ids), device=self.device).uniform_(frac_min, frac_max)
                self._step_count[randomize_ids] = (fractions * max_steps).long()

        # Reset subtask index (sequential mode)
        self._current_subtask_idx[env_ids] = 0

        # Reset subtask success tracking (parallel mode)
        self._subtask_success[env_ids] = False

        # Reset all subtasks' internal state (no robot/scene reset)
        for i, subtask in enumerate(self.subtasks):
            subtask.reset_internal(env_ids)
            if inherit_subtask_state and self.mode == CompositionMode.SEQUENTIAL and i > 0:
                subtask.inherit_state(self.subtasks[i - 1], env_ids)

        # Update active masks based on mode
        self._update_subtask_masks(env_ids)

    def _reset_robot(self, env_ids: torch.Tensor) -> None:
        """Delegate robot reset to first subtask (sequential) or base class (parallel).

        In SEQUENTIAL mode, the first subtask defines the initial robot state.
        Subsequent subtasks inherit this state via inherit_state().
        """
        if self.mode == CompositionMode.SEQUENTIAL and len(self.subtasks) > 0:
            self.subtasks[0]._reset_robot(env_ids)
        else:
            super()._reset_robot(env_ids)

    def _reset_scene(self, env_ids: torch.Tensor) -> None:
        """Delegate scene reset to first subtask (sequential) or base class (parallel).

        In SEQUENTIAL mode, the first subtask defines the initial scene state
        (e.g., object spawning position). Subsequent subtasks use this state.
        """
        if self.mode == CompositionMode.SEQUENTIAL and len(self.subtasks) > 0:
            self.subtasks[0]._reset_scene(env_ids)
        else:
            super()._reset_scene(env_ids)

    def _update_subtask_masks(self, env_ids: torch.Tensor | None = None) -> None:
        """Update active masks for subtasks based on composition mode."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        if self.mode == CompositionMode.SEQUENTIAL:
            # Only current subtask is active
            for i, subtask in enumerate(self.subtasks):
                is_current = self._current_subtask_idx[env_ids] == i
                subtask.active_mask[env_ids] = is_current & self._active_mask[env_ids]
        else:  # PARALLEL
            # All subtasks are active
            for subtask in self.subtasks:
                subtask.active_mask[env_ids] = self._active_mask[env_ids].clone()

    def _compute_impl(self, dt: float, active_ids: torch.Tensor) -> None:
        """Update composite task state based on composition mode."""
        # Reset phase completion tracking at start of each step
        self._phase_just_completed[:] = -1

        # Compute all subtasks
        for subtask in self.subtasks:
            subtask.compute(dt)

        if self.mode == CompositionMode.SEQUENTIAL:
            self._compute_sequential(active_ids)
        else:  # PARALLEL
            self._compute_parallel(active_ids)

        # Update subtask masks
        self._update_subtask_masks()

    def _compute_sequential(self, active_ids: torch.Tensor) -> None:
        """Sequential mode: advance through subtasks on success."""
        # Check for subtask completion and advance
        for i, subtask in enumerate(self.subtasks):
            # Find environments at this subtask that succeeded
            at_subtask = self._current_subtask_idx == i
            subtask_success = subtask.success & (~subtask.failure) & at_subtask

            if subtask_success.any():
                advance_ids = torch.where(subtask_success)[0]

                # Mark phase completion for sparse bonus rewards
                self._phase_just_completed[advance_ids] = i

                if i < self.num_subtasks - 1:
                    # Advance to next subtask
                    self._current_subtask_idx[advance_ids] = i + 1

                    # Initialize next subtask with inheritance
                    next_subtask = self.subtasks[i + 1]
                    next_subtask.reset_internal(advance_ids)
                    next_subtask.inherit_state(subtask, advance_ids)
                else:
                    # Last subtask success → composite success
                    self._success_buf[advance_ids] = True

        # Check for subtask failure (any failure → composite failure)
        for subtask in self.subtasks:
            self._failure_buf = self._failure_buf | subtask.failure

        self._success_buf &= ~self._failure_buf

        # Update progress: (subtask_idx + subtask_progress) / num_subtasks
        for i, subtask in enumerate(self.subtasks):
            at_subtask = self._current_subtask_idx == i
            base_progress = i / self.num_subtasks
            subtask_contrib = subtask.progress / self.num_subtasks
            self._progress_buf[at_subtask] = base_progress + subtask_contrib[at_subtask]

    def _compute_parallel(self, active_ids: torch.Tensor) -> None:
        """Parallel mode: all subtasks execute simultaneously."""
        # Track individual subtask success
        for i, subtask in enumerate(self.subtasks):
            self._subtask_success[:, i] = subtask.success & (~subtask.failure)

        # Check composite success based on condition
        if self.cfg.success_condition == ParallelSuccessCondition.ALL:
            # All subtasks must succeed (AND)
            all_success = self._subtask_success.all(dim=1)
            self._success_buf = all_success & self._active_mask
        else:  # ANY
            # Any subtask success (OR)
            any_success = self._subtask_success.any(dim=1)
            self._success_buf = any_success & self._active_mask

        # Any subtask failure → composite failure
        for subtask in self.subtasks:
            self._failure_buf = self._failure_buf | subtask.failure

        self._success_buf &= ~self._failure_buf

        # Progress: average of subtask progress (weighted)
        weighted_progress = torch.zeros(self.num_envs, device=self.device)
        for i, subtask in enumerate(self.subtasks):
            weighted_progress += subtask.progress * self._subtask_weights[i]
        self._progress_buf = weighted_progress

    def _get_observations_impl(self) -> dict[str, torch.Tensor]:
        """Get observations from all subtasks.

        Each subtask's observations are masked by its active_mask via get_observations(),
        then merged (summed). Inactive subtasks contribute zeros.

        For SEQUENTIAL mode: phase index is added as observation.
        For PARALLEL mode: subtask success status is added as observation.
        """
        obs = {}

        # Collect observations from all subtasks (masked by subtask active_mask)
        for subtask in self.subtasks:
            subtask_obs = subtask.get_observations()  # Already masked by subtask.active_mask

            for name, value in subtask_obs.items():
                if name in obs:
                    # Merge observations with same key (sum)
                    obs[name] = obs[name] + value
                else:
                    obs[name] = value
                # if not name.endswith("_mask"):
                #     if name in obs:
                #         # Merge observations with same key (sum)
                #         obs[name] = obs[name] + value
                #     else:
                #         obs[name] = value
                # else:
                #     obs[name] = value  # Keep masks separate

        # Mode-specific additions
        if self.mode == CompositionMode.SEQUENTIAL:
            # Add current subtask index as observation
            if self.cfg.include_phase_obs:
                obs["subtask_idx"] = self._current_subtask_idx.unsqueeze(-1)
        else:  # PARALLEL
            pass

        return obs

    def get_rewards(self, dt: float | None = None) -> dict[str, torch.Tensor]:
        """Get composite task rewards.

        Overrides BaseTask.get_rewards() to avoid double scaling subtask rewards.
        Subtask rewards are already scaled by step_dt in their own get_rewards().

        Args:
            dt: Time step duration for reward scaling.

        Returns:
            Dictionary of reward tensors.
        """
        rewards = {}
        step_dt = dt if dt is not None else getattr(self.env, "step_dt", 1.0)

        if self.mode == CompositionMode.SEQUENTIAL:
            # Collect subtask rewards (already scaled by step_dt)
            for subtask in self.subtasks:
                subtask_rewards = subtask.get_rewards(dt=dt)
                rewards.update(subtask_rewards)

            # Add phase progress reward (needs scaling)
            weight = self.cfg.rewards_weights.get("phase_progress", 1.0)
            rewards[f"{self.task_name}/phase_progress"] = self._progress_buf * weight * step_dt

            # Add sparse phase completion bonuses (one-time rewards when phase completes)
            for phase_idx in range(self.num_subtasks):
                bonus_key = f"phase_{phase_idx}_complete_bonus"
                weight = self.cfg.rewards_weights.get(bonus_key, 0.0)
                if weight != 0.0:
                    # Give bonus only on the single timestep when phase completes
                    just_completed = (self._phase_just_completed == phase_idx).float()
                    rewards[f"{self.task_name}/{bonus_key}"] = just_completed * weight
        else:  # PARALLEL
            # Collect subtask rewards with additional weighting
            for i, subtask in enumerate(self.subtasks):
                subtask_weight = self._subtask_weights[i]
                subtask_rewards = subtask.get_rewards(dt=dt)
                for name, value in subtask_rewards.items():
                    # Apply subtask weight (step_dt already applied)
                    rewards[name] = value * subtask_weight

            # Add weighted progress reward (needs scaling)
            weight = self.cfg.rewards_weights.get("weighted_progress", 1.0)
            rewards[f"{self.task_name}/weighted_progress"] = self._progress_buf * weight * step_dt

        # Mask rewards for inactive environments
        for name in rewards:
            rewards[name] = rewards[name] * self._active_mask

        return rewards

    def get_metrics(self, env_ids: torch.Tensor | None = None) -> dict[str, float]:
        """Get metrics from composite task and subtasks.

        Args:
            env_ids: Optional environment indices to compute metrics for.
                     If None, computes metrics across all active environments.
                     If provided, computes episode-level metrics only for those envs.
        """
        metrics = super().get_metrics(env_ids=env_ids)

        # Add subtask-specific metrics
        if env_ids is None or self.mode == CompositionMode.PARALLEL:
            for subtask in self.subtasks:
                metrics.update(subtask.get_metrics(env_ids=env_ids))
        else:
            for i, subtask in enumerate(self.subtasks):
                phase_env_ids = env_ids[self._current_subtask_idx[env_ids] == i]
                if len(phase_env_ids) > 0:
                    metrics.update(subtask.get_metrics(env_ids=phase_env_ids))
                # Raw child flags at the terminal phase do not measure whether an
                # episode passed earlier phases. Replace them with phase history.
                metrics.pop(f"{subtask.task_name}/success_rate", None)
            for name, (total, count) in self._get_sequential_success_counts(env_ids).items():
                if count > 0:
                    metrics[name] = total / count

        if env_ids is not None:
            # Episode-level metrics: only for specified env_ids
            if len(env_ids) == 0:
                return metrics

            if self.mode == CompositionMode.SEQUENTIAL:
                # Add phase distribution for filtered envs
                for i in range(self.num_subtasks):
                    at_phase = self._current_subtask_idx[env_ids] == i
                    if at_phase.any():
                        metrics[f"{self.task_name}/phase_{i}_ratio"] = at_phase.float().mean().item()
                    else:
                        metrics[f"{self.task_name}/phase_{i}_ratio"] = 0.0
            else:  # PARALLEL
                # Add individual subtask success rates for filtered envs
                for i, subtask in enumerate(self.subtasks):
                    if len(env_ids) > 0:
                        success_rate = self._subtask_success[env_ids, i].float().mean().item()
                        metrics[f"{self.task_name}/{subtask.task_name}_success_rate"] = success_rate
                    else:
                        metrics[f"{self.task_name}/{subtask.task_name}_success_rate"] = 0.0
        else:
            # Instantaneous metrics: across all active environments
            if self.mode == CompositionMode.SEQUENTIAL:
                # Add phase distribution
                for i in range(self.num_subtasks):
                    at_phase = (self._current_subtask_idx == i) & self._active_mask
                    if at_phase.any():
                        metrics[f"{self.task_name}/phase_{i}_ratio"] = at_phase.float().mean().item()
                    else:
                        metrics[f"{self.task_name}/phase_{i}_ratio"] = 0.0
            else:  # PARALLEL
                # Add individual subtask success rates
                for i, subtask in enumerate(self.subtasks):
                    active_mask = self._active_mask
                    if active_mask.any():
                        success_rate = self._subtask_success[:, i][active_mask].float().mean().item()
                        metrics[f"{self.task_name}/{subtask.task_name}_success_rate"] = success_rate
                    else:
                        metrics[f"{self.task_name}/{subtask.task_name}_success_rate"] = 0.0

        return metrics

    def _get_sequential_success_counts(self, env_ids: torch.Tensor) -> dict[str, tuple[int, int]]:
        """Count phase completion among finished episodes, including earlier phases.

        success_rate is conditional on reaching the phase. completion_rate uses all
        finished episodes, so the final phase's completion_rate equals task SR.
        Unreached phases have no success_rate sample, rather than a false zero.
        """
        count = len(env_ids)
        if count == 0:
            return {}
        metrics = {}
        phase = self._current_subtask_idx[env_ids]
        for i, subtask in enumerate(self.subtasks):
            reached_count = torch.count_nonzero(phase >= i).item()
            passed = phase > i
            if i == self.num_subtasks - 1:
                passed = self._success_buf[env_ids] & ~self._failure_buf[env_ids]
            success_count = torch.count_nonzero(passed).item()
            prefix = subtask.task_name
            metrics.update(
                {
                    f"{prefix}/success_rate": (success_count, reached_count),
                    f"{prefix}/completion_rate": (success_count, count),
                }
            )
        return metrics

    def get_episode_success_counts(self, env_ids: torch.Tensor) -> dict[str, tuple[int, int]]:
        """Collect exact counts for task and phase success rates."""
        metrics = super().get_episode_success_counts(env_ids)
        if len(env_ids) == 0:
            return metrics
        if self.mode == CompositionMode.SEQUENTIAL:
            metrics.update(self._get_sequential_success_counts(env_ids))
        else:
            for i, subtask in enumerate(self.subtasks):
                metrics.update(subtask.get_episode_success_counts(env_ids))
                success_count = torch.count_nonzero(self._subtask_success[env_ids, i]).item()
                metrics[f"{self.task_name}/{subtask.task_name}_success_rate"] = (success_count, len(env_ids))
        return metrics

    def setup_visualizer(self) -> None:
        """Setup visualizers for composite task and all subtasks."""
        super().setup_visualizer()
        for subtask in self.subtasks:
            subtask.setup_visualizer()

    def visualize(self) -> None:
        """Update visualizations for composite task and all subtasks."""
        super().visualize()
        for subtask in self.subtasks:
            subtask.visualize()

    def set_visibility(self, visible: bool) -> None:
        """Set visibility for composite task and all subtasks."""
        super().set_visibility(visible)
        for subtask in self.subtasks:
            subtask.set_visibility(visible)
