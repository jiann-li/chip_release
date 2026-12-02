"""Scene navigation task for multi-task environments.

Tasks:
- SceneNavigationTask: Navigate to target locations in a loaded scene.

This task loads scene occupancy grids, converts them to height maps,
and rewards the robot for reaching targets while avoiding obstacles.
"""

from collections import OrderedDict
from dataclasses import field
from typing import Optional, Tuple

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz

from chip.env.tasks.mdp.observations import (
    ObservationManagerCfg,
    SceneHeightmapFeatureCfg,
    TargetLocationFeatureCfg,
)
from chip.utils.planning import BatchedValueIterationPlanner

from .base_task import BaseTask, BaseTaskCfg


@configclass
class SceneNavigationTaskCfg(BaseTaskCfg):
    """Configuration for scene navigation task.

    Uses ObservationManager with SceneHeightmapFeature and TargetLocationFeature.
    """

    task_name: str = "scene_navigation"

    collision_body_names: list[str] = [
        ".*_ankle_roll_link",
        ".*_knee_link",
        ".*_wrist_yaw_link",
    ]
    contact_body_names: list[str] = [
        ".*_ankle_roll_link",
    ]  # only feet links

    # Episode length (in seconds)
    task_episode_length: float = 15.0
    """Episode length in seconds."""

    # Target Configuration
    target_height_offset: float = 0.0
    """Height offset for target relative to floor."""

    # Sampling Configuration
    start_clearance_radius: float = 0.3
    """Minimum clearance from obstacles when sampling start positions [m]."""

    goal_clearance_radius: float = 0.15
    """Minimum clearance from obstacles when sampling goal positions [m].
    Can be smaller than start_clearance_radius to allow goals closer to obstacles."""

    min_goal_distance: float = 1.5
    """Minimum distance between start and goal positions [m]."""

    max_goal_distance: float = 3.0
    """Maximum distance between start and goal positions [m]."""

    # Debug/Hardcoded positions
    fixed_start_pos: list[list[float]] | None = None
    """List of fixed start positions [x, y, z] to cycle through. Z is optional (0.0 used if omitted)."""

    fixed_start_yaw: list[float] | None = None
    """List of fixed start yaw angles in radians to cycle through when spawning the robot."""

    fixed_target_pos: list[list[float]] | None = None
    """List of fixed target positions [x, y, z] to cycle through. Z is optional (0.0 used if omitted)."""

    start_goal_sampling_mode: str = "sample"
    """How reset start/goal positions are sourced.

    Supported values:
    - ``sample``: sample both start and goal from the scene manager
    - ``fixed``: use ``fixed_start_pos`` and ``fixed_target_pos``
    """

    # Success criteria
    position_threshold: float = 0.1
    """Distance threshold for position success [m]."""

    success_dwell_time: float = 2.5
    """Time (in seconds) the agent must stay within position_threshold to succeed.

    Set to zero to disable accumulation while retaining the instantaneous
    position, velocity, posture, and collision success gates.
    """

    # Collision Force Threshold
    collision_force_threshold: float = 10.0
    """Threshold for contact forces to be considered a collision [N]."""

    terminate_on_collision: bool = True
    """Whether to terminate the episode upon collision."""

    enable_geo_collision: bool = True
    """Whether to enable geometric (occupancy/heightmap) collision detection."""

    enable_phys_collision: bool = True
    """Whether to enable physics (contact force) collision detection."""

    collision_termination_steps: int = 10
    """Number of consecutive collision steps required to trigger termination."""

    # Episode randomization
    randomize_initial_step: bool = True
    """Whether to randomize initial step count to desynchronize episode endings."""

    initial_step_fraction_range: tuple[float, float] = (0.0, 1.0)
    """Range [min, max] for initial step count as fraction of episode length."""

    max_randomized_resets: int = 1
    """Maximum number of resets to randomize per environment. 0 means unlimited."""

    randomize_scene_on_reset: bool = True
    """Whether resetting environments are reassigned to randomly sampled scenes.

    Disable this for deterministic evaluation to preserve the scene manager
    round-robin environment assignment.
    """

    # Velocity constraints
    max_linear_velocity: float = 1.2
    """Maximum allowed linear velocity [m/s]. Penalty applied when exceeded."""

    # Standing-still condition (near goal)
    max_standing_velocity: float = 0.3
    """Maximum XY velocity [m/s] to be considered standing still (gates dwell and stillness reward)."""

    standing_posture_threshold: float = 0.5
    """Maximum L2 joint deviation from default pose [rad] to be considered in good posture (gates dwell)."""

    success_requires_good_posture: bool = False
    """Whether success dwell accumulation requires good posture.
    Disabled by default so navigation success focuses on reaching and stabilizing at the target."""

    success_requires_collision_free: bool = True
    """Whether active collision immediately blocks success and dwell accumulation."""

    reset_dwell_on_gate_violation: bool = False
    """Whether to fully reset dwell time on stillness/posture gate violations.
    When False, dwell time only resets when leaving the target region or entering collision."""

    stillness_velocity_scale: float = 0.3
    """Exponential decay scale for the velocity term of the stillness reward."""

    stillness_posture_scale: float = 0.5
    """Exponential decay scale for the posture deviation term of the stillness reward."""

    enable_observation_augmentation: bool = True
    """Whether to enable scene-navigation observation augmentation/noise.
    When False, task-level feature masking, estimator-pose usage, and feature noise/dropout are disabled."""

    obs_heightmap_mask_prob: float = 0.1
    """Feature-level masking probability for the local heightmap observation."""

    obs_heightmap_use_estimated_robot_pose: bool = True
    """Whether to use the noisy estimated robot pose when sampling local heightmaps."""

    obs_heightmap_noise_std: float = 0.03
    """Gaussian noise standard deviation for local heightmap values."""

    obs_heightmap_dropout_prob: float = 0.08
    """Per-cell dropout probability for the local heightmap observation."""

    obs_heightmap_dropout_value: float = -1.0
    """Value used when heightmap cells are dropped out."""

    obs_heightmap_vertical_bias_range: tuple[float, float] = (-0.03, 0.03)
    """Per-step vertical bias range applied to the whole local heightmap."""

    obs_target_mask_prob: float = 0.05
    """Feature-level masking probability for the target-location observation."""

    obs_target_use_estimated_robot_pose: bool = True
    """Whether to use the noisy estimated robot pose when building target observations."""

    obs_target_pos_noise_std: float = 0.05
    """Gaussian noise standard deviation for local target position observations."""

    # Composite task integration flags
    skip_internal_sampling: bool = False
    """If True, skip scene assignment and position sampling in _reset_impl.
    Used when parent composite task handles coordinated sampling."""

    # Path planning configuration
    enable_path_planning: bool = True
    """Whether to compute paths from start to goal during reset."""

    path_planning_max_iters: int = 200
    """Maximum iterations for value iteration path planner."""

    path_planning_max_length: int = 300
    """Maximum number of waypoints to store per path."""

    path_planning_clearance: Optional[float] = 0.1
    """Clearance radius for path planning traversability. If None, uses start_clearance_radius."""

    enable_path_visualization: bool = True
    """Whether to visualize planned paths when path planning is enabled."""

    path_visualizer_color: tuple[float, float, float] = (0.0, 0.8, 1.0)
    """Color for path waypoint markers (RGB, 0-1 range)."""

    path_visualizer_radius: float = 0.03
    """Radius of path waypoint spheres."""

    enable_debug_plot: bool = False
    """Whether to save 2D debug plots of the planned paths to outputs/debug_plots."""

    # Rewards
    rewards_weights: OrderedDict[str, float] = field(
        default_factory=lambda: OrderedDict(
            position_tracking=4.0,
            distance_improvement=2.0,
            collision=-10.0,  # Penalty for hitting scene
            velocity_penalty=-10.0,  # Penalty for exceeding max velocity
            success=50.0,
            failure=-50.0,  # Penalty for failure (collision or falling)
            stillness_near_goal=2.0,
            action_rate_l2=-0.01,
            energy_cost=-0.0001,
            joint_limit=-0.1,
            undesired_contacts=-0.1,
        )
    )

    # Observation space (auto-populated from observation_manager)
    observation_space: dict[str, int] = field(default_factory=dict)

    # ObservationManager configuration with scene-based features
    observation_manager: ObservationManagerCfg = field(
        default_factory=lambda: ObservationManagerCfg(
            features=[
                SceneHeightmapFeatureCfg(
                    name="local_heightmap",
                    grid_size=(1.6, 1.6),
                    grid_resolution=0.1,
                    scale=1.0,
                    offset=(0.0, 0.0, 0.0),
                ),
                TargetLocationFeatureCfg(
                    name="target_location",
                    include_z=False,
                    include_orientation=False,
                    scale=1.0,
                ),
            ]
        )
    )


class SceneNavigationTask(BaseTask):
    """
    Scene navigation task.

    Loads scene occupancy grids and generates navigation targets.
    Uses ObservationManager with SceneHeightmapFeature and TargetLocationFeature.
    """

    cfg: SceneNavigationTaskCfg

    def __init__(self, cfg: SceneNavigationTaskCfg, env):
        super().__init__(cfg, env)

        self._configure_observation_augmentation()

        self._collision_body_ids, _ = self.robot.find_bodies(self.cfg.collision_body_names)
        self._contact_body_ids, _ = self.env.contact_sensor.find_bodies(self.cfg.contact_body_names)
        self._non_contact_body_ids = [i for i in range(self.robot.num_bodies) if i not in self._contact_body_ids]

        # Buffers for task state
        self.target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.target_yaw_w = torch.zeros(self.num_envs, 1, device=self.device)

        # Buffer to store start positions during reset
        self._reset_start_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._reset_start_yaw = torch.zeros(self.num_envs, device=self.device)

        # Additional buffers for rewards
        self.prev_dist = torch.zeros(self.num_envs, device=self.device)
        self.is_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_fallen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.collision_count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

        # Buffer to track time spent within success area
        self._in_target_time = torch.zeros(self.num_envs, device=self.device)

        # Counter for resets per environment
        self._reset_counts = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Path planning
        self._planner: Optional[BatchedValueIterationPlanner] = None
        if self.cfg.enable_path_planning:
            self._planner = BatchedValueIterationPlanner(
                device=self.device,
                max_iters=self.cfg.path_planning_max_iters,
                use_diagonal=True,
            )
            max_len = self.cfg.path_planning_max_length
            self.planned_paths_grid = torch.zeros(self.num_envs, max_len, 2, device=self.device, dtype=torch.long)
            self.planned_paths_world = torch.zeros(self.num_envs, max_len, 2, device=self.device, dtype=torch.float32)
            self.path_lengths = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Path visualization
        self._path_visualizer: Optional[VisualizationMarkers] = None

        self._observation_manager.initialize()

    def _configure_observation_augmentation(self) -> None:
        """Enable or disable observation augmentation for scene-navigation features."""
        if self.cfg.observation_manager is None:
            return

        enable_aug = self.cfg.enable_observation_augmentation

        for feature_cfg in self.cfg.observation_manager.features:
            if isinstance(feature_cfg, SceneHeightmapFeatureCfg):
                feature_cfg.mask_prob = self.cfg.obs_heightmap_mask_prob if enable_aug else 0.0
                feature_cfg.use_estimated_robot_pose = self.cfg.obs_heightmap_use_estimated_robot_pose and enable_aug
                feature_cfg.noise_std = self.cfg.obs_heightmap_noise_std if enable_aug else 0.0
                feature_cfg.dropout_prob = self.cfg.obs_heightmap_dropout_prob if enable_aug else 0.0
                feature_cfg.dropout_value = self.cfg.obs_heightmap_dropout_value
                feature_cfg.vertical_bias_range = (
                    self.cfg.obs_heightmap_vertical_bias_range if enable_aug else (0.0, 0.0)
                )

            elif isinstance(feature_cfg, TargetLocationFeatureCfg):
                feature_cfg.mask_prob = self.cfg.obs_target_mask_prob if enable_aug else 0.0
                feature_cfg.use_estimated_robot_pose = self.cfg.obs_target_use_estimated_robot_pose and enable_aug
                feature_cfg.pos_noise_std = self.cfg.obs_target_pos_noise_std if enable_aug else 0.0

    def _reset_impl(self, env_ids: torch.Tensor) -> None:
        """Reset task state."""
        # Increment reset counter
        self._reset_counts[env_ids] += 1

        # Randomize initial step count (if enabled and within limit)
        if self.cfg.randomize_initial_step:
            # Check limit if configured (0 is unlimited)
            limit = self.cfg.max_randomized_resets
            should_randomize = torch.ones_like(env_ids, dtype=torch.bool)
            if limit > 0:
                should_randomize = self._reset_counts[env_ids] <= limit

            if torch.any(should_randomize):
                # Only randomize for environments under the limit
                randomize_ids = env_ids[should_randomize]
                max_steps = self.cfg.task_episode_length / self.env.step_dt
                min_frac, max_frac = self.cfg.initial_step_fraction_range
                frac = torch.empty(len(randomize_ids), device=self.device).uniform_(min_frac, max_frac)
                self._step_count[randomize_ids] = (frac * max_steps).long()

        # Reset buffers
        self.is_collision[env_ids] = False
        self.is_fallen[env_ids] = False
        self.collision_count[env_ids] = 0
        self._in_target_time[env_ids] = 0.0
        self.prev_dist[env_ids] = 0.0  # Will be initialized properly in first _compute_impl

        # Skip internal sampling if parent composite handles it
        if self.cfg.skip_internal_sampling:
            return

        # Preserve the round-robin assignment during deterministic evaluation.
        if self.cfg.randomize_scene_on_reset:
            self.scene_manager.assign_scenes_to_envs(env_ids)

        start_pos = torch.zeros(len(env_ids), 3, device=self.device)
        target_pos = torch.zeros(len(env_ids), 3, device=self.device)

        sampling_mode = self.cfg.start_goal_sampling_mode
        if sampling_mode not in {"sample", "fixed"}:
            raise ValueError(
                f"Unsupported start_goal_sampling_mode: {sampling_mode}. Supported values are 'sample', 'fixed'."
            )

        fixed_start_pos = self.cfg.fixed_start_pos
        fixed_start_yaw = self.cfg.fixed_start_yaw
        fixed_target_pos = self.cfg.fixed_target_pos

        # Sample start positions: use fixed list if provided, otherwise sample
        if sampling_mode == "fixed":
            if fixed_start_pos is None or len(fixed_start_pos) == 0:
                raise ValueError(f"No fixed_start_pos available for start_goal_sampling_mode='{sampling_mode}'.")
            indices = torch.randint(0, len(fixed_start_pos), (len(env_ids),), device=self.device)
            fixed_starts = torch.tensor(fixed_start_pos, device=self.device, dtype=torch.float)
            start_pos = fixed_starts[indices]
            if fixed_start_yaw is not None and len(fixed_start_yaw) > 0:
                fixed_yaws = torch.tensor(fixed_start_yaw, device=self.device, dtype=torch.float)
                yaw_indices = indices % len(fixed_yaws)
                self._reset_start_yaw[env_ids] = fixed_yaws[yaw_indices]
            else:
                self._reset_start_yaw[env_ids] = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * np.pi
            # Handle 2D inputs
            if start_pos.shape[1] == 2:
                start_pos = torch.cat([start_pos, torch.zeros((len(env_ids), 1), device=self.device)], dim=1)
        else:
            start_pos, target_pos = self.scene_manager.sample_floor_position_star(
                env_ids,
                center_clearance_radius=self.cfg.start_clearance_radius,
                satellite_constraints=[
                    (
                        self.cfg.goal_clearance_radius,
                        self.cfg.min_goal_distance,
                        self.cfg.max_goal_distance,
                    )
                ],
            )
            self._reset_start_yaw[env_ids] = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * np.pi

        # Sample goal positions: use fixed list if provided, otherwise sample
        if sampling_mode == "fixed":
            if fixed_target_pos is None or len(fixed_target_pos) == 0:
                raise ValueError(f"No fixed_target_pos available for start_goal_sampling_mode='{sampling_mode}'.")
            indices = torch.randint(0, len(fixed_target_pos), (len(env_ids),), device=self.device)
            fixed_targets = torch.tensor(fixed_target_pos, device=self.device, dtype=torch.float)
            target_pos = fixed_targets[indices]
            # Handle 2D inputs
            if target_pos.shape[1] == 2:
                target_pos = torch.cat([target_pos, torch.zeros((len(env_ids), 1), device=self.device)], dim=1)
        self._reset_start_pos[env_ids] = start_pos
        self.target_pos_w[env_ids] = target_pos
        self.target_pos_w[env_ids, 2] += self.cfg.target_height_offset

        # Random yaw for target
        self.target_yaw_w[env_ids] = (torch.rand(len(env_ids), 1, device=self.device) * 2 - 1) * 3.14159

        # Plan paths from start to goal (if enabled)
        if self._planner is not None:
            paths_world, paths_grid, lengths = self._plan_paths(env_ids, start_pos, target_pos)
            self.planned_paths_world[env_ids] = paths_world
            self.planned_paths_grid[env_ids] = paths_grid
            self.path_lengths[env_ids] = lengths

            # Save debug plots if enabled
            if self.cfg.enable_debug_plot:
                self._plot_debug_2d(env_ids)

    def _plan_paths(
        self,
        env_ids: torch.Tensor,
        start_pos: torch.Tensor,
        target_pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Plan paths from start to goal positions using value iteration.

        Args:
            env_ids: Environment indices being reset.
            start_pos: Start world positions (N, 3).
            target_pos: Target world positions (N, 3).

        Returns:
            paths_world: World coordinates (N, max_path_length, 2).
            paths_grid: Grid coordinates (N, max_path_length, 2).
            path_lengths: Actual path lengths (N,).
        """
        N = len(env_ids)
        max_len = self.cfg.path_planning_max_length

        # Get scene manager parameters
        sm = self.scene_manager
        scene_indices = sm.env_scene_indices[env_ids]
        origins = self.env.terrain.env_origins[env_ids]

        # Determine clearance for traversability
        clearance = self.cfg.path_planning_clearance
        if clearance is None:
            clearance = self.cfg.start_clearance_radius

        # Build traversability maps for resetting envs
        # scene_clearance is (num_scenes, H, W) with distance in meters
        traversability = sm.scene_clearance[scene_indices] >= clearance  # (N, H, W)

        # Convert world coordinates to grid indices
        # Local coords = world - origin
        local_start = start_pos[:, :2] - origins[:, :2]
        local_goal = target_pos[:, :2] - origins[:, :2]

        H, W = sm.scene_clearance.shape[1], sm.scene_clearance.shape[2]
        x_min = sm._occ_scene_x_min
        y_min = sm._occ_scene_y_min
        res = sm._occ_scaled_voxel_size

        start_i = ((local_start[:, 0] - x_min) / res).long().clamp(0, H - 1)
        start_j = ((local_start[:, 1] - y_min) / res).long().clamp(0, W - 1)
        goal_i = ((local_goal[:, 0] - x_min) / res).long().clamp(0, H - 1)
        goal_j = ((local_goal[:, 1] - y_min) / res).long().clamp(0, W - 1)

        start_ij = torch.stack([start_i, start_j], dim=1)
        goal_ij = torch.stack([goal_i, goal_j], dim=1)

        # Run planner
        paths_grid, path_lengths = self._planner.plan(traversability, start_ij, goal_ij, max_path_length=max_len)

        # Debug: print path info for first env
        if len(env_ids) > 0:
            idx = 0
            print(
                f"[PathPlanning] env={env_ids[idx].item()}: "
                f"start_ij=({start_ij[idx, 0].item()}, {start_ij[idx, 1].item()}), "
                f"goal_ij=({goal_ij[idx, 0].item()}, {goal_ij[idx, 1].item()}), "
                f"path_len={path_lengths[idx].item()}, "
                f"first_wp=({paths_grid[idx, 0, 0].item()}, {paths_grid[idx, 0, 1].item()}), "
                f"last_wp=({paths_grid[idx, path_lengths[idx].item() - 1, 0].item()}, "
                f"{paths_grid[idx, path_lengths[idx].item() - 1, 1].item()})"
            )

        # Convert grid paths to world coordinates
        paths_world = torch.zeros(N, max_len, 2, device=self.device, dtype=torch.float32)
        paths_world[:, :, 0] = paths_grid[:, :, 0].float() * res + x_min + origins[:, 0:1]
        paths_world[:, :, 1] = paths_grid[:, :, 1].float() * res + y_min + origins[:, 1:2]

        return paths_world, paths_grid, path_lengths

    def _reset_robot(self, env_ids: torch.Tensor) -> None:
        """Reset robot to valid floor position."""
        # Use pre-sampled start positions
        floor_pos = self._reset_start_pos[env_ids]

        start_yaw = self._reset_start_yaw[env_ids]
        quat = quat_from_euler_xyz(start_yaw * 0, start_yaw * 0, start_yaw)

        # Write to simulation
        # Use default root state for z position (robot's standing height)
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :2] = floor_pos[:, :2]  # XY from floor position
        root_state[:, 2] += self.env.terrain.env_origins[env_ids, 2]  # Add terrain z offset to default z
        root_state[:, 3:7] = quat

        # Reset joint positions and velocities
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]

        self.robot.write_root_state_to_sim(root_state, env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # Initialize prev_dist
        target_pos = self.target_pos_w[env_ids]
        self.prev_dist[env_ids] = torch.norm(floor_pos[:, :2] - target_pos[:, :2], dim=-1)

    def _compute_impl(self, dt: float, active_ids: torch.Tensor) -> None:
        """Update task state."""
        # 1. Geometric Collision Check (Occupancy / Heightmap)
        geo_collision = torch.zeros(len(active_ids), dtype=torch.bool, device=self.device)
        phys_collision = torch.zeros(len(active_ids), dtype=torch.bool, device=self.device)

        if self.cfg.enable_geo_collision:
            collision_mask = self.scene_manager.check_collision(
                self.robot.data.body_pos_w[active_ids],
                env_ids=active_ids,
                buffer=-0.05,  # Allow 5cm penetration
            )
            geo_collision = torch.any(collision_mask[:, self._collision_body_ids], dim=1)

        # 2. Physics Collision Check (Contact Forces)
        if self.cfg.enable_phys_collision:
            contact_forces = self.env.contact_sensor.data.net_forces_w_history[
                active_ids, ...
            ]  # (N, history, num_bodies, 3)
            contact_magnitudes = torch.norm(contact_forces, dim=-1)
            phys_collision_mask = torch.any(
                contact_magnitudes[..., self._non_contact_body_ids] > self.cfg.collision_force_threshold, dim=1
            )
            phys_collision = torch.any(phys_collision_mask, dim=1)

        self.is_collision[active_ids] = geo_collision | phys_collision

        # Update consecutive collision count (resets to 0 when no collision)
        self.collision_count[active_ids] = torch.where(
            self.is_collision[active_ids],
            self.collision_count[active_ids] + 1,
            torch.zeros_like(self.collision_count[active_ids]),
        )

        # Check falling
        # Check if robot is upright (projected gravity on base z-axis > 0.5)
        # 1 - 2(x^2 + y^2)
        root_quat = self.robot.data.root_quat_w[active_ids]
        rot_z = 1.0 - 2.0 * (root_quat[:, 1] ** 2 + root_quat[:, 2] ** 2)
        self.is_fallen[active_ids] = rot_z < 0.5

        # Check success (requires staying within threshold for success_dwell_time)
        robot_pos = self.robot.data.root_pos_w[active_ids]
        target_pos = self.target_pos_w[active_ids]

        dist = torch.norm(robot_pos[:, :2] - target_pos[:, :2], dim=-1)
        within_threshold = dist < self.cfg.position_threshold

        # Standing-still check: low XY velocity
        root_lin_vel = self.robot.data.root_lin_vel_w[active_ids]
        lin_vel_magnitude = torch.norm(root_lin_vel[:, :2], dim=-1)
        standing_still = lin_vel_magnitude < self.cfg.max_standing_velocity

        # Good-posture check: joints close to default positions
        joint_pos = self.robot.data.joint_pos[active_ids]
        default_joint_pos = self.robot.data.default_joint_pos[active_ids]
        joint_deviation = torch.norm(joint_pos - default_joint_pos, dim=-1)
        if self.cfg.success_requires_good_posture:
            good_posture = joint_deviation < self.cfg.standing_posture_threshold
        else:
            good_posture = torch.ones_like(within_threshold)

        no_collision = (
            ~self.is_collision[active_ids]
            if self.cfg.success_requires_collision_free
            else torch.ones_like(within_threshold)
        )

        # Update time spent within target area
        # Accumulate while near target, standing still, and collision-free.
        # Optionally keep accumulated dwell during transient velocity/posture violations.
        dwell_condition = within_threshold & standing_still & good_posture & no_collision
        if self.cfg.reset_dwell_on_gate_violation:
            reset_condition = ~dwell_condition
        else:
            reset_condition = ~within_threshold | ~no_collision

        updated_dwell_time = torch.where(
            dwell_condition,
            self._in_target_time[active_ids] + dt,
            self._in_target_time[active_ids],
        )
        self._in_target_time[active_ids] = torch.where(
            reset_condition,
            torch.zeros_like(updated_dwell_time),
            updated_dwell_time,
        )

        # A zero dwell time means instantaneous gated success. Checking
        # ``dwell_condition`` explicitly avoids the vacuous ``time >= 0`` case.
        if self.cfg.success_dwell_time <= 0.0:
            success = dwell_condition
        else:
            success = (self._in_target_time[active_ids] >= self.cfg.success_dwell_time) & no_collision

        terminate = self.is_fallen[active_ids]
        if self.cfg.terminate_on_collision:
            terminate |= self.collision_count[active_ids] >= self.cfg.collision_termination_steps

        # Failure takes precedence over success if both would occur on the same frame.
        success &= ~terminate
        self._success_buf[active_ids] = success
        self._failure_buf[active_ids] = terminate

    def _get_rewards_impl(self) -> dict[str, torch.Tensor]:
        """Compute task rewards."""
        # Current state
        robot_pos = self.robot.data.root_pos_w
        target_pos = self.target_pos_w
        curr_dist = torch.norm(robot_pos[:, :2] - target_pos[:, :2], dim=-1)

        # 1. Position Tracking (exp kernel)
        # Subtract threshold so reward = 1.0 when within position_threshold, decays outside
        clipped_dist = torch.clamp(curr_dist - self.cfg.position_threshold, min=0.0)
        position_tracking = torch.exp(-clipped_dist / 0.5)

        # 2. Distance Improvement
        # Initialize prev_dist on first step after reset (when prev_dist is 0)
        just_reset = self.prev_dist == 0.0
        self.prev_dist[just_reset] = curr_dist[just_reset]

        distance_improvement = self.prev_dist - curr_dist
        # Zero out improvement reward if already within threshold
        distance_improvement = torch.where(
            curr_dist < self.cfg.position_threshold,
            torch.zeros_like(distance_improvement),
            distance_improvement,
        )
        distance_improvement = self._clamp_distance_improvement(distance_improvement)
        self.prev_dist = curr_dist.clone()

        # 3. Collision
        collision = self.is_collision.float()

        # 4. Velocity Penalty (penalize exceeding max linear velocity)
        root_lin_vel = self.robot.data.root_lin_vel_w
        lin_vel_magnitude = torch.norm(root_lin_vel[:, :2], dim=-1)  # XY velocity only
        velocity_penalty = torch.where(
            lin_vel_magnitude > self.cfg.max_linear_velocity,
            torch.ones_like(lin_vel_magnitude),
            torch.zeros_like(lin_vel_magnitude),
        )

        # 5. Success
        success = self._success_buf.float()

        # 6. Failure
        failure = self._failure_buf.float()

        # 7. Stillness-near-goal: reward low velocity + good posture when inside position threshold
        root_lin_vel = self.robot.data.root_lin_vel_w
        lin_vel_magnitude = torch.norm(root_lin_vel[:, :2], dim=-1)
        joint_pos = self.robot.data.joint_pos
        default_joint_pos = self.robot.data.default_joint_pos
        joint_deviation = torch.norm(joint_pos - default_joint_pos, dim=-1)

        velocity_term = torch.exp(-lin_vel_magnitude / self.cfg.stillness_velocity_scale)
        posture_term = torch.exp(-(joint_deviation**2) / self.cfg.stillness_posture_scale)
        stillness_near_goal = torch.where(
            curr_dist < self.cfg.position_threshold,
            velocity_term * posture_term,
            torch.zeros_like(curr_dist),
        )

        rewards = {
            "position_tracking": position_tracking,
            "distance_improvement": distance_improvement,
            "collision": collision,
            "velocity_penalty": velocity_penalty,
            "failure": failure,
            "success": success,
            "stillness_near_goal": stillness_near_goal,
        }

        # Common penalties (from BaseTask)
        rewards["action_rate_l2"] = self._compute_action_rate_l2()
        rewards["joint_limit"] = self._compute_joint_limit_penalty()
        rewards["undesired_contacts"] = self._compute_undesired_contacts()
        rewards["energy_cost"] = self._compute_energy_cost()

        return rewards

    # =========================================================================
    # Visualization
    # =========================================================================

    def setup_visualizer(self) -> None:
        """Setup visualizers for the task."""
        super().setup_visualizer()

        # Setup path visualizer if path planning is enabled
        if self.cfg.enable_path_planning and self.cfg.enable_path_visualization:
            self._setup_path_visualizer()

    def _setup_path_visualizer(self) -> None:
        """Create visualization markers for planned paths."""
        max_len = self.cfg.path_planning_max_length
        color = self.cfg.path_visualizer_color
        radius = self.cfg.path_visualizer_radius

        # Create markers for each waypoint in the path
        markers = {}
        for i in range(max_len):
            markers[f"wp_{i}"] = sim_utils.SphereCfg(
                radius=radius,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            )

        vis_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/SceneNavigation/planned_path",
            markers=markers,
        )

        self._path_visualizer = VisualizationMarkers(vis_cfg)
        self._path_visualizer.set_visibility(True)

    def visualize(self) -> None:
        """Update visualizations for the task."""
        super().visualize()

        # Visualize planned paths
        if self._path_visualizer is not None and self._planner is not None:
            self._visualize_paths()

    def _visualize_paths(self) -> None:
        """Update path visualization."""
        max_len = self.cfg.path_planning_max_length

        # Get world positions for all waypoints
        # planned_paths_world: (num_envs, max_len, 2) -> need to add Z
        paths_xy = self.planned_paths_world  # (num_envs, max_len, 2)

        # Get terrain origins for Z offset
        origins_z = self.env.terrain.env_origins[:, 2:3]  # (num_envs, 1)

        # Sample heights from scene heightmaps for each waypoint
        # For simplicity, use a fixed height offset above terrain
        path_z = origins_z.unsqueeze(1).expand(-1, max_len, -1) + 0.1  # (num_envs, max_len, 1)

        # Combine XY and Z
        paths_xyz = torch.cat([paths_xy, path_z], dim=-1)  # (num_envs, max_len, 3)

        # Flatten for visualization: (num_envs * max_len, 3)
        world_pos = paths_xyz.reshape(-1, 3)

        # Create scales - hide waypoints beyond path length
        # path_lengths: (num_envs,)
        waypoint_indices = torch.arange(max_len, device=self.device).unsqueeze(0)  # (1, max_len)
        valid_mask = waypoint_indices < self.path_lengths.unsqueeze(1)  # (num_envs, max_len)

        # Also hide inactive environments
        active_mask = self._active_mask.unsqueeze(1)  # (num_envs, 1)
        combined_mask = valid_mask & active_mask  # (num_envs, max_len)

        # Flatten and expand to 3D scale
        scales = combined_mask.float().reshape(-1, 1).expand(-1, 3)  # (num_envs * max_len, 3)

        self._path_visualizer.visualize(world_pos, scales=scales)

    def _plot_debug_2d(self, env_ids: torch.Tensor) -> None:
        """Save 2D debug images for the planned paths."""
        try:
            import os

            import cv2
            import numpy as np
        except ImportError:
            return

        output_dir = os.path.join("outputs", "debug_plots")
        os.makedirs(output_dir, exist_ok=True)

        sm = self.scene_manager
        scene_indices = sm.env_scene_indices[env_ids]

        paths_grid = self.planned_paths_grid[env_ids]
        lengths = self.path_lengths[env_ids]

        # Determine clearance
        clearance_thresh = self.cfg.path_planning_clearance
        if clearance_thresh is None:
            clearance_thresh = self.cfg.start_clearance_radius

        for i, env_id in enumerate(env_ids):
            sid = scene_indices[i].item()
            path_len = lengths[i].item()

            # Map
            if hasattr(sm, "scene_clearance"):
                clearance_map = sm.scene_clearance[sid].cpu().numpy()
            else:
                continue

            traversable = clearance_map >= clearance_thresh

            # Create image
            H, W = traversable.shape
            img = np.zeros((H, W, 3), dtype=np.uint8)
            # Gray for traversable
            img[traversable] = [200, 200, 200]

            path = paths_grid[i, :path_len].cpu().numpy()

            if len(path) > 0:
                # Path [Blue]
                for p in path:
                    r, c = int(p[0]), int(p[1])
                    if 0 <= r < H and 0 <= c < W:
                        img[r, c] = [0, 0, 255]

                # Start [Green]
                sr, sc = int(path[0, 0]), int(path[0, 1])
                cv2.circle(img, (sc, sr), 3, (0, 255, 0), -1)

                # Goal [Red]
                gr, gc = int(path[-1, 0]), int(path[-1, 1])
                cv2.circle(img, (gc, gr), 3, (0, 0, 255), -1)

            # Save
            fname = os.path.join(output_dir, f"env_{env_id.item()}_scene_{sid}.png")
            cv2.imwrite(fname, img)

    def set_visibility(self, visible: bool) -> None:
        """Set visibility of all visualizers."""
        super().set_visibility(visible)

        if self._path_visualizer is not None:
            self._path_visualizer.set_visibility(visible)
