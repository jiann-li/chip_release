import math
from collections import OrderedDict
from dataclasses import field
from typing import Any

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul, sample_uniform

from chip.env.tasks.mdp.observations import (
    ObjectBPSFeatureCfg,
    ObjectIGFeatureCfg,
    ObjectStateFeatureCfg,
    ObservationManagerCfg,
    RuntimeClipTextCfg,
    SceneHeightmapFeatureCfg,
    TargetLocationFeatureCfg,
)

from .base_task import (
    BaseTask,
    BaseTaskCfg,
    CompositeTask,
    CompositeTaskCfg,
    CompositionMode,
)

# =============================================================================
# SceneMoveObjectTask - Scene-aware object moving task
# =============================================================================


@configclass
class SceneMoveObjectTaskCfg(BaseTaskCfg):
    """Configure object transport within a scene.

    Controls floor sampling for the robot and object, heightmap observations,
    and collision detection and penalties.
    """

    task_name: str = "scene_move_object"
    task_episode_length: float = 15.0

    # Task specific settings
    object_name: str = "cube"
    """Name of the object to move."""

    anchor_body_name: str = "pelvis"
    """Robot body used as reference for height/distance calculation."""

    collision_body_names: list[str] = field(
        default_factory=lambda: [".*_ankle_roll_link", ".*_knee_link", ".*_wrist_yaw_link"]
    )
    """Body names to check for scene collisions."""
    contact_body_names: list[str] = field(
        default_factory=lambda: [
            ".*_ankle_roll_link",
            ".*_wrist_.*",
        ]
    )
    """Body names that are allowed to contact the world during move-object execution."""

    collision_force_threshold: float = 10.0
    """Threshold for contact forces to be considered a collision [N]."""
    terminate_on_collision: bool = True
    """Whether collision should terminate the move-object phase."""

    enable_geo_collision: bool = True
    enable_phys_collision: bool = True
    check_object_scene_collision: bool = False
    object_collision_buffer: float = -0.05
    collision_termination_steps: int = 1
    """Number of consecutive collision steps required to terminate."""

    # Scene sampling configuration
    clearance_radius: float = 0.25
    """Minimum clearance from obstacles when sampling positions [m]."""

    min_goal_distance: float = 0.5
    """Minimum distance between object/reference position and goal [m]."""

    max_goal_distance: float = 4.0
    """Maximum distance between object/reference position and goal [m]."""

    near_goal_distance_range: tuple[float, float] = (0.3, 1.0)
    """Distance range for near object goal samples [m]."""

    far_goal_distance_range: tuple[float, float] = (1.0, 4.0)
    """Distance range for far object goal samples [m]."""

    far_goal_prob: float = 0.5
    """Probability of sampling the object goal from far_goal_distance_range."""

    goal_height_range: tuple[float, float] | None = None
    """Object-root height above the floor [m] for sampled goals."""

    fixed_target_poses: list[list[float]] | None = None
    """Optional fixed XYZ targets in world coordinates."""

    object_height: float = 0.2
    """Height offset for object spawn above floor [m]."""

    min_object_distance: float = 0.5
    """Minimum distance between object and robot during reset [m]."""

    max_object_distance: float = 0.7
    """Maximum distance between object and robot during reset [m]. Set to -1 to disable."""

    max_object_resample_attempts: int = 10
    """Maximum attempts to resample object position if distance constraints not met."""

    # Target sampling
    """Target positions are always sampled from valid floor positions in the scene."""

    # Composite task integration flags
    skip_internal_sampling: bool = False
    """If True, skip scene assignment and position sampling in _reset_impl.
    Used when parent composite task handles coordinated sampling."""

    use_generic_obs_names: bool = True
    """Whether to use generic names (e.g. 'object_bps') for observations instead of object-specific names."""

    shared_obs_prefix: str | None = None
    """Optional observation prefix override used by composites to align feature keys across phases."""

    target_obs_name: str | None = None
    """Name of the target feature. Defaults to the object-prefixed target name."""

    runtime_clip: RuntimeClipTextCfg = field(default_factory=RuntimeClipTextCfg)
    """Runtime CLIP text feature configuration."""

    # Local Heightmap Configuration
    heightmap_grid_size: tuple[float, float] = (1.6, 1.6)
    heightmap_grid_res: float = 0.1
    heightmap_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Termination thresholds
    base_height_threshold: float = 0.2
    """Height threshold for robot base to consider fallen [m]."""

    gravity_error_threshold: float = 0.7
    """Gravity projection error threshold for orientation failure."""

    object_orientation_threshold: float = 0.2
    """Threshold for object orientation failure."""

    # Success criteria
    position_threshold: float = 0.15
    """Distance threshold for object-to-target position success [m]."""

    success_dwell_time: float = 2.5
    """Time (in seconds) the object must stay within position_threshold to succeed."""

    use_3d_goal_distance: bool = False
    """Include the vertical error in distance rewards and success checks."""

    # Episode randomization
    randomize_initial_step: bool = True
    """Whether to randomize initial step count to desynchronize episode endings."""

    initial_step_fraction_range: tuple[float, float] = (0.0, 1.0)
    """Range [min, max] for initial step count as fraction of episode length."""

    max_randomized_resets: int = 1
    """Maximum number of resets to randomize per environment. 0 means unlimited."""

    # Velocity constraints
    max_linear_velocity: float = 1.5
    """Maximum allowed linear velocity [m/s]. Penalty applied when exceeded."""

    # Rewards
    rewards_weights: OrderedDict[str, float] = field(
        default_factory=lambda: OrderedDict(
            target_tracking=4.0,
            distance_improvement=2.0,
            scene_collision=-10.0,
            velocity_penalty=-10.0,
            success=20.0,
            failure=-10.0,
            action_rate_l2=-0.01,
            joint_limit=-0.1,
            undesired_contacts=-0.1,
            energy_cost=-0.0001,
        )
    )

    # Observation space (auto-populated from observation_manager)
    observation_space: dict[str, int] = field(default_factory=dict)

    # ObservationManager configuration - will be set in __post_init__
    observation_manager: ObservationManagerCfg | None = None

    include_z: bool = True
    """Include the target height in the policy observation."""

    max_obs_distance: float = -1.0
    """Maximum horizontal target distance in the observation [m]. A nonpositive value disables clipping."""

    def __post_init__(self):
        """Initialize observation space with scene heightmap and object features."""
        # Set movable_objects based on object_name
        self.movable_objects = [self.object_name]

        if self.shared_obs_prefix is not None:
            obs_prefix = self.shared_obs_prefix
        else:
            obs_prefix = "generic_object" if self.use_generic_obs_names else self.object_name

        features = [
            # Scene heightmap observation
            SceneHeightmapFeatureCfg(
                name="local_heightmap",
                grid_size=self.heightmap_grid_size,
                grid_resolution=self.heightmap_grid_res,
                scale=1.0,
                offset=self.heightmap_offset,
            ),
            # Object state observation (pose relative to robot)
            ObjectStateFeatureCfg(
                name=f"{obs_prefix}_state",
                object_name=self.object_name,
                num_history_obs=3,
                rotation_repr="tan_norm",
            ),
            # Object interaction geometry (IG) feature
            ObjectIGFeatureCfg(
                name=f"{obs_prefix}_ig",
                object_name=self.object_name,
            ),
            ObjectBPSFeatureCfg(
                name=f"{obs_prefix}_bps",
                object_name=self.object_name,
                num_points=512,
                visualize=False,
            ),
            # Target location observation
            TargetLocationFeatureCfg(
                name=self.target_obs_name or f"{obs_prefix}_target_location",
                include_z=self.include_z,
                include_orientation=False,
                scale=1.0,
                max_obs_distance=self.max_obs_distance,
            ),
        ]

        clip_feat = self.runtime_clip.build_feature_cfg(self.object_name)
        if clip_feat is not None:
            features.append(clip_feat)

        # Create observation_manager with scene heightmap, object and target features
        self.observation_manager = ObservationManagerCfg(features=features)


class SceneMoveObjectTask(BaseTask):
    """Scene-aware task for moving an object to a target location.

    - Uses scene heightmap observations for obstacle awareness
    - Detects collisions with scene geometry
    - Samples robot and object positions from valid floor positions
    - Adds scene collision penalties

    Uses ObservationManager with:
    - SceneHeightmapFeature for local heightmap
    - ObjectStateFeature for object pose
    - ObjectIGFeature for interaction geometry
    - TargetLocationFeature for target position
    """

    cfg: SceneMoveObjectTaskCfg

    def __init__(self, cfg: SceneMoveObjectTaskCfg, env: DirectRLEnv):
        super().__init__(cfg, env)

        # Get body indices
        self._anchor_body_ids, _ = self.robot.find_bodies(self.cfg.anchor_body_name)
        self._collision_body_ids, _ = self.robot.find_bodies(self.cfg.collision_body_names)

        self._contact_body_ids, _ = self.env.contact_sensor.find_bodies(self.cfg.contact_body_names)
        self._non_contact_body_ids = [i for i in range(self.robot.num_bodies) if i not in self._contact_body_ids]

        # Buffers for reset states
        self._target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_rot_w = torch.zeros(self.num_envs, 4, device=self.device)
        self._target_rot_w[:, 0] = 1.0  # Initialize to identity quaternion

        # Reset position buffers
        self._reset_start_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._reset_object_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._reset_object_rot_w = torch.zeros(self.num_envs, 4, device=self.device)
        self._reset_object_rot_w[:, 0] = 1.0
        self._reset_object_init_z = torch.zeros(self.num_envs, device=self.device)

        # Distance tracking buffers
        self._object_target_distance = torch.zeros(self.num_envs, device=self.device)
        self._prev_object_target_distance = torch.zeros(self.num_envs, device=self.device)
        self._distance_initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Buffer to track time spent within success area
        self._in_target_time = torch.zeros(self.num_envs, device=self.device)

        # Scene state buffers
        self.is_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_object_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_fallen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.collision_count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

        # Counter for resets per environment
        self._reset_counts = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self._observation_manager.initialize()

    # Property for TargetLocationFeature to access
    @property
    def target_pos_w(self) -> torch.Tensor:
        """Target position in world frame."""
        return self._target_pos_w

    @property
    def target_quat_w(self) -> torch.Tensor:
        """Target rotation in world frame."""
        return self._target_rot_w

    def _sample_goal_positions(self, env_ids: torch.Tensor, reference_positions: torch.Tensor) -> torch.Tensor:
        """Sample object goal positions from near/far distance ranges around reference positions."""
        use_far = torch.rand(len(env_ids), device=self.device) < self.cfg.far_goal_prob
        target_pos = torch.zeros_like(reference_positions)

        near_mask = ~use_far
        if near_mask.any():
            near_min, near_max = self.cfg.near_goal_distance_range
            target_pos[near_mask] = self.scene_manager.sample_floor_positions(
                env_ids[near_mask],
                clearance_radius=self.cfg.clearance_radius,
                reference_positions=reference_positions[near_mask],
                min_dist=near_min,
                max_dist=near_max,
            )

        if use_far.any():
            far_min, far_max = self.cfg.far_goal_distance_range
            target_pos[use_far] = self.scene_manager.sample_floor_positions(
                env_ids[use_far],
                clearance_radius=self.cfg.clearance_radius,
                reference_positions=reference_positions[use_far],
                min_dist=far_min,
                max_dist=far_max,
            )

        return target_pos

    def _sample_target_positions(self, env_ids: torch.Tensor, reference_positions: torch.Tensor) -> None:
        """Set object-root goals from fixed XYZ positions or sampled floor positions."""
        if self.cfg.fixed_target_poses:
            target_values = torch.tensor(self.cfg.fixed_target_poses, device=self.device, dtype=torch.float)
            if target_values.ndim != 2 or target_values.shape[1] != 3:
                raise ValueError("fixed_target_poses must be a list of XYZ positions.")
            indices = torch.randint(0, len(target_values), (len(env_ids),), device=self.device)
            self._target_pos_w[env_ids] = target_values[indices]
            return

        target_pos = self._sample_goal_positions(env_ids, reference_positions)
        height = 0.0
        if self.cfg.goal_height_range is not None:
            min_height, max_height = self.cfg.goal_height_range
            if not (math.isfinite(min_height) and math.isfinite(max_height) and min_height <= max_height):
                raise ValueError(
                    f"goal_height_range must give finite, ordered bounds. Got {self.cfg.goal_height_range}."
                )
            height = min_height
            if min_height != max_height:
                height = sample_uniform(min_height, max_height, (len(env_ids),), device=self.device)
        elif self.cfg.use_3d_goal_distance:
            asset = self.scene_manager.get_object(self.cfg.object_name).cfg
            height = asset.init_state.pos[2] or self.cfg.object_height
        self._target_pos_w[env_ids] = target_pos
        self._target_pos_w[env_ids, 2] += height

    def _distance_to_target(self, obj_pos_w: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor:
        """Measure object-root error in the task's selected dimensions."""
        dimensions = 3 if self.cfg.use_3d_goal_distance else 2
        return torch.linalg.vector_norm(obj_pos_w[:, :dimensions] - self._target_pos_w[env_ids, :dimensions], dim=-1)

    def _reset_impl(self, env_ids: torch.Tensor) -> None:
        """Reset task state."""
        # Increment reset counter
        self._reset_counts[env_ids] += 1

        # Reset distance tracking buffers
        self._object_target_distance[env_ids] = 0.0
        self._prev_object_target_distance[env_ids] = 0.0
        self._distance_initialized[env_ids] = False
        self._in_target_time[env_ids] = 0.0

        # Reset scene state
        self.is_collision[env_ids] = False
        self.is_object_collision[env_ids] = False
        self.is_fallen[env_ids] = False
        self.collision_count[env_ids] = 0

        # Randomize initial step count (if enabled and within limit)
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

        # Skip internal sampling if parent composite handles it
        if self.cfg.skip_internal_sampling:
            return

        # Assign scenes to environments
        self.scene_manager.assign_scenes_to_envs(env_ids)

        # Sample robot start and object positions from scene with minimum distance constraint
        start_pos = self.scene_manager.sample_floor_positions(env_ids, clearance_radius=self.cfg.clearance_radius)
        object_pos = self.scene_manager.sample_floor_positions(
            env_ids,
            clearance_radius=self.cfg.clearance_radius,
            reference_positions=start_pos,
            min_dist=self.cfg.min_object_distance,
            max_dist=self.cfg.max_object_distance,
        )

        # Resample if object distance constraints not met
        check_min = self.cfg.min_object_distance > 0.0
        check_max = self.cfg.max_object_distance > 0.0
        if check_min or check_max:
            for _ in range(self.cfg.max_object_resample_attempts):
                # Check distance between robot and object (XY only)
                dist_xy = torch.norm(object_pos[:, :2] - start_pos[:, :2], dim=-1)

                # Build invalid mask based on constraints
                invalid_mask = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
                if check_min:
                    invalid_mask |= dist_xy < self.cfg.min_object_distance
                if check_max:
                    invalid_mask |= dist_xy > self.cfg.max_object_distance

                if not invalid_mask.any():
                    break

                # Resample only for environments where constraints not met
                invalid_env_ids = env_ids[invalid_mask]
                new_object_pos = self.scene_manager.sample_floor_positions(
                    invalid_env_ids,
                    clearance_radius=self.cfg.clearance_radius,
                    reference_positions=start_pos[invalid_mask],
                    min_dist=self.cfg.min_object_distance,
                    max_dist=self.cfg.max_object_distance,
                )
                object_pos[invalid_mask] = new_object_pos

        self._reset_start_pos[env_ids] = start_pos
        self._reset_object_pos[env_ids] = object_pos

        # Get object's default init state (position and rotation from asset config)
        obj = self.scene_manager.get_object(self.cfg.object_name)
        obj_default_state = obj.data.default_root_state[env_ids]
        obj_init_pos = obj_default_state[:, :3].clone()  # (N, 3) - includes z offset from config
        obj_init_rot = obj_default_state[:, 3:7].clone()  # (N, 4) - may not be identity

        # Store object's init Z for use in _reset_scene
        self._reset_object_init_z[env_ids] = obj_init_pos[:, 2]

        # Sample object rotation (random yaw) and apply to object's init rotation
        obj_yaw = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * 3.14159
        yaw_rotation = quat_from_euler_xyz(roll=torch.zeros_like(obj_yaw), pitch=torch.zeros_like(obj_yaw), yaw=obj_yaw)
        # Apply yaw rotation to object's initial rotation: q_final = q_yaw * q_init
        self._reset_object_rot_w[env_ids] = quat_mul(yaw_rotation, obj_init_rot)

        self._sample_target_positions(env_ids, object_pos)

        # Target rotation (random yaw)
        target_yaw = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * 3.14159
        self._target_rot_w[env_ids] = quat_from_euler_xyz(
            roll=torch.zeros_like(target_yaw), pitch=torch.zeros_like(target_yaw), yaw=target_yaw
        )

    def inherit_state(self, predecessor: BaseTask, env_ids: torch.Tensor) -> None:
        """Inherit state from predecessor task (e.g. SceneNavigateToObjectTask).

        Captures current object pose as reference and samples a new target
        from the scene. This allows the composite to hand off state after
        navigation without re-spawning robot or object.
        """
        # Capture current object state as reference for orientation checks
        obj_pos_w, obj_quat_w, _ = self.scene_manager.get_object_pose(self.cfg.object_name)
        self._reset_object_rot_w[env_ids] = obj_quat_w[env_ids].clone()

        # Store object init Z for orientation check
        obj = self.scene_manager.get_object(self.cfg.object_name)
        obj_init_z = obj.data.default_root_state[env_ids, 2].clone()
        self._reset_object_init_z[env_ids] = obj_init_z

        self._sample_target_positions(env_ids, obj_pos_w[env_ids])

        # Sample target rotation (random yaw)
        target_yaw = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * 3.14159
        self._target_rot_w[env_ids] = quat_from_euler_xyz(
            roll=torch.zeros_like(target_yaw), pitch=torch.zeros_like(target_yaw), yaw=target_yaw
        )

        # The handoff step can pay relocation rewards before its first compute.
        if self.cfg.use_3d_goal_distance:
            distance = self._distance_to_target(obj_pos_w[env_ids], env_ids)
            self._object_target_distance[env_ids] = distance
            self._prev_object_target_distance[env_ids] = distance
            self._distance_initialized[env_ids] = True

    def _reset_robot(self, env_ids: torch.Tensor) -> None:
        """Reset robot to valid floor position, facing toward the object."""
        # Use pre-sampled start positions
        floor_pos = self._reset_start_pos[env_ids]
        obj_pos = self._reset_object_pos[env_ids]

        # Compute yaw to face the object
        diff = obj_pos[:, :2] - floor_pos[:, :2]
        yaw = torch.atan2(diff[:, 1], diff[:, 0])
        quat = quat_from_euler_xyz(roll=torch.zeros_like(yaw), pitch=torch.zeros_like(yaw), yaw=yaw)

        # Write to simulation
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :2] = floor_pos[:, :2]  # XY from floor position
        root_state[:, 2] += self.env.terrain.env_origins[env_ids, 2]  # Add terrain z offset
        root_state[:, 3:7] = quat

        # Reset joint positions and velocities
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]

        self.robot.write_root_state_to_sim(root_state, env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

    def _reset_scene(self, env_ids: torch.Tensor) -> None:
        """Reset scene/objects state."""
        # Use pre-sampled object positions
        obj_floor_pos = self._reset_object_pos[env_ids]

        # Use object's init Z from default state (set in _reset_impl)
        obj_init_z = self._reset_object_init_z[env_ids]

        # Prepare root states for SceneManager
        root_states = {
            self.cfg.object_name: torch.cat(
                [
                    torch.stack(
                        [
                            obj_floor_pos[:, 0],
                            obj_floor_pos[:, 1],
                            obj_floor_pos[:, 2] + obj_init_z,
                        ],
                        dim=-1,
                    ),
                    self._reset_object_rot_w[env_ids],
                    torch.zeros(len(env_ids), 6, device=self.device),  # velocity
                ],
                dim=-1,
            )
        }

        self.scene_manager.reset_scene(env_ids, visible_objects=[self.cfg.object_name], root_states=root_states)

    def _check_termination(self, active_ids: torch.Tensor) -> None:
        """Check termination conditions."""
        base_height = (
            self.robot.data.body_pos_w[active_ids, self._anchor_body_ids[0], 2]
            - self.env.terrain.env_origins[active_ids, 2]
        )
        self.is_fallen[active_ids] = base_height < self.cfg.base_height_threshold
        failure = self.is_fallen[active_ids].clone()
        if self.cfg.terminate_on_collision:
            failure |= self.collision_count[active_ids] >= self.cfg.collision_termination_steps
        self._failure_buf[active_ids] = failure

    def _compute_impl(self, dt: float, active_ids: torch.Tensor) -> None:
        """Step the task logic."""
        obj_pos, _, _ = self.scene_manager.get_object_pose(self.cfg.object_name)
        distance = self._distance_to_target(obj_pos[active_ids], active_ids)
        self._object_target_distance[active_ids] = distance
        self._prev_object_target_distance[active_ids] = torch.where(
            self._distance_initialized[active_ids], self._prev_object_target_distance[active_ids], distance
        )
        self._distance_initialized[active_ids] = True

        collision = self._check_scene_collision(active_ids)
        self.is_collision[active_ids] = collision
        self.collision_count[active_ids] = torch.where(collision, self.collision_count[active_ids] + 1, 0)

        at_target = distance < self.cfg.position_threshold
        self._in_target_time[active_ids] = torch.where(at_target, self._in_target_time[active_ids] + dt, 0.0)
        self._success_buf[active_ids] = self._in_target_time[active_ids] >= self.cfg.success_dwell_time
        self._check_termination(active_ids)
        if self.cfg.use_3d_goal_distance:
            self._success_buf[active_ids] &= ~self._failure_buf[active_ids]

        if "object_target_distance" not in self._metrics:
            self._metrics["object_target_distance"] = torch.zeros(self.num_envs, device=self.device)
        self._metrics["object_target_distance"][active_ids] = distance

    def _check_scene_collision(self, active_ids: torch.Tensor) -> torch.Tensor:
        """Combine configured occupancy and robot contact collision checks."""
        collision = torch.zeros_like(active_ids, dtype=torch.bool)
        if self.cfg.enable_geo_collision:
            robot_collision = self.scene_manager.check_collision(
                self.robot.data.body_pos_w[active_ids], env_ids=active_ids, buffer=-0.05
            )
            collision |= robot_collision[:, self._collision_body_ids].any(dim=1)
            if self.cfg.check_object_scene_collision:
                points, valid = self.scene_manager.sample_object_mesh_points(self.cfg.object_name, env_ids=active_ids)
                object_collision = (
                    self.scene_manager.check_collision(
                        points, env_ids=active_ids, buffer=self.cfg.object_collision_buffer
                    ).any(dim=1)
                    & valid
                )
                self.is_object_collision[active_ids] = object_collision
                collision |= object_collision
        if self.cfg.enable_phys_collision:
            forces = self.env.contact_sensor.data.net_forces_w_history[active_ids]
            magnitudes = torch.norm(forces[..., self._non_contact_body_ids, :], dim=-1)
            collision |= (magnitudes > self.cfg.collision_force_threshold).all(dim=1).any(dim=1)
        return collision

    def _get_rewards_impl(self) -> dict[str, torch.Tensor]:
        """Compute task rewards."""
        rewards = {}

        # Target tracking (exp kernel on distance, like scene_navigation)
        rewards["target_tracking"] = torch.exp(-self._object_target_distance / 0.5)

        # Distance improvement reward
        distance_delta = self._prev_object_target_distance - self._object_target_distance
        rewards["distance_improvement"] = self._clamp_distance_improvement(distance_delta)

        # Update prev distance for next step (must be after computing distance_improvement)
        self._prev_object_target_distance = self._object_target_distance.clone()

        # Scene collision penalty
        rewards["scene_collision"] = self.is_collision.float()

        # Velocity penalty (penalize exceeding max linear velocity)
        root_lin_vel = self.robot.data.root_lin_vel_w
        lin_vel_magnitude = torch.norm(root_lin_vel[:, :2], dim=-1)  # XY velocity only
        rewards["velocity_penalty"] = torch.where(
            lin_vel_magnitude > self.cfg.max_linear_velocity,
            torch.ones_like(lin_vel_magnitude),
            torch.zeros_like(lin_vel_magnitude),
        )

        # Success reward
        rewards["success"] = self._success_buf.float()

        # Failure penalty
        rewards["failure"] = self._failure_buf.float()

        # Common penalties from base task
        rewards.update(self._get_common_penalties())

        return rewards


# =============================================================================
# SceneNavigateMoveObjectTask - Navigate to object, then move it to target
# =============================================================================


@configclass
class SceneNavigateMoveObjectTaskCfg(CompositeTaskCfg):
    """Configuration for the scene navigate-then-move composite task.

    Sequential task with 2 phases:
    1. SceneNavigateToObject - Navigate to object in scene
    2. SceneMoveObject - Move the object to a target location

    Phase 1 handles scene assignment and robot/object spawning.
    Phase 2 inherits scene state and only samples a target.
    """

    task_name: str = "scene_navigate_move_object"
    task_episode_length: float = 25.0  # Total for both phases

    mode: CompositionMode = CompositionMode.SEQUENTIAL
    include_phase_obs: bool = True

    # Object configuration
    object_name: str = "cube"

    # Navigate-phase success threshold
    approach_distance: float = 0.7
    """Distance to object at which phase-0 approach is considered successful [m]."""

    # Move-phase object goal sampling
    near_goal_distance_range: tuple[float, float] = (0.3, 1.0)
    """Distance range for near move-phase object goal samples [m]."""

    far_goal_distance_range: tuple[float, float] = (1.0, 4.0)
    """Distance range for far move-phase object goal samples [m]."""

    far_goal_prob: float = 0.5
    """Probability of sampling the move-phase object goal from far_goal_distance_range."""

    # Collision settings for navigation and, optionally, the move phase.
    share_collision_settings: bool = False
    """Apply the composite collision types and termination steps to relocation."""

    terminate_on_collision: bool = True
    """Whether to terminate the episode on collision."""

    enable_geo_collision: bool = True
    """Whether to enable geometric (occupancy/heightmap) collision detection."""

    enable_phys_collision: bool = True
    """Whether to enable physics (contact force) collision detection."""

    collision_termination_steps: int = 10
    """Number of consecutive collision steps required to trigger termination."""

    check_object_scene_collision: bool = True
    """Whether to check if the object mesh collides with the scene occupancy."""

    object_collision_buffer: float = -0.05
    """Buffer for object-scene collision check [m]. Negative allows penetration."""

    # Subtask configurations (navigate_cfg type is Any to avoid circular import)
    navigate_cfg: Any = None
    move_cfg: SceneMoveObjectTaskCfg | None = None

    # Composite task rewards
    rewards_weights: OrderedDict[str, float] = field(
        default_factory=lambda: OrderedDict(
            scene_collision_penalty=0.0,  # Global collision penalty
            phase_0_complete_bonus=2.0,  # Navigate to object
            phase_1_complete_bonus=2.0,  # Move object to target
            task_failure_penalty=-2.0,  # Failure penalty
        )
    )

    def configure_navigate_cfg(self, nav_cfg: Any) -> Any:
        """Apply composite-level navigation settings to the navigate phase cfg."""
        nav_cfg.object_name = self.object_name
        nav_cfg.approach_distance = self.approach_distance
        nav_cfg.terminate_on_collision = self.terminate_on_collision
        nav_cfg.enable_geo_collision = self.enable_geo_collision
        nav_cfg.enable_phys_collision = self.enable_phys_collision
        nav_cfg.collision_termination_steps = self.collision_termination_steps
        nav_cfg.check_object_scene_collision = self.check_object_scene_collision
        nav_cfg.object_collision_buffer = self.object_collision_buffer
        return nav_cfg

    def configure_move_cfg(self, move_cfg: SceneMoveObjectTaskCfg) -> SceneMoveObjectTaskCfg:
        """Apply composite-level move settings to the move-object phase cfg."""
        move_cfg.object_name = self.object_name
        move_cfg.skip_internal_sampling = True
        move_cfg.terminate_on_collision = self.terminate_on_collision
        move_cfg.near_goal_distance_range = self.near_goal_distance_range
        move_cfg.far_goal_distance_range = self.far_goal_distance_range
        move_cfg.far_goal_prob = self.far_goal_prob
        if self.share_collision_settings:
            move_cfg.enable_geo_collision = self.enable_geo_collision
            move_cfg.enable_phys_collision = self.enable_phys_collision
            move_cfg.check_object_scene_collision = self.check_object_scene_collision
            move_cfg.object_collision_buffer = self.object_collision_buffer
            move_cfg.collision_termination_steps = self.collision_termination_steps
        return move_cfg

    def get_subtask_cfgs(self) -> list:
        """Get list of subtask configurations for observation space aggregation."""
        from .object_manipulation import SceneNavigateToObjectTaskCfg

        cfgs = []

        nav_cfg = self.navigate_cfg or SceneNavigateToObjectTaskCfg(object_name=self.object_name)
        nav_cfg = self.configure_navigate_cfg(nav_cfg)
        cfgs.append(nav_cfg)

        move_cfg = self.move_cfg or SceneMoveObjectTaskCfg(object_name=self.object_name)
        move_cfg = self.configure_move_cfg(move_cfg)
        cfgs.append(move_cfg)

        return cfgs


class SceneNavigateMoveObjectTask(CompositeTask):
    """Sequential composite task: navigate to object, then move it to target.

    Phases:
    1. SceneNavigateToObject: Navigate to object in scene using heightmap.
       Handles scene assignment, robot spawning, and object spawning.
    2. SceneMoveObject: Move the object to a target location.
       Inherits scene/robot/object state from phase 1 and samples a target.

    Phase transition: when the robot reaches the object (phase 1 success),
    SceneMoveObjectTask.inherit_state() is called to capture the current
    object pose and sample a new target from the scene floor.
    """

    cfg: SceneNavigateMoveObjectTaskCfg

    def __init__(self, cfg: SceneNavigateMoveObjectTaskCfg, env: "DirectRLEnv"):
        from .object_manipulation import SceneNavigateToObjectTask, SceneNavigateToObjectTaskCfg

        # Create default subtask configs if not provided
        if cfg.navigate_cfg is None:
            cfg.navigate_cfg = SceneNavigateToObjectTaskCfg(object_name=cfg.object_name)
        if cfg.move_cfg is None:
            cfg.move_cfg = SceneMoveObjectTaskCfg(object_name=cfg.object_name)

        cfg.navigate_cfg = cfg.configure_navigate_cfg(cfg.navigate_cfg)
        cfg.move_cfg = cfg.configure_move_cfg(cfg.move_cfg)

        # Create subtasks
        navigate_task = SceneNavigateToObjectTask(cfg.navigate_cfg, env)
        move_task = SceneMoveObjectTask(cfg.move_cfg, env)

        # Initialize composite
        super().__init__(cfg, env, subtasks=[navigate_task, move_task])

    def _reset_impl(self, env_ids: torch.Tensor) -> None:
        # Handoff inheritance uses the live object pose after navigation.
        super()._reset_impl(env_ids, inherit_subtask_state=False)

    def get_rewards(self, dt: float | None = None) -> dict[str, torch.Tensor]:
        """Get composite task rewards with scene collision and failure penalties.

        Extends parent get_rewards() to add global scene collision and task failure penalties.
        """
        # Get base rewards from parent CompositeTask
        rewards = super().get_rewards(dt=dt)

        # Add global scene collision penalty (from any phase)
        weight = self.cfg.rewards_weights.get("scene_collision_penalty", 0.0)
        if weight != 0.0:
            collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            for task in self.subtasks:
                if hasattr(task, "is_collision"):
                    collision = collision | task.is_collision
            rewards[f"{self.task_name}/scene_collision_penalty"] = collision.float() * weight * self._active_mask

        # Add task failure penalty
        weight = self.cfg.rewards_weights.get("task_failure_penalty", 0.0)
        if weight != 0.0:
            failure = self._failure_buf.float()
            rewards[f"{self.task_name}/task_failure_penalty"] = failure * weight * self._active_mask

        return rewards


# =============================================================================
# SceneChainedTask - Generic sequential scene task for multiple object operations
# =============================================================================


@configclass
class SceneChainPhaseCfg:
    """Configuration for one phase in :class:`SceneChainedTaskCfg`.

    Supported phase types:
    - ``"navigate_to_object"``: navigate to ``object_name`` in the scene.
    - ``"navigate_to_location"``: navigate to a sampled or fixed scene target location.
    - ``"scene_navigation"``: alias for ``"navigate_to_location"``.
    - ``"move_object"``: move ``object_name`` to a sampled or fixed target.
    - ``"navigate_move_object"``: convenience macro expanded into the two phases above.
    """

    phase_type: str = "navigate_move_object"
    """Phase type to instantiate."""

    object_name: str = "cube"
    """Scene object acted on by this phase."""

    navigate_cfg: Any = None
    """Optional explicit ``SceneNavigateToObjectTaskCfg`` for navigate phases."""

    navigation_cfg: Any = None
    """Optional explicit ``SceneNavigationTaskCfg`` for target-location navigation phases."""

    move_cfg: SceneMoveObjectTaskCfg | None = None
    """Optional explicit ``SceneMoveObjectTaskCfg`` for move phases."""

    runtime_clip: RuntimeClipTextCfg = field(default_factory=RuntimeClipTextCfg)
    """Runtime CLIP text feature used by move phases when ``move_cfg`` is not provided."""

    fixed_target_pos: list[float] | None = None
    """Optional fixed target for move/location phases. Use ``[x, y]`` or ``[x, y, z]``."""

    fixed_target_is_local: bool = True
    """Whether ``fixed_target_pos`` is relative to each env origin."""


@configclass
class SceneChainedTaskCfg(CompositeTaskCfg):
    """Generic scene-aware sequential chain over existing object tasks.

    This config is intended for instructions such as:
    ``move object_1 to a target, then move/reposition object_2, ...``.

    The task expands ``phase_cfgs`` into existing scene subtasks and preserves a
    single multi-object scene reset across the whole chain.
    """

    task_name: str = "scene_chained"
    task_episode_length: float = 60.0

    mode: CompositionMode = CompositionMode.SEQUENTIAL
    include_phase_obs: bool = True

    phase_cfgs: list[SceneChainPhaseCfg] = field(default_factory=list)
    """Ordered phase list. Empty defaults to one ``navigate_move_object`` phase for ``object_names[0]``."""

    object_names: list[str] = field(default_factory=list)
    """Optional object list used when ``phase_cfgs`` is empty and for scene visibility."""

    # Global collision settings propagated to supported subtasks.
    terminate_on_collision: bool = True
    enable_geo_collision: bool = True
    enable_phys_collision: bool = True
    collision_termination_steps: int = 10
    check_object_scene_collision: bool = True
    object_collision_buffer: float = -0.05

    # Chain-level scene reset/sampling settings.
    robot_clearance_radius: float = 0.3
    object_clearance_radius: float = 0.25
    min_object_distance: float = 1.0
    max_object_distance: float = 3.0
    min_object_spacing: float = 0.4
    max_object_spawn_attempts: int = 20

    # Composite rewards.
    rewards_weights: OrderedDict[str, float] = field(
        default_factory=lambda: OrderedDict(
            phase_progress=0.0,
            phase_0_complete_bonus=5.0,
            phase_1_complete_bonus=5.0,
            phase_2_complete_bonus=5.0,
            phase_3_complete_bonus=5.0,
            task_failure_penalty=-10.0,
            scene_collision_penalty=0.0,
        )
    )

    def _effective_phase_cfgs(self) -> list[SceneChainPhaseCfg]:
        """Return configured phases or a default chain from ``object_names``."""
        if len(self.phase_cfgs) > 0:
            return self.phase_cfgs

        names = self.object_names or ["cube"]
        return [SceneChainPhaseCfg(phase_type="navigate_move_object", object_name=name) for name in names]

    def get_subtask_cfgs(self) -> list[BaseTaskCfg]:
        """Expand chain phases into concrete subtask configs for observation aggregation."""
        from .object_manipulation import SceneNavigateToObjectTaskCfg
        from .scene_navigation import SceneNavigationTaskCfg

        cfgs: list[BaseTaskCfg] = []
        for phase_cfg in self._effective_phase_cfgs():
            phase_type = phase_cfg.phase_type
            if phase_type not in {
                "navigate_to_object",
                "navigate_to_location",
                "scene_navigation",
                "move_object",
                "navigate_move_object",
            }:
                raise ValueError(f"Unsupported scene chain phase_type: {phase_type}")

            if phase_type in {"navigate_to_object", "navigate_move_object"}:
                nav_cfg = phase_cfg.navigate_cfg or SceneNavigateToObjectTaskCfg(object_name=phase_cfg.object_name)
                nav_cfg.object_name = phase_cfg.object_name
                nav_cfg.terminate_on_collision = self.terminate_on_collision
                nav_cfg.enable_geo_collision = self.enable_geo_collision
                nav_cfg.enable_phys_collision = self.enable_phys_collision
                nav_cfg.collision_termination_steps = self.collision_termination_steps
                nav_cfg.check_object_scene_collision = self.check_object_scene_collision
                nav_cfg.object_collision_buffer = self.object_collision_buffer
                cfgs.append(nav_cfg)

            if phase_type in {"navigate_to_location", "scene_navigation"}:
                navigation_cfg = phase_cfg.navigation_cfg or SceneNavigationTaskCfg()
                navigation_cfg.terminate_on_collision = self.terminate_on_collision
                navigation_cfg.enable_geo_collision = self.enable_geo_collision
                navigation_cfg.enable_phys_collision = self.enable_phys_collision
                navigation_cfg.collision_termination_steps = self.collision_termination_steps
                navigation_cfg.skip_internal_sampling = True
                cfgs.append(navigation_cfg)

            if phase_type in {"move_object", "navigate_move_object"}:
                move_cfg = phase_cfg.move_cfg or SceneMoveObjectTaskCfg(
                    object_name=phase_cfg.object_name,
                    runtime_clip=phase_cfg.runtime_clip,
                )
                move_cfg.object_name = phase_cfg.object_name
                move_cfg.skip_internal_sampling = True
                move_cfg.terminate_on_collision = self.terminate_on_collision
                cfgs.append(move_cfg)

        return cfgs


class SceneChainedTask(CompositeTask):
    """Generic sequential scene task for moving/repositioning multiple objects.

    The task reuses ``SceneNavigateToObjectTask`` and ``SceneMoveObjectTask``
    phases, but owns the scene reset so all objects in the chain are visible and
    previous object placements are preserved when later phases become active.
    """

    cfg: SceneChainedTaskCfg

    def __init__(self, cfg: SceneChainedTaskCfg, env: "DirectRLEnv"):
        from .object_manipulation import SceneNavigateToObjectTask, SceneNavigateToObjectTaskCfg
        from .scene_navigation import SceneNavigationTask, SceneNavigationTaskCfg

        subtask_cfgs = cfg.get_subtask_cfgs()
        subtasks: list[BaseTask] = []
        self._subtask_phase_cfgs: list[SceneChainPhaseCfg] = []

        # Expand phase metadata in the same order as get_subtask_cfgs().
        for phase_cfg in cfg._effective_phase_cfgs():
            if phase_cfg.phase_type in {"navigate_to_object", "navigate_move_object"}:
                nav_cfg = phase_cfg.navigate_cfg or SceneNavigateToObjectTaskCfg(object_name=phase_cfg.object_name)
                matching_cfg = subtask_cfgs[len(subtasks)]
                subtasks.append(SceneNavigateToObjectTask(matching_cfg, env))
                self._subtask_phase_cfgs.append(phase_cfg)
                nav_cfg.object_name = phase_cfg.object_name

            if phase_cfg.phase_type in {"navigate_to_location", "scene_navigation"}:
                navigation_cfg = phase_cfg.navigation_cfg or SceneNavigationTaskCfg()
                matching_cfg = subtask_cfgs[len(subtasks)]
                subtasks.append(SceneNavigationTask(matching_cfg, env))
                self._subtask_phase_cfgs.append(phase_cfg)
                navigation_cfg.skip_internal_sampling = True

            if phase_cfg.phase_type in {"move_object", "navigate_move_object"}:
                matching_cfg = subtask_cfgs[len(subtasks)]
                subtasks.append(SceneMoveObjectTask(matching_cfg, env))
                self._subtask_phase_cfgs.append(phase_cfg)

        super().__init__(cfg, env, subtasks=subtasks)

        self.object_names = self._collect_object_names()

        self._chain_start_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._chain_robot_rot_w = torch.zeros(self.num_envs, 4, device=self.device)
        self._chain_robot_rot_w[:, 0] = 1.0
        self._chain_scene_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self._chain_object_pos: dict[str, torch.Tensor] = {}
        self._chain_object_rot: dict[str, torch.Tensor] = {}
        self._chain_object_init_z: dict[str, torch.Tensor] = {}
        for obj_name in self.object_names:
            self._chain_object_pos[obj_name] = torch.zeros(self.num_envs, 3, device=self.device)
            self._chain_object_rot[obj_name] = torch.zeros(self.num_envs, 4, device=self.device)
            self._chain_object_rot[obj_name][:, 0] = 1.0
            self._chain_object_init_z[obj_name] = torch.zeros(self.num_envs, device=self.device)

    def _collect_object_names(self) -> list[str]:
        """Collect unique object names in deterministic phase order."""
        names: list[str] = []
        for phase_cfg in self.cfg._effective_phase_cfgs():
            if self._phase_uses_object(phase_cfg) and phase_cfg.object_name not in names:
                names.append(phase_cfg.object_name)
        for name in self.cfg.object_names:
            if name not in names:
                names.append(name)
        return names

    def _phase_uses_object(self, phase_cfg: SceneChainPhaseCfg) -> bool:
        """Return whether a phase needs an object to exist in the scene."""
        return phase_cfg.phase_type in {"navigate_to_object", "move_object", "navigate_move_object"}

    def _reset_impl(self, env_ids: torch.Tensor) -> None:
        """Reset chain state while sampling one shared multi-object scene."""
        self._current_subtask_idx[env_ids] = 0
        self._subtask_success[env_ids] = False
        self._phase_just_completed[env_ids] = -1

        # Reset buffers/observation managers of all subtasks, then overwrite any
        # sampled scene data with the chain-owned shared scene reset below.
        for subtask in self.subtasks:
            subtask.reset_internal(env_ids)

        self._sample_chain_scene(env_ids)
        self._write_subtask_reset_buffers(env_ids)
        self._update_subtask_masks(env_ids)
        self._initialize_active_phase_targets(env_ids)

    def _sample_chain_scene(self, env_ids: torch.Tensor) -> None:
        """Assign scenes once and sample robot/object spawn states for the whole chain."""
        self.scene_manager.assign_scenes_to_envs(env_ids)
        if self.scene_manager.env_scene_indices is not None:
            self._chain_scene_indices[env_ids] = self.scene_manager.env_scene_indices[env_ids]

        start_pos = self.scene_manager.sample_floor_positions(
            env_ids,
            clearance_radius=self.cfg.robot_clearance_radius,
        )
        self._chain_start_pos[env_ids] = start_pos

        sampled_positions: list[torch.Tensor] = []
        for obj_name in self.object_names:
            obj_pos = self.scene_manager.sample_floor_positions(
                env_ids,
                clearance_radius=self.cfg.object_clearance_radius,
                reference_positions=start_pos,
                min_dist=self.cfg.min_object_distance,
                max_dist=self.cfg.max_object_distance,
            )

            for _ in range(self.cfg.max_object_spawn_attempts):
                if len(sampled_positions) == 0:
                    break

                invalid = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
                for prev_pos in sampled_positions:
                    invalid |= torch.norm(obj_pos[:, :2] - prev_pos[:, :2], dim=-1) < self.cfg.min_object_spacing

                if not invalid.any():
                    break

                invalid_env_ids = env_ids[invalid]
                obj_pos[invalid] = self.scene_manager.sample_floor_positions(
                    invalid_env_ids,
                    clearance_radius=self.cfg.object_clearance_radius,
                    reference_positions=start_pos[invalid],
                    min_dist=self.cfg.min_object_distance,
                    max_dist=self.cfg.max_object_distance,
                )

            obj = self.scene_manager.get_object(obj_name)
            obj_default_state = obj.data.default_root_state[env_ids]
            obj_init_pos = obj_default_state[:, :3].clone()
            obj_init_rot = obj_default_state[:, 3:7].clone()
            obj_yaw = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * 3.14159
            yaw_rotation = quat_from_euler_xyz(
                roll=torch.zeros_like(obj_yaw),
                pitch=torch.zeros_like(obj_yaw),
                yaw=obj_yaw,
            )

            self._chain_object_pos[obj_name][env_ids] = obj_pos
            self._chain_object_rot[obj_name][env_ids] = quat_mul(yaw_rotation, obj_init_rot)
            self._chain_object_init_z[obj_name][env_ids] = obj_init_pos[:, 2]
            sampled_positions.append(obj_pos.clone())

        # Face the first object by default. For location-only chains, use random yaw.
        if len(self.object_names) > 0:
            first_obj_pos = self._chain_object_pos[self.object_names[0]][env_ids]
            diff = first_obj_pos[:, :2] - start_pos[:, :2]
            yaw = torch.atan2(diff[:, 1], diff[:, 0])
        else:
            yaw = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * 3.14159
        self._chain_robot_rot_w[env_ids] = quat_from_euler_xyz(
            roll=torch.zeros_like(yaw),
            pitch=torch.zeros_like(yaw),
            yaw=yaw,
        )

    def _write_subtask_reset_buffers(self, env_ids: torch.Tensor) -> None:
        """Populate known reset buffers on existing subtasks from chain samples."""
        for subtask in self.subtasks:
            obj_name = getattr(subtask.cfg, "object_name", None)
            if obj_name is None or obj_name not in self._chain_object_pos:
                continue

            if hasattr(subtask, "_reset_start_pos"):
                subtask._reset_start_pos[env_ids] = self._chain_start_pos[env_ids]
            if hasattr(subtask, "_reset_object_pos"):
                subtask._reset_object_pos[env_ids] = self._chain_object_pos[obj_name][env_ids]
            if hasattr(subtask, "_reset_object_rot_w"):
                subtask._reset_object_rot_w[env_ids] = self._chain_object_rot[obj_name][env_ids]
            if hasattr(subtask, "_reset_object_init_z"):
                subtask._reset_object_init_z[env_ids] = self._chain_object_init_z[obj_name][env_ids]

    def _reset_robot(self, env_ids: torch.Tensor) -> None:
        """Reset robot once for the whole chain."""
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :2] = self._chain_start_pos[env_ids, :2]
        root_state[:, 2] += self.env.terrain.env_origins[env_ids, 2]
        root_state[:, 3:7] = self._chain_robot_rot_w[env_ids]

        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]

        self.robot.write_root_state_to_sim(root_state, env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

    def _reset_scene(self, env_ids: torch.Tensor) -> None:
        """Reset all chain objects together and keep them visible."""
        root_states = {}
        for obj_name in self.object_names:
            obj_floor_pos = self._chain_object_pos[obj_name][env_ids]
            obj_init_z = self._chain_object_init_z[obj_name][env_ids]
            root_states[obj_name] = torch.cat(
                [
                    torch.stack(
                        [
                            obj_floor_pos[:, 0],
                            obj_floor_pos[:, 1],
                            obj_floor_pos[:, 2] + obj_init_z,
                        ],
                        dim=-1,
                    ),
                    self._chain_object_rot[obj_name][env_ids],
                    torch.zeros(len(env_ids), 6, device=self.device),
                ],
                dim=-1,
            )

        self.scene_manager.reset_scene(env_ids, visible_objects=self.object_names, root_states=root_states)

    def _initialize_active_phase_targets(self, env_ids: torch.Tensor) -> None:
        """Initialize target state for active move/location phases."""
        for idx, subtask in enumerate(self.subtasks):
            active = env_ids[self._current_subtask_idx[env_ids] == idx]
            if len(active) == 0:
                continue

            if self._is_scene_navigation_task(subtask):
                self._initialize_navigation_phase(idx, active)
                continue

            if not isinstance(subtask, SceneMoveObjectTask):
                continue

            obj_name = subtask.cfg.object_name
            obj_pos = self._chain_object_pos[obj_name][active]
            target_pos = self.scene_manager.sample_floor_positions(
                active,
                clearance_radius=subtask.cfg.clearance_radius,
                reference_positions=obj_pos,
                min_dist=subtask.cfg.min_goal_distance,
                max_dist=subtask.cfg.max_goal_distance,
            )
            subtask._target_pos_w[active] = target_pos
            target_yaw = (torch.rand(len(active), device=self.device) * 2 - 1) * 3.14159
            subtask._target_rot_w[active] = quat_from_euler_xyz(
                roll=torch.zeros_like(target_yaw),
                pitch=torch.zeros_like(target_yaw),
                yaw=target_yaw,
            )
            self._apply_phase_target_override(idx, active)

    def _is_scene_navigation_task(self, task: BaseTask) -> bool:
        """Return True for SceneNavigationTask without importing at module load time."""
        return task.__class__.__name__ == "SceneNavigationTask"

    def _initialize_navigation_phase(self, subtask_idx: int, env_ids: torch.Tensor) -> None:
        """Initialize a target-location navigation phase from current robot/scene state."""
        subtask = self.subtasks[subtask_idx]
        phase_cfg = self._subtask_phase_cfgs[subtask_idx]

        if subtask_idx == 0:
            start_pos = self._chain_start_pos[env_ids].clone()
        else:
            start_pos = self.robot.data.root_pos_w[env_ids].clone()

        fixed_target = phase_cfg.fixed_target_pos
        if fixed_target is not None:
            target_pos = self._build_fixed_target_tensor(phase_cfg, env_ids, fallback_z=start_pos[:, 2])
        else:
            target_pos = self.scene_manager.sample_floor_positions(
                env_ids,
                clearance_radius=subtask.cfg.goal_clearance_radius,
                reference_positions=start_pos,
                min_dist=subtask.cfg.min_goal_distance,
                max_dist=subtask.cfg.max_goal_distance,
            )

        subtask._reset_start_pos[env_ids] = start_pos
        subtask.target_pos_w[env_ids] = target_pos
        subtask.target_pos_w[env_ids, 2] += subtask.cfg.target_height_offset
        subtask.target_yaw_w[env_ids] = (torch.rand(len(env_ids), 1, device=self.device) * 2 - 1) * 3.14159
        subtask.prev_dist[env_ids] = torch.norm(start_pos[:, :2] - subtask.target_pos_w[env_ids, :2], dim=-1)

        if getattr(subtask, "_planner", None) is not None:
            paths_world, paths_grid, lengths = subtask._plan_paths(env_ids, start_pos, subtask.target_pos_w[env_ids])
            subtask.planned_paths_world[env_ids] = paths_world
            subtask.planned_paths_grid[env_ids] = paths_grid
            subtask.path_lengths[env_ids] = lengths

    def _compute_sequential(self, active_ids: torch.Tensor) -> None:
        """Sequential mode with per-phase target override hook."""
        for i, subtask in enumerate(self.subtasks):
            at_subtask = self._current_subtask_idx == i
            subtask_success = subtask.success & at_subtask

            if subtask_success.any():
                advance_ids = torch.where(subtask_success)[0]
                self._phase_just_completed[advance_ids] = i

                if i < self.num_subtasks - 1:
                    self._current_subtask_idx[advance_ids] = i + 1
                    next_subtask = self.subtasks[i + 1]
                    next_subtask.reset_internal(advance_ids)
                    self._restore_chain_scene_indices(advance_ids)
                    next_subtask.inherit_state(subtask, advance_ids)
                    self._initialize_active_phase_targets(advance_ids)
                    self._apply_phase_target_override(i + 1, advance_ids)
                else:
                    self._success_buf[advance_ids] = True

        for subtask in self.subtasks:
            self._failure_buf = self._failure_buf | subtask.failure

        for i, subtask in enumerate(self.subtasks):
            at_subtask = self._current_subtask_idx == i
            base_progress = i / self.num_subtasks
            subtask_contrib = subtask.progress / self.num_subtasks
            self._progress_buf[at_subtask] = base_progress + subtask_contrib[at_subtask]

    def _restore_chain_scene_indices(self, env_ids: torch.Tensor) -> None:
        """Undo scene reassignment that a subtask reset may have performed."""
        if self.scene_manager.num_scenes == 0 or self.scene_manager.env_scene_indices is None:
            return
        self.scene_manager.assign_scenes_to_envs(env_ids, self._chain_scene_indices[env_ids])

    def _apply_phase_target_override(self, subtask_idx: int, env_ids: torch.Tensor) -> None:
        """Apply optional fixed target location to move phases."""
        if len(env_ids) == 0 or subtask_idx >= len(self._subtask_phase_cfgs):
            return

        phase_cfg = self._subtask_phase_cfgs[subtask_idx]
        fixed_target = phase_cfg.fixed_target_pos
        subtask = self.subtasks[subtask_idx]
        if fixed_target is None or not isinstance(subtask, SceneMoveObjectTask):
            return

        subtask._target_pos_w[env_ids] = self._build_fixed_target_tensor(
            phase_cfg,
            env_ids,
            fallback_z=subtask._target_pos_w[env_ids, 2],
        )

    def _build_fixed_target_tensor(
        self,
        phase_cfg: SceneChainPhaseCfg,
        env_ids: torch.Tensor,
        fallback_z: torch.Tensor,
    ) -> torch.Tensor:
        """Build world-frame fixed targets from phase config."""
        target_values = torch.tensor(phase_cfg.fixed_target_pos, dtype=torch.float, device=self.device)
        if target_values.numel() not in {2, 3}:
            raise ValueError("fixed_target_pos must contain [x, y] or [x, y, z].")

        target_pos = torch.zeros(len(env_ids), 3, dtype=torch.float, device=self.device)
        target_pos[:, :2] = target_values[:2]
        if target_values.numel() == 3:
            target_pos[:, 2] = target_values[2]
        else:
            target_pos[:, 2] = fallback_z

        if phase_cfg.fixed_target_is_local:
            target_pos[:, :2] += self.env.terrain.env_origins[env_ids, :2]
            if target_values.numel() == 3:
                target_pos[:, 2] += self.env.terrain.env_origins[env_ids, 2]

        return target_pos

    def get_rewards(self, dt: float | None = None) -> dict[str, torch.Tensor]:
        """Get chain rewards with optional global collision/failure penalties."""
        rewards = super().get_rewards(dt=dt)

        weight = self.cfg.rewards_weights.get("scene_collision_penalty", 0.0)
        if weight != 0.0:
            collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            for task in self.subtasks:
                if hasattr(task, "is_collision"):
                    collision = collision | task.is_collision
            rewards[f"{self.task_name}/scene_collision_penalty"] = collision.float() * weight * self._active_mask

        weight = self.cfg.rewards_weights.get("task_failure_penalty", 0.0)
        if weight != 0.0:
            rewards[f"{self.task_name}/task_failure_penalty"] = self._failure_buf.float() * weight * self._active_mask

        return rewards
