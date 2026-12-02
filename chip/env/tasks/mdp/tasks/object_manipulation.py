"""Object manipulation subtasks and the four-stage scene relocation task."""

from collections import OrderedDict
from dataclasses import field

import numpy as np
import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz

import chip.env.tasks.utils.math as math_utils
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

# Rotation representation dimensions
ROTATION_DIMS = {"quat": 4, "tan_norm": 6, "euler": 3, "rotvec": 3, "heading": 2}


# =============================================================================
# Phase 1: Scene Navigate to Object Task
# =============================================================================


@configclass
class SceneNavigateToObjectTaskCfg(BaseTaskCfg):
    """Configuration for navigating to an object in a scene."""

    task_name: str = "scene_navigate_to_object"
    task_episode_length: float = 10.0

    # Object to navigate to
    object_name: str = "cube"
    """Name of the object to navigate to (from scene_manager)."""

    anchor_body_name: str = "pelvis"
    """Robot body used as reference for distance calculation."""

    collision_body_names: list[str] = field(default_factory=lambda: [".*_ankle_roll_link"])
    """Body names to check for scene collisions."""
    contact_body_names: list[str] = field(default_factory=lambda: [".*_ankle_roll_link"])
    """Body names that are allowed to contact the world (e.g. feet)."""

    collision_force_threshold: float = 10.0
    """Threshold for contact forces to be considered a collision [N]."""

    terminate_on_collision: bool = True
    """Whether to terminate the episode on collision."""

    enable_geo_collision: bool = True
    """Whether to enable geometric (occupancy/heightmap) collision detection."""

    enable_phys_collision: bool = True
    """Whether to enable physics (contact force) collision detection."""

    collision_termination_steps: int = 1
    """Number of consecutive collision steps required to trigger termination."""

    check_object_scene_collision: bool = True
    """Whether to check if the object mesh collides with the scene occupancy."""

    object_collision_buffer: float = -0.05
    """Buffer for object-scene collision check [m]. Negative allows penetration."""

    # Success threshold
    approach_distance: float = 0.7
    """Distance to object at which approach is considered successful [m]."""

    approach_success_speed_threshold: float = 0.35
    """Maximum XY speed allowed for successful object approach [m/s]."""

    approach_success_dwell_time: float = 0.3
    """Time the robot must remain near the object and slow enough to count as success [s].

    Set to zero or a negative value to disable the dwell requirement while preserving
    the distance, speed, and collision checks.
    """

    slowdown_distance: float = 1.0
    """Distance to object within which the near-object speed penalty becomes active [m]."""

    # Observation config
    include_z: bool = False
    include_orientation: bool = False
    rotation_repr: str = "tan_norm"

    max_obs_distance: float = 4.0
    """Maximum distance for target observation clipping [m]. Positions beyond this are clipped."""

    # Local Heightmap Configuration
    heightmap_grid_size: tuple[float, float] = (1.6, 1.6)
    heightmap_grid_res: float = 0.1
    heightmap_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Rewards
    rewards_weights: OrderedDict[str, float] = field(
        default_factory=lambda: OrderedDict(
            approach_tracking=4.0,
            distance_improvement=2.0,
            near_object_speed_penalty=-4.0,
            scene_collision=-10.0,
            velocity_penalty=-10.0,
            action_rate_l2=-0.01,
            joint_limit=-0.1,
            undesired_contacts=-0.1,
            energy_cost=-0.0001,
        )
    )

    # Termination
    base_height_threshold: float = 0.3
    gravity_error_threshold: float = 0.7

    # Velocity constraints
    max_linear_velocity: float = 1.5
    """Maximum allowed linear velocity [m/s]."""

    # Spawn configuration
    robot_clearance_radius: float = 0.3
    """Minimum clearance from obstacles when sampling robot start positions [m]."""

    object_clearance_radius: float = 0.25
    """Minimum clearance from obstacles when sampling object positions [m].
    Can be smaller than robot_clearance_radius since objects are smaller."""

    min_goal_distance: float = 1.5
    """Minimum distance between start and goal positions [m]."""

    max_goal_distance: float = 3.0
    """Maximum distance between start and goal positions [m]."""

    randomize_scene_on_reset: bool = True
    """Whether resetting environments are reassigned to randomly sampled scenes.

    Disable this for deterministic evaluation to preserve the scene manager's
    round-robin environment assignment.
    """

    skip_internal_pose_sampling: bool = False
    """Whether a parent composite task owns robot/object pose sampling.

    Scene assignment still occurs according to ``randomize_scene_on_reset``.
    """

    # Debug/Hardcoded positions
    # List of tuples (robot_pos, object_pos). Each pos is [x, y, z].
    fixed_start_poses: list[tuple[list[float], list[float]]] | None = None

    object_height: float = 0.2
    """Object root height above the sampled floor [m]. Set to -1.0 to use the asset's default root height."""

    # Observation space (auto-populated from observation_manager)
    observation_space: dict[str, int] = field(default_factory=dict)

    # ObservationManager configuration - will be set in __post_init__
    observation_manager: ObservationManagerCfg | None = None

    def __post_init__(self):
        """Initialize observation manager with scene heightmap and target location features."""
        self.observation_manager = ObservationManagerCfg(
            features=[
                SceneHeightmapFeatureCfg(
                    name="local_heightmap",
                    grid_size=self.heightmap_grid_size,
                    grid_resolution=self.heightmap_grid_res,
                    scale=1.0,
                    offset=self.heightmap_offset,
                ),
                TargetLocationFeatureCfg(
                    name="target_location",
                    include_z=self.include_z,
                    include_orientation=self.include_orientation,
                    rotation_repr=self.rotation_repr,
                    scale=1.0,
                    max_obs_distance=self.max_obs_distance,
                ),
            ]
        )


class SceneNavigateToObjectTask(BaseTask):
    """Task for navigating to an object in a scene.

    Combines scene navigation (heightmap observations, collision detection)
    with object approach (navigate toward object location).

    Uses scene manager for:
    - Heightmap observations
    - Collision detection
    - Valid position sampling
    """

    cfg: SceneNavigateToObjectTaskCfg

    def __init__(self, cfg: SceneNavigateToObjectTaskCfg, env: "DirectRLEnv"):
        super().__init__(cfg, env)

        # Rotation representation dimension
        self._rot_dim = ROTATION_DIMS.get(cfg.rotation_repr, 6)

        # Get body indices
        self._anchor_body_ids, _ = self.robot.find_bodies(self.cfg.anchor_body_name)
        self._collision_body_ids, _ = self.robot.find_bodies(self.cfg.collision_body_names)

        self._contact_body_ids, _ = self.env.contact_sensor.find_bodies(self.cfg.contact_body_names)
        self._non_contact_body_ids = [i for i in range(self.robot.num_bodies) if i not in self._contact_body_ids]

        # Distance buffers
        self._object_distance = torch.zeros(self.num_envs, device=self.device)
        self._prev_object_distance = torch.zeros(self.num_envs, device=self.device)

        # Scene state
        self.is_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_object_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_fallen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.collision_count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self._in_approach_time = torch.zeros(self.num_envs, device=self.device)

        # Buffer to store start/object positions during reset
        self._reset_start_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._reset_object_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._reset_object_rot_w = torch.zeros(self.num_envs, 4, device=self.device)
        self._reset_object_rot_w[:, 0] = 1.0  # Identity quaternion

        # Target pose in world frame (object position - for TargetLocationFeature)
        self._target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
        self._target_quat_w[:, 0] = 1.0

    # Properties for TargetLocationFeature to access
    @property
    def target_pos_w(self) -> torch.Tensor:
        """Target position in world frame (object position)."""
        return self._target_pos_w

    @property
    def target_quat_w(self) -> torch.Tensor:
        """Target quaternion in world frame (object orientation)."""
        return self._target_quat_w

    def _reset_impl(self, env_ids: torch.Tensor) -> None:
        """Reset task state."""
        self._object_distance[env_ids] = 0.0
        self._prev_object_distance[env_ids] = 0.0
        self.is_collision[env_ids] = False
        self.is_object_collision[env_ids] = False
        self.is_fallen[env_ids] = False
        self.collision_count[env_ids] = 0
        self._in_approach_time[env_ids] = 0.0

        # Assign scenes to environments when requested. Evaluation can preserve
        # the SceneManager's deterministic round-robin assignment instead.
        if self.cfg.randomize_scene_on_reset:
            self.scene_manager.assign_scenes_to_envs(env_ids)
        if self.cfg.skip_internal_pose_sampling:
            return

        # Sample coupled start and object positions
        if self.cfg.fixed_start_poses is not None and len(self.cfg.fixed_start_poses) > 0:
            indices = torch.randint(0, len(self.cfg.fixed_start_poses), (len(env_ids),), device=self.device)
            fixed_poses = self.cfg.fixed_start_poses
            robot_poses = torch.tensor([p[0] for p in fixed_poses], device=self.device, dtype=torch.float)
            object_poses = torch.tensor([p[1] for p in fixed_poses], device=self.device, dtype=torch.float)

            start_pos = robot_poses[indices]
            object_pos = object_poses[indices]

            # Handle 2D inputs by padding with 0 (assuming Z=0 or unused)
            if start_pos.shape[1] == 2:
                start_pos = torch.cat([start_pos, torch.zeros((len(env_ids), 1), device=self.device)], dim=1)
            if object_pos.shape[1] == 2:
                object_pos = torch.cat([object_pos, torch.zeros((len(env_ids), 1), device=self.device)], dim=1)

            self._reset_start_pos[env_ids] = start_pos
            self._reset_object_pos[env_ids] = object_pos
        else:
            start_pos, object_pos = self.scene_manager.sample_floor_position_star(
                env_ids,
                center_clearance_radius=self.cfg.robot_clearance_radius,
                satellite_constraints=[
                    (self.cfg.object_clearance_radius, self.cfg.min_goal_distance, self.cfg.max_goal_distance)
                ],
            )
            self._reset_start_pos[env_ids] = start_pos
            self._reset_object_pos[env_ids] = object_pos

        self._sample_reset_object_rotation(env_ids)

    def _sample_reset_object_rotation(self, env_ids: torch.Tensor) -> None:
        """Sample object yaw and compose it with the asset's default rotation."""
        obj = self.scene_manager.get_object(self.cfg.object_name)
        obj_init_rot = obj.data.default_root_state[env_ids, 3:7].clone()
        obj_yaw = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * np.pi
        yaw_rotation = quat_from_euler_xyz(roll=torch.zeros_like(obj_yaw), pitch=torch.zeros_like(obj_yaw), yaw=obj_yaw)
        self._reset_object_rot_w[env_ids] = math_utils.quat_mul(yaw_rotation, obj_init_rot)

    def _reset_robot(self, env_ids: torch.Tensor) -> None:
        """Reset robot to valid floor position."""
        # Use pre-sampled start positions
        floor_pos = self._reset_start_pos[env_ids]

        # Randomize yaw
        rand_yaw = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * np.pi
        quat = quat_from_euler_xyz(rand_yaw * 0, rand_yaw * 0, rand_yaw)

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

    def get_object_spawn_z(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return the object's world-space root height at reset."""
        height = self.cfg.object_height
        if height == -1.0:
            obj = self.scene_manager.get_object(self.cfg.object_name)
            height = obj.data.default_root_state[env_ids, 2]
        return self._reset_object_pos[env_ids, 2] + height

    def _reset_scene(self, env_ids: torch.Tensor) -> None:
        """Place the object at its sampled floor position."""
        n = len(env_ids)
        root_state = torch.zeros(n, 13, device=self.device)
        root_state[:, :2] = self._reset_object_pos[env_ids, :2]
        root_state[:, 2] = self.get_object_spawn_z(env_ids)
        root_state[:, 3:7] = self._reset_object_rot_w[env_ids]

        self.scene_manager.reset_object_state(self.cfg.object_name, root_state, env_ids)

    def _compute_impl(self, dt: float, active_ids: torch.Tensor) -> None:
        """Update task state."""
        # Get object pose
        obj_pos_w, obj_quat_w, mask = self.scene_manager.get_object_pose(self.cfg.object_name)

        # Update target position (object position in world frame for TargetLocationFeature)
        self._target_pos_w = obj_pos_w.clone()
        self._target_quat_w = obj_quat_w.clone()

        # Get robot anchor pose
        robot_pos = self.robot.data.body_pos_w[:, self._anchor_body_ids[0], :]
        robot_quat = self.robot.data.root_quat_w

        # Compute distance (XY only for approach)
        pos_diff_xy = obj_pos_w[:, :2] - robot_pos[:, :2]
        self._object_distance = torch.norm(pos_diff_xy, dim=-1)

        # Initialize prev distance on first step
        just_reset = self._prev_object_distance == 0.0
        self._prev_object_distance[just_reset] = self._object_distance[just_reset]

        # Check collision with scene
        geo_collision = torch.zeros(len(active_ids), dtype=torch.bool, device=self.device)
        phys_collision = torch.zeros(len(active_ids), dtype=torch.bool, device=self.device)

        # 1. Geometric Collision Check (Occupancy / Heightmap)
        if self.cfg.enable_geo_collision:
            collision_mask = self.scene_manager.check_collision(
                self.robot.data.body_pos_w[active_ids],
                env_ids=active_ids,
                buffer=-0.05,  # Allow 5cm penetration for feet
            )
            geo_collision = torch.any(collision_mask[:, self._collision_body_ids], dim=1)

            # 1b. Object Mesh Collision Check (object surface points vs scene occupancy)
            if self.cfg.check_object_scene_collision:
                obj_points_w, obj_mask = self.scene_manager.sample_object_mesh_points(
                    self.cfg.object_name, env_ids=active_ids
                )
                obj_collision_mask = self.scene_manager.check_collision(
                    obj_points_w, env_ids=active_ids, buffer=self.cfg.object_collision_buffer
                )
                obj_geo_collision = torch.any(obj_collision_mask, dim=1) & obj_mask
                self.is_object_collision[active_ids] = obj_geo_collision
                geo_collision = geo_collision | obj_geo_collision

        # 2. Physics Collision Check (Contact Forces)
        if self.cfg.enable_phys_collision:
            contact_forces = self.env.contact_sensor.data.net_forces_w_history[
                active_ids, ...
            ]  # (N, history, num_bodies, 3)
            contact_magnitudes = torch.norm(contact_forces, dim=-1)
            phys_collision_mask = torch.all(
                contact_magnitudes[..., self._non_contact_body_ids] > self.cfg.collision_force_threshold, dim=1
            )
            phys_collision = torch.any(phys_collision_mask, dim=1)

        self.is_collision[active_ids] = geo_collision | phys_collision

        # Update consecutive collision count
        self.collision_count[active_ids] = torch.where(
            self.is_collision[active_ids],
            self.collision_count[active_ids] + 1,
            torch.zeros_like(self.collision_count[active_ids]),
        )

        # Check falling (height-based: more robust to intentional bending)
        base_pos = self.robot.data.body_pos_w[active_ids, self._anchor_body_ids[0], :]
        base_height = base_pos[:, 2] - self.env.terrain.env_origins[active_ids, 2]
        self.is_fallen[active_ids] = base_height < self.cfg.base_height_threshold

        # Check success: robot must approach the object and slow down near it.
        root_lin_vel = self.robot.data.root_lin_vel_w[active_ids]
        lin_vel_magnitude = torch.norm(root_lin_vel[:, :2], dim=-1)
        near_object = self._object_distance[active_ids] < self.cfg.approach_distance
        slow_enough = lin_vel_magnitude < self.cfg.approach_success_speed_threshold
        stable_approach = near_object & slow_enough & (~self.is_collision[active_ids])

        if self.cfg.approach_success_dwell_time > 0.0:
            self._in_approach_time[active_ids] = torch.where(
                stable_approach,
                self._in_approach_time[active_ids] + dt,
                torch.zeros_like(self._in_approach_time[active_ids]),
            )
            self._success_buf[active_ids] = self._in_approach_time[active_ids] >= self.cfg.approach_success_dwell_time
        else:
            self._in_approach_time[active_ids] = 0.0
            self._success_buf[active_ids] = stable_approach

        # Check termination
        self._check_termination(active_ids)
        self._success_buf[active_ids] &= ~self._failure_buf[active_ids]

        # Metrics
        if self._active_mask.any():
            if "object_distance" not in self._metrics:
                self._metrics["object_distance"] = torch.zeros(self.num_envs, device=self.device)
            self._metrics["object_distance"][self._active_mask] = self._object_distance[self._active_mask]

    def _check_termination(self, active_ids: torch.Tensor) -> None:
        terminate = self.is_fallen[active_ids]
        if self.cfg.terminate_on_collision:
            terminate |= self.collision_count[active_ids] >= self.cfg.collision_termination_steps
        self._failure_buf[active_ids] = terminate

    def _get_rewards_impl(self) -> dict[str, torch.Tensor]:
        """Compute task rewards."""
        rewards = {}

        # Approach tracking (RBF kernel)
        rewards["approach_tracking"] = math_utils.rbf_kernel(self._object_distance.unsqueeze(-1), 0.5).squeeze(-1)

        # Distance improvement
        distance_delta = self._prev_object_distance - self._object_distance
        rewards["distance_improvement"] = self._clamp_distance_improvement(distance_delta)
        self._prev_object_distance = self._object_distance.clone()

        # Scene collision penalty
        rewards["scene_collision"] = self.is_collision.float()

        # Velocity penalty
        root_lin_vel = self.robot.data.root_lin_vel_w
        lin_vel_magnitude = torch.norm(root_lin_vel[:, :2], dim=-1)
        rewards["velocity_penalty"] = torch.where(
            lin_vel_magnitude > self.cfg.max_linear_velocity,
            torch.ones_like(lin_vel_magnitude),
            torch.zeros_like(lin_vel_magnitude),
        )

        slowdown_band = max(self.cfg.slowdown_distance - self.cfg.approach_distance, 1e-6)
        near_object_weight = torch.clamp(
            (self.cfg.slowdown_distance - self._object_distance) / slowdown_band,
            min=0.0,
            max=1.0,
        )
        near_object_speed_penalty = torch.clamp(
            (lin_vel_magnitude - self.cfg.approach_success_speed_threshold)
            / max(self.cfg.approach_success_speed_threshold, 1e-6),
            min=0.0,
            max=1.0,
        )
        rewards["near_object_speed_penalty"] = near_object_weight * near_object_speed_penalty

        # Common penalties
        rewards.update(self._get_common_penalties())

        return rewards


# =============================================================================
# Phase 2: Scene Pick Object Task
# =============================================================================


@configclass
class ScenePickObjectTaskCfg(BaseTaskCfg):
    """Configuration for picking up an object in a scene."""

    task_name: str = "scene_pick_object"
    task_episode_length: float = 5.0

    object_name: str = "cube"
    hand_body_names: list[str] = [".*_wrist_yaw_link"]
    anchor_body_name: str = "pelvis"

    collision_body_names: list[str] = field(
        default_factory=lambda: [".*_ankle_roll_link", ".*_knee_link", ".*_wrist_yaw_link"]
    )
    contact_body_names: list[str] = field(default_factory=lambda: [".*_ankle_roll_link", ".*_wrist_.*"])
    """Body names that are allowed to contact the world (e.g. feet)."""

    terminate_on_collision: bool = True
    """Whether to terminate the episode on collision."""

    enable_geo_collision: bool = True
    """Whether to enable geometric (occupancy/heightmap) collision detection."""

    enable_phys_collision: bool = True
    """Whether to enable physics (contact force) collision detection."""

    collision_termination_steps: int = 1
    """Number of consecutive collision steps required to trigger termination."""

    collision_force_threshold: float = 10.0
    """Threshold for contact forces to be considered a collision [N]."""

    check_object_scene_collision: bool = True
    """Whether to check if the object mesh collides with the scene occupancy."""

    object_collision_buffer: float = -0.05
    """Buffer for object-scene collision check [m]. Negative allows penetration."""

    # Success thresholds
    hand_object_threshold: float = 0.3
    """Distance between hand and object for successful pick [m]."""

    lift_height: float = 0.5
    """Height object must be lifted to confirm pick [m]."""

    # Local Heightmap Configuration
    heightmap_grid_size: tuple[float, float] = (1.6, 1.6)
    heightmap_grid_res: float = 0.1
    heightmap_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Rewards
    rewards_weights: OrderedDict[str, float] = field(
        default_factory=lambda: OrderedDict(
            hand_object_tracking=0.4,
            lift_reward=0.3,
            object_velocity_penalty=0.1,
            scene_collision=-2.0,
            action_rate_l2=-0.1,
            joint_limit=-10.0,
            undesired_contacts=-0.1,
            energy_cost=-0.0001,
        )
    )

    # Termination
    base_height_threshold: float = 0.3
    gravity_error_threshold: float = 0.7

    # Observation space (auto-populated from observation_manager)
    observation_space: dict[str, int] = field(default_factory=dict)

    # ObservationManager configuration - will be set in __post_init__
    observation_manager: ObservationManagerCfg | None = None

    def __post_init__(self):
        """Initialize observation manager with scene heightmap and object features."""
        self.observation_manager = ObservationManagerCfg(
            features=[
                # Scene heightmap
                SceneHeightmapFeatureCfg(
                    name="local_heightmap",
                    grid_size=self.heightmap_grid_size,
                    grid_resolution=self.heightmap_grid_res,
                    scale=1.0,
                    offset=self.heightmap_offset,
                ),
                # Object state (pose relative to robot)
                ObjectStateFeatureCfg(
                    name="object_state",
                    object_name=self.object_name,
                    num_history_obs=3,
                    rotation_repr="tan_norm",
                ),
                # Interaction geometry
                ObjectIGFeatureCfg(
                    name="object_ig",
                    object_name=self.object_name,
                ),
                # Basis point set
                ObjectBPSFeatureCfg(
                    name="object_bps",
                    object_name=self.object_name,
                    num_points=512,
                    visualize=False,
                ),
            ]
        )


class ScenePickObjectTask(BaseTask):
    """Task for picking up an object in a scene.

    The policy observes the local heightmap, and the task penalizes scene collisions.

    Success requires:
    1. Object is lifted above initial height
    2. No severe collisions with scene
    """

    cfg: ScenePickObjectTaskCfg

    def __init__(self, cfg: ScenePickObjectTaskCfg, env: "DirectRLEnv"):
        super().__init__(cfg, env)

        # Get body indices
        self._hand_ids, _ = self.robot.find_bodies(self.cfg.hand_body_names)
        self._anchor_body_ids, _ = self.robot.find_bodies(self.cfg.anchor_body_name)
        self._collision_body_ids, _ = self.robot.find_bodies(self.cfg.collision_body_names)

        self._contact_body_ids, _ = self.env.contact_sensor.find_bodies(self.cfg.contact_body_names)
        self._non_contact_body_ids = [i for i in range(self.robot.num_bodies) if i not in self._contact_body_ids]

        # State buffers
        self._hand_object_distance = torch.zeros(self.num_envs, device=self.device)
        self._object_initial_height = torch.zeros(self.num_envs, device=self.device)
        self._object_current_height = torch.zeros(self.num_envs, device=self.device)
        self._hand_to_object_local = torch.zeros(self.num_envs, 3, device=self.device)

        # Scene state
        self.is_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_object_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_fallen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.collision_count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

    def _reset_impl(self, env_ids: torch.Tensor) -> None:
        """Reset task state."""
        # Store initial object height
        obj_pos_w, _, _ = self.scene_manager.get_object_pose(self.cfg.object_name)
        self._object_initial_height[env_ids] = obj_pos_w[env_ids, 2]
        self._hand_object_distance[env_ids] = 0.0
        self.is_collision[env_ids] = False
        self.is_object_collision[env_ids] = False
        self.is_fallen[env_ids] = False
        self.collision_count[env_ids] = 0

    def _reset_robot(self, env_ids: torch.Tensor) -> None:
        """Override: Don't reset robot (assume positioned by previous phase)."""
        pass

    def _reset_scene(self, env_ids: torch.Tensor) -> None:
        """Override: Don't reset scene (object position set by previous phase)."""
        pass

    def _compute_impl(self, dt: float, active_ids: torch.Tensor) -> None:
        """Update task state."""
        # Get poses
        obj_pos_w, obj_quat_w, mask = self.scene_manager.get_object_pose(self.cfg.object_name)
        hand_pos_w = self.robot.data.body_pos_w[:, self._hand_ids[0], :]
        robot_quat = self.robot.data.root_quat_w

        # Hand to object vector (local frame)
        hand_to_obj_w = obj_pos_w - hand_pos_w
        self._hand_to_object_local = math_utils.quat_apply(math_utils.quat_inv(robot_quat), hand_to_obj_w)

        # Distances
        self._hand_object_distance = torch.norm(hand_to_obj_w, dim=-1)
        self._object_current_height = obj_pos_w[:, 2]

        # Check collision with scene
        geo_collision = torch.zeros(len(active_ids), dtype=torch.bool, device=self.device)
        phys_collision = torch.zeros(len(active_ids), dtype=torch.bool, device=self.device)

        # 1. Geometric Collision Check (Occupancy / Heightmap)
        if self.cfg.enable_geo_collision:
            collision_mask = self.scene_manager.check_collision(
                self.robot.data.body_pos_w[active_ids],
                env_ids=active_ids,
                buffer=-0.05,
            )
            geo_collision = torch.any(collision_mask[:, self._collision_body_ids], dim=1)

            # 1b. Object Mesh Collision Check (object surface points vs scene occupancy)
            if self.cfg.check_object_scene_collision:
                obj_points_w, obj_mask = self.scene_manager.sample_object_mesh_points(
                    self.cfg.object_name, env_ids=active_ids
                )
                obj_collision_mask = self.scene_manager.check_collision(
                    obj_points_w, env_ids=active_ids, buffer=self.cfg.object_collision_buffer
                )
                obj_geo_collision = torch.any(obj_collision_mask, dim=1) & obj_mask
                self.is_object_collision[active_ids] = obj_geo_collision
                geo_collision = geo_collision | obj_geo_collision

        # 2. Physics Collision Check (Contact Forces)
        if self.cfg.enable_phys_collision:
            contact_forces = self.env.contact_sensor.data.net_forces_w_history[
                active_ids, ...
            ]  # (N, history, num_bodies, 3)
            contact_magnitudes = torch.norm(contact_forces, dim=-1)
            phys_collision_mask = torch.all(
                contact_magnitudes[..., self._non_contact_body_ids] > self.cfg.collision_force_threshold, dim=1
            )
            phys_collision = torch.any(phys_collision_mask, dim=1)

        self.is_collision[active_ids] = geo_collision | phys_collision

        # Update consecutive collision count
        self.collision_count[active_ids] = torch.where(
            self.is_collision[active_ids],
            self.collision_count[active_ids] + 1,
            torch.zeros_like(self.collision_count[active_ids]),
        )

        # Check falling (height-based: more robust to intentional bending)
        base_pos = self.robot.data.body_pos_w[active_ids, self._anchor_body_ids[0], :]
        base_height = base_pos[:, 2] - self.env.terrain.env_origins[active_ids, 2]
        self.is_fallen[active_ids] = base_height < self.cfg.base_height_threshold

        # Check success: object lifted
        height_gain = self._object_current_height - self._object_initial_height
        object_lifted = height_gain > self.cfg.lift_height

        self._success_buf = object_lifted

        # Check termination
        self._check_termination(active_ids)

        # Metrics
        if self._active_mask.any():
            if "hand_object_distance" not in self._metrics:
                self._metrics["hand_object_distance"] = torch.zeros(self.num_envs, device=self.device)
                self._metrics["object_height_gain"] = torch.zeros(self.num_envs, device=self.device)
            self._metrics["hand_object_distance"][self._active_mask] = self._hand_object_distance[self._active_mask]
            self._metrics["object_height_gain"][self._active_mask] = height_gain[self._active_mask]

    def _check_termination(self, active_ids: torch.Tensor) -> None:
        terminate = self.is_fallen[active_ids]
        if self.cfg.terminate_on_collision:
            terminate |= self.collision_count[active_ids] >= self.cfg.collision_termination_steps
        self._failure_buf[active_ids] = terminate

    def _get_rewards_impl(self) -> dict[str, torch.Tensor]:
        """Compute task rewards."""
        rewards = {}

        # Hand-object tracking (RBF kernel)
        rewards["hand_object_tracking"] = math_utils.rbf_kernel(self._hand_object_distance.unsqueeze(-1), 0.25).squeeze(
            -1
        )

        # Lift reward (based on height gain)
        height_gain = self._object_current_height - self._object_initial_height
        rewards["lift_reward"] = torch.clamp(height_gain / self.cfg.lift_height, 0.0, 1.0)

        # Object velocity penalty (slower is better)
        obj_lin_vel_w, _ = self.scene_manager.get_object_velocity(self.cfg.object_name)
        obj_speed = torch.norm(obj_lin_vel_w, dim=-1)
        rewards["object_velocity_penalty"] = torch.exp(-1.0 * obj_speed)

        # Scene collision penalty
        rewards["scene_collision"] = self.is_collision.float()

        # Common penalties
        rewards.update(self._get_common_penalties())

        return rewards


# =============================================================================
# Phase 3: Scene Carry Object Task
# =============================================================================


@configclass
class SceneCarryObjectTaskCfg(BaseTaskCfg):
    """Configuration for carrying an object to target location in a scene."""

    task_name: str = "scene_carry_object"
    task_episode_length: float = 10.0

    object_name: str = "cube"
    anchor_body_name: str = "pelvis"

    collision_body_names: list[str] = field(
        default_factory=lambda: [".*_ankle_roll_link", ".*_knee_link", ".*_wrist_yaw_link"]
    )
    contact_body_names: list[str] = field(default_factory=lambda: [".*_ankle_roll_link", ".*_wrist_.*"])
    """Body names that are allowed to contact the world (e.g. feet)."""

    terminate_on_collision: bool = True
    """Whether to terminate the episode on collision."""

    enable_geo_collision: bool = True
    """Whether to enable geometric (occupancy/heightmap) collision detection."""

    enable_phys_collision: bool = True
    """Whether to enable physics (contact force) collision detection."""

    collision_termination_steps: int = 1
    """Number of consecutive collision steps required to trigger termination."""

    collision_force_threshold: float = 10.0
    """Threshold for contact forces to be considered a collision [N]."""

    check_object_scene_collision: bool = True
    """Whether to check if the object mesh collides with the scene occupancy."""

    object_collision_buffer: float = -0.05
    """Buffer for object-scene collision check [m]. Negative allows penetration."""

    # Success threshold
    position_threshold: float = 0.5
    """Distance to target for success [m]."""

    # Sampling configuration
    target_clearance_radius: float = 0.15

    # Debug/Hardcoded positions
    # List of goal positions. Each pos is [x, y, z].
    fixed_target_poses: list[list[float]] | None = None
    """Optional target positions relative to each environment origin for deterministic debugging."""

    skip_internal_target_sampling: bool = False
    """Whether a parent composite task is responsible for sampling the carry target."""

    min_goal_distance: float = 1.5
    """Minimum distance between start and goal positions [m]."""

    max_goal_distance: float = 3.0
    """Maximum distance between start and goal positions [m]."""

    # Penalties
    drop_height_threshold: float = 0.3
    """If object drops below this height (relative to initial), task fails."""

    # Local Heightmap Configuration
    heightmap_grid_size: tuple[float, float] = (1.6, 1.6)
    heightmap_grid_res: float = 0.1
    heightmap_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Rewards
    rewards_weights: OrderedDict[str, float] = field(
        default_factory=lambda: OrderedDict(
            target_tracking=0.25,
            distance_improvement=0.15,
            object_hold_bonus=0.25,
            scene_collision=-2.0,
            velocity_penalty=-1.0,
            object_velocity_penalty=0.05,
            action_rate_l2=-0.1,
            joint_limit=-10.0,
            undesired_contacts=-0.1,
            energy_cost=-0.0001,
        )
    )

    # Termination
    base_height_threshold: float = 0.3
    gravity_error_threshold: float = 0.7

    # Velocity constraints
    max_linear_velocity: float = 1.5

    # Observation config
    include_z: bool = False
    include_orientation: bool = False
    rotation_repr: str = "tan_norm"

    max_obs_distance: float = 4.0
    """Maximum distance for target observation clipping [m]. Positions beyond this are clipped."""

    # Observation space (auto-populated from observation_manager)
    observation_space: dict[str, int] = field(default_factory=dict)

    # ObservationManager configuration - will be set in __post_init__
    observation_manager: ObservationManagerCfg | None = None

    def __post_init__(self):
        """Initialize observation manager with scene heightmap, object state, and target features."""
        self.observation_manager = ObservationManagerCfg(
            features=[
                # Scene heightmap
                SceneHeightmapFeatureCfg(
                    name="local_heightmap",
                    grid_size=self.heightmap_grid_size,
                    grid_resolution=self.heightmap_grid_res,
                    scale=1.0,
                    offset=self.heightmap_offset,
                ),
                # Object state (pose relative to robot)
                ObjectStateFeatureCfg(
                    name="object_state",
                    object_name=self.object_name,
                    num_history_obs=3,
                    rotation_repr=self.rotation_repr,
                ),
                # Interaction geometry
                ObjectIGFeatureCfg(
                    name="object_ig",
                    object_name=self.object_name,
                ),
                # Basis point set
                ObjectBPSFeatureCfg(name="object_bps", object_name=self.object_name, num_points=512, visualize=False),
                # Target location
                TargetLocationFeatureCfg(
                    name="target_location",
                    include_z=self.include_z,
                    include_orientation=self.include_orientation,
                    rotation_repr=self.rotation_repr,
                    scale=1.0,
                    max_obs_distance=self.max_obs_distance,
                ),
            ]
        )


class SceneCarryObjectTask(BaseTask):
    """Task for carrying an object to a target location in a scene.

    Combines object carrying with scene navigation:
    - Heightmap observations for obstacle awareness
    - Scene collision detection
    - Target sampled from valid floor positions
    """

    cfg: SceneCarryObjectTaskCfg

    def __init__(self, cfg: SceneCarryObjectTaskCfg, env: "DirectRLEnv"):
        super().__init__(cfg, env)

        self._anchor_body_ids, _ = self.robot.find_bodies(self.cfg.anchor_body_name)
        self._collision_body_ids, _ = self.robot.find_bodies(self.cfg.collision_body_names)

        self._contact_body_ids, _ = self.env.contact_sensor.find_bodies(self.cfg.contact_body_names)
        self._non_contact_body_ids = [i for i in range(self.robot.num_bodies) if i not in self._contact_body_ids]

        # Compute rotation dimension
        self._rot_dim = ROTATION_DIMS.get(cfg.rotation_repr, 6)
        cfg.observation_space["target_location"] = 3 + self._rot_dim + 1

        # Target buffers
        self._target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_pos_local = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
        self._target_quat_w[:, 0] = 1.0
        self._target_quat_local = torch.zeros(self.num_envs, 4, device=self.device)
        self._target_quat_local[:, 0] = 1.0

        # Distance and state buffers
        self._object_target_distance = torch.zeros(self.num_envs, device=self.device)
        self._prev_object_target_distance = torch.zeros(self.num_envs, device=self.device)
        self._object_initial_height = torch.zeros(self.num_envs, device=self.device)

        # Scene state
        self.is_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_object_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_fallen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.collision_count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

    # Properties for TargetLocationFeature to access
    @property
    def target_pos_w(self) -> torch.Tensor:
        """Target position in world frame (for ObservationManager features)."""
        return self._target_pos_w

    @property
    def target_quat_w(self) -> torch.Tensor:
        """Target quaternion in world frame (for ObservationManager features)."""
        return self._target_quat_w

    def _sample_target_positions(
        self, env_ids: torch.Tensor, reference_positions: torch.Tensor, *, floor_positions: torch.Tensor | None = None
    ) -> None:
        """Set carry goals from fixed poses or sampled floor positions."""
        target_pos_w = floor_positions
        if self.cfg.fixed_target_poses is not None and len(self.cfg.fixed_target_poses) > 0:
            indices = torch.randint(0, len(self.cfg.fixed_target_poses), (len(env_ids),), device=self.device)
            fixed_targets = torch.tensor(self.cfg.fixed_target_poses, device=self.device, dtype=torch.float)
            target_pos = fixed_targets[indices]

            if target_pos.shape[1] == 2:
                target_pos = torch.cat([target_pos, torch.zeros((len(env_ids), 1), device=self.device)], dim=1)

            target_pos_w = target_pos + self.env.terrain.env_origins[env_ids]
        elif target_pos_w is None:
            target_pos_w = self.scene_manager.sample_floor_positions(
                env_ids,
                clearance_radius=self.cfg.target_clearance_radius,
                reference_positions=reference_positions,
                min_dist=self.cfg.min_goal_distance,
                max_dist=self.cfg.max_goal_distance,
            )

        self._target_pos_w[env_ids] = target_pos_w
        self._target_pos_w[env_ids, 2] += 0.3

    def _reset_impl(self, env_ids: torch.Tensor) -> None:
        """Reset task state and sample new target from scene."""
        # Get current object position as start reference
        obj_pos_w, _, _ = self.scene_manager.get_object_pose(self.cfg.object_name)
        self._object_initial_height[env_ids] = obj_pos_w[env_ids, 2]

        if not self.cfg.skip_internal_target_sampling:
            self._sample_target_positions(env_ids, obj_pos_w[env_ids])

        # Reset buffers
        self._object_target_distance[env_ids] = 0.0
        self._prev_object_target_distance[env_ids] = 0.0
        self.is_collision[env_ids] = False
        self.is_object_collision[env_ids] = False
        self.is_fallen[env_ids] = False
        self.collision_count[env_ids] = 0

    def _reset_robot(self, env_ids: torch.Tensor) -> None:
        """Override: Don't reset robot (assume already holding object)."""
        pass

    def _reset_scene(self, env_ids: torch.Tensor) -> None:
        """Override: Don't reset scene (assume object in hand)."""
        pass

    def _compute_impl(self, dt: float, active_ids: torch.Tensor) -> None:
        """Update task state."""
        # Get object and robot poses
        obj_pos_w, _, mask = self.scene_manager.get_object_pose(self.cfg.object_name)
        robot_pos = self.robot.data.body_pos_w[:, self._anchor_body_ids[0], :]
        robot_quat = self.robot.data.root_quat_w

        # Target in heading frame (yaw-only)
        heading_quat = math_utils.yaw_quat(robot_quat)
        target_diff = self._target_pos_w - robot_pos
        self._target_pos_local = math_utils.quat_apply(math_utils.quat_inv(heading_quat), target_diff)
        self._target_quat_local = math_utils.quat_mul(math_utils.quat_inv(heading_quat), self._target_quat_w)

        # Distance from object to target
        obj_to_target = self._target_pos_w - obj_pos_w
        self._object_target_distance = torch.norm(obj_to_target[:, :2], dim=-1)

        # Initialize prev distance
        just_reset = self._prev_object_target_distance == 0.0
        self._prev_object_target_distance[just_reset] = self._object_target_distance[just_reset]

        # Check collision with scene
        geo_collision = torch.zeros(len(active_ids), dtype=torch.bool, device=self.device)
        phys_collision = torch.zeros(len(active_ids), dtype=torch.bool, device=self.device)

        # 1. Geometric Collision Check (Occupancy / Heightmap)
        if self.cfg.enable_geo_collision:
            collision_mask = self.scene_manager.check_collision(
                self.robot.data.body_pos_w[active_ids],
                env_ids=active_ids,
                buffer=-0.05,
            )
            geo_collision = torch.any(collision_mask[:, self._collision_body_ids], dim=1)

            # 1b. Object Mesh Collision Check (object surface points vs scene occupancy)
            if self.cfg.check_object_scene_collision:
                obj_points_w, obj_mask = self.scene_manager.sample_object_mesh_points(
                    self.cfg.object_name, env_ids=active_ids
                )
                obj_collision_mask = self.scene_manager.check_collision(
                    obj_points_w, env_ids=active_ids, buffer=self.cfg.object_collision_buffer
                )
                obj_geo_collision = torch.any(obj_collision_mask, dim=1) & obj_mask
                self.is_object_collision[active_ids] = obj_geo_collision
                geo_collision = geo_collision | obj_geo_collision

        # 2. Physics Collision Check (Contact Forces)
        if self.cfg.enable_phys_collision:
            contact_forces = self.env.contact_sensor.data.net_forces_w_history[
                active_ids, ...
            ]  # (N, history, num_bodies, 3)
            contact_magnitudes = torch.norm(contact_forces, dim=-1)
            phys_collision_mask = torch.all(
                contact_magnitudes[..., self._non_contact_body_ids] > self.cfg.collision_force_threshold, dim=1
            )
            phys_collision = torch.any(phys_collision_mask, dim=1)

        self.is_collision[active_ids] = geo_collision | phys_collision

        # Update consecutive collision count
        self.collision_count[active_ids] = torch.where(
            self.is_collision[active_ids],
            self.collision_count[active_ids] + 1,
            torch.zeros_like(self.collision_count[active_ids]),
        )

        # Check falling (height-based: more robust to intentional bending)
        base_pos = self.robot.data.body_pos_w[active_ids, self._anchor_body_ids[0], :]
        base_height = base_pos[:, 2] - self.env.terrain.env_origins[active_ids, 2]
        self.is_fallen[active_ids] = base_height < self.cfg.base_height_threshold

        # Check success
        self._success_buf = self._object_target_distance < self.cfg.position_threshold

        # Check if object was dropped
        height_drop = self._object_initial_height - obj_pos_w[:, 2]
        object_dropped = height_drop > self.cfg.drop_height_threshold

        # Check termination
        self._check_termination(active_ids, object_dropped)

        # Metrics
        if self._active_mask.any():
            if "object_target_distance" not in self._metrics:
                self._metrics["object_target_distance"] = torch.zeros(self.num_envs, device=self.device)
            self._metrics["object_target_distance"][self._active_mask] = self._object_target_distance[self._active_mask]

    def _check_termination(self, active_ids: torch.Tensor, object_dropped: torch.Tensor) -> None:
        terminate = object_dropped[active_ids] | self.is_fallen[active_ids]
        if self.cfg.terminate_on_collision:
            terminate |= self.collision_count[active_ids] >= self.cfg.collision_termination_steps
        self._failure_buf[active_ids] = terminate

    def _get_rewards_impl(self) -> dict[str, torch.Tensor]:
        """Compute task rewards."""
        rewards = {}

        # Get object state
        obj_pos_w, obj_quat_w, _ = self.scene_manager.get_object_pose(self.cfg.object_name)

        # Target tracking (RBF kernel)
        rewards["target_tracking"] = math_utils.rbf_kernel(self._object_target_distance.unsqueeze(-1), 0.5).squeeze(-1)

        # Distance improvement
        distance_delta = self._prev_object_target_distance - self._object_target_distance
        rewards["distance_improvement"] = self._clamp_distance_improvement(distance_delta)
        self._prev_object_target_distance = self._object_target_distance.clone()

        # Object hold bonus (inverse of object velocity - slower is better)
        obj_lin_vel_w, _ = self.scene_manager.get_object_velocity(self.cfg.object_name)
        obj_speed = torch.norm(obj_lin_vel_w, dim=-1)
        rewards["object_hold_bonus"] = torch.exp(-obj_speed * 2.0)

        # Scene collision penalty
        rewards["scene_collision"] = self.is_collision.float()

        # Velocity penalty
        root_lin_vel = self.robot.data.root_lin_vel_w
        lin_vel_magnitude = torch.norm(root_lin_vel[:, :2], dim=-1)
        rewards["velocity_penalty"] = torch.where(
            lin_vel_magnitude > self.cfg.max_linear_velocity,
            torch.ones_like(lin_vel_magnitude),
            torch.zeros_like(lin_vel_magnitude),
        )

        # Object velocity penalty (penalize shaking/dropping)
        rewards["object_velocity_penalty"] = torch.exp(-0.5 * obj_speed)

        # Common penalties
        rewards.update(self._get_common_penalties())

        return rewards


# =============================================================================
# Phase 4: Scene Place Object Task
# =============================================================================


@configclass
class ScenePlaceObjectTaskCfg(BaseTaskCfg):
    """Configuration for placing an object at target location in a scene."""

    task_name: str = "scene_place_object"
    task_episode_length: float = 7.0

    object_name: str = "cube"
    anchor_body_name: str = "pelvis"
    hand_body_name: str = "right_wrist_yaw_link"

    collision_body_names: list[str] = field(
        default_factory=lambda: [".*_ankle_roll_link", ".*_knee_link", ".*_wrist_yaw_link"]
    )
    terminate_on_collision: bool = True
    """Whether to terminate the episode on collision."""

    enable_geo_collision: bool = True
    """Whether to enable geometric (occupancy/heightmap) collision detection."""

    enable_phys_collision: bool = True
    """Whether to enable physics (contact force) collision detection."""

    collision_termination_steps: int = 1
    """Number of consecutive collision steps required to trigger termination."""

    contact_body_names: list[str] = field(default_factory=lambda: [".*_ankle_roll_link", ".*_wrist_.*"])
    """Body names that are allowed to contact the world (e.g. feet)."""

    collision_force_threshold: float = 10.0
    """Threshold for contact forces to be considered a collision [N]."""

    check_object_scene_collision: bool = True
    """Whether to check if the object mesh collides with the scene occupancy."""

    object_collision_buffer: float = -0.05
    """Buffer for object-scene collision check [m]. Negative allows penetration."""

    # Success thresholds
    position_threshold: float = 0.1
    """Distance to target position for success [m]."""

    stable_time: float = 1.0
    """Time object must remain stable at target [s]."""

    # Robot standing thresholds for success
    success_base_height_min: float = 0.5
    """Minimum base height for success (robot must be standing) [m]."""

    success_gravity_error_max: float = 0.3
    """Maximum projected gravity error for success (robot must be upright)."""

    success_object_height_max: float = 0.3
    """Maximum object height above terrain for success (object must be placed down) [m]."""

    # Observation config
    rotation_repr: str = "tan_norm"

    max_obs_distance: float = 4.0
    """Maximum horizontal distance for target observation clipping [m]."""

    # Local Heightmap Configuration
    heightmap_grid_size: tuple[float, float] = (1.6, 1.6)
    heightmap_grid_res: float = 0.1
    heightmap_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Rewards
    rewards_weights: OrderedDict[str, float] = field(
        default_factory=lambda: OrderedDict(
            place_tracking=0.15,
            hand_release=0.15,
            object_stability=0.15,
            success_bonus=1.0,
            scene_collision=-2.0,
            action_rate_l2=-0.1,
            joint_limit=-10.0,
            undesired_contacts=-0.1,
            energy_cost=-0.0001,
        )
    )

    # Termination
    base_height_threshold: float = 0.3
    gravity_error_threshold: float = 0.7

    # Observation space (auto-populated from observation_manager)
    observation_space: dict[str, int] = field(default_factory=dict)

    # ObservationManager configuration - will be set in __post_init__
    observation_manager: ObservationManagerCfg | None = None

    def __post_init__(self):
        """Initialize observation manager with scene heightmap, object state, and target features."""
        self.observation_manager = ObservationManagerCfg(
            features=[
                # Scene heightmap
                SceneHeightmapFeatureCfg(
                    name="local_heightmap",
                    grid_size=self.heightmap_grid_size,
                    grid_resolution=self.heightmap_grid_res,
                    scale=1.0,
                    offset=self.heightmap_offset,
                ),
                # Object state (pose relative to robot)
                ObjectStateFeatureCfg(
                    name="object_state",
                    object_name=self.object_name,
                    num_history_obs=3,
                    rotation_repr=self.rotation_repr,
                ),
                # Interaction geometry
                ObjectIGFeatureCfg(
                    name="object_ig",
                    object_name=self.object_name,
                ),
                # Basis point set
                ObjectBPSFeatureCfg(name="object_bps", object_name=self.object_name, num_points=512, visualize=False),
                # Target location
                TargetLocationFeatureCfg(
                    name="target_location",
                    include_z=False,
                    include_orientation=False,
                    rotation_repr=self.rotation_repr,
                    max_obs_distance=self.max_obs_distance,
                ),
            ]
        )


class ScenePlaceObjectTask(BaseTask):
    """Task for placing an object at a target location in a scene.

    The policy observes the local heightmap, and the task penalizes scene collisions.

    Success requires:
    1. Object is stable at target position
    2. Robot is standing upright
    3. No severe collisions with scene
    """

    cfg: ScenePlaceObjectTaskCfg

    def __init__(self, cfg: ScenePlaceObjectTaskCfg, env: "DirectRLEnv"):
        super().__init__(cfg, env)

        # Rotation representation dimension
        self._rot_dim = ROTATION_DIMS.get(cfg.rotation_repr, 6)

        self._anchor_body_ids, _ = self.robot.find_bodies(self.cfg.anchor_body_name)
        self._hand_ids, _ = self.robot.find_bodies(self.cfg.hand_body_name)
        self._collision_body_ids, _ = self.robot.find_bodies(self.cfg.collision_body_names)

        self._contact_body_ids, _ = self.env.contact_sensor.find_bodies(self.cfg.contact_body_names)
        self._non_contact_body_ids = [i for i in range(self.robot.num_bodies) if i not in self._contact_body_ids]

        # Target position (set externally or inherited)
        self._target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_pos_local = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
        self._target_quat_w[:, 0] = 1.0
        self._target_quat_local = torch.zeros(self.num_envs, 4, device=self.device)
        self._target_quat_local[:, 0] = 1.0

        # Placement tracking
        self._object_target_distance = torch.zeros(self.num_envs, device=self.device)
        self._stable_time = torch.zeros(self.num_envs, device=self.device)

        # Scene state
        self.is_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_object_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_fallen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.collision_count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

    # Properties for TargetLocationFeature to access
    @property
    def target_pos_w(self) -> torch.Tensor:
        """Target position in world frame (for ObservationManager features)."""
        return self._target_pos_w

    @property
    def target_quat_w(self) -> torch.Tensor:
        """Target quaternion in world frame (for ObservationManager features)."""
        return self._target_quat_w

    def set_target_position(self, target_pos_w: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        """Set target position (called by parent composite task)."""
        if env_ids is None:
            self._target_pos_w = target_pos_w.clone()
        else:
            self._target_pos_w[env_ids] = target_pos_w[env_ids]

    def _reset_impl(self, env_ids: torch.Tensor) -> None:
        """Reset task state."""
        self._stable_time[env_ids] = 0.0
        self._object_target_distance[env_ids] = 0.0
        self.is_collision[env_ids] = False
        self.is_object_collision[env_ids] = False
        self.is_fallen[env_ids] = False
        self.collision_count[env_ids] = 0

    def _reset_robot(self, env_ids: torch.Tensor) -> None:
        """Override: Don't reset robot."""
        pass

    def _reset_scene(self, env_ids: torch.Tensor) -> None:
        """Override: Don't reset scene."""
        pass

    def inherit_state(self, predecessor: BaseTask, env_ids: torch.Tensor) -> None:
        """Inherit target position and orientation from predecessor task."""
        if hasattr(predecessor, "_target_pos_w"):
            self._target_pos_w[env_ids] = predecessor._target_pos_w[env_ids].clone()
        if hasattr(predecessor, "_target_quat_w"):
            self._target_quat_w[env_ids] = predecessor._target_quat_w[env_ids].clone()

    def _compute_impl(self, dt: float, active_ids: torch.Tensor) -> None:
        """Update task state."""
        # Get object pose
        obj_pos_w, _, mask = self.scene_manager.get_object_pose(self.cfg.object_name)

        # Get robot pose
        robot_pos = self.robot.data.body_pos_w[:, self._anchor_body_ids[0], :]
        robot_quat = self.robot.data.root_quat_w

        # Transform target to heading frame (yaw-only)
        heading_quat = math_utils.yaw_quat(robot_quat)
        target_diff = self._target_pos_w - robot_pos
        self._target_pos_local = math_utils.quat_apply(math_utils.quat_inv(heading_quat), target_diff)
        self._target_quat_local = math_utils.quat_mul(math_utils.quat_inv(heading_quat), self._target_quat_w)

        # Compute XY distance from object to target
        pos_error_xy = self._target_pos_w[:, :2] - obj_pos_w[:, :2]
        self._object_target_distance = torch.norm(pos_error_xy, dim=-1)

        # Check robot standing condition
        base_pos = self.robot.data.body_pos_w[:, self._anchor_body_ids[0], :]
        base_height = base_pos[:, 2] - self.env.terrain.env_origins[:, 2]
        projected_gravity = self.robot.data.projected_gravity_b
        gravity_error = torch.abs(projected_gravity[:, 2] + 1.0)

        robot_standing = (base_height >= self.cfg.success_base_height_min) & (
            gravity_error <= self.cfg.success_gravity_error_max
        )

        # Check object placed down (low height above terrain)
        obj_height = obj_pos_w[:, 2] - self.env.terrain.env_origins[:, 2]
        object_placed = obj_height < self.cfg.success_object_height_max

        # Track stability: at_target AND robot_standing AND object_placed must be sustained
        at_target = self._object_target_distance < self.cfg.position_threshold
        stable_condition = at_target & robot_standing & object_placed
        self._stable_time[stable_condition] += dt
        self._stable_time[~stable_condition] = 0.0

        # Check collision with scene
        geo_collision = torch.zeros(len(active_ids), dtype=torch.bool, device=self.device)
        phys_collision = torch.zeros(len(active_ids), dtype=torch.bool, device=self.device)

        # 1. Geometric Collision Check (Occupancy / Heightmap)
        if self.cfg.enable_geo_collision:
            collision_mask = self.scene_manager.check_collision(
                self.robot.data.body_pos_w[active_ids],
                env_ids=active_ids,
                buffer=-0.05,
            )
            geo_collision = torch.any(collision_mask[:, self._collision_body_ids], dim=1)

            # 1b. Object Mesh Collision Check (object surface points vs scene occupancy)
            if self.cfg.check_object_scene_collision:
                obj_points_w, obj_mask = self.scene_manager.sample_object_mesh_points(
                    self.cfg.object_name, env_ids=active_ids
                )
                obj_collision_mask = self.scene_manager.check_collision(
                    obj_points_w, env_ids=active_ids, buffer=self.cfg.object_collision_buffer
                )
                obj_geo_collision = torch.any(obj_collision_mask, dim=1) & obj_mask
                self.is_object_collision[active_ids] = obj_geo_collision
                geo_collision = geo_collision | obj_geo_collision

        # 2. Physics Collision Check (Contact Forces)
        if self.cfg.enable_phys_collision:
            contact_forces = self.env.contact_sensor.data.net_forces_w_history[
                active_ids, ...
            ]  # (N, history, num_bodies, 3)
            contact_magnitudes = torch.norm(contact_forces, dim=-1)
            phys_collision_mask = torch.all(
                contact_magnitudes[..., self._non_contact_body_ids] > self.cfg.collision_force_threshold, dim=1
            )
            phys_collision = torch.any(phys_collision_mask, dim=1)

        self.is_collision[active_ids] = geo_collision | phys_collision

        # Update consecutive collision count
        self.collision_count[active_ids] = torch.where(
            self.is_collision[active_ids],
            self.collision_count[active_ids] + 1,
            torch.zeros_like(self.collision_count[active_ids]),
        )

        # Check falling (height-based: more robust to intentional bending)
        base_pos = self.robot.data.body_pos_w[active_ids, self._anchor_body_ids[0], :]
        base_height = base_pos[:, 2] - self.env.terrain.env_origins[active_ids, 2]
        self.is_fallen[active_ids] = base_height < self.cfg.base_height_threshold

        # Check success: object at target AND robot standing for stable_time duration
        self._success_buf = self._stable_time >= self.cfg.stable_time

        # Check termination
        self._check_termination(active_ids, base_height, gravity_error)

        # Metrics
        if self._active_mask.any():
            if "object_target_distance" not in self._metrics:
                self._metrics["object_target_distance"] = torch.zeros(self.num_envs, device=self.device)
                self._metrics["stable_time"] = torch.zeros(self.num_envs, device=self.device)
            self._metrics["object_target_distance"][self._active_mask] = self._object_target_distance[self._active_mask]
            self._metrics["stable_time"][self._active_mask] = self._stable_time[self._active_mask]

    def _check_termination(
        self, active_ids: torch.Tensor, base_height: torch.Tensor, gravity_error: torch.Tensor
    ) -> None:
        terminate = self.is_fallen[active_ids]
        if self.cfg.terminate_on_collision:
            terminate |= self.collision_count[active_ids] >= self.cfg.collision_termination_steps
        self._failure_buf[active_ids] = terminate

    def _get_rewards_impl(self) -> dict[str, torch.Tensor]:
        """Compute task rewards."""
        rewards = {}

        # Get object state
        obj_pos_w, _, _ = self.scene_manager.get_object_pose(self.cfg.object_name)
        obj_lin_vel_w, _ = self.scene_manager.get_object_velocity(self.cfg.object_name)

        # Place tracking (RBF kernel - closer is better)
        rewards["place_tracking"] = math_utils.rbf_kernel(self._object_target_distance.unsqueeze(-1), 0.3).squeeze(-1)

        # Hand release reward (incentivize moving hand away from object)
        hand_pos_w = self.robot.data.body_pos_w[:, self._hand_ids[0], :]
        hand_to_obj = torch.norm(obj_pos_w - hand_pos_w, dim=-1)
        rewards["hand_release"] = torch.clamp(hand_to_obj / 0.3, 0.0, 1.0)

        # Object stability (low velocity is better)
        obj_speed = torch.norm(obj_lin_vel_w, dim=-1)
        rewards["object_stability"] = torch.exp(-obj_speed * 3.0)

        # Success bonus
        height_aligned = torch.abs(obj_pos_w[:, 2] - self._target_pos_w[:, 2]) <= 0.2
        xy_aligned = self._object_target_distance < 0.1
        putdown_success = (height_aligned & xy_aligned).float()
        rewards["success_bonus"] = putdown_success

        # Scene collision penalty
        rewards["scene_collision"] = self.is_collision.float()

        # Common penalties
        rewards.update(self._get_common_penalties())

        return rewards


# =============================================================================
# Scene Object Moving Composite Task
# =============================================================================


@configclass
class SceneObjectMovingTaskCfg(CompositeTaskCfg):
    """Configuration for scene object moving composite task.

    Sequential task with 4 phases:
    1. SceneNavigateToObject - Navigate to object in scene
    2. ScenePickObject - Grasp the object (scene-aware)
    3. SceneCarryObject - Navigate to target while holding object
    4. ScenePlaceObject - Release object at target (scene-aware)
    """

    task_name: str = "scene_object_moving"
    task_episode_length: float = 20.0  # Total for all phases

    mode: CompositionMode = CompositionMode.SEQUENTIAL
    include_phase_obs: bool = True

    # Object configuration
    object_name: str = "cube"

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

    runtime_clip: RuntimeClipTextCfg = field(default_factory=RuntimeClipTextCfg)
    """Runtime CLIP text feature configuration (injected into pick phase only)."""

    # Subtask configurations
    navigate_to_object_cfg: SceneNavigateToObjectTaskCfg = None
    scene_pick_cfg: ScenePickObjectTaskCfg = None
    scene_carry_cfg: SceneCarryObjectTaskCfg = None
    scene_place_cfg: ScenePlaceObjectTaskCfg = None

    # Composite task rewards
    rewards_weights: OrderedDict[str, float] = field(
        default_factory=lambda: OrderedDict(
            scene_collision_penalty=0.0,  # Global collision penalty
            phase_0_complete_bonus=5.0,  # Navigate to object
            phase_1_complete_bonus=5.0,  # Pick object
            phase_2_complete_bonus=5.0,  # Carry to target
            phase_3_complete_bonus=5.0,  # Place object (full success)
            task_failure_penalty=-10.0,  # Failure penalty
        )
    )

    def get_subtask_cfgs(self) -> list:
        """Get list of subtask configurations for observation space aggregation."""
        cfgs = []
        # Create default configs with terminate_on_collision and object collision settings
        nav_cfg = self.navigate_to_object_cfg or SceneNavigateToObjectTaskCfg(object_name=self.object_name)
        nav_cfg.terminate_on_collision = self.terminate_on_collision
        nav_cfg.enable_geo_collision = self.enable_geo_collision
        nav_cfg.enable_phys_collision = self.enable_phys_collision
        nav_cfg.collision_termination_steps = self.collision_termination_steps
        nav_cfg.check_object_scene_collision = self.check_object_scene_collision
        nav_cfg.object_collision_buffer = self.object_collision_buffer
        cfgs.append(nav_cfg)

        pick_cfg = self.scene_pick_cfg or ScenePickObjectTaskCfg(object_name=self.object_name)
        pick_cfg.terminate_on_collision = self.terminate_on_collision
        pick_cfg.enable_geo_collision = self.enable_geo_collision
        pick_cfg.enable_phys_collision = self.enable_phys_collision
        pick_cfg.collision_termination_steps = self.collision_termination_steps
        pick_cfg.check_object_scene_collision = self.check_object_scene_collision
        pick_cfg.object_collision_buffer = self.object_collision_buffer
        self.runtime_clip.append_to_obs_manager(pick_cfg.observation_manager, self.object_name)
        cfgs.append(pick_cfg)

        carry_cfg = self.scene_carry_cfg or SceneCarryObjectTaskCfg(object_name=self.object_name)
        carry_cfg.terminate_on_collision = self.terminate_on_collision
        carry_cfg.enable_geo_collision = self.enable_geo_collision
        carry_cfg.enable_phys_collision = self.enable_phys_collision
        carry_cfg.collision_termination_steps = self.collision_termination_steps
        carry_cfg.check_object_scene_collision = self.check_object_scene_collision
        carry_cfg.object_collision_buffer = self.object_collision_buffer
        cfgs.append(carry_cfg)

        place_cfg = self.scene_place_cfg or ScenePlaceObjectTaskCfg(object_name=self.object_name)
        place_cfg.terminate_on_collision = self.terminate_on_collision
        place_cfg.enable_geo_collision = self.enable_geo_collision
        place_cfg.enable_phys_collision = self.enable_phys_collision
        place_cfg.collision_termination_steps = self.collision_termination_steps
        place_cfg.check_object_scene_collision = self.check_object_scene_collision
        place_cfg.object_collision_buffer = self.object_collision_buffer
        cfgs.append(place_cfg)

        return cfgs


class SceneObjectMovingTask(CompositeTask):
    """Sequential composite task for scene-based object moving.

    Phases:
    1. SceneNavigateToObject: Navigate to object in scene using heightmap
    2. ScenePickObject: Grasp and lift the object (scene-aware)
    3. SceneCarryObject: Navigate to target location while holding object
    4. ScenePlaceObject: Release object at target (scene-aware)

    Integrates scene navigation (collision detection, heightmap observations)
    with object manipulation workflow.
    """

    cfg: SceneObjectMovingTaskCfg

    def __init__(self, cfg: SceneObjectMovingTaskCfg, env: "DirectRLEnv"):
        # Create default subtask configs if not provided
        if cfg.navigate_to_object_cfg is None:
            cfg.navigate_to_object_cfg = SceneNavigateToObjectTaskCfg(
                # object_name=cfg.object_name, fixed_start_poses=[([0.1, 0.0], [0.8, 0.0])]
            )
        if cfg.scene_pick_cfg is None:
            cfg.scene_pick_cfg = ScenePickObjectTaskCfg(object_name=cfg.object_name)
        if cfg.scene_carry_cfg is None:
            cfg.scene_carry_cfg = SceneCarryObjectTaskCfg(
                object_name=cfg.object_name,
                # fixed_target_poses=[[-1.4, -2.2]],  # [-1.4, -2.2], [2.5, -1.35]
            )
        if cfg.scene_place_cfg is None:
            cfg.scene_place_cfg = ScenePlaceObjectTaskCfg(object_name=cfg.object_name)

        # Ensure object names are consistent
        cfg.navigate_to_object_cfg.object_name = cfg.object_name
        cfg.scene_pick_cfg.object_name = cfg.object_name
        cfg.scene_carry_cfg.object_name = cfg.object_name
        cfg.scene_place_cfg.object_name = cfg.object_name

        # Propagate terminate_on_collision setting
        cfg.navigate_to_object_cfg.terminate_on_collision = cfg.terminate_on_collision
        cfg.scene_pick_cfg.terminate_on_collision = cfg.terminate_on_collision
        cfg.scene_carry_cfg.terminate_on_collision = cfg.terminate_on_collision
        cfg.scene_place_cfg.terminate_on_collision = cfg.terminate_on_collision

        # Propagate collision mode settings
        cfg.navigate_to_object_cfg.enable_geo_collision = cfg.enable_geo_collision
        cfg.scene_pick_cfg.enable_geo_collision = cfg.enable_geo_collision
        cfg.scene_carry_cfg.enable_geo_collision = cfg.enable_geo_collision
        cfg.scene_place_cfg.enable_geo_collision = cfg.enable_geo_collision
        cfg.navigate_to_object_cfg.enable_phys_collision = cfg.enable_phys_collision
        cfg.scene_pick_cfg.enable_phys_collision = cfg.enable_phys_collision
        cfg.scene_carry_cfg.enable_phys_collision = cfg.enable_phys_collision
        cfg.scene_place_cfg.enable_phys_collision = cfg.enable_phys_collision

        # Propagate collision termination steps
        cfg.navigate_to_object_cfg.collision_termination_steps = cfg.collision_termination_steps
        cfg.scene_pick_cfg.collision_termination_steps = cfg.collision_termination_steps
        cfg.scene_carry_cfg.collision_termination_steps = cfg.collision_termination_steps
        cfg.scene_place_cfg.collision_termination_steps = cfg.collision_termination_steps

        # Propagate object collision settings
        cfg.navigate_to_object_cfg.check_object_scene_collision = cfg.check_object_scene_collision
        cfg.navigate_to_object_cfg.object_collision_buffer = cfg.object_collision_buffer
        cfg.scene_pick_cfg.check_object_scene_collision = cfg.check_object_scene_collision
        cfg.scene_pick_cfg.object_collision_buffer = cfg.object_collision_buffer
        cfg.scene_carry_cfg.check_object_scene_collision = cfg.check_object_scene_collision
        cfg.scene_carry_cfg.object_collision_buffer = cfg.object_collision_buffer
        cfg.scene_place_cfg.check_object_scene_collision = cfg.check_object_scene_collision
        cfg.scene_place_cfg.object_collision_buffer = cfg.object_collision_buffer

        # The composite samples the full layout before writing poses to simulation.
        cfg.navigate_to_object_cfg.skip_internal_pose_sampling = not cfg.navigate_to_object_cfg.fixed_start_poses
        cfg.scene_carry_cfg.skip_internal_target_sampling = True

        cfg.runtime_clip.append_to_obs_manager(cfg.scene_pick_cfg.observation_manager, cfg.object_name)

        # Create subtasks
        navigate_task = SceneNavigateToObjectTask(cfg.navigate_to_object_cfg, env)
        pick_task = ScenePickObjectTask(cfg.scene_pick_cfg, env)
        carry_task = SceneCarryObjectTask(cfg.scene_carry_cfg, env)
        place_task = ScenePlaceObjectTask(cfg.scene_place_cfg, env)

        # Store references for state sharing
        self._navigate_task = navigate_task
        self._carry_task = carry_task
        self._place_task = place_task

        # Initialize composite
        super().__init__(cfg, env, subtasks=[navigate_task, pick_task, carry_task, place_task])

    def _reset_impl(self, env_ids: torch.Tensor) -> None:
        """Reset phases and jointly sample a feasible robot/object/target layout."""
        super()._reset_impl(env_ids)

        navigation = self._navigate_task
        carry = self._carry_task
        nav_cfg = navigation.cfg
        carry_cfg = carry.cfg
        if nav_cfg.fixed_start_poses:
            carry._sample_target_positions(env_ids, navigation._reset_object_pos[env_ids])
            return

        constraints = [(nav_cfg.robot_clearance_radius, nav_cfg.min_goal_distance, nav_cfg.max_goal_distance)]
        if not carry_cfg.fixed_target_poses:
            constraints.append(
                (carry_cfg.target_clearance_radius, carry_cfg.min_goal_distance, carry_cfg.max_goal_distance)
            )
        object_pos, start_pos, *target_positions = self.scene_manager.sample_floor_position_star(
            env_ids,
            center_clearance_radius=nav_cfg.object_clearance_radius,
            satellite_constraints=constraints,
        )
        navigation._reset_start_pos[env_ids] = start_pos
        navigation._reset_object_pos[env_ids] = object_pos
        navigation._sample_reset_object_rotation(env_ids)
        carry._object_initial_height[env_ids] = navigation.get_object_spawn_z(env_ids)
        target_pos = target_positions[0] if target_positions else None
        carry._sample_target_positions(env_ids, object_pos, floor_positions=target_pos)

    def _compute_impl(self, dt: float, active_ids: torch.Tensor) -> None:
        """Override to share target between carry and place phases."""
        # Share target position from carry to place task
        self._place_task.set_target_position(self._carry_task._target_pos_w)

        # Call parent implementation
        super()._compute_impl(dt, active_ids)

    def get_rewards(self, dt: float | None = None) -> dict[str, torch.Tensor]:
        """Get composite task rewards with scene collision and failure penalties.

        Extends parent get_rewards() to add global scene collision and task failure penalties.
        """
        # Get base rewards from parent CompositeTask
        rewards = super().get_rewards(dt=dt)

        # Add global scene collision penalty (from any phase)
        weight = self.cfg.rewards_weights.get("scene_collision_penalty", 0.0)
        if weight != 0.0:
            # Aggregate collision state from all scene-aware subtasks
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
