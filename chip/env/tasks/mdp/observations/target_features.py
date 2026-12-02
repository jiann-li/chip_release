"""Target location observation features.

This module provides observation features for target locations,
both for the robot goal and for objects in the scene.
"""

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import SPHERE_MARKER_CFG
from isaaclab.utils import configclass

import chip.env.tasks.utils.math as math_utils
from chip.env.tasks.mdp.commands import MotionCommand
from chip.env.tasks.mdp.observations.base_feature import (
    ROTATION_DIMS,
    ObservationFeature,
    ObservationFeatureCfg,
)


@configclass
class TargetLocationFeatureCfg(ObservationFeatureCfg):
    """Configuration for task-defined target location feature.

    This feature reads target position/orientation from task buffers
    instead of motion data. The task must set:
    - task.target_pos_w: (num_envs, 3) world position
    - task.target_quat_w: (num_envs, 4) world quaternion (optional)
    """

    name: str = "target_location"
    """Name of the feature."""

    task_name: str = ""
    """Name of the task to get target from. If empty, uses first active task."""

    include_z: bool = False
    """Whether to include target height (z-axis)."""

    include_orientation: bool = False
    """Whether to include target rotation."""

    rotation_repr: str = "tan_norm"
    """Rotation representation: 'quat', 'tan_norm', 'euler', 'rotvec', 'yaw'."""

    include_time_phase: bool = False
    """Whether to include time phase to the target frame location."""

    scale: float = 1.0
    """Scale factor for position."""

    max_obs_distance: float = -1.0
    """Maximum distance for target observation clipping [m]. -1 disables clipping."""

    use_estimated_robot_pose: bool = False
    """Whether to express the target in a noisy estimated robot frame."""

    pos_noise_std: float = 0.0
    """Standard deviation of Gaussian noise added to local target position."""

    augment_only_when_training: bool = True
    """Whether to apply observation noise only while training."""

    visualizer_cfg = SPHERE_MARKER_CFG.replace(prim_path="/Visuals/Observations/target_location")
    visualizer_cfg.markers["sphere"].scale = (0.15, 0.15, 0.15)
    visualizer_cfg.markers["sphere"].visual_material.diffuse_color = (0.0, 1.0, 0.0)
    """Configuration for the visualizer."""

    def get_dim(self) -> int:
        rot_dim = ROTATION_DIMS.get(self.rotation_repr, 6)
        # Always 3 position + 6 rotation + 1 time-phase (padded)
        return 3 + rot_dim + 1


class TargetLocationFeature(ObservationFeature):
    """Target location from task buffers.

    This feature reads target position/orientation from a task instance.
    The task must provide target_pos_w and optionally target_quat_w attributes.

    Always expressed in robot heading frame (yaw-only) relative to current pose.

    Feature dimension:
        - Position: 3 (x, y, z)
        - Rotation: 6 (padded to tan_norm size)
        - Time-phase: 1
    """

    def __init__(self, cfg: TargetLocationFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: TargetLocationFeatureCfg = cfg

        # Will be set during compute if not already available
        self._task = None

        # Store for visualization
        self.debug_target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)

    def _get_task(self):
        """Get the task instance to read targets from.

        Task resolution priority:
        1. Owner task (if this feature's ObservationManager belongs to a task)
        2. Named task (if cfg.task_name is specified, search in task_manager)
        3. First task with target_pos_w (in task_manager)
        4. Environment itself (for single-task envs with target_pos_w)

        Returns:
            Task instance with target_pos_w property, or None if not found.
        """
        if self._task is not None:
            return self._task

        # Priority 1: Use owner task directly (most common case for subtasks)
        if self.owner_task is not None and hasattr(self.owner_task, "target_pos_w"):
            self._task = self.owner_task
            return self._task

        # Priority 2 & 3: Search in task_manager
        if hasattr(self.env, "task_manager"):
            if self.cfg.task_name:
                # Find specific task by name (including nested subtasks)
                task = self._find_task_by_name(self.env.task_manager.tasks, self.cfg.task_name)
                if task is not None:
                    self._task = task
                    return self._task
            else:
                # Find first task with target_pos_w (including nested subtasks)
                task = self._find_task_with_attribute(self.env.task_manager.tasks, "target_pos_w")
                if task is not None:
                    self._task = task
                    return self._task

        # Priority 4: Fallback to env (single-task environment)
        if hasattr(self.env, "target_pos_w"):
            return self.env

        return None

    def _find_task_by_name(self, tasks, name: str):
        """Recursively find a task by name, including subtasks in composite tasks."""
        for task in tasks:
            if task.task_name == name:
                return task
            # Check subtasks if this is a composite task
            if hasattr(task, "subtasks"):
                found = self._find_task_by_name(task.subtasks, name)
                if found is not None:
                    return found
        return None

    def _find_task_with_attribute(self, tasks, attr: str):
        """Recursively find first task with a given attribute."""
        for task in tasks:
            if hasattr(task, attr):
                return task
            # Check subtasks if this is a composite task
            if hasattr(task, "subtasks"):
                found = self._find_task_with_attribute(task.subtasks, attr)
                if found is not None:
                    return found
        return None

    def _compute_feature(self) -> torch.Tensor:
        """Compute target location feature from task buffers.

        Returns:
            torch.Tensor: Target location feature (num_envs, 10)
        """
        task = self._get_task()
        if task is None:
            # Return zeros if no task found
            return torch.zeros(self.num_envs, self.cfg.get_dim(), device=self.device)

        # Get target position from task
        target_pos_w = task.target_pos_w.clone()

        # Get target orientation if available
        if hasattr(task, "target_quat_w"):
            target_quat_w = task.target_quat_w.clone()
        elif hasattr(task, "target_yaw_w"):
            # Construct quaternion from yaw
            half_yaw = task.target_yaw_w * 0.5
            target_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
            target_quat_w[:, 0] = torch.cos(half_yaw).squeeze(-1)
            target_quat_w[:, 3] = torch.sin(half_yaw).squeeze(-1)
        else:
            # Identity quaternion
            target_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
            target_quat_w[:, 0] = 1.0

        # Get robot pose
        root_pos_w = self.env.robot.data.root_pos_w
        root_quat_w = self.env.robot.data.root_quat_w
        if self.cfg.use_estimated_robot_pose and hasattr(self.env, "state_estimator"):
            root_pos_w, root_quat_w = self.env.state_estimator.get_robot_pose(root_pos_w, root_quat_w)

        # Transform to heading frame (yaw-only)
        heading_quat = math_utils.yaw_quat(root_quat_w)
        pos_diff = target_pos_w - root_pos_w
        target_pos_local = math_utils.quat_apply(math_utils.quat_inv(heading_quat), pos_diff)
        target_quat_local = math_utils.quat_mul(math_utils.quat_inv(heading_quat), target_quat_w)

        # Zero z if not included
        if not self.cfg.include_z:
            target_pos_local[..., 2] = 0.0

        # Clip target position if distance exceeds max_obs_distance
        if self.cfg.max_obs_distance > 0:
            target_dist = torch.norm(target_pos_local[..., :2], dim=-1, keepdim=True)
            clip_mask = target_dist > self.cfg.max_obs_distance
            clip_scale = torch.where(
                clip_mask,
                self.cfg.max_obs_distance / (target_dist + 1e-8),
                torch.ones_like(target_dist),
            )
            target_pos_local[..., :2] = target_pos_local[..., :2] * clip_scale

        is_training = getattr(self.env.scene, "training", True)
        apply_aug = is_training or not self.cfg.augment_only_when_training
        if apply_aug and self.cfg.pos_noise_std > 0.0:
            target_pos_local = target_pos_local + torch.randn_like(target_pos_local) * self.cfg.pos_noise_std

        # Store for visualization (transform back to world frame)
        self.debug_target_pos_w = target_pos_w

        # Scale position
        target_pos_local = target_pos_local * self.cfg.scale

        # Build feature vector
        features = [target_pos_local]

        # Rotation features (padded to 6 dims)
        if self.cfg.include_orientation:
            rot_repr = self._quat_to_repr(target_quat_local, self.cfg.rotation_repr)
            # Pad to 6 dimensions
            if rot_repr.shape[-1] < 6:
                padding = torch.zeros(self.num_envs, 6 - rot_repr.shape[-1], device=self.device)
                rot_repr = torch.cat([rot_repr, padding], dim=-1)
            features.append(rot_repr)
        else:
            features.append(torch.zeros(self.num_envs, 6, device=self.device))

        # Distance feature
        full_dist = torch.norm(target_pos_w - root_pos_w, dim=-1, keepdim=True)
        if self.cfg.include_time_phase:
            features.append(full_dist)
        else:
            features.append(torch.zeros(self.num_envs, 1, device=self.device))

        return torch.cat(features, dim=-1)

    def _visualize_impl(self, visualizer: VisualizationMarkers) -> None:
        """Visualize target location."""
        pos = self.debug_target_pos_w.clone()
        # Snap to ground if z not included
        if not self.cfg.include_z:
            pos[..., 2] = self.env.terrain.env_origins[..., 2]
        scales = torch.ones(self.num_envs, 3, device=self.device) * self.mask
        visualizer.visualize(pos, scales=scales)


@configclass
class ObjectTargetLocationFeatureCfg(TargetLocationFeatureCfg):
    """Configuration for object target location feature.

    This feature reads object target position/orientation from task buffers.
    The task must set:
    - task.object_target_pos_w: (num_envs, 3) world position
    - task.object_target_quat_w: (num_envs, 4) world quaternion (optional)
    """

    name: str = "object_target_location"
    """Name of the feature."""

    object_name: str = "object"
    """Name of the object to get target from."""

    def __post_init__(self):
        # Update name to include object_name
        self.visualizer_cfg.prim_path = f"/Visuals/Observations/{self.name}"
        self.visualizer_cfg.markers["sphere"].visual_material.diffuse_color = (1.0, 0.5, 0.0)


class ObjectTargetLocationFeature(TargetLocationFeature):
    def __init__(self, cfg: ObjectTargetLocationFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: ObjectTargetLocationFeatureCfg = cfg


@configclass
class MotionTargetLocationFeatureCfg(TargetLocationFeatureCfg):
    """Configuration for motion-based target location feature.

    Requires motion commands (env.command) to be available.
    """

    lookahead_offset_range: tuple[int, int] = (1, -1)
    """Range of frames into the future to look for the target location. [min, max]. -1 means end of motion."""

    use_robot_frame: bool = True
    """Whether to compute the observation in the robot frame instead of the motion frame."""


class MotionTargetLocationFeature(TargetLocationFeature):
    """Motion-based target location (position and optionally rotation).

    This feature extracts target location from motion data via env.command.
    Always expressed in robot heading frame (yaw-only) relative to current pose.

    Requires: env.command (MotionCommand)

    Feature dimension:
        - Position: 3 (x, y, z)
        - Rotation: depends on rotation_repr
        - Time-phase: 1
    """

    def __init__(self, cfg: MotionTargetLocationFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: MotionTargetLocationFeatureCfg = cfg
        assert hasattr(self.env, "command"), "MotionTargetLocationFeature requires env.command to be available."
        self.command: MotionCommand = self.env.command
        # Buffers for stable lookahead sampling
        self._lookahead_offsets = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._target_time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _get_anchor_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.use_robot_frame:
            return self.command.robot_anchor_pos_w, self.command.robot_anchor_quat_w
        else:
            return self.command.anchor_pos_w, self.command.anchor_quat_w

    def _compute_feature(self) -> torch.Tensor:
        """Compute target location feature.

        Returns:
            torch.Tensor: Target location feature
        """
        command = self.command

        update_ids = torch.nonzero(command.time_steps >= self._target_time_steps).squeeze(-1)
        self._update_target_time_steps(update_ids)

        target_indices = self._target_time_steps

        # Get target position and rotation
        target_pos = (
            command.motion.body_pos_w[command.cfg.asset_name][target_indices, command.motion_anchor_body_index]
            + self.env.terrain.env_origins
        )
        target_quat = command.motion.body_quat_w[command.cfg.asset_name][
            target_indices, command.motion_anchor_body_index
        ]

        # Always express in heading frame (yaw-only) for consistency across tilt
        target_pos, target_quat = self._transform_pose_to_heading_frame(target_pos, target_quat)

        # Clip target position if distance exceeds max_obs_distance
        if self.cfg.max_obs_distance > 0:
            target_dist = torch.norm(target_pos[..., :2], dim=-1, keepdim=True)
            clip_mask = target_dist > self.cfg.max_obs_distance
            clip_scale = torch.where(
                clip_mask,
                self.cfg.max_obs_distance / (target_dist + 1e-8),
                torch.ones_like(target_dist),
            )
            target_pos[..., :2] = target_pos[..., :2] * clip_scale

        # Store for visualization (transform clipped position back to world frame)
        anchor_pos, anchor_quat = self._get_anchor_pose()
        heading_quat = math_utils.yaw_quat(anchor_quat)
        self.debug_target_pos_w = math_utils.quat_apply(heading_quat, target_pos) + anchor_pos
        self.debug_target_quat_w = math_utils.quat_mul(heading_quat, target_quat)

        # Scale position
        target_pos = target_pos * self.cfg.scale

        features = []

        # Position features (always 3D; zero out z if excluded)
        if not self.cfg.include_z:
            target_pos[..., 2] = 0.0
        features.append(target_pos)

        # Rotation features (pad zeros when excluded)
        rot_dim = ROTATION_DIMS.get(self.cfg.rotation_repr, 4)
        if self.cfg.include_orientation:
            rot_repr = self._quat_to_repr(target_quat, self.cfg.rotation_repr)
            # Pad to rot_dim if needed
            if rot_repr.shape[-1] < rot_dim:
                padding = torch.zeros(self.num_envs, rot_dim - rot_repr.shape[-1], device=self.device)
                rot_repr = torch.cat([rot_repr, padding], dim=-1)
            features.append(rot_repr)
        else:
            features.append(torch.zeros(self.num_envs, rot_dim, device=self.device))

        # Time phase feature (always 1 dim; zero when excluded)
        if self.cfg.include_time_phase:
            actual_offsets = target_indices - command.time_steps
            _, max_offset = self.cfg.lookahead_offset_range
            if not max_offset == -1:
                time_phases = 1 - actual_offsets.float() / float(max_offset)
            else:
                raise ValueError("Max offset cannot be -1 when include_time_phase is True.")
            features.append(time_phases.unsqueeze(-1))
        else:
            features.append(torch.zeros(self.num_envs, 1, device=self.device))

        return torch.cat(features, dim=-1)

    def _update_target_time_steps(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return

        command = self.command
        min_offset, max_offset = self.cfg.lookahead_offset_range

        current_time = command.time_steps[env_ids]
        current_motion_idx = command.motion.motion_ids[current_time]
        _, motion_ends = command.motion.get_motion_bounds(current_motion_idx)

        if min_offset == -1 and max_offset == -1:
            # Use motion end
            target_indices = motion_ends - 1
        elif max_offset == -1:
            # Sample up to motion end
            max_possible_offset = (motion_ends - 1) - current_time
            max_possible_offset = torch.clamp(max_possible_offset, min=min_offset)
            offsets = (
                torch.rand(len(env_ids), device=self.device) * (max_possible_offset - min_offset + 1)
            ).long() + min_offset
            target_indices = current_time + offsets
            target_indices = torch.min(target_indices, motion_ends - 1)
        else:
            # Sample from fixed range
            offsets = torch.randint(
                min_offset,
                max_offset + 1,
                (len(env_ids),),
                device=self.device,
            )
            target_indices = current_time + offsets
            target_indices = torch.min(target_indices, motion_ends - 1)

        self._target_time_steps[env_ids] = target_indices

    def reset(self, env_ids):
        self._update_target_time_steps(env_ids)


@configclass
class MotionObjectTargetLocationFeatureCfg(MotionTargetLocationFeatureCfg):
    """Configuration for motion-based object target location feature.

    Requires motion commands (env.command) to be available.
    """

    name: str = "object_target_location"
    """Name of the feature (will be updated with object_name in __post_init__)."""

    object_name: str = "object"

    def __post_init__(self):
        # Update name to include object_name
        self.visualizer_cfg.prim_path = f"/Visuals/Observations/{self.name}"
        self.visualizer_cfg.markers["sphere"].visual_material.diffuse_color = (1.0, 0.5, 0.0)


class MotionObjectTargetLocationFeature(MotionTargetLocationFeature):
    """Motion-based object target locations.

    This feature extracts object target locations from motion data via env.command.
    Provides target locations for movable objects (e.g., for manipulation tasks).

    Requires: env.command (MotionCommand)

    Feature dimension: (pos_dim + rot_dim + dist_dim)
    """

    def __init__(self, cfg: MotionObjectTargetLocationFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: MotionObjectTargetLocationFeatureCfg = cfg

    def _compute_feature(self) -> torch.Tensor:
        """Compute object target locations.

        Returns:
            torch.Tensor: Object locations (num_envs, feature_dim)
        """
        command = self.command

        # Update targets if reached
        update_ids = torch.nonzero(command.time_steps >= self._target_time_steps).squeeze(-1)
        self._update_target_time_steps(update_ids)

        target_indices = self._target_time_steps

        obj_name = self.cfg.object_name

        # Get target position and rotation from motion library
        obj_target_pos = command.motion.root_pos_w[obj_name][target_indices] + self.env.terrain.env_origins
        obj_target_quat = command.motion.root_quat_w[obj_name][target_indices]

        # Always express in heading frame (yaw-only) for consistency across tilt
        obj_target_pos, obj_target_quat = self._transform_pose_to_heading_frame(obj_target_pos, obj_target_quat)

        # Clip target position if distance exceeds max_obs_distance
        if self.cfg.max_obs_distance > 0:
            target_dist = torch.norm(obj_target_pos[..., :2], dim=-1, keepdim=True)
            clip_mask = target_dist > self.cfg.max_obs_distance
            clip_scale = torch.where(
                clip_mask,
                self.cfg.max_obs_distance / (target_dist + 1e-8),
                torch.ones_like(target_dist),
            )
            obj_target_pos[..., :2] = obj_target_pos[..., :2] * clip_scale

        # Store for visualization (transform clipped position back to world frame)
        anchor_pos = command.anchor_pos_w
        anchor_quat = command.anchor_quat_w
        heading_quat = math_utils.yaw_quat(anchor_quat)
        self.debug_target_pos_w = math_utils.quat_apply(heading_quat, obj_target_pos) + anchor_pos
        self.debug_target_quat_w = math_utils.quat_mul(heading_quat, obj_target_quat)

        # Scale
        obj_target_pos = obj_target_pos * self.cfg.scale

        obj_feature_list = []

        # Position (always 3D, zero z if not included)
        if not self.cfg.include_z:
            obj_target_pos[..., 2] = 0.0
        obj_feature_list.append(obj_target_pos)

        # Rotation (pad zeros when excluded)
        rot_dim = ROTATION_DIMS.get(self.cfg.rotation_repr, 4)
        if self.cfg.include_orientation:
            rot_repr = self._quat_to_repr(obj_target_quat, self.cfg.rotation_repr)
            # Pad to rot_dim if needed
            if rot_repr.shape[-1] < rot_dim:
                padding = torch.zeros(self.num_envs, rot_dim - rot_repr.shape[-1], device=self.device)
                rot_repr = torch.cat([rot_repr, padding], dim=-1)
            obj_feature_list.append(rot_repr)
        else:
            obj_feature_list.append(torch.zeros(self.num_envs, rot_dim, device=self.device))

        # Time phase feature (always 1 dim; zero when excluded)
        if self.cfg.include_time_phase:
            actual_offsets = target_indices - command.time_steps
            _, max_offset = self.cfg.lookahead_offset_range
            if not max_offset == -1:
                time_phases = 1 - actual_offsets.float() / float(max_offset)
            else:
                raise ValueError("Max offset cannot be -1 when include_time_phase is True.")
            obj_feature_list.append(time_phases.unsqueeze(-1))
        else:
            obj_feature_list.append(torch.zeros(self.num_envs, 1, device=self.device))

        # Store validity mask for combining with random mask in compute()
        self.validity_mask = command.motion.object_masks[obj_name][target_indices].bool().unsqueeze(-1)

        obj_feature = torch.cat(obj_feature_list, dim=-1)

        return obj_feature


@configclass
class AggregateMotionObjectTargetLocationFeatureCfg(MotionObjectTargetLocationFeatureCfg):
    """Configuration for aggregate motion-based object target location feature.

    Sums target location features for a list of objects based on motion data.
    """

    name: str = "aggregate_object_target_location"
    """Name of the feature."""

    object_names: list[str] = []
    """List of object names in motion library."""

    object_name: None = None  # Ignored, but required by base class


class AggregateMotionObjectTargetLocationFeature(MotionObjectTargetLocationFeature):
    """Aggregate motion-based object target locations.

    Sums target location features for a list of objects from motion data.

    Requires: env.command (MotionCommand)

    Feature dimension: (pos_dim + rot_dim + dist_dim)
    """

    def __init__(self, cfg: AggregateMotionObjectTargetLocationFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: AggregateMotionObjectTargetLocationFeatureCfg = cfg
        for obj_name in self.cfg.object_names:
            assert obj_name in self.command.motion.root_pos_w, f"Object '{obj_name}' not found in motion data."

    def _compute_feature(self) -> torch.Tensor:
        """Compute aggregate object target locations.

        Returns:
            torch.Tensor: Aggregate object locations (num_envs, feature_dim)
        """
        command = self.command

        # Update targets if reached
        update_ids = torch.nonzero(command.time_steps >= self._target_time_steps).squeeze(-1)
        self._update_target_time_steps(update_ids)

        target_indices = self._target_time_steps
        feature_dim = self.get_dim()
        agg_feature = torch.zeros(self.num_envs, feature_dim, device=self.device, dtype=torch.float32)
        agg_mask = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.bool)

        # Initialize visualization buffer (accumulate valid target positions)
        self.debug_target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)

        _, max_offset = self.cfg.lookahead_offset_range

        for obj_name in self.cfg.object_names:
            # Get target position and rotation from motion library
            raw_obj_target_pos = command.motion.root_pos_w[obj_name][target_indices] + self.env.terrain.env_origins
            obj_target_quat = command.motion.root_quat_w[obj_name][target_indices]

            # Always express in heading frame (yaw-only) for consistency across tilt
            obj_target_pos, obj_target_quat = self._transform_pose_to_heading_frame(raw_obj_target_pos, obj_target_quat)

            # Clip target position if distance exceeds max_obs_distance
            if self.cfg.max_obs_distance > 0:
                target_dist = torch.norm(obj_target_pos[..., :2], dim=-1, keepdim=True)
                clip_mask = target_dist > self.cfg.max_obs_distance
                clip_scale = torch.where(
                    clip_mask,
                    self.cfg.max_obs_distance / (target_dist + 1e-8),
                    torch.ones_like(target_dist),
                )
                obj_target_pos[..., :2] = obj_target_pos[..., :2] * clip_scale

            # Scale
            obj_target_pos = obj_target_pos * self.cfg.scale

            obj_feature_list = []

            # Position (always 3D, zero z if not included)
            if not self.cfg.include_z:
                obj_target_pos[..., 2] = 0.0
            obj_feature_list.append(obj_target_pos)

            # Rotation (pad zeros when excluded)
            rot_dim = ROTATION_DIMS.get(self.cfg.rotation_repr, 4)
            if self.cfg.include_orientation:
                rot_repr = self._quat_to_repr(obj_target_quat, self.cfg.rotation_repr)
                # Pad to rot_dim if needed
                if rot_repr.shape[-1] < rot_dim:
                    padding = torch.zeros(self.num_envs, rot_dim - rot_repr.shape[-1], device=self.device)
                    rot_repr = torch.cat([rot_repr, padding], dim=-1)
                obj_feature_list.append(rot_repr)
            else:
                obj_feature_list.append(torch.zeros(self.num_envs, rot_dim, device=self.device))

            # Time phase feature (always 1 dim; zero when excluded)
            if self.cfg.include_time_phase:
                actual_offsets = target_indices - command.time_steps
                if not max_offset == -1:
                    time_phases = 1 - actual_offsets.float() / float(max_offset)
                else:
                    raise ValueError("Max offset cannot be -1 when include_time_phase is True.")
                obj_feature_list.append(time_phases.unsqueeze(-1))
            else:
                obj_feature_list.append(torch.zeros(self.num_envs, 1, device=self.device))

            current_feature = torch.cat(obj_feature_list, dim=-1)

            # Get validity mask
            mask = command.motion.object_masks[obj_name][target_indices].bool().unsqueeze(-1)

            agg_feature += current_feature * mask
            agg_mask += mask

            # Accumulate world position for visualization
            self.debug_target_pos_w += raw_obj_target_pos * mask

        self.validity_mask = agg_mask
        return agg_feature
