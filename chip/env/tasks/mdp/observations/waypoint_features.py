"""Waypoint-based observation features.

This module provides observation features for future trajectory waypoints,
both for the robot and for objects in the scene.
"""

import isaaclab.sim as sim_utils
import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass

import chip.env.tasks.utils.math as math_utils
from chip.env.tasks.mdp.commands import MotionCommand
from chip.env.tasks.mdp.observations.base_feature import (
    ROTATION_DIMS,
    ObservationFeature,
    ObservationFeatureCfg,
)


@configclass
class MotionWaypointsFeatureCfg(ObservationFeatureCfg):
    """Configuration for motion-based waypoints feature.

    Requires motion commands (env.command) to be available.
    """

    name: str = "waypoints"
    """Name of the feature."""

    num_waypoints: int = 5
    """Number of future waypoints to include."""

    waypoint_time_interval: float = 0.2
    """Time interval between waypoints in seconds."""

    include_z: bool = False
    """Whether to include waypoint heights."""

    include_orientation: bool = False
    """Whether to include waypoint orientations."""

    use_robot_frame: bool = True
    """Whether to compute the observation in the robot frame instead of the motion frame."""

    rotation_repr: str = "yaw"
    """Rotation representation: 'quat', 'tan_norm', 'euler', 'rotvec', 'yaw'."""

    scale: float = 1.0
    """Scale factor for position."""

    enable_temporal_aug: bool = False
    """Whether to enable temporal augmentation (time jittering)."""

    time_noise_std: float = 0.02
    """Standard deviation of Gaussian noise added to waypoint times (in seconds)."""

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Observations/waypoints",
        markers={
            f"wp_{i}": sim_utils.SphereCfg(
                radius=0.02,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            )
            for i in range(num_waypoints)
        },
    )

    def get_dim(self) -> int:
        rot_dim = ROTATION_DIMS[self.rotation_repr] if self.include_orientation else 0
        pos_dim = 3 if self.include_z else 2
        return self.num_waypoints * (pos_dim + rot_dim)


class MotionWaypointsFeature(ObservationFeature):
    """Motion-based future trajectory waypoints.

    This feature extracts future target positions from motion data via env.command.
    Provides a sequence of future target positions (and optionally orientations)
    sampled at regular intervals for trajectory preview.

    Requires: env.command (MotionCommand)

    Feature dimension: num_waypoints * (pos_dim + rot_dim)
    """

    def __init__(self, cfg: MotionWaypointsFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: MotionWaypointsFeatureCfg = cfg
        assert hasattr(self.env, "command"), "MotionWaypointsFeature requires env.command to be available."
        self.command: MotionCommand = self.env.command

    def _get_future_time_steps(self, current_time_steps: torch.Tensor) -> torch.Tensor:
        """Calculate future time steps with optional jitter.

        Args:
            current_time_steps: Current motion time steps (num_envs,)

        Returns:
            future_time_steps: Clamped future indices (num_envs, num_waypoints)
        """
        command = self.command

        # Batch compute all waypoint offsets
        offsets = torch.arange(1, self.cfg.num_waypoints + 1, dtype=torch.float, device=self.device)
        offsets = offsets * self.cfg.waypoint_time_interval

        # Apply temporal jitter if enabled and training
        # We check self.env.scene.training explicitly if available, otherwise assume True/False based on context
        is_training = getattr(self.env.scene, "training", True)
        if self.cfg.enable_temporal_aug and is_training:
            jitter = torch.randn(self.num_envs, self.cfg.num_waypoints, device=self.device) * self.cfg.time_noise_std
            offsets = offsets.unsqueeze(0) + jitter
        else:
            offsets = offsets.unsqueeze(0)

        # Convert time intervals to frame offsets
        frame_steps = (offsets / command.motion.sim_dt).long()

        # Determine current motions and their bounds
        current_motion_idx = command.motion.motion_ids[current_time_steps]
        _, motion_ends = command.motion.get_motion_bounds(current_motion_idx)

        # Compute unclamped future indices
        future_time_steps = current_time_steps.unsqueeze(1) + frame_steps

        # Clamp to end of motion (exclusive end - 1)
        max_indices = (motion_ends - 1).unsqueeze(1).expand(-1, self.cfg.num_waypoints)
        future_time_steps = torch.minimum(future_time_steps, max_indices)

        # Also clamp to be at least current_time_steps (prevent negative jitter going back in time)
        min_indices = current_time_steps.unsqueeze(1).expand(-1, self.cfg.num_waypoints)
        future_time_steps = torch.maximum(future_time_steps, min_indices)

        return future_time_steps

    def _compute_feature(self) -> torch.Tensor:
        """Compute waypoints feature.

        Returns:
            torch.Tensor: Waypoints (num_envs, num_waypoints * feature_dim)
        """
        command = self.command

        # Get future time steps with jitter
        future_time_steps = self._get_future_time_steps(command.time_steps)

        # Batch fetch all waypoint positions and quaternions
        asset_name = command.cfg.asset_name
        motion_body_pos = command.motion.body_pos_w[asset_name]
        motion_body_quat = command.motion.body_quat_w[asset_name]

        # Get positions: (num_envs, num_waypoints, 3)
        waypoint_pos = motion_body_pos[future_time_steps, command.motion_anchor_body_index]
        waypoint_pos = waypoint_pos + self.env.terrain.env_origins.unsqueeze(1)
        self.debug_waypoints_w = waypoint_pos.clone()

        # Get quaternions: (num_envs, num_waypoints, 4)
        waypoint_quat = motion_body_quat[future_time_steps, command.motion_anchor_body_index]

        # Batch transform to heading frame for all waypoints
        # Expand robot frame info to match waypoint dimensions
        if self.cfg.use_robot_frame:
            anchor_pos_vec = command.robot_anchor_pos_w
            anchor_quat_vec = command.robot_anchor_quat_w
        else:
            anchor_pos_vec = command.anchor_pos_w
            anchor_quat_vec = command.anchor_quat_w

        anchor_pos = anchor_pos_vec.unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1)
        anchor_quat = anchor_quat_vec.unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1)

        # Extract heading quaternion (yaw-only) for all envs
        heading_quat = math_utils.yaw_quat(anchor_quat[:, 0])  # (num_envs, 4)
        heading_quat = heading_quat.unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1)

        # Transform positions to heading frame (batch operation)
        pos_diff = waypoint_pos - anchor_pos
        waypoint_pos_local = math_utils.quat_apply(
            math_utils.quat_inv(heading_quat.reshape(-1, 4)), pos_diff.reshape(-1, 3)
        ).reshape(self.num_envs, self.cfg.num_waypoints, 3)
        self.debug_waypoints_local = waypoint_pos_local.clone()

        # Transform quaternions to heading frame (batch operation)
        waypoint_quat_local = math_utils.quat_mul(
            math_utils.quat_inv(heading_quat.reshape(-1, 4)), waypoint_quat.reshape(-1, 4)
        ).reshape(self.num_envs, self.cfg.num_waypoints, 4)

        # Apply scale
        waypoint_pos_local = waypoint_pos_local * self.cfg.scale

        # Build feature vector
        features = []

        # Position features
        if self.cfg.include_z:
            features.append(waypoint_pos_local)  # (num_envs, num_waypoints, 3)
        else:
            features.append(waypoint_pos_local[..., :2])  # (num_envs, num_waypoints, 2)

        # Rotation features
        if self.cfg.include_orientation:
            waypoint_rot = self._quat_to_repr(waypoint_quat_local.reshape(-1, 4), self.cfg.rotation_repr)
            waypoint_rot = waypoint_rot.reshape(self.num_envs, self.cfg.num_waypoints, -1)
            features.append(waypoint_rot)

        # Concatenate along feature dimension and flatten
        # (num_envs, num_waypoints, feature_dim) -> (num_envs, num_waypoints * feature_dim)
        waypoints_tensor = torch.cat(features, dim=-1)
        waypoints_tensor = waypoints_tensor.reshape(self.num_envs, -1)

        return waypoints_tensor

    def _visualize_impl(self, visualizer: VisualizationMarkers):
        """Visualize waypoints as green spheres."""
        command = self.command

        if self.cfg.use_robot_frame:
            if not hasattr(self, "debug_waypoints_local"):
                return
            # Get local waypoints: (num_envs, num_waypoints, 3)
            local_pos = self.debug_waypoints_local

            # Get robot state
            anchor_pos = command.robot_anchor_pos_w.unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1)
            anchor_quat = command.robot_anchor_quat_w
            heading_quat = math_utils.yaw_quat(anchor_quat).unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1)

            # Transform to world frame: pos_w = anchor_pos + quat_apply(heading_quat, local_pos)
            # Flatten for batch operation
            flat_local_pos = local_pos.reshape(-1, 3)
            flat_heading_quat = heading_quat.reshape(-1, 4)
            flat_anchor_pos = anchor_pos.reshape(-1, 3)

            rotated_pos = math_utils.quat_apply(flat_heading_quat, flat_local_pos)
            world_pos = rotated_pos + flat_anchor_pos
        else:
            if not hasattr(self, "debug_waypoints_w"):
                return
            world_pos = self.debug_waypoints_w.clone().reshape(-1, 3)

        scales = torch.ones_like(world_pos)

        if hasattr(self, "mask"):
            mask_expanded = self.mask.unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1).reshape(-1, 1)
            scales = scales * mask_expanded

        visualizer.visualize(world_pos, scales=scales)


@configclass
class MotionObjectWaypointsFeatureCfg(MotionWaypointsFeatureCfg):
    """Configuration for motion-based object waypoints feature.

    Requires motion commands (env.command) to be available.
    """

    name: str = "object_waypoints"
    """Name of the feature (will be updated with object_name in __post_init__)."""

    object_name: str = "object"
    """Name of the object to track."""

    def __post_init__(self):
        # Update name to include object_name
        self.name = f"{self.object_name}_waypoints"
        # Dynamically create visualizer config with correct number of markers and object-specific path
        self.visualizer_cfg = VisualizationMarkersCfg(
            prim_path=f"/Visuals/Observations/{self.name}",
            markers={
                f"wp_{i}": sim_utils.SphereCfg(
                    radius=0.02,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
                )
                for i in range(self.num_waypoints)
            },
        )


class MotionObjectWaypointsFeature(MotionWaypointsFeature):
    """Motion-based future trajectory waypoints for an object.

    This feature extracts future target positions for movable objects from
    motion data via env.command.

    Requires: env.command (MotionCommand)

    Feature dimension: num_waypoints * (pos_dim + rot_dim)
    """

    def __init__(self, cfg: MotionObjectWaypointsFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: MotionObjectWaypointsFeatureCfg = cfg

    def _compute_feature(self) -> torch.Tensor:
        """Compute object waypoints feature.

        Returns:
            torch.Tensor: Waypoints (num_envs, num_waypoints * feature_dim)
        """
        command = self.command
        obj_name = self.cfg.object_name

        # Get future time steps using shared logic
        future_time_steps = self._get_future_time_steps(command.time_steps)

        # Fetch object positions and quaternions: (num_envs, num_waypoints, 3/4)
        motion_root_pos = command.motion.root_pos_w[obj_name]
        motion_root_quat = command.motion.root_quat_w[obj_name]

        waypoint_pos = motion_root_pos[future_time_steps]
        waypoint_pos = waypoint_pos + self.env.terrain.env_origins.unsqueeze(1)
        waypoint_quat = motion_root_quat[future_time_steps]

        # Store world positions for visualization
        self.debug_waypoints_w = waypoint_pos.clone()

        # Transform to heading frame for all waypoints
        if self.cfg.use_robot_frame:
            anchor_pos_vec = command.robot_anchor_pos_w
            anchor_quat_vec = command.robot_anchor_quat_w
        else:
            anchor_pos_vec = command.anchor_pos_w
            anchor_quat_vec = command.anchor_quat_w

        anchor_pos = anchor_pos_vec.unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1)
        anchor_quat = anchor_quat_vec

        # Extract heading quaternion (yaw-only)
        heading_quat = math_utils.yaw_quat(anchor_quat).unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1)

        # Transform positions to heading frame (batch operation)
        pos_diff = waypoint_pos - anchor_pos
        waypoint_pos_local = math_utils.quat_apply(
            math_utils.quat_inv(heading_quat.reshape(-1, 4)), pos_diff.reshape(-1, 3)
        ).reshape(self.num_envs, self.cfg.num_waypoints, 3)
        self.debug_waypoints_local = waypoint_pos_local.clone()

        # Transform quaternions to heading frame (batch operation)
        waypoint_quat_local = math_utils.quat_mul(
            math_utils.quat_inv(heading_quat.reshape(-1, 4)), waypoint_quat.reshape(-1, 4)
        ).reshape(self.num_envs, self.cfg.num_waypoints, 4)

        # Apply scale
        waypoint_pos_local = waypoint_pos_local * self.cfg.scale

        # Build feature vector
        features = []

        # Position features
        if self.cfg.include_z:
            features.append(waypoint_pos_local)  # (num_envs, num_waypoints, 3)
        else:
            features.append(waypoint_pos_local[..., :2])  # (num_envs, num_waypoints, 2)

        # Rotation features
        if self.cfg.include_orientation:
            waypoint_rot = self._quat_to_repr(waypoint_quat_local.reshape(-1, 4), self.cfg.rotation_repr)
            waypoint_rot = waypoint_rot.reshape(self.num_envs, self.cfg.num_waypoints, -1)
            features.append(waypoint_rot)

        # Concatenate and flatten: (num_envs, num_waypoints, feat_dim) -> (num_envs, total_dim)
        waypoints_tensor = torch.cat(features, dim=-1)
        waypoints_tensor = waypoints_tensor.reshape(self.num_envs, -1)

        # Compute validity mask: object must be valid at ALL waypoint timesteps
        object_masks = command.motion.object_masks[obj_name]
        waypoint_validity = object_masks[future_time_steps]  # (num_envs, num_waypoints)
        # AND across all waypoints
        self.validity_mask = waypoint_validity.all(dim=1, keepdim=True).bool()

        return waypoints_tensor


@configclass
class AggregateMotionObjectWaypointsFeatureCfg(MotionObjectWaypointsFeatureCfg):
    """Configuration for aggregate motion-based object waypoints feature.

    Sums waypoints features for a list of objects based on motion data.
    """

    name: str = "aggregate_object_waypoints"
    """Name of the feature."""

    object_names: list[str] = []
    """List of object names in motion library."""

    def __post_init__(self):
        super().__post_init__()
        self.visualizer_cfg.prim_path = f"/Visuals/Observations/{self.name}"


class AggregateMotionObjectWaypointsFeature(MotionObjectWaypointsFeature):
    """Aggregate motion-based object waypoints.

    Sums waypoints features for a list of objects from motion data.

    Requires: env.command (MotionCommand)

    Feature dimension: num_waypoints * (pos_dim + rot_dim)
    """

    def __init__(self, cfg: AggregateMotionObjectWaypointsFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: AggregateMotionObjectWaypointsFeatureCfg = cfg
        for obj_name in self.cfg.object_names:
            assert obj_name in self.command.motion.root_pos_w, f"Object '{obj_name}' not found in motion data."

    def _compute_feature(self) -> torch.Tensor:
        """Compute aggregate object waypoints feature.

        Returns:
            torch.Tensor: Aggregate waypoints (num_envs, num_waypoints * feature_dim)
        """
        command = self.command

        # Get future time steps using shared logic
        future_time_steps = self._get_future_time_steps(command.time_steps)

        # Transform to heading frame for all waypoints
        if self.cfg.use_robot_frame:
            anchor_pos_vec = command.robot_anchor_pos_w
            anchor_quat_vec = command.robot_anchor_quat_w
        else:
            anchor_pos_vec = command.anchor_pos_w
            anchor_quat_vec = command.anchor_quat_w

        anchor_pos = anchor_pos_vec.unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1)
        # Extract heading quaternion (yaw-only)
        heading_quat = math_utils.yaw_quat(anchor_quat_vec).unsqueeze(1).expand(-1, self.cfg.num_waypoints, -1)
        heading_quat_flat = heading_quat.reshape(-1, 4)

        feature_dim = self.get_dim()
        agg_feature = torch.zeros(self.num_envs, feature_dim, device=self.device)
        # Validity mask accumulation (logical OR)
        agg_mask = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.bool)

        # Initialize visualization buffer (accumulate valid target positions in local frame)
        self.debug_waypoints_local = torch.zeros(self.num_envs, self.cfg.num_waypoints, 3, device=self.device)
        self.debug_waypoints_w = torch.zeros(self.num_envs, self.cfg.num_waypoints, 3, device=self.device)

        for obj_name in self.cfg.object_names:
            # Fetch object positions and quaternions: (num_envs, num_waypoints, 3/4)
            motion_root_pos = command.motion.root_pos_w[obj_name]
            motion_root_quat = command.motion.root_quat_w[obj_name]

            waypoint_pos = motion_root_pos[future_time_steps]
            waypoint_pos = waypoint_pos + self.env.terrain.env_origins.unsqueeze(1)
            waypoint_quat = motion_root_quat[future_time_steps]

            # Transform positions to heading frame (batch operation)
            pos_diff = waypoint_pos - anchor_pos
            waypoint_pos_local = math_utils.quat_apply(
                math_utils.quat_inv(heading_quat_flat), pos_diff.reshape(-1, 3)
            ).reshape(self.num_envs, self.cfg.num_waypoints, 3)

            # Transform quaternions to heading frame (batch operation)
            waypoint_quat_local = math_utils.quat_mul(
                math_utils.quat_inv(heading_quat_flat), waypoint_quat.reshape(-1, 4)
            ).reshape(self.num_envs, self.cfg.num_waypoints, 4)

            # Store unscaled for visualization
            waypoint_pos_local_unscaled = waypoint_pos_local.clone()

            # Apply scale
            waypoint_pos_local = waypoint_pos_local * self.cfg.scale

            # Build feature vector
            features = []

            # Position features
            if self.cfg.include_z:
                features.append(waypoint_pos_local)  # (num_envs, num_waypoints, 3)
            else:
                features.append(waypoint_pos_local[..., :2])  # (num_envs, num_waypoints, 2)

            # Rotation features
            if self.cfg.include_orientation:
                waypoint_rot = self._quat_to_repr(waypoint_quat_local.reshape(-1, 4), self.cfg.rotation_repr)
                waypoint_rot = waypoint_rot.reshape(self.num_envs, self.cfg.num_waypoints, -1)
                features.append(waypoint_rot)

            # Concatenate and flatten: (num_envs, num_waypoints, feat_dim) -> (num_envs, total_dim)
            current_feature = torch.cat(features, dim=-1)
            current_feature = current_feature.reshape(self.num_envs, -1)

            # Compute validity mask: object must be valid at ALL waypoint timesteps
            object_masks = command.motion.object_masks[obj_name]
            waypoint_validity = object_masks[future_time_steps]  # (num_envs, num_waypoints)
            mask = waypoint_validity.all(dim=1, keepdim=True).bool()

            agg_feature += current_feature * mask
            agg_mask = agg_mask | mask

            # Accumulate world position for visualization
            self.debug_waypoints_local += waypoint_pos_local_unscaled * mask.unsqueeze(1)
            self.debug_waypoints_w += waypoint_pos * mask.unsqueeze(1)

        self.validity_mask = agg_mask
        return agg_feature
