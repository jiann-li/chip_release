"""Stride observation features.

This module provides observation features that are only updated every 'stride' time steps,
rather than being densely updated every step. This is useful for providing temporal
consistency in observations that don't need high-frequency updates.
"""

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.utils import configclass

from chip.env.tasks.mdp.observations.base_feature import (
    ObservationFeature,
    ObservationFeatureCfg,
)


@configclass
class StrideFutureFeatureCfg(ObservationFeatureCfg):
    """Configuration for stride-based future observation feature.

    This feature provides the same information as 'future' but only updates
    every 'stride' time steps, holding the previous value in between.

    Supports multiple future frames via future_frame_offsets parameter.

    Requires motion commands (env.command) to be available.
    """

    name: str = "stride_future"
    """Name of the feature."""

    stride: int = 10
    """Number of time steps between updates. The feature is held constant between updates."""

    use_mocap: bool = True
    """Whether to include motion anchor position (same as env.cfg.use_mocap)."""

    num_joints: int = 29
    """Number of joints (for G1: 29). Used to compute feature dimension."""

    future_frame_offsets: list[int] | None = None
    """List of frame offsets for future frames. e.g., [0, 5, 10, 20] for current + 3 future.
    If None, only the current frame (offset=0) is used."""

    privileged: bool = False
    """If True, include body poses for all tracked bodies (not just anchor).
    Adds body_pos (N, T, B, 3) and body_quat (N, T, B, 4) to the feature."""

    num_bodies: int = 0
    """Number of tracked bodies (only used when privileged=True for dimension calculation)."""

    def get_dim(self) -> int:
        """Get the dimension of this feature.

        Returns:
            int: Feature dimension (3 pos + 6 tan_norm ori + joint_pos + joint_vel [+ body poses if privileged]) * num_frames
        """
        # future_state = 3 pos + 6 ori + num_joints * 2 (pos + vel) = 9 + 2 * num_joints
        per_frame_dim = 9 + 2 * self.num_joints
        if self.privileged:
            # Add body poses: num_bodies * (3 pos + 6 tan_norm) = num_bodies * 9
            per_frame_dim += self.num_bodies * 9
        num_frames = len(self.future_frame_offsets) if self.future_frame_offsets is not None else 1
        return per_frame_dim * num_frames


class StrideFutureFeature(ObservationFeature):
    """Stride-based future observation feature.

    This feature computes the same 'future' observation (motion anchor pose + joint state)
    but only updates every 'stride' time steps. Between updates, the cached value is returned.

    Supports multiple future frames via future_frame_offsets config parameter.

    Requires: env.command (MotionCommand)

    Feature dimension per frame:
        - Position: 3 (x, y, z) if use_mocap else 0
        - Orientation: 6 (tan_norm)
        - Joint position: num_joints
        - Joint velocity: num_joints
    """

    def __init__(self, cfg: StrideFutureFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: StrideFutureFeatureCfg = cfg

        # Set up future frame offsets
        if cfg.future_frame_offsets is not None:
            self._future_offsets = cfg.future_frame_offsets
        else:
            self._future_offsets = [0]  # Default: current frame only

        # Step counter for tracking when to update
        self._step_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Cache for the stride feature (will be initialized on first compute)
        self._cached_feature: torch.Tensor | None = None
        self._feature_dim: int | None = None

    def _compute_feature(self) -> torch.Tensor:
        """Compute the stride-based future feature.

        Returns:
            torch.Tensor: Future feature that updates every 'stride' steps
        """
        import chip.env.tasks.utils.math as math_utils

        command = self.env.command
        num_frames = len(self._future_offsets)

        if num_frames == 1 and self._future_offsets[0] == 0:
            # Single frame (current) - use original efficient path
            motion_anchor_pos_b, motion_anchor_ori_b_quat = math_utils.subtract_frame_transforms(
                command.robot_anchor_pos_w,
                command.robot_anchor_quat_w,
                command.anchor_pos_w,
                command.anchor_quat_w,
            )
            motion_anchor_ori_b = math_utils.tan_norm_from_quat(motion_anchor_ori_b_quat)

            features = [
                motion_anchor_pos_b * float(self.cfg.use_mocap),
                motion_anchor_ori_b,
                command.joint_pos["robot"],
                command.joint_vel["robot"],
            ]

            if self.cfg.privileged:
                # Add body poses for all tracked bodies (current frame)
                body_pos_b, body_quat_b = math_utils.subtract_frame_transforms(
                    command.robot_anchor_pos_w.unsqueeze(1)
                    .expand(-1, command.body_pos_relative_w.shape[1], -1)
                    .reshape(-1, 3),
                    command.robot_anchor_quat_w.unsqueeze(1)
                    .expand(-1, command.body_pos_relative_w.shape[1], -1)
                    .reshape(-1, 4),
                    (
                        command.motion.body_pos_w["robot"][command.time_steps]
                        + self.env.terrain.env_origins.unsqueeze(1)
                    ).reshape(-1, 3),
                    command.motion.body_quat_w["robot"][command.time_steps].reshape(-1, 4),
                )
                num_bodies = command.body_pos_relative_w.shape[1]
                body_pos_b = body_pos_b.reshape(self.num_envs, num_bodies, 3)
                body_ori_b = math_utils.tan_norm_from_quat(body_quat_b).reshape(self.num_envs, num_bodies, 6)
                features.append(body_pos_b.reshape(self.num_envs, -1))
                features.append(body_ori_b.reshape(self.num_envs, -1))

            current_future = torch.cat(features, dim=-1)
        else:
            # Multiple future frames - use unified get_future_state
            state = command.get_future_state("robot", self._future_offsets, privileged=self.cfg.privileged)
            future_anchor_pos_w = state["pos"]
            future_anchor_quat_w = state["quat"]
            future_joint_pos = state["joint_pos"]
            future_joint_vel = state["joint_vel"]

            # Current robot anchor for relative transform
            robot_anchor_pos_w = command.robot_anchor_pos_w.unsqueeze(1).expand(-1, num_frames, -1)
            robot_anchor_quat_w = command.robot_anchor_quat_w.unsqueeze(1).expand(-1, num_frames, -1)

            # Compute relative transforms for all frames
            motion_anchor_pos_b, motion_anchor_ori_b_quat = math_utils.subtract_frame_transforms(
                robot_anchor_pos_w.reshape(-1, 3),
                robot_anchor_quat_w.reshape(-1, 4),
                future_anchor_pos_w.reshape(-1, 3),
                future_anchor_quat_w.reshape(-1, 4),
            )
            motion_anchor_pos_b = motion_anchor_pos_b.reshape(self.num_envs, num_frames, 3)
            motion_anchor_ori_b_quat = motion_anchor_ori_b_quat.reshape(self.num_envs, num_frames, 4)
            motion_anchor_ori_b = math_utils.tan_norm_from_quat(motion_anchor_ori_b_quat.reshape(-1, 4)).reshape(
                self.num_envs, num_frames, 6
            )

            features = [
                motion_anchor_pos_b * float(self.cfg.use_mocap),
                motion_anchor_ori_b,
                future_joint_pos,
                future_joint_vel,
            ]

            if self.cfg.privileged and "body_pos" in state:
                # Add body poses for all tracked bodies: (N, T, B, 3/4)
                future_body_pos_w = state["body_pos"]
                future_body_quat_w = state["body_quat"]
                num_bodies = future_body_pos_w.shape[2]

                # Transform to robot anchor frame
                robot_anchor_pos_w_exp = robot_anchor_pos_w.unsqueeze(2).expand(-1, -1, num_bodies, -1)
                robot_anchor_quat_w_exp = robot_anchor_quat_w.unsqueeze(2).expand(-1, -1, num_bodies, -1)
                body_pos_b, body_quat_b = math_utils.subtract_frame_transforms(
                    robot_anchor_pos_w_exp.reshape(-1, 3),
                    robot_anchor_quat_w_exp.reshape(-1, 4),
                    future_body_pos_w.reshape(-1, 3),
                    future_body_quat_w.reshape(-1, 4),
                )
                body_pos_b = body_pos_b.reshape(self.num_envs, num_frames, num_bodies, 3)
                body_ori_b = math_utils.tan_norm_from_quat(body_quat_b).reshape(
                    self.num_envs, num_frames, num_bodies, 6
                )
                # Flatten body poses per frame: (N, T, B*9)
                features.append(body_pos_b.reshape(self.num_envs, num_frames, -1))
                features.append(body_ori_b.reshape(self.num_envs, num_frames, -1))

            # Concatenate per-frame features and flatten
            per_frame_features = torch.cat(features, dim=-1)  # (num_envs, num_frames, per_frame_dim)
            current_future = per_frame_features.reshape(self.num_envs, -1)

        # Initialize cache if needed
        if self._cached_feature is None:
            self._cached_feature = current_future.clone()
            self._feature_dim = current_future.shape[-1]

        # Determine which envs need to update (step_counter % stride == 0)
        update_mask = (self._step_counter % self.cfg.stride) == 0

        # Update cached feature for envs that need update
        if update_mask.any():
            self._cached_feature[update_mask] = current_future[update_mask]

        # Increment step counter
        self._step_counter += 1

        return self._cached_feature.clone()

    def get_dim(self) -> int:
        """Get the dimension of this feature.

        Returns:
            int: Feature dimension
        """
        if self._feature_dim is not None:
            return self._feature_dim
        return self.cfg.get_dim()

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset internal state for specified environments.

        Args:
            env_ids: Environment indices to reset
        """
        self._step_counter[env_ids] = 0
        if self._cached_feature is not None:
            self._cached_feature[env_ids] = 0.0


@configclass
class StridePropFeatureCfg(ObservationFeatureCfg):
    """Configuration for stride-based proprioception observation feature.

    This feature provides the same information as 'prop' but only updates
    every 'stride' time steps, holding the previous value in between.
    """

    name: str = "stride_prop"
    """Name of the feature."""

    stride: int = 10
    """Number of time steps between updates. The feature is held constant between updates."""

    num_joints: int = 29
    """Number of joints (for G1: 29). Used to compute num_prop_state if not specified."""

    num_prop_state: int | None = None
    """Dimension of the proprioceptive state. If None, computed as 3 + 3 + num_joints * 3."""

    num_prop_his_obs: int = 3
    """Number of proprioceptive history observations to include."""

    def get_dim(self) -> int:
        """Get the dimension of this feature.

        Returns:
            int: Feature dimension (num_prop_state * num_prop_his_obs)
        """
        prop_state_dim = self.num_prop_state if self.num_prop_state is not None else (3 + 3 + self.num_joints * 3)
        return prop_state_dim * self.num_prop_his_obs


class StridePropFeature(ObservationFeature):
    """Stride-based proprioception observation feature.

    This feature provides the same 'prop' observation (proprioceptive state history)
    but only updates every 'stride' time steps. Between updates, the cached value is returned.

    Feature dimension:
        - num_prop_state * num_prop_his_obs
    """

    def __init__(self, cfg: StridePropFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: StridePropFeatureCfg = cfg

        # Compute actual num_prop_state from env if not specified
        if cfg.num_prop_state is not None:
            self._num_prop_state = cfg.num_prop_state
        else:
            self._num_prop_state = env.cfg.num_prop_state

        # Step counter for tracking when to update
        self._step_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Cache for the stride feature
        self._cached_feature = torch.zeros(
            self.num_envs,
            self._num_prop_state * cfg.num_prop_his_obs,
            dtype=torch.float32,
            device=self.device,
        )

    def get_dim(self) -> int:
        """Get the dimension of this feature."""
        return self._num_prop_state * self.cfg.num_prop_his_obs

    def _compute_feature(self) -> torch.Tensor:
        """Compute the stride-based prop feature.

        Returns:
            torch.Tensor: Prop feature that updates every 'stride' steps
        """
        # Get current prop from environment's buffer
        current_prop = self.env.prop_states_buf[:, : self.cfg.num_prop_his_obs].view(self.num_envs, -1)

        # Determine which envs need to update (step_counter % stride == 0)
        update_mask = (self._step_counter % self.cfg.stride) == 0

        # Update cached feature for envs that need update
        if update_mask.any():
            self._cached_feature[update_mask] = current_prop[update_mask]

        # Increment step counter
        self._step_counter += 1

        return self._cached_feature.clone()

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset internal state for specified environments.

        Args:
            env_ids: Environment indices to reset
        """
        self._step_counter[env_ids] = 0
        self._cached_feature[env_ids] = 0.0


@configclass
class StrideObjectFutureFeatureCfg(ObservationFeatureCfg):
    """Configuration for stride-based object future observation feature.

    This feature provides the same information as '{object_name}_future' but only updates
    every 'stride' time steps, holding the previous value in between.

    Supports multiple future frames via future_frame_offsets parameter.

    Requires motion commands (env.command) and scene_manager to be available.
    """

    name: str = "stride_object_future"
    """Name of the feature."""

    object_name: str = "cube"
    """Name of the object to track."""

    stride: int = 10
    """Number of time steps between updates. The feature is held constant between updates."""

    future_frame_offsets: list[int] | None = None
    """List of frame offsets for future frames. e.g., [0, 5, 10, 20] for current + 3 future.
    If None, only the current frame (offset=0) is used."""

    privileged: bool = False
    """If True, include object velocities (lin_vel, ang_vel) in the feature."""

    def get_dim(self) -> int:
        """Get the dimension of this feature.

        Returns:
            int: Feature dimension (3 pos + 6 tan_norm ori [+ 6 vel if privileged]) * num_frames
        """
        per_frame_dim = 9  # 3 pos + 6 tan_norm
        if self.privileged:
            per_frame_dim += 6  # 3 lin_vel + 3 ang_vel
        num_frames = len(self.future_frame_offsets) if self.future_frame_offsets is not None else 1
        return per_frame_dim * num_frames


class StrideObjectFutureFeature(ObservationFeature):
    """Stride-based object future observation feature.

    This feature computes the same '{object_name}_future' observation (target object pose
    relative to robot anchor) but only updates every 'stride' time steps. Between updates,
    the cached value is returned.

    Supports multiple future frames via future_frame_offsets config parameter.

    Requires: env.command (MotionCommand), env.scene_manager

    Feature dimension per frame:
        - Position: 3 (x, y, z)
        - Orientation: 6 (tan_norm)
    """

    def __init__(self, cfg: StrideObjectFutureFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: StrideObjectFutureFeatureCfg = cfg

        # Set up future frame offsets
        if cfg.future_frame_offsets is not None:
            self._future_offsets = cfg.future_frame_offsets
        else:
            self._future_offsets = [0]  # Default: current frame only

        # Step counter for tracking when to update
        self._step_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Cache for the stride feature
        per_frame_dim = 9 if not cfg.privileged else 15  # 9 pose + 6 vel if privileged
        num_frames = len(self._future_offsets)
        self._cached_feature = torch.zeros(
            self.num_envs,
            per_frame_dim * num_frames,
            dtype=torch.float32,
            device=self.device,
        )

    def _compute_feature(self) -> torch.Tensor:
        """Compute the stride-based object future feature.

        Returns:
            torch.Tensor: Object future feature that updates every 'stride' steps
        """
        import chip.env.tasks.utils.math as math_utils

        command = self.env.command
        obj_name = self.cfg.object_name
        num_frames = len(self._future_offsets)

        # Check if object exists in motion data
        if obj_name not in command.motion.root_pos_w:
            # Object not in motion data, return zeros and set validity to False
            self.validity_mask = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.bool)
            return self._cached_feature.clone()

        if num_frames == 1 and self._future_offsets[0] == 0:
            # Single frame (current) - use original efficient path
            frame_idx = command.time_steps
            mask = command.motion.object_masks[obj_name][frame_idx]

            # Update validity mask based on object presence
            self.validity_mask = mask.unsqueeze(-1)

            # Target object pose (world frame)
            target_pos_w = command.motion.root_pos_w[obj_name][frame_idx] + self.env.terrain.env_origins
            target_quat_w = command.motion.root_quat_w[obj_name][frame_idx]

            # Clean: relative to robot anchor
            obj_pos_b, obj_quat_b = math_utils.subtract_frame_transforms(
                command.robot_anchor_pos_w,
                command.robot_anchor_quat_w,
                target_pos_w,
                target_quat_w,
            )
            obj_ori_b = math_utils.tan_norm_from_quat(obj_quat_b)

            features = [obj_pos_b, obj_ori_b]

            if self.cfg.privileged:
                # Add object velocities transformed to robot anchor frame
                target_lin_vel_w = command.motion.root_lin_vel_w[obj_name][frame_idx]
                target_ang_vel_w = command.motion.root_ang_vel_w[obj_name][frame_idx]
                obj_lin_vel_b = math_utils.quat_apply(
                    math_utils.quat_inv(command.robot_anchor_quat_w), target_lin_vel_w
                )
                obj_ang_vel_b = math_utils.quat_apply(
                    math_utils.quat_inv(command.robot_anchor_quat_w), target_ang_vel_w
                )
                features.extend([obj_lin_vel_b, obj_ang_vel_b])

            current_obj_future = torch.cat(features, dim=-1)

            # Apply mask: zero out if object not present
            mask_float = mask.unsqueeze(-1).float()
            current_obj_future = current_obj_future * mask_float
        else:
            # Multiple future frames - use unified get_future_state
            state = command.get_future_state(obj_name, self._future_offsets, privileged=self.cfg.privileged)
            future_pos_w = state["pos"]
            future_quat_w = state["quat"]
            future_masks = state["mask"]

            # Combined validity mask (valid if any frame is valid)
            self.validity_mask = future_masks.any(dim=1, keepdim=True)

            # Current robot anchor for relative transform
            robot_anchor_pos_w = command.robot_anchor_pos_w.unsqueeze(1).expand(-1, num_frames, -1)
            robot_anchor_quat_w = command.robot_anchor_quat_w.unsqueeze(1).expand(-1, num_frames, -1)

            # Compute relative transforms for all frames
            obj_pos_b, obj_quat_b = math_utils.subtract_frame_transforms(
                robot_anchor_pos_w.reshape(-1, 3),
                robot_anchor_quat_w.reshape(-1, 4),
                future_pos_w.reshape(-1, 3),
                future_quat_w.reshape(-1, 4),
            )
            obj_pos_b = obj_pos_b.reshape(self.num_envs, num_frames, 3)
            obj_quat_b = obj_quat_b.reshape(self.num_envs, num_frames, 4)
            obj_ori_b = math_utils.tan_norm_from_quat(obj_quat_b.reshape(-1, 4)).reshape(self.num_envs, num_frames, 6)

            features = [obj_pos_b, obj_ori_b]

            if self.cfg.privileged and "lin_vel" in state:
                # Transform velocities to robot anchor frame for all frames
                future_lin_vel_w = state["lin_vel"]  # (N, T, 3)
                future_ang_vel_w = state["ang_vel"]  # (N, T, 3)
                inv_quat = math_utils.quat_inv(robot_anchor_quat_w.reshape(-1, 4))
                obj_lin_vel_b = math_utils.quat_apply(inv_quat, future_lin_vel_w.reshape(-1, 3)).reshape(
                    self.num_envs, num_frames, 3
                )
                obj_ang_vel_b = math_utils.quat_apply(inv_quat, future_ang_vel_w.reshape(-1, 3)).reshape(
                    self.num_envs, num_frames, 3
                )
                features.extend([obj_lin_vel_b, obj_ang_vel_b])

            # Concatenate per-frame features: (num_envs, num_frames, dim)
            per_frame_features = torch.cat(features, dim=-1)

            # Apply per-frame mask
            mask_float = future_masks.unsqueeze(-1).float()
            per_frame_features = per_frame_features * mask_float

            # Flatten: (num_envs, num_frames * dim)
            current_obj_future = per_frame_features.reshape(self.num_envs, -1)

        # Determine which envs need to update (step_counter % stride == 0)
        update_mask = (self._step_counter % self.cfg.stride) == 0

        # Update cached feature for envs that need update
        if update_mask.any():
            self._cached_feature[update_mask] = current_obj_future[update_mask]

        # Increment step counter
        self._step_counter += 1

        return self._cached_feature.clone()

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset internal state for specified environments.

        Args:
            env_ids: Environment indices to reset
        """
        self._step_counter[env_ids] = 0
        self._cached_feature[env_ids] = 0.0


@configclass
class StrideObjectStateFeatureCfg(ObservationFeatureCfg):
    """Configuration for stride-based single object state feature.

    Provides current state of a single object from scene_manager, updating only every 'stride' steps.

    Requires env.scene_manager and env.robot.
    """

    name: str = "stride_object_state"
    """Name of the feature."""

    object_name: str = "cube"
    """Name of the object in scene_manager.movable_objects."""

    stride: int = 10
    """Number of time steps between updates. The feature is held constant between updates."""

    num_history_obs: int = 3
    """Number of history frames to include in observation output."""

    rotation_repr: str = "tan_norm"
    """Rotation representation: 'quat', 'tan_norm', 'euler', 'rotvec'."""

    def get_dim(self) -> int:
        """Get feature dimension: position (3) + rotation."""
        from chip.env.tasks.mdp.observations.base_feature import ROTATION_DIMS

        rot_dim = ROTATION_DIMS.get(self.rotation_repr, 6)
        return (3 + rot_dim) * self.num_history_obs


class StrideObjectStateFeature(ObservationFeature):
    """Stride-based single object state feature.

    Provides current state of a single object from scene_manager (relative to robot),
    updating only every 'stride' steps.

    Requires:
        - env.scene_manager: SceneManager with the specified object
        - env.robot: Articulation for robot pose
    """

    def __init__(self, cfg: StrideObjectStateFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: StrideObjectStateFeatureCfg = cfg

        from chip.env.tasks.mdp.observations.base_feature import ROTATION_DIMS

        # Compute state dimension per frame
        rot_dim = ROTATION_DIMS.get(self.cfg.rotation_repr, 6)
        self._state_dim = 3 + rot_dim

        # Step counter for tracking when to update
        self._step_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Cache for the stride feature
        self._cached_feature = torch.zeros(
            self.num_envs,
            self._state_dim * self.cfg.num_history_obs,
            dtype=torch.float32,
            device=self.device,
        )

        # History buffer for stride updates
        self._history_buf = torch.zeros(
            self.num_envs,
            self.cfg.num_history_obs,
            self._state_dim,
            dtype=torch.float32,
            device=self.device,
        )

    def _compute_feature(self) -> torch.Tensor:
        """Compute stride-based single object state feature.

        Returns:
            torch.Tensor: Object state that updates every 'stride' steps
        """
        import chip.env.tasks.utils.math as math_utils

        scene_manager = self.env.scene_manager
        robot = self.env.robot
        obj_name = self.cfg.object_name

        # Get object pose (world frame)
        obj_pos_w, obj_quat_w, mask = scene_manager.get_object_pose(obj_name)
        self.validity_mask = mask.unsqueeze(-1)

        # Transform to robot local frame
        rel_pos, rel_quat = math_utils.subtract_frame_transforms(
            robot.data.root_pos_w,
            robot.data.root_quat_w,
            obj_pos_w,
            obj_quat_w,
        )

        # Convert rotation
        rel_rot = self._quat_to_repr(rel_quat, self.cfg.rotation_repr)
        current_state = torch.cat([rel_pos, rel_rot], dim=-1)

        # Apply mask
        current_state = current_state * self.validity_mask

        # Determine which envs need to update (step_counter % stride == 0)
        update_mask = (self._step_counter % self.cfg.stride) == 0

        # Update history buffer for envs that need update
        if update_mask.any():
            # Shift history and add new for updated envs
            self._history_buf[update_mask] = torch.cat(
                [current_state[update_mask].unsqueeze(1), self._history_buf[update_mask, :-1]],
                dim=1,
            )
            # Update cached feature
            self._cached_feature[update_mask] = self._history_buf[update_mask].reshape(
                -1, self._state_dim * self.cfg.num_history_obs
            )

        # Increment step counter
        self._step_counter += 1

        return self._cached_feature.clone()

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset internal state for specified environments."""
        self._step_counter[env_ids] = 0
        self._cached_feature[env_ids] = 0.0
        self._history_buf[env_ids] = 0.0


@configclass
class AggregateStrideObjectStateFeatureCfg(ObservationFeatureCfg):
    """Configuration for aggregate stride-based object state feature.

    Sums object state features for a list of objects, but only updates every 'stride' steps.

    Requires env.scene_manager and env.robot.
    """

    name: str = "aggregate_stride_object_state"
    """Name of the feature."""

    object_names: list[str] = []
    """List of object names in scene_manager.movable_objects."""

    stride: int = 10
    """Number of time steps between updates. The feature is held constant between updates."""

    num_history_obs: int = 3
    """Number of history frames to include in observation output (default 3 to match tracking config)."""

    rotation_repr: str = "tan_norm"
    """Rotation representation: 'quat', 'tan_norm', 'euler', 'rotvec'."""

    def get_dim(self) -> int:
        """Get feature dimension: position (3) + rotation."""
        from chip.env.tasks.mdp.observations.base_feature import ROTATION_DIMS

        rot_dim = ROTATION_DIMS.get(self.rotation_repr, 6)
        return (3 + rot_dim) * self.num_history_obs


class AggregateStrideObjectStateFeature(ObservationFeature):
    """Aggregate stride-based object state feature.

    Sums object state features for a list of objects, updating only every 'stride' steps.

    Requires:
        - env.scene_manager: SceneManager with the specified objects
        - env.robot: Articulation for robot pose
    """

    def __init__(self, cfg: AggregateStrideObjectStateFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: AggregateStrideObjectStateFeatureCfg = cfg

        from chip.env.tasks.mdp.observations.base_feature import ROTATION_DIMS

        # Compute state dimension per frame
        rot_dim = ROTATION_DIMS.get(self.cfg.rotation_repr, 6)
        self._state_dim = 3 + rot_dim

        # Step counter for tracking when to update
        self._step_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Cache for the stride feature
        self._cached_feature = torch.zeros(
            self.num_envs,
            self._state_dim * self.cfg.num_history_obs,
            dtype=torch.float32,
            device=self.device,
        )

        # History buffer for stride updates
        self._history_buf = torch.zeros(
            self.num_envs,
            self.cfg.num_history_obs,
            self._state_dim,
            dtype=torch.float32,
            device=self.device,
        )

    def _compute_feature(self) -> torch.Tensor:
        """Compute aggregate stride-based object state feature.

        Returns:
            torch.Tensor: Aggregate object state that updates every 'stride' steps
        """
        import chip.env.tasks.utils.math as math_utils

        scene_manager = self.env.scene_manager
        robot = self.env.robot

        # Initialize aggregators
        agg_feature = torch.zeros(self.num_envs, self._state_dim, device=self.device, dtype=torch.float32)
        agg_mask = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.bool)

        for obj_name in self.cfg.object_names:
            # Get object pose (world frame)
            obj_pos_w, obj_quat_w, mask = scene_manager.get_object_pose(obj_name)
            mask = mask.unsqueeze(-1)

            # Transform to robot local frame
            rel_pos, rel_quat = math_utils.subtract_frame_transforms(
                robot.data.root_pos_w,
                robot.data.root_quat_w,
                obj_pos_w,
                obj_quat_w,
            )

            # Convert rotation
            rel_rot = self._quat_to_repr(rel_quat, self.cfg.rotation_repr)
            current_state = torch.cat([rel_pos, rel_rot], dim=-1)

            # Aggregate
            agg_feature += current_state * mask
            agg_mask |= mask

        # Store aggregated mask
        self.validity_mask = agg_mask

        # Determine which envs need to update (step_counter % stride == 0)
        update_mask = (self._step_counter % self.cfg.stride) == 0

        # Update history buffer for envs that need update
        if update_mask.any():
            # Shift history and add new for updated envs
            self._history_buf[update_mask] = torch.cat(
                [agg_feature[update_mask].unsqueeze(1), self._history_buf[update_mask, :-1]],
                dim=1,
            )
            # Update cached feature
            self._cached_feature[update_mask] = (
                self._history_buf[update_mask].reshape(-1, self._state_dim * self.cfg.num_history_obs)
                * self.validity_mask[update_mask]
            )

        # Increment step counter
        self._step_counter += 1

        return self._cached_feature.clone()

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset internal state for specified environments."""
        self._step_counter[env_ids] = 0
        self._cached_feature[env_ids] = 0.0
        self._history_buf[env_ids] = 0.0


@configclass
class AggregateStrideObjectFutureFeatureCfg(ObservationFeatureCfg):
    """Configuration for aggregate stride-based object future feature.

    Sums object future (target pose) features for a list of objects from motion data,
    but only updates every 'stride' steps.

    Supports multiple future frames via future_frame_offsets parameter.

    Requires motion commands (env.command) to be available.
    """

    name: str = "aggregate_stride_object_future"
    """Name of the feature."""

    object_names: list[str] = []
    """List of object names in motion library."""

    stride: int = 10
    """Number of time steps between updates. The feature is held constant between updates."""

    future_frame_offsets: list[int] | None = None
    """List of frame offsets for future frames. e.g., [0, 5, 10, 20] for current + 3 future.
    If None, only the current frame (offset=0) is used."""

    privileged: bool = False
    """If True, include object velocities (lin_vel, ang_vel) in the feature."""

    def get_dim(self) -> int:
        """Get the dimension of this feature.

        Returns:
            int: Feature dimension (3 pos + 6 tan_norm ori [+ 6 vel if privileged]) * num_frames
        """
        per_frame_dim = 9  # 3 pos + 6 tan_norm
        if self.privileged:
            per_frame_dim += 6  # 3 lin_vel + 3 ang_vel
        num_frames = len(self.future_frame_offsets) if self.future_frame_offsets is not None else 1
        return per_frame_dim * num_frames


class AggregateStrideObjectFutureFeature(ObservationFeature):
    """Aggregate stride-based object future feature.

    Sums object future (target pose relative to robot anchor) features for a list of objects
    from motion data, updating only every 'stride' steps.

    Supports multiple future frames via future_frame_offsets config parameter.

    Requires: env.command (MotionCommand)

    Feature dimension per frame:
        - Position: 3 (x, y, z)
        - Orientation: 6 (tan_norm)
    """

    def __init__(self, cfg: AggregateStrideObjectFutureFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: AggregateStrideObjectFutureFeatureCfg = cfg

        # Set up future frame offsets
        if cfg.future_frame_offsets is not None:
            self._future_offsets = cfg.future_frame_offsets
        else:
            self._future_offsets = [0]  # Default: current frame only

        # Step counter for tracking when to update
        self._step_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Cache for the stride feature
        per_frame_dim = 9 if not cfg.privileged else 15  # 9 pose + 6 vel if privileged
        num_frames = len(self._future_offsets)
        self._cached_feature = torch.zeros(
            self.num_envs,
            per_frame_dim * num_frames,
            dtype=torch.float32,
            device=self.device,
        )

    def _compute_feature(self) -> torch.Tensor:
        """Compute the aggregate stride-based object future feature.

        Returns:
            torch.Tensor: Aggregate object future that updates every 'stride' steps
        """
        import chip.env.tasks.utils.math as math_utils

        command = self.env.command
        num_frames = len(self._future_offsets)
        per_frame_dim = 9 if not self.cfg.privileged else 15

        # Initialize aggregators
        agg_feature = torch.zeros(self.num_envs, num_frames, per_frame_dim, device=self.device, dtype=torch.float32)
        agg_mask = torch.zeros(self.num_envs, num_frames, 1, device=self.device, dtype=torch.bool)

        for obj_name in self.cfg.object_names:
            # Check if object exists in motion data
            if obj_name not in command.motion.root_pos_w:
                continue

            # Get future object state: (num_envs, num_frames, ...)
            state = command.get_future_state(obj_name, self._future_offsets, privileged=self.cfg.privileged)
            future_pos_w = state["pos"]
            future_quat_w = state["quat"]
            future_masks = state["mask"]

            # Current robot anchor for relative transform
            robot_anchor_pos_w = command.robot_anchor_pos_w.unsqueeze(1).expand(-1, num_frames, -1)
            robot_anchor_quat_w = command.robot_anchor_quat_w.unsqueeze(1).expand(-1, num_frames, -1)

            # Compute relative transforms for all frames
            obj_pos_b, obj_quat_b = math_utils.subtract_frame_transforms(
                robot_anchor_pos_w.reshape(-1, 3),
                robot_anchor_quat_w.reshape(-1, 4),
                future_pos_w.reshape(-1, 3),
                future_quat_w.reshape(-1, 4),
            )
            obj_pos_b = obj_pos_b.reshape(self.num_envs, num_frames, 3)
            obj_quat_b = obj_quat_b.reshape(self.num_envs, num_frames, 4)
            obj_ori_b = math_utils.tan_norm_from_quat(obj_quat_b.reshape(-1, 4)).reshape(self.num_envs, num_frames, 6)

            features = [obj_pos_b, obj_ori_b]

            if self.cfg.privileged and "lin_vel" in state:
                # Transform velocities to robot anchor frame for all frames
                future_lin_vel_w = state["lin_vel"]  # (N, T, 3)
                future_ang_vel_w = state["ang_vel"]  # (N, T, 3)
                inv_quat = math_utils.quat_inv(robot_anchor_quat_w.reshape(-1, 4))
                obj_lin_vel_b = math_utils.quat_apply(inv_quat, future_lin_vel_w.reshape(-1, 3)).reshape(
                    self.num_envs, num_frames, 3
                )
                obj_ang_vel_b = math_utils.quat_apply(inv_quat, future_ang_vel_w.reshape(-1, 3)).reshape(
                    self.num_envs, num_frames, 3
                )
                features.extend([obj_lin_vel_b, obj_ang_vel_b])

            # Object future per frame: (num_envs, num_frames, dim)
            obj_future = torch.cat(features, dim=-1)

            # Aggregate with mask: (num_envs, num_frames, 1)
            mask_float = future_masks.unsqueeze(-1).float()
            agg_feature += obj_future * mask_float
            agg_mask |= future_masks.unsqueeze(-1)

        # Store aggregated mask (valid if any object in any frame is valid)
        self.validity_mask = agg_mask.any(dim=1)

        # Flatten: (num_envs, num_frames * dim)
        current_agg_future = agg_feature.reshape(self.num_envs, -1)

        # Determine which envs need to update (step_counter % stride == 0)
        update_mask = (self._step_counter % self.cfg.stride) == 0

        # Update cached feature for envs that need update
        if update_mask.any():
            self._cached_feature[update_mask] = current_agg_future[update_mask]

        # Increment step counter
        self._step_counter += 1

        return self._cached_feature.clone()

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset internal state for specified environments.

        Args:
            env_ids: Environment indices to reset
        """
        self._step_counter[env_ids] = 0
        self._cached_feature[env_ids] = 0.0
