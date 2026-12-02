"""Velocity-based observation features.

This module provides observation features related to velocity commands,
including local linear velocity and angular velocity.
"""

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import GREEN_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass

import chip.env.tasks.utils.math as math_utils
from chip.env.tasks.mdp.observations.base_feature import ObservationFeature, ObservationFeatureCfg


@configclass
class MotionVelocityFeatureCfg(ObservationFeatureCfg):
    """Configuration for motion-based velocity command feature.

    Requires motion commands (env.command) to be available.

    Feature format: [v_x, v_y, ω_yaw] in heading frame
    - v_x: forward velocity (along heading direction)
    - v_y: lateral velocity (perpendicular to heading)
    - ω_yaw: yaw angular velocity (turn rate)
    """

    name: str = "local_linear_velocity"
    """Name of the feature."""

    scale: float = 1.0
    """Scale factor for velocity."""

    future_frame_offset: int = 0
    """Number of frames into the future to look for the target velocity."""

    window_size: int = 1
    """Size of the sliding window to average the target velocity."""

    include_yaw_vel: bool = True
    """Whether to include yaw angular velocity as the 3rd component."""

    visualizer_cfg = GREEN_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/Observations/velocity")
    visualizer_cfg.markers["arrow"].scale = (0.2, 0.2, 0.5)
    """Configuration for the visualizer."""

    def get_dim(self) -> int:
        return 3


@configclass
class TaskVelocityCommandFeatureCfg(ObservationFeatureCfg):
    """Configuration for task-defined velocity command feature.

    This feature reads velocity commands from task buffers.
    The task must set:
    - task.command_lin_vel_b: (num_envs, 2) or (num_envs, 3) linear velocity in base frame
    - task.command_ang_vel_b: (num_envs, 1) or (num_envs, 3) angular velocity (yaw) in base frame
    """

    name: str = "velocity_command"
    """Name of the feature."""

    task_name: str = ""
    """Name of the task to get command from. If empty, uses owner task or first active task."""

    include_lin_vel: bool = True
    include_ang_vel: bool = True
    scale_lin: float = 1.0
    scale_ang: float = 1.0

    visualizer_cfg = GREEN_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/Observations/velocity_command")
    visualizer_cfg.markers["arrow"].scale = (0.2, 0.2, 0.5)

    def get_dim(self) -> int:
        dim = 0
        if self.include_lin_vel:
            dim += 3  # Always Pad to 3 for xyz linear vel
        if self.include_ang_vel:
            dim += 3  # Always Pad to 3 for rpy angular vel (or just yaw)
        # Note: standard velocity command obs is often just [vx, vy, w_yaw] (3 dims total).
        # But here let's stick to 3D vectors per component to be safe, or just 3 dim total?
        # MotionVelocityFeature uses 3 dims total [vx, vy, w_yaw].
        # Let's align with that for consistency if possible, or make it configurable.
        # But MotionVelocityFeature returns exactly 3.
        return 3


class TaskVelocityCommandFeature(ObservationFeature):
    """Task-defined velocity command: [v_x, v_y, ω_yaw].

    Reads from task.command_lin_vel_b and task.command_ang_vel_b.
    """

    def __init__(self, cfg: TaskVelocityCommandFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: TaskVelocityCommandFeatureCfg = cfg
        self._task = None

    def _get_task(self):
        """Get the task instance to read commands from."""
        # 1. Owner task
        if self.owner_task is not None:
            if hasattr(self.owner_task, "command_lin_vel_b") or hasattr(self.owner_task, "command_ang_vel_b"):
                return self.owner_task

        # 2. Search in task manager
        if hasattr(self.env, "task_manager"):
            # If name specified
            if self.cfg.task_name:
                return self.env.task_manager.get_task(self.cfg.task_name)

            # Search for first task with command attributes
            for task in self.env.task_manager.tasks:
                if hasattr(task, "command_lin_vel_b") or hasattr(task, "command_ang_vel_b"):
                    return task

        # 3. Check env itself
        if hasattr(self.env, "command_lin_vel_b"):
            return self.env

        return None

    def _compute_feature(self) -> torch.Tensor:
        """Compute velocity command [v_x, v_y, ω_yaw]."""
        if self._task is None:
            self._task = self._get_task()

        if self._task is None:
            return torch.zeros(self.num_envs, 3, device=self.device)

        # Get linear velocity (expecting 2D or 3D in base frame)
        lin_vel = torch.zeros(self.num_envs, 2, device=self.device)
        if hasattr(self._task, "command_lin_vel_b") and self.cfg.include_lin_vel:
            val = self._task.command_lin_vel_b
            if val.shape[1] >= 2:
                lin_vel = val[:, :2] * self.cfg.scale_lin

        # Get angular velocity (expecting 1D yaw or 3D vector)
        ang_vel = torch.zeros(self.num_envs, 1, device=self.device)
        if hasattr(self._task, "command_ang_vel_b") and self.cfg.include_ang_vel:
            val = self._task.command_ang_vel_b
            if val.dim() == 1:
                ang_vel = val.unsqueeze(-1) * self.cfg.scale_ang
            elif val.shape[1] == 1:
                ang_vel = val * self.cfg.scale_ang
            elif val.shape[1] >= 3:
                # Assume z is yaw
                ang_vel = val[:, 2:3] * self.cfg.scale_ang

        # Store for visualization (transform to world frame if possible)
        if hasattr(self.env, "robot"):
            robot_quat = self.env.robot.data.root_quat_w
            lin_vel_w = math_utils.quat_apply(
                robot_quat, torch.cat([lin_vel, torch.zeros_like(lin_vel[:, :1])], dim=-1)
            )
            self.debug_lin_vel_w = lin_vel_w.clone()

        return torch.cat([lin_vel, ang_vel], dim=-1)

    def _visualize_impl(self, visualizer: VisualizationMarkers):
        """Visualize velocity command as an arrow."""
        if not hasattr(self, "debug_lin_vel_w"):
            return

        if not hasattr(self.env, "robot"):
            return

        vel = self.debug_lin_vel_w.clone()
        vel[..., 2] = 0.0

        pos = self.env.robot.data.root_pos_w.clone()
        pos[..., 2] += 1.0

        norm = torch.norm(vel, dim=-1, keepdim=True)
        mask = norm.squeeze(-1) > 0.1

        quat = torch.zeros(self.num_envs, 4, device=self.device)
        quat[..., 0] = 1.0

        if mask.any():
            dir = vel[mask] / norm[mask]

            dir_x = dir[..., 0]
            dir_y = dir[..., 1]
            dir_z = dir[..., 2]

            q_w = 1.0 + dir_x
            q_x = torch.zeros_like(dir_x)
            q_y = -dir_z
            q_z = dir_y

            q = torch.stack([q_w, q_x, q_y, q_z], dim=-1)

            anti_parallel = q_w < 1e-6
            if anti_parallel.any():
                q[anti_parallel] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)

            q = torch.nn.functional.normalize(q, dim=-1)
            quat[mask] = q

        scales = torch.ones(self.num_envs, 3, device=self.device)
        scales[..., 0] = norm.squeeze(-1)
        scales *= mask.unsqueeze(-1)

        if hasattr(self, "mask"):
            scales = scales * self.mask

        visualizer.visualize(pos, quat, scales=scales)


class MotionVelocityFeature(ObservationFeature):
    """Motion-based target velocity command in heading frame: [v_x, v_y, ω_yaw].

    This feature extracts the target velocity from motion data via env.command
    and transforms it to the robot's heading frame (yaw-only rotation).

    Requires: env.command (MotionCommand)

    - v_x: forward velocity along heading direction
    - v_y: lateral velocity perpendicular to heading
    - ω_yaw: yaw angular velocity (turn rate around vertical axis)

    Feature dimension: 3
    """

    def __init__(self, cfg: MotionVelocityFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: MotionVelocityFeatureCfg = cfg

    def _compute_feature(self) -> torch.Tensor:
        """Compute local velocity command in heading frame.

        Returns:
            torch.Tensor: Velocity command [v_x, v_y, ω_yaw] (num_envs, 3)
        """
        # Access motion command from env
        command = self.env.command

        # Get current time steps
        current_time_steps = command.time_steps
        motion_length = len(command.motion)

        # Calculate window indices
        start_offset = self.cfg.future_frame_offset
        end_offset = start_offset + self.cfg.window_size

        # Collect velocities over the window
        lin_velocities = []
        ang_velocities = []
        for i in range(start_offset, end_offset):
            # Compute time step with wrapping
            target_time_steps = (current_time_steps + i) % motion_length

            # Get linear velocity from motion data (world frame)
            lin_vel = command.motion.body_lin_vel_w[command.cfg.asset_name][
                target_time_steps, command.motion_anchor_body_index
            ]
            # Get angular velocity from motion data (world frame)
            ang_vel = command.motion.body_ang_vel_w[command.cfg.asset_name][
                target_time_steps, command.motion_anchor_body_index
            ]
            lin_velocities.append(lin_vel)
            ang_velocities.append(ang_vel)

        # Average velocities over window
        avg_lin_vel_w = torch.stack(lin_velocities, dim=0).mean(dim=0)  # [N, 3]
        avg_ang_vel_w = torch.stack(ang_velocities, dim=0).mean(dim=0)  # [N, 3]

        # Store for visualization
        self.debug_lin_vel_w = avg_lin_vel_w.clone()
        self.debug_ang_vel_w = avg_ang_vel_w.clone()

        # Extract heading quaternion (yaw-only) from robot orientation
        robot_quat = command.robot_anchor_quat_w
        heading_quat = math_utils.yaw_quat(robot_quat)

        # Transform linear velocity to heading frame (horizontal plane)
        lin_vel_heading = math_utils.quat_apply(math_utils.quat_inv(heading_quat), avg_lin_vel_w)

        # Get yaw rate (z-component of angular velocity in world frame)
        # For roughly upright robot, world z ≈ vertical, so this is the turn rate
        yaw_rate = avg_ang_vel_w[..., 2:3]  # [N, 1]

        # Compose velocity command: [v_x, v_y, ω_yaw]
        if self.cfg.include_yaw_vel:
            local_vel = torch.cat([lin_vel_heading[..., :2], yaw_rate], dim=-1)
        else:
            local_vel = torch.cat([lin_vel_heading[..., :2], torch.zeros_like(yaw_rate)], dim=-1)

        return local_vel * self.cfg.scale

    def _visualize_impl(self, visualizer: VisualizationMarkers):
        """Visualize velocity as an arrow."""
        if not hasattr(self, "debug_lin_vel_w"):
            return

        command = self.env.command
        vel = self.debug_lin_vel_w.clone()
        # Only keep xy components for visualization
        vel[..., 2] = 0.0

        pos = command.robot_anchor_pos_w.clone()
        # Lift arrow slightly above robot
        pos[..., 2] += 1.0

        # Calculate orientation to align X-axis with velocity
        norm = torch.norm(vel, dim=-1, keepdim=True)
        mask = norm.squeeze(-1) > 0.1

        # Default orientation (identity: w=1, x=0, y=0, z=0)
        quat = torch.zeros(self.num_envs, 4, device=self.device)
        quat[..., 0] = 1.0

        if mask.any():
            # Normalized direction
            dir = vel[mask] / norm[mask]

            # We want to rotate X-axis (1, 0, 0) to dir
            # q_w = 1 + dot(u, v) = 1 + dir.x
            # q_xyz = cross(u, v) = (0, -dir.z, dir.y)

            dir_x = dir[..., 0]
            dir_y = dir[..., 1]
            dir_z = dir[..., 2]

            # Construct quaternion (w, x, y, z)
            q_w = 1.0 + dir_x
            q_x = torch.zeros_like(dir_x)
            q_y = -dir_z
            q_z = dir_y

            q = torch.stack([q_w, q_x, q_y, q_z], dim=-1)

            # Handle anti-parallel case (dir.x approx -1)
            # If 1 + dir.x is close to 0, we have a singularity.
            # Rotate 180 deg around Z axis: (0, 0, 0, 1) -> w=0, z=1
            anti_parallel = q_w < 1e-6
            if anti_parallel.any():
                # For anti-parallel, use rotation around Z axis
                # q = [0, 0, 0, 1] (w, x, y, z) -> 180 deg around Z
                q[anti_parallel] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)

            # Normalize
            q = torch.nn.functional.normalize(q, dim=-1)

            quat[mask] = q

        # Scale arrow length by velocity magnitude
        # Arrow marker is usually unit length along X
        scales = torch.ones(self.num_envs, 3, device=self.device)
        scales[..., 0] = norm.squeeze(-1)
        scales *= mask.unsqueeze(-1)

        if hasattr(self, "mask"):
            scales = scales * self.mask

        visualizer.visualize(pos, quat, scales=scales)
