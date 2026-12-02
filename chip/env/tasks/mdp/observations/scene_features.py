"""Terrain-based observation features.

This module provides observation features related to terrain,
including local heightmaps around the robot.
"""

import isaaclab.sim as sim_utils
import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass

import chip.env.tasks.utils.math as math_utils
from chip.env.tasks.mdp.observations.base_feature import ObservationFeature, ObservationFeatureCfg


@configclass
class MotionHeightmapFeatureCfg(ObservationFeatureCfg):
    """Configuration for motion-based local heightmap feature.

    Requires motion commands (env.command) to be available.
    """

    name: str = "local_heightmap"
    """Name of the feature."""

    grid_size: tuple[float, float] = (1.6, 1.6)
    """Size of the grid in meters (width, height)."""

    grid_resolution: float = 0.1
    """Resolution of the grid in meters per pixel."""

    scale: float = 0.8
    """Vertical scale factor for height values."""

    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Offset of the grid center relative to the robot root (x, y, z)."""

    # Augmentation settings
    noise_std: float = 0.0
    """Standard deviation of Gaussian noise added to heightmap values."""

    dropout_prob: float = 0.0
    """Probability of dropping out a height value (setting to dropout_value)."""

    dropout_value: float = -1.0
    """Value to set when a height value is dropped out."""

    vertical_bias_range: tuple[float, float] = (0.0, 0.0)
    """Range [min, max] for random vertical bias added to the whole heightmap per step."""

    num_points: int = int(grid_size[0] / grid_resolution) * int(grid_size[1] / grid_resolution)

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Observations/heightmap",
        markers={
            f"point_{i}": sim_utils.SphereCfg(
                radius=0.01,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            )
            for i in range(num_points)
        },
    )
    """Configuration for the visualizer."""

    def get_dim(self) -> int:
        num_x = int(self.grid_size[0] / self.grid_resolution)
        num_y = int(self.grid_size[1] / self.grid_resolution)
        return num_x * num_y


class MotionHeightmapFeature(ObservationFeature):
    """Motion-based local heightmap around the robot.

    This feature provides a grid of height values from motion data via
    env.command.local_heightmaps. The grid is aligned with robot heading.

    Requires: env.command (MotionCommand)

    Feature dimension: (grid_width / resolution) * (grid_height / resolution)
    """

    def __init__(self, cfg: MotionHeightmapFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: MotionHeightmapFeatureCfg = cfg

        # Pre-calculate local grid coordinates
        num_x = int(self.cfg.grid_size[0] / self.cfg.grid_resolution)
        num_y = int(self.cfg.grid_size[1] / self.cfg.grid_resolution)

        x = torch.linspace(-self.cfg.grid_size[0] / 2, self.cfg.grid_size[0] / 2, num_x, device=self.device)
        y = torch.linspace(-self.cfg.grid_size[1] / 2, self.cfg.grid_size[1] / 2, num_y, device=self.device)

        grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")

        # Flatten and apply offset
        self.local_grid_x = grid_x.flatten() + self.cfg.offset[0]
        self.local_grid_y = grid_y.flatten() + self.cfg.offset[1]

    def _compute_feature(self) -> torch.Tensor:
        """Compute local heightmap feature.

        Returns:
            torch.Tensor: Flattened heightmap (num_envs, feature_dim)
        """
        command = self.env.command
        asset_name = command.cfg.asset_name

        # Get heightmap from motion command
        heightmap = command.local_heightmaps.get(asset_name)

        heightmap = heightmap.reshape(self.num_envs, -1) * self.cfg.scale

        # auto offset
        offset = (
            command.anchor_pos_w[:, 2:3] - self.env.terrain.env_origins[:, 2:3] + heightmap.min(dim=1, keepdim=True)[0]
        )

        heightmap = heightmap - offset + self.cfg.offset[2]

        # Apply Augmentations
        if self.cfg.noise_std > 0.0:
            heightmap += torch.randn_like(heightmap) * self.cfg.noise_std

        if self.cfg.dropout_prob > 0.0:
            dropout_mask = torch.rand_like(heightmap) < self.cfg.dropout_prob
            heightmap[dropout_mask] = self.cfg.dropout_value

        if self.cfg.vertical_bias_range[0] != 0.0 or self.cfg.vertical_bias_range[1] != 0.0:
            bias = (
                torch.rand(self.num_envs, 1, device=self.device)
                * (self.cfg.vertical_bias_range[1] - self.cfg.vertical_bias_range[0])
                + self.cfg.vertical_bias_range[0]
            )
            heightmap += bias

        # Apply motion validity mask (zero out heightmaps for motions without valid heightmap data)
        validity_mask = command.local_heightmaps_masks.get(asset_name)
        if validity_mask is not None:
            self.validity_mask = validity_mask.unsqueeze(-1).bool()  # (num_envs, 1)
        else:
            self.validity_mask = torch.ones(self.num_envs, 1, device=self.device, dtype=torch.bool)

        # Store for visualization
        self.debug_heightmap = heightmap.clone()

        return heightmap

    def _visualize_impl(self, visualizer: VisualizationMarkers):
        """Visualize heightmap as point cloud."""
        if not hasattr(self, "debug_heightmap"):
            return

        command = self.env.command

        # self.debug_heightmap: (num_envs, num_points)

        # 1. Construct local points (num_envs, num_points, 3)
        local_points = torch.zeros(self.num_envs, self.cfg.num_points, 3, device=self.device)
        local_points[..., 0] = self.local_grid_x
        local_points[..., 1] = self.local_grid_y
        local_points[..., 2] = self.debug_heightmap

        # 2. Transform to world frame
        # Use robot heading frame
        robot_pos = command.robot_anchor_pos_w
        robot_quat = command.robot_anchor_quat_w
        heading_quat = math_utils.yaw_quat(robot_quat)

        # Rotate
        # Expand quat to (num_envs, num_points, 4)
        heading_quat_expanded = heading_quat.unsqueeze(1).expand(-1, self.cfg.num_points, -1)

        # Apply rotation
        flat_points = local_points.reshape(-1, 3)
        flat_quat = heading_quat_expanded.reshape(-1, 4)

        rotated_points = math_utils.quat_apply(flat_quat, flat_points)

        # Translate
        # Expand robot pos to (num_envs, num_points, 3) -> flattened
        robot_pos_expanded = robot_pos.unsqueeze(1).expand(-1, self.cfg.num_points, -1).reshape(-1, 3)

        world_points = rotated_points + robot_pos_expanded

        # Reshape back to (num_envs, num_points, 3)
        world_points = world_points.view(self.num_envs * self.cfg.num_points, 3)

        # Use combined mask (validity + random) for visualization
        visualizer.visualize(
            world_points,
            scales=torch.ones_like(world_points) * 2 * self.mask.repeat_interleave(self.cfg.num_points, dim=0),
        )


# =============================================================================
# Scene Heightmap Feature
# =============================================================================


@configclass
class SceneHeightmapFeatureCfg(ObservationFeatureCfg):
    """Configuration for scene-based local heightmap feature.

    This feature samples heightmap from scene_manager's occupancy grids.
    """

    name: str = "local_heightmap"
    """Name of the feature."""

    grid_size: tuple[float, float] = (1.6, 1.6)
    """Size of the grid in meters (width, height)."""

    grid_resolution: float = 0.1
    """Resolution of the grid in meters per pixel."""

    scale: float = 1.0
    """Vertical scale factor for height values."""

    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Offset of the grid center relative to the robot root (x, y, z)."""

    use_estimated_robot_pose: bool = False
    """Whether to sample the heightmap using the noisy state-estimator robot pose."""

    noise_std: float = 0.0
    """Standard deviation of Gaussian noise added to heightmap values."""

    dropout_prob: float = 0.0
    """Probability of dropping out a height value (setting to dropout_value)."""

    dropout_value: float = -1.0
    """Value to set when a height value is dropped out."""

    vertical_bias_range: tuple[float, float] = (0.0, 0.0)
    """Range [min, max] for random vertical bias added to the whole heightmap per step."""

    augment_only_when_training: bool = True
    """Whether to apply noise/dropout/bias only while training."""

    num_points: int = int(grid_size[0] / grid_resolution) * int(grid_size[1] / grid_resolution)

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Observations/local_heightmap",
        markers={
            f"point_{i}": sim_utils.SphereCfg(
                radius=0.01,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            )
            for i in range(num_points)
        },
    )
    """Configuration for the visualizer."""

    def get_dim(self) -> int:
        num_x = int(self.grid_size[0] / self.grid_resolution)
        num_y = int(self.grid_size[1] / self.grid_resolution)
        return num_x * num_y


class SceneHeightmapFeature(ObservationFeature):
    """Local heightmap from scene manager.

    This feature provides a grid of height values relative to the robot's root height.
    The grid is aligned with the robot's heading (yaw).

    Differs from LocalHeightmapFeature:
    - Uses scene_manager.sample_local_heightmap() instead of motion commands
    - Works with scene-based tasks like SceneNavigationTask

    Feature dimension: (grid_width / resolution) * (grid_height / resolution)
    """

    def __init__(self, cfg: SceneHeightmapFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: SceneHeightmapFeatureCfg = cfg

        # Pre-calculate local grid coordinates
        num_x = int(self.cfg.grid_size[0] / self.cfg.grid_resolution)
        num_y = int(self.cfg.grid_size[1] / self.cfg.grid_resolution)
        self.num_points = num_x * num_y

        # Store for visualization
        self.global_points = torch.zeros(self.num_envs, self.num_points, 3, device=self.device)
        self.local_heightmap = torch.zeros(self.num_envs, self.num_points, device=self.device)

    def _compute_feature(self) -> torch.Tensor:
        """Compute local heightmap from scene manager.

        Returns:
            torch.Tensor: Flattened heightmap (num_envs, feature_dim)
        """
        # Get robot pose
        root_pos_w = self.env.robot.data.root_pos_w
        root_quat_w = self.env.robot.data.root_quat_w

        if self.cfg.use_estimated_robot_pose and hasattr(self.env, "state_estimator"):
            root_pos_w, root_quat_w = self.env.state_estimator.get_robot_pose(root_pos_w, root_quat_w)

        # Sample heightmap from scene manager
        heightmap, global_points, _ = self.env.scene_manager.sample_local_heightmap(
            root_pos_w=root_pos_w,
            root_quat_w=root_quat_w,
            grid_size=self.cfg.grid_size,
            grid_res=self.cfg.grid_resolution,
            offset=self.cfg.offset,
        )

        # Store for visualization
        self.global_points = global_points
        self.local_heightmap = heightmap.clone()

        heightmap = heightmap * self.cfg.scale

        is_training = getattr(self.env.scene, "training", True)
        apply_aug = is_training or not self.cfg.augment_only_when_training

        if apply_aug:
            if self.cfg.noise_std > 0.0:
                heightmap = heightmap + torch.randn_like(heightmap) * self.cfg.noise_std

            if self.cfg.dropout_prob > 0.0:
                dropout_mask = torch.rand_like(heightmap) < self.cfg.dropout_prob
                heightmap = heightmap.clone()
                heightmap[dropout_mask] = self.cfg.dropout_value

            if self.cfg.vertical_bias_range[0] != 0.0 or self.cfg.vertical_bias_range[1] != 0.0:
                bias = (
                    torch.rand(self.num_envs, 1, device=self.device)
                    * (self.cfg.vertical_bias_range[1] - self.cfg.vertical_bias_range[0])
                    + self.cfg.vertical_bias_range[0]
                )
                heightmap = heightmap + bias

        self.validity_mask = torch.ones(self.num_envs, 1, device=self.device, dtype=torch.bool)

        return heightmap

    def _visualize_impl(self, visualizer: VisualizationMarkers) -> None:
        """Visualize the heightmap points."""
        # global_points: (num_envs, num_points, 3) - XY positions in world frame
        # local_heightmap: (num_envs, num_points) - Z heights relative to robot
        # Add heights to get full 3D world positions
        points_w = self.global_points.clone()
        points_w[..., 2] += self.local_heightmap

        # Flatten to (num_envs * num_points, 3) for visualizer
        flat_points = points_w.view(self.num_envs * self.num_points, 3)

        # Use mask for visibility scaling
        scales = torch.ones_like(flat_points) * 2 * self.mask.repeat_interleave(self.num_points, dim=0)

        visualizer.visualize(flat_points, scales=scales)
