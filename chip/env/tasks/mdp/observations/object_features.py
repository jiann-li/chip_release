"""Object-related observation features.

This module provides observation features for objects in the scene,
including object state, estimated state with noise, IG features, and BPS features.

These features require:
- env.scene_manager: SceneManager with movable_objects
- env.robot: Articulation for robot state
- env.state_estimator: StateEstimator (for estimated features)
"""

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import SPHERE_MARKER_CFG
from isaaclab.utils import configclass

import chip.env.tasks.utils.math as math_utils
from chip.env.tasks.mdp.observations.base_feature import (
    ROTATION_DIMS,
    ObservationFeature,
    ObservationFeatureCfg,
)


@configclass
class ObjectStateFeatureCfg(ObservationFeatureCfg):
    """Configuration for object state feature (clean state).

    Provides object pose relative to robot root in local frame.
    Requires env.scene_manager and env.robot.
    """

    name: str = "object_state"
    """Name of the feature."""

    object_name: str = ""
    """Name of the object in scene_manager.movable_objects."""

    num_history_buf: int = 5
    """Number of history frames to store in buffer."""

    num_history_obs: int = 1
    """Number of history frames to include in observation output."""

    rotation_repr: str = "tan_norm"
    """Rotation representation: 'quat', 'tan_norm', 'euler', 'rotvec'."""

    include_mask: bool = True
    """Whether to include object visibility mask in output."""

    visualizer_cfg = SPHERE_MARKER_CFG.replace(prim_path="/Visuals/Observations/object_state")
    visualizer_cfg.markers["sphere"].scale = (0.1, 0.1, 0.1)
    visualizer_cfg.markers["sphere"].visual_material.diffuse_color = (0.0, 0.0, 1.0)
    """Configuration for the visualizer."""

    def get_dim(self) -> int:
        """Get feature dimension: position (3) + rotation."""
        rot_dim = ROTATION_DIMS.get(self.rotation_repr, 6)
        return (3 + rot_dim) * self.num_history_obs


class ObjectStateFeature(ObservationFeature):
    """Object state feature providing clean relative pose.

    This feature computes the object's pose relative to the robot root frame.
    The history buffer is maintained internally and updated each compute() call.

    Requires:
        - env.scene_manager: SceneManager with the specified object
        - env.robot: Articulation for robot pose

    Feature dimension: (3 + rot_dim) * num_history_obs
    """

    def __init__(self, cfg: ObjectStateFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: ObjectStateFeatureCfg = cfg

        # Compute state dimension per frame
        rot_dim = ROTATION_DIMS.get(self.cfg.rotation_repr, 6)
        self._state_dim = 3 + rot_dim

        # Initialize history buffer (larger than output for potential future use)
        self._history_buf = torch.zeros(
            self.num_envs,
            self.cfg.num_history_buf,
            self._state_dim,
            dtype=torch.float32,
            device=self.device,
        )

    def _compute_feature(self) -> torch.Tensor:
        """Compute object state feature.

        Returns:
            torch.Tensor: Flattened object state history (num_envs, feature_dim)
        """
        scene_manager = self.env.scene_manager
        robot = self.env.robot

        # Get object pose (world frame)
        obj_pos_w, obj_quat_w, mask = scene_manager.get_object_pose(self.cfg.object_name)

        # Store validity mask
        self.validity_mask = mask.unsqueeze(-1).bool()

        # Transform to robot local frame
        rel_pos, rel_quat = math_utils.subtract_frame_transforms(
            robot.data.root_pos_w,
            robot.data.root_quat_w,
            obj_pos_w,
            obj_quat_w,
        )

        # Convert rotation to desired representation
        rel_rot = self._quat_to_repr(rel_quat, self.cfg.rotation_repr)

        # Current state
        current_state = torch.cat([rel_pos, rel_rot], dim=-1)

        # Update history buffer (shift and add new)
        self._history_buf = torch.cat(
            [current_state.unsqueeze(1), self._history_buf[:, :-1]],
            dim=1,
        )

        # Store for visualization
        self.debug_obj_pos_w = obj_pos_w.clone()
        self.debug_obj_quat_w = obj_quat_w.clone()

        # Return only num_history_obs frames, masked by validity
        return self._history_buf[:, : self.cfg.num_history_obs].reshape(self.num_envs, -1) * self.validity_mask

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset history buffer for specified environments.

        Args:
            env_ids: Environment indices to reset
        """
        self._history_buf[env_ids] = 0.0

    def _visualize_impl(self, visualizer: VisualizationMarkers):
        """Visualize object position."""
        if not hasattr(self, "debug_obj_pos_w"):
            return

        scales = (
            torch.tensor(visualizer.cfg.markers["sphere"].scale, device=self.device)
            .unsqueeze(0)
            .repeat(self.num_envs, 1)
        )
        scales = scales * self.validity_mask
        visualizer.visualize(self.debug_obj_pos_w, self.debug_obj_quat_w, scales=scales)


@configclass
class AggregateObjectStateFeatureCfg(ObservationFeatureCfg):
    """Configuration for aggregate object state feature.

    Sums features and masks for a list of objects.
    """

    name: str = "aggregate_object_state"
    """Name of the feature."""

    object_names: list[str] = []
    """List of object names in scene_manager.movable_objects."""

    num_history_buf: int = 5
    """Number of history frames to store in buffer."""

    num_history_obs: int = 1
    """Number of history frames to include in observation output."""

    rotation_repr: str = "tan_norm"
    """Rotation representation: 'quat', 'tan_norm', 'euler', 'rotvec'."""

    visualizer_cfg = SPHERE_MARKER_CFG.replace(prim_path="/Visuals/Observations/aggregate_object_state")
    visualizer_cfg.markers["sphere"].scale = (0.1, 0.1, 0.1)
    visualizer_cfg.markers["sphere"].visual_material.diffuse_color = (0.0, 1.0, 0.0)
    """Configuration for the visualizer."""

    def get_dim(self) -> int:
        """Get feature dimension: position (3) + rotation."""
        rot_dim = ROTATION_DIMS.get(self.rotation_repr, 6)
        return (3 + rot_dim) * self.num_history_obs


class AggregateObjectStateFeature(ObservationFeature):
    """Aggregate object state feature.

    Sums features and masks for a list of objects.

    Requires:
        - env.scene_manager: SceneManager with the specified objects
        - env.robot: Articulation for robot pose
    """

    def __init__(self, cfg: AggregateObjectStateFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: AggregateObjectStateFeatureCfg = cfg

        # Compute state dimension per frame
        rot_dim = ROTATION_DIMS.get(self.cfg.rotation_repr, 6)
        self._state_dim = 3 + rot_dim

        # Initialize history buffer
        self._history_buf = torch.zeros(
            self.num_envs,
            self.cfg.num_history_buf,
            self._state_dim,
            dtype=torch.float32,
            device=self.device,
        )

    def _compute_feature(self) -> torch.Tensor:
        """Compute aggregate object state feature.

        Returns:
            torch.Tensor: Flattened aggregate object state history (num_envs, feature_dim)
        """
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
            agg_mask += mask

        # Store aggregated mask
        self.validity_mask = agg_mask

        # Update history buffer
        self._history_buf = torch.cat(
            [agg_feature.unsqueeze(1), self._history_buf[:, :-1]],
            dim=1,
        )

        # Return masked history (using boolean mask to avoid scaling data)
        return self._history_buf[:, : self.cfg.num_history_obs].reshape(self.num_envs, -1) * self.validity_mask

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset history buffer for specified environments."""
        self._history_buf[env_ids] = 0.0

    def _visualize_impl(self, visualizer: VisualizationMarkers):
        """Visualize aggregate not supported directly."""
        pass


@configclass
class ObjectStateEstimatedFeatureCfg(ObservationFeatureCfg):
    """Configuration for estimated object state feature (with noise).

    Provides object pose relative to robot root, both with estimation noise.
    Requires env.scene_manager, env.robot, and env.state_estimator.
    """

    name: str = "object_state_est"
    """Name of the feature."""

    object_name: str = ""
    """Name of the object in scene_manager.movable_objects."""

    num_history_buf: int = 5
    """Number of history frames to store in buffer."""

    num_history_obs: int = 1
    """Number of history frames to include in observation output."""

    rotation_repr: str = "tan_norm"
    """Rotation representation: 'quat', 'tan_norm', 'euler', 'rotvec'."""

    visualizer_cfg = SPHERE_MARKER_CFG.replace(prim_path="/Visuals/Observations/object_state_est")
    visualizer_cfg.markers["sphere"].scale = (0.08, 0.08, 0.08)
    visualizer_cfg.markers["sphere"].visual_material.diffuse_color = (0.5, 0.5, 1.0)
    """Configuration for the visualizer."""

    def get_dim(self) -> int:
        """Get feature dimension: position (3) + rotation."""
        rot_dim = ROTATION_DIMS.get(self.rotation_repr, 6)
        return (3 + rot_dim) * self.num_history_obs


class ObjectStateEstimatedFeature(ObservationFeature):
    """Estimated object state feature with noise injection.

    This feature computes the object's pose relative to the robot root frame,
    with both poses affected by estimation noise from the state estimator.

    Requires:
        - env.scene_manager: SceneManager with the specified object
        - env.robot: Articulation for robot pose
        - env.state_estimator: StateEstimator for noisy poses

    Feature dimension: (3 + rot_dim) * num_history_obs
    """

    def __init__(self, cfg: ObjectStateEstimatedFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: ObjectStateEstimatedFeatureCfg = cfg

        # Compute state dimension per frame
        rot_dim = ROTATION_DIMS.get(self.cfg.rotation_repr, 6)
        self._state_dim = 3 + rot_dim

        # Initialize history buffer (larger than output for potential future use)
        self._history_buf = torch.zeros(
            self.num_envs,
            self.cfg.num_history_buf,
            self._state_dim,
            dtype=torch.float32,
            device=self.device,
        )

    def _compute_feature(self) -> torch.Tensor:
        """Compute estimated object state feature.

        Returns:
            torch.Tensor: Flattened estimated object state history (num_envs, feature_dim)
        """
        scene_manager = self.env.scene_manager
        robot = self.env.robot
        state_estimator = self.env.state_estimator

        # Get clean object pose (world frame)
        obj_pos_w, obj_quat_w, mask = scene_manager.get_object_pose(self.cfg.object_name)

        # Store validity mask
        self.validity_mask = mask.unsqueeze(-1).bool()

        # Get noisy robot pose
        noisy_root_pos, noisy_root_quat = state_estimator.get_robot_pose(
            robot.data.root_pos_w,
            robot.data.root_quat_w,
        )

        # Get noisy object pose
        noisy_obj_pos, noisy_obj_quat = state_estimator.get_object_pose(
            self.cfg.object_name,
            obj_pos_w,
            obj_quat_w,
        )

        # Transform to noisy robot local frame
        rel_pos, rel_quat = math_utils.subtract_frame_transforms(
            noisy_root_pos,
            noisy_root_quat,
            noisy_obj_pos,
            noisy_obj_quat,
        )

        # Convert rotation to desired representation
        rel_rot = self._quat_to_repr(rel_quat, self.cfg.rotation_repr)

        # Current state
        current_state = torch.cat([rel_pos, rel_rot], dim=-1)

        # Update history buffer
        self._history_buf = torch.cat(
            [current_state.unsqueeze(1), self._history_buf[:, :-1]],
            dim=1,
        )

        # Store for visualization
        self.debug_obj_pos_w = noisy_obj_pos.clone()
        self.debug_obj_quat_w = noisy_obj_quat.clone()

        # Return only num_history_obs frames, masked by validity
        return self._history_buf[:, : self.cfg.num_history_obs].reshape(self.num_envs, -1) * self.validity_mask

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset history buffer for specified environments.

        Args:
            env_ids: Environment indices to reset
        """
        self._history_buf[env_ids] = 0.0

    def _visualize_impl(self, visualizer: VisualizationMarkers):
        """Visualize estimated object position."""
        if not hasattr(self, "debug_obj_pos_w"):
            return

        scales = (
            torch.tensor(visualizer.cfg.markers["sphere"].scale, device=self.device)
            .unsqueeze(0)
            .repeat(self.num_envs, 1)
        )
        scales = scales * self.validity_mask
        visualizer.visualize(self.debug_obj_pos_w, self.debug_obj_quat_w, scales=scales)


@configclass
class ObjectIGFeatureCfg(ObservationFeatureCfg):
    """Configuration for Interaction Geometry (IG) feature.

    Computes IG features between robot body parts and object surface points.
    Requires env.scene_manager and env.robot.
    """

    name: str = "object_ig"
    """Name of the feature."""

    object_name: str = ""
    """Name of the object in scene_manager.movable_objects."""

    body_indices: list[int] | None = None
    """Robot body indices to compute IG for. None means use scene_manager config."""

    num_bodies: int = 32
    """Number of bodies for IG computation. Used for dimension calculation.
    Should match len(body_indices) if specified, or scene_manager.cfg.ig_body_indices,
    or robot.num_bodies."""

    def get_dim(self) -> int:
        """Get feature dimension: num_bodies * 3."""
        return self.num_bodies * 3


class ObjectIGFeature(ObservationFeature):
    """Interaction Geometry (IG) feature for object interaction.

    Computes IG features between robot body parts and the nearest points
    on the object surface. Features are expressed in heading frame.

    IG(d) = (d / |d|) * exp(-5 * |d|)

    Requires:
        - env.scene_manager: SceneManager with the specified object and IG enabled
        - env.robot: Articulation for body positions

    Feature dimension: num_bodies * 3
    """

    def __init__(self, cfg: ObjectIGFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: ObjectIGFeatureCfg = cfg

        # Determine body indices
        if self.cfg.body_indices is not None:
            self._body_indices = self.cfg.body_indices
        elif env.scene_manager.cfg.ig_body_indices is not None:
            self._body_indices = env.scene_manager.cfg.ig_body_indices
        else:
            self._body_indices = list(range(env.robot.num_bodies))

    def get_dim(self) -> int:
        """Get the dimension of this feature."""
        return len(self._body_indices) * 3

    def _compute_feature(self) -> torch.Tensor:
        """Compute IG feature.

        Returns:
            torch.Tensor: IG features (num_envs, num_bodies * 3)
        """
        scene_manager = self.env.scene_manager
        robot = self.env.robot

        # Get object visibility mask
        _, _, mask = scene_manager.get_object_pose(self.cfg.object_name)
        self.validity_mask = mask.unsqueeze(-1).bool()

        # Compute IG features using scene_manager
        ig_features = scene_manager.compute_ig(
            body_pos_w=robot.data.body_pos_w,
            root_rot_w=robot.data.root_quat_w,
            object_name=self.cfg.object_name,
        )

        return ig_features * self.validity_mask


@configclass
class AggregateObjectIGFeatureCfg(ObservationFeatureCfg):
    """Configuration for aggregate character-object relational feature.

    Sums IG features for a list of objects.
    """

    name: str = "aggregate_object_ig"
    """Name of the feature."""

    object_names: list[str] = []
    """List of object names in scene_manager.movable_objects."""

    body_indices: list[int] | None = None
    """Robot body indices to compute IG for. None means use scene_manager config."""

    num_bodies: int = 32
    """Number of bodies for IG computation. Used for dimension calculation."""

    def get_dim(self) -> int:
        """Get feature dimension: num_bodies * 3."""
        return self.num_bodies * 3


class AggregateObjectIGFeature(ObservationFeature):
    """Aggregate character-object relational feature.

    Sums IG features for a list of objects. Feature = d_heading * mask

    Requires:
        - env.scene_manager: SceneManager with the specified objects
        - env.robot: Articulation for body positions
    """

    def __init__(self, cfg: AggregateObjectIGFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: AggregateObjectIGFeatureCfg = cfg

        # Determine body indices
        if self.cfg.body_indices is not None:
            self._body_indices = self.cfg.body_indices
        elif env.scene_manager.cfg.ig_body_indices is not None:
            self._body_indices = env.scene_manager.cfg.ig_body_indices
        else:
            self._body_indices = list(range(env.robot.num_bodies))

    def get_dim(self) -> int:
        """Get the dimension of this feature."""
        return len(self._body_indices) * 3

    def _compute_feature(self) -> torch.Tensor:
        """Compute aggregate relational feature.

        Returns:
            torch.Tensor: Aggregate relational features (num_envs, num_bodies * 3)
        """
        scene_manager = self.env.scene_manager
        robot = self.env.robot

        # Initialize aggregators
        feature_dim = self.get_dim()
        agg_feature = torch.zeros(self.num_envs, feature_dim, device=self.device, dtype=torch.float32)
        agg_mask = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.bool)

        for obj_name in self.cfg.object_names:
            # Get object visibility mask
            _, _, mask = scene_manager.get_object_pose(obj_name)
            mask = mask.unsqueeze(-1)

            # Compute features using scene_manager
            ig_features = scene_manager.compute_ig(
                body_pos_w=robot.data.body_pos_w,
                root_rot_w=robot.data.root_quat_w,
                object_name=obj_name,
            )

            agg_feature += ig_features * mask
            agg_mask += mask

        self.validity_mask = agg_mask
        return agg_feature * self.validity_mask


@configclass
class ObjectBPSFeatureCfg(ObservationFeatureCfg):
    """Configuration for Basis Point Set (BPS) feature.

    Computes BPS distances from basis points to nearest object surface points.
    Requires env.scene_manager.
    """

    name: str = "object_bps"
    """Name of the feature."""

    object_name: str = ""
    """Name of the object in scene_manager.movable_objects."""

    num_points: int = 256
    """Number of BPS points. Should match scene_manager.cfg.bps_num_points."""

    bps_mode: str = "robot_centric"
    """Mode for BPS feature: 'robot_centric' (default) or 'object_shape'.
    - robot_centric: BPS origin is robot root, measures distance to object surface.
      Encodes object shape and proximity relative to robot.
    - object_shape: BPS origin is object root, measures distance to object surface.
      Encodes pure object shape (invariant to pose).
    """

    visualizer_cfg = SPHERE_MARKER_CFG.replace(prim_path="/Visuals/Observations/object_bps")
    visualizer_cfg.markers["sphere"].radius = 0.02
    visualizer_cfg.markers["sphere"].visual_material.diffuse_color = (1.0, 0.0, 0.0)
    """Configuration for the visualizer."""

    def get_dim(self) -> int:
        """Get feature dimension: num_points."""
        return self.num_points


class ObjectBPSFeature(ObservationFeature):
    """Basis Point Set (BPS) feature for object representation.

    Computes distances from a fixed set of basis points (in robot frame)
    to the nearest points on the object surface.

    Requires:
        - env.scene_manager: SceneManager with the specified object and BPS enabled
        - env.robot: Articulation for root pose

    Feature dimension: num_bps_points
    """

    def __init__(self, cfg: ObjectBPSFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: ObjectBPSFeatureCfg = cfg
        self._cached_bps_feature: torch.Tensor | None = None
        self._visualizers: list[VisualizationMarkers] = []

    def get_dim(self) -> int:
        """Get the dimension of this feature."""
        return self.cfg.num_points

    def _compute_feature(self) -> torch.Tensor:
        """Compute BPS feature.

        Returns:
            torch.Tensor: BPS distances (num_envs, num_bps_points)
        """
        scene_manager = self.env.scene_manager
        robot = self.env.robot

        # Get object visibility mask
        obj_pos_w, obj_quat_w, mask = scene_manager.get_object_pose(self.cfg.object_name)
        self.validity_mask = mask.unsqueeze(-1).bool()

        # Cache for visualization (All Envs)
        self._debug_root_pos = robot.data.root_pos_w.clone()
        self._debug_root_quat = robot.data.root_quat_w.clone()
        self._debug_obj_pos = obj_pos_w.clone()
        self._debug_obj_quat = obj_quat_w.clone()

        if self.cfg.bps_mode == "object_shape":
            # Encodes pure object shape (distance from BPS in object frame to object mesh)
            # This is constant per object type if scale is uniform.
            if self._cached_bps_feature is None:
                # Access cached local points directly to avoid unnecessary transforms
                if self.cfg.object_name not in scene_manager._mesh_local_points:
                    # Callback to force caching if not already done (though typically done in init)
                    scene_manager._presample_object_meshes()

                mesh_points_local = scene_manager._mesh_local_points[self.cfg.object_name]  # (P, 3)
                bps_points_local = scene_manager.bps_points  # (M, 3)

                # Compute distances in local frame
                # (M, 1, 3) - (1, P, 3) broadcast
                # But use cdist for efficiency: (1, M, 3) vs (1, P, 3) -> (1, M, P) distance matrix
                dists = torch.cdist(bps_points_local.unsqueeze(0), mesh_points_local.unsqueeze(0))  # (1, M, P)
                self._cached_bps_feature = torch.min(dists, dim=2).values  # (1, M)

            # Expand to all environments (N, M)
            bps_features = self._cached_bps_feature.expand(self.num_envs, -1)

        else:
            # Default: robot_centric (BPS on robot -> dist to object)
            bps_features = scene_manager.compute_bps(
                root_pos_w=robot.data.root_pos_w,
                root_rot_w=robot.data.root_quat_w,
                object_name=self.cfg.object_name,
                bps_points_local=scene_manager.bps_points,
            )

        # Cache feature values for visualization
        self._debug_bps_dists = bps_features.clone()

        return bps_features * self.validity_mask

    def set_debug_vis(self, enabled: bool):
        """Set debug visualization state.

        Overrides base method to handle multiple visualizers for colored bins.
        Uses 16 bins with a jet colormap for smooth color gradient.
        """
        # Skip if visualization is disabled for this feature
        if not self.cfg.visualize:
            return

        if self.cfg.visualizer_cfg is None:
            return

        if enabled:
            if not self._visualizers:
                # Create 16 bins with reversed jet colormap (red -> yellow -> green -> cyan -> blue)
                # Red = close (0m), Blue = far (1.5m+)
                num_bins = 16
                colors = []
                for i in range(num_bins):
                    t = 1.0 - i / (num_bins - 1)  # Reverse: 1 to 0
                    # Jet colormap approximation (reversed)
                    if t < 0.25:
                        r, g, b = 0.0, 4 * t, 1.0
                    elif t < 0.5:
                        r, g, b = 0.0, 1.0, 1.0 - 4 * (t - 0.25)
                    elif t < 0.75:
                        r, g, b = 4 * (t - 0.5), 1.0, 0.0
                    else:
                        r, g, b = 1.0, 1.0 - 4 * (t - 0.75), 0.0
                    colors.append((r, g, b))

                base_cfg = self.cfg.visualizer_cfg
                for i, color in enumerate(colors):
                    # Use unique prim path for each bin
                    cfg = base_cfg.replace(prim_path=f"{base_cfg.prim_path}/bin_{i}")
                    cfg.markers["sphere"].visual_material.diffuse_color = color
                    self._visualizers.append(VisualizationMarkers(cfg))

            for vis in self._visualizers:
                vis.set_visibility(True)
        else:
            for vis in self._visualizers:
                vis.set_visibility(False)

    def visualize(self):
        """Visualize the BPS points with distance-based coloring.

        Overrides base method to handle custom visualization logic.
        Visualizes all environments.
        """
        # Skip if visualization is disabled for this feature
        if not self.cfg.visualize:
            return

        if not self._visualizers or not hasattr(self, "_debug_bps_dists"):
            return

        # 1. Compute World Points for All Envs
        bps_points_local = self.env.scene_manager.bps_points  # (M, 3)
        num_bps = bps_points_local.shape[0]

        if self.cfg.bps_mode == "object_shape":
            # BPS is in object frame
            pos = self._debug_obj_pos  # (N, 3)
            quat = self._debug_obj_quat  # (N, 4)
        else:
            # BPS is in robot root frame
            pos = self._debug_root_pos  # (N, 3)
            quat = self._debug_root_quat  # (N, 4)

        # Expand quat to (num_envs, num_bps, 4)
        quat_expanded = quat.unsqueeze(1).expand(-1, num_bps, -1).reshape(-1, 4)

        # Expand local points to (num_envs, num_bps, 3)
        points_local_expanded = bps_points_local.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 3)

        # Transform to world frame: P_w = q * P_l + pos
        points_w = math_utils.quat_apply(quat_expanded, points_local_expanded)

        # Add position offset (broadcast (N, 3) -> (N, M, 3) -> (N*M, 3))
        pos_expanded = pos.unsqueeze(1).expand(-1, num_bps, -1).reshape(-1, 3)
        points_w += pos_expanded

        # Flatten dists
        dists = self._debug_bps_dists.reshape(-1)  # (N*M,)

        # Base mask for invalid environments
        base_mask = self.validity_mask.view(-1).repeat_interleave(num_bps).float()

        # 2. Binning based on distances (16 bins, 0 to 1.5m range)
        # Last bin includes all points >= max_dist (shown in blue)
        num_bins = 16
        max_dist = 1.5
        bin_edges = [i * max_dist / num_bins for i in range(num_bins + 1)]

        # 3. Visualize each bin using scales to mask
        for i in range(num_bins):
            if i == num_bins - 1:
                # Last bin includes everything >= last edge (blue for far points)
                bin_mask = (dists >= bin_edges[i]).float()
            else:
                # Each bin is [edge_i, edge_{i+1})
                bin_mask = ((dists >= bin_edges[i]) & (dists < bin_edges[i + 1])).float()
            # Combine with validity mask
            scales = torch.ones_like(points_w) * bin_mask.unsqueeze(-1) * base_mask.unsqueeze(-1)
            self._visualizers[i].visualize(points_w, scales=scales)


@configclass
class AggregateObjectBPSFeatureCfg(ObservationFeatureCfg):
    """Configuration for aggregate Basis Point Set (BPS) feature.

    Sums BPS features for a list of objects.
    """

    name: str = "aggregate_object_bps"
    """Name of the feature."""

    object_names: list[str] = []
    """List of object names in scene_manager.movable_objects."""

    num_points: int = 256
    """Number of BPS points. Should match scene_manager.cfg.bps_num_points."""

    bps_mode: str = "robot_centric"
    """Mode for BPS feature: 'robot_centric' (default) or 'object_shape'.
    - robot_centric: BPS origin is robot root, measures distance to object surface.
      Encodes object shape and proximity relative to robot.
    - object_shape: BPS origin is object root, measures distance to object surface.
      Encodes pure object shape (invariant to pose).
    """

    def get_dim(self) -> int:
        """Get feature dimension: num_points."""
        return self.num_points


class AggregateObjectBPSFeature(ObservationFeature):
    """Aggregate Basis Point Set (BPS) feature for object representation.

    Sums BPS features for a list of objects.

    Requires:
        - env.scene_manager: SceneManager with the specified objects
        - env.robot: Articulation for root pose
    """

    def __init__(self, cfg: AggregateObjectBPSFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: AggregateObjectBPSFeatureCfg = cfg
        self._cached_bps_features: dict[str, torch.Tensor] = {}

    def get_dim(self) -> int:
        """Get the dimension of this feature."""
        return self.cfg.num_points

    def _compute_feature(self) -> torch.Tensor:
        """Compute aggregate BPS feature.

        Returns:
            torch.Tensor: Aggregate BPS distances (num_envs, num_bps_points)
        """
        scene_manager = self.env.scene_manager
        robot = self.env.robot

        # Initialize aggregators
        feature_dim = self.get_dim()
        agg_feature = torch.zeros(self.num_envs, feature_dim, device=self.device, dtype=torch.float32)
        agg_mask = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.bool)

        for obj_name in self.cfg.object_names:
            # Get object visibility mask
            _, _, mask = scene_manager.get_object_pose(obj_name)
            mask = mask.unsqueeze(-1)

            if self.cfg.bps_mode == "object_shape":
                # Encodes pure object shape (distance from BPS in object frame to object mesh)
                # This is constant per object type if scale is uniform.
                if obj_name not in self._cached_bps_features:
                    # Access cached local points directly to avoid unnecessary transforms
                    if obj_name not in scene_manager._mesh_local_points:
                        # Callback to force caching if not already done (though typically done in init)
                        scene_manager._presample_object_meshes()

                    mesh_points_local = scene_manager._mesh_local_points[obj_name]  # (P, 3)
                    bps_points_local = scene_manager.bps_points  # (M, 3)

                    # Compute distances in local frame
                    dists = torch.cdist(bps_points_local.unsqueeze(0), mesh_points_local.unsqueeze(0))  # (1, M, P)
                    self._cached_bps_features[obj_name] = torch.min(dists, dim=2).values  # (1, M)

                # Expand to all environments (N, M)
                bps_features = self._cached_bps_features[obj_name].expand(self.num_envs, -1)

            else:
                # Default: robot_centric (BPS on robot -> dist to object)
                bps_features = scene_manager.compute_bps(
                    root_pos_w=robot.data.root_pos_w,
                    root_rot_w=robot.data.root_quat_w,
                    object_name=obj_name,
                    bps_points_local=scene_manager.bps_points,
                )

            agg_feature += bps_features * mask
            agg_mask += mask

        self.validity_mask = agg_mask
        return agg_feature * self.validity_mask


@configclass
class AggregateObjectTargetLocationFeatureCfg(ObservationFeatureCfg):
    """Configuration for aggregate object target location feature.

    Sums target location features for a list of objects.
    Target location is the object's position relative to the robot root,
    optionally including orientation and distance.
    """

    name: str = "aggregate_object_target_location"
    """Name of the feature."""

    object_names: list[str] = []
    """List of object names in scene_manager.movable_objects."""

    include_z: bool = True
    """Whether to include object height (z-axis)."""

    include_orientation: bool = True
    """Whether to include object rotation."""

    include_distance: bool = False
    """Whether to include scalar distance to each object."""

    rotation_repr: str = "tan_norm"
    """Rotation representation: 'quat', 'tan_norm', 'euler', 'rotvec'."""

    scale: float = 1.0
    """Scale factor for positions."""

    max_obs_distance: float = -1.0
    """Maximum distance for observation clipping [m]. -1 disables clipping."""

    def get_dim(self) -> int:
        """Get feature dimension."""
        rot_dim = ROTATION_DIMS.get(self.rotation_repr, 6)
        dim = 3  # Position
        if self.include_orientation:
            dim += rot_dim
        if self.include_distance:
            dim += 1
        return dim


class AggregateObjectTargetLocationFeature(ObservationFeature):
    """Aggregate object target location feature.

    Sums target location features for a list of objects.
    Feature = (pos + [rot] + [dist]) * mask

    Requires:
        - env.scene_manager: SceneManager with the specified objects
        - env.robot: Articulation for robot pose
    """

    def __init__(self, cfg: AggregateObjectTargetLocationFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg: AggregateObjectTargetLocationFeatureCfg = cfg

    def get_dim(self) -> int:
        """Get the dimension of this feature."""
        return self.cfg.get_dim()

    def _compute_feature(self) -> torch.Tensor:
        """Compute aggregate object target location feature.

        Returns:
            torch.Tensor: Aggregate features (num_envs, feature_dim)
        """
        scene_manager = self.env.scene_manager
        robot = self.env.robot

        # Initialize aggregators
        feature_dim = self.get_dim()
        agg_feature = torch.zeros(self.num_envs, feature_dim, device=self.device, dtype=torch.float32)
        agg_mask = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.bool)

        for obj_name in self.cfg.object_names:
            # Get object pose (world frame)
            obj_pos_w, obj_quat_w, mask = scene_manager.get_object_pose(obj_name)
            mask = mask.unsqueeze(-1)

            # Transform to robot local frame
            # Note: Using robot root frame as reference, similar to ObjectStateFeature
            rel_pos, rel_quat = math_utils.subtract_frame_transforms(
                robot.data.root_pos_w,
                robot.data.root_quat_w,
                obj_pos_w,
                obj_quat_w,
            )

            # Clip position if max_obs_distance is set
            if self.cfg.max_obs_distance > 0:
                dist = torch.norm(rel_pos, dim=-1, keepdim=True)
                clip_mask = dist > self.cfg.max_obs_distance
                clip_scale = torch.where(
                    clip_mask,
                    self.cfg.max_obs_distance / (dist + 1e-8),
                    torch.ones_like(dist),
                )
                rel_pos = rel_pos * clip_scale

            # Apply scale
            rel_pos = rel_pos * self.cfg.scale

            # Feature components
            features = []

            # Position
            pos_feat = rel_pos.clone()
            if not self.cfg.include_z:
                pos_feat[..., 2] = 0.0
            features.append(pos_feat)

            # Orientation
            if self.cfg.include_orientation:
                rot_repr = self._quat_to_repr(rel_quat, self.cfg.rotation_repr)
                features.append(rot_repr)

            # Distance
            if self.cfg.include_distance:
                dist = torch.norm(rel_pos, dim=-1, keepdim=True)
                features.append(dist)

            current_feature = torch.cat(features, dim=-1)

            # Aggregate
            agg_feature += current_feature * mask
            agg_mask += mask

        self.validity_mask = agg_mask
        return agg_feature * self.validity_mask
