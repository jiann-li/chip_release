"""Base classes for observation features.

This module provides the abstract base class for observation features that can be
composed into an ObservationManager. Features access the environment directly.
"""

from abc import ABC, abstractmethod
from dataclasses import MISSING
from math import prod

import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass

import chip.env.tasks.utils.math as math_utils

# Rotation representation dimensions
ROTATION_DIMS = {"quat": 4, "tan_norm": 6, "euler": 3, "rotvec": 3, "yaw": 1}


@configclass
class ObservationFeatureCfg:
    """Base configuration for observation features."""

    enabled: bool = True
    """Whether this feature is enabled."""

    name: str = MISSING
    """Name of the feature for logging/debugging."""

    rollout_storage_dtype: str | None = None
    """Optional dtype used only when storing this feature in an on-policy rollout buffer.

    The feature itself and the environment observation remain in their native dtype.
    Supported values are defined by the learning-side experience buffer.
    """

    mask_prob: float = 0.0
    """Probability of masking this feature (setting to zero)."""

    visualize: bool = True
    """Whether to enable visualization for this feature when debug_vis is on.
    If False, set_debug_vis and visualize will be skipped for this feature."""

    visualizer_cfg: VisualizationMarkersCfg | None = None
    """Configuration for the visualizer."""

    def get_dim(self) -> int | list[int]:
        """Get the scalar dimension or per-environment tensor shape."""
        raise NotImplementedError

    def get_numel(self) -> int:
        """Get the number of scalar values in this feature."""
        feature_shape = self.get_dim()
        return feature_shape if isinstance(feature_shape, int) else prod(feature_shape)


class ObservationFeature(ABC):
    """Base class for observation features with direct environment access.

    Each observation feature extracts specific information from the environment
    and returns it as a tensor that can be used for policy input or conditioning.

    Features access the environment directly via self.env, without requiring
    intermediate data providers or tight coupling to specific command systems.
    """

    def __init__(self, cfg: ObservationFeatureCfg, env: DirectRLEnv, owner_task=None):
        """Initialize the observation feature.

        Args:
            cfg: Configuration for this feature
            env: Reference to the environment
            owner_task: Optional reference to the task that owns this feature's
                        ObservationManager. Used for task-specific data access.
        """
        self.cfg = cfg
        self.env = env
        self.owner_task = owner_task
        self.device = env.device
        self.num_envs = env.num_envs
        self.mask = torch.ones(self.num_envs, 1, device=self.device)
        self.validity_mask = torch.ones(self.num_envs, 1, device=self.device, dtype=torch.bool)
        self._visualizer: VisualizationMarkers | None = None

    def compute(self) -> torch.Tensor:
        """Compute the feature tensor.

        Note: Random masking is handled by ObservationManager, not here.
        This method computes the raw feature and updates validity_mask.

        Returns:
            torch.Tensor: Feature tensor of shape (num_envs, ...)
        """
        feature = self._compute_feature()

        # Copy validity_mask to mask (random masking done by ObservationManager)
        self.mask = self.validity_mask.clone()

        return feature

    @abstractmethod
    def _compute_feature(self) -> torch.Tensor:
        """Compute the raw feature tensor.

        Returns:
            torch.Tensor: Feature tensor of shape (num_envs, ...)
        """
        pass

    def get_dim(self) -> int | list[int]:
        """Get the scalar dimension or per-environment tensor shape."""
        return self.cfg.get_dim()

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset internal state for specified environments.

        Override in subclasses that maintain internal state (e.g., history buffers).
        Default implementation does nothing.

        Args:
            env_ids: Environment indices to reset
        """
        pass

    def set_debug_vis(self, enabled: bool):
        """Set debug visualization state.

        Args:
            enabled: Whether to enable debug visualization
        """
        # Skip if visualization is disabled for this feature
        if not self.cfg.visualize:
            return

        if self.cfg.visualizer_cfg is None:
            return

        if enabled:
            if self._visualizer is None:
                self._visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
            self._visualizer.set_visibility(True)
        else:
            if self._visualizer is not None:
                self._visualizer.set_visibility(False)

    def visualize(self):
        """Visualize the feature using the configured visualizer."""
        # Skip if visualization is disabled for this feature
        if not self.cfg.visualize:
            return

        if self._visualizer is not None:
            self._visualize_impl(self._visualizer)

    def _visualize_impl(self, visualizer: VisualizationMarkers):
        """Implementation of visualization. Override in subclasses.

        Args:
            visualizer: The visualizer instance to use.
        """
        pass

    # =========================================================================
    # Helper methods for coordinate transforms
    # =========================================================================

    def _transform_pose_to_local(self, pos_w: torch.Tensor, quat_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform world pose to robot local frame.

        Args:
            pos_w: Position in world frame [N, 3]
            quat_w: Quaternion in world frame [N, 4]

        Returns:
            tuple[torch.Tensor, torch.Tensor]: (local position, local quaternion)
        """
        anchor_pos, anchor_quat = self._get_anchor_pose()

        # Position
        pos_diff = pos_w - anchor_pos
        local_pos = math_utils.quat_apply(math_utils.quat_inv(anchor_quat), pos_diff)

        # Rotation
        local_quat = math_utils.quat_mul(math_utils.quat_inv(anchor_quat), quat_w)

        return local_pos, local_quat

    def _transform_pose_to_heading_frame(
        self, pos_w: torch.Tensor, quat_w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform world pose to robot heading frame (yaw-only).

        This keeps the pose in the horizontal plane by only considering the
        robot's yaw rotation, ignoring pitch and roll.

        Args:
            pos_w: Position in world frame [N, 3]
            quat_w: Quaternion in world frame [N, 4]

        Returns:
            tuple[torch.Tensor, torch.Tensor]: (local position, local quaternion)
        """
        anchor_pos, anchor_quat = self._get_anchor_pose()

        # Extract heading quaternion (yaw-only)
        heading_quat = math_utils.yaw_quat(anchor_quat)

        # Position: transform using heading frame
        pos_diff = pos_w - anchor_pos
        local_pos = math_utils.quat_apply(math_utils.quat_inv(heading_quat), pos_diff)

        # Rotation: relative to heading frame
        local_quat = math_utils.quat_mul(math_utils.quat_inv(heading_quat), quat_w)

        return local_pos, local_quat

    def _quat_to_repr(self, quat: torch.Tensor, repr_type: str) -> torch.Tensor:
        """Convert quaternion to desired rotation representation.

        Args:
            quat: Quaternion [N, 4]
            repr_type: Rotation representation type

        Returns:
            torch.Tensor: Rotation in specified representation
        """
        if repr_type == "quat":
            return quat
        elif repr_type == "tan_norm":
            return math_utils.tan_norm_from_quat(quat)
        elif repr_type == "euler":
            return math_utils.euler_xyz_from_quat(quat)
        elif repr_type == "rotvec":
            return math_utils.axis_angle_from_quat(quat)
        elif repr_type == "heading":
            # Extract yaw and return [cos, sin]
            euler = math_utils.euler_xyz_from_quat(quat)
            yaw = euler[..., 2]
            return torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
        else:
            raise ValueError(f"Unsupported rotation representation: {repr_type}")
