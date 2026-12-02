"""State estimator for simulating noisy robot/object state observations.

This module provides a StateEstimator class that simulates noisy state estimation
for robots and objects, with caching to ensure consistent noise within a timestep.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

import chip.env.tasks.utils.math as math_utils


@dataclass
class EstimatorNoiseCfg:
    """Configuration for state estimator noise."""

    pos_std: float = 0.0
    """Position noise standard deviation (meters)."""

    rot_std: float = 0.0
    """Rotation noise standard deviation (radians, applied as Euler angles)."""

    enabled: bool = True
    """Whether noise injection is enabled."""


class StateEstimator:
    """Simulates noisy state estimation for robot and objects.

    Caches noisy observations within a single timestep to ensure consistency.
    Call `step()` at the beginning of each physics step to refresh the cache.

    Example:
        >>> estimator = StateEstimator(robot_cfg, object_cfg, num_envs, device)
        >>>
        >>> # In _post_physics_step:
        >>> estimator.step()  # Clear cache, regenerate noise
        >>>
        >>> # Get noisy robot pose (same noise if called multiple times in same step)
        >>> noisy_pos, noisy_quat = estimator.get_robot_pose(true_pos, true_quat)
        >>>
        >>> # Get noisy object pose
        >>> noisy_obj_pos, noisy_obj_quat = estimator.get_object_pose("cube", obj_pos, obj_quat)
    """

    def __init__(
        self,
        robot_cfg: EstimatorNoiseCfg,
        object_cfg: EstimatorNoiseCfg,
        num_envs: int,
        device: torch.device,
    ):
        """Initialize the state estimator.

        Args:
            robot_cfg: Noise configuration for robot state estimation.
            object_cfg: Noise configuration for object state estimation.
            num_envs: Number of parallel environments.
            device: Torch device for tensor operations.
        """
        self.robot_cfg = robot_cfg
        self.object_cfg = object_cfg
        self.num_envs = num_envs
        self.device = device

        # Cache for current timestep (ensures same noise for multiple accesses)
        self._robot_pose_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._object_pose_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

        # Pre-generated noise tensors for current timestep
        self._robot_pos_noise: Optional[torch.Tensor] = None
        self._robot_rot_noise_quat: Optional[torch.Tensor] = None
        self._object_pos_noise: Dict[str, torch.Tensor] = {}
        self._object_rot_noise_quat: Dict[str, torch.Tensor] = {}

    def step(self) -> None:
        """Start new timestep - clear cache and regenerate noise.

        Call this at the beginning of each physics step (e.g., in _post_physics_step).
        """
        # Clear caches
        self._robot_pose_cache = None
        self._object_pose_cache.clear()

        # Pre-generate robot noise for this timestep
        if self.robot_cfg.enabled and self.robot_cfg.pos_std > 0:
            self._robot_pos_noise = torch.randn(self.num_envs, 3, device=self.device) * self.robot_cfg.pos_std
        else:
            self._robot_pos_noise = None

        if self.robot_cfg.enabled and self.robot_cfg.rot_std > 0:
            self._robot_rot_noise_quat = self._sample_rotation_noise(self.robot_cfg.rot_std)
        else:
            self._robot_rot_noise_quat = None

        # Clear object noise (will be generated lazily on first access)
        self._object_pos_noise.clear()
        self._object_rot_noise_quat.clear()

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset estimator state for specific environments.

        Args:
            env_ids: Indices of environments to reset.

        Note:
            For simple Gaussian noise, there's no persistent state to reset.
            This is a hook for future extensions (e.g., OU noise with drift).
        """
        # Clear cache to force regeneration on next access
        self._robot_pose_cache = None
        self._object_pose_cache.clear()

    def get_robot_pose(
        self,
        true_pos: torch.Tensor,
        true_quat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get noisy robot pose estimate.

        Returns cached result if called multiple times in the same timestep.

        Args:
            true_pos: Ground truth position [num_envs, 3]
            true_quat: Ground truth quaternion [num_envs, 4] (wxyz order)

        Returns:
            Tuple of (noisy_pos, noisy_quat)
        """
        # Return cached result if available
        if self._robot_pose_cache is not None:
            return self._robot_pose_cache

        # No noise case
        if not self.robot_cfg.enabled:
            self._robot_pose_cache = (true_pos, true_quat)
            return self._robot_pose_cache

        # Apply position noise
        if self._robot_pos_noise is not None:
            noisy_pos = true_pos + self._robot_pos_noise
        else:
            noisy_pos = true_pos

        # Apply rotation noise
        if self._robot_rot_noise_quat is not None:
            noisy_quat = math_utils.quat_mul(true_quat, self._robot_rot_noise_quat)
        else:
            noisy_quat = true_quat

        self._robot_pose_cache = (noisy_pos, noisy_quat)
        return self._robot_pose_cache

    def get_object_pose(
        self,
        obj_name: str,
        true_pos: torch.Tensor,
        true_quat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get noisy object pose estimate.

        Returns cached result if called multiple times in the same timestep.

        Args:
            obj_name: Name of the object (used as cache key).
            true_pos: Ground truth position [num_envs, 3]
            true_quat: Ground truth quaternion [num_envs, 4] (wxyz order)

        Returns:
            Tuple of (noisy_pos, noisy_quat)
        """
        # Return cached result if available
        if obj_name in self._object_pose_cache:
            return self._object_pose_cache[obj_name]

        # No noise case
        if not self.object_cfg.enabled:
            self._object_pose_cache[obj_name] = (true_pos, true_quat)
            return self._object_pose_cache[obj_name]

        # Generate noise for this object (lazy initialization)
        if obj_name not in self._object_pos_noise:
            if self.object_cfg.pos_std > 0:
                self._object_pos_noise[obj_name] = (
                    torch.randn(self.num_envs, 3, device=self.device) * self.object_cfg.pos_std
                )
            if self.object_cfg.rot_std > 0:
                self._object_rot_noise_quat[obj_name] = self._sample_rotation_noise(self.object_cfg.rot_std)

        # Apply position noise
        if obj_name in self._object_pos_noise:
            noisy_pos = true_pos + self._object_pos_noise[obj_name]
        else:
            noisy_pos = true_pos

        # Apply rotation noise
        if obj_name in self._object_rot_noise_quat:
            noisy_quat = math_utils.quat_mul(true_quat, self._object_rot_noise_quat[obj_name])
        else:
            noisy_quat = true_quat

        self._object_pose_cache[obj_name] = (noisy_pos, noisy_quat)
        return self._object_pose_cache[obj_name]

    def _sample_rotation_noise(self, rot_std: float) -> torch.Tensor:
        """Sample rotation noise as quaternion from Gaussian Euler angles.

        Args:
            rot_std: Standard deviation for Euler angle noise (radians).

        Returns:
            Quaternion tensor [num_envs, 4] representing the rotation noise.
        """
        euler_noise = torch.randn(self.num_envs, 3, device=self.device) * rot_std
        return math_utils.quat_from_euler_xyz(euler_noise[:, 0], euler_noise[:, 1], euler_noise[:, 2])
