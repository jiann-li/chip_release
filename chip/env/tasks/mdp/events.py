from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import DirectRLEnv, ManagerBasedEnv


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """Randomize joint defaults that may differ from the URDF because of calibration errors."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # save nominal value for export
    asset.data.default_joint_pos_nominal = torch.clone(asset.data.default_joint_pos[0])

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # resolve joint indices
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)  # for optimization purposes
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if pos_distribution_params is not None:
        pos = asset.data.default_joint_pos.to(asset.device).clone()
        pos = _randomize_prop_by_op(
            pos, pos_distribution_params, env_ids, joint_ids, operation=operation, distribution=distribution
        )[env_ids][:, joint_ids]

        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        asset.data.default_joint_pos[env_ids, joint_ids] = pos


def randomize_depth_camera_extrinsics(
    env: DirectRLEnv,
    env_ids: torch.Tensor | None,
) -> None:
    """Sample and apply per-environment camera-mount deltas at reset.

    The event is a no-op when the environment has no enabled depth-camera rig or
    when its extrinsic randomization configuration is disabled.
    """
    depth_camera = None
    depth_camera_cfg = getattr(env.cfg, "depth_camera", None)
    if depth_camera_cfg is not None:
        depth_camera = env.scene.sensors.get(depth_camera_cfg.primary_sensor_name)
    if depth_camera is None:
        # Compatibility for environments that have not moved the rig into scene.sensors yet.
        depth_camera = getattr(env, "depth_camera_rig", None)
    if depth_camera is None or not depth_camera.cfg.extrinsic_dr.enabled:
        return

    if env_ids is None:
        resolved_env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    elif isinstance(env_ids, slice):
        resolved_env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    elif isinstance(env_ids, torch.Tensor):
        resolved_env_ids = env_ids.to(device=env.device, dtype=torch.long).flatten()
    else:
        resolved_env_ids = torch.tensor(env_ids, device=env.device, dtype=torch.long).flatten()
    if resolved_env_ids.numel() == 0:
        return

    extrinsic_dr_cfg = depth_camera.cfg.extrinsic_dr
    position_bounds = torch.tensor(
        [extrinsic_dr_cfg.position_ranges_m[axis] for axis in ("x", "y", "z")],
        device=env.device,
        dtype=torch.float32,
    )
    rotation_bounds = torch.tensor(
        [extrinsic_dr_cfg.rotation_ranges_rad[axis] for axis in ("roll", "pitch", "yaw")],
        device=env.device,
        dtype=torch.float32,
    )
    sample_shape = (resolved_env_ids.numel(), 3)
    position_offsets = position_bounds[:, 0] + torch.rand(sample_shape, device=env.device) * (
        position_bounds[:, 1] - position_bounds[:, 0]
    )
    rotation_offsets = rotation_bounds[:, 0] + torch.rand(sample_shape, device=env.device) * (
        rotation_bounds[:, 1] - rotation_bounds[:, 0]
    )
    orientation_offsets = math_utils.quat_from_euler_xyz(*rotation_offsets.unbind(dim=-1))
    depth_camera.set_extrinsic_offsets(resolved_env_ids, position_offsets, orientation_offsets)
