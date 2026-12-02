from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from chip.env.tasks.unitree_g1.unitree_g1_base_env import UnitreeG1Env


@configclass
class AdaptiveCameraControllerCfg:
    """Configuration for an occlusion-avoidance controller layered on ViewerCfg.

    The base camera behavior still comes from `ViewerCfg`. This controller only
    rotates the eye position around the current ViewerCfg look-at point when the
    line of sight becomes blocked.
    """

    enabled: bool = False

    orbit_candidate_angles_deg: tuple[float, ...] = (0.0, 30.0, -30.0, 55.0, -55.0, 85.0, -85.0, 120.0, -120.0, 180.0)
    return_to_preferred_deg_per_step: float = 3.0
    block_confirm_frames: int = 3
    clear_confirm_frames: int = 8
    switch_cooldown_frames: int = 6

    ray_num_samples: int = 40
    occlusion_start_offset: float = 0.35
    occlusion_end_offset: float = 0.15
    occlusion_height_buffer: float = 0.05
    view_change_smoothing: float = 0.5

    debug_print: bool = False


class AdaptiveCameraController:
    """Adaptive viewport camera controller for the Isaac Lab viewer camera."""

    def __init__(self, cfg: AdaptiveCameraControllerCfg, env: UnitreeG1Env):
        self.cfg = cfg
        self.env = env
        self.device = env.device

        self._current_orbit_angle_deg = 0.0
        self._blocked_frame_count = 0
        self._clear_frame_count = 0
        self._switch_cooldown = 0
        self._smoothed_eye_offset: torch.Tensor | None = None
        self._smoothed_lookat_offset: torch.Tensor | None = None

        self._candidate_angles_deg = [float(angle) for angle in self.cfg.orbit_candidate_angles_deg]
        if 0.0 not in self._candidate_angles_deg:
            self._candidate_angles_deg.insert(0, 0.0)

    def reset(self) -> None:
        """Reset controller state and restore the base `ViewerCfg` camera pose."""
        self._current_orbit_angle_deg = 0.0
        self._blocked_frame_count = 0
        self._clear_frame_count = 0
        self._switch_cooldown = 0

        vcc = self.env.viewport_camera_controller
        if vcc is None:
            return

        self._smoothed_eye_offset = torch.tensor(vcc.default_cam_eye, dtype=torch.float32, device=self.device)
        self._smoothed_lookat_offset = torch.tensor(vcc.default_cam_lookat, dtype=torch.float32, device=self.device)

        vcc.update_view_location(
            eye=list(vcc.default_cam_eye),
            lookat=list(vcc.default_cam_lookat),
        )

    def update(self) -> None:
        """Update the camera while preserving the base ViewerCfg behavior."""
        if not self.cfg.enabled:
            return

        vcc = self.env.viewport_camera_controller
        if vcc is None:
            return

        env_idx = max(0, min(int(vcc.cfg.env_index), self.env.num_envs - 1))
        viewer_origin = vcc.viewer_origin
        if viewer_origin is None:
            return

        viewer_origin = viewer_origin.to(device=self.device, dtype=torch.float32)
        base_eye_offset = torch.tensor(vcc.default_cam_eye, dtype=torch.float32, device=self.device)
        base_lookat_offset = torch.tensor(vcc.default_cam_lookat, dtype=torch.float32, device=self.device)

        desired_orbit_angle_deg = self._select_orbit_angle(env_idx, viewer_origin, base_eye_offset, base_lookat_offset)
        self._current_orbit_angle_deg = self._step_towards_angle(
            self._current_orbit_angle_deg,
            desired_orbit_angle_deg,
            abs(self.cfg.return_to_preferred_deg_per_step),
        )

        eye_offset = self._compute_orbit_eye_offset(base_eye_offset, base_lookat_offset, self._current_orbit_angle_deg)
        lookat_offset = base_lookat_offset

        smoothing = float(max(0.0, min(1.0, self.cfg.view_change_smoothing)))
        if self._smoothed_eye_offset is None or self._smoothed_lookat_offset is None:
            self._smoothed_eye_offset = eye_offset.clone()
            self._smoothed_lookat_offset = lookat_offset.clone()
        else:
            self._smoothed_eye_offset = torch.lerp(self._smoothed_eye_offset, eye_offset, smoothing)
            self._smoothed_lookat_offset = torch.lerp(self._smoothed_lookat_offset, lookat_offset, smoothing)

        vcc.update_view_location(
            eye=self._smoothed_eye_offset.detach().cpu().tolist(),
            lookat=self._smoothed_lookat_offset.detach().cpu().tolist(),
        )

    def _select_orbit_angle(
        self,
        env_idx: int,
        viewer_origin: torch.Tensor,
        base_eye_offset: torch.Tensor,
        base_lookat_offset: torch.Tensor,
    ) -> float:
        target_w = viewer_origin + base_lookat_offset

        current_eye_offset = self._compute_orbit_eye_offset(base_eye_offset, base_lookat_offset, self._current_orbit_angle_deg)
        current_eye_w = viewer_origin + current_eye_offset
        current_blocked = self._is_view_blocked(env_idx, target_w, current_eye_w)

        if self._switch_cooldown > 0:
            self._switch_cooldown -= 1

        if current_blocked:
            self._blocked_frame_count += 1
            self._clear_frame_count = 0
        else:
            self._clear_frame_count += 1
            self._blocked_frame_count = 0

        if not current_blocked:
            if self._current_orbit_angle_deg == 0.0:
                return 0.0
            if self._clear_frame_count < max(1, self.cfg.clear_confirm_frames):
                return self._current_orbit_angle_deg
            relaxed_eye_w = viewer_origin + self._compute_orbit_eye_offset(base_eye_offset, base_lookat_offset, 0.0)
            if not self._is_view_blocked(env_idx, target_w, relaxed_eye_w):
                return 0.0
            return self._current_orbit_angle_deg

        if self._blocked_frame_count < max(1, self.cfg.block_confirm_frames):
            return self._current_orbit_angle_deg
        if self._switch_cooldown > 0:
            return self._current_orbit_angle_deg

        candidate_angles = self._ordered_candidate_angles(self._current_orbit_angle_deg)
        for angle_deg in candidate_angles:
            eye_w = viewer_origin + self._compute_orbit_eye_offset(base_eye_offset, base_lookat_offset, angle_deg)
            if not self._is_view_blocked(env_idx, target_w, eye_w):
                if angle_deg != self._current_orbit_angle_deg:
                    self._switch_cooldown = max(0, self.cfg.switch_cooldown_frames)
                if self.cfg.debug_print:
                    print(
                        "[AdaptiveCameraController] Switched orbit angle "
                        f"from {self._current_orbit_angle_deg:.1f}° to {angle_deg:.1f}°"
                    )
                return angle_deg

        return self._current_orbit_angle_deg

    def _ordered_candidate_angles(self, current_angle_deg: float) -> list[float]:
        candidates = [float(current_angle_deg)] + self._candidate_angles_deg

        unique_candidates: list[float] = []
        for angle_deg in candidates:
            wrapped = self._wrap_angle_deg(angle_deg)
            if all(abs(self._wrap_angle_deg(wrapped - existing)) > 1.0e-4 for existing in unique_candidates):
                unique_candidates.append(wrapped)

        unique_candidates.sort(key=lambda angle_deg: (abs(self._wrap_angle_deg(angle_deg - current_angle_deg)), abs(angle_deg)))
        return unique_candidates

    def _compute_orbit_eye_offset(
        self,
        base_eye_offset: torch.Tensor,
        base_lookat_offset: torch.Tensor,
        orbit_angle_deg: float,
    ) -> torch.Tensor:
        relative_eye = base_eye_offset - base_lookat_offset
        rotated_xy = self._rotate_xy(relative_eye[:2], orbit_angle_deg)
        rotated_eye = relative_eye.clone()
        rotated_eye[:2] = rotated_xy
        return base_lookat_offset + rotated_eye

    def _is_view_blocked(self, env_idx: int, target_w: torch.Tensor, eye_w: torch.Tensor) -> bool:
        scene_manager = getattr(self.env, "scene_manager", None)
        if scene_manager is None:
            return False

        env_ids = torch.tensor([env_idx], dtype=torch.long, device=self.device)
        blocked = scene_manager.is_line_of_sight_blocked(
            start_w=target_w.unsqueeze(0),
            end_w=eye_w.unsqueeze(0),
            env_ids=env_ids,
            num_samples=self.cfg.ray_num_samples,
            start_offset=self.cfg.occlusion_start_offset,
            end_offset=self.cfg.occlusion_end_offset,
            height_buffer=self.cfg.occlusion_height_buffer,
        )
        return bool(blocked[0].item())

    def _step_towards_angle(self, current_angle_deg: float, target_angle_deg: float, max_step_deg: float) -> float:
        if max_step_deg <= 0.0:
            return target_angle_deg
        delta = self._wrap_angle_deg(target_angle_deg - current_angle_deg)
        step = float(max(-max_step_deg, min(max_step_deg, delta)))
        return self._wrap_angle_deg(current_angle_deg + step)

    @staticmethod
    def _rotate_xy(xy: torch.Tensor, angle_deg: float) -> torch.Tensor:
        angle_rad = math.radians(angle_deg)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        x = xy[0] * cos_a - xy[1] * sin_a
        y = xy[0] * sin_a + xy[1] * cos_a
        return torch.stack((x, y))

    @staticmethod
    def _wrap_angle_deg(angle_deg: float) -> float:
        return ((angle_deg + 180.0) % 360.0) - 180.0