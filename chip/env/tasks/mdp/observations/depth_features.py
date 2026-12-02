"""Depth-camera observation features."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import torch
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import SPHERE_MARKER_CFG
from isaaclab.utils import configclass

from chip.env.tasks.mdp.observations.base_feature import ObservationFeature, ObservationFeatureCfg

logger = logging.getLogger(__name__)

_DEPTH_COLOR_STOPS = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
_DEPTH_COLOR_PALETTE = np.asarray(
    [
        [0.90, 0.05, 0.02],
        [1.00, 0.75, 0.05],
        [0.10, 0.85, 0.20],
        [0.00, 0.70, 1.00],
        [0.25, 0.05, 0.65],
    ],
    dtype=np.float32,
)


@configclass
class DepthMapFeatureCfg(ObservationFeatureCfg):
    """Configuration for an image-shaped ray-cast depth map."""

    name: str = "depthmap"
    """Observation dictionary key."""

    rollout_storage_dtype: str | None = "float16"
    """Store normalized policy depth in FP16 while retaining metric depth in FP32."""

    sensor_name: str = "depth_camera"
    """Logical scene sensor supplying the metric depth image."""

    data_type: str = "distance_to_image_plane"
    """Camera output to use as depth."""

    width: int = 64
    """Camera-native image width."""

    height: int = 48
    """Camera-native image height."""

    min_distance: float = 0.0
    """Minimum represented distance in meters."""

    max_distance: float = 8.0
    """Maximum represented distance in meters."""

    normalize: bool = True
    """Whether to map the output from meters to the range [0, 1]."""

    history_length: int = 1
    """Number of camera frames returned, ordered from oldest to newest."""

    history_frame_stride: int = 1
    """Camera-frame interval between adjacent returned history frames."""

    history_frame_offsets: tuple[int, ...] | None = None
    """Optional camera-frame ages ordered oldest-to-newest.

    For a 10 Hz camera, ``(7, 4, 2, 0)`` returns frames at
    ``(t - 0.7, t - 0.4, t - 0.2, t)`` seconds. When unset, offsets are
    generated uniformly from ``history_length`` and ``history_frame_stride``.
    """

    visualization_env_index: int = 0
    """Environment whose depth map and ray-hit points are visualized."""

    visualization_update_period: float = 1.0 / 10.0
    """Minimum wall-clock period between 2D image uploads."""

    visualization_auto_range: bool = True
    """Whether the 2D panel adapts its color range to the current valid depths."""

    visualization_depth_percentiles: tuple[float, float] = (2.0, 98.0)
    """Low and high valid-depth percentiles used by automatic color ranging."""

    visualization_min_depth_span: float = 0.5
    """Minimum displayed depth span in meters, preventing noisy near-constant frames."""

    visualization_range_smoothing: float = 0.2
    """Exponential update factor for the displayed depth range.

    A small value prevents color flicker while the robot moves.
    """

    visualization_ray_stride: int = 4
    """Pixel stride used to uniformly subsample 3D ray-hit markers."""

    show_ray_hit_points: bool = True
    """Whether to show the selected environment's ray-hit points initially."""

    visualizer_cfg = SPHERE_MARKER_CFG.replace(prim_path="/Visuals/Observations/depth_camera_terrain_hits")
    visualizer_cfg.markers["sphere"].radius = 0.025
    visualizer_cfg.markers["sphere"].visual_material.diffuse_color = (1.0, 0.35, 0.0)
    """Marker configuration for static-terrain ray hits."""

    dynamic_visualizer_cfg: VisualizationMarkersCfg = SPHERE_MARKER_CFG.replace(
        prim_path="/Visuals/Observations/depth_camera_dynamic_hits"
    )
    dynamic_visualizer_cfg.markers["sphere"].radius = 0.025
    dynamic_visualizer_cfg.markers["sphere"].visual_material.diffuse_color = (0.0, 0.8, 1.0)
    """Marker configuration for robot and object ray hits."""

    def get_dim(self) -> list[int]:
        """Return the per-environment image shape in HWC or THWC layout."""
        image_shape = [self.height, self.width, 1]
        if self.history_length == 1:
            return image_shape
        return [self.history_length, *image_shape]


class DepthMapFeature(ObservationFeature):
    """Expose a ray-cast camera depth image through ``ObservationManager``.

    A single-frame observation keeps the camera-native ``(num_envs, height, width, 1)``
    layout. With history enabled, frames are returned oldest-to-newest as
    ``(num_envs, history_length, height, width, 1)``.
    The latest metric depth image remains on the GPU and is copied to the CPU only for the
    selected environment while GUI visualization is active.
    """

    cfg: DepthMapFeatureCfg

    def __init__(self, cfg: DepthMapFeatureCfg, env: DirectRLEnv, owner_task=None):
        super().__init__(cfg, env, owner_task=owner_task)
        self.cfg = cfg

        if self.cfg.width <= 0 or self.cfg.height <= 0:
            raise ValueError(
                f"Depth map dimensions must be positive, got width={self.cfg.width}, height={self.cfg.height}."
            )
        if self.cfg.max_distance <= self.cfg.min_distance:
            raise ValueError(
                "Depth map max_distance must be greater than min_distance, "
                f"got [{self.cfg.min_distance}, {self.cfg.max_distance}]."
            )
        if self.cfg.history_length <= 0:
            raise ValueError(f"history_length must be positive, got {self.cfg.history_length}.")
        if self.cfg.history_frame_stride <= 0:
            raise ValueError(f"history_frame_stride must be positive, got {self.cfg.history_frame_stride}.")
        if self.cfg.history_frame_offsets is None:
            self._history_frame_offsets = tuple(
                frame_index * self.cfg.history_frame_stride
                for frame_index in range(self.cfg.history_length - 1, -1, -1)
            )
        else:
            self._history_frame_offsets = tuple(self.cfg.history_frame_offsets)
        if len(self._history_frame_offsets) != self.cfg.history_length:
            raise ValueError(
                "history_frame_offsets must contain history_length entries, "
                f"got {len(self._history_frame_offsets)} and history_length={self.cfg.history_length}."
            )
        if any(offset < 0 for offset in self._history_frame_offsets):
            raise ValueError(f"history_frame_offsets must be non-negative, got {self._history_frame_offsets}.")
        if self._history_frame_offsets[-1] != 0 or any(
            older_offset <= newer_offset
            for older_offset, newer_offset in zip(
                self._history_frame_offsets[:-1],
                self._history_frame_offsets[1:],
            )
        ):
            raise ValueError(
                f"history_frame_offsets must be strictly decreasing and end at zero, got {self._history_frame_offsets}."
            )
        if self.cfg.visualization_ray_stride <= 0:
            raise ValueError(f"visualization_ray_stride must be positive, got {self.cfg.visualization_ray_stride}.")
        low_percentile, high_percentile = self.cfg.visualization_depth_percentiles
        if not 0.0 <= low_percentile < high_percentile <= 100.0:
            raise ValueError(
                "visualization_depth_percentiles must satisfy 0 <= low < high <= 100, "
                f"got {self.cfg.visualization_depth_percentiles}."
            )
        if self.cfg.visualization_min_depth_span <= 0.0:
            raise ValueError(
                f"visualization_min_depth_span must be positive, got {self.cfg.visualization_min_depth_span}."
            )
        if not 0.0 < self.cfg.visualization_range_smoothing <= 1.0:
            raise ValueError(
                f"visualization_range_smoothing must be in (0, 1], got {self.cfg.visualization_range_smoothing}."
            )
        if not 0 <= self.cfg.visualization_env_index < self.num_envs:
            raise ValueError(
                f"visualization_env_index={self.cfg.visualization_env_index} is outside [0, {self.num_envs})."
            )

        try:
            self._sensor = self.env.scene.sensors[self.cfg.sensor_name]
        except KeyError as exc:
            available_sensors = ", ".join(sorted(self.env.scene.sensors))
            raise KeyError(
                f"DepthMapFeature requires sensor {self.cfg.sensor_name!r}; available sensors: "
                f"{available_sensors or '<none>'}."
            ) from exc

        sensor_cfg = getattr(self._sensor, "cfg", None)
        sensor_data_types = getattr(self._sensor, "data_types", getattr(sensor_cfg, "data_types", ()))
        if self.cfg.data_type not in sensor_data_types:
            raise ValueError(
                f"Sensor {self.cfg.sensor_name!r} does not provide {self.cfg.data_type!r}; "
                f"configured data types: {sensor_data_types}."
            )

        sensor_shape = tuple(self._sensor.image_shape)
        expected_shape = (self.cfg.height, self.cfg.width)
        if sensor_shape != expected_shape:
            raise ValueError(
                f"DepthMapFeature expects image shape {expected_shape}, but sensor "
                f"{self.cfg.sensor_name!r} provides {sensor_shape}."
            )

        # Component sensors are diagnostics only. Policy input always comes from the
        # logical sensor's already-fused ``data`` contract.
        self._primary_sensor = getattr(self._sensor, "primary_sensor", self._sensor)
        self._dynamic_sensor = getattr(self._sensor, "dynamic_sensor", None)

        self._latest_depth_m: torch.Tensor | None = None
        self._history_buffer_length = self._history_frame_offsets[0] + 1
        self._history_sample_indices = torch.tensor(
            [self._history_frame_offsets[0] - offset for offset in self._history_frame_offsets],
            dtype=torch.long,
            device=self.device,
        )
        self._history: torch.Tensor | None = None
        self._sampled_history: torch.Tensor | None = None
        self._history_initialized: torch.Tensor | None = None
        self._last_sensor_frame: torch.Tensor | None = None
        if self.cfg.history_length > 1:
            self._history = torch.empty(
                self.num_envs,
                self._history_buffer_length,
                self.cfg.height,
                self.cfg.width,
                dtype=torch.float32,
                device=self.device,
            )
            uniform_offsets = tuple(
                frame_index * self.cfg.history_frame_stride
                for frame_index in range(self.cfg.history_length - 1, -1, -1)
            )
            if self._history_frame_offsets != uniform_offsets:
                self._sampled_history = torch.empty(
                    self.num_envs,
                    self.cfg.history_length,
                    self.cfg.height,
                    self.cfg.width,
                    dtype=torch.float32,
                    device=self.device,
                )
            self._history_initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._last_sensor_frame = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._debug_vis_enabled = False
        self._show_ray_hit_points = self.cfg.show_ray_hit_points
        self._dynamic_visualizer: VisualizationMarkers | None = None
        self._last_image_update_time = 0.0
        self._visualization_depth_range: tuple[float, float] | None = None

        self._depth_window: Any | None = None
        self._depth_image_provider: Any | None = None
        self._depth_stats_label: Any | None = None
        self._ray_points_model: Any | None = None
        self._ui_creation_failed = False

    @property
    def depth_map_m(self) -> torch.Tensor | None:
        """Return the latest sanitized metric depth map with shape ``(N, H, W)``."""
        return self._latest_depth_m

    @property
    def ray_hits_w(self) -> torch.Tensor:
        """Return nearest-hit world points supplied by the logical sensor."""
        return self._sensor.ray_hits_w

    def _compute_feature(self) -> torch.Tensor:
        """Read, sanitize, normalize, and preserve the camera image shape."""
        depth = self._sensor.data.output[self.cfg.data_type]
        expected_shape = (self.num_envs, self.cfg.height, self.cfg.width, 1)
        if tuple(depth.shape) != expected_shape:
            raise RuntimeError(
                f"Unexpected {self.cfg.sensor_name!r} depth shape {tuple(depth.shape)}; expected {expected_shape}."
            )

        depth = depth[..., 0]
        finite = torch.isfinite(depth)
        self.validity_mask = finite.flatten(start_dim=1).any(dim=1, keepdim=True)

        self._latest_depth_m = torch.nan_to_num(
            depth,
            nan=self.cfg.max_distance,
            posinf=self.cfg.max_distance,
            neginf=self.cfg.min_distance,
        ).clamp_(min=self.cfg.min_distance, max=self.cfg.max_distance)

        observation = self._latest_depth_m
        if self.cfg.normalize:
            observation = (observation - self.cfg.min_distance) / (self.cfg.max_distance - self.cfg.min_distance)

        if self.cfg.history_length == 1:
            return observation.unsqueeze(-1)

        return self._update_history(observation).unsqueeze(-1)

    def _update_history(self, observation: torch.Tensor) -> torch.Tensor:
        """Advance history only for environments with a newly rendered camera frame."""
        if self._history is None or self._history_initialized is None or self._last_sensor_frame is None:
            raise RuntimeError("Depth history buffers were not initialized.")

        sensor_frame = self._sensor.frame
        if not isinstance(sensor_frame, torch.Tensor) or sensor_frame.shape != (self.num_envs,):
            raise RuntimeError(
                f"Expected {self.cfg.sensor_name!r}.frame to have shape ({self.num_envs},), "
                f"got {type(sensor_frame).__name__} with shape {getattr(sensor_frame, 'shape', None)}."
            )

        sensor_frame = sensor_frame.to(device=self.device)
        initialized = self._history_initialized
        updated_env_ids = torch.nonzero(
            initialized & (sensor_frame != self._last_sensor_frame), as_tuple=False
        ).squeeze(-1)
        if updated_env_ids.numel() > 0:
            self._history[updated_env_ids, :-1] = self._history[updated_env_ids, 1:]
            self._history[updated_env_ids, -1] = observation[updated_env_ids]
            if self._sampled_history is not None:
                self._sampled_history[updated_env_ids] = self._history[updated_env_ids].index_select(
                    1, self._history_sample_indices
                )

        new_env_ids = torch.nonzero(~initialized, as_tuple=False).squeeze(-1)
        if new_env_ids.numel() > 0:
            self._history[new_env_ids] = observation[new_env_ids, None]
            if self._sampled_history is not None:
                self._sampled_history[new_env_ids] = observation[new_env_ids, None]
            initialized[new_env_ids] = True

        self._last_sensor_frame.copy_(sensor_frame)
        if self._sampled_history is not None:
            return self._sampled_history
        return self._history[:, :: self.cfg.history_frame_stride]

    def reset(self, env_ids: torch.Tensor) -> None:
        """Invalidate reset environments so their next frame fills the full history."""
        if self._history_initialized is None or self._last_sensor_frame is None:
            return
        self._history_initialized[env_ids] = False
        self._last_sensor_frame[env_ids] = -1

    def set_debug_vis(self, enabled: bool) -> None:
        """Show or hide the 2D depth panel and selected-env ray-hit markers."""
        enabled = bool(enabled and self.cfg.visualize and self._has_gui())
        self._debug_vis_enabled = enabled

        if enabled:
            super().set_debug_vis(True)
            if self._dynamic_sensor is not None and self._dynamic_visualizer is None:
                self._dynamic_visualizer = VisualizationMarkers(self.cfg.dynamic_visualizer_cfg)
            self._create_depth_window()
            if self._depth_window is not None:
                self._depth_window.visible = True
            if self._visualizer is not None:
                self._visualizer.set_visibility(self._show_ray_hit_points)
            if self._dynamic_visualizer is not None:
                self._dynamic_visualizer.set_visibility(self._show_ray_hit_points)
        else:
            if self._visualizer is not None:
                self._visualizer.set_visibility(False)
            if self._dynamic_visualizer is not None:
                self._dynamic_visualizer.set_visibility(False)
            if self._depth_window is not None:
                self._depth_window.visible = False

    def visualize(self) -> None:
        """Update the selected environment's 3D points and 2D depth image."""
        if not self._debug_vis_enabled:
            return

        if self._visualizer is not None and self._show_ray_hit_points:
            self._visualize_impl(self._visualizer)

        self._update_depth_window()

    def _visualize_impl(self, visualizer: VisualizationMarkers) -> None:
        """Visualize valid terrain and dynamic hits for one environment."""
        if not hasattr(self._sensor, "ray_hits_w"):
            return

        terrain_points_w, dynamic_points_w = self._get_sampled_visualization_points(self.cfg.visualization_env_index)
        self._visualize_points(visualizer, terrain_points_w)
        if self._dynamic_visualizer is not None:
            self._visualize_points(self._dynamic_visualizer, dynamic_points_w)

    @staticmethod
    def _visualize_points(visualizer: VisualizationMarkers, points_w: torch.Tensor) -> None:
        """Show a point set, or hide its marker instancer when it is empty."""
        if points_w.numel() == 0:
            visualizer.set_visibility(False)
            return

        visualizer.set_visibility(True)
        visualizer.visualize(points_w)

    def _get_sampled_visualization_points(self, env_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return depth-valid sampled points split by static and dynamic source."""
        stride = self.cfg.visualization_ray_stride
        primary_hits = self._primary_sensor.ray_hits_w[env_index].view(self.cfg.height, self.cfg.width, 3)[
            ::stride, ::stride
        ]
        primary_depth = self._primary_sensor.data.output[self.cfg.data_type][env_index, ..., 0][::stride, ::stride]

        if self._dynamic_sensor is None:
            primary_valid = (
                torch.isfinite(primary_hits).all(dim=-1)
                & torch.isfinite(primary_depth)
                & (primary_depth < self.cfg.max_distance - 1.0e-6)
            )
            empty_points = primary_hits.new_empty((0, 3))
            return primary_hits[primary_valid], empty_points

        dynamic_hits = self._dynamic_sensor.ray_hits_w[env_index].view(self.cfg.height, self.cfg.width, 3)[
            ::stride, ::stride
        ]
        dynamic_depth = self._dynamic_sensor.data.output[self.cfg.data_type][env_index, ..., 0][::stride, ::stride]
        use_dynamic = dynamic_depth < primary_depth

        terrain_valid = (
            ~use_dynamic
            & torch.isfinite(primary_hits).all(dim=-1)
            & torch.isfinite(primary_depth)
            & (primary_depth < self.cfg.max_distance - 1.0e-6)
        )
        dynamic_valid = (
            use_dynamic
            & torch.isfinite(dynamic_hits).all(dim=-1)
            & torch.isfinite(dynamic_depth)
            & (dynamic_depth < self.cfg.max_distance - 1.0e-6)
        )
        return primary_hits[terrain_valid], dynamic_hits[dynamic_valid]

    def _get_ray_hits_for_env(self, env_index: int) -> torch.Tensor:
        """Fuse hit points for one environment without allocating an all-env point tensor."""
        primary_hits = self._primary_sensor.ray_hits_w[env_index]
        if self._dynamic_sensor is None:
            return primary_hits

        dynamic_hits = self._dynamic_sensor.ray_hits_w[env_index]
        primary_depth = self._primary_sensor.data.output[self.cfg.data_type][env_index].view(-1)
        dynamic_depth = self._dynamic_sensor.data.output[self.cfg.data_type][env_index].view(-1)
        use_dynamic = (dynamic_depth < primary_depth).unsqueeze(-1)
        return torch.where(use_dynamic, dynamic_hits, primary_hits)

    def _has_gui(self) -> bool:
        """Return whether this environment has an interactive GUI."""
        sim = getattr(self.env, "sim", None)
        return bool(sim is not None and sim.has_gui())

    def _create_depth_window(self) -> None:
        """Create the Omni UI depth panel on first use."""
        if self._depth_window is not None or self._ui_creation_failed:
            return

        try:
            import omni.ui as ui
        except ImportError:
            self._ui_creation_failed = True
            logger.warning("Unable to create the depth-map window because omni.ui is unavailable.")
            return

        image_width = 400
        image_height = int(image_width * self.cfg.height / self.cfg.width)
        self._depth_image_provider = ui.ByteImageProvider()
        initial_image = np.zeros((self.cfg.height, self.cfg.width, 4), dtype=np.uint8)
        initial_image[..., 3] = 255
        self._depth_image_provider.set_bytes_data(
            initial_image.flatten().data,
            [self.cfg.width, self.cfg.height],
        )

        title = f"Depth Map - {self.cfg.name}"
        self._depth_window = ui.Window(title, width=image_width + 32, height=image_height + 112, visible=True)
        with self._depth_window.frame:
            with ui.VStack(spacing=4):
                sensor_label = self.cfg.sensor_name
                if self._dynamic_sensor is not None:
                    sensor_label += " (fused)"
                ui.Label(
                    f"{sensor_label} / env {self.cfg.visualization_env_index}",
                    height=20,
                    alignment=ui.Alignment.CENTER,
                )
                with ui.Frame(width=image_width, height=image_height):
                    ui.ImageWithProvider(self._depth_image_provider)
                self._depth_stats_label = ui.Label("Waiting for depth data...", height=20)
                ui.Label(
                    "Hit points: orange = terrain, cyan = robot / objects",
                    height=20,
                    alignment=ui.Alignment.CENTER,
                )
                with ui.HStack(height=20):
                    ui.Label("Ray-hit points", width=120)
                    self._ray_points_model = ui.SimpleBoolModel(self._show_ray_hit_points)
                    self._ray_points_model.add_value_changed_fn(self._on_ray_points_changed)
                    ui.CheckBox(model=self._ray_points_model, width=20)

    def _on_ray_points_changed(self, model: Any) -> None:
        """Handle the depth-window ray-hit checkbox."""
        self._show_ray_hit_points = model.as_bool
        if self._visualizer is not None:
            self._visualizer.set_visibility(self._debug_vis_enabled and self._show_ray_hit_points)
        if self._dynamic_visualizer is not None:
            self._dynamic_visualizer.set_visibility(self._debug_vis_enabled and self._show_ray_hit_points)

    def _update_depth_window(self) -> None:
        """Upload one colorized depth frame to the UI at the configured rate."""
        if self._depth_window is None or not self._depth_window.visible or self._latest_depth_m is None:
            return

        now = time.monotonic()
        if now - self._last_image_update_time < self.cfg.visualization_update_period:
            return
        self._last_image_update_time = now

        depth_m = self._latest_depth_m[self.cfg.visualization_env_index].detach().cpu().numpy()
        hit_mask = depth_m < self.cfg.max_distance - 1.0e-6
        color_min, color_max = self._get_visualization_depth_range(depth_m, hit_mask)
        image = _colorize_depth(depth_m, color_min, color_max, invalid_distance=self.cfg.max_distance)
        self._depth_image_provider.set_bytes_data(
            image.flatten().data,
            [self.cfg.width, self.cfg.height],
        )

        if np.any(hit_mask):
            hit_depths = depth_m[hit_mask]
            stats = (
                f"min {hit_depths.min():.2f} m   mean {hit_depths.mean():.2f} m   "
                f"max {hit_depths.max():.2f} m   hits {hit_mask.mean():.1%}"
            )
        else:
            stats = "No hits within max distance"
        self._depth_stats_label.text = stats

    def _get_visualization_depth_range(self, depth_m: np.ndarray, hit_mask: np.ndarray) -> tuple[float, float]:
        """Return a robust, smoothed color range for the 2D panel."""
        if not self.cfg.visualization_auto_range:
            return self.cfg.min_distance, self.cfg.max_distance
        if not np.any(hit_mask):
            if self._visualization_depth_range is not None:
                return self._visualization_depth_range
            return self.cfg.min_distance, self.cfg.max_distance

        target_min, target_max = np.percentile(
            depth_m[hit_mask],
            self.cfg.visualization_depth_percentiles,
        )
        target_min = max(self.cfg.min_distance, float(target_min))
        target_max = min(self.cfg.max_distance, float(target_max))

        available_span = self.cfg.max_distance - self.cfg.min_distance
        min_span = min(self.cfg.visualization_min_depth_span, available_span)
        if target_max - target_min < min_span:
            center = 0.5 * (target_min + target_max)
            target_min = max(self.cfg.min_distance, center - 0.5 * min_span)
            target_max = target_min + min_span
            if target_max > self.cfg.max_distance:
                target_max = self.cfg.max_distance
                target_min = target_max - min_span

        if self._visualization_depth_range is None:
            color_range = (target_min, target_max)
        else:
            alpha = self.cfg.visualization_range_smoothing
            previous_min, previous_max = self._visualization_depth_range
            color_range = (
                (1.0 - alpha) * previous_min + alpha * target_min,
                (1.0 - alpha) * previous_max + alpha * target_max,
            )
        self._visualization_depth_range = color_range
        return color_range


def _colorize_depth(
    depth_m: np.ndarray,
    min_distance: float,
    max_distance: float,
    *,
    invalid_distance: float | None = None,
) -> np.ndarray:
    """Convert metric depth to a perceptually separated RGBA visualization."""
    finite = np.isfinite(depth_m)
    sanitized = np.nan_to_num(
        depth_m,
        nan=max_distance,
        posinf=max_distance,
        neginf=min_distance,
    )
    normalized = np.clip((sanitized - min_distance) / (max_distance - min_distance), 0.0, 1.0)

    rgb = np.empty((*normalized.shape, 3), dtype=np.float32)
    for channel in range(3):
        rgb[..., channel] = np.interp(normalized, _DEPTH_COLOR_STOPS, _DEPTH_COLOR_PALETTE[:, channel])

    rgba = np.concatenate((rgb, np.ones((*normalized.shape, 1), dtype=np.float32)), axis=-1)
    if invalid_distance is None:
        invalid_distance = max_distance
    no_hit = ~finite | (sanitized >= invalid_distance - 1.0e-6)
    rgba[no_hit, :3] = 0.0
    return (rgba * 255.0).astype(np.uint8)
