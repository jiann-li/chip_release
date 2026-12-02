"""Automatic discovery and visualization of image-producing scene sensors."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from functools import lru_cache

import gymnasium as gym
import numpy as np

_DEPTH_DATA_TYPES = {"depth", "distance_to_camera", "distance_to_image_plane"}
_SEGMENTATION_DATA_TYPES = {
    "instance_id_segmentation_fast",
    "instance_segmentation_fast",
    "semantic_segmentation",
}
_DEPTH_COLOR_STOPS = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
_DEPTH_COLOR_PALETTE = np.asarray(
    [
        [230.0, 13.0, 5.0],
        [255.0, 191.0, 13.0],
        [26.0, 217.0, 51.0],
        [0.0, 179.0, 255.0],
        [64.0, 13.0, 166.0],
    ],
    dtype=np.float32,
)
_LABEL_FONT_SIZE_PX = 48
_LABEL_OUTER_MARGIN_PX = 16
_LABEL_HORIZONTAL_PADDING_PX = 16
_LABEL_VERTICAL_PADDING_PX = 10
_LABEL_CORNER_RADIUS_PX = 10
_LABEL_LINE_SPACING_PX = 8
_LABEL_FONT_CANDIDATES = (
    "/isaac-sim/kit/resources/fonts/OpenSans-SemiBold.ttf",
    "/isaac-sim/kit/resources/fonts/roboto_medium.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSans.ttf",
)


class SceneImageRenderer(gym.Wrapper):
    """Render the viewport and every image-producing scene sensor as one mosaic.

    Sensors are discovered through Isaac Lab's standard ``sensor.data.output``
    mapping. Each output is exposed as ``<sensor-name>/<data-type>`` by
    :meth:`get_frames`, so adding another camera does not require recorder code.
    """

    def __init__(self, env: gym.Env, panel_height: int, env_index: int = 0):
        super().__init__(env)
        if panel_height <= 0:
            raise ValueError(f"Panel height must be positive, got {panel_height}.")
        if env_index < 0:
            raise ValueError(f"env_index must be non-negative, got {env_index}.")
        self.panel_height = int(panel_height)
        self.env_index = int(env_index)
        self.last_frames: OrderedDict[str, np.ndarray] = OrderedDict()

    def get_frames(self) -> OrderedDict[str, np.ndarray]:
        """Return the current viewport and automatically discovered sensor images."""
        frames: OrderedDict[str, np.ndarray] = OrderedDict()
        viewport = self.env.render()
        if viewport is not None:
            frames["viewport"] = _to_uint8_color(np.asarray(viewport))
        frames.update(discover_scene_image_frames(self.env.unwrapped, env_index=self.env_index))
        return frames

    def render(self):
        """Return an aspect-ratio-preserving horizontal strip."""
        self.last_frames = self.get_frames()
        if not self.last_frames:
            return None
        return compose_image_strip(self.last_frames, panel_height=self.panel_height)


def discover_scene_image_frames(env, env_index: int = 0) -> OrderedDict[str, np.ndarray]:
    """Collect visualizable outputs from registered scene sensors.

    Contact sensors and other non-image sensors are ignored because they do not
    expose both ``image_shape`` and a ``data.output`` mapping.
    """
    frames: OrderedDict[str, np.ndarray] = OrderedDict()
    scene = getattr(env, "scene", None)
    sensors = getattr(scene, "sensors", {})
    for sensor_name, sensor in sorted(sensors.items()):
        image_shape = getattr(sensor, "image_shape", None)
        if image_shape is None:
            continue

        data = getattr(sensor, "data", None)
        outputs = getattr(data, "output", None)
        if not isinstance(outputs, Mapping):
            continue

        max_distance = _get_sensor_max_distance(sensor)
        for data_type, output in outputs.items():
            image = _extract_environment_image(output, env_index, tuple(image_shape))
            if image is None:
                continue
            frames[f"{sensor_name}/{data_type}"] = visualize_sensor_image(
                image,
                data_type=str(data_type),
                max_distance=max_distance,
            )
    return frames


def visualize_sensor_image(
    image: np.ndarray,
    *,
    data_type: str,
    max_distance: float | None = None,
) -> np.ndarray:
    """Convert one native camera output into an RGB uint8 recording frame."""
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]

    if data_type in _DEPTH_DATA_TYPES or "depth" in data_type or "distance" in data_type:
        return _colorize_depth(image, max_distance=max_distance)
    if data_type in _SEGMENTATION_DATA_TYPES or "segmentation" in data_type:
        return _colorize_labels(image)
    if data_type in {"normals", "normal"}:
        return _colorize_normals(image)
    return _to_uint8_color(image)


def compose_image_strip(frames: Mapping[str, np.ndarray], *, panel_height: int) -> np.ndarray:
    """Place streams side by side at one height without padding or distortion."""
    from PIL import Image

    if not frames:
        raise ValueError("Cannot compose an empty image-stream collection.")
    if panel_height <= 0:
        raise ValueError(f"Panel height must be positive, got {panel_height}.")

    panels: list[np.ndarray] = []
    for name, frame in frames.items():
        image = Image.fromarray(_to_uint8_color(frame))
        if image.width <= 0 or image.height <= 0:
            raise ValueError(f"Image stream {name!r} has an invalid size: {image.width}x{image.height}.")
        panel_width = max(1, round(image.width * panel_height / image.height))
        if image.size != (panel_width, panel_height):
            image = image.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
        panels.append(np.asarray(_overlay_panel_label(image, name)))

    return np.ascontiguousarray(np.concatenate(panels, axis=1))


def _overlay_panel_label(image, label: str):
    """Overlay a readable label without reserving pixels outside the image."""
    from PIL import Image, ImageDraw

    panel = image.convert("RGBA")
    if panel.width < 8 or panel.height < 8:
        return panel.convert("RGB")

    overlay = Image.new("RGBA", panel.size, color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_label_font()

    text_area_width = max(
        1,
        panel.width - 2 * (_LABEL_OUTER_MARGIN_PX + _LABEL_HORIZONTAL_PADDING_PX),
    )
    display_label = _wrap_panel_label(draw, label, font, max_width=text_area_width)
    text_bbox = draw.multiline_textbbox(
        (0, 0),
        display_label,
        font=font,
        spacing=_LABEL_LINE_SPACING_PX,
    )
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    box_right = min(
        panel.width - 1,
        _LABEL_OUTER_MARGIN_PX + text_width + 2 * _LABEL_HORIZONTAL_PADDING_PX,
    )
    box_bottom = min(
        panel.height - 1,
        _LABEL_OUTER_MARGIN_PX + text_height + 2 * _LABEL_VERTICAL_PADDING_PX,
    )
    draw.rounded_rectangle(
        (_LABEL_OUTER_MARGIN_PX, _LABEL_OUTER_MARGIN_PX, box_right, box_bottom),
        radius=_LABEL_CORNER_RADIUS_PX,
        fill=(0, 0, 0, 160),
    )
    draw.multiline_text(
        (
            _LABEL_OUTER_MARGIN_PX + _LABEL_HORIZONTAL_PADDING_PX,
            _LABEL_OUTER_MARGIN_PX + _LABEL_VERTICAL_PADDING_PX - text_bbox[1],
        ),
        display_label,
        font=font,
        fill=(255, 255, 255, 255),
        spacing=_LABEL_LINE_SPACING_PX,
    )
    return Image.alpha_composite(panel, overlay).convert("RGB")


@lru_cache(maxsize=1)
def _load_label_font():
    """Load the fixed-size recorder font without silently changing its size."""
    from PIL import ImageFont

    for font_path in _LABEL_FONT_CANDIDATES:
        try:
            return ImageFont.truetype(font_path, _LABEL_FONT_SIZE_PX)
        except OSError:
            continue
    raise RuntimeError(f"Could not load a {_LABEL_FONT_SIZE_PX} px recorder font: {_LABEL_FONT_CANDIDATES}")


def _wrap_panel_label(draw, label: str, font, *, max_width: int) -> str:
    """Wrap path-like labels at word boundaries without changing font size."""
    lines: list[str] = []
    for section in label.split("/"):
        words = section.replace("_", " ").split()
        if not words:
            continue

        current_line = words[0]
        for word in words[1:]:
            candidate = f"{current_line} {word}"
            if draw.textlength(candidate, font=font) <= max_width:
                current_line = candidate
            else:
                lines.append(current_line)
                current_line = word
        lines.append(current_line)

    return "\n".join(lines) or label


def _extract_environment_image(output, env_index: int, image_shape: tuple[int, int]) -> np.ndarray | None:
    if hasattr(output, "detach"):
        output = output.detach()
    if hasattr(output, "cpu"):
        output = output.cpu()
    if hasattr(output, "numpy"):
        output = output.numpy()
    image_batch = np.asarray(output)

    if image_batch.ndim not in (3, 4) or image_batch.shape[0] <= env_index:
        return None
    image = image_batch[env_index]
    if image.ndim == 2:
        observed_shape = image.shape
    elif image.ndim == 3 and image.shape[-1] in (1, 3, 4):
        observed_shape = image.shape[:2]
    else:
        return None
    if tuple(observed_shape) != image_shape:
        return None
    return image


def _get_sensor_max_distance(sensor) -> float | None:
    max_distance = getattr(sensor, "max_distance", None)
    if max_distance is not None:
        return float(max_distance)

    cfg = getattr(sensor, "cfg", None)
    max_distance = getattr(cfg, "max_distance", None)
    if max_distance is not None:
        return float(max_distance)
    get_camera_cfg = getattr(cfg, "get_primary_camera_cfg", None)
    if get_camera_cfg is not None:
        return float(get_camera_cfg().max_distance)
    return None


def _colorize_depth(depth: np.ndarray, *, max_distance: float | None) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        return _to_uint8_color(depth)

    finite = np.isfinite(depth)
    if max_distance is not None:
        valid = finite & (depth < max_distance - 1.0e-6)
    else:
        valid = finite
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), dtype=np.uint8)

    if max_distance is not None:
        color_min, color_max = 0.0, max_distance
    else:
        color_min, color_max = np.percentile(depth[valid], (2.0, 98.0))
    if color_max <= color_min:
        color_max = color_min + 1.0e-6

    normalized = np.clip((depth - color_min) / (color_max - color_min), 0.0, 1.0)
    image = np.empty((*depth.shape, 3), dtype=np.float32)
    for channel in range(3):
        image[..., channel] = np.interp(
            normalized,
            _DEPTH_COLOR_STOPS,
            _DEPTH_COLOR_PALETTE[:, channel],
        )
    image[~valid] = 0.0
    return image.astype(np.uint8)


def _colorize_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim == 3 and labels.shape[-1] == 1:
        labels = labels[..., 0]
    if labels.ndim != 2:
        return _to_uint8_color(labels)
    labels = labels.astype(np.int64, copy=False)
    return np.stack(
        (
            (labels * 37 + 17) % 255,
            (labels * 73 + 29) % 255,
            (labels * 109 + 47) % 255,
        ),
        axis=-1,
    ).astype(np.uint8)


def _colorize_normals(normals: np.ndarray) -> np.ndarray:
    normals = np.asarray(normals, dtype=np.float32)
    if normals.ndim != 3 or normals.shape[-1] not in (3, 4):
        return _to_uint8_color(normals)
    return ((np.clip(normals[..., :3], -1.0, 1.0) * 0.5 + 0.5) * 255.0).astype(np.uint8)


def _to_uint8_color(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    if image.ndim != 3 or image.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Expected an HWC image with 1, 3, or 4 channels, got shape {image.shape}.")
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    elif image.shape[-1] == 4:
        image = image[..., :3]

    if image.dtype == np.uint8:
        return np.ascontiguousarray(image)

    image = np.nan_to_num(image.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    if image.size and image.min() >= 0.0 and image.max() <= 1.0:
        image = image * 255.0
    return np.clip(image, 0.0, 255.0).astype(np.uint8)
