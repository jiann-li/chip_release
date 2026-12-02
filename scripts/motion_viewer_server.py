#!/usr/bin/env python3
"""Serve an interactive 3D Motion Viewer.

This app is intentionally dependency-light: it uses Python's stdlib HTTP server
for the backend and Three.js from a CDN for online browser rendering.

Usage:
  conda run -n chip --no-capture-output python scripts/motion_viewer_server.py

Then open:
    http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chip.utils.motion_hdf5 import is_json_compatible_hdf5, read_hdf5_motion_file  # noqa: E402


DEFAULT_MOTION_DIR = Path("chip/data/motions")
DEFAULT_DATASET = "trumans_idle_retarget"
DEFAULT_URDF_PATH = Path("chip/data/assets/urdf/unitree_g1/g1_29dof_with_gripper_rev_1_0.urdf")
DEFAULT_OBJECT_URDF_DIR = Path("chip/data/assets/urdf/omomo")
DEFAULT_FRONTEND_HTML = Path(__file__).with_name("motion_viewer_frontend.html")


@dataclass
class SittingSupportResult:
  file: str
  requires_support: bool
  confidence: float
  reason: str
  num_frames: int
  fps: float
  sitting_start_frame: int | None
  sitting_end_frame: int | None
  sitting_duration_s: float
  sitting_frame_fraction: float
  ground_z: float
  pelvis_ref_height: float
  pelvis_sitting_height: float | None
  knee_flex_mean_rad: float | None
  torso_upright_mean_cos: float | None
  support_top_center_x: float | None
  support_top_center_y: float | None
  support_top_z: float | None
  support_yaw_rad: float | None
  support_box_center_x: float | None
  support_box_center_y: float | None
  support_box_center_z: float | None
  support_box_size_x: float | None
  support_box_size_y: float | None
  support_box_size_z: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive 3D Motion Viewer.")
    parser.add_argument("motion_dir", nargs="?", type=Path, default=DEFAULT_MOTION_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--pattern", default="*.hdf5")
    parser.add_argument("--default-dataset", default=DEFAULT_DATASET)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF_PATH)
    parser.add_argument("--object-urdf-dir", type=Path, default=DEFAULT_OBJECT_URDF_DIR)
    parser.add_argument("--frontend-html", type=Path, default=DEFAULT_FRONTEND_HTML)
    parser.add_argument("--default-stride", type=int, default=5)
    parser.add_argument("--default-max-frames", type=int, default=300)
    parser.add_argument("--low-height-ratio", type=float, default=0.72)
    parser.add_argument("--low-height-drop", type=float, default=0.18)
    parser.add_argument("--knee-flex-threshold", type=float, default=0.45)
    parser.add_argument("--torso-upright-cos-threshold", type=float, default=0.75)
    parser.add_argument("--min-duration", type=float, default=0.35)
    parser.add_argument("--pelvis-seat-offset", type=float, default=0.08)
    parser.add_argument("--support-thickness", type=float, default=0.08)
    parser.add_argument("--support-margin", type=float, default=0.12)
    parser.add_argument("--min-support-size", type=float, default=0.45)
    return parser.parse_args()


def make_analysis_args(server_args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        low_height_ratio=server_args.low_height_ratio,
        low_height_drop=server_args.low_height_drop,
        knee_flex_threshold=server_args.knee_flex_threshold,
        torso_upright_cos_threshold=server_args.torso_upright_cos_threshold,
        min_duration=server_args.min_duration,
        pelvis_seat_offset=server_args.pelvis_seat_offset,
        support_thickness=server_args.support_thickness,
        support_margin=server_args.support_margin,
        min_support_size=server_args.min_support_size,
    )


THRESHOLD_FIELDS = (
    "low_height_ratio",
    "low_height_drop",
    "knee_flex_threshold",
    "torso_upright_cos_threshold",
    "min_duration",
    "pelvis_seat_offset",
    "support_thickness",
    "support_margin",
    "min_support_size",
)


def analysis_args_from_query(query: dict[str, list[str]], defaults: SimpleNamespace) -> SimpleNamespace:
    values = {field: getattr(defaults, field) for field in THRESHOLD_FIELDS}
    for field in THRESHOLD_FIELDS:
        if field in query and query[field]:
            values[field] = float(query[field][0])
    return SimpleNamespace(**values)


def analysis_args_to_dict(args: SimpleNamespace) -> dict[str, float]:
    return {field: float(getattr(args, field)) for field in THRESHOLD_FIELDS}


def load_motion(path: Path) -> dict[str, dict[str, Any]]:
  if path.suffix.lower() == ".hdf5":
    with h5py.File(path, "r") as f:
      if not is_json_compatible_hdf5(f):
        raise ValueError(f"HDF5 file is not a JSON-compatible CHIP motion: {path}")
      return read_hdf5_motion_file(f)
  if path.suffix.lower() == ".json":
    with path.open("r", encoding="utf-8") as f:
      return json.load(f)
  raise ValueError(f"Unsupported motion file type: {path.suffix}")


def load_robot_motion(path: Path) -> tuple[dict[str, Any], np.ndarray]:
  data = load_motion(path)
  robot = data["robot"]
  frames = np.asarray(robot["frames"], dtype=np.float64)
  if frames.ndim != 2 or frames.shape[0] == 0:
    raise ValueError("robot.frames must be a non-empty 2D array")
  return robot, frames


def body_positions(robot: dict[str, Any], frames: np.ndarray) -> tuple[list[str], np.ndarray]:
  joint_count = len(robot.get("joint_order", []))
  body_order = list(robot.get("body_order", []))
  body_count = len(body_order)
  start = 3 + 4 + joint_count
  end = start + body_count * 3
  if frames.shape[1] < end:
    raise ValueError(f"frame dimension {frames.shape[1]} is too small for {body_count} body positions")
  return body_order, frames[:, start:end].reshape(frames.shape[0], body_count, 3)


def body_quaternions(robot: dict[str, Any], frames: np.ndarray) -> np.ndarray:
  joint_count = len(robot.get("joint_order", []))
  body_count = len(robot.get("body_order", []))
  start = 3 + 4 + joint_count + body_count * 3
  end = start + body_count * 4
  if frames.shape[1] < end:
    raise ValueError(f"frame dimension {frames.shape[1]} is too small for {body_count} body quaternions")
  return quaternions_to_xyzw(frames[:, start:end].reshape(frames.shape[0], body_count, 4), robot.get("quat_order"))


def quaternions_to_xyzw(quat: np.ndarray, quat_order: str | None) -> np.ndarray:
  """Return quaternions in Three.js-compatible xyzw order."""
  quat = np.asarray(quat, dtype=np.float64)
  order = (quat_order or "xyzw").lower().replace(" ", "")
  if order == "xyzw":
    out = quat.copy()
  elif order == "wxyz":
    out = quat[..., [1, 2, 3, 0]].copy()
  else:
    raise ValueError(f"Unsupported quat_order: {quat_order}")
  norm = np.linalg.norm(out, axis=-1, keepdims=True)
  return np.divide(out, norm, out=np.zeros_like(out), where=norm > 1e-8)


def safe_index(names: list[str], *candidates: str) -> int | None:
  for candidate in candidates:
    if candidate in names:
      return names.index(candidate)
  return None


def joint_series(robot: dict[str, Any], frames: np.ndarray, name: str) -> np.ndarray | None:
  joint_order = list(robot.get("joint_order", []))
  if name not in joint_order:
    return None
  return frames[:, 7 + joint_order.index(name)]


def estimate_ground_z(body_order: list[str], pos: np.ndarray) -> float:
  foot_ids = [
    i
    for i, name in enumerate(body_order)
    if any(token in name for token in ("toe", "ankle_roll", "ankle_pitch", "foot"))
  ]
  if not foot_ids:
    return float(np.nanpercentile(pos[:, :, 2], 2.0))
  return float(np.nanpercentile(pos[:, foot_ids, 2], 2.0))


def knee_flexion_from_joints(robot: dict[str, Any], frames: np.ndarray) -> np.ndarray | None:
  left = joint_series(robot, frames, "left_knee_joint")
  right = joint_series(robot, frames, "right_knee_joint")
  if left is None and right is None:
    return None
  series = [np.abs(v) for v in (left, right) if v is not None]
  return np.mean(np.stack(series, axis=0), axis=0)


def knee_flexion_from_body_positions(body_order: list[str], pos: np.ndarray) -> np.ndarray | None:
  ids = {
    "lh": safe_index(body_order, "left_hip_yaw_link", "left_hip_roll_link", "left_hip_pitch_link"),
    "lk": safe_index(body_order, "left_knee_link"),
    "la": safe_index(body_order, "left_ankle_roll_link", "left_ankle_pitch_link", "left_toe_link"),
    "rh": safe_index(body_order, "right_hip_yaw_link", "right_hip_roll_link", "right_hip_pitch_link"),
    "rk": safe_index(body_order, "right_knee_link"),
    "ra": safe_index(body_order, "right_ankle_roll_link", "right_ankle_pitch_link", "right_toe_link"),
  }
  flexions = []
  for side in ("l", "r"):
    hip_id, knee_id, ankle_id = ids[f"{side}h"], ids[f"{side}k"], ids[f"{side}a"]
    if hip_id is None or knee_id is None or ankle_id is None:
      continue
    thigh = pos[:, hip_id] - pos[:, knee_id]
    shank = pos[:, ankle_id] - pos[:, knee_id]
    denom = np.linalg.norm(thigh, axis=1) * np.linalg.norm(shank, axis=1)
    valid = denom > 1e-8
    cos_angle = np.ones(pos.shape[0])
    cos_angle[valid] = np.sum(thigh[valid] * shank[valid], axis=1) / denom[valid]
    knee_angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    flexions.append(np.pi - knee_angle)
  if not flexions:
    return None
  return np.mean(np.stack(flexions, axis=0), axis=0)


def torso_upright_cosine(body_order: list[str], pos: np.ndarray) -> np.ndarray | None:
  pelvis_id = safe_index(body_order, "pelvis_contour_link", "pelvis")
  upper_id = safe_index(body_order, "head_mocap", "head_link", "torso_link", "waist_roll_link", "waist_yaw_link")
  if pelvis_id is None or upper_id is None or pelvis_id == upper_id:
    return None
  axis = pos[:, upper_id] - pos[:, pelvis_id]
  norm = np.linalg.norm(axis, axis=1)
  valid = norm > 1e-8
  cos = np.zeros(pos.shape[0], dtype=np.float64)
  cos[valid] = axis[valid, 2] / norm[valid]
  return cos


def longest_true_segment(mask: np.ndarray) -> tuple[int | None, int | None, int]:
  best_start: int | None = None
  best_end: int | None = None
  best_len = 0
  start: int | None = None
  for i, value in enumerate(mask):
    if value and start is None:
      start = i
    if (not value or i == len(mask) - 1) and start is not None:
      end = i + 1 if value and i == len(mask) - 1 else i
      length = end - start
      if length > best_len:
        best_start, best_end, best_len = start, end, length
      start = None
  return best_start, best_end, best_len


def quat_xyzw_to_yaw(quat: np.ndarray) -> np.ndarray:
  x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
  siny_cosp = 2.0 * (w * z + x * y)
  cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
  return np.arctan2(siny_cosp, cosy_cosp)


def circular_mean(angles: np.ndarray) -> float:
  return float(math.atan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))


def local_xy(points_xy: np.ndarray, center_xy: np.ndarray, yaw: float) -> np.ndarray:
  delta = points_xy - center_xy[None, :]
  c = math.cos(-yaw)
  s = math.sin(-yaw)
  rot = np.array([[c, -s], [s, c]])
  return delta @ rot.T


def analyze_motion(path: Path, args: SimpleNamespace) -> SittingSupportResult:
  robot, frames = load_robot_motion(path)
  fps = float(robot.get("fps", 30.0))
  body_order, pos = body_positions(robot, frames)
  root_quat = quaternions_to_xyzw(frames[:, 3:7], robot.get("quat_order"))
  num_frames = frames.shape[0]

  pelvis_id = safe_index(body_order, "pelvis_contour_link", "pelvis")
  if pelvis_id is None:
    raise ValueError("body_order does not contain pelvis or pelvis_contour_link")

  ground_z = estimate_ground_z(body_order, pos)
  pelvis = pos[:, pelvis_id]
  pelvis_height = pelvis[:, 2] - ground_z
  pelvis_ref_height = float(np.nanpercentile(pelvis_height, 90.0))
  height_threshold = min(args.low_height_ratio * pelvis_ref_height, pelvis_ref_height - args.low_height_drop)
  low_pelvis = pelvis_height < height_threshold

  knee_flex = knee_flexion_from_joints(robot, frames)
  if knee_flex is None:
    knee_flex = knee_flexion_from_body_positions(body_order, pos)
  bent_knees = np.ones(num_frames, dtype=bool) if knee_flex is None else knee_flex > args.knee_flex_threshold

  torso_cos = torso_upright_cosine(body_order, pos)
  upright_torso = (
    np.ones(num_frames, dtype=bool) if torso_cos is None else torso_cos > args.torso_upright_cos_threshold
  )
  sitting_mask = low_pelvis & bent_knees & upright_torso
  start, end, seg_len = longest_true_segment(sitting_mask)
  min_frames = max(1, int(round(args.min_duration * fps)))
  requires_support = seg_len >= min_frames

  if knee_flex is None:
    knee_score = 0.55
    knee_mean = None
  else:
    knee_mean = float(np.nanmean(knee_flex[start:end])) if start is not None and end is not None else float(np.nanmean(knee_flex))
    knee_score = float(np.clip((knee_mean - args.knee_flex_threshold) / 0.6, 0.0, 1.0))
  if torso_cos is None:
    torso_score = 0.55
    torso_mean = None
  else:
    torso_mean = float(np.nanmean(torso_cos[start:end])) if start is not None and end is not None else float(np.nanmean(torso_cos))
    torso_score = float(
      np.clip(
        (torso_mean - args.torso_upright_cos_threshold)
        / max(1.0 - args.torso_upright_cos_threshold, 1e-6),
        0.0,
        1.0,
      )
    )
  drop_score = float(np.clip((pelvis_ref_height - np.nanpercentile(pelvis_height, 10.0)) / max(args.low_height_drop, 1e-6), 0.0, 1.0))
  duration_score = float(np.clip(seg_len / max(min_frames, 1), 0.0, 1.0))
  confidence = round(0.38 * drop_score + 0.27 * knee_score + 0.20 * torso_score + 0.15 * duration_score, 3)

  reason = (
    f"pelvis low for {seg_len} frames (threshold {height_threshold:.3f}m above ground); "
    f"knee flexion {'unavailable' if knee_flex is None else f'{knee_mean:.3f} rad'}; "
    f"torso upright cos {'unavailable' if torso_cos is None else f'{torso_mean:.3f}'} "
    f"(threshold {args.torso_upright_cos_threshold:.3f})"
  )

  support_values: dict[str, float | None] = {
    "top_center_x": None,
    "top_center_y": None,
    "top_z": None,
    "yaw": None,
    "box_center_x": None,
    "box_center_y": None,
    "box_center_z": None,
    "box_size_x": None,
    "box_size_y": None,
    "box_size_z": None,
  }
  pelvis_sitting_height: float | None = None
  sitting_duration_s = 0.0
  if requires_support and start is not None and end is not None:
    sit_pelvis = pelvis[start:end]
    pelvis_sitting_height = float(np.nanmedian(sit_pelvis[:, 2] - ground_z))
    center_xy = np.nanmedian(sit_pelvis[:, :2], axis=0)
    yaw = circular_mean(quat_xyzw_to_yaw(root_quat[start:end]))
    sit_local_xy = local_xy(sit_pelvis[:, :2], center_xy, yaw)
    span_xy = np.nanpercentile(sit_local_xy, 95.0, axis=0) - np.nanpercentile(sit_local_xy, 5.0, axis=0)
    size_x = max(args.min_support_size, float(span_xy[0] + 2.0 * args.support_margin))
    size_y = max(args.min_support_size, float(span_xy[1] + 2.0 * args.support_margin))
    top_z = float(np.nanmedian(sit_pelvis[:, 2]) - args.pelvis_seat_offset)
    thickness = float(args.support_thickness)
    support_values.update(
      {
        "top_center_x": float(center_xy[0]),
        "top_center_y": float(center_xy[1]),
        "top_z": top_z,
        "yaw": yaw,
        "box_center_x": float(center_xy[0]),
        "box_center_y": float(center_xy[1]),
        "box_center_z": top_z - 0.5 * thickness,
        "box_size_x": size_x,
        "box_size_y": size_y,
        "box_size_z": thickness,
      }
    )
    sitting_duration_s = float((end - start) / fps)

  return SittingSupportResult(
    file=path.name,
    requires_support=requires_support,
    confidence=confidence,
    reason=reason,
    num_frames=int(num_frames),
    fps=fps,
    sitting_start_frame=start if requires_support else None,
    sitting_end_frame=(end - 1) if requires_support and end is not None else None,
    sitting_duration_s=sitting_duration_s,
    sitting_frame_fraction=float(np.mean(sitting_mask)),
    ground_z=ground_z,
    pelvis_ref_height=pelvis_ref_height,
    pelvis_sitting_height=pelvis_sitting_height,
    knee_flex_mean_rad=knee_mean,
    torso_upright_mean_cos=torso_mean,
    support_top_center_x=support_values["top_center_x"],
    support_top_center_y=support_values["top_center_y"],
    support_top_z=support_values["top_z"],
    support_yaw_rad=support_values["yaw"],
    support_box_center_x=support_values["box_center_x"],
    support_box_center_y=support_values["box_center_y"],
    support_box_center_z=support_values["box_center_z"],
    support_box_size_x=support_values["box_size_x"],
    support_box_size_y=support_values["box_size_y"],
    support_box_size_z=support_values["box_size_z"],
  )


def skeleton_edges(body_order: list[str]) -> list[tuple[int, int]]:
  edge_names = [
    ("pelvis", "pelvis_contour_link"),
    ("pelvis", "left_hip_pitch_link"),
    ("left_hip_pitch_link", "left_hip_roll_link"),
    ("left_hip_roll_link", "left_hip_yaw_link"),
    ("left_hip_yaw_link", "left_knee_link"),
    ("left_knee_link", "left_ankle_pitch_link"),
    ("left_ankle_pitch_link", "left_ankle_roll_link"),
    ("left_ankle_roll_link", "left_toe_link"),
    ("pelvis", "right_hip_pitch_link"),
    ("right_hip_pitch_link", "right_hip_roll_link"),
    ("right_hip_roll_link", "right_hip_yaw_link"),
    ("right_hip_yaw_link", "right_knee_link"),
    ("right_knee_link", "right_ankle_pitch_link"),
    ("right_ankle_pitch_link", "right_ankle_roll_link"),
    ("right_ankle_roll_link", "right_toe_link"),
    ("pelvis", "waist_yaw_link"),
    ("waist_yaw_link", "waist_roll_link"),
    ("waist_roll_link", "torso_link"),
    ("torso_link", "head_link"),
    ("head_link", "head_mocap"),
    ("torso_link", "left_shoulder_pitch_link"),
    ("left_shoulder_pitch_link", "left_shoulder_roll_link"),
    ("left_shoulder_roll_link", "left_shoulder_yaw_link"),
    ("left_shoulder_yaw_link", "left_elbow_link"),
    ("left_elbow_link", "left_wrist_roll_link"),
    ("left_wrist_roll_link", "left_wrist_pitch_link"),
    ("left_wrist_pitch_link", "left_wrist_yaw_link"),
    ("left_wrist_yaw_link", "left_rubber_hand"),
    ("torso_link", "right_shoulder_pitch_link"),
    ("right_shoulder_pitch_link", "right_shoulder_roll_link"),
    ("right_shoulder_roll_link", "right_shoulder_yaw_link"),
    ("right_shoulder_yaw_link", "right_elbow_link"),
    ("right_elbow_link", "right_wrist_roll_link"),
    ("right_wrist_roll_link", "right_wrist_pitch_link"),
    ("right_wrist_pitch_link", "right_wrist_yaw_link"),
    ("right_wrist_yaw_link", "right_rubber_hand"),
  ]
  edges = []
  for a, b in edge_names:
    ia = safe_index(body_order, a)
    ib = safe_index(body_order, b)
    if ia is not None and ib is not None:
      edges.append((ia, ib))
  return edges


def support_box_corners(result: SittingSupportResult) -> np.ndarray | None:
  if result.support_box_center_x is None or result.support_yaw_rad is None:
    return None
  cx = result.support_box_center_x
  cy = result.support_box_center_y
  cz = result.support_box_center_z
  sx = result.support_box_size_x
  sy = result.support_box_size_y
  sz = result.support_box_size_z
  yaw = result.support_yaw_rad
  if None in (cy, cz, sx, sy, sz):
    return None
  local = np.array(
    [
      [-sx / 2, -sy / 2, -sz / 2],
      [sx / 2, -sy / 2, -sz / 2],
      [sx / 2, sy / 2, -sz / 2],
      [-sx / 2, sy / 2, -sz / 2],
      [-sx / 2, -sy / 2, sz / 2],
      [sx / 2, -sy / 2, sz / 2],
      [sx / 2, sy / 2, sz / 2],
      [-sx / 2, sy / 2, sz / 2],
    ],
    dtype=np.float64,
  )
  c = math.cos(yaw)
  s = math.sin(yaw)
  rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
  return local @ rot.T + np.array([cx, cy, cz])


def sanitize_motion_dir(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def support_box_edges() -> list[list[int]]:
    return [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ]


def compute_view_bounds(pos: np.ndarray, box: np.ndarray | None) -> tuple[list[float], float]:
    all_points = pos.reshape(-1, 3)
    if box is not None:
        all_points = np.concatenate([all_points, box], axis=0)
    mins = np.nanmin(all_points, axis=0)
    maxs = np.nanmax(all_points, axis=0)
    center = (mins + maxs) / 2.0
    radius = max(float(np.nanmax(maxs - mins)) / 2.0, 0.5)
    return np.round(center, 6).tolist(), radius


def sample_frame_ids(num_frames: int, stride: int, max_frames: int) -> np.ndarray:
    stride = max(1, int(stride))
    max_frames = max(2, int(max_frames))
    frame_ids = np.arange(0, num_frames, stride, dtype=int)
    if len(frame_ids) > max_frames:
        frame_ids = frame_ids[np.linspace(0, len(frame_ids) - 1, max_frames, dtype=int)]
    return frame_ids


def sanitize_file(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def parse_float_list(value: str | None, default: list[float], expected_len: int) -> list[float]:
    if not value:
        return default.copy()
    parts = [float(x) for x in value.split()]
    if len(parts) != expected_len:
        return default.copy()
    return parts


def parse_urdf_visual_model(urdf_path: Path) -> dict[str, Any]:
    urdf_path = sanitize_file(urdf_path)
    if not urdf_path.is_file():
        return {"urdf": str(urdf_path), "visuals": [], "error": f"URDF file does not exist: {urdf_path}"}

    root = ET.parse(urdf_path).getroot()
    urdf_dir = urdf_path.parent
    materials: dict[str, list[float]] = {}
    for material in root.findall("material"):
        name = material.attrib.get("name", "")
        color = material.find("color")
        if name and color is not None:
            materials[name] = parse_float_list(color.attrib.get("rgba"), [0.75, 0.75, 0.75, 1.0], 4)

    fixed_joints: dict[str, dict[str, Any]] = {}
    for joint in root.findall("joint"):
      child = joint.find("child")
      parent = joint.find("parent")
      if child is None or parent is None:
        continue
      origin = joint.find("origin")
      fixed_joints[child.attrib.get("link", "")] = {
        "parent": parent.attrib.get("link", ""),
        "type": joint.attrib.get("type", ""),
        "origin": {
          "xyz": parse_float_list(origin.attrib.get("xyz") if origin is not None else None, [0.0, 0.0, 0.0], 3),
          "rpy": parse_float_list(origin.attrib.get("rpy") if origin is not None else None, [0.0, 0.0, 0.0], 3),
        },
      }

    visuals: list[dict[str, Any]] = []
    for link in root.findall("link"):
        link_name = link.attrib.get("name", "")
        for visual_id, visual in enumerate(link.findall("visual")):
            geometry = visual.find("geometry")
            mesh = geometry.find("mesh") if geometry is not None else None
            if mesh is None:
                continue
            filename = mesh.attrib.get("filename", "")
            if not filename or filename.startswith("package://"):
                continue
            mesh_path = (urdf_dir / filename).resolve()
            if urdf_dir not in mesh_path.parents or not mesh_path.is_file():
                continue

            origin = visual.find("origin")
            xyz = parse_float_list(origin.attrib.get("xyz") if origin is not None else None, [0.0, 0.0, 0.0], 3)
            rpy = parse_float_list(origin.attrib.get("rpy") if origin is not None else None, [0.0, 0.0, 0.0], 3)
            scale = parse_float_list(mesh.attrib.get("scale"), [1.0, 1.0, 1.0], 3)

            rgba = [0.74, 0.76, 0.78, 1.0]
            material = visual.find("material")
            material_name = ""
            if material is not None:
                material_name = material.attrib.get("name", "")
                inline_color = material.find("color")
                if inline_color is not None:
                    rgba = parse_float_list(inline_color.attrib.get("rgba"), rgba, 4)
                elif material_name in materials:
                    rgba = materials[material_name]

            rel_path = mesh_path.relative_to(urdf_dir).as_posix()
            visuals.append(
                {
                    "id": f"{link_name}:{visual_id}",
                    "link": link_name,
                    "mesh": rel_path,
                    "meshUrl": "/api/mesh?" + urllib.parse.urlencode({"urdf": str(urdf_path), "file": rel_path}),
                    "origin": {"xyz": xyz, "rpy": rpy},
                    "scale": scale,
                    "rgba": rgba,
                    "material": material_name,
                }
            )

    return {"urdf": str(urdf_path), "visuals": visuals, "fixedJoints": fixed_joints, "error": None}


def discover_datasets(motion_root: Path, pattern: str) -> list[dict[str, Any]]:
  datasets: list[dict[str, Any]] = []
  for path in sorted(motion_root.iterdir()):
    if path.is_dir():
      count = sum(1 for _ in path.glob(pattern))
      if count:
        datasets.append({"name": path.name, "count": count})
  root_count = sum(1 for _ in motion_root.glob(pattern))
  if root_count:
    datasets.insert(0, {"name": ".", "count": root_count})
  return datasets


def dataset_path(motion_root: Path, dataset: str) -> Path:
  if dataset in ("", "."):
    return motion_root
  path = (motion_root / dataset).resolve()
  if motion_root != path and motion_root not in path.parents:
    raise ValueError(f"Invalid dataset: {dataset}")
  if not path.is_dir():
    raise ValueError(f"Dataset directory does not exist: {dataset}")
  return path


def discover_object_urdfs(object_urdf_dir: Path) -> dict[str, str]:
  object_urdf_dir = sanitize_file(object_urdf_dir)
  if not object_urdf_dir.is_dir():
    return {}
  return {path.stem.lower(): str(path.resolve()) for path in sorted(object_urdf_dir.glob("*.urdf"))}


def infer_object_name(filename: str, data: dict[str, Any], object_urdfs: dict[str, str]) -> str | None:
  top_level = [k for k, v in data.items() if k != "robot" and isinstance(v, dict) and "frames" in v]
  for name in top_level:
    if name.lower() in object_urdfs:
      return name.lower()
  lower = filename.lower()
  for name in sorted(object_urdfs, key=len, reverse=True):
    if name in lower:
      return name
  return top_level[0].lower() if top_level else None


def extract_object_motions(
  data: dict[str, Any], frame_ids: np.ndarray, object_urdfs: dict[str, str]
) -> list[dict[str, Any]]:
  objects = []
  for key, value in data.items():
    if key == "robot" or not isinstance(value, dict) or "frames" not in value:
      continue
    frames = np.asarray(value["frames"], dtype=np.float64)
    if frames.ndim != 2 or frames.shape[1] < 7:
      continue
    ids = frame_ids[frame_ids < frames.shape[0]]
    object_name = key.lower()
    poses = frames[ids, :7].copy()
    poses[:, 3:7] = quaternions_to_xyzw(poses[:, 3:7], value.get("quat_order"))
    objects.append(
      {
        "name": object_name,
        "label": key,
        "defaultUrdf": object_urdfs.get(object_name),
        "size": value.get("size"),
        "poses": np.round(poses, 6).tolist(),
        "sourceFrameIds": [int(x) for x in ids],
      }
    )
  return objects


def extract_heightmaps(
  robot: dict[str, Any], frames: np.ndarray, frame_ids: np.ndarray, max_cells: int = 24, scale: float = 0.8
) -> dict[str, Any] | None:
  maps = robot.get("local_heightmaps")
  if maps is None:
    maps = robot.get("local_heightmap")
  if maps is None:
    return None
  arr = np.asarray(maps, dtype=np.float64)
  if arr.ndim != 3 or arr.size == 0:
    return None
  ids = frame_ids[frame_ids < arr.shape[0]]
  sampled = arr[ids] * scale
  root_pos = frames[ids, 0:3]
  root_quat = quaternions_to_xyzw(frames[ids, 3:7], robot.get("quat_order"))

  # Match MotionHeightmapFeature: heightmap is scaled, auto-offset so that
  # robot_root_z + min(local_heightmap) lands on the local ground height.
  offset = root_pos[:, 2, None, None] + np.min(sampled, axis=(1, 2), keepdims=True)
  sampled = sampled - offset
  step_y = max(1, int(math.ceil(sampled.shape[1] / max_cells)))
  step_x = max(1, int(math.ceil(sampled.shape[2] / max_cells)))
  sampled = sampled[:, ::step_y, ::step_x]
  metadata = robot.get("heightmap_metadata", {})
  grid_config = metadata.get("grid_config", [1.6, arr.shape[1]])
  grid_size = float(grid_config[0]) if len(grid_config) >= 1 else 1.6
  return {
    "frames": np.round(sampled, 5).tolist(),
    "rootPos": np.round(root_pos, 6).tolist(),
    "rootQuat": np.round(root_quat, 6).tolist(),
    "sourceFrameIds": [int(x) for x in ids],
    "metadata": metadata,
    "gridSize": [grid_size, grid_size],
    "scale": scale,
    "originalShape": [int(arr.shape[1]), int(arr.shape[2])],
    "sampleStep": [step_y, step_x],
  }


def build_motion_payload(
    path: Path,
    analysis_args: SimpleNamespace,
    stride: int,
    max_frames: int,
    object_urdfs: dict[str, str] | None = None,
) -> dict[str, Any]:
    object_urdfs = object_urdfs or {}
    data = load_motion(path)
    result = analyze_motion(path, analysis_args)
    robot = data["robot"]
    frames = np.asarray(robot["frames"], dtype=np.float64)
    body_order, pos = body_positions(robot, frames)
    quat = body_quaternions(robot, frames)
    edges = skeleton_edges(body_order)
    pelvis_id = safe_index(body_order, "pelvis_contour_link", "pelvis")
    pelvis = pos[:, pelvis_id] if pelvis_id is not None else pos[:, 0]
    box = support_box_corners(result)
    frame_ids = sample_frame_ids(pos.shape[0], stride, max_frames)
    objects = extract_object_motions(data, frame_ids, object_urdfs)
    heightmaps = extract_heightmaps(robot, frames, frame_ids)

    bounds_extra = [box] if box is not None else []
    for obj in objects:
        poses = np.asarray(obj["poses"], dtype=np.float64)
        if poses.size:
            bounds_extra.append(poses[:, :3])
    all_box = np.concatenate(bounds_extra, axis=0) if bounds_extra else None
    center, radius = compute_view_bounds(pos, all_box)

    sitting_mask = []
    for frame_id in frame_ids:
        sitting_mask.append(
            result.sitting_start_frame is not None
            and result.sitting_end_frame is not None
            and result.sitting_start_frame <= int(frame_id) <= result.sitting_end_frame
        )

    return {
        "file": path.name,
        "analysis": asdict(result),
        "bodyOrder": body_order,
        "edges": [[int(a), int(b)] for a, b in edges],
        "frames": np.round(pos[frame_ids], 6).tolist(),
        "bodyQuats": np.round(quat[frame_ids], 6).tolist(),
        "sourceFrameIds": [int(x) for x in frame_ids],
        "sittingMask": sitting_mask,
        "pelvisPath": np.round(pelvis, 6).tolist(),
        "supportBox": None if box is None else np.round(box, 6).tolist(),
        "supportBoxEdges": support_box_edges(),
        "objects": objects,
        "heightmaps": heightmaps,
        "center": center,
        "radius": radius,
        "fps": float(robot.get("fps", 30.0)),
        "totalFrames": int(pos.shape[0]),
    }


# Frontend is intentionally kept in a separate HTML file.


class MotionViewerHandler(BaseHTTPRequestHandler):
    server: "MotionViewerServer"

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}")

    def send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, text: str, status: HTTPStatus = HTTPStatus.OK, content_type: str = "text/plain") -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, content_type: str = "application/octet-stream") -> None:
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        try:
            if parsed.path == "/":
                self.send_file(self.server.frontend_html, "text/html")
            elif parsed.path == "/api/motions":
                query = urllib.parse.parse_qs(parsed.query)
                dataset = query.get("dataset", [self.server.default_dataset])[0]
                data_dir = dataset_path(self.server.motion_dir, dataset)
                files = [p.name for p in sorted(data_dir.glob(self.server.pattern))]
                self.send_json(
                    {
                        "motionDir": str(self.server.motion_dir),
                        "dataset": dataset,
                        "datasets": self.server.datasets,
                        "urdf": str(self.server.urdf_path),
                        "objectUrdfs": self.server.object_urdfs,
                        "files": files,
                        "defaultStride": self.server.default_stride,
                        "defaultMaxFrames": self.server.default_max_frames,
                        "thresholds": analysis_args_to_dict(self.server.analysis_args),
                    }
                )
            elif parsed.path == "/api/robot_model":
                query = urllib.parse.parse_qs(parsed.query)
                urdf = Path(query.get("urdf", [str(self.server.urdf_path)])[0])
                self.send_json(parse_urdf_visual_model(urdf))
            elif parsed.path == "/api/object_model":
                query = urllib.parse.parse_qs(parsed.query)
                object_name = query.get("name", [""])[0].lower()
                urdf_value = query.get("urdf", [self.server.object_urdfs.get(object_name, "")])[0]
                if not urdf_value:
                    self.send_json({"error": f"No URDF configured for object: {object_name}"}, HTTPStatus.BAD_REQUEST)
                    return
                self.send_json(parse_urdf_visual_model(Path(urdf_value)))
            elif parsed.path == "/api/mesh":
                query = urllib.parse.parse_qs(parsed.query)
                filename = query.get("file", [""])[0]
                urdf_value = query.get("urdf", [str(self.server.urdf_path)])[0]
                if not filename:
                    self.send_json({"error": "Missing file query parameter"}, HTTPStatus.BAD_REQUEST)
                    return
                urdf_dir = sanitize_file(Path(urdf_value)).parent
                path = (urdf_dir / filename).resolve()
                if urdf_dir not in path.parents or not path.is_file():
                    self.send_json({"error": f"Invalid mesh file: {filename}"}, HTTPStatus.BAD_REQUEST)
                    return
                content_type = "model/stl" if path.suffix.lower() == ".stl" else "text/plain"
                self.send_file(path, content_type)
            elif parsed.path == "/api/motion":
                query = urllib.parse.parse_qs(parsed.query)
                dataset = query.get("dataset", [self.server.default_dataset])[0]
                filename = query.get("file", [""])[0]
                stride = int(query.get("stride", [self.server.default_stride])[0])
                max_frames = int(query.get("max_frames", [self.server.default_max_frames])[0])
                if not filename:
                    self.send_json({"error": "Missing file query parameter"}, HTTPStatus.BAD_REQUEST)
                    return
                data_dir = dataset_path(self.server.motion_dir, dataset)
                path = (data_dir / filename).resolve()
                if data_dir not in path.parents or not path.is_file():
                    self.send_json({"error": f"Invalid motion file: {filename}"}, HTTPStatus.BAD_REQUEST)
                    return
                analysis_args = analysis_args_from_query(query, self.server.analysis_args)
                payload = build_motion_payload(path, analysis_args, stride, max_frames, self.server.object_urdfs)
                payload["dataset"] = dataset
                payload["thresholds"] = analysis_args_to_dict(analysis_args)
                self.send_json(payload)
            else:
                self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001 - report server/API errors to browser.
            self.send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


class MotionViewerServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], args: argparse.Namespace):
        super().__init__(address, MotionViewerHandler)
        self.motion_dir = sanitize_motion_dir(args.motion_dir)
        self.urdf_path = sanitize_file(args.urdf)
        self.urdf_dir = self.urdf_path.parent
        self.robot_model = parse_urdf_visual_model(self.urdf_path)
        self.object_urdf_dir = sanitize_file(args.object_urdf_dir)
        self.object_urdfs = discover_object_urdfs(self.object_urdf_dir)
        self.frontend_html = sanitize_file(args.frontend_html)
        if not self.frontend_html.is_file():
          raise FileNotFoundError(f"Frontend HTML does not exist: {self.frontend_html}")
        self.default_dataset = args.default_dataset
        self.pattern = args.pattern
        self.datasets = discover_datasets(self.motion_dir, self.pattern)
        self.default_stride = args.default_stride
        self.default_max_frames = args.default_max_frames
        self.analysis_args = make_analysis_args(args)


def main() -> None:
    args = parse_args()
    motion_dir = sanitize_motion_dir(args.motion_dir)
    if not motion_dir.is_dir():
        raise SystemExit(f"Motion directory does not exist: {motion_dir}")
    server = MotionViewerServer((args.host, args.port), args)
    url = f"http://{args.host}:{args.port}"
    print(f"Serving {motion_dir}")
    print(f"Open {url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
