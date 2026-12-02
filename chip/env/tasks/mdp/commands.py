import math
import os
import pathlib
from abc import abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import MISSING
from enum import Enum
from pprint import pprint
from typing import Iterable, Union

import h5py
import numpy as np
import torch
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.utils import configclass
from tqdm import tqdm

import chip.env.tasks.utils.math as math_utils
from chip.env.tasks.mdp.scene import SceneManager
from chip.env.tasks.utils.common import load_file
from chip.utils.motion_hdf5 import is_json_compatible_hdf5, read_hdf5_motion_file


class MotionSampleType(Enum):
    Start = 0  # 首步开始
    Adaptive = 1  # 自适应采样
    Uniform = 2  # 均匀采样
    Weighted = 3  # 加权采样
    Hybrid = 4  # 混合采样 (start + uniform)


@configclass
class MotionCommandCfg:
    """Configuration for the motion command."""

    asset_name: str = MISSING
    anchor_body_name: str = MISSING
    body_names: Iterable[str] = MISSING
    joint_names: Iterable[str] = MISSING
    motion_files: Union[str, Iterable[str]] = MISSING
    motion_weights: Union[float, Iterable[float]] = None
    motion_include_keys: Union[str, Iterable[str]] = None
    motion_exclude_keys: Union[str, Iterable[str]] = None
    motion_extend_time: float = 0.0

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}
    joint_position_range: tuple[float, float] = ()
    joint_velocity_range: tuple[float, float] = ()

    adaptive_kernel_size: int = 3
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001

    hybrid_start_ratio: float = 0.5  # Probability of using start sampling in Hybrid mode
    reset_with_default_pose_ratio: float = 0.0
    clip_boundary_mode: str = "reset"  # Supported: "reset", "legacy_slide"

    sample_type: Enum = MotionSampleType.Adaptive

    # Expert mapping for MoE networks
    num_experts: int = None  # Number of experts; if None, expert_label = motion_id
    expert_mapping: list[dict] = None  # List of dicts: {"folders": [...], "patterns": [...], "expert_id": int}


class MotionData:
    def __init__(self, fps, quat_order, joint_order=None, body_order=None):
        self.quat_order = quat_order
        self.joint_order = joint_order
        self.num_joints = len(self.joint_order) if self.joint_order is not None else 0
        # TODO: remove hardcode pelvis link name
        if body_order is not None and "pelvis" not in body_order:
            if "pelvis_contour_link" in body_order:
                body_order[body_order.index("pelvis_contour_link")] = "pelvis"
        self.body_order = body_order
        self.num_bodies = len(self.body_order) if self.body_order is not None else 0

        self.frame_rate = fps
        self.frame_step = 1.0 / self.frame_rate

    def get_frames(self, sim_frame_times, sim_quat_order, sim_joint_order, sim_body_order):
        if sim_joint_order is not None:
            if self.num_joints > 0:
                for k in sim_joint_order:
                    assert k in self.joint_order, f"Joint `{k}` not exist  in motion"
                joint_mapping = [self.joint_order.index(k) for k in sim_joint_order]
            else:
                raise ValueError("No available joint pos in the mocap file or the joint_order is not all matched.")
        if sim_body_order is not None:
            if self.num_bodies > 0:
                for k in sim_body_order:
                    assert k in self.body_order, f"Body `{k}` not exist in motion"
                body_mapping = [self.body_order.index(k) for k in sim_body_order]
            else:
                raise ValueError("No available body pose in the mocap file or the body_order is not all matched.")

        frame_id = sim_frame_times / self.frame_step
        frame_int = torch.floor(frame_id).long()
        frame_frac = (frame_id - frame_int).unsqueeze(dim=-1)

        root_pose_0 = self.get_root_pose(frame_int)
        root_pose_1 = self.get_root_pose(frame_int + 1)
        root_pos = self.link_pos_interpolation(root_pose_0[..., :3], root_pose_1[..., :3], frame_frac)
        root_quat = self.link_quat_interpolation(root_pose_0[..., 3:], root_pose_1[..., 3:], frame_frac)
        if sim_quat_order == "xyzw":
            root_quat = math_utils.convert_quat(root_quat)
        root_lin_vel = self.lin_vel_interpolation(root_pose_0[..., :3], root_pose_1[..., :3], self.frame_step)
        root_ang_vel = self.ang_vel_interpolation(root_pose_0[..., 3:], root_pose_1[..., 3:], self.frame_step)
        frames = {
            "root_pos": root_pos,
            "root_quat": root_quat,
            "root_lin_vel": root_lin_vel,
            "root_ang_vel": root_ang_vel,
        }

        local_heightmaps = self.get_local_heightmap(frame_int)
        if local_heightmaps is not None:
            frames["local_heightmaps"] = local_heightmaps

        if sim_joint_order is not None:
            q0 = self.get_joint_position(frame_int)
            q1 = self.get_joint_position(frame_int + 1)
            joint_pos = self.joint_pos_interpolation(q0, q1, frame_frac)
            joint_vel = self.joint_vel_interpolation(q0, q1, self.frame_step)
            frames["joint_pos"] = joint_pos[:, joint_mapping]
            frames["joint_vel"] = joint_vel[:, joint_mapping]

        if sim_body_order is not None:
            all_body_positions_0, all_body_quaternions_0 = self.get_all_body_pose(frame_int)
            all_body_positions_1, all_body_quaternions_1 = self.get_all_body_pose(frame_int + 1)
            body_pos = self.link_pos_interpolation(all_body_positions_0, all_body_positions_1, frame_frac)
            frames["body_pos_w"] = body_pos.view(-1, self.num_bodies, 3)[:, body_mapping]
            body_lin_vel = self.lin_vel_interpolation(all_body_positions_0, all_body_positions_1, self.frame_step)
            frames["body_lin_vel_w"] = body_lin_vel.view(-1, self.num_bodies, 3)[:, body_mapping]

            body_quat = self.link_quat_interpolation(
                all_body_quaternions_0.reshape(-1, 4),
                all_body_quaternions_1.reshape(-1, 4),
                frame_frac.unsqueeze(1).repeat(1, self.num_bodies, 1).reshape(-1, 1),
            )
            frames["body_quat_w"] = body_quat.view(-1, self.num_bodies, 4)[:, body_mapping]
            if sim_quat_order == "xyzw":
                frames["body_quat_w"] = math_utils.convert_quat(frames["body_quat_w"])
            body_lin_vel = self.ang_vel_interpolation(
                all_body_quaternions_0.reshape(-1, 4), all_body_quaternions_1.reshape(-1, 4), self.frame_step
            )
            frames["body_ang_vel_w"] = body_lin_vel.view(-1, self.num_bodies, 3)[:, body_mapping]

        return frames

    @abstractmethod
    def get_root_pose(self, ind):
        pass

    @abstractmethod
    def get_joint_position(self, ind):
        pass

    @abstractmethod
    def get_all_body_pose(self, ind):
        pass

    def get_local_heightmap(self, ind):
        return None

    @staticmethod
    def link_pos_interpolation(p0, p1, frac):
        return p0 + frac * (p1 - p0)

    def link_quat_interpolation(self, quat0, quat1, frac):
        if self.quat_order == "xyzw":
            quat0 = math_utils.convert_quat(quat0, "wxyz")
            quat1 = math_utils.convert_quat(quat1, "wxyz")

        quat_diff = math_utils.quat_mul(math_utils.quat_conjugate(quat0), quat1)
        rotvec_diff = math_utils.axis_angle_from_quat(quat_diff)
        # Relative rotations to apply
        rot = math_utils.quat_from_rotvec(frac * rotvec_diff)
        return math_utils.quat_unique(math_utils.quat_mul(quat0, rot))

    @staticmethod
    def lin_vel_interpolation(p0, p1, delta_t):
        return (p1 - p0) / delta_t

    def ang_vel_interpolation(self, quat0, quat1, delta_t):
        if self.quat_order == "xyzw":
            quat0 = math_utils.convert_quat(quat0, "wxyz")
            quat1 = math_utils.convert_quat(quat1, "wxyz")

        quat_diff = math_utils.quat_mul(math_utils.quat_conjugate(quat0), quat1)
        return math_utils.axis_angle_from_quat(quat_diff) / delta_t

    @staticmethod
    def joint_pos_interpolation(q0, q1, frac):
        return q0 + frac * (q1 - q0)

    @staticmethod
    def joint_vel_interpolation(q0, q1, delta_t):
        return (q1 - q0) / delta_t


class Hdf5MotionData(MotionData):
    """Load the legacy robot-only HDF5 ``observations/...`` layout."""

    def __init__(self, input, device="cpu"):
        frequency = input.attrs["frequency"]
        joint_names = [
            self.decode_bytes_to_string(item) for item in input["observations/joint/robot/names"][:].tolist()
        ]
        link_names = [self.decode_bytes_to_string(item) for item in input["observations/cartesian/names"][:].tolist()]
        super().__init__(frequency, "xyzw", joint_names, link_names)

        self._root_pose = torch.from_numpy(input["observations/cartesian/root"][:]).float().to(device)
        self._joint_position = torch.from_numpy(input["observations/joint/robot/position"][:]).float().to(device)
        self._all_link_pose = {}
        for link in self.body_order:
            temp = input[f"observations/cartesian/{link}"][:]
            self._all_link_pose[link] = torch.from_numpy(temp).float().to(device)
        self.frame_num = self._joint_position.shape[0]
        self.frame_time = self.frame_num * self.frame_step

    def get_root_pose(self, ind):
        return self._root_pose[ind]

    def get_joint_position(self, ind):
        return self._joint_position[ind]

    def get_all_body_pose(self, ind):
        link_pos_list = []
        link_quat_list = []
        for link in self.body_order:
            link_data = self._all_link_pose[link][ind]
            link_pos_list.append(link_data[..., :3])
            link_quat_list.append(link_data[..., 3:])

        all_link_positions = torch.cat(link_pos_list, dim=-1)
        all_link_quaternions = torch.cat(link_quat_list, dim=-1)
        return all_link_positions, all_link_quaternions

    def decode_bytes_to_string(self, item):
        return item.decode("utf-8") if isinstance(item, bytes) else item


class JsonMotionData(MotionData):
    def __init__(
        self,
        frames,
        fps,
        quat_order,
        joint_order=None,
        body_order=None,
        text_anno=None,
        text_annotation=None,
        clip_text_embedding=None,
        clip_text_embedding_meta=None,
        local_heightmaps=None,
        heightmap_metadata=None,
        device="cpu",
        **kwargs,
    ):
        super().__init__(fps, quat_order, joint_order, body_order)
        self.frame_data = torch.from_numpy(np.array(frames)).float().to(device)
        self.frame_num, self.frame_dim = self.frame_data.shape
        self.frame_time = self.frame_num * self.frame_step

        self.local_heightmaps = None
        if local_heightmaps is not None:
            self.local_heightmaps = torch.tensor(local_heightmaps, dtype=torch.float32, device=device)
            # Ensure frame count matches
            if self.local_heightmaps.shape[0] != self.frame_num:
                # Handle mismatch if necessary, or just warn.
                # For now assuming preprocessing ensured they match or we truncate to min
                min_len = min(self.frame_num, self.local_heightmaps.shape[0])
                self.frame_data = self.frame_data[:min_len]
                self.local_heightmaps = self.local_heightmaps[:min_len]
                self.frame_num = min_len
                self.frame_time = self.frame_num * self.frame_step

        # Keep both names for compatibility. `text_anno` has higher priority.
        self.text_anno = text_anno if text_anno is not None else text_annotation

        # Optional per-motion text embedding.
        self.clip_text_embedding = None
        if clip_text_embedding is not None:
            emb = torch.as_tensor(clip_text_embedding, dtype=torch.float32, device=device).flatten()
            if emb.ndim != 1:
                raise ValueError("`clip_text_embedding` must be a 1D vector.")
            if not torch.isfinite(emb).all():
                raise ValueError("`clip_text_embedding` contains non-finite values.")
            self.clip_text_embedding = emb

        self.clip_text_embedding_meta = clip_text_embedding_meta
        self.heightmap_metadata = heightmap_metadata

    def get_root_pose(self, ind):
        frame = self.frame_data[ind]
        return frame[..., 0:7]

    def get_joint_position(self, ind):
        frame = self.frame_data[ind]
        joint_ind = slice(7, 7 + self.num_joints)
        return frame[..., joint_ind]

    def get_all_body_pose(self, ind):
        frame = self.frame_data[ind]
        joint_ind = slice(7, 7 + self.num_joints)
        body_pos_ind = slice(joint_ind.stop, joint_ind.stop + 3 * self.num_bodies)
        body_quat_ind = slice(body_pos_ind.stop, body_pos_ind.stop + 4 * self.num_bodies)
        return frame[..., body_pos_ind], frame[..., body_quat_ind]

    def get_local_heightmap(self, ind):
        if self.local_heightmaps is not None:
            return self.local_heightmaps[ind]
        return None


def _load_motion_file(file_path: str, load_to_device: str = "cpu") -> dict[str, MotionData]:
    """Load JSON-compatible motion entities while preserving legacy HDF5 support."""
    if file_path.endswith(".hdf5"):
        with h5py.File(file_path, "r") as input_file:
            if is_json_compatible_hdf5(input_file):
                loaded_content = read_hdf5_motion_file(input_file)
                return {
                    key: JsonMotionData(**value, device=load_to_device) for key, value in loaded_content.items()
                }
            return {"robot": Hdf5MotionData(input_file, device=load_to_device)}

    loaded_content = load_file(file_path)
    return {key: JsonMotionData(**value, device=load_to_device) for key, value in loaded_content.items()}


def _process_single_motion(
    file_idx,
    file_path,
    sim_dt,
    sim_quat_order,
    sim_joint_order,
    sim_body_order,
    expected_keys,
    motion_extend_time,
    load_to_device="cpu",
):
    try:
        motion = _load_motion_file(file_path, load_to_device)

        for k, v in motion.items():
            if not isinstance(v, MotionData):
                raise ValueError(f"Invalid motion data type: {type(v)} for key: {k}")

        if "robot" not in motion:
            raise ValueError(f"Motion file {file_path} must contain 'robot' key.")

        robot_motion = motion["robot"]
        sim_frame_times = torch.arange(
            0,
            robot_motion.frame_time - robot_motion.frame_step - 1e-5,
            sim_dt,
            dtype=torch.float32,
            device=load_to_device,
        )

        result_buffers = {
            "joint_pos": {},
            "joint_vel": {},
            "body_pos_w": {},
            "body_quat_w": {},
            "body_lin_vel_w": {},
            "body_ang_vel_w": {},
            "root_pos_w": {},
            "root_quat_w": {},
            "root_lin_vel_w": {},
            "root_ang_vel_w": {},
            "object_masks": {},
            "local_heightmaps": {},
            "local_heightmaps_masks": {},
        }

        meta = {}

        for key in expected_keys:
            if key in motion:
                data = motion[key].get_frames(
                    sim_frame_times, sim_quat_order, sim_joint_order.get(key), sim_body_order.get(key)
                )
                num_frames = len(sim_frame_times)
                # Fill missing keys
                if "joint_pos" not in data:
                    data["joint_pos"] = torch.zeros((num_frames, 0), device=load_to_device)
                if "joint_vel" not in data:
                    data["joint_vel"] = torch.zeros((num_frames, 0), device=load_to_device)
                if "body_pos_w" not in data:
                    data["body_pos_w"] = torch.zeros((num_frames, 0, 3), device=load_to_device)
                if "body_quat_w" not in data:
                    data["body_quat_w"] = torch.zeros((num_frames, 0, 4), device=load_to_device)
                if "body_lin_vel_w" not in data:
                    data["body_lin_vel_w"] = torch.zeros((num_frames, 0, 3), device=load_to_device)
                if "body_ang_vel_w" not in data:
                    data["body_ang_vel_w"] = torch.zeros((num_frames, 0, 3), device=load_to_device)

                mask = torch.ones((num_frames,), dtype=torch.bool, device=load_to_device)
            else:
                num_frames = len(sim_frame_times)
                key_joint_names = sim_joint_order.get(key, [])
                key_body_names = sim_body_order.get(key, [])
                n_joints = len(key_joint_names) if key_joint_names else 0
                n_bodies = len(key_body_names) if key_body_names else 0

                data = {}
                data["joint_pos"] = torch.zeros((num_frames, n_joints), device=load_to_device)
                data["joint_vel"] = torch.zeros((num_frames, n_joints), device=load_to_device)
                data["body_pos_w"] = torch.zeros((num_frames, n_bodies, 3), device=load_to_device)
                data["body_lin_vel_w"] = torch.zeros((num_frames, n_bodies, 3), device=load_to_device)
                data["body_ang_vel_w"] = torch.zeros((num_frames, n_bodies, 3), device=load_to_device)

                data["body_quat_w"] = torch.zeros((num_frames, n_bodies, 4), device=load_to_device)
                if sim_quat_order == "xyzw":
                    data["body_quat_w"][..., 3] = 1.0
                else:
                    data["body_quat_w"][..., 0] = 1.0

                data["root_pos"] = torch.zeros((num_frames, 3), device=load_to_device)
                data["root_quat"] = torch.zeros((num_frames, 4), device=load_to_device)
                if sim_quat_order == "xyzw":
                    data["root_quat"][..., 3] = 1.0
                else:
                    data["root_quat"][..., 0] = 1.0
                data["root_lin_vel"] = torch.zeros((num_frames, 3), device=load_to_device)
                data["root_ang_vel"] = torch.zeros((num_frames, 3), device=load_to_device)

                mask = torch.zeros((num_frames,), dtype=torch.bool, device=load_to_device)

            if motion_extend_time > 0.0:
                num_repeats = int(motion_extend_time / sim_dt)
                if num_repeats > 0:
                    for k_data in data.keys():
                        beginning = torch.stack([data[k_data][0]] * num_repeats, dim=0)
                        ending = torch.stack([data[k_data][-1]] * num_repeats, dim=0)
                        data[k_data] = torch.cat([beginning, data[k_data], ending], dim=0)

                    mask_beg = torch.stack([mask[0]] * num_repeats, dim=0)
                    mask_end = torch.stack([mask[-1]] * num_repeats, dim=0)
                    mask = torch.cat([mask_beg, mask, mask_end], dim=0)

            # Store results
            result_buffers["joint_pos"][key] = data["joint_pos"]
            result_buffers["joint_vel"][key] = data["joint_vel"]
            result_buffers["body_pos_w"][key] = data["body_pos_w"]
            result_buffers["body_quat_w"][key] = data["body_quat_w"]
            result_buffers["body_lin_vel_w"][key] = data["body_lin_vel_w"]
            result_buffers["body_ang_vel_w"][key] = data["body_ang_vel_w"]
            result_buffers["root_pos_w"][key] = data["root_pos"]
            result_buffers["root_quat_w"][key] = data["root_quat"]
            result_buffers["root_lin_vel_w"][key] = data["root_lin_vel"]
            result_buffers["root_ang_vel_w"][key] = data["root_ang_vel"]
            result_buffers["object_masks"][key] = mask

            if "local_heightmaps" in data:
                result_buffers["local_heightmaps"][key] = data["local_heightmaps"]
                result_buffers["local_heightmaps_masks"][key] = torch.ones(
                    data["local_heightmaps"].shape[0], dtype=torch.bool, device=load_to_device
                )
            else:
                result_buffers["local_heightmaps"][key] = None
                result_buffers["local_heightmaps_masks"][key] = torch.zeros(
                    result_buffers["joint_pos"][key].shape[0], dtype=torch.bool, device=load_to_device
                )

            if key == "robot":
                n_frames = result_buffers["joint_pos"][key].shape[0]
                meta["size"] = n_frames
                meta["motion_id"] = torch.full((n_frames,), file_idx, dtype=torch.long, device=load_to_device)
                if n_frames > 1:
                    meta["phase"] = torch.linspace(0, 1, n_frames, device=load_to_device)
                else:
                    meta["phase"] = torch.zeros((n_frames,), device=load_to_device)
                text_anno = getattr(motion[key], "text_anno", None)
                if text_anno is not None and not isinstance(text_anno, str):
                    text_anno = str(text_anno)
                meta["text_anno"] = text_anno

                clip_text_embedding = getattr(motion[key], "clip_text_embedding", None)
                if clip_text_embedding is not None:
                    clip_text_embedding = clip_text_embedding.detach().to(dtype=torch.float32, device="cpu")
                    meta["clip_text_embedding"] = clip_text_embedding
                    meta["clip_text_embedding_dim"] = int(clip_text_embedding.numel())
                else:
                    meta["clip_text_embedding"] = None
                    meta["clip_text_embedding_dim"] = None

        return result_buffers, meta

    except Exception as e:
        raise RuntimeError(f"Failed processing {file_path}: {e}") from e


def _check_key(string: str, keys: Iterable[str], use_full_path: bool = False):
    """Check if the string matches any of the keys.

    Args:
        string: The full file path to check.
        keys: List of keys/patterns to match against. Supports:
            - Simple substring match (e.g., "plasticbox")
            - Glob-style patterns with wildcards (e.g., "*/trumans_retarget/*")
        use_full_path: If True, match against full path. If False, match against filename only.

    Returns:
        True if the string matches any key, False otherwise.
    """
    import fnmatch

    for k in keys:
        # Check if it's a glob pattern (contains * or ?)
        if "*" in k or "?" in k:
            # Use full path for glob patterns
            if fnmatch.fnmatch(string, k):
                return True
        else:
            # Simple substring match
            check_string = string if use_full_path else string.split("/")[-1]
            if k in check_string:
                return True
    return False


class MotionLoader:
    def __init__(
        self,
        sim_dt: float,
        sim_quat_order: str,
        sim_joint_order: dict[str, list | None],
        sim_body_order: dict[str, list | None],
        motion_files: Union[str, Iterable[str]],
        motion_weights: Union[float, Iterable[float]] = None,
        motion_include_keys: Union[str, Iterable[str]] = None,
        motion_exclude_keys: Union[str, Iterable[str]] = None,
        motion_extend_time: float = 0.0,
        movable_object_names: Iterable[str] | None = None,
        num_experts: int = None,
        expert_mapping: list = None,
        device: str = "cpu",
        num_workers: int = 8,
    ):
        self.sim_dt = sim_dt
        self.sim_quat_order = sim_quat_order
        self.sim_joint_order = sim_joint_order
        self.sim_body_order = sim_body_order
        self.movable_object_names = list(movable_object_names) if movable_object_names is not None else []

        available_motion_files = []
        available_motion_weights = []
        self.motion_names = []  # List of loaded motion file names
        self.motion_text_annos = []  # Per-motion text annotation (None if missing)
        self.motion_clip_text_embeddings = None  # Tensor [num_motions, emb_dim]
        self.motion_clip_text_embedding_masks = None  # Bool tensor [num_motions]
        self.clip_text_embedding_dim = 0
        self._motion_clip_text_embeddings = []  # Temporary list of tensors / None

        user_weights_provided = motion_weights is not None

        if isinstance(motion_files, str):
            motion_files = [motion_files]
            if motion_weights is not None and isinstance(motion_weights, (float, int)):
                motion_weights = [motion_weights]

        if motion_weights is None:
            motion_weights = [1.0] * len(motion_files)

        assert isinstance(motion_files, Iterable)
        assert len(motion_files) == len(motion_weights), (
            f"motion_files and motion_weights must have same length. Got {len(motion_files)} and {len(motion_weights)}"
        )

        for path, weight in zip(motion_files, motion_weights):
            assert isinstance(path, str) and os.path.exists(path), f"{path} is invalid!"
            if os.path.isfile(path):
                files = [path]
            elif os.path.isdir(path):
                files = []
                for pattern in ("*.json", "*.hdf5"):
                    for f in pathlib.Path(path).rglob(pattern):
                        files.append(str(f))
            else:
                raise ValueError(f"{path} is not a directory or file.")
            if motion_include_keys is not None:
                if isinstance(motion_include_keys, str):
                    motion_include_keys = [motion_include_keys]
                if len(motion_include_keys) > 0:
                    assert all([isinstance(key, str) for key in motion_include_keys])
                    files = [f for f in files if _check_key(f, motion_include_keys)]
            if motion_exclude_keys is not None:
                if isinstance(motion_exclude_keys, str):
                    motion_exclude_keys = [motion_exclude_keys]
                if len(motion_exclude_keys) > 0:
                    assert all([isinstance(key, str) for key in motion_exclude_keys])
                    files = [f for f in files if (not _check_key(f, motion_exclude_keys))]

            available_motion_files.extend(files)
            self.motion_names.extend(files)

            if len(files) > 0:
                if user_weights_provided:
                    available_motion_weights.extend([weight / len(files)] * len(files))
                else:
                    available_motion_weights.extend([1.0] * len(files))

        assert len(available_motion_files) > 0, f"Invalid file path: {motion_files}"

        combined = zip(available_motion_files, available_motion_weights, self.motion_names)
        sorted_combined = sorted(combined, key=lambda x: x[0])
        available_motion_files, available_motion_weights, self.motion_names = zip(*sorted_combined)
        available_motion_files = list(available_motion_files)
        available_motion_weights = list(available_motion_weights)
        self.motion_names = list(self.motion_names)
        print(f"Load [{len(available_motion_files)}] motion files: ")
        pprint(available_motion_files)

        self.expected_keys = list(sim_body_order.keys())
        for name in self.movable_object_names:
            if name not in self.expected_keys:
                self.expected_keys.append(name)
        assert "robot" in self.expected_keys, "sim_body_order must contain 'robot' key."

        self.sizes = []
        self.motion_ids = []  # List of tensors, to be concatenated later
        self.phases = []  # List of tensors, to be concatenated later
        self.joint_pos = {k: [] for k in self.expected_keys}
        self.joint_vel = {k: [] for k in self.expected_keys}
        self.body_pos_w = {k: [] for k in self.expected_keys}
        self.body_quat_w = {k: [] for k in self.expected_keys}
        self.body_lin_vel_w = {k: [] for k in self.expected_keys}
        self.body_ang_vel_w = {k: [] for k in self.expected_keys}
        self.root_pos_w = {k: [] for k in self.expected_keys}
        self.root_quat_w = {k: [] for k in self.expected_keys}
        self.root_lin_vel_w = {k: [] for k in self.expected_keys}
        self.root_ang_vel_w = {k: [] for k in self.expected_keys}
        self.object_masks = {k: [] for k in self.expected_keys}
        self.local_heightmaps = {k: [] for k in self.expected_keys}
        self.local_heightmaps_masks = {k: [] for k in self.expected_keys}

        # Collect arguments for parallel processing
        tasks = []
        for motion_idx, file in enumerate(available_motion_files):
            tasks.append(
                (
                    motion_idx,
                    file,
                    self.sim_dt,
                    self.sim_quat_order,
                    self.sim_joint_order,
                    self.sim_body_order,
                    self.expected_keys,
                    motion_extend_time,
                    "cpu",  # Load to CPU first
                )
            )

        # Use ThreadPoolExecutor for parallel IO and processing
        if num_workers > 0 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                # Use map to preserve order
                results = list(
                    tqdm(
                        executor.map(lambda args: _process_single_motion(*args), tasks),
                        total=len(tasks),
                        desc="Loading motions (parallel)",
                        unit="file",
                    )
                )
        else:
            # Sequential fallback
            results = []
            for args in tqdm(tasks, desc="Loading motions (sequential)", unit="file"):
                results.append(_process_single_motion(*args))

        # Helper to keep tensors on CPU until final concatenation to avoid fragmentation
        def to_dev(t):
            return t

        # Aggregate results
        for res, meta in results:
            for key in self.expected_keys:
                self.joint_pos[key].append(to_dev(res["joint_pos"][key]))
                self.joint_vel[key].append(to_dev(res["joint_vel"][key]))
                self.body_pos_w[key].append(to_dev(res["body_pos_w"][key]))
                self.body_quat_w[key].append(to_dev(res["body_quat_w"][key]))
                self.body_lin_vel_w[key].append(to_dev(res["body_lin_vel_w"][key]))
                self.body_ang_vel_w[key].append(to_dev(res["body_ang_vel_w"][key]))
                self.root_pos_w[key].append(to_dev(res["root_pos_w"][key]))
                self.root_quat_w[key].append(to_dev(res["root_quat_w"][key]))
                self.root_lin_vel_w[key].append(to_dev(res["root_lin_vel_w"][key]))
                self.root_ang_vel_w[key].append(to_dev(res["root_ang_vel_w"][key]))
                self.object_masks[key].append(to_dev(res["object_masks"][key]))

                self.local_heightmaps[key].append(to_dev(res["local_heightmaps"][key]))
                self.local_heightmaps_masks[key].append(to_dev(res["local_heightmaps_masks"][key]))

            self.sizes.append(meta["size"])
            self.motion_ids.append(to_dev(meta["motion_id"]))
            self.phases.append(to_dev(meta["phase"]))
            self.motion_text_annos.append(meta.get("text_anno", None))
            self._motion_clip_text_embeddings.append(meta.get("clip_text_embedding", None))

        # Finalize sizes, motion_ids, and phases after all motions are loaded
        self.sizes = torch.from_numpy(np.cumsum(self.sizes)).to(dtype=torch.long, device=device)
        self.motion_ids = (
            torch.cat(self.motion_ids, dim=0).to(device=device)
            if self.motion_ids
            else torch.tensor([], dtype=torch.long, device=device)
        )
        self.phases = (
            torch.cat(self.phases, dim=0).to(device=device)
            if self.phases
            else torch.tensor([], dtype=torch.float32, device=device)
        )
        for key in self.expected_keys:
            if any(x is not None for x in self.local_heightmaps[key]):
                sample = next(x for x in self.local_heightmaps[key] if x is not None)
                grid_shape = sample.shape[1:]
                for i in range(len(self.local_heightmaps[key])):
                    if self.local_heightmaps[key][i] is None:
                        n_frames = self.joint_pos[key][i].shape[0]
                        # Create on same device as other pieces (CPU) before concat
                        self.local_heightmaps[key][i] = torch.zeros(
                            (n_frames, *grid_shape), device=self.joint_pos[key][i].device
                        )
                self.local_heightmaps[key] = torch.cat(self.local_heightmaps[key], dim=0).to(
                    dtype=torch.float32, device=device
                )
            else:
                self.local_heightmaps[key] = None

            self.joint_pos[key] = torch.cat(self.joint_pos[key], dim=0).to(dtype=torch.float32, device=device)
            self.joint_vel[key] = torch.cat(self.joint_vel[key], dim=0).to(dtype=torch.float32, device=device)
            self.body_pos_w[key] = torch.cat(self.body_pos_w[key], dim=0).to(dtype=torch.float32, device=device)
            self.body_quat_w[key] = torch.cat(self.body_quat_w[key], dim=0).to(dtype=torch.float32, device=device)
            self.body_lin_vel_w[key] = torch.cat(self.body_lin_vel_w[key], dim=0).to(dtype=torch.float32, device=device)
            self.body_ang_vel_w[key] = torch.cat(self.body_ang_vel_w[key], dim=0).to(dtype=torch.float32, device=device)
            self.root_pos_w[key] = torch.cat(self.root_pos_w[key], dim=0).to(dtype=torch.float32, device=device)
            self.root_quat_w[key] = torch.cat(self.root_quat_w[key], dim=0).to(dtype=torch.float32, device=device)
            self.root_lin_vel_w[key] = torch.cat(self.root_lin_vel_w[key], dim=0).to(dtype=torch.float32, device=device)
            self.root_ang_vel_w[key] = torch.cat(self.root_ang_vel_w[key], dim=0).to(dtype=torch.float32, device=device)
            self.object_masks[key] = torch.cat(self.object_masks[key], dim=0).to(dtype=torch.bool, device=device)
            self.local_heightmaps_masks[key] = torch.cat(self.local_heightmaps_masks[key], dim=0).to(
                dtype=torch.bool, device=device
            )

        self.motion_weights = torch.tensor(available_motion_weights, dtype=torch.float32, device=device)

        anno_count = sum(t is not None and len(t) > 0 for t in self.motion_text_annos)
        print(
            f"Motion text annotations: {anno_count}/{len(self.motion_text_annos)} motions have non-empty `text_anno`."
        )

        clip_dims = sorted(
            {int(emb.numel()) for emb in self._motion_clip_text_embeddings if emb is not None and emb.numel() > 0}
        )
        if len(clip_dims) > 1:
            raise ValueError(f"Inconsistent `clip_text_embedding` dimensions across motions: {clip_dims}")

        if len(clip_dims) == 1:
            self.clip_text_embedding_dim = clip_dims[0]
            clip_emb_list = []
            clip_mask_list = []
            for emb in self._motion_clip_text_embeddings:
                if emb is None:
                    clip_emb_list.append(torch.zeros((self.clip_text_embedding_dim,), dtype=torch.float32))
                    clip_mask_list.append(False)
                else:
                    flat = emb.flatten().to(dtype=torch.float32)
                    if flat.numel() != self.clip_text_embedding_dim:
                        raise ValueError(
                            f"Unexpected embedding dim {flat.numel()}, expected {self.clip_text_embedding_dim}."
                        )
                    clip_emb_list.append(flat)
                    clip_mask_list.append(True)

            self.motion_clip_text_embeddings = torch.stack(clip_emb_list, dim=0).to(device=device)
            self.motion_clip_text_embedding_masks = torch.tensor(clip_mask_list, dtype=torch.bool, device=device)
        else:
            num_motions = len(self.motion_names)
            self.motion_clip_text_embeddings = torch.zeros((num_motions, 0), dtype=torch.float32, device=device)
            self.motion_clip_text_embedding_masks = torch.zeros((num_motions,), dtype=torch.bool, device=device)

        clip_count = int(self.motion_clip_text_embedding_masks.sum().item())
        print(
            "Motion CLIP embeddings: "
            f"{clip_count}/{len(self.motion_names)} motions with embeddings, dim={self.clip_text_embedding_dim}."
        )

        # Build expert_labels tensor
        self.num_experts = num_experts
        self.expert_mapping = expert_mapping
        self.expert_labels = self._build_expert_labels(device)

    def _build_expert_labels(self, device: str) -> torch.Tensor:
        """Build expert_labels tensor based on mapping config.

        Returns:
            torch.Tensor: Expert label for each frame, shape (total_frames,)
        """
        import fnmatch

        total_frames = len(self)

        if self.expert_mapping is None:
            # Fallback: modulo mapping or direct motion_id
            if self.num_experts is not None:
                expert_labels = self.motion_ids % self.num_experts
            else:
                expert_labels = self.motion_ids.clone()
        else:
            # Pre-compute expert_id for each motion (more efficient than per-frame)
            motion_expert_ids = [-1] * len(self.motion_names)

            # Apply mapping rules (last match wins)
            for rule in self.expert_mapping:
                expert_id = rule["expert_id"]
                # Support both singular and plural keys
                folders = rule.get("folders", [])
                if "folder" in rule:
                    folders = folders + [rule["folder"]] if folders else [rule["folder"]]
                patterns = rule.get("patterns", [])
                if "pattern" in rule:
                    patterns = patterns + [rule["pattern"]] if patterns else [rule["pattern"]]

                for motion_idx, motion_name in enumerate(self.motion_names):
                    filename = motion_name.split("/")[-1]

                    # Check folder match (substring or glob pattern)
                    folder_match = False
                    if folders:
                        for f in folders:
                            if "*" in f or "?" in f:
                                if fnmatch.fnmatch(motion_name, f):
                                    folder_match = True
                                    break
                            elif f in motion_name:
                                folder_match = True
                                break

                    # Check pattern match (substring or glob pattern in filename)
                    pattern_match = False
                    if patterns:
                        for p in patterns:
                            if "*" in p or "?" in p:
                                if fnmatch.fnmatch(filename, p):
                                    pattern_match = True
                                    break
                            elif p in filename:
                                pattern_match = True
                                break

                    # Match logic: AND if both specified, OR otherwise
                    if folders and patterns:
                        match = folder_match and pattern_match
                    else:
                        match = folder_match or pattern_match

                    if match:
                        motion_expert_ids[motion_idx] = expert_id

            # Handle unmapped motions
            unmapped_motions = [self.motion_names[i] for i, exp_id in enumerate(motion_expert_ids) if exp_id == -1]
            if unmapped_motions:
                raise ValueError(
                    f"Found {len(unmapped_motions)} motions not mapped by expert_mapping rules: {unmapped_motions}"
                )

            # Build expert_labels tensor from motion_expert_ids lookup
            motion_expert_tensor = torch.tensor(motion_expert_ids, dtype=torch.long, device=device)
            expert_labels = motion_expert_tensor[self.motion_ids]

        # Print expert distribution
        unique_experts, counts = torch.unique(expert_labels, return_counts=True)
        print("Expert label distribution:")
        for exp_id, count in zip(unique_experts.tolist(), counts.tolist()):
            print(f"  Expert {exp_id}: {count} frames ({100 * count / total_frames:.1f}%)")

        return expert_labels

    def get_motion_bounds(self, motion_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Get start and end indices for the given motion IDs."""
        starts = torch.cat([torch.tensor([0], device=self.sizes.device), self.sizes[:-1]])
        ends = self.sizes
        return starts[motion_ids], ends[motion_ids]

    def __len__(self):
        return self.sizes[-1]

    def get_text_anno_by_motion_id(self, motion_ids: torch.Tensor | Sequence[int] | int) -> list[str]:
        """Get text annotations for one or multiple motion ids.

        Args:
            motion_ids: Single motion id or a tensor/list of motion ids.

        Returns:
            List of text annotations in the same order as input ids.
            Missing annotations are returned as empty strings.
        """
        if isinstance(motion_ids, int):
            ids = [motion_ids]
        elif isinstance(motion_ids, torch.Tensor):
            ids = motion_ids.detach().cpu().tolist()
        else:
            ids = list(motion_ids)

        annos = []
        for motion_id in ids:
            text = self.motion_text_annos[motion_id]
            annos.append(text if text is not None else "")
        return annos

    def get_clip_text_embedding_by_motion_id(
        self, motion_ids: torch.Tensor | Sequence[int] | int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get CLIP text embeddings and masks for one or multiple motion ids.

        Args:
            motion_ids: Single motion id or a tensor/list of motion ids.

        Returns:
            Tuple of:
                - embeddings tensor with shape (N, D)
                - boolean mask tensor with shape (N,)
        """
        if isinstance(motion_ids, int):
            ids = torch.tensor([motion_ids], dtype=torch.long, device=self.motion_clip_text_embeddings.device)
        elif isinstance(motion_ids, torch.Tensor):
            ids = motion_ids.to(dtype=torch.long, device=self.motion_clip_text_embeddings.device)
        else:
            ids = torch.tensor(list(motion_ids), dtype=torch.long, device=self.motion_clip_text_embeddings.device)

        return self.motion_clip_text_embeddings[ids], self.motion_clip_text_embedding_masks[ids]


class MotionCommand:
    def __init__(self, cfg: MotionCommandCfg, motion: MotionLoader, env: DirectRLEnv):
        self.cfg = cfg
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        self.scene_manager: SceneManager = getattr(env, "scene_manager", None)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)

        self.motion = motion
        self.joint_indices = torch.tensor(
            self.robot.find_joints(self.cfg.joint_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )
        self.body_indices = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )

        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(self.cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(self.cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        self.bin_count = int(len(self.motion) // (1 / (env.cfg.decimation * env.cfg.sim.dt))) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)], device=self.device
        )
        self.kernel = self.kernel / self.kernel.sum()

        self.metrics = dict()

    def _normalize_env_ids(self, env_ids: Sequence[int] | torch.Tensor | None) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long)
        return torch.tensor(list(env_ids), device=self.device, dtype=torch.long)

    def _set_motion_time_steps(
        self,
        env_ids: Sequence[int] | torch.Tensor,
        motion_ids: Sequence[int] | torch.Tensor,
        frame_offsets: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        env_ids = self._normalize_env_ids(env_ids)
        motion_ids = self._normalize_env_ids(motion_ids)
        if len(env_ids) == 0:
            return env_ids

        starts, ends = self.motion.get_motion_bounds(motion_ids)
        motion_lengths = torch.clamp(ends - starts, min=1)

        if frame_offsets is None:
            offsets = torch.zeros_like(motion_ids)
        elif isinstance(frame_offsets, torch.Tensor):
            offsets = frame_offsets.to(device=self.device, dtype=torch.long)
        else:
            offsets = torch.tensor(list(frame_offsets), device=self.device, dtype=torch.long)

        offsets = torch.clamp(offsets, min=0)
        offsets = torch.minimum(offsets, motion_lengths - 1)
        self.time_steps[env_ids] = starts + offsets
        return env_ids

    def set_motion_ids(
        self,
        env_ids: Sequence[int] | torch.Tensor,
        motion_ids: Sequence[int] | torch.Tensor,
        frame_offsets: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        self._set_motion_time_steps(env_ids, motion_ids, frame_offsets)

    def reset_to_motion_ids(
        self,
        env_ids: Sequence[int] | torch.Tensor,
        motion_ids: Sequence[int] | torch.Tensor,
        frame_offsets: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        env_ids = self._normalize_env_ids(env_ids)
        if len(env_ids) == 0:
            return

        self._set_motion_time_steps(env_ids, motion_ids, frame_offsets)
        self._reset_entities(env_ids)
        self.env.reset_buffers(env_ids)
        self._sync_frame_state(env_ids)

    def reset(self, env_ids: Sequence[int]):
        """Reset the command generator and log metrics.

        This function resets the command counter and resamples the command. It should be called
        at the beginning of each episode.
        """
        env_ids = self._normalize_env_ids(env_ids)
        self._resample_command(env_ids)
        self._reset_entities(env_ids)
        self._sync_frame_state(env_ids)

    def compute(self, dt: float):
        """Compute the command.

        Args:
            dt: The time step passed since the last call to compute.
        """
        # update the metrics based on current state
        self._update_metrics()
        # update the command
        self._update_command()

    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = math_utils.quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = math_utils.quat_error_magnitude(
            self.body_quat_relative_w, self.robot_body_quat_w
        ).mean(dim=-1)
        self.metrics["error_global_body_pos"] = torch.norm(
            self.body_pos_w[self.cfg.asset_name] - self.robot_body_pos_w, dim=-1
        ).mean(dim=-1)
        self.metrics["error_global_body_rot"] = math_utils.quat_error_magnitude(
            self.body_quat_w[self.cfg.asset_name], self.robot_body_quat_w
        ).mean(dim=-1)
        self.metrics["error_body_lin_vel"] = torch.norm(
            self.body_lin_vel_w[self.cfg.asset_name] - self.robot_body_lin_vel_w, dim=-1
        ).mean(dim=-1)
        self.metrics["error_body_ang_vel"] = torch.norm(
            self.body_ang_vel_w[self.cfg.asset_name] - self.robot_body_ang_vel_w, dim=-1
        ).mean(dim=-1)

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos[self.cfg.asset_name] - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel[self.cfg.asset_name] - self.robot_joint_vel, dim=-1)

        if self.scene_manager is not None:
            target_root_pos_w = self.root_pos_w
            target_root_quat_w = self.root_quat_w
            for obj_name in self.motion.expected_keys:
                if obj_name == self.cfg.asset_name:
                    continue
                if obj_name in self.env.scene.keys():
                    obj = self.env.scene[obj_name]
                    mask = self.motion.object_masks[obj_name][self.time_steps]
                    zero_metric = torch.zeros(self.num_envs, device=self.device)
                    self.metrics[f"error_{obj_name}_root_pos"] = torch.where(
                        mask,
                        torch.norm(target_root_pos_w[obj_name] - obj.data.root_pos_w, dim=-1),
                        zero_metric,
                    )
                    self.metrics[f"error_{obj_name}_root_rot"] = torch.where(
                        mask,
                        math_utils.quat_error_magnitude(target_root_quat_w[obj_name], obj.data.root_quat_w),
                        zero_metric,
                    )

    def _adaptive_sampling(self, env_ids: Sequence[int]):
        episode_failed = self.env.reset_terminated[env_ids]
        if torch.any(episode_failed):
            current_bin_index = torch.clamp(
                (self.time_steps * self.bin_count) // max(len(self.motion), 1), 0, self.bin_count - 1
            )
            fail_bins = current_bin_index[env_ids][episode_failed]
            self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

        # Sample
        sampling_probabilities = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.unsqueeze(0).unsqueeze(0),
            (0, self.cfg.adaptive_kernel_size - 1),  # Non-causal kernel
            mode="replicate",
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)

        sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

        sampled_bins = torch.multinomial(sampling_probabilities, len(env_ids), replacement=True)

        self.time_steps[env_ids] = (
            (sampled_bins + math_utils.sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device))
            / self.bin_count
            * (len(self.motion) - 1)
        ).long()
        self.time_steps[env_ids] = (sampled_bins / self.bin_count * (len(self.motion) - 1)).long()

        # Metrics
        H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        H_norm = H / math.log(self.bin_count)
        pmax, imax = sampling_probabilities.max(dim=0)
        self.metrics["sampling_entropy"] = H_norm
        self.metrics["sampling_top1_prob"] = pmax
        self.metrics["sampling_top1_bin"] = imax.float() / self.bin_count

    def _start_sampling(self, env_ids: Sequence[int]):
        weights = self.motion.motion_weights
        motion_indices = torch.multinomial(weights, len(env_ids), replacement=True)
        starts, _ = self.motion.get_motion_bounds(motion_indices)
        self.time_steps[env_ids] = starts

    def _uniform_sampling(self, env_ids: Sequence[int]):
        """Uniformly sample random timesteps from motions, respecting motion weights."""
        weights = self.motion.motion_weights
        motion_indices = torch.multinomial(weights, len(env_ids), replacement=True)

        starts, ends = self.motion.get_motion_bounds(motion_indices)
        motion_lengths = ends - starts

        random_offsets = (torch.rand(len(env_ids), device=self.device) * motion_lengths).long()
        self.time_steps[env_ids] = starts + random_offsets

    def _weighted_sampling(self, env_ids: Sequence[int]):
        """Sample timesteps based on motion weights."""
        weights = self.motion.motion_weights
        motion_indices = torch.multinomial(weights, len(env_ids), replacement=True)

        starts = torch.cat([torch.tensor([0], device=self.device), self.motion.sizes[:-1]])
        ends = self.motion.sizes

        motion_starts = starts[motion_indices]
        motion_ends = ends[motion_indices]
        motion_lengths = motion_ends - motion_starts

        random_offsets = (torch.rand(len(env_ids), device=self.device) * motion_lengths).long()
        self.time_steps[env_ids] = motion_starts + random_offsets

    def _hybrid_sampling(self, env_ids: Sequence[int]):
        """Hybrid sampling: some probability use start sampling, rest use uniform sampling."""
        use_start = torch.rand(len(env_ids), device=self.device) < self.cfg.hybrid_start_ratio

        # Start sampling for selected envs
        start_env_ids = env_ids[use_start]
        if len(start_env_ids) > 0:
            self._start_sampling(start_env_ids)

        # Uniform sampling for the rest
        uniform_env_ids = env_ids[~use_start]
        if len(uniform_env_ids) > 0:
            self._uniform_sampling(uniform_env_ids)

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids = self._normalize_env_ids(env_ids)
        if len(env_ids) == 0:
            return
        if self.cfg.sample_type == MotionSampleType.Adaptive:
            self._adaptive_sampling(env_ids)
        elif self.cfg.sample_type == MotionSampleType.Start:
            self._start_sampling(env_ids)
        elif self.cfg.sample_type == MotionSampleType.Uniform:
            self._uniform_sampling(env_ids)
        elif self.cfg.sample_type == MotionSampleType.Weighted:
            self._weighted_sampling(env_ids)
        elif self.cfg.sample_type == MotionSampleType.Hybrid:
            self._hybrid_sampling(env_ids)
        else:
            raise ValueError(f"Invalid sample type: {self.cfg.sample_type}")

    def _reset_entities(self, env_ids: Sequence[int]):
        env_ids = self._normalize_env_ids(env_ids)
        if len(env_ids) == 0:
            return

        # Reset Robot
        if self.cfg.reset_with_default_pose_ratio > 0.0:
            if not isinstance(env_ids, torch.Tensor):
                env_ids_tensor = torch.tensor(env_ids, device=self.device)
            else:
                env_ids_tensor = env_ids

            use_default_mask = torch.rand(len(env_ids), device=self.device) < self.cfg.reset_with_default_pose_ratio
            self._reset_robot_default(env_ids_tensor[use_default_mask])
            self._reset_robot(env_ids_tensor[~use_default_mask])
        else:
            self._reset_robot(env_ids)

        # Reset other objects managed by SceneManager
        if self.scene_manager is not None:
            for key in self.motion.expected_keys:
                if key == self.cfg.asset_name:
                    continue
                if key in self.scene_manager.movable_objects:
                    self._reset_object(env_ids, key)

    def _reset_object(self, env_ids: Sequence[int], obj_name: str):
        frame_idx = self.time_steps[env_ids]

        root_pos = self.motion.root_pos_w[obj_name][frame_idx] + self.env.terrain.env_origins[env_ids]
        root_quat = self.motion.root_quat_w[obj_name][frame_idx]
        root_lin_vel = self.motion.root_lin_vel_w[obj_name][frame_idx]
        root_ang_vel = self.motion.root_ang_vel_w[obj_name][frame_idx]

        mask = self.motion.object_masks[obj_name][frame_idx]

        root_state = torch.cat([root_pos, root_quat, root_lin_vel, root_ang_vel], dim=-1)
        self.scene_manager.reset_object_state(obj_name, root_state, env_ids, mask=mask)

    def _reset_robot(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        root_pos = self.root_pos_w[self.cfg.asset_name].clone()
        root_ori = self.root_quat_w[self.cfg.asset_name].clone()
        root_lin_vel = self.root_lin_vel_w[self.cfg.asset_name].clone()
        root_ang_vel = self.root_ang_vel_w[self.cfg.asset_name].clone()

        range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_pos[env_ids] += rand_samples[:, 0:3]
        orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        root_ori[env_ids] = math_utils.quat_mul(orientations_delta, root_ori[env_ids])
        range_list = [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_lin_vel[env_ids] += rand_samples[:, :3]
        root_ang_vel[env_ids] += rand_samples[:, 3:]

        joint_pos = self.joint_pos[self.cfg.asset_name].clone()
        joint_vel = self.joint_vel[self.cfg.asset_name].clone()

        if len(self.cfg.joint_position_range) > 0:
            joint_pos += math_utils.sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        if len(self.cfg.joint_velocity_range) > 0:
            joint_vel += math_utils.sample_uniform(*self.cfg.joint_velocity_range, joint_vel.shape, joint_vel.device)
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids][:, self.joint_indices]
        joint_pos[env_ids] = torch.clip(
            joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
        )
        self.robot.write_joint_state_to_sim(
            joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids, joint_ids=self.joint_indices
        )
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
            env_ids=env_ids,
        )

    def _reset_robot_default(self, env_ids: Sequence[int]):
        """Reset the robot state using motion data for XY and heading, and default state for Z and joints."""
        if len(env_ids) == 0:
            return

        # Get states from motion
        root_pos = self.root_pos_w[self.cfg.asset_name].clone()
        root_ori = self.root_quat_w[self.cfg.asset_name].clone()
        root_lin_vel = torch.zeros_like(self.root_lin_vel_w[self.cfg.asset_name].clone())
        root_ang_vel = torch.zeros_like(self.root_ang_vel_w[self.cfg.asset_name].clone())

        # Reset root height (Z) to default
        root_pos[env_ids, 2] = self.robot.data.default_root_state[env_ids, 2]

        # Reset root orientation to heading only
        root_ori[env_ids] = math_utils.yaw_quat(root_ori[env_ids])

        # Reset joints to default
        joint_pos = self.robot.data.default_joint_pos.clone()[:, self.joint_indices]
        joint_vel = torch.zeros_like(joint_pos)

        if len(self.cfg.joint_position_range) > 0:
            joint_pos += math_utils.sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        if len(self.cfg.joint_velocity_range) > 0:
            joint_vel += math_utils.sample_uniform(*self.cfg.joint_velocity_range, joint_vel.shape, joint_vel.device)
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids][:, self.joint_indices]
        joint_pos[env_ids] = torch.clip(
            joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
        )

        # Write to simulation
        self.robot.write_joint_state_to_sim(
            joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids, joint_ids=self.joint_indices
        )
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
            env_ids=env_ids,
        )

    def _update_command(self):
        self.time_steps += 1
        clip_boundary_mode = self.cfg.clip_boundary_mode
        if clip_boundary_mode not in {"reset", "legacy_slide"}:
            raise ValueError(
                f"Unsupported clip_boundary_mode: {clip_boundary_mode}. Supported values are 'reset' and 'legacy_slide'."
            )

        reset_env_ids = torch.where(torch.any(self.time_steps.unsqueeze(1) == self.motion.sizes.unsqueeze(0), dim=1))[0]

        eval_wrapper = getattr(self.env, "tracking_eval_wrapper", None)
        if eval_wrapper is not None and clip_boundary_mode == "legacy_slide":
            raise ValueError("clip_boundary_mode='legacy_slide' is not supported when tracking_eval is enabled.")

        if len(reset_env_ids) > 0 and eval_wrapper is not None:
            completed_motion_ids = self.motion.motion_ids[self.time_steps[reset_env_ids] - 1].clone()
            completed_episode_lengths = self.env.episode_length_buf[reset_env_ids].clone()
            assigned_env_ids, assigned_motion_ids = eval_wrapper.on_motion_completed(
                reset_env_ids, completed_motion_ids, completed_episode_lengths
            )
            if eval_wrapper.env_reset_on_motion_done:
                self.time_steps[reset_env_ids] -= 1
                self._sync_frame_state()
            elif len(assigned_env_ids) > 0:
                self.reset_to_motion_ids(assigned_env_ids, assigned_motion_ids)
            self.bin_failed_count = (
                self.cfg.adaptive_alpha * self._current_bin_failed + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
            )
            self._current_bin_failed.zero_()
            return

        if clip_boundary_mode == "legacy_slide":
            resample_env_ids = torch.where(self.time_steps == len(self.motion))[0]
            self._resample_command(resample_env_ids)
            self._reset_entities(reset_env_ids)
            self._sync_frame_state()

            self.bin_failed_count = (
                self.cfg.adaptive_alpha * self._current_bin_failed + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
            )
            self._current_bin_failed.zero_()
            return

        # When a clip boundary is reached, resample a fresh motion timestep before resetting entities.
        # Otherwise the global concatenated storage would implicitly fall through into the next file.
        self._resample_command(reset_env_ids)
        self._reset_entities(reset_env_ids)
        self.env.reset_buffers(reset_env_ids)
        self._sync_frame_state()

        self.bin_failed_count = (
            self.cfg.adaptive_alpha * self._current_bin_failed + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
        )
        self._current_bin_failed.zero_()

    def _sync_frame_state(self, env_ids: Sequence[int] | torch.Tensor | None = None):
        env_ids = self._normalize_env_ids(env_ids)
        if len(env_ids) == 0:
            return

        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        delta_pos_w = robot_anchor_pos_w_repeat.clone()
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = math_utils.yaw_quat(
            math_utils.quat_mul(robot_anchor_quat_w_repeat, math_utils.quat_inv(anchor_quat_w_repeat))
        )

        self.body_quat_relative_w[env_ids] = math_utils.quat_mul(delta_ori_w, self.body_quat_w[self.cfg.asset_name])[env_ids]
        self.body_pos_relative_w[env_ids] = (
            delta_pos_w + math_utils.quat_apply(delta_ori_w, self.body_pos_w[self.cfg.asset_name] - anchor_pos_w_repeat)
        )[env_ids]

    @property
    def joint_pos(self) -> dict[str, torch.Tensor]:
        return {k: v[self.time_steps] for k, v in self.motion.joint_pos.items()}

    @property
    def joint_vel(self) -> dict[str, torch.Tensor]:
        return {k: v[self.time_steps] for k, v in self.motion.joint_vel.items()}

    @property
    def body_pos_w(self) -> dict[str, torch.Tensor]:
        return {
            k: v[self.time_steps] + self.env.terrain.env_origins[:, None, :] for k, v in self.motion.body_pos_w.items()
        }

    @property
    def body_quat_w(self) -> dict[str, torch.Tensor]:
        return {k: v[self.time_steps] for k, v in self.motion.body_quat_w.items()}

    @property
    def body_lin_vel_w(self) -> dict[str, torch.Tensor]:
        return {k: v[self.time_steps] for k, v in self.motion.body_lin_vel_w.items()}

    @property
    def body_ang_vel_w(self) -> dict[str, torch.Tensor]:
        return {k: v[self.time_steps] for k, v in self.motion.body_ang_vel_w.items()}

    @property
    def root_pos_w(self) -> dict[str, torch.Tensor]:
        return {k: v[self.time_steps] + self.env.terrain.env_origins for k, v in self.motion.root_pos_w.items()}

    @property
    def root_quat_w(self) -> dict[str, torch.Tensor]:
        return {k: v[self.time_steps] for k, v in self.motion.root_quat_w.items()}

    @property
    def root_lin_vel_w(self) -> dict[str, torch.Tensor]:
        return {k: v[self.time_steps] for k, v in self.motion.root_lin_vel_w.items()}

    @property
    def root_ang_vel_w(self) -> dict[str, torch.Tensor]:
        return {k: v[self.time_steps] for k, v in self.motion.root_ang_vel_w.items()}

    @property
    def local_heightmaps(self) -> dict[str, torch.Tensor | None]:
        return {k: (v[self.time_steps] if v is not None else None) for k, v in self.motion.local_heightmaps.items()}

    @property
    def local_heightmaps_masks(self) -> dict[str, torch.Tensor]:
        return {k: v[self.time_steps] for k, v in self.motion.local_heightmaps_masks.items()}

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return (
            self.motion.body_pos_w[self.cfg.asset_name][self.time_steps, self.motion_anchor_body_index]
            + self.env.terrain.env_origins
        )

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.cfg.asset_name][self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.cfg.asset_name][self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.cfg.asset_name][self.time_steps, self.motion_anchor_body_index]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos[:, self.joint_indices]

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel[:, self.joint_indices]

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.body_indices]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.body_indices]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.body_indices]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.body_indices]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.robot_anchor_body_index]

    @property
    def total_num_objects(self) -> int:
        return len(self.motion.movable_object_names)

    @property
    def expert_label(self) -> torch.Tensor:
        """Returns the expert label for each environment's current timestep.

        Returns:
            torch.Tensor: Expert labels of shape (num_envs,)
        """
        return self.motion.expert_labels[self.time_steps]

    @property
    def motion_id(self) -> torch.Tensor:
        """Returns the motion file index for each environment's current timestep.

        Returns:
            torch.Tensor: Motion IDs of shape (num_envs,)
        """
        return self.motion.motion_ids[self.time_steps]

    @property
    def text_anno(self) -> list[str]:
        """Returns text annotations for each environment's current motion.

        Returns:
            list[str]: Text annotations of length num_envs.
        """
        return self.motion.get_text_anno_by_motion_id(self.motion_id)

    @property
    def clip_text_embedding(self) -> torch.Tensor:
        """Returns CLIP text embedding for each environment's current motion.

        Returns:
            torch.Tensor: Embeddings of shape (num_envs, D).
        """
        emb, _ = self.motion.get_clip_text_embedding_by_motion_id(self.motion_id)
        return emb

    @property
    def clip_text_embedding_mask(self) -> torch.Tensor:
        """Returns CLIP text embedding validity mask for each environment.

        Returns:
            torch.Tensor: Boolean mask of shape (num_envs,).
        """
        _, mask = self.motion.get_clip_text_embedding_by_motion_id(self.motion_id)
        return mask

    def get_future_frame_indices(self, offsets: list[int] | torch.Tensor) -> torch.Tensor:
        """Get frame indices for future frames with proper clamping to motion bounds.

        Args:
            offsets: Frame offsets from current time_steps, e.g., [0, 5, 10, 20].

        Returns:
            Frame indices of shape (num_envs, num_offsets), clamped to motion bounds.
        """
        if not isinstance(offsets, torch.Tensor):
            offsets = torch.tensor(offsets, dtype=torch.long, device=self.device)
        _, motion_ends = self.motion.get_motion_bounds(self.motion.motion_ids[self.time_steps])
        return torch.clamp(
            self.time_steps.unsqueeze(1) + offsets.unsqueeze(0),
            max=(motion_ends - 1).unsqueeze(1),
        )

    def get_future_state(
        self, key: str, offsets: list[int] | torch.Tensor, privileged: bool = False
    ) -> dict[str, torch.Tensor]:
        """Get future state for robot or object.

        Args:
            key: Asset key - "robot" for robot state, or object name for object state.
            offsets: Frame offsets from current time_steps.
            privileged: If True, include additional privileged data:
                - For robot: body_pos (N, T, B, 3), body_quat (N, T, B, 4) for tracked bodies
                - For object: lin_vel (N, T, 3), ang_vel (N, T, 3)

        Returns:
            For robot: {"pos", "quat", "joint_pos", "joint_vel", [body_pos, body_quat if privileged]}
            For object: {"pos", "quat", "mask", [lin_vel, ang_vel if privileged]}
        """
        idx = self.get_future_frame_indices(offsets)
        n, t = idx.shape

        if key == "robot":
            result = {
                "pos": self.motion.body_pos_w[key][idx, self.motion_anchor_body_index]
                + self.env.terrain.env_origins.unsqueeze(1),
                "quat": self.motion.body_quat_w[key][idx, self.motion_anchor_body_index],
                "joint_pos": self.motion.joint_pos[key][idx],
                "joint_vel": self.motion.joint_vel[key][idx],
            }
            if privileged:
                # All tracked body poses: (N, T, B, 3/4)
                result["body_pos"] = self.motion.body_pos_w[key][idx] + self.env.terrain.env_origins.unsqueeze(
                    1
                ).unsqueeze(2)
                result["body_quat"] = self.motion.body_quat_w[key][idx]
            return result

        # Object case
        if key not in self.motion.root_pos_w:
            quat = torch.zeros(n, t, 4, device=self.device)
            quat[..., 0] = 1.0
            result = {
                "pos": torch.zeros(n, t, 3, device=self.device),
                "quat": quat,
                "mask": torch.zeros(n, t, dtype=torch.bool, device=self.device),
            }
            if privileged:
                result["lin_vel"] = torch.zeros(n, t, 3, device=self.device)
                result["ang_vel"] = torch.zeros(n, t, 3, device=self.device)
            return result

        result = {
            "pos": self.motion.root_pos_w[key][idx] + self.env.terrain.env_origins.unsqueeze(1),
            "quat": self.motion.root_quat_w[key][idx],
            "mask": self.motion.object_masks[key][idx],
        }
        if privileged:
            result["lin_vel"] = self.motion.root_lin_vel_w[key][idx]
            result["ang_vel"] = self.motion.root_ang_vel_w[key][idx]
        return result
