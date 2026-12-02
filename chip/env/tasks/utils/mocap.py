import os
import torch
import numpy as np
import pathlib
from enum import Enum
from typing import Iterable, Union
from pprint import pprint

import chip.env.tasks.utils.math as math_utils
from chip.env.tasks.utils.common import load_file


class MocapSampleType(Enum):
    START = 0  # 首步开始
    RANDOM = 1  # 随机采样
    PRIORITY = 2  # 加权采样


class MocapData:
    def __init__(self, frames, fps, quat_order, joint_order=None, body_order=None, device="cpu"):
        self.quat_order = quat_order
        self.joint_order = joint_order
        self.num_joints = len(self.joint_order) if self.joint_order is not None else 0
        self.body_order = body_order
        self.num_bodies = len(self.body_order) if self.body_order is not None else 0

        self.frame_rate = fps
        self.frame_step = 1.0 / self.frame_rate
        self.frame_data = torch.from_numpy(np.array(frames)).float().to(device)
        self.frame_num, self.frame_dim = self.frame_data.shape
        self.frame_time = self.frame_num * self.frame_step

    def get_frames(self, sim_frame_times, sim_quat_order, sim_joint_order, sim_body_order):
        if sim_joint_order is not None:
            if self.num_joints > 0 and all([k in self.joint_order for k in sim_joint_order]):
                joint_mapping = [self.joint_order.index(k) for k in sim_joint_order]
            else:
                raise ValueError("No available joint pos in the mocap file or the joint_order is not all matched.")
        if sim_body_order is not None:
            if self.num_bodies > 0 and all([k in self.body_order for k in sim_body_order]):
                body_mapping = [self.body_order.index(k) for k in sim_body_order]
            else:
                raise ValueError("No available body pose in the mocap file or the body_order is not all matched.")

        frame_id = sim_frame_times / self.frame_step
        frame_int = torch.floor(frame_id).long()
        frame_frac = (frame_id - frame_int).unsqueeze(dim=-1)
        frame_0, frame_1 = self.frame_data[frame_int], self.frame_data[frame_int + 1]
        root_pos = self.link_pos_interpolation(frame_0[..., 0:3], frame_1[..., 0:3], frame_frac)
        root_quat = self.link_quat_interpolation(frame_0[..., 3:7], frame_1[..., 3:7], frame_frac)
        if sim_quat_order == "xyzw":
            root_quat = math_utils.convert_quat(root_quat)
        root_lin_vel = self.lin_vel_interpolation(frame_0[..., 0:3], frame_1[..., 0:3], self.frame_step)
        root_ang_vel = self.ang_vel_interpolation(frame_0[..., 3:7], frame_1[..., 3:7], self.frame_step)
        frames = {
            "root_pos": root_pos,
            "root_quat": root_quat,
            "root_lin_vel": root_lin_vel,
            "root_ang_vel": root_ang_vel,
        }

        if sim_joint_order is not None:
            joint_ind = slice(7, 7 + self.num_joints)
            joint_pos = self.joint_pos_interpolation(frame_0[..., joint_ind], frame_1[..., joint_ind], frame_frac)
            joint_vel = self.joint_vel_interpolation(frame_0[..., joint_ind], frame_1[..., joint_ind], self.frame_step)
            frames["joint_pos"] = joint_pos[:, joint_mapping]
            frames["joint_vel"] = joint_vel[:, joint_mapping]

        if sim_body_order is not None:
            body_pos_ind = slice(joint_ind.stop, joint_ind.stop + 3 * self.num_bodies)
            body_pos = self.link_pos_interpolation(frame_0[..., body_pos_ind], frame_1[..., body_pos_ind], frame_frac)
            frames["body_pos"] = body_pos.view(-1, self.num_bodies, 3)[:, body_mapping]
            body_lin_vel = self.lin_vel_interpolation(
                frame_0[..., body_pos_ind], frame_1[..., body_pos_ind], self.frame_step
            )
            frames["body_lin_vel"] = body_lin_vel.view(-1, self.num_bodies, 3)[:, body_mapping]

            body_quat_ind = slice(body_pos_ind.stop, body_pos_ind.stop + 4 * self.num_bodies)
            body_quat = self.link_quat_interpolation(
                frame_0[..., body_quat_ind].reshape(-1, 4),
                frame_1[..., body_quat_ind].reshape(-1, 4),
                frame_frac.unsqueeze(1).repeat(1, self.num_bodies, 1).reshape(-1, 1),
            )
            frames["body_quat"] = body_quat.view(-1, self.num_bodies, 4)[:, body_mapping]
            if sim_quat_order == "xyzw":
                frames["body_quat"] = math_utils.convert_quat(frames["body_quat"])
            body_lin_vel = self.ang_vel_interpolation(
                frame_0[..., body_quat_ind].reshape(-1, 4), frame_1[..., body_quat_ind].reshape(-1, 4), self.frame_step
            )
            frames["body_ang_vel"] = body_lin_vel.view(-1, self.num_bodies, 3)[:, body_mapping]

        return frames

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


def _check_key(string: str, keys: Iterable[str]):
    for k in keys:
        if k in string:
            return True
    return False


class MocapGenerator:
    def __init__(
        self,
        num_envs,
        sim_dt: float,
        sim_quat_order: str,
        sim_joint_order: dict[str, list],
        sim_body_order: dict[str, list],
        mocap_data_path: Union[str, Iterable[str]],
        mocap_sample_type: Enum = MocapSampleType.RANDOM,
        mocap_clip_time: float = None,
        mocap_clip_offset: float = None,
        mocap_include_keys: tuple = None,
        mocap_exclude_keys: tuple = None,
        device="cpu",
    ):
        self.device = device
        self.num_envs = num_envs
        self.mocap_sample_type = mocap_sample_type

        data_files = []
        if isinstance(mocap_data_path, str):
            mocap_data_path = [mocap_data_path]
        assert isinstance(mocap_data_path, Iterable)
        for path in mocap_data_path:
            assert isinstance(path, str)
            assert os.path.exists(path), f"{mocap_data_path} not exists"
            if os.path.isfile(path):
                files = [path]
            elif os.path.isdir(path):
                files = [
                    str(f)
                    for pattern in ("*.json", "*.hdf5")
                    for f in pathlib.Path(path).rglob(pattern)
                ]
                # files = [os.path.join(path, p) for p in os.listdir(path)]
            else:
                raise ValueError(f"{path} is not a directory or file.")
            if mocap_include_keys is not None and len(mocap_include_keys) > 0:
                files = [f for f in files if _check_key(f.split("/")[-1], mocap_include_keys)]
            if mocap_exclude_keys is not None and len(mocap_exclude_keys) > 0:
                files = [f for f in files if (not _check_key(f.split("/")[-1], mocap_exclude_keys))]
            data_files.extend(files)
        assert len(data_files) > 0, "No valid JSON or HDF5 motion file provided."
        print(f"Load [{len(data_files)}] mocap trajectories: ")
        pprint(sorted(data_files))

        self.mocap_pool = [self.load_data(p) for p in data_files]
        if self.mocap_sample_type == MocapSampleType.PRIORITY:
            assert mocap_clip_time is not None and mocap_clip_time > 0
            assert mocap_clip_offset is not None and mocap_clip_offset > 0
            self.get_clipped_frames(
                mocap_clip_time, mocap_clip_offset, sim_dt, sim_quat_order, sim_joint_order, sim_body_order
            )
        else:  # MocapSampleType.START/RANDOM
            self.get_frames(sim_dt, sim_quat_order, sim_joint_order, sim_body_order)

        self.data_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device) % self.mocap_num
        self.data_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def get_frames(
        self,
        sim_dt: float,
        sim_quat_order: str,
        sim_joint_order: dict[str, list],
        sim_body_order: dict[str, list],
    ):
        mocap_size = []
        mocap_data = {obj: list() for obj in self.mocap_pool[0]}
        for file in self.mocap_pool:
            for obj, data in file.items():
                sim_frame_times = torch.arange(
                    0, data.frame_time - data.frame_step, sim_dt, dtype=torch.float32, device=self.device
                )
                frames = data.get_frames(
                    sim_frame_times, sim_quat_order, sim_joint_order.get(obj, None), sim_body_order.get(obj, None)
                )
                mocap_data[obj].append(frames)
            mocap_size.append(list(frames.values())[0].shape[0])
        self.mocap_data = {
            obj: {k: torch.cat([data[k] for data in mocap_data[obj]], dim=0) for k in mocap_data[obj][0].keys()}
            for obj in mocap_data
        }
        self.mocap_start = torch.from_numpy(np.cumsum([0] + mocap_size[:-1])).to(self.device)
        self.mocap_size = torch.tensor(mocap_size, dtype=torch.int64, device=self.device)
        self.mocap_num = len(self.mocap_size)

    def get_clipped_frames(
        self,
        mocap_clip_time: float,
        mocap_clip_offset: float,
        sim_dt: float,
        sim_quat_order: str,
        sim_joint_order: dict[str, list],
        sim_body_order: dict[str, list],
    ):
        if mocap_clip_time is not None:
            mocap_clip_size = int(round(mocap_clip_time / sim_dt))
            mocap_clip_offset = int(round(mocap_clip_offset / sim_dt))
            assert mocap_clip_size > 0 and mocap_clip_offset > 0
        else:
            mocap_clip_size = None
            mocap_clip_offset = None

        mocap_size = []
        mocap_start = [0]
        mocap_data = {obj: list() for obj in self.mocap_pool[0]}
        for m in self.mocap_pool:
            for i, (obj, data) in enumerate(m.items()):
                sim_frame_times = torch.arange(
                    0, data.frame_time - data.frame_step, sim_dt, dtype=torch.float32, device=self.device
                )
                frames = data.get_frames(
                    sim_frame_times, sim_quat_order, sim_joint_order.get(obj, None), sim_body_order.get(obj, None)
                )
                mocap_data[obj].append(frames)
                if i == 0:
                    frame_size = len(list(frames.values())[0])
                    if frame_size < mocap_clip_offset:
                        # When frame size is too small, data will be dropped.
                        continue
                    _index = 0
                    while _index < frame_size - mocap_clip_offset:
                        _clip_size = min(mocap_clip_size, frame_size - _index)
                        mocap_size.append(_clip_size)
                        mocap_start.append(mocap_start[-1] + mocap_clip_offset)
                        _index += mocap_clip_offset
                    mocap_start[-1] += frame_size - _index
                    mocap_size[-1] = mocap_start[-1] - mocap_start[-2]

        self.mocap_data = {
            obj: {k: torch.cat([data[k] for data in mocap_data[obj]], dim=0) for k in mocap_data[obj][0].keys()}
            for obj in mocap_data
        }
        self.mocap_start = torch.tensor(mocap_start[:-1], dtype=torch.int64, device=self.device)
        self.mocap_size = torch.tensor(mocap_size, dtype=torch.int64, device=self.device)
        self.mocap_num = len(self.mocap_size)
        self.mocap_prob = torch.ones(self.mocap_num, dtype=torch.float32, device=self.device) / self.mocap_num
        self.run_counter = torch.ones(self.mocap_num, dtype=torch.long, device=self.device)
        self.cum_score = torch.zeros(self.mocap_num, dtype=torch.float32, device=self.device)
        self.avg_score = torch.zeros(self.mocap_num, dtype=torch.float32, device=self.device)

    def reset(self, env_ids, future_size):
        if self.mocap_sample_type == MocapSampleType.PRIORITY:
            self.data_ids[env_ids] = torch.multinomial(self.mocap_prob, num_samples=len(env_ids), replacement=True)
            self.data_steps[env_ids] = 0
        else:
            data_ids = torch.randint(0, self.mocap_num, (len(env_ids),), dtype=torch.long, device=self.device)
            self.data_ids[env_ids] = data_ids
            if self.mocap_sample_type == MocapSampleType.RANDOM:
                data_steps = torch.rand(len(data_ids), device=self.device) * (self.mocap_size[data_ids] - future_size)
                self.data_steps[env_ids] = data_steps.floor().long()
            else:  # MocapSampleType.START
                self.data_steps[env_ids] = 0
        return self.compute(env_ids)

    def step(self):
        self.data_steps[:] += 1
        return self.compute()

    def compute(self, env_ids=None, future_steps=None):
        data_steps = self.mocap_start[self.data_ids] + self.data_steps
        if env_ids is not None:
            data_steps = data_steps[env_ids]
        if future_steps is not None:
            data_steps = data_steps.unsqueeze(-1) + future_steps
        return {obj: {k: v[data_steps.flatten()] for k, v in data.items()} for obj, data in self.mocap_data.items()}

    def is_timeout(self, offset=0):
        return self.data_steps + offset >= self.mocap_size[self.data_ids] - 1

    def update_prob(self, env_ids, scores):
        if self.mocap_sample_type == MocapSampleType.PRIORITY:
            data_id = self.data_ids[env_ids]
            self.run_counter[data_id] += 1
            self.cum_score[data_id] += torch.clamp_min(scores, min=0.0) / self.mocap_size[data_id]
            self.avg_score = self.cum_score / self.run_counter
            self.mocap_prob = 1.0 / (self.avg_score + 1e-5)
            self.mocap_prob = self.mocap_prob / torch.sum(self.mocap_prob)

    def __len__(self):
        return self.mocap_num

    def load_data(self, file_path: str):
        return {k: MocapData(**v, device=self.device) for k, v in load_file(file_path).items()}
