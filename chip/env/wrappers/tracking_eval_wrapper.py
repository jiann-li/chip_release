import csv
import json
import os
import random
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime

import gymnasium as gym
import torch


@dataclass
class MotionEvalStat:
    motion_id: int
    motion_name: str
    attempts: int = 0
    successes: int = 0
    failures: int = 0
    total_steps: int = 0
    termination_counts: dict[str, int] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        return float(self.successes) / max(self.attempts, 1)

    @property
    def mean_steps(self) -> float:
        return float(self.total_steps) / max(self.attempts, 1)


class TrackingEvalWrapper(gym.Wrapper):
    def __init__(self, env, cfg: dict):
        super().__init__(env)
        self.cfg = cfg
        self.base_env = env.unwrapped
        if not hasattr(self.base_env, "command"):
            raise ValueError("TrackingEvalWrapper requires an environment with `command`.")

        self.base_env.tracking_eval_wrapper = self
        self.num_envs = self.base_env.num_envs
        self.motion_names = list(self.base_env.command.motion.motion_names)
        self.motion_ids = list(range(len(self.motion_names)))

        self.repeats_per_motion = int(self.cfg.get("repeats_per_motion", 1))
        self.shuffle = bool(self.cfg.get("shuffle", False))
        self.seed = int(self.cfg.get("seed", 0))
        self.stop_when_done = bool(self.cfg.get("stop_when_done", True))
        self.env_reset_on_motion_done = bool(self.cfg.get("env_reset_on_motion_done", False))
        self.output_dir = self.cfg.get("output_dir", os.path.join("outputs", "tracking_eval"))

        self._rng = random.Random(self.seed)
        self._jobs = self._build_jobs()
        self.total_jobs = len(self._jobs)
        self.completed_jobs = 0
        self.eval_finished = self.total_jobs == 0
        self._results_written = False

        self.active_motion_ids = torch.full((self.num_envs,), -1, dtype=torch.long)
        self.active_job_mask = torch.zeros(self.num_envs, dtype=torch.bool)
        self.active_episode_steps = torch.zeros((self.num_envs,), dtype=torch.long, device=self.base_env.device)
        empty = torch.empty(0, dtype=torch.long, device=self.base_env.device)
        self._pending_completed_env_ids = empty
        self._pending_assigned_env_ids = empty
        self._pending_assigned_motion_ids = empty
        self.stats_by_motion = {
            motion_id: MotionEvalStat(motion_id=motion_id, motion_name=self.motion_names[motion_id])
            for motion_id in self.motion_ids
        }

    def _build_jobs(self) -> deque[int]:
        jobs = []
        for _ in range(self.repeats_per_motion):
            current_ids = list(self.motion_ids)
            if self.shuffle:
                self._rng.shuffle(current_ids)
            jobs.extend(current_ids)
        return deque(jobs)

    def _assign_jobs(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assigned_env_ids = []
        assigned_motion_ids = []
        for env_id in env_ids.detach().cpu().tolist():
            if self._jobs:
                motion_id = self._jobs.popleft()
                assigned_env_ids.append(env_id)
                assigned_motion_ids.append(motion_id)
                self.active_motion_ids[env_id] = motion_id
                self.active_job_mask[env_id] = True
                self.active_episode_steps[env_id] = 0
            else:
                self.active_motion_ids[env_id] = -1
                self.active_job_mask[env_id] = False
                self.active_episode_steps[env_id] = 0

        self._update_finished_flag()

        if not assigned_env_ids:
            empty = torch.empty(0, dtype=torch.long, device=self.base_env.device)
            return empty, empty

        return (
            torch.tensor(assigned_env_ids, dtype=torch.long, device=self.base_env.device),
            torch.tensor(assigned_motion_ids, dtype=torch.long, device=self.base_env.device),
        )

    def _record_result(
        self,
        env_ids: torch.Tensor,
        success: bool,
        episode_lengths: torch.Tensor,
        termination_flags: dict[str, torch.Tensor] | None = None,
    ) -> None:
        for local_idx, env_id in enumerate(env_ids.detach().cpu().tolist()):
            if not self.active_job_mask[env_id]:
                continue

            motion_id = int(self.active_motion_ids[env_id].item())
            if motion_id < 0:
                continue

            stat = self.stats_by_motion[motion_id]
            stat.attempts += 1
            stat.total_steps += int(episode_lengths[local_idx].item())
            if success:
                stat.successes += 1
            else:
                stat.failures += 1
                if termination_flags is not None:
                    for key, values in termination_flags.items():
                        if bool(values[local_idx].item()):
                            stat.termination_counts[key] = stat.termination_counts.get(key, 0) + 1

            self.completed_jobs += 1
            self.active_motion_ids[env_id] = -1
            self.active_job_mask[env_id] = False
            self.active_episode_steps[env_id] = 0

        self._update_finished_flag()

    def _update_finished_flag(self) -> None:
        self.eval_finished = (not self._jobs) and (not bool(self.active_job_mask.any().item()))

    def on_reset_request(
        self,
        env_ids: torch.Tensor,
        termination_flags: dict[str, torch.Tensor] | None = None,
        episode_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        env_ids = env_ids.to(dtype=torch.long, device=self.base_env.device)
        if termination_flags is not None and len(env_ids) > 0:
            if episode_lengths is None:
                episode_lengths = self.active_episode_steps[env_ids].clone()
            self._record_result(env_ids, success=False, episode_lengths=episode_lengths, termination_flags=termination_flags)
        return self._assign_jobs(env_ids)

    def on_motion_completed(
        self,
        env_ids: torch.Tensor,
        motion_ids: torch.Tensor,
        episode_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del motion_ids
        env_ids = env_ids.to(dtype=torch.long, device=self.base_env.device)
        episode_lengths = self.active_episode_steps[env_ids].clone()
        self._record_result(env_ids, success=True, episode_lengths=episode_lengths)
        assigned_env_ids, assigned_motion_ids = self._assign_jobs(env_ids)
        if self.env_reset_on_motion_done:
            self._pending_completed_env_ids = env_ids.clone()
            self._pending_assigned_env_ids = assigned_env_ids.clone()
            self._pending_assigned_motion_ids = assigned_motion_ids.clone()
            empty = torch.empty(0, dtype=torch.long, device=self.base_env.device)
            return empty, empty
        self._reset_episode_bookkeeping(env_ids)
        return assigned_env_ids, assigned_motion_ids

    def _pop_pending_completed_resets(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        completed_env_ids = self._pending_completed_env_ids
        assigned_env_ids = self._pending_assigned_env_ids
        assigned_motion_ids = self._pending_assigned_motion_ids
        empty = torch.empty(0, dtype=torch.long, device=self.base_env.device)
        self._pending_completed_env_ids = empty
        self._pending_assigned_env_ids = empty
        self._pending_assigned_motion_ids = empty
        return completed_env_ids, assigned_env_ids, assigned_motion_ids

    def _patch_observations(self, obs, refreshed_obs, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return obs

        if isinstance(obs, dict):
            for key, value in obs.items():
                if key in refreshed_obs and isinstance(value, torch.Tensor):
                    value[env_ids] = refreshed_obs[key][env_ids]
            return obs

        if isinstance(obs, torch.Tensor):
            obs[env_ids] = refreshed_obs[env_ids]
        return obs

    def _reset_episode_bookkeeping(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return

        tensor_resets = {
            "episode_length_buf": 0,
            "reset_terminated": False,
            "reset_time_outs": False,
            "reset_time_out": False,
            "reset_truncated": False,
        }
        for attr_name, value in tensor_resets.items():
            if not hasattr(self.base_env, attr_name):
                continue

            attr = getattr(self.base_env, attr_name)
            if isinstance(attr, torch.Tensor) and attr.shape[0] == self.num_envs:
                attr[env_ids] = value

    def _reset_completed_envs(
        self,
        obs,
        completed_env_ids: torch.Tensor,
        assigned_env_ids: torch.Tensor,
        assigned_motion_ids: torch.Tensor,
    ):
        if len(completed_env_ids) == 0:
            return obs

        self.base_env._reset_idx(completed_env_ids)
        if len(assigned_env_ids) > 0:
            self.base_env.command.reset_to_motion_ids(assigned_env_ids, assigned_motion_ids)

        refreshed_obs = self.base_env._get_observations()
        return self._patch_observations(obs, refreshed_obs, completed_env_ids)

    def _results_paths(self) -> tuple[str, str]:
        os.makedirs(self.output_dir, exist_ok=True)
        base_name = self.cfg.get("output_prefix", "tracking_eval")
        csv_path = os.path.join(self.output_dir, f"{base_name}.csv")
        json_path = os.path.join(self.output_dir, f"{base_name}.json")
        return csv_path, json_path

    def _write_results(self) -> None:
        if self._results_written:
            return

        csv_path, json_path = self._results_paths()
        rows = []
        total_attempts = 0
        total_successes = 0
        for motion_id in self.motion_ids:
            stat = self.stats_by_motion[motion_id]
            row = {
                "motion_id": stat.motion_id,
                "motion_name": stat.motion_name,
                "attempts": stat.attempts,
                "successes": stat.successes,
                "failures": stat.failures,
                "success_rate": stat.success_rate,
                "mean_steps": stat.mean_steps,
            }
            for key, value in sorted(stat.termination_counts.items()):
                row[f"fail_{key}"] = value
            rows.append(row)
            total_attempts += stat.attempts
            total_successes += stat.successes

        fieldnames = sorted({key for row in rows for key in row.keys()})
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        payload = {
            "generated_at": datetime.now().isoformat(),
            "config": self.cfg,
            "summary": {
                "num_motions": len(self.motion_ids),
                "repeats_per_motion": self.repeats_per_motion,
                "total_jobs": self.total_jobs,
                "completed_jobs": self.completed_jobs,
                "total_attempts": total_attempts,
                "total_successes": total_successes,
                "overall_success_rate": float(total_successes) / max(total_attempts, 1),
            },
            "motions": [
                {
                    **asdict(self.stats_by_motion[motion_id]),
                    "success_rate": self.stats_by_motion[motion_id].success_rate,
                    "mean_steps": self.stats_by_motion[motion_id].mean_steps,
                }
                for motion_id in self.motion_ids
            ],
        }
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2)

        self._results_written = True

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        env_ids = torch.arange(self.num_envs, device=self.base_env.device, dtype=torch.long)
        assigned_env_ids, assigned_motion_ids = self._assign_jobs(env_ids)
        if len(assigned_env_ids) > 0:
            self.base_env.command.reset_to_motion_ids(assigned_env_ids, assigned_motion_ids)
            refreshed_obs = self.base_env._get_observations()
            obs = self._patch_observations(obs, refreshed_obs, assigned_env_ids)

        return obs, info

    def step(self, actions):
        self.active_episode_steps[self.active_job_mask.to(device=self.base_env.device)] += 1
        obs, rewards, terminated, truncated, infos = self.env.step(actions)
        if not isinstance(infos, dict):
            infos = {"info": infos}

        completed_env_ids, assigned_env_ids, assigned_motion_ids = self._pop_pending_completed_resets()
        if len(completed_env_ids) > 0:
            obs = self._reset_completed_envs(obs, completed_env_ids, assigned_env_ids, assigned_motion_ids)
            truncated = truncated.clone()
            truncated[completed_env_ids] = True

        dones = terminated | truncated
        done_env_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
        if len(done_env_ids) > 0:
            if len(completed_env_ids) > 0:
                done_env_ids = done_env_ids[~torch.isin(done_env_ids, completed_env_ids)]
            active_done_env_ids = done_env_ids[self.active_job_mask[done_env_ids.to(device="cpu")]]
            if len(active_done_env_ids) > 0:
                active_done_env_ids = active_done_env_ids.to(device=self.base_env.device, dtype=torch.long)
                termination_flags = {
                    key: value[active_done_env_ids].clone() for key, value in self.base_env._episode_terminations.items()
                }
                episode_lengths = self.active_episode_steps[active_done_env_ids].clone()
                assigned_env_ids, assigned_motion_ids = self.on_reset_request(
                    active_done_env_ids, termination_flags, episode_lengths=episode_lengths
                )
                if len(assigned_env_ids) > 0:
                    self.base_env.command.reset_to_motion_ids(assigned_env_ids, assigned_motion_ids)
                    refreshed_obs = self.base_env._get_observations()
                    obs = self._patch_observations(obs, refreshed_obs, assigned_env_ids)

        infos["tracking_eval_progress"] = float(self.completed_jobs) / max(self.total_jobs, 1)
        infos["tracking_eval_done"] = self.eval_finished and self.stop_when_done

        if self.eval_finished:
            self._write_results()
            infos["tracking_eval_completed_jobs"] = self.completed_jobs

        return obs, rewards, terminated, truncated, infos

    def close(self):
        self._write_results()
        return super().close()