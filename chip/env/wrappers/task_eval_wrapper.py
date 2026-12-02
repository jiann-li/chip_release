"""Vectorized episode evaluator for task-managed environments."""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from typing import Any

import gymnasium as gym
import torch


@dataclass
class TaskEpisodeResult:
    """Outcome recorded for one evaluation episode."""

    episode_id: int
    env_id: int
    outcome: str
    steps: int
    duration_s: float
    terminated: bool
    truncated: bool
    termination_reasons: str


class TaskEvalWrapper(gym.Wrapper):
    """Evaluate a finite number of vectorized task episodes.

    The wrapped Isaac Lab environment auto-resets completed environments before
    returning from ``step``. Multi-task environments retain cloned termination
    tensors in ``_episode_terminations``, so this wrapper consumes those tensors
    instead of reading task buffers that have already been reset.
    """

    def __init__(self, env: gym.Env, cfg: dict[str, Any]):
        super().__init__(env)
        self.cfg = dict(cfg)
        self.base_env = env.unwrapped
        self.num_envs = int(self.base_env.num_envs)
        self.device = torch.device(getattr(self.base_env, "device", "cpu"))
        self.step_dt = float(getattr(self.base_env, "step_dt", 1.0))

        if not hasattr(self.base_env, "_episode_terminations"):
            raise ValueError("TaskEvalWrapper requires an environment with `_episode_terminations`.")

        self.task_name = self._resolve_task_name(self.cfg.get("task_name"))
        self.num_episodes = int(self.cfg.get("num_episodes", 1000))
        self.print_interval = int(self.cfg.get("print_interval", 100))
        self.stop_when_done = bool(self.cfg.get("stop_when_done", True))
        self.output_dir = os.fspath(self.cfg.get("output_dir") or os.path.join("outputs", "task_eval"))
        self.output_prefix = str(self.cfg.get("output_prefix", f"{self.task_name}_eval"))

        if self.num_episodes <= 0:
            raise ValueError(f"num_episodes must be positive, got {self.num_episodes}.")
        if self.print_interval < 0:
            raise ValueError(f"print_interval must be non-negative, got {self.print_interval}.")

        self.success_key = str(self.cfg.get("success_key", f"{self.task_name}_success"))
        self.failure_key = str(self.cfg.get("failure_key", f"{self.task_name}_failure"))
        self.timeout_key = str(self.cfg.get("timeout_key", f"{self.task_name}_timeout"))

        self.active_job_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.active_episode_ids = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.active_episode_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self._next_episode_id = 0
        self.completed_episodes = 0
        self.successes = 0
        self.failures = 0
        self.timeouts = 0
        self.other_outcomes = 0
        self.total_steps = 0
        self.success_steps = 0
        self.termination_counts: Counter[str] = Counter()
        self.episodes: list[TaskEpisodeResult] = []

        self.eval_finished = False
        self._started = False
        self._results_written = False
        self._final_report_printed = False
        self._next_print_at = self.print_interval if self.print_interval > 0 else self.num_episodes + 1

    def _resolve_task_name(self, configured_name: Any) -> str:
        if configured_name:
            return str(configured_name)

        task_manager = getattr(self.base_env, "task_manager", None)
        tasks = list(getattr(task_manager, "tasks", []))
        if len(tasks) == 1:
            return str(tasks[0].task_name)
        if not tasks:
            raise ValueError("task_name is required because the environment has no discoverable task.")
        task_names = ", ".join(str(task.task_name) for task in tasks)
        raise ValueError(
            f"task_name is required when evaluating an environment with multiple tasks. Available tasks: {task_names}."
        )

    def _assign_jobs(self, env_ids: torch.Tensor) -> None:
        for env_id in env_ids.detach().cpu().tolist():
            if self._next_episode_id >= self.num_episodes:
                self.active_job_mask[env_id] = False
                self.active_episode_ids[env_id] = -1
                self.active_episode_steps[env_id] = 0
                continue

            self.active_job_mask[env_id] = True
            self.active_episode_ids[env_id] = self._next_episode_id
            self.active_episode_steps[env_id] = 0
            self._next_episode_id += 1

        self._update_finished_flag()

    def _update_finished_flag(self) -> None:
        all_jobs_assigned = self._next_episode_id >= self.num_episodes
        self.eval_finished = all_jobs_assigned and not bool(self.active_job_mask.any().item())

    def _get_termination_flags(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        flags = {}
        for key, value in self.base_env._episode_terminations.items():
            if not isinstance(value, torch.Tensor) or value.ndim == 0 or value.shape[0] != self.num_envs:
                continue
            flags[key] = value.to(device=self.device, dtype=torch.bool)[env_ids].clone()
        return flags

    @staticmethod
    def _flag_value(flags: dict[str, torch.Tensor], key: str, local_idx: int) -> bool:
        value = flags.get(key)
        return value is not None and bool(value[local_idx].item())

    def _classify_outcome(
        self,
        flags: dict[str, torch.Tensor],
        local_idx: int,
        terminated: bool,
        truncated: bool,
    ) -> str:
        # Explicit task flags take priority. Scene-navigation success is emitted
        # as truncation, so generic Gymnasium signals alone are insufficient.
        if self._flag_value(flags, self.failure_key, local_idx):
            return "failure"
        if self._flag_value(flags, self.success_key, local_idx):
            return "success"
        if self._flag_value(flags, self.timeout_key, local_idx) or self._flag_value(flags, "time_out", local_idx):
            return "timeout"
        if terminated:
            return "failure"
        if truncated:
            return "timeout"
        return "other"

    def _record_results(
        self,
        env_ids: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        flags: dict[str, torch.Tensor],
    ) -> None:
        for local_idx, env_id in enumerate(env_ids.detach().cpu().tolist()):
            episode_id = int(self.active_episode_ids[env_id].item())
            steps = int(self.active_episode_steps[env_id].item())
            was_terminated = bool(terminated[env_id].item())
            was_truncated = bool(truncated[env_id].item())
            outcome = self._classify_outcome(flags, local_idx, was_terminated, was_truncated)

            true_reasons = sorted(key for key, values in flags.items() if bool(values[local_idx].item()))
            self.termination_counts.update(true_reasons)

            self.episodes.append(
                TaskEpisodeResult(
                    episode_id=episode_id,
                    env_id=env_id,
                    outcome=outcome,
                    steps=steps,
                    duration_s=steps * self.step_dt,
                    terminated=was_terminated,
                    truncated=was_truncated,
                    termination_reasons=";".join(true_reasons),
                )
            )

            self.completed_episodes += 1
            self.total_steps += steps
            if outcome == "success":
                self.successes += 1
                self.success_steps += steps
            elif outcome == "failure":
                self.failures += 1
            elif outcome == "timeout":
                self.timeouts += 1
            else:
                self.other_outcomes += 1

            self.active_job_mask[env_id] = False
            self.active_episode_ids[env_id] = -1
            self.active_episode_steps[env_id] = 0

    @staticmethod
    def _wilson_interval(successes: int, attempts: int, z: float = 1.959963984540054) -> tuple[float, float]:
        if attempts == 0:
            return 0.0, 0.0
        proportion = successes / attempts
        z_squared = z**2
        denominator = 1.0 + z_squared / attempts
        center = (proportion + z_squared / (2.0 * attempts)) / denominator
        margin = (
            z * math.sqrt(proportion * (1.0 - proportion) / attempts + z_squared / (4.0 * attempts**2)) / denominator
        )
        return max(0.0, center - margin), min(1.0, center + margin)

    def _summary(self) -> dict[str, Any]:
        attempts = self.completed_episodes
        success_rate = self.successes / attempts if attempts else 0.0
        failure_rate = self.failures / attempts if attempts else 0.0
        timeout_rate = self.timeouts / attempts if attempts else 0.0
        other_rate = self.other_outcomes / attempts if attempts else 0.0
        ci_low, ci_high = self._wilson_interval(self.successes, attempts)
        return {
            "requested_episodes": self.num_episodes,
            "completed_episodes": attempts,
            "complete": self.eval_finished,
            "successes": self.successes,
            "failures": self.failures,
            "timeouts": self.timeouts,
            "other_outcomes": self.other_outcomes,
            "success_rate": success_rate,
            "failure_rate": failure_rate,
            "timeout_rate": timeout_rate,
            "other_rate": other_rate,
            "success_rate_ci95": [ci_low, ci_high],
            "mean_steps": self.total_steps / attempts if attempts else 0.0,
            "mean_duration_s": self.total_steps * self.step_dt / attempts if attempts else 0.0,
            "mean_success_steps": self.success_steps / self.successes if self.successes else 0.0,
            "mean_success_duration_s": (self.success_steps * self.step_dt / self.successes if self.successes else 0.0),
            "termination_counts": dict(sorted(self.termination_counts.items())),
        }

    def _print_progress(self, *, final: bool = False) -> None:
        summary = self._summary()
        label = "FINAL" if final else "PROGRESS"
        print(
            f"[TaskEval:{self.task_name}] {label} {self.completed_episodes}/{self.num_episodes} | "
            f"success={self.successes} ({summary['success_rate']:.1%}) | "
            f"failure={self.failures} ({summary['failure_rate']:.1%}) | "
            f"timeout={self.timeouts} ({summary['timeout_rate']:.1%}) | "
            f"other={self.other_outcomes} ({summary['other_rate']:.1%})",
            flush=True,
        )

    def _maybe_print_progress(self) -> None:
        if self.print_interval > 0 and self.completed_episodes >= self._next_print_at:
            self._print_progress()
            while self._next_print_at <= self.completed_episodes:
                self._next_print_at += self.print_interval

        if self.eval_finished and not self._final_report_printed:
            self._print_progress(final=True)
            self._final_report_printed = True

    def _results_paths(self) -> tuple[str, str]:
        os.makedirs(self.output_dir, exist_ok=True)
        return (
            os.path.join(self.output_dir, f"{self.output_prefix}_episodes.csv"),
            os.path.join(self.output_dir, f"{self.output_prefix}_summary.json"),
        )

    def _write_results(self) -> None:
        if self._results_written:
            return

        csv_path, json_path = self._results_paths()
        fieldnames = [field.name for field in fields(TaskEpisodeResult)]
        with open(csv_path, "w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(asdict(episode) for episode in self.episodes)

        payload = {
            "generated_at": datetime.now().astimezone().isoformat(),
            "task_name": self.task_name,
            "step_dt": self.step_dt,
            "config": self.cfg,
            "summary": self._summary(),
            "episodes": [asdict(episode) for episode in self.episodes],
        }
        with open(json_path, "w") as json_file:
            json.dump(payload, json_file, indent=2, default=str)
            json_file.write("\n")

        self._results_written = True
        print(f"[TaskEval:{self.task_name}] Results: {csv_path} | {json_path}", flush=True)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if not self._started:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            self._assign_jobs(env_ids)
            self._started = True
            print(
                f"[TaskEval:{self.task_name}] Evaluating {self.num_episodes} episodes "
                f"with {int(self.active_job_mask.sum().item())} active environments.",
                flush=True,
            )
        else:
            # RL-Games explicitly resets single-environment players after each
            # done. A replacement job was already assigned in ``step``; retain
            # that job rather than consuming another episode ID.
            self.active_episode_steps[self.active_job_mask] = 0
        return obs, info

    def step(self, actions):
        self.active_episode_steps[self.active_job_mask] += 1
        obs, rewards, terminated, truncated, infos = self.env.step(actions)

        terminated_tensor = torch.as_tensor(terminated, dtype=torch.bool, device=self.device)
        truncated_tensor = torch.as_tensor(truncated, dtype=torch.bool, device=self.device)
        if terminated_tensor.ndim == 0:
            terminated_tensor = terminated_tensor.unsqueeze(0)
        if truncated_tensor.ndim == 0:
            truncated_tensor = truncated_tensor.unsqueeze(0)

        done_env_ids = torch.nonzero(terminated_tensor | truncated_tensor, as_tuple=False).squeeze(-1)
        if len(done_env_ids) > 0:
            active_done_env_ids = done_env_ids[self.active_job_mask[done_env_ids]]
            if len(active_done_env_ids) > 0:
                flags = self._get_termination_flags(active_done_env_ids)
                self._record_results(active_done_env_ids, terminated_tensor, truncated_tensor, flags)
                self._assign_jobs(active_done_env_ids)

        self._update_finished_flag()
        self._maybe_print_progress()
        if self.eval_finished:
            self._write_results()

        if not isinstance(infos, dict):
            infos = {"info": infos}
        infos["task_eval_progress"] = self.completed_episodes / self.num_episodes
        infos["task_eval_completed_episodes"] = self.completed_episodes
        infos["task_eval_done"] = self.eval_finished and self.stop_when_done
        infos["eval_done"] = self.eval_finished and self.stop_when_done
        return obs, rewards, terminated, truncated, infos

    def close(self):
        if self.completed_episodes > 0 and not self._final_report_printed:
            self._print_progress(final=True)
            self._final_report_printed = True
        self._write_results()
        return super().close()
