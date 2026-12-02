from __future__ import annotations

import glob
import json
import math
import os
import queue
import threading
import time
from io import BytesIO
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import urllib.parse

import gymnasium as gym
import numpy as np
import torch

try:
    import imageio.v2 as imageio
except ImportError:  # pragma: no cover - optional dependency
    imageio = None


DEFAULT_FRONTEND_HTML = Path(__file__).resolve().parents[3] / "scripts" / "runtime_control_panel_frontend.html"


@dataclass
class RuntimeCommand:
    command_id: int
    name: str
    payload: dict[str, Any]


class RuntimeControlHttpServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], wrapper: "RuntimeControlWrapper"):
        super().__init__(server_address, RuntimeControlHandler)
        self.wrapper = wrapper


class RuntimeControlHandler(BaseHTTPRequestHandler):
    server: RuntimeControlHttpServer

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}")

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(body.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        try:
            parsed = urllib.parse.urlparse(self.path)
            query = urllib.parse.parse_qs(parsed.query)

            if parsed.path == "/":
                self._send_file(self.server.wrapper.frontend_html, "text/html; charset=utf-8")
                return
            if parsed.path == "/api/state":
                self._send_json(self.server.wrapper.get_state_snapshot())
                return
            if parsed.path == "/api/scenes":
                self._send_json(self.server.wrapper.get_scene_catalog())
                return
            if parsed.path == "/api/scene":
                scene_index = int(query.get("scene_index", [0])[0])
                start_clearance = float(query.get("start_clearance", [0.3])[0])
                goal_clearance = float(query.get("goal_clearance", [0.15])[0])
                self._send_json(
                    self.server.wrapper.get_scene_payload(
                        scene_index=scene_index,
                        start_clearance=start_clearance,
                        goal_clearance=goal_clearance,
                    )
                )
                return
            if parsed.path == "/api/render":
                frame = self.server.wrapper.get_render_frame()
                if frame is None:
                    self._send_json({"error": "No render frame available yet."}, HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                self._send_bytes(frame, self.server.wrapper.get_render_frame_content_type())
                return
            if parsed.path == "/api/render_stream":
                self._send_render_stream()
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _send_render_stream(self) -> None:
        boundary = "runtime-render-frame"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

        last_seq = -1
        while True:
            frame = self.server.wrapper.wait_for_render_frame(last_seq, timeout_sec=5.0)
            if frame is None:
                continue
            frame_bytes, content_type, last_seq = frame
            self.wfile.write(f"--{boundary}\r\n".encode("ascii"))
            self.wfile.write(f"Content-Type: {content_type}\r\n".encode("ascii"))
            self.wfile.write(f"Content-Length: {len(frame_bytes)}\r\n".encode("ascii"))
            self.wfile.write(f"X-Frame-Seq: {last_seq}\r\n\r\n".encode("ascii"))
            self.wfile.write(frame_bytes)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._read_json()
            path = self.path

            command_status = None
            if path == "/api/control/pause":
                command_status = self.server.wrapper.enqueue_command("pause", body)
            elif path == "/api/control/resume":
                command_status = self.server.wrapper.enqueue_command("resume", body)
            elif path == "/api/control/step_once":
                command_status = self.server.wrapper.enqueue_command("step_once", body)
            elif path == "/api/control/reset":
                command_status = self.server.wrapper.enqueue_command("reset", body)
            elif path in {"/api/task/set_targets", "/api/task/scene_navigation/set_targets"}:
                command_status = self.server.wrapper.enqueue_command("set_targets", body)
            elif path in {"/api/task/set_subgoals", "/api/task/scene_navigation/set_subgoals"}:
                command_status = self.server.wrapper.enqueue_command("set_subgoals", body)
            elif path in {"/api/task/set_params", "/api/task/scene_navigation/set_params"}:
                command_status = self.server.wrapper.enqueue_command("set_params", body)
            elif path in {"/api/task/set_scene", "/api/task/scene_navigation/set_scene"}:
                command_status = self.server.wrapper.enqueue_command("set_scene", body)
            elif path in {"/api/task/set_object_controls", "/api/task/scene_navigate_move_object/set_controls"}:
                command_status = self.server.wrapper.enqueue_command("set_object_task_controls", body)
            elif path in {"/api/viewer/set", "/api/control/viewer/set"}:
                command_status = self.server.wrapper.enqueue_command("set_viewer", body)
            elif path == "/api/recording/start":
                command_status = self.server.wrapper.enqueue_command("start_recording", body)
            elif path == "/api/recording/stop":
                command_status = self.server.wrapper.enqueue_command("stop_recording", body)
            else:
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return

            self._send_json({"ok": True, "queued": True, "command": command_status, "state": self.server.wrapper.get_state_snapshot()})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


class RuntimeControlWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, cfg: dict[str, Any] | None = None, idle_callback: callable | None = None):
        super().__init__(env)
        self.cfg = cfg or {}
        self.base_env = env.unwrapped
        self.base_env.runtime_control_wrapper = self
        self.idle_callback = idle_callback

        self.host = str(self.cfg.get("host", "127.0.0.1"))
        self.port = int(self.cfg.get("port", 8772))
        frontend_html = Path(self.cfg.get("frontend_html", DEFAULT_FRONTEND_HTML)).resolve()
        if not frontend_html.is_file():
            raise FileNotFoundError(f"Runtime control frontend does not exist: {frontend_html}")
        self.frontend_html = frontend_html
        self.command_queue: queue.Queue[RuntimeCommand] = queue.Queue()
        self._command_condition = threading.Condition()
        self.state_lock = threading.Lock()
        self._render_frame_condition = threading.Condition(self.state_lock)
        self._next_command_id = 1
        self._state_seq = 0
        self._command_statuses: dict[int, dict[str, Any]] = {}
        self._last_command_id: int | None = None

        self.paused = False
        self._step_once_requested = False
        self._last_reward_mean = 0.0
        self._last_done_count = 0
        self._last_info_keys: list[str] = []
        self._latest_obs: Any = None
        self._last_error: str | None = None
        self._needs_policy_refresh = False
        self._forced_scene_indices = torch.full((self.base_env.num_envs,), -1, dtype=torch.long, device=self.base_env.device)
        self._object_task_robot_start_yaws = torch.full(
            (self.base_env.num_envs,), float("nan"), dtype=torch.float32, device=self.base_env.device
        )
        self._object_task_object_start_yaws = torch.full(
            (self.base_env.num_envs,), float("nan"), dtype=torch.float32, device=self.base_env.device
        )
        self._navigation_subgoals_enabled = False
        self._navigation_subgoals: list[list[float]] = []
        self._navigation_active_subgoal_index = 0
        self._navigation_subgoal_switch_distance = 0.3
        self._navigation_final_goal: list[float] | None = None
        self._object_task_phase_subgoals: dict[int, list[list[float]]] = {}
        self._object_task_phase_subgoals_enabled: dict[int, bool] = {}
        self._object_task_phase_active_subgoal_index: dict[int, int] = {}
        self._object_task_phase_switch_distance: dict[int, float] = {}
        self._object_task_phase_final_goal: dict[int, list[float] | None] = {}
        self._object_task_last_phase_index: int | None = None
        self._viewer_locked_to_current_pose = False

        self._recording_enabled = False
        self._recording_dir: Path | None = None
        self._recording_frame_index = 0
        self._recording_last_error: str | None = None
        self._recording_episode_index = 0
        self._recording_completed_episodes = 0
        self._recording_frame_buffer: list[np.ndarray] = []
        self._recording_save_video = True
        self._recording_save_frames = True
        self._recording_fps = 25
        self._recording_source_fps: float | None = self._get_recording_source_fps()
        self._recording_source_frame_index = 0

        self._render_frame_interval_sec = float(self.cfg.get("render_frame_interval_sec", 0.1))
        self._last_render_capture_time = 0.0
        self._render_frame_format = str(self.cfg.get("render_frame_format", "jpeg")).lower()
        if self._render_frame_format not in {"jpeg", "jpg", "png"}:
            self._render_frame_format = "jpeg"
        self._render_frame_jpeg_quality = int(self.cfg.get("render_frame_jpeg_quality", 70))
        self._render_frame_jpeg_quality = max(1, min(95, self._render_frame_jpeg_quality))
        self._latest_render_frame_bytes: bytes | None = None
        self._latest_render_frame_content_type = "image/jpeg" if self._render_frame_format in {"jpeg", "jpg"} else "image/png"
        self._latest_render_frame_seq = 0
        self._latest_render_frame_shape: list[int] | None = None
        self._latest_render_frame_time: str | None = None
        self._latest_render_frame_size_bytes: int | None = None
        self._render_last_error: str | None = None

        self._server = RuntimeControlHttpServer((self.host, self.port), self)
        self._server_thread = threading.Thread(target=self._server.serve_forever, name="runtime-control-http", daemon=True)
        self._server_thread.start()
        print(f"[INFO] Runtime control server listening on http://{self.host}:{self.port}")

    def enqueue_command(self, name: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._enqueue_command(name=name, payload=payload or {})

    def _enqueue_command(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        timestamp = datetime.now().isoformat(timespec="milliseconds")
        with self.state_lock:
            command_id = self._next_command_id
            self._next_command_id += 1
            status = {
                "id": command_id,
                "name": name,
                "status": "queued",
                "queued_at": timestamp,
                "started_at": None,
                "finished_at": None,
                "error": None,
            }
            self._command_statuses[command_id] = status
            self._last_command_id = command_id
            self._state_seq += 1

        with self._command_condition:
            self.command_queue.put(RuntimeCommand(command_id=command_id, name=name, payload=payload))
            self._command_condition.notify_all()
        return dict(status)

    def _set_command_status(self, command: RuntimeCommand, status: str, error: str | None = None) -> None:
        timestamp = datetime.now().isoformat(timespec="milliseconds")
        with self.state_lock:
            command_status = self._command_statuses.setdefault(
                command.command_id,
                {
                    "id": command.command_id,
                    "name": command.name,
                    "queued_at": None,
                    "started_at": None,
                    "finished_at": None,
                    "error": None,
                },
            )
            command_status["status"] = status
            if status == "applying":
                command_status["started_at"] = timestamp
            if status in {"applied", "failed"}:
                command_status["finished_at"] = timestamp
                command_status["error"] = error
            self._last_command_id = command.command_id
            self._state_seq += 1

            if len(self._command_statuses) > 64:
                for old_command_id in sorted(self._command_statuses)[:-64]:
                    del self._command_statuses[old_command_id]

    def before_policy_step(self, obs: Any) -> tuple[bool, Any]:
        self._latest_obs = obs
        return self._wait_until_step_allowed(obs)

    def idle(self) -> None:
        if self.idle_callback is not None:
            self.idle_callback()
        self._capture_runtime_frame_if_needed()

    def reset(self, **kwargs):
        self._prepare_navigation_subgoals_for_reset(None)
        obs, info = self.env.reset(**kwargs)
        self._restore_navigation_subgoals_after_reset(None)
        self._apply_scene_navigate_move_object_reset_overrides(None)
        if self._prepare_object_task_subgoals_for_reset(None):
            obs = self.base_env._get_observations()
        self._latest_obs = obs
        self._capture_runtime_frame_if_needed(force=True)
        return obs, info

    def step(self, action):
        should_step, obs = self._wait_until_step_allowed(self._latest_obs)
        if not should_step:
            self._latest_obs = obs
            rewards, terminated, truncated, infos = self._build_idle_transition()
            return obs, rewards, terminated, truncated, infos

        obs, rewards, terminated, truncated, infos = self.env.step(action)
        self._advance_navigation_subgoal_if_needed()
        if self._advance_object_task_subgoal_if_needed():
            obs = self.base_env._get_observations()
        self._latest_obs = obs
        self._update_transition_state(rewards, terminated | truncated, infos)
        self._capture_runtime_frame_if_needed()
        self._finalize_recording_episode_if_needed(terminated | truncated)
        return obs, rewards, terminated, truncated, infos

    def close(self):
        try:
            self._flush_recording_episode(reason="close", force=False)
            self._server.shutdown()
            self._server.server_close()
        finally:
            return super().close()

    def get_render_frame(self) -> bytes | None:
        with self.state_lock:
            return self._latest_render_frame_bytes

    def get_render_frame_content_type(self) -> str:
        with self.state_lock:
            return self._latest_render_frame_content_type

    def wait_for_render_frame(self, last_seq: int, timeout_sec: float = 5.0) -> tuple[bytes, str, int] | None:
        deadline = time.monotonic() + timeout_sec
        with self._render_frame_condition:
            while True:
                if self._latest_render_frame_bytes is not None and self._latest_render_frame_seq != last_seq:
                    return (
                        self._latest_render_frame_bytes,
                        self._latest_render_frame_content_type,
                        self._latest_render_frame_seq,
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._render_frame_condition.wait(timeout=remaining)

    def get_state_snapshot(self) -> dict[str, Any]:
        with self.state_lock:
            recent_commands = sorted(self._command_statuses.values(), key=lambda item: item["id"])[-12:]
            state = {
                "state_seq": self._state_seq,
                "paused": self.paused,
                "step_once_requested": self._step_once_requested,
                "command_queue_size": self.command_queue.qsize(),
                "last_command_id": self._last_command_id,
                "recent_commands": [dict(command) for command in recent_commands],
                "render_frame": {
                    "available": self._latest_render_frame_bytes is not None,
                    "seq": self._latest_render_frame_seq,
                    "shape": self._latest_render_frame_shape,
                    "captured_at": self._latest_render_frame_time,
                    "encoding": "jpeg" if self._render_frame_format in {"jpeg", "jpg"} else "png",
                    "jpeg_quality": self._render_frame_jpeg_quality if self._render_frame_format in {"jpeg", "jpg"} else None,
                    "size_bytes": self._latest_render_frame_size_bytes,
                    "last_error": self._render_last_error,
                },
                "recording": {
                    "enabled": self._recording_enabled,
                    "output_dir": str(self._recording_dir) if self._recording_dir is not None else None,
                    "frame_index": self._recording_frame_index,
                    "buffered_frames": len(self._recording_frame_buffer),
                    "episode_index": self._recording_episode_index,
                    "completed_episodes": self._recording_completed_episodes,
                    "save_video": self._recording_save_video,
                    "save_frames": self._recording_save_frames,
                    "fps": self._recording_fps,
                    "last_error": self._recording_last_error,
                },
                "reward_mean": self._last_reward_mean,
                "done_count": self._last_done_count,
                "info_keys": self._last_info_keys,
                "last_error": self._last_error,
                "viewer": self._get_viewer_state(),
            }

        active_task = self._get_active_task_optional()
        state["control_panel"] = {
            "title": "Runtime Control Panel",
            "capabilities": self._get_capabilities(),
            "available_task_names": self._get_available_task_names(),
            "routes": {
                "state": "/api/state",
                "scenes": "/api/scenes",
                "scene": "/api/scene",
                "render_frame": "/api/render",
                "render_stream": "/api/render_stream",
                "set_targets": "/api/task/set_targets",
                "set_subgoals": "/api/task/set_subgoals",
                "set_params": "/api/task/set_params",
                "set_scene": "/api/task/set_scene",
                "set_object_controls": "/api/task/set_object_controls",
                "set_viewer": "/api/viewer/set",
                "pause": "/api/control/pause",
                "resume": "/api/control/resume",
                "step_once": "/api/control/step_once",
                "reset": "/api/control/reset",
                "recording_start": "/api/recording/start",
                "recording_stop": "/api/recording/stop",
            },
        }
        state["active_task_name"] = getattr(active_task, "task_name", None)
        state["active_task_index"] = self._get_active_task_index()
        state["robot_root_pos_w"] = self._get_robot_root_position()
        state["task"] = self._get_active_task_snapshot()
        state["current_scene_index"] = self._get_current_scene_index()
        return state

    def get_scene_catalog(self) -> dict[str, Any]:
        scene_manager = self._get_scene_manager()
        current_scene_index = self._get_current_scene_index()
        scenes = []
        for scene_index in range(scene_manager.num_scenes):
            scene_file = self._get_scene_source_file(scene_index)
            scenes.append(
                {
                    "index": scene_index,
                    "name": self._get_scene_display_name(scene_index),
                    "file_name": os.path.basename(scene_file) if scene_file is not None else None,
                    "file_path": scene_file,
                    "is_current": scene_index == current_scene_index,
                }
            )
        return {
            "scenes": scenes,
            "current_scene_index": current_scene_index,
            "num_scenes": scene_manager.num_scenes,
            "active_task_name": getattr(self._get_active_task_optional(), "task_name", None),
        }

    def get_scene_payload(self, scene_index: int, start_clearance: float, goal_clearance: float) -> dict[str, Any]:
        scene_manager = self._get_scene_manager()
        if scene_index < 0 or scene_index >= scene_manager.num_scenes:
            raise IndexError(f"scene_index {scene_index} is out of range for {scene_manager.num_scenes} scenes")

        heightmap = scene_manager.global_heightmaps[scene_index].detach().cpu().numpy()
        clearance = scene_manager.scene_clearance[scene_index].detach().cpu().numpy()
        start_valid_mask = clearance >= start_clearance
        goal_valid_mask = clearance >= goal_clearance
        scene_origin = self._get_scene_origin(scene_index)

        current_scene_index = self._get_current_scene_index()
        robot_grid = None
        target_grid = None
        subgoal_grids: list[dict[str, Any]] = []
        if current_scene_index == scene_index:
            robot_pos_w = self._get_robot_root_position_tensor()
            if robot_pos_w is not None:
                robot_grid = self._world_to_grid_position(robot_pos_w, scene_index)
            task = self._get_scene_navigation_task_optional()
            object_task_context = self._get_object_task_context_optional()
            active_subgoals = self._navigation_subgoals
            active_subgoal_index = self._navigation_active_subgoal_index
            subgoals_enabled = self._navigation_subgoals_enabled
            if task is not None and isinstance(task.target_pos_w, torch.Tensor) and task.target_pos_w.numel() > 0:
                target_grid = self._world_to_grid_position(task.target_pos_w[0], scene_index)
            elif object_task_context is not None:
                phase_index = self._get_object_task_current_phase_index(object_task_context[0])
                phase_target_task = self._get_object_task_phase_target_task(object_task_context, phase_index)
                if phase_target_task is not None and isinstance(phase_target_task.target_pos_w, torch.Tensor) and phase_target_task.target_pos_w.numel() > 0:
                    target_grid = self._world_to_grid_position(phase_target_task.target_pos_w[0], scene_index)
                active_subgoals = self._object_task_phase_subgoals.get(phase_index, [])
                active_subgoal_index = self._object_task_phase_active_subgoal_index.get(phase_index, 0)
                subgoals_enabled = self._object_task_phase_subgoals_enabled.get(phase_index, False)
            for index, subgoal in enumerate(active_subgoals):
                subgoal_tensor = torch.tensor(subgoal, dtype=torch.float32, device=self.base_env.device)
                subgoal_grids.append(
                    {
                        "index": index,
                        "grid": self._world_to_grid_position(subgoal_tensor, scene_index),
                        "is_active": subgoals_enabled and index == active_subgoal_index,
                    }
                )

        return {
            "scene": {
                "index": scene_index,
                "name": self._get_scene_display_name(scene_index),
                "file_name": self._get_scene_file_name(scene_index),
                "file_path": self._get_scene_source_file(scene_index),
            },
            "scene_origin_w": scene_origin,
            "voxel_size": float(scene_manager._occ_scaled_voxel_size),
            "scene_local_frame": {
                "x_min": float(scene_manager._occ_scene_x_min),
                "y_min": float(scene_manager._occ_scene_y_min),
                "x_size": int(heightmap.shape[0]),
                "y_size": int(heightmap.shape[1]),
            },
            "heightmap": np.round(heightmap, 4).tolist(),
            "clearance_map": np.round(clearance, 4).tolist(),
            "start_clearance": float(start_clearance),
            "goal_clearance": float(goal_clearance),
            "start_valid_mask": start_valid_mask.tolist(),
            "goal_valid_mask": goal_valid_mask.tolist(),
            "current_scene_index": current_scene_index,
            "robot_grid": robot_grid,
            "target_grid": target_grid,
            "subgoal_grids": subgoal_grids,
        }

    def _apply_pending_commands(self, obs: Any) -> Any:
        while True:
            try:
                command = self.command_queue.get_nowait()
            except queue.Empty:
                break

            try:
                self._set_command_status(command, "applying")
                obs = self._apply_command(command, obs)
                with self.state_lock:
                    self._last_error = None
                    self._state_seq += 1
                self._set_command_status(command, "applied")
            except Exception as exc:  # noqa: BLE001
                with self.state_lock:
                    self._last_error = str(exc)
                    self._state_seq += 1
                self._set_command_status(command, "failed", error=str(exc))

        return obs

    def _wait_until_step_allowed(self, obs: Any) -> tuple[bool, Any]:
        while True:
            self._needs_policy_refresh = False
            obs = self._apply_pending_commands(obs)

            if self._needs_policy_refresh:
                return False, obs

            if not self.paused:
                return True, obs

            if self._step_once_requested:
                self._step_once_requested = False
                return True, obs

            with self._command_condition:
                if self.command_queue.empty():
                    self._command_condition.wait()

    def _apply_command(self, command: RuntimeCommand, obs: Any) -> Any:
        if command.name == "pause":
            with self.state_lock:
                self.paused = True
            return obs

        if command.name == "resume":
            with self.state_lock:
                self.paused = False
                self._step_once_requested = False
            return obs

        if command.name == "step_once":
            with self.state_lock:
                self.paused = True
                self._step_once_requested = True
            return obs

        if command.name == "reset":
            env_ids = command.payload.get("env_ids")
            return self._reset_envs(obs, env_ids)

        if command.name == "set_targets":
            self._set_scene_navigation_targets(command.payload)
            if command.payload.get("reset_after", True):
                return self._reset_envs(obs, command.payload.get("env_ids"))
            return obs

        if command.name == "set_subgoals":
            self._set_navigation_subgoals(command.payload)
            if command.payload.get("reset_after", False):
                return self._reset_envs(obs, command.payload.get("env_ids"))
            return obs

        if command.name == "set_scene":
            self._set_scene_selection(command.payload)
            if command.payload.get("reset_after", True):
                return self._reset_envs(obs, command.payload.get("env_ids"))
            return obs

        if command.name == "set_object_task_controls":
            self._set_scene_navigate_move_object_controls(command.payload)
            if command.payload.get("reset_after", True):
                return self._reset_envs(obs, command.payload.get("env_ids"))
            return obs

        if command.name == "set_viewer":
            self._set_viewer(command.payload)
            return obs

        if command.name == "set_params":
            self._set_scene_navigation_params(command.payload)
            if command.payload.get("reset_after", False):
                return self._reset_envs(obs, command.payload.get("env_ids"))
            return obs

        if command.name == "start_recording":
            self._start_recording(command.payload)
            if command.payload.get("reset_after", True):
                return self._reset_envs(obs, command.payload.get("env_ids"))
            return obs

        if command.name == "stop_recording":
            self._stop_recording()
            return obs

        raise ValueError(f"Unsupported runtime command: {command.name}")

    def _reset_envs(self, obs: Any, env_ids: list[int] | None) -> Any:
        if env_ids is None:
            self._prepare_navigation_subgoals_for_reset(None)
            with self._apply_scene_override_context():
                reset_obs, _ = self.env.reset()
            self._restore_navigation_subgoals_after_reset(None)
            self._apply_scene_navigate_move_object_reset_overrides(None)
            if self._prepare_object_task_subgoals_for_reset(None):
                reset_obs = self.base_env._get_observations()
            self._latest_obs = reset_obs
            self._needs_policy_refresh = True
            return reset_obs

        if not hasattr(self.base_env, "_reset_idx") or not hasattr(self.base_env, "_get_observations"):
            raise ValueError("Partial reset requires base env to define _reset_idx() and _get_observations().")

        env_ids_tensor = torch.as_tensor(env_ids, dtype=torch.long, device=self.base_env.device)
        self._prepare_navigation_subgoals_for_reset(env_ids)
        with self._apply_scene_override_context():
            self.base_env._reset_idx(env_ids_tensor)
        self._restore_navigation_subgoals_after_reset(env_ids)
        self._apply_scene_navigate_move_object_reset_overrides(env_ids)
        self._prepare_object_task_subgoals_for_reset(env_ids)
        refreshed_obs = self.base_env._get_observations()
        patched_obs = self._patch_observations(obs, refreshed_obs, env_ids_tensor)
        self._latest_obs = patched_obs
        self._needs_policy_refresh = True
        return patched_obs

    def _patch_observations(self, obs: Any, refreshed_obs: Any, env_ids: torch.Tensor):
        if isinstance(obs, dict):
            for key, value in obs.items():
                if key in refreshed_obs and isinstance(value, torch.Tensor):
                    value[env_ids] = refreshed_obs[key][env_ids]
            return obs

        if isinstance(obs, torch.Tensor):
            obs[env_ids] = refreshed_obs[env_ids]
        return obs

    def _get_scene_navigation_task(self):
        task_manager = self._get_task_manager()
        if task_manager is None:
            raise ValueError("Runtime control requires base env.task_manager.")

        for task in task_manager.tasks:
            if getattr(task, "task_name", "") == "scene_navigation":
                return task
        raise ValueError("scene_navigation task not found in task_manager.")

    def _get_task_manager(self):
        return getattr(self.base_env, "task_manager", None)

    def _get_active_task_optional(self):
        task_manager = self._get_task_manager()
        if task_manager is None:
            return None

        if not getattr(task_manager, "tasks", None):
            return None

        try:
            return task_manager.get_active_task(0)
        except Exception:  # noqa: BLE001
            return None

    def _get_active_task_index(self) -> int | None:
        task_manager = self._get_task_manager()
        if task_manager is None:
            return None
        try:
            task_ids = task_manager.get_active_task_ids()
        except Exception:  # noqa: BLE001
            return None
        if task_ids is None or len(task_ids) == 0:
            return None
        return int(task_ids[0].item())

    def _get_available_task_names(self) -> list[str]:
        task_manager = self._get_task_manager()
        if task_manager is None:
            return []
        return [getattr(task, "task_name", type(task).__name__) for task in task_manager.tasks]

    def _get_capabilities(self) -> dict[str, bool]:
        object_task_context = self._get_object_task_context_optional()
        return {
            "scene_map": self._get_scene_manager_optional() is not None,
            "scene_selection": self._get_scene_manager_optional() is not None,
            "task_targets": self._get_scene_navigation_task_optional() is not None,
            "task_parameters": self._get_scene_navigation_task_optional() is not None
            or object_task_context is not None,
            "navigation_subgoals": self._get_scene_navigation_task_optional() is not None
            or bool(self._get_object_task_subgoal_supported_phases(object_task_context)),
            "object_task_controls": object_task_context is not None,
            "viewer_control": self._get_viewer_state().get("available", False),
            "render_frame": True,
            "recording": True,
            "pause_resume": True,
        }

    def _get_scene_navigation_task_optional(self):
        try:
            return self._get_scene_navigation_task()
        except Exception:  # noqa: BLE001
            return None

    def _get_scene_manager_optional(self):
        try:
            return self._get_scene_manager()
        except Exception:  # noqa: BLE001
            return None

    def _get_object_task_context_optional(self) -> tuple[Any, Any, Any, Any] | None:
        task = self._get_active_task_optional()
        if task is None:
            return None
        subtasks = getattr(task, "subtasks", None)
        if not isinstance(subtasks, list):
            return None
        task_name = getattr(task, "task_name", None)
        if task_name == "scene_navigate_move_object" and len(subtasks) >= 2:
            return task, subtasks[0], subtasks[1], subtasks[1]
        if task_name == "scene_object_moving" and len(subtasks) >= 4:
            return task, subtasks[0], subtasks[2], subtasks[1]
        return None

    def _get_scene_navigate_move_object_context_optional(self) -> tuple[Any, Any, Any] | None:
        context = self._get_object_task_context_optional()
        if context is None or getattr(context[0], "task_name", None) != "scene_navigate_move_object":
            return None
        task, navigate_task, goal_task, _ = context
        return task, navigate_task, goal_task

    def _get_object_task_subgoal_supported_phases(self, context: tuple[Any, Any, Any, Any] | None = None) -> dict[int, str]:
        if context is None:
            context = self._get_object_task_context_optional()
        if context is None:
            return {}
        task_name = getattr(context[0], "task_name", None)
        if task_name == "scene_object_moving":
            return {0: "approach", 2: "carry"}
        if task_name == "scene_navigate_move_object":
            return {0: "approach", 1: "move"}
        return {}

    def _get_object_task_current_phase_index(self, task: Any) -> int:
        current_subtask_idx = getattr(task, "_current_subtask_idx", None)
        if isinstance(current_subtask_idx, torch.Tensor) and current_subtask_idx.numel() > 0:
            return int(current_subtask_idx[0].item())
        return 0

    def _get_object_task_phase_target_task(self, context: tuple[Any, Any, Any, Any], phase_index: int) -> Any | None:
        object_task, navigate_task, goal_task, _ = context
        task_name = getattr(object_task, "task_name", None)
        if phase_index == 0:
            return navigate_task
        if task_name == "scene_object_moving" and phase_index == 2:
            return goal_task
        if task_name == "scene_navigate_move_object" and phase_index == 1:
            return goal_task
        return None

    def _get_scene_manager(self):
        scene_manager = getattr(self.base_env, "scene_manager", None)
        if scene_manager is None:
            raise ValueError("Runtime control requires base env.scene_manager.")
        return scene_manager

    def _get_scene_source_files(self) -> list[str]:
        scene_manager = self._get_scene_manager()
        occ_cfg = getattr(getattr(scene_manager, "cfg", None), "occupancy", None)
        if occ_cfg is None:
            return []

        scene_files: list[str] = []
        for path in occ_cfg.scene_data_files:
            if os.path.isdir(path):
                scene_files.extend(glob.glob(os.path.join(path, "**/*.npy"), recursive=True))
                scene_files.extend(glob.glob(os.path.join(path, "**/*.npz"), recursive=True))
            elif os.path.isfile(path) and (path.endswith(".npy") or path.endswith(".npz")):
                scene_files.append(path)

        max_scenes = getattr(occ_cfg, "max_scenes", None)
        if max_scenes is not None and len(scene_files) > max_scenes:
            scene_files = scene_files[:max_scenes]
        return scene_files

    def _get_scene_source_file(self, scene_index: int) -> str | None:
        scene_files = self._get_scene_source_files()
        if 0 <= scene_index < len(scene_files):
            return scene_files[scene_index]
        return None

    def _get_scene_file_name(self, scene_index: int) -> str | None:
        scene_file = self._get_scene_source_file(scene_index)
        if scene_file is None:
            return None
        return os.path.basename(scene_file)

    def _get_scene_display_name(self, scene_index: int) -> str:
        scene_file_name = self._get_scene_file_name(scene_index)
        if scene_file_name:
            return scene_file_name
        return f"Scene {scene_index:03d}"

    def _get_viewer_state(self) -> dict[str, Any]:
        viewer_cfg = getattr(getattr(self.base_env, "cfg", None), "viewer", None)
        viewport_camera_controller = getattr(self.base_env, "viewport_camera_controller", None)

        eye = None
        lookat = None
        env_index = None
        origin_type = None
        asset_name = None

        if viewport_camera_controller is not None:
            default_eye = getattr(viewport_camera_controller, "default_cam_eye", None)
            default_lookat = getattr(viewport_camera_controller, "default_cam_lookat", None)
            if default_eye is not None:
                eye = list(default_eye)
            if default_lookat is not None:
                lookat = list(default_lookat)
            controller_cfg = getattr(viewport_camera_controller, "cfg", None)
            if controller_cfg is not None:
                env_index = int(getattr(controller_cfg, "env_index", 0))
                origin_type = getattr(controller_cfg, "origin_type", None)
                asset_name = getattr(controller_cfg, "asset_name", None)

        if viewer_cfg is not None:
            if eye is None:
                eye = list(getattr(viewer_cfg, "eye", []) or [])
            if lookat is None:
                lookat = list(getattr(viewer_cfg, "lookat", []) or [])
            if env_index is None:
                env_index = int(getattr(viewer_cfg, "env_index", 0))
            if origin_type is None:
                origin_type = getattr(viewer_cfg, "origin_type", None)
            if asset_name is None:
                asset_name = getattr(viewer_cfg, "asset_name", None)

        camera_controller_cfg = getattr(getattr(self.base_env, "cfg", None), "camera_controller", None)
        camera_controller = getattr(self.base_env, "camera_controller", None)
        if camera_controller is not None and getattr(camera_controller, "cfg", None) is not None:
            camera_controller_cfg = camera_controller.cfg

        return {
            "available": bool(hasattr(self.base_env, "sim") and (viewport_camera_controller is not None or viewer_cfg is not None)),
            "eye": eye,
            "lookat": lookat,
            "env_index": env_index,
            "origin_type": origin_type,
            "asset_name": asset_name,
            "locked_to_current_pose": bool(self._viewer_locked_to_current_pose),
            "camera_controller_enabled": bool(getattr(camera_controller_cfg, "enabled", False)) if camera_controller_cfg is not None else False,
            "camera_controller_mode": getattr(camera_controller_cfg, "mode", None) if camera_controller_cfg is not None else None,
        }

    def _get_object_task_text_feature(self, task: Any) -> Any | None:
        observation_manager = getattr(task, "_observation_manager", None)
        if observation_manager is None:
            observation_manager = getattr(task, "observation_manager", None)
        if observation_manager is None or not hasattr(observation_manager, "get_feature"):
            return None
        runtime_clip = getattr(getattr(task, "cfg", None), "runtime_clip", None)
        return observation_manager.get_feature(getattr(runtime_clip, "feature_name", "clip_text"))

    def _get_object_task_snapshot(self, task: Any, navigate_task: Any, goal_task: Any, text_task: Any) -> dict[str, Any]:
        fixed_start_poses = getattr(navigate_task.cfg, "fixed_start_poses", None) or []
        robot_start = fixed_start_poses[0][0] if fixed_start_poses else self._get_robot_root_position()

        object_start = fixed_start_poses[0][1] if fixed_start_poses else None
        if object_start is None:
            try:
                object_pos_w, _, _ = self._get_scene_manager().get_object_pose(navigate_task.cfg.object_name)
                if isinstance(object_pos_w, torch.Tensor) and object_pos_w.numel() > 0:
                    object_start = object_pos_w[0].detach().cpu().tolist()
            except Exception:  # noqa: BLE001
                object_start = None

        fixed_target_poses = getattr(goal_task.cfg, "fixed_target_poses", None) or []
        goal_pos = fixed_target_poses[0] if fixed_target_poses else None
        if goal_pos is not None:
            goal_pos = self._goal_cfg_position_to_world(goal_task, goal_pos)
        if goal_pos is None and hasattr(goal_task, "target_pos_w") and isinstance(goal_task.target_pos_w, torch.Tensor):
            if goal_task.target_pos_w.numel() > 0:
                goal_pos = goal_task.target_pos_w[0].detach().cpu().tolist()

        robot_start_yaw = None
        if torch.isfinite(self._object_task_robot_start_yaws[0]):
            robot_start_yaw = float(self._object_task_robot_start_yaws[0].item())
        else:
            robot_root_quat = getattr(getattr(self.base_env.robot, "data", None), "root_quat_w", None)
            if isinstance(robot_root_quat, torch.Tensor) and robot_root_quat.numel() > 0:
                robot_start_yaw = self._quat_to_yaw(robot_root_quat[0])

        object_start_yaw = None
        if torch.isfinite(self._object_task_object_start_yaws[0]):
            object_start_yaw = float(self._object_task_object_start_yaws[0].item())
        else:
            try:
                _, object_quat_w, _ = self._get_scene_manager().get_object_pose(navigate_task.cfg.object_name)
                if isinstance(object_quat_w, torch.Tensor) and object_quat_w.numel() > 0:
                    object_start_yaw = self._quat_to_yaw(object_quat_w[0])
            except Exception:  # noqa: BLE001
                object_start_yaw = None

        selected_text_index = None
        selected_text = None
        text_options: list[str] = []
        feature = self._get_object_task_text_feature(text_task)
        if feature is not None:
            text_options = list(getattr(feature, "_texts", ()) or [])
            selected = getattr(feature, "_selected", None)
            if isinstance(selected, torch.Tensor) and selected.numel() > 0:
                selected_text_index = int(selected[0].item())
                if 0 <= selected_text_index < len(text_options):
                    selected_text = text_options[selected_text_index]

        current_phase_index = None
        phase_task_name = None
        current_subtask_idx = getattr(task, "_current_subtask_idx", None)
        if isinstance(current_subtask_idx, torch.Tensor) and current_subtask_idx.numel() > 0:
            current_phase_index = int(current_subtask_idx[0].item())
            subtasks = getattr(task, "subtasks", [])
            if 0 <= current_phase_index < len(subtasks):
                phase_task_name = getattr(subtasks[current_phase_index], "task_name", type(subtasks[current_phase_index]).__name__)

        return {
            "object_name": navigate_task.cfg.object_name,
            "task_name": getattr(task, "task_name", type(task).__name__),
            "robot_start_pos_w": robot_start,
            "robot_start_yaw": robot_start_yaw,
            "object_start_pos_w": object_start,
            "object_start_yaw": object_start_yaw,
            "goal_pos_w": goal_pos,
            "text_options": text_options,
            "selected_text_index": selected_text_index,
            "selected_text": selected_text,
            "current_phase_index": current_phase_index,
            "current_phase_task_name": phase_task_name,
        }

    def _set_scene_navigation_targets(self, payload: dict[str, Any]) -> None:
        task = self._get_scene_navigation_task()
        live_update = bool(payload.get("live_update", False))

        scene_index = payload.get("scene_index")
        env_ids = payload.get("env_ids")
        if scene_index is not None:
            self._set_forced_scene_index(int(scene_index), env_ids)

        start_cell = payload.get("start_cell")
        goal_cell = payload.get("goal_cell")
        if live_update and goal_cell is not None and start_cell is None:
            if scene_index is None:
                scene_index = self._get_current_scene_index()
            if scene_index is None:
                raise ValueError("goal_cell live update requires a valid scene_index.")
            goal = self._grid_to_world_position(int(goal_cell["i"]), int(goal_cell["j"]), int(scene_index))
            payload = {**payload, "goal": goal}
        elif start_cell is not None and goal_cell is not None:
            if scene_index is None:
                scene_index = self._get_current_scene_index()
            if scene_index is None:
                raise ValueError("start_cell/goal_cell requires a valid scene_index.")
            start = self._grid_to_world_position(int(start_cell["i"]), int(start_cell["j"]), int(scene_index))
            goal = self._grid_to_world_position(int(goal_cell["i"]), int(goal_cell["j"]), int(scene_index))
            payload = {**payload, "start": start, "goal": goal}

        start = payload.get("start")
        goal = payload.get("goal")
        if live_update and goal is not None and start is None:
            self._apply_live_scene_navigation_goal(task, goal, env_ids)
            return
        if start is None or goal is None:
            raise ValueError("set_targets requires both start and goal.")

        start_pos = self._normalize_position(start)
        goal_pos = self._normalize_position(goal)
        start_yaw = payload.get("start_yaw")
        self._clear_navigation_subgoals()
        task.cfg.start_goal_sampling_mode = "fixed"
        task.cfg.fixed_start_pos = [start_pos]
        task.cfg.fixed_target_pos = [goal_pos]
        task.cfg.fixed_start_yaw = [float(start_yaw)] if start_yaw is not None else None

    def _set_viewer(self, payload: dict[str, Any]) -> None:
        eye = payload.get("eye")
        lookat = payload.get("lookat")
        if eye is None or lookat is None:
            raise ValueError("set_viewer requires both eye and lookat.")

        eye_values = self._normalize_position(eye)
        lookat_values = self._normalize_position(lookat)
        env_index = payload.get("env_index")
        origin_type = payload.get("origin_type")
        disable_camera_controller = bool(payload.get("disable_camera_controller", True))
        lock_viewer = bool(payload.get("lock_viewer", False))

        if origin_type is not None:
            origin_type = str(origin_type)
            if origin_type not in {"world", "env", "asset_root"}:
                raise ValueError("origin_type must be one of: world, env, asset_root.")

        viewer_cfg = getattr(getattr(self.base_env, "cfg", None), "viewer", None)
        viewport_camera_controller = getattr(self.base_env, "viewport_camera_controller", None)
        camera_controller_cfg = getattr(getattr(self.base_env, "cfg", None), "camera_controller", None)
        camera_controller = getattr(self.base_env, "camera_controller", None)

        effective_env_index = int(env_index) if env_index is not None else 0
        effective_origin_type = origin_type
        effective_asset_name = None
        if viewport_camera_controller is not None and getattr(viewport_camera_controller, "cfg", None) is not None:
            effective_env_index = int(getattr(viewport_camera_controller.cfg, "env_index", effective_env_index))
            if effective_origin_type is None:
                effective_origin_type = getattr(viewport_camera_controller.cfg, "origin_type", None)
            effective_asset_name = getattr(viewport_camera_controller.cfg, "asset_name", None)
        if viewer_cfg is not None:
            effective_env_index = int(env_index) if env_index is not None else int(getattr(viewer_cfg, "env_index", effective_env_index))
            if effective_origin_type is None:
                effective_origin_type = getattr(viewer_cfg, "origin_type", None)
            if effective_asset_name is None:
                effective_asset_name = getattr(viewer_cfg, "asset_name", None)

        if lock_viewer and str(effective_origin_type or "world") == "asset_root":
            eye_values, lookat_values = self._resolve_viewer_world_pose(
                eye_values,
                lookat_values,
                origin_type="asset_root",
                env_index=effective_env_index,
                asset_name=effective_asset_name,
            )
            origin_type = "world"
            effective_origin_type = "world"
            self._viewer_locked_to_current_pose = True
        else:
            self._viewer_locked_to_current_pose = False

        if disable_camera_controller:
            if camera_controller_cfg is not None:
                camera_controller_cfg.enabled = False
            if camera_controller is not None and getattr(camera_controller, "cfg", None) is not None:
                camera_controller.cfg.enabled = False

        if viewer_cfg is not None:
            viewer_cfg.eye = tuple(eye_values)
            viewer_cfg.lookat = tuple(lookat_values)
            if env_index is not None:
                viewer_cfg.env_index = int(env_index)
            if origin_type is not None:
                viewer_cfg.origin_type = origin_type

        if viewport_camera_controller is not None:
            viewport_camera_controller.default_cam_eye = tuple(eye_values)
            viewport_camera_controller.default_cam_lookat = tuple(lookat_values)
            if getattr(viewport_camera_controller, "cfg", None) is not None:
                if env_index is not None:
                    viewport_camera_controller.cfg.env_index = int(env_index)
                if origin_type is not None:
                    viewport_camera_controller.cfg.origin_type = origin_type
            if hasattr(viewport_camera_controller, "update_view_location"):
                viewport_camera_controller.update_view_location(eye=eye_values, lookat=lookat_values)

        if hasattr(self.base_env, "sim") and hasattr(self.base_env.sim, "set_camera_view"):
            eye_w, lookat_w = self._resolve_viewer_world_pose(
                eye_values,
                lookat_values,
                origin_type=str(effective_origin_type or "world"),
                env_index=effective_env_index,
                asset_name=effective_asset_name,
            )
            self.base_env.sim.set_camera_view(eye=tuple(eye_w), target=tuple(lookat_w))

    def _resolve_viewer_world_pose(
        self,
        eye: list[float],
        lookat: list[float],
        origin_type: str,
        env_index: int,
        asset_name: str | None,
    ) -> tuple[list[float], list[float]]:
        if origin_type == "world":
            return eye, lookat

        origin = self._get_viewer_origin_world(origin_type=origin_type, env_index=env_index, asset_name=asset_name)
        return (
            [origin[0] + eye[0], origin[1] + eye[1], origin[2] + eye[2]],
            [origin[0] + lookat[0], origin[1] + lookat[1], origin[2] + lookat[2]],
        )

    def _get_viewer_origin_world(self, origin_type: str, env_index: int, asset_name: str | None) -> list[float]:
        env_index = max(0, min(int(env_index), self.base_env.num_envs - 1))
        if origin_type == "env":
            terrain = getattr(self.base_env, "terrain", None)
            env_origins = getattr(terrain, "env_origins", None)
            if isinstance(env_origins, torch.Tensor) and env_origins.numel() > 0:
                return env_origins[env_index].detach().cpu().tolist()
            return [0.0, 0.0, 0.0]

        if origin_type == "asset_root":
            if asset_name in {None, "robot"}:
                root_pos = getattr(getattr(self.base_env.robot, "data", None), "root_pos_w", None)
                if isinstance(root_pos, torch.Tensor) and root_pos.numel() > 0:
                    return root_pos[env_index].detach().cpu().tolist()
            try:
                object_pos_w, _, _ = self._get_scene_manager().get_object_pose(str(asset_name))
                if isinstance(object_pos_w, torch.Tensor) and object_pos_w.numel() > 0:
                    return object_pos_w[env_index].detach().cpu().tolist()
            except Exception:  # noqa: BLE001
                pass
            return self._get_viewer_origin_world(origin_type="env", env_index=env_index, asset_name=None)

        return [0.0, 0.0, 0.0]

    def _set_scene_navigate_move_object_controls(self, payload: dict[str, Any]) -> None:
        context = self._get_object_task_context_optional()
        if context is None:
            raise ValueError("No runtime-controllable object-moving task is active.")

        object_task, navigate_task, goal_task, text_task = context
        scene_index = payload.get("scene_index")
        env_ids = payload.get("env_ids")
        if scene_index is not None:
            self._set_forced_scene_index(int(scene_index), env_ids)

        goal_cell = payload.get("goal_cell")
        if goal_cell is not None:
            if scene_index is None:
                scene_index = self._get_current_scene_index()
            if scene_index is None:
                raise ValueError("goal_cell requires a valid scene_index.")
            goal = self._grid_to_world_position(int(goal_cell["i"]), int(goal_cell["j"]), int(scene_index))
            payload = {**payload, "goal": goal}

        robot_start = payload.get("robot_start")
        object_start = payload.get("object_start")
        if robot_start is not None or object_start is not None:
            fixed_start_poses = getattr(navigate_task.cfg, "fixed_start_poses", None) or []
            current_robot_start = fixed_start_poses[0][0] if fixed_start_poses else self._get_robot_root_position()
            current_object_start = fixed_start_poses[0][1] if fixed_start_poses else None
            if current_object_start is None:
                object_pos_w, _, _ = self._get_scene_manager().get_object_pose(navigate_task.cfg.object_name)
                current_object_start = object_pos_w[0].detach().cpu().tolist()

            robot_start_pos = self._normalize_position(robot_start) if robot_start is not None else self._normalize_position(current_robot_start)
            object_start_pos = self._normalize_position(object_start) if object_start is not None else self._normalize_position(current_object_start)
            navigate_task.cfg.fixed_start_poses = [(robot_start_pos, object_start_pos)]

        robot_start_yaw = payload.get("robot_start_yaw")
        if robot_start_yaw is not None:
            env_ids_tensor = self._resolve_env_ids(env_ids)
            self._object_task_robot_start_yaws[env_ids_tensor] = float(robot_start_yaw)

        object_start_yaw = payload.get("object_start_yaw")
        if object_start_yaw is not None:
            env_ids_tensor = self._resolve_env_ids(env_ids)
            self._object_task_object_start_yaws[env_ids_tensor] = float(object_start_yaw)

        if robot_start is not None or object_start is not None or robot_start_yaw is not None or object_start_yaw is not None:
            self._apply_scene_navigate_move_object_reset_overrides(env_ids)

        goal = payload.get("goal")
        if goal is not None:
            env_ids_tensor = self._resolve_env_ids(env_ids)
            goal_pos_world = self._normalize_position(goal)
            goal_task.cfg.fixed_target_poses = [self._goal_world_position_to_cfg(goal_task, goal_pos_world, env_ids_tensor)]
            if hasattr(goal_task, "target_pos_w") and isinstance(goal_task.target_pos_w, torch.Tensor):
                goal_tensor = torch.tensor(goal_pos_world, dtype=torch.float32, device=goal_task.device)
                goal_task.target_pos_w[env_ids_tensor] = goal_tensor

            subtasks = getattr(object_task, "subtasks", None)
            if getattr(object_task, "task_name", None) == "scene_object_moving" and isinstance(subtasks, list) and len(subtasks) >= 4:
                place_task = subtasks[3]
                if hasattr(place_task, "target_pos_w") and isinstance(place_task.target_pos_w, torch.Tensor):
                    goal_tensor = torch.tensor(goal_pos_world, dtype=torch.float32, device=place_task.device)
                    place_task.target_pos_w[env_ids_tensor] = goal_tensor

        text_index = payload.get("text_index")
        if text_index is not None:
            feature = self._get_object_task_text_feature(text_task)
            if feature is None:
                raise ValueError("Active object-moving task has no runtime text feature.")
            text_options = list(getattr(feature, "_texts", ()) or [])
            text_index = int(text_index)
            if text_index < 0 or text_index >= len(text_options):
                raise ValueError(f"text_index {text_index} is out of range for {len(text_options)} text options.")
            env_ids_tensor = self._resolve_env_ids(env_ids).to(device=feature._selected.device, dtype=torch.long)
            feature._selected[env_ids_tensor] = text_index
            feature.cfg.default_text_index = text_index
            feature.cfg.sampling_mode = "fixed"
            if hasattr(feature, "_sampling_mode"):
                feature._sampling_mode = "fixed"
            if hasattr(feature.cfg, "resample_on_reset"):
                feature.cfg.resample_on_reset = False
            if hasattr(text_task.cfg, "runtime_clip") and text_task.cfg.runtime_clip is not None:
                text_task.cfg.runtime_clip.default_text_index = text_index
                text_task.cfg.runtime_clip.sampling_mode = "fixed"
                text_task.cfg.runtime_clip.resample_on_reset = False

    def _goal_cfg_position_to_world(self, goal_task: Any, goal_pos: Any) -> list[float]:
        goal_values = self._normalize_position(goal_pos)
        if hasattr(getattr(goal_task, "cfg", None), "target_clearance_radius") and not hasattr(getattr(goal_task, "cfg", None), "clearance_radius"):
            origin = self.base_env.terrain.env_origins[0].detach().cpu().tolist()
            return [goal_values[0] + origin[0], goal_values[1] + origin[1], goal_values[2] + origin[2]]
        return goal_values

    def _goal_world_position_to_cfg(self, goal_task: Any, goal_pos_world: Any, env_ids_tensor: torch.Tensor) -> list[float]:
        goal_values = self._normalize_position(goal_pos_world)
        if hasattr(getattr(goal_task, "cfg", None), "target_clearance_radius") and not hasattr(getattr(goal_task, "cfg", None), "clearance_radius"):
            reference_env = int(env_ids_tensor[0].item()) if env_ids_tensor.numel() > 0 else 0
            origin = self.base_env.terrain.env_origins[reference_env].detach().cpu().tolist()
            return [goal_values[0] - origin[0], goal_values[1] - origin[1], goal_values[2] - origin[2]]
        return goal_values

    def _set_navigation_subgoals(self, payload: dict[str, Any]) -> None:
        task = self._get_scene_navigation_task_optional()
        object_context = self._get_object_task_context_optional()
        if task is None and object_context is None:
            raise ValueError("No task with runtime subgoal support is active.")

        scene_index = payload.get("scene_index")
        if scene_index is None:
            scene_index = self._get_current_scene_index()
        if scene_index is None:
            raise ValueError("set_subgoals requires a valid scene_index.")

        subgoals_payload = payload.get("subgoals")
        if not isinstance(subgoals_payload, list):
            raise ValueError("set_subgoals requires a subgoals array.")

        subgoals: list[list[float]] = []
        for item in subgoals_payload:
            if isinstance(item, dict) and item.get("cell") is not None:
                cell = item["cell"]
                subgoals.append(self._grid_to_world_position(int(cell["i"]), int(cell["j"]), int(scene_index)))
            else:
                subgoals.append(self._normalize_position(item))

        if task is None:
            self._set_object_task_phase_subgoals(object_context, payload, subgoals)
            return

        self._navigation_final_goal = None
        if hasattr(task, "target_pos_w") and isinstance(task.target_pos_w, torch.Tensor) and task.target_pos_w.numel() > 0:
            self._navigation_final_goal = task.target_pos_w[0].detach().cpu().tolist()
        self._navigation_subgoals = subgoals
        self._navigation_subgoals_enabled = len(subgoals) > 0
        self._navigation_active_subgoal_index = 0
        self._navigation_subgoal_switch_distance = float(payload.get("switch_distance", 0.3))

        if not self._navigation_subgoals_enabled:
            self._clear_navigation_subgoals()
            return

        task.cfg.start_goal_sampling_mode = "fixed"
        task.cfg.fixed_target_pos = [subgoals[0]]
        self._apply_live_scene_navigation_goal(task, subgoals[0], payload.get("env_ids"))

    def _set_object_task_phase_subgoals(
        self,
        context: tuple[Any, Any, Any, Any] | None,
        payload: dict[str, Any],
        subgoals: list[list[float]],
    ) -> None:
        if context is None:
            raise ValueError("No runtime-controllable object task is active.")
        supported_phases = self._get_object_task_subgoal_supported_phases(context)
        if not supported_phases:
            raise ValueError("Active object task does not support phase subgoals.")

        object_task = context[0]
        phase_index_raw = payload.get("phase_index")
        phase_index = int(phase_index_raw) if phase_index_raw is not None else self._get_object_task_current_phase_index(object_task)
        if phase_index not in supported_phases:
            phase_index = next(iter(supported_phases))

        target_task = self._get_object_task_phase_target_task(context, phase_index)
        if target_task is None:
            raise ValueError(f"Object task phase {phase_index} has no runtime target for subgoals.")

        final_goal = None
        if hasattr(target_task, "target_pos_w") and isinstance(target_task.target_pos_w, torch.Tensor) and target_task.target_pos_w.numel() > 0:
            final_goal = target_task.target_pos_w[0].detach().cpu().tolist()

        if subgoals:
            self._object_task_phase_subgoals[phase_index] = subgoals
            self._object_task_phase_subgoals_enabled[phase_index] = True
            self._object_task_phase_active_subgoal_index[phase_index] = 0
            self._object_task_phase_switch_distance[phase_index] = float(payload.get("switch_distance", 0.3))
            self._object_task_phase_final_goal[phase_index] = final_goal
            self._apply_object_task_phase_target(context, phase_index, subgoals[0], payload.get("env_ids"))
        else:
            self._clear_object_task_phase_subgoals(phase_index, context, payload.get("env_ids"))

    def _clear_object_task_phase_subgoals(
        self,
        phase_index: int | None = None,
        context: tuple[Any, Any, Any, Any] | None = None,
        env_ids: list[int] | None = None,
    ) -> None:
        phase_indices = [phase_index] if phase_index is not None else list(self._object_task_phase_subgoals.keys())
        for current_phase_index in phase_indices:
            final_goal = self._object_task_phase_final_goal.get(current_phase_index)
            self._object_task_phase_subgoals_enabled[current_phase_index] = False
            self._object_task_phase_subgoals[current_phase_index] = []
            self._object_task_phase_active_subgoal_index[current_phase_index] = 0
            self._object_task_phase_final_goal[current_phase_index] = None
            if context is not None and final_goal is not None:
                self._apply_object_task_phase_target(context, current_phase_index, final_goal, env_ids)

    def _prepare_object_task_subgoals_for_reset(self, env_ids: list[int] | None) -> bool:
        context = self._get_object_task_context_optional()
        if context is None:
            return False
        self._object_task_last_phase_index = None
        applied = False
        for phase_index, subgoals in list(self._object_task_phase_subgoals.items()):
            if subgoals:
                self._object_task_phase_subgoals_enabled[phase_index] = True
                self._object_task_phase_active_subgoal_index[phase_index] = 0
                self._apply_object_task_phase_target(context, phase_index, subgoals[0], env_ids)
                applied = True
        return applied

    def _apply_object_task_phase_target(
        self,
        context: tuple[Any, Any, Any, Any],
        phase_index: int,
        goal: Any,
        env_ids: list[int] | None,
    ) -> None:
        target_task = self._get_object_task_phase_target_task(context, phase_index)
        if target_task is None or not hasattr(target_task, "target_pos_w"):
            return
        goal_pos = self._normalize_position(goal)
        env_ids_tensor = self._resolve_env_ids(env_ids)
        goal_tensor = torch.tensor(goal_pos, dtype=torch.float32, device=target_task.device)
        target_task.target_pos_w[env_ids_tensor] = goal_tensor

        if phase_index != 0 and hasattr(getattr(target_task, "cfg", None), "fixed_target_poses"):
            target_task.cfg.fixed_target_poses = [self._goal_world_position_to_cfg(target_task, goal_pos, env_ids_tensor)]

        object_task = context[0]
        subtasks = getattr(object_task, "subtasks", None)
        if getattr(object_task, "task_name", None) == "scene_object_moving" and phase_index == 2 and isinstance(subtasks, list) and len(subtasks) >= 4:
            place_task = subtasks[3]
            if hasattr(place_task, "target_pos_w") and isinstance(place_task.target_pos_w, torch.Tensor):
                place_task.target_pos_w[env_ids_tensor] = goal_tensor

    def _advance_object_task_subgoal_if_needed(self) -> bool:
        context = self._get_object_task_context_optional()
        if context is None:
            return False
        object_task = context[0]
        phase_index = self._get_object_task_current_phase_index(object_task)
        if self._object_task_last_phase_index != phase_index:
            self._object_task_last_phase_index = phase_index
            if self._object_task_phase_subgoals.get(phase_index):
                self._object_task_phase_active_subgoal_index[phase_index] = 0
                self._object_task_phase_subgoals_enabled[phase_index] = True

        subgoals = self._object_task_phase_subgoals.get(phase_index, [])
        if not subgoals or not self._object_task_phase_subgoals_enabled.get(phase_index, False):
            return False

        robot_pos = self._get_robot_root_position_tensor()
        if robot_pos is None:
            return False

        active_index = self._object_task_phase_active_subgoal_index.get(phase_index, 0)
        current_subgoal = torch.tensor(subgoals[active_index], dtype=torch.float32, device=robot_pos.device)
        distance = torch.norm(robot_pos[:2] - current_subgoal[:2]).item()
        if distance < self._object_task_phase_switch_distance.get(phase_index, 0.3):
            if active_index + 1 < len(subgoals):
                active_index += 1
                self._object_task_phase_active_subgoal_index[phase_index] = active_index
            else:
                self._object_task_phase_subgoals_enabled[phase_index] = False
                final_goal = self._object_task_phase_final_goal.get(phase_index)
                if final_goal is not None:
                    self._apply_object_task_phase_target(context, phase_index, final_goal, None)
                    return True
                return False

        self._apply_object_task_phase_target(context, phase_index, subgoals[active_index], None)
        return True

    def _clear_navigation_subgoals(self) -> None:
        self._navigation_subgoals_enabled = False
        self._navigation_subgoals = []
        self._navigation_active_subgoal_index = 0
        self._navigation_final_goal = None

    def _prepare_navigation_subgoals_for_reset(self, env_ids: list[int] | None) -> None:
        if not self._navigation_subgoals:
            return

        self._navigation_subgoals_enabled = True
        self._navigation_active_subgoal_index = 0
        task = self._get_scene_navigation_task_optional()
        if task is None:
            return

        task.cfg.start_goal_sampling_mode = "fixed"
        task.cfg.fixed_target_pos = [self._navigation_subgoals[0]]

    def _restore_navigation_subgoals_after_reset(self, env_ids: list[int] | None) -> None:
        if not self._navigation_subgoals:
            return

        task = self._get_scene_navigation_task_optional()
        if task is None:
            return

        self._apply_live_scene_navigation_goal(task, self._navigation_subgoals[0], env_ids)

    def _advance_navigation_subgoal_if_needed(self) -> None:
        if not self._navigation_subgoals_enabled or not self._navigation_subgoals:
            return

        robot_pos = self._get_robot_root_position_tensor()
        if robot_pos is None:
            return

        current_subgoal = torch.tensor(
            self._navigation_subgoals[self._navigation_active_subgoal_index],
            dtype=torch.float32,
            device=robot_pos.device,
        )
        distance = torch.norm(robot_pos[:2] - current_subgoal[:2]).item()
        if distance >= self._navigation_subgoal_switch_distance:
            return

        if self._navigation_active_subgoal_index + 1 >= len(self._navigation_subgoals):
            self._navigation_subgoals_enabled = False
            return

        self._navigation_active_subgoal_index += 1
        next_subgoal = self._navigation_subgoals[self._navigation_active_subgoal_index]
        task = self._get_scene_navigation_task_optional()
        if task is not None:
            task.cfg.fixed_target_pos = [next_subgoal]
            self._apply_live_scene_navigation_goal(task, next_subgoal, None)

    def _apply_live_scene_navigation_goal(self, task: Any, goal: Any, env_ids: list[int] | None) -> None:
        goal_pos = self._normalize_position(goal)
        env_ids_tensor = self._resolve_env_ids(env_ids)
        goal_tensor = torch.tensor(goal_pos, dtype=torch.float32, device=task.device)
        task.target_pos_w[env_ids_tensor] = goal_tensor
        task.cfg.fixed_target_pos = [goal_pos]

        robot = getattr(task, "robot", None)
        if robot is not None and hasattr(robot, "data") and hasattr(robot.data, "root_pos_w"):
            robot_pos = robot.data.root_pos_w[env_ids_tensor]
            task.prev_dist[env_ids_tensor] = torch.norm(robot_pos[:, :2] - goal_tensor[:2], dim=-1)

        with self.state_lock:
            self._state_seq += 1

    def _set_scene_selection(self, payload: dict[str, Any]) -> None:
        scene_index = payload.get("scene_index")
        if scene_index is None:
            raise ValueError("set_scene requires scene_index")
        self._set_forced_scene_index(int(scene_index), payload.get("env_ids"))

        sampling_mode = payload.get("sampling_mode")
        if sampling_mode is not None:
            task = self._get_scene_navigation_task_optional()
            if task is not None:
                task.cfg.start_goal_sampling_mode = str(sampling_mode)
                if sampling_mode == "sample":
                    task.cfg.fixed_start_pos = None
                    task.cfg.fixed_target_pos = None

    def _set_scene_navigation_params(self, payload: dict[str, Any]) -> None:
        task = self._get_scene_navigation_task_optional()
        object_context = self._get_object_task_context_optional()
        if task is None and object_context is None:
            raise ValueError("No runtime-adjustable task parameters are available for the active task.")

        if object_context is not None and task is None:
            object_task, navigate_task, goal_task, _ = object_context
            place_task = None
            subtasks = getattr(object_task, "subtasks", None)
            if getattr(object_task, "task_name", None) == "scene_object_moving" and isinstance(subtasks, list) and len(subtasks) >= 4:
                place_task = subtasks[3]
            allowed_fields = {
                "position_threshold": float,
                "success_dwell_time": float,
                "start_clearance_radius": float,
                "goal_clearance_radius": float,
                "min_goal_distance": float,
                "max_goal_distance": float,
                "terminate_on_collision": bool,
                "start_goal_sampling_mode": str,
            }
            for key, value in payload.items():
                if key in {"env_ids", "reset_after"}:
                    continue
                if key not in allowed_fields:
                    raise ValueError(f"Unsupported runtime task parameter: {key}")
                expected_type = allowed_fields[key]
                cast_value = bool(value) if expected_type is bool else expected_type(value)
                if key == "position_threshold":
                    goal_task.cfg.position_threshold = cast_value
                elif key == "success_dwell_time":
                    if hasattr(goal_task.cfg, "success_dwell_time"):
                        goal_task.cfg.success_dwell_time = cast_value
                    elif place_task is not None and hasattr(place_task.cfg, "stable_time"):
                        place_task.cfg.stable_time = cast_value
                elif key == "start_clearance_radius":
                    navigate_task.cfg.robot_clearance_radius = cast_value
                elif key == "goal_clearance_radius":
                    if hasattr(goal_task.cfg, "clearance_radius"):
                        goal_task.cfg.clearance_radius = cast_value
                    elif hasattr(goal_task.cfg, "target_clearance_radius"):
                        goal_task.cfg.target_clearance_radius = cast_value
                elif key == "min_goal_distance":
                    goal_task.cfg.min_goal_distance = cast_value
                elif key == "max_goal_distance":
                    goal_task.cfg.max_goal_distance = cast_value
                elif key == "terminate_on_collision":
                    for subtask in getattr(object_task, "subtasks", []) or []:
                        if hasattr(subtask.cfg, "terminate_on_collision"):
                            subtask.cfg.terminate_on_collision = cast_value
                    if hasattr(object_task.cfg, "terminate_on_collision"):
                        object_task.cfg.terminate_on_collision = cast_value
                elif key == "start_goal_sampling_mode" and cast_value not in {"sample", "fixed"}:
                    raise ValueError("start_goal_sampling_mode must be 'sample' or 'fixed'.")
                elif key == "start_goal_sampling_mode" and cast_value == "sample":
                    navigate_task.cfg.fixed_start_poses = None
                    goal_task.cfg.fixed_target_poses = None
                    env_ids_tensor = self._resolve_env_ids(payload.get("env_ids"))
                    self._object_task_robot_start_yaws[env_ids_tensor] = torch.nan
                    self._object_task_object_start_yaws[env_ids_tensor] = torch.nan
            return

        if task is None:
            raise ValueError("scene_navigation task not found in task_manager.")
        allowed_fields = {
            "position_threshold": float,
            "success_dwell_time": float,
            "start_clearance_radius": float,
            "goal_clearance_radius": float,
            "min_goal_distance": float,
            "max_goal_distance": float,
            "terminate_on_collision": bool,
            "start_goal_sampling_mode": str,
        }

        for key, value in payload.items():
            if key in {"env_ids", "reset_after"}:
                continue
            if key not in allowed_fields:
                raise ValueError(f"Unsupported runtime task parameter: {key}")
            expected_type = allowed_fields[key]
            if expected_type is bool:
                cast_value = bool(value)
            else:
                cast_value = expected_type(value)
            if key == "start_goal_sampling_mode" and cast_value not in {"sample", "fixed"}:
                raise ValueError("start_goal_sampling_mode must be 'sample' or 'fixed'.")
            setattr(task.cfg, key, cast_value)

    def _normalize_position(self, value: Any) -> list[float]:
        if not isinstance(value, (list, tuple)):
            raise ValueError("Positions must be a JSON array [x, y, z?].")
        if len(value) not in {2, 3}:
            raise ValueError("Positions must have length 2 or 3.")
        result = [float(v) for v in value]
        if len(result) == 2:
            result.append(0.0)
        return result

    def _get_current_scene_index(self) -> int | None:
        scene_manager = self._get_scene_manager()
        if scene_manager.env_scene_indices is None or len(scene_manager.env_scene_indices) == 0:
            return None
        return int(scene_manager.env_scene_indices[0].item())

    def _set_forced_scene_index(self, scene_index: int, env_ids: list[int] | None) -> None:
        scene_manager = self._get_scene_manager()
        if scene_index < 0 or scene_index >= scene_manager.num_scenes:
            raise ValueError(f"scene_index {scene_index} is out of range for {scene_manager.num_scenes} scenes")
        target_env_ids = self._resolve_env_ids(env_ids)
        self._forced_scene_indices[target_env_ids] = scene_index

    def _resolve_env_ids(self, env_ids: list[int] | None) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.base_env.num_envs, dtype=torch.long, device=self.base_env.device)
        return torch.as_tensor(env_ids, dtype=torch.long, device=self.base_env.device)

    def _apply_scene_override_context(self):
        wrapper = self
        scene_manager = self._get_scene_manager()
        original_assign = scene_manager.assign_scenes_to_envs

        class _Context:
            def __enter__(self_nonlocal):
                def _patched_assign(env_ids=None, scene_indices=None):
                    if env_ids is None:
                        env_ids_tensor = torch.arange(scene_manager.num_envs, device=scene_manager.device)
                    else:
                        env_ids_tensor = env_ids.to(device=scene_manager.device, dtype=torch.long)

                    if scene_indices is None:
                        forced = wrapper._forced_scene_indices[env_ids_tensor]
                        if torch.any(forced >= 0):
                            scene_indices = forced.clone()
                            random_mask = scene_indices < 0
                            if torch.any(random_mask):
                                scene_indices[random_mask] = torch.randint(
                                    0,
                                    scene_manager.num_scenes,
                                    (int(random_mask.sum().item()),),
                                    device=scene_manager.device,
                                )
                    return original_assign(env_ids=env_ids_tensor, scene_indices=scene_indices)

                scene_manager.assign_scenes_to_envs = _patched_assign
                return scene_manager

            def __exit__(self_nonlocal, exc_type, exc, tb):
                scene_manager.assign_scenes_to_envs = original_assign
                return False

        return _Context()

    def _get_scene_origin(self, scene_index: int) -> list[float]:
        scene_manager = self._get_scene_manager()
        scene_origins = getattr(scene_manager, "_scene_origins", None)
        if scene_origins is not None and len(scene_origins) > scene_index:
            return scene_origins[scene_index].detach().cpu().tolist()

        terrain = getattr(self.base_env, "terrain", None)
        if terrain is not None and hasattr(terrain, "env_origins") and len(terrain.env_origins) > 0:
            return terrain.env_origins[0].detach().cpu().tolist()
        return [0.0, 0.0, 0.0]

    def _grid_to_world_position(self, grid_i: int, grid_j: int, scene_index: int) -> list[float]:
        scene_manager = self._get_scene_manager()
        origin = self._get_scene_origin(scene_index)
        x = float(scene_manager._occ_scene_x_min + grid_i * scene_manager._occ_scaled_voxel_size)
        y = float(scene_manager._occ_scene_y_min + grid_j * scene_manager._occ_scaled_voxel_size)
        z = float(scene_manager.global_heightmaps[scene_index, grid_i, grid_j].item())
        return [origin[0] + x, origin[1] + y, origin[2] + z]

    def _world_to_grid_position(self, position_w: torch.Tensor, scene_index: int) -> dict[str, int] | None:
        scene_manager = self._get_scene_manager()
        origin = torch.tensor(self._get_scene_origin(scene_index), dtype=torch.float32, device=position_w.device)
        local = position_w[:3] - origin
        grid_i = int(torch.round((local[0] - scene_manager._occ_scene_x_min) / scene_manager._occ_scaled_voxel_size).item())
        grid_j = int(torch.round((local[1] - scene_manager._occ_scene_y_min) / scene_manager._occ_scaled_voxel_size).item())
        max_i = int(scene_manager.global_heightmaps.shape[1] - 1)
        max_j = int(scene_manager.global_heightmaps.shape[2] - 1)
        grid_i = max(0, min(grid_i, max_i))
        grid_j = max(0, min(grid_j, max_j))
        return {"i": grid_i, "j": grid_j}

    def _get_robot_root_position_tensor(self) -> torch.Tensor | None:
        robot = getattr(self.base_env, "robot", None)
        if robot is None or not hasattr(robot, "data") or not hasattr(robot.data, "root_pos_w"):
            return None
        root_pos = robot.data.root_pos_w
        if not isinstance(root_pos, torch.Tensor) or root_pos.numel() == 0:
            return None
        return root_pos[0].detach()

    def _get_robot_root_position(self) -> list[float] | None:
        robot = getattr(self.base_env, "robot", None)
        if robot is None or not hasattr(robot, "data") or not hasattr(robot.data, "root_pos_w"):
            return None
        root_pos = robot.data.root_pos_w
        if not isinstance(root_pos, torch.Tensor) or root_pos.numel() == 0:
            return None
        return root_pos[0].detach().cpu().tolist()

    def _quat_to_yaw(self, quat: torch.Tensor | list[float] | tuple[float, ...] | None) -> float | None:
        if quat is None:
            return None
        if isinstance(quat, torch.Tensor):
            if quat.numel() < 4:
                return None
            w, x, y, z = [float(v) for v in quat[:4].detach().cpu().tolist()]
        else:
            if len(quat) < 4:
                return None
            w, x, y, z = [float(v) for v in quat[:4]]
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    def _quat_from_yaw_tensor(self, yaw: torch.Tensor) -> torch.Tensor:
        half_yaw = yaw * 0.5
        quat = torch.zeros((yaw.shape[0], 4), dtype=torch.float32, device=yaw.device)
        quat[:, 0] = torch.cos(half_yaw)
        quat[:, 3] = torch.sin(half_yaw)
        return quat

    def _quat_multiply(self, lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        w1, x1, y1, z1 = lhs.unbind(dim=-1)
        w2, x2, y2, z2 = rhs.unbind(dim=-1)
        return torch.stack(
            (
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ),
            dim=-1,
        )

    def _apply_scene_navigate_move_object_reset_overrides(self, env_ids: list[int] | None) -> None:
        context = self._get_object_task_context_optional()
        if context is None:
            return

        _, navigate_task, _, _ = context
        env_ids_tensor = self._resolve_env_ids(env_ids)

        fixed_start_poses = getattr(navigate_task.cfg, "fixed_start_poses", None) or []
        robot_start_pose = fixed_start_poses[0][0] if fixed_start_poses else None
        if robot_start_pose is not None:
            robot = self.base_env.robot
            root_state = robot.data.default_root_state[env_ids_tensor].clone()
            robot_start_values = torch.tensor(
                self._normalize_position(robot_start_pose), dtype=torch.float32, device=self.base_env.device
            )
            root_state[:, :2] = robot_start_values[:2]
            root_state[:, 2] += self.base_env.terrain.env_origins[env_ids_tensor, 2]

            robot_yaws = self._object_task_robot_start_yaws[env_ids_tensor]
            robot_mask = torch.isfinite(robot_yaws)
            if torch.any(robot_mask):
                root_state[robot_mask, 3:7] = self._quat_from_yaw_tensor(robot_yaws[robot_mask])

            joint_pos = robot.data.default_joint_pos[env_ids_tensor]
            joint_vel = robot.data.default_joint_vel[env_ids_tensor]
            robot.write_root_state_to_sim(root_state, env_ids_tensor)
            robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids_tensor)

        robot_yaws = self._object_task_robot_start_yaws[env_ids_tensor]
        robot_mask = torch.isfinite(robot_yaws)
        if torch.any(robot_mask):
            robot_env_ids = env_ids_tensor[robot_mask]
            robot = self.base_env.robot
            root_state = torch.zeros((len(robot_env_ids), 13), dtype=torch.float32, device=self.base_env.device)
            root_state[:, :3] = robot.data.root_pos_w[robot_env_ids]
            root_state[:, 3:7] = self._quat_from_yaw_tensor(robot_yaws[robot_mask])
            robot.write_root_state_to_sim(root_state, robot_env_ids)

        object_start_pose = fixed_start_poses[0][1] if fixed_start_poses else None
        if object_start_pose is not None:
            object_env_ids = env_ids_tensor
            scene_manager = self._get_scene_manager()
            obj = scene_manager.get_object(navigate_task.cfg.object_name)
            object_start_values = torch.tensor(
                self._normalize_position(object_start_pose), dtype=torch.float32, device=self.base_env.device
            )
            root_state = torch.zeros((len(object_env_ids), 13), dtype=torch.float32, device=self.base_env.device)
            root_state[:, 0] = object_start_values[0]
            root_state[:, 1] = object_start_values[1]
            root_state[:, 2] = object_start_values[2] + float(getattr(navigate_task.cfg, "object_height", 0.0))

            default_object_quat = obj.data.default_root_state[object_env_ids, 3:7].clone()
            object_yaws = self._object_task_object_start_yaws[object_env_ids]
            object_mask = torch.isfinite(object_yaws)
            if torch.any(object_mask):
                root_state[object_mask, 3:7] = self._quat_multiply(
                    self._quat_from_yaw_tensor(object_yaws[object_mask]),
                    default_object_quat[object_mask],
                )
            if torch.any(~object_mask):
                root_state[~object_mask, 3:7] = default_object_quat[~object_mask]
            scene_manager.reset_object_state(navigate_task.cfg.object_name, root_state, object_env_ids)

        object_yaws = self._object_task_object_start_yaws[env_ids_tensor]
        object_mask = torch.isfinite(object_yaws)
        if torch.any(object_mask):
            object_env_ids = env_ids_tensor[object_mask]
            scene_manager = self._get_scene_manager()
            obj = scene_manager.get_object(navigate_task.cfg.object_name)
            obj_pos_w, _, _ = scene_manager.get_object_pose(navigate_task.cfg.object_name)
            root_state = torch.zeros((len(object_env_ids), 13), dtype=torch.float32, device=self.base_env.device)
            root_state[:, :3] = obj_pos_w[object_env_ids]
            default_object_quat = obj.data.default_root_state[object_env_ids, 3:7].clone()
            root_state[:, 3:7] = self._quat_multiply(
                self._quat_from_yaw_tensor(object_yaws[object_mask]),
                default_object_quat,
            )
            scene_manager.reset_object_state(navigate_task.cfg.object_name, root_state, object_env_ids)

    def _get_active_task_snapshot(self) -> dict[str, Any] | None:
        task = self._get_active_task_optional()
        if task is None:
            return None

        task_state: dict[str, Any] = {
            "task_name": getattr(task, "task_name", type(task).__name__),
            "task_type": type(task).__name__,
        }

        if getattr(task, "task_name", None) == "scene_navigation":
            task_state.update(
                {
                    "sampling_mode": task.cfg.start_goal_sampling_mode,
                    "fixed_start_pos": task.cfg.fixed_start_pos,
                    "fixed_start_yaw": task.cfg.fixed_start_yaw,
                    "fixed_target_pos": task.cfg.fixed_target_pos,
                    "subgoals_enabled": self._navigation_subgoals_enabled,
                    "subgoals": [list(subgoal) for subgoal in self._navigation_subgoals],
                    "active_subgoal_index": self._navigation_active_subgoal_index,
                    "subgoal_switch_distance": self._navigation_subgoal_switch_distance,
                    "position_threshold": task.cfg.position_threshold,
                    "success_dwell_time": task.cfg.success_dwell_time,
                    "start_clearance_radius": task.cfg.start_clearance_radius,
                    "goal_clearance_radius": task.cfg.goal_clearance_radius,
                    "min_goal_distance": task.cfg.min_goal_distance,
                    "max_goal_distance": task.cfg.max_goal_distance,
                    "terminate_on_collision": task.cfg.terminate_on_collision,
                }
            )
            if hasattr(task, "target_pos_w") and isinstance(task.target_pos_w, torch.Tensor) and task.target_pos_w.numel() > 0:
                task_state["target_pos_w"] = task.target_pos_w[0].detach().cpu().tolist()

        object_task_context = self._get_object_task_context_optional()
        if object_task_context is not None and object_task_context[0] is task:
            object_task, navigate_task, goal_task, _ = object_task_context
            place_task = None
            subtasks = getattr(object_task, "subtasks", None)
            if getattr(object_task, "task_name", None) == "scene_object_moving" and isinstance(subtasks, list) and len(subtasks) >= 4:
                place_task = subtasks[3]

            success_dwell_time = getattr(goal_task.cfg, "success_dwell_time", None)
            if success_dwell_time is None and place_task is not None:
                success_dwell_time = getattr(place_task.cfg, "stable_time", None)

            goal_clearance_radius = getattr(goal_task.cfg, "clearance_radius", None)
            if goal_clearance_radius is None:
                goal_clearance_radius = getattr(goal_task.cfg, "target_clearance_radius", None)

            task_state.update(
                {
                    "position_threshold": goal_task.cfg.position_threshold,
                    "success_dwell_time": success_dwell_time,
                    "start_clearance_radius": navigate_task.cfg.robot_clearance_radius,
                    "goal_clearance_radius": goal_clearance_radius,
                    "min_goal_distance": goal_task.cfg.min_goal_distance,
                    "max_goal_distance": goal_task.cfg.max_goal_distance,
                    "terminate_on_collision": goal_task.cfg.terminate_on_collision,
                    "sampling_mode": "fixed" if getattr(goal_task.cfg, "fixed_target_poses", None) else "sample",
                }
            )
            supported_phases = self._get_object_task_subgoal_supported_phases(object_task_context)
            current_phase_index = self._get_object_task_current_phase_index(object_task)
            task_state.update(
                {
                    "subgoal_supported_phases": [
                        {"phase_index": phase_index, "label": label} for phase_index, label in supported_phases.items()
                    ],
                    "phase_subgoals": {
                        str(phase_index): {
                            "enabled": self._object_task_phase_subgoals_enabled.get(phase_index, False),
                            "subgoals": [list(subgoal) for subgoal in self._object_task_phase_subgoals.get(phase_index, [])],
                            "active_subgoal_index": self._object_task_phase_active_subgoal_index.get(phase_index, 0),
                            "switch_distance": self._object_task_phase_switch_distance.get(phase_index, 0.3),
                        }
                        for phase_index in supported_phases
                    },
                    "subgoals_enabled": self._object_task_phase_subgoals_enabled.get(current_phase_index, False),
                    "subgoals": [list(subgoal) for subgoal in self._object_task_phase_subgoals.get(current_phase_index, [])],
                    "active_subgoal_index": self._object_task_phase_active_subgoal_index.get(current_phase_index, 0),
                    "subgoal_switch_distance": self._object_task_phase_switch_distance.get(current_phase_index, 0.3),
                    "subgoal_phase_index": current_phase_index,
                }
            )
            task_state["object_controls"] = self._get_object_task_snapshot(*object_task_context)

        return task_state

    def _update_transition_state(self, rewards: Any, dones: Any, infos: Any) -> None:
        reward_mean = 0.0
        done_count = 0
        if isinstance(rewards, torch.Tensor) and rewards.numel() > 0:
            reward_mean = float(rewards.float().mean().item())
        if isinstance(dones, torch.Tensor) and dones.numel() > 0:
            done_count = int(dones.count_nonzero().item())

        info_keys = sorted(infos.keys()) if isinstance(infos, dict) else []
        with self.state_lock:
            self._last_reward_mean = reward_mean
            self._last_done_count = done_count
            self._last_info_keys = info_keys
            self._state_seq += 1

    def _build_idle_transition(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        num_envs = int(getattr(self.base_env, "num_envs", 1))
        device = getattr(self.base_env, "device", None)
        rewards = torch.zeros(num_envs, dtype=torch.float32, device=device)
        terminated = torch.zeros(num_envs, dtype=torch.bool, device=device)
        truncated = torch.zeros(num_envs, dtype=torch.bool, device=device)
        infos = {"runtime_control_no_step": True}
        self._update_transition_state(rewards, terminated | truncated, infos)
        return rewards, terminated, truncated, infos

    def _start_recording(self, payload: dict[str, Any]) -> None:
        if imageio is None:
            raise RuntimeError("imageio is not available; cannot start runtime recording.")

        output_dir = payload.get("output_dir")
        if output_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = Path("outputs") / "runtime_recordings" / timestamp
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)
        with self.state_lock:
            self._recording_enabled = True
            self._recording_dir = output_dir.resolve()
            self._recording_frame_index = 0
            self._recording_episode_index = 0
            self._recording_completed_episodes = 0
            self._recording_frame_buffer = []
            self._recording_save_video = bool(payload.get("save_video", True))
            self._recording_save_frames = bool(payload.get("save_frames", True))
            self._recording_fps = int(payload.get("fps", 25))
            self._recording_source_fps = self._get_recording_source_fps()
            self._recording_source_frame_index = 0
            self._recording_last_error = None
            self._state_seq += 1

    def _stop_recording(self) -> None:
        self._flush_recording_episode(reason="stopped", force=False)
        with self.state_lock:
            self._recording_enabled = False
            self._state_seq += 1

    def _viewed_env_done(self, dones: Any) -> bool:
        if isinstance(dones, torch.Tensor) and dones.numel() > 0:
            return bool(dones.reshape(-1)[0].item())
        if isinstance(dones, np.ndarray) and dones.size > 0:
            return bool(dones.reshape(-1)[0])
        if isinstance(dones, (list, tuple)) and len(dones) > 0:
            return bool(dones[0])
        return bool(dones)

    def _finalize_recording_episode_if_needed(self, dones: Any) -> None:
        if not self._recording_enabled:
            return
        if not self._viewed_env_done(dones):
            return
        self._flush_recording_episode(reason="episode_done", force=True)

    def _flush_recording_episode(self, reason: str, force: bool) -> None:
        if not self._recording_enabled or self._recording_dir is None:
            return

        with self.state_lock:
            if not self._recording_frame_buffer:
                return
            if not force and len(self._recording_frame_buffer) == 0:
                return

            episode_index = self._recording_episode_index
            frames = [frame.copy() for frame in self._recording_frame_buffer]
            save_video = self._recording_save_video
            save_frames = self._recording_save_frames
            fps = self._recording_fps
            output_dir = self._recording_dir

        episode_stem = f"episode_{episode_index:06d}"
        try:
            if save_frames:
                frames_dir = output_dir / f"{episode_stem}_frames"
                frames_dir.mkdir(parents=True, exist_ok=True)
                for frame_index, frame in enumerate(frames):
                    imageio.imwrite(frames_dir / f"frame_{frame_index:06d}.png", frame)

            if save_video:
                video_path = output_dir / f"{episode_stem}.mp4"
                with imageio.get_writer(video_path, fps=max(1, fps)) as writer:
                    for frame in frames:
                        writer.append_data(frame)

            metadata_path = output_dir / f"{episode_stem}.json"
            metadata = {
                "episode_index": episode_index,
                "num_frames": len(frames),
                "fps": fps,
                "source_fps": self._recording_source_fps,
                "reason": reason,
                "saved_video": save_video,
                "saved_frames": save_frames,
                "saved_at": datetime.now().isoformat(timespec="milliseconds"),
            }
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

            with self.state_lock:
                self._recording_completed_episodes += 1
                self._recording_episode_index += 1
                self._recording_frame_index = 0
                self._recording_frame_buffer = []
                self._recording_last_error = None
                self._state_seq += 1
        except Exception as exc:  # noqa: BLE001
            with self.state_lock:
                self._recording_last_error = str(exc)
                self._state_seq += 1

    def _capture_runtime_frame_if_needed(self, force: bool = False) -> None:
        now = time.monotonic()
        recording_active = self._recording_enabled and self._recording_dir is not None
        if not force and not recording_active and now - self._last_render_capture_time < self._render_frame_interval_sec:
            return
        if imageio is None:
            with self.state_lock:
                self._render_last_error = "imageio is not available; cannot encode render frames."
            return

        try:
            frame = self.env.render()
            if frame is None:
                return
            frame_array = np.asarray(frame)
            if frame_array.size == 0:
                return

            output = BytesIO()
            if self._render_frame_format in {"jpeg", "jpg"}:
                if frame_array.ndim == 3 and frame_array.shape[-1] == 4:
                    frame_array_for_stream = frame_array[..., :3]
                else:
                    frame_array_for_stream = frame_array
                imageio.imwrite(output, frame_array_for_stream, format="jpeg", quality=self._render_frame_jpeg_quality)
                content_type = "image/jpeg"
            else:
                imageio.imwrite(output, frame_array, format="png")
                content_type = "image/png"
            frame_bytes = output.getvalue()

            with self.state_lock:
                self._latest_render_frame_bytes = frame_bytes
                self._latest_render_frame_content_type = content_type
                self._latest_render_frame_seq += 1
                self._latest_render_frame_shape = list(frame_array.shape)
                self._latest_render_frame_time = datetime.now().isoformat(timespec="milliseconds")
                self._latest_render_frame_size_bytes = len(frame_bytes)
                self._render_last_error = None
                self._last_render_capture_time = now
                self._state_seq += 1
                self._render_frame_condition.notify_all()

            if recording_active and self._should_capture_recording_frame():
                with self.state_lock:
                    self._recording_frame_buffer.append(frame_array.copy())
                    self._recording_frame_index += 1
                    self._state_seq += 1
        except Exception as exc:  # noqa: BLE001
            with self.state_lock:
                self._render_last_error = str(exc)
                self._recording_last_error = str(exc)
                self._state_seq += 1

    def _get_recording_source_fps(self) -> float | None:
        step_dt = getattr(self.base_env, "step_dt", None)
        if step_dt is None:
            return None
        step_dt = float(step_dt)
        if step_dt <= 0.0:
            return None
        return 1.0 / step_dt

    def _should_capture_recording_frame(self) -> bool:
        source_index = self._recording_source_frame_index
        self._recording_source_frame_index += 1

        source_fps = self._recording_source_fps
        target_fps = float(self._recording_fps)
        if source_fps is None or source_fps <= 0.0 or target_fps <= 0.0 or target_fps >= source_fps:
            return True

        if source_index == 0:
            return True

        ratio = target_fps / source_fps
        previous_bucket = math.floor((source_index - 1) * ratio + 1e-9)
        current_bucket = math.floor(source_index * ratio + 1e-9)
        return current_bucket > previous_bucket
