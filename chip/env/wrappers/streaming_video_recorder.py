"""Stream rendered environment frames directly to MP4 files."""

from __future__ import annotations

import gc
import os
from collections.abc import Callable
from typing import Any, Protocol

import gymnasium as gym
import numpy as np


class _VideoWriter(Protocol):
    """Minimal interface implemented by imageio video writers."""

    def append_data(self, frame: np.ndarray) -> None: ...

    def close(self) -> None: ...


WriterFactory = Callable[[str, int], _VideoWriter]


def _open_imageio_writer(video_path: str, fps: int) -> _VideoWriter:
    """Open a streaming H.264 writer with broadly compatible pixel output."""
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError("imageio is required for streaming MP4 recording.") from exc

    return imageio.get_writer(
        video_path,
        format="FFMPEG",
        mode="I",
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
        ffmpeg_log_level="error",
        output_params=["-movflags", "+faststart"],
    )


def _first_flag(value: Any) -> bool:
    """Return the first environment's boolean flag without importing torch."""
    if hasattr(value, "numel") and hasattr(value, "reshape"):
        if value.numel() == 0:
            return False
        first_value = value.reshape(-1)[0]
        return bool(first_value.item() if hasattr(first_value, "item") else first_value)

    array = np.asarray(value)
    if array.size == 0:
        return False
    return bool(array.reshape(-1)[0])


class StreamingRecordVideo(gym.Wrapper):
    """Record videos incrementally instead of retaining every frame in memory.

    The episode and step trigger behavior mirrors Gymnasium's ``RecordVideo``
    wrapper. A writer is also finalized as soon as the viewed environment ends,
    and ``close`` safely finalizes an interrupted partial episode.
    """

    def __init__(
        self,
        env: gym.Env,
        video_folder: str,
        episode_trigger: Callable[[int], bool] | None = None,
        step_trigger: Callable[[int], bool] | None = None,
        video_length: int = 0,
        name_prefix: str = "rl-video",
        fps: int | None = None,
        gc_trigger: Callable[[int], bool] | None = lambda episode: True,
        writer_factory: WriterFactory | None = None,
    ):
        super().__init__(env)

        if env.render_mode in {None, "human", "ansi"}:
            raise ValueError(
                f"Render mode {env.render_mode!r} is incompatible with video recording. "
                "Create the environment with render_mode='rgb_array'."
            )

        if episode_trigger is None and step_trigger is None:
            from gymnasium.utils.save_video import capped_cubic_video_schedule

            episode_trigger = capped_cubic_video_schedule

        self.video_folder = os.path.abspath(video_folder)
        os.makedirs(self.video_folder, exist_ok=True)
        self.episode_trigger = episode_trigger
        self.step_trigger = step_trigger
        self.video_length = video_length if video_length > 0 else float("inf")
        self.name_prefix = name_prefix
        self.frames_per_sec = int(fps if fps is not None else self.metadata.get("render_fps", 30))
        self.gc_trigger = gc_trigger
        self.writer_factory = writer_factory or _open_imageio_writer

        self.episode_id = -1
        self.step_id = -1
        self.recording = False
        self.recorded_frame_count = 0
        self.current_video_path: str | None = None
        self._writer: _VideoWriter | None = None

    def reset(self, **kwargs):
        observations = self.env.reset(**kwargs)
        self.episode_id += 1

        if self.recording:
            self.stop_recording()
        if self.episode_trigger is not None and self.episode_trigger(self.episode_id):
            self.start_recording(f"{self.name_prefix}-episode-{self.episode_id}")
        if self.recording:
            self._capture_frame()

        return observations

    def step(self, action):
        transition = self.env.step(action)
        self.step_id += 1

        if self.step_trigger is not None and self.step_trigger(self.step_id):
            self.start_recording(f"{self.name_prefix}-step-{self.step_id}")
        if self.recording:
            self._capture_frame()
            _, _, terminated, truncated, _ = transition
            if self.recorded_frame_count > self.video_length or _first_flag(terminated) or _first_flag(truncated):
                self.stop_recording()

        return transition

    def start_recording(self, video_name: str) -> None:
        """Start writing a new MP4 file, closing any active writer first."""
        if self.recording:
            self.stop_recording()

        video_path = os.path.join(self.video_folder, f"{video_name}.mp4")
        self._writer = self.writer_factory(video_path, self.frames_per_sec)
        self.current_video_path = video_path
        self.recorded_frame_count = 0
        self.recording = True

    def stop_recording(self) -> None:
        """Flush and close the active MP4 writer."""
        if not self.recording:
            return

        writer = self._writer
        self._writer = None
        self.recording = False
        try:
            if writer is not None:
                writer.close()
        finally:
            if self.gc_trigger is not None and self.gc_trigger(self.episode_id):
                gc.collect()

    def _capture_frame(self) -> None:
        frame = self.env.render()
        if frame is None:
            return

        frame_array = np.asarray(frame)
        if frame_array.ndim != 3 or frame_array.shape[2] not in (3, 4):
            raise ValueError(f"Expected an RGB or RGBA frame, got shape {frame_array.shape}.")
        if frame_array.shape[2] == 4:
            frame_array = frame_array[..., :3]
        if frame_array.dtype != np.uint8:
            frame_array = np.clip(frame_array, 0, 255).astype(np.uint8)

        if self._writer is None:
            raise RuntimeError("Video recording is active without an open writer.")
        self._writer.append_data(np.ascontiguousarray(frame_array))
        self.recorded_frame_count += 1

    def close(self) -> None:
        """Finalize an active video before closing the wrapped environment."""
        try:
            self.stop_recording()
        finally:
            super().close()
